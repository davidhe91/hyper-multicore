# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Native contributions for expert computation, routing and replica placement."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Callable
import os
from pathlib import Path
import platform
import runpy
from types import ModuleType
from typing import Any

_ROOT = Path(__file__).resolve().parent
_BUILDER = _ROOT / "build_replica.py"
_REPLICA = _ROOT / "python/modules/mega_moe/hot_replica"
_CAPABILITY = runpy.run_path(str(_ROOT / "python/_capability_replica.py"))


def common_artifacts(python: Path, args: Namespace, run: Any, common: Path, sdks: dict, env: dict,
                     validate_elf: Callable, shmem_environment: Callable, export: Callable) -> None:
    """Build architecture-specific utilities, even on a vendor cache hit."""
    if "arch35" in sdks:
        target = common.parent / "route-sort-headers"
        export("token_permute.forward", target / "moe_init_routing_v2")
        export("common_headers.include", target / "shared/common/include")
    for backend, (soc, _) in _CAPABILITY["HOT_REPLICA_BF16_TARGETS"].items():
        if soc not in args.soc_list.split(","):
            continue
        sdk = sdks[backend]
        replica_output = common / sdk["shmem_root"] / "hot_replica"
        replica_env = shmem_environment(env, common, sdk)
        run.commands([str(python), str(_BUILDER), "--phase", "common",
                      "--npu-arch", str(sdk["npu_arch"]),
                      "--sdk-root", replica_env["SHMEM_SOURCE_DIR"],
                      "--output-dir", str(replica_output)],
                     label=f"compile-hot_replica-device-{backend}", env=replica_env)
        validate_elf(replica_output / "libhmc_hot_replica_kernels.so", platform.machine(), run.commands, replica_env)


def shared_host(python: Path, host_arch: str, args: Namespace, run: Any, common: Path, env: dict,
                validate_elf: Callable) -> None:
    """Build the host planner once for all framework versions."""
    if "ascend910_93" not in args.soc_list.split(","):
        return
    planner = common / _CAPABILITY["HOT_REPLICA_HOST_PLANNER"]
    run.commands([str(python), str(_BUILDER),
                  "--phase", "planner", "--output-dir", str(planner.parent)],
                 label="compile-shared-hot_replica-planner", env=env)
    validate_elf(planner, host_arch, run.commands, env)


def torch_definitions(common: Path, sdks: dict) -> list[str]:
    """Supply the route headers and utility targets to Torch."""
    archs = sorted({str(sdk["npu_arch"]) for sdk in sdks.values()})
    return [f"-DHP_ROUTE_SORT_HEADERS={common.parent / 'route-sort-headers'}",
            f"-DHP_MULTICORE_NPU_ARCHS={';'.join(archs)}"]


def adapter(python: Path, args: Namespace, run: Any, common: Path, sdk: dict, backend: str,
            selected_env: dict, identifier: str, standard: str, output: Path, identity: dict,
            validate_elf: Callable) -> dict:
    """Build and load the bridge only on supported targets."""
    replica_target = _CAPABILITY["HOT_REPLICA_BF16_TARGETS"].get(backend)
    if replica_target is not None and replica_target[0] in args.soc_list.split(","):
        with run.commands.scope("HotReplica"):
            replica_output = output / "hot_replica"
            device_root = common / sdk["shmem_root"] / "hot_replica"
            run.commands(
                [str(python), str(_BUILDER), "--phase", "adapter",
                 "--device-root", str(device_root),
                 "--sdk-root", selected_env["SHMEM_SOURCE_DIR"], "--cxx-standard", standard,
                 "--output-dir", str(replica_output)],
                label=f"compile-{identifier}-hot_replica-{backend}", env=selected_env)
            link_env = {**selected_env, "LD_LIBRARY_PATH": os.pathsep.join(
                [str(replica_output), str(device_root),
                 selected_env.get("LD_LIBRARY_PATH", "")])}
            validate_elf(replica_output / "_hot_replica_shared_bridge.so", identity["host_arch"],
                         run.commands, link_env)
            planner = common / _CAPABILITY["HOT_REPLICA_HOST_PLANNER"]
        code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
                "from planner.receive import load_replica_planner; load_replica_planner(Path(sys.argv[2]))")
        run.commands([str(python), "-c", code, str(_REPLICA), str(planner)],
                     label=f"load-planner-{identifier}", env=selected_env)
        return {replica_target[1]: _CAPABILITY["hot_replica_bf16_paths"](identifier, backend)}
    return {}


def capabilities(backend: str, socs: list[str]) -> dict:
    """Declare the supported communication features."""
    if backend == "arch22" and "ascend910_93" in socs:
        return {"bf16_replica_partials": True, "bf16_pull_runtime_rows": True}
    return {}


def validate_payload(root: Path, info: dict, manifest: ModuleType, variants: list[dict]) -> None:
    """Validate the component-owned planner and adapters."""
    by_id = {record["id"]: record for record in info["variants"]}
    for variant in variants:
        record = by_id[variant["id"]]
        for key in _CAPABILITY["VARIANT_KEYS"]:
            if variant.get(key) != record.get(key):
                raise ValueError(f"Adapter provenance mismatch: {key}")
        _CAPABILITY["validate"](root, variant, info.get("architectures", {}), manifest.resource_path)
