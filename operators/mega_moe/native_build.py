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
import hashlib
import json
import os
from pathlib import Path
import platform
import runpy
import shutil
from types import ModuleType
from typing import Any

_ROOT = Path(__file__).resolve().parent
_BUILDER = _ROOT / "python/modules/mega_moe/hot_replica/build.py"
_CAPABILITY = runpy.run_path(str(_ROOT / "python/_capability_replica.py"))
_TILER = "lib/libhyper_multicore_qbmm_tiling.so"
_PERMUTE_GRAD = "moe/moe_token_permute_grad/op_kernel/moe_token_permute_grad.h"
_TOKEN_PERMUTE = "moe/moe_init_routing_v2/op_kernel/arch35"
_TOKEN_UNPERMUTE = "moe/moe_init_routing_v2_grad/op_kernel/arch35"
_KERNEL_INCLUDES = "common/inc/op_kernel"
_MX_QUANT = "dynamic_mx_quant_with_dual_axis"
_MX_QUANT_TAIL_AXIS = "dynamic_mx_quant"
_MX_ANTI_QUANT = "anti_mx_quant"
_MX_SWIGLU = "swiglu_group_quant_with_dual_axis"
_MX_SWIGLU_GRAD = "swiglu_backward_group_quant_with_dual_axis"
_MX_DENSE_SWIGLU_GRAD = "swiglu_backward_mx_quant_with_dual_axis"
_MX_BMM = "matmul/quant_batch_matmul_v3/op_kernel/arch35"


def assemble(source_root: Path, arch: str, pins: dict) -> None:
    """Bind shared math primitives under the include paths used by each worker."""
    providers = source_root / "providers"
    ops_nn_copy = providers / "swiglu"
    transformer_copy = providers / "gmm"
    situ_copy = providers / "situ"
    shutil.copy2(providers / "permute_grad" / _PERMUTE_GRAD,
                 source_root / "common/mega_moe/adapters/arch35/moe_token_permute_grad.h")
    for operator_name in ("hyper_mega_moe", "hyper_mega_moe_grad"):
        operator_root = source_root / operator_name
        shutil.copytree(source_root / "runtime", operator_root / "op_kernel/runtime")
        shutil.copytree(source_root / "common", operator_root / "op_kernel/common")
        shutil.copytree(
            ops_nn_copy / "activation" / "swi_glu" / "op_kernel",
            operator_root / "op_kernel" / "swi_glu",
        )
        shutil.copytree(
            transformer_copy / "gmm" / "grouped_matmul" / "op_kernel",
            operator_root / "op_kernel" / "grouped_matmul",
        )
    shutil.copytree(
        ops_nn_copy / "activation" / "swi_glu_grad" / "op_kernel",
        source_root / "hyper_mega_moe_grad" / "op_kernel" / "swi_glu_grad",
    )
    for operator in ("hyper_mega_moe", "hyper_mega_moe_grad"):
        kernel = source_root / operator / "op_kernel"
        for name in ("situ_glu", "situ_glu_grad"):
            (kernel / name).mkdir()
            shutil.copy2(situ_copy / "activation" / name / "op_kernel" / f"{name}.hpp", kernel / name)
    if arch == "arch35":
        shutil.copytree(providers / "token_permute" / _TOKEN_UNPERMUTE, source_root / "arch35/moe_init_routing_v2_grad")
        _compose_arch35_sources(source_root, ops_nn_copy, providers / "mx_quant", providers / "blaze", {
            "ops_nn": pins["swiglu"], "ops_nn_mxfp8": pins["mx_quant"], "ops_nn_swiglu_grad": pins["mx_grad"],
            "ops_tensor": pins["blaze"], "token_unpermute": pins["token_permute"],
        })


def _compose_arch35_sources(source_root: Path, ops_nn: Path, mxfp8: Path, ops_tensor: Path,
                            sources: dict[str, Any]) -> None:
    """Share upstream arch35 mathematics without vendoring a second implementation.

    The task adapters may change logical worker identity and entry boundaries;
    mathematical kernels and relative includes are exported from locked Git trees.
    The manifest describes actual build input, including any locked adapters.
    """
    target = source_root / "arch35"
    shutil.copytree(ops_tensor / "include" / "blaze", target / "include" / "blaze")
    shutil.copytree(ops_nn / "activation/swi_glu_grad/op_kernel/arch35", target / "swi_glu_grad/arch35")
    shutil.copytree(ops_nn / _KERNEL_INCLUDES, target / "swi_glu_grad" / "inc")
    for operator in (_MX_QUANT, _MX_QUANT_TAIL_AXIS, _MX_ANTI_QUANT, _MX_DENSE_SWIGLU_GRAD):
        shutil.copytree(mxfp8 / "quant" / operator / "op_kernel/arch35", target / operator / "arch35")
        shutil.copytree(mxfp8 / _KERNEL_INCLUDES, target / operator / "inc")
    for operator in (_MX_SWIGLU, _MX_SWIGLU_GRAD):
        shutil.copytree(mxfp8 / "activation" / operator / "op_kernel/arch35", target / operator / "arch35")
    bmm = target / "quant_batch_matmul_v3"
    bmm.mkdir()
    for name in ("qbmm_mx_without_batch_tensor_api_blaze.h", "qbmm_mx_l0c_pingpong.h",
                 "quant_batch_matmul_v3_tiling_data.h"):
        shutil.copy2(mxfp8 / _MX_BMM / name, bmm / name)
    # GroupQuant uses ../../inc from its arch35 headers.
    shutil.copytree(mxfp8 / _KERNEL_INCLUDES, target / "inc")
    files = {str(path.relative_to(target)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(target.rglob("*")) if path.is_file()}
    manifest = {"components": {name: {"commit": source["commit"], "patches": source.get("patches", [])}
                               for name, source in sources.items()},
                "files": files}
    (target / "sources.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def common_artifacts(python: Path, args: Namespace, run: Any, common: Path, sdks: dict, env: dict,
                     validate_elf: Callable, shmem_environment: Callable, export: Callable) -> None:
    """Build architecture-specific utilities, even on a vendor cache hit."""
    if "arch35" in sdks:
        target = common.parent / "route-sort-headers"
        export("token_permute", target, (_TOKEN_PERMUTE,))
        export("common_headers", target / "shared", ("common/include",))
        shutil.move(target / _TOKEN_PERMUTE, target / "moe_init_routing_v2")
        tiler = common / _TILER
        run.commands(["bash", str(run.root / "sdk/tools/build_qbmm_tiling.sh"), str(tiler)],
                     label="compile-mxfp8-host-tiler", env=env)
        validate_elf(tiler, platform.machine(), run.commands, env)
    for backend, (soc, _) in _CAPABILITY["HOT_REPLICA_BF16_TARGETS"].items():
        if soc not in args.soc_list.split(","):
            continue
        sdk = sdks[backend]
        replica_output = common / f"shmem/lib/{backend}/hot_replica"
        replica_env = shmem_environment(env, common, sdk)
        run.commands([str(python), str(_BUILDER), "--phase", "common",
                      "--npu-arch", str(sdk["npu_arch"]),
                      "--sdk-root", str(Path(sdk["install_root"]) / "shmem"),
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
            selected_env: dict, identifier: str, directory: Path, output: Path, identity: dict,
            validate_elf: Callable) -> dict:
    """Build and load the bridge only on supported targets."""
    replica_target = _CAPABILITY["HOT_REPLICA_BF16_TARGETS"].get(backend)
    if replica_target is not None and replica_target[0] in args.soc_list.split(","):
        with run.commands.scope("HotReplica"):
            replica_output = output / "hot_replica"
            device_root = common / f"shmem/lib/{backend}/hot_replica"
            standard = (directory / "torch/torch_cxx_standard.txt").read_text().strip()
            run.commands(
                [str(python), str(_BUILDER), "--phase", "adapter",
                 "--device-root", str(device_root),
                 "--sdk-root", str(Path(sdk["install_root"]) / "shmem"), "--cxx-standard", standard,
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
        run.commands([str(python), "-c", code, str(_BUILDER.parent), str(planner)],
                     label=f"load-planner-{identifier}", env=selected_env)
        return {replica_target[1]: _CAPABILITY["hot_replica_bf16_paths"](identifier, backend)}
    return {}


def capabilities(backend: str, socs: list[str]) -> dict:
    """Declare the supported communication features."""
    if backend == "arch22" and "ascend910_93" in socs:
        return {"bf16_replica_partials": True, "bf16_pull_runtime_rows": True}
    return {}


def validate_payload(root: Path, info: dict, manifest: ModuleType, variants: list[dict]) -> None:
    """Require the typed tiler on the matching architecture."""
    by_id = {record["id"]: record for record in info["variants"]}
    for variant in variants:
        record = by_id[variant["id"]]
        for key in _CAPABILITY["VARIANT_KEYS"]:
            if variant.get(key) != record.get(key):
                raise ValueError(f"Adapter provenance mismatch: {key}")
        _CAPABILITY["validate"](root, variant, info.get("architectures", {}), manifest.resource_path)
    if "ascend950" in info["soc_list"]:
        tiler = root / _TILER
        if not tiler.is_file() or not tiler.stat().st_size:
            raise RuntimeError(f"Missing native payload file: {_TILER}")
