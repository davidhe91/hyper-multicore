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
"""Compose repository products without importing the training package."""

import hashlib
import json
from pathlib import Path
import shutil
import sys

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from hmc_sdk import FrameworkVariant, Provider, load_component, resolve

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "hyper_multicore"


_WRAPPERS = {
    "mega_moe": ("from .moe import ("
                 "moe_token_permute_out, moe_token_permute_from_mapping_out, "
                 "mega_moe_unpermute_grad_out, mega_moe, "
                 "mega_moe_grad, mega_moe_with_diagnostic_buffer, "
                 "mega_moe_grad_with_diagnostic_buffer, moe_token_permute_grad, "
                 "zero_empty_expert_gradients, route_offsets, "
                 "prepare_route, bounded_route, "
                 "bounded_indexed_route, mx_route_buffers, "
                 "mx_shared_forward_buffers, mx_push_forward_buffers, "
                 "mx_push_backward_buffers, bf16_forward_buffers, "
                 "bf16_backward_buffers, "
                 ")"),
    "mega_gate": "from .gate import _mega_gate_route, _mega_gate_route_grad",
    "mega_mhc": ("from .mhc import (cann_mhc_pre_sinkhorn, cann_mhc_pre_sinkhorn_with_cache, "
                 "hyper_mega_mhc, hyper_mega_mhc_grad)"),
}
_SCHEMAS = {
    "mega_moe": ("mega_moe", "mega_moe_grad", "mega_moe_transport_version"),
    "mega_gate": ("mega_gate_route", "mega_gate_route_out", "mega_gate_route_grad"),
    "mega_mhc": ("cann_mhc_pre_sinkhorn", "mega_mhc", "mega_mhc_grad"),
}


def _copy(root, name, source):
    """Reject out-of-tree inputs and ambiguous ownership of a staged file."""
    target = root / name
    if (not target.resolve().is_relative_to(root.resolve()) or ".." in Path(name).parts
            or not source.resolve().is_relative_to(HERE.parent)):
        raise ValueError(f"Invalid component input: {name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target, symlinks=True, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
    elif not target.exists():
        shutil.copyfile(source, target)
    elif target.read_bytes() != source.read_bytes():
        raise ValueError(f"Conflicting component file: {name}")


def _inputs(root, name, sources):
    inputs = set(sources["python"] + sources["torch"] + ["torch/csrc/cached_op_api.h"])
    inputs.difference_update({"__init__.py", "torch/ops.py", "torch/_checks.py"})
    inputs.update(path for path in sources["include_dirs"] if path not in {"ops/runtime", "torch/csrc"})
    if name == "mega_gate":
        inputs.update(f"ops/runtime/{header}" for header in (
            "aiv_pipeline_worker.h", "cycle_trace_recorder.h", "task_tensor_dump.h",
            "runtime_config.hpp", "runtime_storage_bounds.h"))
    else:
        inputs.add("ops/runtime")
    core = HERE.parent / "sdk/src/hmc_sdk/core"
    headers = core.parent / "include/hmc_sdk/runtime"
    if name == "mega_gate":
        for header in sorted(path for path in inputs if path.startswith("ops/runtime/")):
            _copy(root, "ops/runtime/core/" + Path(header).name, headers / Path(header).name)
    else:
        _copy(root, "ops/runtime/core", headers)
    if name == "mega_moe":
        inputs.add("torch/csrc/mxfp8_byte_tensor_list.h")
    for path in sorted(inputs):
        source = core / Path(path).name if Path(path).parent == Path("scheduler/_core") else SOURCE / path
        if path == "shmem/_comm":
            source = HERE.parent / "sdk/src/hmc_sdk/providers/comm"
        if path == "torch/_moe_checks.py":
            source = SOURCE / "torch/_checks.py"
        _copy(root, path, source)
    if "scheduler" in inputs:
        shutil.copytree(core, root / "scheduler/_core", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))


def _project(work, names):
    """Assemble shared Python bindings once, then fingerprint every component."""
    root = work / "component"
    root.mkdir()
    exports = {}
    schemas = []
    for name in names:
        with (HERE / name / "component.toml").open("rb") as stream:
            manifest = tomllib.load(stream)
        _inputs(root, name, manifest["sources"])
        for item in manifest["exports"]:
            exports[item["public_name"]] = (item["module"], item["symbol"])
        schemas.extend(_SCHEMAS[name])
    for filename, source, key, value in (
            ("__init__.py", "exports.py.in", "EXPORTS", exports),
            ("torch/_checks.py", "checks.py.in", "SCHEMAS", schemas)):
        template = (HERE / source).read_text(encoding="utf-8")
        (root / filename).write_text(template.replace(f"{key} = None", f"{key} = {value!r}"), encoding="utf-8")
    bindings = ["from ._registration import _load_native", *(_WRAPPERS[name] for name in names)]
    (root / "torch/ops.py").write_text("\n".join(bindings) + "\n", encoding="utf-8")
    if "mega_moe" in names:
        with (root / "torch/_checks.py").open("a", encoding="utf-8") as stream:
            stream.write('    import runpy, pathlib\n')
            stream.write('    checks = pathlib.Path(__file__).with_name("_moe_checks.py")\n')
            stream.write('    runpy.run_path(str(checks))["check_adapter"]()\n')
    components = []
    for name in names:
        shutil.copyfile(HERE / name / "component.toml", root / "component.toml")
        components.append(load_component(root))
    (root / "component.toml").unlink()
    return components


def _host_inputs(plan):
    """Classify host translation units and contribute the locked provider."""

    host = [Path(name).relative_to("ops") for _, name in plan.host_sources]
    api = [path for path in host if path.parent.name == "op_api"]
    names = {component.name for component in plan.components}
    if "mega_gate" in names:
        api.append(Path("hyper_mega_gate_grad/op_host/op_api/linear_index/linear_index.cpp"))
    headers = [path.with_suffix(".h") for path in api if path.name.startswith("aclnn_")]
    host_dirs = sorted({path.parent.parent for path in headers})
    providers = []
    extra = []
    tiling = [p for p in host if p.name.endswith("_tiling.cpp")]
    if "mega_mhc" in names:
        forward = Path("hyper_mega_mhc/op_host/mhc_pre_sinkhorn_tiling")
        backward = Path("hyper_mega_mhc_grad/op_host/mhc_pre_sinkhorn_backward_tiling")
        providers.append(Path("ops_transformer_common"))
        extra.extend((forward, backward, Path("hyper_mega_mhc_grad/op_kernel")))
        tiling.extend((forward / "mhc_pre_sinkhorn_tiling.cpp", forward / "mhc_pre_sinkhorn_tiling_arch35.cpp",
                       backward / "arch22/mhc_pre_sinkhorn_backward_arch22_tiling.cpp"))
    return {
        "HP_API_DIRS": [path / "op_api" for path in host_dirs],
        "HP_PROTO_DIRS": host_dirs + providers,
        "HP_TILING_DIRS": host_dirs + providers + extra,
        "OP_SCHEMA_SOURCES": [p for p in host if p.name.endswith(("_def.cpp", "_infershape.cpp"))],
        "OP_TILING_SOURCES": tiling,
        "ACLNN_SOURCES": api,
        "HP_ACLNN_HEADERS": headers,
    }


def _generate(plan, root):
    """Translate the validated closure into CANN and Torch source lists."""
    enabled = any(component.name == "mega_moe" for component in plan.components)
    lines = ["set(HP_WITH_COMM ON)"] if enabled else []
    for key, paths in _host_inputs(plan).items():
        values = " ".join('"$' + '{HP_MULTICORE_SOURCE_ROOT}/' + str(path) + '"' for path in paths)
        lines.append(f"set({key} {values})")
    if enabled:
        for directory in ("hyper_mega_moe_mxfp8", "hyper_mega_moe_mxfp8_grad"):
            lines.append('list(APPEND HP_TILING_DIRS "${HP_MULTICORE_SOURCE_ROOT}/' + directory + '/op_host")')
    lines.append("set(HP_KERNEL_TYPES " + " ".join(plan.host_entries) + ")")
    for program in (item for component in plan.components for item in component.programs):
        source, = program.device_sources
        kernel = Path(source).relative_to("ops")
        if program.targets == ("arch35",):
            lines.append(f"set(HP_ARCH35_{program.host_entry} ON)")
        lines.append(f"set(HP_KERNEL_DIR_{program.host_entry} {kernel.parent})")
        lines.append(f"set(HP_KERNEL_FILE_{program.host_entry} {kernel.name})")
    lines.append('set(HP_COMPONENT_DIR "${CMAKE_CURRENT_LIST_DIR}/component")')
    torch = ['"${HP_COMPONENT_DIR}/' + path + '"' for component in plan.components
             for path in component.sources.torch]
    lines.append("set(HP_TORCH_SOURCES " + " ".join(torch) + ")")
    (root.parent / "selected.cmake").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Resolve before fetching providers or running a compiler."""
    work = Path(sys.argv[1])
    request = json.loads(sys.argv[2])
    root = work / "component"
    components = _project(work, request["components"])
    providers = []
    for name, pin in request["pins"].items():
        identity = json.dumps(pin, sort_keys=True).encode()
        providers.append(Provider(name, pin["commit"], hashlib.sha256(identity).hexdigest(), ("arch22", "arch35")))
    variants = [FrameworkVariant(**item) for item in request["variants"]]
    plan = resolve(components, request["targets"], lock=providers, variants=variants,
                   toolchain=request["toolchain"])
    _generate(plan, root)
    (work / "plan.json").write_text(plan.to_json(), encoding="utf-8")


if __name__ == "__main__":
    main()
