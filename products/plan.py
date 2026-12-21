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
OPERATORS = HERE.parent / "operators"
SDK = HERE.parent / "sdk/src/hmc_sdk"


def _product(name):
    """Read the component-owned additions to the official CANN and Torch product."""
    with (OPERATORS / name / "product.toml").open("rb") as stream:
        return tomllib.load(stream)


def _source(name, path):
    """Resolve a package-relative path in one component or in shared product adapters."""
    component = OPERATORS / name
    relative = Path(path)
    if relative.parts[:2] == ("scheduler", "_core"):
        return SDK / "core" / relative.name
    if path == "shmem/_comm":
        return SDK / "providers/comm"
    if relative.parts[0] == "ops":
        local = component / "native" / relative.relative_to("ops")
    elif relative.parts[:2] == ("torch", "csrc"):
        local = component / relative
    else:
        local = component / "python" / relative
    candidates = [source for source in (local, HERE / relative) if source.exists()]
    if len(candidates) != 1:
        raise ValueError(f"Expected one owner for {name} input {path}, got {candidates}")
    return candidates[0]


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


def _inputs(root, name, sources, product):
    inputs = set(sources["python"] + sources["torch"] + ["torch/csrc/cached_op_api.h"])
    inputs.difference_update({"__init__.py", "torch/ops.py", "torch/_checks.py"})
    inputs.update(path for path in sources["include_dirs"] if path not in {"ops/runtime", "torch/csrc"})
    inputs.update(product.get("inputs", ()))
    headers = SDK / "include/hmc_sdk/runtime"
    if "runtime_headers" in product:
        for header in product["runtime_headers"]:
            inputs.add("ops/runtime/" + header)
            _copy(root, "ops/runtime/core/" + header, headers / header)
    else:
        inputs.add("ops/runtime")
        _copy(root, "ops/runtime/core", headers)
    for path in sorted(inputs):
        _copy(root, path, _source(name, path))
    if "shmem/ccsrc" in inputs:
        _copy(root, "shmem/ccsrc", SDK / "include/hmc_sdk/comm")
    if "scheduler" in inputs:
        _copy(root, "scheduler/_core", SDK / "core")


def _project(work, names):
    """Assemble shared Python bindings once, then fingerprint every component."""
    root = work / "component"
    root.mkdir()
    exports = {}
    schemas = []
    bindings = ["from ._registration import _load_native"]
    checks = []
    for name in names:
        with (OPERATORS / name / "component.toml").open("rb") as stream:
            manifest = tomllib.load(stream)
        product = _product(name)
        _inputs(root, name, manifest["sources"], product)
        bindings.append(f"from .{product['wrapper']} import ({', '.join(product['symbols'])})")
        if "adapter_check" in product:
            checks.append(Path(product["adapter_check"]).name)
        for item in manifest["exports"]:
            exports[item["public_name"]] = (item["module"], item["symbol"])
        schemas.extend(product["schemas"])
    for filename, source, key, value in (
            ("__init__.py", "exports.py.in", "EXPORTS", exports),
            ("torch/_checks.py", "checks.py.in", "SCHEMAS", schemas)):
        template = (HERE / source).read_text(encoding="utf-8")
        (root / filename).write_text(template.replace(f"{key} = None", f"{key} = {value!r}"), encoding="utf-8")
    (root / "torch/ops.py").write_text("\n".join(bindings) + "\n", encoding="utf-8")
    for check in checks:
        with (root / "torch/_checks.py").open("a", encoding="utf-8") as stream:
            stream.write('    import runpy, pathlib\n')
            stream.write(f'    checks = pathlib.Path(__file__).with_name("{check}")\n')
            stream.write('    runpy.run_path(str(checks))["check_adapter"]()\n')
    components = []
    for name in names:
        shutil.copyfile(OPERATORS / name / "component.toml", root / "component.toml")
        components.append(load_component(root))
    (root / "component.toml").unlink()
    return components


def _host_inputs(plan):
    """Classify host translation units and contribute the locked provider."""

    host = [Path(name).relative_to("ops") for _, name in plan.host_sources]
    api = [path for path in host if path.parent.name == "op_api"]
    products = [_product(component.name) for component in plan.components]
    api.extend(Path(path) for item in products for path in item.get("api_sources", ()))
    headers = [path.with_suffix(".h") for path in api if path.name.startswith("aclnn_")]
    host_dirs = sorted({path.parent.parent for path in headers})
    providers = []
    extra = []
    tiling = [p for p in host if p.name.endswith("_tiling.cpp")]
    for item in products:
        providers.extend(map(Path, item.get("proto_dirs", ())))
        extra.extend(map(Path, item.get("tiling_dirs", ())))
        tiling.extend(map(Path, item.get("tiling_sources", ())))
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
    enabled = any("shmem" in component.requires for component in plan.components)
    lines = ["set(HP_WITH_COMM ON)"] if enabled else []
    for key, paths in _host_inputs(plan).items():
        values = " ".join('"$' + '{HP_MULTICORE_SOURCE_ROOT}/' + str(path) + '"' for path in paths)
        lines.append(f"set({key} {values})")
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
