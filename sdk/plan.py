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
from dataclasses import replace
from pathlib import Path
import re
import shutil
import sys

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from _wire import records
from _build.products import bind_runtime, recipe as _product, requirements
from _build.soc_selection import ARCHITECTURES
from hmc_sdk.build.dispatch import native_dispatch_header
from hmc_sdk import FrameworkVariant, Provider, load_component, resolve

HERE = Path(__file__).resolve().parent
OPERATORS = HERE.parent / "operators"
SDK = HERE.parent / "sdk/src/hmc_sdk"


def _declaration(name):
    with (OPERATORS / name / "component.toml").open("rb") as stream:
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
    candidates = [source for source in (local, HERE / relative, HERE / "adapters" / relative) if source.exists()]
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
    if source.is_symlink():
        raise ValueError(f"Symlink in component: {name}")
    if source.is_dir():
        target.mkdir(exist_ok=True)
        for item in source.iterdir():
            if item.name != "__pycache__" and item != HERE / "scheduler/_core":
                _copy(root, str(Path(name) / item.name), item)
    elif not target.exists():
        shutil.copyfile(source, target)
    elif target.read_bytes() != source.read_bytes():
        raise ValueError(f"Conflicting component file: {name}")


def _project_tasks(root, name):
    """Merge common task writers with local lowering implementations."""
    _copy(root, "tasks", HERE / "tasks")
    for path in (SDK / "providers/compute").glob("*.py"):
        if path.name != "__init__.py":
            _copy(root, "tasks/" + path.name, path)
    local = OPERATORS / name / "python/tasks"
    if local.is_dir():
        _copy(root, "tasks", local)


_NATIVE_MODULES = ("__init__.py", "_core_spec.py", "_loader.py", "_native_manifest.py", "diagnostics", "scheduler",
                   "torch/__init__.py", "torch/_registration.py", "torch/ops.py", "torch/_checks.py")


def _inputs(root, name, manifest, product):
    """Project explicit source files even when they have no enclosing include directory."""
    sources = manifest["sources"]
    inputs = set(sources.get("python", []) + sources.get("torch", []) + ["torch/csrc/cached_op_api.h"])
    if "native" in manifest:
        inputs.update(_NATIVE_MODULES)
    inputs.difference_update({"__init__.py", "torch/ops.py", "torch/_checks.py"})
    inputs.update(path for path in sources.get("include_dirs", ()) if path not in {"ops/runtime", "torch/csrc"})
    inputs.update(manifest.get("runtime_files", ()))
    if "scheduler" in inputs or any(path.startswith("scheduler/") for path in inputs):
        inputs.add("_wire.py")
    for field in ("host", "device", "patches"):
        inputs.update(sources.get(field, ()))
    for program in manifest["programs"]:
        inputs.update(program.get("host_sources", ()))
        inputs.update(program.get("device_sources", ()))
    inputs.update(sources.get("headers", ()))
    headers = SDK / "include/hmc_sdk/runtime"
    if "runtime_headers" in product:
        for header in product["runtime_headers"]:
            inputs.add("ops/runtime/" + header)
            _copy(root, "ops/runtime/core/" + header, headers / header)
    else:
        inputs.add("ops/runtime")
        _copy(root, "ops/runtime/core", headers)
    if "tasks" in inputs:
        inputs.remove("tasks")
        _project_tasks(root, name)
    for path in sorted(inputs):
        _copy(root, path, _source(name, path))
    if "shmem/ccsrc" in inputs:
        _copy(root, "shmem/ccsrc", SDK / "include/hmc_sdk/comm")
    if "scheduler" in inputs:
        _copy(root, "scheduler/_core", SDK / "core")


def _claim(owners, names, component, kind):
    for name in names:
        if not name.isidentifier() or name in owners:
            raise ValueError(f"Invalid or duplicate {kind} {name}: {component}, {owners.get(name)}")
        owners[name] = component


def _claim_resources(manifest, resources, name):
    """Reserve each runtime path before any copied file can shadow it."""
    for path in manifest.get("runtime_files", ()):
        key = Path(path).as_posix()
        if key in resources or key.startswith(("recipes/", "adapters/", "lib/", "host/")) or key in {
                "component.toml", "__init__.py", "build_info.json", "torch/ops.py", "torch/_checks.py"}:
            raise ValueError(f"Conflicting runtime file: {key}")
        resources[key] = name


def _legacy_header(root):
    """Validate private wire constants and emit the C++ compatibility table."""
    definitions = sorted(root.glob("_wire_*.inc"))
    if definitions:
        constants = records(definitions)
        base = (HERE / "ops/runtime/runtime_config.hpp").read_text(encoding="utf-8")
        for key, value in re.findall(r"\b((?:TASK|DYNAMIC)_\w+)\s*=\s*(\d+)", base):
            group = constants[key.partition("_")[0]]
            if key in group or int(value) in group.values():
                raise ValueError(f"Component conflicts with reserved id: {key}")
        header = root / "ops/runtime/component_ids.inc"
        with header.open("x", encoding="utf-8") as stream:
            for path in definitions:
                stream.write(path.read_text(encoding="utf-8") + "\n")


def _project(work, names, targets=tuple(ARCHITECTURES)):
    """Assemble shared Python bindings once, then fingerprint every component."""
    root = work / "component"
    root.mkdir()
    _copy(root, "runtime.py", HERE / "runtime.py")
    exports = {}
    schemas = []
    bindings = ["from ._registration import _load_native"]
    checks = []
    symbols = {"_load_native": "runtime"}
    registrations = {}
    variants = dict.fromkeys(("id", "torch_release", "pta_release", "torch_cxx11_abi", "torch_so", "shmem_so"),
                             "adapter")
    extensions = {}
    resources = {}
    reserved = {"MegaKernelDiagnostics", "prepare_mega_kernel_diagnostics", "validate_mega_kernel_diagnostic_contract",
                "EXPORTS", "__all__", "__getattr__", "import_module", "Any"}
    comm = set()
    for name in names:
        manifest = _declaration(name)
        product = _product(name)
        _claim_resources(manifest, resources, name)
        _claim(symbols, product["symbols"], name, "wrapper symbol")
        _claim(registrations, product["schemas"], name, "schema")
        _claim(variants, product.get("variant_keys", ()), name, "adapter key")
        if not product["wrapper"].isidentifier():
            raise ValueError(f"Invalid wrapper for {name}")
        if "torch_extension" in product:
            extension = product["torch_extension"]
            if extension in extensions:
                raise ValueError(f"Duplicate Torch extension: {extension}")
            extensions[extension] = name
        _inputs(root, name, manifest, product)
        if "shmem" in requirements(manifest, targets):
            comm.add(name)
            for source in sorted((HERE / "shmem").glob("*.py")):
                _copy(root, "shmem/" + source.name, source)
            _copy(root, "shmem/_comm", SDK / "providers/comm")
            for source in ("_automatic.py", "_collective.py", "_device.py"):
                _copy(root, source, HERE / source)
        bindings.append(f"from .{product['wrapper']} import ({', '.join(product['symbols'])})")
        if "adapter_check" in product:
            checks.append(Path(product["adapter_check"]).name)
        for item in manifest["exports"]:
            if item["public_name"] in exports or item["public_name"] in reserved:
                raise ValueError(f"Duplicate public export: {item['public_name']}")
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
    bind_runtime(root, map(_declaration, names))
    _legacy_header(root)
    return _snapshots(root, names, comm)


def _runtime_modules(root, communication, inline):
    """Include only runtime modules implied by the selected binding and providers."""
    yield root / "runtime.py"
    if (root / "_wire.py").exists():
        yield root / "_wire.py"
    if inline:
        for key in _NATIVE_MODULES:
            source = root / key
            if source.is_dir():
                yield from source.rglob("*.py")
            else:
                yield source
    if communication:
        yield from (root / "shmem").rglob("*.py")
        for filename in ("_automatic.py", "_collective.py", "_device.py"):
            yield root / filename


def _snapshots(root, names, comm):
    """Include build-only hooks in the fingerprint without shipping them to users."""
    components = []
    for name in names:
        shutil.copyfile(OPERATORS / name / "component.toml", root / "component.toml")
        component = load_component(root)
        if component.name != name:
            raise ValueError(f"Component name mismatch: {component.name} vs {name}")
        hashes = dict(component.file_hashes)
        runtime = set(component.runtime_files)
        for path in _runtime_modules(root, name in comm, "native" in _declaration(name)):
            key = path.relative_to(root).as_posix()
            runtime.add(key)
            hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        recipe = OPERATORS / name / "product.toml"
        if not recipe.exists():
            recipe = OPERATORS / name / "component.toml"
        recipe_path = f"recipes/{name}/{recipe.name}"
        _copy(root, recipe_path, recipe)
        hashes[recipe_path] = hashlib.sha256(recipe.read_bytes()).hexdigest()
        inputs = [recipe_path]
        if recipe.name == "component.toml":
            # Account for the SDK headers implicitly supplied to simple native projects.
            for path in [root / "torch/csrc/cached_op_api.h", *(root / "ops/runtime").rglob("*")]:
                if path.is_file():
                    key = path.relative_to(root).as_posix()
                    hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
                    inputs.append(key)
        hook = _product(name).get("build_hook")
        if hook:
            source = OPERATORS / name / hook
            if not source.resolve().is_relative_to((OPERATORS / name).resolve()) or source.suffix != ".py":
                raise ValueError(f"Invalid build hook: {hook}")
            staged = f"recipes/{name}/{hook}"
            _copy(root, staged, source)
            hashes[staged] = hashlib.sha256(source.read_bytes()).hexdigest()
            inputs.append(staged)
        components.append(replace(component, runtime_files=tuple(sorted(runtime)),
                                  build_inputs=tuple(sorted(inputs)),
                                  file_hashes=tuple(sorted(hashes.items()))))
    (root / "component.toml").unlink()
    return components


def _host_inputs(plan):
    """Classify host translation units and contribute the locked provider."""

    host = [Path(name).relative_to("ops") for _, name in plan.host_sources]
    api = [path for path in host if path.parent.name == "op_api"]
    products = list(map(_product, (component.name for component in plan.components)))
    for product in products:
        api.extend(map(Path, product.get("api_sources", ())))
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


def _target_options(plan, lines):
    """Emit independent kernel and provider choices for each CANN invocation."""
    inventory = {program["host_entry"] for component in plan.components
                 for program in _declaration(component.name)["programs"]}
    for target in plan.targets:
        soc = ARCHITECTURES[target.target]["compile_soc"]
        enabled = [p.host_entry for c in plan.components for p in c.programs if target.target in p.targets]
        excluded = sorted(inventory.difference(enabled))
        comm = any(item.name == "shmem" for item in target.providers)
        lines.extend([f'if(ASCEND_COMPUTE_UNIT STREQUAL "{soc}")',
                      "  set(HP_KERNEL_TYPES " + " ".join(enabled) + ")",
                      "  set(HP_EXCLUDED_TYPES " + " ".join(excluded) + ")",
                      "  set(HP_WITH_COMM " + ("ON" if comm else "OFF") + ")", "endif()"])


def _torch_sources(plan, root, lines):
    """Validate and append all contributions to the common Torch adapter."""
    lines.append('set(HP_COMPONENT_DIR "${CMAKE_CURRENT_LIST_DIR}/component")')
    extensions = [item["torch_extension"] for item in map(_product, (c.name for c in plan.components))
                  if "torch_extension" in item]
    for extension in extensions:
        if (Path(extension).is_absolute() or ".." in Path(extension).parts
                or not (root / extension).is_file() or not (root / extension).resolve().is_relative_to(root.resolve())):
            raise ValueError(f"Invalid Torch extension: {extension}")
        lines.append('list(APPEND HP_TORCH_EXTENSIONS "${HP_COMPONENT_DIR}/' + extension + '")')
    torch = ['"${HP_COMPONENT_DIR}/' + path + '"' for component in plan.components
             for path in component.sources.torch]
    lines.append("set(HP_TORCH_SOURCES " + " ".join(torch) + ")")


def _generate(plan, root):
    """Translate the validated closure into CANN and Torch source lists."""
    lines = []
    _target_options(plan, lines)
    for item in plan.components:
        for path in _product(item.name).get("device_includes", ()):
            if not path or Path(path).is_absolute() or ".." in Path(path).parts:
                raise ValueError(f"Invalid device include: {path}")
            lines.append('list(APPEND HP_DEVICE_INCLUDES "-I${HP_MULTICORE_SOURCE_ROOT}/' + path + '")')
    for key, paths in _host_inputs(plan).items():
        values = " ".join('"$' + '{HP_MULTICORE_SOURCE_ROOT}/' + str(path) + '"' for path in paths)
        lines.append(f"set({key} {values})")
    for program in (item for component in plan.components for item in component.programs):
        source, = program.device_sources
        kernel = Path(source).relative_to("ops")
        if program.tasks:
            header = root / "ops" / kernel.parent / f"{program.host_entry}_dispatch.h"
            with header.open("x", encoding="utf-8") as output:
                output.write(native_dispatch_header(program))
        lines.append(f"set(HP_KERNEL_DIR_{program.host_entry} {kernel.parent})")
        lines.append(f"set(HP_KERNEL_FILE_{program.host_entry} {kernel.name})")
    _torch_sources(plan, root, lines)
    (root.parent / "selected.cmake").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Resolve before fetching providers or running a compiler."""
    work = Path(sys.argv[1])
    request = json.loads(sys.argv[2])
    root = work / "component"
    components = _project(work, request["components"], request["targets"])
    providers = []
    for name, pin in request["pins"].items():
        identity = json.dumps(pin, sort_keys=True).encode()
        providers.append(Provider(name, pin["commit"], hashlib.sha256(identity).hexdigest(),
                                  tuple(pin.get("architectures", ARCHITECTURES)),
                                  tuple(pin.get("spec", {}).get("overlay", ()))))
    variants = [FrameworkVariant(**item) for item in request["variants"]]
    plan = resolve(components, request["targets"], lock=providers, variants=variants,
                   toolchain=request["toolchain"])
    _generate(plan, root)
    (work / "plan.json").write_text(plan.to_json(), encoding="utf-8")


if __name__ == "__main__":
    main()
