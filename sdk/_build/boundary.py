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
"""Check the component-facing runtime API before compiling native sources."""

import ast
from importlib.util import resolve_name
from pathlib import Path
import re

_ROOT = Path(__file__).resolve().parents[1]
_PRIVATE = re.compile(
    r"(?:^|[/\\])(sdk|hmc_sdk|providers|_build|_core)(?:[/\\]|$)|shmem/ccsrc|ops/runtime|runtime/core")


def _exports(path):
    """Read literal export declarations without executing the runtime or importing Torch."""
    result = set()
    for node in ast.parse((_ROOT / path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            declared = node.targets[0].id in {"_EXPORTS", "_OPTIONAL", "__all__"}
            if declared and isinstance(node.value, (ast.Dict, ast.List)):
                result.update(ast.literal_eval(node.value))
    return result


def _surface(product, communication):
    """Return just the symbols selected by the component."""
    public = {
        "": {"runtime", "diagnostics", "scheduler", "torch"},
        "runtime": _exports("runtime.py"),
        "scheduler": _exports("scheduler/__init__.py"),
        "diagnostics": _exports("diagnostics/__init__.py"),
        "torch": {"ops"},
        "torch.ops": set(product["symbols"]),
    }
    capabilities = product.get("capabilities", ())
    if "typed_tiling" in capabilities:
        public[""].add("tasks")
        public["tasks"] = _exports("tasks/__init__.py")
    if "module" not in capabilities:
        public["runtime"].difference_update({"MulticoreModule", "RuntimeOwner"})
    if "parameter_precision" not in capabilities:
        public["runtime"].discard("preserve_fp32_parameters")
    if communication:
        public[""].add("shmem")
        public["shmem"] = _exports("shmem/__init__.py") | {"runtime"}
        public["shmem.runtime"] = _exports("shmem/runtime.py")
    else:
        public["runtime"].discard("device_ub_bytes")
    return public


def _dynamic_module(argument, package, constants):
    """Resolve static module names and allow component-local backend selection."""
    if isinstance(argument, ast.Name) and argument.id in constants:
        return resolve_name(constants[argument.id], package)
    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
        return resolve_name(argument.value, package)
    if isinstance(argument, ast.JoinedStr) and len(argument.values) >= 2:
        prefix, separator = argument.values[:2]
        if (isinstance(prefix, ast.FormattedValue) and getattr(prefix.value, "id", "") == "__name__"
                and getattr(separator, "value", None) == "."):
            return None
    raise ValueError(f"Undeclared dynamic dependency at {package}:{argument.lineno}")


def _literal_import_names(tree):
    """Only bind unambiguous string constants, irrespective of AST traversal order."""
    values = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            if isinstance(target, ast.Name):
                value = node.value.value if isinstance(node.value, ast.Constant) else None
                values[target.id] = value if target.id not in values else None
    return {key: value for key, value in values.items() if isinstance(value, str)}


def _references(tree, package):
    """Resolve relative references and literal dynamic imports."""
    dynamic = {"import_module", "__import__"}
    constants = _literal_import_names(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                yield node.lineno, item.name, ""
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for item in node.names:
                if module == "importlib" and item.name == "import_module":
                    dynamic.add(item.asname or item.name)
                yield node.lineno, module, item.name
        elif isinstance(node, ast.Call) and node.args:
            function = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if function in dynamic:
                module = _dynamic_module(node.args[0], package, constants)
                if module:
                    yield node.lineno, module, ""


def _python_modules(paths):
    """Map deployed files to import names, independently of checkout contents."""
    modules = set()
    for path in paths:
        if path.suffix == ".py":
            module = path.parent if path.name == "__init__.py" else path.with_suffix("")
            modules.add(".".join(module.parts))
    return modules


def _bindings(project, declaration, product):
    """Require every Python entry point to be part of this component's wheel."""
    root = project / "python"
    files = set()
    for key in declaration["sources"].get("python", ()):
        path = root / key
        if path.is_dir():
            files.update(child.relative_to(root) for child in path.rglob("*.py"))
        elif path.is_file():
            files.add(Path(key))
    modules = _python_modules(files)
    entries = ["torch." + product["wrapper"], *(item["module"] for item in declaration["exports"])]
    for module in entries:
        if module not in modules:
            raise ValueError(f"Undeclared Python entry for {project.name}: {module}")
    if "adapter_check" in product:
        check = Path(product["adapter_check"])
        if check.parent != Path("torch") or check not in files or check.suffix != ".py":
            raise ValueError(f"Invalid adapter_check for {project.name}: {check}")
    return modules


def _module_aliases(tree, surface, package):
    """Resolve the local names of publicly imported modules."""
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name.split(".")[0] == "hyper_multicore":
                    aliases[item.asname or "hyper_multicore"] = item.name.partition(".")[2] if item.asname else ""
        elif isinstance(node, ast.ImportFrom):
            source = resolve_name("." * node.level + (node.module or ""), package)
            if source.partition(".")[0] != "hyper_multicore":
                continue
            for item in node.names:
                module = (source + "." + item.name).partition(".")[2]
                if module in surface:
                    aliases[item.asname or item.name] = module
    return _propagate_aliases(tree, aliases)


def _propagate_aliases(tree, aliases):
    """Follow direct assignments, including aliases used inside nested scopes."""
    assignments = [node for node in ast.walk(tree) if isinstance(node, (ast.Assign, ast.AnnAssign))]
    while True:
        previous = len(aliases)
        for node in assignments:
            if not isinstance(node.value, ast.Name) or node.value.id not in aliases:
                continue
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name):
                    aliases.setdefault(target.id, aliases[node.value.id])
        if len(aliases) == previous:
            return aliases


def _check_aliases(tree, surface, path, package):
    """Check attribute access through module aliases, including imports of the package root."""
    aliases = _module_aliases(tree, surface, package)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        if "MulticoreModule" in surface.get("runtime", ()) and node.attr in {
                "_resource_group", "_resource_member_token", "_resource_closed", "_resource_finalizer",
                "_get_execution_resources", "_reject_execution_binding", "_RESOURCE_MANAGER"}:
            raise ValueError(f"Private SDK resource access at {path}:{node.lineno}: {node.attr}")
        attributes = []
        base = node
        while isinstance(base, ast.Attribute):
            attributes.append(base.attr)
            base = base.value
        if not isinstance(base, ast.Name) or base.id not in aliases:
            continue
        name = aliases[base.id]
        for attribute in reversed(attributes):
            if name not in surface:
                break
            if attribute not in surface[name]:
                raise ValueError(f"Undeclared or private dependency at {path}:{node.lineno}: {name}.{attribute}")
            name = ".".join(filter(None, (name, attribute)))


def _is_submodule(root, name):
    """A present but unshipped submodule must not be mistaken for a package attribute."""
    path = root.joinpath(*name.split("."))
    return path.with_suffix(".py").is_file() or (path / "__init__.py").is_file()


def _check_imports(root, path, surface, modules, *, build=False):
    """Enforce ownership of imported names."""
    package = ".".join(("hyper_multicore", *path.relative_to(root).parent.parts))
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    _check_aliases(tree, surface, path, package)
    for line, module, symbol in _references(tree, package):
        prefix, _, name = module.partition(".")
        if build and module == "hmc_sdk.build.context" and symbol in {"NativeBuildContext", "CommunicationTarget"}:
            continue
        if prefix == "hyper_multicore":
            child = ".".join(filter(None, (name, symbol)))
            if child in modules or (name in modules and not _is_submodule(root, child)):
                continue
            if name in surface and (not symbol or symbol in surface[name]):
                continue
        elif prefix not in {"hmc_sdk", "sdk", "operators", "_build", "_native_manifest", "_wire"}:
            continue
        raise ValueError(f"Undeclared or private dependency at {path}:{line}: {module} {symbol}")


def validate_project(project: Path, declaration: dict, product: dict, communication: bool) -> None:
    """A project may import its own helpers and explicitly available public SDK APIs."""
    if "build_hook" in product and product.get("build_api") != "1":
        raise ValueError(f"Unsupported build_api for {project.name}")
    surface = _surface(product, communication)
    modules = _bindings(project, declaration, product)
    for path in (project / "python").rglob("*.py"):
        _check_imports(project / "python", path, surface, modules)
    hooks = list(product.get("build_inputs", ()))
    if "build_hook" in product:
        hooks.append(product["build_hook"])
    build_modules = _python_modules(map(Path, hooks))
    for hook in hooks:
        _check_imports(project, project / hook, {}, build_modules, build=True)
    for paths in declaration["sources"].values():
        for value in paths:
            if _PRIVATE.search(value):
                raise ValueError(f"Private SDK source in {project}: {value}")
    _check_mounts(project, product)
    _check_paths(project, communication, product)


def _check_mounts(project, product):
    """Check local resource ownership and reject private output locations."""
    for mount in product.get("mounts", ()):
        for directory in mount["into"]:
            if _PRIVATE.search(directory) or ".." in Path(directory).parts or Path(directory).is_absolute():
                raise ValueError(f"Invalid mount destination: {directory}")
        if mount["asset"].startswith("local:"):
            relative = Path(mount["asset"][6:])
            origin = project / "native" / relative
            if not origin.exists() or not origin.resolve().is_relative_to((project / "native").resolve()):
                raise ValueError(f"Unknown local asset: {relative}")


def _relative_header(project, path, name, product):
    """A missing quoted include can fall through to -I<owner>/../<other>."""
    base = project / path.relative_to(project).parts[0]
    header = (path.parent / name).resolve()
    if not header.is_relative_to(base.resolve()):
        return False
    if header.is_file():
        return True
    # A local tree may itself be mounted next to a provider at assembly time.
    roots = [path.parent]
    mounts = product.get("mounts", ())
    for mount in mounts:
        if mount["asset"].startswith("local:"):
            origin = base / mount["asset"][6:]
            if path.is_relative_to(origin):
                roots.extend(base / dest / path.parent.relative_to(origin) for dest in mount["into"])
    return any((root / name).resolve().is_relative_to((base / dest).resolve())
               for root in roots for mount in mounts for dest in mount["into"])


def _check_paths(project, communication, product):
    """Reject references to the internal SDK tree in build files and includes."""
    for path in project.rglob("*"):
        if path.suffix in {".py", ".cmake", ".sh", ".toml"}:
            source = path.read_text(encoding="utf-8")
            if re.search(
                r"(?:^|[/'\"\s])(?:sdk/|providers/|shmem/ccsrc/|hmc_sdk/|_build/)", source):
                raise ValueError(f"Private SDK path in component: {path}")
        if path.suffix in {".h", ".hpp", ".cpp", ".asc", ".cuh", ".inl", ".inc"}:
            for name in re.findall(r'^\s*#\s*include\s*[<"]([^">]+)', path.read_text(encoding="utf-8"), re.M):
                if Path(name).is_absolute() or (".." in Path(name).parts and
                                               not _relative_header(project, path, name, product)):
                    raise ValueError(f"Include escapes component in {path}: {name}")
                if not communication and (name == "shmem.h" or name.startswith(
                        ("shmem/", "hmc_sdk/comm/", "data_plane/", "aclshmem"))):
                    raise ValueError(f"Undeclared shmem include in {path}: {name}")
                if _PRIVATE.search(name) and (not name.startswith("hmc_sdk/") or ".." in Path(name).parts):
                    raise ValueError(f"Private SDK include in {path}: {name}")
