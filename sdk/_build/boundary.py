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
import json
from importlib.util import resolve_name
from pathlib import Path
import re

from hmc_sdk.contract.component import ComponentSpec

from .products import requirements

_ROOT = Path(__file__).resolve().parents[1] / "runtime/python"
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


def _implementation(product, communication):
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


def runtime_surface(
    product: dict, communication: bool, targets: list[str] | tuple[str, ...] = (),
) -> dict[str, set[str]]:
    """The versioned contract and implementation must agree before analyzing any client."""
    api = json.loads((_ROOT.parents[1] / "docs/api.json").read_text(encoding="utf-8"))
    if api["version"] != 1 or set(targets).difference(api["targets"]):
        raise ValueError("Unsupported SDK API version or target")
    enabled = {"base", *product.get("capabilities", ())}
    if communication:
        enabled.add("shmem")
    public = {"torch.ops": set(product["symbols"])}
    for capability in enabled:
        if capability not in api["runtime"]:
            raise ValueError(f"Unknown runtime capability: {capability}")
        for module, symbols in api["runtime"][capability].items():
            key = module.removeprefix("hyper_multicore").lstrip(".")
            public.setdefault(key, set()).update(symbols)
    if public != _implementation(product, communication):
        raise ValueError("Runtime exports differ from the SDK API contract")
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


def _import_result(node, module, function):
    """The built-in importer returns the root unless a non-empty fromlist was requested."""
    if function == "import_module":
        return module
    names = node.args[3] if len(node.args) > 3 else next((k.value for k in node.keywords if k.arg == "fromlist"), None)
    if names is None:
        return module.split(".")[0]
    try:
        return module if ast.literal_eval(names) else module.split(".")[0]
    except (ValueError, TypeError) as error:
        raise ValueError(f"Undeclared dynamic dependency at line {node.lineno}") from error


def _references(tree, package, calls):
    """Resolve relative references and literal dynamic imports."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                yield node.lineno, item.name, ""
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for item in node.names:
                yield node.lineno, module, item.name
        elif calls.get(node):
            yield node.lineno, calls[node][0], ""


def _python_modules(paths):
    """Map deployed files to import names, independently of checkout contents."""
    modules = {}
    for path in paths:
        if path.suffix == ".py":
            module = path.parent if path.name == "__init__.py" else path.with_suffix("")
            name = ".".join(module.parts)
            if name in modules:
                raise ValueError(f"Duplicate Python module: {name}")
            modules[name] = path
    return modules


def _bindings(project, deployment, declaration, product):
    """Validate entries against precisely the frozen deployment files."""
    if not product["symbols"]:
        raise ValueError(f"Missing wrapper symbols for {project.name}")
    files = set(map(Path, deployment))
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


def _defined_names(tree):
    """Track direct top-level bindings in execution order, without running the module."""
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(item.asname or item.name.split(".")[0] for item in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(target.id for target in targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.Delete):
            names.difference_update(item.id for item in ast.walk(node)
                                    if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Del))
    return names


def _check_entries(declaration, product, symbols):
    """Validate the generated imports and the runpy adapter lookup without executing the client."""
    entries = [(item["module"], item["symbol"]) for item in declaration["exports"]]
    entries.extend(("torch." + product["wrapper"], symbol) for symbol in product["symbols"])
    if "adapter_check" in product:
        entries.append(("torch." + Path(product["adapter_check"]).stem, "check_adapter"))
    for module, symbol in entries:
        if symbol not in symbols.get(module, ()):
            raise ValueError(f"Missing Python symbol: {module}.{symbol}")


_IMPORTERS = {"importlib.import_module": "import_module", "builtins.__import__": "__import__"}


def _imports(tree, package):
    """Record fully qualified origins, including local re-exports."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                name = item.name.partition(".")[0]
                yield item.asname or name, item.name if item.asname else name
        elif isinstance(node, ast.ImportFrom):
            source = resolve_name("." * node.level + (node.module or ""), package)
            for item in node.names:
                yield item.asname or item.name, f"{source}.{item.name}"


def _member(node):
    """Read ordinary attributes and their literal getattr equivalent."""
    if isinstance(node, ast.Attribute):
        return node.value, node.attr
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "getattr" and len(node.args) >= 2:
        return node.args[0], getattr(node.args[1], "value", None)
    return None, None


def _return_values(function):
    """Collect returns from one function body, excluding nested scopes."""
    nodes = list(function.body)
    while nodes:
        node = nodes.pop()
        if isinstance(node, ast.Return):
            yield node.value
        elif not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nodes.extend(ast.iter_child_nodes(node))


def _opaque_inputs(node, consumers):
    """Identify SDK module uses whose receiver cannot be checked as a local alias."""
    if isinstance(node, ast.Call):
        callee = getattr(node.func, "id", None)
        if callee not in consumers:
            yield from node.args
            yield from (keyword.value for keyword in node.keywords)
    elif isinstance(node, ast.arguments):
        yield from node.defaults
        yield from node.kw_defaults
    elif isinstance(node, ast.ClassDef):
        for method in node.body:
            if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield from _return_values(method)
    elif isinstance(node, (ast.List, ast.Tuple, ast.Set)) and not isinstance(getattr(node, "ctx", None), ast.Store):
        yield from node.elts
    elif isinstance(node, ast.Dict):
        yield from node.values
    elif isinstance(node, (ast.Assign, ast.AnnAssign)):
        targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
        if any(not isinstance(target, ast.Name) for target in targets):
            yield node.value


class _ModuleReferences:
    """Propagate module and importer identities through the selected component graph."""

    def __init__(self, root: Path, path: Path, tree: ast.Module) -> None:
        """Index a single selected source without importing the client."""
        self.path = root / path
        self.package = ".".join(("hyper_multicore", *path.parent.parts))
        self.tree = tree
        self.constants = _literal_import_names(tree)
        self.imports = list(_imports(tree, self.package))
        self.aliases = {"__import__": {"builtins.__import__"}}
        self.calls = {}
        self.nodes = list(ast.walk(tree))
        self.functions = [(node.name, tuple(_return_values(node))) for node in self.nodes
                          if isinstance(node, ast.FunctionDef)]
        self.functions.extend((node.targets[0].id, (node.value.body,)) for node in self.nodes
                              if isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda)
                              and isinstance(node.targets[0], ast.Name))

    def origins(self, node: ast.AST | None, index: dict[str, set[str]]) -> set[str] | tuple[str, ...]:
        """Return only known module or importer handles. A call result is not a module by default."""
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id, ())
        if node in self.calls:
            return (self.calls[node][1],)
        if isinstance(node, ast.IfExp):
            return {*self.origins(node.body, index), *self.origins(node.orelse, index)}
        base, attr = _member(node)
        if base is None and isinstance(node, ast.Call):
            return {ref for name in self.origins(node.func, index) for ref in index.get(name + "()", ())}
        if base is None:
            return ()
        return {ref for name in self.origins(base, index) for ref in index.get(f"{name}.{attr}", ())}

    def _import_call(self, node, index):
        for origin in self.origins(node.func, index):
            if origin not in _IMPORTERS:
                continue
            argument = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "name"), None)
            if argument:
                module = _dynamic_module(argument, self.package, self.constants)
                if module:
                    self.calls[node] = (module, _import_result(node, module, _IMPORTERS[origin]))

    def propagate(self, index: dict[str, set[str]], module: str) -> bool:
        """Add known identities monotonically, including cyclic explicit re-exports."""
        for local, origin in self.imports:
            if origin in index:
                self.aliases.setdefault(local, set()).update(index[origin])
        for node in self.nodes:
            if isinstance(node, ast.Call):
                self._import_call(node, index)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                origins = self.origins(node.value, index)
                if origins:
                    for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                        if isinstance(target, ast.Name):
                            self.aliases.setdefault(target.id, set()).update(origins)
        changed = self._propagate_returns(index, module)
        for name, values in self.aliases.items():
            entry = index.setdefault(f"{module}.{name}", set())
            if not values.issubset(entry):
                entry.update(values)
                changed = True
        return changed

    def _propagate_returns(self, index, module):
        """Track module handles returned by component functions across re-exports."""
        changed = False
        # A function and its return value are distinct handles. Keep both in
        # the fixed point so aliases, re-exports and chained calls work alike.
        for name, expressions in self.functions:
            values = {ref for expr in expressions for ref in self.origins(expr, index)}
            if values:
                handle = f"{module}.{name}"
                self.aliases.setdefault(name, set()).add(handle)
                returns = index.setdefault(handle + "()", set())
                if not values.issubset(returns):
                    returns.update(values)
                    changed = True
        return changed

    def _check_module_arguments(self, surface, index):
        """Keep opaque calls and object storage from hiding SDK module handles."""
        public = {f"hyper_multicore.{key}.{symbol}" for key, names in surface.items() for symbol in names}
        consumers = {"getattr", *(local for local, origin in self.imports if origin in public)}
        for node in self.nodes:
            for value in _opaque_inputs(node, consumers):
                for origin in self.origins(value, index):
                    prefix, _, name = origin.partition(".")
                    if prefix == "hyper_multicore" and name in surface:
                        raise ValueError(f"Undeclared or private dependency at {self.path}:{value.lineno}: "
                                         f"pass the required public symbol instead of module {origin}")

    def check_members(self, surface: dict[str, set[str]], index: dict[str, set[str]]) -> None:
        """Check each possible SDK origin at the point where its attribute is consumed."""
        self._check_module_arguments(surface, index)
        for node in self.nodes:
            base, attr = _member(node)
            if base is None:
                continue
            if "MulticoreModule" in surface.get("runtime", ()) and attr in {
                    "_resource_group", "_resource_member_token", "_resource_closed", "_resource_finalizer",
                    "_get_execution_resources", "_reject_execution_binding", "_RESOURCE_MANAGER"}:
                raise ValueError(f"Private SDK resource access at {self.path}:{node.lineno}: {attr}")
            for origin in self.origins(base, index):
                prefix, _, name = origin.partition(".")
                if prefix == "hyper_multicore" and name in surface and attr not in surface[name]:
                    raise ValueError(f"Undeclared or private dependency at {self.path}:{node.lineno}: {name}.{attr}")


def _check_imports(refs, surface, symbols, *, build=False):
    """Enforce ownership of imported names."""
    tree, package, calls, path = refs.tree, refs.package, refs.calls, refs.path
    for line, module, symbol in _references(tree, package, calls):
        prefix, _, name = module.partition(".")
        if build and module == "hmc_sdk.build.context" and symbol in {"NativeBuildContext", "CommunicationTarget"}:
            continue
        if prefix == "hyper_multicore":
            child = ".".join(filter(None, (name, symbol)))
            if child in symbols or symbol in symbols.get(name, ()):
                continue
            if name in surface and (not symbol or symbol in surface[name]):
                continue
        elif prefix not in {"hmc_sdk", "sdk", "operators", "_build", "_native_manifest", "_wire"}:
            continue
        raise ValueError(f"Undeclared or private dependency at {path}:{line}: {module} {symbol}")


def _check_sources(root, modules, surface, *, build=False):
    """Resolve local submodules and attributes against exactly the selected files."""
    trees = {name: ast.parse((root / path).read_text(encoding="utf-8"), filename=str(root / path))
             for name, path in modules.items()}
    symbols = {name: _defined_names(tree) for name, tree in trees.items()}
    references = {"hyper_multicore." + name: _ModuleReferences(root, modules[name], tree)
                  for name, tree in trees.items()}
    handles = {"hyper_multicore", "importlib", "builtins", *_IMPORTERS, *references}
    handles.update(f"hyper_multicore.{key}" for key in surface if key)
    index = {name: {name} for name in handles}
    changed = True
    while changed:
        changed = False
        for name, refs in references.items():
            changed |= refs.propagate(index, name)
    for refs in references.values():
        refs.check_members(surface, index)
        _check_imports(refs, surface, symbols, build=build)
    return symbols


def validate_project(project: Path, owner: Path, component: ComponentSpec, declaration: dict, product: dict,
                     targets: list[str] | tuple[str, ...]) -> set[str]:
    """Validate owner inputs and return its declared runtime exports for assembly."""
    if "build_hook" in product and product.get("build_api") != "1":
        raise ValueError(f"Unsupported build_api for {project.name}")
    communication = {target for target in targets if "shmem" in requirements(declaration, (target,))}
    surface = runtime_surface(product, bool(communication), targets)
    experimental = {item.public_name for item in component.exports if item.scope == "experimental"}
    if experimental:
        surface["experimental"] = experimental
    deployment = set(component.runtime_files)
    modules = _bindings(project, deployment, declaration, product)
    symbols = _check_sources(owner, modules, surface)
    _check_entries(declaration, product, symbols)
    hooks = list(product.get("build_inputs", ()))
    if "build_hook" in product:
        hooks.append(product["build_hook"])
    build_modules = _python_modules(map(Path, hooks))
    _check_sources(project, build_modules, {}, build=True)
    for paths in declaration["sources"].values():
        for value in paths:
            if _PRIVATE.search(value):
                raise ValueError(f"Private SDK source in {project}: {value}")
    _check_mounts(project, product)
    for path in [project / hook for hook in hooks] + [project / "component.toml", project / "product.toml"]:
        if path.is_file():
            _check_private_paths(path)
    _check_paths(owner, component, product, set(targets), communication, deployment)
    return surface["runtime"]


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


def _check_private_paths(path):
    source = path.read_text(encoding="utf-8")
    if re.search(r"""(?:^|[/'"\s])(?:sdk/|providers/|shmem/ccsrc/|hmc_sdk/|_build/)""", source):
        raise ValueError(f"Private SDK path in component: {path}")


def _check_paths(owner, component, product, targets, communication, deployment):
    """Use program ownership for translation units and component scope for shared inputs."""
    scopes = {}
    for program in component.programs:
        for key in program.host_sources + program.device_sources:
            scopes.setdefault(key, set()).update(program.targets)
    for key in component.sources.host + component.sources.device:
        scopes[key] = targets
    for key, _ in component.file_hashes:
        path = owner / key
        active = targets.intersection(scopes.get(key, targets))
        if not active:
            continue
        if path.suffix in {".cmake", ".sh", ".toml"} or (key in deployment and path.suffix == ".py"):
            _check_private_paths(path)
        if key not in deployment and key.startswith(("ops/", "torch/csrc/")):
            _check_includes(owner, path, active <= communication, product)


def _check_includes(project, path, communication, product):
    """Enforce native ownership independently of Python package selection."""
    for name in re.findall(r'^\s*#\s*include\s*[<"]([^">]+)', path.read_text(encoding="utf-8"), re.M):
        if Path(name).is_absolute() or (".." in Path(name).parts and
                                       not _relative_header(project, path, name, product)):
            raise ValueError(f"Include escapes component in {path}: {name}")
        if not communication and (name == "shmem.h" or name.startswith(
                ("shmem/", "hmc_sdk/comm/", "data_plane/", "aclshmem"))):
            raise ValueError(f"Undeclared shmem include in {path}: {name}")
        if _PRIVATE.search(name) and (not name.startswith("hmc_sdk/") or ".." in Path(name).parts):
            raise ValueError(f"Private SDK include in {path}: {name}")
