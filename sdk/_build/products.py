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
"""Resolve named component sets from declarations, without importing the components."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import runpy

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


OPERATORS = Path(__file__).resolve().parents[2] / "operators"


def _read(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def bind_runtime(root: Path, declarations: Iterable[dict]) -> None:
    """Embed local worker bindings in the same runtime module for full and selected wheels."""
    template = root / "runtime.py"
    source = template.read_text(encoding="utf-8")
    if source.count("_TASKS = None") != 1:
        raise ValueError("Expected a fresh runtime template")
    index = runpy.run_path(str(Path(__file__).resolve().parents[1] / "_wire.py"))["task_index"]
    tasks = index(program for item in declarations for program in item["programs"])
    optional = {"device_ub_bytes": "_device.py", "MulticoreModule": "modules/module.py",
                "RuntimeOwner": "modules/module.py", "preserve_fp32_parameters": "modules/_precision.py"}
    missing = tuple(name for name, path in optional.items() if not (root / path).is_file())
    source = source.replace("_UNAVAILABLE = ()", f"_UNAVAILABLE = {missing!r}")
    template.write_text(source.replace("_TASKS = None", f"_TASKS = {tasks!r}"), encoding="utf-8")


def recipe(name: str) -> dict:
    """Support an inline native section or a separate build recipe, never both."""
    root = OPERATORS / name
    inline = _read(root / "component.toml").get("native")
    separate = root / "product.toml"
    if (inline is not None) == separate.is_file():
        raise ValueError(f"Declare exactly one of [native] and product.toml for {name}")
    result = inline if inline is not None else _read(separate)
    if not isinstance(result, dict) or not {"wrapper", "symbols", "schemas"} <= result.keys():
        raise ValueError(f"Invalid native declaration for {name}")
    return result


def requirements(declaration: dict, targets: Iterable[str]) -> set[str]:
    """Return the provider names needed by this component on the requested targets."""
    active = set(targets)
    needed = set(declaration.get("requires", ()))
    for program in declaration["programs"]:
        if active.intersection(program.get("targets", declaration["targets"])):
            needed.update(program.get("requires", ()))
    return {key.partition("@")[0] for key in needed}


@dataclass(frozen=True)
class Product:
    """The full facade is opt-in. Standalone installations have no default inventory."""

    components: tuple[str, ...]
    wheel_label: str = ""

    @property
    def declarations(self) -> tuple[dict, ...]:
        """Read selected component declarations."""
        return tuple(_read(OPERATORS / name / "component.toml") for name in self.components)

    @property
    def recipes(self) -> dict[str, dict]:
        """Read component-owned native build options."""
        return {name: recipe(name) for name in self.components}

    def requirements(self, targets: Iterable[str]) -> set[str]:
        """Include requirements only from programs in the active target closure."""
        return {name for item in self.declarations for name in requirements(item, targets)}

    def communication_targets(self, backends: dict[str, dict]) -> dict[str, dict]:
        """Filter build contexts and capability publication by the same owner and target."""
        return {name: backend for name, backend in backends.items() if "shmem" in self.requirements((name,))}

    @property
    def communication(self) -> bool:
        """Whether any declared target uses communication."""
        return "shmem" in self.requirements({t for item in self.declarations for t in item["targets"]})

    @property
    def python_dependencies(self) -> list[str]:
        """Collect explicitly declared runtime requirements of selected components."""
        dependencies = set()
        for name, options in self.recipes.items():
            entries = options.get("python_dependencies", [])
            if not isinstance(entries, list) or not all(isinstance(item, str) and item.strip() for item in entries):
                raise ValueError(f"Invalid python_dependencies for {name}")
            dependencies.update(entries)
        return sorted(dependencies)

    def uses(self, capability: str) -> bool:
        """Whether at least one selected component needs a runtime feature."""
        return any(capability in options.get("capabilities", ()) for options in self.recipes.values())

    def hooks(self, phase: str) -> Iterator[tuple[str, Callable]]:
        """Load explicitly declared, trusted build inputs only in the build process."""
        for name, options in self.recipes.items():
            if "build_hook" in options:
                root = OPERATORS / name
                path = root / options["build_hook"]
                if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or path.suffix != ".py":
                    raise ValueError(f"Invalid build hook: {path}")
                callback = runpy.run_path(str(path)).get(phase)
                if callback is not None:
                    yield name, callback

    @property
    def variant_keys(self) -> tuple[str, ...]:
        """Return optional fields contributed to each adapter record."""
        return tuple(key for recipe in self.recipes.values() for key in recipe.get("variant_keys", ()))

    @property
    def programs(self) -> tuple[dict, ...]:
        """Enumerate program declarations before target selection."""
        return tuple(program for item in self.declarations for program in item["programs"])

    @property
    def kernels(self) -> tuple[str, ...]:
        """Return the unconditional device entries."""
        return tuple(item["device_entry"] for item in self.programs if "targets" not in item)

    def kernels_for(self, arch: str) -> set[str]:
        """Compute the exact device inventory for this target."""
        return {item["device_entry"] for item in self.programs if arch in item.get("targets", (arch,))}

    def version(self, base: str) -> str:
        """Preserve the full version or append the selected wheel label."""
        if not self.wheel_label:
            return base
        return base + ("." if "+" in base else "+") + self.wheel_label


_CATALOG = OPERATORS / "full.toml"
_DEFAULTS = _read(_CATALOG) if _CATALOG.is_file() else {}
FULL = Product(tuple(_DEFAULTS.get("components", ())))


def facade_files() -> dict[str, Path]:
    """Only the repository distribution contributes compatibility entrypoints."""
    root = OPERATORS.parent
    files = {}
    for name, source in _DEFAULTS.get("facade", {}).items():
        path = (root / source).resolve()
        if Path(name).is_absolute() or ".." in Path(name).parts or not path.is_relative_to(root):
            raise ValueError(f"Invalid facade mapping: {name}")
        files[name] = path
    return files


def selection(value: str) -> str:
    """Only consult explicitly selected components, including in large external workspaces."""
    names = sorted(value.split(","))
    if len(names) != len(set(names)) or any(
            not name.isidentifier() or not name.isascii() or not (OPERATORS / name / "component.toml").is_file()
            for name in names):
        raise ValueError(f"Unsupported component selection: {value}")
    return ",".join(names)


def select(value: str | None) -> Product:
    """Return a deterministic product, without precomputing the power set."""
    if value is None or value == ",".join(sorted(FULL.components)):
        return FULL
    names = tuple(selection(value).split(","))
    fragments = [recipe(name).get("wheel_label", name) for name in names]
    labels = [re.sub("_+", ".", fragment).strip(".").lower() for fragment in fragments]
    if not all(re.fullmatch(r"[a-z0-9]+(?:[.][a-z0-9]+)*", label) for label in labels):
        raise ValueError("Invalid component wheel label")
    # The repository catalog owns its established release labels. External projects
    # need a stable identity across workspaces, even with identical display labels.
    if not set(names).issubset(FULL.components):
        identity = [(item["namespace"], item["name"], item["version"]) for item in Product(names).declarations]
        digest = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
        labels.append("c" + digest[:16])
    return Product(names, ".".join(labels))


def from_metadata(info: dict) -> Product:
    """Recover a canonical selection from the recorded package metadata."""
    if "components" not in info:
        return FULL
    product = select(",".join(info["components"]))
    if product == FULL or list(product.components) != info["components"]:
        raise ValueError("Unknown product component selection")
    return product
