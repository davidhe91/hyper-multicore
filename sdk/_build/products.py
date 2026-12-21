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

from dataclasses import dataclass
from pathlib import Path
import re

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


OPERATORS = Path(__file__).resolve().parents[2] / "operators"


def _read(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


@dataclass(frozen=True)
class Product:
    """The full facade is opt-in. Standalone installations have no default inventory."""

    components: tuple[str, ...]
    wheel_label: str = ""

    @property
    def declarations(self):
        return tuple(_read(OPERATORS / name / "component.toml") for name in self.components)

    @property
    def recipes(self):
        return {name: _read(OPERATORS / name / "product.toml") for name in self.components}

    @property
    def providers(self):
        return {key for item in self.declarations for key in item.get("requires", ())}

    @property
    def communication(self):
        return "shmem" in self.providers

    @property
    def experts(self):
        return any(item.get("recipe") == "experts" for item in self.recipes.values())

    @property
    def replica_builder(self):
        for name, recipe in self.recipes.items():
            if "replica_builder" in recipe:
                return OPERATORS / name / recipe["replica_builder"]
        return None

    @property
    def programs(self):
        return tuple(program for item in self.declarations for program in item["programs"])

    @property
    def kernels(self):
        return tuple(item["device_entry"] for item in self.programs if "targets" not in item)

    def kernels_for(self, arch):
        """Compute the exact device inventory for this target."""
        return {item["device_entry"] for item in self.programs if arch in item.get("targets", (arch,))}

    def version(self, base):
        if not self.wheel_label:
            return base
        return base + ("." if "+" in base else "+") + self.wheel_label


_CATALOG = OPERATORS / "full.toml"
FULL = Product(tuple(_read(_CATALOG)["components"]) if _CATALOG.exists() else ())


def selection(value: str) -> str:
    """Only consult explicitly selected components, including in large external workspaces."""
    names = sorted(value.split(","))
    if len(names) != len(set(names)) or any(
            not name.isidentifier() or not name.isascii() or not (OPERATORS / name / "component.toml").is_file()
            for name in names):
        raise ValueError(f"Unsupported component selection: {value}")
    return ",".join(names)


def select(value):
    """Return a deterministic product, without precomputing the power set."""
    if value is None or value == ",".join(sorted(FULL.components)):
        return FULL
    names = tuple(selection(value).split(","))
    labels = [re.sub("_+", ".", name.removeprefix("mega_")).strip(".").lower() for name in names]
    if not all(labels):
        raise ValueError("Empty component wheel label")
    return Product(names, ".".join(labels))


def from_metadata(info: dict) -> Product:
    if "components" not in info:
        return FULL
    product = select(",".join(info["components"]))
    if product == FULL or list(product.components) != info["components"]:
        raise ValueError("Unknown product component selection")
    return product
