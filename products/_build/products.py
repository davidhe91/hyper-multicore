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
"""Repository product inventory. Component names and packaging policy stay outside the SDK."""

from dataclasses import dataclass
from itertools import combinations

_KERNELS = {
    "mega_moe": ("hyper_mega_moe", "hyper_mega_moe_grad"),
    "mega_mhc": ("hyper_mega_mhc", "hyper_mega_mhc_grad"),
    "mega_gate": ("hyper_mega_gate_route", "hyper_mega_gate_route_grad"),
}


@dataclass(frozen=True)
class Product:
    """Component and provider requirements for a supported distribution."""

    components: tuple[str, ...]
    communication: bool
    wheel_label: str = ""

    @property
    def kernels(self) -> tuple[str, ...]:
        """Return the required kernels common to all SoCs for this selection."""
        return tuple(kernel for component in self.components for kernel in _KERNELS[component])

    def version(self, base: str) -> str:
        """Keep existing full wheel names and distinguish separate products for the same ABI."""
        if not self.wheel_label:
            return base
        return base + ("." if "+" in base else "+") + self.wheel_label


FULL = Product(tuple(_KERNELS), communication=True)
STANDALONE = {
    ",".join(names): Product(names, communication="mega_moe" in names,
                             wheel_label=".".join(name.removeprefix("mega_") for name in names))
    for size in (1, 2) for names in combinations(sorted(_KERNELS), size)
}


def selection(value: str) -> str:
    """Canonicalize a set of components without silently collapsing duplicate names."""
    key = ",".join(sorted(value.split(",")))
    if key not in STANDALONE and key != ",".join(sorted(FULL.components)):
        raise ValueError(f"Unsupported component selection: {value}")
    return key


def from_metadata(info: dict) -> Product:
    """Never infer a smaller distribution from missing files or an empty backend map."""
    if "components" not in info:
        return FULL
    for product in STANDALONE.values():
        if list(product.components) == info["components"]:
            return product
    raise ValueError("Unknown product component selection")
