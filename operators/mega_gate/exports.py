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
"""Public entry points of the standalone Gate distribution."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from hyper_multicore.diagnostics import (
    MegaKernelDiagnostics, prepare_mega_kernel_diagnostics, validate_mega_kernel_diagnostic_contract,
)

if TYPE_CHECKING:
    from hyper_multicore.modules.mega_gate import MegaGate

__all__ = [
    "MegaGate", "MegaKernelDiagnostics", "prepare_mega_kernel_diagnostics", "validate_mega_kernel_diagnostic_contract",
]


def __getattr__(name: str) -> Any:  # pylint: disable=invalid-name
    """Load the selected training module only on demand."""
    if name != "MegaGate":
        raise AttributeError(name)
    value = import_module("hyper_multicore.modules.mega_gate.module").MegaGate
    globals()[name] = value
    return value
