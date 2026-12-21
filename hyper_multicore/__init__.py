# Copyright 2026 Huawei Technologies Co., Ltd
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
"""Expose the full product from a source checkout without importing the build SDK."""

from pathlib import Path

_root = Path(__file__).resolve().parents[1]
__path__.extend(str(_root / name) for name in ("sdk", "sdk/adapters"))
__path__.extend(str(_root / "operators" / name / "python") for name in ("mega_gate", "mega_mhc", "mega_moe"))

from .api import __all__, __getattr__  # noqa: E402  # pylint: disable=wrong-import-position
