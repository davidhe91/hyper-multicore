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
"""Place the routing API and runtime headers beside their callers."""

from pathlib import Path
import shutil


def assemble(source: Path, arch: str, pins: dict) -> None:
    """Bind the selected LinearIndex provider to the gradient API."""
    del arch, pins
    for name in ("hyper_mega_gate", "hyper_mega_gate_grad"):
        shutil.copytree(source / "runtime", source / name / "op_kernel/runtime")
    shutil.copytree(source / "providers/linear_index/index/linear_index/op_host/op_api",
                    source / "hyper_mega_gate_grad/op_host/op_api/linear_index")
