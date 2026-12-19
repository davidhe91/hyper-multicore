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
"""Required registrations for the standalone Gate adapter."""

import torch


def check_adapter() -> None:
    """Require all Gate overloads before publishing a successful registration."""
    for name in ("mega_gate_route", "mega_gate_route_out", "mega_gate_route_grad"):
        if not hasattr(getattr(torch.ops.hyper_multicore, name), "default"):
            raise RuntimeError(f"Missing Gate registration: {name}")
