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
"""Resolve the private runtime copy from SDK sources in a checkout.

The wheel contains the actual modules here. Neither mode modifies sys.path
or requires the build SDK to be installed alongside the operator.
"""
from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[3] / "sdk/src/hmc_sdk/providers/comm")]
