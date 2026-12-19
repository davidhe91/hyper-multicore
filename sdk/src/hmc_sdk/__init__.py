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
"""Offline component contracts and build planning."""

from hmc_sdk.contract.component import ComponentSpec, load_component
from hmc_sdk.contract.program import ProgramSpec, link_program
from hmc_sdk.build.resolve import BuildPlan, FrameworkVariant, Provider, resolve

__all__ = ["BuildPlan", "ComponentSpec", "FrameworkVariant", "ProgramSpec", "Provider", "link_program",
           "load_component", "resolve"]
