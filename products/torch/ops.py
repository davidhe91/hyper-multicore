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
"""
hyper_multicore.torch.ops
=============================================
Out-of-tree PyTorch bindings for MegaMoE, MegaGate and MegaMHC operators.

Registers into the ``hyper_multicore`` PyTorch namespace — does NOT modify
op-plugin or any PyTorch source. The operators are accessible via:

    torch.ops.hyper_multicore.mega_moe(...)
    torch.ops.hyper_multicore.mega_moe_grad(...)

Or via the Python wrappers in this module:

    from hyper_multicore.torch.ops import mega_moe, mega_moe_grad

Forward and backward ACLNN symbols are packaged in one component-owned
``hyper_multicore_nn`` vendor. Source the packaged ``set_env.bash``
before starting the application or framework Python process so CANN can discover that vendor.
"""
from __future__ import annotations

__all__ = [
    "cann_mhc_pre_sinkhorn",
    "cann_mhc_pre_sinkhorn_with_cache",
    "hyper_mega_mhc",
    "hyper_mega_mhc_grad",
    "mega_moe",
    "mega_moe_grad",
    "moe_token_permute_grad",
    "moe_token_permute_out",
    "zero_empty_expert_gradients",
]

import torch  # pylint: disable=unused-import

from hyper_multicore.torch._registration import _load_native  # pylint: disable=unused-import
from hyper_multicore.torch.gate import _mega_gate_route, _mega_gate_route_grad  # pylint: disable=unused-import
from hyper_multicore.torch.mhc import (
    cann_mhc_pre_sinkhorn, cann_mhc_pre_sinkhorn_with_cache, hyper_mega_mhc, hyper_mega_mhc_grad,
)
from hyper_multicore.torch.moe import (  # pylint: disable=unused-import
    moe_token_permute_out, moe_token_permute_from_mapping_out,
    mega_moe_unpermute_grad_out, mega_moe,
    mega_moe_grad, mega_moe_with_diagnostic_buffer,
    mega_moe_grad_with_diagnostic_buffer, moe_token_permute_grad,
    zero_empty_expert_gradients, route_offsets,
    prepare_route, bounded_route,
    bounded_indexed_route, mx_route_buffers,
    mx_shared_forward_buffers, mx_push_forward_buffers,
    mx_push_backward_buffers, bf16_forward_buffers,
    bf16_backward_buffers,
)
