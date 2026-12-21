# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""A minimal inference-only Torch binding."""
import torch

from ._registration import _load_native


def vector_double(x):
    """Double a contiguous NPU vector of 32 float32 elements."""
    _load_native()
    return torch.ops.hyper_multicore.sdk_vector_double(x)
