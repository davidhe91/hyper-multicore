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
"""Assemble the local normalization and Sinkhorn include trees."""

from pathlib import Path
import shutil


def assemble(source_root: Path, arch: str, pins: dict) -> None:
    """Bind only the declared providers, shared by selected and complete builds."""
    del arch, pins
    ops_nn_copy = source_root / "providers/rms_norm"
    transformer_mhc_copy = source_root / "providers/sinkhorn"
    shutil.copytree(
        transformer_mhc_copy / "common" / "include",
        source_root / "ops_transformer_common",
    )
    mhc_root = source_root / "hyper_mega_mhc"
    shutil.copytree(source_root / "runtime", mhc_root / "op_kernel" / "runtime")
    shutil.copytree(
        ops_nn_copy / "norm" / "rms_norm" / "op_kernel",
        mhc_root / "op_kernel" / "rms_norm",
    )
    shutil.copytree(
        transformer_mhc_copy / "mhc" / "mhc_post" / "op_kernel" / "arch22",
        mhc_root / "op_kernel" / "mhc_post",
    )
    shutil.copytree(
        transformer_mhc_copy / "mhc" / "mhc_pre_sinkhorn" / "op_kernel",
        mhc_root / "op_kernel" / "mhc_pre_sinkhorn",
    )
    shutil.copytree(
        transformer_mhc_copy / "mhc" / "mhc_pre_sinkhorn" / "op_host" / "op_tiling",
        mhc_root / "op_host" / "mhc_pre_sinkhorn_tiling",
    )

    mhc_grad_root = source_root / "hyper_mega_mhc_grad"
    shutil.copytree(source_root / "runtime", mhc_grad_root / "op_kernel" / "runtime")
    shutil.copytree(
        ops_nn_copy / "norm" / "rms_norm_grad" / "op_kernel",
        mhc_grad_root / "op_kernel" / "rms_norm_grad",
    )
    shutil.copytree(
        transformer_mhc_copy / "mhc" / "mhc_post_backward" / "op_kernel" / "arch22",
        mhc_grad_root / "op_kernel" / "mhc_post_backward",
    )
    shutil.copytree(
        transformer_mhc_copy / "mhc" / "mhc_pre_sinkhorn_backward" / "op_kernel",
        mhc_grad_root / "op_kernel" / "mhc_pre_sinkhorn_backward",
    )
    shutil.copytree(
        transformer_mhc_copy / "mhc" / "mhc_pre_sinkhorn_backward" / "op_host" / "op_tiling",
        mhc_grad_root / "op_host" / "mhc_pre_sinkhorn_backward_tiling",
    )
