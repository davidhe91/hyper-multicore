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
"""Compatibility exports for the SDK abi module."""
import ctypes
from enum import IntEnum

from ._core.abi import (  # pylint: disable=unused-import
    MAX_TENSOR_DIMS, MAX_INPUTS_PER_TASK, MAX_OUTPUTS_PER_TASK, MIN_EVENT_CAPACITY, MIN_CUBE_WORKER_CAPACITY,
    MIN_GROUP_LIST_CAPACITY, GROUP_LIST_CACHE_LINE_BYTES, ATOMIC_ADD_VALUE_LEN, READY_CACHE_LINE_BYTES,
    INVALID_PROFILE_DESC_ID, INVALID_PROFILE_OWNER_ID, DEFAULT_DEPENDENCY_POLL_INTERVAL_US, EVENT_INVALID_ID,
    RUNTIME_PROTOCOL_VERSION, align_event_capacity, TaskAiCoreType, EventType, TensorDescC, TaskDescC,
    EventDescC, EVENT_PAIR_FLAG, event_pair, DynamicDataC, RuntimeConfigC,
)

FAST_DEPENDENCY_POLL_INTERVAL_US = 5
SITU_RUNTIME_PROTOCOL_VERSION = 2


class TaskType(IntEnum):
    """Task operation kinds understood by the Device scheduler."""

    TASK_TERMINATE            = 0
    TASK_BEGIN_TASK_GRAPH     = 10
    TASK_ADD_CUSTOM           = 101
    TASK_SWI_GLU              = 102
    TASK_MATMUL               = 103
    TASK_GROUPED_MATMUL       = 104
    TASK_SHMEM_PUT_MEM_SIGNAL = 105
    TASK_SWI_GLU_GRAD         = 106
    TASK_MHC_POST             = 107
    TASK_MHC_NORM_CAST        = 108
    TASK_MHC_PROJECTION       = 109
    TASK_MHC_MAPPING          = 110
    TASK_RMS_NORM             = 111
    TASK_MHC_INPUT_MIX        = 112
    TASK_RMS_NORM_GRAD        = 113
    TASK_MHC_GRAD_PREV_A              = 114
    TASK_MHC_GRAD_MAPPING             = 115
    TASK_MHC_GRAD_PHI_RMS             = 116
    TASK_MHC_GRAD_PREV_X_AND_POST     = 117
    TASK_MHC_POST_GRAD                = 118
    TASK_MHC_GRAD_PREV_A_AND_MAPPING  = 119
    TASK_GATE_SOFTPLUS                    = 120
    TASK_GATE_SQRT                        = 121
    TASK_GATE_ADD_BIAS                    = 122
    TASK_GATE_TOPK                        = 123
    TASK_GATE_GATHER                      = 124
    TASK_GATE_REDUCE_SUM                  = 125
    TASK_GATE_ADD_EPSILON                 = 126
    TASK_GATE_DIV                         = 127
    TASK_GATE_MUL_SCALE                   = 128
    TASK_GATE_CAST_INDEX                  = 129
    TASK_GATE_GRAD_MULS_SCALE             = 130
    TASK_GATE_GRAD_BROADCAST_DENOMINATOR  = 131
    TASK_GATE_GRAD_NEG                    = 132
    TASK_GATE_GRAD_DIV_SELECTED           = 133
    TASK_GATE_GRAD_DIV_SELECTED_RATIO     = 134
    TASK_GATE_GRAD_MUL_CROSS              = 135
    TASK_GATE_GRAD_DIV_DIRECT             = 136
    TASK_GATE_GRAD_REDUCE_SUM             = 137
    TASK_GATE_GRAD_BROADCAST_ROW_SUM      = 138
    TASK_GATE_GRAD_ADD_SELECTED           = 139
    TASK_GATE_GRAD_ZEROS                  = 140
    TASK_SHMEM_GET_MEM              = 141
    TASK_MX_GMM                     = 142
    TASK_MX_QUANT                   = 143
    TASK_MX_SWIGLU_QUANT             = 145
    TASK_MX_SWIGLU_GRAD_QUANT        = 146
    TASK_SITU_GLU                    = 147
    TASK_SITU_GLU_GRAD               = 148
    TASK_MX_BMM                    = 152
    TASK_MX_BMM_PARTIAL            = 153
    TASK_MX_BMM_REDUCE             = 154
    TASK_MX_RESTORE_DX             = 150
    TASK_MX_WRITE_WEIGHT_GRAD      = 151



SITU_TASKS = (TaskType.TASK_SITU_GLU, TaskType.TASK_SITU_GLU_GRAD)
ACTIVATION_TASKS = (TaskType.TASK_SWI_GLU, TaskType.TASK_SWI_GLU_GRAD, *SITU_TASKS)


class DynamicType(IntEnum):
    """Runtime dynamic-data operations applied before task execution."""

    DYNAMIC_EMPTY        = 0
    DYNAMIC_DSV3_MOE = 101


class TilingDataC(ctypes.Structure):
    """Tiling data for add_custom ops (not GMM)."""
    _fields_ = [
        ("smallCoreDataNum",     ctypes.c_uint64),
        ("bigCoreDataNum",       ctypes.c_uint64),
        ("ubPartDataNum",        ctypes.c_uint64),
        ("smallCoreTailDataNum", ctypes.c_uint64),
        ("bigCoreTailDataNum",   ctypes.c_uint64),
        ("smallCoreLoopNum",     ctypes.c_uint64),
        ("bigCoreLoopNum",       ctypes.c_uint64),
        ("tailBlockNum",         ctypes.c_uint64),
    ]


class SwiGluTilingDataC(ctypes.Structure):
    """Serialized SwiGLU tiling values for one worker."""

    _fields_ = [
        ("is32BAligned",         ctypes.c_uint32),
        ("isDoubleBuffer",       ctypes.c_uint32),
        ("rowLen",               ctypes.c_uint64),
        ("colLen",               ctypes.c_uint64),
        ("baseRowLen",           ctypes.c_uint32),
        ("baseColLen",           ctypes.c_uint32),
        ("activateLeft",         ctypes.c_uint32),
        ("biasIsEmpty",          ctypes.c_uint32),
        ("quantScaleIsEmpty",    ctypes.c_uint32),
        ("activateScaleIsEmpty", ctypes.c_uint32),
        ("swiColLen",            ctypes.c_uint64),
        ("perRowLen",            ctypes.c_uint64),
        ("modRowLen",            ctypes.c_uint64),
        ("usedCoreNum",          ctypes.c_uint32),
    ]
