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
"""Wire constants and ctypes structures shared by runtime producers and readers."""
import ctypes
from enum import IntEnum
from typing import Any

# ── Constants (match runtime_head.hpp exactly) ────────────────────────────────
MAX_TENSOR_DIMS      = 4
MAX_INPUTS_PER_TASK  = 4
MAX_OUTPUTS_PER_TASK = 4

MIN_EVENT_CAPACITY  = 1024
# Minimum Cube worker slots in the serialized runtime.
MIN_CUBE_WORKER_CAPACITY = 24
MIN_GROUP_LIST_CAPACITY = 512
GROUP_LIST_CACHE_LINE_BYTES = 128
ATOMIC_ADD_VALUE_LEN = 8
READY_CACHE_LINE_BYTES = 64
INVALID_PROFILE_DESC_ID  = 0xFFFFFFFF
INVALID_PROFILE_OWNER_ID = 0xFFFFFFFF
DEFAULT_DEPENDENCY_POLL_INTERVAL_US = 0
FAST_DEPENDENCY_POLL_INTERVAL_US = 5
EVENT_INVALID_ID         = 0xFFFFFFFF
SITU_RUNTIME_PROTOCOL_VERSION = 2
RUNTIME_PROTOCOL_VERSION = 3


def align_event_capacity(required_slots: int) -> int:
    """Align the requested event slots to the runtime's counter layout."""
    slots_per_line = READY_CACHE_LINE_BYTES // ctypes.sizeof(ctypes.c_int32)
    return max(MIN_EVENT_CAPACITY, (required_slots + slots_per_line - 1) // slots_per_line * slots_per_line)


# ── Enums ─────────────────────────────────────────────────────────────────────
class TaskAiCoreType(IntEnum):
    """Worker core categories encoded in RuntimeConfig."""

    TASK_AICORE_INVALID = 0
    TASK_AICORE_CUBE    = 1
    TASK_AICORE_VECTOR  = 2
    TASK_AICORE_MIX     = 3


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


class EventType(IntEnum):
    """Dependency and trigger event operations used by scheduled tasks."""

    EVENT_EMPTY                  = 900
    EVENT_LAUNCH_TASKS           = 901
    EVENT_LAUNCH_MASSIVE_TASKS   = 902
    EVENT_LAUNCH_DEPENDENT_TASKS = 903
    EVENT_END_OF_TASK_GRAPH      = 910
    EVENT_TERMINATION            = 911
    EVENT_INVALID                = 999


class DynamicType(IntEnum):
    """Runtime dynamic-data operations applied before task execution."""

    DYNAMIC_EMPTY        = 0
    DYNAMIC_DSV3_MOE = 101


# ── ctypes Structures (mirror runtime_head.hpp) ───────────────────────────────

class TensorDescC(ctypes.Structure):
    """Serialized tensor address and shape descriptor."""

    _fields_ = [
        ("tensor_type",     ctypes.c_uint32),
        ("num_dims",        ctypes.c_uint32),
        ("dim",             ctypes.c_uint32 * MAX_TENSOR_DIMS),
        ("stride",          ctypes.c_uint32 * MAX_TENSOR_DIMS),
        ("data_type",       ctypes.c_uint32),
        ("input_position",  ctypes.c_uint32),
        ("base_ptr_offset", ctypes.c_uint32),
        ("transpose_flag",  ctypes.c_uint32),
        ("dynamic_shape",   ctypes.c_uint32),
        ("dynamic_dim",     ctypes.c_uint32),
    ]


class TaskDescC(ctypes.Structure):
    """Serialized task descriptor shared by Host and Device schedulers."""
    _fields_ = [
        ("task_type",            ctypes.c_uint32),
        ("task_aicore_type",     ctypes.c_uint32),
        ("num_inputs",           ctypes.c_uint32),
        ("num_outputs",          ctypes.c_uint32),
        ("trigger_event",        ctypes.c_uint32),
        ("dependent_event",      ctypes.c_uint32),
        ("inputs",               TensorDescC * MAX_INPUTS_PER_TASK),
        ("outputs",              TensorDescC * MAX_OUTPUTS_PER_TASK),
        ("tiling_data_position", ctypes.c_uint32),
        ("tiling_data_offset",   ctypes.c_uint32),
        ("task_index",           ctypes.c_uint32),
        ("task_split_num",       ctypes.c_uint32),
        ("task_split_value",     ctypes.c_uint32),
        ("extra_value_0",        ctypes.c_uint32),
        ("extra_value_1",        ctypes.c_uint32),
        ("dependency_poll_interval_us",        ctypes.c_uint32),
        ("profile_desc_id",      ctypes.c_uint32),
        ("profile_owner_id",     ctypes.c_uint32),
    ]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize optional profiling metadata to explicit invalid sentinels."""
        has_profile_desc = len(args) >= len(self._fields_) - 1 or "profile_desc_id" in kwargs
        has_profile_owner = len(args) >= len(self._fields_) or "profile_owner_id" in kwargs
        super().__init__(*args, **kwargs)
        if not has_profile_desc:
            self.profile_desc_id = INVALID_PROFILE_DESC_ID
        if not has_profile_owner:
            self.profile_owner_id = INVALID_PROFILE_OWNER_ID


class EventDescC(ctypes.Structure):
    """Both counters required by a tagged task dependency."""

    _fields_ = [
        ("first_event", ctypes.c_uint32),
        ("second_event", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32 * 2),
    ]


EVENT_PAIR_FLAG = 1 << 31


def event_pair(cfg: "RuntimeConfigC", slot: int, first: int, second: int) -> int:
    """Bind two independent counter prerequisites without adding a relay task."""
    pair = cfg.all_events[slot]
    pair.first_event, pair.second_event = first, second
    return EVENT_PAIR_FLAG | slot


class DynamicDataC(ctypes.Structure):
    """Serialized dynamic-data update descriptor."""

    _fields_ = [
        ("dynamic_type",           ctypes.c_uint32),
        ("dynamic_input_position", ctypes.c_uint32),
        ("dynamic_group_size",     ctypes.c_uint32),
        ("dynamic_max_seq_len",    ctypes.c_int32),
    ]


class RuntimeConfigC(ctypes.Structure):
    """Common 64-byte header; allocated subclasses append graph-sized arrays."""

    _fields_ = [
        ("task_num", ctypes.c_uint32),
        ("num_workers", ctypes.c_uint32),
        ("task_capacity", ctypes.c_uint32),
        ("event_capacity", ctypes.c_uint32),
        ("ready_event", ctypes.c_uint32),
        ("diagnostic_mode", ctypes.c_uint32),
        ("aic_profile_record_capacity", ctypes.c_uint32),
        ("aiv_profile_record_capacity", ctypes.c_uint32),
        ("completion_event", ctypes.c_uint32),
        ("protocol_version", ctypes.c_uint32),
        ("queue_layout", ctypes.c_uint32),
        ("worker_queue_offset", ctypes.c_uint32),
        ("extension_offset", ctypes.c_uint32),
        ("extension_version", ctypes.c_uint32),
        ("_padding", ctypes.c_uint32 * 2),
    ]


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
