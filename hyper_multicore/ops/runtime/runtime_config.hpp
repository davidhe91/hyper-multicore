/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef HMC_PRODUCT_RUNTIME_CONFIG_HPP_
#define HMC_PRODUCT_RUNTIME_CONFIG_HPP_
#include <cstdint>

namespace MulticoreRuntime {
constexpr uint32_t SITU_RUNTIME_PROTOCOL_VERSION = 2;

enum class TaskType : uint32_t {
  TASK_TERMINATE = 0,
  TASK_BEGIN_TASK_GRAPH = 10,
  // compute task starts from 100
  TASK_ADD_CUSTOM = 101,
  TASK_SWI_GLU = 102,
  TASK_MATMUL = 103,
  TASK_GROUPED_MATMUL = 104,
  TASK_SHMEM_PUT_MEM_SIGNAL = 105,
  TASK_SWI_GLU_GRAD = 106,
  TASK_MHC_POST = 107,
  TASK_MHC_NORM_CAST = 108,
  TASK_MHC_PROJECTION = 109,
  TASK_MHC_MAPPING = 110,
  TASK_RMS_NORM = 111,
  TASK_MHC_INPUT_MIX = 112,
  TASK_RMS_NORM_GRAD = 113,
  TASK_MHC_GRAD_PREV_A = 114,
  TASK_MHC_GRAD_MAPPING = 115,
  TASK_MHC_GRAD_PHI_RMS = 116,
  TASK_MHC_GRAD_PREV_X_AND_POST = 117,
  TASK_MHC_POST_GRAD = 118,
  TASK_MHC_GRAD_PREV_A_AND_MAPPING = 119,
  TASK_GATE_SOFTPLUS = 120,
  TASK_GATE_SQRT = 121,
  TASK_GATE_ADD_BIAS = 122,
  TASK_GATE_TOPK = 123,
  TASK_GATE_GATHER = 124,
  TASK_GATE_REDUCE_SUM = 125,
  TASK_GATE_ADD_EPSILON = 126,
  TASK_GATE_DIV = 127,
  TASK_GATE_MUL_SCALE = 128,
  TASK_GATE_CAST_INDEX = 129,
  TASK_GATE_GRAD_MULS_SCALE = 130,
  TASK_GATE_GRAD_BROADCAST_DENOMINATOR = 131,
  TASK_GATE_GRAD_NEG = 132,
  TASK_GATE_GRAD_DIV_SELECTED = 133,
  TASK_GATE_GRAD_DIV_SELECTED_RATIO = 134,
  TASK_GATE_GRAD_MUL_CROSS = 135,
  TASK_GATE_GRAD_DIV_DIRECT = 136,
  TASK_GATE_GRAD_REDUCE_SUM = 137,
  TASK_GATE_GRAD_BROADCAST_ROW_SUM = 138,
  TASK_GATE_GRAD_ADD_SELECTED = 139,
  TASK_GATE_GRAD_ZEROS = 140,
  TASK_SHMEM_GET_MEM = 141,
  TASK_MX_GMM = 142,
  TASK_MX_QUANT = 143,
  TASK_MX_SWIGLU_QUANT = 145,
  TASK_MX_SWIGLU_GRAD_QUANT = 146,
  TASK_SITU_GLU = 147,
  TASK_SITU_GLU_GRAD = 148,
  TASK_MX_BMM = 152,
  TASK_MX_BMM_PARTIAL = 153,
  TASK_MX_BMM_REDUCE = 154,
  TASK_MX_RESTORE_DX = 150,
  TASK_MX_WRITE_WEIGHT_GRAD = 151,
};

enum struct DynamicType : uint32_t {
  DYNAMIC_EMPTY = 0,
  DYNAMIC_DSV3_MOE = 101,
};
}  // namespace MulticoreRuntime

#if __has_include("core/runtime_config.hpp")
#include "core/runtime_config.hpp"
#else
#include "../../../sdk/src/hmc_sdk/include/hmc_sdk/runtime/runtime_config.hpp"
#endif

namespace MulticoreRuntime {
constexpr uint32_t EXP_TOKEN_COUNT_FLAG_CNT = EVENT_LANE_COUNT;
constexpr uint32_t DISPATCH_TOKEN_UB_SIZE = EVENT_SCRATCH_BYTES;
}  // namespace MulticoreRuntime
#endif  // HMC_PRODUCT_RUNTIME_CONFIG_HPP_
