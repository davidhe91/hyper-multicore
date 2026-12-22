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
  TASK_RMS_NORM = 111,
  TASK_RMS_NORM_GRAD = 113,
  TASK_SHMEM_GET_MEM = 141,
  TASK_SITU_GLU = 147,
  TASK_SITU_GLU_GRAD = 148,
#if __has_include("component_ids.inc")
#define HMC_TASK(key, value) key = value,
#define HMC_DYNAMIC(key, value)
#define HMC_OP(key, value)
#include "component_ids.inc"
#undef HMC_TASK
#undef HMC_DYNAMIC
#undef HMC_OP
#endif
};

enum struct DynamicType : uint32_t {
  DYNAMIC_EMPTY = 0,
#if __has_include("component_ids.inc")
#define HMC_TASK(key, value)
#define HMC_DYNAMIC(key, value) key = value,
#define HMC_OP(key, value)
#include "component_ids.inc"
#undef HMC_TASK
#undef HMC_DYNAMIC
#undef HMC_OP
#endif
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
