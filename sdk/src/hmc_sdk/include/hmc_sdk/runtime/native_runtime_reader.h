// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#ifndef HMC_SDK_NATIVE_RUNTIME_READER_H_
#define HMC_SDK_NATIVE_RUNTIME_READER_H_
#include "runtime_config.hpp"

namespace MulticoreRuntime {
// Read a native program's declared byte limits, partition count and total group count.
template <uint32_t RuntimeSlot, uint32_t EventSlot, uint32_t PartitionSlot, uint32_t GroupSlot>
struct NativeRuntimeReader {
  template <class Program>
  __aicore__ static inline bool Validate(__gm__ uint8_t *runtime, __gm__ uint8_t *tiling) {
    const uint64_t runtime_bytes = getExtraValueFromTiling(tiling, RuntimeSlot);
    const uint64_t event_bytes = getExtraValueFromTiling(tiling, EventSlot);
    const uint32_t partitions = static_cast<uint32_t>(getExtraValueFromTiling(tiling, PartitionSlot));
    if (partitions == 0) return false;
    const uint64_t groups = getExtraValueFromTiling(tiling, GroupSlot) / partitions;
    return isRuntimeStorageValid(runtime, runtime_bytes, event_bytes, partitions, groups);
  }
};
}  // namespace MulticoreRuntime
#endif  // HMC_SDK_NATIVE_RUNTIME_READER_H_
