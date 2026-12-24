// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
#include "data_plane/generation.h"
#endif

namespace MulticoreMoE {
// Generation-separated source readiness and read completion are an MoE
// distributed-buffer protocol, independent of task queue selection.
struct InvocationProtocol {
  static constexpr uint32_t CUBE_DEPENDENCY_POLL_INTERVAL_US = 10;
  static constexpr uint32_t VECTOR_DEPENDENCY_POLL_INTERVAL_US = 30;

  // PUT publishes its own remote credit. A second local trigger would double count it.
  __aicore__ static inline bool WorkerPublishes(MulticoreRuntime::TaskType task) {
    return task != MulticoreRuntime::TaskType::TASK_SHMEM_PUT_MEM_SIGNAL;
  }

  template <class Worker>
  __aicore__ static inline void Publish(Worker &worker, const MulticoreRuntime::ReadyHandshakeMeta &meta,
                                        bool completion) {
#if !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
    using hyper_multicore::shmem::data_plane::advance_generation;
    using hyper_multicore::shmem::data_plane::generation_words;
    using MulticoreRuntime::getExtraValueFromTiling;
    int64_t ep = getExtraValueFromTiling(worker.input_list[Worker::TILING_IDX], 1);
    int64_t rank = getExtraValueFromTiling(worker.input_list[Worker::TILING_IDX], 0) % ep;
    __gm__ int32_t *ready = (__gm__ int32_t *)(worker.input_list[Worker::EVENT_IDX]) + worker.runtime_event_capacity;
    if (completion) {
      ready += generation_words(ep);
    }

    advance_generation(ready, ep, rank);
    if (!completion) {
      worker.TriggerEvent(meta.ready_event);
    }
#endif
  }
};
}  // namespace MulticoreMoE
