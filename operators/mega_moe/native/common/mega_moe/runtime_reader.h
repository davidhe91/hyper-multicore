// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "runtime/native_runtime_reader.h"

namespace MulticoreMoE {
// BF16 and MX share the runtime bytes, event bytes, EP and expert-count slots.
using RuntimeReader = MulticoreRuntime::NativeRuntimeReader<6, 7, 1, 2>;
}  // namespace MulticoreMoE
