// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "kernel_operator.h"

namespace HmcSdk {
// One FP16 fractal per operand. The caller owns the tile and completion event.
// lhs and rhs_transposed are contiguous 16x16 rows. Store an FP32 ND result.
__aicore__ inline void MatmulTile16(AscendC::TPipe &pipe, AscendC::GlobalTensor<half> lhs,
                                   AscendC::GlobalTensor<half> rhs_transposed, AscendC::GlobalTensor<float> dst) {
  using namespace AscendC;
  constexpr uint32_t count = 16 * 16;
  TBuf<TPosition::A1> l1;
  TBuf<TPosition::A2> l0a;
  TBuf<TPosition::B2> l0b;
  TBuf<TPosition::CO1> l0c;
  pipe.InitBuffer(l1, 2 * count * sizeof(half));
  pipe.InitBuffer(l0a, count * sizeof(half));
  pipe.InitBuffer(l0b, count * sizeof(half));
  pipe.InitBuffer(l0c, count * sizeof(float));
  auto operands = l1.Get<half>();
  auto a = l0a.Get<half>();
  auto b = l0b.Get<half>();
  auto c = l0c.Get<float>();
  DataCopy(operands, lhs, count);
  DataCopy(operands[count], rhs_transposed, count);
  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
  LoadData2DParams load;
  load.repeatTimes = 1;
  load.srcStride = 1;
  LoadData(a, operands, load);
  LoadData(b, operands[count], load);
  SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
  WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
  MmadParams mm;
  mm.m = mm.n = mm.k = 16;
  mm.cmatrixInitVal = true;
  Mmad(c, a, b, mm);
  SetFlag<HardEvent::M_FIX>(EVENT_ID0);
  WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
  FixpipeParamsV220 store;
  store.mSize = store.nSize = store.srcStride = store.dstStride = 16;
  Fixpipe<float, float, CFG_ROW_MAJOR>(dst, c, store);
}
}  // namespace HmcSdk
