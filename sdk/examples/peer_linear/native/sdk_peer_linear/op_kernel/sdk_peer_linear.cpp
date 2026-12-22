// Copyright 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
// The generated mixed-core wrapper uses the platform workspace initializer.
#include "lib/matmul_intf.h"
#include "runtime/core/mm_tile.h"
#include "SdkPeerLinear_dispatch.h"

namespace {
using namespace AscendC;
using Program = SdkPeerLinearDispatch;

__aicore__ inline void ShiftedSquare(LocalTensor<float> dst, LocalTensor<float> src) {
  Adds(dst, src, 1.0f, 128);
  PipeBarrier<PIPE_V>();
  Mul(dst, dst, dst, 128);
}

struct Worker {
  GlobalTensor<half> x;
  GlobalTensor<float> y;

  __aicore__ inline void Project(const unsigned &) {
    TPipe pipe;
    HmcSdk::MatmulTile16(pipe, x, x[256], y);
  }

  __aicore__ inline void Activate(const unsigned &lane) { Transform<false>(lane); }
  __aicore__ inline void ActivateGrad(const unsigned &lane) { Transform<true>(lane); }

  template <bool Grad>
  __aicore__ inline void Transform(unsigned lane) {
    TPipe pipe;
    TQue<TPosition::VECIN, 1> in;
    TQue<TPosition::VECOUT, 1> out;
    pipe.InitBuffer(in, 1, 128 * sizeof(float));
    pipe.InitBuffer(out, 1, 128 * sizeof(float));
    auto src = in.AllocTensor<float>();
    DataCopy(src, y[lane * 128], 128);
    in.EnQue(src);
    src = in.DeQue<float>();
    auto dst = out.AllocTensor<float>();
    if constexpr (Grad) {
      Adds(dst, src, 1.0f, 128);
      PipeBarrier<PIPE_V>();
      Muls(dst, dst, 2.0f, 128);
    } else {
      ShiftedSquare(dst, src);
    }
    in.FreeTensor(src);
    out.EnQue(dst);
    dst = out.DeQue<float>();
    DataCopy(y[256 + lane * 128], dst, 128);
    out.FreeTensor(dst);
  }
};
}  // namespace

extern "C" __global__ __aicore__ void sdk_peer_linear(GM_ADDR x, GM_ADDR queue, GM_ADDR y,
                                                       GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  GET_TILING_DATA(data, tiling);
  constexpr bool vector = g_coreType == AscendC::AIV;
  const unsigned tile = vector ? GetBlockIdx() / 2 : GetBlockIdx();
  if (tile >= data.count) return;
  const unsigned lane = vector ? GetBlockIdx() % 2 : 0;
  Worker worker;
  worker.x.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x) + tile * 512, 512);
  worker.y.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y) + tile * 512, 512);
  const auto tasks = reinterpret_cast<__gm__ int32_t *>(queue) + tile * 3;
  if constexpr (vector) {
    CrossCoreWaitFlag<2, PIPE_MTE2>(0);
  }
  if (Program::Run<vector>(tasks[vector ? 1 + lane : 0], worker, lane) != Program::Completion::Worker) {
    AscendC::Trap();
  }
  if constexpr (!vector) {
    CrossCoreSetFlag<2, PIPE_FIX>(0);
  }
}
