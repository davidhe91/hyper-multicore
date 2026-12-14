# MXFP8 反向梯度借核：历史验证与集成范围

本次新增 `MegaMoeSchedulerOptions(gradient_borrow_experts=4)`，在输入重算与反向主 kernel 合并后，
把最后四个本地专家的一半既有融合梯度任务放到通信 Vector 组。配置默认关闭，不改变模型数学或通信精度。

```python
from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions

tuning = MegaMoeTuningOptions(
    dispatch_mode="pull",
    scheduler=MegaMoeSchedulerOptions(
        queue_ready_lookahead=8,
        prioritize_routed=True,
        gradient_borrow_experts=4,
    ),
)
# 传给 precision="mxfp8"、recompute_options.permute=True 的 MegaMoeExperts。
# 要求 ascend950、32 Cube 核、EP32/EP64，且每卡至少四个本地专家。
```

## 历史 64 卡实验

以下结果来自 2026-12-13 的独立模块实验，源快照基点为 `2fa4b265abfbccaa563e98cf08a24c3952bac9b7`。
当时还使用了输入准备 I2、共享梯度优先和 dX 恢复等实验排程。
本 PR 只把其中的梯度任务借核整理到最新集成分支；没有把这些历史实验开关全部搬入正式实现。
因此历史数字解释优化动机，不能作为本 PR 在最新基线上的实测收益。

| 条件 | 值 |
| --- | --- |
| 模型尺寸 | T4096 / H3584 / I1792 / 共享 I1792 |
| 专家与并行 | E256 / TopK8 / EP32，64 rank、两个 EP 组，每卡八专家 |
| 保持的数值 | MXFP8 Dispatch、BF16 Combine 和输入重放、FP32 dP 与部分权重梯度 |
| 重计算 | 输入重排及激活重算均保留 |
| 数值验证 | 全 64 rank，输出及六项梯度逐位相同，每种排程重复十次 |
| 性能统计 | 无 profiling；每块预热十次、测量四十次；每迭代 MAX64 后汇总 P50 |

| 反向排程 | 耗时 / ms | 模块 MFU |
| --- | ---: | ---: |
| I2，32 个梯度逻辑分区，不借核 | 4.3443 | 75.69% |
| I2，64 个梯度逻辑分区，不借核 | 4.4050 | 74.65% |
| I2，64 个逻辑分区，最后四专家借核 | 4.1012 | 80.18% |

相对历史 32 分区基线，反向耗时缩短 5.59%；相对相同 64 分区但不借核的对照，缩短 6.90%。
MFU 使用每卡 864 TFLOP/s 的 FP8 参考峰值，有效 GMM FLOPs 不计额外重算。
这些是模块结果，不是整网 MFU 或跨 shape 性能保证。

## 实采流水

![相同 shape、rank16、light-b1、step1 的历史反向流水](images/mxfp8_gradient_borrow_20261214.png)

深绿色表示 SwiGLU 梯度、clamp 及双轴量化。优化后部分任务进入原通信 Vector 组，提前为后续 Cube 梯度计算供数。
每条彩带是实际任务时间包络，包含任务内部等待；灰色只标记显式记录的依赖等待。
图中单次采样跨度与上表独立 MAX64 计时属于不同统计，不能混用。
原始采样 SHA256 与统计摘录见 [证据摘要](mxfp8_gradient_borrow_20261214.json)。

## 当前集成验证边界

本次代码基于 `262c886a2c7598e8e2b2fb280dc2c0fd30d69828` 整理，使用显式不可变配置，
不在调用时修改环境变量或替换函数。默认值 `0` 保留原队列。
CPU 用例核对任务完整覆盖、梯度分区 owner、事件计数、逐 owner 传输顺序、序列化、
配置隔离及 Pull 就绪队列可推进性；这些不替代真实设备数值与通信验证。

该集成版本尚未重新完成 64 卡设备数值、持续性能和其他路由负载的回归，PR 应保持 Draft，
完成后再判断是否启用。2026-12-14 夜间的共享输出融合、输入行量化复用和提前共享 FC1
未得到稳定吞吐收益，均未包含在本次代码变更中。
