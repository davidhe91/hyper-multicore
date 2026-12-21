# HyperMulticore SDK 离线构建计划

开发包提供组件清单解析、Program 接口校验和构建依赖选择。Python 3.11 及以上使用标准库，Python 3.10 额外依赖 tomli。
生成计划不需要主仓源码、Torch、CANN、设备或网络。设备编译和加载由组件的构建脚本与运行环境负责。

## 设备头文件

通过 CMake 安装后使用 `find_package(HmcSdk CONFIG REQUIRED)`。通用运行时依赖 `HmcSdk::core`，
使用单边通信原语的设备目标链接 `HmcSdk::device`，例如包含 `<hmc_sdk/comm/data_plane/rma.h>`。
通信设备编译还需由调用方提供 CANN 和 SHMEM 的头文件与对应库。仅解析清单或使用不含通信的组件无需 SHMEM。
Python wheel 的头文件目录是 `hmc_sdk/include`，不随包提供设备驱动或 CANN。

## 读取组件

可将本目录独立复制到开发机，在本目录执行 `python -m pip install .`。
每个组件有一份 `component.toml`。参考 [Scale 任务声明](tests/fixtures/scale/component.toml)。
测试中的源文件由 [夹具](tests/conftest.py) 在临时目录生成，只用于检查声明与文件边界。

下面的例子从开发者提供的目录读取清单。假设该组件只依赖 core，调用方应从自己的依赖锁取得对应版本的源码及适配摘要。

```python
from pathlib import Path

from hmc_sdk import Provider, load_component, resolve


def plan_component(root: Path, core_sha256: str, output: Path):
    component = load_component(root)
    core = Provider("core", "1", core_sha256, ("arch22", "arch35"))
    plan = resolve([component], ["arch35"], lock=[core])
    output.write_text(plan.to_json(), encoding="utf-8")
    return plan.fingerprint
```

### 清单约束

- `sdk_api = "1"`。组件以 namespace 和 name 唯一标识。version 参与计划身份，同一产品不能装配这个组件的两个版本。
- `sources` 列出公共 host、device、torch 文件，python 文件或目录、include_dirs 目录和有序 patches。runtime_files 列出部署资源文件。
  使用组件内相对路径。目录参与递归摘要，避免把缓存、其他组件或仅限部分架构的源放入公共目录。
- 每个 Program 声明 entry、executor、layout、端口、Host 和 Device 入口及协议。可通过 host_sources 和 device_sources 补充私有源。
  缺省 targets 继承组件目标，显式指定时只允许子集。每个选中目标都需要至少一个可用入口。
- native 不使用任务表，pipeline 可使用固定流水，queued 必须有任务。Task 的 local_id 为 uint32，保留 0 和 10。
  ID 在单个 Program 内唯一。单任务声明一个 cube 或 vector。完成者为 worker 或 provider，ordered 仅供 pipeline 使用。
- 端口按顺序绑定。shape 的空数组表示标量，符号维度用标识符表示。alignment_bytes 为正的二次幂。
  私有原语在 programs.primitives 声明，Task 按名称引用。原语没有任务编号和独立完成事件。
- 解析不执行业务代码。lower、device_impl 和导出符号只校验声明与引用关系，符号是否实际存在须由后续编译、链接与加载验证。

## 依赖选择与计划复用

`resolve(components, targets, *, lock, features, variants, toolchain)` 接收已解析的快照。
组件和入口的 requires、额外指定的 features 都引用显式提供的 Provider，形式为名称或 `名称@精确版本`。
lock 中每个名称只有一份锁定记录，sha256 为 64 位小写十六进制摘要。解析器不下载或验证远端源码。
传入的 FrameworkVariant 使用规范化的 Torch、PTA release 和 C++ ABI，选择键不能重复。

- 各目标分别解析依赖，依赖先于使用者。缺失、版本冲突、环和架构不匹配都会终止选择。
- host_entries 和 host_sources 为所有选中入口的并集。各目标的 device_sources、providers 和 excluded 单独记录。
  组件和目标的输入顺序不影响结果，端口顺序、补丁顺序和源码内容影响结果。
- `link_program(component, entry, target)` 返回映射身份。用新句柄的 `check_compatible(old_handle)` 检查旧任务表。
  任务映射相同不代表源码相同。源码变化后重新加载组件，再比较完整计划的 fingerprint。
  调用方必须提供真实的 toolchain 标识和适配器选择，才能将计划用于对应环境的比较。

## 运行时边界和 C++ 接入

`hmc_sdk.core.abi` 声明字节布局、事件和设备核类型。`hmc_sdk.core.runtime` 分配、校验与序列化运行时，
`hmc_sdk.core.worker_queues` 将调度结果安装为稠密或显式队列。业务任务号、动态操作号和私有 tiling 由程序定义。
下面的空表可在无设备环境中检查部署双方约定的版本和容量。

```python
from hmc_sdk.core.abi import RUNTIME_PROTOCOL_VERSION
from hmc_sdk.core.runtime import allocate_runtime_config, serialize_runtime_config

cfg = allocate_runtime_config(16, group_count=0, num_workers=2)
cfg.protocol_version = RUNTIME_PROTOCOL_VERSION
image = serialize_runtime_config(cfg)
```

队列中的任务由组件填写。提交前调用 `validate_runtime_queues(cfg)` 校验索引和事件范围。
使用固定流水时包含 `hmc_sdk/runtime/aiv_pipeline_worker.h`；图调度使用 `hmc_sdk/runtime/program_worker.h`。
程序提供 tiling、事件、诊断缓冲区位置和 `ExecuteComputeKernel`。默认协议只处理本地事件。
若传输提供方已负责发布完成，组件需要提供自己的完成策略，防止重复发布。
设备头文件需要配套的编译器和 CANN 头文件。两个 CMake 目标都只导出头文件，没有常驻动态库。

从独立 SDK 源目录构建并安装 C++ 头文件。

```bash
cmake -S . -B /tmp/hmc-build -DCMAKE_INSTALL_PREFIX=/tmp/hmc-install
cmake --build /tmp/hmc-build
ctest --test-dir /tmp/hmc-build --output-on-failure
cmake --install /tmp/hmc-build
```

消费项目在配置时传入 `-DCMAKE_PREFIX_PATH=/tmp/hmc-install`。
使用 `find_package(HmcSdk 0.1 CONFIG REQUIRED)` 后，可通过 `target_link_libraries(my_host PRIVATE HmcSdk::core)`
获得 Host 边界检查头文件。设备目标可使用 `HmcSdk::device`。目标不引入框架或通信库。
Python 的运行时随 SDK wheel 安装，CMake 安装只提供 C++ 部分。

## 通信队列与运行时租约

`hmc_sdk.providers.comm` 提供主机端机制。导入模块和编排队列无需加载通信后端。
算子决定参与者、可用工作核及允许并行读的任务。下面的工作核编号仅作示例。

```python
from hmc_sdk.providers.comm.peers import PeerWorkers, validate_channel_owners

workers = PeerWorkers(rank=1, size=4, workers=(2, 6))
owner = workers.worker(peer=2, fragment=0)
validate_channel_owners([(2, 0, owner), (2, 1, owner)])
```

将完整计划中所有独占队列的 `(peer, channel, worker)` 交给同一次校验。
仅独立读取可指定 `independent_read=True`。提交和等待同一物理队列的操作须归属于同一工作核。

`hmc_sdk.providers.comm.lease.RuntimeLease(runtime, group, device)` 接收实现
`root_members`、`acquire` 和 `release` 的后端。资源所有者串行管理租约，重用前调用
`check_binding(group, device)` 校验成员顺序和设备。`acquire(heap_bytes)` 仅在新增引用时返回 True。
确认读者完成并回收分配后调用 `release()`。释放失败时保留引用。
设备传输、远端可见性和对称分配仍由实际通信后端负责，SDK 离线包不包含 SHMEM 二进制。

`PeerStreamBatch` 使用调用方提供的流池和启动事件。同一对端在一轮中复用同一条流，每条活动流只等待一次启动事件。
发布完成或部分提交失败时调用 `record_completion()` 并传入事件工厂。组件在回收或复用存储前等待返回的所有事件。
这些本地事件不能替代远端读者的确认。

## 编排本地静态任务

组件选择执行顺序和分片规则。使用 DAG 时，先调用 `graph.propagate_splits(partition)`，
再把选好的 `builder(node, writer)` 传给 `hmc_sdk.core.writer.compile_plan`。
每个节点可以写入多个批次，合计任务数必须与节点声明一致。不同组件的策略名称相互独立。
[自定义编排示例](tests/test_writer.py) 在相同的输入上分别使用正序和逆序。

固定布局也可以直接填写批次。下面的生产阶段分成三片，最后一片只有一行。
两个消费者均须等到事件 0 的三次完成通知才能执行。核类型和任务编号由调用方约定。

```python
from hmc_sdk.core.graph import TilePartition
from hmc_sdk.core.writer import PlanWriter

tiles = TilePartition(extent=65, tile=32)
writer = PlanWriter(workers={1: 1, 2: 2}, task_capacity=tiles.count + 2, event_capacity=1)
writer.emit(1, 101, tiles.count, tiles.tile, signals=0)
writer.emit(2, 102, 2, 1, waits=0)
plan = writer.finalize()
assert plan.thresholds == ((0, 3),)
```

此处 `task_capacity` 为应写满的任务总数。事件编号从零开始，小于 `event_capacity`。
`None` 表示该任务没有等待或发布事件。`reorder` 仅接受同一核类型下的完整排列。
`finalize` 按同类核数和固定步长检查各队列能否推进，返回只读计划。无论检查成功或失败，该写入器都不能再次提交或修改。
该检查适用于本地 FIFO 队列，不覆盖动态抢占、跨设备事件或通信可见性。

## 仓外独立交付

下列命令适用于本地计算、一个 Python 模块加载一个 C 接口共享库的组件。
编译机需要组件的编译工具链，交付命令还需要 wheel。示例从 SDK 源目录开始，先激活 CANN。
只执行自己信任的 `build.py`。多个组件在 plan 和 build 两步各自重复传入 `--component`。

```bash
python -m pip install '.[delivery]'
work=$(mktemp -d)
cp -R examples/scale "$work/my_op"
cd "$work"
hmc-sdk plan --component my_op --target arch35 --toolchain cann-9.2.0 --out plan.json
hmc-sdk build --component my_op --plan plan.json --toolchain cann-9.2.0 --workdir build
hmc-sdk package --workdir build --name acme_scale --version 1.0.0 --out dist
hmc-sdk verify --product dist/acme_scale-*.whl --target arch35
```

- `plan` 只读清单和文件。工具链标识由调用者按实际环境填写。计划与 SDK、目标和源码摘要绑定。
- `build` 要求新的仓外目录，重新解析清单后执行每个组件的 `build.py --target ARCH --output DIR`。
  每个脚本作为唯一 Host 源声明，产出 `lib<组件名>.so`。每个组件声明一个顶层 Python 文件，
  例如 `acme_scale.py` 将作为 `acme_scale/__init__.py` 部署，通过相对文件位置查找同目录库。
- `package` 校验中间文件清单和 ELF 类型。只交付 Python 外观和共享库，构建对象、SDK 和头文件不进入包。
  不同设备目标使用不同的发行版本或输出目录。生成的 Linux 平台标签不区分设备架构。
- `verify` 校验设备目标、文件集合、RECORD 和摘要。它不执行组件，也不验证发布人身份。
  模型环境需预装组件所用的框架、CANN 和驱动。在没有安装开发 SDK 的新环境中验证实际部署。

```bash
python -m pip install --no-deps dist/acme_scale-*.whl
python -c 'from acme_scale import capacity; print(capacity())'
```

该交付路径仅适用于与 Python ABI 无关的 C 接口和本机 Linux 平台。
带通信、独立框架扩展、额外运行资源或外部补丁的组件需要自己的提供方和适配器构建流程。
设备数值验证仍需在目标机执行。下节也给出了直接使用组件脚本的方式。

## 仓外开发和部署 Scale

[完整示例](examples/scale) 用同一份私有乘法原语实现 FP32 正向 `y = alpha * x` 和输入梯度
`dx = alpha * dy`。系数是常量，不求系数梯度。两个 Program 都使用局部任务号 101。
各自的清单定义端口、实现和完成方。`bind_dispatch` 显式绑定 Host 函数，
`compile` 按入口创建独立计划，`device_header` 校验计划身份并生成静态分发。
`labels.json` 保留每个入口的版本摘要和任务名称，供离线解码。

使用带 CANN 编译器的开发环境，在 SDK 目录执行以下命令。
`CANN_ROOT` 指包含 `set_env.sh` 的安装目录。按设备选择 `arch35` 或 `arch22`，分别构建。

```bash
source "$CANN_ROOT/set_env.sh"
python -m pip install .
work=$(mktemp -d)
cp -R examples/scale "$work/scale"
cd "$work/scale"
python build.py --target arch35 --output "$work/out"
mkdir "$work/deploy"
cp "$work/out/libscale.so" acme_scale.py verify.py "$work/deploy/"
```

将 deploy 目录复制到目标机。使用已配置 CANN、驱动、torch 和 torch_npu 的运行环境，
在该目录执行 `python verify.py`，验证空输入、整块、尾块、跨流、反向梯度和非法输入。
运行时无需安装 SDK 或 HyperMulticore。默认最多处理 2051 个元素，每块 256 个。
在构建命令中传入 `--elements N` 可以改变容量。输入超过容量时会在启动前报错。

```python
import torch
from acme_scale import scale

x = torch.randn(4, 128, device="npu", requires_grad=True)
y = scale(x, 2.0)
y.sum().backward()
torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))
```

`hmc_sdk.build.include_dir()` 提供已安装的设备头文件路径。
`HmcSdk::RunLocalTiles` 按调用方给出的 worker 编号和数量遍历独立块，只接受由本地 worker 完成的任务。
带依赖事件、远端完成通知或有序流水的算子应使用自己的执行协议。
示例动态库提供 C 入口，PyTorch 绑定和一阶自动求导由组件自己的 `acme_scale.py` 提供。

## 验证

从主仓根目录运行 `python -m pytest sdk/tests -q`，或在 SDK 目录运行 `python -m pytest -q`。
该套件独立于主仓 `tests/ut`。测试在临时目录构造组件和锁，覆盖独立导入、错误输入、版本冲突、单组件与多架构组合。
[组合选择用例](tests/test_resolve.py) 使用模拟声明，不代表真实算子已完成独立选编或设备验收。
