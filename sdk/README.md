# HyperMulticore SDK 离线构建计划

开发包提供组件清单解析、Program 接口校验和构建依赖选择。Python 3.11 及以上使用标准库，Python 3.10 额外依赖 tomli。
生成计划不需要主仓源码、Torch、CANN、设备或网络。当前没有接管主仓编译入口，也不编译和加载算子。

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

## 验证

从主仓根目录运行 `python -m pytest sdk/tests -q`，或在 SDK 目录运行 `python -m pytest -q`。
该套件独立于主仓 `tests/ut`。测试在临时目录构造组件和锁，覆盖独立导入、错误输入、版本冲突、单组件与多架构组合。
[组合选择用例](tests/test_resolve.py) 使用模拟声明，不代表真实算子已完成独立选编或设备验收。
