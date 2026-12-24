# 算子可用的 SDK 接口清单 · v1

先选使用阶段，再核对能力。**算子只能通过本清单列出的 SDK 入口使用公共能力。** 一个符号能被导入、在源码中可见或随其他组件装入同一包，都不代表当前组件获准使用它。此约束只管跨 SDK 边界的依赖。组件自己的实现、清单中声明的自有扩展、框架和第三方依赖仍按各自的契约管理。

清单以 Python 模块和导出名、构建回调和上下文、原生目标和头文件为单位。公开类型包括其文档化的操作、数据字段及枚举值。禁止访问下划线私有成员、实现子模块、内部单例和未声明的传递依赖。头文件只承诺自身提供的公开声明，不授予对其内部辅助实现和间接包含文件的依赖权。无须逐项登记组件的业务 Task、模板或本地原语。

| 使用位置 | 入口 | 最小检查 |
| --- | --- | --- |
| 开发机的外部工具 | `hmc-sdk`、`hmc_sdk` | SDK 独立安装，生成、规划和构建不依赖主仓 |
| 组件构建回调 | `hmc_sdk.build.context` | 指定 `build_api = "1"`，仅访问上下文及已声明输入 |
| 部署包中的 Python | `hyper_multicore` | 按当前组件自己的声明选择，在卸载开发 SDK 的环境验证 |
| Host 与 Device | `HmcSdk::core`、`HmcSdk::device`、公开头 | 核对目标和通信依赖，单选及与其他组件合选均可构建 |

## 1. 部署期 Python

从表中所列模块直接导入。基础入口随原生包提供。`module`、`typed_tiling`、`parameter_precision` 在原生配方的 `capabilities` 中按需选择。`shmem` 来自组件或程序的通信依赖，还需核对实际目标支持。下表按可用条件拆分，同一模块可以出现多行。

组件之间传递需要的公开符号或业务对象。不要将整个 SDK 模块作为业务回调的参数、缺省值或对象成员，
也不要通过容器或实例方法转交模块。构建时检查本地别名、重导出和函数返回的模块，拒绝无法确认接收方的模块传递。
公开 SDK 接口按其签名接收的模块参数应通过直接导入的接口传入。

安装态的 `hyper_multicore.runtime.__all__` 由所选组件在实际目标上声明的能力合并生成。
只声明 `module` 可使用模块与资源持有者。调用 `device_ub_bytes` 的组件还要声明 `shmem` 依赖，
即使合选包中的其他组件已提供该能力。

| 使用条件 | 导入模块 | 功能 | 公开名 |
| --- | --- | --- | --- |
| 基础 | `hyper_multicore` | 模块入口 | `diagnostics`、`runtime`、`scheduler`、`torch` |
| 基础 | `hyper_multicore.runtime` | 设备、变体和装载 | `CoreSpec`、`DEFAULT_CORE_SPEC`、`get_device_core_spec`、`load_native`、`load_torch_npu`、`query_npu_arch`、`validate_native_compatibility` |
| 基础 | `hyper_multicore.runtime` | 程序、任务与编排 | `PlanWriter`、`TaskBinding`、`TilePartition`、`program_tasks`、`task_binding` |
| 基础 | `hyper_multicore.runtime` | 标准计划、执行和诊断会话 | `prepare_execution_plan`、`execute_plan`、`active_session` |
| 基础 | `hyper_multicore.scheduler` | 依赖图与切分 | `ComputeGraph`、`DynamicType`、`OpType`、`OperatorNode`、`SplitSpec`、`TensorEffect`、`TensorSpec` |
| 基础 | `hyper_multicore.scheduler` | 运行时与任务描述 | `RuntimeConfigC`、`SwiGluTilingDataC`、`TaskAiCoreType`、`TaskDescC`、`TaskType`、`TensorDescC` |
| 基础 | `hyper_multicore.scheduler` | 创建、复制与校验 | `align_event_capacity`、`allocate_runtime_config`、`build_runtime_config`、`copy_runtime_config`、`event_pair`、`serialize_runtime_config`、`validate_runtime_queues`、`validate_task_bounds` |
| 基础 | `hyper_multicore.scheduler` | 队列编排与序列化 | `install_strided_worker_queues`、`install_worker_queues`、`place_vector_candidates`、`serialize_worker_queues`、`worker_tasks` |
| 基础 | `hyper_multicore.scheduler` | 容量、协议与布局常量 | `ACTIVATION_TASKS`、`ATOMIC_ADD_VALUE_LEN`、`EVENT_INVALID_ID`、`EVENT_PAIR_FLAG`、`EXPLICIT_QUEUE_LAYOUT`、`EXPLICIT_QUEUE_LAYOUTS`、`FAST_DEPENDENCY_POLL_INTERVAL_US`、`INVALID_PROFILE_OWNER_ID`、`MAX_READY_LOOKAHEAD`、`MAX_TENSOR_DIMS`、`MIN_EVENT_CAPACITY`、`READY_CACHE_LINE_BYTES`、`RUNTIME_HEADER_BYTES`、`SITU_RUNTIME_PROTOCOL_VERSION`、`SITU_TASKS`、`SPLIT_QUEUE_LAYOUT`、`WAIT_HEAD` |
| 基础 | `hyper_multicore.diagnostics` | 诊断、采集与校验 | `DiagnosticAction`、`MegaKernelDiagnostics`、`TaskDumpTensorView`、`TaskDumpTensorViewContext`、`bind_graph_tensor_ports`、`is_tensor_dump_active`、`operator_stage_name`、`prepare_mega_kernel_diagnostics`、`schedule`、`validate_mega_kernel_diagnostic_contract` |
| 基础 | `hyper_multicore.torch` | 组件原生绑定 | `ops` |
| module | `hyper_multicore.runtime` | 设备与运行资源 | `MulticoreModule`、`RuntimeOwner` |
| parameter_precision | `hyper_multicore.runtime` | 设备与运行资源 | `preserve_fp32_parameters` |
| typed_tiling | `hyper_multicore` | 模块入口 | `tasks` |
| typed_tiling | `hyper_multicore.tasks` | 填充与类型化 tiling | `FillConfig`、`fill_task_block`、`quant_batch_matmul_tiling`、`tiling_cache_context`、`typed_tiling` |
| shmem | `hyper_multicore` | 模块入口 | `shmem` |
| shmem | `hyper_multicore.runtime` | 设备与运行资源 | `device_ub_bytes` |
| shmem | `hyper_multicore.shmem` | 通信根、内存与同步 | `acquire`、`all_gather`、`barrier`、`debug_state`、`empty`、`free`、`get`、`host_barrier`、`put`、`release`、`root_members`、`runtime`、`signal`、`wait_signal` |
| shmem | `hyper_multicore.shmem.runtime` | 根、分配与重启 | `AllocationReplacement`、`AllocationSpec`、`RestartResult`、`RuntimeLease`、`collective`、`is_healthy`、`restart` |
| shmem | `hyper_multicore.shmem.runtime` | 变体、资源与传输选择 | `ComponentResources`、`SHMEM_DEPENDENCIES`、`component_resources`、`requested_transport`、`runtime_transport`、`select_shmem_backend` |
| shmem | `hyper_multicore.shmem.runtime` | 对端、流、队列与传输 | `PeerStreamBatch`、`PeerWorkers`、`ShmemTaskPartition`、`ShmemTransferEngine`、`ShmemTransferOptions`、`put_sdma`、`rank_order`、`set_transfer_engine`、`validate_channel_owners` |

**动态扩展**　`hyper_multicore.torch.ops` 仅允许本组件在 `symbols` 中声明的绑定。程序的任务号和名称按入口、目标与任务表版本解析。组件自有 Python 文件必须属于自身部署清单，同名的公共命名空间不会赋予跨组件访问权。

### 常用对象的操作与时序

| 对象 | 操作 | 约束 |
| --- | --- | --- |
| `ComputeGraph` | `add_op`、`add_edge`、`get_op`、`topological_sort`、`propagate_splits` | 组件确定依赖、切分和模板选择，SDK 表达图 |
| `PlanWriter` | `emit`、`spans`、`count`、`reorder`、`finalize` | 只在声明的 worker 和容量内写任务，完成前检查本地队列 |
| `MulticoreModule` | `share_execution_resources`、`resource_specification`、`resources_shared`、`set_resource_compatibility_key`、`execution_resources`、`bound_resources`、`reject_execution_binding`、`close` | 先约定共享关系，再绑定，最后按组关闭 |
| 模块实现的回调 | `resource_root`、`resource_signature`、`create_execution_resources`、`abort_execution_resources`、`runtime_owner` | 工作区提供 `lifecycle_signature`、`can_close`、`close`，`RuntimeOwner` 提供 `detach_runtime` |
| `RuntimeLease` | `root_group`、`members`、`device`、`attached`、`check_binding`、`acquire`、`release` | 固定成员顺序和设备。仅初次创建根时应用队列偏好，显式环境配置优先，省略堆大小不取消偏好 |
| `PeerWorkers`、`PeerStreamBatch` | `local_workers`、`worker`，以及 `for_peer`、`record_completion` | 组件解析本地协议并列出每个实际使用的对端和物理队列，再交给 `validate_channel_owners` 检查 |
| `shmem.runtime.collective` | `exchange`、`collective_call`、`failure_report`、`format_collective_failures`、`CollectiveConvergenceError` | 通过 `from hyper_multicore.shmem.runtime import collective` 取得，各参与者按相同顺序协商 |

例如组件只用图和队列时可直接导入 `from hyper_multicore.scheduler import ComputeGraph`。需要通信时，先声明 `shmem` 再用 `from hyper_multicore.shmem.runtime import RuntimeLease`。不能从实现文件或其他组件取得同一对象。资源回调的参数与失败处理见 [Torch 模块的执行资源](../README.md#torch-模块的执行资源)。

## 2. 构建回调

组件插件只可从 `hmc_sdk.build.context` 导入以下两种类型。回调由 SDK 调用，不能从插件导入 SDK 构建实现或使用下一节的离线工具作为隐式依赖。

| 接口 | 成员 |
| --- | --- |
| `NativeBuildContext` | `api_version`、`socs`、`workspace`、`targets`、`host_output`、`run_python`、`check_library`、`layout`、`export_headers`、`variant`、`cxx_standard` |
| `CommunicationTarget` | `backend`、`npu_arch`、`includes`、`library_dir`、`libraries`、`device_output`、`adapter_output` |

按需实现 `common_artifacts(ctx)`、`shared_host(ctx)`、`torch_definitions(ctx)`、`adapter(ctx)`、`capabilities(backend, socs)`。输出仅写往上下文分配的本组件位置。可选字段需先检查是否可用。资源通过已声明的键和 `export_headers` 取得，具体用法见 [SDK 使用说明](../README.md)。

## 3. 离线开发工具

`hmc-sdk init` 创建项目，`native` 编译一个或多个原生组件。独立 C ABI 交付使用 `plan`、`build`、`package`、`verify`。以下入口供开发机上的工具和离线规划使用，部署包不要求安装它们。

| 模块 | 公开名 |
| --- | --- |
| `hmc_sdk` | `BuildPlan`、`ComponentSpec`、`FrameworkVariant`、`ProgramSpec`、`Provider`、`SDK_API_VERSION`、`link_program`、`load_component`、`resolve` |
| `hmc_sdk.build` | `include_dir` |
| `hmc_sdk.build.native` | `initialize` |
| `hmc_sdk.build.dispatch` | `DispatchTable`、`ProgramPlan`、`bind_dispatch` |
| `hmc_sdk.build.delivery` | `package`、`verify` |
| `hmc_sdk.core.abi` | `ATOMIC_ADD_VALUE_LEN`、`DEFAULT_DEPENDENCY_POLL_INTERVAL_US`、`DynamicDataC`、`EVENT_INVALID_ID`、`EVENT_PAIR_FLAG`、`EventDescC`、`EventType`、`GROUP_LIST_CACHE_LINE_BYTES`、`INVALID_PROFILE_DESC_ID`、`INVALID_PROFILE_OWNER_ID`、`MAX_INPUTS_PER_TASK`、`MAX_OUTPUTS_PER_TASK`、`MAX_TENSOR_DIMS`、`MIN_CUBE_WORKER_CAPACITY`、`MIN_EVENT_CAPACITY`、`MIN_GROUP_LIST_CAPACITY`、`READY_CACHE_LINE_BYTES`、`RUNTIME_PROTOCOL_VERSION`、`RuntimeConfigC`、`TaskAiCoreType`、`TaskDescC`、`TensorDescC`、`align_event_capacity`、`event_pair` |
| `hmc_sdk.core.graph` | `ComputeGraph`、`OperatorNode`、`SplitSpec`、`TensorEffect`、`TensorSpec`、`TilePartition` |
| `hmc_sdk.core.layout` | `DenseLayout` |
| `hmc_sdk.core.queues` | `EXPLICIT_QUEUE_LAYOUT`、`EXPLICIT_QUEUE_LAYOUTS`、`FIFO_CANDIDATE_QUEUE_LAYOUT`、`MAX_READY_LOOKAHEAD`、`PRIORITY_QUEUE_LAYOUT`、`Placement`、`QueueView`、`RESCAN_WINDOW`、`SPLIT_QUEUE_LAYOUT`、`WAIT_HEAD`、`WorkerTasks`、`encode_queues`、`place_queues`、`place_vector_candidates`、`read_queue`、`strided_views` |
| `hmc_sdk.core.resources` | `CoreSpec` |
| `hmc_sdk.core.runtime` | `RUNTIME_FIXED_BYTES`、`RUNTIME_HEADER_BYTES`、`TASK_DESC_SIZE`、`allocate_runtime_config`、`copy_runtime_config`、`runtime_config_serialized_size`、`runtime_config_task_capacity`、`runtime_cube_worker_capacity`、`serialize_runtime_config`、`validate_runtime_queues`、`validate_task_bounds`、`worker_group_capacity` |
| `hmc_sdk.core.worker_queues` | `EXPLICIT_QUEUE_LAYOUT`、`EXPLICIT_QUEUE_LAYOUTS`、`FIFO_CANDIDATE_QUEUE_LAYOUT`、`MAX_READY_LOOKAHEAD`、`PRIORITY_QUEUE_LAYOUT`、`RESCAN_WINDOW`、`SPLIT_QUEUE_LAYOUT`、`WAIT_HEAD`、`WorkerQueueC`、`install_strided_worker_queues`、`install_worker_queues`、`place_vector_candidates`、`serialize_worker_queues`、`worker_queue_bounds`、`worker_tasks` |
| `hmc_sdk.core.writer` | `Plan`、`PlanWriter`、`TaskSpan`、`compile_plan` |
| `hmc_sdk.providers.comm.lease` | `CommunicationRuntime`、`RuntimeLease` |
| `hmc_sdk.providers.comm.options` | `ShmemTaskPartition`、`ShmemTransferEngine`、`ShmemTransferOptions`、`TransferDescriptor`、`set_transfer_engine` |
| `hmc_sdk.providers.comm.peers` | `PeerWorkers`、`rank_order`、`validate_channel_owners` |
| `hmc_sdk.providers.comm.streams` | `PeerStreamBatch` |

`DispatchTable` 提供 `symbol`、`labels`、`compile` 和 `device_header`。离线 `PlanWriter` 与部署期接受同一类任务，`compile_plan` 接收组件选择的 Builder。设备型号、形状和精度如何影响策略由组件决定。SDK 不注册面向某个算子的全局评分器。

## 4. 原生接口

使用 `find_package(HmcSdk CONFIG REQUIRED)` 或 `hmc_sdk.build.include_dir()`。以下为允许直接引用的完整头名。通用目标提供布局和边界，设备目标提供执行与通信头。设备目标不自动链接通信库。使用通信头的程序必须选择 `shmem`，并在相应后端验证。组件自己的生成头、已声明的第三方资源和工具链头文件有各自的所有权。

| 能力 | 公开头 |
| --- | --- |
| 通信后端 | `<hmc_sdk/comm/cann/device.h>` |
| 通信后端 | `<hmc_sdk/comm/cann/signal.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/dual_qp_put.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/dual_qp_rma.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/dual_qp_split.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/generation.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/mte_rma.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/rma.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/sync.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/transfer_chunking.h>` |
| 通信数据面 | `<hmc_sdk/comm/data_plane/udma_gather.h>` |
| 本地分块与计算 | `<hmc_sdk/local_tiles.h>` |
| 设备 worker 与队列 | `<hmc_sdk/runtime/aiv_pipeline_worker.h>` |
| 诊断 | `<hmc_sdk/runtime/cycle_trace_recorder.h>` |
| 运行时 ABI、读取与容量 | `<hmc_sdk/runtime/graph_runtime_reader.h>` |
| 本地分块与计算 | `<hmc_sdk/runtime/mm_tile.h>` |
| 运行时 ABI、读取与容量 | `<hmc_sdk/runtime/native_runtime_reader.h>` |
| 设备 worker 与队列 | `<hmc_sdk/runtime/program_worker.h>` |
| 运行时 ABI、读取与容量 | `<hmc_sdk/runtime/runtime_config.hpp>` |
| 运行时 ABI、读取与容量 | `<hmc_sdk/runtime/runtime_storage_bounds.h>` |
| 运行时 ABI、读取与容量 | `<hmc_sdk/runtime/runtime_storage_bounds_host.h>` |
| 诊断 | `<hmc_sdk/runtime/task_tensor_dump.h>` |
| 设备 worker 与队列 | `<hmc_sdk/runtime/worker_ready_queue.h>` |

## 5. 修改清单与验收

1. 组件独有的行为放在本地。提出新的公共入口时，先在[开发契约](CONTRACT.md)中确认所有权，说明输入单位、完成与错误条件、目标限制、默认行为及兼容策略。
2. 同一变更更新导出、能力选择、此清单、正反例和交付输入。降级或移除入口需按版本策略处理。禁止为通过校验直接公开内部对象。
3. 执行 `python -m pytest -q sdk/tests`。清单测试核对部署入口的能力组合、离线导入名、构建上下文字段和公开头集合。再验证组件单选、合选及仓外安装，不得从另一个组件借用能力。
4. 清单是评审与兼容依据。构建器的静态检查仅覆盖可解析的访问，无法证明任意动态导入、反射或 C++ 传递包含均符合约束。这些写法同样受清单约束。

## 6. 标准执行与采集

`runtime.prepare_execution_plan` 与 `diagnostics.prepare_mega_kernel_diagnostics` 指向同一实现。
`runtime.execute_plan(plan, submit, parameters, *, direction, event_counters=None, ordinary=None, tags=None, annotation_factory=None, profile_only=False)`
管理一次执行。参数顺序、惰性回调、普通 ABI 占位和采集验证见[开发指南](development.md)。

组件按[结构化接口清单](api.json)的版本、目标、阶段和所选能力使用接口。清单中的 `base` 默认可用，
其他分组按组件声明及目标决定。修改接口时在同一变更中更新清单、实现、文档与正反例。
