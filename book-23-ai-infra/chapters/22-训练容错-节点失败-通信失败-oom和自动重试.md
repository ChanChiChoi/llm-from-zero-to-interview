
# 第 22 章 训练容错：节点失败、通信失败、OOM 和自动重试

训练任务遇到故障时，平台需要判断故障影响了什么、有哪些证据、能否恢复以及用户需要采取什么动作。标记为 `failed` 或重新创建进程，都不足以证明训练状态已恢复。

本章聚焦节点与 GPU 故障、通信错误、OOM、数据/checkpoint 问题和自动重试的边界。

## 22.0 故障处理的目标

训练容错要协调四件事：

1. 尽早记录第一个可靠故障信号，而不是只看最后出现的超时；
2. 结合故障阶段和证据区分基础设施、资源、配置、数据、代码和数值问题；
3. 只在有恢复路径时执行重试，并限制总体重试预算；
4. 恢复后确认应用状态、数据进度和 checkpoint 来源，而不只是确认进程已启动。

一次通信 timeout 可能由节点掉线、其他 rank OOM 或初始化配置错误引起。故障分类应允许保留“根因未确认”，避免把相关现象直接当成原因。

## 22.1 先区分不同重启和重试层

训练系统可能有多层恢复机制：

- 容器退出后由 kubelet 根据 Pod `restartPolicy` 在同一 Pod 中重启容器；
- Kubernetes Job controller 根据失败策略和 `backoffLimit` 创建替代 Pod；
- `torchrun` 在 worker 失败时重启整个 worker group；
- 平台控制器创建新的 attempt，并重新申请资源。

这些动作的对象、计数和状态都不同。Kubernetes 的 retry 不会替应用恢复 optimizer 或数据游标；`torchrun` 重新启动 worker group 也要求训练代码自行从 checkpoint 加载进度。多层预算要明确协调，否则单个提交可能因为重试嵌套而执行过多次。（见 [Kubernetes Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/) 和 [PyTorch Elastic Launch](https://docs.pytorch.org/docs/stable/elastic/run.html)）

平台应记录 `job_id`、`attempt_id`、容器/Pod restart、worker group restart 和恢复来源。可见的“第几次重试”必须说明它指哪一层。

## 22.2 节点和 GPU 故障

节点故障可能表现为 Pod Unknown/Failed、worker 失联、设备不再可见或系统事件。单个 rank 退出后，其余 rank 也可能因 collective 等待而报超时。调查时应将节点事件、worker 首个退出记录、GPU/驱动诊断、网络状态及最近 checkpoint 时间线对齐。

GPU 或节点是否隔离，应根据硬件和系统证据做受控决策。一次用户代码 OOM 不足以把节点拉黑；某种硬件错误、诊断结果或跨多个任务重复的相关失败，可以提高隔离置信度。隔离后还要记录恢复时间和人工复核结果，避免把偶发应用问题演变成资源池误伤。

节点被替换后，平台可重新安排 worker group，但恢复训练需要从已提交 checkpoint 启动。若任务不支持恢复，平台应明确标记为失败或经用户选择从头重跑，不要把 Pod 创建成功描述成训练恢复成功。

## 22.3 通信和 NCCL 故障

通信故障可能发生在 rendezvous、process group 初始化或训练 collective 阶段。可能的证据包括：

- 首个退出的 worker/rank 和退出码；
- 其他 rank 的等待栈或 NCCL 错误日志；
- 节点、设备和网络接口状态；
- NCCL diagnostics、网络 fabric 检查和通信性能变化；
- 同一时间的 OOM、Pod 被终止或网络策略事件。

NCCL 文档建议从 diagnostics 和系统检查开始缩小范围，再调整通信参数；其 diagnostics 可验证部分实际通信路径，但不能覆盖应用代码所有状态或未来通信。先运行相应诊断并保留输出，再依据结果采取措施。（见 [NCCL Troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html) 和 [NCCL Diagnostics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/diagnostics.html)）

不要因一次 timeout 就断定“网络坏了”，也不要长期保留为排查临时设置的 NCCL debug/tuning 变量。若最早失败的是某个 worker 的 OOM，其他 rank 随后报 collective timeout，恢复策略应针对先发生的 OOM，而不是只改网络参数。

## 22.4 OOM：先辨认是哪一层内存

OOM 至少可能来自不同层：

- **CUDA allocator OOM**：训练进程收到 CUDA/PyTorch 分配异常；
- **容器或主机内存 OOM**：进程被内核/cgroup 终止，容器状态可能显示 `OOMKilled`；
- **共享内存或 pinned memory 不足**：影响数据加载、通信或异步保存；
- **设备或第三方分配器问题**：未必完全出现在 PyTorch allocator 的统计里。

PyTorch 的 `memory_allocated` 反映活跃张量占用，`memory_reserved` 反映 caching allocator 管理的内存；缓存会在 `nvidia-smi` 中表现为进程仍占用显存。PyTorch memory snapshot 主要跟踪 PyTorch allocator 管理的分配，不保证涵盖直接 CUDA API 或第三方绑定的全部显存。（见 [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html) 和 [Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)）

诊断时应联合查看进程退出状态、容器事件、allocator 统计/快照、GPU 监控和训练阶段。原样重试同一个 OOM 配置通常不会解决根因。平台可给出基于证据的调整建议，或提供新的配置/attempt；若自动调整 batch、精度或并行策略，必须记录变化后的实际配置，不能将它隐瞒为同配置恢复。

## 22.5 数据、存储和 checkpoint 故障

数据路径不存在、权限不足或版本解析失败通常是确定性问题，应在预检或首次访问时清楚失败。瞬时网络或对象存储错误可能适合有界重试。坏样本是否跳过要有明确策略、计数和数据 lineage，不能悄悄丢弃。

checkpoint 错误要先区分写入失败、上传未完成、清单不完整、校验失败、无读取权限和格式不兼容。恢复只能选择已提交且与任务兼容的版本。若最新版本不完整，可以尝试上一个有效版本，但需记录回退的 step/token 和损失进度；若没有有效恢复点，则按平台策略失败或从头开始。

存储重试不应重试无限次，恢复失败也不应把未提交状态当作成功。

## 22.6 数值不稳定与应用错误

loss/gradient 出现 NaN 或 Inf、梯度异常增大或训练指标突然改变，可能来自数据、精度、优化器、代码或恢复状态。应保存发生时间和 step、相关配置快照、worker 日志及最近健康 checkpoint，并区分已确认根因和待验证假设。

对于同一配置下可复现的应用错误，盲目重启通常只会重复失败。平台可以停止训练并提供诊断，或在明确策略下回滚到先前健康状态；若修改学习率、精度、batch 或数据处理，应创建带新配置快照的恢复尝试。

训练状态是否连续应依据 step/token 游标、optimizer/scheduler/RNG/data sampler 状态及任务指标来判断。loss 可能自然变化，不宜用统一固定 epsilon 作为所有训练的恢复通过条件。

## 22.7 Retry 策略与预算

是否重试不是只看错误名称。平台需结合失败阶段、错误证据、最近 checkpoint、数据和权限状态、资源是否可替换及重试代价。

策略可以区分：

- **可重试**：暂态故障有明确恢复条件，且存在可用 checkpoint 或安全重启路径；
- **有条件重试**：需要节点替换、存储恢复或用户确认配置变化；
- **快速失败**：确定性的配置/权限错误、不可兼容 checkpoint、无恢复路径或重复出现的同因故障；
- **待诊断**：证据不足时保留日志和状态，不自动把它归为网络/硬件问题。

设置退避、抖动和总体预算时，要把 Pod/Job、launcher 和平台 attempt 的计数合并考虑。Kubernetes Job 的 `podFailurePolicy` 可以按退出码或 Pod condition 决定 FailJob/Ignore/Count；这属于 Job 控制器策略，平台仍须管理训练恢复语义。（见 [Kubernetes Pod Failure Policy](https://kubernetes.io/docs/concepts/workloads/controllers/job/)）

每次重试应写明触发原因、已执行的自动动作、是否使用了不同节点、恢复 checkpoint、实际配置是否变化，以及需要用户介入的条件。

## 22.8 节点隔离与重试准确性

节点/设备隔离会影响其他任务，应由足够证据支撑。平台可以结合 GPU/驱动诊断、内核和 kubelet 事件、设备消失、网络错误以及跨任务重复症状提高置信度；用户代码异常、OOM 或 checkpoint 不兼容不能直接作为硬件故障证明。

隔离动作要有原因、范围、持续时间、复核责任和恢复条件。若重试迁移到另一节点后成功，也只能说明问题与原环境相关，未必能单独定位到某个硬件部件。

## 22.9 故障报告

故障报告应把观察事实和推断分开：

- 任务、attempt、worker group 和相关 rank；
- 首个已观察到的失败时间、阶段和退出状态；
- 关联的节点/GPU/网络/容器事件；
- NCCL 或 allocator 诊断结果；
- 最近可用 checkpoint 及对应进度；
- 已执行的重试层级、节点替换和配置变化；
- 根因假设、置信度、待确认信息和建议动作。

示例表述：

```text
已确认：rank 3 的容器因 GPU 分配异常退出；其余 worker 随后等待 collective。
待确认：设备异常来自 GPU、驱动还是主机配置。
已执行：停止当前 worker group；未加载未提交的 checkpoint。
可恢复点：attempt 1 的 committed checkpoint，step 12000。
```

明确证据边界比给出没有依据的单一“根因”更有助于用户排查。

## 22.10 处理流程示例

1. 收集控制面、容器、worker、节点和 checkpoint 事件。
2. 按时间排序，识别最早故障信号和受影响的 worker group。
3. 区分应用异常、平台资源错误和基础设施异常；证据不足时标记待诊断。
4. 检查是否存在已提交且兼容的恢复点。
5. 根据跨层重试预算选择同节点重启、worker group 重启、替换 Pod/节点、平台新 attempt 或快速失败。
6. 如果需要修改配置，生成新配置快照并说明其与原任务的关系。
7. 恢复后核对框架状态、训练进度和数据位置，再把任务标记为 running。
8. 输出报告并保留后续验证/复盘所需的事件。

## 22.11 面试回答结构

回答“如何设计大模型训练容错和自动重试”时，可以按以下顺序说明：

1. 列出故障阶段和证据来源；
2. 区分容器、Pod、Job、worker group 和平台 attempt 的重启语义；
3. 说明哪些错误可重试、哪些要等待诊断或快速失败；
4. 说明 checkpoint 完整性、恢复兼容性和数据进度如何验证；
5. 说明 OOM、NCCL、节点和数值错误分别如何排查；
6. 说明跨层预算、退避、设备隔离和用户报告如何治理。

## 22.12 练习

1. 某 rank 首先因 CUDA OOM 退出，其他 rank 随后报 NCCL timeout。按时间顺序列出应收集的证据和可能的恢复动作。
2. 比较 kubelet restartPolicy、Kubernetes Job retry、torchrun worker-group restart 和平台新 attempt。
3. 一个作业发生 `OOMKilled`，但没有 Python traceback。说明怎样区分容器内存限制、主机内存压力和 CUDA OOM。
4. 设计有界重试策略，并说明当最新 checkpoint 未提交或配置不兼容时如何处理。
5. 写一份“已确认事实/待验证原因/已采取动作”的故障报告。

## 22.13 本章小结

训练容错需要先厘清故障证据和恢复边界。容器重启、Pod replacement、worker group restart 和平台 attempt 不等价；任何一层重启都不自动证明训练进度已恢复。

通信 timeout 可能是其他 rank 故障的次生现象；OOM 需要区分 CUDA allocator、主机/容器和其他内存来源；checkpoint 恢复必须从已提交且兼容的状态开始。只有把重试预算、恢复验证、设备隔离和诊断报告连在一起，自动重试才不会变成盲目重复执行。下一章将讨论训练数据读取、缓存、shuffle 和数据局部性。
