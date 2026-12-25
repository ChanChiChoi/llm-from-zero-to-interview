# 第 22 章：训练容错：节点失败、通信失败、OOM 和自动重试

一次多机训练中，某个 worker 先因显存分配失败退出，其他 worker 随后报 collective timeout。平台如果只看到最后一条 timeout，就可能重启网络、重建 Pod，甚至把节点隔离；但真正需要回答的是：最早发生了什么，哪些 worker 受影响，当前训练能从哪里恢复，下一次尝试要改变什么。

本章沿着一个教学场景走完整条处理链：两台节点各运行四个 worker；step 12,000 的 checkpoint 已提交，step 12,300 时 rank 3 的日志出现 CUDA 分配异常，其余 worker 随后等待集合通信并超时。这个场景用于展示判断方法，不是生产事故或实测记录。实际系统要用自己的日志、事件、框架状态和配置快照验证每一步。

## 22.0 故障处理的目标

训练容错要让故障有迹可循、恢复有依据、重试有边界。平台需要记录故障发生在哪个阶段、先出现了什么信号、影响了哪些进程，并判断是否存在可用的恢复点。重新看到进程启动，只能证明进程启动了；它不能证明 optimizer、数据游标和训练 step 已回到预期状态。

先把场景里的几条时间线分开看：

| 时间顺序 | 观察到的状态 | 能支持的判断 |
| --- | --- | --- |
| step 12,000 | 平台记录 checkpoint 已提交 | 有一个候选恢复点；仍需确认格式、权限和任务配置兼容 |
| step 12,300 | rank 3 输出 CUDA 分配异常并退出 | 若日志和退出状态吻合，可确认该 worker 遇到一次分配失败 |
| 随后 | 其余 rank 报 NCCL collective timeout | 说明通信组没有按预期完成；单独这条信息不能说明网络是首因 |
| 更晚 | kubelet 或 Job controller 开始重启 | 说明某一层控制器采取了动作；不能证明训练状态已恢复 |

处理过程应沿“证据 → 影响范围 → 可恢复动作 → 状态验证”推进。证据不足时，保留“根因待确认”本身就是可靠结论；过早给错误贴上硬件或网络标签，会把排查带向错误方向。

## 22.1 先区分不同重启和重试层

同一个训练命令可能被多个控制器重新启动。它们操作的对象不同，看到的状态也不同：

| 层级 | 谁在重新启动 | 通常重新创建什么 | 训练进度由谁恢复 |
| --- | --- | --- | --- |
| 容器 restart | Pod 所在节点上的 kubelet | 同一个 Pod 内的容器进程 | 训练程序或框架从 checkpoint 加载 |
| Job retry | kubelet 按 Pod `restartPolicy` 处理容器，Job controller 按 Job 失败策略处理 Pod | 可在原 Pod 重启容器、创建替代 Pod，或将 Job 判为失败 | 训练程序或平台负责加载训练状态 |
| worker-group restart | `torchrun` 的 elastic agent | 一组相互协作的 worker | 训练程序负责在新一组 worker 中恢复 |
| 平台新 attempt | 训练平台控制器 | 新的调度尝试及其资源 | 平台与训练程序共同确定恢复点和配置 |

kubelet 可以按 Pod 的 `restartPolicy` 在同一节点、同一 Pod 中替换容器进程。Job controller 则按 Job 的失败策略处理 Pod 失败；当 Pod 使用 `OnFailure` 时，容器重启也可能先在原 Pod 内发生。具体行为受 Job 配置和 Kubernetes 版本影响，不能把每次容器退出都算成一次新 Pod 或新 attempt。[Kubernetes Pod 生命周期](https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/) 和 [Job 控制器](https://kubernetes.io/docs/concepts/workloads/controllers/job/)分别描述这些层的职责。

`torchrun` 的 `max_restarts` 管的是 worker group。固定规模的任务中，一个 worker 失败后，agent 可以停止并重新启动整个 worker group；重新加入后，`RANK` 可能变化。即使 worker 都重新出现，应用仍要加载 checkpoint，并正确处理模型、优化器和数据状态。[PyTorch Elastic Launch](https://docs.pytorch.org/docs/stable/elastic/run.html) 说明了 worker-group restart、rank 和恢复职责。

平台新 attempt 是外层业务状态。平台可以重新排队、换节点或停止作业，但不会因此自动恢复训练语义。若 kubelet、Job、launcher、平台都各自使用重试额度，提交者看到的总运行次数会大于任意一层的计数。平台应分别记录容器 restart、Pod/Job 失败、worker-group restart 和平台 attempt，并统一给出总体预算与最终状态。

## 22.2 节点和 GPU 故障

节点故障的第一批证据通常来自不同控制面：节点心跳和 Condition、Pod 事件、容器 `lastState`、GPU/驱动诊断、系统日志、worker 最早退出记录，以及同一时段的网络和存储事件。单个 `Pod Unknown`、进程退出码或其他 rank 的超时都不足以独自说明具体硬件损坏。

回到 rank 3 的场景：先比较两台节点上八个 worker 的日志时间戳，找最早的退出或异常，而不是按日志最后一行排序。若 rank 3 的 CUDA OOM 发生在任何节点异常之前，其他 rank 只是随后卡在 collective，那么首先应该调查该进程的显存和训练输入。若 rank 3 的进程突然消失，同时节点心跳、内核或设备事件也异常，节点或设备问题的可能性才会上升。

节点隔离会让其他队列失去资源，因此证据应与动作相称。可以因明确的 GPU/驱动诊断、设备不再可见，或同一节点在互不相关作业中重复出现一致故障而进入隔离调查；仍要记录证据、影响范围、复核责任和恢复条件。一次用户代码异常、配置错误或 CUDA OOM 本身不能证明节点有硬件故障。换节点后作业恢复，只说明原运行环境与故障相关，未必能指出是哪块 GPU、哪条链路或哪个驱动组件有问题。

## 22.3 通信和 NCCL 故障

集合通信要求进程组中的参与者在同一轮按兼容顺序进入操作。rank 3 如果已经退出，其他 rank 仍可能等待它参与 all-reduce，最终显示 timeout。此时 timeout 是重要证据，但它可能是故障链后段的症状。排查时要把 rank 的首个错误、进程退出码、等待栈、NCCL 日志、节点事件和网络状态按时间对齐。

先确认故障发生在哪个阶段：rendezvous 或 process group 初始化失败，和训练跑了一段时间后某个 collective 挂住，排查入口不同。初始化阶段可先核对所有节点使用的 rendezvous 地址、端口、rank/world size 和可达性；训练中途则应优先检查哪个 worker 先失去进展，以及是否同时发生 OOM、容器终止、节点失联或数据读取阻塞。

NCCL 官方文档建议先用诊断和系统检查缩小范围，再调整通信参数。NCCL 2.31 及后续文档提供的 diagnostics 可以检查实际选用的部分 GPU 互联或网络路径；主动检查在 communicator 初始化时运行，结果只覆盖被检查的路径与时点，不代表应用后续所有 collective 都正常。需要使用时，可在启动应用前设置 `NCCL_RUN_DIAGNOSTICS=1` 并保留 rank 0 输出；安装版本、拓扑和检查依赖会影响结果。[NCCL Troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html) 和 [NCCL Diagnostics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/diagnostics.html) 给出了检查范围和用法。

因此，排查顺序应是先保留现场、确认首个失败者、检查节点和网络，再运行适合当前 NCCL 版本的诊断。诊断指出链路或设备问题时，再依据证据修复或隔离；诊断通过但训练仍失败时，继续调查应用调用顺序、rank 进展、数据等待和其他资源问题。临时调高日志等级或修改 NCCL 参数可以帮助验证假设，但要记录改动并在定位后清理，不能把调参本身当成根因证据。

## 22.4 OOM：先辨认是哪一层内存

工程师说“OOM”时，首先要确认是哪一层内存耗尽。CUDA 显存分配失败、主机内存超出容器限制、DataLoader 共享内存不足和 pinned memory 过多，都可能让训练中断；表现和修复方法不同。

| 看到的信号 | 更可能涉及的资源 | 接下来核对什么 |
| --- | --- | --- |
| Python 收到 `torch.OutOfMemoryError` 或 CUDA 分配异常 | 当前进程的设备内存分配 | 报错 worker、训练阶段、batch/sequence 形状、PyTorch allocator 统计和设备进程 |
| 容器 `lastState` 的 `reason` 是 `OOMKilled`，没有 Python traceback | 容器或主机内存限制 | Pod 内存 limit、节点内存压力、内核/cgroup 事件和进程退出时间 |
| DataLoader worker 退出、共享内存相关错误或主机内存持续增长 | 主机内存、共享内存或 pinned memory | worker 数、预取队列、共享内存挂载和 pinned 分配 |
| GPU 监控显示显存接近占满，但 PyTorch 统计对不上 | 第三方分配、CUDA 运行时或框架外内存 | 同进程其他 CUDA 库、设备进程列表、allocator 类型和驱动信息 |

在 PyTorch 中，`memory_allocated()` 统计当前由 PyTorch 张量实际占用的显存，`memory_reserved()` 统计 PyTorch caching allocator 管理的显存。释放给 allocator 缓存的显存可能仍显示在 `nvidia-smi` 中，但这和仍被活跃张量占用不是同一件事。`empty_cache()` 只能释放未使用的缓存块，不能释放还被张量占用的内存。[PyTorch CUDA 内存管理](https://docs.pytorch.org/docs/stable/notes/cuda.html) 对这几个口径有说明。

PyTorch memory snapshot 能帮助观察 PyTorch allocator 管理的显存分配及其时间线，但默认无法看到直接调用 CUDA API 或某些第三方绑定所分配的全部设备内存。看到 snapshot 中没有某段占用，不等于 GPU 上没有那段占用；应与设备级监控和其他库的资料一起判断。[Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html) 说明了 snapshot 的可见范围。

Kubernetes 的 `OOMKilled` 则是容器内存被系统终止的状态证据。它和 Python 捕获到 CUDA 显存异常不是同一类事件；Kubernetes 文档示例通过容器状态的 `lastState.terminated.reason` 展示了这一证据。[容器和 Pod 的内存资源](https://kubernetes.io/docs/tasks/configure-pod-container/assign-memory-resource/) 还说明了超出容器 memory limit 后的处理方式。

在教学场景中，如果 rank 3 日志确实写明 CUDA 分配失败，先保存它的报错、step、输入形状和 allocator 信息，再看其他 rank 的 timeout。若实际证据只有 `OOMKilled`，就不能反过来写成 CUDA OOM；先调查主机/容器内存及内核事件。自动降低 batch、sequence length 或精度都可能改变训练行为。平台若允许这类自动调整，必须保存调整前后的配置并建立新 attempt，让用户知道它已不是完全相同的训练尝试。

## 22.5 数据、存储和 checkpoint 故障

训练进程因为数据路径不存在、没有读取权限、数据版本解析失败或 checkpoint 格式不兼容而退出时，原样重启通常只会重新遇到同一问题。平台应在提交或启动阶段尽量验证路径、身份权限和版本；遇到逐条读取才会暴露的坏样本，也要按明确策略记录样本身份、跳过原因和计数，不能悄悄改变训练数据。

存储超时、对象存储暂时不可达和连接重置可能是短暂故障，可以有界重试。checkpoint 则先看保存是否完整提交、manifest 是否齐全、校验是否通过、当前任务是否有权限读取，以及格式和并行拓扑是否兼容。文件或目录存在不等于 checkpoint 可恢复；恢复点应来自框架或平台确认已提交的版本。第 21 章讨论了保存和提交的状态边界。

若最新 checkpoint 未提交或不可读，可以回退到上一个已提交且兼容的版本。报告要注明回退后的 step、token 或数据游标；用户需要知道丢失了多少工作。没有健康恢复点时，平台应停止并说明需要用户选择从头开始、修复数据/存储，还是换配置创建新 attempt。不能把未提交的文件标成恢复成功。

## 22.6 数值不稳定与应用错误

loss 或 gradient 出现 NaN/Inf、梯度突然变大、训练指标出现不符合预期的突变，都值得保留并调查；它们不能单独定位到某个根因。可能的方向包括异常数据、精度范围、优化器状态、代码版本、损失归一化和 checkpoint 恢复不完整。记录异常第一次出现的 step/token、输入批次标识、配置快照、worker 日志和最近健康 checkpoint，才能把现象与对应状态连起来。

同一份数据和配置总在同一阶段触发错误时，盲目重启不太可能改变结果。应先判断是样本问题、代码缺陷、数值范围，还是恢复状态缺少 optimizer、scheduler、随机数或 sampler 位置。若工程师修改了学习率、精度、batch、数据过滤或代码版本，应产生新配置快照并说明修改目的；不能将修改后的任务仍标成“同配置重试”。

训练是否连续也不应只看一个 loss 数字。核对框架恢复的 step、optimizer 和 scheduler 状态、随机数状态、数据游标，以及任务特定指标。模型训练本身会产生波动，适用的稳定性判断取决于任务和评估方法；不存在一个适用于所有训练作业的固定 loss 变化阈值。

## 22.7 Retry 策略与预算

是否重试要看故障是否有机会在下一次消失，以及下一次是否具备可恢复条件。错误字符串可以用来路由初步调查，但不能单独决定重试：相同 `timeout` 可能来自短暂网络中断、某个 worker 先崩溃、初始化参数错误或数据读取卡住。

| 决策 | 适合的条件 | 平台动作 |
| --- | --- | --- |
| 可自动重试 | 有证据表明是短暂故障，相关依赖已恢复，且存在兼容的已提交 checkpoint 或安全的重新初始化路径 | 记录原因、恢复点和重试层级，按退避策略重新调度 |
| 先处理再重试 | 需要换节点、恢复存储、用户调整配置或确认数据策略 | 保留失败现场，说明变更；使用新的 attempt 和配置快照 |
| 快速失败 | 配置/权限/格式错误明确，数据输入确定性失败，或没有可用恢复点 | 停止重复运行，给出证据和修复入口 |
| 暂缓判断 | 证据互相矛盾或只能看到次生 timeout | 收集日志、事件和诊断结果，不先隔离资源或改训练参数 |

预算要覆盖 kubelet 容器 restart、Job retry、worker-group restart 和平台 attempt。每一层都应上报自己的计数、退避和最后结果，平台应能限制整体重跑代价，避免重试层层相乘。Kubernetes Job 的 `podFailurePolicy` 可以按 Pod 条件或退出码选择计数、忽略或终止 Job；这是 Job controller 的控制能力，不会替应用加载训练状态。[Kubernetes Pod Failure Policy](https://kubernetes.io/docs/tasks/job/pod-failure-policy/) 有相应示例。

AWS 与 NVIDIA 发布的 EKS 工程演示用 LLaMA 3.1 8B、FSDP 和两台节点、共 16 张 H100运行受控故障注入。他们记录的一种 Kubernetes 基线级联是：一个 rank 退出，其他 rank 等待 NCCL timeout，随后两个 Pod 重启不同步并进入 `CrashLoopBackOff`。这个观察来自特定软硬件和故障注入设置，不代表所有 Kubernetes 训练任务都会这样；它说明平台应把 worker group 的状态与 Pod 的生命周期一起治理，而不能只靠每个 Pod 分别重启。[AWS/NVIDIA EKS 故障恢复演示](https://aws.amazon.com/blogs/machine-learning/fault-tolerant-distributed-training-on-amazon-eks-using-nvrx/)

退出码、`OOMKilled` 或 NCCL timeout 可作为决策输入，但需要和首个失败事件、恢复点及当前配置合看。重试前要写清：要重新创建哪一层、是否换了节点、加载哪个 checkpoint、配置有无变化，以及此次重试消耗了哪些预算。每次运行后都把结果回写到任务时间线，不能只留下“重启成功”。

## 22.8 节点隔离与重试准确性

节点或 GPU 隔离会减少共享资源池容量，也可能导致其他租户排队。因此隔离是一个受控运维决定，需要能回查的硬件或系统证据。可综合 GPU/驱动诊断、内核和 kubelet 事件、设备消失、网络路径检查，以及同一资源在不同作业中的重复故障；证据越独立、症状越一致，隔离理由越充分。

若同一任务只在某种输入或某个代码版本上失败，换节点后恢复还不能证明原节点坏了。若只有一个 rank CUDA OOM，先调查该 rank 的输入形状、显存峰值、其他分配者和配置。若同一 GPU 在多个不相关作业中出现一致的设备错误，并有驱动或系统诊断佐证，可以暂时隔离并安排复核。

记录隔离对象、触发证据、影响任务、决策人/责任角色、开始时间、复查时间和恢复条件。明确这些字段可以让值班人员回答“为什么这块资源不再分配”“谁还要确认什么”以及“什么证据允许它返回资源池”。

## 22.9 故障报告

故障报告应把看见的事实与对根因的推断分开。下面的结构让接手者能够从原始证据继续调查：

| 字段 | 要记录的内容 |
| --- | --- |
| 任务身份 | `job_id`、`attempt_id`、worker group、节点、rank 和容器 restart 计数 |
| 首个异常 | 时间、训练阶段、最早退出的 worker、退出状态和原始日志位置 |
| 关联事件 | Pod/节点事件、GPU/驱动诊断、网络/NCCL 信息、数据读取和存储状态 |
| 恢复依据 | 最近已提交 checkpoint、step/token/数据位置、兼容性与校验结果 |
| 已执行动作 | 哪层进行了 restart/retry、是否更换节点、是否修改配置、是否调整数据策略 |
| 结论边界 | 已确认事实、根因假设、置信度、待补证据和用户下一步动作 |

对前面的场景，可以写成：“已确认：rank 3 在 step 12,300 记录 CUDA 分配异常并退出；其他 rank 随后出现 collective timeout。待确认：设备级显存是否还有框架外分配，以及 OOM 是否来自当前 batch 形状。已找到 step 12,000 的已提交 checkpoint。下一步：保存现场后结束当前 worker group，等待配置负责人确认是否调整输入或 microbatch，再决定是否创建新 attempt。”这份报告没有把 timeout 说成网络根因，也没有把建议动作写成已完成事实。

## 22.10 处理流程示例

下面继续使用教学场景。假设两台节点各有四个 worker；训练到 step 12,300 时，rank 3 的 Python 日志记录 PyTorch CUDA 分配异常，随后其他 rank 报 collective timeout；step 12,000 的 checkpoint 已提交，step 12,000 之后的状态没有可用 checkpoint。这里假设日志时间可信且节点监控尚未显示故障，真实排查仍需核对原始系统证据。

| 步骤 | 操作 | 此时可以得出的结论 |
| --- | --- | --- |
| 1. 保留现场 | 保存八个 worker 的日志、退出码、Pod/容器 lastState、节点/GPU/网络事件、allocator 指标和配置快照 | 此时只确认各信号和发生顺序，不先选根因 |
| 2. 找最早的失败 | 按 worker 与节点时间线检查；rank 3 的 CUDA 异常早于同组其他 rank 的 timeout | timeout 暂按次生现象处理，OOM 是当前首要调查方向 |
| 3. 核对内存来源 | 对照 `memory_allocated`、`memory_reserved`、设备监控、输入形状和训练阶段；若是 `OOMKilled` 则转查主机/容器证据 | 判断是否能用训练输入或显存分配解释；对不上的部分保留待查 |
| 4. 选择重试层 | 停止当前 worker group；不要让容器、Job、launcher 和平台各自无限重启 | `torchrun` 或平台重建进程组都不等于恢复训练进度 |
| 5. 选择训练状态 | 从 step 12,000 的已提交 checkpoint 恢复并校验格式、权限、配置和数据游标 | 恢复会丢失 step 12,000 到 12,300 之间尚未保存的进度 |
| 6. 决定是否改配置 | 当前配置若能再次触发相同 OOM，先停止并由用户确认修改；修改 batch、输入长度或精度时生成新快照和新 attempt | 配置变化不是原配置的透明重试，可能改变训练语义 |
| 7. 验证恢复 | 核对新 worker group 已加入、框架加载了预期 step 和状态、数据游标正确，并观察任务定义的训练指标 | 有进程和 GPU 只能说明计算已启动；状态和数据一致性仍需确认 |
| 8. 回写结论 | 将已确认事实、待查根因、选择的 checkpoint、配置变化和重试预算写入报告 | 后续人员可以接着核验，而不必从“网络坏了”的猜测开始 |

如果之后的证据显示 rank 3 的日志并非最早事件，或者同时出现设备消失、节点掉线或 NCCL 诊断失败，就要更新判断。容错流程应允许新证据修正分类，不把第一轮假设永久固化为根因。

## 22.11 面试回答结构

回答“怎样设计大模型训练的自动容错”时，先描述故障处理闭环，再用一个具体故障走查机制。可以按下面顺序展开：

1. **先分层**：说明容器 restart、Job retry、worker-group restart 和平台 attempt 各自重建什么、谁保留计数。
2. **再找首因**：从最早异常和影响范围开始，区分节点、GPU、网络、CUDA/主机内存、数据、checkpoint、数值和应用问题。
3. **决定可恢复路径**：确认是否存在已提交且兼容的 checkpoint，确定数据游标和配置快照；没有恢复路径就停止并告知用户。
4. **按证据采取动作**：瞬时故障可在有界预算内重试；确定性配置错误快速失败；需要改变配置时用新 attempt 明示变化。
5. **恢复后验证**：核对 worker group、框架状态、训练 step 和数据位置，再用任务相关指标观察恢复效果。
6. **治理和反馈**：协调跨层重试预算，避免误隔离资源，并将事实、假设、动作和待确认项写入用户可见报告。

面试官追问“其他 rank 都报 NCCL timeout，你为什么不先重启网络？”可以用场景回答：先比对时间，rank 3 的 OOM 比其他 rank 的 timeout 更早，因此 timeout 可能由进程退出引起；我会保留现场、核验 OOM 层级，再检查 NCCL 和网络路径。若后续证据指向互联故障，再调整网络或隔离资源。这样说明的是判断依据和反证条件，而不是套一个固定故障清单。

## 22.12 练习

1. 某个 rank 首先输出 `torch.OutOfMemoryError`，其他 rank 之后出现 NCCL timeout。列出你会保存的证据，并说明为什么最后的 timeout 不能直接当根因。
2. 对比同 Pod 容器 restart、Job retry、`torchrun` worker-group restart 和平台新 attempt：每层重新创建什么，训练状态由谁加载？
3. 一个容器显示 `OOMKilled`，但没有 Python traceback。你会如何检查容器 memory limit、主机事件、CUDA 设备使用和 PyTorch allocator 统计？
4. 为瞬时网络错误、确定性权限错误和配置导致的 CUDA OOM 各设计一种处理决策；说明什么时候需要换 attempt 或新配置快照。
5. 根据本章教学场景写一份故障报告，分别列出“已确认事实”“待验证根因”“已执行动作”和“恢复验证结果”。

## 22.13 本章小结

训练故障处理从最早的可靠证据开始。worker 退出后其他 rank 的 collective timeout 可能是后续症状；容器重启、Job retry、worker-group restart 和平台 attempt 也各自只改变一层运行状态。

OOM 需要先定位到 CUDA allocator、容器/主机内存、共享内存或框架外设备分配。只有已提交且兼容的 checkpoint 才能作为恢复依据；配置变化要在新 attempt 中记录。重试、节点隔离和用户报告都应让事实、推断与待核项分开。下一章将继续沿训练作业运行链，讨论数据读取、缓存、shuffle 与数据局部性如何影响训练吞吐和稳定性。

## 本章面试题

**Q1：训练故障如何分层分类？**
回答要点：可按阶段（提交/启动/初始化/运行/checkpoint）与原因（配置/镜像/数据/代码/依赖、GPU/驱动/硬件、OOM/数值、网络/通信/慢节点、存储/IO、调度/抢占/租户、外部/控制面）分类；分类决定重试/恢复/告警/人工，而不是统一重试。

**Q2：节点失败和 GPU 故障对分布式训练有什么影响？**
回答要点：某 rank/节点退出会使集合通信超时/阻塞或 corrupt 状态，其他节点空等；需心跳/检测/失败 rank/attempt/超时，隔离坏节点/驱动/GPU，保存最近 checkpoint 并重建作业/拓扑，防坏节点反复调度。

**Q3：通信失败/网络抖动与慢节点怎样定位？**
回答要点：看 collective 超时/错误、NCCL 日志、rank/节点/交换机/端口、带宽/重传/拥塞/PFC/ECN、训练 step 通信占比与等待、同/跨机对照、拓扑/网卡/驱动/MTU；区分链路故障、配置（IB/RoCE/接口/防火墙）、慢 GPU/计算/数据或存储。

**Q4：OOM 是配置、数据还是运行时问题？**
回答要点：显存由权重/优化器/激活/通信/缓存/workspace/临时张量/碎片/长序列/坏数据/内存泄漏/重算或分配器导致；需看阶段/rank/显存快照/张量形状/序列长度/批/并行/offload/checkpointing/融合/碎片，定位后改配置/代码/并行/精度，不只是加卡。

**Q5：自动重试应该怎样设计而不重复副作用或浪费？**
回答要点：区分可重试（节点/临时网络/抢占/瞬态服务）与不可重试（配置/代码/数据/权限/持续 OOM）；限制次数/退避/最大时间/预算、记录 attempt/原因、保留日志/checkpoint；重试从完整状态恢复，清理残留进程/端口/锁/输出，防重复写入/重复评估/重复计费。

**Q6：训练容错与 checkpoint 频率怎样共同决定损失？**
回答要点：故障/抢占间隔/概率、最近 checkpoint 年龄、重跑/排队/恢复时间、写入开销/资源浪费、过期/失败风险；目标是最小化总损失（计算/延迟/成本/质量），不是单看 checkpoint 大小或重试次数。需记录并调参。

**Q7：弹性训练在节点失败时怎样增减 worker？**
回答要点：需要支持动态 world size/数据分片/rank 重配/优化器/学习率/全局 batch/checkpoint reshard、rendezvous/调度；失败节点被移除/替换时保证数据不丢/不重复/不偏，按合法配置继续。框架支持有限，不能把弹性当自动容错。

**Q8：慢节点/掉队（straggler）怎样影响训练与处理？**
回答要点：同步集合通信/流水/数据并行等所有 rank 会等待最慢者，step time/吞吐/成本上升；定位慢 GPU/网络/CPU/数据/IO/温度/抢占/资源竞争，隔离/替换/降级/重调度，或异步/弹性但需验证收敛/质量。

**Q9：训练事故响应与恢复验证应包括什么？**
回答要点：止血（暂停/隔离/撤销/回滚/停止重复写）→保全日志/状态/版本/checkpoint/节点/配置→定位第一故障/影响范围→修复/替换/重试/恢复→验证数据/模型/指标/产物/安全→复盘/回归/预防。恢复成功以训练状态/产物一致为准。

**Q10：怎样量化训练可靠性？**
回答要点：按任务/租户/节点/故障类型统计 MTBF/失败率、重试/恢复成功率/时间、checkpoint 回退步数/损失、资料浪费（GPU 小时）、重复/损坏/最终成功率；保留故障样本/原因/修复，不能只看“最终跑完”。
