# 第 55 章：设计一个多租户 GPU 集群调度系统

多租户 GPU 调度系统在共享集群上接收训练、推理、评估和数据任务，决定任务何时进入资源池、需要哪类资源、放到哪些节点，以及资源不足时如何排队或回收。系统既要兼顾资源利用，也要维护租户边界、任务可恢复性和在线服务目标。

回答这类系统设计题时，首先区分几个阶段：任务提交与授权、队列及 quota admission、资源 flavor 与拓扑选择、具体 Pod placement、运行期间设备使用和任务恢复。每个阶段的输入和责任不同。Kubernetes、Kueue 和 Volcano 是不同层面的实现示例，功能要结合目标版本和配置说明。

## 55.0 本章范围与设计方法

本章从一组用户任务出发，建立资源和队列模型，再讨论配额、公平、gang、拓扑、placement、碎片、抢占、推理隔离、设备异构、观测和成本。按“策略决定是否准入”和“集群决定在哪里运行”分开讲，避免把一个 scheduler 说成包办所有控制。

一个清晰的设计顺序是：

1. 了解任务的资源形状、等待容忍度和恢复能力。
2. 定义 GPU flavor、节点容量、配额和租户归属。
3. 说明公平、优先级、借用、gang 与 topology 策略。
4. 说明节点放置、碎片、抢占和恢复行为。
5. 建立 pending 原因、队列、实际运行和成本的观测。
6. 用训练、推理、故障和混部场景验证设计。

## 55.1 题目理解与系统边界

题目可能要求一个集群级 GPU scheduler、共享集群队列平台、组织级资源配额控制面，或者支持训练和推理的一体化平台。要先确认用户要管理的是 Kubernetes Pod、批作业、长期运行服务，还是多种 workload；集群由 Kubernetes 管理，还是平台还负责节点供给和驱动部署。

系统可能依赖身份和租户目录、作业 API/controller、Kubernetes scheduler、device plugin、GPU 驱动与运行时、checkpoint 存储和监控系统。设计要明确：哪个组件认定任务有资格运行，哪个组件选择 GPU 节点，哪个组件处理失败后的恢复，以及用户如何查询当前状态。

## 55.2 工作负载与需求澄清

不同任务的等待容忍度、资源形状和恢复方式差异很大：

| 任务类型 | 资源与调度重点 | 可恢复性/服务要求 |
|---|---|---|
| 分布式训练 | 多机多卡、通信拓扑、gang 和长时资源占用 | 依赖 checkpoint；整组启动和故障恢复重要 |
| 在线推理 | 常驻副本、延迟、可用性、扩缩和滚动发布 | 通常避免任意驱逐，需控制服务 SLO |
| 批量推理/评估 | 可并行吞吐、模型加载和队列等待 | 往往可分片、延迟运行或重试 |
| 数据处理/embedding | CPU、存储、网络和可能的 GPU | 部分任务可低优先级、可抢占 |
| 交互式开发 | 启动时延、会话连续性、GPU 型号 | 常需空闲资源快速回收策略 |

再澄清集群规模与 GPU 类型、节点/机架网络、单任务规模、队列服务等级、租户隔离、突发、checkpoint 频率、配额借用规则和成本归因。设计不能只按“总共有多少 GPU”决定策略。

## 55.3 服务目标与调度结果

调度目标应反映用户等待和任务产出，而不只是设备忙碌。可观察的结果包括提交到准入的等待时间、准入到 Pod 启动的时间、各队列任务完成率、训练作业有效进度、抢占恢复时间、租户资源份额、资源闲置和失败重跑成本。

每个目标要定义观察范围和分母。例如队列等待时间按工作负载类型与 GPU flavor 分组；完成率要说明超时、用户取消和被抢占作业如何计数；公平份额要说明按分配 GPU-hours、准入 quota 还是实际设备时间衡量。不同租户、任务类型与服务等级可能采用不同目标，不设置通用等待时限或利用率阈值。

公平、吞吐、低延迟、拓扑紧凑和成本之间会相互影响。面试中可以先让用户确定业务优先级，再按场景解释调度策略如何取舍。

## 55.4 总体架构与决策阶段

| 阶段 | 决策问题 | 典型负责组件 |
|---|---|---|
| 请求与授权 | 谁提交了什么任务，有权使用哪些资源？ | API、身份系统、策略校验 |
| 队列与 quota admission | 当前队列是否能承载该 workload？能否借用？ | Queue manager、配额控制器 |
| Flavor 与拓扑选择 | 哪种 GPU 资源池与 topology domain 合适？ | admission/topology 控制器 |
| Node placement | 具体 Pod 放在哪个健康节点？ | Kubernetes 或专用 scheduler |
| 运行与恢复 | 设备是否健康？任务如何失败、checkpoint、重试？ | 作业控制器、节点 agent、应用 |
| 观测与计量 | 为什么排队、分配了什么、实际运行多久？ | 事件、指标、成本与审计系统 |

资源视图可能存在延迟，准入控制器作出决策后，物理节点状态仍可能变化。因此需要 reservation、绑定、失败释放和重试流程，避免 quota 已记账但 workload 长期没有可用节点。

## 55.5 GPU 与集群资源模型

GPU 不是唯一资源。任务还要声明 CPU、内存、本地盘、网络能力和可能的数据局部性；集群视图还要记录节点、区域、驱动/runtime 兼容性、健康状态和互联拓扑。对训练 workload，8 张卡能否构成同一节点或合适的多机通信域，往往比总空闲卡数更关键。

资源模型至少要区分：

- **物理设备容量**：节点上实际可用的 GPU 或其他 accelerator。
- **资源 flavor**：型号、分区、区域、网络等级或价格类别。
- **任务请求**：Pod/job 声明的资源及最小并行要求。
- **逻辑 quota**：某队列可被准入的资源份额或借用上限。
- **设备使用模式**：独占、硬件分区或软件 time-slicing 等实际配置。

Kubernetes device plugin 可以发布扩展资源；这类扩展资源按整数计量且不可 overcommit。设备分区或共享由设备插件和硬件/软件方案另行实现，不能因为 GPU 以一个资源名出现，就假设不同分享模式有相同隔离和性能。[Kubernetes Device Plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)

## 55.6 Workload 与作业契约

提交对象应包括 tenant/project、queue、任务类型、容器或模型版本、GPU flavor、GPU 数、CPU/内存、并行 worker 数、拓扑偏好、优先级、deadline、可抢占性、checkpoint 和重试策略。服务类工作负载还要说明副本、发布策略、健康检查和可接受的中断方式。

把状态分为用户声明、准入结果、调度状态和运行状态。例如用户声明 8 个 worker，控制面可能已批准 8 个 worker 的 quota，但节点 placement 尚未完成；某个 Pod 已运行也不表示整个 gang 已达到应用要求的并行度。

任务契约还应声明失败语义。控制器要能识别超时、用户取消、抢占、设备故障和容器错误，以选择重新排队、恢复 checkpoint、减少 worker 或终止任务。

## 55.7 租户队列与服务等级

队列可按组织、团队、项目、任务类型、环境或资源 flavor 划分。粒度过粗会让租户难以隔离和归因，过细则产生大量低利用率配额和配置管理负担。队列对象可配置 nominal quota、最大并发、权重、优先级、借出上限、资源范围和可抢占规则。

常见两级模式是团队在 namespace 或本地队列提交 workload，集群级队列掌握资源池、flavor 与配额。Kueue 使用 LocalQueue 将命名空间中的 workload 指向 ClusterQueue；不同系统名称不同，但都要回答“用户提交到哪里”和“集群从哪个共享池分配”。

在线推理、关键训练和可延迟批任务可使用不同服务等级。优先级不自动等于长期配额；若只有优先级而没有份额、公平或饥饿控制，低级队列可能一直得不到资源。

## 55.8 Quota、借用与资源归还

区分名义份额、可借额度、可借出上限、突发额度和实际物理容量。队列尚未使用的份额可以允许其他队列暂时借用，但需要说明谁能借、借多少、何时归还、回收哪些任务以及借用任务是否能 checkpoint。

Kueue 的 ClusterQueue 以资源 flavor、nominal quota 和 borrowing/lending limits 管理 workload admission。它在配额账本中批准 workload，并不等于物理 GPU 已专用地预留给该队列，更不保证后续 Pod 一定绑定成功。需把 admission 结果、拓扑分配和 node placement 状态一同观测。[Kueue ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)；[Kueue Cohort](https://kueue.sigs.k8s.io/docs/concepts/cohort/)

借用回收策略可按同一队列内优先级、跨队列 cohort、借用状态、等待时长和任务恢复成本决定。应给借用方提供可解释的回收事件和时间策略，而不是将“可借用”理解成“随时无损归还”。

## 55.9 多资源公平与饥饿控制

若只按 GPU 数量比较租户，CPU、内存或特定 GPU 型号的稀缺可能被忽略。Dominant Resource Fairness（DRF）的直觉是比较每个主体在各资源类型中的最大归一化份额，即 dominant share；它是多资源公平的一种模型，不是对所有集群都成立的开箱即用算法。[Ghodsi 等，Dominant Resource Fairness](https://www.usenix.org/conference/nsdi11/dominant-resource-fairness-fair-allocation-multiple-resource-types)

在 GPU 集群中，资源 flavor 不完全可替代：H100 和 L40、单机 NVLink 域和跨机网络、可切片与独占设备不能简单合并成同一个容量比例。公平策略要说明在哪个可比资源池和时间窗口内计算份额，再结合加权份额、排队时间、优先级与任务可行性。

优先级可能导致低级任务饥饿。可以对等待时间补偿、限制高优先级并发、按周期重新评估份额，或保留可延迟任务的最低服务保障。具体策略需用租户间混合负载验证，避免“平均公平”掩盖某类 GPU flavor 长期不可用。

## 55.10 Gang Scheduling 与最小并行规模

分布式训练通常要求一组 worker 同时或至少按给定最小数量启动。若部分 Pod 长期占住 GPU 却无法形成有效通信组，集群会出现空耗。Gang scheduling 让调度器把 PodGroup 或 Workload 作为整体，按 all-or-nothing 或 minCount 约束决定初始放置。

截至当前 Kubernetes 文档，原生 gang scheduling 在 v1.37 标为 Beta，默认关闭，并要求相关组件启用 GenericWorkload feature gate。PodGroup 可设 minCount；后续 Pod 被驱逐或删除后，实际运行数量仍可能低于 minCount，控制器需要处理应用层降级或恢复。[Kubernetes Gang Scheduling](https://kubernetes.io/docs/concepts/scheduling-eviction/gang-scheduling/)

Volcano 也提供基于 PodGroup/Job 最小并行规模的 Gang 插件；Kueue 则在 workload 准入、quota、拓扑与作业集成等阶段提供相应能力。它们的 API 和控制阶段不同，选型时应验证：组约束在哪一阶段生效、部分 Pod 是否会创建、失败后怎样释放 quota、运行期 worker 减少后由谁恢复。[Volcano Gang plugin](https://volcano.sh/docs/v1.16.0/scheduler/plugins/gang/)

## 55.11 拓扑感知调度

拓扑可以从单机内 GPU/NUMA/NVLink 域扩展到主机、机架、网络域和可用区。训练任务希望 worker 间通信路径满足性能需求；推理服务可能希望副本跨故障域分布。拓扑 label、设备健康和网络域信息必须与真实硬件布线相符，并保持更新。

区分硬性要求与偏好：required topology 表示必须放入一个满足约束的域；preferred topology 在目标域无法满足时允许退到更大的域；unconstrained placement 则可填充零散空隙。放置偏好改变碎片与网络成本，不能默认“越紧凑越好”。

Kueue 的 Topology-Aware Scheduling 文档将 TAS 标记为 Beta，支持 preferred/required topology 及 topology slices 等策略。Kueue 的 TAS 与 Kubernetes 节点最终绑定仍是不同阶段，部署前应核对拓扑层级、feature gate 和 scheduler 集成。[Kueue Topology-Aware Scheduling](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/)

## 55.12 Placement、资源 flavor 与节点选择

Placement 先筛选能够满足请求的 flavor、节点标签、GPU 健康、驱动/runtime 兼容和拓扑条件，再从候选中选择放置方案。Scheduler 需要同时考虑 Pod 的 CPU/内存与 GPU 请求、亲和规则、taint、可用盘和网络约束。

Pack 将资源尽量放在较少节点上，可能便于释放整块节点或满足通信域要求；spread 将副本分散，有助于故障隔离。对于训练、推理、临时评估和数据任务，选择可以不同。优化目标由任务契约和服务目标决定。

资源视图与真实节点在决策后可能变化，导致并发竞争或绑定失败。系统需要记录 placement 计划、失败原因、预留释放和重试次数，避免把一次失败误报成任务无资源可用。

## 55.13 碎片与集群可运行性

碎片并非“没有空闲 GPU”，而是空闲资源无法拼成某个 workload 所需的资源形状。例如有若干零散 GPU，但没有一个满足 8 卡训练任务的节点组或拓扑域。不同型号、拓扑、显存规格和任务并行度会形成不同的碎片视图。

按常见 workload class 显示可运行容量：单卡小任务、单机多卡、跨机 gang、特定 flavor 在线推理等。分析 queue head 是否有可用放置、哪些节点/拓扑域造成限制、若释放哪些可抢占作业可满足请求。总空闲 GPU 数只回答数量，不回答可调度性。

治理方式包括队列整形、短任务回填、限制长占用交互任务、拓扑感知 pack、对可恢复低优先级作业做有限抢占或扩充特定 flavor。整合碎片会影响现有任务稳定性，应由代价评估和恢复能力决定。

## 55.14 Priority、抢占与恢复

抢占链路包括选择可中断任务、发出终止信号、等待宽限期、保存 checkpoint、释放设备、重新排队并恢复执行。victim 候选可看优先级、是否借用、checkpoint 新鲜度、已完成进度、恢复成本、释放资源形状和租户公平。

Kubernetes PriorityClass 与 Pod preemption 让高优先级 Pod 可能驱逐低优先级 Pod，但它本身不会为训练自动保存进度。Kueue 的 workload-level preemption 可以基于 queue/cohort 借用或 Fair Sharing 策略决定回收候选，仍需运行层和作业控制器完成 eviction/checkpoint/restart。[Kubernetes Priority and Preemption](https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption)；[Kueue Preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption/)

抢占策略要防止反复震荡：限制频率、留出足够恢复时间、避免同一作业连续被选为 victim，并显示预计损失与恢复状态。没有 checkpoint 的任务可以选择不抢占、延迟结束或允许重做，需由用户和服务等级共同决定。

## 55.15 低优先级与机会式任务

可抢占队列适合可延迟的探索实验、批量评估、embedding 和数据处理任务。用户需要知道任务可能等待多久、运行多久后可能被回收、checkpoint 存在哪里、失败后是否自动重试以及费用如何计量。

机会式任务不是“免费 GPU”。它仍会占用网络、存储、CPU、显存和故障恢复容量；过多低优先级长作业可能填满碎片，让高优先级 gang 长时间无法成形。可以限制此类任务的单次资源规模或运行时长，并允许在更适合的空闲窗口填充。

## 55.16 在线推理与训练资源隔离

在线推理侧重持续可用、延迟 SLO、扩缩和发布；训练侧重多卡吞吐、gang、长时占用与 checkpoint。若共享设备池，需要明确哪个任务能被中断、延迟目标如何保护、推理扩容如何获得资源、训练回收后如何恢复。

隔离可通过物理分池、不同 GPU flavor、资源配额、优先级与调度策略共同实现。物理分池减少互相影响，但可能出现一边空闲、一边排队；逻辑混部提高共享效率，却需要实测设备干扰、显存、网络和故障行为。是否共享应由 workload 兼容和服务目标决定。

## 55.17 异构 GPU 与设备共享策略

资源 flavor 可以区分 GPU 型号、显存大小、算力能力、区域、驱动/runtime 兼容、拓扑、价格或分区模式。调度器按任务最低要求筛选候选；如果允许用户选择“高性能”或“低成本”，平台要把抽象服务等级映射到实际 flavor，并记录最终选中的设备。

设备共享有不同语义：整卡独占、硬件切分、时间片共享或其他插件实现。不同模式在隔离、显存上限、性能波动和故障处理上不同，不能只用“0.5 张 GPU”代表相同资源。运行后还需采集设备利用、显存、错误和任务有效进度，识别申请过多、设备空转或多租户互相干扰。

## 55.18 调度状态、事件与可解释性

每个 workload 保存提交者、队列、请求资源、quota decision、flavor、拓扑选择、候选节点、绑定结果、运行状态、抢占和恢复事件。关键决策要带原因码和关联 ID，便于用户排查等待、拒绝、驱逐和失败。

“为什么还没运行”不应只显示 Pending。可以说明当前阶段是等 quota、等某个 flavor、等 gang 数量、找不到满足 topology 的节点，还是 Pod placement 被约束挡住；同时指出可由用户修改的条件与需管理员处理的部分。原因解释要尊重多租户权限，避免泄露其他项目的任务或资源策略。

控制面应能展示逻辑配额与物理状态的差异，例如 queue 已获准但 Pod 还未绑定、节点被标为 unhealthy、拓扑分配失效或资源快照过旧。用户可见状态和后台审计事件都要使用一致的状态转换。

## 55.19 成本、占用与有效利用

至少区分以下概念：

| 指标 | 能说明什么 | 不能单独说明什么 |
|---|---|---|
| 已分配 GPU 时间 | 资源被 workload 占用多久 | 设备是否实际执行有用工作 |
| 设备忙碌/显存使用 | 硬件负载或内存状态 | 作业是否按目标取得进度 |
| 有效作业进度 | 训练 step、请求完成或处理条目变化 | 资源费用如何归属 |
| 队列等待与拒绝 | 需求是否被满足以及延迟 | 集群是否高效利用 |
| 抢占和失败重跑 | 中断带来的资源与用户成本 | 策略是否满足公平或业务价值 |

成本按租户、项目、模型/任务、GPU flavor、实际分配时长、借用和抢占事件归因。报告应说明共享节点、空闲保留、失败重跑和平台服务如何分摊。高设备忙碌率若伴随低任务进度或持续高队列等待，可能代表资源紧张，而不是调度优化成功。

## 55.20 与 Kubernetes、Kueue 和 Volcano 的关系

| 组件/能力 | 主要职责 | 设计时要确认 |
|---|---|---|
| Kubernetes device plugin 与扩展资源 | 将设备数量发布到节点资源模型 | 设备类型、分区/共享方式和插件配置 |
| Kubernetes scheduler | 为 Pod 选择节点并绑定 | 节点约束、资源请求、亲和与 feature gate |
| Kubernetes PriorityClass | 表达 Pod 优先级和可否抢占 | Pod 级抢占不能代替 checkpoint |
| Kueue LocalQueue/ClusterQueue | workload 排队、资源 flavor 与配额准入 | quota 借用、cohort、公平和 admission-check 配置 |
| Kueue TAS | 按层级拓扑对 workload 提供 placement 约束或偏好 | 当前文档为 Beta；拓扑标签与 scheduler 集成 |
| Volcano Queue/PodGroup/Gang | 任务队列、资源划分和组调度 | Job/PodGroup API、minAvailable、抢占插件与版本 |
| Kubernetes 原生 Gang | 以 PodGroup 做 all-or-nothing/minCount 调度 | v1.37 Beta 且默认关闭，需启用 GenericWorkload |

这些能力可以组合，但语义不能互换。Kueue 的配额准入不等于节点绑定；Kubernetes 的普通 Pod Priority 不等于训练作业 gang；Volcano 的队列和 Job 也有自己的 API。实现选择应覆盖提交、准入、放置、运行恢复和监控的完整链路。

## 55.21 指标与上线验收

验收不从一个统一利用率数字开始，而是挑选代表性 workload class 和租户组合，验证目标行为：

1. **配额与借用**：一个队列有空闲 nominal quota 时，其他队列如何借用；owner 需要资源时，回收范围是否符合策略。
2. **Gang 与拓扑**：8 卡单机任务、跨机训练和 minCount workload 在资源不足及节点故障时如何等待或恢复。
3. **公平与饥饿**：长时间混合流量下，低优先级队列是否仍有进展，稀缺 flavor 是否被单一租户长期占用。
4. **抢占与恢复**：victim 收到信号后能否 checkpoint、释放资源、重新入队并从预期位置恢复。
5. **推理隔离**：训练突发或节点故障时，在线服务是否仍满足已定义的延迟和可用性目标。
6. **可解释性**：模拟 quota 不足、缺少 topology、device unhealthy 和绑定冲突，确认用户看到的 pending reason 准确。
7. **计量与成本**：对齐调度事件、设备时间、失败重跑、借用和租户账单。

每个测试场景记录集群版本、feature gate、device plugin、资源 flavor、流量形状、调度策略和观察窗口。Kubernetes v1.37 gang、Kueue TAS 和抢占配置都有版本及功能状态，切换版本时需重新验证。

## 55.22 关键取舍

| 取舍 | 一侧收益 | 另一侧代价 | 适用判断 |
|---|---|---|---|
| 租户公平与任务优先级 | 高优先级响应快 | 低级队列可能饥饿 | 采用可审计权重、份额和等待补偿 |
| 高利用率与短等待 | 减少空闲资源 | 队列可能更长、可恢复空间变少 | 按在线与批任务目标分池或整形 |
| Gang 与资源碎片 | 避免半启动无效占卡 | 大任务可能等待更久 | 用最小 worker 语义和拓扑域验证 |
| Pack 与故障隔离 | 节省节点、利于紧凑互联 | 单节点故障影响更多副本 | 训练和推理使用不同放置偏好 |
| 抢占与已完成进度 | 高优先级任务获得资源 | checkpoint、重算和通知成本 | 结合 checkpoint 成本和恢复目标 |
| 设备共享与隔离 | 提高设备利用与租户密度 | 性能波动和边界复杂 | 验证插件语义、显存与互扰 |

## 55.23 系统设计面试回答框架

回答时先问集群、租户和任务类型，再说明任务资源模型和配额层级。随后分别解释 workload admission、GPU flavor/拓扑选择、Pod placement、gang、抢占恢复和调度观测。

可以用两个场景检查设计是否完整：一个跨机 8 卡训练任务需要 gang 和高速互联；一个生产推理服务需要多副本、低延迟和滚动发布。说明当资源不足时两者分别等待、扩缩、抢占或降级的方式，再讲如何验证公平和有效利用。

不要只说“基于 Kubernetes 扩展”。要指出普通 Kubernetes scheduler 能做什么、队列与 quota 由谁提供、gang 是否启用、硬件拓扑怎样暴露、作业 checkpoint 由谁负责。

## 55.24 常见误区

- 只用总 GPU 数判断能否运行，忽略 flavor、节点、拓扑和并行形状。
- 把 quota 当成专属物理卡，忽略 admission 与 placement 的阶段差异。
- 把 Kubernetes PriorityClass 当成 workload gang 或任务恢复方案。
- 认为 scheduler 抢占会自动写 checkpoint；实际需控制器与训练程序配合。
- 把 DRF 当作所有异构 GPU、SLO 和任务不可分场景下的公平保证。
- 只看空闲 GPU 总量，不看是否能组成目标任务所需的节点组和 topology domain。
- 用 GPU busy rate 代表任务有效进度或资源效率。
- 把 Kueue、Volcano 和 Kubernetes API 里的相似名词当成同一调度语义。
- 给出没有窗口、分母和 workload 分组的公平率、碎片率或 utilization 门槛。

## 55.25 练习

1. 把 32 卡训练任务从提交、quota admission、topology assignment 到 Pod binding 画成状态图。
2. 设计两个队列共享两类 GPU 的 nominal quota、borrow 和 reclaim 规则，并说明谁能抢占谁。
3. 用一组 GPU、CPU、内存资源份额计算 DRF dominant share，再指出 GPU 型号差异如何影响公平比较。
4. 对比 Kubernetes v1.37 原生 gang、Kueue admission 与 Volcano PodGroup 的责任阶段和启用条件。
5. 设计 checkpoint-aware victim 选择流程，说明失败恢复、通知和审计字段。
6. 为“总空闲 GPU 足够但跨机 gang 无法启动”设计 pending reason 与排查指标。
7. 混部推理与训练后，设计验证推理 SLO 和训练有效进度的压测与故障演练。

## 55.26 本章小结

多租户 GPU 调度不是挑一个算法，而是把 workload 契约、资源 flavor、队列与 quota、公平、gang、拓扑、placement、碎片、抢占恢复、推理隔离和成本观测组合起来。Quota admission、Pod placement 和运行期恢复属于不同决策阶段，系统要把它们串成用户可理解的状态链。

Kubernetes、Kueue 与 Volcano 的能力随版本和配置变化。实际容量、公平性和恢复结论要绑定硬件、device plugin、feature gate、拓扑和真实 workload 验证。

下一章讨论大模型评估与实验平台，继续看平台如何比较模型和应用变更的效果。

## 本章面试题

**Q1：多租户 GPU 集群调度系统要支持哪些需求？**
回答要点：租户/用户/项目、配额/公平/优先级/抢占、GPU 类型/数量/显存/MIG/拓扑/NVLink/NUMA、CPU/内存/存储/网络、gang/弹性/作业状态、隔离/安全/审计/成本/合规；训练/推理/数据多任务；SLA/利用率/等待/公平/容量。

**Q2：资源模型/拓扑感知/调度算法如何设计？**
回答要点：节点/GPU/互联/机柜/网络/存储/CPU/内存/配额/标签/亲和/污点；资源向量/碎片/拓扑/带宽/延迟；gang/回填/队列/优先级/公平/抢占/弹性/装箱/拓扑匹配；调度决策/事件/可解释/恢复。

**Q3：多租户公平/配额/优先级/抢占如何平衡？**
回答要点：租户/队列/项目权重/配额/min-max/借还/预留/突发/上限、全局/分层公平、老化防饥饿、优先级/抢占/宽限/保存/赔偿；大/小作业/大小租户/关键任务；监控等待/份额/抢占/利用率/公平；避免滥用/饥饿/碎片。

**Q4：gang/弹性/抢占/故障如何与训练生命周期联动？**
回答要点：全有或全无/资源预留/启动/绑定/退出/失败；弹性增删 worker 需检查点/reshard/rendezvous；抢占保存/恢复/通知/幂等；坏节点隔离/替换/重试；状态机/attempt/租约/并发防重复；与启动器/框架协作。

**Q5：隔离/安全/多租户/数据/审计如何设计？**
回答要点：租户/namespace/RBAC/策略/配额/网络策略/存储 ACL/加密/Secret/GPU/MIG/设备/缓存/日志/审计/镜像/供应链；默认拒绝/最小权限/隔离验证；主机/同卡/网络/存储跨租户风险；违规/泄露响应。

**Q6：资源利用率/碎片/容量/成本如何治理？**
回答要点：利用率（分配/使用/有效）/碎片/等待/抢占/闲置/失败/超卖/混部/拓扑/池化/节点大小/作业大小；GPU/存储/网络/CPU/功耗/合同成本；按租户/队列/任务/成功核算/配额/账单；不能只看利用率损害公平/SLO。

**Q7：调度系统的状态/高可用/扩展/接口怎么设计？**
回答要点：作业/队列/节点/资源/配额/拓扑/决策/事件/租约/版本；控制面/调度器 HA/leader/一致性/备份/幂等/限流；API/CLI/UI/租户自助/审批/管理员/审计；大规模节点/调度延迟/数据库/缓存/事件；故障恢复。

**Q8：调度器与 K8s/作业框架/存储/网络/监控如何集成？**
回答要点：Pod/CRD/Operator/device plugin/节点标签/亲和/拓扑/配额/网络/存储/PVC；训练/推理框架/启动器/checkpoint；Prometheus/日志/trace/告警/计费；权限/身份；接口/版本/兼容/混合集群；不重复 K8s 底层但实现 AI 语义。

**Q9：怎样评估/验收多租户 GPU 调度设计？**
回答要点：模拟/回放生产队列/作业/租户/故障/抢占/弹性，指标利用率/有效/排队/尾/公平/份额/抢占损失/恢复/碎片/隔离/越权/成本/公平/SLO；故障/压力/租户争抢/拓扑/弹性/审计；对照 FIFO/公平/配额/回填/弹性策略，说明不确定性。

**Q10：面试中怎样组织多租户 GPU 集群调度答案？**
回答要点：需求/负载（训练/推理/大小/租户/配额/SLO）→资源/拓扑模型→调度目标/策略/公平/抢占/gang/弹性→隔离/安全/生命周期/恢复→容量/成本/治理→架构/接口/集成/扩展/HA→评估/权衡/边界；给一个调度场景算例/决策流程。
