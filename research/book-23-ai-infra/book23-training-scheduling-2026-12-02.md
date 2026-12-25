
# Book 23 训练任务调度研究记录

- 日期：2026-12-02
- 范围：第 13 章队列、准入、配额、优先级、公平性、gang、抢占、backfill、拓扑和调度观测
- 检索范围：官方项目文档、论文原文；结论只支持其明示的 API/算法语义，不代表所有版本或所有平台均采用相同行为。

## 关键证据与适用边界

### Kubernetes Priority 和 preemption

[Kubernetes Pod Priority and Preemption](https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/) 描述 PriorityClass、Pod 调度顺序及节点内抢占。`preemptionPolicy: Never` 可使高优 Pod 在调度队列中先于较低优 Pod 排队，但不会驱逐后者；它仍可能被更高优 Pod 抢占。抢占发起后，受害 Pod 会经历优雅终止时间，资源不一定立即释放。PodDisruptionBudget 对调度器抢占只是 best effort。该机制本身不理解训练 checkpoint，也不保证多个 worker 作为一个训练工作负载整组恢复。Kubernetes 调度组和 PodGroup 的当前成熟度须按目标集群版本、feature gate 与实现检查；对应资源路径在第 12 章。

### Kueue 准入、队列和公平性

[Kueue Admission](https://kueue.sigs.k8s.io/docs/concepts/admission/) 将 Workload 准入描述为队列策略、ClusterQueue 名义 quota/resource flavor、可用容量和可选 AdmissionCheck 的决策；admitted/reserved 与 Pod 已绑定、容器已启动、worker 已就绪是不同状态。

[Kueue ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/) 和 [Cohort](https://kueue.sigs.k8s.io/docs/concepts/cohort/) 描述名义 quota、跨队列借用/出借及上限等治理模型。实际资源可借用性取决于对象关系与配置，不能把 quota 数值当成节点上实时空闲的设备数。

[Kueue Fair Sharing](https://kueue.sigs.k8s.io/docs/concepts/fair_sharing/) 区分基于 LocalQueue 历史资源使用的 admission fair sharing，与在 ClusterQueue/Cohort 共享可借资源时使用的 fair-share 抢占策略。Fair sharing 并不自动等同于经典 DRF 算法，也不意味着对每个训练作业的服务时间公平。

[Kueue Preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption/) 以 Workload 为决策层描述候选限制、队列/共享域策略、受害者选择与抢占优先关系；具体机制受 Kueue 版本和配置控制。它与 Kubernetes 原生逐 Pod 抢占的粒度不同。

[Kueue Topology Aware Scheduling](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/) 区分拓扑偏好与拓扑要求；要求可能限制 PodSet 到单一拓扑域。设置硬拓扑约束会缩小候选放置集合，因此需要与工作负载通信画像、容量规划一起评估。

### Volcano 调度阶段与队列

[Volcano Scheduler Overview](https://volcano.sh/docs/scheduler/overview/) 描述周期调度及可配置 action/plugin 的执行顺序，包含 enqueue、allocate、preempt、reclaim、backfill 等动作。该顺序和策略属于 Volcano 实现配置，不能外推为通用 scheduler 流程。

[Volcano Queue](https://volcano.sh/docs/concepts/queue/) 描述队列的 capability 上限、priority、guarantee、deserved 以及资源借用/回收等概念。具体语义应按所部署版本及配置验证。

### Slurm Backfill

[Slurm Scheduling Configuration Guide](https://slurm.schedmd.com/sched_config.html) 说明 backfill 会在不推迟高优先级待运行作业预期启动时间的前提下启动较低优先级作业；规划依赖合理的运行时限，Slurm 会基于作业运行时间与资源请求推算启动窗口并预留未来资源。其实现使用 Slurm 的作业/分区、节点和配置模型。正文只把“保护未来预留、利用不会阻塞预留的空档”作为经典 backfill 思想，不声称所有 GPU 调度器具有 Slurm 的保证。

[Slurm Quick Start Administrator Guide](https://slurm.schedmd.com/quickstart_admin.html) 也指出 backfill 的有效性依赖用户提供作业时限。

### 多资源公平性模型

Ghodsi 等人的原始论文 [Dominant Resource Fairness: Fair Allocation of Multiple Resource Types](https://people.csail.mit.edu/matei/papers/2011/nsdi_drf.pdf) 将用户占用各资源总量的最大比例定义为 dominant share，并在论文模型下分析多资源分配的公平性质。正文用该概念解释“同时看 GPU、CPU、内存等维度”的公平份额；GPU 是离散且异构资源，作业常含 gang、拓扑与不可分割约束，因此不能将经典模型的理论性质直接宣称为生产集群的保证。

## 尚需按部署验证

- Kubernetes、Kueue、Volcano、Slurm 的功能随版本演进，核对目标集群版本、feature gates、调度器配置和队列 CRD。
- checkpoint 是否 durable、一致并可由新 worker 恢复，由训练框架、存储和平台协议共同决定。
- fairness 的实际含义取决于租户边界、资源计量口径、观察窗口、权重、异构资源与抢占约束。
- backfill 的等待时间保护依赖运行时限和资源预留模型；训练任务若超出计划或终止/保存行为不匹配，可能影响预留或产生恢复成本。
- GPU 利用率和节点空闲量不足以推断训练有效进度、可调度形状或最终完成成本；需联接 workload 阶段、设备映射、checkpoint 和训练吞吐数据。

## 2026-12-08 官方资料复核补充

本次复核队列、准入、公平、抢占、backfill 与多 worker 就绪的官方资料。框架示例只支持其明确写出的 API 和版本，不把实现规则推广成所有调度器的默认行为。

### 队列、准入、配额和公平

- Kueue Admission：<https://kueue.sigs.k8s.io/docs/concepts/admission/>。当前文档将 Workload 准入描述为 quota reservation、可选的 topology-aware physical capacity 检查和 AdmissionChecks；quota reservation/admitted 与 Pod 已放置、容器启动、worker ready 是不同状态。
- Kueue Fair Sharing：<https://kueue.sigs.k8s.io/docs/concepts/fair_sharing/>；Admission Fair Sharing：<https://kueue.sigs.k8s.io/docs/concepts/admission_fair_sharing/>；Preemption：<https://kueue.sigs.k8s.io/docs/concepts/preemption/>。Kueue 的 admission fair sharing 按 LocalQueue 的历史资源使用给 Workload 排序；Fair Sharing 还参与可借资源的跨队列抢占。两者是 Kueue 的配置机制，不等同经典 Dominant Resource Fairness，也不自动意味着每个任务的等待时间公平。
- Volcano Queue：<https://volcano.sh/docs/concepts/queue/>；Scheduler Overview：<https://volcano.sh/docs/scheduler/overview/>。Queue 的 `capability`、`deserved`、`guarantee`、`weight` 和 `reclaimable` 具有具体 scheduler plugin/configuration 依赖；队列准入、队内 preempt、跨队列 reclaim 与 backfill 是不同 action。不要脱离启用的插件把字段名称解释成通用 K8s 配额。
- Dominant Resource Fairness 原始论文：<https://people.csail.mit.edu/matei/papers/2011/nsdi_drf.pdf>。论文在其多资源分配模型假设下定义 dominant share 并分析公平性质。生产 GPU 集群的离散/异构设备、gang、拓扑、队列规则和抢占限制不自动满足该模型假设。

### 优先级、抢占、gang 与恢复

- Kubernetes Pod Priority and Preemption：<https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/>。高优 Pod 可以排在低优 Pod 之前；`preemptionPolicy: Never` 禁止它发起驱逐，但仍可能被更高优 Pod 抢占。原生抢占按 Pod/Node 处理，victim 先进入优雅终止，资源不会即时释放，PDB 约束为 best effort。
- Kueue Preemption：<https://kueue.sigs.k8s.io/docs/concepts/preemption/>。Kueue 可按 Workload 维度选取受害工作负载并按 ClusterQueue/cohort、优先级与配额政策行动；这是 Kueue Workload 策略层，与 Kubernetes 原生 Pod 抢占粒度不同。具体目标和开关由配置决定。
- Kubernetes PodGroup / workload-aware scheduling 当前状态见[第 12 章研究记录](book23-kubernetes-gpu-resource-management-2026-12-02.md)。本章把 gang 的整组约束与队列准入、容器启动、训练 rendezvous readiness 分开描述。
- Checkpoint 感知的抢占需区分发出终止、程序完成一致快照、进程退出和设备释放；现有 Kubernetes Pod Priority 文档不承诺训练 checkpoint 协议。第 10 章描述 checkpoint 本身，本章只讨论调度控制器如何消费其可恢复性元数据。

### Backfill、资源形状和观测

- Slurm Scheduling Configuration：<https://slurm.schedmd.com/sched_config.html>；Slurm FAQ：<https://slurm.schedmd.com/faq.html>。Backfill 可在不推迟高优作业预期启动时间的前提下启动低优作业；保护效果依赖合理的运行时限、作业资源请求和 Slurm 预留计划。正文只借用“填补不影响既定计划的空档”这一思想，不宣称 K8s 队列有相同保证。
- Kueue Topology-Aware Scheduling：<https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/>。required/preferred topology 影响 podset 放置范围和准入；硬约束会缩小候选资源集合。
- Volcano scheduler actions：<https://volcano.sh/docs/scheduler/actions/>。enqueue、allocate、preempt、reclaim、backfill 的顺序和启用关系受 scheduler 配置影响；尤其 enqueue 与 preempt/reclaim 的组合有具体行为限制，应按部署版本验证。

本次只核对官方资料和 DRF 原始论文，没有运行 Kueue/Volcano/Slurm 调度实验，也没有模拟抢占、检查点恢复或 backfill 启动时间。教学场景中的节点数、GPU 布局和任务规模仅用于解释策略，不代表实测效果。
