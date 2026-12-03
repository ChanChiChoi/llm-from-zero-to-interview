# 第23册第55章：多租户 GPU 集群调度研究记录

日期：2026-12-02

## 范围

核对 Kubernetes 1.37 设备资源、优先级/抢占与原生 gang scheduling，Kueue 的 ClusterQueue/cohort/拓扑感知/抢占，Volcano queue 与 gang 语义，以及 Dominant Resource Fairness 原始论文，用于修订多租户 GPU 调度章节。

## 来源与证据

| 来源 | 证据等级 | 可用于正文的事实 | 边界 |
|---|---|---|---|
| [Kubernetes Device Plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/) | 上游官方文档 | Device plugin 可向节点暴露设备资源；Kubernetes extended resource 按整数计量且不可 overcommit。 | GPU slicing、MIG、time-slicing 等模型由设备插件/供应商实现与配置决定；不能把整数扩展资源模式泛化成所有共享设备机制。 |
| [Kubernetes Priority and Preemption](https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/) | 上游官方文档 | PriorityClass 为 Pod 提供优先级；preemptionPolicy 可选择高优先级 Pod 是否能抢占低优先级 Pod。 | Pod 优先级/抢占不负责训练 checkpoint、作业级状态保存或 Gang 全组恢复；这些需要 workload controller 与应用配合。 |
| [Kubernetes Gang Scheduling](https://kubernetes.io/docs/concepts/scheduling-eviction/gang-scheduling/)；[Kubernetes v1.37 workload-aware scheduling](https://kubernetes.io/blog/2026/05/13/kubernetes-v1-36-advancing-workload-aware-scheduling/) | 上游官方文档与项目博客 | Kubernetes 文档当前标记 gang scheduling 为 v1.37 Beta、默认关闭并要求 GenericWorkload feature gate；PodGroup 的 minCount 支持达到最小数量后原子放置，后续 Pod 被删除/驱逐时运行数仍可能降到阈值以下。 | Beta API 和 feature gate 需在目标集群确认；非启用状态时不能假设普通 Pod scheduling 自动具备 gang 语义。 |
| [Kueue ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)；[Cohort](https://kueue.sigs.k8s.io/docs/concepts/cohort/)；[Workload](https://kueue.sigs.k8s.io/docs/concepts/workload/) | Kubernetes SIG 官方项目文档 | ClusterQueue 为 workload admission 管理资源 flavor、名义 quota、borrow/lend 上限与 Fair Sharing；Workload 由 queue 准入，实际 Pod 仍需后续运行/调度阶段处理。 | Quota accounting/admission 不等于保证专用物理卡，也不自动意味着 Pod 已在节点成功放置；需结合 flavor、节点容量和调度结果理解。 |
| [Kueue Topology-Aware Scheduling](https://kueue.sigs.k8s.io/docs/concepts/topology_aware_scheduling/)；[Kueue Preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption/) | Kubernetes SIG 官方项目文档 | Kueue TAS 当前文档标记 Beta；支持 required/preferred topology、切片等策略。Preemption 可由队列/借用/fair sharing 配置决定候选 workload。 | 具体拓扑标签、资源 flavor、feature gate、preemption 算法和恢复行为按 Kueue 版本及配置变化。 |
| [Volcano v1.16 Gang plugin](https://volcano.sh/docs/v1.16.0/scheduler/plugins/gang/)；[Volcano Queue](https://volcano.sh/docs/concepts/queue/) | 上游项目文档 | Volcano 通过 PodGroup/Job 的 minAvailable 语义处理组调度；Queue 用于 PodGroup 排队与资源划分。 | 与 Kubernetes 原生 Workload/PodGroup、Kueue admission 的 API 和执行阶段不同；功能需按所部署 Volcano 版本确认。 |
| [Dominant Resource Fairness (USENIX NSDI 2011)](https://www.usenix.org/conference/nsdi11/dominant-resource-fairness-fair-allocation-multiple-resource-types) | 原始同行评审研究 | DRF 用用户在不同资源类型上的最大归一化份额（dominant share）表达多资源公平分配。 | 这是调度策略的理论模型，不自动解决 GPU 型号、拓扑域、不可分任务、SLO、优先级和抢占恢复；工程实现需定义可比资源集合与权重。 |

## 修订结论

- 把调度拆为身份/配额与 workload admission、flavor/拓扑选择、Kubernetes node placement、运行期设备使用和作业恢复阶段。
- 将“quota”写作可配置的准入/借用账本语义，不等同于物理专用卡预留；借用和回收按具体队列树及版本配置定义。
- 加入 Kubernetes v1.37 Beta、默认关闭的原生 gang scheduling；不再把 gang support 只归给 Volcano，但明确 feature gate 和 minCount 运行期边界。
- 将 Kueue TAS 与 quota admission、Pod placement 分层解释；Kueue 当前 TAS 文档为 Beta，拓扑语义包括 required/preferred 选择。
- 说明 Kubernetes PriorityClass/preemption 作用于 Pod 调度，checkpoint 与作业恢复需 workload controller/训练代码支持。
- 将 DRF 留作多资源公平性的解释模型，不将其权重化 share 指标写成普遍公平门槛；公平审计按 workload、GPU flavor、服务等级与观察窗口定义。
- 删除碎片率、拓扑得分、有效利用率、抢占损失等堆叠公式和 300 行 toy 审计程序；改为按 workload classes 的场景指标、失败原因和恢复演练验收。
- 区分设备扩展资源的整数/不可 overcommit 语义与设备插件额外实现的 MIG/time-slicing 等共享方式。

## 未验证边界

- 未在仓库集群部署 Kubernetes 1.37、Kueue 或 Volcano；目标集群版本、feature gate、GPU 插件和集成类型未核对。
- DRF 理论模型与具体调度器策略不等同；任务不可分、拓扑、异构卡、推理 SLO 与业务优先级会改变公平判断。
- gang scheduling 解决准入/初始放置的组约束，不保证任务在运行期间一直满足最小 worker 数，也不代替 checkpoint。
- 设备容量与性能由 GPU 型号、分区模式、驱动、网络拓扑和应用负载共同决定，需使用实际作业测试。
