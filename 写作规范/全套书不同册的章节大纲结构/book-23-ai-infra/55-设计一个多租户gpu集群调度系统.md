# 第55章 设计一个多租户 GPU 集群调度系统

本章从集群用户提交任务开始，设计共享 GPU 集群的准入、队列、资源分配和节点放置控制面。系统既要管理 GPU 型号与节点拓扑，也要处理 CPU、内存、网络、存储、隔离、优先级、配额、抢占、checkpoint 和服务等级。

正文区分资源声明、配额准入、Pod placement 和运行期设备健康；说明 Kubernetes 原生能力、Kueue 与 Volcano 的示例边界。公平策略、gang scheduling、拓扑和抢占都需结合具体工作负载与版本配置，不给出通用“最优算法”或利用率门槛。

## 55.0 本章范围与设计方法

采用用户目标、任务/资源模型、队列与配额、调度和 placement、运行恢复、观测与验收的顺序。Kubernetes、Kueue 与 Volcano 作为版本化实现例子，不把各自功能混成一个架构。

## 55.1 题目理解与系统边界

厘清题目是在设计批任务队列、GPU 节点 scheduler、组织级配额控制面，还是覆盖在线推理和训练的统一资源平台。说明哪些部分由底层 Kubernetes 调度、device plugin、驱动/runtime、作业控制器和用户任务代码负责。

## 55.2 工作负载与需求澄清

调查训练、推理、评估、embedding、数据处理等任务的资源形状、持续时间、可抢占性、checkpoint、拓扑需求、峰值、区域和租户目标。区分在线服务、交互作业与可延迟批任务的 SLA。

## 55.3 服务目标与调度结果

用排队等待、准入时延、任务启动、完成率、有效进度、抢占恢复、租户份额、利用率和成本描述目标。明确分母、窗口、工作负载分类和责任人；公平、利用率与延迟间的权衡由业务优先级决定。

## 55.4 总体架构与决策阶段

分解身份与策略、队列/配额准入、集群资源视图、placement、作业控制器、Kubernetes scheduler、设备管理、遥测与成本系统。指出各阶段输入输出及决策事件，避免把 admission、placement 和运行期调度混为一谈。

## 55.5 GPU 与集群资源模型

表达 GPU 型号、设备/分区类型、显存能力、节点、CPU、内存、存储、网络、区域、拓扑层级、驱动/runtime 兼容和健康状态。区分逻辑可配额资源与实际物理设备；分享、切片或过量承诺需有实现明确的资源模型。

## 55.6 Workload 与作业契约

任务请求包括 tenant/project、队列、资源、最小并行规模、优先级、允许的 GPU flavor、拓扑偏好、deadline、重试、checkpoint 和终止语义。区分用户声明与控制器/系统观察到的状态。

## 55.7 租户队列与服务等级

设计 LocalQueue/ClusterQueue 或等价分层，定义归属、优先级、最大并发、适用资源类型、服务等级、允许的借用和审计范围。说明队列粒度如何影响隔离、配置复杂度与资源合并效率。

## 55.8 Quota、借用与资源归还

区分名义份额、可借额度、lending/borrowing 上限、突发与回收条件。说明 Kueue 等系统中的 quota admission 是配额账本/准入，不等同于专用物理预留；发生回收时需要关联受影响 workload 和物理放置。

## 55.9 多资源公平与饥饿控制

讲解 weighted sharing 与 DRF 的 dominant share 直觉，说明 GPU 型号、拓扑、并行度、优先级和任务不可分割性会改变公平问题。用等待年龄、份额、优先级和可运行性组合处理饥饿，并定义公平审计口径。

## 55.10 Gang Scheduling 与最小并行规模

说明分布式任务为何需要一组 Pod 达到 all-or-nothing 或 minCount 后再启动。比较 Kubernetes v1.37 Beta 且默认关闭的原生 gang scheduling 与 Volcano/Kueue 相关能力；强调准入成功不意味着运行期任务永不降至最小规模以下。

## 55.11 拓扑感知调度

依据 GPU 互联、NUMA、GPU-NIC、主机、机架和网络域建立分层拓扑。区分要求放置、偏好放置、拓扑 slice 和分布式容忍；确认 inventory 与 topology label 可信且及时。

## 55.12 Placement、资源 flavor 与节点选择

描述筛选可用资源 flavor、节点约束、健康/亲和、pack/spread、数据局部性和可行性评分。分别考虑分布式训练通信、推理高可用和批任务回填，说明 scheduler snapshot 和实际资源变化之间的竞争条件。

## 55.13 碎片与集群可运行性

区分空闲 GPU 数量与满足指定任务形状的可运行容量。监控按 GPU flavor、节点/拓扑域和任务尺寸分类的可行资源；通过队列整形、回填、短任务限制、可控抢占或添加资源改善碎片。

## 55.14 Priority、抢占与恢复

比较 Kubernetes Pod 优先级/抢占和 workload-level admission preemption；设计 victim 选择、终止宽限、checkpoint、重排、恢复、通知和审计。指出底层 scheduler 不会自动理解训练进度，checkpoint/重启需要作业控制器与应用配合。

## 55.15 低优先级与机会式任务

使用可回收队列承载探索、评估或批处理任务。约定启动与完成目标、抢占时限、checkpoint 能力和结果保留；Opportunity workload 必须明确可能被回收的资源与用户影响。

## 55.16 在线推理与训练资源隔离

讨论在线推理的延迟/可用性 SLO、常驻副本、扩缩与发布，及训练任务的吞吐、gang 与长时运行需求。比较物理分池、逻辑配额、优先级与时间隔离，并验证共享时的干扰与故障影响。

## 55.17 异构 GPU 与设备共享策略

按模型/任务兼容性、显存、驱动/runtime、互联、价格和可用性选择设备。区分独占 GPU、硬件分区与软件 time-slicing 等不同资源语义；不能把设备数直接当成同质容量。

## 55.18 调度状态、事件与可解释性

记录任务从提交、校验、排队、准入、资源预留、绑定、运行、抢占到完成的状态和原因。用户能够查询未运行原因、缺失的 flavor/拓扑/配额、可能的回收路径与预计下一步。

## 55.19 成本、占用与有效利用

分别观测设备分配、设备忙碌、任务有效进度、空闲分配时长、失败重跑、抢占损失、排队和租户成本。GPU utilization 不能单独代表任务产出或共享平台效率。

## 55.20 与 Kubernetes、Kueue 和 Volcano 的关系

解释 Kubernetes 的设备插件/扩展资源、PriorityClass 与 Pod placement；Kueue 的 workload、ClusterQueue、ResourceFlavor、quota borrowing、fair sharing 和 TAS；Volcano 的 Queue、PodGroup 和 gang plugin。注明功能阶段、版本及 feature gate，按所选组件组合验证。

## 55.21 指标与上线验收

构建以实际 workload classes 为单位的基准和演练，验证队列公平、借用回收、gang 最小规模、拓扑命中、碎片、抢占恢复、推理 SLO、设备故障和调度解释。指标都需定义分母、资源 flavor、观测窗口与场景，不合成为统一准入公式。

## 55.22 关键取舍

比较公平与优先级、资源利用与等待、gang 与碎片、pack 与容错、抢占与有效进度、设备共享与隔离、统一资源池与服务分池、自动化与调度可解释性。

## 55.23 系统设计面试回答框架

按需求、任务/资源模型、队列与配额、准入和 placement、gang/拓扑/抢占、隔离、可观测性和验证组织回答。通过一个 8-GPU 多机训练任务和一个推理服务说明调度差异。

## 55.24 常见误区

纠正把 GPU 数量当作同质资源、把配额当物理预留、把 Kubernetes PriorityClass 当 gang scheduler、认为抢占自动保存 checkpoint、把 DRF 当作所有环境下的公平保证、用空闲 GPU 数代替碎片分析、只用忙碌率表示有效利用。

## 55.25 练习

绘制 workload admission 与 node placement 两阶段；为 GPU flavor 和 ClusterQueue 设计共享策略；分析不同拓扑需求的可行性；设计抢占恢复协议；计算一个 DRF 示例并指出其未涵盖的因素；为 inference 与训练混部设计验收场景。

## 55.26 本章小结

总结多租户 GPU 调度需要把任务契约、配额、公平、设备类型、拓扑、placement、gang、抢占恢复、隔离和调度解释组合起来。容量和公平结论必须绑定资源模型、配置与 workload 场景，并通过实际调度演练校准。

## 研究证据记录

本章的来源版本、证据边界和未验证项见[研究记录](../../../research/book23-multi-tenant-gpu-scheduling-2026-12-02.md)。
