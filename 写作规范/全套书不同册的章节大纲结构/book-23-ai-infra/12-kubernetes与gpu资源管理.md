# 第 12 章 Kubernetes 与 GPU 资源管理

## 章节契约

本章回答：Kubernetes 如何把节点上的 GPU 变成工作负载可申请、可分配、可观察和可治理的资源？核心是沿着资源路径区分工作负载准入、Pod 调度、节点设备分配、容器设备暴露和应用运行；明确传统 device plugin/extended resource 与 Dynamic Resource Allocation（DRA）两条 API 路径，以及调度组、MIG、共享和拓扑等能力的适用范围与版本成熟度。

读者应能解释 GPU request 如何从 Pod 到节点设备，识别 Pending 与容器看不到 GPU 的不同根因，按训练/推理需求设计资源申请、共享、拓扑、配额和监控，并说明 K8s 原生机制、厂商组件与上层队列/调度器各自的职责。

本章不把 Kubernetes 写成大模型完整调度平台。队列、优先级、抢占和公平性策略在第 13 章展开；硬件互联拓扑在第 7 章展开，网络协议与集合通信在第 8 章展开；容器内驱动与 CUDA 用户态在第 11 章展开。

## 结构与知识范围

### 12.0 本章范围与版本边界

说明本章围绕设备资源生命周期组织，并标明 Kubernetes 与 GPU Operator 等快速演进组件的版本依赖；引导读者区分稳定接口与可选/实验功能。

### 12.1 Kubernetes 在 AI Infra 中的位置

说明 K8s 负责声明式编排、Pod 放置、服务和基础资源管理；训练/推理平台负责将工作负载和资源画像转成 K8s API；调度器和插件需要工作负载感知能力时由扩展补齐。

### 12.2 对象与控制面角色

介绍 Pod、Node、Job、Deployment、Namespace、CRD 和 Operator。区分 API 对象、控制器期望状态、scheduler 节点绑定、kubelet 执行与应用 rank/服务状态；指出训练专用 Job API 通常来自已安装的 operator/平台。

### 12.3 GPU 资源如何表达

解释传统 extended resource 的整数、不可 overcommit 语义，以及 NVIDIA 设备插件常见的 nvidia.com/gpu 资源名；说明 request/limit 约束及 CPU/内存与 GPU 的差别。引入 capacity/allocatable 以及健康设备变化的影响。

### 12.4 传统路径：Device Plugin

按插件发现与注册、节点发布资源、scheduler 按资源放置、kubelet 设备管理器分配、runtime 注入设备的顺序解释传统路径。界定插件与 scheduler、kubelet、容器运行时的职责。

### 12.5 新路径：Dynamic Resource Allocation

介绍 DeviceClass、ResourceClaim/Template、驱动和 scheduler 的基本关系；说明 DRA 核心 API 已稳定，但 GPU 厂商驱动的具体能力成熟度、CDI 依赖和 feature gate 仍要按目标版本检查。提及当前 Kubernetes DRA 资源抢占限制，具体队列策略另章处理。

### 12.6 GPU Operator 管什么

说明 Operator 可自动化驱动、Container Toolkit、设备发现/分配、MIG 管理和 DCGM 等组件，但实际部署可由 Operator 管理或使用预装组件。区分 NVIDIA 传统 device plugin 的 ClusterPolicy 与 DRA 的 GPUCluster 部署路径，禁止将组件清单写成必然默认值。

### 12.7 从申请到任务 ready：完整调度链

沿用户申请、队列/配额准入、scheduler 选择节点、kubelet 设备分配、容器启动、框架初始化、worker readiness 展开。解释每一层的失败信号不同，Pod 被绑定到节点不等于 GPU 程序已经可运行。

### 12.8 默认调度、Scheduling Group 与 gang

说明默认调度以 Pod 为单位的资源可行性与约束；当前 Scheduling Group/PodGroup gang 能力的版本状态、feature gate 和 minCount 语义；说明队列系统可处理工作负载准入和 all-or-nothing readiness，但不能假定任意集群已启用同一种实现。

### 12.9 GPU 碎片与可调度容量

用按节点排列的 GPU 空闲数说明为何总空闲卡数不等于一个分布式任务可用的完整放置集合。讨论 bin packing、小任务池、大任务节点组和拓扑约束的冲突；不使用不具普遍性的碎片化指标或阈值公式。

### 12.10 拓扑：节点内与集群级分别处理

区分 NUMA、GPU-GPU、GPU-NIC、跨节点和机柜拓扑。说明 Topology Manager 汇聚 kubelet 资源管理器的 NUMA hints，属于节点内协调；不能替代上层 scheduler 对多节点 GPU collective 路径的 placement。拓扑约束应按通信画像和实测选择。

### 12.11 Labels、Affinity、Taints 与 Tolerations

说明标签用于表达节点属性，资源数量由 API 资源容量表达；node affinity 选择适用节点，taint/toleration 控制进入资格。指出自定义标签需要来源和更新治理，硬约束可能缩小可调度集合。

### 12.12 GPU 独占、MIG、时间片与 MPS

比较整卡独占、支持型号上的 MIG 硬件分区、插件时间片 oversubscription 与 MPS 的不同隔离和资源语义。说明 vendor 与 Kubernetes 版本/驱动路径会影响可用性；时间片不是比例算力保证，MIG 重配置可能要求排空工作负载，不能把任何共享模式当成通用小卡。

### 12.13 训练与推理的资源画像

将训练 worker 数、每 worker GPU、同时启动、通信局部性和 checkpoint 生命周期映射到 Job/Operator/PodGroup/claim；将推理副本、SLO、扩缩容、启动模型和服务可用性映射到 Deployment 或 serving controller。说明 CRD/operator 为附加组件。

### 12.14 Namespace、Quota 与租户治理

解释 Namespace/RBAC 和 ResourceQuota 的分工；说明 extended GPU request 和 DRA ResourceClaim 可有不同 quota 维度。Quota 限制命名空间资源申请，不等同实时 GPU 使用率、调度公平性、成本账单或实际可用容量。

### 12.15 监控与资源归因

关联节点 GPU、GPU/MIG 实例、设备标识、Pod、namespace、workload 与团队。区分 capacity/allocatable/requested/allocated/utilized；说明 DCGM Exporter 和 Prometheus 是实现例子，时间片共享时 Pod 级归因可能受限。

### 12.16 常见故障与排查顺序

分别分析 Pending、看不到 GPU、节点有空闲卡仍不可调度、部分 worker 未就绪、GPU 不健康、MIG/共享配置变化和 Pod 指标缺失。用 events、quota、node 状态、scheduler/group 状态、kubelet/plugin/operator 日志和运行时验证逐层定位。

### 12.17 贯穿示例：两个 worker 的训练作业

跟踪一项需要两个 worker、每个 worker 多张 GPU 的训练申请从平台画像到队列准入、组调度、节点选择、设备分配、CUDA 可用和 worker readiness 的状态；不伪造集群输出或性能数字，展示失败时对应检查层。

### 12.18 面试回答与常见追问

围绕底座职责、资源 API 路径、gang、拓扑、碎片、MIG/时间片、多租户和运行证据组织系统回答；追问要求区分机制、厂商实现与集群版本。

### 12.19 练习与本章小结

练习围绕 GPU Pod 申请、Pending 事件排查、多 worker 资源放置、共享模式选择和监控归因。小结重申资源表达、调度、设备分配和任务运行是不同阶段，并衔接第 13 章队列与调度治理。

## 研究和证据约束

正文使用 Kubernetes 官方文档描述 device plugin、extended resource、DRA、Scheduling Group、Quota 和 Topology Manager；GPU Operator 与 device plugin 文档只支持 NVIDIA 具体实现。Scheduling Group、DRA driver 中的 GPU sharing 等能力必须标注当前成熟度和集群启用条件。总卡数、GPU utilization 或插件 ready 单一指标不能替代任务级可调度性证据。详细来源和边界见 research 记录。

## 研究证据记录

本章的来源版本、证据边界和未验证项见[研究记录](../../../research/book23-kubernetes-gpu-resource-management-2026-12-02.md)。
