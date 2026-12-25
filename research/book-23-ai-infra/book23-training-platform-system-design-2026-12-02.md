# 第23册研究记录：训练平台系统设计面试题

- 日期：2026-12-02
- 范围：第25章综合设计涉及的队列准入、训练控制器、分布式启动、批任务重试和跨服务观测。
- 方法：核对 Kubernetes、Kueue、Kubeflow、PyTorch 和 OpenTelemetry 官方文档；不记录本册审阅进度。

## 来源与发现

### Kubernetes Job

来源：[Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/)，于 2026-12-02 核对。

- Job 是面向完成任务的 Kubernetes workload controller。
- 官方文档明确指出，即使 parallelism 和 completions 都为 1，同一程序也可能被启动两次。
- 正文据此不承诺 exactly-once 执行，要求使用 attempt 身份、幂等状态更新和原子/条件 artifact commit。

### Kueue Workload 与 Admission

来源：[Workload](https://kueue.sigs.k8s.io/docs/concepts/workload/)及[Admission](https://kueue.sigs.k8s.io/docs/concepts/admission/)，于 2026-12-02 核对。

- Kueue Workload 是准入单位，可表示一个或多个相互协作的 Pod；Kueue 可为 Kubernetes Job 创建和同步 Workload。
- admission 流程涉及配额预留，也可以等待 admission checks；启用 topology-aware scheduling 时也可检查物理资源可行性。
- 正文区分准入、底层 Pod 放置和 launcher 形成 worker group，避免将这些阶段写成同一控制器的无边界职责。

### Kubeflow Trainer v2

来源：[Operator Guides](https://trainer.kubeflow.org/en/latest/operator-guides/)和[Migration to Trainer v2](https://trainer.kubeflow.org/en/latest/operator-guides/migration.html)，于 2026-12-02 核对。

- v2 的 TrainJob、TrainingRuntime、ClusterTrainingRuntime API 将工作负载声明与可复用运行环境/框架配置分开。
- 这是一种高层训练抽象示例，不说明所有平台都必须采用该 CRD。

### PyTorch torchrun

来源：[torchrun (Elastic Launch)](https://docs.pytorch.org/docs/stable/elastic/run.html)，于 2026-12-02 核对。

- torchrun 通过环境变量提供 rank、local rank、world size 与 rendezvous 信息。
- worker 失败可能导致整个 worker group 重启；节点变化会重新形成 worker group。
- 文档明确提醒 rank 不稳定，弹性情形下 world size 可变。正文因此要求 rank 来自当前 rendezvous，并将数据分片/恢复和拓扑变更策略纳入设计。

### OpenTelemetry Context Propagation

来源：[Context Propagation](https://opentelemetry.io/docs/concepts/context-propagation/)，于 2026-12-02 核对。

- 传播上下文可跨服务关联 trace，并使 log 等信号携带关联信息。
- 正文将 trace context 作为 job/run/attempt 关联之外的分布式观测能力，不把它视为 TrainingJob 元数据或审计记录的替代品。

## 采用的写作结论

- 先澄清工作负载画像和目标，不虚构固定规模或 SLO。
- 使用 TrainingJob/Run/Attempt 分层表达声明、逻辑运行和实际执行。
- 将 admission、资源可行性、Pod placement、launcher worker group 区分为连续阶段。
- 通过 Kubernetes Job 重复启动语义说明幂等和产物提交的必要性。
- 结合固定规模/弹性训练解释 gang、rank、world size、checkpoint 和数据恢复的取舍。
- 用模块输入/输出、责任主体和故障路径取代伪通用覆盖率审计公式和 toy Python gate runner。

## 未验证边界

- 未在本仓库的集群上测试 Kubernetes、Kueue、Kubeflow Trainer 或 torchrun。
- Kueue 的 API/功能与版本、feature gate 和集群配置有关；架构选择时需核对部署版本。
- “恰好一次”副作用需要依赖具体存储和提交协议；本章不指定特定数据库事务或 artifact registry 实现。
- 队列目标、资源策略和恢复时限取决于工作负载、集群实测和业务目标。

## 2026-12-08 补充核对

### Kubernetes Job 的重启和重复执行语义

来源：[Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/)，于 2026-12-08 核对。

- Pod 中的容器失败时，Job 根据 restartPolicy 和失败策略重启容器或创建新 Pod；程序要处理本地重启以及在新 Pod 中重启时遗留的临时文件、锁和未完成输出。
- 文档明确指出，即使 parallelism 和 completions 均为 1，程序也可能被启动两次。因此系统设计不能假设业务副作用天然 exactly-once；正文用幂等提交键、Attempt 历史和条件写入作为平台设计要求，而不是 Kubernetes Job 的内建承诺。

### Kueue 准入与 Pod 调度职责

来源：[Admission](https://kueue.sigs.k8s.io/docs/concepts/admission/)、[Workload-Aware Scheduling](https://kueue.sigs.k8s.io/docs/concepts/workload_aware_scheduling/)、[Workload](https://kueue.sigs.k8s.io/docs/concepts/workload/)，于 2026-12-08 核对。

- 当前文档将 Kueue admission 描述为 Workload 是否可以开始执行的决策，包括逻辑配额预留、启用时的拓扑/物理资源检查，以及可选 AdmissionChecks。
- Workload-Aware Scheduling 文档区分 Kueue 准入、Workload/PodGroup 创建和 kube-scheduler 对 Pod 的实际放置。具体行为依赖配置与使用的调度集成。
- 正文据此将队列准入、资源可行性、Pod 放置和 launcher 进程启动作为相邻但不同的阶段；不把“Kueue admitted”写成所有 Pod 已运行的证明。

### Kubeflow Trainer v2 的运行时模板

来源：[Kubeflow Trainer Runtime Guide](https://trainer.kubeflow.org/en/latest/operator-guides/runtime.html)、[Migrating to Kubeflow Trainer v2](https://trainer.kubeflow.org/en/latest/operator-guides/migration.html)，于 2026-12-08 核对。

- 当前文档说明 TrainingRuntime / ClusterTrainingRuntime 是由平台管理员维护、供 TrainJob 引用的模板或 blueprint；前者按 namespace 管理，后者为 cluster-scoped。
- 文档示例使用 trainer.kubeflow.org/v1alpha1。正文只把 TrainJob 引用可复用 runtime 当作一类设计示例，不将其描述为所有平台的通用标准或稳定 API 结论。
- 相关 API、运行时和调度能力持续演进；实际选型前需要核对目标 Kubeflow Trainer 版本和安装配置。

### torchrun worker group 与 rank 变化

来源：[torchrun Elastic Launch](https://docs.pytorch.org/docs/stable/elastic/run.html)，于 2026-12-08 核对。

- torchrun 文档说明，worker 失败时 worker group 会整体停止，并可按 max_restarts 重启；节点加入或退出也会重建 worker group。
- 重启后 rank 可能改变；使用弹性成员时 world size 也可能变化。该机制是 torchrun 的语义，不代表所有 launcher 都以相同方式重启。
- 正文因此要求把 rank 视为当前 worker group 的运行时位置，不绑定固定节点或永久数据分片；拓扑变化能否恢复还要由训练代码、优化器和数据读取器支持。

### OpenTelemetry 上下文传播

来源：[Context Propagation](https://opentelemetry.io/docs/concepts/context-propagation/)，于 2026-12-08 核对。

- OpenTelemetry Context Propagation 用于在进程或服务之间传递上下文，帮助关联 traces 和其他观测信号。
- 它不替代业务层稳定的 job/run/attempt ID，也不自动为未埋点的服务生成完整训练生命周期信息。正文同时保留业务关联 ID 和 trace context 两类用途。

## 未验证边界补充

- 未在本仓库的 Kubernetes 集群上运行 Kueue、Kubeflow Trainer、torchrun 或 OpenTelemetry。
- Kueue、Kubeflow Trainer 和 Kubernetes 的功能状态及配置可能随版本变化；示例只描述本轮核对的官方文档能力。
- 幂等键、Attempt 状态、checkpoint commit 和 artifact 条件提交属于平台/存储层设计要求，未指定某个数据库、对象存储或注册表实现。
