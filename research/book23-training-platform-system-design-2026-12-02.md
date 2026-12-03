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
