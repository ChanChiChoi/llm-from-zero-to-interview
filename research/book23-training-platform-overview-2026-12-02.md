
# Book 23 训练平台总览研究记录

- 日期：2026-12-02
- 范围：第 16 章训练平台职责、Kubernetes Job、训练 Operator、launcher、实验追踪和产物管理
- 检索口径：优先项目官方 API 文档；示例仅说明项目自身边界，不作为行业统一平台接口。

## 批处理与训练工作负载控制

[Kubernetes Job](https://kubernetes.io/docs/concepts/workloads/controllers/job/) 表示运行到完成的一次性任务，可创建一个或多个 Pod 并通过完成数、并行度和 backoff 管理作业。Job 的 Pod 失败重建语义不是训练 checkpoint resume；文档还说明任务可能被启动多次，业务输出应处理幂等性/重复执行。Job controller 管理 Pod/Job 状态，不自动记录训练代码、数据版本、实验和模型产物。

Kubernetes Job 与 Workload/PodGroup 的集成能力会随版本和 feature gate 变化。当前 Job 文档描述 `WorkloadWithJob` 在 v1.36 为 alpha、默认关闭；本章不把它写成任何集群都有的默认 gang 能力。

[Kubeflow Trainer Overview](https://www.kubeflow.org/docs/components/trainer/overview/) 当前介绍 `TrainJob` 和 `Runtime` API，复用 Kubernetes 原生 JobSet/LeaderWorkerSet 等构件并集成资源队列/调度组件。页面要求 Kubeflow Training Operator V1 用户查看迁移资料。它是训练专用 API/Operator 示例，功能与 API 需要按版本检查。

## Launcher、worker 和恢复边界

[PyTorch `torchrun`](https://docs.pytorch.org/docs/stable/elastic/run.html) 文档说明它启动并管理本机 worker group；多节点使用时需各节点一致启动参数。worker failure 可能导致 worker group 重启，agent/node failure 是否重建整个 job 或换节点要由 job/cluster manager 决定。弹性 membership 变化会重建 worker group 和 rank/world size。launcher restart 不是 checkpoint restore；应用仍需读取/保存可恢复训练状态。

## 实验追踪与模型资产

[MLflow Tracking](https://mlflow.org/docs/latest/tracking/) 将 tracking API/UI 用于记录 run、参数、代码版本、指标和输出文件/artifacts。其官方文档还区分 tracking backend metadata 与存储大型 artifact 的 artifact store。MLflow 可作实验追踪实现示例，不能据此断定某个 experiment tracker 同时负责资源队列、训练 worker 生命周期、数据授权和 checkpoint 管理。

## 尚需按部署验证

- TrainingJob 是平台语义层的概念；不同产品可能使用 CRD、API、pipeline 或控制器组合，不存在统一 schema。
- Kubernetes Job 的重试、终止、并行和 Workload/PodGroup 集成随版本变化。
- 各训练 Operator 的 framework/runtime、gang、弹性和分布式存储支持与安装配置有关。
- 镜像/数据版本记录支持追溯，但 bitwise reproducibility 还受硬件、驱动、kernel、随机性和分布式执行影响。
- tracker、model registry、artifact store、feature/eval system 的职责边界依平台组合确定。
