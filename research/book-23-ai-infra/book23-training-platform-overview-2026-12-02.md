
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

## 2026-12-08 补充核验：训练平台生命周期与组件边界

- 检索日期：2026-12-08。
- 范围：复核一次性 batch Job 的重试/重复执行行为、Kubeflow Trainer 当前 TrainJob/Runtime 边界、torchrun worker-group 重启语义、实验 tracking 与产物存储分工。检索主题包括 Kubernetes Job retry semantics、Kubeflow Trainer v2 migration、PyTorch torchrun worker restart/checkpoint、MLflow Tracking backend/artifact store。
- 证据口径：Kubernetes、Kubeflow、PyTorch 与 MLflow 官方文档支持各自产品的当前公开语义；不能把任一产品的对象名和实现细节写成训练平台的统一标准。

### 作业控制和训练运行时

- Kubernetes, [Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/)，官方文档页面检索日期 2026-12-08。文档说明容器可按 restartPolicy 在 Pod 内重启，失败 Pod 可由 Job controller 替换；即使 parallelism 与 completions 都为 1、restartPolicy 为 Never，程序也可能启动两次。支持说明批处理重试、重复执行与输出幂等设计的必要性，不支持将 Job controller 描述为自动恢复模型/优化器状态的训练系统。
- Kubeflow, [Trainer Overview](https://www.kubeflow.org/docs/components/trainer/overview/) 与 [Migrating to Kubeflow Trainer v2](https://trainer.kubeflow.org/en/latest/operator-guides/migration.html)，页面检索日期 2026-12-08。当前文档使用 TrainJob 与 TrainingRuntime/ClusterTrainingRuntime 等 API，并给出从 V1 framework-specific CRD 迁移到 Trainer v2 的说明。支持将其作为训练领域 Operator/API 示例；API 与能力是产品版本相关，不能构成跨平台的标准 TrainingJob schema。
- PyTorch, [torchrun 2.14](https://docs.pytorch.org/docs/2.14/elastic/run.html)，文档检索日期 2026-12-08。worker failure 可导致整个 worker group 停止并按配置重启；agent/node failure 后是否终止整个 Job 或替换节点由作业/集群管理层决定；membership 变化会重新建立 worker group，RANK/WORLD_SIZE 不应假定保持不变。支持区分进程组重启和平台级作业决策，不支持声称 torchrun 自动从应用 checkpoint 恢复训练状态。恢复需要训练程序和 checkpoint 流程参与。

### 实验、运行状态和产物

- MLflow, [Tracking](https://mlflow.org/docs/latest/tracking/) 与 [Backend Stores](https://mlflow.org/docs/latest/tracking/backend-stores/)，latest 文档检索日期 2026-12-08。Tracking API/UI 记录 run、参数、指标、代码版本和 artifacts；backend store 保存 run/experiment 等元数据，大型文件由 artifact store 保存。页面内容随 latest 版本变化，MLflow 3 引入独立 Logged Model 等对象。支持区分运行事件/指标、实验元数据和大型产物存储；不支持推断 Tracking Server 管理 Kubernetes 调度、worker、数据授权或应用 checkpoint。章节只讲这一类职责分工，具体 API 以部署版本为准。

### 对读者可复用的工程判断

- “用户看到任务失败后再次启动”至少可能发生在容器、Pod、worker group 或完整训练 Job 层；每一层重启的对象不同，也不自动意味着训练参数与优化器状态已恢复。排障和费用归因需要稳定 Job ID、attempt/run 关联及带阶段与原因的事件。
- Kubernetes 对重复执行的明确说明为输出写入设计提供了依据：外部副作用要有稳定幂等键或独立 attempt 目录，并由成功/提交步骤选择最终结果。该做法是根据重复启动语义形成的工程设计建议，不是控制器提供的自动 exactly-once 保证。
- 上述关系属于跨组件生命周期设计；不同训练平台可使用 CRD、API、workflow、控制器或托管服务组合，状态集合和字段需由实际系统定义。

### 尚待部署验证

- Kubernetes retry 行为仍取决于 Job spec、Pod restartPolicy、failure policy 和集群版本。
- Kubeflow TrainJob/Runtime 字段、worker 拓扑及调度集成须按安装版本核验。
- torchrun 的 max_restarts、弹性范围、launcher 配置与应用 checkpoint 行为需要联合检查。
- MLflow Tracking、Logged Models、Model Registry、metadata backend 与 artifact store 的具体关系受部署版本及配置影响。
- 代码、数据、镜像与配置版本被记录不等于位级确定性或完整复现已得到保证。
