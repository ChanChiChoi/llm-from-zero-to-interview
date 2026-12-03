# 第23册第52章：大模型训练平台系统设计研究记录

日期：2026-12-02

## 范围

核对训练平台面试题涉及的 Kubernetes Job 语义、Kueue 准入/配额、Kubeflow Trainer 当前 API、PyTorch torchrun worker group 行为。已有同日研究文件针对第25章综合设计；本文件专门记录第52章训练平台设计的证据和修订结论。

## 来源与证据

| 来源 | 证据等级 | 可用于正文的事实 | 边界 |
|---|---|---|---|
| [Kubernetes Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/) | 官方产品文档 | Job 是 run-to-completion 控制器，可创建一个或多个 Pod，并在 Pod 失败/删除时创建新 Pod，跟踪成功 completions。 | 它不自动定义训练数据契约、集群队列、gang admission、模型 lineage 或从训练 checkpoint 恢复的语义。 |
| [Kueue Admission](https://kueue.sigs.k8s.io/docs/concepts/admission/)；[Kueue Concepts](https://kueue.sigs.k8s.io/docs/concepts/)；[ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/) | 官方项目文档 | Kueue 将 Workload admission 作为准入阶段，涉及 quota reservation、可选的拓扑物理可行性和 admission checks；cohort 可借用未使用配额，抢占和 fair sharing 受配置策略控制。 | admission 与底层 Pod scheduling 是不同阶段；API、feature gate、策略和能力随版本变化，需核对部署版本。 |
| [Kubeflow Trainer Overview](https://www.kubeflow.org/docs/components/trainer/overview/)；[Migration to Trainer v2](https://trainer.kubeflow.org/en/latest/operator-guides/migration.html) | 官方项目文档 | 当前 Trainer v2 提供 TrainJob、TrainingRuntime 和 ClusterTrainingRuntime 等统一/复用 API；v2 迁移文档说明其替代旧版框架专用 CRD（如 PyTorchJob、MPIJob）的方向。 | Kubeflow Trainer 是一个实现例子，不是所有训练平台必须采用的契约；部署需以目标版本和运行时为准。 |
| [PyTorch torchrun (Elastic Launch), PyTorch 2.14 stable docs](https://docs.pytorch.org/docs/stable/elastic/run.html) | 官方框架文档 | torchrun 定义 RANK、LOCAL_RANK、WORLD_SIZE 和 rendezvous；worker 失败或 membership 变化时可停止并重建 worker group，rank 会变化，弹性 world size 也可变；文档强调按任务容忍的丢失进度保存 checkpoint。 | 具体行为依 PyTorch 版本、launcher 配置、固定/弹性范围和应用恢复逻辑；总进程数不等于数据并行 degree。 |

## 修订结论

- 将 TrainingJob 作为领域契约描述，不要求必须是自定义 CRD；区分声明、逻辑 run 和具体 attempt。
- 明确 Kubernetes Job、队列准入、物理/拓扑资源可行性、Pod placement 和分布式 worker group 的职责边界。
- 采用当前 Kubeflow Trainer v2 作为版本化例子，标记 Training Operator v1 为旧版迁移路径。
- 修正简单有效 batch 公式的适用范围：数据并行 degree 可参与计算，TP/PP/CP 等 rank 不能一律当作 DP worker 数。
- 说明 torchrun worker group 在故障/成员变化时的重启语义，以及 rank/world size 不稳定，平台不能默认恢复了训练状态。
- 不设置统一队列 P95、任务成功率、成本分摊率或综合设计 gate；按任务画像、指标分母和业务目标定义 SLO。
- 删除旧稿 toy gate 的大型 Python demo，使用链路、状态和贯穿案例解释系统设计。

## 未验证边界

- 未在仓库集群运行 Kubernetes、Kueue、Kubeflow Trainer 或 torchrun；文档核验不等同生产验证。
- Kueue、Trainer 和 PyTorch 版本会演进；实施时需确认 CRD、feature gate、launcher 与现有集群配置。
- 等待目标、吞吐、checkpoint 频率、成本模型和恢复目标必须由用户工作负载与实测确定。
