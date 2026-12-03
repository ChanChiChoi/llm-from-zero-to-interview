# 第十一册第三章训练平台：结构审视证据

审阅日期：2026-12-01

## 研究问题与检索范围

研究问题：训练平台系统设计需要哪些相互关联的知识对象和决策；训练任务生命周期、GPU 资源编排、分布式执行与恢复、实验追踪、评估及模型交接之间的边界在哪里；如何避免把单一厂商实现误作通用平台契约。

本轮网页搜索词为：`Meta engineering distributed training infrastructure AI training platform checkpointing job scheduling system architecture`、`Netflix Metaflow training platform reproducible experiments lineage article training platform`、`MLSysBook machine learning systems training platform checkpointing workload scheduling chapter`。随后直接打开了 PyTorch DCP/torchrun、DeepSpeed checkpointing、Kubeflow Trainer、MLflow Tracking、Google Cloud training pipeline 等官方页面。范围覆盖系统设计题组织样例、课程/教材结构、同行公开工程案例、论文及当前官方产品/框架文档。只将能直接复核的内容作为证据；搜索摘要仅作发现入口。

## 外部知识与组织发现

- 训练平台各层不是一条由单一状态枚举代表的流水线。外部资料分别抽象训练 job/run、运行时模板、模型 artifact、实验元数据和模型 registry；这些对象服务于不同生命周期。MLflow 将 run、experiment 与 model 分开组织；Kubeflow Trainer v2 使用 TrainJob、TrainingRuntime 与 ClusterTrainingRuntime；Google Cloud 的训练 pipeline 可在 job 结束后从产物创建模型资源。**综合推断：**这些差异说明对象/状态需要在系统设计中明确定义，不能把某个产品的 schema 当作跨平台标准。
- 资源决策会与输入数据位置、worker 组成、网络拓扑和通信方式相互作用。Meta 的公开系统资料描述了数据/检查点前端网络与训练后端网络的职责分离，以及在其集群中使用 topology-aware job scheduling 的做法；OSDI 2024 的 MAST 论文把数据与 GPU 的跨区域放置纳入全局调度问题。这些资料展示特定系统中的耦合关系，不证明特定拓扑或调度算法普遍最优。
- 训练进程恢复和训练状态恢复是两个层次。PyTorch 2.15 torchrun 文档说明 worker 故障或成员变更会重启 worker group，成员变化可能得到新的 `RANK`/`WORLD_SIZE`，并明确要求应用保存 checkpoint。PyTorch 2.15 DCP 文档说明可从一种 cluster topology 保存并在另一种 topology 加载时 reshard。DeepSpeed 0.20.3 当前文档仍将 Universal Checkpoint 标为 under development。它们分别支持具体框架能力与限制，不能推出 checkpoint 能跨任意框架、版本和训练配置恢复等价轨迹。
- 评估门禁、注册模型与部署 serving 可以属于同一自动化链，也可以由不同团队负责。Google 的 2021 MLOps 指南明确给出训练 pipeline 止于已验证模型注册的组织情形；Google Cloud 当前文档也区分只运行训练并上传模型的训练 pipeline 与串联数据处理、训练、评估、部署、监控的工作流编排。前者是厂商指南的组织建议，后者是产品功能边界；都不能泛化成所有团队必须采用的分工。
- **结构启发（综合推断）：**读者任务与知识深度会影响合适的结构。SysDesignPrep 的训练平台面试题将共享 GPU 集群上的 gang scheduling、fair-share、preemption 与 checkpoint/restart 放进同一系统问题；MLSysBook 的训练章先围绕单机训练时间、显存、瓶颈和多卡扩展组织，再把多机通信网络与故障容错标为超出本章范围。前者是一个面试练习样例，后者是一本教材的边界设计；均不能单独证明普遍学习效果或唯一正确章法。

## 来源与支持边界

1. [Design an ML Training Platform](https://sysdesignprep.com/q/ml-training-platform)，SysDesignPrep，系统设计面试题页面，标注更新于 2026-11-14。阅读页面范围：题目范围/约束及组织结构（约第 14–60 行），tracking/lineage/registry 相关段落（约第 239–263 行）。支持将共享 GPU 资源、整作业启动、调度公平性、抢占、检查点与 lineage 作为一道训练平台设计题的组织样例；页面中的 GPU 规模、性能数字和公司面试出现情况均非独立验证事实，不据此作通用主张。
2. [Introduction to Machine Learning Systems, Chapter 8: Training](https://mlsysbook.ai/vol1/08_training/08_training.html)，MLSysBook 在线教材，阅读当前页面第 235–256、268–275、1463、1523–1525 行；页面未在所读位置标明固定版本。支持该教材对单机/单节点训练内容、训练成本与瓶颈组织方式及多机内容边界的陈述；不证明该结构对所有读者最有效，也不支持其中假设参数外推到其他硬件。
3. [Building Meta’s GenAI Infrastructure](https://engineering.fb.com/2024/03/12/data-center-engineering/building-metas-genai-infrastructure/)，Meta Engineering，2024-03-12，阅读 Storage、Performance 及网络/作业调度段落（约第 29–49 行）。支持 Meta 自述的存储、checkpoint、拓扑感知调度与大规模调试实践；厂商自述只代表公开披露的 Meta 系统和当时环境。
4. [RoCE networks for distributed AI training at scale](https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/)，Meta Engineering，2024-08-05，阅读第 10–29 行。支持 Meta 当时公开描述的 FE/BE 网络分工、AI Zone 拓扑和按网络位置建议 rank assignment；不支持跨组织的性能外推。
5. [MAST: Global Scheduling of ML Training across Geo-Distributed Datacenters at Hyperscale](https://www.usenix.org/system/files/osdi24-choudhury.pdf)，Choudhury 等，USENIX OSDI 2024，阅读摘要及引言第 25–43 行。支持作者对 Meta 私有云全局训练调度问题、数据/GPU 共置及其提出的设计原则和报告结果；结果依赖其内部规模、负载与实现，不能当作通用容量或收益数字。
6. [Migrating to Kubeflow Trainer v2](https://trainer.kubeflow.org/en/latest/operator-guides/migration.html)，Kubeflow 官方文档，当前 `latest` 页面（访问日期 2026-12-01），阅读第 82–99 行及 migration 示例。支持当前文档中 TrainJob/TrainingRuntime/ClusterTrainingRuntime 对旧 framework-specific CRD 的替代与统一 job 定义；`latest` 页面会变化，结论仅适用于检索时版本。
7. [Distributed Checkpoint — PyTorch 2.15](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html)，PyTorch 官方文档，页面标注最后更新 2026-07-08；阅读 DCP 概览（第 3794–3802 行）及 state_dict API 相关说明。支持多 rank 并行保存/加载、load-time reshard 和指定版本所述接口；不单独证明任意版本兼容、完整作业状态捕获或训练轨迹可复现。
8. [torchrun (Elastic Launch) — PyTorch 2.15](https://docs.pytorch.org/docs/2.15/elastic/run.html)，PyTorch 官方文档，阅读 Failure Modes、Membership Changes 和 Important Notices（第 3957–3996 行）。支持该版本对 worker-group 重启、成员变化、rank/world-size 不稳定及 checkpoint 责任的说明；这是 launcher 行为边界，不代表它会自动恢复应用数据游标、训练器自定义状态或生产任务的所有故障。
9. [Model Checkpointing — DeepSpeed 0.20.3](https://deepspeed.readthedocs.io/en/latest/model-checkpointing.html)，DeepSpeed 官方文档，页面标注 0.20.3；阅读 Universal Checkpoints（第 136–138 行）。支持在检索时该功能仍标记为 under development，以及它针对并行度变化的目标；不意味着任何具体配置都已支持或生产稳定。
10. [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/)，MLflow 官方文档，当前 `latest` 页面（访问日期 2026-12-01），阅读第 37–63、95–100 行。支持其公开的 run/experiment/model 追踪对象、参数/版本/指标/artifact 记录能力；不能把 tracking 功能等同于资源调度、训练容错或整套多租户平台。
11. [Create training pipelines](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/training/create-training-pipeline)，Google Cloud 官方文档，当前页面（访问日期 2026-12-01），阅读第 551–600、586–609 行。支持该产品把训练 job 与模型上传连接起来，以及可配置一个或多个 worker pool；文档建议多步骤端到端编排使用其 workflow pipelines。产品语义和建议均限于该服务。
12. [Practitioners guide to MLOps](https://services.google.com/fh/files/misc/practitioners_guide_to_mlops_whitepaper.pdf#page=22)，Khalid Salama、Jarek Kazmierczak、Donna Schut，Google Cloud 白皮书，2021-05，阅读第 20–22 页（PDF 第 19–23 页附近）中 continuous training、lineage、model registry 和 team-boundary 段落。支持指南呈现的训练/验证/注册与部署分界示例；资料年代较早且来自厂商，不能证明这是当下普遍组织形态或效果。

## 待核边界

- 系统设计题页面没有可复核的面试题来源证据；“被哪些公司采用”不作为事实。
- 各产品的 job、run、checkpoint、model 与 registry 定义不统一；比较正文中的产品行为时须保留版本和服务边界。
- 本记录没有做本地框架实验、性能测量或生产环境复现；所有厂商数值与产品功能均按其公开材料限定。

## 本轮正文重写事实核对（2026-12-01）

- PyTorch 2.15 Distributed Checkpoint 文档明确描述多 rank 并行保存和加载，并支持加载时 reshard，以便从一种集群拓扑保存、在另一种拓扑加载。它不保证任意版本、框架或训练程序状态都可互换恢复；正文把平台侧的状态完整性契约与 API 能力分开说明。
- PyTorch 2.15 torchrun 文档说明：worker 故障时，worker group 会按重启策略停止并重启；弹性成员变化会重建 worker group，rank 和 WORLD_SIZE 可变，程序不能依赖 rank 稳定。它说明启动器边界，不负责替应用恢复数据游标或自定义训练状态。
- Meta Engineering 2026-10-19 的 Prometheus 文章公开描述其按故障范围选择恢复：可隔离的数据并行副本故障可以局部处理，影响范围更大的故障则从检查点重启；还描述其特定系统的分布式检查点设计。正文只将其作为 Meta 个案，不外推成通用框架能力。
- MLSysBook 当前训练章节区分跨训练步保存运行状态的训练检查点与在单个训练步骤中丢弃并重算中间激活的 activation checkpointing。正文只取概念区别，不借用其模型规模或计算数字。
- SysDesignPrep 的训练平台面试题页面（标注 2026-11-14 更新）把 gang scheduling、fair-share、preemption、checkpoint/restart、lineage 等放在一道公开面试练习中。该页面的组织形式可用于观察讨论范围；其集群规模、数值和公司面试归属不作为通用事实。

核对链接：

1. [PyTorch Distributed Checkpoint 2.15](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html)，页面注明 2026-07-08 更新，概览部分。
2. [torchrun 2.15](https://docs.pytorch.org/docs/2.15/elastic/run.html)，Failure Modes、Membership Changes、Important Notices 部分。
3. [Inside Prometheus: Meta’s Journey to a Gigawatt-Scale Supercluster](https://engineering.fb.com/2026/10/19/data-center-engineering/inside-prometheus-meta-gigawatt-scale-supercluster/)，Meta Engineering，2026-10-19。
4. [Introduction to Machine Learning Systems: Training](https://mlsysbook.ai/vol1/08_training/08_training.html)，访问日期 2026-12-01。
5. [Design an ML Training Platform](https://sysdesignprep.com/q/ml-training-platform)，页面标注 2026-11-14 更新，访问日期 2026-12-01。

本轮没有在本地运行 PyTorch 训练、测量检查点耗时或复现集群故障。本章的白鹭任务和资源数字均标记为教学假设；其余平台状态、账本和恢复契约属于系统设计建议，需在选定框架和目标集群中验证。
