# 第34章项目交付与证据边界：研究记录（2026-12-11）

## 研究问题与范围

第25册以多轮客服流程建议助手为锚点，逐步尝试多种后训练、对齐、安全和相邻控制方法。需要设计一个实操收口：使下一位维护者能够看清每个候选模型由哪些数据、合同、代码、依赖和运行产生；区分静态准备、真实运行、人工复核与生产证据；并能复现被选中的候选、保留失败分支、判断它是否适合迁移到企业环境。

本轮查阅日期为 2026-12-11。检索平台为公开网页搜索与官方文档站点；检索词包括 `MLOps metadata lineage model validation rollback`、`MLflow tracking run artifacts model registry lineage`、`Hugging Face model card intended use limitations base model adapter`、`NIST Generative AI Profile data provenance test evaluation monitoring`。结构参考偏向工程生命周期文档与风险管理指南，不声称这些材料证明了某种章节编排能普遍提升学习效果。

## 来源与支持范围

1. Google Cloud, [MLOps: Continuous delivery and automation pipelines in machine learning](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning?hl=en), 官方架构文档，页面标注 2026-12-09 reviewed。文档把项目过程组织为定义用例、数据准备、训练、评估、模型验证、服务和监控，并建议运行记录保存组件版本、时间、参数、产物指针、旧模型指针及训练/测试指标。它支持把实验追踪、回滚和运行维护纳入交付；主要面向预测式 ML 与 Google Cloud 实践，不能直接当作本项目 LLM 的平台要求或实测结论。
2. MLflow, [Tracking](https://mlflow.org/docs/latest/tracking/) 与 [Model Registry](https://mlflow.org/docs/latest/model-registry/)，官方产品文档。Tracking 的 run 可记录参数、代码版本、指标和输出文件；Registry 提供版本、run lineage、标注与候选管理。它们是可选工具实现，不代表本仓库已经部署 MLflow，也不要求个人项目引入服务端。
3. Hugging Face, [Model Cards](https://huggingface.co/docs/hub/main/model-cards)，官方 Hub 文档。模型卡建议记录用途与限制、训练参数/实验、训练数据和评估结果；对微调模型、adapter、量化模型可注明基座关系。它支持为候选模型准备可读交接说明；写有模型卡不证明其中结论正确，Hub 元数据也不是授权或安全审核。
4. NIST, [Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile, NIST AI 600-1](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf)，2024。文档建议按组织情境记录生成式 AI 系统的来源/版本、已知问题、底层模型、监督职责，并保留测试、评估、验证与确认记录，持续安排风险审查。该 Profile 是风险管理参考，不是自动满足法律义务的证明；其中建议须由具体组织判断适用性。

## 组织判断与本项目落点

- 用“输入与父版本 → 方法运行 → 工件 → 可比评估 → 选择/淘汰 → 服务包 → 运行维护”作为交付主线。该顺序与 MLOps 官方工程资料的生命周期相容，也能将训练实验和发布维护连接起来。
- 将状态拆成证据类型，而不是一个容易误读的百分比：来源材料、静态检查、项目本机运行、用户目标容器运行、人工/领域审核、生产观察分别记录；任何一类都不能代替其他类。
- 沿用仓库已有 hash-bound 数据 manifest、候选选择记录和 checkpoint artifact manifest，不为本章增加新的追踪平台。MLflow 可作为多成员、多轮实验时的可选实现，但不在当前项目已部署能力中。
- 企业迁移单列为重新核验清单。ABCD 的本地结果、人工构造的挑战集、容器中的短跑和个人人工审核，都不能推出企业生产指标或合规结论。

## 未解决边界

本轮没有项目模型卡、训练运行、部署演练或企业数据授权证据；没有审查用户实际目标环境的完整软件与硬件栈。第34章按现有仓库接口写成可执行的交付流程，具体模型版本、资源要求、迁移条件和章节边界仍须等真实运行报告、审核反馈与故障记录回来后修订。
