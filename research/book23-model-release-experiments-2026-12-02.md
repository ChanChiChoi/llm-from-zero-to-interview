# 第 23 册第 34 章研究记录：模型发布、灰度与在线实验

研究日期：2026-12-02。本文记录新核验的工程资料和适用边界；不记录章节进度或修改历史。

## 核心发现

1. **滚动更新、灰度和 A/B 实验解决的问题不同。** Kubernetes Deployment 的 RollingUpdate 逐步替换 Pod，revision history 与 rollback 主要针对 Pod template。它不自动回滚外部的模型注册表 alias、prompt、路由或安全策略。[Kubernetes Deployment](https://kubernetes.io/docs/concepts/workloads/controllers/deployment/)
2. **Canary 没有唯一通用的流量阶梯。** Argo Rollouts 将步骤、流量权重、暂停、后台分析和失败后 abort/回退作为可配置发布策略。仅用 Pod 数比例近似流量权重时精度有限；使用流量路由时，稳定副本默认可能保留全量容量，以换取快速回退，但会增加更新期资源消耗。[Argo Rollouts Canary](https://argo-rollouts.readthedocs.io/en/stable/features/canary/)
3. **Canary 指标要能归因到变更。** Google SRE 将 canary 描述为部分且有时限的变更部署及其评估；指标应与服务影响相关，并优先比较同时存在的 control/canary。只用发布前后对比容易把时段、流量或环境差异误判为发布影响。[Google SRE: Canarying Releases](https://sre.google/workbook/canarying-releases/)
4. **模型注册表的版本身份与可变别名要分开。** MLflow Model Registry 记录 model version、lineage、tags 和 aliases；alias 可以重新指向另一个版本，适合部署引用，但它本身不是固定版本身份。审计和复现应另行记录请求实际解析到的 model version 与相关运行配置。[MLflow Model Registry](https://mlflow.org/docs/latest/registry/)
5. **随机化和数据质量是 A/B 结果可信度的前提。** Microsoft Research 的 SRM 论文把样本比例失配作为数据质量异常信号；发现失配时应调查分桶、曝光和日志管道，不能直接解释实验效果。[Diagnosing Sample Ratio Mismatch](https://www.microsoft.com/en-us/research/publication/diagnosing-sample-ratio-mismatch-in-online-controlled-experiments-a-taxonomy-and-rules-of-thumb-for-practitioners/)
6. **实验实现会造成污染或测量偏差。** Microsoft 的实验工程资料指出，共享且会更新的模型组件、缓存或 treatment/control 不对称的日志路径可能污染比较；指标分母与观察单位变化也会让表面变化难以解释。[Pre-experiment patterns](https://www.microsoft.com/en-us/research/articles/patterns-of-trustworthy-experimentation-pre-experiment-stage/), [Post-experiment patterns](https://www.microsoft.com/en-us/research/articles/patterns-of-trustworthy-experimentation-post-experiment-stage/)
7. **连续看数需要与停止规则配套。** Johari 等人的 always-valid inference 工作指出，按固定样本量设计的经典检验在反复查看结果并据此停止时可能失去原有错误率保证。团队应预先指定分析和停止方案；如需任意时点决策，应使用匹配的序贯方法。[Always Valid Inference](https://pubsonline.informs.org/doi/10.1287/opre.2021.2135)

## 适用边界

- Kubernetes、Argo Rollouts、MLflow 的对象和字段属于各自产品；正文只借其解释发布控制面，不推广为所有平台的标准接口。
- 不存在适用于所有模型、流量和风险等级的固定 canary 百分比、等待时长、显著性阈值或 guardrail 阈值。它们需要由流量规模、用户风险、指标噪声、成本和恢复能力确定。
- 版本包应包含权重、tokenizer、prompt、runtime、推理配置、安全策略、路由和评估证据，这是 LLM 推理可复现性要求的工程归纳；注册表文档不强制一套通用 bundle schema。
- Canary 用于受限暴露和回归判断；A/B 用于按预设实验设计比较候选效果。二者可以共用基础设施，但流量权重本身不构成有效的随机实验。
- 离线模型评估、在线业务指标、人工评审和安全评估捕获不同风险，不能用单一显著性检验替代。
