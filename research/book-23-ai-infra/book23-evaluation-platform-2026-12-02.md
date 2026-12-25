# 第 23 册第 41 章研究记录：大模型评估平台

研究日期：2026-12-02。本文记录评估任务、judges、在线实验及平台资料的核验结果和适用边界；不记录章节进度或编辑过程。

## 核心发现

1. **评估应从目标、数据、指标、比较和持续更新形成闭环。** OpenAI 当前评估设计指南建议先定义评估目标，再收集数据、定义指标、运行并比较评估，并持续增加新案例；指南还指出应用架构中的不同不确定性来源需要对应不同评估点。正文抽取这些通用过程，不要求必须使用其产品。[OpenAI Evaluation Best Practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)
2. **评估需要多场景和多指标，且公开基准存在覆盖边界。** HELM 的研究将应用场景和评价维度系统化，使用多种指标以呈现 trade-off，并公开原始提示/输出支持分析；这支持正文要求说明评估覆盖和遗漏，不能让一个 benchmark score 代表整体能力。[HELM paper](https://arxiv.org/abs/2211.09110)
3. **固定任务配置和代码版本能减少评估歧义。** lm-evaluation-harness 将评估任务以 YAML 配置定义，并建议共享该配置和代码 commit，以复核 prompt/task setup；这是一种开源执行框架的做法，字段和实现细节不应推广成唯一平台 schema。[lm-evaluation-harness Task Configuration](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md)
4. **LLM judge 的一致性和有效性需分别校验。** MT-Bench/Chatbot Arena 论文讨论 pairwise、single-answer 和 reference-guided judge，并记录特定模型/任务中的位置偏差、长度偏差和自偏好；其交换答案顺序方法能帮助诊断位置效应，但论文结果不表示任意 judge 可与人类等价。[Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685)
5. **近期大规模预印本进一步区分 test-retest consistency、human agreement 和 bias。** 2026 年研究在多个 judge 与 benchmark 上报告 judge 排名跨 benchmark 变化，且稳定复现的判断可同时带明显位置偏差。该结果基于论文选定的 judge 集、rubric 和 benchmark，当前作为预印本，不应据此推导所有部署 judge 的普遍数值门槛。[Reliability without Validity preprint](https://arxiv.org/abs/2606.19544)
6. **线上 A/B 结果在解释处理效应前应检查流量分配/数据质量。** Microsoft ExP 的 SRM 实践说明，实际样本比例与设计比例不符时，实验分析可能失真，应先调查 assignment、曝光或日志数据质量，再讨论 treatment effect。文中平台政策和检验阈值属于 Microsoft 实例，不直接移植成所有场景规则。[Diagnosing Sample Ratio Mismatch in A/B Testing](https://www.microsoft.com/en-us/research/articles/diagnosing-sample-ratio-mismatch-in-a-b-testing/)
7. **产品能力和 API 生命周期需按当前日期核实。** 截至 2026-12-02，OpenAI 官方 deprecations 文档显示 Evals API/dashboard、Datasets、prompt optimizer 和相关 graders 已于 2026-11-30 停止；OpenAI 官方迁移页指向 Promptfoo。本章只引用仍可访问的评估设计建议，不把已停止的 hosted Evals 当成可用平台依赖。[OpenAI Deprecations](https://developers.openai.com/api/docs/deprecations)、[Migrate from OpenAI Evals](https://developers.openai.com/api/docs/guides/evals)

## 适用边界

- HELM、lm-evaluation-harness、OpenAI 指南、MT-Bench 论文和 Microsoft ExP 是研究或实现实例，不能覆盖所有语言、任务、业务风险和用户群体。
- judge-human agreement、重测一致、blind pairwise 和基准表现衡量不同性质；一个指标不能替代对 rubric、构念效度、偏差和任务代表性的检查。
- 指标不确定性、在线实验分析和样本量要求依实验单位、抽样、方差、重复观测、分桶与多重比较而变；正文避免给出通用固定样本数、显著性线或阈值。
- 在线评估要尊重数据使用权限和真实用户风险；随机流量实验不是所有功能都适合的起点，发布/回滚策略归第34章。
- 切片有助于发现退化，但切片越多，统计波动与多重比较风险越大；结论要结合样本量、不确定性和业务代价。
- Eval report 与 prediction/sample 数据通常较大或敏感，应按第39章 artifact 规则登记和授权；实验 Run 与执行参数关联见第40章。
