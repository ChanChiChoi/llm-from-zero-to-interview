# 第十九册第十五章：技术沟通与工程决策证据

研究日期：2026-12-07

## 受众与技术写作

- Google Technical Writing One 的 Audience 单元建议按读者角色、对主题的熟悉程度和相关知识距离判断读者已有基础；写作应补足读者完成任务所需而尚未掌握的内容，谨慎使用读者可能不熟悉的缩写和实现细节，避免“知识诅咒”。该课程是技术文档教学资源，不为大模型系统规定上线门槛或权限策略。
- 来源：[Google Technical Writing One: Audience](https://developers.google.com/tech-writing/one/audience)。

## 事故管理

- Google SRE Incident Management Guide 把事故响应概括为协调、沟通和控制，并说明 IC 负责协调，CL 面向利益相关者更新信息，OL 组织工程止损和恢复；具体团队可以按上下文委派角色。该指南强调用户影响与持续更新，也把复盘和后续行动项纳入恢复工作。
- 来源：[Google SRE Incident Management Guide](https://sre.google/resources/practices-and-processes/incident-management-guide/)。此实践框架不能单独证明大模型系统的评估或安全策略有效；RAG 权限、模型版本、工具副作用等需要按本系统的证据链补充。

## 软件交付指标

- DORA 当前指南列出五项软件交付绩效指标：变更前置时间、部署频率、失败部署恢复时间、变更失败率和部署返工率。指南建议在单个应用或服务的上下文中使用，警示不要把指标直接设成统一目标或机械比较差异很大的服务。
- 来源：[DORA software delivery performance metrics](https://dora.dev/guides/dora-metrics/)，页面核对日期：2026-12-07。它衡量软件交付过程，不能替代大模型回答质量、任务成功、隐私安全或业务价值评估。

## AI 风险管理

- NIST 官方 AI RMF 页面说明 AI RMF 1.0 面向自愿使用，并注明正在修订；NIST AI 600-1 Generative AI Profile 于 2024-07-26 发布。
- 来源：[NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)（页面核对日期：2026-12-07）；[NIST AI 600-1: Generative AI Profile](https://doi.org/10.6028/NIST.AI.600-1)。这些材料支持风险识别和管理工作，不构成法律意见或自动合规证明。

## 本章自定义教学口径

- “一次可采用率”、引用支持率、权限文档进入上下文比例、单成功任务成本以及 Q_claim、Q_tradeoff、Q_decision 均按本章合成任务定义，用于说明工程沟通中要交代的分子、分母、字段和边界。它们不是上述来源发布的行业标准或通用发布门槛。
- 所有版本、阈值、事故时间、评测数值和企业制度均为合成教学值；不得外推为真实企业政策或实测工程收益。
