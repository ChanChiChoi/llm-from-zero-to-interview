# 第十一册第十一章：数据标注平台正文研究证据

核验日期：2026-12-01。研究范围是如何把客服事件变成用途明确、经过质量检查、带版本与来源、可安全回流或删除的数据资产。资料用于正文事实核验和工程讲解，不证明任何工具或流程适用于所有项目。

## 任务分配与模型辅助的工程例子

### Label Studio 文档

- 来源：[Label and annotate data](https://labelstud.io/guide/labeling/)、[Project settings](https://labelstud.io/guide/project_settings)及[Enterprise features](https://labelstud.io/guide/enterprise_features)，官方滚动文档，2026-12-01 访问。
- 阅读范围：多人标注任务的锁定、每任务所需标注数量、手工分配、模型预标注、采样设置、审核和质量选项。
- 来源支持：当前 labeling 文档说明，自动分配时任务在某位标注员处理期间会被锁定；提交或锁到期后，若未达到最小标注数，任务可重新出现在其他标注员队列。项目可以设置每条任务所需标注数。页面也展示模型预标注的启用、接受或人工确认方式。Enterprise 文档列出任务保留/锁超时、重叠标注、Reviewer 流和低一致度样本的重分配等产品功能。
- 证据等级：source-backed（所述 Label Studio 文档公开的产品行为）。
- 边界：页面随版本和产品版本变化；Enterprise 与开源版本的能力有区别。它说明一种具体实现，不证明任务锁、自动重分配或模型预标注必然提高质量；正文只借鉴任务领取、锁过期、重复判断和人工确认等工程问题。

## 数据集文档与来源追踪

### Datasheets for Datasets

- 来源：[Datasheets for Datasets](https://arxiv.org/abs/1803.09010)，Gebru et al.，原始论文（后发表于 Communications of the ACM，2021）。
- 阅读范围：摘要与论文提出的 dataset motivation、composition、collection process、recommended uses 等文档目的。
- 来源支持：作者提出给数据集附上说明，记录动机、组成、收集过程和建议用途，帮助生产者与使用者沟通。
- 证据等级：source-backed（原始论文中的设计建议）。
- 边界：这是提案和实践框架，不是强制标准；填完字段不自动保证数据无偏、获准或可泛化。

### Data Statements for NLP

- 来源：[Data Statements for Natural Language Processing](https://aclanthology.org/Q18-1041/)，Bender 与 Friedman，TACL 2018。
- 阅读范围：论文摘要、字段方案、关于说话者/标注员信息和隐私披露边界的章节。
- 来源支持：Data Statements 用于描述语料筛选、语言变体、说话者/标注者背景、交流情境、文本特征和来源，帮助读者判断结果如何泛化以及可能出现哪些偏差；作者指出披露粒度需考虑隐私和安全。
- 证据等级：source-backed（同行评审论文提出的描述方案）。
- 边界：不是要求机械收集或公开人口属性，也不证明填表能消除偏差；正文只纳入与数据用途和迁移判断相关的最小描述。

### W3C PROV 与 Croissant 1.1

- 来源：[W3C PROV-DM](https://www.w3.org/TR/prov-dm/)及 [Croissant Format Specification 1.1](https://docs.mlcommons.org/croissant/docs/croissant-spec-1.1.html)，Croissant 1.1 发布日期 2026-01-29。
- 阅读范围：PROV 中 entity、activity、agent、derivation；Croissant 中格式版本声明及 dataset、recordset、field 级 provenance。
- 来源支持：PROV 用实体、活动和承担责任的执行者表达数据来源与生成过程；Croissant 1.1 允许 provenance 附着在数据集资源以及记录集、字段等粒度，字段级信息可说明标注字段由何种活动或软件产生。
- 证据等级：source-backed（W3C 数据模型与 MLCommons 版本化规范）。
- 边界：元数据字段可以表达声明，不能验证标签是否正确或许可是否真实，也不会自动实施访问控制和删除。Croissant 1.1 是互操作描述格式，不替代平台内部事件、权限与清理流程。

## 分歧、数据问题累积与样本选择

### Diverging Preferences

- 来源：[Diverging Preferences: When do Annotators Disagree and do Models Know?](https://proceedings.mlr.press/v267/zhang25bx.html)，Zhang et al.，ICML 2025，PMLR 267。
- 阅读范围：PMLR 正式论文页摘要和书目信息；本轮未据摘要复述具体实验效应量。
- 来源支持：作者提出覆盖十类因素、四个上位类别的偏好分歧分类；摘要报告其研究中的许多分歧与任务定义不足或回答风格等因素有关，并讨论标准 reward model/LLM judge 未充分表达分歧的问题。
- 证据等级：source-backed（同行评审论文的摘要和研究主张）。
- 边界：此结论限于论文研究的数据和设置，不是其他标注项目的分歧比例。正文将分歧保留为待诊断信号，不预设它只是噪声或标注员错误。

### Data Cascades in High-Stakes AI

- 来源：[“Everyone wants to do the model work, not the data work”: Data Cascades in High-Stakes AI](https://research.google/pubs/everyone-wants-to-do-the-model-work-not-the-data-work-data-cascades-in-high-stakes-ai/)，Sambasivan et al.，ACM CHI 2021。
- 阅读范围：Google Research 论文页的研究问题、访谈范围和作者摘要。
- 来源支持：论文报告对印度、东非、西非和美国 53 名 AI 从业者的访谈，并提出 data cascades 概念，描述数据问题导致并逐步累积下游负面影响的现象。
- 证据等级：source-backed（同行评审研究的摘要和研究设计）。
- 边界：访谈研究不是所有行业的事故率或因果效应估计；正文用它提示检查数据问题的下游路径，不把文中比例当作衡川的先验。

### Active Learning Literature Survey

- 来源：[Active Learning Literature Survey](https://burrsettles.com/pub/settles.activelearning.pdf)，Burr Settles，University of Wisconsin–Madison Computer Sciences Technical Report 1648，2009（页面标注更新至 2010-01-26）。
- 阅读范围：摘要和 query strategies 总览。
- 来源支持：主动学习让学习算法从未标注样本中挑选需要人工提供标签的实例，适用于标签昂贵或耗时的场景；调查梳理不同 query strategy。
- 证据等级：source-backed（技术报告的概念说明和综述范围）。
- 边界：报告较早且作者说明它并非穷尽；不能由此推出不确定性采样一定优于随机抽样，或能保证减少某个具体项目的标注量。正文把不确定性、风险、新颖性和随机样本组合为候选排序思路，并明确需监控样本分布变化。

## 隐私框架版本状态

### NIST Privacy Framework

- 来源：[NIST Privacy Framework 页面](https://www.nist.gov/privacy-framework)、[Privacy Framework 1.1 更新页](https://www.nist.gov/privacy-framework/new-projects/privacy-framework-version-11)和[2026 Data Privacy Week 更新](https://www.nist.gov/blogs/cybersecurity-insights/celebrating-data-privacy-week-nists-privacy-engineering-program)，2026-12-01 访问。
- 阅读范围：NIST 页面当前版本入口、1.1 文档状态和框架性质。
- 来源支持：NIST 当前页面称 Privacy Framework 是自愿的隐私风险管理工具；1.1 更新页仍将 Initial Public Draft 与最终版本 Coming soon 分开；2026 年更新文章称最终版计划在 2026 年发布，未在本轮访问时显示正式定稿页面。
- 证据等级：source-backed（NIST 当前公开页面）。
- 边界：网页状态会变化；“计划 2026 发布”不代表已发布。正文按核验日期描述版本，框架不替项目确定法律义务、授权、保留期限或脱敏方式。

## 本章使用方式与限制

正文用一个“未经核验的退款承诺”样本走过采样、脱敏、任务契约、独立标注、分歧仲裁、数据集发布、训练/评估消费和删除验证。Label Studio 的官方文档用作带版本边界的实际产品例子；W3C PROV 与 Croissant 说明血缘信息如何表示；论文用于数据描述、偏好分歧、数据问题累积和主动学习概念。数值、任务、标签、队列容量和成本均为教学假设，没有生产标注员或真实客服数据参与。

所有产品行为必须按部署版本复核。合成 sample ID、trace、manifest、标签和统计不能当作组织真实流程、真实标注质量或法律合规结论。
