# 数据决策的小规模实验与多目标价值证据（2026-11-27）

## 研究问题与范围

- 问题：怎样把大模型数据归因/估值转成可执行的数据选型决策，尤其是怎样判断小规模试验能支持到哪一步，以及为什么要把目标收益与毒性/风险并列。
- 检索日期：2026-11-27。检索 PMLR、arXiv、ACL Anthology、Microsoft Research、Snowflake 工程博客、NVIDIA 技术博客、ACM/ASE 论文和学习型工程课程材料；关键词包括 `small-scale experiments predict pretraining data decision accuracy`, `data valuation objective toxicity tradeoff LLM data filtering`, `LLM data selection fixed budget ablation practice`, `Snowflake Arctic data mixture ablation fixed web tokens`, `LLM practitioner data quality assessment survey`。
- 证据结论不支持跨模型、训练阶段、数据池或产品任务的通用排序保证。

## DataDecide

- **来源与版本：** Ian Magnusson 等，《DataDecide: How to Predict Best Pretraining Data with Small Experiments》，ICML 2025 / PMLR 267，页 42487–42502；arXiv v2，2025-07-13。[PMLR 正式页面](https://proceedings.mlr.press/v267/magnusson25a.html)、[arXiv v2 HTML](https://arxiv.org/html/2504.11393)。
- **实际阅读范围：** PMLR 摘要；arXiv v2 的摘要、§§1–3.4、§5 Limitations、实验配置附录中的模型/数据/代理指标表。
- **来源支持：** 论文把“预测每种数据配方最终表现”转成可评估的成对决策：在小规模结果里选择 A 或 B，再与目标规模下的赢家比较。DataDecide 覆盖 25 个预训练数据配方、14 个模型规模（约 4M–1B 参数）、最高 100B token、3 个随机种子和 10 项下游任务。作者报告，在其 1B 参数目标与 25 个配方中，单一小规模（如约 150M 参数）模型排序约正确判断 80% 的配方两两胜负；对于一部分基准，连续答案 likelihood 可作为小规模 proxy，在目标 compute 的 0.01% 时达到超过 80% 的决策准确度。
- **适用观察：** 决策可预测性因评估任务不同而差异显著；有些任务较早进入可预测区间，HellaSwag、SocialIQA 等需更多 compute；作者也发现个别数学基准即使切换 likelihood proxy 仍难以在该小规模设置里稳定预测。小试验能帮助缩小候选，但不能对所有目标做同等保证。
- **边界：** 论文将 token/参数比固定为 100，目标模型到 1B，候选为公开的 25 个 recipe，任务以特定 cloze/multiple-choice 形式为主；结果不自动外推到 SFT、偏好训练、不同规模、数据配方或真实产品指标。论文全部预训练实验累计约 820K H100 GPU-hours，开放套件是用昂贵的研究资源构建后供后续评估复用；小试验并非无成本。source-backed，不代表本地复现。

## A Pretrainer’s Guide to Training Data

- **来源与版本：** Shayne Longpre 等，《A Pretrainer’s Guide to Training Data: Measuring the Effects of Data Age, Domain Coverage, Quality, & Toxicity》，NAACL 2024 Long Papers，页 3245–3276。[ACL Anthology 记录](https://aclanthology.org/2024.naacl-long.179/)、[ACL PDF](https://aclanthology.org/2024.naacl-long.179.pdf)。检索结果与正式摘要核对作者、实验模型数和结论。
- **来源支持：** 作者报告在 28 个从头训练的 1.5B 参数模型中比较数据时间、质量/毒性过滤和领域组合；摘要报告过滤带来标准 benchmark 表现与毒性生成风险间的取舍，过滤类型的效果不能由文本领域特征简单预测，并观察到异质来源组合的价值。
- **边界：** 这些结论绑定论文使用的语料、1.5B 模型、过滤规则和评估；支持“质量分不是单一通用价值”的工程提醒，不提供当前项目应采用的筛选权重或阈值。

## Snowflake Arctic 数据配比工程记录

- **来源与版本：** Snowflake AI Research，《The Recipe for Success: Blending Data for Better LLM Pretraining》，2024-08-27，[官方工程博客](https://www.snowflake.com/en/blog/engineering/blending-data-for-better-llm-pretraining/)。
- **实际阅读范围：** 网页中的实验起点、DoReMi/小规模配方消融、单数据集消融、三阶段配比和总结段。
- **来源支持：** 团队报告其 DoReMi 探索包括 350M 参数模型、训练 300B token 的配置；随后介绍固定网页 token 基线逐个消融数据集、检查多项下游指标并人工复核。文章指出其 coding 数据集实验 run-to-run 方差较高，几百分点以内的结果在该项目中按等效处理。
- **边界：** 这是研究团队对 Arctic 项目的回顾性工程记录；不同小节所述实验配置不可混成同一协议。作者的模型、数据、评测和方差容忍度是项目特定的，不能转为其他项目的统一阈值，也不是独立复现。

## LLM 数据集实践者调查

- **来源与版本：** Xiao Yu、Zexian Zhang、Feifei Niu、Xing Hu、Xin Xia、John Grundy，《What Makes a High-Quality Training Dataset for Large Language Models: A Practitioners’ Perspective》，ASE 2024，[公开论文 PDF](https://nzjohng.github.io/publications/papers/ase2024_1.pdf)。
- **实际阅读范围：** 摘要、研究方法与参与者招募、数据质量预处理与评估结果、挑战和效度边界。
- **来源支持：** 作者先访谈 13 位有经验的 LLM 实践者，再收集 219 份有效问卷。报告中自报质量评估包括人工抽查、量化指标、可视化、小规模模型沙盒和分类器；小模型沙盒评估在专有 LLM 实践者和开源实践者之间的报告比例分别为 43% 和 14%。
- **边界：** 这是自报的实践横截面，不是方法效果的随机对照，也不能据使用频率推断最优方案；样本招募渠道和企业保密限制影响代表性。正文仅用它说明常见的多层检查做法，不把比例写成效果或最佳实践证明。

## 正文采用范围

- 用 DataDecide 作为“候选排序信号需要用目标任务和决策正确率验证”的实践证据，提示小模型试验只能缩小候选，关键动作要在匹配预算和目标指标下复验。
- 用 NAACL 2024 结果说明性能收益、安全风险和成本属于不同目标维度；项目需事先写明目标/风险约束，不把质量分直接叫作价值。
- 用 Snowflake 的工程回顾说明固定基线、逐源消融、多任务评估与人工复核如何在项目里组合；用 ASE 2024 实践者调查说明多种质量检查手段在受访者中的报告情况。两者均标为项目回顾/自报实践，不当成效果因果证据。
- 不把不同来源的数字混成统一数据估值排行榜，也不对本章玩具代码/合成样本宣称已有真实实验结果。
