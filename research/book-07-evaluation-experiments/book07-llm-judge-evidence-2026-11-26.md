# 第七册 LLM-as-a-Judge 研究证据

核验日期：2026-11-26。本文只记录支持第四章方法说明的研究事实、来源与适用边界。

## 代表性评估路线

### G-Eval

- 来源：[G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment](https://aclanthology.org/2023.emnlp-main.153/)，EMNLP 2023。
- 研究内容：通过任务说明、评价标准、生成的评价步骤和表单式输出评估文本生成；论文还讨论了评分 token 概率加权，以及 LLM evaluator 对 LLM 生成文本的潜在偏好。
- 论文报告 GPT-4 在其摘要任务上的 Spearman 相关为 0.514。此值绑定论文模型、摘要数据与人工标签，不是 judge 通用验收阈值。
- 教学边界：可借鉴把抽象评价要求拆成可执行检查步骤；概率加权不等于经过校准的人工概率判断。

### G-Eval 组件分析

- 来源：[A Closer Look into Using Large Language Models for Automatic Evaluation](https://aclanthology.org/2023.findings-emnlp.599/)，Findings of EMNLP 2023。
- 研究内容：分析 LLM 自动评估及 G-Eval 相关设计组件与人工相关性的关系。
- 教学边界：评价提示的各组件效果依赖具体任务、模型和评估设置，不能把 CoT 或某种表单格式写成普遍有效的保证。

### Prometheus 2

- 来源：[Prometheus 2: An Open Source Language Model Specialized in Evaluating Other Language Models](https://aclanthology.org/2024.emnlp-main.248/)，EMNLP 2024。
- 研究内容：专用开放评估模型，支持 direct assessment、pairwise ranking 和用户定义评价标准；作者在四项直接评分及四项 pairwise benchmark 上报告其在受测开放 evaluator 中与人工及专有 judge 的相关或一致性表现。
- 教学边界：论文比较只覆盖其模型、数据、任务和 benchmark；企业团队仍须用本地 gold set 校准，尤其是中文、专业政策和高风险任务。

## Judge 偏差与校准

### 位置偏差

- 来源：[Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)，以及后续版本 [Judging LLM-as-a-Judge: Position Bias](https://arxiv.org/abs/2406.07791)。
- 研究提示：A/B 展示位置可能改变 judge 选择，偏差方向和大小会随 judge 与任务变化。
- 教学边界：应把胜者映射回原候选身份，并在目标任务切片中做顺序交换；不能将研究中的偏差量级外推为某业务系统的比例。

### Rubric 选项顺序

- 来源：[Am I More Pointwise or Pairwise? Revealing Position Bias in Rubric-Based LLM-as-a-Judge](https://arxiv.org/abs/2602.02219)，2026 年论文预印本。
- 研究提示：rubric 多选评分项的排列可能产生选项位置偏差；论文研究均衡置换策略并在其实验设置中报告与人工相关性的变化。
- 教学边界：这是对受测模型、数据和 rubric 设计的实验结论。实际系统应先做成本可控的敏感性审计，不能预设置换必然提升业务一致性。

### Preference leakage

- 来源：[Preference Leakage: A Contamination Problem in LLM-as-a-Judge](https://openreview.net/forum?id=grIvSXVJ65)，ICLR 2026。
- 研究内容：定义数据生成器与 evaluator 之间的同一模型、继承关系和同家族关系，并在多个基线和 benchmark 中研究 judge 偏向相关 student model 的现象。
- 教学边界：说明生成器、学生和 judge 的数据血缘可能造成共同偏好；不意味着每种同家族关系必然导致偏差。论文中的偏差缓解和检测能力也不能直接替代业务校准。

## 工程应用边界

本章关于程序校验、人工 gold set、解析失败记录、风险分层、版本 manifest、顺序交换和人工复核的建议属于评测系统设计原则；它们不声称能消除全部 judge 偏差。其适用性需按任务风险、judge 接口、人工容量和实际 gold set 表现验证。

## 工程团队的评估指南

- **来源与访问日期：** OpenAI, [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)，2026-11-26 核对。
- **阅读范围：** 官方指南的评估目标、数据、指标、对比、持续评估、日志和人工校准建议，以及页面的产品状态说明。
- **来源支持：** 指南建议围绕明确目标建立数据集和指标，比较系统版本并持续评估；建议保留运行日志，并用人工判断校准自动评分器。
- **证据边界：** 这是厂商工程指南，不是不同流程的对照实验。页面在核验日注明 OpenAI Evals 平台 2026-10-31 起只读、计划于 2026-11-30 关闭；正文引用的是评估流程建议，不应把当前产品入口写成长期不变的使用方式。

- **来源与发布日期：** Anthropic, [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)，2026-01-09 发布，2026-11-26 核对。
- **阅读范围：** task、trial、grader、transcript、outcome、evaluation harness 的定义，以及评分器校准、轨迹检查和人工复核建议。
- **来源支持：** 文章建议区分一次任务、重复试次、评分器检查的对象、完整交互轨迹和环境最终状态；评估可以组合程序、模型和人工判定，并检查任务规格与评分器是否公平。
- **证据边界：** 这是 Anthropic 的工程实践总结，不是所有模型或领域的普遍效果保证。内部案例和方案仍需在目标系统中验证。
