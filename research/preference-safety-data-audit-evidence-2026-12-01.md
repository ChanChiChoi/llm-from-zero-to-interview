# 偏好与安全数据工程证据

检索日期：2026-12-01。该记录为第九册第八章正文精修所核对的研究来源。只记录原始论文摘要/正式出版页支持的事实与边界；未复现实验、重新标注数据或运行论文代码。

## InstructGPT：示范、偏好排序与策略训练

- **来源：** Ouyang et al., “Training language models to follow instructions with human feedback,” [arXiv 正式页面](https://arxiv.org/abs/2203.02155)。
- **阅读范围：** 摘要、数据流程说明及作者对标注来源和偏好代表性的限制说明。
- **来源支持：** 作者先用标注员编写和 API 提交的 prompt 收集期望行为示范，使用 SFT 微调，再收集模型输出排序并用 RLHF 继续训练。摘要报告，1.3B InstructGPT 在作者的 prompt 分布和人工评估中胜过 175B GPT-3；作者也指出模型仍会犯错，数据代表特定标注者、研究者设计及 prompt 来源。
- **边界：** 结果不等于任意产品或标注人群的收益保证；偏好标签不代表全体用户共享一个固定偏好。

## DPO：直接使用偏好对

- **来源：** Rafailov et al., “Direct Preference Optimization: Your Language Model is Secretly a Reward Model,” [arXiv 正式页面](https://arxiv.org/abs/2305.18290)。
- **阅读范围：** 摘要和方法概述。
- **来源支持：** 论文将人类对生成回答相对质量的标签作为偏好信号，提出通过策略参数化直接构造分类式优化目标，避免先单独拟合显式 reward model 再执行传统 RLHF 训练流程；论文报告的是指定模型和任务的对比实验。
- **边界：** DPO 不修复错误的 chosen/rejected 标签，不消除 prompt 覆盖、候选偏差、训练实现或评估设置的影响。

## KTO：单条 desirability 反馈

- **来源：** Ethayarajh et al., “KTO: Model Alignment as Prospect Theoretic Optimization,” [arXiv 正式页面](https://arxiv.org/abs/2402.01306)，检索时页面版本 v5，最后修订日期为 2026-09-08。
- **阅读范围：** 摘要与版本元数据。
- **来源支持：** 论文提出使用单条输出是否 desirable 的二元反馈进行模型对齐，并在其指定规模和实验中报告与偏好方法的比较。
- **边界：** 该方法比较结果限于论文的模型、数据和评测设置；单条标签与偏好对是不同的数据形状，不能在转换时丢失原始协议。

## 偏好分歧：不能一概当成标注噪声

- **来源：** Zhang et al., “Diverging Preferences: When do Annotators Disagree and do Models Know?,” ICML 2025, PMLR 267，[正式论文页](https://proceedings.mlr.press/v267/zhang25bx.html)。
- **阅读范围：** PMLR 正式摘要。
- **来源支持：** 作者把人类偏好分歧整理为跨四组的十类来源，摘要指出任务未充分说明和回答风格是主要分歧因素之一；实验发现标准 Bradley–Terry reward model 和 LLM-as-a-judge 难以表达标注者分歧。
- **边界：** 论文不意味着所有分歧都是真实群体偏好，也不意味着所有不一致标签都应保留。工程上应先区分规则不清、上下文不足、真实取舍和标注错误。

## LLM judge 的位置偏差

- **来源：** Shi et al., “Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge,” IJCNLP/AACL 2025，[ACL Anthology 正式论文页](https://aclanthology.org/2025.ijcnlp-long.18/)。
- **阅读范围：** 正式摘要、会议元数据。
- **来源支持：** 作者在 15 个 LLM judge、22 项任务、MT-Bench 与 DevBench 设置以及超过 150,000 次评估中分析位置偏差。摘要报告偏差不是随机噪声，且会随 judge、候选和任务变化。
- **工程推论：** 随机化候选顺序并交换位置复测，能帮助项目发现位置敏感样本；这是从论文观察推出的检查办法，不是论文保证的完整纠偏方法。
- **边界：** 量化结果对应论文中的 judge、任务和候选质量条件，不能直接当作其他项目的 judge 偏差率。

## 用模型生成红队测试

- **来源：** Perez et al., “Red Teaming Language Models with Language Models,” [arXiv 正式页面](https://arxiv.org/abs/2202.03286)。
- **阅读范围：** 摘要和方法动机。
- **来源支持：** 工作使用另一个语言模型生成测试案例，以查找目标模型可能有害的行为；其目标是发现问题并支持部署前安全分析。
- **边界：** 发现样本首先是评测证据，不自动成为训练材料。纳入训练前仍要确定授权、最小化内容、设计安全目标回答并防止与最终评测集污染。

## 过度拒绝诊断：FalseReject

- **来源：** Zhang et al., “FalseReject: A Resource for Improving Contextual Safety and Mitigating Over-Refusals in LLMs via Structured Reasoning,” [arXiv 正式页面](https://arxiv.org/abs/2505.08054)，页面标记 COLM 2025。
- **阅读范围：** 摘要、版本与会议信息。
- **来源支持：** 作者介绍一个面向过度拒绝问题的数据资源，含 16k 条表面上类似不安全请求的样本，分为 44 个安全相关类别，并包括人工标注的 benchmark test set。
- **边界：** 这是特定论文的数据集和策略分类，不构成各产品的安全政策，也不保证在其他模型上获得相同效果。

## 使用记录

这些来源用于支持本章关于偏好数据形状、标注分歧、LLM judge 检查、红队测试与误拒评估的有限论述。安全动作的具体定义仍应来自项目批准的策略；本章中的字段、审核流程、候选顺序交换和账本属于工程建议，不是上述论文共同制定的标准。

