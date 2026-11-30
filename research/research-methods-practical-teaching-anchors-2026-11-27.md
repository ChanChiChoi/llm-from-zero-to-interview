# 研究方法与论文贡献判断教学锚点及证据边界（2026-11-27）

本记录只保存本轮复核的研究事实和来源边界，用于支持第十册第一至三章的讲解与证据表述。

## 阅读论文的方法

- Keshav 的短文提出最多三遍的阅读流程：先快速得到论文全貌，再理解主要内容，最后对核心论文深入重建。它是作者提出的实用建议，不是通过对照教学实验验证优于其他读法的结论。[原文 PDF](https://cs538.github.io/readings/keshav07.pdf)
- 本章可把“三遍”作为时间受限时的阅读操作建议，但应保留论文类型、读者背景和阅读目的会影响所需深度的边界。

## 复现与报告的用法

- AI 研究复现研究从 30 项高引用研究开始，因数据或硬件实际无法取得排除 8 项，对 22 项开展复现；其中 6 项成功复现、5 项部分复现。作者明确说明样本量小。这个结果描述该研究所选样本和执行条件，不是整个 AI 领域的普遍复现率。[AAAI 2025 论文](https://ojs.aaai.org/index.php/AAAI/article/view/34818)
- 对“机器学习研究者怎样使用 reproducible 一词”的研究回顾了 101 篇论文，并归纳出八个主题。八类是作者的整理框架，不是统一术语标准，也不意味着每项研究都要逐项完成。[AAAI 2025 论文](https://ojs.aaai.org/index.php/AAAI/article/view/35093)
- 截至记录日期，NeurIPS 官方 checklist 要求作者对条目填写 yes、no 或 n/a，并可说明理由；官方指南说在给出恰当理由时 no 可以接受，通常不是拒稿的单独理由。官方代码与数据指南鼓励提交能产生主要实验结果的代码和数据，同时说明专用硬件或非开放依赖等情况可能限制自包含执行。会期和 track 的规则应以对应官方页面为准。[Checklist](https://neurips.cc/public/guides/PaperChecklist)；[Code and Data Guidelines](https://neurips.cc/public/guides/CodeSubmissionPolicy)

## 对正文教学的约束

- 研究方法建议要明确是作者建议、特定样本的研究观察，还是会议当前规则，不能把三者都写成普遍定律。
- 讲复现时，先让读者指出要核对的具体对象、输入和产物，再介绍术语；不要用“可复现性”一词替代对数据、代码、环境、预算和评测的逐项说明。
- 讲证据时，要求读者把观察到的分数差、方法归因、外推范围、成本和失败样本分开记录。单个数字或 checklist 不能代替具体实验设计。

## 第十册第二章：技术案例的来源范围

- LoRA 原论文将基础权重冻结，并训练低秩分解矩阵；质量比较覆盖指定的 RoBERTa、DeBERTa、GPT-2 和 GPT-3 任务。第二章新增的 4×6 和 4096×4096 参数计数是按结构公式手算的教学数例，不是论文实验结果。[LoRA 原论文](https://arxiv.org/abs/2106.09685)
- FlashAttention 原论文把方法称为 IO-aware exact attention，报告通过 tiling 减少 GPU HBM 和片上 SRAM 间的读写；其稠密 attention 仍有二次阶 FLOPs。论文中的 HBM 访问量和速度数字对应论文分析及特定模型、硬件、序列长度和对照实现，不能直接当作任意服务的端到端收益。[FlashAttention 原论文 v2](https://arxiv.org/abs/2205.14135v2)
- DPO 原论文 v3 从 KL 约束的偏好优化设定推导成对分类式目标，并在情感控制、摘要和单轮对话等实验中与 PPO-based RLHF 比较。第二章的 log-probability、sigmoid 和单对损失数字是教学构造输入；原论文结果只支持其对应数据、模型和评估条件。[DPO 原论文 v3](https://arxiv.org/abs/2305.18290v3)
- NeurIPS 2026 官方主会手册仍把 checklist 定位为研究严谨性和透明度的反思工具；官方 checklist 的 yes/no/n/a 回答及说明，不能被转成论文可信度的总分。会期政策以目标 track 的当年页面为准。[2026 Main Track Handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook)；[Paper Checklist](https://neurips.cc/public/guides/PaperChecklist)

## 第十册第三章：贡献类型与评审证据边界

- NeurIPS 2026 主会指南列出 Theory、Use-Inspired、Concept & Feasibility 和 Negative Results 等贡献类型，并说明评审者要结合作者声明的类型理解质量、清晰度、重要性与原创性；指南也说明原创性不等于每篇论文都要发明全新方法，评估既有方法获得的新认识或效率改进也可能有价值。这是特定会期与赛道的评审办法，不是全领域的统一尺度。[NeurIPS 2026 Reviewer Guidelines](https://neurips.cc/Conferences/2026/ReviewerGuidelines)
- NeurIPS 2026 Evaluations & Datasets 指南对数据集、评测和负结果类投稿采用相应的评审关注点；正文将其用于提醒读者按贡献类型找证据，不把评审维度变成机械总分。[NeurIPS 2026 Evaluations & Datasets Reviewer Guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsReviewerGuidelines)
- ICLR 2026 Reviewer Guide 的 FAQ 说明，没有达到 SOTA 本身不是拒稿理由；仍需看工作是否可信地产生了相关且有影响的新知识。此表述只代表该会期指南，其他会议和年份须查对应规则。[ICLR 2026 Reviewer Guide](https://iclr.cc/Conferences/2026/ReviewerGuide)
- LoRA、FlashAttention 与 DPO 的正文数值例均明确是教学构造或按公式计算的单层示例，不是原论文实验结果。原论文可支持其特定方法定义、实验设置和报告结果；不能单独证明当前产品的端到端收益、所有规模的泛化或生产选型结论。[LoRA](https://arxiv.org/abs/2106.09685v2)；[FlashAttention](https://arxiv.org/abs/2205.14135v2)；[DPO](https://arxiv.org/abs/2305.18290v3)
- 本章中调参选择、配对转移、单位成本、风险期望值、效应量、组件反事实和交互的数值均用于演示如何检查主张；其结论不能越过正文注明的样本、指标、成本口径、评测协议和不确定性边界。
