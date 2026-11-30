# Preference Data 测量、Rubric 与筛选证据

核验日期：2026-11-27。

## 研究问题与范围

本记录为第九册第八章的正文修订提供证据：如何判断偏好标注是否测到了可用信号、怎样把笼统标准写成可审计 rubric、如何筛选样本而不过度清除分歧。来源限于直接研究/发布这些机制的论文或团队原始报告；数据集和模型收益只按原设定解释。

检索平台：学术论文官网（PMLR、ACL Anthology、OpenReview）和 OpenAI 官方研究页面。检索词包括 `RLHF genuine preference measurement validity annotator inconsistency ICML 2026`、`preference data selection quality variability ACL 2026`、`human interpretable prompt-specific preference rubrics CoVal`、`rubric failure modes RIFT DATA-FM ICLR 2026`。

## Preference elicitation 的测量有效性

- **来源与版本：** Bijean Ghafouri、Eun Cheol Choi、Priyanka Dey、Emilio Ferrara，*Position: RLHF May Not Reflect Genuine Preferences*，ICML 2026，PMLR 306, 170283–170322；[PMLR 正式页面](https://proceedings.mlr.press/v306/ghafouri26a.html)，[arXiv v2](https://arxiv.org/abs/2604.03238v2)。
- **阅读范围：** PMLR 官方论文页的作者、会议和摘要；PDF 链接在本次浏览工具中无法取回，因此本记录不声称逐节阅读全文。
- **来源支持：** 作者把偏好测量有效性置于偏好聚合之前；摘要报告在两个 RLHF 数据集上的分析中，过滤高不一致标注者会使 18.6% prompt 的 harm majority 分类翻转，并使 100 分制均值变化超过 13 分。
- **边界：** 这是论文立场类工作，数字绑定两个研究数据集和其不一致性诊断；不证明所有项目都应删掉不一致标注者，也不证明低一致性必然是噪声。工程上应先改进任务说明、重测、弃答与分歧记录，再依据目标群体和误差代价决定聚合或过滤。
- **证据状态：** source-backed；官方摘要已读，PDF 全文未在本次浏览中核验。

## 联合质量与差异筛选

- **来源与版本：** Seohyeong Lee、Eunwon Kim、Hwaran Lee、Buru Chang，*Alignment Data Map for Efficient Preference Data Selection and Diagnosis*，Findings of ACL 2026；[ACL Anthology 正式页面与 PDF](https://aclanthology.org/2026.findings-acl.1906/)，DOI 10.18653/v1/2026.findings-acl.1906。
- **阅读范围：** 论文摘要、§2.1–2.3、§3.1 及训练设置/结果表、结论和 §6 limitations。
- **来源支持：** 方法将候选回答的平均 alignment score 作为质量信号，将同一 prompt 下回答分数的方差作为差异信号。其 UltraFeedback 上的实验使用 SFT Mistral-7B 和 LLaMA-3-8B，偏好优化用 DPO/SimPO，并在 MT-Bench、Evol-Instruct、AlpacaEval 上评估；作者报告高平均质量区域的 33% 数据子集在若干配置下达到与全量数据相当或更好的表现。论文也说明模型评估依赖自动评分/LLM evaluators，可能引入偏差。
- **边界：** 33% 是其数据、打分器、backbone、训练算法和评测设置中的实验比例，不是通用删样本比例。质量/差异地图是候选诊断信号，不可代替目标用户覆盖、少数群体偏好、安全动作覆盖或人工复核；低方差也不能自动解释为更正确。
- **证据状态：** source-backed；已阅读官方 PDF 的摘要、方法、主要结果及局限。

## 让价值偏好可见的 prompt-specific rubric

- **来源与版本：** Zoë Hitzig、Mitchell Gordon、Tyna Eloundou、Adam Kalai、Sandhini Agarwal，*CoVal: Learning values-aware rubrics from the crowd*，OpenAI 官方研究页面，2026-01-14；[项目与方法报告](https://openai.com/safety-alignment/coval/)。
- **阅读范围：** 页面的方法、数据构造、使用与局限部分。
- **来源支持：** CoVal 将特定 prompt、群体提出的评价标准及标准权重放在一起，使比较结果能追问“为什么偏好”；其报告使用约 1,000 名参与者、19 个国家和约 1,000 个合成的价值敏感 prompt。作者明确指出，rubric 可能不完整、含糊或反映受访样本的偏差；把多样分歧聚成单一分数也引入取舍。
- **边界：** 该材料是研究团队的实验性数据集/方法报告，不是代表普遍人群的质量标准，也不证明某套 rubric 已适合训练或安全策略审批。
- **证据状态：** source-backed，团队原始报告。

## Rubric 本身的失效检查

- **来源与版本：** Zhengyang Qi 等，*RIFT: A Rubric Failure Mode Taxonomy and Automated Diagnostics*，3rd DATA-FM Workshop @ ICLR 2026；[OpenReview PDF](https://openreview.net/attachment?id=tCxZYDLvuu&name=pdf)。
- **阅读范围：** 摘要、§1–4、表 1–3 和作者关于自动评估能力的讨论。
- **来源支持：** 作者分析来自五类 benchmark 的 85 份 rubric、255 条专家标注，提出 subjective、non-atomic、ungrounded、misaligned/rigid、missing、redundant、low-signal、hackable 等八类失效；人类标注的平均 pairwise agreement 为 87%，Cohen's kappa 平均 0.64。自动诊断对不同失效类别的表现不一，部分 F1 较低。
- **边界：** 工作是 2026 workshop 论文，语料和 taxonomy 来自五个 benchmark；不能把 taxonomy 当作所有业务任务的完备清单，也不能把自动诊断器当作 rubric 审批器。本文仅将其用于提醒读者检查标准是否含糊、混合多项、脱离任务、遗漏必要条件或容易被投机满足。
- **证据状态：** source-backed；OpenReview PDF 已读。
