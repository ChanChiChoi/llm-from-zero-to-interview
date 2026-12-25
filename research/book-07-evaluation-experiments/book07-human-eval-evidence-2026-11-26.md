# 第七册第三章 Human Eval 与 Pairwise Eval 证据

核验日期：2026-11-26。本记录只保存来源事实、阅读范围和证据边界。

## 绝对评分、成对比较与系统级偏好

- **来源：** Ethayarajh & Jurafsky, [The Authenticity Gap in Human Evaluation](https://aclanthology.org/2022.emnlp-main.406/)，EMNLP 2022。
- **阅读范围：** ACL Anthology 摘要和论文摘要、SPA 结果与局限部分。
- **来源支持：** 作者从效用理论分析平均 Likert 评分的隐含假设，指出这些假设在实践中可能不成立；某些情况下平均 Likert 分会反转真实偏好。对开放式故事生成，作者提出 system-level probabilistic assessment（SPA）；论文摘要称 SPA 可恢复 GPT-3 模型大小对应的排序，而标准方案恢复的预期偏好不到一半。
- **证据边界：** 结果来自作者的效用模型和英语故事生成实验。SPA 估计的是系统总体偏好概率，并不替代事实、正确性、安全或任务完成评估；作者也讨论了评审理解概率、选择样本和评审质量等限制。

## 开放式偏好排名和稳健性

- **来源：** Chiang et al., [Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference](https://arxiv.org/abs/2403.04132)，arXiv 2024-03-07。
- **阅读范围：** 摘要。
- **来源支持：** 论文描述以 crowdsourced pairwise comparison 收集用户偏好、分析并使用统计方法排名；摘要报告论文发布时已有超过 240K 票，并认为当时众包问题有多样性、对人类专家判断有较好一致性。
- **证据边界：** 240K 是论文时点的历史快照，不是当前平台规模；摘要不证明用户代表所有业务人群，也不表示用户偏好等于专业正确性或安全。

- **来源：** Huang et al., [Dropping Just a Handful of Preferences Can Change Top Large Language Model Rankings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/92d777fb721936613b6444b07c4ffc18-Abstract-Conference.html)，ICLR 2026。
- **阅读范围：** 官方论文摘要。
- **来源支持：** 作者提出对 Bradley--Terry 系排名进行 worst-case preference deletion 敏感性分析，并报告在 Chatbot Arena 及衍生平台数据中，删除极小比例偏好记录（摘要举例 0.003%）即可改变榜首。
- **证据边界：** 这是最坏情况删点敏感性，不是随机抽样置信区间，不证明被识别记录错误或实际存在操纵。该方法适合找需要人工检查的高影响记录。

- **来源：** Zhao et al., [Challenges in Trustworthy Human Evaluation of Chatbots](https://arxiv.org/abs/2412.04363)，arXiv v1，2024-12-05。
- **阅读范围：** 摘要。
- **来源支持：** 作者模拟冷漠或对抗性评审产生的低质量偏好票，报告在其设置中 10% 低质量票可令排行榜移动最多 5 位。
- **证据边界：** 这是特定 55K 偏好快照及攻击模拟下的敏感性结果，不是当前平台的坏票率或实际操纵证据。要把模拟结果和真实标注质量估计分开。

## 位置偏差与 LLM judge

- **来源与版本：** Shi et al., [Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge](https://arxiv.org/abs/2406.07791v9)，arXiv v9，2025-11-11 修订；AACL-IJCNLP 2025。
- **阅读范围：** 摘要。
- **来源支持：** 作者评估 15 个 LLM judge，覆盖 MT-Bench 与 DevBench 上 22 项任务、约 40 个作答模型和 150,000 余次评估。论文发现 judge、候选质量差距和任务都会影响位置偏差；偏差在不同 judge 与任务间变化。
- **证据边界：** 研究结果针对 LLM judge 及其题集，不能用来量化人类评审的位置效应。新项目应通过随机化与候选换位审计自身协议。

- **来源：** Zheng et al., [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)，arXiv 2023-06-09。
- **阅读范围：** 摘要。
- **来源支持：** 作者比较强模型 judge 与受控问题及 crowdsourced human preference；摘要报告 GPT-4 judge 在所测协议下与人类偏好超过 80% 一致，达到当时报告的人类间一致程度，并分析位置、冗长和自增强等限制。
- **证据边界：** 一致率绑定旧模型、特定多轮问题、参与者和计分方式，不是目标企业场景的自动验收线，也不能推出 judge 与事实真值一致。

## 人群、语言和评审报告

- **来源：** Petrova et al., [Unpacking Human Preference for LLMs: Demographically Aware Evaluation with the HUMAINE Framework](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9c1bcfe6edf7e47d83d2e99492d851e4-Abstract-Conference.html)，ICLR 2026。
- **阅读范围：** 官方摘要。
- **来源支持：** 作者在美国和英国收集 23,404 名参与者的多轮自然对话，按 22 个人口组分析 28 个模型和五个人本维度；摘要报告偏好随年龄组显著变化。Trust、Ethics 和 Safety 维度的 tie rate 为 65%，Overall Winner 的 tie rate 为 10%。
- **证据边界：** 结论绑定美英参与者、论文所用模型和短多轮文本互动。摘要不能支持全球用户排名或产品安全结论。

- **来源与版本：** Whitehouse et al., [MENLO: From Preferences to Proficiency -- Evaluating and Modeling Native-like Quality Across 47 Languages](https://arxiv.org/abs/2509.26601v3)，arXiv v3，2026-02-28 修订；ICLR 2026。
- **阅读范围：** 摘要。
- **来源支持：** 论文报告构造 6,423 个人工标注 prompt-response 偏好对，覆盖 47 种语言变体和四类质量维度；摘要称零样本 LLM judge 仍低于该数据集上的人工标注者。
- **证据边界：** 结论绑定该多语言数据集、维度、标注者和模型。它支持本地化题目、rubric 和评审的必要性，不说明跨语言分数自然可比。

- **来源：** Mei et al., [Illusions of the Gold Standard: A Large-scale Analysis of Human Evaluation Protocols for Long-form Text Generation](https://aclanthology.org/2026.acl-long.635/)，ACL 2026。
- **阅读范围：** ACL Anthology 摘要。
- **来源支持：** 作者分析 *CL 2023—2025 年长文本生成论文的人评报告，人工审查 284 篇，并对 1.8k 余篇做 LLM 辅助分析；论文报告评测目标、参与者和判断解释等重要信息经常披露不足。
- **证据边界：** 研究对象是学术论文报告，不是企业产品评估的故障率。它可以支持透明报告清单，不可外推为企业团队的缺陷比例。

## 标注一致性与分歧处理

- **来源：** Artstein & Poesio, [Inter-Coder Agreement for Computational Linguistics](https://aclanthology.org/J08-4004/)，Computational Linguistics 2008。
- **阅读范围：** ACL Anthology 摘要和论文摘要。
- **来源支持：** 综述说明 Cohen kappa、Scott pi、Krippendorff alpha 等一致性系数具有不同数学假设，系数应按标注设计选择；某些加权、alpha 类系数适用于不同任务，但会增加解释难度。
- **证据边界：** 系数衡量在特定模型定义下的标注者一致性，不证明标签正确。原始标签分布、混淆矩阵、样本和缺失结构仍应同时报告。

- **来源：** Oortwijn et al., [Interrater Disagreement Resolution](https://aclanthology.org/2021.humeval-1.15/)，HumEval 2021。
- **阅读范围：** ACL Anthology 摘要和工作流概述。
- **来源支持：** 作者提出用于多标注员 ground-truth 构造的系统分歧处理流程；其框架包括任务和指南设定、概念对齐、独立标注、比较标签及分歧解决。
- **证据边界：** 该流程面向需要 ground truth 的标注任务。目标若是收集不同用户偏好，合理的分歧可能应保留而非强制达成共识。

- **来源：** Amidei et al., [Rethinking the Agreement in Human Evaluation Tasks](https://aclanthology.org/C18-1281/)，COLING 2018。
- **阅读范围：** ACL Anthology 摘要。
- **来源支持：** 作者基于自动问题生成的人评指出，语言质量判断可能存在不可消除的评审差异；若不加辨别地追求高一致率，可能让系统学会更僵硬、偏离自然语言的目标。
- **证据边界：** 结论绑定作者的自动问题生成实验和语言质量标注，不能成为所有低一致率的豁免。先判断项目要测的是共识标签，还是用户偏好差异。

## 面向工程团队的评估流程

- **来源与访问日期：** OpenAI, [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)，2026-11-26 核对。
- **阅读范围：** 官方指南的评估流程、数据选择、人评和 judge 校准建议，以及页面上的产品状态说明。
- **来源支持：** 指南建议先明确目标，再收集与目标相关的数据、定义指标、运行对比并持续评估；生产数据、专家数据和历史日志可组合使用，人工标签可用来检查自动评分是否可靠。
- **证据边界：** 这是厂商工程指南，不是某套流程优于其他流程的对照实验。页面在核验日注明 OpenAI Evals 平台 2026-10-31 起只读、计划 2026-11-30 关闭，因此正文只引用其流程建议，具体产品入口需以使用时官方文档为准。

- **来源与日期：** Anthropic, [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents)，2026-01-09 发布，2026-11-26 核对。
- **阅读范围：** 官方文章中 task、trial、grader、transcript、outcome、evaluation harness 定义；代码型与对话型 agent 的评估建议；评分器校准与失败案例复核。
- **来源支持：** 文章建议区分一次任务及其重复试次、评分器检查的对象、完整交互轨迹与环境最终状态；agent 结果可组合程序检查、模型评分和人工复核，并检查任务定义、运行环境和评分规则是否公平。
- **证据边界：** 文章总结 Anthropic 的工程经验，属于厂商实践说明，不是对所有团队和领域的普遍效果保证。文中示例、内部案例和建议应结合目标系统验证。
