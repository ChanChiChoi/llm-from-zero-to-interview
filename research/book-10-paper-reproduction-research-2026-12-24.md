# 第十册论文精读、复现与研究方法：2026-12-24 补充核查

核查日期：2026-12-24。用途：为第十册本轮精修汇总 2025—2026 年研究方法、会议评审/复现政策、Scaling/架构/对齐/多模态/安全论文线及 AI research agent 评估资料。来源按会议正式指南/论文、预印本、工具/官方文档和教学示例分层；本轮没有独立复现这些数字。

## 1. 本轮新增检索（2026-12-24 WebSearch）

- **ResearchClawBench（arXiv:2606.07591，2026 预印本）**：把自动研究写成“给定论文相关文献与原始数据、隐藏目标论文，让系统重新发现论文级工件”的任务，覆盖 10 个科学领域共 40 个任务，专家用多模态 rubric 评分。搜索摘要报告最强自动研究 Agent 平均分约 21.5，轻量 ResearchHarness 下最强 LLM 约 20.7，LLM 前沿均值约 26.5；错误集中在实验协议不匹配、证据不匹配和缺少科学核心。来源：https://arxiv.org/abs/2606.07591 。边界：预印本、特定隐藏论文/文献包/rubric/harness，不能当作通用研究能力排名；“重新发现已有论文”不等于提出并验证新问题。正文写入第 13 章 13.3.4，并加入 13.5 资料节。
- **Can Large Language Models Review the Scientific Literature?（arXiv:2611.05459，2026 预印本）**：以一篇关于西班牙 plume 天气型的已发表综述和 102 篇文章语料为基准，评估六个 AI 工具在检索、解释、综合、提出未来方向四阶段的表现。搜索摘要报告：初始检索五个工具合计找到 57 篇、最佳单工具 42 篇；机构订阅后 Codex 从 42 篇升到 82 篇、Claude Code 从 15 篇升到 79 篇；完整 102 篇语料下三个工具找出全部 18 篇实质讨论文章，却把 40%—79% 的顺带提及误判为实质讨论；综述存在缺少洞见、无依据主张、引文错误和夸大共识。来源：https://arxiv.org/abs/2611.05459 。边界：单主题语料上的预印本，受订阅、检索覆盖、分类/引文核验和专家判断影响，不能外推所有学科；正文写入第 13 章 13.3.4 与 13.5。

## 2. 正文已引用的会议/评审与复现政策（2026，按会期）

- NeurIPS 2026 Reviewer Guidelines：贡献类型（理论、使用导向、概念可行性、负结果等）与原创性/重要性解释；限于该年主会规则。https://neurips.cc/Conferences/2026/ReviewerGuidelines
- NeurIPS 2026 Evaluations & Datasets Reviewer Guidelines：数据/benchmark/评估方法/可执行工具赛道要求；不推广到所有 track。https://neurips.cc/Conferences/2026/EvaluationsDatasetsReviewerGuidelines
- ICLR 2026 Reviewer Guide：重要贡献不必一定达到 SOTA；仅代表当届说明。https://iclr.cc/Conferences/2026/ReviewerGuide
- NeurIPS 2026 Call for Reproducibility（MLRC）：接受确认、部分复现、未复现和泛化等类型；说明一次失败不自动成为可靠负结果。https://neurips.cc/Conferences/2026/CallForReproducibility

## 3. 正文已引用的 2026 研究/预印本

- **Scaling/数据/训练**：Scaling Laws Revisited（ICLR 2026，https://proceedings.iclr.cc/paper_files/paper/2026/hash/d0c80a0c294a16190c8904b9809c5fba-Abstract-Conference.html）；Rewriting Scaling Laws for Synthetic Data（arXiv:2610.31867）；The Role of Quantization in Loss Spikes（arXiv:2610.38277）。均绑定其模型、数据、训练预算/设置，不是通用配方。
- **多模态/视频评估**：MME-Unify（ICLR 2026）、WorldSense（ICLR 2026）、WBench（arXiv:2605.25874）；用于观察理解/生成/同步音视频/多轮交互的评估方向，任务对象不同，不能合成通用排名。
- **自动研究/AI Scientist**：DRBench Pro（arXiv:2611.34852，2026-11 预印本，144 案例/24 领域/44,102 评分规则，报告最佳覆盖 57.04%）；Into the Unknown（arXiv:2610.19159，9 个 Agent 共 135 份后续研究稿，无一份满足全部领域条件，114 份未通过完整性检查）；AIRS-Bench v3（arXiv:2602.06855v3）；Nature 2026 的 The AI Scientist 报告三篇稿件中一篇越过 ICLR 2025 workshop 平均录用门槛，评审后按约定撤回，同时列出问题过浅、实现错误、实验不严谨和错误引用。上述均为特定基准/论文设置，不能表述为“AI 已稳定完成研究/正式发表主会论文”。
- **既有基础文献**：Keshav How to Read a Paper、NeurIPS Paper Checklist、Google Deep Learning Tuning Playbook，以及 DPO、FlashAttention、Scaling Laws、Chinchilla、RAG、RE-Bench、PaperBench、ScienceAgentBench 等；正文保留其原始条件，不把论文分数外推为目标项目结果。

## 4. 使用边界

- 会议政策按年份/会期/track 变化；引用时写明具体指南和访问日期，不当作跨会议或所有项目的通用评分公式。
- 预印本/厂商材料/搜索摘要只作为方法与候选证据；具体数字（分数、任务数、覆盖率、错误率）绑定其模型、scaffold、预算、评分器和数据，未独立复现。
- 研究方法和教学示例（reranker 的 200 题、配对表、延迟等）是构造数字，不是生产实测；正文中的代码状态按“静态审阅，未运行”理解。
