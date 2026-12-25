# 研究讨论与 AI Research Agent 评估证据（2026-12-01）

本记录仅记录联网核验到的来源事实、版本和证据边界。研究问题是：怎样把论文主张转为可复查的项目比较；公开的 AI research agent benchmark 分别测量哪些任务；怎样避免把基准结果外推成总体自动研究能力。检索日期为 2026-12-01。检索词包括 paper reading three pass method、controlled ML experiments tuning scientific approach、AI research agent benchmark research engineering paper reproduction scientific code generation open research follow-up、deep research agent knowledge coverage、DPO preference optimization、FlashAttention IO-aware、RAG knowledge intensive NLP 和 scaling laws training compute optimal。已读取本地同主题研究入口 `research/book-10-paper-reproduction-research/ai-research-agent-evaluation-2026-11-03.md` 及本册消融、负结果和论文主张研究记录，并对时效性来源补查当前官方版本。

| 来源 | 核验事实 | 适用边界 |
| --- | --- | --- |
| S. Keshav, [How to Read a Paper](https://svr-sk818-web.cl.cam.ac.uk/keshav/papers/07/paper-reading.pdf) | 作者提出最多三遍的论文阅读方法：先建立全景，再掌握内容，最后深入重建细节；第一遍后可决定是否继续。 | 这是研究实践文章，不是阅读效果的普遍实验结论。 |
| Google, [A scientific approach to improving model performance](https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/scientific) | 指南建议从简单配置开始，逐步改变因素，并让改进建立在证据上；假设已有可运行训练流水线和足够调参资源。 | 工程实践指导，不保证任何特定算法收益。 |
| [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) | 论文提出利用 preference 数据直接训练策略的目标；摘要报告在特定情感控制、摘要与单轮对话实验中与 PPO 类 RLHF 比较。 | 结果绑定论文任务、数据、模型和实现；不证明 DPO 对所有行为维度更好或成本必然更低。 |
| [FlashAttention](https://arxiv.org/abs/2205.14135) | 论文的主方法以 tiling 减少 GPU HBM 与片上 SRAM 之间读写，计算 exact dense attention；另提出 block-sparse approximate extension。 | 训练速度和质量结果依赖论文硬件、长度、实现与 benchmark；内核结果不直接代表服务端全链路。 |
| [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) | 论文研究模型大小、数据集大小和训练计算与 cross-entropy loss 的经验关系。 | 不直接支持所有下游能力随规模同步变化。 |
| [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) | 论文在指定 Transformer 与预算设置下研究模型规模和训练 token 的计算最优配置，并报告 Chinchilla 与指定基线比较。 | 结果边界依模型、数据和训练配置；不能作为任意项目的固定配方。 |
| [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) | 论文把预训练生成模型的参数记忆与可检索非参数记忆结合，并评估知识密集型 NLP 任务。 | 企业文档权限、版本更新和系统集成需要另行设计和评估。 |
| [RE-Bench](https://arxiv.org/abs/2411.15114) | arXiv v2（2025-05-27）；包含 7 个开放式 ML 研究工程环境与 61 名人类专家的 71 次尝试。论文报告 best-of-k Agent 与人类的比较会随总时间预算变化。 | 任务数、时间窗口、Agent scaffold、模型和评分函数限制外推；不是总体研究岗位自动化测试。 |
| [PaperBench](https://arxiv.org/abs/2504.01848) | arXiv v3（2025-04-07）；包含 20 篇 ICML 2024 Spotlight/Oral 论文的从头复现任务和 8,316 个可评分子任务，rubric 与原论文作者共同制定。 | 评估论文理解、代码实现和经验复现，不直接评估开放式研究选题或理论创新。 |
| [ScienceAgentBench](https://arxiv.org/abs/2410.05080) | arXiv v3（2025-03-31）；从 44 篇同行评审论文整理 102 个四领域数据驱动任务，并邀请 9 位主题专家验证；摘要报告最佳 Agent 在每题最多三次尝试、提供专家知识时解决率为 34.3%。 | 测量指定 scaffold 下的科学代码任务，不是完整研究自动化率；程序执行、研究结论和成本须分别分析。 |
| [AIRS-Bench v3](https://arxiv.org/abs/2602.06855v3) | 20 个 ML 研究任务涵盖方案生成、实验分析和迭代改进；摘要报告 4 个任务上的 Agent 分数超过所列 human-SOTA，另有 16 个未匹配。 | 结果绑定模型、Agent scaffold、任务、seed 和分数口径；所列 human-SOTA 不是此项实验中的等时长参与者对照。 |
| [Into the Unknown](https://arxiv.org/abs/2610.19159) | 2026-10-13 发布、标记为 under review 的预印本。研究者与 DOE 国家实验室科学家为开放后续研究方向设计 rubric；摘要报告 9 个 Agent 生成 135 份稿件，没有一份满足全部条件，114 份未通过完整性检查。 | 结论绑定论文提供的领域、方向和 rubric；预印本结果不能外推为全部开放科学研究。 |
| [DRBench Pro](https://arxiv.org/abs/2611.34852) | 2026-11-25 发布的预印本；用结构化知识覆盖评估专业 deep research 报告，含 144 个案例、24 个领域和 44,102 条 rubric；摘要报告最佳整体覆盖 57.04%。 | 衡量报告对知识树的广度和深度，不直接评估原创实验、新发现或科学结论正确性。 |
| [Towards end-to-end automation of AI research](https://www.nature.com/articles/s41586-026-10265-5) | Nature 2026 年版本报告 The AI Scientist 将构想、代码、实验、分析、写作和自动评阅连接为流程；三篇 ICLR 2025 ICBINB workshop 生成稿中，一篇超过作者报告的平均录用门槛，全部稿件按预先协议在审稿后撤回。论文列出实现、实验、方法严谨性和错误引用等失败。 | 受限 workshop 系统案例，不等于主会发表、稳定产研能力或无人监督研究。 |

这些来源显示，AI research agent 评估至少应区分研究工程、论文复现、科学代码、ML 研究迭代、开放研究问题和深度资料综合。不同任务的输入、反馈、预算与评分者不同，跨基准合并为一个“自动化率”没有证据依据。
