# 第十册第十三章精修记录（2026-12-01）

- 正文：直接重写 `book-10-paper-reproduction-research/chapters/13-研究讨论与综合判断.md`，保留“把论文、实验和 AI research agent 主张判断转成可追问的研究计划”这一章约定。
- 读者目标：先让声明前置的小白读懂研究主张、实验比较和证据边界，再能与资深项目工程师讨论复现、系统决策和下一步实验。
- 原稿断点：1,328 行中，重要判断散落在多个孤立案例；DPO、RAG、Agent、统计和自动研究评测反复使用公式及长代码 demo，实际项目决策没有一条连续主线。
- 重写支架：用企业制度知识助手作为主场景；沿一个具体制度查询追踪检索、重排、引用核验和 Agent 工具动作；组合比较表、数据流表、2×2 消融、教学构造样本和研究讨论审计卡。全章没有公式和代码围栏；样本数、胜率、延迟等明确标成教学构造。
- 覆盖与取舍：保留问题建模、贡献类型、DPO/Attention/Scaling 论文讨论、消融、负结果、项目成本、Alignment/RAG/Agent 评估、AI research agent 不同任务基准、新模型与长上下文主张、陌生论文阅读、选题、复现项目和面试表达。合并重复的贡献评估和综合案例；删除重复推导与未运行 Python demo，改为能带入面试的审计卡。
- 研究依据：复核论文阅读实践、Google ML Tuning Playbook、DPO、FlashAttention、Scaling Laws/Chinchilla、RAG，以及 RE-Bench、PaperBench、ScienceAgentBench、AIRS-Bench v3、Into the Unknown、DRBench Pro 和 The AI Scientist。可支持范围与版本边界见 `research/book-10-paper-reproduction-research/research-discussion-and-ai-research-agent-evidence-2026-12-01.md`。
- 静态校验：保留第十三章主章节编号；检查公式、代码围栏、Markdown 链接和本地资料链接；运行 `git diff --check`。PDF dry-run 未重新运行；上一轮缺 Pandoc。无代码需要运行。
- 后续：第十三章正文完成，第十册 13 个章节已精修。当前持续 goal 仍从第六册向后推进，不代表全书目标完成。
