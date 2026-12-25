# 第十册第十章精修记录（2026-12-01）

- 正文：直接精修 `book-10-paper-reproduction-research/chapters/10-long-context-moe-rag-agent论文线.md`。
- 教学目标：面向初学者，用企业故障助手解释长上下文、稀疏专家、外部检索、工具调用和多步 Agent 的实际边界；让读者能说明方案选择、实验归因、系统成本和风险。
- 主要调整：将原有 1,000 余行、公式密集且含重复故障诊断段落的正文重组为场景、机制、系统链路、评估、对照和面试表达；删去未运行的 Python demo与重复演算；保留方法的关键机制、预算与证据边界。
- 章节契约：围绕“扩展上下文、参数容量、外部证据和动作循环的论文如何公平比较”，交付机制—系统—评测归因检查表。
- 研究：核对 FlashAttention、PagedAttention、Lost in the Middle、Switch Transformers、RAG、Toolformer、ReAct、Tree of Thoughts、WebArena 和 AgentBench 原始论文。证据边界见 `research/book-10-paper-reproduction-research/long-context-moe-rag-agent-evidence-2026-12-01.md`。
- 静态检查：10 个主章节标题；17 个外部链接、无本地链接；无代码围栏；正文末尾空行已清理；`git diff --check` 通过。未运行代码示例。

- PDF dry-run：`python3 scripts/build_pdfs.py --dry-run` 未能执行，环境缺少 Pandoc。
