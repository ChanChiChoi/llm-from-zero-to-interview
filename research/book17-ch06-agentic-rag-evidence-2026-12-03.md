# 第十七册第六章 Agentic RAG 研究证据

检索日期：2026-12-03
研究问题：核对 Agentic RAG 的控制循环、主动/多轮检索、证据与引用边界、组件评估，以及一个服务延迟回归例子所需的工程判断。目标读者为有基本编程经验、刚开始接触 Agent/RAG 的学习者；这里核验的是技术事实和可支撑的实践主张，不证明某种讲法对所有读者都有学习效果。

## 研究范围和检索方式

- 平台：arXiv 原始论文页/HTML、ACL Anthology 论文 PDF、LangChain/LangGraph 官方文档、Google SRE 官方教材、OWASP GenAI Security Project。
- 检索方式：按 RAG、agent retrieval、active retrieval、多跳检索、GraphRAG、Agentic RAG benchmark、canary release attribution、prompt injection 等主题搜索；直接打开论文与官方文档核对摘要、任务设置、方法段或工程建议。
- 时间边界：研究方法论文按已核对的具体版本记录；2026 年预印本可能继续修订。工程文档和 OWASP 页面按 2026-12-03 可见版本读取。
- 教学与实践材料：Google SRE 的 canary 工程章节提供发布对照与指标归因经验；LangGraph 教程提供“直接回答或调用检索器”的最小 Agentic RAG 编排示例。它们能支持所报告的做法和接口，不证明对所有团队或学习者普遍有效。

## 方法与机制

### RAG、ReAct 与主动检索

- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), NeurIPS 2020，arXiv v4 于 2021-04-12 修订。论文把参数化 seq2seq 模型与 Wikipedia 的非参数化 dense vector index 结合，检索段落提供生成时可用的外部知识。它支持 RAG 基本构成和该论文实验结论；它不是 Agentic RAG 的完整系统规范，也不能证明企业系统自动拥有权限、引用或删除一致性。
- Yao et al., [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629), ICLR camera-ready，arXiv v3 于 2023-03-10 修订。论文将推理轨迹与任务动作交错，并在问答/事实核验中使用 Wikipedia API 等外部来源。它支持“观察结果能改变后续动作”的循环理解；论文任务与结果不代表生产 Agent 的通用表现。
- Asai et al., [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511), 2023-10-17 arXiv v1。论文使用反思标记，让模型按需检索、评价检索段落并反思生成。摘要指出固定数量、无论是否需要都检索可能无助于生成。其性能结论只适用于所测模型、任务和基线。
- Jiang et al., [Active Retrieval Augmented Generation](https://arxiv.org/abs/2305.06983), EMNLP 2023，arXiv v2 于 2023-10-22 修订。FLARE 预测后续句子，在预测中出现低置信 token 时用该句触发检索并重生成；论文在四类长文本知识密集任务上测试。它提供“何时触发检索”的研究例子，不是线上系统的默认延迟/质量保证。
- Trivedi et al., [Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions](https://arxiv.org/abs/2212.10509), ACL 2023 camera-ready，arXiv v2 于 2023-06-23 修订。IRCoT 让中间推理影响下一次检索，并在 HotpotQA、2WikiMultiHopQA、MuSiQue、IIRC 等多跳问答数据上评估。可支持“多跳检索依赖已获得的中间事实”；指标不能直接迁移到服务诊断语料。
- Du et al., [A-RAG: Scaling Agentic Retrieval-Augmented Generation via Hierarchical Retrieval Interfaces](https://arxiv.org/abs/2602.03442), 2026-02-03 arXiv v1。方法暴露 keyword search、semantic search、chunk read 三类不同粒度工具，Agent 迭代选工具和阅读范围。论文报告其在多组开放域 QA benchmark 的表现；效果结论限于所测语料、任务和实现。它支持检索接口可供 Agent 选择的示例，不构成对所有语料使用分层工具必然更优的证据。

### GraphRAG 与 Agentic 控制的区别

- Edge et al., [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130), arXiv v2 于 2025-02-19 修订。论文用 LLM 从来源文本构建实体知识图，再预先生成关联实体社区摘要，回答全局 query-focused summarization 问题；摘要报告在约百万 token 数据规模的特定全局综合问题上，相比常规 RAG 提高答案 comprehensiveness 和 diversity。该结果限于论文构造的数据和任务。它支持 GraphRAG 是知识组织/检索结构，不等同于 Agent 控制循环。

## 工程实践与讲解来源

- LangChain/LangGraph, [Build a custom RAG agent with LangGraph](https://docs.langchain.com/oss/python/langgraph/agentic-rag), 官方 Python 教程，访问日期 2026-12-03。页面说明该 retrieval agent 可选择调用 vector store 或直接回答，并展示预处理/索引、retriever tool、state、nodes 与 conditional edges。该页是一个框架教程，不证明其默认方案满足生产权限、证据质量或成本门槛。
- Warner, Davidovič et al., [Canarying Releases](https://sre.google/workbook/canarying-releases/), Google SRE Workbook 官方章节，访问日期 2026-12-03。文中将 canary 定义为部分且限时部署，并通过 canary/control 评估是否继续 rollout；指出评估指标需要有代表性并能归因到被测改动，前后对比会受到时间、流量变化等混杂因素影响。其建议是发布评估方法，不是对某个具体事故的根因判断，也不保证实验组完全隔离。
- OpenAI, [Agents SDK Tools](https://openai.github.io/openai-agents-python/tools/) 和 [File Search](https://developers.openai.com/api/docs/guides/tools-file-search), 官方接口文档，访问日期 2026-12-03。用于核对工具类型和托管文件检索接口的产品边界；本章未据此声称某个 API 自动完成跨租户 ACL、引用蕴含判断或删除验证。

## 评估与安全边界

- Lin et al., [RAGCap-Bench: Benchmarking Capabilities of LLMs in Agentic Retrieval Augmented Generation Systems](https://aclanthology.org/2026.aacl-long.245/), AACL-IJCNLP 2026，ACL Anthology 页面与论文 PDF。论文把 Agentic RAG 中间能力划为 Planning、Evidence Extraction、Grounded Reasoning、Noise Robustness，并讨论这些能力与下游问答表现的关系。该基准帮助定位模型在其选择题任务中的错误类别；它不是系统级权限、延迟、成本或端到端安全验收。
- Schall et al., [Q2D-Web: A Large-Scale Benchmark for Retrieval in Agentic RAG Systems](https://arxiv.org/abs/2609.08887v2), arXiv v2 于 2026-09-28 修订。论文描述 1.9 亿网页语料、约 7 万个十种语言的 agentic queries，比较 13 个第一阶段 retrievers，并组合 Agent citations、production rankings 与 LLM 补充判断。编码成本设置将每份文档输入截为首 512 tokens；作者指出平均文档约 3.3k tokens，且不宣称 512-token 结果无偏代表全文效果。因此它主要支持第一阶段检索器比较，不能替代对全文阅读、claim 支持、引用、ACL 和端到端答案的评估。
- OWASP GenAI Security Project, [2025 Top 10 Risk & Mitigations for LLMs and Gen AI Apps](https://genai.owasp.org/llm-top-10/), 2025 页面，访问日期 2026-12-03。页面把 Prompt Injection、Sensitive Information Disclosure、Vector and Embedding Weaknesses 等列为风险类别。这是风险目录；不能据其名称推断某个过滤器足以缓解实际威胁。

## 未验证边界

- 本章的 checkout 延迟回归数字、发布 ID、区域、请求量、缓存命中率、trace 结果和 canary/control 结果都是教学合成数据，不来自实际生产事故、实验或论文。它们用于展示查询顺序和证据层级，不支持任何性能收益结论。
- 本轮未复现论文实验、未运行框架教程、未部署 canary，也未在真实服务数据上验证指标。
- 任何“因果”“可归因”结论仍取决于请求构成、共享缓存/后端、观测窗口、样本量、版本映射和监控口径；没有目标系统的原始记录与实验结果时，应保留为条件化判断。
