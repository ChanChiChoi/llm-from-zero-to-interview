# 第十一册第五章：RAG 系统结构研究证据

研究日期：2026-12-01
范围：系统设计面试中的 RAG 生命周期、在线检索与证据链、授权边界、固定式与 agentic retrieval 的结构差异，以及相关课程/教材的组织方式。本文记录外部知识与证据边界，不记录章节审阅过程或最终目录决定。

## 检索记录

- 平台：Web 搜索、Microsoft Learn、NeurIPS Proceedings、ACL Anthology、KAUST 课程主页及课程材料、System Design Academy。
- 检索词包括：`RAG system architecture production document ingestion versioning permissions evaluation official documentation access control`、`RAG lifecycle architecture permission filtered retrieval citations official documentation`、`RAG systems design course lecture notes retrieval augmented generation architecture ingestion retrieval evaluation`、`retrieval augmented generation access control document level permissions RAG architecture paper`、`university course lecture notes production RAG retrieval augmented generation architecture evaluation`、`site:fullstackdeeplearning.com RAG lecture retrieval augmented generation course`、`site:sands.kaust.edu.sa CS394E 2026 RAG lecture`。
- 来源筛选：用官方文档核对产品和流程事实，用同行评审论文核对权限建模和实验范围，并查看近期课程作业、课程讲义及系统设计教学样章以发现知识组织方式。课程及教材页面只支持其实际安排，不作为通用效果证据。

## 系统结构材料

### 固定流水线与 agentic retrieval

- **Microsoft Learn，RAG and Generative AI - Foundry IQ (Azure AI Search)**：[官方文档](https://learn.microsoft.com/en-us/azure/search/retrieval-augmented-generation-overview)，页面标注最后更新 2026-11-17；访问日期 2026-12-01。
- **阅读位置：**“The challenges of RAG”“Classic RAG pattern”“Modern RAG with agentic retrieval”“Content preparation for RAG”“Choose between agentic retrieval and classic RAG”。
- **来源支持：**文档把经典模式描述为应用发出单次检索并另行编排 LLM 交接，可使用 hybrid search、semantic ranking、结果限制及 security trimming；其 agentic retrieval 产品则由 LLM 做查询规划、拆分并行子查询、跨 knowledge sources 检索、返回含引用/执行信息的结构化结果。文档将复杂会话、多源和查询分解列为 agentic retrieval 的适用问题，并把单次简单搜索、速度和较低复杂度列为经典模式的适用条件。页面声明 REST API `2026-10-01` 的 planning 与 answer synthesis 为 generally available，其他能力仍有 preview 状态。
- **边界：**这是 Microsoft 对 Foundry IQ/Azure AI Search 产品的当前说明；可证明该产品页面披露的结构、功能和版本状态，不证明 agentic retrieval 对所有系统更优，也不能将厂商关于推荐方案或质量的措辞外推为行业结论。

- **Microsoft Azure Architecture Center，Develop an agentic RAG solution**：[架构指南](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-agentic)，页面标注最后更新 2026-06-30；访问日期 2026-12-01。
- **阅读位置：**标准固定 pipeline 与 agentic reasoning loop 的架构对照、使用条件、tool schema、loop 限制与设计考虑。
- **来源支持：**指南区分固定的 query → search → context → LLM 流程与把 retrieval 暴露为 tool 后进行规划、结果评估和迭代的循环。它列出多步问题、运行时数据源选择和 query decomposition 等使用情形，并强调 reasoning step 会带来模型调用、token、延迟、成本、循环失控与安全面；建议对迭代和预算设置限制、测量每次请求的调用与端到端开销。
- **边界：**属于 Azure 架构建议，具体的 5–10 次迭代示例及延迟区间是指南中的实践建议/说明，不是跨产品基准。它足以支持区分两类控制流和需要评估的成本维度，不证明 agentic 是经典 RAG 的普遍继任者。

### 授权检索边界

- **Bargav Jayaraman 等，Permissioned LLMs: Enforcing Access Control in Large Language Models**：[NeurIPS 2025 主会论文页](https://papers.nips.cc/paper_files/paper/2025/hash/754612bde73a8b65ad8743f1f6d8ddf6-Abstract-Conference.html)；配套论文附录：[PDF](https://proceedings.neurips.cc/paper_files/paper/2025/file/754612bde73a8b65ad8743f1f6d8ddf6-Paper-Conference.pdf)；访问日期 2026-12-01。
- **阅读位置：**附录 A “Formalizing Access Control for Retrieval Augmented Generation”；论文页的摘要、会议及作者信息。
- **来源支持：**论文主要研究 permissioned LLM；附录把 permissioned RAG 定义为 retriever 在外层系统认证用户、映射其可访问安全域后，仅从对应 domain collection 取上下文，并提出 response relevance/access advantage 的评估抽象。身份认证及授权域映射由 enclosing system 负责，用户不可任意改写其可访问域。
- **边界：**不能把它描述成一篇只研究 RAG retrieval filtering 的论文；其主要实验和机制集中在 fine-tuned permissioned LLM。RAG 部分提供形式化抽象及评估概念，不能单独证明特定过滤实现的生产安全性。

- **Rohith Namboothiri，Authorization-First Retrieval: Enforcing Least Privilege in Multi-Agent RAG Systems**：[ACL Anthology 论文 PDF](https://aclanthology.org/2026.trustnlp-main.15.pdf)，发表于 TrustNLP 2026 workshop，pp. 256–271；访问日期 2026-12-01。
- **阅读位置：**摘要、引言中的 pipeline-ordering 主张、经验评估范围说明。
- **来源支持：**作者把“先按授权定义候选集合，再让 learned component 接触检索内容”作为 authorization-first retrieval 不变量；论文在受控语料（247 个 chunks、232 份文档、431 条 base queries、12 个角色和 9 个 domain）中报告 retrieve-then-filter 的上下文暴露结果，并报告其 AFR 方案在构造上避免该结构性暴露。作者也明确经验评估集中于单 agent pipeline，多 agent 组合保证主要为理论论证。
- **边界：**论文的 86.1% 结果绑定其受控语料、查询、角色、被测模型和管线，不是生产泄露率；作者为独立研究者，论文是专题 workshop 论文。可作为“授权要在哪个处理阶段生效、结构暴露与最终回答泄露需分别测量”的研究线索，不应写成对所有 RAG 系统的安全保证。

## 课程与系统设计组织样本

- **KAUST CS 394E, Fall 2026：**课程主页与[课程简介](https://sands.kaust.edu.sa/classes/CS394E/F26/)、[RAG at Scale lecture slides](https://sands.kaust.edu.sa/classes/CS394E/F26/files/slides/10-rag-at-scale-and-multi-agent.pdf)、[Implementation Assignment 3](https://sands.kaust.edu.sa/classes/CS394E/F26/files/assignments/03-rag/instructions.pdf)；访问日期 2026-12-01。该研究型研究生课程先以 offline index-build 和 online query-answer 两条路径概览系统，再分别讨论 chunking、embedding、ANN、hybrid retrieval/rerank、长上下文与是否检索；作业要求搭建 FAISS 文档链路、加入 query router，并对 chunk size、overlap、top-k、threshold 作小型参数研究。作业将可回答和不可回答问题各半，并单独观察正确回答与正确 abstention 的权衡。可据此理解一种“结构总览—瓶颈/方法—可测量实验”的课程安排；它不证明该顺序对所有读者最优，作业小样本不能代表生产评估。

- **System Design Academy, Design a RAG System at Scale**：[capstone lesson](https://www.systemdesign.academy/courses/capstone/lessons/capstone/design-rag-system)；访问日期 2026-12-01。页面用 requirements 开题，区分 ingestion 与 query pipelines，逐步覆盖 parsing、chunking、embedding/index、retrieval、reranking、context/generation、cache/evaluation，并以 design review 收束。其规模、延迟、召回、时效及成本数字是该教学题给定的设计输入；页面没有为这些数字提供跨产品测量依据。它可作为 system-design interview 题型的组织样本，不能作为行业 SLA 或普遍架构标准。

## 可供结构设计参考的知识关系

外部材料共同呈现了几个需要连起来解释的系统关系：

1. 文档侧的解析、分块、向量化和索引发布决定在线检索实际可见的内容；来源更新、索引版本与删除/刷新状态决定答案的新鲜度。
2. 在线路径要把用户身份与允许的数据域带入召回/上下文交接；候选召回质量、越权暴露和最终答案是否泄露是不同指标，需分别观察。
3. 检索到的材料要经过候选融合/重排、上下文预算与来源定位，才能支撑带范围的回答、引用或 abstention；端到端错误需要回溯到索引、检索、上下文或生成阶段。
4. 固定查询链和 agentic 查询循环解决的问题不同。多源、多步查询可能需要规划与迭代，但也增加每个请求的调用数、token、延迟、成本、权限传播与故障恢复工作。

这些关系是跨来源归纳出的研究地图，不是已证实对任意生产系统都适用的唯一架构；具体方法、版本和容量需根据目标数据、查询与安全政策验证。

## 本次正文写作补充核对

访问日期：2026-12-01。核对重点：RAG hybrid search RRF official documentation、vector query prefilter postfilter official documentation、OWASP LLM01 prompt injection retrieved external content、ARES RAG evaluation dimensions paper、RAGTruth hallucination corpus ACL Anthology。

- **Microsoft Learn，Hybrid search overview**：[官方文档](https://learn.microsoft.com/en-us/azure/search/hybrid-search-overview)。页面说明 Azure AI Search 的一次 hybrid query 可并行运行全文检索与向量检索，并用 Reciprocal Rank Fusion 合并结果。用于支持“语义和关键词召回可并行、结果按名次融合”的产品实现例子；不证明此组合在每个语料或端到端答案任务中一定更优。
- **Microsoft Learn，Vector query filters**：[官方文档](https://learn.microsoft.com/en-us/azure/search/vector-search-filters)。页面区分 prefilter、postfilter 和 strict postfilter（页面标记为 preview）。用于支持“过滤阶段是明确的检索设计选择，产品接口存在不同模式”；模式名、可用性和性能行为属于 Azure 产品当前实现，迁移到其他索引前需要重新确认。
- **OWASP GenAI Security Project，LLM01:2025 Prompt Injection**：[风险说明](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)。页面说明外部网站或文件可构成间接注入来源，并明确 RAG 不会完全消除 prompt injection 风险。用于支持“检索到的文档仍应视为不可信输入，工具授权和输出控制需由外层系统承担”；不代表某一组提示词或防护能提供完整安全保证。
- **Jon Saad-Falcon 等，ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems**：[arXiv 论文页](https://arxiv.org/abs/2311.09476)。摘要列出 context relevance、answer faithfulness、answer relevance，并介绍轻量 judge 与少量人工标注校准的方案；论文报告绑定其 KILT、SuperGLUE、AIS 任务和实验设置，不能当作企业域通用精度保证。
- **Cheng Niu 等，RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models**：[ACL Anthology](https://aclanthology.org/2024.acl-long.585/)。论文提供 RAG 回答幻觉相关语料与细粒度标注，可作为设计答案片段核查的材料；数据集任务、模型和标注范围不等于实际生产系统的幻觉率。

本轮将上述来源用于正文中的混合检索、过滤顺序、提示注入和 RAG 分层评估说明。所有平台文档只支持相应产品的行为；论文和语料只支持其研究设置内的方法与观察，容量、阈值、权限策略和安全目标仍需在实际项目中测量。
