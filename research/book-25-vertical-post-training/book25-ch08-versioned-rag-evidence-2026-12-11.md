# 第八章版本化 RAG 与同模型对照：外部证据

研究与来源复核日期：2026-12-11。研究问题：检索增强生成、BM25 与 chat-template 推理接口各自能支持哪些工程事实，哪些项目结论仍须在本地数据和用户容器上单独验证。本记录只存外部知识、来源与证据边界；第八章重组、合成资产、代码交付状态和后续决定见 `progress/book-25-vertical-post-training/book-25-project-start-2026-12-03.md`。

## 检索增强生成的架构与来源边界

- **来源：** Patrick Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,” NeurIPS 2020，[会议论文摘要页](https://papers.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)及[论文 PDF](https://papers.neurips.cc/paper_files/paper/2020/file/6b493230205f780e1bc26945df7481e5-Paper.pdf)。
- **阅读位置：** 摘要、RAG 架构描述与讨论部分。
- **来源支持：** 论文把预训练生成模型的参数记忆与显式非参数记忆结合；其具体实现使用 Wikipedia 的 dense vector index 和预训练神经检索器。论文指出事实溯源与知识更新是知识密集型生成的相关问题。
- **边界：** 该论文所报任务、模型、检索器和索引不等同于普通应用里的任意“RAG”管线。它不支持对本地 BM25、中文客服检索或具体模型效果作保证。

## BM25 参数与排序行为

- **来源：** Apache Lucene 10.1.0 API，[BM25Similarity](https://lucene.apache.org/core/10_1_0/core/org/apache/lucene/search/similarities/BM25Similarity.html)，版本化官方 API 文档。
- **阅读位置：** 类说明、构造器默认值、`idf` 和参数说明。
- **来源支持：** 文档给出的默认值为 `k1=1.2`、`b=0.75`；IDF 实现为 `log(1 + (N - df + 0.5)/(df + 0.5))`。文档说明 `k1` 控制词频饱和，`b` 控制文档长度对词频归一化的影响。
- **边界：** 本地脚本用透明 Python 代码实现一个 BM25 变体，并采用中文字符双字串、拉丁词的简易词项化。与 Lucene 的参数默认值一致，不表示它复现 Lucene 所有分析器或打分细节；该文档也不证明双字串词项或当前参数适合中文客服知识检索。

## 固定生成接口与 chat template

- **来源：** Hugging Face Transformers 官方 [Chat templates 文档](https://huggingface.co/docs/transformers/main/chat_templating)，访问日期 2026-12-11；官方 [Qwen2.5-0.5B-Instruct 模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)，访问日期 2026-12-11。
- **阅读位置：** `apply_chat_template`、生成提示与 `AutoTokenizer`/`AutoModelForCausalLM` 示例。
- **来源支持：** 官方文档说明对话应按模型 chat template 格式化，并展示以 `add_generation_prompt=True` 形成待生成的 assistant 消息前缀；Qwen 模型卡给出 Transformers 本地加载和 `generate` 的用法。
- **边界：** 文档示例不验证某个锁定 revision 在本地容器中的下载、tokenizer 输出、精度、GPU 可见性或生成质量。项目使用的模型 commit 与包版本须由运行 manifest 单独记录。

## 把检索质量和回答质量分开检查

- **来源：** Microsoft Azure Architecture Center，[RAG Information-Retrieval Phase](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-information-retrieval)与[LLM End-to-End Evaluation Phase](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-llm-evaluation-phase)，访问日期 2026-12-11。
- **阅读位置：** 检索结果评估、正/负查询与回答 groundedness、completeness、utilization、relevancy、correctness 说明。
- **来源支持：** 该工程指南把搜索结果与生成回答拆成不同阶段；检索指标举例包括 Precision@K、Recall@K、MRR，并建议加入目录不应回答的负例；端到端回答可按 grounding、完整性、相关性和正确性等用途不同的维度观察。
- **边界：** 这是厂商架构指南，不是独立效果研究，也没有给所有客服任务的通用阈值。需要有经审核的 query-document 相关性标注或参考断言；当前合成挑战尚未获批，不能据其自动评分或声明模型效果。

## 参数记忆与检索上下文的受控观察

- **来源：** Mehrdad Farahani and Richard Johansson, “Deciphering the Interplay of Parametric and Non-parametric Memory in Retrieval-augmented Language Models,” EMNLP 2024，[ACL Anthology](https://aclanthology.org/2024.emnlp-main.943/)。
- **阅读位置：** ACL Anthology 论文摘要与实验范围。
- **来源支持：** 作者在 Atlas 设置中使用因果中介分析与受控实验研究参数知识和检索上下文；摘要报告，在模型可利用两者的情形下，Atlas 更依赖检索上下文。
- **边界：** 该结果绑定 Atlas 架构、论文任务和实验条件，不推出 Qwen2.5-0.5B-Instruct 会遵从检索片段，也不推出增加 RAG 必然降低幻觉或改善企业客服表现。

## 2026-12-21 补充：BM25 排名分数与目录外问题

- **来源：** Apache Lucene 10.1.0 [BM25Similarity API](https://lucene.apache.org/core/10_1_0/core/org/apache/lucene/search/similarities/BM25Similarity.html) 与 [search scoring 概览](https://lucene.apache.org/core/10_1_0/core/org/apache/lucene/search/package-summary.html)。
- **来源支持：** `Similarity` 为查询匹配到的文档计算排序分数；BM25 使用词频、逆文档频率和长度归一化等统计项。评分本身回答“匹配文档之间怎样排序”，不是用户问题是否在目录内的专门分类器。
- **推论与边界：** BM25 原始分数不能直接解释为答案可回答概率，也没有脱离当前索引、tokenizer 和 query 分布的通用拒绝阈值。项目的 CJK bigram/拉丁词实现不是 Lucene 10.1.0 的完整复现；是否用绝对阈值、相对差值或另一个 unknown detector，必须先有经审核的 answerable/out-of-catalog 标注集，再单独校准和复核。
- **检索记录：** 2026-12-21 UTC，Lucene 官方版本化 API；核对 `BM25Similarity` 的 IDF/参数说明，以及 `org.apache.lucene.search` 对 query matching 与 Similarity scoring 的职责说明。

## 2026-12-21 补充：query-document 相关性标注作为检索评估输入

- **来源：** Microsoft Foundry 官方文档，[RAG evaluators](https://learn.microsoft.com/en-us/azure/foundry/concepts/evaluation-evaluators/rag-evaluators)，访问日期 2026-12-21。
- **阅读位置：** “Document retrieval” 及其 `retrieval_ground_truth` 示例、groundedness 与 document retrieval evaluator 的说明。
- **来源支持：** 文档检索 evaluator 的输入含逐 query 的文档相关性 ground-truth labels，并据此报告检索指标；文档把它与回答 groundedness evaluator 分开，还给出 `holes` 用来计未提供 query relevance judgment 的文档。例子采用带文档 ID 的标签，但本项目在审核完成前将来源 ID 和预期标签隔离在操作者 key 中。
- **边界：** 这是 Azure Foundry evaluator 的接口和指标说明，不证明其量表、默认阈值或组合指标适合本项目。项目当前构造的是人工审核包，不是该 evaluator 的输入文件；审核状态、标注一致性和后续度量合同仍需另行确认。
- **检索记录：** 2026-12-21 UTC，Microsoft Learn 官方文档；核对检索标签样例、检索指标与 groundedness 分工及缺少标签的 `holes` 说明。

## 2026-12-21 补充：依据 retrieval-only 错例重组检索评估范围

**研究问题：** 第八章 v0.2 retrieval-only 结果已出现否定词误召回、复合意图的额外候选、目录外高词面命中和英文 query 对中文知识目录只有数字/日期词面重叠。需要确定当前材料应怎样区分排序、可回答性、检索门槛和回答生成，避免把准备性观察写成正式指标。

- **Microsoft Azure Architecture Center，检索阶段工程指南：** [RAG Information-Retrieval Phase](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-information-retrieval)，访问 2026-12-21。该指南将测试 query/文档信息与 search evaluation 联系起来，列出 Precision@K、Recall@K、MRR，并要求覆盖 positive 与 negative examples；对 relevance threshold 的建议是用测试数据实证校准。它还把 reranker 的相关性收益与延迟成本并列考虑。这里用其工作流帮助组织项目，而不把厂商建议当成独立效果证明或通用阈值。
- **Microsoft Foundry，过程与系统评估：** [RAG evaluators](https://learn.microsoft.com/en-us/azure/foundry/concepts/evaluation-evaluators/rag-evaluators)，访问 2026-12-21。官方把需要 query relevance ground truth 的 Document Retrieval evaluator、无 qrels 时用 judge 评估 retrieved context 的 Retrieval evaluator，与生成回答的 Groundedness、Relevance、Response Completeness evaluator 分开。这支持先审 query-document labels 和 query answerability，再分别检查生成质量；接口分类不等于本项目必须采用其 judge 或 metric。
- **Weaviate 工程博客的组织方式：** [An Overview on RAG Evaluation](https://weaviate.io/blog/rag-evaluation)，2023-11-21，阅读其 indexing/retrieval/generation 分层、检索与生成指标、实验配置跟踪及质量/延迟/成本取舍。它是向量数据库供应商文章，用作工程工作流的组织参考；其对具体产品 knob 的推荐不外推到本项目。
- **多语言检索范围：** Zhang et al., [MIRACL: A Multilingual Retrieval Dataset Covering 18 Diverse Languages](https://aclanthology.org/2023.tacl-1.63/), TACL 2023。论文定义的是 query 与 corpus 同语言的 monolingual retrieval，且相关性标注由对应语言母语标注者完成。因此 MIRACL 的多语言覆盖不能直接验证本项目英语 query 对中文客服知识的 cross-lingual retrieval；这一切片必须用本项目自有、经语言审核的 query-document labels。Thakur et al., [“Knowing When You Don’t Know”: A Multilingual Relevance Assessment Dataset for Robust RAG](https://aclanthology.org/2024.findings-emnlp.730/), Findings EMNLP 2024，将存在相关片段与只有不相关片段的输入分开，并分别报告在不相关上下文下的 hallucination 和在相关上下文下识别错误。这可作为 challenge/evaluation 设计入口，不是本项目的现成指标或可直接套用数据。
- **原始 RAG 与本地 baseline 的边界：** Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://papers.nips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html), NeurIPS 2020，论文 RAG 架构结合参数记忆与由神经检索器访问的 Wikipedia dense vector index。此来源帮助区分本地 BM25 teaching baseline 与论文模型；不支持把当前 BM25 runner 称为原始 RAG 复现。

**采纳边界：** 当前 v0.2 只有26条合成待审 query，不能建立正式 qrels、切 calibration/holdout 或拟合拒答 threshold。接下来的章内结构应先组织固定 baseline、错例驱动样本扩充、人工 relevance/answerability、retrieval admission 与替代检索方案、独立回答质量与成本评估。只有 qrels 和语言审核可用后才比较 hybrid/dense/translation/reranking；当前 cross-lingual 数字词重叠不是语义检索证据。所有上述来源不消除本项目缺少人工标签和用户目标容器模型回答的限制。
