# 第八章：领域知识适配实战——客服语料 DAPT 与版本化 RAG

本章从项目现有语料是否值得用于继续预训练开始，围绕模型缺领域文本分布、缺任务行为还是缺可版本追溯知识，依次组织 DAPT 运行、SFT/RAG 边界判断和受控检索对照。读者会从固定版 ABCD 构造去词汇化语料并运行小型因果语言模型继续预训练，同时以明确标记的多知识族、多版本合成资料，建立日期过滤、BM25 排序、检索相关性盲审及同模型无检索/RAG 对照。DAPT tokenizer-only profile 与 RAG retrieval-only 预检已有本机运行证据，训练、标签审核和回答生成仍待完成；后续是否拆并或新增章节，按真实审核、运行、方案比较和复核结果再决定。

## 8.1 三种路线改的不是同一件事

用客服项目里的术语熟悉度、下一步行为和带版本知识三个缺口区分 CPT/DAPT、SFT 与 RAG。CPT/DAPT 用无标签领域文本继续优化 next-token 目标，主要调整模型的领域语言分布；SFT 用审核过的输入—目标行为教会模型完成具体任务；RAG 在推理时检索外部知识并把结果放入上下文，重点是知识更新、来源追溯和减少参数内事实维护。三者可能串联，但实验起点、数据、目标和结果口径不同，不能直接用一个 loss 排名。

## 8.2 从 ABCD 中只提取可用的无监督文本

复用固定 commit 的 `delexed` 字段，只选 `customer` 与 `agent` 的自然语言 `text`，并保留角色边界；过滤 `action` 事件，不读取 `targets`、`scenario`、flow/subflow 或原始个人值。项目 manifest 已有 train/dev/test 对话和轮次数、源文件 hash 与许可范围说明，首轮仅用 train 建训练语料、dev 建语言模型验证语料、完全不请求 test。原始语料许可的资产覆盖范围仍未由上游 README 说清，因此只在个人环境本地处理，不提交派生对话。明确这批对话适合观察客服语言/话术分布，不足以证明模型掌握未见政策、复杂决策或企业级客服知识。

## 8.3 建立可复查的数据与评估隔离

说明对话级样本而非轮次级随机切分如何保持 train/dev 源 split，如何用固定源版本、数据 hash、角色过滤、逐对话稳定 ID、空文本和精确重复计数形成语料 manifest；共享话术使 dev loss 只能作开发指标。另把第七章原有单一物流知识族扩展为四个显式虚构 family、八个带有效期的规则文档和 14 条初始检索挑战；根据首轮候选噪声追加12条，当前 v0.2 共26条，覆盖版本切换、否定词、多意图、目录外高词面命中、缺失时点及跨语言查询。知识文档和挑战金标仍为 pending_review，训练/评估门关闭，不进入 DAPT 语料。

## 8.4 运行受控的小规模 DAPT

以可迁移的脚本从已确认 revision 的 Base causal LM 启动训练，记录 tokenizer、block size、跨对话 EOS 边界、batch/累积步数、学习率、精度、gradient checkpointing、checkpoint 与随机种子。清楚解释 causal LM 的输入 token、下一 token 监督、DataCollator 与模型内部 shift；这里对输入的 customer 与 agent 文本都计算语言模型损失，不启用 SFT 的 assistant-only mask。先跑短 smoke run 发现数据、依赖、显存问题，再从同一原始 Base revision 启动独立主实验；避免把 smoke checkpoint 偷渡为主实验起点。代码和命令支持用户在容器或异机执行，本章不预写未运行的 GPU、时长和效果结论。

## 8.5 用语言模型指标之外的证据验收

同 tokenizer、block size 与 held-out 语料，对 Base 与 DAPT checkpoint 记录 validation loss/perplexity；再用独立、已审核的客服行为集评估任务正确性、结构合法率、角色和安全行为，并用通用能力/良性请求集检查遗忘、过度拒答和格式回退。低验证损失只说明模型更好地续写这批领域文本，不能推出能遵守规则或做出正确建议。当前 DAPT 代码先交付可复现的语言模型验证；任务挑战的分数门在数据审核完成且有相同 prompt/评估器后才打开。报告必须把模型/数据 revision、样本数、运行环境、资源、基线、切片和人工复核写全。

## 8.6 决定知识进入权重、检索还是行为监督

从更新频率、来源要求和任务缺口判断稳定术语/表达是否值得 DAPT、易变可追溯事实是否进入 RAG/结构化查询、输出行为是否要靠 SFT/偏好监督；区分 Base→DAPT→SFT 与 Instruct→RAG 的不同起点，不把不同链路的终点分数包装为单方法胜负。该节根据现有项目资产明确每个路线待回答的工程问题，并把后续可比较的知识版本、行为结果、引用与更新成本留作用户容器实际运行后的复审项。

## 8.7 将虚构规则整理为带有效期的可检索文档

围绕四个知识族和八个短规则文档，组织 document ID、family、version、`valid_from`、`valid_until`、适用范围、来源状态及审核资格；说明为何短规则按一条一文档保留，而不虚构通用 chunking 方案。明确半开时间区间、失效日期端点和缺少决策日期时的拒绝路由；规则版本先做时间过滤再排序，挑战标签中的预期来源不传给检索器。合成阈值只为演示边界，不是行业默认值。真实项目接入前还需另外审核文档权威性、重复冲突、访问控制与来源删除，不由此最小脚手架解决。

## 8.8 用检索错例、人工相关性标签与配对回答建立 RAG 评估闭环

本节以首轮 BM25 retrieval-only 运行暴露的版本边界、否定词噪声、复合意图额外候选、目录外高词面命中和英语 query 词面交集过弱为依据，组织从受控检索基线到回答评估的连续工作。BM25 只给候选文档排序；query answerability、逐文档相关性、检索准入和最终回答质量是不同问题。多语言检索要明确 query 与 corpus 的语言关系；MIRACL 主要支持同语言 query/corpus 的 monolingual retrieval 评测，不能替代本项目 English-to-Chinese 的 cross-lingual labels。所有目前的预期来源和安全/知识断言仍待审核，不能据此宣布阈值或系统效果。

### 8.8.1 固定版本过滤与词法检索基线

以固定的 Qwen2.5-0.5B-Instruct revision 和同一知识目录建立 BM25 对照；固定 query、top-k 与检索参数，先检查日期有效过滤、候选版本与 `no_retrieval`/`bm25_rag` 配对输入。说明本地 CJK bigram/拉丁词 BM25 的排序作用、k1/b 与限制，并区分 retrieval-only 预检、原始 RAG 论文的 dense neural retriever 和完整 RAG answer generation。检索准备路径不加载模型、不生成回答、不把 `pending_review` 的预期文档当成 gold。

### 8.8.2 由真实检索错例扩充挑战集

沿用可追溯 challenge family 和关闭资格门，按实际候选错误增加临界生效日版本对照、否定词/主题词冲突、多意图召回、目录外高词面重合、缺少时点及 cross-lingual query 切片。扩充后的每条样本保留输入语言、意图、知识版本、构造路线和审核状态；top-1 与待审预期来源一致只作为待审现象，不计作 recall。错误分析用于选择下一批难例，不把检索结果反写为自动标签。

### 8.8.3 盲审 query-document 相关性与 query 可回答性

在算检索指标或校准阈值前，由人工分别判断 query 在目录内是否有可支持答案，以及每个候选文档与 query 的相关性和版本适用性；缺少标注的 candidate 作为 audit gap，而非负例。说明 reviewer/private label 分离、双人分歧处理、版本绑定与 qrels 的准入条件。Microsoft Foundry 文档检索 evaluator 要求 query relevance ground truth，且把 document retrieval 与回答 groundedness 分开；这只是 workflow 参照，不构成本项目 metric/threshold 授权。

### 8.8.4 校准检索准入并比较替代检索方案

使用经审核且按 challenge family 切分的 positive/negative 和 answerability 样本，对照固定 top-k、基于验证集选择的 relevance gate 与 unknown/out-of-catalog 检测，并分别报告 Precision@K、Recall@K、MRR、版本错误、误检与拒答/升级负担。BM25 分数不是概率，cross-encoder/reranker 分数亦需按任务校准；质量和延迟/资源一起比较。dense、hybrid、query translation 或 reranking 只在 labels 支持可解释对照后进入候选，语言切片单独报告。MIRACL 的 monolingual 设定和 NoMIRACL 对 relevant/non-relevant context 的区分可帮助界定挑战类型，但论文集合与模型结果不替代本地业务 qrels。

### 8.8.5 单独评估配对生成回答与证据支持

固定同一 Instruct checkpoint、输入、模板、解码和预算，配对比较 no-retrieval 与 RAG，评估答案相关性、事实与来源支持、正确版本引用、缺证据时的澄清/弃答及资源开销。将检索错误与生成阶段未使用/误解证据分开归因；与 DAPT 的文本拟合指标也分开。回答评估通过后再讨论主线保留、淘汰或扩大方案；是否另拆 RAG 章节仍按实际标注工作量、替代方案运行和错误复盘决定。
