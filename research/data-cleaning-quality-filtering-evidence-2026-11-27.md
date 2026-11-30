# 数据清洗、质量过滤与风险分流证据

检索日期：2026-11-27

## 研究问题与入口

核对预训练语料质量评分的目标依赖性、多语言阈值迁移、规则/模型/人工审计的工程分工、风险过滤的误报漏报，以及小模型消融能支持到什么结论。检索词包括 `classifier-based quality filtering reference set pretraining`、`multilingual quality filtering JQL EMNLP 2025`、`pretraining toxicity quality filter tradeoff`、`Dolma toolkit tagging filter pipeline`、`Presidio false positives false negatives`。

## 研究与工程来源

| 来源 | 本轮核验的内容 | 可支持的判断 | 证据边界 |
| --- | --- | --- | --- |
| [Removing Noise, not Finding Gold v4](https://arxiv.org/html/2510.00866v4)，arXiv，2026-06-24 版本 | CQF 用小型高质量参考集和候选语料训练二分类器并按分数选择；论文分析了参考集依赖、候选集对照和小规模 proxy 实验，主要 RedPajama CQF 比较使用 350M 模型，其他规模用于质量轴分析 | 质量分是相对于参考集、候选分布和训练/评测目标形成的排序信号；论文实验提示可在较小模型上预估特定数据条件的效果 | 结果绑定论文语料、模型、预算和任务；不能推出绝对分数是通用质量尺度，也不能保证小模型排序在目标大模型中完全保序。 |
| [Judging Quality Across Languages (JQL)](https://aclanthology.org/2025.emnlp-main.449/)，EMNLP 2025 | 官方摘要说明以 LLM 标注为起点，训练基于预训练多语言表示的轻量标注器，并报告 35 种语言上的实验 | 可借鉴“人工/LLM 标签先校验，再蒸馏成便宜评分器”的工程路径；分语言审计仍是必要步骤 | 35 种语言的论文覆盖不表示每种语言都进行同规模预训练消融，也不自动保证各语种分数尺度相同。 |
| [Toward Cross-Lingual Quality Classifiers v1](https://arxiv.org/abs/2604.20549v1)，arXiv，2026-04-22 | 摘要报告跨语言池化、Q3 与留存率调参；1B 模型、103B token 设置中，部分聚合/排序结果改善，同时注明规模本身不保证稳定 | 高资源语种可作为低资源筛选器的候选监督来源，但需检查切片排序、阈值和复现实验 | 这是特定语料、语言和训练设置中的预印本/工作坊论文；单次和有限切片结果不保证跨语言稳定收益。 |
| [Adapting English Quality Classifiers for Multilingual Selection v1](https://arxiv.org/abs/2610.11585v1)，arXiv，2026-10-08 | 摘要报告把英语分类器经翻译标签迁移或多语言表示训练到多语种，并在 1B、3B、8B 配置中比较已有基线 | 可作为低资源语言的候选评分路线；跨语种使用时仍需校准任务标签和分数分布 | 摘要结论来自论文列出的模型和基准，不构成所有语种的通用绝对阈值；本次没有检查其独立复现。 |
| [Meta-rater](https://aclanthology.org/2025.acl-long.533/)，ACL 2025 | 官方摘要提出专业性、可读性、推理性和整洁度等多个评分维度，并用 proxy 模型预测验证损失来学习组合权重 | 可以把多维标签作为可实验比较的输入，用目标任务衡量它们是否有用 | 作者所报收益绑定其数据、proxy 目标、规模和评测；分数维度及权重不是普适质量定义。 |
| [QuaDMix v2](https://arxiv.org/abs/2504.16511)，arXiv，2025-04-26 | 摘要提出在固定训练配额下联合考虑样本质量与其对整体数据多样性的补充，并以小模型模拟和 LightGBM 搜索参数 | 可用来说明质量分阈值与数据配比会相互影响，实际项目应把两种决定分开对照 | 论文是预印本，结果不等于某个领域比例或阈值可直接复制。 |
| [A Pretrainer’s Guide to Training Data](https://aclanthology.org/2024.naacl-long.179/)，NAACL 2024 | 正式论文摘要报告 28 个从头训练的 1.5B 模型，并发现作者设置中质量/毒性过滤对标准 benchmark 与有毒生成风险存在权衡 | 过滤目标可能改变能力和风险，需要按目标任务与负对照验证 | 结论绑定作者采用的语料、过滤器、模型和评测，不测量所有生产安全行为。 |
| [Ai2 Dolma 语料工程说明](https://allenai.org/blog/dolma-3-trillion-tokens-open-llm-corpus-9a0ff4b8da64)，作者团队博客 | 作者描述规则与模型质量过滤、段落过滤及来源处理选择；说明部分决定基于其评测和研究目标 | 真实语料工程需要记录为何筛选、哪些任务可测、不同需求之间如何取舍 | 这是 Dolma 团队对自家语料的实践记录，不证明通用最优策略。 |
| [Dolma Toolkit 当前官方文档](https://docs.allenai.org/training_data/dolma/index.html)，本轮检索 | 文档把处理概括为 tagging、可选去重、mix/filter、tokenization，并区分原始 Dolma 与 Dolma 3 | 标签生成与按标签筛选可以拆开，便于版本比较和回放 | 当前 toolkit 文档不是原始 Dolma 论文实现的同版本复刻；流程顺序是工具用法示例，不是所有管线的硬性顺序。 |
| [NVIDIA NeMo Curator 文本数据处理说明](https://developer.nvidia.com/blog/mastering-llm-techniques-data-preprocessing/)，技术博客 | 说明其参考流程包含预清理、启发式过滤、去重、模型质量筛选/PII 处理和最终 blending | 支持组件化过滤作为一种实际工程组织方法 | 属于厂商工具的流程说明，不证明该顺序或工具在所有目标上最优。 |
| [Presidio FAQ](https://presidio.dataprivacystack.org/faq/)，官方工具文档 | 明确识别器会有 false positive 和 false negative，并建议根据数据集调整阈值、识别器与规则 | PII 工具需针对实际数据校准，并通过人工样本评估漏检与误报 | 工具说明不等同于目标项目的召回保证或法务/隐私结论。 |

## 面向正文的证据结论

- 将质量模型分数解释为面向某个标签协议、参考集和目标任务的排序证据，不称为普适真值。
- 规则、统计特征和模型评分并不相互替代；标签、筛选动作、隐私/安全门禁及人工抽样需要保留版本和独立责任。
- 阈值结论需要按语言/领域/来源切片核验，并明确人工标签、抽样分母、训练预算和目标评测。
- 小模型消融可帮助排除明显的过滤回归，但不证明目标规模模型上的效果一定一致；质量与毒性结果也不替代实际安全行为评估。
- 来源可公开获取、PII 扫描无命中或分类器打高分，都不单独构成使用授权或风险归零证明。

