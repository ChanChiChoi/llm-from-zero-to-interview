# 第十一册第七章：多模态助手系统结构研究与证据

研究日期：2026-12-01

## 研究问题与范围

围绕支持图片、图表、PDF/文档和离线音频的多模态助手，研究系统如何将原始媒体变成保留来源与位置的证据对象，如何选择文本抽取、结构解析、视觉/多模态检索和模型理解路径，以及质量评估如何覆盖多页、多源、跨模态 grounding、成本和真实输入退化。重点是系统设计、数据流、组件边界和工作负载取舍，不重讲视觉编码器、OCR/ASR 算法或多模态 token 的完整机制。

本研究也核对静态上传与文档问答，与跨模态 retrieval、实时语音和视频/音频检索的边界。产品文档只用于了解其产品实现和已公开行为，不当作跨厂商标准。

## 检索记录

- 时间：2026-12-01；语言：英文为主。
- 检索平台：ACL Anthology、arXiv、CVF Open Access、Microsoft Learn、NVIDIA Technical Blog、AWS Machine Learning Blog；同时复读本仓库 2026-11-05 的多模态文档评测/提示注入来源证据记录，以辨认仍适用的证据和本轮新增内容。
- 主题检索词：`multimodal document question answering retrieval benchmark 2025 2026 primary paper visual document evidence citations layout`；`multimodal RAG benchmark documents tables charts image text retrieval evaluation paper 2026 arxiv`；`site:learn.microsoft.com multimodal retrieval grounding citations image pdf Azure AI Search image retrieval`；`multimodal system design course lecture notes OCR vision audio assistant architecture 2026`；`site:aws.amazon.com/blogs multimodal RAG PDF documents charts tables architecture 2025 2026`；`site:cloud.google.com/blog multimodal RAG documents images charts tables architecture 2025 2026`；`site:developer.nvidia.com/blog multimodal document RAG PDF charts OCR retrieval`；`multimodal RAG document engineering blog tutorial OCR layout citations diagram chart pipeline 2026`。
- 补查并打开：UniDoc-Bench 的 ACL 2026 论文页及 PDF；ViDoRe v3 arXiv 正文；M3DocVQA 的 ICCV 2025 Workshop 论文 PDF；Microsoft Learn 多模态搜索概念页和图片提取文档；AWS Bedrock 2026-01-20 产品工程文章；NVIDIA 2025-07-23 PDF 抽取工程比较文章。
- 筛选规则：用公开论文核对 benchmark 结构、实验条件与作者限制；用官方文档和工程博客识别真实 pipeline 组成、部署取舍及版本边界。厂商文章中的测量数只作为作者报告的特定实验，不外推成通用性能结论。较早的 PureDocBench v2、MMPIBench 与 OWASP 安全资料及边界见 [`multimodal-document-evaluation-and-injection-2026.md`](../跨册专题/评测与安全/multimodal-document-evaluation-and-injection-2026.md)，本轮不重复复制其完整事实表。

## 外部知识发现

### 1. 多模态文档 QA 已从单页视觉问答扩展到带检索库的跨页、跨源任务

UniDoc-Bench（Findings of EMNLP 2026）使用 70,040 个真实 PDF 页面、8 个业务领域和 1,600 个经人工验证的问题。问题可依赖文本、图表、表格或跨模态证据，平均每题需要 2.15 个证据项；四种系统范式在统一候选池和 prompt 下比较：text-only、image-only、multimodal text-image fusion 与 multimodal joint retrieval。作者报告，在该基准的回答完整性指标上 text-image-fusion 为 68.4%，multimodal joint retrieval 为 64.1%，text-only 为 65.3%，image-only 为 54.5%；依赖图像的信息对所有参测系统仍较难。

该结果说明一套测试集可以同时检查候选检索、跨模态融合和最终回答，而不应只比较最终生成文本。它不证明 text-image fusion 在所有语料、query 或 embedding 上更优。作者在局限中指出，问题由模板和 LLM 合成后经人工验证，可能缺少自然语言多样性和多轮依赖；页级命中作为正确检索可能抬高密集文档的 recall；未标注 caption 的图像被排除；评测偏英语且端到端分数使用 LLM judge。

M3DocVQA（ICCV 2025 Workshop）将问题扩到开放域的多页、多文档集合：论文报告 2,441 个问题关联 3,368 个 PDF、41,005 页，证据可能分布在页面、文档和文本/图像/表格中；其基线 M3DocRAG 先用多模态 retriever 找页面，再将候选交给多模态语言模型。作者报告现有方法仍难处理大规模开放域、多模态文档问答。该数据集与基线刻画检索问题，不能证明一个特定生产产品的召回率。

ViDoRe v3（2026 年 arXiv 预印本）包括 10 个数据集、约 26,000 个视觉丰富文档页面、3,099 个人工核验问题和六种语言；标注包括检索相关性、区域边界框定位和参考答案。作者报告视觉 retriever 在其评测中优于文本检索器，late-interaction 和文本 reranking 带来改进，混合或视觉 context 有助于生成；同时非文本元素、开放问题和细粒度视觉 grounding 仍困难。其结果与 UniDoc-Bench 的范式排序不是可互换的直接比较，反映了数据、问题、retriever、生成器和度量口径的不同。

### 2. 检索路径和预处理表示具有互补取舍

Microsoft Learn 的 Azure AI Search 文档把多模态内容处理拆成源文件解析、文本分块、图片描述生成或直接多模态 embedding、向量/混合检索，以及带原始图片或文本引用的结果。其文档提取、版面提取与 Content Understanding 技能在页码/边界框、表格和跨页结构能力上不同；图片 verbalization 需要摄入阶段的 LLM 调用和额外索引时间，但会提供可搜索的文本描述；直接多模态 embedding 避免生成描述，适于视觉相似检索，却不能直接提供可读解释来支撑回答引用。产品文档还显示，一些具体提取/embedding 能力带有收费、格式和 API 版本条件。

这是一家产品的实现设计，不能将其接口和 skill 划分视为标准。但它说明系统可按任务区分“用文字解释图像用于语义检索”与“保留图像表示用于视觉相似检索”，也可并行保存两种表示，让 query task 决定是否检索文本、图像或两者。

AWS 在 2026-01-20 宣布 Bedrock Knowledge Bases 的多模态 retrieval 正式可用，文章区分 unified multimodal embeddings 与先把音视频转换为文字描述/转写后再检索的 Data Automation 路径。其产品示例中，多模态向量用于跨模态视觉搜索和场景检索；带时间戳和 speaker 的转写适合精确搜索 spoken statements。产品能力、模型长度/分段参数、料金和服务结构均属于 AWS 当时发布的实现，不代表所有模型或媒体任务的性能。

### 3. 视觉问答需要把检索和解释拆开评估

NVIDIA 2025-07-23 工程文章比较其专用 PDF 检测/OCR/表格结构管线与单一 VLM 对 PDF 页面生成描述的路径。文章报告，在 DigitalCorpora 10K 的特定设置中，专用管线的 Recall@5 高 7.2 个百分点，并在一张 A100 上报告每页处理时间 0.118 秒 vs. VLM 生成图像描述平均 3.81 秒；在其内部 earnings PDF 集上整体准确率接近。案例分析记录了图表类型/轴误读、图中文字漏取、虚构标题、表格不完整等 VLM 失败；文章也举出 OCR/文本路径不能读取未标注柱高、而视觉模型能回答的个案。

实验绑定 NeMo 专用模型、Llama 3.2 Vision、两类数据、Recall@5、一个共享 embedding/reranker 配置和单张 A100。文章由 NVIDIA 工程人员撰写，公开集规模与内部集统计不等价，部分性能比较来自厂商自测；结果仅说明可拆分测试“抽取表示质量”和“模型视觉推理能力”，不支持一方在所有文档产品上取代另一方。

### 4. 实际管线的核心对象是带位置、来源和版本的证据

Microsoft Learn、NVIDIA 和 benchmark 数据构造都保留 page、figure/table/region 或 image reference，并把解析结果关联回原始文档。只有字符文本可能丢掉表格行列、图中标注、图片顺序和页面位置；只有图片向量又可能缺乏可解释、可引用的文本。对最终系统来说，页面/区域定位、源对象版本、解析器版本、模态类型和对应问答 trace 是连接“找到了相关内容”与“回答可以被用户复核”的数据合同。

文档级评估至少应区分：解析/抽取质量、候选页或区域召回、跨页/跨文档证据选择、答案完整性与忠实度、claim 到页面/区域的定位、权限/版本有效性、拒答，以及延迟和单位成功成本。UniDoc-Bench、ViDoRe v3、M3DocVQA 的任务和标注显示，单页 QA、开放域检索、跨模态证据和细粒度定位不是同一项能力；生产指标仍需按目标任务和真实语料另建。

## 来源与证据边界

| 来源 | 类型、日期/版本及阅读位置 | 可支持的主张 | 不支持的主张与限制 |
| --- | --- | --- | --- |
| [UniDoc-Bench](https://aclanthology.org/2026.findings-emnlp.534/)；[论文 PDF](https://aclanthology.org/2026.findings-emnlp.534.pdf) | Xiangyu Peng 等；Findings of EMNLP 2026；阅读 ACL 摘要及 PDF 的摘要、引言、benchmark 构造、范式实验、结论与 Limitations | 70,040 页、8 个领域、1,600 QA；四范式公平比较；本数据集上 text-image fusion 的作者报告结果；人工 QA 评审流程 | 英语为主、模板/LLM 生成并人工修订问题、页级检索判定、排除未 caption 图、LLM judge；不外推其他任务/语料 |
| [ViDoRe v3](https://arxiv.org/abs/2601.08620) | António Loison 等；arXiv 预印本，2026-01-13；阅读公开摘要和数据/评估概述 | 多语、多个数据集的视觉文档 RAG benchmark 及其检索相关性、bbox 和答案标注范围；作者报告的当前挑战 | 预印本和特定 benchmark；模型/管线排序不是生产比较，不与 UniDoc 的不同协议混成同一结论 |
| [M3DocVQA / M3DocRAG](https://openaccess.thecvf.com/content/ICCV2025W/Findings/papers/Cho_M3DocVQA_Multi-modal_Multi-page_Multi-document_Understanding_ICCVW_2025_paper.pdf) | ICCV 2025 Workshop Findings；阅读摘要、数据规模、任务设定和基线方法 | 开放域、多页、多文档、多模态检索问答的 benchmark 设计及作者报告的挑战 | Workshop 数据集/基线，不是企业生产性能，也不代表所有 PDF 集合 |
| [Multimodal Search Concepts and Guidance — Azure AI Search](https://learn.microsoft.com/en-us/azure/search/multimodal-search-overview) | Microsoft Learn；页面标记 2026-04-20 更新；读取 pipeline、extraction/embedding/query 选项 | Azure 产品的抽取、图像描述、embedding、检索和来源显示路径；verbalization 与直接 embedding 的产品取舍 | 产品/API 特定、版本敏感，不能视作跨平台规范或跨模型质量结论 |
| [Extract Text from Images by Using AI Enrichment — Foundry IQ](https://learn.microsoft.com/en-us/azure/search/cognitive-search-concept-image-scenarios) | Microsoft Learn；2026-12-01 查阅；阅读文档解析、normalized images、pageNumber/boundingPolygon、contentOffset 和费用段落 | 指定 Azure AI Search/Foundry IQ 版本路线中的图片提取字段、位置元数据和预处理约束 | 产品行为/限制仅适用于文档所述服务、版本、输入类型和地区；不能外推为通用解析格式 |
| [Introducing multimodal retrieval for Amazon Bedrock Knowledge Bases](https://aws.amazon.com/blogs/machine-learning/introducing-multimodal-retrieval-for-amazon-bedrock-knowledge-bases/) | AWS Machine Learning Blog；2026-01-20；读取两种 multimodal processing 路径和检索用例 | AWS GA 产品对 unified embedding 与文字描述/转写路径的分工，及其服务当时支持的音视频/图像检索用例 | 产品发布文章，不支持跨供应商能力、准确率或成本比较；型号、限额和 GA 状态需随版本复核 |
| [Approaches to PDF Data Extraction for Information Retrieval](https://developer.nvidia.com/blog/?p=103622) | Raja Biswas、Bo Liu；NVIDIA Technical Blog，2025-07-23；阅读方案、实验设置、结果、失败例和 OCR 边界 | 厂商特定专用解析与 VLM 对照实验、所用 Recall@5 和吞吐口径、作者报告的错误类型 | NVIDIA 自行比较；内部与公开集、硬件、版本和单一检索栈限制外推；结果不是生产 SLA |
| [Build an Enterprise-Scale Multimodal PDF Data Extraction Pipeline with an NVIDIA AI Blueprint](https://developer.nvidia.com/blog/build-an-enterprise-scale-multimodal-document-retrieval-pipeline-with-nvidia-nim-agent-blueprint/) | NVIDIA Technical Blog，2024-08-28；阅读 PDF 模态分离、专用抽取、向量索引和 query rerank 架构 | 一个实际 vendor reference pipeline 的组件顺序与职责示例 | 厂商组件与早期版本架构；文章的性能/成本宣传不作独立验证或通用结论 |
| [多模态文档评测与感知通道注入证据记录](../跨册专题/评测与安全/multimodal-document-evaluation-and-injection-2026.md) | 本仓库 research 记录，核验日期 2026-11-05 | PureDocBench v2、MMPIBench、OWASP 上传与提示注入来源及范围 | 不是本轮新增来源；后续正文引用安全、PureDocBench 和 MMPIBench 时仍按各自限制表述，并在实质修改前检查快速变化资料 |

## 尚待核验边界

- 文档问答中的检索、视觉感知和答案生成必须分别设置适合的分母和指标；一个 end-to-end 分数不足以定位具体责任组件。
- 现有公开 benchmark 仍只抽样特定领域、语言、文档构成、生成器和评估器；不能替代目标组织真实数据上的清晰度、权限、保留、用户多轮和高影响字段测试。
- 公开结果对 text retrieval、image retrieval、joint multimodal retrieval 和双路融合的排序并不完全一致；系统决策要依赖自己的问题类型、文档结构、召回/引用目标、时延、索引成本和本地评测。
- Azure、AWS、NVIDIA 产品行为和数字可能持续改变。后续书稿若采用具体功能、价格或模型配置，需重新确认页面更新时间、API 版本、区域、计划层和适用限制。

## 本次正文写作引用核对

访问日期：2026-12-01。检索词：site:learn.microsoft.com Azure AI Search multimodal search document image extraction embeddings；UniDoc-Bench ACL 2026 multimodal document RAG benchmark; OWASP File Upload content type file signature validation; OWASP LLM01 2026 multimodal prompt injection image audio video。

- **Microsoft Learn，Multimodal Search Concepts and Guidance**：[官方文档](https://learn.microsoft.com/en-us/azure/search/multimodal-search-overview)。当前文档描述从 PDF/DOCX 等源提取文字和图像、图像 verbalization、图文向量表示以及混合查询的产品管线。它能作为“可读文字描述检索”和“直接视觉相似检索”两种路径的例子；产品文档不证明跨厂商方案或所有语料的最佳选择。
- **OWASP File Upload Cheat Sheet**：[官方指南](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html)。指南说明 Content-Type 可由请求方伪造、文件签名校验单独使用不足以安全验明文件，并推荐允许列表、大小限制、签名/内容检查和纵深防御；图像重编码也不保证删除全部恶意内容，转换器仍需维护、限资源并隔离。它是防护建议，不是某个实现的安全认证。
- **OWASP LLM01:2026 Prompt Injection**：[官方风险页](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)。风险页覆盖 direct 和 indirect inputs，列举 retrieved content、tool output、image、audio、video 与 memory 等输入面，并指出工具权限会放大注入影响。用于威胁建模和解释“媒体内容不授予系统权限”；风险分类与缓解说明不能证明提示或过滤器可完全消除注入。
- **UniDoc-Bench**：[ACL Anthology 2026 论文页](https://aclanthology.org/2026.findings-emnlp.534/)。当前会议版摘要确认其数据包含约 70,000 页、8 个领域和 1,600 个多模态文档问答样本，比较 text-only、image-only、text-image fusion 和 joint retrieval 四类方案。可用于说明文档评估应把文字、表格与图形证据放到共同题型下；论文的合成/人工校验数据、英语设置、检索判定和 judge 仍限制外推，不能用其分数承诺岚桥的准确率。

正文只用上述资料支持上传边界、媒介注入风险、检索路径和评估题型。具体精度、分辨率、价格、模型选择与字段错误率仍需要项目语料上的回归评估。
