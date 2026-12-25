# 第 2 章：Web-Scale 数据采集：来源、快照与可复核解析

本章题目里的 Web-scale（网页规模级）指把来自大量站点的网页和文件按批次、用流水线处理，而不是逐页手工整理。工作因此不只是“下载网页”，还要持续判断来源、版本、授权、解析结果和存储去向。

大模型的数据采集常被简化成“写一个爬虫，把网页下载下来”。这个比喻只描述了最早的一步，甚至容易把真正困难的部分遮住：下载成功不代表获得了训练许可，解析出文本不代表保留了原文结构，页面数量增加不代表有效知识增加，公开可见也不代表没有隐私、版权或评估污染风险。

更准确的对象是一个带有来源、权限状态、时间、载体和处理历史的数据资产。它要能回答：这段内容来自哪里、何时以什么方式取得、保存的是哪个快照、解析器生成了什么结构化结果，以及后续团队如何从结果回到原始证据。本章聚焦来源登记、合规访问、快照采集、解析和证据交接；清洗与隐私校准见[第三章](03-清洗过滤与质量评分.md)，去重和污染见[第四章](04-去重与污染检测.md)，配比见[第五章](05-data-mixture与配比.md)，专项代码数据见[第六章](06-code-math-domain-data.md)，版本和删除治理见[第十一章](11-dataset-versioning与governance.md)，端到端系统见[第十二章](12-数据工程综合设计与故障诊断.md)。

本章从 Web-scale 采集的动机和来源类型开始，讲清访问与使用边界、Common Crawl 的数据形态、采集事件、原始快照和解析工件，并用一个合成案例算出各阶段的成功率。后续质量、风险、重复和分布处理会在交接处说明输入输出，不在这里重讲完整算法。所有工程例子都使用公开、授权或合成场景；涉及具体法域的法律结论必须交由组织的法务和隐私团队确认。

## 2.1 采集的对象不是网页，而是带证据的数据对象

### 2.1.1 小白视角：建一座有借阅记录的图书馆

可以把 Web-scale 采集想象成建设一座城市图书馆。把纸箱运到仓库只是搬运，真正的图书馆还要知道每本书的来源、版本、许可、分类、保存期限和借阅记录。某本书被发现有错误时，管理员要能找到它存在哪些书架；版权方要求撤下某一版时，管理员要知道哪些复制品和索引需要处理。

网页数据也有同样的层次：

1. URL（网页地址）或文件地址只是定位线索，不是内容身份。
2. HTML（网页标记内容）的响应只是原始载体，不是适合训练的文本。
3. 清洗后的文本不是“无来源的字符串”，仍然需要保留内容摘要（hash，用来检查内容是否变化）、来源、时间和处理版本。
4. 进入训练的 token（模型输入的文本编码单位）不是唯一副本，数据还可能存在于原始数据存储（raw lake）、解析缓存、去重索引、token 分片、评估副本和日志中。
5. 一条“可以访问”的记录，不能自动推出“可以用于训练、可以商业发布或可以再分发”。

因此，采集项目的第一个交付物不应是 URL 数量，而应是来源登记表（source registry）、可复核的采集事件和明确的数据对象字段约定（schema）。记录至少可以区分四层：来源记录描述“谁提供、允许什么用途”；采集事件描述“何时、按什么请求取得哪个响应”；原始对象保存“这次实际处理的载荷”；解析工件（artifact，即解析器生成的结构化结果）描述“哪个解析器版本从哪个载荷生成了哪些字段”。四层通过稳定 ID 关联，才能定位一次解析错误或用途变化影响了哪些对象。

### 2.1.2 工程视角：把一次采集变成可追溯工件

假设团队从一个已经通过用途审查的技术文档站点采集页面 `https://docs.example.org/api/retry`。请求返回 HTTP 200（常见的成功状态），抓取时间是 2026-11-27 09:20 UTC，原始响应保存为编号 `raw-8f31`，解析器 `html-main/3.2` 抽出标题、正文和代码块。工程师需要能从解析后的段落反查到原始响应，而不是只剩下一段文本：

| 记录层 | 示例字段 | 出问题时回答的问题 |
| --- | --- | --- |
| 来源登记 | `source_id=docs-17`、用途审查状态、许可引用 | 这个来源是谁提供的，审查允许什么用途？ |
| 采集事件 | `request_id=req-1042`、URL、时间、状态码、快照 ID | 何时发出请求，实际拿到哪个响应？ |
| 原始对象 | `raw_object_id=raw-8f31`、载荷摘要、受控存储位置 | 解析器处理的原文是哪一份，之后是否变化？ |
| 解析工件 | `artifact_id=art-5a90`、解析器版本、正文坐标、警告 | 哪个版本抽出了这些字段，是否有丢失或异常？ |

四层通过稳定 ID 关联。来源审查回答“可不可以进入候选流程”，请求与响应回答“采集器实际做了什么”，原始对象回答“处理的输入是什么”，解析工件回答“输入怎样变成结构化文本”。授权状态应来自来源及用途审查记录，不能从 HTTP 200 或网页中的某个标记推断。质量、隐私、去重、污染和训练配比在解析工件之后处理，分别由本册后续章节展开；因此传输成功率、解析可用率和最终训练保留率必须分开报告。

## 2.2 为什么大模型需要 Web-scale 数据

### 2.2.1 从专项标注到通用预训练

早期自然语言处理（NLP）系统通常围绕一个任务收集标注样本，例如情感分类、命名实体识别、机器翻译或问答。这样的数据集可以有很高的标签质量，却很难覆盖一个通用助手需要的全部内容：多种文体、多个领域、不同语言、代码、表格、长文结构和真实用户表达。

预训练把学习目标改成从大规模文本中预测下一个 token 或重建被遮挡的内容。模型因此有机会接触语言结构、事实陈述、程序语法、文档布局和任务模式。Web 的优势是规模大、更新快、领域广、语言多；它的代价是噪声、重复、权利状态和偏见也一起被放大。

### 2.2.2 GPT-3 的规模启发不能被误读

GPT-3 会根据前面已经出现的文本继续预测下一个 token。研究者用大量文本预训练后，又在提示中给出少量示例，观察模型能否完成多种任务。[GPT-3 论文](https://arxiv.org/abs/2005.14165)显示了规模和来源多样性对通用能力的重要性。

它并不支持以下更强的结论：

1. 所有网页都同样有价值。
2. 只增加抓取页面就能线性增加能力。
3. 公开网页可以不经许可、隐私和安全审查直接使用。
4. 一个公开基准测试集（benchmark）的高分就能证明数据分布没有污染。

Web-scale 的真正难点从“找到更多页面”转向“找到能够解释、筛选、复现和治理的有效信号”。

### 2.2.3 The Pile、C4 与开放语料的启发

The Pile 把多种来源组织为一个公开语料，说明来源多样性、子集文档化和领域覆盖可以共同设计。[The Pile 论文](https://arxiv.org/abs/2101.00027)记录了其子集组成。C4 则展示了从 Common Crawl 快照经过过滤得到大规模语料的过程，同时也暴露了来源意外、评估样本混入和过滤规则可能产生群体差异等问题。[C4 数据说明研究](https://arxiv.org/abs/2104.08758)讨论了这些数据构造与审计问题。

这些工作的共同启发不是“复制某个公开数据集”，而是把数据集当作研究对象：要记录来源组成、过滤规则、重复处理、语言分布、风险和评估边界。一个数据集名称本身不能替代这些信息。

## 2.3 不同来源承担不同责任

来源类型不能只按“质量高/质量低”排序。每类来源都提供特定能力信号，也带来特定的结构、许可、隐私和偏差问题。

### 2.3.1 网页：覆盖广，但来源和结构复杂

网页可以提供新闻、教程、讨论、产品文档、百科、博客、代码和多语言内容。它的优势是覆盖广、更新快、真实用户表达丰富；弱点是模板、广告、搜索引擎优化（SEO）页面、镜像、自动生成内容和过时信息数量巨大。

网页采集至少要区分：

1. 页面本身的内容和导航、广告、推荐等 boilerplate（重复页面模板）。
2. 页面当前版本与历史版本。
3. 页面发布者、托管平台和内容作者的不同身份。
4. 页面可见性、robots.txt（网站向自动抓取程序表达访问偏好的文件）中的抓取偏好和训练使用权的不同含义。
5. 正文中的事实、引用、代码、图片和外部链接。

“抓到了一个 HTML 文件”只说明传输完成，不说明正文抽取、事实可靠性或用途授权已经完成。

### 2.3.2 书籍：长结构和完整解释，但权利边界更敏感

书籍对长文结构、系统知识、叙事和专业表达很有价值。它们通常比碎片网页更连贯，也更适合学习章节层次、定义和推导。

但书籍常有明确版权和发行渠道限制。扫描书还会引入 OCR（光学字符识别）错误、页眉页脚重复、公式丢失和图表断裂。采集时要把许可来源、版本、页码和 OCR/解析版本记录下来，不能因为文件已经在某个下载目录中就把它视为可训练资产。

### 2.3.3 论文和技术文档：信息密度高，但解析误差会改变含义

论文和程序接口（API）文档包含定义、实验条件、代码接口和引用关系，适合科学、工程和专业领域能力。PDF 解析却可能把双栏顺序打乱，把上下标丢失，把表格变成无序文本，把代码和正文粘在一起。

对于论文数据，应尽量保留标题、作者、章节、公式、图表说明、引用和版本；对技术文档，还要保留版本号、发布日期、接口路径和示例代码的边界。解析出的文本应与原始页面或 PDF 建立坐标关系，便于抽样复核。

### 2.3.4 代码：需要文件级和许可证级上下文

代码来源可能包括开源仓库、官方文档、教程、问答和测试。代码模型不仅要学习局部语法，还要学习依赖、目录结构、构建命令、测试和错误修复。

代码采集的特殊问题包括：

1. 仓库 fork（复制出的仓库）和复制造成的重复权重。
2. 不同文件的许可证和仓库级声明可能不一致。
3. 示例中的邮箱、内部 URL、凭证和测试秘密。
4. 代码能够运行不等于安全，漏洞模式可能被重复学习。
5. 函数片段脱离依赖和测试后，无法代表真实工程任务。

如果目标是 coding agent（编程智能体），最好保留 commit（仓库中的一次版本提交）、目录、依赖、测试结果和文件关系；如果目标只是代码补全，可能选择更细的片段，但要明确能力边界。

### 2.3.5 论坛和问答：真实问题多，但答案质量分布宽

论坛和问答包含长尾问题、调试过程、用户语言和失败经验，这是正式文档不容易覆盖的信号。它们也更容易出现未经验证的答案、过时版本、攻击性内容、个人故事和平台条款限制。

处理论坛数据时，问题、回答、评论、投票和编辑时间不能全部拼成一段文本。应保存角色、时间、上下文、采纳状态和版本；“得票高”可以作为质量先验，但不是事实正确性的证明。

### 2.3.6 对话和用户日志：最贴近产品，也最需要治理

人工标注对话、客服记录、用户反馈和线上日志可以揭示真实任务、失败模式和语言分布。但它们可能包含个人信息、商业秘密、健康信息、身份关系和未授权的第三方内容。

用户日志进入训练前至少要明确用途、同意或其他适用依据、脱敏方式、保留期限、人工访问权限、删除流程和数据版本。日志中的“用户没有投诉”不能当作质量标签，“用户说得很像某人”也不能直接保留为训练文本。

### 2.3.7 多语言数据：采集覆盖不等于语言覆盖

高资源语言在互联网上更容易获得大量文本，低资源语言可能只有少量、翻译生成或质量不均的样本。采集报告至少要区分“站点覆盖”“识别出的语言”“解析成功的文档”和“最终有效 token”；其中任一层有偏，后面的配比都无法补回未采集或误识别的内容。

语言识别在短文本、混合语言、方言、代码和低资源语言上可能出错。FineWeb2 可以帮助理解“覆盖了多少语言”和“这些语言是否都经过同等验证”是两回事：

| 论文报告的规模或评估 | 它能说明什么 | 不能据此推断什么 |
| --- | --- | --- |
| 96 个 Common Crawl 快照构成约 20 TB 语料，包含 1,868 个语言—文字系统组合 | 数据处理流程尝试覆盖很多语言和文字组合 | 不能证明每个组合都有足够样本或相同质量 |
| 9 种语言用于流程设计，14 种语言进入比较评估；作者报告在其中 11 种语言上优于所比较的多语言数据集 | 这 14 种语言提供了一组具体的评估结果 | 不能把 $11/14$ 外推成全部 1,868 种组合的质量结论 |

[FineWeb2 正式论文](https://openreview.net/pdf?id=jnRBe6zatP)也指出，设计和评估只覆盖语料的一小部分，许多低资源组合的样本极少。工程上应分别报告“抓到了哪些语言”“解析成功了多少”和“评估验证了哪些语言”，不能把一个覆盖数字当作质量结论。本章不展开其语言过滤、去重和再平衡方法，这些分别交给[第三章](03-清洗过滤与质量评分.md)、[第四章](04-去重与污染检测.md)和[第五章](05-data-mixture与配比.md)。

## 2.4 访问、许可、robots 和用途不是同一件事

### 2.4.1 四个问题必须分开

采集项目经常把下面四个问题混在一起：

| 问题 | 它回答什么 | 它不能推出什么 |
| --- | --- | --- |
| 能否建立连接 | 网络和服务是否允许这次请求到达 | 不能推出训练许可 |
| robots 规则怎么写 | 站点向自动抓取程序表达的访问偏好 | 不能单独替代版权或合同审查 |
| Terms of Service 怎么写 | 平台与使用者之间的合同和使用条件 | 具体法律效力需结合适用法域解释 |
| 内容许可是什么 | 内容作者或权利人授予的使用范围 | 不能自动覆盖页面中的第三方内容或个人信息 |

RFC 9309 标准化了 Robots Exclusion Protocol 的语法和处理方式，并明确其规则不是访问授权。[RFC 9309](https://www.rfc-editor.org/rfc/rfc9309.html) 工程上要把两件事分开：按站点声明和访问控制安排请求；另行审核是否允许训练、商业使用、再分发或长期保存。

这一区分也会影响模型结果。一项 COLM 2025 研究用两种训练设置比较按 robots 规则过滤来源前后的评测表现：

| 研究设置 | 作者在该设置下报告的观察 | 工程上能学到什么 |
| --- | --- | --- |
| 在 FineWeb-Edu 上按 2025 年 1 月可见的 robots 规则回溯过滤，用 1.5B 参数模型从头训练 100B token | 通用知识基准没有显著差异，但部分结构化知识和对抗性事实分类评测出现差异 | 影响不一定体现在总分上；要按项目真正关心的任务分开评测 |
| 在继续预训练中加入特定非合规医学来源数据，累计训练达到 1.7T token | PubMedQA 从 $61.4$ 升至 $63.0$，Pinocchio 医学任务从 $44.5$ 升至 $46.9$ | 这只说明该来源在论文的模型、数据和预算下对这些任务有测量结果 |

[COLM 2025 正式论文](https://openreview.net/pdf/c04ef11771a5e838ccf85b71b78636ed913f5ae0.pdf)的结果绑定其语料、过滤定义、模型、继续训练预算和评测。它既不是授权判断，也不能证明其他模型或领域没有代价；真实项目仍须完成自己的许可、隐私和法务审查。

### 2.4.2 代码许可证和数据集许可证也要分层

开源代码不等于“没有条件”。仓库可能使用 MIT、Apache-2.0、GPL 或其他许可证，文件还可能包含第三方代码、生成文件和不同声明。训练使用、模型发布、生成代码分发和许可证义务之间的关系不能用一个 `license = open` 字段表示。

数据集也可能只允许研究使用、禁止再分发、要求署名或限制商业用途。source registry 应保存原始许可证文本或稳定引用、审查结论、审查人/团队、用途范围和失效时间；不确定时应把不确定性作为状态，而不是默认为允许。

### 2.4.3 个人信息和秘密是另一条风险轴

即使一段文本可以公开访问，也可能包含邮箱、电话号码、地址、健康信息、账户标识、访问令牌、内部 URL 或商业秘密。许可证审查不能替代个人信息（PII）、凭证秘密和安全扫描；把邮箱替换成占位符也不一定能解决可重识别问题。

对于高风险字段，处理动作可能是删除、泛化、脱敏、隔离、人工复核或不进入训练。动作要保留理由和版本，避免“扫描通过”被误读成“绝对没有个人信息”。

## 2.5 Common Crawl 及其数据形态

### 2.5.1 为什么需要区分原始归档和提取文本

Common Crawl 等公开 Web 归档让研究者可以使用已经完成的抓取结果，但使用归档并不等于跳过治理。数据中仍有来源、时间、重复、版权、隐私、恶意文件和评估污染问题。

Web 归档通常至少有三类互补信息：

1. WARC 保存抓取记录和响应载荷，适合追溯原始响应、响应头和时间。
2. WAT 保存面向元数据和链接等结构的提取结果，适合筛选和来源分析。
3. WET 保存从网页响应中提取的纯文本，便于批量文本处理，但可能已经丢失布局、图片、脚本关系和部分结构。

可以先用“原件、目录卡、抄出的正文”记住它们的分工：WARC 保存抓取时的原始响应和请求记录，WAT 是从 WARC 提取的元数据，WET 是提取出来的纯文本。这个比喻只帮助记忆，真正排查时要看对应文件：例如 WET 里正文次序不对，就回到 WARC 检查原始响应和解析过程。不同产品或快照的字段和处理细节要以对应版本文档为准；Common Crawl 的[官方获取指南](https://commoncrawl.org/get-started)说明这些文件类型和访问入口。WET 不是 WARC 的无损替代。

### 2.5.2 快照选择会改变时间分布

选择单个 crawl 快照会带来时间偏差；选择多个快照可以增加更新覆盖，却可能重复收录页面、放大更新频繁站点的权重，或让已经下线的内容重新进入候选集。Common Crawl 的[官方 collection index](https://index.commoncrawl.org/collinfo.json)会列出快照 ID 和采集时间段。**截至 2026-11-30 查询**，列表最新条目是 `CC-MAIN-2026-47`，采集时间为 2026-11-06 至 2026-11-19；这个值只是本次查询时的目录状态，不是永久标识。实际数据清单应保存使用的快照 ID、采集窗口和使用日期，不能只写“Common Crawl 最新版”。

再看一个合成的配比例子：训练前，技术文档来源有 2,000 篇，论坛来源有 800 篇；过滤、去重和采样后，实际进入训练计划的 token 分别是 $12$ 亿和 $8$ 亿。按文档数看，论坛只占 $28.6\%$；按训练 token 看，论坛占 $40\%$。如果面试官问“论坛数据占多少”，必须先说清口径。以训练 token 为口径，计算是：

~~~math
w_s
=\frac{d_s(T)}{\sum_j d_j(T)}.
~~~

这里 $d_s(T)$ 指所选时间窗口内该来源实际采入训练计划的 token 数。本例技术文档占 $12/(12+8)=60\%$，论坛占 $8/(12+8)=40\%$。报告来源比例时要注明是原始记录、过滤后文档、token 计划还是实际训练采样；不同分母回答不同问题，不能把其中一个比例叫作唯一的“来源占比”。

## 2.6 从来源规划到可回溯采集对象

### 2.6.1 先定义能力目标和排除范围

采集前要回答模型要服务什么任务：通用文本、多语言、代码、科学、企业知识、实时资料还是多模态理解。目标会影响来源优先级、时间窗口、保留结构、质量标准和评估集合。

还要明确排除范围：未授权登录内容、无法解释许可证的来源、未经处理的用户私密日志、带秘密的代码、评估留出集（holdout）、不能安全解析的文件和超出组织处理区域的数据。排除范围写清楚，后续才能解释为什么“采集总量”比“最终 token”大很多。

### 2.6.2 source registry：把来源当作一等对象

source registry（来源登记表）是团队对每个来源的“档案卡”。它不只是列 URL，而是把负责人、用途审查、访问方式和后续处置人记在同一条记录里：

| 字段 | 小白先这样理解 | 例子或用途 |
| --- | --- | --- |
| `source_id`、`owner_or_publisher` | 给来源一个稳定编号，并记下发布者 | 来源改名后，编号仍可用于查历史记录 |
| `source_type`、`access_method` | 它是什么类型的数据，通过什么入口取得 | 文档站、下载包、官方 API |
| `license_reference`、`allowed_use`、`terms_reference` | 许可/合同写在哪里，审查结论允许什么用途 | 分开记录研究、训练、商业使用和再分发范围 |
| `robots_snapshot` | 当时站点对自动抓取表达了什么偏好 | 保存采集时的规则版本，不能用今天的文件倒推过去 |
| `region_constraint`、`privacy_class` | 数据可以在哪处理，包含哪一类敏感信息 | 决定存储区域、访问权限和后续筛查 |
| `collection_window`、`retention_policy` | 计划取哪个时间段，保存多久 | 让过期快照和删除安排有据可查 |
| `deletion_contact` | 许可撤回或删除请求找谁处理 | 让请求能进入明确的责任队列 |
| `processor_revision` | 哪一版解析/过滤程序处理过这批数据 | 同一来源重跑后能区分新旧结果 |
| `status` | 当前处于什么审查状态 | 待审查、批准、受限、暂停、撤回或不使用 |

这些字段要保留“未知”和“待审查”，不能把空值默认为允许。`robots_snapshot` 记录当时看到的规则，但它不替代用途授权；`processor_revision` 用于区分同一来源经过不同处理版本后的结果。`status` 应表达审核和运营状态，不能只用一个真假值掩盖“批准了什么用途”。

### 2.6.3 采集请求的工程行为

在获得适用授权并确认请求范围后，采集器仍需要像一个可靠的客户端：

1. 遵守服务端明确的速率和并发限制。
2. 设置清晰的 User-Agent（客户端标识）和联系信息。
3. 使用超时、指数退避（失败后逐步拉长等待时间）和有限重试。若服务器返回 `Retry-After`，先按它给出的等待时间安排下一次请求；没有该字段时，才按本地退避策略等待。
4. 区分 4xx（请求或权限等客户端侧问题）、5xx（服务器侧处理问题）、连接失败、内容截断和解析失败。
5. 使用 ETag（内容版本标记）、Last-Modified（最后修改时间）等缓存校验信息，或来源提供的快照机制，减少重复传输。
6. 保存请求时间、响应状态、内容长度和 hash，而不是只保存成功 URL。
7. 对压缩包、PDF、脚本和图片使用隔离解析环境，限制资源和文件大小。
8. 绝不把绕过登录、绕过访问控制或规避站点限制当成采集策略。

`429` 表示请求过于频繁；`503` 常用于服务暂时不可用。服务器可能在 `Retry-After` 中给出建议等待时间：例如收到 `Retry-After: 60`，就至少等 60 秒再发下一次请求；没有等待提示时也要使用有上限的退避，不能持续重试。[RFC 6585](https://www.rfc-editor.org/rfc/rfc6585.html)定义了 429，[RFC 9110](https://www.rfc-editor.org/rfc/rfc9110.html)说明了 503 与 Retry-After 的语义。并非所有 5xx 都适合重试，是否重试还要看请求是否可安全重放、错误是否暂时，以及来源当前是否仍通过准入审查。

采集器的成功率不能只看 HTTP 200。一个返回 200 的登录页、验证码页或错误模板可能会污染整个数据集，因此还要检查内容类型、正文长度、模板指纹和解析状态。

### 2.6.4 原始数据层（raw layer）：可重放但不过度复制敏感内容

原始数据层的目标是支持审计和重跑。常见字段包括原始字节的 hash、来源 ID、URL 的规范化和原始形式、响应头、状态码、取得时间、快照 ID、内容长度、压缩方式和存储位置。URL 规范化是按明确规则统一地址写法，不能把它误当成原文地址；原始形式也要保留，方便复核。

原始层并不意味着无限期保存所有个人信息。对高敏感数据，可以保留受控的加密原文、内容摘要、哈希和访问记录，并将保留期限和删除流程写入数据资产管理。原始副本越多，删除和访问审计的范围越大。

## 2.7 解析：把载体变成结构，同时保留可复核性

### 2.7.1 HTML 解析不能只用正则删除标签

HTML 页面可能包含主标题、章节、代码、表格、引用、图片 alt、导航、评论、广告和脚本。简单删除所有标签会丢失标题层级和代码边界；只保留 `article` 标签又可能漏掉正文或把用户评论当成正式内容。

解析器应输出结构化工件（artifact），也就是可按字段读取、能回到原文的解析结果，例如：

~~~text
document_id
source_id
title
sections[]
paragraphs[]
code_blocks[]
tables[]
links[]
published_at
updated_at
parser_revision
source_coordinates
parse_warnings[]
~~~

`source_coordinates` 可以是 DOM（文档对象模型）路径、页码、字符区间或快照记录。它让人工审计能够从清洗文本回到原始载体；`parse_warnings` 则避免把“解析失败后得到的空文本”误当成页面没有内容。

### 2.7.2 PDF、扫描件和技术文档

PDF 可能是可搜索文本、双栏排版、扫描图像或混合文档。不同类型需要不同路径：

1. 可搜索 PDF 要检查阅读顺序、字符编码和公式上下标。
2. 扫描 PDF 需要 OCR，并记录 OCR 引擎、语言和置信度。
3. 双栏和表格需要版面分析，不能只按字符流拼接。
4. 公式、代码和引用要单独识别，避免把变量名变成普通词。
5. 图像中的文字要保留图像坐标和 OCR 版本，不能只存一段不可定位的文本。

解析质量可以用人工抽样、字段召回率（重要字段中被正确抽出的比例）、标题顺序准确率、表格单元格准确率和公式可读性评估。对于高影响领域，解析失败样本应进入隔离队列而不是静默丢弃。

### 2.7.3 代码仓库的解析

代码解析要同时保留语言、路径、仓库、commit（代码仓库中的一次版本提交）、依赖、许可证和测试信息。删除注释和字符串可能损伤上下文；保留全部文件又可能包含构建产物、二进制、锁文件和秘密。

假设从一个已完成用途审查的仓库抽到修复重试逻辑的 PR（Pull Request，代码变更请求）。可交给下游的不是孤立的 `retry.py`，而是带有上下文的记录：

```yaml
repo: example/service-client
commit: 8c41e2a
changed_files:
  - src/client/retry.py
  - tests/test_retry.py
dependency_manifest: pyproject.toml
test_result: passed
test_command: "pytest tests/test_retry.py"
runtime: "CPython 3.12, linux-x86_64"
license_review: approved-for-internal-evaluation
source_snapshot: git-2026-11-20
```

这些字段一起说明了变更了哪些文件、文件之间怎样关联、测试在什么环境里运行、使用什么依赖版本，以及来源审查到了哪一步。模型训练可以从中构造函数级、文件级或 PR 任务级样本；导出的每个片段都应保留回到同一仓库版本的引用。`test_result: passed` 只表示指定命令在记录的环境中通过，不证明代码安全，也不保证它在其他部署环境中通过。

### 2.7.4 模板内容清理（boilerplate removal）的删前删后对照

网页常有导航、页脚、cookie banner（Cookie 提示框）等重复模板。清理它们可以让正文更集中，但规则也可能误删正文中的警告、代码或表格。检查时要把同一页面的清理前后版本并排抽样：

1. 删除的文本是否在不同页面重复出现。
2. 被保留的标题是否仍能解释段落。
3. 代码、表格和警告框是否被错误删除。
4. 不同语言页面是否受到不同影响。
5. 低资源领域是否比普通网页有更高的误删率。

过滤器的 precision（查准率：被判为模板的内容里，真正属于模板的比例）和 recall（召回率：全部模板里，被规则找出的比例）只能相对于一个明确的人工标注协议解释。若没有人工样本和负对照，“删除了 $70\%$ 模板”并不能证明剩下的 $30\%$ 都是正文。

## 2.8 采集结果如何交给下游处理

采集章节交付的是带来源引用的原始对象和解析工件（由原始载体解析得到、可交给后续处理的结构化记录），不是已经“适合训练”的最终样本。MIME（媒体类型，也就是常见的文件类型标识）例如 `text/html` 或 `application/pdf`，用于说明响应内容应走哪类解析路径。一个可用工件至少能回答：原始对象在哪里、来自哪个 source ID、使用哪个快照和解析器版本、正文是否完整、哪些字段缺失、解析时出现什么警告。下游处理应接收这些字段和状态，而不是只接收一段脱离来源的文本。

| 下游问题 | 采集侧交付 | 后续主讲位置 |
| --- | --- | --- |
| 文本是否有用，隐私或秘密是否需要处置 | 文本、来源类别、MIME、语言候选、解析警告、原始对象引用 | [第三章：过滤、质量、隐私和误删校准](03-清洗过滤与质量评分.md) |
| 是否与其他页面重复，是否接近评估样本 | 原始/规范化 URL、载荷摘要、抓取时间、快照 ID | [第四章：内容去重与评估污染](04-去重与污染检测.md) |
| 哪些来源和时间段进入训练、各占多少 | 来源、时间、语言候选、可计量的解析输出 | [第五章：数据配比与采样预算](05-data-mixture与配比.md) |
| 代码或媒体结构是否保留 | 仓库/文件/commit 或媒体坐标、格式与解析器版本 | 第六章和第九章：专项及多模态数据 |
| 许可变化或删除请求影响哪些派生数据 | source ID、原始引用、处理版本、下游对象关系 | 第十一章：版本、治理和删除 |

例如，语言识别器给短网页打出 `zh` 并不证明这是中文正文，低质量分类器也不能替代解析器检查。如果抓取阶段已经把双栏论文顺序拼错，第三章再精细的质量分也无法还原原意。相反，正文结构正确并不代表训练用途被授权。各阶段要保留自己的判断和分母，避免一个综合分数掩盖责任边界。

## 2.9 采集证据、版本和删除交接

一条记录从来源到解析结果的最小关联可以表示为：

~~~text
source_id + purpose_review
  -> request_id + snapshot_id + response_event
  -> raw_object_id + payload_digest
  -> parsed_artifact_id + parser_revision + warnings
~~~

`source_id` 连接来源负责人、许可状态和适用用途；`request_id` 让团队看到失败、重试和响应变化；`raw_object_id` 指向受控原始证据；`parsed_artifact_id` 标明哪个解析器版本产出了当前文本。对长期保留的数据，还应保存采集窗口、保留策略和下游引用。这些字段并不构成完整数据血缘，但它们是[第十一章](11-dataset-versioning与governance.md)开展版本审计和删除定位的输入。

收到来源暂停、许可变化或删除请求时，采集侧先阻止新的请求或新的快照进入候选集，并记录处理时间与责任人。然后用 source ID、对象摘要和处理版本列出受影响的 raw/parsed 对象，交给版本治理流程决定如何处置下游数据。删除采集存储中的一份对象只证明该存储位置已处理；它不能单独证明 token shard、训练运行、模型权重、缓存或历史输出也已删除。对已训练模型的处置和结论边界属于第十一章及相应模型治理流程。

版本标识要能区分“同一原始记录被重新解析”和“来源提供了新快照”。最低限度应分别记录 `snapshot_id`、`raw_digest`、`parser_revision`、`schema_revision` 和 `created_at`。这样同一输入可以复跑解析器作差异比较，而不同输入也不会因 URL 相同就被覆盖。具体的不可变 manifest、删除传播和模型端处理不在本章重复展开。

## 2.10 采集器与解析器的运行边界

持续运行的采集服务可以分成五个部分。先看它们各自负责什么：

| 部分 | 可以把它理解成 | 主要职责 |
| --- | --- | --- |
| source registry（来源登记表） | 来源档案柜 | 保存来源、用途审查状态和处理联系人 |
| scheduler（调度器） | 任务派发员 | 只把通过准入的请求排进队列，并控制何时、以多大并发发出 |
| collector（采集器） | 负责发请求和收响应的客户端 | 记录请求、重试、响应状态和载荷位置 |
| raw store（原始对象存储） | 受控的原件库 | 保存可复核的原始响应或其受控引用 |
| parser（解析器） | 把原件整理成可用字段的处理器 | 输出标题、正文、代码块、来源坐标和解析警告 |

组件间传递稳定的对象 ID 和处理状态，不要让无上下文的字符串队列成为唯一接口。以 `https://docs.example.org/api/retry` 为例：登记表确认用途状态后，调度器派发任务；采集器记录这次请求和响应；原始对象存储保留响应；解析器生成标题和正文，并带回 `raw-8f31` 这样的原始对象引用。若正文次序有误，工程师就能从工件找到它来自哪份原件、使用哪个解析器版本。

下图给出一条采集与解析链。菱形判断是是否允许发出请求；解析异常沿虚线回到原始证据检查。图末的第三至第五章负责候选数据的后续处理，本章不会把它们并入采集器。

```mermaid
flowchart LR
    S["来源登记：用途、许可与联系人"] --> G{"请求是否通过准入审查？"}
    G -->|不通过| X["停止请求并记录原因"]
    G -->|通过| C["采集器：限速、重试与响应事件"]
    C --> R["原始快照：摘要、时间与响应头"]
    R --> P["解析器：结构化工件与版本"]
    P --> A["抽样复核：正文、顺序与警告"]
    A -->|可交接| H["带来源引用的候选对象"]
    A -.->|解析异常| I["隔离并回看原始证据"]
    H --> D["后续清洗、去重与配比"]
```

网络状态只描述请求结果，不等同于内容可用。2xx 是 HTTP 成功状态码这一组，200 是其中最常见的一种。可观测指标至少分开报告总尝试数、按来源和 MIME 分组的最终 2xx URL 比率、受支持格式的解析可用率、被隔离的原因和重试次数。一次 URL 发生三次请求仍然是一条逻辑 URL；若分子按响应次数、分母按 URL 数量，指标就没有解释意义。失败应分类处理：429 或可恢复的 5xx 按策略有限退避，404 记为终态，格式不支持或解析异常进入隔离，权限状态变化则暂停来源而不是自动重试。

## 2.11 工程案例：企业研究助手的公开资料和授权资料混合

### 2.11.1 目标和边界

一家企业要构建研究助手，资料来自公开技术文档、已授权的行业报告和内部知识库。助手需要给出带页码或段落位置的引用，不能把内部资料泄露给其他租户，也不能把许可已撤回的报告继续检索出来。

采集团队把三个来源分开注册：

1. 公共技术文档：记录快照、版本和页面更新时间。
2. 授权行业报告：记录合同范围、地区、到期日和禁止再分发字段。
3. 内部知识库：记录租户、部门 ACL（访问控制列表）、保留期限和删除联系人。

它们可以共享解析器和索引服务，但不能共用一个无差别的 `public = true` 字段。

### 2.11.2 一次解析事故

某批 PDF 的双栏阅读顺序被解析器颠倒，研究助手把“不得用于生产”的限制条件和上一段的“可以用于生产”拼在了一起。问题不是模型突然变笨，而是 parser artifact 丢失了版面关系。

修复步骤是：

1. 用原始 PDF 和页码坐标复核错误样本。
2. 把该 parser revision 产生的所有 artifact 标为受影响集合。
3. 对标题、表格、警告框和双栏顺序增加抽样指标。
4. 重新解析并生成新的 dataset/index version。
5. 用包含限制条件的回归问题测试引用范围和答案方向。
6. 检查旧 artifact、缓存和日志的访问与删除状态。

这个案例说明数据采集的质量问题可能在产品层表现为事实错误、引用缺失或权限事故；如果没有 source、page、processor revision 和 index version，团队只能重新猜测问题发生在哪里。

## 2.12 合成采集与解析审计示例

本例只审计从来源准入到 HTML 解析工件的过程，不联网，也不判断真实来源的法律状态。样本中的来源审查、robots 规则和访问方式是三个分开的字段；`robots_allowed` 记录站点抓取偏好，不能单独给出训练授权。9 个候选中，受限来源在发送请求前被拦截；其余 8 个来源各代表一个逻辑 URL。两条 URL 经一次限速重试后取得 200，因此总请求数为 10。

先按三步读代码：第一步看 `sources` 和 `eligible_source`，确认哪些来源能进入请求队列；第二步看 `attempts`，它只是预先写好的 HTTP 状态记录，不会真的联网；第三步只让最终成功且属于 HTML 的响应进入解析器，并把可用结果保存为 artifact。代码展示的是一条最小审计路径，不是可直接上线的爬虫。

| 逻辑 URL | 请求状态序列 | 最终载体 | 解析结果 |
| --- | --- | --- | --- |
| `html_good` | 200 | HTML | 生成工件 |
| `login_page` | 200 | HTML 登录页 | 不作为正文 |
| `empty_parse` | 200 | HTML 空正文 | 无可用文本 |
| `not_found` | 404 | 无载荷 | 获取失败 |
| `retry_503` | 503 → 200 | HTML | 生成工件 |
| `pdf_payload` | 200 | PDF | 当前示例未实现 PDF 解析 |
| `retry_429` | 429 → 200 | HTML | 生成工件 |
| `html_good_2` | 200 | HTML | 生成工件 |
| `restricted_forum` | 未请求 | 受限来源 | 来源准入拦截 |

计算时要固定分母。10 次 HTTP 尝试中有 7 次返回 2xx，尝试级成功率为 $7/10=0.700$；8 个已准入的逻辑 URL 中有 7 个最终返回 2xx，URL 级比率为 $7/8=0.875$。7 个成功响应中，6 个是本例支持的 HTML，得到 4 个可交接工件，因此 HTML 解析可用率是 $4/6\approx0.667$，准入 URL 到可用工件的端到端比例是 $4/8=0.500$。如果把被来源准入拦截的候选也放进最后一个分母，则候选到工件的比例为 $4/9\approx0.444$。这些比例回答不同问题，不能互相替代；尤其重试增加请求尝试次数，却没有增加逻辑 URL 数。

代码使用 Python 标准库中的 `HTMLParser`（HTML 解析器基类）抽取示例中的可见文字。`feed()` 把 HTML 交给解析器逐段处理，`close()` 表示输入结束并处理可能暂存的尾部内容。这个库会回调代码里定义的开始标签、结束标签和文本处理函数，但不会替我们判断哪段才是真正正文，也不保证标签配对正确；因此本例只用于展示输入如何变成文本，不适合直接作为生产正文抽取器。[Python 3.12 文档](https://docs.python.org/3.12/library/html.parser.html)说明了 `feed()`、`close()` 和它对不规范 HTML 的处理边界。真实系统还需要正确处理编码、压缩、重定向、HTTP 头、完整 HTML 语义和更多文件格式；本例的登录页判断与 HTML 解析都只是教学实现。

代码状态：静态审阅，未运行（2026-11-30；示例使用 Python 3.12 标准库语法）

```python
from __future__ import annotations

import hashlib
from html.parser import HTMLParser


# 来源档案：审查结果、robots 偏好和访问状态分别记录。
sources = {
    "public_docs": {
        "use_allowed": True,
        "robots_allowed": True,
        "access_ok": True,
        "review_status": "approved",
    },
    "licensed_docs": {
        "use_allowed": True,
        "robots_allowed": True,
        "access_ok": True,
        "review_status": "approved",
    },
    "restricted_forum": {
        "use_allowed": False,
        "robots_allowed": False,
        "access_ok": False,
        "review_status": "blocked",
    },
}


# 合成候选：每一项代表一个逻辑 URL；attempts 保存这条 URL 的请求状态序列。
candidates = [
    {
        "id": "html_good",
        "source_id": "public_docs",
        "url": "https://docs.example.invalid/attention",
        "snapshot_id": "demo-2026-06",
        "fetched_at": "2026-06-01T00:00:00Z",
        "content_type": "text/html",
        "attempts": [200],
        "body": "<main><article>Attention uses queries, keys, and values.</article></main>",
    },
    {
        "id": "login_page",
        "source_id": "public_docs",
        "url": "https://docs.example.invalid/account",
        "snapshot_id": "demo-2026-06",
        "fetched_at": "2026-06-01T00:01:00Z",
        "content_type": "text/html",
        "attempts": [200],
        "body": "<main><form><input type='password'>Sign in</form></main>",
    },
    {
        "id": "empty_parse",
        "source_id": "public_docs",
        "url": "https://docs.example.invalid/empty",
        "snapshot_id": "demo-2026-06",
        "fetched_at": "2026-06-01T00:02:00Z",
        "content_type": "text/html",
        "attempts": [200],
        "body": "<html><head><title>Archive</title></head><body><script>ignored()</script></body></html>",
    },
    {
        "id": "not_found",
        "source_id": "public_docs",
        "url": "https://docs.example.invalid/missing",
        "snapshot_id": "demo-2026-06",
        "fetched_at": "2026-06-01T00:03:00Z",
        "content_type": "text/html",
        "attempts": [404],
        "body": "",
    },
    {
        "id": "retry_503",
        "source_id": "licensed_docs",
        "url": "https://reports.example.invalid/method",
        "snapshot_id": "demo-2026-06",
        "fetched_at": "2026-06-01T00:04:00Z",
        "content_type": "text/html",
        "attempts": [503, 200],
        "body": "<article>The report defines a reproducible measurement protocol.</article>",
    },
    {
        "id": "pdf_payload",
        "source_id": "licensed_docs",
        "url": "https://reports.example.invalid/table",
        "snapshot_id": "demo-2026-06",
        "fetched_at": "2026-06-01T00:05:00Z",
        "content_type": "application/pdf",
        "attempts": [200],
        "body": "synthetic PDF payload",
    },
    {
        "id": "retry_429",
        "source_id": "public_docs",
        "url": "https://docs.example.invalid/retry",
        "snapshot_id": "demo-2026-06",
        "fetched_at": "2026-06-01T00:06:00Z",
        "content_type": "text/html",
        "attempts": [429, 200],
        "body": "<article>Retry only after the service backoff window.</article>",
    },
    {
        "id": "html_good_2",
        "source_id": "licensed_docs",
        "url": "https://reports.example.invalid/summary",
        "snapshot_id": "demo-2026-06",
        "fetched_at": "2026-06-01T00:07:00Z",
        "content_type": "text/html",
        "attempts": [200],
        "body": "<article>Every parsed field points back to its source record.</article>",
    },
    {
        "id": "restricted_forum",
        "source_id": "restricted_forum",
        "url": "https://forum.example.invalid/member/thread/1",
        "snapshot_id": "demo-2026-06",
        "fetched_at": "2026-06-01T00:08:00Z",
        "content_type": "text/html",
        "attempts": [],
        "body": "synthetic content not requested",
    },
]


# 教学用解析器：只收集示例 HTML 中的可见文字，不等同于生产级正文抽取器。
class MainTextParser(HTMLParser):
    ignored_tags = {"head", "title", "script", "style", "nav", "aside", "footer", "form"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.ignored_stack: list[str] = []
        self.has_password_input = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # 记录登录页线索；真实网站不能只靠这一种特征判断登录页面。
        if tag == "input" and (dict(attrs).get("type") or "").lower() == "password":
            self.has_password_input = True
        if tag in self.ignored_tags:
            self.ignored_stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if self.ignored_stack:
            if tag == self.ignored_stack[-1]:
                self.ignored_stack.pop()
            return

    def handle_data(self, data: str) -> None:
        if not self.ignored_stack:
            text = " ".join(data.split())
            if text:
                self.parts.append(text)


def eligible_source(source: dict) -> bool:
    # 用多个独立字段做准入判断，不能把某一个字段当成完整授权结论。
    return (
        source.get("use_allowed") is True
        and source.get("robots_allowed") is True
        and source.get("access_ok") is True
        and source.get("review_status") == "approved"
    )


def ratio(numerator: int, denominator: int) -> float | None:
    # 没有可统计对象时返回 None，避免把“无观测”误报成 0% 成功。
    return round(numerator / denominator, 3) if denominator else None


def audit_collection(items: list[dict], source_registry: dict) -> dict:
    # 先筛掉未通过来源准入的候选，它们没有发出 HTTP 请求。
    eligible = []
    rejected: dict[str, str] = {}
    for item in items:
        source = source_registry.get(item.get("source_id"))
        if source is None or not eligible_source(source):
            rejected[item["id"]] = "source_not_eligible"
        else:
            eligible.append(item)

    attempts = sum(len(item["attempts"]) for item in eligible)
    successful_attempts = sum(
        200 <= status < 300
        for item in eligible
        for status in item["attempts"]
    )
    final_2xx = 0
    html_2xx = 0
    artifacts = []

    # 再按逻辑 URL 检查最终状态、格式和正文；重试不增加 URL 数。
    for item in eligible:
        statuses = item["attempts"]
        if not statuses or not 200 <= statuses[-1] < 300:
            status = statuses[-1] if statuses else "missing"
            rejected[item["id"]] = f"http_status_{status}"
            continue
        final_2xx += 1
        if item["content_type"].split(";", 1)[0].strip().lower() != "text/html":
            rejected[item["id"]] = "unsupported_mime"
            continue
        html_2xx += 1
        parser = MainTextParser()
        parser.feed(item["body"])
        # 告诉解析器输入已经结束，让它处理可能暂存的尾部内容。
        parser.close()
        text = " ".join(parser.parts)
        if parser.has_password_input:
            rejected[item["id"]] = "login_or_auth_template"
            continue
        if not text:
            rejected[item["id"]] = "empty_parse"
            continue

        raw_digest = hashlib.sha256(item["body"].encode("utf-8")).hexdigest()
        artifacts.append(
            {
                "id": item["id"],
                "source_id": item["source_id"],
                "url": item["url"],
                "snapshot_id": item["snapshot_id"],
                "fetched_at": item["fetched_at"],
                "raw_digest": raw_digest,
                "parser_revision": "main-text-demo/1.0",
                "text": text,
            }
        )

    # 每个指标保留自己的分子和分母，便于定位问题发生在哪一步。
    return {
        "candidate_count": len(items),
        "eligible_url_count": len(eligible),
        "attempt_count": attempts,
        "successful_attempt_count": successful_attempts,
        "final_2xx_url_count": final_2xx,
        "html_2xx_count": html_2xx,
        "artifact_count": len(artifacts),
        "attempt_2xx_rate": ratio(successful_attempts, attempts),
        "final_2xx_url_rate": ratio(final_2xx, len(eligible)),
        "html_parse_usable_rate": ratio(len(artifacts), html_2xx),
        "eligible_to_artifact_rate": ratio(len(artifacts), len(eligible)),
        "candidate_to_artifact_rate": ratio(len(artifacts), len(items)),
        "artifact_ids": [artifact["id"] for artifact in artifacts],
        "rejected": dict(sorted(rejected.items())),
    }


result = audit_collection(candidates, sources)
print(f"candidate_count={result['candidate_count']}")
print(f"eligible_url_count={result['eligible_url_count']}")
print(f"attempt_count={result['attempt_count']}")
print(f"successful_attempt_count={result['successful_attempt_count']}")
print(f"attempt_2xx_rate={result['attempt_2xx_rate']}")
print(f"final_2xx_url_rate={result['final_2xx_url_rate']}")
print(f"html_parse_usable_rate={result['html_parse_usable_rate']}")
print(f"eligible_to_artifact_rate={result['eligible_to_artifact_rate']}")
print(f"candidate_to_artifact_rate={result['candidate_to_artifact_rate']}")
print(f"artifact_ids={result['artifact_ids']}")
print(f"rejected={result['rejected']}")
```

预期输出如下：

```text
candidate_count=9
eligible_url_count=8
attempt_count=10
successful_attempt_count=7
attempt_2xx_rate=0.7
final_2xx_url_rate=0.875
html_parse_usable_rate=0.667
eligible_to_artifact_rate=0.5
candidate_to_artifact_rate=0.444
artifact_ids=['html_good', 'retry_503', 'retry_429', 'html_good_2']
rejected={'empty_parse': 'empty_parse', 'login_page': 'login_or_auth_template', 'not_found': 'http_status_404', 'pdf_payload': 'unsupported_mime', 'restricted_forum': 'source_not_eligible'}
```

输出里，采集尝试成功率、最终 URL 响应率和解析可用率使用不同层级的记录。重试 503/429 之后最终取得的页面计为一个成功 URL，但两次 HTTP 尝试都进入请求级分母。登录页虽返回 200，却没有成为正文；PDF 响应也不能因为下载成功就算作解析成功。成功产生的每个 artifact 都保存 `raw_digest`、`snapshot_id` 和 `parser_revision`，所以解析策略变化后可以比较新旧工件，并回到同一个原始输入。

代码先运行来源准入，再读取响应事件。`eligible_source` 要求用途审查、robots 状态、访问方式和审查状态分别满足条件；其中 robots 只是准入信息之一，不能替代用途授权。没有通过准入的 `restricted_forum` 在请求发生前就被拒绝，因此它不算一次 HTTP 失败，也不进入已准入 URL 的分母。样本中的 `attempts` 是预先记录的状态序列，不是真正发出的网络请求；`[503, 200]` 和 `[429, 200]` 分别代表一次失败后成功的有限重试。生产调度器还必须执行退避、并发控制和重试上限，不能因为响应状态可重试就持续请求。

对每个已准入 URL，代码把最后一次响应作为该逻辑 URL 的最终状态。404 是终态失败；最终状态为 2xx 后，还要检查 `content_type`。这一步把成功下载的 PDF 归入 `unsupported_mime`，因为本例只实现 HTML 解析。只有受支持的 HTML 才增加 `html_2xx_count`，进入 `MainTextParser`；因此 `html_parse_usable_rate` 的分母是 6，而不是全部 8 个 URL、10 次请求或 7 个最终 2xx 响应。

解析器使用标准库把字符数据收集成可见文本，跳过 `head`、脚本、导航和表单等教学例中不作为正文的节点；遇到密码输入框时另标记为登录/认证模板。这个规则只能覆盖代码明确列出的结构：比如无密码框的自定义登录页、把正文放在非标准脚本中的网页、DOM 中需要执行 JavaScript 才加载的内容，都可能误判或漏判。它也没有选定 `article` 主区域，所以实际使用前还需针对来源模板做标注抽样、测量正文字段召回和误删，而不是把“非空文本”当作解析正确。

工件创建时，示例把 `body` 作为字符串，再转成 UTF-8 字节计算摘要；真实采集应优先对收到的原始响应字节计算 hash，并把解压、解码后的正文另存为派生内容，不能拿正文摘要冒充原件摘要。工件还保存 URL、来源、快照、抓取时间和 `parser_revision`。摘要可用于确认两次解析是否使用相同载荷，但不能证明网页作者、许可证或响应内容的真实性；URL 也可能随时间返回不同版本。若更换解析器，应保留旧工件和新 revision 的关系，抽样比较标题、阅读顺序、表格/代码边界和警告变化，再决定是否让新工件下游流转。

`ratio` 在分母为零时返回 `None`。空候选列表不会被报告成“解析成功率 $0\%$”或“失败率 $0\%$”；如果全部候选都在来源准入阶段被阻断，最终 URL 比率、HTML 解析率和准入 URL 到工件率都是 `N/A`，同时可以单独报告“候选数大于 0、准入数为 0”。这样可以区分没有请求、请求失败和请求成功但无法解析三种完全不同的系统状态。

本例只验证来源准入、HTTP 事件口径、HTML 正文抽取和工件追溯，不覆盖真实授权判断、robots 文件抓取、压缩与重定向、PDF/OCR、隐私过滤、去重或实际网页服务。生产解析器还需要按 MIME 分路、资源限制、失败隔离和人工抽样；质量、PII/秘密、去重与污染交由第三、第四章进一步处理。

## 2.13 如何评估采集与解析

采集指标要把逻辑 URL、HTTP 尝试、最终响应和解析工件分开。先用上面的合成案例看三个分母：10 次 HTTP 尝试里有 7 次返回 2xx；8 个通过来源准入的 URL 里有 7 个最终返回 2xx；6 个成功且属于当前支持的 HTML 响应里，有 4 个生成了可交接工件。它们分别回答“请求是否成功”“页面最终是否取到”和“支持的页面是否解析出可用结果”。

重试反映服务可达性和采集成本，不应让同一 URL 在 URL 级成功率中被重复计算；解析成功率也要按受支持 MIME 设分母，否则 PDF 未接入解析器会被误报成解析器故障。把计数口径写清后，再用统一记号简洁表达：$N_{\mathrm{attempt}}$ 是 HTTP 尝试数，$N_{\mathrm{2xx\_attempt}}$ 是其中返回 2xx 的尝试数，$N_{\mathrm{eligible\_url}}$ 是通过来源准入的逻辑 URL 数，$N_{\mathrm{final\_2xx\_url}}$ 是最终响应为 2xx 的 URL 数，$N_{\mathrm{supported\_2xx}}$ 是成功响应且属于当前支持格式的数量，$N_{\mathrm{artifact}}$ 是可交接工件数：

~~~math
R_{\mathrm{attempt}}=\frac{N_{\mathrm{2xx\_attempt}}}{N_{\mathrm{attempt}}},\quad
R_{\mathrm{url}}=\frac{N_{\mathrm{final\_2xx\_url}}}{N_{\mathrm{eligible\_url}}},\quad
R_{\mathrm{parse}}=\frac{N_{\mathrm{artifact}}}{N_{\mathrm{supported\_2xx}}}.
~~~

它们分别描述一次请求、一个 URL 的最终结果和支持格式的解析产出。若分母为零，应报告 `N/A`，不能把缺少观测当作成功或零失败。

| 阶段 | 指标 | 统计分母 | 解释边界 |
| --- | --- | --- | --- |
| 来源准入 | 可请求来源数、拦截数、审查状态缺失数 | 候选来源或候选 URL | 不是训练授权率；各用途需分别审查 |
| 请求尝试 | 2xx 尝试率、重试次数、超时率、429/5xx 数 | HTTP 请求尝试 | 反映请求事件和服务交互 |
| URL 结果 | 最终 2xx URL 比率、截断 URL 数 | 已准入的逻辑 URL | 每个 URL 只计最终状态一次 |
| 解析 | 可用工件率、字段召回率、警告率 | 成功且属于受支持 MIME 的响应；召回率用人工标注样本 | 按 MIME、来源和语言切片 |
| 追溯 | raw 引用完整率、parser revision 完整率 | 输出工件 | 不能用 catalog 中有 URL 代替原始证据 |

例如本章 demo 的 $7/10$ 是请求尝试级 2xx 比率，$7/8$ 是已准入 URL 的最终 2xx 比率，而 $4/6$ 是支持的 HTML 响应中可用工件的比例。如果把 10 次尝试拿来作 URL 分母，或把全部 9 个候选用作 HTML 解析器分母，数值虽然能算出来，却回答不了所声称的问题。

所有关键指标还要按来源、MIME、时间快照和语言候选分桶。总体 HTML 可用率为 $95\%$ 时，若某个来源、非英语页面或双栏 PDF 几乎全失败，仍然不能交付。字段召回率需要先定义“重要字段”，再用人工检查的样本对照 title、正文段落、代码、表格或页码坐标；仅统计非空文本会把错误阅读顺序也当成成功。

如果后续训练指标变化，不能仅凭采集器的某项分数解释模型增益。需要固定模型、token 预算、评估和统计口径做受控实验；来源价值与数据归因实验放在第十章。本章的验收终点是对象可追溯、请求可解释、解析可抽检，而不是宣称某来源普遍提升模型能力。

## 2.14 采集阶段常见失败

| 失败 | 为什么容易误判 | 处理方式 |
| --- | --- | --- |
| 把 HTTP 200 当作正文 | 登录页、验证码和错误模板可能返回 200 | 保存 MIME、状态和载荷摘要；抽样检查正文结构，模板页单独计数 |
| 把 robots 当作训练授权 | robots 记录的是 crawler 访问偏好，不等于许可、合同和用途审查 | 将 robots snapshot、许可引用、用途状态和访问方式分开登记 |
| 重试导致 URL 重复计数 | 尝试次数与逻辑 URL 数不同 | 为 URL/job 使用稳定 ID，分别报告尝试级与 URL 级指标 |
| 只保存解析文本 | 无法复核阅读顺序、字段丢失或 parser regression | 保留受控原始引用、摘要、快照和 parser revision |
| 静默跳过不支持的格式 | 下载成功掩盖了格式覆盖缺口 | 按 MIME 报告支持状态，将未知格式隔离而非计作解析成功 |
| 全局指标掩盖切片故障 | 语言、来源和文件格式的结构不同 | 按来源、MIME、快照、语言候选报告错误和抽检结果 |
| 把采集候选直接当作训练样本 | 后续过滤、隐私、去重和用途判断尚未完成 | 交给第三至第五章处理并保留各阶段账本 |
| 来源状态变化后继续自动重试 | 网络重试可能绕过人工暂停或用途变更 | 重新检查准入状态；暂停来源时阻止新请求并升级审查 |

## 2.15 资料与证据边界

### 2.15.1 规模与训练数据研究

1. [Language Models are Few-Shot Learners（GPT-3）](https://arxiv.org/abs/2005.14165)：支持大规模自回归模型、预训练语料与 few-shot 能力之间的研究背景。
2. [Training Compute-Optimal Large Language Models（Chinchilla）](https://arxiv.org/abs/2203.15556)：支持模型参数、训练 token 和计算预算共同设计的结论。
3. [Textbooks Are All You Need（phi-1）](https://arxiv.org/abs/2306.11644)：支持教材式和合成增强数据在代码模型案例中的效率启发。
4. [The Pile](https://arxiv.org/abs/2101.00027)：支持多来源、子集组织和大规模公开语料的研究案例。

这些论文支持各自实验条件下的观察，不提供任意闭源模型的完整配方，也不证明某个来源在所有模型和任务上都有相同边际价值。

### 2.15.2 Web 语料和数据处理

1. [Common Crawl Get Started](https://www.commoncrawl.org/get-started) 介绍官方数据访问方式；[collection index](https://index.commoncrawl.org/collinfo.json) 列出当前快照 ID 和采集时间段。WARC 保存抓取记录和载荷，WAT 提供派生元数据，WET 提供提取文本；字段和处理细节以具体快照文档为准。
2. [Documenting Large Webtext Corpora: A Case Study on the Colossal Clean Crawled Corpus（C4）](https://arxiv.org/abs/2104.08758)：支持 C4 来源追踪、过滤效果、评估样本混入和数据集文档化讨论。
3. [The RefinedWeb Dataset for Falcon LLM](https://arxiv.org/abs/2306.01116)：支持网页过滤、去重和开放 Web 数据构造的研究案例。
4. [The FineWeb Datasets](https://arxiv.org/abs/2406.17557)：支持大规模网页数据处理、质量分析和训练数据研究的较新案例。
5. [Dolma: an Open Corpus of Three Trillion Tokens](https://arxiv.org/abs/2402.00159)：支持多来源开放语料、构造流程记录和数据处理工具的案例。
6. [DataComp-LM](https://arxiv.org/abs/2406.11794)：支持通过受控数据选择实验比较训练数据价值的研究方向。
7. [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)：支持近重复、记忆、训练效率和 train-test overlap 的讨论。
8. [FineWeb2: One Pipeline to Scale Them All](https://openreview.net/pdf?id=jnRBe6zatP)：COLM 2025 正式论文使用 96 个 Common Crawl 快照构造 20 TB、覆盖 1,868 个语言—文字系统组合的语料；9 种 canary languages 用于流程设计，比较评估覆盖 14 种，不能把覆盖规模等同于每种语言都通过同等评估。
9. [Can Performant LLMs Be Ethical? Quantifying the Impact of Web Crawling Opt-Outs](https://openreview.net/pdf/c04ef11771a5e838ccf85b71b78636ed913f5ae0.pdf)：COLM 2025 正式论文在其 FineWeb-Edu、1.5B 模型、特定 robots 回溯过滤和训练预算下测量能力差异；结果不构成授权解释或跨模型、领域保证。

这些论文和数据集文档说明作者如何构造、过滤和评估数据，不自动授予读者相同的版权、隐私或商业使用权。真实项目必须根据实际来源、合同和适用法域单独审查。

### 2.15.3 访问、文档与治理

1. [RFC 9309: Robots Exclusion Protocol](https://www.rfc-editor.org/rfc/rfc9309.html)：支持 robots 语法和协议行为；标准明确指出该规则不是访问授权，不能替代许可证或法务结论。
2. [RFC 6585：HTTP 429 Too Many Requests](https://www.rfc-editor.org/rfc/rfc6585.html)：规定 429 状态；响应可以带 `Retry-After`，提示客户端何时再试。
3. [RFC 9110：HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.html)：说明 503 暂时不可用和 `Retry-After` 的语义；具体请求仍需按重放安全性、来源策略和有限重试边界处理。
4. [Python 3.12 `html.parser` 文档](https://docs.python.org/3.12/library/html.parser.html)：说明标准库解析器的回调方式、缓冲输入与 `close()` 行为，以及它不校验开始/结束标签配对的边界。
5. [Datasheets for Datasets](https://arxiv.org/abs/1803.09010)：支持记录数据集动机、组成、收集过程、推荐用途和限制。
6. [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)：支持从生命周期、风险识别和治理角度组织数据管理。
7. [NIST Generative AI Profile](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)：支持生成式 AI 的数据来源、隐私、评估和治理风险讨论。

这些资料提供协议、研究方法和治理框架；它们不能替代组织自己的许可证审查、隐私影响评估、秘密扫描、删除流程和安全测试。

## 2.16 思考与实践

### 题目一：设计来源登记表

为一个包含公共文档、授权报告和内部知识库的研究助手设计 source registry。说明每个字段如何影响采集、索引、训练、删除和再分发。

### 题目二：分析 WARC、WAT 和 WET

解释三种数据形态分别适合什么任务。设计一个解析错误案例，说明为什么只保留 WET 会让问题难以定位。

### 题目三：复算采集指标的分母

使用本章 demo 的 9 个候选、8 个已准入 URL 和 10 次 HTTP 尝试，分别计算尝试级 2xx 比率、最终 URL 2xx 比率、HTML 解析可用率和准入 URL 到工件比例。解释为什么 429/503 重试不能让一个 URL 变成两个样本。

### 题目四：复核版面解析错误

设计一份包含双栏论文、表格、代码块和脚注的抽样集。标注阅读顺序、字段召回和定位坐标，给出发现解析错误后如何从 artifact 回到 raw 快照、比较 parser revision 并隔离受影响工件。

### 题目五：设计来源暂停后的采集处置

假设一个来源由“批准”变成“暂停”。说明如何阻止 scheduler 派发新请求、处理排队重试、标记已有快照和解析工件，并把受影响对象交给第十一章的版本与删除流程。区分采集侧已完成的动作和模型侧仍需核验的结论。

## 2.17 结语：采集是可追溯的数据入口

Web-scale 采集的难点不在于发出更多请求，而在于把来源、用途、请求、响应、原始快照和解析结果连成可核验的证据链。不同来源提供不同结构与上下文；它们是否可以使用、如何解析、如何保留原文定位，都需要分别作出判断。

本章的交付终点是一个可追溯的候选工件：能说明来源和用途审查状态，能区分 URL 与请求尝试，能定位原始载荷和快照，能报告解析器版本与警告。它还不是训练样本。[第三章](03-清洗过滤与质量评分.md)再校准质量、隐私和过滤，[第四章](04-去重与污染检测.md)处理重复与污染，[第五章](05-data-mixture与配比.md)设计训练分布；[第十一章](11-dataset-versioning与governance.md)接手版本、权限和删除治理。把这些阶段的输入输出分清，才能在规模增加时仍然知道数据从何而来、哪里发生了变化，以及证据能支持到哪一步。

## 本章面试题

**Q1：为什么采集对象不是网页，而是带证据的数据对象？**
回答要点：网页是会变化的外部载体；可发布/可回放的数据对象要保存来源 URL/站点/时间、原始快照（如 WARC/HTML/PDF/媒体）、解析版本/结果、错误/拒绝原因、许可/robots/权限、内容 hash、语言/结构字段和派生血缘。没有这些证据，后续质量问题、删除、复现和污染审计都无法定位；网页文本本身不足以支持可追溯训练。

**Q2：为什么大模型需要 Web-scale 数据？GPT-3、Pile、C4 的启发与误读是什么？**
回答要点：Web-scale 提供语言/世界知识/多领域覆盖和规模，支持通用预训练；GPT-3 展示规模+few-shot 能力，Pile/C4 展示多源混合/清洗管线的可行性。但不能把“更多数据必然更好”或论文配方当普遍规律：语料分布/质量/许可/去重、模型规模、训练预算和评测不同，公开数据集效果不能直接外推到企业/语言/任务。

**Q3：网页、书籍、论文、代码、论坛/问答、日志和多语言数据各承担什么责任与风险？**
回答要点：网页覆盖广但噪声/模板/版权/许可复杂；书籍结构完整但权利/长文本版权；论文/技术文档信息密度高但解析/公式/版本误差；代码需仓库/文件/许可/测试上下文；论坛有真实问题但答案质量/身份/隐私分布宽；用户日志贴近产品但需同意/隐私/租户隔离；多语言采集覆盖≠翻译/质量/文化适配。每类要有独立来源登记、清洗与验收。

**Q4：访问、许可、robots 和用途为什么必须分开？**
回答要点：技术上能访问不代表许可允许训练/再分发；robots/服务条款/版权许可/合同/隐私同意/出口/用途限制是不同约束轴；同一网页可访问但不能用于商业训练，或代码 MIT/Apache/GPL/未知许可证有不同义务；robots 回溯/opt-out 影响也可能体现在特定模型/基准而非总分。要按来源/用途/地区/时间记录，缺失时隔离/法务复核，不把“公开”等同“可训练”。

**Q5：Common Crawl 的 WARC、WAT、WET 各是什么？为什么保存原始与解析版本？**
回答要点：WARC 保存原始 HTTP 响应/抓取记录，WAT 包含元数据/链接/标注，WET 是抽取的纯文本；WET 丢失 HTML 结构/表格/链接/元数据，解析也可能出错。应保留 WARC/原始文件与 WET/结构化解析版本、解析器/版本/字段/错误，支持重放、对比不同抽取、排查模板/编码/丢失问题和满足来源审计；只存纯文本难复现/验证。

**Q6：从来源规划到可回溯采集，应保存哪些状态与候选？**
回答要点：来源/站点/许可证/robots/访问时间/抓取配置/请求日志/快照 hash；原始对象→解析结果→质量/重复候选→拒绝/保留/待人工；每步版本/数量/时间/失败/重试/去重候选/哈希。采集任务要幂等/限速/重试/错误分类，避免重复抓取/覆盖；候选清单带来源/理由供下游过滤和删除回放。

**Q7：HTML/PDF/OCR 等解析的关键风险是什么？怎样验收？**
回答要点：编码/字符集、HTML 结构/模板/导航/脚注、表格/跨页/多栏、PDF 加密/扫描/字体/旋转、OCR 小字/倾斜/错字/坐标、公式/代码/特殊符号都可能改变含义；验收要对原对象与解析结果抽样对比、按来源/类型/语言/长度分层、检查文字/结构/坐标/阅读顺序/字段、保留解析器版本/错误原因。解析失败应标状态而非静默丢弃。

**Q8：采集阶段常见失败与证据边界是什么？**
回答要点：重复抓取/无幂等、忽略 robots/许可/隐私、只存纯文本/丢原始快照、解析错误/模板污染、语言识别误判、多语言覆盖粉饰、日志/凭证泄露、未记录版本/时间/来源、删除后仍留缓存/派生。公开论文/数据集说明只支持其条件，具体企业数据需重新评估许可/质量/风险；采集日志/样本含隐私需访问控制与最小化。
