# 第 85 章：# DeepSeek V4 Flash Vision Exp：模型身份与架构证据边界

> 核验日期：2026-11-25。官方资料已将旧 `deepseek-v4-flash-vision-exp` alias 标为 retired，并说明当前由 DeepSeek-V4.1-Flash-1017 服务。本章按来源日期区分发布名称、请求 alias、当前 served model 和架构材料；当前 V4.1-Flash 的结构细节见[第 81 章](81-deepseek-v4.1-flash-causal-encoder-decoder.md)。来源与核验边界见[研究记录](../../research/book-21-transformer-architecture-evolution/deepseek-v4-flash-vision-exp-model-identity-evidence-2026-11-25.md)。

## 85.1 实验发布名称能说明什么

“Vision”出现在模型名里，容易让人以为已经知道它的视觉编码器、图像 token 数量和主干结构。但名称首先是发布或调用标识，不能自动充当配置文件。要判断架构，先确认每条证据究竟描述产品能力、某个请求入口、某个版本，还是固定权重。

### 85.1.1 发布名称、API alias 与架构对象

2026 年 8 月 21 日，DeepSeek 官方以 **DeepSeek-V4-Flash-Vision-Exp** 为实验发布名，并给出请求值 `deepseek-v4-flash-vision-exp`。两者是同一公告里关联的名称，但都没有把模型固定到公开的权重 revision 或 `config.json`。

这一区别很实用：请求能够接受一个字符串，只证明服务端接受这个请求标识；它不证明同名权重可下载，也不说明模型由多少层、采用哪一种视觉 encoder，或是否复用其他模型的 backbone。架构结论要来自对应版本的技术报告、模型卡、固定配置或实现，而不是从名称里的 “Flash” 或 “Vision” 猜出来。

### 85.1.2 公告披露的能力与未披露项

公告称 Vision-Exp 支持混合文本与图像输入，可通过 Chat Completions、Messages 和 Responses 使用图像，也说明了 base64、外部 URL 和 Files API 入口。这些是发布方对 API 能力的陈述，说明当时用户能怎样提交图像。

公告还称实验版本在纯文本能力上接近 V4-Flash，并在需要视觉理解的 Agent benchmark 上接近 Opus-4.8。它没有附上能重建 Vision-Exp 网络结构的技术报告或固定配置。因而我们可以引用发布方对能力的说法，但不能把它扩写成“Vision-Exp 使用某个具体视觉 backbone”或“它与 V4.1-Flash 架构相同”。

## 85.2 旧 alias 的服务目标会随日期变化

同一个请求值在不同日期可以指向不同服务对象。对模型案例做版本判断时，应同时记录“用户提交了什么名字”和“该日期的官方资料说它由什么版本服务”，不能仅凭请求成功或旧名称仍被接受，就认定旧实验模型还在运行。

### 85.2.1 从 Vision-Exp 发布到 V4.1-Flash 兼容路由

| 日期 | 官方披露 | 可以确认什么 |
| --- | --- | --- |
| 2026-08-21 | 发布 Vision-Exp 实验 API，调用名为 `deepseek-v4-flash-vision-exp` | 当时官方向用户开放了多模态 API；公告不是固定架构配置。 |
| 2026-09-10 | 发布 V4.1-Flash，称其支持原生视觉理解；旧 V4 Flash 和 Vision-Exp 名称作为兼容入口临时路由 | 旧请求名继续可用不代表旧模型仍被独立提供。 |
| 2026-10-17 | 官方更新 V4.1-Flash 为 1017，API 调用方式保持使用 `deepseek-flash` | 1017 是后续模型版本；API alias 与模型版本是不同字段。 |
| 2026-11-25 查阅 | Vision 指南与定价页仍接受 Vision-Exp 旧名，但把对应模型标为 retired，并说明请求由 V4.1-Flash-1017 服务 | 这是查阅日期的当前产品路由说明，需要随官方文档变化重新核对。 |

时间线来源是 DeepSeek 的[发布公告](https://api-docs.deepseek.com/news/news260821/)、[更新日志](https://api-docs.deepseek.com/updates/)、[Vision 指南](https://api-docs.deepseek.com/guides/vision/)和[Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing/)页面。公告和更新日志记录发布方披露的历史；Vision 和定价页给出本次查阅时的现行接口说明。

### 85.2.2 2026-11-25 文档快照中的当前服务对象

当前 Vision 指南说 `deepseek-v4-flash-vision-exp` 仍被接受，但已经 retired，请求由最新 Flash 模型服务。定价页进一步把当前 `deepseek-flash` 的 Model Version 标为 DeepSeek-V4.1-Flash-1017，并称两个旧 alias 的请求由 1017 服务、按 Flash 价格计费。

这能回答“**今天通过旧名提交请求，官方说由哪个版本服务？**”答案是截至 2026-11-25 文档所列的 V4.1-Flash-1017。它不能回答“**2026 年 8 月的实验权重具体是什么？**”后一个问题需要当时实验模型自己的 checkpoint 或架构材料。

### 85.2.3 建立可追溯的身份账本

| 账本字段 | 本案例中的记录 | 证据范围 |
| --- | --- | --- |
| 发布名称 | DeepSeek-V4-Flash-Vision-Exp | 2026-08-21 官方发布页中的实验名称。 |
| 请求 alias | `deepseek-v4-flash-vision-exp` | 发布公告及当前 API 文档均提及；当前文档把它标为旧 alias。 |
| 当前服务版本 | DeepSeek-V4.1-Flash-1017 | 绑定 2026-11-25 查阅的官方 Vision/定价文档。 |
| Vision-Exp 固定 checkpoint/config | 本轮核验来源未给出 | 保留为 unknown，不用 V4.1-Flash 的配置代填。 |
| 评测对象与条件 | 按每条官方 benchmark 公告记录 | 模型、harness、effort、提示、工具、数据与日期不能从一行分数推回完整配置。 |

若服务响应或账户控制台另有版本字段，应将其作为独立观测记录，并保存 endpoint、运行日期、请求参数和 harness 版本。若来源没有提供 resolved checkpoint 或 fingerprint，就把它记为“未披露”，不要从调用成功推断。

## 85.3 图像 token 预算不是视觉架构说明

讨论图片 token 数时，至少要分清三件事：API 怎样处理图像、服务按什么规则计入 token，以及模型内部怎样把图像表示成视觉 token。前两者在产品指南中可能变化；第三者需要模型自身的结构证据。

### 85.3.1 384 与 1024 各自绑定什么规则

2026-08-21 发布公告把“每张图片最多 384 token”列在 API 计费说明中。当前 Vision 指南则说明图像会按尺寸自动缩放，文档给出每图最多 1024 tokens 的当前上限。两项说法来自不同日期、不同文字上下文的产品资料，应分别记录来源，不将其当成同一架构字段的前后测量。

因此，不应计算“视觉 token 数增长了多少百分比”，也不能把 384 到 1024 写成视觉 encoder 扩大或模型视觉分辨率升级。文档说明的是提交图像后的处理与 token 计费边界，没有提供两套计费口径到内部 patch 序列长度的映射。

### 85.3.2 从 API 预处理不能推导 patch 网格与 encoder

当前 Vision 指南描述 `detail` 和 resize 规则：例如 `low` 会先缩到 512×512，而 `high`/`original` 保留原图；自动模式当前等同于 original。指南还说明大图会缩放后计入最多 1024 tokens。它们足以帮助理解请求如何计量，不足以说明内部视觉表示的具体张量形状。

视觉 patch embedding、二维位置编码、pixel-unshuffle、projector 和语言主干融合，属于模型结构。要写这些内容，必须确认材料属于哪一版本，并使用报告、固定配置或实现作证；API 的 resize 参数与模型内部 patch 网格不是可以互换的概念。

## 85.4 只把 V4.1-Flash 的结构归给 V4.1-Flash

DeepSeek-V4.1-Flash 与 Vision-Exp 具有不同的发布日期和证据对象。前者有技术报告、模型卡和固定配置可供分析；后者在本轮查阅的官方来源中没有同等的结构资料。API 兼容路由将旧请求送往当前模型，并不会补出旧实验模型的架构。

### 85.4.1 1017 可读结构证据的对象范围

DeepSeek-V4.1-Flash 技术报告 v1 描述 2026 年 9 月发布版本的结构；1017 模型卡与固定配置描述后续版本。第 81 章对照了两代配置中的指定字段，并明确它们只支持“这些结构字段相符”，不证明权重、训练数据、后训练或运行时完全相同。

第 81 章也解释了 V4.1-Flash 的公开视觉路径：DeepSeek-ViT、2D-RoPE、3×3 pixel-unshuffle、MLP projector 和文本主干的联合处理。读者可以用这一章回答“V4.1-Flash 的公开视觉结构是什么”，但不能把答案转贴成 Vision-Exp 的结构说明。

### 85.4.2 早期实验模型的结构保持未知

本轮查阅的 DeepSeek 官方发布页和 API 文档，没有找到将 Vision-Exp 固定到独立 checkpoint/config revision 的资料。因此，本章对其内部层数、视觉 backbone、tokenizer、训练 recipe 和与 V4-Flash 的权重关系保留 unknown。

这是对“已查来源”的限定，不是证明其他地方绝无相关模型或文件。如果后续出现 Vision-Exp 固定权重、技术报告或 config，应重新核对对象关系；在此之前，V4.1-Flash 的公开结构不向前代填补。

## 85.5 发布方 benchmark 结论不能替代结构证据

一个 benchmark 分数回答的是模型在特定任务和评测设置中的表现，不会单独告诉读者模型里有哪些组件。Vision-Exp 公告中的 Agent 能力比较可以作为发布方主张记录；架构结论仍需要独立的结构材料。

### 85.5.1 先问比较是否具有同一任务与评测协议

官方更新日志列出了 Vision-Exp 的若干任务分数，并说明部分 Code Agent 公开 benchmark 使用 DeepSeek Harness minimal mode、max effort、top-p 0.95 和 temperature 1.0；其中 ApexBench 与 Agents’ Last Exam 的文本模型忽略了多模态输入。引用这些信息时，应保留任务与 harness 条件，不将多模态结果一概写成“看过图片后”的结果。

“接近 Opus-4.8”仍应表述为 DeepSeek 在公告中的比较主张。本轮没有获取逐样本原始结果、独立复现或两边完整统一的 harness manifest，不能把它改写为独立确认的架构优势或普遍能力排名。要判断比较是否公平，需要对齐模型版本、数据集与切片、工具、提示、effort、预算、评分和运行日期。

### 85.5.2 API 服务变化是复现信息的一部分

ICLR 2026 的 *Log Probability Tracking of LLM APIs* 研究指出，API 提供方可能调整服务模型或推理软件/硬件，因此服务表现的时间一致性会影响下游可靠性和研究复现。它支持一般的方法论背景，不证明 DeepSeek 的某次具体变化；本案例的路由时间线仍以 DeepSeek 官方更新日志和当前文档为依据。

工程实践上，评测记录至少要留下请求名、运行日期、endpoint/provider、响应中实际可得的模型版本字段、提示与工具配置、数据/评分器版本和 harness。若 served checkpoint 没有被响应字段公开，就明确记录未知；不能把一个看似固定的字符串当成权重档案。

## 85.6 用证据账本回答面试追问

模型架构面试中，遇到名字带 Vision、MoE 或 Flash 的新模型，不必急着猜实现。先问证据指向哪个日期和对象，再解释公开资料允许得出什么结论。能够清楚说明未知项，并给出需要什么材料才能回答，是比猜测层数或复述宣传语更可靠的技术判断。

### 85.6.1 “Vision-Exp 有多少层？”

本轮核验的官方材料没有给出可确定 Vision-Exp 层数的固定结构资料，所以答案应是“目前这些来源无法确认”。截至 2026-11-25，旧 alias 由 V4.1-Flash-1017 服务，但这只是当前服务对象；若问题实际指 1017，应转到第 81 章并引用其报告/配置，不要用它回答 Vision-Exp 的历史结构。

官方材料在当前日期未给出 Vision-Exp 可确认的层数/结构，因此正确回答是保留未知；先查模型卡、配置/API 文档与发布日期，区分实验发布与稳定模型，再列可确认的输入/输出/计费/接口字段，不用相邻模型补齐。

### 85.6.2 “384 变成 1024，视觉架构扩大了吗？”

这两个数分别出现在历史发布公告和当前 API 指南中，描述图像 token 处理/计费规则。它们不能证明视觉 patch 数、encoder 层数或模型参数改变。若要论证架构升级，需要同一模型对象的版本化技术报告、配置或实现，以及能定位变更的对照。

384 和 1024 出现在不同日期/文档的图像 token 处理或计费规则中，描述 token 预算/压缩/计费，不是视觉编码器层数、patch size 或参数规模。比较架构扩大需看配置；比较成本才看 token 规则，两者不能混。

## 85.7 练习：重建 Vision-Exp 的版本与证据账本

只使用本章引用的官方发布页、更新日志、Vision 指南和定价页，完成以下任务：

1. 按日期写出 Vision-Exp 初次发布、V4.1-Flash 发布、1017 更新和当前旧 alias 路由，逐条标明来源。
2. 填好“release name、requested alias、served version、固定 checkpoint/config、benchmark harness”五列；不能被来源填充的字段写 `unknown`，并注明本轮检索范围。
3. 分别解释 384 与 1024 的来源和适用层次，列出至少两种把它们误写成模型架构结论的方式。
4. 写一段 100 字以内的回答，说明 Vision-Exp 是否公开了可复原的视觉 backbone；再写一句告诉读者应到哪一章查看 V4.1-Flash 的结构。

本练习是资料判读，不调用真实 API，不构成对服务请求或 benchmark 的本地复现。

## 85.8 书系分工与资料入口

本章用一个具体发布案例练习模型身份和架构证据分层，不承担 API 教程、图像预算计算、工具执行或 Agent 测评手册。继续阅读时，沿各册自己的读者任务进入相应内容。

### 85.8.1 相关章节各自回答什么问题

- [第二十一册第 81 章](81-deepseek-v4.1-flash-causal-encoder-decoder.md)：V4.1-Flash 的 CED、CSA2、视觉路径、配置与报告边界。
- [第六册第 10 章](../../book-06-llm-deployment/chapters/10-多模态部署.md)：图像/视频请求进入多阶段服务时的容量和发布问题。
- [第十五册第 3、4 章](../../book-15-multimodal-generative-models/chapters/03-vision-encoder.md)、[VLM 架构](../../book-15-multimodal-generative-models/chapters/04-vlm架构.md)：视觉编码及视觉语言模型内部结构。
- [第十七册第 10 章](../../book-17-agent-tool-use/chapters/10-agent评估.md)：Agent benchmark 的评估对象与评测条件。
- [第二十册第 22 章](../../book-20-agent-harness-runtime/chapters/22-openai-compatible-api边界.md)：兼容 API 的请求和响应合同。

### 85.8.2 来源版本与待核范围

- DeepSeek [Vision-Exp 2026-08-21 发布页](https://api-docs.deepseek.com/news/news260821/)、[API 更新日志](https://api-docs.deepseek.com/updates/)、[Vision 指南](https://api-docs.deepseek.com/guides/vision/)和[Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing/)分别支持历史发布、版本路由、当前图像合同和当前 served-model 声明。
- DeepSeek [V4.1-Flash Technical Report v1](https://arxiv.org/html/2609.19969v1)、[1017 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)和固定配置支持 V4.1-Flash 自身的架构分析，不用于补写 Vision-Exp。
- [Log Probability Tracking of LLM APIs（ICLR 2026）](https://openreview.net/pdf?id=hFxivbAgVP)支持 API 版本变化与复现性的通用背景；[MLflow 工程评测指南](https://mlflow.org/articles/llm-evaluation-harness/)仅作模型版本、提示与日期记账的实践组织参考。

官方 API 文档、价格和 alias 都会变化。后续维护时应重新核对相关页面日期；本章记载的是 2026-11-25 的核验状态。

## 本章面试题

**Q1：DeepSeek V4 Flash Vision-Exp 的发布名称能说明什么？**
回答要点：只能说明存在该实验/发布名称和对应官方说明；名称不证明固定架构/层数/视觉编码器。需要看模型卡、配置、API 文档和日期，区分实验发布与稳定服务。

**Q2：为什么旧 alias 的服务目标会随日期变化？**
回答要点：API alias 可能被重定向/更新到不同快照或模型（如从实验版到正式版），同一名称在不同日期的行为/模型不同；对比/引用必须记录日期、模型 ID/返回的 model 字段。

**Q3：384 与 1024 的 token 数变化是视觉架构扩大了吗？**
回答要点：它们可能只是图像 token 预算/计价/处理规则（历史公告 vs 当前 API 指南），不是视觉 patch/编码器参数量或层数变化；不能从计费 token 推断视觉架构。

**Q4：为什么只能把 V4.1-Flash 的结构归给 V4.1-Flash？**
回答要点：不同模型/版本的配置、层表、注意力/压缩和视觉路径可能完全不同；把某文档字段套到另一个模型会伪造事实。跨模型比较需各自固定配置。

**Q5：目前官方材料无法确认 Vision-Exp 层数时应怎样回答？**
回答要点：明确“截至访问日期，这些来源未给出可确认的层数/视觉配置”，不用相近模型或发行名称补齐；列可确认的事实（输入/输出模态、API 行为、token 规则）与未知。

**Q6：发布方 benchmark 结论为什么不能替代结构证据？**
回答要点：benchmark 测任务/协议/工具/预算下的行为，不揭示层/头/视觉编码器；能力可由训练/数据/工具/后训练造成。结构结论要模型卡/配置/论文。

**Q7：如何核对图像 token 预算与视觉输入路径？**
回答要点：查 API 文档的 image token 规则/resolution/tile/detail、模型卡输入模态和配置中的 visual encoder/projector；区分计费/处理预算与内部表示大小。

**Q8：模型身份/版本变化会怎样影响历史评测？**
回答要点：旧评测绑定的模型/接口/日期可能无法复现；新 alias/权重变化后分数不直接可比。需保存 output/model ID/请求日期和 API 版本。

**Q9：这类“Vision-Exp”案例的核心教训是什么？**
回答要点：对未披露/变化中的模型身份，保留未知和日期比猜测更有价值；先分层（模型/API/计费/harness），再给可验证结论和下一步查证来源。

**Q10：面试中怎样回答“Vision-Exp 的视觉架构是什么”？**
回答要点：先确认具体 model ID/日期，列出官方已披露输入/输出、token 规则和架构大类；对层数/编码器/融合路径说明来源不足、未知；不要用相邻模型补齐。
