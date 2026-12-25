# 第 27 章：SGLang Runtime 总览

上一章说明了 SGLang 要解决的工程问题。本章沿着一个真实请求往下走：应用把一段对话交给 SGLang 后，系统怎样整理请求、安排 GPU 计算、复用 KV cache，最后把生成结果交回应用。

先记住这条路径：**入口接收请求 → 整理对话和参数 → 排队与调度 → 执行模型 → 选择下一个 token → 返回结果并记录运行状态。** 这些步骤有时会交错运行；下文讲的是排查问题时有用的逻辑分层，不承诺每个版本都采用相同的进程数量或代码组织。

## 27.0 本讲范围与资料

本章讲 SGLang Runtime 的职责边界和请求路径，重点是读者遇到“首 token 慢、并发上来后排队、输出格式不合要求”时，知道该沿着哪些环节排查。不会逐行解释源码，也不把某一版内部类名当成永久接口。

资料按用途使用：SGLang 官方文档用于核对 API、离线引擎、结构化输出、attention backend 和监控能力；SGLang 论文用于理解最初的系统设计动机；当前 GitHub 源码只用于观察一种当前实现。官方在线文档和主分支会变化，涉及命令参数、指标名和进程布局时都要按部署版本复核。

- [SGLang 官方文档](https://docs.sglang.io/)
- [OpenAI 兼容 API](https://docs.sglang.io/docs/basic_usage/openai_api.md)、[native API](https://docs.sglang.io/docs/basic_usage/native_api.md)、[Offline Engine API](https://docs.sglang.io/docs/basic_usage/offline_engine_api.md)
- [结构化输出](https://docs.sglang.io/docs/advanced_features/structured_outputs.md)、[Attention Backend](https://docs.sglang.io/docs/advanced_features/attention_backend.md)
- [生产指标](https://docs.sglang.io/docs/references/production_metrics.md)、[可观测性](https://docs.sglang.io/docs/advanced_features/observability.md)
- [SGLang 论文](https://arxiv.org/abs/2312.07104)
- [本章研究证据与版本边界](../../research/book-24-llm-inference-engine/book24-sglang-runtime-overview-evidence-2026-12-09.md)

本文核对在线文档的日期为 2026-12-09。它们是滚动更新的文档，不代表所有旧版 SGLang 都具有相同参数或行为。

## 27.1 本章目标

读完后，你应该能够：

1. 说明 Runtime 在应用、API 服务和 GPU 模型执行之间负责什么。
2. 分清 OpenAI 兼容 API、native API、offline engine 和 frontend language 四种入口。
3. 按顺序讲清一条请求怎样变成 token、进入调度、执行生成，再返回客户端。
4. 用自己的话说清 scheduler、KV memory pool、RadixAttention、model runner、attention backend 和 sampler 的分工。
5. 遇到延迟或排队问题时，先找证据，再判断可能出问题的环节。

## 27.2 先给一张总览图

把一次请求当成餐厅的一张订单：前台确认订单格式，后厨安排工作台，厨师按步骤制作，出餐口把结果交给顾客。这个比喻只帮助理解职责，不表示 Runtime 内部真按单线程顺序处理。

```text
应用 / 客户端
    ↓  OpenAI 兼容 API、native API、Python 调用
接收请求、检查参数、准备对话输入
    ↓
Scheduler 安排等待和运行中的请求
    ↓
KV cache / Radix cache 管理已处理上下文
    ↓
Model runner 调用模型与 attention backend
    ↓
Sampler 选择 token，结构化约束可在此限制输出
    ↓
Tokenizer / streaming / API 把结果交回应用
```

**监控和日志贯穿各环节。** 当用户报告“回答慢”，不能只盯着 GPU 利用率：请求可能还没离开等待队列，也可能已经生成了很多 token，或被客户端网络缓冲。

## 27.3 Runtime 在 SGLang 系统中的位置

一个上线的 LLM 应用通常有三层：业务应用决定问什么、怎样检索和校验；Runtime 接收并执行生成请求；模型和 GPU 提供实际计算。SGLang Runtime 位于业务代码与模型执行之间，负责把多个调用变成可管理的推理工作。

例如，合同助手先从文档库取出相关段落，再请模型抽取续约日期。检索和权限检查属于业务应用；接收 prompt、调度推理、维护生成中的 KV 状态属于 Runtime；模型权重上的矩阵计算由 GPU 执行。把这几层混在一起，会导致排错方向错误：检索结果错了，不是调 sampler 能修复的。

SGLang 还提供编程接口，方便开发者编排多步生成。这个接口属于应用编排能力；Runtime 则负责让生成请求进入后端并执行。两者可以配合，但不是同一层。

## 27.4 SRT 是什么

SRT 是 **SGLang Runtime** 的简称。日常讨论里，人们有时用 SRT 指服务运行时整体，有时指某个具体运行模式或代码模块。交流时要问清楚上下文。

工程上可以先把它理解为“接收生成任务，并把任务安排到模型执行过程中的服务运行时”。HTTP 服务只是可能的入口之一。离线调用、不同 API 入口和不同前端模式也可能进入相近的后端推理能力。

有些版本或启动模式会把 HTTP、tokenizer、scheduler 等职责拆成多个组件或进程；另一些实现会调整边界。**不要只凭一个进程图来判断 SRT 的职责，也不要假定部署永远是固定的几个进程。**

## 27.5 四种入口：OpenAI API、native API、offline engine、frontend language

它们都能和 SGLang 生态中的生成能力打交道，但解决的问题不同。

| 入口 | 调用者通常是谁 | 适合场景 | 实际要确认什么 |
|---|---|---|---|
| OpenAI 兼容 API | 已有 OpenAI SDK 或 HTTP 客户端的应用 | 希望复用现有客户端接入服务 | 兼容哪些接口、模板怎样应用、流式响应格式是什么 |
| native API | 需要 SGLang 特定控制能力的客户端 | 直接调用 `/generate`、查询模型或服务状态、传入 token ID 等 | 当前版本支持的字段、参数校验和错误返回 |
| Offline Engine | Python 程序或批处理任务 | 不需要先启动 HTTP 服务，直接在程序中提交推理任务 | 显存生命周期、并发方式、同步/异步及流式调用方式 |
| frontend language | 需要编排多步、分支或并行生成的程序 | 把生成调用写进 Python 工作流 | 使用的后端在哪里；编排语法本身不等于模型服务 |

OpenAI 兼容 API 让接入方更容易复用已有调用方式，但“兼容”不等于所有 API 和边缘行为完全一致。native API 更接近 Runtime 自己提供的控制入口；官方文档把 `/generate` 描述为较底层的生成接口。Offline Engine 直接从 Python 调用引擎，适合离线批处理或自定义服务。Frontend language 提供程序表达方式，可以连接本地服务或其他后端；它不意味着任意 Python 程序都会自动获得 SGLang 的缓存和调度能力。

选入口时先看现有系统：如果已有 HTTP 服务和 OpenAI SDK，优先评估兼容 API；如果需要批量跑数据且不需要 HTTP，评估 Offline Engine；如果一个任务要生成多个候选、做分支再汇总，评估 frontend 的编排能力。最后再用你部署的具体版本验证接口字段和行为。

## 27.6 请求进入 runtime 后发生什么

先看逻辑步骤。实际实现可能把其中几步并行化，也可能由不同进程负责。

1. **接收和校验。** 检查请求格式、模型、输入长度、采样参数及服务状态。明显无效的参数可能在进入 GPU 调度前就返回错误。
2. **准备输入。** 对话接口通常要应用 chat template，再由 tokenizer 转成 token ID。较底层的调用也可能直接提供文本或 token ID。
3. **登记请求状态。** Runtime 记录请求标识、输入、输出限制、停止条件、是否流式等信息。
4. **排队和安排计算。** Scheduler 决定哪些请求进入下一轮计算，考虑运行中请求、待处理 prompt、可用的 KV 容量和服务限制。
5. **执行生成。** Model runner 调用模型；请求先处理输入 prompt，再逐步生成后续 token。Cache 命中时，匹配的历史前缀可能不必重新做完整 prefill。
6. **返回和收尾。** Tokenizer 把 token 转成文本或增量文本，API 返回流式片段或最终结果；请求结束后，运行状态和缓存按当前策略处理。

这条路径可以作为排查地图。例如，“服务收到请求但迟迟没有首 token”，就沿接收、排队、prefill 和首 token 返回的路径查，而不是一上来就换 attention kernel。

## 27.7 Request state：请求不是一段字符串

一个正在运行的请求需要保留很多信息。除了输入文本，还包括 token ID、采样设置、已生成的 token、停止条件、流式状态、错误状态，以及当前生成所需的 KV cache 位置等。

可以把请求状态想成一个配送单：它会记录要送什么、送到哪一步、剩下哪些操作。生成一旦拆成多轮执行，Scheduler 每轮都要能找到它，并判断是继续生成、暂时等待、已完成还是失败。

两个工程后果很直接：

- 请求数不是唯一的容量指标。输入很长、输出上限很大或对话历史很长的请求，可能比短请求占用更多运行资源。
- 取消、超时和客户端断连需要传回 Runtime。若请求虽然对用户已经无效、却仍在后端继续计算，资源就被浪费了；具体取消传播行为要按使用的 API 和版本验证。

## 27.8 Tokenization 和 chat template

模型不能直接读取“用户消息”这种抽象对象。Chat template 会把 system、user、assistant 等角色整理成模型训练时认识的输入格式，tokenizer 再把文本切成 token ID。

这一步会影响正确性和缓存命中。例如，两个请求看起来有同样的系统提示，但一个模板多了特殊 token、换行或不同的工具描述，最终 token 前缀就可能不同。Radix cache 比较的是模型输入中的 token 前缀，不是人眼觉得“意思相同”的文字。

接入时要做三项检查：模型与 tokenizer 是否匹配；chat template 是否符合模型预期；业务侧和服务侧是否重复套用了模板。重复套用可能让模型看到多余的角色标记，造成回答格式异常或缓存命中下降。

## 27.9 Sampling params：生成行为如何进入 runtime

Sampling parameters 是一次请求的生成设置，例如最大输出 token 数、temperature、top-p、top-k、stop 条件，以及需要时的结构化输出约束。它们告诉 Runtime“怎样选择和何时停止”，并不等于“给 Scheduler 下达了某种固定排队策略”。

参数会间接影响服务负载。输出上限很大，意味着请求可能运行更久；随机采样会影响生成内容；stop 条件可能让输出提前结束。它们都不能单独保证质量、延迟或吞吐。参数名称、默认值、合法组合也可能随 API 和版本变化。

实战中先区分两类问题：请求被拒绝，检查接口是否支持该字段、类型和取值；请求成功但输出行为不对，检查模板、采样设置、停止条件和模型本身。不要把所有异常都归结成 scheduler。

## 27.10 Scheduler 的核心职责

Scheduler 是 Runtime 中安排推理工作的关键组件。它持续回答几个实际问题：哪些请求还在等？哪些正在生成？下一轮要让哪些请求参与计算？输入 prompt 和已开始生成的请求怎样共同使用有限的计算和 KV 容量？

在线服务的请求长度不同、到达时间不同。Scheduler 需要在利用 GPU、控制排队和保护单个请求进展之间做取舍。具体策略、队列上限和批处理细节是版本与配置的一部分，不应只凭一个概念名称推断。

新人可以用这句判断职责：**Scheduler 负责“轮到谁、这轮做什么”，Model runner 负责“把这轮计算真正交给模型”。** Scheduler 排队很长时，优化 kernel 未必能降低用户看到的等待时间。

## 27.11 Prefill 调度

Prefill 是模型读取输入 prompt、建立后续生成所需状态的阶段。输入越长，通常要处理的 token 越多；系统还可能从 cache 中复用相同前缀的一部分工作。

假设客服助手每次都收到同一份较长的系统规则，后面的问题各不相同。若相同前缀以完全相同的 token 序列进入服务，prefix cache 有机会复用这部分已计算状态；如果模板或前缀内容变化，命中就会下降。

Prefill 的实战关注点包括：prompt 是否比预期长、并发长输入是否挤压其他请求、缓存命中是否符合预期、分块处理配置是否适合当前模型和硬件。Chunked prefill 可以改变长输入进入计算的方式，帮助控制资源竞争或显存压力，但也有调度取舍；具体参数与效果要按版本和负载实测。

## 27.12 Decode 调度

Decode 是模型逐步产生输出 token 的阶段。模型每生成一个新 token，后续步骤都要基于已保留的上下文继续运行。在线服务会把多个请求交替安排，所以一个请求不必独占 GPU 直到完整回答结束。

这解释了为什么短回答和长回答对服务的影响不同：长回答通常需要更多 decode 轮次，也会让请求状态维持更久。服务端既要尽量提高设备利用率，也要避免短请求被大量长请求拖得无法及时得到服务。

排查慢输出时，先看用户在等什么：首 token 一直没到，重点查队列和 prefill；首 token 很快、后续 token 很慢，重点查 decode 吞吐、并发竞争、输出长度和设备运行状态。不要用一个平均耗时掩盖这两种不同现象。

## 27.13 Memory pool：KV cache 从哪里来

模型生成时要保留已经处理过的上下文状态，避免每生成一个 token 都从头重算。KV cache 保存这些中间状态，是运行中的请求能够继续 decode 的重要资源。SGLang 的 memory pool 管理这些缓存所需的显存空间。

工程上，显存不是“只要模型权重能放下就够了”。权重、运行中请求的 KV 状态、临时计算空间和其他组件都会占用显存。并发、输入长度和输出长度变化时，可容纳的请求数也会变化。

当服务报显存不足或排队增加时，检查实际运行请求、上下文长度、模型与并行配置、显存分配策略和 cache 使用情况。不要只看启动时权重是否成功加载，也不要把某个固定的显存比例当成所有设备的最佳值。

## 27.14 RadixAttention 在 runtime 中的位置

RadixAttention 是 SGLang 用于组织和复用 KV 前缀缓存的一项重要设计。可以把它理解成一张按 token 前缀组织的缓存索引：新请求进来时，Runtime 找出与已有前缀相同的部分，复用可复用的 KV 状态，再为新内容继续计算。

比如很多合同抽取请求共用相同的任务说明和输出字段要求，只在合同正文上不同。任务说明若形成相同 token 前缀，缓存可能减少重复 prefill。缓存命中取决于模型、token 序列和缓存仍在可用状态等条件；语义相近但 token 不同，并不等于命中。

名字里有 Attention，容易让人误以为它就是执行 attention 矩阵计算的 GPU kernel。两者要分开：Radix cache 关注前缀查找和 KV 状态复用；attention backend 关注模型计算时采用哪类 attention 实现。缓存也不是无限且永久保留，容量压力下需要回收，命中率必须结合显存与负载观察。

## 27.15 Model runner 负责什么

Model runner 接收 Runtime 已经安排好的计算工作，准备模型所需的数据并执行 forward。它与模型实现、设备和并行配置协作，最终在 GPU 上完成一次或一批模型计算。

用餐厅比喻，Scheduler 像排单，Model runner 像按排好的单子安排厨师开工。若数据搬运、并行通信或模型执行出问题，Scheduler 本身不一定是根因。定位时要把“请求没排上”和“已经排上但模型计算慢”分开。

代码中的类名、进程归属和调用接口可能改变；稳定的理解是它承担从调度结果到模型执行之间的职责。

## 27.16 Attention backend 和 kernel

Attention backend 决定模型计算中的 attention 部分由哪种实现执行。不同实现对 GPU 架构、模型形状、输入长度、KV cache 格式和并行方式可能有不同要求。

因此，“换一个 backend 就一定更快”不是可靠的工程结论。某个 backend 在一类模型和硬件上表现好，换了 GPU、精度、上下文长度或服务负载后，结果可能不同。SGLang 官方文档也列出多个 backend，并说明可用性和选择会受平台与配置限制。

如果要调整 backend，先确认目标版本支持当前模型、硬件和配置，再用贴近线上请求分布的负载对比延迟、吞吐、显存和错误率。先做小流量验证，遇到数值或稳定性问题时能够回滚。

## 27.17 Sampler：logits 到 token

模型 forward 产生的是对词表中候选 token 的分数。Sampler 根据请求的采样设置和当前生成状态，选出下一个 token。这个 token 随后会成为下一轮生成的上下文，直到遇到停止条件或达到输出上限。

因此，Sampler 的工作不等于“模型写完一整段话后再挑一个答案”。它参与逐 token 的生成过程。temperature、top-p、stop 等设置会影响选择或停止行为；具体定义以正在使用的 API 文档为准。

如果模型输出多了结束标记、提前停止或文本重复，先核对采样参数和模型模板，再排查是否有业务层截断。只调 scheduler 通常不能解决输出策略问题。

## 27.18 Structured output 在 runtime 里的位置

结构化输出要求模型遵守一种格式，例如符合 JSON Schema、正则表达式或语法规则。SGLang 可以通过 grammar backend 等机制，在生成过程中限制下一步可选 token，使输出更容易符合指定语法。

这能解决“字段括号不闭合、JSON 结构不符合 schema”一类问题，但**格式正确不代表事实正确**。模型仍可能把合同日期抽错，或者在允许的字段里填入没有根据的值。应用需要继续做业务校验，例如日期解析、字段取值范围检查和来源段落核对。

项目还要确认当前版本支持的约束类型、grammar backend 和 API 参数。不要把结构化解码当成通用事实校验，也不要假设不同 backend 的实现和性能完全相同。

## 27.19 Streaming 输出

Streaming 会把生成中的文本分片发回客户端。用户因此能较早看到回答开始，而不是等模型生成完全部内容后才收到一次完整响应。

流式体验由多段链路共同决定：Runtime 何时产出 token、tokenizer 何时形成可显示文本、服务端何时发送分片、代理和网络是否及时转发、客户端是否及时刷新界面。服务端生成很快，如果中间代理缓冲了响应，用户仍可能觉得没有流式效果。

排查时对齐服务端首 token 时间、首个响应分片到达时间和客户端显示时间。还要覆盖客户端取消、连接中断和流式错误场景，确认请求是否能及时结束以及错误怎样传回调用方。非流式调用通常只有最终响应，对用户隐藏了中间进度。

## 27.20 Offline engine 为什么重要

Offline Engine 让 Python 程序可以直接调用推理引擎，不必先把服务包装成 HTTP 接口。它适合离线数据处理、批量生成、评估流程或自定义服务内部的推理调用；官方接口支持的同步、异步、流式方式应按当前版本文档核对。

例如，团队每天夜间要对一批文档抽取字段，可以把数据处理程序和 Offline Engine 放在同一工作流里，减少自己维护 HTTP 客户端和服务地址的工作。但这不会自动解决显存隔离、并发控制、重试、资源清理和任务恢复问题，这些仍是工程设计的一部分。

在线多团队共享模型、需要负载均衡和访问控制时，HTTP 服务往往更方便接入和运维；单机批处理或自定义集成则可以评估 Offline Engine。选择依据是系统边界和运维需要，不是“离线一定更快”。

## 27.21 SGLang Runtime 和 vLLM Runtime 的相似点

两者都要解决同一类服务问题：接收请求、处理模型输入、调度并发推理、管理 KV cache、执行模型、生成 token、返回流式或完整结果，并暴露运行指标。

因此，很多工程经验可以迁移：先把首 token 与后续 token 延迟分开；按队列、prompt 长度、输出长度和显存使用定位瓶颈；用相同模型、相同请求分布和相同硬件做对照；上线前检查错误率和资源边界。

相似不代表接口、默认配置或指标名称一致。迁移时要逐项核对模板、采样参数、缓存语义、并行配置、限制条件和错误行为。

## 27.22 SGLang Runtime 和 vLLM Runtime 的差异点

SGLang 的系统设计突出 RadixAttention/prefix cache 复用，也提供用于表达多步生成程序的 frontend。vLLM 的设计和工具链有自己的重点。两者都持续演进，并在 API、缓存、调度和结构化输出能力上不断扩展，不能把它们描述成“一个只能处理简单请求、另一个只能处理复杂程序”。

选型时用你的工作负载做对照：请求是否共享长前缀；是否要编排分支或多步生成；使用哪些模型和硬件；需要哪些兼容 API；团队熟悉哪套部署与监控工具；真实负载下的延迟、吞吐、成本和稳定性如何。

可靠的比较实验要固定模型版本、输入和输出分布、并发、硬件、精度、缓存预热方式和服务配置。报告测试环境与指标定义。单次跑分或论文中的某个结果不能直接证明某个 Runtime 在你的线上流量下必然胜出。

## 27.23 一个请求的端到端例子

以合同助手为例：应用已经检索到一段合同正文，请 Runtime 抽取供应商、开始日期和自动续约条款，并返回结构化结果。应用共用一段较长的任务说明，客户端希望逐步收到输出。

| 阶段 | Runtime 或应用在做什么 | 出问题时先看什么 |
|---|---|---|
| 应用准备 | 拼接任务说明、合同正文和字段要求 | 检索内容是否相关；正文是否过长或被截断 |
| API 入口 | 客户端通过兼容 API 或 native API 提交请求 | 请求字段、模型名称、鉴权、错误码 |
| 模板与 tokenizer | 对话消息转成模型输入 token | chat template 是否重复或与模型不匹配 |
| 排队与 prefill | Scheduler 安排请求读取 prompt；相同 token 前缀可能命中 cache | 队列深度、输入长度、cache 命中与显存压力 |
| Decode 与约束 | Model runner 继续生成；Sampler 按设置选择 token，grammar 可限制格式 | 首 token 与后续 token 延迟、输出上限、约束是否被支持 |
| 输出与验证 | Runtime 分片返回 JSON；应用解析、检查日期和来源 | 服务端是否发出分片；客户端是否缓冲；业务校验是否通过 |

这个例子划清了 Runtime 和业务应用的边界：Runtime 可以帮你生成符合格式的 JSON，但业务代码仍要判断合同内容是否支持该日期。也可以看到，重复任务说明可能有缓存收益，但是否命中必须从实际 token 前缀和运行指标确认。

## 27.24 SGLang Runtime 的关键指标

先关注四类信号，不要一次塞进几十个 dashboard 面板：

| 信号 | 它回答的问题 | 读数偏高或异常时的第一步 |
|---|---|---|
| 队列深度、等待请求数 | 请求有没有排队，入口是否过载 | 对照到达流量、并发上限、阶段队列和错误码 |
| TTFT（首 token 延迟） | Runtime 从接到请求到首个 token 输出用了多久 | 分开看排队、输入处理、prefill；再单独核对代理和客户端展示时间 |
| TPOT/ITL（后续 token 间隔） | 首 token 后，模型持续输出是否顺畅 | 检查 decode、输出长度、并发竞争和客户端接收 |
| Cache 命中、token 用量、GPU/显存 | 计算与 KV 资源是否符合预期 | 检查前缀是否完全相同、请求长度、显存压力和设备状态 |

当前官方生产指标文档列出 Prometheus 指标，例如 TTFT、端到端延迟、运行请求数、排队请求数、prompt/generation token 数和 prefix cache 命中率；文档要求启动时启用 `--enable-metrics`，然后从配置好的服务地址读取 `/metrics`。指标名、标签和定义会随版本变化，应以部署版本的输出为准。当前文档对流式 TTFT 的描述是从 API server 创建请求到首个经过 detokenization 的输出；它不等于代理、网络和浏览器都完成展示的应用端端到端时间。排查体验问题时，应把这些时间点分别记录。

可以用下面的排查顺序：

1. **TTFT 高，队列也高：** 先看入口流量、并发限制和调度压力。
2. **TTFT 高，队列不高：** 检查输入长度、模板/tokenizer、prefill、cache 命中和模型计算。
3. **首 token 正常，后续间隔变大：** 检查 decode 负载、输出长度、设备利用与资源竞争。
4. **Runtime 指标正常，用户仍觉得卡：** 对齐网关、网络和客户端展示时间，确认代理没有缓冲流式响应。

官方可观测性文档说明，默认不记录请求正文；若为了排障启用请求日志或 dump/replay，应控制数据权限、留存时间和访问范围，因为请求可能含有用户或业务敏感内容。不要为了“看得更多”就在生产环境长期记录全部 prompt。

## 27.25 常见误解

| 误解 | 更准确的理解 |
|---|---|
| Runtime 就是 HTTP Server | HTTP 是一种入口；后面还有状态、队列、调度、缓存、执行和输出职责。 |
| 每个版本都是同一张进程图 | 进程边界会随版本和运行模式变化；应先看概念职责，再核对当前实现。 |
| RadixAttention 就是 attention kernel | 它强调按前缀组织和复用 KV cache；attention backend 才是模型计算实现的一部分。 |
| 命中 prefix cache 就没有计算成本 | 复用能减少部分重复 prefill，但仍要处理未命中的 token、decode 和缓存管理。 |
| JSON Schema 能保证答案正确 | 它约束格式；事实和业务含义仍要由应用校验。 |
| Streaming 会减少模型总计算量 | 它改变结果送达方式和用户等待体验，不等于少生成 token。 |
| 换 backend 一定能提速 | 效果取决于模型、硬件、配置和请求分布，必须验证稳定性与性能。 |

## 27.26 面试官会怎么问

**问题一：一条 SGLang 请求从客户端到 GPU，经过哪些关键环节？**

回答时按职责顺序讲：入口解析 → 模板与 tokenization → 请求状态和排队 → Scheduler 安排 prefill/decode → KV cache 与模型执行 → sampler/结构化约束 → streaming 或最终响应。补充说明实际实现可以并行或拆成不同进程。

**问题二：RadixAttention 是什么？它和 attention backend 有什么区别？**

解释它如何按 token 前缀查找并复用 KV 状态；再说明 attention backend 负责模型 forward 中的 attention 计算实现。用“重复系统提示可能复用 prefill”举例，并指出缓存受到前缀一致性和容量回收影响。

**问题三：TTFT 很高，你会怎样定位？**

先看队列和入口错误，再比较服务端 TTFT 与应用端端到端时间；然后检查输入长度、模板、prefill、cache 命中和 GPU 状态。若首 token 正常、后续 token 慢，则把重点转到 decode 和请求长度。

**问题四：结构化输出能不能保证业务结果正确？**

不能。它能限制生成格式或语法；日期是否在合同中出现、字段是否符合业务规则，需要应用代码或人工校验。

## 27.27 标准回答模板

面试中可以这样回答，再结合面试官追问补充实现细节：

> 我会把 SGLang Runtime 看成生成请求的执行和资源管理层。请求可以通过 OpenAI 兼容 API、native API 或 Offline Engine 等入口进入；系统会准备模型输入，维护请求状态，由 Scheduler 协调 prefill 和逐 token decode，并管理 KV cache。Model runner 把调度好的工作交给模型和 attention backend 执行，sampler 按请求设置选出 token，最后通过 streaming 或完整响应返回。Radix cache 可以在相同 token 前缀仍可复用时减少重复 prefill，但受缓存容量和回收影响。排查慢请求时，我会分开看队列、TTFT、后续 token 间隔、输入/输出长度、cache 命中和 GPU/显存，再判断瓶颈是在入口、排队、prefill、decode 还是客户端链路。具体进程布局、API 字段和指标定义，我会按部署版本核对。

这段回答的重点是讲清职责和排查顺序。若面试官要求性能结论，再补充具体模型、GPU、负载、配置和对照实验，避免空口说“某框架一定更快”。

## 27.28 小练习

1. 画出你熟悉的一种 API 请求路径，在入口、排队、prefill、decode、输出五处各写一个可能的故障。
2. 设计一张最小监控面板：至少包含队列深度、TTFT、后续 token 间隔、输入/输出 token 数、cache 命中和 GPU/显存状态。解释每项指标能帮你回答什么问题。
3. 用一段长 system prompt 和两条内容不同的用户请求，说明什么条件下前缀可能复用，哪些变化会让 token 前缀不同。
4. 给合同抽取 API 增加 JSON Schema 后，再列出三条应用层校验规则，证明“格式正确”和“答案可信”不是一回事。
5. 比较在线 API 与 Offline Engine：按团队共享、鉴权、批处理、资源隔离和任务恢复列出选择理由。

## 27.29 本章总结

SGLang Runtime 把应用提交的生成任务变成可调度、可执行、可观测的推理工作。理解它时，沿着请求路径看入口、输入整理、请求状态、Scheduler、KV cache、模型执行、采样和输出；排障时用队列、TTFT、后续 token 间隔、缓存和设备状态找到问题所在。

要带走的三个判断是：**SRT 不只是 HTTP Server；Radix cache 管理前缀 KV 复用，不等于 attention kernel；格式约束可以保证结构，不能代替业务事实校验。** 参数、指标和进程实现都要对照实际部署版本确认。

## 本章面试题

**Q1：SGLang Runtime 的总体结构和请求流是什么？**
回答要点：API/前端/请求校验/tokenizer/语法/KV 前缀→Scheduler/队列/批/预算/内存管理→Runtime/worker/模型执行/attention/采样/受限解码→流式/输出/指标/取消→释放/缓存树；多机/TP/通信/多模型组件依版本。

**Q2：SGLang runtime 里的 tokenizer manager/调度器/worker 等角色？**
回答要点：常见实现含前端/TokenizerManager/请求/语法/流式、Scheduler/队列/批/KV/Radix 树/资源/策略、TpWorker/ModelRunner/模型/kernel/并行、Detokenizer/输出、Router/多实例；名称/划分随版本，但控制/调度/执行/协议/状态责任需辨认。

**Q3：SGLang runtime 的调度循环怎样与执行重叠？**
回答要点：调度/CPU tokenize/语法/KV/批决策与 GPU forward/采样/streaming 通过异步/队列/线程/进程重叠，减少 CPU/内核空泡；需正确处理请求状态/版本/取消/内存/依赖/背压/错误；overlap 不等于跳过同步/一致/正确性；版本实现/配置影响。

**Q4：SGLang 的前端 DSL/API 与 runtime 的边界是什么？**
回答要点：前端/DSL 描述生成/工具/多模态/约束/控制流/请求编排（可能编译为引擎调用）；runtime 管请求/调度/KV/模型/执行/流式/资源；DSL 不直接改 GPU/权限/网络，依赖 runtime 支持/版本/编译/安全/调试/限制。

**Q5：SGLang 的 prefix/Radix 状态在 runtime 中怎样管理？**
回答要点：Radix 树记录 token 前缀/KV 节点/子节点/引用/共享/分支/长度/块；请求进来查找/插入/共享/复制/COW/删除/淘汰；调度与 KV 内存/块/请求生命周期/多轮/权限/版本一致；树/缓存/锁/并发/容量/正确性/性能。

**Q6：SGLang 如何支持多模型/多模态/工具/Agent？**
回答要点：前端/运行时/worker 支持多请求/模型/图像/音频输入/工具/结构化/多轮/Agent 协议/路由/分离；需模型/编码/预处理/token 预算/KV/缓存/工具权限/状态/恢复/隔离/观测/版本；功能/支持程度依版本/模型/配置，非自动生产安全/质量。

**Q7：SGLang 分布式/多 GPU/多机怎样扩展？**
回答要点：TP/PP/EP/DP/多实例/router/PD/分离/多节点网络/通信/NCCL/KV 传输/前缀共享/调度；拓扑/带宽/延迟/KV 一致/故障/worker/角色/路由/版本；不是单机 runtime 加卡免费，需配置/压测/排障/容量。

**Q8：SGLang runtime 的指标/可观测/调试入口有哪些？**
回答要点：请求队列/状态/批/token/Token 数/TTFT/TPOT/吞吐/KV/Radix 命中/前缀/显存/worker/TP/语法失败/重试/流式/取消/错误/日志/trace；版本/参数/配置/metrics endpoint，结合 vLLM/OpenTelemetry 等；需口径/隐私/采样/关联/仪表板/告警。

**Q9：SGLang runtime 常见性能/正确性问题？**
回答要点：Radix/KV 树错误/共享冲突/内存泄漏/驱逐/COW；调度/overlap/队满/背压/长请求/批/KV 不足；语法/约束解码卡/错误/模型/tokenizer/版本；多模态/工具/流式/取消/状态；多 GPU/网络/故障；升级/配置/参数/依赖；需测试/隔离/回滚/日志。

**Q10：面试中怎样走查一个 SGLang runtime 请求？**
回答要点：前端请求/校验/tokenize/模板/语法→Scheduler/队列/批/KV/Radix 命中/预算→Worker/模型/prefill/decode/受限采样→Detokenizer/stream/usage/错误/取消→缓存/释放/指标；标状态/资源/并发/失败/版本/与其他组件接口，说明边界和取舍。
