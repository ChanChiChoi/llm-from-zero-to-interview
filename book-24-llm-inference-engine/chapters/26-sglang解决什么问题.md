# 第 26 章：SGLang 解决什么问题

前面几章讲了 vLLM 如何管理 KV cache、调度请求和扩展 serving。现在转到 SGLang。

先看一个常见业务：用户上传合同后，系统要识别合同类型，检查几个风险点，必要时查内部规则，最后返回一份 JSON 报告。模型会被调用多次，部分步骤可以并行，很多请求还会重复使用同一段系统指令和流程规则。

这类问题不只是“怎样把一次 generate 跑快”，还包括“怎样描述这些模型调用之间的关系，并让服务系统有机会复用共同的上下文”。SGLang 的原始研究就从这里切入。今天的 SGLang 也已经是一个通用生产 serving framework，因此不能把它简单概括成“只服务 agent 的框架”。

## 26.0 本讲范围与资料

本章把三个层次分开讲：

1. **研究动机**：SGLang 的论文为什么关注多步、带分支和有结构约束的 LLM 程序。
2. **框架实现**：前端如何表达生成、分支和控制流；runtime 如何处理 KV cache 复用和结构化输出。
3. **性能证据**：论文和文档说明能力，不等于你自己的模型与流量一定会更快；真实效果要按目标 workload 测量。

主要资料：

- [SGLang 论文，NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html)：原始研究问题、frontend/runtime 分工、RadixAttention 和研究评估。
- [SGLang 官方文档](https://docs.sglang.io/)：当前项目的 serving 定位。
- [SGLang Frontend Language](https://docs.sglang.io/docs/references/frontend/frontend_tutorial.md)：Python 风格的生成、分支与并行表达。
- [SGLang Structured Outputs](https://docs.sglang.io/docs/advanced_features/structured_outputs.md)：JSON schema、regex、EBNF 等结构约束。
- [SGLang OpenAI-Compatible APIs](https://docs.sglang.io/docs/basic_usage/openai_api.md)：面向普通客户端的服务接口。
- [Radix Cache 与淘汰策略](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy.md)：缓存空间不足时如何回收前缀。

官方文档会持续更新。这里引用的当前接口按 2026-12-09 可见文档核对；具体部署要查使用版本对应的文档。本章不把研究论文中的加速结果写成通用性能承诺。[本章研究证据记录](../../research/book-24-llm-inference-engine/book24-sglang-problem-framing-evidence-2026-12-09.md)

## 26.1 本章目标

读完后，你应该能用一个业务流程讲清楚：

1. SGLang 最初为什么关注多次模型调用、分支和结构化输出。
2. 普通 HTTP API 与能表达多步流程的前端接口有什么区别。
3. RadixAttention 为什么适合有共享前缀的调用。
4. 结构化生成能保证什么，不能保证什么。
5. 哪些 workload 值得评估 SGLang，哪些场景可能看不到明显收益。
6. 为什么“论文里快”不能直接变成“我的线上服务一定快”。

## 26.2 从 vLLM 的问题意识说起

可以先用问题来理解，不用背框架名称：

- vLLM 的经典切入点是：许多请求同时到来时，怎样更有效地管理 KV cache、组成动态 batch、持续使用 GPU。
- SGLang 原始论文的切入点是：一个业务流程包含多次模型调用时，怎样把共享前缀、分支和输出约束交给系统处理。

这是研究侧重点的区别，不是严格的能力分界。vLLM 后续也支持 prefix caching 等能力；当前 SGLang 官方文档也把它定位为从单卡到分布式部署的通用 serving framework，并提供 OpenAI-compatible API。[vLLM Prefix Caching](https://docs.vllm.ai/en/v0.32.0/design/prefix_caching/)；[SGLang 官方文档](https://docs.sglang.io/)

| 比较角度 | vLLM 的典型讲解入口 | SGLang 原始论文的典型讲解入口 |
|---|---|---|
| 从哪里看问题 | 多个请求怎样高效共享 GPU 和 KV cache | 多次模型调用怎样组成一个可执行的程序 |
| 会遇到什么结构 | 请求排队、动态 batch、prefill/decode、KV block | 多步生成、分支、共享上下文、结构约束 |
| 代表性机制 | PagedAttention、continuous batching、prefix cache | 前端语言、RadixAttention、structured decoding |
| 生产使用方式 | 可通过兼容 API 部署服务 | 既可作为通用 serving，也可用前端接口组织多步流程 |

面试时可以说“问题重心不同”，不要说“一个只能做聊天、另一个只能做 agent”。具体能力要比较指定版本、配置和 workload。

## 26.3 复杂 LLM 程序是什么

合同审核这个例子里，业务步骤可能是：

| 步骤 | 系统做什么 | 会不会再次调用模型 |
|---|---|---|
| 识别合同类型 | 根据合同文本判断类型 | 会 |
| 检查风险点 | 并行检查金额、期限、责任条款 | 会，多个分支 |
| 查内部规则 | 把前面得到的条款交给搜索系统 | 由业务代码调用工具 |
| 汇总报告 | 把检查结果组织成固定 JSON | 会 |

这就不是“一个 prompt 进来、一次回答出去”。它是一个带状态的流程：前一步输出会影响后一步；有些分支可以同时跑；某些步骤还要调用搜索或数据库。

SGLang 论文把这种多次调用、控制流和结构化输入输出的应用称为 language model programs。这个词听起来像学术术语，放到工程里就是“用程序安排模型何时调用、拿什么上下文调用、结果交给谁”。[SGLang 论文](https://arxiv.org/abs/2312.07104)

## 26.4 为什么普通 serving API 不够表达这些程序

普通 OpenAI-compatible 请求很适合让应用提交一次对话并拿回结果。复杂流程当然也可以由业务服务循环调用这个 API 来实现。

区别在于：如果业务服务把每一步都拆成彼此独立的 HTTP 请求，模型 serving runtime 通常只看到一条条请求。它未必知道这些请求来自同一份合同、共享同一段上下文，或者属于一组可以并行的分支。

这会让业务侧自己承担更多工作：

- 保存每一步的中间结果和上下文。
- 决定哪些模型调用可以并行。
- 处理失败重试和超时。
- 让共享前缀尽量一致。
- 处理 JSON 不合法后的解析与重试。

这不表示普通 API 做不到这些应用，而是编排结构由调用方管理。SGLang 的前端接口提供一种方式，把模型生成和部分控制流表达给 runtime；在能力匹配的本地 runtime 上，系统就有机会利用这些结构。外部 API 的行为和可优化能力仍由对应服务决定。

## 26.5 SGLang 的核心思想：前后端协同设计

可以把 SGLang 分成两个部分：

| 部分 | 初学者可以怎样理解 | 在合同流程中的例子 |
|---|---|---|
| Frontend language | 写清模型何时生成、结果存在哪里、哪些步骤并行或分支 | 把三项风险检查写成三个可并行的生成任务 |
| Backend runtime | 接收生成任务，安排执行，并管理它支持的缓存和解码能力 | 复用共同前缀，调度生成，处理结构约束 |

当前 Frontend Language 文档展示了 Python 风格的 function、gen、fork 和普通 Python 控制流；其中 gen 可以非阻塞地发起生成，fork 可启动并行 prompt。[Frontend Language](https://docs.sglang.io/docs/references/frontend/frontend_tutorial.md)

这里的关键不是“所有 Python 代码都被 runtime 神奇优化”。业务代码仍需要正确处理数据库、搜索、权限和工具返回；runtime 能优化哪些模型调用，要看调用方式、后端类型和实际配置。前端把关系表达出来，是系统获得优化机会的第一步，不是性能保证。

## 26.6 RadixAttention 解决什么问题

合同审核会重复使用一段共同上下文：系统指令、风险检查标准和合同正文。不同风险检查只在后面追加各自的问题。

可以把它想成一棵分叉的路径：

| 路径部分 | 例子 |
|---|---|
| 大家共用的起点 | 系统指令 + 合同正文 |
| 分支 A | 检查付款金额 |
| 分支 B | 检查违约责任 |
| 分支 C | 检查终止条件 |

模型处理 prompt 时会为前面的 token 计算 KV 状态。相同前缀再次出现时，如果这些 KV 仍在缓存里且请求条件兼容，就可以复用已经算过的部分，少做一遍相同的 prefill。

RadixAttention 的直觉是用 radix tree 组织这些前缀，支持查找最长的共享部分，并在需要时插入或淘汰缓存。它不是另一种 attention 数学公式，而是围绕 KV cache 复用设计的 runtime 机制。[SGLang 论文](https://arxiv.org/abs/2312.07104)

工程上要记住两个条件：

1. 缓存匹配看的是实际 token 前缀是否相同，不是两段文字“意思差不多”。
2. 缓存需要占用有限的 KV 空间；缓存池有压力时，前缀可能被淘汰，之后就要重新计算。[Radix Cache 淘汰策略](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy.md)

## 26.7 为什么 radix tree 比单个 cache key 更适合复杂程序

假设三项风险检查都用同一份合同正文，但后续问题不同。如果只按“完整 prompt 的整体 key”查缓存，三个完整请求彼此不同，系统不容易直接利用它们共同的开头。

树结构可以把共用的部分放在前面，分歧后再分叉：

- 根部保存系统指令和合同正文。
- 分支 A 接付款问题。
- 分支 B 接违约问题。
- 分支 C 接终止条款问题。

同一业务还可能再增加一层，例如每个检查任务并行生成两个候选答案。共享关系变成“公共根节点下面有多个分支”。Radix tree 能按前缀组织这类结构；完整 key 的命中通常只能回答“这一整条序列是否相同”。

这不是说哈希表不能做缓存。哈希表很适合完整 key 查找；radix tree 的优势在于按前缀查找、渐进插入以及共享分支的管理。具体实现仍要看所用 SGLang 版本。

## 26.8 SGLang 为什么强调 structured generation

风险检查结果如果要交给后端系统，往往需要固定字段，例如“风险类型、条款位置、说明、建议动作”。如果模型输出多了一段解释文字，或者 JSON 字段结构不符合要求，后续程序就可能解析失败。

传统方式是让模型自由输出，再 parse；不合法就重试或让另一个模型修复。Structured generation 则是在生成过程中限制允许的格式，例如用 JSON schema、regex 或 grammar 约束输出。

它能解决的是“输出结构是否符合指定约束”，不能保证字段内容是真实、完整或判断正确。比如输出是合法 JSON，也可能把合同金额识别错。当前 SGLang 文档列出了 JSON schema、regex 和 EBNF 等约束，并说明有多个 grammar backend；不同版本与 backend 支持范围可能变化。[Structured Outputs](https://docs.sglang.io/docs/advanced_features/structured_outputs.md)

工程验收要分两层：

- 格式校验：能否按 schema 解析，必填字段和类型是否符合约束。
- 业务校验：合同条款、金额和建议是否正确，是否需要人工复核。

## 26.9 SGLang 面向哪些 workload

先看工作负载是否真的有 SGLang 原始设计关注的结构：

| 业务特点 | 为什么值得评估 |
|---|---|
| 多次模型调用 | 前一步结果会进入后续调用 |
| 多个分支共用长 prompt | 有机会复用共同前缀的 KV |
| 同一流程有并行检查 | 前端可表达并行生成 |
| 输出要符合固定格式 | 可以评估 constrained/structured generation |
| 多轮对话反复使用历史 | 有机会复用会话上下文 |

Agent、self-consistency、Tree-of-Thought、few-shot、RAG、多轮对话和结构化抽取都可能具有其中一些特征。但名称不决定收益：一个叫 agent 的服务，如果每次调用的 prompt 完全不同、输出又很长，缓存收益也可能很有限。

## 26.10 SGLang 和 vLLM 的区别：先给直觉

先用一句容易记的话概括：

> vLLM 和 SGLang 都是生产推理 serving 系统；SGLang 原始论文特别强调把多步模型程序和 runtime 优化放在一起设计。

不要把它背成“vLLM 只处理单请求，SGLang 才能做多步程序”。vLLM 也有 prefix caching 等能力；SGLang 当前也可以作为兼容 API 的普通模型服务。[vLLM Prefix Caching](https://docs.vllm.ai/en/v0.32.0/design/prefix_caching/)；[SGLang OpenAI-Compatible APIs](https://docs.sglang.io/docs/basic_usage/openai_api.md)

实际比较时可以按这个表来问：

| 你要解决的问题 | 要比较什么 |
|---|---|
| 普通单轮在线服务 | 模型支持、部署成熟度、吞吐、TTFT/TPOT、运维能力 |
| 多步调用和共享前缀 | 编排方式、缓存命中、跨调用的状态复用 |
| 结构化输出 | 支持的 schema/grammar、输出质量和延迟 |
| 多 GPU 或新硬件 | 当前版本支持、拓扑、稳定性和资源效率 |
| 迁移已有客户端 | API 兼容、客户端改造量、故障处理方式 |

框架名称只能缩小候选范围。最终要用同一模型、硬件、请求分布和 SLO 对照验证。

## 26.11 为什么自动 KV cache 复用很重要

以 self-consistency 为例：同一道题要生成多个候选答案。每次候选都需要相同的系统说明、题目和 few-shot 示例，只在采样路径上不同。

如果每次都重新处理公共前缀，服务会重复做同一段 prefill。能复用时，系统可以从已有前缀状态继续处理后面的分支。多轮对话、长文档问答和多项并行检查也有类似机会。

收益取决于共享前缀占多少、缓存是否还在、生成输出有多长。原始论文的实验也显示，减少重复 prefill 更容易帮助短输出；如果长输出的 decode 占主要时间，复用前缀带来的整体变化可能小得多。[SGLang 论文](https://arxiv.org/abs/2312.07104)

所以评估缓存时至少要回答：

1. 真实流量里有多少请求共享了多少 token？
2. 这些前缀在后续请求到达时是否仍留在缓存？
3. 命中后 prefill 时间是否缩短？
4. 缓存占用是否挤压了其他活跃请求？
5. 调度是否为了缓存命中而影响公平性或尾延迟？

## 26.12 SGLang 的前端语言解决什么痛点

业务代码里常见的模型流程，是先调用一次模型、保存结果，再拼上下文调用第二次。如果这些调用都被包装成独立 HTTP 请求，runtime 看到的关系就少一些。

SGLang Frontend Language 提供了几类简单表达：

| 前端表达 | 对工程师意味着什么 |
|---|---|
| gen | 在指定上下文里请求模型生成，并把结果放进程序状态 |
| fork | 从已有状态分出多个候选或检查分支 |
| Python 条件判断 | 根据模型输出或工具结果决定下一步 |
| 并行发起生成 | 不必等待前一个分支全部结束后才启动下一个 |

工具调用仍由应用代码或相应组件执行。例如模型选了“查询订单”，业务服务要真正访问订单系统，再把结果交给后续生成。前端语言帮助描述模型流程，不会替代业务权限、数据访问和工具故障处理。[Frontend Language](https://docs.sglang.io/docs/references/frontend/frontend_tutorial.md)

## 26.13 OpenAI-compatible API 和 SGLang language 的关系

它们解决的不是同一层问题：

| 接口 | 适合谁 | 常见用途 |
|---|---|---|
| OpenAI-compatible API | 已有应用、SDK 或服务调用方 | 提交一条 chat/completions 请求，获取模型响应 |
| SGLang Frontend Language | 负责组织多步模型程序的 Python 开发者 | 表达多次生成、并行分支、状态和控制流 |

普通 API 并不等于只能做简单应用。业务服务可以用 API 自己实现 agent 循环；此时循环和中间状态由业务服务管理。Frontend Language 提供另一种表达方式，可以把部分生成结构交给 SGLang 前端与支持它的 runtime。

官方 Frontend Language 文档也说明，默认后端可以连接本地服务或 OpenAI 等 API endpoint。连接外部 API 时，仍需按该后端能力判断有哪些 runtime 优化能用；不能因为程序写在 SGLang 前端里，就默认外部模型的 KV cache 也由本地 SGLang 管理。[Frontend Language](https://docs.sglang.io/docs/references/frontend/frontend_tutorial.md)；[OpenAI-Compatible APIs](https://docs.sglang.io/docs/basic_usage/openai_api.md)

## 26.14 SGLang 不是解决所有问题的银弹

用 SGLang 之前，先看它要优化的部分在业务总耗时里占多大：

- 如果服务主要是短 prompt、单次调用，前端语言和跨调用缓存可能不是主要收益来源。
- 如果 prompt 重复很多、模型调用多次，复用前缀可能有价值，但要看缓存命中和 KV 空间。
- 如果输出很长，decode 可能占主要耗时，单靠减少 prefill 不一定能明显改善总耗时。
- 如果系统瓶颈在数据库、检索、网络或客户端渲染，换推理框架不能直接解决。
- 如果缓存池有压力，前缀可能被淘汰；引用会话的缓存也不是永久锁定的。[Radix Cache 淘汰策略](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy.md)；[Session-Aware Radix Cache](https://docs.sglang.io/docs/advanced_features/session_radix_cache.md)

另外要区分三类证据：

| 证据 | 能证明什么 | 不能直接证明什么 |
|---|---|---|
| 原始论文 | 研究者提出的设计和特定实验结果 | 当前版本在你的模型、硬件和流量上必然更快 |
| 官方文档 | 当前公开支持的接口和配置方向 | 所有 workload 都能获得性能提升 |
| 你的对照实验 | 目标部署下的实际收益和代价 | 其他硬件、版本或流量也会得到相同结果 |

## 26.15 用一个例子理解 SGLang 的价值

回到合同审核服务。一次业务请求需要并行检查三类风险，再生成报告：

| 操作 | 公共上下文 | 分支差异 | 系统要验证什么 |
|---|---|---|---|
| 付款风险检查 | 同一系统指令和合同正文 | 检查付款比例与时间 | 是否能复用公共前缀 |
| 违约风险检查 | 同一系统指令和合同正文 | 检查违约责任条款 | 分支是否能并行执行 |
| 终止条款检查 | 同一系统指令和合同正文 | 检查解除条件 | 并行后 p95 是否可接受 |
| 汇总报告 | 合同与各分支结果 | 生成固定字段 JSON | 格式约束和业务校验是否通过 |

如果用普通 API，应用服务仍然可以完成这些步骤，但需要自己维护中间状态、发起并行请求、管理重试和解析输出。

如果用 SGLang 的前端来表达生成与分支，runtime 有机会识别共享前缀；结构化输出接口也可以限制报告格式。上线前仍需要用真实合同长度、实际并发和目标模型对照测试，并确认：

- 命中前缀是否真的减少了 prefill 时间。
- 并行检查是否缩短端到端耗时，还是只增加了并发压力。
- JSON 格式是否稳定，业务字段是否仍需校验。
- KV cache 增加的驻留是否影响其他在线请求。
- p95/p99、错误率和 GPU 成本是否符合目标。

这才是把框架能力连到工程决策上的方法。

## 26.16 和本书后续章节的关系

本章回答“SGLang 为什么存在”，后续章节再深入具体组件：

- 第 27 章：SGLang Runtime 总览，沿一次请求看 server、scheduler、memory pool 和 worker 如何协作。
- 第 28 章：RadixAttention 与 prefix sharing，细看前缀如何查找、插入、保护和淘汰。
- 第 29 章：SGLang scheduler 设计，分析多请求和多分支如何排队。
- 第 30 章：Structured Generation 与 constrained decoding，理解格式约束如何进入生成过程。
- 第 31 章：Speculative Decoding 在 SGLang 中的角色。
- 第 32 章：Multi-turn、tool use 和 agent serving。
- 第 33 章：SGLang 与 vLLM 的架构对比。
- 第 34 章：mini-SGLang 源码学习路径。

## 26.17 面试官会怎么问

**问：SGLang 解决什么问题？**

从业务程序答起：多步生成、分支、共享上下文和结构化输出让一次请求变成了一个模型调用流程。SGLang 的原始设计把前端表达和后端执行放在一起考虑。

**问：普通 API 不能实现 agent 吗？**

可以。业务服务完全可以循环调用普通 API。区别在于调用关系和状态由谁管理，以及 serving runtime 能否看到并利用这些结构。

**问：RadixAttention 的价值是什么？**

有兼容的共享 token 前缀时，runtime 可以从 Radix Cache 找到最长可复用部分，减少重复 prefill。它依赖真实命中和缓存空间，不是所有请求都能受益。

**问：为什么要做 structured generation？**

如果后续系统要求固定格式，可以在生成阶段约束输出结构，减少格式不符造成的解析失败。但格式合法不代表内容正确，还要做业务校验。

**问：SGLang 一定比 vLLM 快吗？**

不能这样回答。两者都有生产 serving 能力，功能也在持续演进。要说明具体 workload、模型、硬件、版本、指标和对照实验结果。

## 26.18 标准回答模板

面试官问“SGLang 解决什么问题”时，可以这样回答：

> SGLang 最初重点解决的是复杂 LLM 程序怎样更容易表达、怎样更有效地执行。比如一个 agent 需要多次生成、分支并行、调用工具、复用同一段长上下文，并按固定 schema 输出结果。普通 API 也能实现这些流程，但业务服务要自己维护调用状态和控制流，serving runtime 未必知道哪些调用共享前缀。
>
> SGLang 提供 Python 风格的前端来表达生成、分支和控制流，后端 runtime 可以用 RadixAttention 管理和复用 KV 前缀，也可以支持结构化输出约束。前端负责表达程序，runtime 负责它实际支持的执行和缓存优化。
>
> 我不会据此断言 SGLang 在所有场景都比 vLLM 快。对于多次调用、共享长前缀或严格输出格式的 workload，我会把它列为候选，再用相同模型、硬件、请求长度和到达率比较 TTFT、端到端延迟、吞吐、缓存命中、错误率和资源成本。单次短请求或 decode 占主导时，收益可能有限。

## 26.19 小练习

1. 画出合同审核的调用流程，标明哪些步骤串行、哪些步骤可以并行。
2. 在流程图上圈出共享的 token 前缀，并写出什么变化会让它无法命中。
3. 对比“业务服务调用普通 API”和“SGLang 前端表达生成流程”时，状态分别由谁管理。
4. 解释 RadixAttention 减少的是哪类重复工作，并列出它的两个收益边界。
5. 设计一组测试，比较单次短请求和多步共享长上下文两种 workload；写出要固定的变量和需要观察的指标。
6. 说明 JSON schema 可以保证什么、不能保证什么，以及业务系统还要做哪类校验。

自查时不要只写“前端语言 + RadixAttention + JSON”。要能把每个词连到一个业务问题、一项运行机制和一个验证办法。

## 26.20 本章总结

SGLang 的原始研究关注多次模型调用、控制流、共享前缀和结构化输入输出。它通过前端表达模型程序，再由 runtime 尝试利用这些结构做 KV cache 复用、调度和约束解码。

今天的 SGLang 也提供通用 serving 和兼容 API；vLLM 同样持续增加缓存等能力。比较框架时，应说清研究侧重点与具体版本能力，不要把它们划成互不重叠的两类。

对工程师来说，最实用的判断是：先画出真实请求流程，确认共享前缀、并行分支和格式约束是否构成主要成本，再用真实流量验证延迟、吞吐、质量和资源代价。

## 本章面试题

**Q1：SGLang 解决什么问题？**
回答要点：面向 LLM/多轮/结构化/高并发 serving：用 RadixAttention/前缀共享、scheduler/批、chunked/overlap/异步、constrained decoding/语法、多模态/工具/Agent/P-D 等一站式 runtime；目标提高前缀复用/吞吐/延迟/复杂生成能力/易用性，具体版本/特性以官方文档为准。

**Q2：SGLang 与 vLLM 的关注点有什么差异？**
回答要点：vLLM 强调 paged KV/continuous batching/引擎通用高吞吐；SGLang 强调 runtime/RadixAttention 前缀树共享、语法/结构化生成、重叠调度/多轮/Agent、DSL/前/后端；重叠多，版本特性不同，不能简化为谁替代谁/只按 benchmark。

**Q3：RadixAttention 与普通 Prefix Cache 有什么区别？**
回答要点：RadixAttention 用 radix tree/前缀树组织 KV/前缀，支持多请求/多轮/分支共享/查找/插入/淘汰/引用；比简单匹配更系统处理前缀/共享 KV/调度；仍需块/KV/模型/版本/权限/一致性/失效/容量；具体实现/边界看论文/代码。

**Q4：SGLang 的 runtime/frontend/backend 角色是什么？**
回答要点：Frontend/API/DSL/请求/tokenize/语法/流式/路由；Runtime/scheduler/tokenizer manager/KV/cache/worker/通信；Backend/模型/attention/kernel/并行/硬件；可单机/多卡/分离/分布式，组件/版本实现不同；前端/运行时/后端边界需明确。

**Q5：SGLang 在结构化生成/约束解码上的价值是什么？**
回答要点：把 JSON/正则/语法/工具 schema 约束解码（logit mask/FSM/grammar/受限采样）集成 runtime，减少无效输出/解析失败/重试/提示工程，提高可用性；需语法编译/缓存/兼容/错误/性能/质量/安全/版本/模型/tokenizer；不是只换 prompt。

**Q6：SGLang 对多轮/Agent/工具 serving 有什么支持？**
回答要点：多轮上下文/前缀 tree 共享/工具调用/状态/流式/并发/Agent 协议/多模态/多模型；需权限/状态/取消/超时/工具副作用/隔离/审计/缓存一致性/长上下文/版本；框架支持不代表完整 Agent 平台/安全。

**Q7：SGLang 的调度/调度器有什么特点（高层）？**
回答要点：调度器管理队列/批/连续批/overlap/Radix 前缀命中/KV 内存/最大并发/token 预算/请求优先级/公平/抢占/取消/流式；可能 chunked/overlap 隐藏 CPU 开销、chunked prefill/解码批；与 scheduler/worker/通信协调；具体版本/参数不同。

**Q8：SGLang 的 KV/前缀树/内存管理难点？**
回答要点：Radix 树节点/前缀共享/引用/分支/复制/COW/回收/淘汰/块/碎片；KV 池/多 GPU/TP/PP/EP；长/多轮/多候选/工具/上下文/权限/隔离/版本/失效/一致性；共享内存/树查找/插入/锁/并发性能；需容量/指标/测试。

**Q9：怎样评估 SGLang 是否适合目标场景？**
回答要点：固定模型/硬件/负载（长度/多轮/前缀复用/结构化/工具/多模态/并发）/SLO/预算，比较 vLLM/其他/纯引擎；测质量/约束满足率/TTFT/TPOT/吞吐/显存/KV/前缀命中/失败/公平/运维/生态/版本/功能/迁移成本；看真实负载非仅示例。

**Q10：面试中怎样讲 SGLang 而不是背功能列表？**
回答要点：先问题（多轮/前缀复用/结构化/高并发/复杂依赖）→机制（RadixAttention/树/KV 共享/调度/受限解码/runtime）→收益/代价（显存/缓存/一致/隔离/内核/版本）→与 vLLM/引擎边界→证据/压测/适用条件；给请求/状态数据流。
