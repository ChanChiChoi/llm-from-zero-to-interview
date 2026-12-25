# 第 33 章：SGLang 和 vLLM 的架构对比

## 33.0 本讲范围与资料

这一章回答一个实际的选型问题：同一家公司有大量普通 chat 请求，也有需要检索资料、调用工具、经过多轮才能完成的 Agent 任务，应该怎样比较 SGLang 和 vLLM？

先用一条请求路径建立共同背景：

~~~text
API 收到请求
  → 准备消息和 token
  → scheduler 决定本轮处理哪些请求和 token
  → model runner 在 GPU 上执行
  → KV cache 保存可复用的计算结果
  → sampler 选出 token
  → API 把结果返回给调用方
~~~

两个项目都覆盖这条推理服务主路径，也都在继续增加模型、缓存、结构化输出和解码相关能力。本章比较它们在架构中的选择、面向的使用方式和选型时需要验证的条件，不用某次 benchmark 给项目排长期名次。

本章参考 [PagedAttention 论文](https://arxiv.org/abs/2309.06180)、[SGLang 论文](https://arxiv.org/abs/2312.07104)、[vLLM 架构文档](https://docs.vllm.ai/en/latest/design/arch_overview/)、[vLLM Prefix Caching 文档](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)、[vLLM Tool Calling 文档](https://docs.vllm.ai/en/latest/features/tool_calling/)及 [Structured Outputs 文档](https://docs.vllm.ai/en/latest/features/structured_outputs/)。SGLang 的版本相关能力参照 [v1.0.0 Tool Parser 文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/tool_parser.mdx)、[Structured Outputs 文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/structured_outputs.mdx)、[Speculative Decoding 文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/speculative_decoding.mdx)和 [调优文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/hyperparameter_tuning.mdx)。vLLM 的 latest 文档和 SGLang 的 main 分支会继续变化；具体接口与能力要以准备部署的版本为准。

## 33.1 本章目标

读完本章，你应该能做到：

1. 沿着一条请求说明 API、scheduler、KV cache、GPU worker 和结果返回各自做什么。
2. 用日常语言解释 PagedAttention 和 RadixAttention 关注的问题。
3. 说明 prefix cache 何时能复用，为什么“提示词意思一样”不代表缓存一定命中。
4. 比较两套系统的 API、工具调用、结构化输出和多步任务支持，同时指出这些能力需要核对具体版本。
5. 为自己的模型、GPU、请求分布和服务目标设计对照评估。
6. 在面试中说明选择依据，而不是背“某框架永远更快”的结论。

## 33.2 共同底层问题

先想象客服系统收到两个请求。

- 请求 A：“公司的退货期限是几天？”系统从已有资料生成一段回答。
- 请求 B：“查订单 A104，再检查退货期限，符合条件的话先告诉我，等我确认后再提交申请。”系统可能要多次请求模型，也要等待订单和退货系统。

两条请求最终都要把输入送到模型，并在 GPU 上完成生成。服务端都要面对显存有限、请求长短不同、用户并发到达、生成需要逐步推进等问题。

把底层模块拆开看，两种 runtime 都需要处理：

| 模块 | 要解决的问题 |
| --- | --- |
| API 与输入处理 | 收到什么协议，如何准备消息和 token |
| Scheduler | 这一轮让哪些请求使用 GPU，给每个请求分配多少计算 |
| KV cache 管理 | 如何分配、回收和复用生成过程中的注意力状态 |
| Model runner | 如何在目标 GPU 和并行配置上运行模型 |
| Sampling 与输出 | 如何选择下一个 token，如何流式返回 |
| 监控与故障处理 | 如何观察排队、显存、延迟、失败和取消 |

两套系统都提供推理服务。差异要从它们的组件设计、前端入口、缓存策略、版本能力和目标负载里逐层判断。

## 33.3 问题出发点对比

PagedAttention 论文从 KV cache 的内存管理问题出发：请求长度不同，KV 状态会增长，显存分配和碎片会影响并发。论文提出按块管理 KV cache 的机制。SGLang 论文则研究如何执行包含多次模型调用、控制流和共享前缀的 LLM 程序，并介绍 RadixAttention 等优化。

这些工作揭示了各自具有代表性的设计思路：

- vLLM 以通用 serving 中的 KV block 管理和高并发执行为重要主线。
- SGLang 以复杂 LLM 程序的表达、执行和共享前缀复用为重要主线。

这是设计重点的概括，不是功能排他表。当前两个项目都覆盖多种模型服务能力；评估时应查看具体版本支持，避免把论文发布时的定位当作今天的功能边界。

## 33.4 一张总表

| 维度 | vLLM | SGLang | 选型时要核对 |
| --- | --- | --- | --- |
| 常见入口 | OpenAI-compatible server、Python LLM 接口 | OpenAI-compatible API、native API、Runtime / frontend 相关入口 | 业务需要在线 API、离线批量还是程序化调用 |
| KV cache | PagedAttention 所代表的 block 管理；支持 automatic prefix caching | RadixAttention / Radix cache 所代表的前缀索引和复用 | 模型、缓存模式、块或页粒度及内存压力 |
| Scheduler | v1 使用 token budget 安排每轮计算，并与 KV 管理协作 | 可按请求负载调度；特定策略可考虑前缀匹配 | 策略是否适合队列长度、共享前缀和延迟目标 |
| 结构化输出 | 当前文档提供 JSON、regex、grammar 等 structured output 路径 | v1.0.0 文档提供 JSON Schema、regex、EBNF 等路径 | 语法后端、模型模板、输出约束和参数兼容性 |
| Tool calling | 有 parser、tool choice 和 structured output 相关能力 | 有 model-specific parser、template 和 tool choice 相关能力 | 模型输出格式、parser、模板和实际执行方 |
| 多步应用 | 可由应用或 Agent 框架调用模型 API 组织多步任务 | 可通过 API，也可利用相应 Runtime / frontend 表达程序流程 | 任务编排在哪里，状态存在哪里 |
| 推测解码 | 支持多种推测解码方法 | 支持多种推测解码方法 | draft 模型、目标模型、硬件和 workload 是否匹配 |
| 结论 | 以 workload 和版本测试 | 以 workload 和版本测试 | 兼容性、SLO、运维和实测成本 |

表里的描述是帮助入门的比较维度，不是长期不变的功能清单。项目能力更新很快，升级版本时要复核相关接口和选项。

## 33.5 PagedAttention vs RadixAttention

这两个名字回答的是不同问题。

先看 GPU 内存：每个生成中的请求都要保存自己的 KV 状态。PagedAttention 把 KV cache 按块管理，让请求使用的逻辑块可以映射到实际的物理块。它主要帮助系统分配、管理请求的 KV 内存。基础设计见 [PagedAttention 论文](https://arxiv.org/abs/2309.06180)。

再看重复输入：客服请求可能都带有相同的系统说明和工具描述，只有最后的用户问题不同。RadixAttention / Radix cache 用树状前缀索引寻找之前已经处理过的 token 前缀，目标是让系统有机会复用这部分 KV。SGLang 论文介绍了这种机制在复杂程序中的作用，见 [SGLang 论文](https://arxiv.org/abs/2312.07104)。

| 机制 | 先问什么 | 直观理解 |
| --- | --- | --- |
| PagedAttention | KV 状态如何分配和回收？ | 内存管理按块进行 |
| Prefix cache | 新请求是否有已经计算过的公共前缀？ | 查找已有计算结果并尝试复用 |
| RadixAttention | 如何组织和查找多个共享前缀？ | 用树状索引描述前缀分叉 |

比较时，不要把它们当作完全对等的两个 KV cache 算法。一个关注 KV 内存如何管理，一个突出共享前缀如何查找；完整系统还需要把索引、实际 KV 存储和请求调度配合起来。

## 33.6 Prefix cache 对比

看一个多轮客服请求。前几轮里，system 指令和工具说明保持相同；新一轮只追加用户说的话。若渲染后的 token 序列仍以前几轮的 token 为前缀，服务就可能复用已缓存的那段输入处理结果。

这里有三个实际条件：

1. **token 要一致**：改一个前置字段，就可能使后续前缀无法继续匹配。
2. **缓存要还在**：显存压力下，缓存可能被回收。
3. **请求要能到达合适的实例**：缓存通常具有实例和生命周期边界，跨副本复用需要额外机制。

vLLM 当前 APC 文档说明，它复用提示词开头已经缓存的最长完整块序列；前文 token 改变后，该处及之后不能按原缓存继续命中。多轮对话也只有在早期消息保持 token 一致并在末尾追加新内容时，才适合复用。[vLLM APC 文档](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)

SGLang 使用 radix 前缀结构；v1.0.0 调优文档还提供 LPM 调度策略，用前缀匹配信息调整等待请求的顺序，以争取更多缓存复用，同时说明这会增加调度开销。[SGLang 调优文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/hyperparameter_tuning.mdx)

部署时可以从稳定模板、工具定义顺序和路由行为开始排查。不要把“两个请求讲的是同一个意思”当成 cache hit 的充分条件；服务依赖的是实际输入 token 和当时的缓存状态。

## 33.7 Scheduler 对比

Scheduler 要决定每一轮 GPU 工作怎么安排。可以把输入想成两类工作：

- 新到请求需要先处理整段输入，这段工作通常叫 prefill。
- 已开始生成的请求要继续产出 token，这段工作通常叫 decode。

如果 scheduler 一次只处理新输入，已在生成的请求会等；如果只服务 decode，新请求又会等。它还要管理 token 预算、KV 容量、长短请求、公平性和取消后的资源回收。

vLLM V1 的架构文档把 scheduler 描述为按 token budget 安排每一步工作：同一个调度循环可以处理运行中请求、等待请求、chunked prefill、prefix caching 和 speculative decoding。[vLLM V1 Scheduler 文档](https://docs.vllm.ai/en/latest/design/arch_overview/)

SGLang v1.0.0 的调优文档提到，当 workload 有大量共享前缀时，可尝试 LPM 策略来鼓励前缀复用；该策略增加调度开销，因此需要在真实队列和请求分布下衡量。[SGLang 调优文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/hyperparameter_tuning.mdx)

选 scheduler 配置时，同时看等待时间、首 token 时间、生成速度、KV 使用、长请求尾延迟和请求是否被频繁抢占或重算。

## 33.8 Request 模型对比

从 API 使用者角度，一个请求通常带有输入、采样设置和输出限制。若提供 chat API，请求还包含有角色的消息。

当业务要做多轮对话时，应用需要知道历史如何保存，以及每轮把哪些内容重新提交。推理服务里的请求对象、KV cache 和 scheduler 状态有自己的生命周期，不自动等于应用的会话数据库。

vLLM 当前架构有面向在线服务的 API server，也有用于离线推理的 Python LLM 接口。[vLLM 架构文档](https://docs.vllm.ai/en/latest/design/arch_overview/) SGLang 除 OpenAI-compatible 服务外还提供 native server API；其论文和前端相关材料还展示了如何表达 generation、选择和多步程序结构。[SGLang Native API 文档](https://github.com/sgl-project/sglang/blob/main/docs/docs/basic_usage/native_api.mdx)

比较 request model 时，先说清讨论的是哪一层：一次 HTTP 请求、一个模型生成，还是由许多生成和工具调用组成的业务任务。

## 33.9 API 和入口对比

如果应用已经按 OpenAI-compatible chat/completion 接口开发，两个项目都可以作为候选 serving backend。具体兼容程度仍受协议字段、模型模板和请求参数影响，要用应用实际发送的请求确认。

vLLM 提供在线服务和离线 Python 推理入口。SGLang 除 OpenAI-compatible API 外也提供 native API，例如文本生成的 /generate。这些入口适合不同集成方式，应用按实际需要选择即可。

用新手能理解的方式比较：

- **线上服务**：应用通过 HTTP 把用户请求交给模型服务。
- **离线批处理**：脚本或数据任务在程序中提交一批输入并收集结果。
- **程序化编排**：应用或 runtime 把多次生成、分支和工具步骤组织起来。

先画出你要接入的那一条路径，再检查它对应的 API 和 SDK。只比较 chat completion 是否存在，不能覆盖离线任务或多步流程的需求。

## 33.10 Structured output 对比

结构化输出用来要求模型按某种可检查的形式返回内容。例如订单抽取服务希望得到 order_id、issue_type 和 needs_confirmation 三个字段，就可以指定 JSON Schema 或其他约束。

vLLM 当前文档提供基于 XGrammar、Guidance 等后端的 structured output 能力；SGLang v1.0.0 文档列出 JSON Schema、正则、EBNF 和多个 grammar backend。具体可用约束和后端行为请分别参照 [vLLM Structured Outputs 文档](https://docs.vllm.ai/en/latest/features/structured_outputs/)和 [SGLang Structured Outputs 文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/structured_outputs.mdx)。

工程上重点验证三件事：

1. 输出格式是否能被应用解析。
2. 目标模型、chat template 和 grammar backend 是否兼容。
3. 约束引入后，任务正确率、延迟和显存是否仍满足要求。

JSON 结构合法只说明输出形状符合约束。字段内容仍可能错误，业务授权仍要由应用检查。

## 33.11 Tool use 和 agent 对比

两套系统都可以为模型服务提供 tool calling 相关能力。vLLM 文档描述了工具定义、模型输出解析和由应用逻辑处理调用的流程；SGLang v1.0.0 文档也提供 model-specific tool parser、chat template 和 tool choice 的说明。[vLLM Tool Calling 文档](https://docs.vllm.ai/en/latest/features/tool_calling/) [SGLang Tool Parser 文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/tool_parser.mdx)

在两种系统里都要区分：

- 模型生成了一项结构化工具调用。
- Parser 把模型格式转换成服务接口结构。
- 应用检查调用并执行外部工具。
- 应用把结果放回任务历史，再决定是否请求模型。

vLLM 可以作为 Agent 框架背后的模型服务。SGLang 的论文和 runtime 设计更突出多步 LLM program 的表达与执行。选择时要确认自己的 Agent loop 是在外部应用中实现，还是确实要使用特定 runtime 的程序表达和执行能力。

## 33.12 Speculative decoding 对比

Speculative decoding 通过较便宜的候选生成过程，帮助目标模型一次验证多个候选 token，从而尝试减少生成等待。它属于推理优化手段，不能因为框架名字不同就直接判断收益。

vLLM 当前文档提供 draft model、MTP、EAGLE、N-gram 等多条推测路径；SGLang v1.0.0 文档也列出 EAGLE、MTP、DFLASH、standalone 和 NGRAM 等方法。两边具体支持的组合、参数名和兼容条件会变化，分别查看 [vLLM Speculative Decoding 文档](https://docs.vllm.ai/en/latest/features/speculative_decoding/)和 [SGLang Speculative Decoding 文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/speculative_decoding.mdx)。

试用时固定同一模型、硬件、请求和输出条件，比较目标任务的 token 延迟、任务完成时延、吞吐、接受情况和额外显存。参数可用不等于 workload 一定受益。

## 33.13 并行和多 GPU 对比

当模型放不进一张 GPU，或单卡处理能力不足时，系统可能用 Tensor Parallel、Pipeline Parallel、Data Parallel 等方式扩展。选择哪种方式，要结合模型权重、层结构、GPU 数量、网络拓扑和并发目标。

vLLM 的 V1 架构文档把 API server、engine core 和 GPU worker 分开，并说明不同并行设置下进程数量和职责如何变化。[vLLM 架构文档](https://docs.vllm.ai/en/latest/design/arch_overview/) SGLang 也支持多 GPU 和多种模型部署配置；实际参数和特性限制应查对应 release 的 server arguments、模型配方和硬件文档。

对比时准备一个配置表：

| 检查项 | 要确认的内容 |
| --- | --- |
| 模型 | 模型结构、权重格式和 tokenizer 是否支持 |
| GPU | 显存容量、代际、互联带宽和设备数量 |
| 并行策略 | TP、PP、DP 或其他策略在该模型上是否可用 |
| 运行特性 | prefix cache、量化、LoRA、结构化输出或 speculative decoding 是否兼容 |
| 故障恢复 | 某个 worker 或节点失效时，服务如何恢复 |

“支持多 GPU”只是能力入口，部署结果还要用目标规模实测。

## 33.14 性能调优思路对比

先确定服务要达到什么目标，再开始改参数。例如，在 P95 首 token 小于目标值时，尽量提高每秒成功完成的请求数；或者在固定并发下减少每个成功任务的 GPU 成本。

然后按固定顺序做：

1. 准备真实请求样本，覆盖常见输入长度、输出长度、并发和多轮比例。
2. 固定模型版本、GPU、并行配置、采样参数和服务版本。
3. 先测无额外优化的基线。
4. 一次只改一类设置，例如 batch、KV cache、prefix cache、chunked prefill 或 speculative decoding。
5. 记录任务成功率、P50/P95、TTFT、TPOT、吞吐、缓存命中、显存和错误。
6. 用同一负载比较两套服务，再评估部署、监控、升级和回滚成本。

vLLM 的参数名称和 SGLang 的参数名称不一定一一对应。不要照抄另一套 runtime 的配置，把参数翻译成它们实际控制的资源或调度行为，再按当前版本文档设置。SGLang v1.0.0 文档例如提示，共享前缀多时可以试 LPM，但调度开销也会上升；这正说明配置要与 workload 一起评估。

## 33.15 选型：什么时候优先 vLLM

可以优先把 vLLM 纳入候选的情况：

- 已有应用和运维流程围绕 vLLM 建立。
- 主要需要在线 OpenAI-compatible API 或 Python 离线推理入口。
- 目标模型和必要特性在目标 vLLM 版本上已经验证。
- 团队熟悉其监控、扩缩容和故障处理方式。
- 代表性负载下性能达到服务目标，综合维护成本也合适。

对标准 chat、摘要、RAG 等应用，vLLM 是自然的候选之一；同类请求也可以用 SGLang 测试。最终选择依据是兼容性、性能目标和团队能否稳定运维。

## 33.16 选型：什么时候优先 SGLang

可以优先把 SGLang 纳入候选的情况：

- 业务包含多次生成、分支选择或共享前缀，且希望评估对应的 Runtime 表达或缓存路径。
- 特定模型、tool parser、grammar backend 或 speculative 方法在目标版本上有成熟的配套。
- 请求流量中有重复的长前缀，缓存复用能影响输入处理成本。
- 团队已经掌握 SGLang 的启动配置、监控和故障处理方式。
- 代表性负载的实测结果满足 SLO 和成本目标。

这些是候选理由，不是选择结论。若某项功能在当前版本不兼容，或实测效果不能抵消系统复杂度，就应重新评估配置或另一套 runtime。

## 33.17 也可以组合使用

不同 workload 可以走不同推理服务。例如标准 chat 由一套服务处理，复杂多步任务由另一套服务处理。入口网关按照业务类型或请求特征选择后端。

组合架构需要统一以下边界：

- 公共 API 和鉴权方式。
- 每类请求的路由规则与回退策略。
- 模型、tokenizer 和 chat template 的版本记录。
- 指标、日志、trace 和告警字段。
- 发布、灰度、容量预留和回滚方式。

如果两套系统都需要单独扩容，运维工作也会增加。只有 workload 的差异足以抵消这部分维护成本时，组合才值得保留。

## 33.18 面试中容易犯的错误

1. **说其中一个项目全面替代另一个**：项目能力与使用条件持续变化，应比较目标版本和 workload。
2. **说 vLLM 不能服务 Agent**：Agent 框架可以通过模型 API 调用 vLLM；控制流也可以由应用管理。
3. **把 PagedAttention 和 RadixAttention 当成同一个概念**：前者突出 KV 内存按块管理，后者突出前缀匹配与共享。
4. **说结构化输出或 speculative decoding 只属于一个框架**：两边都有相关能力，支持方法和组合条件要逐版本检查。
5. **说 RadixAttention 一定比 block cache 命中更多**：结果受输入 token、缓存粒度、队列策略、内存容量和路由影响。
6. **用单个 benchmark 数字得出普遍排名**：模型、GPU、请求长度、输出长度、并发和测试口径都会改变结论。
7. **把 QPS 当成业务成功率**：Agent 还会受到工具延迟、任务失败和重复调用影响。
8. **照抄参数名而不确认含义**：不同系统中的相似参数可能控制不同部分。

## 33.19 面试官会怎么问

**问题一：SGLang 和 vLLM 的架构差别应该怎么讲？**

先讲共同请求路径和共同的 serving 问题，再讲代表性侧重点：vLLM 的 PagedAttention / KV block 管理，SGLang 的 frontend/runtime 与 RadixAttention。最后说明两者都在扩展能力，版本和 workload 会影响实际选择。

**问题二：PagedAttention 和 RadixAttention 有什么区别？**

PagedAttention 关注 KV cache 如何按块分配和管理；RadixAttention 关注如何组织 token 前缀并寻找可复用的计算状态。它们谈的是不同层面的设计，不能仅用两个名称判断完整系统谁更强。

**问题三：如何比较 prefix cache？**

确认消息经过模板后的 token 是否相同，缓存是否仍在目标实例上，请求是否路由到合适副本。然后用真实多轮请求比较命中 token、prefill 时间、端到端时延和显存占用。

**问题四：SGLang 更适合 Agent 吗？**

SGLang 的设计资料突出多步 LLM program、分支和前缀复用；vLLM 也可以作为 Agent 的模型后端。实际要看 Agent loop 放在哪一层，目标版本的 parser、模板和结构化输出是否适配，以及完整任务测试结果。

**问题五：如何做公平的框架对比？**

固定模型、GPU、并行配置、请求数据、采样参数、服务目标和测试工具；分别确认两套系统所用配置对应的含义。报告任务成功率、P50/P95、TTFT、TPOT、吞吐、缓存命中、显存和故障情况。

## 33.20 标准回答模板

“我会先从共同请求路径讲起。SGLang 和 vLLM 都要处理 API 输入、tokenization、scheduler、KV cache、模型执行、sampling 和输出。它们的代表性设计重点有所不同：PagedAttention 主要讲 KV cache 的块管理；RadixAttention 主要讲如何查找和复用共享 token 前缀。SGLang 还通过相应的 frontend/runtime 入口表达多步 LLM program。

具体功能不能靠框架名字推断。当前两边都提供结构化输出、工具调用和推测解码相关能力，但模型、parser、chat template、grammar backend 和参数组合要按版本验证。vLLM 可以作为 Agent 的模型后端，工具通常由应用或 Agent 框架运行。

选型时我会固定目标模型、GPU、请求分布和 SLO 做对照测试，记录任务成功率、端到端 P95、TTFT、TPOT、吞吐、prefix cache 命中、显存和运维复杂度。标准 API 服务或多步 Agent 都按实际兼容性和测量结果来选，也可以在平台层按 workload 路由到不同后端。”

## 33.21 小练习

一家客服平台要支持三种流量：普通 FAQ、长文档 RAG、多轮订单 Agent。请设计一份 SGLang 与 vLLM 的对照评估。

写下：

1. 每种流量的平均输入长度、输出长度、并发和多轮比例该如何采样。
2. 两边需要核对的模型、API、chat template、tool parser 和结构化输出能力。
3. 每种流量的业务成功指标和服务 SLO。
4. 要记录哪些推理、cache、工具和任务级指标。
5. 如果 Agent 延迟主要来自订单 API，怎么区分推理服务优化带来的收益。
6. 什么时候为不同流量分别部署 runtime，什么时候维护一套 runtime 更合理。

答案里要说明假设和测量方法。只写“Agent 用 SGLang、普通 chat 用 vLLM”还不足以支持生产选型。

## 33.22 本章总结

比较推理框架，先拆解请求从 API 到 GPU 再回到调用方的路径。理解 PagedAttention 关注 KV 内存管理，RadixAttention 关注共享前缀查找；再检查 scheduler、入口、结构化输出、工具调用和解码优化在具体版本中的行为。

最后用真实负载对照测量：任务有没有成功、用户等了多久、缓存是否节省了计算、GPU 与外部依赖各花了多少资源，以及升级和故障处理是否可控。这样才能把架构知识变成可靠的工程选型依据。

下一章会沿着 SGLang 源码学习路径，把本章讨论的组件落到可读的代码入口和调用顺序上。

## 本章面试题

**Q1：SGLang 和 vLLM 的架构比较应从哪些维度看？**
回答要点：目标/设计、请求/调度/连续批、KV/块/分页/Radix/prefix、显存/offload、引擎/worker/并行、执行/kernel、约束/结构化、工具/多轮/Agent、多模态、异步/overlap、PD/分布式、API/部署、观测/参数、生态/成熟/版本/性能/维护；不能只比 benchmark/功能列表。

**Q2：两者在 KV/前缀缓存管理上的差异是什么？**
回答要点：vLLM 以 PagedAttention/块管理/Prefix caching 为核心；SGLang 以 RadixAttention/前缀树/共享/调度为特色；两者都管理块/共享/COW/淘汰/多租户/版本/一致/内存；实现/成熟/接口/参数/内核/版本不同，需按源码/文档/负载比较。

**Q3：调度器与 continuous batching 的差异怎么看？**
回答要点：都支持动态/连续批/调度/资源/抢占/流式；SGLang 可能强调 overlap/chunked/prefix 命中/调度器状态/前端 DSL；vLLM 调度/配置/功能随版本变化；需看版本/参数/调度策略/路径/压测，不能凭旧印象断言谁支持/不支持。

**Q4：structured generation/工具/多轮/Agent 支持差异？**
回答要点：SGLang 强调约束/语法/前端 DSL/Agent serving；vLLM 也支持/扩展/不同版本差异；工具/权限/状态/Runtime 多由上层/宿主；需看具体版本/功能/质量/约束覆盖/性能/协议/兼容/社区；不能把功能名当成熟/安全。

**Q5：性能/吞吐/延迟比较怎样做到公平？**
回答要点：固定模型/权重/量化/硬件/驱动/长度/输入输出/并发/到达/SLO/缓存/批/参数/版本/评测/采样/质量/失败；冷/热/前缀/多轮/工具/长上下文；测 TTFT/TPOT/p95/吞吐/显存/KV/成本；对照同条件/多次/统计/负载分布，不用厂商/单一基准结论。

**Q6：分布式/并行/PD/多模型支持怎样比较？**
回答要点：TP/PP/EP/DP/多副本/多机/网络/KV 传输/路由/PD 分离/多模型/多租户/多节点/弹性/故障/版本；两者都有/演进/配置不同；看架构/接口/实现/部署/运维/压测/失败/回滚，不只看“支持”标签。

**Q7：生态/成熟度/维护/部署怎样影响选型？**
回答要点：版本发布/文档/社区/商业支持/许可/硬件/模型/量化/插件/兼容/安全/观测/部署/容器/K8s/监控/人才/迁移；强生态降低集成风险但锁定；版本升级/回归/维护/漏洞；需按团队/目标/合规/长期维护评估。

**Q8：什么时候选 SGLang、vLLM 或自研/混合？**
回答要点：按负载/多轮/结构化/前缀/并发/多模态/模型/硬件/SLO/预算/团队/生态/集成/合规；可用基准/试点决定，可能混合/多框架/路由；自研需持续团队/kernel/维护/生态，风险高；不因名字/排名选。

**Q9：怎样设计 vLLM/SGLang 的 A/B/对照评测？**
回答要点：同模型/硬件/负载/数据集/参数/SLO，测质量/约束/TTFT/TPOT/吞吐/尾/显存/KV/缓存/失败/成本/公平/稳定；多场景/长度/批/并发/前缀/多轮/工具；固定版本/配置/种子/日志/统计，做压力/故障/升级；区分引擎/上层/harness 贡献。

**Q10：面试中怎样比较 SGLang 与 vLLM 而不踩坑？**
回答要点：先说明版本/模型/负载/配置/证据；按机制（KV/前缀/调度/执行/约束/并行/服务）比较差异/取舍；承认重叠/变化/没测未知；给目标场景选择/验证/迁移/回滚；不把营销/旧版本/单一 benchmark 当定论。
