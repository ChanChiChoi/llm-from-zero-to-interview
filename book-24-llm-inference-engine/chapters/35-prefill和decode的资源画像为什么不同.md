# 第 35 章：Prefill 和 Decode 的资源画像为什么不同

上一章沿着一条请求读过 API、tokenizer、scheduler、engine 和 KV cache。本章把镜头收窄到请求进入模型后的两段工作：Prefill 和 Decode。先弄清它们各自做什么、争用什么，再讨论是否值得把它们放到不同资源池。

这里不先假定“拆开一定更快”。工程上要回答的是：当前服务里哪段工作在拖慢哪类请求，现有调度能否解决，分开之后的 KV 传输和额外资源是否值得。

## 35.0 本讲范围与资料

本章使用一条贯穿请求：用户发来长上下文问题时，GPU 上已经有其他请求在逐 token 输出。新请求会怎样影响旧请求？如果调度器优先照顾旧请求，新请求又会等多久？这个冲突能帮助我们把计算、延迟、显存、批处理和架构选择放在同一个具体场景里理解。

Prefill 和 Decode 常被概括为“一个偏计算，一个偏访存”。这是有用的起点，但不是对每种模型、批量、硬件都成立的固定标签。Splitwise 和 SARATHI 研究了两阶段的资源差异；DistServe 研究怎样按 TTFT、TPOT 目标分配阶段资源；vLLM 当前文档和 TNG 工程团队的测量则提供了具体调度和线上请求竞争的例子。本章用这些来源解释机制和选择，不把某一篇论文或某一版框架的结果当作所有系统的承诺。

- [Splitwise 论文](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf)讨论 prompt 计算与 token 生成在其测试条件下不同的计算和内存特征。
- [SARATHI 论文](https://www.microsoft.com/en-us/research/publication/sarathi-efficient-llm-inference-by-piggybacking-decodes-with-chunked-prefills/)展示 chunked prefill 与 decode-maximal batching 的一种组合。
- [DistServe 论文](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)研究在 TTFT 和 TPOT 约束下分离阶段、分配资源与安排通信。
- [vLLM chunked prefill 调优文档](https://docs.vllm.ai/en/stable/configuration/optimization/)和[分离式 prefill 文档](https://docs.vllm.ai/en/v0.23.0/features/disagg_prefill/)描述特定版本的策略与边界。
- [TNG 关于并发 prefill/decode 的工程记录](https://huggingface.co/blog/tngtech/llm-performance-prefill-decode-concurrent-requests)及[长 prompt 干扰的测量记录](https://huggingface.co/blog/tngtech/llm-performance-blocked-by-long-prompts)提供了真实服务中的问题例子。后者的图表注明其分离式实验使用 vLLM 0.7.3，不能代表当前 vLLM 的实现状态。

## 35.1 本章目标

读完后，你应该能沿着一个具体请求讲清：

1. Prompt 经过 Prefill 后，模型如何开始生成；Decode 为什么要一轮一轮继续。
2. 两段工作分别会读写哪些数据，为什么常呈现不同的 GPU 资源压力。
3. TTFT、TPOT 和 ITL 观察的是哪段用户等待，哪些时间可能来自排队、前端和网络。
4. 长 Prefill 为什么可能影响已有请求的流式输出；Decode 优先又为何可能让新请求等首 token。
5. Chunked prefill 解决了什么，哪些问题仍留在同一资源池里。
6. PD 分离能隔离什么、会增加什么成本，以及怎样用指标决定是否考虑它。

## 35.2 再看一次生成生命周期

一次请求先经过分词和排队。模型随后处理输入 prompt；这一步叫 Prefill。处理结束后，模型能够选出第一个输出 token。接下来，模型要根据已有上下文和新生成的 token，反复计算后续 token；这段循环叫 Decode。遇到停止条件后，请求结束，运行时回收或转存请求所占的资源。

普通自回归生成有一个关键依赖：同一个请求的下一个输出要等上一个 token 确定后才能继续。因此，一个请求的 Decode 是逐步推进的。但服务端可以把多个请求放进同一轮计算：例如当前有 64 个请求在生成，这一轮可以同时为它们各自推进一个 token。

把一条请求拆成两条时间线看：

| 请求阶段 | 模型主要做什么 | 对服务的直接影响 |
| --- | --- | --- |
| Prefill | 处理输入 prompt，建立后续生成需要的状态 | 用户何时收到第一个输出；GPU 写入 prompt 对应的 KV |
| Decode | 每轮基于上下文继续生成 token | 输出间隔是否平稳；KV 和运行中的请求会继续占用资源 |
| 结束与清理 | 判定停止并处理请求资源 | 后续请求能否复用或重新使用相应位置 |

实际系统可能把 Prefill 切成多个 chunk，也可能有推测解码等扩展；本表先描述普通生成的基本路径。阶段名称说明工作内容，不保证框架一定将它们实现成两个独立进程或两条完全独立的队列。

## 35.3 Prefill 的执行画像

用户一次可能提交几十、几千甚至更长的输入 token。Prefill 要让这些输入通过模型各层，建立上下文表示，并为后续生成写入需要的 KV cache。因而，一次 prefill 往往有比单个 decode step 更多的 token 位置可供并行处理，矩阵计算规模也更大。

这也是为什么研究和工程文档常说 prefill 更容易受 GPU 计算能力影响。这里的“更容易”很重要：长 prompt 仍会占用显存、读取权重、读写 KV，并可能受 attention 实现和内存带宽限制；短 prompt 或小 batch 也未必能充分利用 GPU。

可以把 Prompt 当成一叠待处理的输入行：Prefill 会在同一次阶段处理许多输入位置。输入越长，通常需要处理的未缓存 token 越多，首 token 之前的工作也越多。若有可复用的 prefix cache，真实需要处理的未命中部分可能短于客户端提交的完整 prompt。

## 35.4 Decode 的执行画像

Prefill 之后，模型每生成一个 token，都要等前一个 token 的结果出来，再继续下一轮。单个请求不能把还不存在的后续 token 一起送入模型，所以 Decode 的时间线更像反复执行的小步计算。

服务端会把许多请求的 Decode 合在一起，增加一轮要处理的序列数。Decode 的压力不只来自 KV cache：每一轮还要访问模型权重、运行注意力和采样。小 batch 下，模型权重和 KV 的读取可能让 Decode 更受显存带宽限制；batch 增大后，权重复用和计算利用率会变化，瓶颈也可能转向计算、通信、调度或其他环节。

随着上下文变长，每一轮注意力都要处理更多历史状态，KV 读取和容量的压力会上升。Decode 每轮还要为新 token 追加 KV。因此，观察 Decode 时要同时看 batch 中有多少活跃序列、它们的上下文长度、KV 占用和实际 step latency，不能只用“每轮一个 token”推断出完整资源画像。

## 35.5 Prefill/Decode 的资源差异假设

先把常见画像当作需要验证的假设：

| 观察维度 | Prefill 常见表现 | Decode 常见表现 | 需要核对的条件 |
| --- | --- | --- | --- |
| 每轮 token 形状 | 一个请求可处理多个未缓存输入 token | 普通生成时每个活跃请求通常推进一个 token | batch 如何构造，是否使用 chunked prefill 或推测解码 |
| 依赖关系 | prompt 已知，可并行计算多个位置的部分工作 | 同一请求要等待前一轮生成结果 | 模型结构与具体执行路径 |
| 主要资源压力 | 大批输入更容易形成较大的矩阵计算，同时写 KV | 逐步读取模型权重和历史 KV，也可能受调度与计算制约 | batch 大小、上下文长度、模型、kernel 与硬件 |
| 用户指标 | 首 token 前工作较多，常影响 TTFT | 后续 token 连续生成，常影响 TPOT/ITL | 排队、前端处理和网络是否计入指标 |
| 典型风险 | 长 prompt 使队列或同卡其他工作等待 | 活跃序列多、长上下文或调度开销让输出间隔变差 | 到达速率、并发、缓存命中和调度策略 |

[Splitwise](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf) 对其测试中的两个阶段作了 compute-intensive 与 memory-intensive 的刻画；[SARATHI](https://www.microsoft.com/en-us/research/publication/sarathi-efficient-llm-inference-by-piggybacking-decodes-with-chunked-prefills/) 也指出 prefill 在小 batch 下较容易饱和计算资源，单请求 decode 的计算利用率可能较低。这些结论帮助我们形成测量假设，不是硬件定律。[TNG 的工程分析](https://huggingface.co/blog/tngtech/llm-performance-prefill-decode-concurrent-requests)还指出，decode 的实际带宽流量包括权重和 KV 等数据；随着并发增加，Decode 也可能从带宽受限转向计算受限。

面试中可以先说“常见情况下 prefill 更偏大块计算、decode 更容易受权重/KV 读取和逐步调度影响”，再补上“要按模型、上下文长度、并发和设备实测”。这比把两个阶段贴上固定的 compute-bound、memory-bound 标签更准确。

## 35.6 TTFT 为什么主要看 Prefill

用户从发出请求到看到第一个输出之间，服务要做的不只是模型计算。请求可能先等队列，再做模板处理、分词和输入校验，随后运行 prefill、选择第一个 token，最后把内容送过输出通道和网络。

如果队列时间不长，但 prompt 很长且 cache 没有命中，prefill 往往是首 token 等待的重要部分。如果队列已堆积，即使 prompt 不长，排队也可能是主要原因。若大量前缀被复用，实际需要新算的部分会减少。因此“TTFT 高”不是诊断结论，而是要继续拆分排队、输入处理和 prefill 的信号。

例如客服系统里，旧请求正在生成短答复，新请求带入一大段合同材料。新请求自己的首 token 可能需要较长 prefill；如果它抢到同一张卡的计算，旧请求的输出间隔也可能发生变化。一个请求同时影响自己的 TTFT 和其他请求的 TPOT/ITL，这正是本章主线要追的跨请求干扰。

## 35.7 TPOT 为什么主要看 Decode

TPOT 通常用来描述一个请求在首 token 之后，平均每个输出 token 花多少时间；ITL 则常指相邻两次流式输出之间的时间。普通逐 token 输出时，两者看起来相近，但定义和统计方式不总相同。

vLLM 当前 benchmark 文档把 TTFT 定义为客户端发出请求到收到第一个流式输出；把 ITL 记录为相邻流式输出事件的间隔；TPOT 则按每个请求的生成总时长扣除 TTFT，再平均到首 token 之后的输出 token。推测解码可能一次流出多个 token，这时 ITL 和 TPOT 会不一样。其他框架或压测工具也可能采用不同测点，因此比较指标前要先核对定义。[vLLM 延迟指标说明](https://docs.vllm.ai/en/latest/benchmarking/cli/)提供了这组具体口径。

Decode 的每一轮执行时间会影响连续输出间隔，因此 Decode 常是 TPOT/ITL 的主要影响项。但客户端测得的输出间隔还包括 detokenize、flush 和网络传输；服务端的模型 step latency 不能直接代替用户看到的 ITL。要定位问题，应同时保留客户端与服务端的测量点。

## 35.8 长 Prefill 如何干扰 Decode

继续看刚才的并发场景：请求 B 已在输出，新的长 prompt 请求 A 到达。

如果调度器立即把 A 的大段 prefill 放进当前 GPU 工作，A 可能更快拿到首 token；代价是这一轮计算变长，B 要等更久才能推进下一次 decode。用户看到的可能是 B 的文字突然停顿一会儿，然后继续输出。

如果系统将 A 的 prompt 切成较小的 chunk，并让 B 的 decode 插在 chunk 之间，A 不必一次占住整段工作，B 也有机会更频繁地推进。实际改善多少取决于 chunk 大小、剩余 token budget、并发和 kernel；切得太粗仍可能拖慢 B，切得太细也会增加调度或 kernel 的开销。

TNG 工程团队在其自托管服务的记录中展示了长 prompt 对并发 Decode 的影响，也展示了使用请求并行 prefill 或 prefill/decode 分离后的变化。文章明确说明其分离实验基于 vLLM 0.7.3，且结果受当时实现成熟度影响；它是一个真实案例，不是当前所有引擎的性能承诺。[长 prompt 干扰记录](https://huggingface.co/blog/tngtech/llm-performance-blocked-by-long-prompts)

## 35.9 Decode-first 为什么也有问题

如果调度器每轮都先安排已有 Decode，正在输出的请求会更容易保持稳定。但 GPU 的 token budget 和调度机会是有限的。持续有大量活跃 Decode 时，新到请求的 Prefill 可能只拿到很少预算，等待队列会逐渐增长，TTFT 也会变差。

这不是说任何 Decode 优先策略都必然造成“无限饥饿”。实际实现可以保留一部分预算给 Prefill、设置排队上限、按等待时间调度，或者控制长 prompt 的接入。关键是要检查当前策略是否让等待中的 prompt 长期得不到推进，以及系统在高负载时如何处理这类请求。

两种优先级都可能伤到另一类请求：

| 当前更优先的工作 | 眼前得到保护的指标 | 可能恶化的指标 |
| --- | --- | --- |
| 新请求 Prefill | 新请求更快拿到首 token，TTFT 可能改善 | 已在生成请求的 TPOT/ITL 可能变差 |
| 已在运行的 Decode | 旧请求的输出间隔可能更平稳 | 新请求排队更久，TTFT 可能变差 |

因此需要讨论的是带负载条件的取舍，不是“prefill-first 一定错”或“decode-first 一定对”。

## 35.10 GPU 利用率视角

GPU 利用率能帮忙发现设备是否忙，但一个总百分比不能说明忙在什么工作上，也不能说明用户是否满意。

长 prompt Prefill 往往能形成更大的计算批次；小并发 Decode 可能因每轮任务小而没把计算单元用满。增加并发序列有时能提高 Decode 的权重复用和设备利用率，但同时也会增加 KV 占用和每轮要服务的序列数。再继续加并发，吞吐不一定继续线性增加，尾延迟可能先变差。

看指标时要把 GPU 忙闲、显存占用、显存带宽、请求队列和延迟放在一起。即使 GPU 利用率很高，服务也可能被长队列拖慢；即使利用率不满，系统也可能已经满足目标 SLO。优化的对象是满足质量和延迟约束的请求，不是单独追求一个利用率数字。

## 35.11 KV cache 视角

Prefill 为 prompt 中新处理的 token 写入各层 KV；Decode 读取已有上下文对应的 KV，并为新 token 追加状态。上下文越长、同时运行的序列越多，KV 的显存容量和访问流量越需要关注。

这不等于 Decode 的所有内存流量都来自 KV。模型权重同样需要参与每轮计算；低并发时，读取权重可能是主要带宽压力之一；长上下文时，KV 读取会更显著。Cache 命中则可能减少某些前缀的重复 Prefill，但也会占用缓存空间，影响其他请求能否驻留。

排查时应同时问三件事：KV 使用了多少显存，当前 step 读取/追加 KV 的效率如何，前缀命中究竟减少了多少未缓存 prompt 工作。只看到“KV 占用高”不能证明 KV 带宽是瓶颈，只看到 prefix hit 也不能证明端到端延迟已经改善。

## 35.12 Batch shape 视角

Prefill 的 batch 通常要看这一轮总共处理多少输入 token；Decode 的 batch 则常要看有多少活跃序列以及它们各自的上下文长度。两个阶段的“batch 大小”不是同一个简单数字。

例如，一轮 prefill 里可能有三个请求，分别有很长、较长和较短的未处理输入；这一轮 token 工作量由这些输入共同决定。另一个 decode step 可能有一百个活跃序列，每个序列推进一个输出 token，但它们的上下文长短不同，KV 读取量也不相同。

因此，单说“batch 是 100”不能解释 GPU 实际干了多少活。至少还要记这轮的 prompt token 数、活跃序列数、上下文长度分布和 decode token 数。用这些量对齐数据，才能解释为什么某个 batch 的延迟或吞吐变化。

## 35.13 Latency SLO 视角

服务可以同时为 TTFT 和 TPOT/ITL 设目标。例如，产品可能要求大多数请求较快看到首字，同时要求生成过程中不能频繁停顿。具体阈值应由业务定义，不能从论文或其他公司的服务直接照抄。

如果产品只关心短问答首 token 快，调度器可能愿意更积极地插入新请求 Prefill；如果产品主要服务长时间流式对话，稳定的输出间隔可能更重要。真实服务通常还要看 p95 或 p99，而不只是平均值，因为长 prompt、突发到达或 KV 逼近容量时容易出现长尾。

SLO 应明确测量点。客户端 TTFT、服务端排队时间、调度后首 token 时间不是同一段时间；用户侧 ITL 还会包括 detokenize 和传输。先把边界写清，才能知道问题该由 API、scheduler、GPU 执行还是网络侧处理。

## 35.14 成本视角

把阶段拆开不一定减少 GPU 数或账单。Prefill 与 Decode 分别需要加载模型并保留运行状态时，两个资源池都可能需要配置模型权重、KV 空间和冗余容量。阶段流量不平衡时，一边可能排队，另一边却有空闲 GPU。

PD 分离的价值更可能体现在资源可以分开调度：Prefill pool 面向输入 token 工作，Decode pool 面向活跃序列和输出稳定性；集群可以按实测的请求结构调整两边容量。但拆池也带来额外路由和 KV 状态传递，网络流量、空闲资源和故障处理都要计入成本。

因此不要只比较“拆分前后 GPU 利用率”。应比较单位时间内满足 TTFT 与 TPOT/ITL 目标的请求数、总 GPU 小时、KV 传输代价、队列与错误率。DistServe 把满足两个延迟约束的服务能力作为优化目标之一；这是论文在其工作负载与系统设置中的结果，不是任意部署的收益保证。

## 35.15 输入输出比例决定压力

输入和输出长度能帮助判断服务更像 Prefill-heavy 还是 Decode-heavy，但不能只看两个平均数。还要看请求到达是否突发、并发数、prompt cache 命中、上下文长度分布、生成长度上限和不同请求是否共享资源。

比如，很多短输入、长回答请求会让活跃 Decode 数量和 KV 驻留时间上升；长文档问答可能让 Prefill 工作占比变大；输入输出都长时，两段都会成为容量压力。它们只是按工作形状划分的情景，不能简单等同于某个行业或产品。

先从真实 trace 统计 prompt 与 output token 的分布、并发、缓存命中和请求到达率，再用这些数据做资源画像。均值可能掩盖一小部分特别长的请求，而这些长请求常常决定 p99 和资源上限。

## 35.16 三类典型 workload

下面三类是分析用的负载形状，不是行业定律：

| 负载形状 | 可能先遇到的压力 | 建议优先检查 |
| --- | --- | --- |
| 输入长、输出短 | 首 token 前的输入处理和 prefill 工作 | TTFT、prompt queue、cache reuse、输入长度长尾 |
| 输入短、输出长 | 活跃序列长期占用 KV，并持续执行 Decode | TPOT/ITL、KV 占用、活跃序列数、输出长度长尾 |
| 输入和输出都长 | 两阶段资源与队列都可能紧张 | 分阶段时间、输入输出分布、并发和总容量 |

RAG、代码生成和 Agent 可以产生上述任一形状，具体取决于检索片段长度、模型回答长度、工具轮数和上下文拼接方式。先量业务流量，再决定它属于哪种压力，不要从产品名称直接猜。

## 35.17 为什么 chunked prefill 还不够

Chunked prefill 把一个较长的 prompt 分成多段处理，使调度器能把 Prefill 工作限制在一轮预算之内，并在合适的边界安排 Decode。它可以减少一次长 Prefill 对运行请求的影响，但每个 chunk 仍然在同一资源池里竞争计算、显存和调度机会。

chunk 太大，单轮工作仍可能拖慢 Decode；chunk 太小，调度频率、kernel 效率和请求完成路径也可能变化。vLLM 当前 stable 文档在其 V1 策略中描述了 decode 优先、再用剩余 token budget 安排 prefill 的做法，并指出调整预算会影响 ITL 与 TTFT。这个参数关系属于该实现的调优说明，不是所有框架的通用规律。[vLLM chunked prefill 调优文档](https://docs.vllm.ai/en/stable/configuration/optimization/)

因此，chunked prefill 是同一资源池内的调度办法，不等于 P/D 完全隔离。如果它已满足延迟目标，就可能不需要拆分；如果即使合理调度仍长期发生 P/D 干扰，而且两类工作确实需要不同扩缩容或资源配置，才有理由继续评估 PD 分离。

## 35.18 PD 分离的基本动机

PD 分离把请求的 Prefill 与 Decode 放到不同的 worker 或资源池处理。一个常见流程是：Prefill worker 处理 prompt、建立 KV 状态；运行时把后续生成所需的 KV 和请求元数据传给 Decode worker；Decode worker 接手后续 token 生成，再把结果流回客户端。哪个阶段产生首 token、KV 如何编码和转移，要看具体实现。

~~~mermaid
flowchart LR
    A["新请求与 prompt"] --> B["Prefill worker"]
    B --> C["KV 与请求状态传递"]
    C --> D["Decode worker"]
    D --> E["连续生成并流式返回"]
    F["已有 Decode 请求"] --> D
~~~

这样做的目标是减少不同阶段在同一批 GPU 上互相干扰，并允许对两边采用不同的并行方式、调度策略和容量配置。DistServe 论文的系统设计会结合应用 TTFT/TPOT 目标和集群带宽选择资源分配及阶段放置；这说明 PD 分离还要设计通信，不是只把工作进程改个名字。

要注意“分离”的实现范围可能是不同 GPU、不同节点或不同 worker 组，不一定是两座物理集群。架构图要标明真实传输路径、传输完成条件、请求状态归属和失败时由谁重试或释放资源。

## 35.19 PD 分离不是免费午餐

Prefill worker 产生的 KV 状态必须能被 Decode worker 正确使用。转移时要对齐模型和运行配置、数据布局、张量分片、dtype、token 位置及请求元数据；传输失败或请求取消时，还要清理两边已经分配的资源。

KV 传输会消耗链路带宽并带来等待。prompt 越长、并行分片越多，实际传输负担越要测量；若发送、接收或路由没有及时推进，Decode worker 即使空闲也可能拿不到可执行请求。多 worker 还会带来路由、负载均衡、故障恢复和监控成本。

因此，分离可能提高满足延迟 SLO 的请求能力，却不必然提高总吞吐或降低成本。vLLM 当前分离式 prefill 文档将该功能标为实验性，并明确指出该实现不会提升吞吐；它的目标包括分别调节 TTFT 与 ITL、控制尾部 ITL。DistServe 是另一套系统设计，在论文设置下评估满足 TTFT/TPOT 约束的服务能力。两者支持的结论不同，不能混成“PD 分离普遍能提吞吐”。[vLLM 分离式 prefill 文档](https://docs.vllm.ai/en/v0.23.0/features/disagg_prefill/)，[DistServe 论文](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)

## 35.20 什么时候不需要 PD 分离

如果当前请求规模不大、prompt 与回答都较短、混合调度已经满足目标，增加 P/D 两个资源池会增加配置和运维工作，却不一定带来可感知收益。若团队还没有稳定的排队、分阶段延迟、KV 容量和错误指标，也很难判断拆分后的收益是否抵消了传输与空闲资源。

一个稳妥的决策过程是：

1. 先按请求长度和并发观察 TTFT、TPOT/ITL、排队时间和 KV 压力。
2. 在单池里检查 batch、chunked prefill、接入限制和优先级是否能改善目标。
3. 观察长 Prefill 到来时旧 Decode 是否变慢，以及 Decode 压力高时新 Prefill 是否持续排队。
4. 估算 KV 传输、模型副本、网络、路由和冗余容量成本。
5. 用固定 trace 比较“原单池”“调优后的单池”和“PD 分离”达到 SLO 的请求数及成本。

若缺少证据，先记录待测问题，不因为其他团队采用 PD 分离就照搬。

## 35.21 观测指标

要定位阶段问题，先把指标按用户可见时间、请求工作量和设备资源分组。实际指标名随框架和版本变化，表中列的是要观察的含义。

| 观察层 | 建议记录 | 能帮助判断什么 |
| --- | --- | --- |
| 用户侧延迟 | TTFT、TPOT、ITL，至少看 p50/p95/p99 | 首 token 是慢，还是输出中途卡顿；尾延迟是否恶化 |
| 排队与阶段时间 | scheduler queue time、prefill time、decode time、请求完成时间 | 延迟主要花在排队、输入处理、prefill 还是 decode |
| 请求工作量 | prompt token 数、output token 数、并发序列数、请求到达率 | 不同长度和突发是否对应不同瓶颈 |
| 缓存与内存 | prefix cache 命中/复用 token、KV 使用量、分配失败或驱逐 | 计算是否被缓存减少，显存是否限制接入 |
| 设备与通信 | GPU 计算利用率、显存带宽、KV 传输量和耗时 | 设备是否忙、是否受带宽或 P/D 传输制约 |

做压测时按输入长度、输出长度、缓存状态和并发分桶；同一张图上对照延迟和阶段指标。不要把所有请求混成一个平均数，也不要让测试提示词意外命中缓存，却把结果解释为模型执行变快。

vLLM 当前公开指标包含请求排队、prefill、decode、prompt/output token、KV cache 使用、TTFT、ITL 和 TPOT 等类别，适合参考其观测维度；具体名称与聚合逻辑只适用于对应版本。[vLLM production metrics 文档](https://docs.vllm.ai/en/latest/design/metrics/)

## 35.22 面试官会怎么问

**Prefill 和 Decode 为什么可能有不同的资源画像？**

Prefill 能处理多个已知输入位置，常形成较大的计算批次；同一请求的 Decode 需要等前一 token，逐步推进。Decode 还会反复访问模型权重和历史 KV。实际瓶颈依赖 batch、上下文长度、模型和设备，不能只背 compute-bound / memory-bound。

**长 prompt 到来时，为什么已经在输出的请求也会变慢？**

如果它们共享 GPU，长 prefill 占用了本轮计算或调度机会，已有 decode 可能要等待。要核对具体 scheduler 和 chunk 策略，并用同一负载对照用户侧 ITL/TPOT。

**Decode-first 一定能解决流式卡顿吗？**

它可能保护已运行请求的输出间隔，却可能让等待中的 prompt 拿不到足够预算，TTFT 上升。要同时看两类延迟和排队，不要只优化其中一类。

**Chunked prefill 和 PD 分离有什么区别？**

Chunked prefill 把 prompt 工作切小，在同一资源池里调度；PD 分离让两个阶段在不同 worker/资源池执行，并引入 KV 与请求状态的交接。

**怎样判断是否值得做 PD 分离？**

先证明确实存在 P/D 干扰且单池调度调优仍不能满足 SLO，再评估 KV 传输、模型副本、网络和故障处理成本，最后用固定 trace 对比满足 SLO 的请求能力和总资源成本。

## 35.23 标准回答模板

面试回答可以按“机制、冲突、替代方案、证据、成本”组织，不要把下列内容当成必须背诵的结论：

~~~text
Prefill 处理已经到齐的输入 prompt，通常能在一轮里并行处理多个输入位置，并为后续生成建立 KV 状态。Decode 要等前一 token 的结果，逐步推进；服务端会把多个请求合批，但仍要反复访问模型权重和历史 KV。

因此，Prefill 常影响请求何时拿到首 token，Decode 常影响后续输出间隔。若长 prompt 和已有 Decode 共用 GPU，Prefill 可能拉长 Decode 的下一轮等待；如果一直优先服务已有 Decode，新请求的 Prefill 又可能排队。Chunked prefill 可以把同池内的工作切小，但不会完全隔离两类资源。

我会先用分阶段延迟和请求长度分布确认当前瓶颈，再测试单池调度和 chunk 策略。只有在 SLO 冲突仍明显，而且 KV 传输、模型副本和路由成本可接受时，才考虑 PD 分离。论文结果和框架实现都有各自的硬件、模型、版本及负载条件，我不会把单个 benchmark 直接外推到目标系统。
~~~

若面试官追问“能提升多少”，先确认模型、GPU、并行拓扑、prompt/output 分布、并发、缓存和统计口径。没有同条件实测时，说明推理依据和待验证方案，不虚构收益数字。

## 35.24 小练习

1. 有两条请求：一条 prompt 很长但只输出很短，另一条 prompt 很短但输出很长。分别说出你会优先观察哪些延迟、队列和 KV 指标。
2. 画出长 prompt A 与正在输出的请求 B 共用一张 GPU 时的时间线；再画出 Prefill-first、Decode-first、chunked prefill 三种调度下谁先得到服务。
3. 假设 Decode 的 ITL 目标达到了，但新请求的 p99 TTFT 持续变差。列出至少三种可能原因和你会查的指标。
4. 设计一个测试，比较单池连续批处理、调优 chunked prefill 和 PD 分离。固定模型、硬件、请求 trace 与缓存状态，并定义满足 SLO 的请求比例和总 GPU 小时。
5. 面试时用两分钟解释：PD 分离解决什么问题，不能解决什么问题，为什么 KV 传输会改变收益。
6. 把本章的“compute/memory 画像”改写成待测假设，说明在什么 batch、上下文和硬件条件下它可能失效。

## 35.25 本章总结

Prefill 处理输入 prompt，Decode 逐步生成后续 token。Prefill 往往形成更大的输入计算并影响 TTFT；Decode 需要连续推进、反复访问权重和 KV，因此常影响 TPOT/ITL。两者的资源差异是工程上值得测量的倾向，不是适用于所有负载的固定标签。

同池调度时，优先 Prefill 可能让已有 Decode 等得更久；优先 Decode 又可能让新请求的 Prefill 排队。Chunked prefill 可以调整同池内的竞争；PD 分离可以隔离部分干扰，但要支付 KV 传输、模型副本、路由、资源利用和故障处理的代价。是否拆分，应由目标 SLO、真实请求分布和同条件测量决定。

下一章继续从服务问题出发，讨论 PD 分离解决什么问题、什么情况并不适合拆分，以及如何把收益和代价放在同一张工程决策表里看。

## 本章面试题

**Q1：Prefill 和 Decode 的资源画像为什么不同？**
回答要点：Prefill 并行处理输入 token：矩阵/注意力计算大、计算密集、吞吐/kernel/批/输入长度显存/激活/KV 写；decode 每步少量 token：读历史 KV/权重、显存带宽/访存延迟敏感、低计算利用、批/KV/输出长度；瓶颈/优化/kernel/批/并行/分离依据不同。

**Q2：怎样用 FLOPs/字节/roofline 解释 prefill/decode 差异？**
回答要点：prefill 每 token 计算大、共享权重/批、arithmetic intensity 高，接近计算上限；decode 每 token 计算小但需读权重+KV，arithmetic intensity 低，受显存带宽/延迟；Roofline 估瓶颈/优化（融合/批/量化/KV/并行/内核）；实际受内核/批/长度/硬件/网络。

**Q3：为什么 prefill 和 decode 混跑会相互影响 SLO？**
回答要点：长 prefill 占 GPU/显存/激活/带宽/批时间，阻塞 decode 步导致 TPOT/尾/流式卡顿；decode 大量短步/读 KV 占带宽/调度可能拖新请求 TTFT；混合 schedulermaybe chunked/优先级/批/预算/PD 分离；需 TTFT/TPOT/尾/公平/吞吐一起看。

**Q4：Prefill 适合什么硬件/并行/批策略？**
回答要点：算力/矩阵/kernel/大批/长序列/高带宽；TP/PP? 需模型/显存/通信；批/输入长度/kv 写入/显存/激活；分块/chunked/优先级；不同硬件/精度/量化/注意力 kernel 差异；PD 分离独立扩容/硬件/批；按实测/容量/SLO。

**Q5：Decode 适合什么硬件/并行/批策略？**
回答要点：显存带宽/容量/KV/低延迟/小步/批/连续批/权重量化/压缩/FlashDecoding/投机/多副本/PD 分离；TP/PP 取决于模型/显存/延迟/通信；批提高带宽利用但增加尾/KV；低延迟/高吞吐/成本权衡，需实测。

**Q6：为什么 P/D 分离的前提是资源画像不同？**
回答要点：若分离但资源/瓶颈/扩容/SLO 相同，不解决互相干扰反而加 KV 传输/网络/复杂度；分离价值来自独立扩缩/硬件/批/调度/隔离 prefill 与 decode SLO/资源；需流量比例/成本/延迟/KV 传输/网络/故障证据。

**Q7：怎样测量 prefill/decode 时间和权衡？**
回答要点：按阶段/长度/批/硬件/模型/精度拆 prefill 时间、decode 每 token/步、KV 读/写、排队、网络、kernel、激活/显存；用 profile/trace/不同形状；算 roofline/带宽/计算/内存；记录版本/配置/负载，不只平均 TTFT/TPOT。

**Q8：长输入/长输出分别让哪个阶段更重？**
回答要点：长输入 prefill 计算/time/激活/显存/KV 写入、TTFT；长输出 decode 多步/KV 读取/带宽/输出时间/流式/成本；二者都占显存/容量，输出长度使总成本/延迟大；按分布/最大长度/预算/输出限制/压缩/自适应/调度设计。

**Q9：Prefill/Decode 画像对容量规划有什么用？**
回答要点：分别估 GPU 计算/显存/带宽/KV/队列/prefill 吞吐/decode 吞吐/延迟/SLO/并发/副本/成本；混跑还要竞争/排队/尾；P-D 分离按各自容量/扩容/网络/KV 传输/峰值/弹性；用基准/负载分布/公式/场景，不只看总 token/s。

**Q10：面试中怎样讲清 prefill/decode 资源画像？**
回答要点：用一段输入/输出的时间线/执行图：prefill 计算密集/KV 写；decode 访存/KV 读逐 token；给 roofline/带宽/批/kernel/显存/延迟直觉与算例；再说混跑干扰/分离/硬件/量化/批/调度/成本/验证边界，不背“prefill 快 decode 慢”。
