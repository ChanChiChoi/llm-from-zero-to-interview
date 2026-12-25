# 第 25 章：vLLM 性能瓶颈、参数调优和工程坑

线上服务慢下来时，最容易做错的一步是先把 batch 调大、再加 GPU，最后换量化。这样做可能把一个问题换成另一个问题：第一个 token 来得更快了，后续输出却更卡；平均吞吐变高了，排在队尾的请求却更慢。

本章沿着一次线上排障来讲。我们会先把“慢”拆成用户等待、服务排队、prefill、decode 和结果传输，再根据证据挑一个变量做实验。出现的数字都标为教学示例，不代表任何硬件或模型的实测性能。

## 25.0 本讲范围与资料

本章以 vLLM v0.32.0 的 V1 serving 文档为参数和指标的参考版本。不同版本、模型、硬件和部署方式的默认值可能变化；其他推理框架也可能使用不同名称或统计口径。

主要依据包括：

1. vLLM 的 [Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)：抢占、chunked prefill、并发和 CPU 资源。
2. vLLM 的 [Production Metrics](https://docs.vllm.ai/en/v0.32.0/usage/metrics/) 与 [Per-Request Metrics](https://docs.vllm.ai/en/v0.32.0/features/per_request_metrics/)：队列、prefill、decode、TTFT、ITL、TPOT 和 KV cache 指标。
3. vLLM 的 [Engine Arguments](https://docs.vllm.ai/en/v0.32.0/configuration/engine_args/)：max_num_batched_tokens、max_num_seqs、gpu_memory_utilization、max_model_len 等参数的 v0.32 口径。
4. vLLM 的 [Automatic Prefix Caching](https://docs.vllm.ai/en/v0.32.0/design/prefix_caching/)：前缀缓存如何判断可复用的 KV block。
5. vLLM 的 [Parallelism and Scaling](https://docs.vllm.ai/en/v0.32.0/serving/parallelism_scaling/)、[Conserving Memory](https://docs.vllm.ai/en/v0.32.0/configuration/conserving_memory/) 和 [Quantization](https://docs.vllm.ai/en/v0.32.0/features/quantization/)：并行、显存和量化的适用条件。
6. vLLM 的 [bench serve](https://docs.vllm.ai/en/v0.32.0/cli/bench/serve/)：如何控制请求到达速率、输入输出长度并保存逐请求结果。

## 25.1 本章目标

读完后，你应该能拿到一张服务监控图，按证据回答四个问题：

1. 用户是在等服务接单、等第一个 token，还是等后续 token？
2. 慢请求主要耗在请求队列、输入处理、模型计算，还是返回客户端的链路？
3. 哪个参数值得先改，它可能改善什么，又可能让什么变差？
4. 如何用一组可复现的流量验证改动，再安全地放到线上？

面试时不需要背一串参数默认值。面试官更关心你是否会先问清用户体验、统计口径和流量组成，再提出可以被证伪的判断。

## 25.2 调优前先拒绝一个误区

假设你负责一个企业知识库问答服务。它跑在四张 GPU 上，流量里既有短问题，也有带长文档的 RAG 请求。某天业务同学反馈“模型变慢了”。

此时，“慢”还不是故障定位。你至少要追问：

- 用户等首字更久，还是看到首字后输出更慢？
- 是所有请求都慢，还是长文档、某个租户或某个实例慢？
- 变化发生在模型服务内部，还是网关、检索、工具调用之后？
- 请求的 prompt 和输出长度分布有没有变化？
- 流量是平稳增加，还是突然成批涌入？

调优顺序可以记成五步：先固定口径，再拆阶段；先找证据，再改变量；最后用相同流量验证并灰度。每个改动都要写下预期，例如“我预计 queue time 降低，但 decode ITL 可能升高”。如果实际观测不符合预期，就撤回假设，不要继续叠加参数。

## 25.3 指标总览：不要只看 QPS

先把指标按它能回答的问题分组。下面这些 vLLM 指标名是 v0.32 文档中的名称；具体部署应以当前运行版本暴露的 /metrics 为准。[Production Metrics](https://docs.vllm.ai/en/v0.32.0/usage/metrics/)

| 想回答的问题 | 先看什么 | 它能说明什么 |
|---|---|---|
| 用户等了多久 | 客户端首 token 时间、客户端总耗时、流式 token 间隔 | 用户实际感受到的延迟，包含服务边界外的时间 |
| 请求是不是排队 | request_queue_time_seconds、num_requests_waiting、waiting by reason | 请求在 scheduler 中等待的时间和等待原因 |
| 输入处理是不是变慢 | request_prefill_time_seconds、request_prompt_tokens、prefill KV computed tokens | 新输入 token 的数量和 prefill 阶段耗时 |
| 输出阶段是不是变慢 | request_decode_time_seconds、inter_token_latency_seconds、request_time_per_output_token_seconds | decode 阶段和输出间隔的变化 |
| KV 空间是否紧张 | kv_cache_usage_perc、num_preemptions、running/waiting 数量 | KV cache 水位、请求抢占和调度压力 |
| 前缀缓存有没有实际价值 | prefix_cache_hits、prefix_cache_queries、prompt_tokens_cached | 命中 token 数，不是简单的命中请求数 |
| 服务是否接近容量上限 | 成功请求率、拒绝率、错误率、输入输出 tokens/s | 服务接了多少工作，以及是否开始丢请求或失败 |

有三件事特别容易混淆：

1. QPS 只数请求，不数每个请求的工作量。一个 50 token 的问题和一个 20,000 token 的长文档请求，不能按同样的计算负载看待。
2. vLLM 的 Prometheus 指标是服务端聚合统计。要解释某个具体慢请求，需要逐请求时间、请求长度和 trace；聚合直方图不能告诉你每个请求走过了哪些路径。
3. ITL 是连续输出事件之间的间隔，request-level TPOT 是按一次请求汇总的输出速度。一个流式事件可能携带多个 token，二者不一定相等。vLLM 的逐请求指标还把 queue_time_ms 和 time_to_first_token_ms 分开；其中逐请求 TTFT 从请求被 scheduler 调度后开始计时。用户侧从发出请求到收到首 token 通常还包含网关和排队时间，口径必须写清。[Per-Request Metrics](https://docs.vllm.ai/en/v0.32.0/features/per_request_metrics/)

如果业务的首 token SLO 低于监控直方图默认的最小 bucket，要检查当前版本的直方图边界；v0.32 支持为相关指标设置自定义 bucket，但 bucket 越多，Prometheus 时间序列也越多。[Production Metrics](https://docs.vllm.ai/en/v0.32.0/usage/metrics/)

## 25.4 把请求生命周期拆开

把一次请求想成在服务站里经过几道窗口。每个窗口都要记录进入和离开的时间，才知道它在哪一站停久了。

| 阶段 | 典型工作 | 排查时要问 |
|---|---|---|
| 客户端与网关 | 建连、鉴权、限流、请求转发 | 请求是否已经到达模型 API？代理是否缓冲？ |
| 输入准备 | chat template、tokenizer、媒体处理 | CPU 是否忙？prompt 是否变长？媒体是不是重复解码？ |
| 等待调度 | 等待 GPU 执行资源或 KV 空间 | waiting 是否升高？等待原因是什么？ |
| Prefill | 读取并处理 prompt，建立上下文 | 新计算 token 是否变多？长请求是否与短请求混跑？ |
| Decode | 每轮生成后续 token | 每次输出之间是否变慢？是否有通信或 KV 压力？ |
| 结果返回 | detokenize、API 输出、网关转发、客户端渲染 | 服务已经生成 token，但客户端是否及时收到？ |

排障时同时保留两种时间：

- 服务内部时间：vLLM 的 queue、prefill、decode 等阶段指标。
- 用户侧时间：客户端从发送到收到首 token、以及收到完整响应的时间。

这两个视角对不上时，先检查计时边界、代理、客户端和网络，不要立刻归因到 GPU。vLLM v0.32 的逐请求 metrics 可作为单请求分析的补充，但官方提醒高并发下计算它们可能增加 CPU 开销，启用前要在目标负载上测量。[Per-Request Metrics](https://docs.vllm.ai/en/v0.32.0/features/per_request_metrics/)

## 25.5 TTFT 高怎么排查

继续用知识库问答服务。以下仅是教学示例：某次发布后，客户端 p95 首 token 从约 0.8 秒升到约 1.7 秒；首 token 之后的输出速度基本没变。

先别调参数，先把几段时间放在一起看：

| 观察项 | 发布前 | 发布后 | 初步判断 |
|---|---:|---:|---|
| 客户端首 token p95 | 约 0.8 秒 | 约 1.7 秒 | 用户确实等得更久 |
| vLLM scheduler queue p95 | 约 0.1 秒 | 约 0.9 秒 | 增加的时间主要在排队 |
| vLLM 调度后 TTFT | 约 0.5 秒 | 约 0.5 秒 | 调度后的首 token 过程没明显变慢 |
| TPOT | 基本不变 | 基本不变 | 当前证据不支持 decode 是主因 |
| 输入长度 | 基本不变 | 基本不变 | 暂无证据说明 prompt 变长 |

在这组示例里，第一条应查 admission 和排队原因，而不是换 attention kernel。真实排查按这个顺序进行：

1. 先按实例和时间段切分队列指标，确认是不是某几台机器排队。
2. 查看 waiting by reason、running 数量、KV cache 水位和抢占数，区分调度容量不够与 KV 空间卡住。
3. 按 prompt 长度、业务路由和租户分组，排除长文档流量比例突然上升。
4. 看 API server、tokenizer、chat template 和 RAG 前置链路；它们可能在 vLLM scheduler 之前花时间。
5. 如果队列不高，而客户端首 token 仍慢，再看实际输入 token、新计算 prefill token、前缀缓存的节省量和多模态预处理。

初始处理方向要对应证据：

- 等待队列高且 GPU 有可用执行能力：检查请求是否卡在 admission、API server 或 CPU 调度环节。
- waiting 因容量上升，decode 批次已经很大：先减少超长请求混跑或做业务隔离，评估降低活跃并发。
- 长 prompt 的 prefill 占比上升：检查 chunked prefill、prompt 预算和前缀复用，不要只调大 token 预算。
- 检索或工具调用耗时上升：模型服务参数解决不了前置链路问题。

提醒：vLLM 的逐请求 TTFT 与客户端从发请求到首 token 的计时起点不同。排查时若只比较其中一个，很容易把排队时间漏掉。[Per-Request Metrics](https://docs.vllm.ai/en/v0.32.0/features/per_request_metrics/)

## 25.6 TPOT 高怎么排查

TPOT 高时，用户通常已经看到首 token，但后续输出像慢速打字。先确定慢的是模型内部 decode，还是 token 已生成但没有顺利送到用户手上。

| 同时看到的现象 | 更值得检查 |
|---|---|
| vLLM decode 时间和输出间隔都变差 | batch 组成、上下文长度、KV 访问、GPU kernel、TP 通信 |
| decode 指标正常，客户端 token 间隔变差 | detokenize、API server、代理缓冲、网络 backpressure、客户端渲染 |
| 只有混入长输入时变差 | prefill 是否占用本轮预算，chunked prefill 的调度效果 |
| 只有某个并行拓扑变差 | TP 跨卡/跨节点通信和实际网络路径 |
| 只有特别长的对话变差 | decode 时不断读取更长上下文的成本，以及服务是否需要分流 |

一个能落地的排查做法，是在同一请求上记录 token 产生时间、服务端发送时间和客户端接收时间。若记录不到模型内部 token 时间，至少从 vLLM 的 request decode、ITL 指标和客户端 trace 交叉判断，并明确这些指标并不完全等价。

先改的项目也要针对证据：长 prefill 干扰 decode 时，测 chunked prefill 的 token budget；通信时间上升时，先审查 TP group 是否跨越慢速互联；客户端接收抖动时，先检查代理是否缓冲 SSE。不要把“减小 max_num_seqs”当成所有 TPOT 问题的通用解，因为它可能减轻资源压力，也可能把请求留在队列里。

Attention backend 也属于可测变量，但先确认当前模型、GPU 和功能组合支持哪些 backend，再看启动日志实际选了哪一个。vLLM v0.32 会依据硬件、模型和配置自动选择；只有 profile 或对照实验指出它是瓶颈时，才值得手动指定并验证整条请求路径。[Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)

## 25.7 吞吐低怎么排查

吞吐低有两种完全不同的情况：

- 到达的工作量本来就不足，GPU 没有持续收到请求。
- 请求已经排队，但系统每秒完成的 token 或请求仍然上不去。

先同时画出请求到达率、成功完成率、输入输出 token 速率、队列长度和延迟分位数。若请求不够多，GPU 利用率不高并不代表服务有瓶颈；若队列持续增长，服务能力才可能跟不上需求。

| 观察组合 | 下一步判断 |
|---|---|
| 队列短、GPU 空、到达率低 | 负载不足，不能据此推断模型慢 |
| 队列长、GPU 忙、完成率稳定 | 可能已经接近计算或显存容量，检查 SLA 与扩容 |
| 队列长、GPU 不忙 | 看 CPU、API server、engine core、KV admission 和 worker 是否等待 |
| QPS 低但输出 token/s 正常 | 单请求输出可能很长；按 token 工作量看服务能力 |
| 请求完成很多但 output token/s 低 | 输出短、到达模式或 decode batch 组成可能限制吞吐 |

不要仅凭 GPU utilization 就调高并发。若主机 CPU 不足、tokenizer 慢、请求到达有大空档，增大 max_num_seqs 可能没有收益。若确认 GPU 空闲、请求正在等待且每轮 batch 太小，再按一次只改一个变量的方式验证。

## 25.8 显存 OOM 怎么排查

先辨别是启动时 OOM，还是服务运行一段时间后 OOM。两类问题的证据不同。

| 时机 | 优先检查 |
|---|---|
| 加载模型或启动 profile 时 | 权重是否能放下、并行配置、CUDA graph 和 workspace 预留、多模态 profile、其他 GPU 进程 |
| 高并发或长上下文时 | 同时运行请求数、输入和输出 token、KV cache 水位、请求是否频繁被抢占 |
| 取消请求后仍持续异常 | 请求清理、引擎日志、是否有真实未释放分配；不能只根据 nvidia-smi 显存数字判断 |
| 只有多模态请求触发 | 图片/视频/音频数量和尺寸、profile hint、处理器与 encoder 缓存 |

vLLM 会使用 GPU cache pool；预分配的显存不一定会随每个请求结束而返回给系统。因此要结合 KV cache 使用率、free blocks、allocation failure、running/waiting 和 preemption 来判断。缓存中可回收的空闲前缀块也不等于显存泄漏。

v0.32 的内存文档把权重、上下文长度、并发数、CUDA graph 和多模态输入都列为需要管理的资源。实务上可以按顺序检查：模型权重是否能装载；最大上下文和最大输出是否符合业务；并发是否超出 KV 容量；再评估减少 CUDA graph capture 或限制多模态输入。关闭图捕获可能降低稳态性能，不能只以启动时是否成功作为结论。[Conserving Memory](https://docs.vllm.ai/en/v0.32.0/configuration/conserving_memory/)

## 25.9 preemption 频繁意味着什么

可以把 KV cache 想成一组正在被请求占用的工作台。新请求需要空间时，服务可能先让某些请求暂停，释放部分工作台；等空间合适后再重新计算。vLLM V1 文档说明其默认抢占模式是 RECOMPUTE，重新计算会增加端到端耗时。[Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)

看到抢占数上升时，逐项核对：

1. 同一时段 running 请求数和 prompt/output 长度是否上升。
2. KV cache 使用率、抢占次数和排队是否同步变化。
3. 是否把长上下文请求和实时短请求放在同一实例。
4. 当前模型权重是否占用过多空间，是否有合理的并行或量化选择。
5. gpu_memory_utilization 或显式 KV cache 配置是否留了太少预算。

第一轮可以尝试降低活跃请求数或每轮 token 预算、控制长请求、为长上下文业务分配独立容量。提高 gpu_memory_utilization、增加 TP 或 PP 也可能给 KV 留出空间，但前者减少同卡安全余量，后两者可能增加通信或延迟。改完要看抢占是否下降、排队是否因此变长、总吞吐和 p99 是否可接受；不要以“抢占归零”作为唯一目标。

## 25.10 `max_num_batched_tokens` 怎么调

把这个参数理解为 scheduler 一轮最多安排多少 token 工作。它不是并发请求数，也不等于一个请求的最大长度。一个 iteration 可能混合多个请求的 decode token 和 prompt prefill token。

vLLM v0.32 的 V1 chunked prefill 会先安排待 decode 的请求，再用剩余 token budget 安排 prefill；长 prompt 放不下一轮时可以拆成多个 chunk。官方文档描述了这种取舍：预算小一些通常有利于 inter-token latency；预算大一些可以让更多 prefill 一次进入执行，倾向改善 TTFT。文档还给出特定 GPU/小模型场景下的大预算吞吐建议，但这不是通用最优值。[Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)

调整时先问当前在保护什么：

- 实时对话更怕后续 token 卡顿：优先测较小预算，同时观察长 prompt 的 TTFT。
- RAG 的首 token 高且证据指向 prefill：测较大预算，同时盯住 decode ITL。
- 离线批处理主要看总 token 吞吐：可以容忍更高单请求延迟，再测试较大预算。

在 v0.32 Engine Arguments 中，该参数定义为单个 iteration 可处理的 token 上限；文档提示 CLI 展示的默认值主要方便测试，实际配置应按 EngineArgs 的生产配置确定。因此上线前先记录实际启动参数，不要照抄别的版本或博客里的默认值。[Engine Arguments](https://docs.vllm.ai/en/v0.32.0/configuration/engine_args/)

## 25.11 `max_num_seqs` 怎么调

把 max_num_seqs 理解成一次 iteration 最多处理多少条 sequence。它不是 QPS 上限，也不直接表示 GPU 上当前一定同时跑满这么多请求。请求长度不同，每条 sequence 占用的 KV 空间也不同。

增大它可能让 decode batch 变大，但也可能提高 KV 压力和每轮处理成本；减小它可能缓解显存与尾延迟压力，也可能让等待队列增长。先观察 running、waiting、KV 水位、抢占和 token 速率，再决定它是不是主因。

v0.32 Engine Arguments 还区分 max_num_active_seqs：max_num_seqs 会影响 model runner 的容量，而 max_num_active_seqs 可限制 scheduler 实际允许进入 RUNNING 的请求数。版本允许时，这给了工程师一个更细的控制点；具体可用性和默认行为仍要查正在部署的版本。[Engine Arguments](https://docs.vllm.ai/en/v0.32.0/configuration/engine_args/)

## 25.12 `gpu_memory_utilization` 怎么调

这个参数是 vLLM 实例可使用设备显存的比例限制，不等于“全部分给 KV cache 的比例”。引擎还要为权重、图捕获、工作区和运行时资源留空间。

vLLM v0.32 Engine Arguments 文档写明默认值为 0.92，并强调这是每个 vLLM 实例自己的限制，不会自动协调同一张 GPU 上的其他实例。若人为把多个实例的比例相加超过可用显存，启动时可能没事，后续分配仍可能冲突。若显式设置 kv_cache_memory_bytes，vLLM 会忽略 gpu_memory_utilization 对 KV cache 大小的推断。[Engine Arguments](https://docs.vllm.ai/en/v0.32.0/configuration/engine_args/)

适合这样调：

1. 先从启动日志确认实际 KV cache 大小、共享 GPU 进程和启动时可用显存。
2. 抢占多且显存确有余量时，小步提高限制，观察 KV 容量和峰值余量。
3. OOM 后先确认是不是其他进程、图捕获、多模态输入或最大上下文导致，再决定调低限制或调整资源。
4. 若有独立 KV cache memory 配置，先确认哪个配置项在当前版本里真正生效。

不要用一个接近 1 的“万能值”覆盖所有机器；共享 GPU、容器限额和在线负载变化都会改变安全边界。

## 25.13 `max_model_len` 和上下文预算

max_model_len 是允许的 prompt 与输出上下文总长度上限。它不是一个承诺：任何请求都能在最大并发下以同样速度跑满这个长度。v0.32 文档允许从模型配置推导长度，也允许设置 auto 让服务选择显存能容纳的最大长度；自动选择结果依赖当前硬件与配置。[Engine Arguments](https://docs.vllm.ai/en/v0.32.0/configuration/engine_args/)

更实用的做法是按业务给预算：

| 请求类型 | 设计时要做的事 |
|---|---|
| 短对话 | 限制历史轮数和输出长度，避免无界增长 |
| RAG | 设检索片段数量、去重和压缩策略，再给输入留上限 |
| 长文档分析 | 单独设队列、并发和超时，明确可接受的 TTFT |
| 多模态 | 限制媒体数量和尺寸，核对模型实际支持的上下文 |
| 离线任务 | 用独立批处理能力，不要抢实时请求的 SLA |

还要检查接口侧的 max_tokens、历史裁剪和异常大请求拒绝。只修改模型服务的 max_model_len，不能代替业务侧上下文预算。

## 25.14 Chunked prefill 怎么看

长 prompt 的 prefill 一次占用很多计算；decode 请求则需要频繁回来生成下一个 token。Chunked prefill 就像把一大批输入拆成几段，给长输入和正在生成的请求轮流安排执行机会。

在 vLLM V1 v0.32 中，只要配置和模型支持，chunked prefill 会默认启用；调度时优先处理已有 decode 请求，再用本轮剩余 token budget 放入 prefill。实际效果要看输入分布和 GPU，不能只凭开启状态判断好坏。[Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)

上线前比较同一组短请求与长请求混合流量，观察：

- 长请求的首 token 时间是否可接受。
- 短请求的 ITL/TPOT 是否更稳定。
- prefill 的完成时间是否被拉得过长。
- 每轮实际处理的 token 数和总 token 吞吐有没有变化。
- 是否出现新的排队或 KV 容量问题。

如果短请求变顺、长请求却超过业务首 token SLO，就要考虑分流或调整预算，而不是继续增大 token budget。

## 25.15 Prefix cache 怎么调

前缀缓存适合重复使用相同开头的请求，例如固定的 system prompt 或大量相同的工具说明。vLLM 的缓存按 KV block 中的 token 以及该 block 之前的 prefix token 形成 hash；真正复用的前提是 token 前缀匹配，不是文字大意相似。[Automatic Prefix Caching](https://docs.vllm.ai/en/v0.32.0/design/prefix_caching/)

调试时按下面顺序看：

1. prefix_cache_queries 和 prefix_cache_hits 的单位是 token，不是请求。请求数相同，输入长度不同，计数比例也会受影响。
2. 比较命中 token 和总 prompt token，再看 prompt_tokens_cached、prefill 时间和 TTFT 是否真的改善。
3. 检查 system prompt、模板、工具说明、检索排序和动态时间戳是否改变了前缀 token。
4. 检查请求是否分散到多个 DP rank 或副本，导致需要的缓存不在当前实例。
5. 如果命中不低但 TTFT 没改善，查队列和前置链路；缓存只减少重复 prefill，不会自动减少 decode 或网络时间。

稳定公共前缀有帮助，但不要为了提高命中率把用户数据混入不合适的缓存域。缓存设计还要考虑租户隔离和实际路由策略。

## 25.16 并行策略怎么参与调优

用同一模型和请求流量来比较并行方式，先回答“单个模型副本能否装下”，再回答“需要更多副本提高总吞吐吗”。

| 现象或目标 | 可以评估的方向 | 要一起测的代价 |
|---|---|---|
| 模型能放在单卡 | 先测单卡单副本 | 可能没有足够总吞吐，需评估副本数 |
| 单卡放不下，单节点多卡可装下 | 同节点 TP | 通信开销、互联带宽和 decode 延迟 |
| 单节点放不下，需要跨节点 | 结合 TP 与 PP | 网络路径、stage 空转和端到端延迟 |
| 单副本能跑，但总请求吞吐不够 | 增加 DP 副本 | 每个副本有独立运行状态与 KV cache，路由会影响局部性 |
| MoE 专家计算或通信成为瓶颈 | 测 EP 及其与其他策略的组合 | expert 热点、token dispatch 和网络开销 |

vLLM 的 v0.32 scaling 文档建议：模型能装入单卡时优先评估单卡；单节点多卡场景可使用 TP；跨节点时可组合 TP 与 PP。文档给出的配置只是放置模型的起点，不是速度保证。最终用实际拓扑测 TTFT、TPOT、吞吐和通信指标。[Parallelism and Scaling](https://docs.vllm.ai/en/v0.32.0/serving/parallelism_scaling/)

## 25.17 CPU 瓶颈和 NUMA 问题

GPU 利用率低但队列在增加时，要看 GPU 外面的工作有没有把任务送到 GPU。vLLM V1 的 API server 要处理 HTTP、tokenization 和输入处理；engine core 负责 scheduler；GPU worker 负责模型计算。CPU 被挤占会影响输入处理、调度和流式输出。官方文档给出的只是最低物理核心估算，生产还要给操作系统、框架线程和其他服务留余量。[Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)

实际排查可以按进程看：

- API server：CPU 是否打满，模板和 tokenizer 是否耗时上升。
- engine core：是否有调度延迟，是否被虚拟化或 CPU 争用影响。
- GPU worker：CPU 线程是否不足，kernel launch 是否间断。
- 系统拓扑：worker 绑定的 CPU 与 GPU 是否跨 NUMA 节点，内存访问是否跨 socket。

NUMA 绑定不是“开了就快”。v0.32 的相关说明里，GPU 执行进程的绑定与 API server 进程不同；某个绑定参数不会自动覆盖所有进程。先确认机器拓扑和进程亲和性，再比较绑定前后的真实请求流量。[Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)

## 25.18 Streaming 和输出链路坑

模型已经生成 token，不等于用户已经收到 token。排查流式体验时要把三处时间分开记录：

| 时间点 | 建议记录位置 |
|---|---|
| 模型/引擎生成输出事件 | 引擎或服务端生成路径 |
| API server 发出 SSE/响应 chunk | API 层发送日志 |
| 网关或客户端实际收到 chunk | 网关和客户端 trace |

如果前两处正常、客户端收到时间变差，检查代理是否缓存或合并 SSE chunk、压缩是否影响 flush、网络是否有 backpressure、客户端是否把接收后的渲染做得太重。若 token 还没从引擎出来，再回到 decode、CPU 和调度指标。

vLLM 的服务端指标适合观察引擎阶段；跨网关和客户端的时间需要由业务链路自己埋点。不要把一个服务端 histogram 直接称为“用户看到的首字时间”。

## 25.19 多模态 serving 的特殊调优

图像、视频和音频请求比纯文本多了媒体读取、processor、encoder 和中间张量。先记录每种模态的数量、尺寸或时长，再看 CPU 处理时间、processor cache 命中、encoder 用时、显存和实际 prompt token。

vLLM v0.32 的 mm_processor_cache_gb 是处理器缓存预算，用来避免重复处理多模态输入；文档说明它会按 API server 与 data-parallel engine core 进程布局复制。它不是 KV cache 配额，也不是“设大就一定快”。超出预算的单个处理结果可以不缓存而继续服务。[Multi-Modal Configuration](https://docs.vllm.ai/en/v0.32.0/api/vllm/config/multimodal/)

可按请求类型采取措施：

1. 业务不接受的视频尺寸或帧数，在入口限流或拒绝。
2. 高频重复媒体请求，测处理器缓存是否真正减少处理时间。
3. 多 API server 下，重新评估缓存占用和进程之间的数据共享方式。
4. 纯文本请求长期被多模态流量影响时，测独立实例或路由隔离。
5. 调整媒体数量和尺寸时，同时验证输出质量和业务效果。

## 25.20 量化不是只看显存

权重量化可能减少模型权重的显存占用，但不能据此直接推导出吞吐或延迟一定改善。实际表现取决于硬件是否支持相应实现、运行时选中的 kernel、batch 形状和工作负载。量化格式的硬件兼容性也会随 vLLM 版本改变。[Quantization](https://docs.vllm.ai/en/v0.32.0/features/quantization/)

验收时把三个问题分开：

- 能不能部署：模型格式、GPU 架构和当前 vLLM 版本是否兼容？
- 性能有没有改善：同一流量下 TTFT、TPOT、吞吐、显存和错误率如何变化？
- 质量能不能接受：真实任务中的事实性、工具调用、结构化输出和长上下文是否退化？

权重量化与 KV cache 精度是不同配置方向。若目标是提升长上下文容量，要确认压缩的是哪部分内存；不要看到权重显存下降，就以为 KV cache 自动等比例变小。

## 25.21 调优实验应该怎么做

实验的关键是可复现，而不是参数组合得多。先固定模型、tokenizer、vLLM 版本、GPU 型号和拓扑、模板、采样参数，以及代表性的输入输出长度。

一组简单实验可以这样走：

1. 记录当前配置作为 baseline。
2. 用短对话、长 prompt、长输出、RAG 和业务峰值请求分别构造流量。
3. 按目标到达率逐步加压，覆盖正常负载和接近 SLO 的负载。
4. 每轮只改变一个主要变量，例如 token budget、活跃请求上限或经证据确认的 attention backend。
5. 同时记录 p50/p95/p99、成功率、输入输出 tokens/s、queue、prefill/decode、KV 水位、抢占、缓存收益和资源使用。
6. 固定种子或保存请求集，并记录每次运行的版本和参数。
7. 结果不理想时保留原始数据，回到基线，不在多个变量同时变化的结果上归因。

vLLM v0.32 的 bench serve 可以设置 request rate、burstiness、输入输出长度、warmup 和详细请求结果。request rate 为无穷时会同时发出所有请求，可用于突发压力场景，但不能替代按生产到达速率回放。压测最好包含真实的到达节奏与长短请求比例。[bench serve](https://docs.vllm.ai/en/v0.32.0/cli/bench/serve/)

## 25.22 常见线上事故和处理

| 事故现象 | 第一组证据 | 先做什么 |
|---|---|---|
| TTFT 上升，TPOT 稳定 | 客户端首 token、服务端 queue、prompt 长度、API 与 RAG 耗时 | 找出增加的时间属于哪一段；不要先换 kernel |
| TPOT 抖动，queue 正常 | decode、ITL、长 prefill 混入、通信和客户端收到时间 | 区分引擎输出和网络交付，再针对性调整 |
| OOM 或 KV 分配失败 | 启动/运行阶段、KV 水位、并发、上下文、其他 GPU 进程 | 按故障时机缩小范围，临时限制超长请求 |
| preemption 突然增加 | KV 使用率、running 数、上下文长度和请求峰值 | 降低活跃压力或隔离长请求，并验证队列代价 |
| prefix cache 命中下降 | 模板版本、动态前缀、DP 路由、prompt token 变化 | 比较变化前后实际 token 前缀与命中 token 数 |
| GPU 利用率低但 waiting 高 | waiting reason、CPU、engine core、API server、KV admission | 找到任务没送到 GPU 的位置，避免盲目加卡 |

事故处理中先保存一小段时间窗口的请求 ID、配置、版本、核心指标和相关日志。只看整个集群的平均值，常会把单实例、单业务或单长度分布的异常藏起来。

## 25.23 上线调优的安全策略

让改动先经过一条可撤回的路径：

1. 保存当前配置和当前镜像版本，确认能够快速切回。
2. 用代表性流量离线比较，并确认不是靠减少请求或改变输出长度换来的表面提升。
3. 选一台实例或一小部分流量灰度，按业务类型和输入长度观察。
4. 事先定义继续条件和回滚条件，例如 p99、错误率、OOM、拒绝率和质量指标。
5. 逐步放大流量；每次放大后留出观察窗口，不把多个未验证配置一起发布。
6. 灰度后继续看缓存和资源趋势，确认收益不是由短时暖机或特殊流量造成。

性能指标、SLA 和质量要一起看。吞吐提升但错误率升高，或延迟降低但答案质量退化，都不能算成功调优。

## 25.24 面试官会怎么问

**问：vLLM 首 token 时间升高，你会先调哪个参数？**

答题思路：先说客户端计时和服务端 TTFT 的口径，再看 queue、输入长度、prefill、CPU 和前置 RAG。只有证据指向 prefill token 预算时，才提出测 max_num_batched_tokens；若队列由 KV 空间限制，就优先处理上下文和活跃压力。

**问：TPOT 和 ITL 有什么区别？**

答题思路：TPOT 是按请求汇总输出速度的指标，ITL 看相邻流式输出事件之间的间隔。输出事件不一定每次只带一个 token，因此要确认服务端指标、客户端观测和请求级指标的定义。

**问：GPU 利用率低，是否应该提高并发？**

答题思路：先检查是否有足够到达流量、请求是否在等待、CPU/tokenizer 和 engine core 是否被卡住、KV admission 是否限制调度。只有证据表明 GPU 有余量且批次太小时，才试着提高并发并观察 p99 和 KV 压力。

**问：增加 max_num_batched_tokens 有什么风险？**

答题思路：它限制单个 iteration 的 token 工作量。较大预算可能让更多 prefill 一次进入调度，但会影响 decode 输出间隔；要用长短请求混合流量验证 TTFT 和 ITL 的取舍。

**问：preemption 频繁说明什么？**

答题思路：说明请求需要的 KV 空间与当前容量或并发安排发生冲突。先看上下文、活跃请求和 KV 水位，再评估降低压力、隔离长请求或增加资源。增加 TP/PP 也可能带来通信和延迟代价。

**问：你如何证明一次调参真的有效？**

答题思路：固定版本、硬件、流量到达方式和输入输出长度；一次改一个主要变量；看分位延迟、成功率、吞吐、错误、KV 与质量；最后灰度验证并保留回滚点。

## 25.25 标准回答模板

如果面试官问“你会如何调优 vLLM serving”，可以用自己的经历替换下面的场景，但保留先观测、再改动、后验证的顺序：

我会先确认问题是用户侧首 token、后续输出、整段响应，还是系统吞吐下降，并把客户端时间与服务端 queue、prefill、decode 指标分开看。然后按请求长度、业务路由和实例切分，确认是不是长 prompt、RAG 前置链路或某个副本引起。

如果首 token 慢，我先检查队列等待、输入长度、prefill 新计算 token、tokenizer 和前置链路；如果后续 token 慢，我会对比 decode/ITL 与客户端接收时间，并检查长 prefill 干扰、KV 压力和 TP 通信。若 GPU 利用率低但仍有排队，我会检查 CPU、engine core 和 admission 原因，不会直接假设 kernel 有问题。

定位到具体瓶颈后，我只改一个主要变量，并事先写明预期和代价。例如，我可能测试较小 token budget 是否改善短请求的输出间隔，同时确认长请求 TTFT 是否恶化。实验使用代表性的请求长度和到达节奏，比较 p50/p95/p99、成功率、tokens/s、队列、KV、抢占和质量。

最后我会先小流量灰度，设定回滚条件，确认收益在真实流量中仍成立，再逐步扩大。这样能说明我不仅知道参数名称，还知道如何验证参数对业务目标的影响。

## 25.26 小练习

1. 给一个线上服务设计 dashboard：至少分开显示客户端首 token、vLLM queue、prefill、decode/ITL、成功率和 KV 水位。说明每个指标回答什么问题。
2. 假设 p95 首 token 上升、服务端 decode 正常。写出至少五条排查路径，并注明哪条证据会让你排除它。
3. 假设只有客户端 ITL 变差，而 vLLM decode 指标稳定。画出你会检查的服务端发送、网关和客户端三个时间点。
4. 为一组短对话加 RAG 长 prompt 的流量设计一个 token budget 实验。写明 baseline、每次改动、观察指标和回滚条件。
5. prefix_cache_hits 上升，但 TTFT 没改善。列出三种可能解释，并说明还需要看哪些指标。
6. 为超长上下文请求设计限流和降级方案，说明对短请求 SLA、错误率和成本的影响。
7. 用两分钟口头回答：模型首 token 变慢时，你如何区分排队、prefill、tokenizer 和网关问题？

自查标准：每个答案都能说清“观察什么、如何判断、先改什么、可能牺牲什么、怎样验证”。如果只列参数名，没有诊断证据，就还没有完成练习。

## 25.27 本章总结

性能调优从一条用户请求开始。先用客户端与服务端的时间戳区分等待、prefill、decode 和返回链路，再结合请求长度、队列、KV、CPU/GPU 与缓存数据找瓶颈。

max_num_batched_tokens 控制每轮 token 工作量，max_num_seqs 控制 sequence 处理容量，gpu_memory_utilization 影响当前实例的设备显存预算，max_model_len 限制允许的上下文长度。它们不是越大越好，也不能相互替代。chunked prefill、prefix cache、TP/PP/DP、量化和多模态缓存各自解决不同问题，都要在明确版本与负载后验证。

真正的工程调优能力，是把“服务慢”改写成一个有证据、能验证、可回滚的问题。下一章进入 SGLang 架构，继续沿着一次请求在 runtime 中如何调度、复用缓存和生成结构化输出来比较不同 serving 系统。

## 本章面试题

**Q1：vLLM 常见性能瓶颈如何分层定位？**
回答要点：按入口/队列/调度/批/KV 块/显存/模型/attention/kernel/采样/stream/CPU/tokenizer/IPC/网络/TP/NCCL/磁盘/依赖；指标/阶段/trace/profile；区分排队/内存/计算/通信/内核/CPU/框架/客户端；用对照/压测/版本/参数确认，不凭经验。

**Q2：Batch/并发/输出长度/上下文如何影响 vLLM 性能？**
回答要点：更大 batch/并发提高吞吐但 KV/显存/排队/延迟/尾/抢占；输出/上下文增加 KV/decode 带宽/内存/时间；长输入 prefill 阻塞；短/长混/突发；按分布/SLO/容量/KV/批/调度调；记录长度/并发/模型/硬件。

**Q3：常见调参项（max_num_seqs、gpu_memory_utilization、block_size、chunked prefill、enforce_eager、max_model_len）有什么取舍？**
回答要点：max seqs/批→吞吐 vs KV/延迟/显存；memory utilization→KV 容量/余量/OOM；block size→碎片/块表/kernel；chunked prefill→TTFT/TPOT/混合；enforce eager vs CUDA graph→启动/延迟/兼容；max model len→KV/拒绝/上下文；版本/模型/硬件不同默认/效果需实测。

**Q4：为什么 CUDA Graph、torch.compile/量化/FlashAttention 等优化不一定生效？**
回答要点：形状/批/长度动态/capture 不匹配/回退；模型/算字/硬件/内核支持；量化精度/校准/格式/kernel；编译/启动/缓存；输入形状/图捕获/临时内存；需要看日志/版本/基准/是否启用；优化有适用条件/可能损害质量/兼容。

**Q5：多租户/多模型/前缀缓存怎样影响性能与公平？**
回答要点：长前缀/缓存命中/共享块/长请求/低优/多模型/上下文占显存/批/调度；KV/吞吐可能被少数占满/尾延迟/饥饿/隔离；多模型加载/权重/显存/切换；租户配额/优先级/缓存隔离/容量/限制/观测/公平；不能只看总吞吐。

**Q6：Prefix caching/continuous batching/preemption 参数交互有哪些坑？**
回答要点：prefix 命中/块共享/COW/容量与抢占/换出交互；preemption 触发后恢复/重算/延迟/重复前缀/缓存失效；chunked prefill 与 decode 混合/批/显存峰值；max seqs/block size/context 限制；版本实现不同，需看代码/文档/实验/固定负载。

**Q7：vLLM 工程坑：模型加载/量化/并行/多模态/工具/API 兼容有哪些？**
回答要点：模型架构/权重格式/tokenizer/模板/位置/量化/内核/驱动/版本/精度不匹配；TP/PP/EP/网络/显存；多模态/profile/预处理；工具/结构化输出/约束/流式/API 字段/错误/usage；长上下文/滑动/状态；升级/回滚/测试/日志/文档。

**Q8：怎么设计调参/优化实验避免“抄参数”？**
回答要点：固定模型/数据/负载/长度/硬件/版本/SLO/预算，建立基线/分阶段 profile；一次改一个参数/变量，做范围扫描/曲线/尾/吞吐/显存/质量/成本；检查交互/回归/公平/失败；记录假设/结果/日志/复现命令；在生产按小流量/灰度/回滚验证。

**Q9：线上性能回退/事故怎样用框架指标定位？**
回答要点：看版本/配置/模型/权重/模板/硬件/驱动/批/并发/长度/缓存/prefix/KV/调度/抢占/OOM/TP/网络/依赖；对比发布前 trace/指标/日志/每阶段/队列/失败/质量；回滚/降级/限流/扩缩/隔离；保留证据/复盘/回归/容量/压测。

**Q10：面试中如何回答 vLLM 的性能调优？**
回答要点：先定义 SLO/负载/瓶颈/基线/成本→分层路径（请求/队列/调度/KV/显存/模型/kernel/并行/CPU/网络/流/质量）→关键参数/机制/取舍→实验/观测/对照/失败/回滚→给限定/版本/硬件/模型；不说“调大某参数就好”。
