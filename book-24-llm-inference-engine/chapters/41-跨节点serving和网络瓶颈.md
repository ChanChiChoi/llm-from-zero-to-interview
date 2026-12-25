# 第 41 章：跨节点 Serving 和网络瓶颈

线上服务从单机扩到多机时，最容易被忽略的问题是：到底有什么数据要跨机器移动？

如果一台机器只负责接收请求，再把请求发给一个完整模型副本，网络主要承担请求和响应。如果一个模型被切到多台机器，机器之间还可能传 activation 或同步张量。如果 Prefill 和 Decode 分在不同节点，就要交接 KV Cache。如果 worker 复用远端前缀，还要查索引并取回缓存。

这些路径虽然都叫“跨节点 serving”，通信频率和对用户的影响完全不同。本章会沿着请求路径拆开看，而不是把网络延迟归结成一个数字。

## 41.0 本讲范围与资料

本章比较五条常见通信路径：多个模型副本之间的请求分流，Tensor Parallel 的 rank 间通信，Pipeline Parallel 的 stage 间 activation，Prefill/Decode 分离中的 KV transfer，以及远端 KV Cache 的读写。重点是判断它们进入 TTFT 还是 TPOT 的关键路径，并说明怎样观测和定位。

并行部署的工程建议参考 [vLLM 并行与扩展文档](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)；Data Parallel 的请求负载均衡和 KV locality 参考 [vLLM DP 部署文档](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/)。collective 的参与方式参考 [NCCL collective 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)，网络与拓扑诊断参考 [NCCL troubleshooting 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html)。

PD 分离的带宽感知放置参考 [DistServe 的 OSDI 2024 论文](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)；KVCache 流水传输参考 [Mooncake 论文](https://madsys.cs.tsinghua.edu.cn/publication/mooncake-a-kvcache-centric-disaggregated-architecture-for-llm-serving/ToS2025-Qin.pdf)。这些资料说明的是特定算法或框架行为，不能替代目标集群上的网络测量。

本章不把网卡标称带宽、固定的 TP/PP 拓扑、NCCL 参数或论文 benchmark 当作通用部署标准。设备、网络、模型和框架版本都会改变实际结果。

## 41.1 本章目标

读完本章，你应该能做到：

1. 说清楚请求、激活、KV 和控制消息分别在哪条路径跨节点。
2. 区分 DP 请求分流、TP collective、PP activation 和 PD KV transfer。
3. 解释为什么跨节点 TP 可能反复影响 Decode 的 token 间隔。
4. 估算 KV transfer 的最低传输时间，并说明这还漏了哪些成本。
5. 判断远端缓存命中和 PD 分离是否值得承担网络开销。
6. 设计会考虑队列、KV locality 和拓扑距离的路由策略。
7. 用分阶段指标和请求时间线定位网络瓶颈。
8. 在面试中给出有测量步骤的多节点部署方案。

## 41.2 跨节点 Serving 到底跨了什么

用一次请求把通信路径拆开看：

| 路径 | 跨节点的内容 | 典型发生时机 | 优先关注的指标 |
|---|---|---|---|
| DP 请求分流 | 请求、少量路由信息、流式响应 | 请求到达和返回时 | 路由时间、队列、KV locality |
| TP | 分片张量或 collective 结果 | 模型层执行期间，可能每个生成 step 多次 | collective 时间、TPOT、链路状态 |
| PP | stage 之间的 activation | 每个请求或生成 step 经过 stage 边界时 | stage 等待、activation 传输 |
| PD 分离 | Prefill 产生的 KV 和请求元数据 | Prefill 完成或增量产生 KV 时 | KV 字节、等待、transfer p95/p99 |
| Remote KV Cache | 索引请求和缓存块 | 查找、恢复或写出缓存时 | lookup、fetch、恢复、缓存回退 |

先确认传的是什么，再决定该看哪项网络指标。只看服务器总网卡利用率，无法区分 TP collective、KV 传输还是大量 HTTP 流量。

## 41.3 网络为什么会进入关键路径

请求总耗时由一串可能重叠的工作组成：排队、输入处理、模型执行、KV 传输、Decode 和响应发送。有些工作可以并行；有些必须等前一步完成。网络只有在关键依赖上等待时，才会直接加到用户看到的延迟上。

例如，远端 KV 恢复在首 token 之前完成，可能影响 TTFT；TP rank 之间的同步若位于每个 Decode step 内，可能反复影响 TPOT。相反，如果后台缓存写入与请求执行顺利重叠，虽然网络确实在传数据，也未必增加该请求的关键路径时间。

排查时要把“网络有流量”和“网络导致请求等待”分开。应记录请求在每个阶段的开始、结束和等待点，并检查 GPU 是否在等通信、通信是否在等队列或另一 rank。

## 41.4 带宽和延迟不是一回事

**带宽**回答“持续传输时每秒能搬多少数据”；**延迟**回答“一次通信要等多久”。大块 KV 更容易受传输容量和拥塞影响；小而频繁的 collective 更容易受通信延迟和同步影响。实际请求还要支付排队、协议、复制和恢复成本。

用第四十章的示例容量做一次传输下限估算：如果 32,768 个 token 的 KV 约为 4 GiB，且当前链路实际能提供 25 GiB/s，那么仅传数据就至少需要约 160 ms。这个数字不包含索引查询、队列、布局转换、接收端分配和校验。标称链路带宽也不等于当前可用带宽。

小消息也可能很慢。即使一次传输只有少量字节，只要它出现在模型执行的高频同步点，每次等待都可能被用户感知。若通信可以和计算重叠，则要测量未被覆盖的等待时间，而不能把所有通信耗时简单相加。

## 41.5 常见互联层级

常见数据路径可能经过 GPU 间互联、主机 PCIe/NUMA、机内网卡、机架网络或更远的集群网络。NVLink、PCIe、InfiniBand、RoCE 和 Ethernet 是不同技术和部署配置的例子；名称本身不能告诉你当前链路的可用带宽或 p99 延迟。

| 通信范围 | 需要核对什么 | 常见用途 |
|---|---|---|
| GPU 到 GPU，机内 | GPU 拓扑、互联路径、rank 到设备映射 | TP、机内 activation 或 KV 复制 |
| GPU 到主机 | PCIe/NUMA、pinned memory、拷贝路径 | CPU offload、staging buffer |
| 节点到节点，同机架 | 网卡、RDMA/TCP 路径、oversubscription、队列 | 多节点 PP、PD transfer |
| 跨机架或更远 | 路由跳数、拥塞域、故障域和服务策略 | DP 请求分流、远端缓存，经过验证的 KV 路径 |

NCCL 会根据拓扑选择通信路径；部署者仍要确认它发现了正确的 GPU、网卡和连接。[NCCL overview](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html)。实际调优应以目标机器的拓扑和诊断结果为准，不套用固定速度排序。

## 41.6 Data Parallel 跨节点

在常见的 Dense serving 部署中，DP 是多个模型副本分别处理不同请求。Router 把请求交给其中一个副本，Decode 期间各副本通常不需要为该请求交换张量。这样横向扩展的主要通信是请求转发、状态查询和响应返回。

但不能把“DP 一定完全独立”当成所有模型的事实。MoE、Expert Parallel 或混合并行可能需要不同 rank 之间同步；vLLM 文档明确指出某些 DP 与专家层组合下 rank 并非完全独立。[vLLM DP 部署文档](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/)。

路由也不是只看 GPU 利用率。每个副本有自己的 KV Cache；若请求的公共前缀只在副本 A 上，而副本 B 需要重新 Prefill 或远端拉取，较低负载的 B 不一定更快。vLLM 文档建议在负载均衡中考虑队列和 KV 状态。扩容后要测路由收益是否抵消了缓存局部性损失。

## 41.7 Tensor Parallel 跨节点

Tensor Parallel 会把一个模型层内的张量工作分给多个 GPU rank。很多实现需要在层执行过程中让 rank 做 collective 或其他同步通信。NCCL 的 AllReduce 会让每个参与 rank 提供输入，并让各 rank 获得相同的归约结果；collective 需要所有参与 rank 按约定完成操作。[NCCL collective 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)。

若 TP group 跨节点，通信可能在很多层、很多 Decode step 中反复出现。Decode 每次只推进有限的 token 工作，因此通信等待可能直接影响 token 间隔。长 Prefill 也会传输张量，但其计算和通信形态与逐 token Decode 不同，不能只用一个延迟指标概括。

当模型能放入单节点多卡时，通常先把 TP 放在该节点高速互联范围内。若必须跨节点切模型，vLLM 文档给出的常见做法是每节点内部使用 TP，节点之间使用 PP；它也指出跨节点 TP 需要高速网络适配器。[vLLM 并行与扩展文档](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)。这是一种起始方案，是否最好还要通过目标负载测量。

## 41.8 Pipeline Parallel 跨节点

Pipeline Parallel 按模型层划分 stage，stage 之间传递 activation。一个请求从前面的 stage 运行到后面的 stage；生成每个新 token 时也要走完所需 stage。因此 PP 同样可能影响 Decode 延迟，只是通信位置和频率不同于 TP 的层内同步。

PP 需要观察的不只是网络耗时，还包括：

- 每个 stage 的计算时间是否均衡；
- 某个 stage 是否经常等待前后 stage；
- batch 是否足以填充流水线；
- activation 是否在跨节点链路中排队；
- 失败后一个 stage group 怎样恢复或退出。

当单节点放不下模型时，节点内 TP、节点间 PP 是常见组合。若并发太低、stage 很多或链路较慢，流水线可能等待多于计算。评估端到端 TTFT、TPOT 和各 stage 的等待时间，不要只看 GPU 利用率。

## 41.9 TP + PP 组合

假设有两台机器，每台 8 张 GPU，模型需要 16 张卡才能运行。一种清晰的教学拓扑是：每台机器内部使用 TP=8，两台机器按模型层分成 PP=2 个 stage。

~~~text
节点 A：8 张 GPU，负责前半段模型层，节点内 TP
                    |
                    | stage activation
                    v
节点 B：8 张 GPU，负责后半段模型层，节点内 TP
~~~

这个例子说明的原则是把高频层内通信尽量留在节点内，让跨节点路径承担 stage 之间的 activation。vLLM 的多节点文档也以每节点 TP、节点数 PP 展示常见配置。[vLLM 并行与扩展文档](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)。

这不是所有模型都适合的固定配置。最终还要根据层数、每 stage 计算量、设备拓扑、可用网络和并发重新切分。一个节点故障或变慢可能拖住所在模型副本，所以容量和故障恢复也要纳入方案。

## 41.10 PD 分离跨节点

PD 分离把输入处理和后续生成放到不同实例或资源池。两个池若在不同节点，Prefill 侧要把请求所需的 KV 状态交给 Decode 侧。传输可以在 Prefill 完成后发生，也可能按实现逐步进行；时机取决于 connector 和调度协议。

DistServe 论文指出，Prefill 与 Decode 分离可以分别配置资源，但同时要按集群带宽放置两阶段以减少通信成本。[DistServe OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)。因此决策要比较两边的计算隔离收益与 KV 交接成本。

跨节点 PD 常见等待点包括：KV 尚未传完、Decode 目标空间未准备好、传输队列排队、或者目标 worker 负载过高。只看到 Prefill worker 更空闲，不能证明用户首 token 会更快。应把 KV transfer 和 decode admission 加进 TTFT 时间线。

## 41.11 KV Transfer 的网络成本

KV transfer 的数据规模主要受输入中需要交接的 token 数、模型层数、KV heads、head dimension、KV 数据格式和并行布局影响。输入越长，通常要交接的 KV 越多；GQA/MQA 等减少 KV heads 的结构会改变每 token 的缓存大小。第四十章的示例可以帮助估算单请求容量，但跨节点真实 payload 还会受 sharding、padding、传输格式和转换方式影响。

把请求按阶段拆开：

~~~text
Prefill 计算 KV
    -> 传输队列等待
    -> 数据经网络到达
    -> 目标侧接收、校验、映射
    -> Decode 确认可用后继续生成
~~~

传输可以与计算重叠时，用户只承担未被隐藏的部分；若目标先等待全部 KV，则等待点可能更明显。应量出每阶段字节数、队列时间、实际传输时间和目标侧准备时间。

## 41.12 Remote KV Cache 的网络成本

Remote KV Cache 的读写模式可能比一次 PD 交接更复杂：一个 worker 先查元数据，命中后再从某个后端取块；后续请求可能在另一个 worker 命中同一份缓存。它也可能完全命中本地副本，因此“用了 remote KV Cache”不等于“每次都跨节点”。

取远端缓存的总成本包括查询、排队、读取、网络、校验、布局处理和放入可执行层级的时间。该时间应与重算输入的等待和 Prefill 时间比较。如果数据正在热点节点、网络拥塞，或者目标层级没有空间，命中仍可能增加延迟。

PD handoff 通常为一个正在处理的请求交付状态；remote cache 更偏向以后复用或跨 worker 查找。两者都可能移动 KV，但缓存生命周期和责任不一样。

## 41.13 Router 也会制造网络瓶颈

Router 不只把 HTTP 请求转发给空闲 worker。跨节点部署中，它可能要选择 DP 副本、Prefill/Decode 配对、缓存位置，并判断哪些 worker 有足够 KV 空间。

若 router 只按当前 GPU 利用率选最空闲节点，可能把请求发到没有前缀缓存的远端，增加一次远程拉取；也可能让 P 和 D 分到网络距离很远的节点。相反，若只追求缓存命中，也可能将流量集中到一个热点 worker。

实用路由需要比较候选 worker 的预计成本：队列、并发数、KV 容量、prefix locality、跨节点传输、当前网络排队和目标 SLO。vLLM DP 文档也描述了根据运行/等待队列和各 rank KV 状态做请求平衡的考虑。[vLLM DP 部署文档](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/)。

## 41.14 拓扑距离

拓扑距离不只是地理距离，还包括路径经过的交换机、共享带宽、网卡和拥塞域。两个节点即使在同一机房，也可能因为路径不同而表现差异很大。

把通信需求映射到拓扑时，可以按这几个问题判断：

- TP collective 是否经过节点间网络？如果是，测每 step 的影响。
- PP activation 路径是否经过拥塞链路？检查 stage 等待。
- P 与 D 是否能放在低延迟、带宽足够的节点组合？
- Remote KV 数据在哪个机架或存储池，能否本地优先？
- Router 与 API gateway 是否需要经过额外 hop？

一个实用原则是：频繁同步的通信尽量放在短且稳定的路径；可以异步的大对象写入或低频缓存恢复，才考虑更远的层级。最终仍要用真实拓扑与流量验证，不能只按“同机架”或“跨机架”标签推断速度。

## 41.15 拥塞和尾延迟

带宽平均值合格，不表示每个请求都稳定。多个 Prefill 同时传大块 KV、TP collective、远端缓存读取和 HTTP streaming 都可能争用链路或网卡队列。遇到突发流量时，排队会让 p95/p99 远高于 p50。

Collective 还要求参与 rank 按同一操作协作；若某个 rank 所在链路或 GPU 更慢，整个同步阶段可能等它完成。NCCL 文档强调 collective 需要各 rank 正确参与，排查时应结合拓扑和诊断工具，而不是只调模型 batch。[NCCL collective 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)。

看 p50 和 p99 的差距、队列深度、重传/错误、每个 rank 的时长和链路利用率。不要把每个 p99 问题都归因于模型推理时间。

## 41.16 Control Plane 和 Data Plane

**Control Plane** 管理 worker 注册、健康状态、负载信息、路由和传输元数据；**Data Plane** 搬运请求内容、KV、activation、collective 张量和 streaming token。

两者的数据量和时效要求不同。控制消息通常较小，但如果健康检查或路由请求被拥塞队列拖延，系统可能误判 worker 不健康；数据面的大流量如果没有容量管理，则会挤压其他关键路径。

可以用独立队列、优先级或网络策略降低互相干扰，但不一定要物理上使用两张网卡。先测到实际竞争，再选择隔离方式。需要定义超时和重试边界，避免控制面重试反而加重数据面拥塞。

## 41.17 Streaming 输出路径

Streaming token 很小，但需要连续送达客户端。一个常见路径是：

~~~text
Decode worker -> API server 或 gateway -> 客户端连接
~~~

若 gateway、NIC 或传输队列同时承载大块 KV，拥塞可能延迟 token 返回；若 API server 单节点承担太多流连接，也可能成为瓶颈。具体是否共用队列取决于部署结构，不能假设 GPU 慢就是 token 卡顿的原因。

排查时分别记录生成 token 的时间戳、worker 发出时间、gateway 收到时间和客户端收到时间。如果 worker 连续生成而客户端间隔不稳，重点查响应转发、缓冲和网络队列。请求取消或客户端断连时，也要确保后端请求停止或释放资源。

## 41.18 跨节点 Batch 和负载均衡

Continuous batching 在单机内动态组织请求；跨节点后还要先决定请求由哪个副本或 rank 处理。一次路由如果忽略缓存和网络，可能在“看起来负载均衡”的同时增加远端读取或 Prefill 重算。

举例：

~~~text
节点 A：当前队列略长，但已有该请求的长前缀
节点 B：当前队列较短，但没有缓存，需要远端读取或重新 Prefill
~~~

到底选 A 还是 B，要比较预计完成成本，而非只比较队列长度。还要防止所有请求都被同一个热门前缀吸引到 A，造成热点。可根据缓存命中收益、负载和迁移成本做带约束的分流。

不同引擎的 DP rank 共享、coordinator 和 API 进程组织方式会随版本变化。扩展到更多节点时，还要测 router/API server 本身是否成为流量瓶颈。

## 41.19 Admission Control

Admission Control 在系统来不及处理新请求时，决定接收、排队、限速或拒绝哪些请求。跨节点场景可以按请求数，也可以按 token、预计 KV 字节和传输队列容量做限制。

需要关注的资源包括：

- Prefill 队列和预计 KV 产出；
- 每个 Decode worker 可用 KV block；
- 在途 KV transfer 字节和队列；
- 远端缓存读取并发；
- 租户长 prompt 并发；
- API 和 router 的待处理连接。

只有请求数上限可能不够：一个 500-token 请求和一个 50,000-token 请求对 Prefill 与 KV 传输的压力不同。可以在队列或在途字节接近上限时暂停放入新的长 Prefill，并给用户明确的排队、限速或过载响应。

具体阈值要以实测容量和 SLO 设定。vLLM DP 文档展示了队列请求数和 token admission 控制的作用范围；这些参数的语义属于对应版本。[vLLM DP 部署文档](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/)。

## 41.20 Backpressure

Backpressure 是下游拥塞时让上游减慢或停止继续投递。PD 分离中，如果 Decode 没有空闲 KV 空间或 transfer 队列已满，Prefill 侧继续计算更多请求，会让已生成 KV 堆积。

可以把反馈路径设计成：

~~~text
Decode 可用空间下降 / transfer 队列增长
    -> router 降低该目标的分配权重
    -> Prefill 降低新长请求准入
    -> 在途传输回到可控范围
~~~

选择信号时不要只看网络利用率。还要看目标 KV 空间、待接收字节、请求剩余 deadline、传输失败和 Decode 队列。阈值最好带恢复区间，避免一会儿暂停、一会儿恢复造成反复震荡。

## 41.21 故障模式

跨节点路径会新增链路和状态故障：

- worker 或某个并行 rank 退出；
- collective 超时或参与 rank 状态不一致；
- KV 只传到一部分，或目标 buffer 分配失败；
- 元数据已经更新，但远端对象不可读；
- 请求超时或客户端取消时仍有大传输在跑；
- router 重试造成重复计算或重复传输；
- 网络恢复后迟到的旧结果又被应用到新请求；
- gateway 或共享网络拥塞导致 streaming 断开。

系统需要为每个请求保存明确的终态和代次，传输完成后再发布可读状态。取消后应停止或丢弃无效传输，并清理目标 buffer 和索引。一个 rank 失败后整个 group 是否能恢复，取决于运行时；不要把“重试一次”当成统一策略。

## 41.22 观测指标

把指标按请求阶段和通信类型组织：

| 观察面 | 指标例子 |
|---|---|
| 用户请求 | TTFT、TPOT/ITL、端到端延迟、取消/超时率，按输入长度和输出长度分组 |
| 路由与排队 | router 决策时间、各 worker running/waiting 队列、拒绝数、缓存 locality |
| KV transfer | 发送/接收字节、队列时间、传输 p50/p95/p99、失败与重试、目标 buffer 等待 |
| TP/PP | collective 时间、stage activation 等待、rank 间最大/最小耗时差 |
| 网络 | NIC 利用率、错误/重传、拥塞丢包、队列和跨机架流量 |
| GPU 与缓存 | Prefill/Decode step 时间、KV block 使用、显存、抢占与重算 |

vLLM 的指标文档定义了 request queue、TTFT、TPOT 等服务观测项；NCCL 提供拓扑与通信诊断入口。[vLLM metrics](https://docs.vllm.ai/en/latest/design/metrics/)；[NCCL diagnostics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/diagnostics.html)。

指标最好带 request ID、worker、rank、阶段和时间戳来串联；避免把用户文本或高基数字段直接作为 Prometheus 标签。关键是能沿一条请求追踪等待发生在哪，而不是堆很多无法关联的平均值。

## 41.23 如何定位网络瓶颈

按这个顺序排查：

1. **先判断哪里变差。** TTFT 变差时，查队列、Prefill、KV lookup/transfer 和路由；TPOT 变差时，查 Decode step、TP collective、PP stage 等待，以及是否有远端读取进入生成路径。
2. **按请求大小分组。** 长输入更差，检查 Prefill 和 KV 传输字节；长输出更差，检查重复 Decode step 通信。
3. **串起阶段时间线。** 对同一个 request ID 记录排队、计算、传输、恢复、首 token 和 streaming 发送时间。
4. **比较 rank 和节点。** 同一 collective 中找最慢 rank，检查它对应的 GPU、网卡和链路。
5. **比较拓扑路径。** 在等价负载下比较单节点、同机架或不同部署路径，确认差异是否随网络边界出现。
6. **先做链路诊断，再改框架参数。** NCCL 文档建议用其 diagnostics 和底层网络工具检查拓扑、GPU/NIC 路径和设备连通性。[NCCL troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html)。
7. **验证是否真在关键路径。** 如果传输时间被计算覆盖，优化它未必改善 TTFT；如果请求在等待它，就优先处理排队、带宽或布局。

一次只改一个变量，并保留同一流量和版本的基线，才能判断改善来自网络、调度还是缓存命中变化。

## 41.24 部署策略

部署时从模型能否放下和服务目标开始：

| 条件 | 初步考虑 | 重点验证 |
|---|---|---|
| 模型单卡能放下，主要要扩总吞吐 | 多个单卡副本做 DP | 请求路由、KV locality、API 入口容量 |
| 模型需要单机多卡 | 节点内 TP | 卡间互联、KV 容量、Decode 间隔 |
| 模型单节点放不下 | 节点内 TP 加跨节点 PP 常作为起点 | stage 均衡、activation 等待、网络稳定性 |
| Prefill 明显干扰 Decode | 先比较 chunk 调度；再评估 PD 分离 | 两池资源比例、KV transfer 和目标容量 |
| 前缀跨 worker 重复率高 | 先测本地缓存，再评估共享层 | 远端恢复成本、网络拥塞和权限边界 |

跨节点 TP 在高速网络上可能可用，但应由 collective 测量和 SLO 验证决定，不应仅凭 GPU 数量决定。PD 分离也需要确认 KV 交接成本没有抵消资源隔离收益。

## 41.25 调优思路

使用逐步扩展的对比方法：

1. **固定基线。** 选定模型、精度、提示/输出长度分布、并发和目标 SLO，记录请求阶段指标。
2. **扩展副本数。** 观察 DP 提升是否被 API/router 或 KV locality 限制。
3. **再扩单副本并行度。** 如果单机多卡，先测节点内 TP；模型放不下再测试 PP 或跨节点通信。
4. **单独测通信类型。** 对 collective、activation、KV transfer 和 remote fetch 分别记录大小、延迟、排队和 p99。
5. **一次变一项。** 改 rank 放置、router 权重、transfer 并发或 admission 阈值中的一个，再按同一流量复测。
6. **检查尾延迟和资源代价。** 同时看 TTFT、TPOT、tokens/s、GPU 空闲、NIC 队列、KV block 和超时。
7. **保留回退方案。** 如果远端路径过慢，能否回本地 Prefill、重算或迁移到其他副本。

不必为了完整性一次部署 DP、TP、PP、PD 和 remote cache。先解决被数据证明的瓶颈，再增加网络路径。

## 41.26 常见坑

- 把所有跨节点通信都说成同一类“网络慢”。
- Dense DP 副本和 MoE/EP 混合并行使用同一个“完全独立”假设。
- 不测网络就把 TP group 扩到多节点。
- 只看网卡平均带宽，不看 collective 等待和 p99 队列。
- 把远端 KV 命中率当成用户延迟收益。
- Router 只看 GPU 负载，忽略 prefix locality、目标空间和网络拥塞。
- Prefill 持续生成 KV，却没有对在途 transfer 做 admission/backpressure。
- 假设所有 KV transfer 都在 TTFT 上完全串行，或都能被 Prefill 计算完全覆盖。
- streaming 与大对象共享拥塞队列时，仍只检查 GPU 利用率。
- 元数据先发布，数据尚未完整到达；或取消后没有清理部分 transfer。
- 使用另一版本的框架参数或 rank 拓扑，直接套用历史 benchmark 数字。

线上服务的 p95/p99 往往比平均网络吞吐更能解释用户看到的卡顿。每个判断都要落到一条具体请求的通信阶段和等待时间。

## 41.27 面试官会怎么问

**问：DP 和 TP 跨节点有什么主要区别？**

答题要点：Dense DP 通常把请求分给独立副本，副本间没有该请求的逐层张量同步；TP 会在层执行中让模型 rank 协作，通信更频繁。MoE/EP 或混合并行可能改变 DP 的通信行为，要先说明模型结构。

**问：为什么很多部署把 TP 放在节点内？**

答题要点：TP 在模型层执行过程中可能反复使用 collective；跨节点链路会把延迟和拥塞带进多个 Decode step。节点内高速互联通常是优先选择，但模型、网络和框架经过测量后也可以采用其他布局。

**问：PD 分离的网络成本怎么估？**

答题要点：按输入 token、层数、KV heads、精度和布局估 KV payload，再用当前有效带宽估最低传输时间；加上队列、接收端准备和错误重试，与 Prefill/Decode 隔离带来的收益比较。

**问：远端缓存命中为什么还会增加延迟？**

答题要点：还要查索引、等队列、传输、校验并恢复到执行层级。必须和重新 Prefill 的等待及计算成本比较。

**问：TPOT p99 突然变差，你先查什么？**

答题要点：先看 Decode step 与 collective 时间，再按 rank 找慢节点和链路；检查 TP/PP 通信是否跨了新拓扑、网络队列和重传；确认远端 KV 是否意外进入生成关键路径。

**问：怎么做跨节点流量控制？**

答题要点：基于待传字节、目标 KV 容量、队列和 SLO 做 admission control/backpressure，避免 Prefill 侧无限生产 KV，并对取消、超时和部分传输设置清理策略。

## 41.28 标准回答模板

如果面试官问“如何设计跨节点 LLM serving”，可以这样回答：

> 我会先分清跨节点传的是什么。Dense DP 主要把请求分给不同副本；TP 在模型层执行中需要 rank 间协作；PP 在 stage 之间传 activation；PD 分离需要把 Prefill 的 KV 交给 Decode；远端 KV Cache 则承担缓存查找和复用。
>
> 如果模型能在一个节点上运行，我会先测节点内 TP 和多副本 DP。若单节点放不下，节点内 TP、跨节点 PP 是一个常见起点，但还要看 stage 是否均衡以及链路是否足够稳定。PD 分离要把 KV transfer 计入首 token 路径，远端缓存则要比较恢复和重算成本。
>
> Router 除了队列和 GPU 负载，还要看 KV locality、目标容量、网络距离和待传字节。过载时用 admission control/backpressure 限制长 Prefill 和大传输。观测上我会按请求阶段记录 TTFT、TPOT、collective、activation/KV transfer、队列和网卡 p95/p99，再用单请求时间线确认真正的等待点。

回答后用一个具体拓扑画出请求经过的节点和每段数据，能让面试官看出你会区分模型通信和缓存通信。

## 41.29 小练习

**练习一：标记通信路径**

画出一套两节点 serving：每节点有本地模型副本，一条请求由 router 分给其中一个副本。再画出将模型切为 TP、PP 或 PD 分离后的跨节点数据。

**自检：** 图中是否标出请求、activation、KV 和 collective？是否说明它们发生在一次请求的哪个阶段？

**练习二：估算 KV transfer**

沿用第四十章的示例：32,768 个 token 的 KV 约 4 GiB。若当前有效链路能提供 20 GiB/s，算出传输下限，再列出让真实时间变长的三个因素。

**自检：** 是否说明 4 GiB 是特定模型假设？是否把有效带宽和链路标称值区分开？

**练习三：排查 TPOT p99**

跨节点 TP 服务的平均 TPOT 稳定，p99 却突然升高。按顺序列出你要关联的请求、rank、collective、NIC 和链路数据。

**自检：** 是否先定位到具体 step/rank？是否检查慢节点、排队、错误和拓扑变化？是否避免一上来调整 batch size？

**练习四：决定是否做 PD 分离**

Prefill 与 Decode 资源互相干扰，但 P/D 需要跨机架传 KV。列出需要比较的两侧收益和成本。

**自检：** 是否把隔离收益与 KV 字节、网络 p99、目标 KV 空间、transfer 队列和失败恢复放在一起？

## 41.30 本章总结

跨节点 serving 要先按通信对象分类。DP 主要分发请求，TP 在层执行中需要 rank 协作，PP 在 stage 间传 activation，PD 分离传递 KV，远端缓存还增加索引和恢复路径。

网络是否影响用户，取决于它是否落在请求关键依赖上、能否与计算重叠，以及队列是否稳定。带宽、延迟、拓扑、拥塞和 p99 都要一起看。

部署从模型容量和服务目标出发：尽量用简单拓扑满足需求；增加节点并行或远端缓存前，测清通信成本。发生卡顿时，沿请求时间线拆出排队、计算、传输、恢复和响应转发，再决定改并行度、路由、流控还是缓存策略。

## 41.31 研究证据记录

本章来源版本、证据边界和未验证项见[研究记录](../../research/book-24-llm-inference-engine/book24-cross-node-serving-network-evidence-2026-12-09.md)。

## 本章面试题

**Q1：跨节点 serving 的网络瓶颈来自哪些流量？**
回答要点：TP/PP/EP 集合通信/激活/梯度?（推理无梯度）/参数/KV 传输/PD KV 迁移/prefix/远程缓存、请求/响应/流式/路由/负载均衡、模型加载/权重/镜像/存储/日志/trace/网关/网络/协议；不同流量大小/方向/延迟/带宽/拓扑/拥塞不同。

**Q2：为什么跨节点 TP/EP/PP 比单机多卡更难？**
回答要点：跨节点网络带宽/延迟/协议/拓扑/拥塞/故障/重传/拥塞控制/网卡/CPU/PCIe；小消息/同步/collective 延迟，大消息/All-to-All/带宽，PP 激活/微批/流水/等待；单机 NVLink/NVSwitch 高带宽低延迟域不再；扩展效率/尾延迟/成本需实测/拓扑。

**Q3：InfiniBand/RoCE/以太网在 serving 中的差异？**
回答要点：带宽/延迟/拥塞/无损/RDMA/CPU 开销/协议/运维/成本/生态；IB/RoCE 支持 RDMA/GPU Direct 等，以太网通用；实际看目标协议/网卡/交换机/配置/负载/拓扑/小包/重传；不能只按名义速率选，需端到端测/监控/排障；跨云/多租户/安全/合规。

**Q4：KV 传输在跨节点 PD 中的网络账怎么算？**
回答要点：KV 字节/层/头/维度/序列/精度/请求/并发→带宽/延迟/协议/拷贝/压缩/量化/分块/网络；P/D 比例/输出/缓存/预取/队列/峰值；KV 传输可能占带宽/拖 TPOT/TTFT/成本；用 RDMA/同机/压缩/流水/调度/隔离，需公式/压测/拓扑/回退。

**Q5：怎样用拓扑感知调度减少跨节点流量？**
回答要点：GPU/节点/NVLink/NVSwitch/机柜/交换机/网络距离/带宽/亲和/anti-affinity；并行组/副本/P/D/KV/前缀/流量/带宽/Capacity；调度需感知拓扑/带宽/NUMA/PCIe/网卡/端口/队列/租户；避免跨域/拥塞/碎片；监控/压测/容量/拓扑标签。

**Q6：serving 网络延迟/尾延迟怎样测量与定位？**
回答要点：分段：入口/网关/负载均衡/服务/网络/TP/集合通信/KV/存储/依赖；指标 RTT/带宽/丢包/重传/拥塞/PFC/ECN/队列/CPU/网卡/连接/协议；trace/网络计数/主机/交换机/应用时间戳/时钟同步；对照同/跨节点/流量/版本/拓扑；区分网络/计算/队列/应用。

**Q7：跨节点 serving 的安全/多租户/加密影响？**
回答要点：传输加密/TLS/IPsec/剪裁/证书/身份/授权/租户隔离/网络策略/防火墙/出口/密钥/审计；加密/KV/压缩/安全开销；跨域/云/供应商/合规/数据位置；KV/上下文敏感；共享网络/缓存/侧信道；性能/安全/隔离权衡。

**Q8：怎样优化跨节点 serving 吞吐/成本？**
回答要点：模型/并行/TP/PP/EP/PD/部署拓扑/批/长度/KV/量化/压缩/缓存/前缀/路由/扩缩/网络/协议/RDMA/多轨/拥塞控制/分片/副本/调度/容量；先 profile 瓶颈（计算/显存/网络/KV/存储/调度/依赖）；小步改/压测/对照/成本/质量/SLO/回滚；不能只加网卡/GPU。

**Q9：跨节点 serving 的故障模式/恢复是什么？**
回答要点：网络/链路/交换机/网卡/节点/GPU/驱动/KV 传输/P-D/副本/路由/时钟/配置/认证/超时/重试/幂等/分片/脑裂/状态不一致；检测/隔离/重路由/降级/重算/回退/恢复/审计/演练；跨服务 trace/日志/指标/责任；安全/多租户/数据。

**Q10：面试中怎样回答跨节点 serving 瓶颈？**
回答要点：先定义模型/负载/并行/拓扑/网络/请求/SLO→列流量与字节/延迟/带宽/拓扑/瓶颈→估算/实测（同机 vs 跨节点、计算 vs 网络、KV/集合通信/请求/存储）→优化选项/收益/代价/安全/故障→验证/回滚/容量/边界；不凭带宽规格/FLOPS 下结论。
