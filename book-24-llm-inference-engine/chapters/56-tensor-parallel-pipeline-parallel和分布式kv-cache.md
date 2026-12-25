# 第 56 章：Tensor Parallel、Pipeline Parallel 和分布式 KV Cache

先跟着一条请求走一遍：用户把提示词发给服务，router 选中一组 GPU；这组 GPU 一起处理提示词，算出第一个 token，再继续生成后续 token。请求结束后，系统释放这次请求占用的 KV cache。

这组 GPU 内部怎么分工，会影响模型能否装下、每个 token 要等多久、同时能接多少请求，以及某张卡或某个节点出问题后能不能恢复。**Tensor parallel（TP）和 pipeline parallel（PP）解决的是一个模型副本内部如何分工；分布式 KV cache 则要说清缓存放在哪些 rank、stage 或 worker，以及能不能转移。**

本章用“请求由谁接、模型怎么拆、KV 状态归谁、指标怎么查”四个问题，把这些概念连成一条 serving 执行路径。

## 56.0 本讲范围与资料

本章讨论单个 serving 副本里的 TP、PP，以及模型并行和跨 worker KV cache 的关系。读者不需要先学并行计算公式；先记住一个边界：router 需要把请求交给一组能够共同完成模型计算的 rank，而不是随便挑组内的一张 GPU。

公开实现的细节并不完全相同。本章用 [vLLM 并行部署文档](https://docs.vllm.ai/en/v0.34.0/serving/parallelism_scaling/)说明 TP/PP 的常见部署形态，用 [vLLM Context Parallel 文档](https://docs.vllm.ai/en/v0.34.0/serving/context_parallel_deployment/)校准 KV cache 的分片与复制边界，用 [NCCL collective 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)解释多 rank 如何交换结果。关于流水线空闲间隔，可参考 [Sarathi-Serve 的 OSDI 2024 论文](https://www.usenix.org/conference/osdi24/presentation/agrawal)；关于跨 prefill/decode worker 传 KV，可参考 [NVIDIA Dynamo 的 disaggregated serving 说明](https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving)和标明为实验性的 [vLLM disaggregated prefilling 文档](https://docs.vllm.ai/en/stable/features/disagg_prefill/)。

这些资料描述的是特定版本和实现，不代表每种模型、硬件拓扑或 serving 框架都使用同一种 KV layout、collective 或传输协议。本章会把通用概念和实现差异分开讲。

## 56.1 本章目标

读完后，你应该能围绕一个实际请求回答这些问题：

1. 一个完整模型副本、TP group 和 PP stage 分别是什么；router 应该把请求发到哪里。
2. TP 怎样拆一层计算，为什么有时需要收集分片结果或合并部分结果。
3. TP 和 PP 会怎样改变单请求延迟、通信和显存占用。
4. KV cache 在 TP ranks 与 PP stages 上可能如何分布，哪些细节必须查具体实现。
5. 跨 worker 复用或转移 KV cache 前，需要检查哪些兼容条件。
6. 线上变慢时，怎样结合端到端指标、rank 指标和 stage 指标定位问题。
7. 面试中怎样说明并行配置的收益、代价和验证办法，而不是只背参数名。

## 56.2 先区分三个概念

假设模型副本部署在一台多卡机器上。多张卡参与服务，并不意味着它们做同一件事。先看“模型被切在哪里”和“请求要发给谁”。

| 方式 | 切分对象 | 一个请求由谁处理 | 主要解决的问题 | 额外成本 |
|---|---|---|---|---|
| Replica parallel | 多份完整模型副本 | 选中其中一份副本 | 更多请求可以并行进入服务 | 多份权重占用更多显存 |
| Tensor parallel | 一层里的张量或算子 | 整个 TP group 协同计算 | 单卡放不下权重，或希望分摊层内计算 | rank 间同步与通信 |
| Pipeline parallel | 不同层分配给不同 stage | 请求依次经过各 stage | 把层放到多卡或多节点上 | stage 间传输、负载不均和等待 |

真实部署可以把这些方式组合起来。例如，一个 serving 副本内部使用 TP+PP，再部署多个这样的副本接收不同请求。此时“副本数”与“一个副本由几张卡组成”是两个不同维度。

### 56.2.1 Replica parallel

Replica parallel 的每个副本都能从输入提示词开始完成一次推理。router 选中一个副本后，这个请求通常由该副本持有，其他副本可以处理别的请求。

```text
请求 A ──> 模型副本 0（完整模型）
请求 B ──> 模型副本 1（完整模型）
```

这适合模型能装进单个副本、当前瓶颈是并发请求数量的情况。它不会自动让一个请求更快，也不会解决单副本显存放不下模型的问题。每份副本的 KV cache 通常也有自己的容量和生命周期。

面试里可以这样说：“副本并行把不同请求分给多个完整模型副本；它扩展请求并发，但不拆单个请求的一次前向。”

### 56.2.2 Tensor parallel

TP 把一层的一部分权重和计算分到多个 rank。一个请求进入 TP group 后，相关 rank 要共同完成每一轮前向计算。

```text
请求 A ──> TP group：rank 0 + rank 1 + rank 2 + rank 3
```

因此，TP group 才是路由和健康检查时需要关注的服务单元。rank 0 不是一份独立模型副本，不能单独拿到请求后就完成推理。

TP 常用于模型权重或层内计算需要多卡协作的场景。它可能让模型放得下，也可能缩短某些计算；但每层协作时的通信和同步会增加成本，所以 GPU 数增加不等于延迟一定下降。

### 56.2.3 Pipeline parallel

PP 把模型的不同层分给不同 stage。一个请求先经过前面的 stage，再把中间结果交给后面的 stage。

```text
提示词 -> stage 0（前几层） -> stage 1（中间层） -> stage 2（后几层） -> token
```

每个 stage 可以是一张卡，也可以是一个 TP group。PP 的关键是层的归属和 stage 之间的交接。它能把模型层放到更多卡或节点上，但单个请求需要经过多个 stage；如果只有少量请求可供流水，或者某个 stage 明显更慢，其他 stage 就会等待。

## 56.3 Router 看到的并行组

第 55 章讲过 router 如何挑 worker。现在把 worker 的边界再说准确些：对于 TP/PP 副本，router 面向的是能完成请求的 serving group。这个 group 可能包含多个 TP rank、多个 PP stage，或者每个 stage 里还有 TP rank。

```text
外部请求
  -> router
  -> 一个可接收请求的 serving group
       -> stage 0 的 TP ranks
       -> stage 1 的 TP ranks
       -> ...
  -> 输出 token 返回用户
```

路由前需要确认的事情包括：这个 group 是否加载了正确的模型和版本、所有必要 rank 是否就绪、剩余 KV 容量是否允许接收、当前是否过载。单个 rank 存活，不代表整个 group 可用；如果一次前向必须所有 rank 一起参加，某个 rank 不健康就可能让整个 group 暂停接单。

这不要求 router 了解每个算子。router 可以把执行细节留给 engine，但必须以 group 为单位接收健康和容量状态。group 内部如何分配 rank、如何同步数据，由 serving engine 和分布式运行时负责。

## 56.4 Tensor parallel 的基本直觉

可以把一层的计算想成“把很多输出通道算出来”。TP 将其中一部分工作放到每个 rank 上。关键不在于记住一个固定公式，而在于问：每个 rank 算完以后，下一步需要的是分片结果，还是合并后的完整结果？

### 56.4.1 Column parallel

一种常见做法是按输出通道切分权重。每个 rank 计算一部分输出，因此先得到的是几段输出片段。

```text
rank 0 -> 输出片段 A
rank 1 -> 输出片段 B
rank 2 -> 输出片段 C
```

如果后续算子也能直接接收分片输入，就可以继续让数据保持分片；如果后续步骤要求每个 rank 都拿到完整输出，就需要把片段收集起来，例如使用 AllGather。具体算子也可能采用融合或其他布局，不能假设每一层都在相同位置执行同一种通信。

### 56.4.2 Row parallel

另一种常见做法是按输入通道切分。每个 rank 用自己负责的输入部分计算一份贡献，最后需要把这些贡献合并，才能得到完整结果。

可以把它理解成几个人分别算账单的不同项，最后把金额加起来。若各 rank 都需要拿到合并后的结果，可以使用 AllReduce；若后续仍按 rank 分片处理，某些实现会选择 ReduceScatter 等方式，避免多复制数据。

NCCL 对 AllReduce、AllGather、ReduceScatter 等操作给出了明确的参与和结果语义；实际模型用哪个 collective，取决于张量布局和算子实现。[NCCL collective 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)也指出，相关 rank 必须以兼容的 count 和 datatype 参加 collective，否则可能出现 hang、崩溃或数据错误。

## 56.5 为什么 tensor parallel 有通信开销

切分计算可以减少单张 GPU 要做的工作，但 rank 之间需要交换或合并结果。一个请求要等必须参加的 rank 都完成相应步骤，才能继续往下走。

| 观察到的现象 | 可能原因 | 应检查什么 |
|---|---|---|
| GPU 算得不多，但端到端延迟高 | collective 等待、rank 间链路慢、rank 负载不均 | 每 rank 的算子时间、通信时间和同步等待 |
| 增加 TP 后吞吐反而下降 | 计算被分薄，但通信、同步和资源争用增加 | 同一负载下的总 tokens/s、rank 利用率和链路流量 |
| 只有少数 rank 持续拖后腿 | GPU 型号/时钟差异、NUMA、网络路径、数据或负载偏斜 | rank 到 GPU/节点的映射、每 rank 计算和通信分布 |
| 单机正常，跨节点明显变慢 | 通信跨越了更慢或更拥塞的网络边界 | collective 的节点内/节点间流量、网络拥塞与拓扑 |

所以不要只看 GPU 利用率，也不要只把 NCCL 时间归咎于“网络不够快”。先分清是 kernel 计算、数据搬运、同步等待还是 rank 不均。跨节点 placement 是否合适，要用实际模型和实际 workload 测量；不能仅凭“GPU 更多”判断。

## 56.6 Prefill 和 decode 对 TP 的压力不同

Prefill 一次处理一段提示词，通常有较多 token 可以一起计算；decode 则在已有上下文上逐步生成，每一轮为请求生成一个或少数 token。两者对计算、内存和同步的压力不同。

对同一个 TP 配置，建议分开记录：

| 阶段 | 重点观察 | 常见误判 |
|---|---|---|
| Prefill | 首 token 延迟、提示长度、每轮处理 token 数、算子与 collective 时间 | 只看平均请求延迟，忽略长提示词拖慢 TTFT |
| Decode | token 间延迟、并发数、KV 读取、每步同步与通信 | 只看一次性 prefill 吞吐，就认定在线生成也会更快 |

“Prefill 一定计算受限、decode 一定带宽受限”不是对所有模型和负载都成立的判断。模型结构、批量大小、上下文长度、硬件与 kernel 都会改变瓶颈。面试时先说明观察到的 workload 和指标，再讨论 TP 影响，比先背一个固定结论更可靠。

## 56.7 Tensor parallel 下的 KV cache

KV cache 保存请求已经处理过的 token 在 attention 层要继续使用的状态。为了节省显存，一些实现会让不同 TP rank 分别保存不同的 KV head；这样每个 rank 保存的内容更少。

但这个规则有边界。模型能分给 TP ranks 的 KV head 数量是有限的；TP rank 数超过可分的 KV head 数时，某些实现会让部分 KV 内容重复保存。vLLM 的 Context Parallel 文档明确描述了 KV head 分片、KV head 不足时的重复，以及 DCP 沿 token 维度进一步分片的实现路径。具体是否分片、复制多少、是否用其他布局，必须结合模型架构和 serving engine 的实现确认。

排查某个请求占了多少显存时，不要只用“KV 大小除以 TP 数”估算。还要确认模型是 GQA、MLA、混合 attention 还是其他结构；各 rank 实际保存多少 KV；是否存在复制、对齐和预留空间。配置日志和 rank-local 统计比套用一个通用公式更可信。

## 56.8 TP 下 block allocation 的一致性

Paged KV cache 用 block 管理请求的历史状态。TP ranks 必须对“这条请求有哪些逻辑 token、每个 rank 如何找到相应 KV 内容”达成一致，否则 attention 可能读错位置。

需要区分**逻辑 block 表**与**rank 本地物理存储**。一些实现可能使用相同的逻辑 block ID 映射到 rank 本地内容；另一些分布布局下，物理 ID 可以不同，但必须由正确的映射元数据连接起来。不能简单要求所有 rank 的物理 block 编号相同，也不能允许各 rank 对 token 顺序和所属状态各说各话。

| 必须对齐的内容 | 为什么 |
|---|---|
| request ID 与执行 attempt | 防止旧请求或重试请求的数据混入当前请求 |
| 已确认的 token 位置与逻辑块顺序 | 各 rank 读到的历史上下文必须对应同一段生成内容 |
| block 到 rank-local 存储的映射 | 让每个 rank 找到本 rank 应读写的 KV |
| 分配、释放和取消状态 | 避免一部分 rank 已释放、另一部分还在使用 |
| 模型层、head 与 KV layout | 防止把结构不兼容的缓存当作同一份状态 |

工程上要检查分配是否完成后才开始计算、失败时是否能回滚或隔离部分分配，以及释放操作是否会重复执行。同步边界和回收协议取决于具体 engine；本节列的是需要验证的正确性条件，不是某个框架的源码流程。

## 56.9 Pipeline parallel 的基本直觉

PP 把模型层分给多个 stage。stage 0 处理输入和前面几层，把中间激活交给 stage 1；stage 1 再交给下一个 stage。最后一个 stage 产出用于生成 token 的结果。

单个请求的基本路径可以画成：

```text
请求输入 -> stage 0 -> 中间激活 -> stage 1 -> 中间激活 -> stage 2 -> 输出
```

PP 的好处是，不需要把全部层都放进同一张卡。代价是中间激活要在 stage 之间传递，而且每个 stage 的工作量需要尽量平衡。不同 stage 可以跨 GPU，也可能跨节点；后者需要特别关注 stage 间网络路径。

请求的 KV cache 也会随层分布：一个 stage 通常持有其负责层对应的 KV。它不是“整份 KV 只存在最后一张卡”，而是多个 stage 一起持有完成请求所需的状态。

## 56.10 Pipeline bubble

当一个 stage 没有可处理的 micro-batch，只能等待前后 stage 时，流水线中就出现空闲间隔，常称为 bubble。举个简化的三 stage 例子：

```text
时间片 1：stage 0 处理请求片段 A；stage 1、2 等待
时间片 2：stage 0 处理 B；stage 1 处理 A；stage 2 等待
时间片 3：stage 0 处理 C；stage 1 处理 B；stage 2 处理 A
```

如果请求量很少，流水线还没填满就结束；如果某个 stage 更慢，后面的 stage 会等它；如果不同请求的 prompt 长度或 decode 工作差异很大，也会造成各 stage 的工作不均。

增加 micro-batch 可以让不同 stage 同时处理不同请求片段，但在线 serving 还要满足 TTFT、token 间延迟、显存容量和调度公平性。Sarathi-Serve 研究了 chunked prefill 和调度如何减轻阶段工作不均带来的 bubble；论文结果只适用于其模型、硬件和实验设置，不能直接当成本系统的性能承诺。[Sarathi-Serve（OSDI 2024）](https://www.usenix.org/conference/osdi24/presentation/agrawal)

调试时可以看每个 stage 的忙闲时间线、stage 间等待、输入队列和请求长度分布。仅有“GPU 利用率低”不足以证明问题来自 bubble。

## 56.11 Pipeline parallel 下的 KV cache

一个请求经过多个 PP stage 后，其完整 KV 状态分布在各 stage 所负责的层上。每个 stage 需要知道请求是否仍在运行、当前处理到哪个 token，以及本地 KV block 何时分配和释放。

可以把一次请求的状态记录成：

| Stage | 本地持有的内容 | 请求结束时要做的事 |
|---|---|---|
| stage 0 | 前段层对应的 KV 和本地 block 映射 | 确认不再有在途计算后回收 |
| stage 1 | 中段层对应的 KV 和本地 block 映射 | 与组内请求状态一致地回收 |
| stage 2 | 后段层对应的 KV 和输出阶段状态 | 完成终止状态传播与回收 |

这张表表达的是职责关系，具体层数、物理块位置和同步方式由实现决定。若一个 stage 失败，其他 stage 仍保有的 KV 并不会自动组成一份可从任意位置恢复的完整缓存。故障恢复要看引擎是否支持状态重建、请求重放或迁移；否则通常需要结束该 attempt，并在另一可用 group 上重新执行可重放的请求内容。

## 56.12 TP + PP 组合

大模型部署可能在每个 stage 内使用 TP，再用 PP 把不同层放到不同 stage。可以用下面的例子理解组织方式：

```text
stage 0: TP ranks 0、1、2、3，负责前段层
stage 1: TP ranks 4、5、6、7，负责后段层
```

一个请求先由 stage 0 的 TP ranks 协作，再将中间激活交给 stage 1 的 TP ranks。router 仍然把请求交给整个 serving group，而不是某个 rank。vLLM 的并行部署文档也展示了 TP 与 PP 组合的部署方式；具体参数和运行时行为应以目标版本文档为准。

组合时要同时验证：每个 stage 的 TP 通信是否留在预期拓扑内、stage 间链路是否足够、每段层的显存和执行时间是否平衡、KV 容量是否均衡。增加并行维度可能解决装载问题，却也会引入新的通信与协调成本。

## 56.13 分布式 KV cache 为什么难迁移

先区分两件事：

1. **同一个 TP/PP group 内的 KV 分布**：请求运行时，缓存按模型的并行布局分散在 ranks 或 stages 上。
2. **把 KV 从一个 serving group 转到另一个 group**：这是跨 worker 或跨节点的迁移、共享或 prefill/decode disaggregation，需要额外的传输和协议。

第二种不是 router 改一个 worker 地址就能完成。接收端必须能解释这份 KV，并且有位置存放。至少要核对模型和权重版本、KV dtype 与 layout、层和 head 的映射、block 大小与对齐、token 位置、请求/attempt 状态，以及传输完成和接收端可读的确认条件。不同 TP/PP 形状也可能需要重排或转换。

如果前提不满足，可靠的选择可能是继续留在原 worker、传失败后重算，或让请求失败并由上层按策略重试。是否迁移划算，还要把序列长度、KV 数据量、网络带宽、传输排队和重算时间放在同一条链路上比较。不能仅因远端已有相同前缀，就推断远程复用一定更快。

## 56.14 KV cache 的 locality

KV cache 留在本地，复用时通常不必跨节点搬运；因此，缓存位置会影响请求路由。实践中可以让“本地已有可复用 prefix”作为路由偏好，同时保留容量、健康状态和负载判断。

一种稳妥的决策顺序是：

1. 先排除模型版本不匹配、group 不健康或没有接收容量的目标。
2. 在可用目标中比较预计排队、可复用前缀和本地 KV 容量。
3. 若缓存目标暂时不可用，判断是转到其他 worker 重算前缀，还是排队等待；不要假设状态会自动跟过去。
4. 记录实际 cache hit、重算 token、路由等待和端到端延迟，验证 locality 是否带来收益。

Sticky routing 有助于维持局部性，但也可能把负载固定在少数 worker。要提供失效和过载时的 fallback，并把“保持缓存命中”与“及时接单”之间的取舍记录下来。

## 56.15 分布式 prefix cache

多个 worker 都有本地 prefix cache 时，系统需要决定如何发现缓存、如何用缓存，以及发现后是否值得跨 worker 取回。下面三种做法成本不同。

### 56.15.1 worker-local prefix cache

每个 worker 只查询自己的 cache。请求路由到已有匹配 prefix 的 worker 时，可以少做一部分 prefill；路由到别的 worker 时则可能需要重新计算。

优点是查找和访问路径简单；缺点是热点可能集中、不同 worker 间重复存储，或者负载均衡把请求送到没有缓存的副本。可先用 cache-aware preference 做实验，但要保留健康、容量和排队保护，避免为了命中缓存把请求堆在一个 worker 上。

### 56.15.2 centralized prefix directory

集中式目录记录“某个 prefix 可能在哪些 worker”。目录通常提供的是位置线索，不应被当作缓存本体；查询到目录后，仍要确认 entry 没过期、对应 worker 可用、prefix 确实匹配，并检查目标是否还有容量。

目录信息可能因为 eviction、worker 故障或异步更新而过期。因此目录不可用或记录失效时要有回退，例如忽略该条目、重新计算 prompt，或转向其他可用 worker。目录自身的查询延迟和一致性也应纳入测量。

### 56.15.3 remote KV reuse

如果要从远端 worker 复用 KV，系统必须找到缓存，还要把数据安全、完整地送到接收端，并确认 layout、版本和 token 位置兼容。传输完成前不能把“目录命中”当成“目标请求已经拥有可读 KV”。

Prefill/decode 分离就是一种明确需要跨 worker 传递 KV 的架构：prefill worker 生成 KV，随后交给 decode worker 继续生成。NVIDIA Dynamo 文档描述了该流程及其具体后端的传输元数据；vLLM 的 disaggregated prefilling 文档则明确标记了实验性范围。它们说明跨 worker KV 需要 connector 和传输路径，但不是所有系统的通用实现，更不能保证任何负载下都会提升性能。

## 56.16 Scheduler 和 parallel group 的关系

请求级 scheduler 决定哪些请求进入本轮计算、分配多少 token 或 KV block，以及何时暂停、继续或结束请求。TP/PP group 则保证模型计算所需的 ranks 一起执行。

两者的职责可以这样分：

| 组件 | 主要决定 | 不能单独保证的事 |
|---|---|---|
| 外层 router | 选择哪个可接单的 serving group | 不能凭路由动作搬走 group 内的 KV |
| group 内 scheduler | 接纳请求、安排 token 与 cache 资源 | 不能把缺失的 rank 当成普通空闲 GPU 忽略 |
| TP/PP runtime | ranks 间计算、通信和 stage 交接 | 不能替代请求级限流、取消和超时策略 |

真实系统中这些职责可能合并在同一服务进程，也可能分散在多个进程或服务。排查问题时要问清楚：哪个组件持有请求状态、哪个组件分配 KV、哪个组件能确认整个 group 健康、哪个组件做跨 group 的重试。

## 56.17 rank-local 数据

“一个请求的状态”不等于“每个 rank 都有完全相同的数据”。权重分片和本地 KV 是 rank-local 的；中间激活只在执行期间按实现流动；PP 下不同 stage 还拥有不同层的状态。

| 数据 | 常见所有者 | 排查时的问题 |
|---|---|---|
| 权重分片 | 对应 TP rank 或 stage | 模型版本和 shard 是否一致？ |
| KV block | 保存相关层/head/token 片段的 rank 或 stage | 本地映射是否对应正确的逻辑位置？ |
| 中间激活 | 当前计算 rank，随后可能发往下一个 rank/stage | 是否在正确的 attempt 和步骤上？ |
| logits / 采样状态 | 依模型与引擎实现而定，常由输出侧参与处理 | 哪个 rank 生成最终 token，结果如何传回调度器？ |
| 完整请求状态 | 通常由 engine 或其控制面管理 | 取消、重试、EOS 和回收由谁确认？ |

面试时不要武断地说“rank 0 总是负责采样”或“每个 rank 都有同一份 block table”。先说明逻辑请求状态、rank-local 数据和实现映射是三层不同概念，再指出需要通过目标 runtime 的接口和日志确认所有权。

## 56.18 分布式执行的指标

排查模型并行问题，要把用户看到的等待和 group 内部的等待对上。至少按相同请求 ID、attempt ID 和时间窗口关联以下数据：

| 指标 | 能回答的问题 |
|---|---|
| TTFT、ITL/TPOT、goodput | 用户体验和满足延迟目标的有效产出是否变化？ |
| 每个 stage 的执行时间与等待时间 | 哪一段层或交接最慢？是否出现 bubble？ |
| 每个 rank 的计算、collective 与同步时间 | 是算子慢、通信慢，还是其他 rank 拖住 group？ |
| stage 间传输量、耗时和队列 | PP 交接或跨节点链路是否拥塞？ |
| 每 rank / stage 的 KV 使用量、空闲块和分配失败 | KV 容量是否不均或某处成为 admission 瓶颈？ |
| 请求长度、并发和路由目标 | 变化是否来自 workload 或负载分布，而非并行配置？ |

平均值会掩盖 straggler。应同时看 p50/p95/p99、每 rank 分布和时间线。改 TP/PP 配置时固定模型版本、提示词和输出长度分布、并发、cache 冷热状态与压测方式；先确认可比，再讨论性能变化。

## 56.19 TP size 怎么选

TP size 没有脱离模型、拓扑和负载的通用答案。按这个次序试：

1. 先测单卡或最小可运行配置，确认模型权重、运行时空间和目标 KV 容量能否装下。
2. 若装不下或层内计算确实是瓶颈，再增加 TP rank；同时确认通信是否留在较快的节点内链路，或已经跨节点。
3. 检查模型的 KV head 数、attention 类型和实现布局，确认增加 rank 后 KV 是继续分片、部分复制，还是要配合其他并行方式。
4. 用目标在线负载分别测 prefill 与 decode，再测混合并发；关注 TTFT、ITL/TPOT、goodput、KV 容量和每 rank 通信时间。
5. 选满足模型装载、SLO 和资源预算的配置，而不是只看单项峰值吞吐。

vLLM 部署指南给出的是便于起步的配置示例，不是所有集群的最优选择。最终仍应按第 53 章的 benchmark 方法，对目标硬件和目标流量做对照实验。

## 56.20 PP size 怎么选

当单个节点的 GPU 不够放置模型，或者需要把层分布到更多设备上时，可以评估 PP。要检查的重点包括：

1. 每个 stage 分到的层数和实际计算量是否接近。层数相同不保证执行时间相同。
2. stage 间是否跨节点，激活传输的延迟和带宽是否能接受。
3. 目标并发能否提供足够的流水工作；低并发时，流水线可能经常处于填充或排空阶段。
4. prefill、decode、长短请求混合时，最慢 stage 是否随负载变化。
5. stage 的 KV 容量是否均衡，是否有某一段先耗尽可用 block。

如果能通过更多独立副本满足请求量，增加 PP 未必是更简单的选择；如果模型必须拆层才能装下，PP 又可能是必要条件。把“装得下”与“服务得快”分开验证。

## 56.21 常见错误

1. **把 TP group 里的 GPU 当作独立 worker。** 一个请求可能需要整个 group 一起参与。
2. **认为 TP 越大，单请求一定越快。** 计算减少的同时，collective 和同步成本可能增加。
3. **把 KV cache 一律按 TP 数平均切分。** KV heads、模型结构和实现布局会改变结果，某些情况下还会复制。
4. **要求各 rank 的物理 block ID 必须一样。** 应确认的是逻辑 token 到本地物理存储的映射正确且一致，不是强行比较编号。
5. **把 PP stage 数等同于 worker 数。** stage 可以由一个 TP group 构成，部署单位要按实际执行拓扑确认。
6. **把流水空泡归结为 GPU 不够快。** 还要检查 micro-batch 数、stage imbalance、请求长度差异和交接等待。
7. **认为 prefix 目录命中就等于 KV 可用。** 目录可能过期，远程 KV 还涉及传输和兼容性。
8. **只报告平均 tokens/s。** 需要同时报告用户延迟、goodput、并发、缓存状态和每 rank/stage 的分布。

## 56.22 面试高频问题

### 56.22.1 问：Replica、TP 和 PP 的区别是什么？

可以按切分对象回答：replica 是多份完整模型处理不同请求；TP 把层内张量和计算分给多个 rank，一个请求需要整个 TP group 协作；PP 把不同层分给不同 stage，一个请求依次经过这些 stage。它们可以组合，router 看到的应是能完成模型推理的副本或并行 group。

### 56.22.2 问：TP 为什么不一定能降低延迟？

因为它减少了每个 rank 的部分计算，却增加了 collective 和同步。若计算原本不是瓶颈，或者 rank 间通信跨越较慢链路，端到端延迟可能不降反升。我会固定模型和负载，对比不同 TP size 下的 TTFT、ITL/TPOT、goodput、每 rank 计算与通信时间，再决定配置。

### 56.22.3 问：KV cache 在 TP/PP 下怎么放？

TP 下具体布局依模型和 engine，可能按 KV head 分片，也可能在某些 rank 上重复；PP 下，不同 stage 通常保存自己负责层的 KV。跨 rank 的逻辑 token 映射必须正确。要准确回答容量和恢复行为，需要查目标实现的 KV layout、block table 和故障处理机制。

### 56.22.4 问：能否把请求路由到缓存命中的另一个 worker？

本地命中可以作为路由偏好，但远端命中不代表目标 worker 已经拥有可读 KV。需要检查版本、layout、dtype、层/head 映射、token 位置和接收端容量，再权衡传输、排队与重新 prefill 的成本。没有可靠传输协议时，就应重算或让请求留在原 group。

## 56.23 标准回答模板

> 在多 GPU inference 里，我会先区分副本并行、TP 和 PP。副本并行让多个完整模型副本接收不同请求；TP 把层内计算分到多个 rank，一个请求需要整个 TP group 同步协作；PP 把模型层放到不同 stage，请求会经过各 stage。router 应把请求交给一个完整可执行的 serving group，而不是组内的单张 GPU。
>
> TP 可以降低单卡权重和计算压力，但会引入 collective 和同步；PP 能把模型拆到更多设备上，但会有 stage 交接和流水空泡。KV cache 也要按模型并行布局分布：TP 可能按 KV head 分片或在部分 rank 复制，PP 通常由各 stage 持有本地层对应的 KV。准确布局要看模型结构和 engine。
>
> 我会先验证模型能否装下，再固定模型、输入输出长度、并发和 cache 状态，比较不同 TP/PP 配置的 TTFT、ITL/TPOT、goodput、每 rank 通信时间、stage 等待和 KV 容量。跨 worker KV 复用还要先确认格式兼容和传输成本，不能只依据目录命中做结论。

回答后可以补充具体项目里的数据和故障案例。没有实测数据时，明确说出验证方法比编造一个“最佳 TP 数”更可信。

## 56.24 小练习

### 56.24.1 练习一：画请求路径

假设一个副本使用 2 个 PP stage，每个 stage 内有 4 个 TP ranks。画出请求从 router 到生成 token 再返回用户的路径，并标出 router、stage、rank 和输出边界。检查自己有没有把 rank 误当成完整 worker。

### 56.24.2 练习二：定位延迟变化

改配置后 TTFT 下降，但 ITL 变高，整体 goodput 没变化。列出你会先检查的三类数据：prefill 与 decode 分项、每 rank collective 与计算时间、并发和 KV 使用情况。解释每类数据能排除什么原因。

### 56.24.3 练习三：判断远程 prefix 是否值得复用

worker A 有匹配 prefix，worker B 当前接收请求。列出在复用之前必须确认的兼容项，并比较远程传输与在 B 重做 prefill 的成本。写出目录过期、传输失败和目标容量不足时的回退路径。

### 56.24.4 练习四：准备面试追问

用自己的话回答：“如果模型必须使用多卡，我会怎样选择 TP 和 PP？”回答至少要包含：装载约束、硬件拓扑、流量特征、KV cache、性能指标和对照实验。不要只给参数值。

## 56.25 本章总结

1. Replica parallel 让多个完整副本处理不同请求；TP 切分层内计算；PP 切分模型层。
2. 路由目标是能完成一次推理的 serving group。group 内 rank 的协同由 engine 和分布式运行时负责。
3. TP 用通信换取计算或显存拆分；PP 用阶段交接把模型放到更多设备上，两者都可能影响延迟和吞吐。
4. KV cache 的实际分布受模型结构、并行方式和实现影响；逻辑 token 映射要正确，物理 block 编号不必在所有 rank 上相同。
5. 跨 worker KV 复用需要兼容检查、传输协议和接收端容量，也要和重新计算做成本比较。
6. TP/PP 配置要通过目标 workload 的端到端指标、rank/stage 时间线和 KV 容量来验证，不存在脱离场景的通用最优值。

## 56.26 研究证据记录

- 本轮来源版本、可支持的结论和未验证边界见[研究记录](../../research/book-24-llm-inference-engine/book24-tp-pp-distributed-kv-evidence-2026-12-09.md)。

## 本章面试题

**Q1：Tensor Parallel、Pipeline Parallel 和分布式 KV Cache 的关系？**
回答要点：TP 层内切权重/头/矩阵/每卡计算并通信；PP 按层/阶段切/流水/微批/激活；分布式 KV Cache 是并行后每卡/阶段保存/分片/复制/传输的 KV/状态；三者共同决定模型能否放下/延迟/吞吐/通信/扩展/故障/容量/服务架构。

**Q2：TP 下 KV Cache 怎样分片/复制/读写？**
回答要点：按 KV heads/head dim/层/序列位置/块切分到 GPU；query/attention 需对应分片/AllGather/AllReduce/通信；每卡显存/KV 容量/带宽/块/块表/布局/同步/写/读/释放；TP 大/通信/小消息/内核/版本；不是每卡保存完整 KV/复制相同。

**Q3：PP 下 KV Cache/激活/请求状态怎样流动？**
回答要点：层阶段分布 KV/激活/微批/请求/位置/块/状态；阶段间激活/请求/KV 传递；in-flight micro-batches/流水/气泡/调度/阶段内存/模型切分/权重加载；请求跨阶段 ID/顺序/取消/错误/恢复/版本；KV 在各阶段/GPU/可能迁移/复制；调度/容量/延迟/尾。

**Q4：分布式 KV Cache 有哪些共享/迁移/一致性问题？**
回答要点：块/前缀/共享/Router/副本/多模型/PD/多实例；KV 所有者/版本/模型/权重/位置/精度/块表/请求 ID/租户/权限；传输/共享/复制/失效/COW/引用/释放/故障/超时/取消/重试/重复；一致性/线性化/版本/校验/隔离/安全/审计；难/成本高。

**Q5：为什么 TP 不总是降低延迟/PP 不总是提升吞吐？**
回答要点：TP 每 token/层通信/AllReduce/同步/小矩阵/内核/网络/拓扑/批/上下文，计算分摊被通信/同步/切分开销抵消；PP 气泡/阶段不平衡/微批/激活/KV 传输/延迟/调度/请求/长度/尾；大 batch/长/小模型/网络/硬件/负载不同；需实测/瓶颈/模型/配置。

**Q6：并行 serving 的吞吐/延迟/成本如何权衡？**
回答要点：TP/PP/EP/副本/多实例/多模型/PD/量化/offload/批/缓存/KV/批/上下文/SLO；并行降低每卡显存/允许大模型但通信/复杂/资源浪费/故障/延迟/成本；副本/路由提高吞吐/可靠但权重/显存/成本；按目标模型/硬件/负载/SLO/预算选择/压测/回滚。

**Q7：分布式并行下的调度/路由/失败恢复怎么做？**
回答要点：调度需知道并行组/拓扑/rank/资源/带宽/模型/KV/批/优先级；Router 选副本/组/模型；失败 rank/worker/节点→整个组停/重试/重建/重算/降级/请求迁移；KV/状态/请求/流式/取消/幂等/重复/成本；容错/健康/演练/告警/版本/回滚；不能只单 worker 健康。

**Q8：怎样测试/验证 TP/PP/分布式 KV 正确性？**
回答要点：固定模型/权重/输入/seed/精度，比较单卡/参考 vs TP/PP 输出/logits/隐藏/KV/采样/停止；不同层/头/长度/批/位置/mask/边界/前缀/取消/故障/恢复；KV 分片/布局/读写/通信/一致/释放；数值误差/精度/版本/性能；小模型→大/多机/复盘。

**Q9：量化/内核/通信库/NCCL 对并行 serving 的影响？**
回答要点：TP/PP/EP 依赖 NCCL/通信库/算法/拓扑/网卡/RDMA/点对点/归约/启动/超时/版本/驱动/NVLink/PCIe；量化/精度/kernel/融合/Flash/编译/兼容/误差；通信/内核/负载/冲突/性能/故障/观测/调参/升级/回滚；不同库版本/环境差异。

**Q10：面试中怎样设计并行 serving 的 KV/调度？**
回答要点：先说模型/显存/长度/输出/SLO/硬件/网络→TP/PP/副本/PD 选型→每卡权重/KV 分片/布局/块/传输/共享/缓存→调度/批/路由/健康/故障/恢复→容量/延迟/吞吐/成本/压测/回滚；给一个模型放不下/扩展/故障场景走查，标假设/边界/未验证。
