# 第 24 章：Tensor Parallel、Pipeline Parallel 与 serving 并行

上一章讲了同一段 prompt 如何复用 KV blocks。本章继续看一类更大的工程问题：一张 GPU 放不下模型，或者一份模型副本接不住业务流量时，应该怎样使用多卡和多机？

先看一个容量规划场景：一个模型副本需要 4 张 GPU 才能运行，手里有 16 张卡。可以把卡分成 4 组，每组各跑一份模型，以接更多请求；也可以把 16 张卡都放进同一份副本，让单个模型有更多设备协作。两种做法都用了 16 张卡，但前者扩展的是服务副本数，后者扩展的是单份模型。它们解决的问题不同，通信、KV cache 和请求路由也不同。

本章沿着“设备里放什么、请求怎样经过设备、设备之间传什么、最后怎样验证”的路线，逐步比较 TP、PP、DP 和 EP。

## 24.0 本讲范围与资料

本章区分五个常被混在一起的词：

- Tensor Parallel（TP）：把单层内部的权重或计算分到多张 GPU。
- Pipeline Parallel（PP）：把不同模型层放到不同 GPU 或节点。
- Data Parallel（DP）：运行多个模型副本或副本组，让它们处理不同请求。
- 外部副本扩展：在服务入口后部署多个独立 engine，由路由层分发请求；目标与 DP 类似，但负载均衡由服务平台负责。
- Expert Parallel（EP）：把 MoE 模型中的 experts 分布到多个 GPU。

vLLM 细节以 v0.32.0 文档为例：并行选型见[Parallelism and Scaling](https://docs.vllm.ai/en/v0.32.0/serving/parallelism_scaling/)，DP 路由与 KV cache 见[Data Parallel Deployment](https://docs.vllm.ai/en/v0.32.0/serving/data_parallel_deployment/)，MoE 专家分布见[Expert Parallel Deployment](https://docs.vllm.ai/en/v0.32.0/serving/expert_parallel_deployment/)，显存和抢占取舍见[Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)。

TP 的矩阵分片机制可对照 [Megatron-LM 论文](https://arxiv.org/abs/1909.08053)。它介绍的是一套模型并行方法，论文中的训练性能数据不作为本章 serving 性能承诺。PP 的流水概念可以对照 [GPipe](https://arxiv.org/abs/1811.06965)；Serving 的具体调度与训练不同，需按框架和 workload 判断。

## 24.1 本章目标

读完本章，你应该能做到：

1. 看一张 GPU 拓扑图，说明每种并行方式把什么放在哪里。
2. 用一次 token 的执行过程解释 TP 的分片和通信，以及 PP 的 stage 传递。
3. 说明 serving DP 为什么能增加总处理能力，也为什么会让 KV cache 与 prefix cache 分散。
4. 解释 MoE 的 EP 为什么要做 token dispatch 和 combine，以及负载偏斜会造成什么影响。
5. 根据模型能否装下、目标是低延迟还是高吞吐、GPU 互联和请求分布，提出一个可验证的部署方案。
6. 讨论并行度对单卡显存、TTFT、TPOT、队列和尾延迟的影响，不把“加 GPU”直接等同于“更快”。

## 24.2 先把四种并行放在一张表里

| 做法 | 拆分或复制的对象 | 请求怎样运行 | 适合解决的问题 | 主要代价 |
| --- | --- | --- | --- | --- |
| TP | 单层内部的权重和计算 | 同一层的多个 GPU 协作处理同一个请求 | 单卡放不下权重，或单层计算需要分摊 | 层内频繁通信，延迟受互联影响 |
| PP | 模型层 | 请求按 stage 顺序经过不同 GPU/节点 | 单节点放不下模型，或 TP 通信代价太高 | stage 间等待，流水空泡，单请求路径变长 |
| DP | 模型副本或副本组 | 不同 DP rank 处理不同请求 | 单份模型能运行，但总吞吐不足 | 每个 rank 有独立权重/KV 状态，路由会影响负载和缓存命中 |
| 外部副本扩展 | 完整 engine 部署 | 外部 router 把不同请求发到不同 endpoint | 多集群、多机房或平台要独立控制扩缩、发布和故障 | 需要自己维护健康、路由、限流和副本指标 |
| EP | MoE experts | token 被路由到持有对应 expert 的 GPU，再汇总结果 | expert 权重大、单卡放不下或专家计算需要分布 | token 交换通信和专家负载不均 |

在一份 engine 副本内部，TP 和 PP 可以组合；多份副本又可以由 DP 或外部 router 扩展。MoE 模型还可能对 attention 与 experts 使用不同的并行方式。部署图上应分别标出“模型层怎样切”和“请求怎样分发”，不能只写一个总的 GPU 数字。

## 24.3 Serving 并行和训练并行有什么不同

训练和 serving 都会用到 TP、PP、DP 等名字，但执行任务并不相同。

训练通常反复执行 forward、backward、梯度同步和 optimizer 更新。Serving 通常不更新模型参数，它需要接收不同长度的在线请求，运行 forward，保存各请求的 KV 状态，按调度结果继续 decode，并及时把 token 发给客户端。

因此，同一种切分在两种场景下要回答不同问题：

- 训练更关心 step time、有效 batch、梯度/优化器状态和训练吞吐。
- Serving 更关心模型能否装下、每个 rank 能容纳多少 KV 状态、每个 token 需要经过几次通信、请求是否排队，以及 p95/p99 延迟是否稳定。
- Serving 的 DP 路由要考虑请求长度和各副本负载；它不靠梯度同步来更新权重。
- 训练里的 PP microbatch 结论不能原封不动套到在线 decode，因为在线请求长度不同、到达时间不同，而且客户端会等待 token 流。

vLLM 文档给出了自己的并行部署建议和 DP 路由形态。本文的通用概念不代替目标版本配置，也不把训练论文结果推成线上指标。

## 24.4 Tensor Parallel 的直觉

先不看术语，想象一层计算太大，需要两张 GPU 一起做。两张卡各持有一部分权重，各自算出自己负责的部分，再在需要的地方交换或合并结果。这就是 TP 的基本动作：切的是层里面的计算，不是把整层完整地交给某一张卡。

以一个全连接层为例，Megatron-LM 的常见做法会组合两种切法：

1. 有的矩阵按输出维度切开。两张卡用同一份输入，各自产生不同的一段输出。
2. 后续矩阵可以按输入维度切开。每张卡基于自己负责的输入片段算部分结果，再用 collective 通信把部分和合并。

这样读者可以追踪一个具体对象：输入 hidden state 进入某个 TP group；每个 rank 只用自己的权重分片计算；到了需要完整结果的边界，rank 之间执行通信；结果再供下一层使用。

Megatron-LM 论文解释了 Transformer 注意力和 MLP 中的行/列分片以及相应通信；vLLM v0.32.0 文档说明其实现包含 Megatron-LM 的 tensor parallel 算法。不同模型、算子和序列并行选项会改变具体通信位置，不能把一个纸面例子当作所有模型每层都执行同样数量的 collective。

## 24.5 TP 在 serving 中解决什么问题

TP 最常见的理由是单卡装不下某份模型的权重。假设一份模型权重本身就超过单卡可用显存，把它切给多张卡后，每张卡只保存自己负责的部分，模型才可能启动。

但工程上不能只算“权重除以卡数”。每张卡还需要 KV cache、运行时临时空间、通信 buffer 和其他框架开销；各层和参数的切分也未必平均。TP 有时会让每卡权重占用下降，从而给 KV cache 留出空间；vLLM 文档也把增加 TP 列为减少 KV 不足引发抢占的一种选项，同时提醒同步开销可能上升。[vLLM v0.32.0 Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)

如果模型已经能在单卡稳定运行，TP 不一定能让它更快。轻负载下，TP 可能增加跨卡通信，却没有足够计算量摊薄通信；高并发下，多卡切分也可能腾出更多 KV 空间。最终要看当前瓶颈是“权重放不下”“KV 不够”还是“计算吞吐不足”。

## 24.6 TP 为什么偏好同机高速互联

TP group 的设备要在层内交换结果。decode 时，每个请求会反复经过模型层，因此通信成本可能出现在许多 token 的执行路径上。若卡间互联慢，模型虽然能启动，单 token 的等待时间也可能上升。

vLLM v0.32.0 对多节点部署的常见建议是：TP 大小设为每节点 GPU 数，PP 大小设为节点数。比如两台各有 8 张卡的机器，常见布局是每节点内部做 TP=8，两个节点之间做 PP=2。文档也说明，TP 跨节点并非绝对不可用；高效跨节点 TP 需要高速互联，例如 InfiniBand。[vLLM Parallelism and Scaling](https://docs.vllm.ai/en/v0.32.0/serving/parallelism_scaling/)

因此面试时不要只说“跨节点 TP 不行”。更完整的回答是：TP 通信频繁，优先把它放在延迟低、带宽高的互联域内；跨节点 TP 要验证通信路径、NCCL 实际使用的网卡和目标负载下的延迟。若模型需要跨节点，先比较 TP+PP 与跨节点 TP 的实测结果。

## 24.7 TP 和 KV Cache 的关系

TP 会改变 KV cache 的分布方式。若模型把 attention heads 或 KV heads 切到多个 TP rank，每个 rank 通常保存自己负责部分的 KV 状态。请求在 TP group 中运行时，所有 rank 必须以兼容的分片布局执行同一条请求路径。

这里有两个容易误判的地方：

1. KV cache 不一定严格按 TP 度数平均缩小。模型的 KV heads、GQA/MQA 结构和框架实现都会影响分片或复制方式。
2. 增加 TP 会减少每卡权重占用，但同时会增加通信状态和 buffer。每卡最后能留给 KV cache 的空间要看启动时的实际显存分配。

若发生 KV cache 不足，要结合每卡 KV block 数、抢占计数、活跃请求数和上下文长度判断。不要只看“GPU 显存还有没有一点空余”，也不要假设 TP 翻倍就能让每卡 KV 容量翻倍。

## 24.8 Pipeline Parallel 的直觉

PP 切的是模型层。把模型想成一条由多层组成的流水线：第一组 GPU 放前一段层，第二组 GPU 放后一段层。一个请求的 hidden state 先经过第一段，再传给第二段继续计算。

以 40 层模型分成两个 stage 为例：

| 参与者 | 持有的层 | 收到什么 | 完成后送出什么 |
| --- | --- | --- | --- |
| Stage 0 | 第 0–19 层 | prompt token 的表示 | 经过前 20 层后的 hidden state |
| Stage 1 | 第 20–39 层 | Stage 0 的 hidden state | 最终输出所需的状态和 logits 路径 |

真实切分不一定均匀按层数一半分。不同层的计算、权重大小和通信负载可能不同，切分点要结合 profiling 与模型实现确认。PP 的直觉是“把层放到不同设备”，不是“每个设备都保存完整模型，然后等着接力”。

## 24.9 PP 适合什么场景

PP 值得评估的情况包括：

- 一台机器可用 GPU 数不足以容纳一份模型，需要跨节点。
- TP group 的通信链路不理想，而按层划分后 stage 之间的数据传输更可控。
- GPU 数量不能按 TP 所需维度整齐切分，按层切分能利用现有设备。
- 模型层数与不同设备的资源分布适合分阶段放置。

vLLM v0.32.0 文档还给出一个边界场景：模型能放在单节点，但 GPU 数不方便均匀切分，或节点缺少 NVLink 时，可以考虑 PP 来减少 TP 通信。不过这只是候选方案，不是普遍的性能保证；实际收益仍要对照模型、GPU 拓扑和负载测量。[vLLM Parallelism and Scaling](https://docs.vllm.ai/en/v0.32.0/serving/parallelism_scaling/)

PP 不能解决所有瓶颈。它降低单卡要保存的层数，但可能增加每个请求的 stage 等待，并引入 pipeline 调度、stage 均衡和跨设备传输问题。

## 24.10 Pipeline bubble 是什么

pipeline bubble 是某个 stage 暂时没有可执行工作。先看两个 stage 和三个独立请求的简化时间线：

| 时间 | Stage 0 | Stage 1 |
| --- | --- | --- |
| 第 1 步 | 请求甲 | 空闲 |
| 第 2 步 | 请求乙 | 请求甲 |
| 第 3 步 | 请求丙 | 请求乙 |
| 第 4 步 | 空闲 | 请求丙 |

流水填充以后，两个 stage 可以同时处理不同请求；开始和结束仍有空档。如果只有一个请求，Stage 1 必须等 Stage 0 先完成，所以更明显的等待会出现在单请求路径里。

在线 serving 比这张表复杂：请求随时到达，prompt 长度不同，prefill 和 decode 的工作量不同，某些请求还会停止或被抢占。2026 年一项 pipeline serving 研究把空泡分成 stage、microbatch、memory 和 prefill/decode 交接等来源，并指出调节单一参数可能同时影响多种空泡；这说明上线不能只凭“PP=几段”估算利用率。[Mind the Gap: Minimizing Bubbles in Pipeline-Parallel LLM Serving](https://arxiv.org/abs/2611.36722)

TP/PP 选型要同时看单请求延迟、稳定吞吐、TTFT、TPOT 和 stage 利用率。训练中的 microbatch 公式可帮助建立概念，但不能直接当作在线 serving 的预测值。

## 24.11 Data Parallel 的直觉

Serving DP 的核心是让不同模型副本处理不同请求。每个 DP rank 可以被理解成一个独立的请求处理组；如果每个 rank 内还使用 TP，那么这个 DP rank 内部又包含一组协同 GPU。

例如 8 张 GPU 可以有两种不同布局：

| 布局 | GPU 怎么分 | 单请求如何运行 | 首要目标 |
| --- | --- | --- | --- |
| DP=4、每份 TP=2 | 4 个副本组，每组 2 张卡 | 一个请求进入其中一组 | 多副本处理更多请求 |
| DP=1、TP=8 | 8 张卡组成一个副本 | 一个请求经过整个 8 卡组 | 更大的单副本或更大的单请求容量 |

这是概念布局示例，具体参数还要满足模型和 vLLM 版本要求。vLLM v0.32.0 将 DP 描述为在不同实例/GPU 上复制模型权重以处理独立 request batches；它也支持 DP 与 TP 组合。[Data Parallel Deployment](https://docs.vllm.ai/en/v0.32.0/serving/data_parallel_deployment/)

## 24.12 DP rank 的 KV Cache 是独立的

DP rank 各自有自己的 KV cache。请求甲先到 rank 0 并建立了 prefix cache；请求乙即使有同样的前缀，如果被发到 rank 1，也不一定能命中 rank 0 的缓存。

这会形成一个实际的路由取舍：

- 只按轮询分发，负载可能较平均，但重复前缀会被打散。
- 让同一类 prompt 尽量回到原 rank，可能提高 prefix cache locality，但该 rank 也可能因此排队更久。
- 只按 cache 命中路由，可能让某个“热”副本过载，反而损害 p95/p99 延迟。

vLLM v0.32.0 文档建议 DP 负载均衡考虑各 rank 当前 running/waiting 请求与 KV cache 状态，并指出不同 rank 的 KV cache 独立。[Data Parallel Deployment](https://docs.vllm.ai/en/v0.32.0/serving/data_parallel_deployment/)

工程路由要同时权衡排队长度、请求预计 token 数、KV 压力和 prefix locality。复用缓存是一个路由因素，不应成为唯一目标。

## 24.13 Internal、Hybrid 和 External DP load balancing

当有多个 DP rank 时，还要决定由谁把请求送过去。vLLM v0.32.0 文档描述了三种在线部署形态：

| 形态 | 请求路径 | 好处 | 工程责任 |
| --- | --- | --- | --- |
| Internal | 一个 API endpoint 内部选择 DP rank | 部署简单，客户端只看一个入口 | 大规模时要监控 API server 是否成为瓶颈 |
| Hybrid | 每个节点有 API server，节点间再由上游负载均衡 | 本机决策留在本节点，跨节点流量和单入口压力较低 | 要维护节点入口和 rank 的本地映射 |
| External | 每个 rank 或每组 rank 作为独立服务，由外部 router 分配 | 平台可结合更丰富的实时指标、发布和故障策略 | 平台要负责健康检查、路由、限流和缓存亲和性 |

“Internal / Hybrid / External”是 vLLM 文档中的部署形态。其他系统可能用不同名称。具体外部 DP CLI 的支持范围也因模型类型和版本而异，不能只根据拓扑图照抄参数。

## 24.14 Expert Parallel 的直觉

MoE 层中有多个 experts，router 会根据 token 状态选择其中一个或少数几个 experts 参与计算。EP 把不同 experts 放到不同 GPU。token 被选中后，系统要把它送到拥有相应 expert 的设备；expert 计算完成后，再把结果送回后续层。

这和 TP 的切法不同：TP 让多卡共同切一个层里的权重或计算；EP 主要把不同 expert 放在不同设备。MoE 层的路由也让负载随输入变化，同一时刻有些 GPU 可能收到更多 token。

在 vLLM v0.32.0 中，EP 可与 DP attention 和 TP 配合：启用 EP 后，expert layers 与 attention layers 的并行方式可能不同；官方文档还提供 Expert Parallel Load Balancer，用于根据实际 expert token 负载调整映射。[Expert Parallel Deployment](https://docs.vllm.ai/en/v0.32.0/serving/expert_parallel_deployment/)

选 EP 前需要确认模型确实是 MoE、框架支持目标模型和通信后端，并观察 dispatch/combine 通信与 expert 负载。expert 权重分开了，不代表 token 交换和负载均衡就自动免费。

## 24.15 如何选择并行策略

先问清楚当前问题是“模型放不下”还是“请求处理不过来”。

1. **一张卡能放下模型，也有足够 KV 空间吗？** 如果能，先测单卡；若只是总 QPS 不够，再考虑多个副本或 DP。
2. **单卡放不下，但一台机器多卡能放下吗？** dense 模型可先评估 TP，尤其设备互联速度足够时。要一起检查 KV cache 和 collective 开销。
3. **一台机器也放不下吗？** 考虑 TP+PP 或其他受支持的模型切分方式。常见布局是 TP 留在节点内、PP 跨节点；跨节点 TP 也可测试，但网络必须匹配通信需求。
4. **单副本运行正常，只是总吞吐不够吗？** 增加 DP 或外部副本。再设计请求路由，同时测队列公平性和 prefix cache locality。
5. **模型是 MoE 且专家权重或 expert 流量成为瓶颈吗？** 评估 EP，并观察 token dispatch、专家负载不均和相关通信。
6. **结果符合业务目标吗？** 用代表性的 prompt/output 长度、并发和请求分布比较 TTFT、TPOT、吞吐、队列和 p99。若目标没有改善，先回到瓶颈诊断，不要继续盲目加并行度。

vLLM v0.32.0 文档给出的单卡、单节点 TP、跨节点 TP+PP 和 MoE 方案是实用起点，不是绕过 workload 验证的规则。

## 24.16 并行度对进程数的影响

同样是 8 张 GPU，DP=4、每份 TP=2 与 DP=1、TP=4、PP=2 的进程和请求路径并不相同。前者是 4 个两卡请求组；后者是一份两阶段模型，每个 stage 内有 TP group。

规划部署时画出三张图：

1. **GPU 图：** 每张卡放哪些权重、KV 和通信 buffer。
2. **通信组图：** 哪些卡属于同一个 TP、PP、DP 或 EP group，通信跨不跨节点。
3. **请求路径图：** 请求入口如何选择 DP rank；进入副本后怎样过 TP/PP stages；完成后如何回传结果。

vLLM v0.32.0 文档中，一个 DP rank 对应一个 core engine 进程，rank 内还会启动相应 GPU worker；API server 和协调进程的数量则取决于部署方式。操作系统进程数会随 executor、版本和配置改变，不能只用 GPU 总数推算。第二十二章对 worker、executor 与 engine 的职责边界有进一步说明。

## 24.17 并行度对显存的影响

比较并行方式时，不要只看“权重被切了多少”，还要看 KV 状态、临时空间和通信 buffer 最后落在哪里。

| 并行方式 | 每卡权重 | 每卡 KV cache | 额外关注 |
| --- | --- | --- | --- |
| TP | 单层权重按实现分片 | 可能按 KV heads 或相关布局分片；不保证严格按 TP 数缩小 | collective buffer 和模型切分约束 |
| PP | 只保存分到该 stage 的层 | 保存该 stage 所需层的 KV 状态 | stage 负载不均、hidden state 传输 |
| DP | 每个副本/副本组独立保存权重 | rank 的 KV pool 与其他 rank 独立 | 多份权重和多份 cache 总量 |
| EP | experts 分散在 EP ranks；attention 可使用另一个并行组 | 由模型结构和组合配置决定 | token dispatch buffer、专家负载和冗余专家内存 |

vLLM 的 preemption 文档指出，增加 TP 或 PP 可能通过减少每卡权重占用间接给 KV cache 留出空间，但两者都可能增加通信或延迟成本。[Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)

最终要用启动日志和指标确认每卡 KV cache 容量、最大并发估计和实际抢占次数。不要把“总 GPU 显存相加”当作单个副本可用显存；并行组和 cache 分片方式决定了真实容量。

## 24.18 并行度对延迟和吞吐的影响

每种并行方式改变的是不同的成本：

- **TP** 可以分摊层内计算和权重，但要在设备间同步。若计算缩短小于通信等待，decode 的 TPOT 可能变差。
- **PP** 让模型跨 stage 放置。单个请求要经过各 stage；并发请求可以让不同 stage 同时工作，但 stage 空闲与失衡可能限制总吞吐。
- **DP** 增加可独立处理请求的副本数，通常更直接扩展总服务能力；单请求本身不一定变快。队列若分配不均，尾延迟可能恶化。
- **EP** 分散 expert 权重与计算，同时增加 token 路由和 expert 间通信；热门 expert 可能成为新的瓶颈。

因此压测至少同时记录 TTFT、TPOT/ITL、输入输出 token 吞吐、队列等待、p95/p99 延迟、GPU 利用率、KV cache 使用量和抢占次数。改变并行度时固定模型、精度、请求长度分布、并发和路由策略，否则比较结果无法归因。

## 24.19 拓扑：PCIe、NVLink、NVSwitch、IB/RDMA

“8 张 GPU”没有说明这 8 张卡怎样互联。PCIe、NVLink/NVSwitch 和跨节点 InfiniBand/RDMA 的带宽、延迟与拓扑结构不同，TP、PP 和 EP 对通信的要求也不同。

工程排查时先确认：

1. GPU 之间是否有 NVLink/NVSwitch，哪些卡彼此直连。
2. 多节点是否配置了高速网络，NCCL 实际选用了哪张网卡和哪条路径。
3. 容器是否看到需要的设备、网络接口和共享内存。
4. 启动日志有没有回退到较慢的通信方式，是否出现 collective hang 或重试。
5. 用目标模型和目标并发跑通信/推理测量，不能只根据网卡型号推测性能。

vLLM v0.32.0 的文档专门给出了 InfiniBand 通信路径配置与排查入口。设置了 RDMA 变量不等于实际数据一定走 RDMA；需要看运行日志和指标确认。

## 24.20 常见配置例子

以下是选型练习中的候选拓扑，不是无需验证即可复制的生产配置：

| 资源与目标 | 可先验证的布局 | 重点风险 |
| --- | --- | --- |
| 单副本能放在一张卡，总请求量不够 | 多个单卡副本，外部负载均衡；或框架支持的 DP | 每个副本独立 KV cache，热点和排队可能不均 |
| 模型需要两张同机 GPU 才能容纳，有 8 张同类 GPU | 4 个两卡 TP 副本，或一个更大 TP 组，按模型容量与 QPS 目标比较 | 多副本更利于总并发；一个大组更有利于单副本容量，但通信更集中 |
| 模型需要超过单节点的显存，两节点各有 8 张卡 | 先测每节点 TP=8、跨节点 PP=2 的布局 | stage 切分、跨节点传输和 pipeline 空泡 |
| MoE 模型的专家权重或专家负载成为瓶颈 | 按 vLLM 目标版本支持范围评估 DP attention + EP experts | all-to-all 后端、专家热点、内存占用和模型支持 |
| 模型能运行，但 p99 延迟很高 | 暂不先改并行度；先查路由队列、stage 不均、collective 等待、抢占 | 平均值掩盖热点与尾部排队 |

做容量规划时，应先从一个可启动的单副本配置开始，测出权重、KV cache 和运行时 buffer 的真实占用，再增加副本或并行组。估算可以筛掉明显装不下的方案，但不能代替实际启动和压测。

## 24.21 常见工程坑

| 现象 | 可能原因 | 先看什么 |
| --- | --- | --- |
| 多卡可以启动，但 TPOT 比单卡更差 | TP collective 等待或跨节点链路慢 | NCCL 通信路径、每 token 通信耗时、GPU 利用率 |
| 模型不再 OOM，但可用并发很低 | 权重切分释放的空间不足以容纳预期 KV cache | 每卡 KV blocks、抢占计数、请求上下文长度 |
| DP 开大后 p99 变差 | 某些 rank 的队列更长，或 cache locality 与负载均衡冲突 | 分 rank running/waiting、KV 使用、队列等待和命中 token |
| PP 吞吐不升 | stage 层数/计算不均、流水填充不足或阶段传输等待 | 各 stage 的忙闲时间、请求到达和 prefill/decode 分布 |
| MoE 负载波动大 | token 常被路由到少数 experts | 每 expert token 计数、dispatch/combine 等待和负载均衡 |
| 启动挂起或跨节点吞吐异常低 | NCCL、网络接口、容器网络或 rank 配置不一致 | 各节点环境、通信组、NCCL 日志和实际网卡 |
| GPU 看起来不忙，服务仍很慢 | API server、CPU tokenizer、detokenizer、IPC 或队列成为瓶颈 | CPU、队列、API worker、首 token 路径的分段耗时 |

排查时先建立一个能稳定复现问题的 baseline，再一次改变一个并行或路由因素。若几个因素同时改变，出现改善或退化都难以解释。

## 24.22 面试官会怎么问

**问：TP、PP、DP 的区别是什么？**

先说切分对象：TP 切单层内部张量，PP 切模型层，DP 复制请求处理副本；再说明各自解决容量、单副本执行还是总吞吐问题。

**问：为什么不能一味增大 TP？**

权重和计算可以分到更多卡，但 collective 次数与拓扑会影响每个 token 的执行时间；TP 增大也可能超过模型切分约束，必须比较 TPOT、KV 容量和通信耗时。

**问：什么时候用 PP？**

单副本需要跨节点、TP 通信成本高或设备切分不均时可以评估；同时要看 stage 均衡、pipeline 空泡和单请求路径。

**问：DP 会不会让两个请求共享同一个 prefix cache？**

通常不能假设会。DP rank 有独立 KV cache；要复用就需要请求路由到拥有对应缓存的 rank，或使用目标系统明确支持的跨实例缓存方案。

**问：如何判断多卡到底有没有提升？**

先说明基线和业务目标，再用相同模型、硬件、输入长度分布、并发和路由，比较 TTFT、TPOT、吞吐、队列、p99、KV 使用和抢占。只报单一 tokens/s 不足以说明服务更好。

**问：MoE 的 EP 和 TP 有什么差别？**

TP 分片单层的计算；EP 把不同 experts 放到不同 rank，token 需要按 router 结果传到对应 expert，计算后再汇总。EP 的瓶颈可能是 all-to-all 或热门 expert。

## 24.23 标准回答模板

如果面试官问“如何为 serving 选择 TP、PP 和 DP”，可以这样回答：

> 我先确认问题是单副本装不下，还是总请求量不够。如果单卡能放下模型和需要的 KV cache，先测单卡；只缺总吞吐时，再增加副本或 DP。
>
> 如果单卡放不下但同机多卡可以容纳，我会评估 TP，因为同机高速互联更适合层内频繁通信。如果单节点仍放不下，或 TP 通信成本过高，再比较 TP 留在节点内、PP 跨节点的方案，同时检查 stage 是否均衡、通信是否走预期网络。
>
> DP 主要增加处理不同请求的副本数，每个 rank 的 KV cache 独立，所以路由要同时看队列与 prefix cache locality。MoE 模型若专家权重或 expert 负载成为瓶颈，我会进一步评估 EP 和 token dispatch/combine 的成本。
>
> 最后用目标业务的 prompt/output 长度和并发做对照，检查 TTFT、TPOT、吞吐、队列、p99、KV 使用和抢占。并行度是否值得，取决于实际瓶颈和拓扑，不是卡越多越好。

## 24.24 小练习

1. **比较 16 张卡的两种用途。** 一份模型副本需要 4 张卡。画出 4 个四卡副本与一个十六卡副本两种布局，说明各自更可能解决什么问题，以及每种需要观察哪些指标。
2. **沿 token 走一次 TP。** 画出两张 GPU 各持有一部分线性层权重的示意，说明各自计算什么、何时需要合并结果；再指出如果通信链路变慢会影响哪里。
3. **画出 PP 时间线。** 使用两个 stages 和三个独立请求，标出填充与排空时哪个 stage 暂时空闲。然后说明为什么同一请求的下一个生成 token 不能跳过前一个 token 的依赖。
4. **分析 DP cache miss。** 请求甲在 rank 0 建立长 prefix cache，请求乙被发到 rank 1。解释乙为什么可能重做 prefill；提出一种兼顾排队和缓存亲和性的路由观测方案。
5. **排查 TPOT 变差。** 设计一个最小对照实验，固定负载，只改变 TP 规模；列出能区分“计算缩短”和“通信增加”的指标。
6. **MoE 专家热点。** 画出 router、EP ranks、token dispatch 和 combine 的路径；列出发现某个 expert 成为热点时要收集的两类计数或耗时。

## 24.25 本章总结

TP 把单层内部计算分给多个 GPU，PP 把不同模型层放到不同 GPU 或节点，DP 或外部副本把不同请求分配到多份模型服务，EP 则把 MoE experts 分布到不同设备。它们解决的问题不同，也会把权重、KV cache、通信和队列放在不同位置。

工程选型要从瓶颈开始：单副本能否装下、需要多少 KV 空间、请求是受算力还是排队限制、GPU 之间怎样互联、DP 路由会不会损失 prefix locality、MoE experts 是否失衡。然后在真实 workload 上比较 TTFT、TPOT、吞吐和尾延迟。

下一章将把 scheduler、KV cache、worker 和并行布局放进同一条性能诊断流程，练习如何识别 vLLM serving 的真实瓶颈并调整参数。

## 本章面试题

**Q1：Tensor Parallel、Pipeline Parallel 与 serving 并行的关系？**
回答要点：TP 切模型权重/层内张量/头/矩阵，每卡算一部分并集合通信；PP 按层/阶段切流水/微批，存在气泡/激活传输；EP 切专家/路由；serving 并行还包括数据/副本/多模型/路由/KV/PD；选择需模型/显存/带宽/延迟/吞吐/硬件。

**Q2：TP 怎样切模型，通信/收益/瓶颈是什么？**
回答要点：按列/行线性/注意力头/MLP/Embedding/权重切分各 GPU，每层/每 token 需 AllReduce/AllGather/ReduceScatter/通信；显存/计算分摊但通信量/延迟/拓扑/NVLink/网络限制扩展；TP 增大降低每卡/延迟可能增加通信/同步，需实测。

**Q3：PP 的流水线气泡/微批怎样影响 serving？**
回答要点：按层切阶段/微批填充/流水，prefill/decode 需激活/KV/阶段传递；气泡/启动/尾/微批/调度/显存/通信；batch/请求长度/流水线深度/阶段时间不平衡；PP 主要省显存/扩模型，延迟/吞吐需流水设计/KV/跨阶段协调。

**Q4：为什么 TP 不一定降低延迟，PP 不一定提高吞吐？**
回答要点：TP 通信/同步/allreduce/层切/小矩阵/内核/网络可抵消计算分摊，且每 token 需跨卡；PP 气泡/微批/阶段等待/传输/stage 不均衡/请求/长度；需模型/硬件/网络/批/负载/并行配置/实测，不能只看显存/参数分摊。

**Q5：Serving 中的并行层级/组合有哪些？**
回答要点：单 GPU 内 kernel 并行；单机多卡 TP/EP/PP/CP/序列/DP；多机 TP/PP/EP/DP/PD；多副本数据并行/路由/负载均衡；多模型/多租户；KV/prefix/PD 分离；每一层带宽/延迟/通信/故障/调度不同，组合需设计。

**Q6：KV Cache 在 TP/PP/EP 下怎么放？**
回答要点：TP 按 KV heads/维度/层/头切分，每卡保存部分 KV/重复/收集；PP 按层阶段分布 KV/激活；EP 专家/路由/KV 可能依赖；并行变化时 KV 布局/大小/通信/重计算/迁移/一致性；块/块表/分页/共享/prefix 需适配；不能假设单卡布局。

**Q7：多副本与 TP/PP 的取舍是什么？**
回答要点：副本复制完整权重/服务独立，扩展/容错/隔离/负载均衡简单但总权重/显存/多模型成本；TP/PP 共享模型/切分扩展大模型但通信/复杂/故障耦合/扩容/部署难；按模型大小/SLO/成本/流量/隔离/复用/硬件选择。

**Q8：并行 serving 的通信/网络/拓扑瓶颈有哪些？**
回答要点：层内 TP allreduce/带宽/延迟；PP 激活/KV/微批/跨节点；EP all-to-all/吞吐；副本/路由/负载均衡；PD KV 传输；多机网络/IB/RoCE/拓扑/NCCL；跨节点带宽/延迟/拥塞/故障；小消息/同步/启动；需要 profile/对照/拓扑调度。

**Q9：并行 serving 的 KV/状态/故障/一致性难点？**
回答要点：每卡/阶段 KV/激活/权重分片/复制/通信；请求/取消/释放跨 worker 一致；worker 失败/部分状态/死锁/重试/恢复/重算/迁移；KV/prefix/缓存跨分片/共享/权限；拓扑变化/扩缩/版本/部署/健康检查；async/streaming 状态。

**Q10：面试中怎样设计并行 serving 方案？**
回答要点：给模型/参数量/显存/上下文/输出/SLO/QPS/硬件/网络/预算→单卡容量/TP 需求/PP 层/副本/编码/批/缓存；画请求/权重/KV/通信/故障/路由；比较单卡/副本/TP/PP/PD/量化/offload 的质量/延迟/吞吐/成本；给假设/瓶颈/压测/回滚/未验证。
