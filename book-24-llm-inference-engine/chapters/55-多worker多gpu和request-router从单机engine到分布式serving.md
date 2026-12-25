# 第 55 章：多 worker、多 GPU 和 request router：从单机 engine 到分布式 serving

当单 worker 开始排队，最直观的想法是再加几张 GPU。但“加 GPU”有两种完全不同的结果：可以多放几份完整模型，让不同请求并行处理；也可以把一份大模型切到多张卡上，让同一个请求由多卡协作。

第一种需要 router 把请求分给不同的 worker；第二种通常由模型并行运行时在 worker 内部协调。部署图里把它们画成一样多的 GPU，系统行为却不一样。

本章先弄清 router 实际要选择什么，再讨论负载、KV cache、故障和重试。核心问题不是“请求平均落在哪台机器”，而是“这个请求适合哪个可用的 serving worker，失败时怎样不把已经发出的回答变成重复或错乱的流”。

## 55.0 本讲范围与资料

本章聚焦把单 worker serving 扩展为多个可路由目标。这里的 worker 是 router 能够选择的 serving 实例或实例组，不一定是一张 GPU，也不一定是一个进程。

当前 vLLM 文档区分内部、混合和外部 data-parallel load balancing；外部 router 可以把独立 DP rank 当作不同部署，并使用各服务的实时遥测作路由依据。vLLM 的并行指南则说明，单个模型副本可以由 tensor parallel 或 pipeline parallel 使用多 GPU 执行。[vLLM Data Parallel Deployment](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment/)；[vLLM Parallelism and Scaling](https://docs.vllm.ai/en/v0.34.0/serving/parallelism_scaling/)

具体 router 的策略和指标会随框架及版本变化。正文用 SGLang sgl-router 和 NVIDIA Dynamo 当前公开设计作例子，说明 cache locality 和活动负载如何共同影响选择，不把示例默认值说成普遍配置。[SGLang sgl-router](https://github.com/sgl-project/sglang/tree/main/sgl-router)；[NVIDIA Dynamo KV-aware Routing](https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/kv-aware-routing)

## 55.1 本章目标

读完后，你应该能：

- 说清 router 的目标是选择可服务请求的 worker 或 worker group。
- 先检查模型、adapter、上下文和健康状态，再比较负载。
- 解释 round-robin 的边界，以及 cache-aware、session-aware 和负载均衡的取舍。
- 区分独立模型副本与单个模型内部的多 GPU 并行。
- 说明 worker 故障时，哪些请求可以重试、哪些应该显式结束 stream。
- 讲清 API、router 和 worker 分别拥有哪类状态。
- 设计能看出热点、KV 压力、缓存局部性和故障恢复的多 worker benchmark。

## 55.2 为什么需要多个 worker

一个 worker 忙不过来时，先要确定瓶颈是什么：

| 现象 | 可能的扩展方向 |
| --- | --- |
| 模型能放下一张卡，但单卡吞吐或并发不够 | 增加独立模型副本，让多个 worker 分担请求 |
| 单张卡放不下模型权重或 KV 工作集 | 用多张 GPU 组成一个模型并行 worker |
| API 接入、tokenizer 或 router 自身先饱和 | 扩展相应入口或控制组件，不一定增加模型 GPU |
| 某个模型/adapter 的请求集中造成热点 | 增加相应能力的 worker，或调整 placement 和 admission |

多个完整副本可以独立维护 scheduler、KV pool 和 prefix cache。请求之间更容易隔离，但每个副本都需要模型权重和自己的缓存空间。

若一份模型由多卡协同，router 看到的可以是一个多卡 serving group。请求分到这个 group 后，如何在 GPU 之间切分模型计算，由 worker 内部并行运行时处理。

## 55.3 最小多 worker 架构

教学版请求路径可以这样画：

~~~text
Client → API Server → Request Router
                           ├─ Worker A → Engine A → GPU group A
                           ├─ Worker B → Engine B → GPU group B
                           └─ Worker C → Engine C → GPU group C
~~~

Router 先找出有能力处理请求的 worker，再依据健康、负载、缓存和准入状态选择目标。worker 接收请求后，仍由自己的 engine 处理 scheduler、KV 分配、模型执行和请求进度。

Router 不应直接修改 worker 的 scheduler queue 或释放它的 KV block。它可以发送 admission、取消或负载查询消息，但 worker 的 engine 状态由 worker 自己负责。

多副本的输出可以由 worker 直接回到 API server，也可以经过 router 转发。请求控制路径和 token 数据路径可以分开设计，后面 55.18 会比较这两种选择。

## 55.4 WorkerHandle

Router 需要一份可更新的 worker 信息，但不需要知道 engine 的全部内部对象。可以把它看成一个带时间戳的能力和负载快照：

| 信息 | 例子 | 用途 |
| --- | --- | --- |
| 能力 | model/revision、adapter、最大上下文、支持的模态 | 过滤不能服务该请求的 worker |
| 健康 | startup、ready、draining、unhealthy、heartbeat 时间 | 决定是否还接新请求 |
| 活动负载 | router in-flight、worker running/waiting、pending prefill tokens | 判断目前的排队压力 |
| KV/cache | 本地可用 KV、使用率、可复用 prefix 信息 | 评估容量和重复 prefill 成本 |
| 近期结果 | TTFT/TPOT 分布、拒绝、抢占、错误 | 发现一个“健康但服务质量已恶化”的 worker |

负载快照要带采集时间。服务端排队数可能比 router 自己维护的 dispatch 计数更慢更新；burst 到达时，单看旧快照会把很多新请求一起送进同一个看起来空闲的 worker。当前 SGLang sgl-router 文档就把 worker 报告的等待状态与 router 侧 in-flight cap 分开处理，并说明 load report 有滞后。[SGLang router admission signals](https://github.com/sgl-project/sglang/blob/main/sgl-router/README.md)

不同 worker 的 block size、KV 容量和模型能力可能不同。不要直接比较不兼容的绝对 block 数；先比较各自的可用比例、预测请求需求或统一定义的剩余容量。

## 55.5 为什么 round-robin 不够

Round-robin 每次把请求交给列表中的下一个 worker。它适合做简单 baseline，也能在请求成本、worker 能力和负载都接近时分散请求。

但它数的是“请求个数”，不是“还要做多少工作”。下面两条请求虽然各算一个，负担可能完全不同：

- 短 prompt、短输出，只需要较少 prefill 和 KV。
- 长 prompt、长输出，会占用更多计算、生成时间和 KV blocks。

再加上 GPU 性能、等待队列、KV 空间和缓存命中状态可能不一样，平均发给每台机器相同数量的请求，并不保证每台机器同样忙。

一种常见的 load-aware 思路是从候选 worker 中抽出少数几个，再比较它们的近期负载，例如 power-of-two choices。当前 SGLang router 将这种方式作为负载策略之一。它仍然依赖选什么信号、遥测多久更新一次和候选是否有能力处理请求，不能替代健康和 admission 检查。[SGLang routing policies](https://github.com/sgl-project/sglang/blob/main/sgl-router/README.md)

## 55.6 load-aware routing

一个清楚、易排障的路由过程可以拆成四步：

1. **能力过滤**：模型版本、adapter、上下文长度、模态和部署配置是否匹配？
2. **健康过滤**：worker 是否 ready，负载数据是否过期，是否处于 draining 或故障状态？
3. **负载与 locality 比较**：队列、prompt 工作、decode 活动、KV 压力和 prefix 命中如何影响预计完成时间？
4. **Admission 确认**：目标 worker 当前是否仍愿意接这个请求？若不接，按策略重选或返回可重试的过载结果。

Router 的估算可能因为并发变化而很快过时，所以它提供的是候选排序，不是对容量的最终承诺。最终是否准入由 worker 检查；若同时出现多请求竞争，应使用可追踪的拒绝和 fallback 流程。

不要用一组没有测量依据的加权分数把所有信号混成一个数字。先说明选择规则：哪些是硬过滤条件，哪些是偏好，什么情况触发 fallback。这样面试官和排障人员都能判断这次路由是怎么作出的。

## 55.7 请求成本估算

请求成本至少有四个不同部分：

| 成本 | 主要影响因素 | Router 可用的估计 |
| --- | --- | --- |
| Prefill 工作 | 还没被 cache 覆盖的输入 token 数 | tokenized prompt 长度减去候选 worker 可复用部分 |
| Decode 工作 | 实际生成长度和当前 decode 活动 | max output 可作上限，历史长度分布可作估算 |
| KV 容量 | prompt 与生成历史，以及 cache 引用状态 | 按候选 worker 的 block 规则估算；由 worker 最终准入 |
| 输出负担 | 生成 token 数、streaming 和客户端消费速度 | 近期输出长度与输出队列状态 |

max output tokens 是上限，不是实际生成长度。若 router 为每个请求都按最长可能输出占满预算，会低估可用容量并造成拒绝；若只按平均输出计算，又可能过度准入。工程上可以把“容量硬上限”和“预计平均工作”分别记录。

Prefix cache 会改变各候选 worker 的 prefill 估计，但不会让命中的 KV blocks 不占空间。Router 应比较请求在不同 worker 上的预计工作，同时将共享缓存的容量和活动负载一起纳入准入判断。

## 55.8 least-loaded 也不总是最优

假设请求共享一个很长的 system prompt：

| Worker | 缓存情况 | 当前负载 |
| --- | --- | --- |
| A | 已缓存大部分 prompt 前缀 | decode 队列较长 |
| B | 没有这段前缀 | 当前比较空闲 |

只看队列，B 看起来更适合；只看缓存，A 看起来更适合。要比较的是候选 worker 处理“未命中 prompt + 当前排队工作 + decode 负载”之后的预期代价。

当前 NVIDIA Dynamo KV-aware routing 将 cache overlap 与活动 prefill/decode load 合并；cache 更热不保证该 worker 一定中选，若活动负载过高，较冷但更空的 worker 可能更合适。[Dynamo KV-aware Routing](https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/kv-aware-routing)

这就是 locality 和 load balance 的实际取舍，不存在单看一个 queue size 或 cache hit 就总能选对 worker 的规则。

## 55.9 sticky routing

Sticky routing 是让一类相关请求尽量回到同一个 worker。常见 key 包括 session ID、对话 ID、经过模板和 tokenizer 后的 prefix key，或模型 adapter。

先确认 key 与缓存语义真的对应：

- 只按 user ID 粘住，不代表不同用户的请求有相同 prompt。
- 原始文本相同，也要确认模板、tokenizer 和模型版本相同。
- 对话追加新轮次后，仍需确认共享前缀是否符合当前 cache 的 key 规则。

Sticky 可以提高命中机会，但会产生热点。热门 session、tenant 或 system prompt 可能把 owner worker 推到 admission 上限。

## 55.10 sticky + load-aware

一个实际策略通常是“优先找 cache owner，但不强行把所有请求留在 owner”：

1. 找出持有最长兼容前缀的候选 worker。
2. 检查它的负载快照、健康状态和 admission 上限。
3. 若 owner 仍有容量，就使用它。
4. 若 owner 过载或不健康，使用 load-aware 备用 worker；没有候选时再拒绝请求。

当前 SGLang sgl-router 文档把 prefer 和 balanced affinity 作为不同选择：prefer 尽可能使用 cache owner；balanced 在 owner 明显更忙时比较备用 worker。Dynamo 的 KV-aware 路由也会把 cache 与活动工作合并评分。这些是各自版本的策略，不代表存在统一阈值。[SGLang cache-aware routing](https://github.com/sgl-project/sglang/blob/main/sgl-router/EXAMPLES.md)

负载阈值要通过目标 workload 测出来。过于粘性会造成热点；过于平衡会失去 prefix reuse。比较时既看 TTFT 和实际少算的 prefill，也看 KV 占用、排队、preemption 和每个 worker 的尾延迟。

## 55.11 多模型和多 adapter 路由

Router 先确认 worker 能不能服务，再比较它忙不忙。能力过滤可能包括：

- base model 与版本是否匹配。
- 是否支持请求的 adapter/LoRA。
- 最大上下文和输入模态是否匹配。
- 该 worker 当前是否已加载所需权重或 adapter。
- 请求是否符合租户、区域或数据隔离规则。

动态加载 adapter 会带来加载耗时、显存和并发切换成本。已加载的 adapter worker 可以作为偏好，但如果它过载，也要决定是否等待、加载到其他 worker，或拒绝。

Router 应记录能力匹配失败和 admission 拒绝的不同原因。把“不支持该模型”和“worker 当前太忙”都记成通用 overload，会让扩容和排障方向错乱。

## 55.12 Replica parallel 和 tensor parallel

多 GPU 部署中，“多个副本处理不同请求”和“一个请求跨卡协作”是两种不同扩展方式。Router 应选择 serving 实例或组；实例内部怎样用 GPU，由模型执行运行时安排。

### 55.12.1 Replica parallel

这里的 replica parallel 指教学上的请求级独立模型副本：每个 worker group 都能处理完整请求，各自维护 engine 和 KV 状态，router 把不同请求发往不同副本。

适用于模型能放进每个 worker group、目标是提高并发处理能力的情况。优点是请求之间相对独立，故障和队列更容易隔离；代价是权重和缓存需要在多个副本重复驻留。

在生产框架里可能使用 data-parallel group、多个独立服务，或其他拓扑实现。DP、EP、TP 与副本的具体关系因模型和 runtime 变化，不应仅凭“有几个 GPU”猜路由单位。

### 55.12.2 Tensor parallel

Tensor parallel 把模型计算切到多张 GPU，一个请求需要一组 GPU 合作完成。Router 通常把这个 GPU group 当作一个 serving endpoint，不能把组里的每张卡当作可独立接收完整请求的 worker。

它适用于单卡放不下模型，或目标运行时选择用多卡协作的情况；同时会增加 GPU 间通信和部署协调。具体使用多少卡，要结合模型、节点互联和框架配置评估。[vLLM multi-GPU serving](https://docs.vllm.ai/en/v0.34.0/serving/parallelism_scaling/)

## 55.13 Pipeline parallel 和 expert parallel

Pipeline parallel 按层把模型分配到不同 GPU；expert parallel 则会把 MoE expert 放在不同 GPU，并在运行时路由 token 到对应 expert。它们描述的是模型执行内部如何分配工作，不等于请求 router 如何选择服务实例。

Router 需要知道一个 endpoint 支持什么模型、并行组和容量；不需要自行决定某个 token 经过哪层或哪个 expert。多 GPU 内部通信、pipeline 调度和 KV 跨节点问题会在后续章节单独展开。

### 55.13.1 Pipeline parallel

Pipeline parallel 把连续的模型层放在不同设备上。一个请求进入该 worker 后，计算会经过这些设备。对 router 来说，它依然是一个 worker group。

增加 pipeline stage 会增加跨设备协调；能否提高 serving 表现取决于 batch、stage 均衡和请求形态，不能仅凭 GPU 数量推断。

Pipeline parallel 把层分成阶段，阶段/微批/气泡/激活传递/调度/失败会改变延迟和吞吐；在 serving 中要固定微批/请求/阶段均衡/内存/KV/权重切分与跨阶段通信。它会增加启动/尾延迟与故障域，不能只用显存节省判断收益，需压测各阶段瓶颈和回退策略。

### 55.13.2 Expert parallel

Expert parallel 用于把 MoE 模型中的专家分布到多个 GPU。模型内部根据 token 选择 expert，可能需要跨卡交换 token。

这类 token 级路由由模型运行时负责。Request router 仍然先选择一个具备该模型能力的 serving group。

Expert parallel 把 MoE 专家分布到多卡/节点，token 路由带来 all-to-all/负载不均/专家热点/通信/显存/容量与故障；调度需了解专家布局/拓扑/批/token 分布，处理 straggler/通信拥塞/副本和迁移。评估要按模型/专家数/top-k/批/网络/负载，不能只看单卡吞吐。

## 55.14 worker health check

Heartbeat 超时能发现“worker 没有按时响应”，但不能单独证明它能接请求。还要检查：

- 模型是否加载完成，服务是否 ready。
- 目标 model/adapter 是否可用。
- scheduler 和输出通道是否能处理请求。
- KV、错误率和延迟是否超过当前准入阈值。
- load snapshot 是否足够新。

可以把 worker 状态分成 STARTING、READY、DRAINING、UNHEALTHY 等阶段。READY 才接新请求；DRAINING 停止新 admission，但允许已接请求完成；UNHEALTHY 立即从路由候选中移除。

恢复时不要一收到一次 heartbeat 就瞬间放回全部流量。先确认模型、scheduler 和队列正常，再逐步恢复候选资格。具体探活周期、阈值和冷启动流程要由目标部署的延迟预算决定。

## 55.15 请求重试

Worker 故障后能不能重试，关键看客户端是否已经收到输出，以及原 worker 的请求是否已经停止。先区分本地未派发、已派发未响应、已开始 streaming 三个阶段。

重试前要创建 attempt ID，取消或隔离旧 attempt，并确保迟到的旧输出不会混进新 attempt。若请求可能触发外部副作用，调用链还需要幂等键或去重机制；单纯的生成请求通常没有外部副作用，但 worker 仍可能继续消耗资源。

### 55.15.1 还没开始输出

如果请求尚未发给 worker，可以直接重新选择候选。如果已派发但尚无响应内容，只有在旧 attempt 已确认失败、取消或不可再产生有效输出时，才考虑转发到其他 worker。

SGLang sgl-router 当前文档把“任何 response bytes 发出前，在未尝试过的 engine 上重试”作为一项策略示例。实际系统仍要确认旧请求被停止、重试次数有限，并且请求可以安全重复执行。[SGLang retry behavior](https://github.com/sgl-project/sglang/blob/main/sgl-router/EXAMPLES.md)

### 55.15.2 已经输出 token

客户端已经收到部分文本时，通常不能无缝重试并把新 worker 的输出接在后面。新采样可能不同，旧 worker 的 KV 和采样状态也不一定能转移。

更清楚的处理方式是发送明确错误并结束当前 stream，让调用方决定是否开始一条新请求。不要把它伪装成同一个回答继续生成。

已经输出 token 后若路由/重试/恢复不当，可能重复输出、顺序错乱或用户看到前缀被改写；需要请求/流式事件/序号/已发游标/结束状态与幂等/重放策略。跨 worker 故障时决定是续传、取消还是从头重试，需评估重复成本、用户影响和协议保证。

### 55.15.3 deterministic decode

温度为零并不自动保证跨 worker 可逐 token 重放。模型权重、tokenizer、软件版本、kernel、batch 顺序、随机状态和运行时细节都可能影响结果。

即使可以重放，已经发给客户端的前半段仍不能在没有协议说明的情况下重复发送。Deterministic 设置可以帮助测试和复现，但不能替代流式故障语义。

Deterministic decode 需要固定模型/权重/精度/内核/批/采样参数/随机种子/硬件与并行归约顺序，但浮点非结合性、动态批、kernel 选择、CUDA graph、KV 布局、采样 RNG 跨请求/版本仍可能造成差异；应定义“确定”的范围，记录版本/配置并在目标环境测试与复现。

## 55.16 worker crash 后如何清理

Router 至少要跟踪 request ID 到当前 worker/attempt 的映射，以及是否已有内容发给客户端：

| 请求阶段 | 故障后的处理方向 |
| --- | --- |
| 尚未派发 | 从健康候选重新路由 |
| 已派发但无输出 | 先隔离或取消旧 attempt，再按重试策略重新派发或报错 |
| 已经 streaming | 终止当前 stream 并报告失败，不能静默从另一 worker 接续 |

Worker 负责自己的 KV blocks、scheduler 和生成状态。Router 看到 worker crash 后，不能直接操作已失联 worker 的 KV table；需要由 worker 生命周期管理、进程退出和引擎恢复机制清理资源。

API server 负责关闭或结束客户端连接，router 负责路由 attempt，worker 负责 engine 内的取消和资源安全释放。失败记录应包含 worker、attempt、已发送输出数量及最终处理，便于判断是否发生重复生成或孤儿请求。

## 55.17 分布式状态边界

多 worker 系统不要把“request state”当成一个所有组件都能随便改的对象。按状态域划分 owner，再通过消息交接。

### 55.17.1 API server owns connection state

API server 管理客户端连接、鉴权配额、stream 写入和 disconnect。客户端断开时，它通知 router 或当前 worker 发起取消；它不直接释放 KV。

API server 持有 HTTP 连接、认证、请求/响应流、超时/断开与部分协议状态；它可以映射到内部请求 ID/路由并转发取消，但不能把连接生命周期当成 worker 任务状态。连接断开/重连/慢客户端需与后端取消/资源释放/幂等协调，日志/trace 贯穿连接与请求。

### 55.17.2 Router owns routing state

Router 管理可用 worker 列表、健康与负载快照、请求到 worker/attempt 的映射、准入判断和重试策略。它可以根据 worker 回报更新路由视图，但不拥有 worker 的活动 KV table。

Router 持有路由决策、目标选择、重试/亲和/会话/前缀或缓存位置、健康/负载/路由版本与转发状态；它不执行模型/KV，但必须保存/传播请求 ID、取消、预算/优先级、路由原因和失败回退，防止重试风暴/错路由/跨租户。路由状态与 worker 任务状态分开管理。

### 55.17.3 Worker owns engine state

Worker 管理自己的 scheduler、请求进度、KV blocks、prefix cache 和模型执行状态。Router 发来的 admission、cancel 或 query 要由 worker 的接口处理。

若 worker 之间需要共享或迁移 KV，要有专门的传输和一致性协议；不能因为 router 知道 request ID，就假设它能把一个 worker 的 KV 直接交给另一个 worker。

## 55.18 输出路径怎么走

请求路由和 token 输出可以走不同网络路径。选择取决于 router 的职责、带宽、鉴权和故障处理方式。

### 55.18.1 worker 直接回 API server

API server 选择 worker 后，后续 token stream 由 worker 直接回到 API server，或通过为该请求建立的直连通道返回。

优点是 router 不必转发每个 token；缺点是 API server 要维护 worker/attempt 关联，并能访问 worker 输出通道。客户端取消和 worker 失败仍需传播到正确 worker。

worker 直接回 API server 可省一跳/降低延迟，但绕过 Router 会让路由/负载/重试/取消/健康/审计状态分散，增加出站连接/权限/网络暴露和故障定位难度；集中回 Router 或经网关可统一取消/公平/指标/鉴权，但增加跳数与开销。需按拓扑/安全/延迟/运维选择并定义状态所有权。

### 55.18.2 worker 输出经过 router

Worker 把 token event 回传给 router，再由 router 写给 API server。这种路径便于集中维护路由和请求 attempt，但 router 会承担大量流式带宽、缓冲和慢客户端背压。

若每个 token 都经过 router，要验证它不会成为数据面瓶颈。无论采用哪条路径，输出缓冲都要有上限；对正在 streaming 的失败也要遵守明确的协议，而不是转到另一个 worker 后拼接内容。

## 55.19 全局 admission control

全局 admission 不是简单把所有 worker 的 free KV blocks 相加。每个 worker 的 blocks 通常是本地资源；某个请求若不适合或无法路由到某些 worker，那些 worker 的空闲块并不能帮它完成请求。

Admission 可以分两层：

1. **集群/模型池级**：是否有 ready 的模型/adapter 候选，router 总队列和租户配额是否达到上限。
2. **worker 级**：目标 worker 的 in-flight、排队 token、KV、上下文限制和近期拒绝状态是否允许接入。

Router 可以保留有界等待队列和截止时间，也可以在没有候选时立即返回过载。worker 最终 admission 仍然是权威判断，因为它看到的实际 KV 与调度状态可能比路由快照更新。

过载时不要无限重试或让多个组件各自把请求重新排队。明确返回、重试位置和退避策略，避免调用方、router 与 worker 同时放大流量。

## 55.20 多 worker benchmark

总吞吐不能说明请求是否平均或公平地落在各 worker。报告要能从 router 选择结果追到 worker 的执行状态。

至少记录：

- 全局请求到达、完成、失败、超时、拒绝和 retry 数。
- Router 每请求决策耗时、候选过滤原因、目标 worker、fallback 原因。
- 每个 worker 的 in-flight、waiting、running、KV 使用和 admission 拒绝。
- 每个 worker 的 TTFT、TPOT/ITL、E2E 分布和 preemption。
- prefix 命中位置或 token 数、sticky 选择和 fallback 次数。
- worker health 变化、load snapshot 年龄和异常事件。

压测应包含短请求、长 prompt、长短混合、共享 prefix、冷/热缓存、单 worker 失效和慢输出客户端。除了不同策略间比较，也要检查每个 worker 的 p95/p99；全局平均值可能把单 worker 热点藏起来。

这些字段的名称与计数方式依 runtime 而异。与第 53 章一样，要固定请求集、到达率、缓存状态、测量边界、版本和统计窗口，不要只报告一个总 tokens/s。

## 55.21 常见错误

| 错误 | 后果 | 修正方向 |
| --- | --- | --- |
| 只用 round-robin | 请求数平均但实际工作量不均 | 作为 baseline，再测 load-aware 路由 |
| 假设所有 worker 能力相同 | 请求送到不支持模型、adapter 或上下文的实例 | 先做 capability filter |
| 使用过期的 load snapshot | burst 被连续送到一个看起来空闲的 worker | 记录快照年龄，结合 router in-flight cap |
| 只按 cache affinity | cache owner 变成热点 | owner 也要经过 load 和 admission 检查 |
| 只按最短队列 | 忽略 prefix reuse、请求长度和 KV 压力 | 按预计工作和可用缓存比较候选 |
| 把集群 KV 总量当单机可用容量 | 空闲 blocks 在另一台机器，当前请求仍无法接入 | 按可选 worker/资源池做准入 |
| 将 TP group 当多个独立 worker | 请求落到只有部分模型分片的 GPU | 将一个协作组作为路由目标 |
| worker 故障后透明重试已输出请求 | 文本重复或前后不连续 | 输出后显式失败并结束 stream |
| 旧 attempt 未停就重试 | 两个 worker 同时生成同一请求 | 为 attempt 建 ID、取消旧任务并丢弃迟到输出 |
| 只看全局吞吐 | 单个 worker 的热点和尾延迟被隐藏 | 按 worker 和请求分组看分布 |
| 所有 token 经 router 但未测数据面 | Router 成为带宽或缓冲瓶颈 | 分离控制路径与输出路径，做压测 |

## 55.22 面试高频问题

**问：多 GPU serving 里，router 的职责是什么？**

它根据模型和 adapter 能力、worker 健康、负载、KV/cache 和准入信息选择一个 serving worker 或 group；它不直接改 worker 的 scheduler 和 KV 状态。

**问：为什么 round-robin 不一定够？**

请求长度与 KV/计算成本不同，worker 状态和缓存也不同。按请求个数轮转不能保证负载相同，且会漏掉 cache locality。

**问：怎么平衡 prefix cache 和负载？**

先检查持有兼容 prefix 的 worker，再看它是否仍健康且有容量；过载时回退到其他 load-aware 候选。比较 cache reuse、排队、KV 使用和尾延迟。

**问：Replica parallel 和 tensor parallel 的区别是什么？**

Replica parallel 让多个能独立处理请求的副本分担不同请求；tensor parallel 让一个模型实例跨多卡协作处理请求。Router 通常把 TP group 作为一个目标。

**问：worker 崩溃后请求能不能重试？**

看是否已经给客户端发出内容，以及旧 attempt 是否停止。没输出且原任务已失效时可以按有限策略重试；已 streaming 的请求要显式结束，不能假装另一 worker 能无缝续写。

## 55.23 标准回答模板

如果面试官问“你会怎么设计多 GPU LLM serving 的 request router”，可以这样回答：

> 我会先定义 router 选的单位：它可能是一份独立模型副本，也可能是一个由 TP/PP 多卡组成的 serving group。随后按模型版本、adapter、上下文和健康状态过滤候选，再结合每个 worker 的 in-flight、队列、KV 和 prefix 命中信息选择。Round-robin 可以做 baseline，但不反映请求成本；cache-aware 也不能无条件粘住热点，我会让缓存 owner 先经过 admission，过载时回退到负载较低的候选。Worker 最终对自身 KV 和请求准入负责，router 维护 worker 快照及 request-to-attempt 映射。故障后，未向客户端输出且旧 attempt 已停止的请求可以有限重试；已经 streaming 的请求应显式结束，不能透明拼接新 worker 输出。最后按 worker 看延迟分位数、队列、KV、cache 命中、拒绝和 retry，而不是只报全局吞吐。

## 55.24 小练习

1. **定义 worker**：分别画一个单 GPU 完整模型副本和一个 TP 多 GPU group，标出 router 实际看到的目标。
2. **做能力过滤**：给 worker 加模型版本、adapter、上下文和健康字段，列出一个请求为什么不符合候选条件。
3. **比较路由策略**：用同一批短/长请求比较 round-robin、队列感知和 cache-aware。先记录假设，再确定观察指标，不预设哪种一定更好。
4. **检查快照滞后**：让请求 burst 到达，记录 worker load snapshot 时间和 router 自己的 in-flight 数，找出重复超额派发的窗口。
5. **测 sticky trade-off**：构造共享 system prompt 和非共享 prompt 的混合请求，比较缓存命中、每 worker 队列、TTFT 和 fallback。
6. **模拟故障**：分别在派发前、首 token 前、已输出部分 token 后关闭 worker，定义客户端看到的结果和旧 attempt 清理过程。
7. **写 benchmark 报告**：按每 worker 展示请求数、TTFT/TPOT 分位数、KV、抢占、拒绝和 retry，并说明总量是否掩盖热点。

## 55.25 本章总结

多 worker serving 不只是增加 GPU，还多了 worker 选择、健康视图、准入和请求 attempt 管理。

- 先明确可路由目标是什么；一个 worker 可以是整模型副本，也可以是多 GPU 协作组。
- Router 先过滤能力和健康状态，再比较负载与 prefix locality。
- Round-robin 是 baseline；cache-aware 需要 load 和 admission fallback。
- KV cache 是 worker 本地资源，不能把不同 worker 的空闲容量简单相加。
- Worker 掌管自己的 engine/KV 状态；router 管路由映射和 attempt；API server 管客户端连接。
- 已开始 streaming 的请求通常不能透明重试，故障要显式结束并清理旧 attempt。
- Benchmark 要按 worker 查看队列、延迟、KV、cache 命中和故障恢复，不只看集群总吞吐。

真正好的 router 能解释为什么选了这个 worker、当它不能接请求时如何退让，以及故障时客户端会看到什么。能把这三点讲清楚，才算从“会均分请求”走到了工程路由设计。

## 55.26 研究证据记录

- 本章来源版本、适用范围和未验证事项见[研究记录](../../research/book-24-llm-inference-engine/book24-multiworker-router-evidence-2026-12-09.md)。

## 本章面试题

**Q1：从单机 engine 到分布式 serving 要增加哪些模块？**
回答要点：请求接入/路由/负载均衡/健康/服务发现、多 worker/进程/实例/副本、多 GPU/TP/PP/EP、KV/prefix/缓存共享/传输、调度/路由/队列/租户/限流/鉴权、模型/版本/配置/发布、观测/trace/日志/告警、容错/重试/降级/扩缩、部署/安全/成本；单机 engine 只承担执行。

**Q2：多 worker、多 GPU 与 request router 的职责怎样划分？**
回答要点：Router/前端：请求/协议/认证/租户/模型/路由/负载/健康/重试/流式/限流；Engine/Worker：请求执行/调度/批/KV/模型/采样/输出；多 GPU/worker 可 TP/PP/副本/模型；路由到副本或实例；KV/prefix/会话亲和/缓存/隔离/故障/容量。

**Q3：Router 的路由策略/负载均衡要考虑什么？**
回答要点：模型/版本/能力/租户/地域/权限、实例健康/负载/队列/延迟/KV/GPU/显存/批/容量、前缀命中/缓存/会话/亲和、优先级/SLO/预算/权重/隔离、故障/重试/降级/灰度和回滚；避免热点/振荡/重试放大/跨租户/越权；监控/测试/策略版本。

**Q4：多 GPU serving 的并行/副本/拓扑如何选择？**
回答要点：模型大小/显存/上下文/输出/SLO/QPS/延迟/吞吐/硬件/网络/预算；TP/PP/EP/DP/副本/多模型/多机；通信/带宽/延迟/故障/复杂度/资源/扩展/成本；单卡/张量/流水/专家/副本/PD/量化/offload 组合；需估算/实测/回滚。

**Q5：分布式请求的会话/前缀/KV 亲和/路由怎样处理？**
回答要点：多轮/会话/多候选/前缀/缓存命中/状态/工具/KV 可能只在某 worker/实例；亲和/hash/路由/共享缓存/迁移/复制/失效/权限/租户/隔离/失败/扩缩/负载均衡；粘性可能热点/单点/过载/再平衡；KV 位置/请求状态/恢复/清理/安全；可选路由/共享/不共享。

**Q6：多 worker/多模型/多租户的调度/配额/隔离怎么设计？**
回答要点：全局/每实例队列/批/并发/配额/权重/优先级/公平/准入/限流；模型/租户/用户/GPU/显存/KV/缓存/网络隔离；跨租户/模型路由/权限/审计/安全；容量/扩缩/副本/专池/共享/公平/成本/计费/噪声邻居；避免单租户/模型占满。

**Q7：分布式 serving 的 KV/状态/缓存在多实例中的管理？**
回答要点：本地 vs 共享/远端/分层 KV；prefix/Radix/块共享/路由/亲和；KV 传输/迁移/复制/同步/一致/版本/模型/位置/精度/权限/失效；PD P/D；请求/状态/会话/多轮；故障/重试/恢复/重复/取消；容量/带宽/延迟/成本/安全/隔离；具体架构选择。

**Q8：分布式 serving 的故障/容错/发布/回滚？**
回答要点：worker/实例/GPU/网络/KV/路由/存储/依赖故障；健康检查/摘除/重路由/重试/幂等/超时/取消/降级/降级模型/拒载/扩缩；模型/版本/配置/缓存/前缀/路由/灰度/回滚/一致性；跨实例状态/请求；演练/告警/trace/审计/回滚/容量。

**Q9：怎样评估/调优分布式 serving？**
回答要点：固定模型/负载/拓扑/网络/硬件/版本/SLO，测吞吐/TTFT/TPOT/尾/成功/失败/重试/路由/排队/负载分布/缓存命中/KV/网络/显存/成本/公平/隔离/扩缩/故障；消融副本/TP/PP/路由/缓存/批；压力/突发/长/租户/故障/回滚；报告假设/边界/未验证。

**Q10：面试中怎样设计多 worker/多 GPU + router 方案？**
回答要点：需求/模型/规模/SLO/预算/网络→容量/并行/副本/多模型→路由/队列/调度/隔离/亲和→KV/缓存/状态/共享/传输→故障/扩缩/发布/回滚/安全/成本→观测/压测/验证；给请求路径/一个故障或扩缩场景/取舍/边界。
