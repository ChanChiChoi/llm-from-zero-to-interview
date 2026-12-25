# 第 54 章：把同步 engine loop 升级成异步 serving 架构

上一章讲了怎样用 benchmark 找瓶颈。假设压测时发现 GPU forward 本身并不长，但 GPU 两轮执行之间总有空档；同时，HTTP 接收、prompt tokenization、detokenization 和慢客户端发送都挤在一条主循环里。这个时候，才有理由考虑异步拆分。

“异步”容易被说得很玄。先记住两个区别：

- 把 API、tokenizer、engine 和输出工作交给不同组件处理，是**职责拆分**。
- 让 CPU 在 GPU 执行上一轮时准备下一轮工作，是**异步调度**。

它们可以一起出现，也可以只做其中一项。给函数加上 async 关键字，不会自动完成这两种架构变化。本章沿着一个请求从接收到取消的过程讲清队列、状态所有权、背压和测量方法。

## 54.0 本讲范围与资料

本章用单机 serving engine 说明怎样从同步教学循环逐步拆出 API 接入、tokenizer、engine core 和流式输出等职责。队列、请求状态和消息是教学模型，不规定必须使用 asyncio、线程、进程或某种 RPC。

当前 vLLM V1 文档将 API server、Engine Core 和 GPU workers 分开描述：API 层处理 HTTP 和输入输出；Engine Core 运行 scheduler 并管理 KV；GPU workers 执行模型计算。它还单独定义 async scheduling：GPU 执行 step N 时，CPU 可以准备 step N+1，并对尚未返回的输出使用占位状态。[vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)

这个例子说明，组件拆分和执行重叠是不同问题。实际进程拓扑会因并行方式、框架版本和部署而变；本章先用职责边界帮助你分析，再查目标 runtime 的公开文档和源码。[vLLM Engine Arguments](https://docs.vllm.ai/en/latest/configuration/engine_args/)

## 54.1 本章目标

读完后，你应该能：

- 解释同步 loop 为什么适合学习请求路径，但可能把 CPU、GPU 和网络等待串成一条慢路径。
- 判断哪些阶段有证据需要拆分，哪些仍需与 engine 的状态更新保持顺序。
- 沿着 request ID 追踪请求从 API、tokenizer、engine 到输出通道的过程。
- 说明每类状态由哪个组件负责修改，以及跨组件通过什么事件沟通。
- 为队列设置容量和满载策略，避免无限排队或让慢客户端阻塞模型调度。
- 设计超时、取消、异常和迟到输出的幂等处理。
- 用队列等待、阶段耗时、GPU 调度和取消清理指标验证拆分结果。

## 54.2 同步 loop 的隐藏问题

教学版 engine 常把所有事情放在一条循环里：

~~~text
收到请求 → tokenize → scheduler → build batch → GPU forward
→ sample → detokenize → 写给客户端 → 记录日志
~~~

小负载下，这种写法清楚、容易调试。但假设一个很长的 prompt 正在 tokenization，另一个请求的模型输出已经准备好，却要等同一段 CPU 代码返回；或者一次网络写入等待慢客户端，下一轮调度也跟着停。此时 GPU 是否繁忙，取决于 GPU 之外的代码有没有及时交还控制权。

真正的问题不是“同步”这个词本身，而是**本来可以独立推进的工作，被代码结构不必要地串行化**。反过来，如果瓶颈就在模型 forward，拆出更多 worker 只会增加队列和上下文切换，未必能缩短请求时间。

先用上一章的 trace 看空档发生在哪里，再决定要不要拆分。不要只因为生产项目常见多个进程，就照着堆组件。

## 54.3 哪些工作应该从主循环拆出去

沿一条请求看职责：

| 工作 | 常见执行内容 | 是否需要读取/修改 engine 核心状态 |
| --- | --- | --- |
| API 接入 | 解析协议、鉴权、参数检查、限流、连接管理 | 通常不直接修改 KV 或 scheduler 状态 |
| Tokenization | 套用模板、文本转 token IDs、输入预处理 | 产生输入数据，交给 engine admission |
| Engine core | admission、排队、调度、batch、模型执行、KV 与请求进度 | 是，管理生成过程的权威状态 |
| 输出处理 | token IDs 转文本、组装流式消息、写网络 | 维护输出侧状态，不应直接改 KV table |
| 日志与指标 | 阶段时间、错误和计数 | 观察状态，避免同步慢写占住关键路径 |

能拆的依据是它是否可以通过消息传递独立推进，以及实测是否有并行收益。Scheduler、batch 与模型执行之间存在强状态和顺序依赖；tokenization、日志和网络传输更容易独立，但也要处理队列和失败。

不是所有 tokenization 都适合扔进线程，也不是所有网络服务都要拆成独立进程。拆分前先测出当前 CPU/GPU、网络和队列分别花了多少时间。

## 54.4 最小异步架构

先建立四个边界：入口、输入准备、模型执行、输出传输。组件之间只传递完成各自职责所需的消息。

~~~text
Client
  ↓ 请求 / disconnect
API Server ── admission result
  ↓ RawRequest
Tokenizer Worker
  ↓ TokenizedRequest
Engine Input Queue
  ↓
Engine Core ── cancel / completion event
  ↓ TokenEvent
Output Worker ── per-request bounded stream queue
  ↓
Client
~~~

一条请求消息至少能识别 request ID、请求代次、输入或输出内容、采样配置、截止时间和 trace 关联信息。请求代次用于防止取消后复用了同一个 ID，迟到的旧输出又误写进新请求。

队列不是越多越好。每多一个边界，就多了等待、序列化、超时和错误传播的可能。先从最明显的阻塞点拆起，并用消息说明“谁发给谁、成功代表什么、失败由谁处理”。

## 54.5 API server 的职责

API server 面向网络和调用方，通常负责：

- 校验请求结构、采样参数、超时和身份权限。
- 执行 admission 检查，再把原始请求交给输入准备组件。
- 持有当前 HTTP/SSE 连接，把输出侧事件转换成协议消息。
- 检测客户端断开、取消和服务关闭，并把事件通知请求 owner。

它可以维护连接映射和已经发送到客户端的输出位置，但不应直接分配 KV blocks 或修改 scheduler 队列。客户端断开时，关掉 HTTP 响应只结束了连接；engine 是否已经停止生成、KV 是否已经安全释放，还需要异步确认。

## 54.6 Tokenizer worker

Tokenization 可以包括 chat template、文本编码、输入校验和多模态预处理。若长 prompt 或高 QPS 让这些 CPU 工作挤压 API event loop 或 engine host 调度，可以把它们交给 worker pool。

选择线程还是进程，要先测 tokenizer 的实现特性和 CPU 使用。若 tokenizer 大部分工作在释放 GIL 的原生代码中，线程可能够用；若是纯 Python CPU 重活，线程未必带来并行；进程能隔离工作，但会增加启动、内存、序列化和 IPC 成本。

Tokenizer worker 只负责产出 token IDs 和输入元信息。它不能因为“请求已 tokenize”就把请求标记成 engine running；要等 admission 消息被 engine 接受。

## 54.7 Engine core loop

Engine core 仍要保证 scheduler、KV、模型执行和请求进度的一致性。基础模式可以按顺序完成一轮，再处理下一轮；API、tokenizer 和输出传输在旁路运行，不直接阻塞这一轮。

这仍然不等于当前一步只能等当前请求全部结束。Continuous batching 的 engine 每轮可改变 batch 成员；异步调度还可以进一步让 CPU 准备下一轮时，GPU 执行当前轮。

例如当前 vLLM V1 文档描述 async scheduling 在 GPU 执行 step N 时让 CPU 调度 step N+1，并用 placeholder 表示尚未返回的 token。这种重叠可以减少 host 等待造成的 GPU 空档，但会带来在途结果：下一轮计划不能把尚未确认的 token 当成普通已完成状态；发生取消、抢占或异常时，需要按目标版本的规则处理迟到输出和状态代次。[vLLM async scheduling](https://docs.vllm.ai/en/latest/design/arch_overview/)

因此，拆分职责是第一步；确认要不要让执行 step 本身重叠，是另一项需要 trace 和压测支持的设计决定。

## 54.8 OutputProcessor 不应该直接写网络

OutputProcessor 需要处理模型结果、请求进度、采样输出和结束条件。若它直接等待 HTTP socket，把网络慢写带入 scheduler/engine 主路径，就会让一个客户端的网络状况影响其他请求。

更稳妥的边界是输出处理先产生带有 request ID、代次、序号和完成标记的 TokenEvent，交给输出侧。输出侧再负责 detokenization、协议封装、客户端发送和发送确认。

即使中间有 queue，也要看清 queue 满时 put 会怎样：如果 engine core 在关键路径等待队列空位，背压仍然传回了模型执行。不能只把直接网络调用换成一个无限队列，就宣称慢客户端已经隔离。

## 54.9 Detokenizer 和 stream worker

流式输出不应假设“每个 token ID 独立 decode 后拼接”一定得到正确文本。一个字符可能跨多个 token，工具调用标记或停止字符串也可能需要结合前后文判断。

输出 worker 可以为每个 request 维护增量 detokenization 状态、已生成 token 序号和已确认发送位置。新 token 到来时，计算本次可安全发出的文本增量，再生成 SSE 或目标协议的消息。

发送频率也是取舍。逐 token 发通常更及时，但会增加主机调度和网络消息开销；把多个 token 合并发送可以减少开销，却增加用户等待下一段内容的时间。当前 vLLM 文档用 stream interval 暴露了这类缓冲选择，但具体值要根据业务和负载测量。[vLLM Engine Arguments](https://docs.vllm.ai/en/latest/configuration/engine_args/)

## 54.10 backpressure

有界队列能限制内存和未完成工作的数量，但“队列满了”必须有明确处理动作。Python asyncio Queue 在 maxsize 大于零时，put 会等到有空位；maxsize 为零或更小则代表无限队列，而且 asyncio Queue 不能直接作为线程安全队列使用。[Python asyncio Queue](https://docs.python.org/3/library/asyncio-queue.html)

所以为每个边界定义满载策略：谁等待、等多久、什么时候拒绝、什么时候取消，以及丢弃哪些非关键消息。模型输出 token 不能静默丢弃；日志采样和低优先级遥测则可以采取有损策略。

### 54.10.1 tokenizer_queue 满

这说明入口送来的文本比 tokenizer worker 当前能处理的更多。API server 可以短暂等待，等待超时后执行 admission rejection，也可以根据部署情况增加 tokenizer workers。

盲目加 worker 之前要测 CPU 核、内存、模板开销及共享 tokenizer 的同步成本。队列长度还要结合每条请求的 prompt 长度看；十条短请求和十条超长请求占用的工作并不一样。

### 54.10.2 engine_input_queue 满

这说明 tokenization 已经完成，但 engine 没有足够能力接收或处理更多工作。此时应该让 admission control 提前拒绝或延后请求，而不是继续把请求塞到无上限 waiting queue。

如果队列满了就让 tokenizer worker 永久等待，还要观察它是否因此不再处理其他高优先级或小请求。队列策略应结合公平性和最大排队时间制定。

engine_input_queue 满表示调度/GPU 执行跟不上请求到达，可能是模型慢、批/预算小、KV 不足、调度阻塞或上游突发；需要背压/限流/拒绝/排队超时与指标，不能无限缓冲。定位时看队列水位、到达率、处理吞吐、阶段耗时与失败，区分过载和故障并设置降级/保护。

### 54.10.3 engine_output_queue 满

输出侧跟不上 engine 产生事件的速度时，首先要保证 GPU 调度不会意外卡在慢网络上。可以用有界的逐请求输出缓冲、批量合并、超时和慢消费者取消来隔离。

同时定义满载后的正确性：token event 不能悄悄丢失，也不能在队列满时被覆盖成“完成”。若系统无法安全保留输出，应对该请求报告明确失败并清理；完成事件、错误事件和取消确认要保证可观察。

engine_output_queue 满通常是下游 detokenizer/流式发送/客户端消费慢或网络阻塞，继续生成会占显存/KV 与线程；需要对输出/连接设缓冲上限、背压到调度或取消/断开释放。监控输出队列长度、慢客户端、flush/序列化耗时和断开率，避免把异步线程/内存拖垮。

### 54.10.4 client stream queue 满

某个客户端读得慢时，它的积压应有单独上限，不能占满所有请求的共享输出缓冲。可以先合并连续文本块；如果字节数或等待时间超过服务上限，就结束或取消这条请求，并把原因记入 trace。

不要丢弃中间文本后继续发送后续 token；调用方会得到一个看似成功但内容不完整的回答。客户端断开后也要把取消信号传回 engine。

client stream queue 满反映单个慢客户端造成下游积压，可能最终占满连接/内存/事件队列并影响其他请求；应有每连接上限、超时、丢弃/断开、取消生成与资源释放策略。指标按连接/请求/流队列记录，并测试慢读/暂停/断连/恢复，防止幽灵请求继续消耗 GPU/KV。

## 54.11 timeout 和 cancel

取消是跨组件的生命周期事件，不是删掉某个字典条目就结束。它可能发生在 tokenization、等待 admission、engine running、GPU step 在途、detokenization 或网络发送期间。

先区分截止时间：

- **入队等待超时**：请求还没有被 engine 接受或执行。
- **整体请求超时**：调用方不再等待整个生成。
- **客户端断开**：输出已经无法继续送达，但 engine 可能仍在执行。

所有取消都带 request ID 和代次，发给相应状态的 owner。Owner 幂等处理：已完成或已取消的请求收到重复取消时，不重复释放资源、不重复发送终态；仍有 GPU 工作在途时，等设备访问安全后再回收 KV；之后忽略与旧代次不匹配的迟到输出。

当前 vLLM AsyncLLM 的 abort 接口同时处理 OutputProcessor 和 EngineCore，这说明取消需要覆盖前端输出与 engine 请求状态，而不是只断开一个网络连接。具体清理顺序必须按目标 runtime 版本确认。[vLLM AsyncLLM API](https://docs.vllm.ai/en/latest/api/vllm/v1/engine/async_llm/)

## 54.12 admission control

Admission control 要在工作进入昂贵阶段前回答：系统能否在服务目标内接下这条请求？检查内容可以包括：

- 未完成请求数和 waiting queue 等待时间。
- tokenizer 与 engine input 队列长度。
- prompt 长度、请求上限和当前 prefill 压力。
- KV 可用容量、当前活动请求和抢占情况。
- 目标服务的延迟要求及近期拒绝/超时情况。

队列长度不是唯一的工作量估计。对 engine 来说，多个超长 prompt 会比同数量短请求消耗更多 prefill 和 KV 资源。当前 vLLM AsyncLLM 提供未完成请求数和 prefill prompt token 数的 admission 上限，超过时拒绝请求；这说明入口保护可以同时考虑请求数与 token 工作量，但不是所有服务必须照搬相同字段或拒绝码。[vLLM admission control](https://docs.vllm.ai/en/latest/api/vllm/v1/engine/async_llm/)

及早拒绝会把压力显式交回调用方或负载均衡器；无限排队则可能把拒绝变成更晚的超时。要根据服务契约说明客户端是否会重试，避免多个层都重试造成流量放大。

## 54.13 状态所有权

不要把“只有 engine core 能改状态”推广到整个系统。每个组件应拥有自己的状态域，并通过事件和消息交接。

| 状态域 | 负责组件 | 其他组件怎样影响它 |
| --- | --- | --- |
| HTTP 连接、协议和客户端写入 | API server / stream worker | 发送 disconnect、写入失败和终态事件 |
| tokenizer 任务及输入临时结果 | tokenizer worker | 通过成功/失败消息交接 token IDs |
| scheduler 队列、KV table、生成进度 | engine core | 接收 admit、cancel、输出消费状态等命令 |
| 增量 detokenization 与发送序号 | output worker | 消费 token event，回报发送成功或失败 |

核心原则是：一个状态域只有一个权威 owner。其他组件不要越过消息边界直接修改它的内部对象。消息也要有 request ID、代次和序号，避免多个事件乱序到达后覆盖新状态。

## 54.14 线程、进程还是 asyncio

选择并发工具时，先定位工作属于网络等待、CPU 计算还是 GPU 调度，再选隔离方式。

### 54.14.1 asyncio

Asyncio 适合大量网络连接、超时管理和流式写入。它不会把同步 CPU 函数自动变成非阻塞工作：若 event loop 里直接执行很长的 Python tokenization，其他协程仍要等它结束。

Asyncio Queue 适合在协程之间传递消息，但官方文档明确它不是线程安全的。若队列生产者或消费者来自普通线程，需使用合适的线程安全桥接，而不是直接跨线程调用 asyncio Queue。[Python asyncio Queue](https://docs.python.org/3/library/asyncio-queue.html)

### 54.14.2 线程

线程适合共享内存、阻塞 I/O 或会释放 GIL 的原生扩展工作。线程池接入简单，但共享状态需要同步；若 Python CPU 任务受 GIL 限制，增加线程不一定提高吞吐。

线程适用于 CPU-bound/阻塞 I/O 或与同步库交互，但 Python GIL/共享状态/锁/回调/异常传播需要设计；不要把 GPU 执行/长时间阻塞放进事件循环。线程池大小、队列、背压、取消和日志上下文要可观测，线程数过多会带来上下文切换和内存开销。

### 54.14.3 进程

进程可隔离 worker，也能让纯 Python CPU 工作并行执行；代价包括启动、内存复制或共享、序列化、IPC 和故障恢复。若消息很大或跨进程频率很高，这些代价可能抵消计算收益。

进程隔离可绕开 GIL/隔离崩溃/利用多核/独立 GPU，但带来 IPC/序列化/共享状态/启动成本/故障检测/清理和版本一致问题；请求/事件/KV/结果跨进程要有明确协议和超时/取消/幂等。进程池/worker 模型需监控健康、负载、重启和僵尸进程。

### 54.14.4 实用组合

常见教学起点是：async API 处理连接；tokenizer worker pool 处理输入；engine core 独占调度和 KV 状态；output worker 负责解码与流式传输。每部分可以是协程、线程或进程，取决于实际负载。

不要为了“全 async”而让 engine core 的状态模型复杂化。若 benchmark 显示 CPU scheduling 确实造成 GPU 空档，再评估 async scheduling 和在途 step；若主要问题是慢客户端，就先隔离 output buffer。

## 54.15 异步架构下的指标

拆分后，指标应回答积压发生在哪里、请求在哪里花时间、取消之后多久释放资源。用单调时钟记录阶段时长，并通过 request ID 和 trace ID 关联。

### 54.15.1 队列指标

对每个队列记录当前长度、高水位、排队时长、生产者等待、超时、拒绝和丢弃计数。队列长度是某个时刻的数量，队列等待是请求经历的时间，两者应一起看。

跨请求的聚合指标不要给每个 request ID 建一个 time-series label；request ID 放在采样 trace，聚合指标用低基数标签表示组件、结果和工作类型。

队列指标至少包括每层队列深度/入队与出队速率、等待时间分布、满/拒绝/超时、背压比例、生产/消费延迟、最大水位和优先级/租户切片；需关联请求 ID/trace、资源/超时和失败。只看平均队列或进程 CPU 无法发现慢客户端/突发/优先级饥饿和排队尾延迟。

### 54.15.2 组件耗时

至少区分参数校验、tokenization、engine admission 等待、scheduler、GPU forward、detokenization 和 stream send。计时点需要写在报告中：例如 GPU forward 用设备事件还是主机发起/等待的时间，二者不能混叫一个数字。

组件计时用于定位下一步查哪里，不一定可以简单相加成用户延迟。某些阶段可能并行执行，只有请求级的端到端 trace 才能显示重叠关系。

### 54.15.3 cancel 和 timeout

按原因统计客户端断开、入队超时、整体超时、慢消费者取消和 admission reject。还要观察从取消信号发出到 engine 停止推进、资源安全释放及输出通道关闭分别花了多久。

如果 rejection 增加而符合目标的请求仍能及时完成，可能是 admission control 在保护服务；若拒绝、超时和重试一起上升，需检查上游是否在放大负载。单看 reject 数或 p99 都不足以下结论。

## 54.16 异步拆分后的 benchmark 对比

异步化可能减少某些等待，也可能加入队列、IPC 和调度开销。对比前先提出一个能验证的假设，例如：“detokenization 和 stream send 占用了 engine 主线程；将它们移出之后，GPU step 空档会减少，而且慢客户端不会拖累其他请求。”

基线和候选版本使用相同模型、硬件、请求序列、到达计划、缓存状态和测量窗口。除 TTFT、TPOT/ITL、E2E、request/output throughput 外，同时比较各队列等待、GPU step 空档、组件耗时、取消清理延迟和失败请求数。

如果异步版吞吐提高但 input queue 持续增长，或 TTFT 尾部恶化，说明系统可能只是把积压搬到了别处。如果模型执行间隔改善而用户延迟没有改善，继续查 stream、客户端和网络阶段。性能变化要由 trace 支持，不能用“拆成进程了”作为原因证明。

## 54.17 常见 bug

| Bug | 用户或系统表现 | 检查方向 |
| --- | --- | --- |
| engine 在慢网络写入时等待 | 多个请求 token 间隔一起变长 | 找 engine loop 中的阻塞写和队列 put |
| 使用无限队列掩盖过载 | 请求都接收了，但排队和超时持续变高 | 看队列高水位、等待时间和 admission |
| output queue 满后静默丢 token | 回答缺字但请求看似成功 | 检查 event 序号、终态及队列满处理 |
| API 断开只关连接、不 cancel engine | 请求仍占 KV 并继续 decode | 关联 disconnect、cancel 和资源释放时间 |
| 多组件直接改同一个 RequestState | 偶发状态回退或重复 finish | 明确每个状态域的唯一 owner |
| engine cancel 后接收迟到输出 | 已结束请求又变成 running 或继续写流 | 检查 request ID、代次和 token 序号 |
| asyncio event loop 执行长 CPU 任务 | 网络处理和所有流式响应一起停顿 | 用阶段 trace 和 event-loop lag 定位 |
| 跨线程直接共享 asyncio Queue | 丢唤醒、竞争或非预期错误 | 查队列生产者线程，改用线程安全桥接 |
| drain input queue 没有上限 | 新请求不断进入，当前执行步骤被饿死 | 限制每轮 drain 工作量并测公平性 |
| cancel/timeout 同时触发重复清理 | block/ref 被重复释放或泄漏 | 保证终态转换和清理操作幂等 |

## 54.18 面试高频问题

**问：为什么 serving engine 要从同步 loop 拆成异步架构？**

沿着阻塞点回答：HTTP、tokenization、输出解码或网络写入若和 engine 主路径串行，会让慢 CPU/客户端工作拖住模型循环。先用 trace 找出具体空档，再拆边界。

**问：异步架构里的状态由谁修改？**

不是所有状态都由一个全局组件修改，而是每个状态域有一个权威 owner：engine core 管调度、KV 和生成进度；API 管连接；输出 worker 管 detokenization 和发送序号。跨域发消息，不直接改对方内部对象。

**问：async 函数会让 tokenization 并行吗？**

不会。同步 CPU 函数在 event loop 中执行时仍会占住它；需要按 tokenizer 实现和 profiling 结果考虑线程、进程或专用 worker。

**问：怎样防止慢客户端拖累 engine？**

网络写放在输出侧，用有界的逐请求缓冲，并定义超时、合并和取消策略；检查 engine 是否会等待共享 output queue。文本 token 不能静默丢弃。

**问：怎样处理客户端断开和 engine 正在运行的竞态？**

断开时发带 request ID 和代次的 cancel 消息，由状态 owner 幂等处理；如果有 GPU 工作在途，等安全边界后释放资源；忽略旧代次的迟到输出，并在 trace 中记录清理过程。

## 54.19 标准回答模板

面试官问“生产级 LLM serving runtime 为什么要异步化”时，可以这样回答：

> 我不会先把所有函数改成 async，而是先用请求 trace 找出阻塞点。通常会把 API 接入、tokenization、engine 状态管理和流式输出分成职责边界，用消息传递请求、token 和取消事件。engine core 仍然是 scheduler、KV 和生成进度的权威 owner；API 负责连接，输出 worker 负责增量 detokenization 和发送位置。每个队列都有容量和满载策略，慢客户端不能让 GPU 执行路径无限等待，取消也要幂等并处理迟到输出。若 trace 进一步显示 CPU 准备导致 GPU step 空档，再考虑异步调度，让下一轮准备与当前 GPU 执行重叠；这会引入在途状态，需要额外验证。最后用相同 workload 对比延迟分布、吞吐、队列等待、失败数和清理时间，确认拆分解决了原问题，也没有把积压转移到另一条队列。

## 54.20 小练习

1. **画消息流**：从 HTTP 请求到首个流式输出画出组件、队列、消息字段及每步失败后的责任方。
2. **找到阻塞点**：为同步 loop 的 tokenization、forward、detokenization 和网络写入加阶段时间，判断哪段工作实际造成空档。
3. **设置队列策略**：为 tokenizer、engine input、engine output 和每客户端 stream 队列分别写容量、等待上限、超时、拒绝或取消策略。
4. **实现取消追踪**：给请求增加 request ID、代次和输出序号，模拟重复 cancel 与迟到 token，保证终态只提交一次。
5. **模拟慢客户端**：让一个客户端停止读取流，观察它的队列是否有界、其他请求是否继续输出，并检查取消后的 KV 安全释放。
6. **对比两种异步改动**：分别测“输出工作移出 engine”与“CPU/GPU step 重叠”，记录它们解决的问题及新增的队列或状态成本。

## 54.21 本章总结

异步 serving 的重点是**让可独立推进的工作不互相阻塞，同时为共享状态和失败事件设清楚边界**。

- API、tokenizer、engine 和输出组件按职责拆分，是组件架构。
- CPU 预备下一轮、GPU 执行当前轮，是异步调度；它会引入在途结果和状态提交问题。
- 每类状态有唯一 owner，跨组件通过带 ID、代次和序号的消息交接。
- 有界队列需要明确满载策略；慢客户端不能让 engine 无限等待，输出也不能静默丢失。
- 取消和超时由状态 owner 幂等处理，并等资源到达安全释放边界。
- 用请求 trace、队列等待、组件耗时和负载对照，判断异步化是否解决了真实瓶颈。

拆出更多进程或协程本身不是优化结果。只有原先的阻塞确实消失，用户体验和系统稳定性符合目标，新增队列也没有形成更严重的积压，异步改造才算解决了问题。

## 54.22 研究证据记录

- 本章来源版本、适用范围与未验证事项见[研究记录](../../research/book-24-llm-inference-engine/book24-async-serving-architecture-evidence-2026-12-09.md)。

## 本章面试题

**Q1：同步 engine loop 有什么局限？**
回答要点：请求/调度/模型/采样/stream/HTTP/工具在一个循环/线程/阻塞；一个慢/长请求/prefill/IO/客户端/网络/工具会拖所有/降低并发/吞吐/尾延迟；CPU/GPU 串行/空泡；难扩/多 worker/异步 I/O/取消；不适合高并发/慢客户端/多阶段服务。

**Q2：异步 serving 架构要解决哪些并发/解耦问题？**
回答要点：接入/请求/认证/队列、tokenize/调度/批、GPU 执行、采样/后处理、Detokenizer、stream/网络、取消/超时/错误、背压、多请求状态、CPU/GPU 重叠、worker 通信；需要事件循环/线程/进程/队列/Future/回调/协程/锁/状态/不一致/调试。

**Q3：异步架构的队列/线程/进程/协程边界怎样设计？**
回答要点：API/网络 async/线程池：tokenize/JSON/批处理/后处理/IO；GPU 执行独立线程/进程/worker；请求/事件/结果队列、Future/回调、背压、取消、超时、异常；共享状态/锁/不可变/所有权；跨线程/进程通信/序列化/公平/优先级/慢请求；具体框架不同。

**Q4：异步升级中请求状态机/取消/超时/错误怎么保证一致？**
回答要点：请求状态/阶段/ID/所有者/队列位置；取消从 API→队列→调度→worker/模型/stream/KV→释放；超时/deadline/剩余预算；错误/异常/重试/幂等/流开始前/后；异步完成顺序/并发/回调/重复/幽灵/状态泄漏；日志/trace/测试。

**Q5：队列满/背压/慢客户端/慢 GPU 在异步架构中怎样处理？**
回答要点：每层队列/缓冲/最大长度/内存/令牌/超时/拒绝/排队/限流/优先级/公平/准入/降级；背压从客户端/网络/输出/GPU 反向传；慢客户端/流缓冲/断开释放；队列满返回错误/429/503/排队/丢弃？；监控/水位/告警/过载保护/容量。

**Q6：异步/overlap 对延迟/吞吐/资源的影响？**
回答要点：CPU/GPU 重叠/流水减少空泡/提高吞吐/降低等待；但队列/同步/上下文切换/线程/锁/serialization/批/调度/流/反压/超时/尾/CPU/内存/显存/内核/并发开销；不是 async 自动快/可能更复杂/抖动/难调试；需基准/负载/SLO/对照。

**Q7：异步架构怎样处理多模型/多 GPU/分布式/worker？**
回答要点：多 worker/process/队列/请求路由/模型/租户/资源；跨进程/网络/IPC/序列化/Future/取消/超时/故障/健康/重启/重试/幂等；负载/批/多模型/KV/缓存/状态/一致性；分布式/TP/PP/PD/路由；协调/队列/背压/监控/回滚。

**Q8：异步升级如何保持流式协议/输出顺序/用量正确？**
回答要点：客户端 token/事件顺序/缓冲/增量/结束/错误/流开始前后；生成/后处理/解码（UTF-8/特殊 token）线程/队列/顺序/时序/并发请求隔离；usage/停止/finish_reason/error 在异步完成/取消/失败下一致；重复/丢失/乱序/EOF/异常；测试/协议/客户端。

**Q9：异步 serving 怎样测试/可观测/排障？**
回答要点：并发/队列/取消/超时/断开/慢客户端/GPU 慢/错误/worker 故障/背压/泄漏；指标：队列/并发/延迟/TTFT/TPOT/吞吐/CPU/GPU/内存/异步等待/事件循环/线程/进程/失败/取消；trace 跨 async/线程/进程/服务/request ID；日志/堆栈/泄漏/长跑/压力/回滚/演练。

**Q10：面试中怎样讲异步 engine 升级？**
回答要点：先同步瓶颈/性能/慢 IO/并发→异步设计（边界/队列/worker/Future/回调/背压/取消/状态）→正确性/顺序/流/错误/超时/释放→资源/延迟/吞吐/成本/观测/测试/演练→分阶段迁移/旧路径回滚/对照/风险；别只说“用 asyncio/多线程”。
