# 第 43 章：如何把单机 Serving Engine 升级成 PD 分离架构

上一章讨论了哪些场景值得做 PD 分离。本章继续解决一个落地问题：**已经有一套单机 serving engine，怎样逐步改造成 Prefill 和 Decode 分开的系统？**

关键不是先复制一份进程、改两个服务名，而是先回答：请求现在处在哪一步、谁拥有它的 KV、下一个 worker 怎样接手、失败时谁清理、客户端取消时谁通知所有环节。

单机 engine 常把这些信息放在同一个 Python 对象和进程内存里。PD 分离把计算放到不同 worker 后，这些隐含假设就不成立了。正确的改造顺序是先把请求阶段、KV 生命周期和接口显式化，再拆 worker 和部署位置。教学示例能帮助理解边界；生产框架还要处理并发、异步传输、版本兼容、监控和故障恢复。

## 43.0 本讲范围与资料

本章从一个教学版单机 engine 出发，逐步讲清请求状态、Prefill/Decode、KV 所有权、worker 接口、Router/Gateway 和传输后端如何演进。

重点是能做架构讨论和代码阅读，不会从零实现生产级分布式 runtime，也不会把某个框架的内部 API 当作所有系统的标准接口。示例中的类名和函数签名是教学抽象；真正接入框架时，要按对应版本的官方文档和源码核对。

本章讨论把已有单机 serving engine 渐进升级为支持 PD 的工程路径，而不是要求一次性重写。不同框架/模型/调度器/KV 布局、GPU/网络、请求状态和业务 SLO 会让改造次序不同；示例接口/步骤应视为责任划分和验证清单，具体 API/内核/版本需要以目标代码和压测证据为准。

## 43.1 本章目标

读完后，你应该能讲清：

1. 单机 engine 为什么默认把请求、KV 和调度状态放在进程内。
2. 为什么直接拆 `prefill()` 和 `decode()` 两个 API 还不够。
3. 请求状态、KV 元数据、运行时临时状态分别由谁管理。
4. Prefill worker、Decode worker、Router、Scheduler 和 KV manager 各自负责什么。
5. 怎么从单进程逻辑拆分逐步走到 same-node 和 cross-node PD。
6. 怎样处理传输失败、取消、超时、KV 回收和 streaming。
7. 怎么设计观测、灰度、回滚和容量评估。

目标不是背一串组件名，而是沿着一个请求说明：状态在哪里、数据怎么交接、失败由谁收敛、怎样证明改造有收益。

## 43.2 先看单机 Engine 长什么样

先看一个简化请求路径：

```text
client
  -> HTTP API
  -> request queue
  -> scheduler
  -> model runner
       -> prefill
       -> decode loop
  -> streamer
```

教学代码可能类似这样：

```python
class Engine:
    def add_request(self, request):
        self.waiting_queue.append(request)

    def step(self):
        batch = self.scheduler.schedule(self.waiting_queue, self.running)
        if batch.has_prefill:
            self.model_runner.prefill(batch.prefill_requests)
        if batch.has_decode:
            tokens = self.model_runner.decode(batch.decode_requests)
            self.streamer.send(tokens)
```

在这个结构里，调度器、模型执行器、KV manager 和 streamer 通常都能访问同一个 request 对象。请求可能带着 prompt、采样参数、当前 token、KV block table、生成进度、取消标记和输出队列。

这对教学项目或单进程服务很方便，但它隐含了一个前提：**同一请求的状态和资源都在这个 engine 进程里。**当 Decode 改由另一台 worker 接管时，这个前提就必须拆开。

## 43.3 为什么不能直接拆两个服务

直接把 `prefill()` 放到一个服务、把 `decode()` 放到另一个服务，只是把调用拆成了两个网络请求。它还没有回答这些问题：

- Prefill 算出的 KV 放在哪？Decode 怎样拿到它？
- 两边的 KV 格式、模型版本、token 位置和 shape 怎样对齐？
- Prefill worker 的本地 block id 对 Decode worker 有什么意义？
- Decode 侧什么时候为请求预留 KV 空间？传输失败时谁释放两侧资源？
- 客户端取消或 Router 超时时，怎样让 Prefill、传输、Decode 一起停止？
- 已经向客户端发出部分 token 后，Decode worker 失败时能否恢复？

如果这些问题没有清楚的所有者和状态转换，拆成两个服务很可能只是多了一次网络调用和一批同步错误。

因此先把请求和 KV 的交接设计好，再拆部署边界。常见做法是先在同一个进程里逻辑分出 P/D 阶段，然后再拆进程、节点和传输范围。这样每一步都能检查状态机是否正确。

## 43.4 升级前要先做的模块边界

开始改代码前，先让下面这些职责彼此清楚：

| 模块 | 主要职责 | 不应偷偷承担的工作 |
| --- | --- | --- |
| API/Gateway | 鉴权、限流、创建请求 ID、处理客户端连接和流式响应 | 直接分配 GPU KV block 或改 scheduler 内部队列 |
| Router/请求协调 | 选择 P/D worker、推动请求阶段变化、传播取消和截止时间 | 直接持有 CUDA tensor 或执行模型计算 |
| Scheduler | 决定哪些请求进入下一批计算、检查准入和容量 | 实现网络传输协议 |
| Model runner | 执行 Prefill 或 Decode 的模型计算 | 单独决定请求跨 worker 后的资源生命周期 |
| KV manager | 分配、跟踪、释放 KV block，暴露必要的元数据 | 把本地物理 block id 当成跨节点通用地址 |
| KV transfer connector | 按请求标识发送、接收 KV，报告成功和失败 | 在 KV 未完成时让 Decode 假定数据可用 |

另外还要明确 request state 的所有者。教学原型可以由进程内 Router 管；分布式部署里可以由 Router 的分片、协调服务或其他状态组件管理。无论选哪种方式，都要明确并发更新、worker 超时和状态过期后的处理办法。

## 43.5 单机 Engine 的状态拆分

先列出单机 request 对象里有哪些内容，再给每类内容指定所有者。

### 43.5.1 请求元数据

```text
request_id
model_id
tenant_id
prompt_token_ids 或可恢复的 prompt 引用
sampling_params
priority
deadline
trace_id
```

Router 和执行 worker 需要共享其中一部分。传输时要考虑数据量、访问权限和保留时间；不能因为需要分布式调度，就把完整 prompt 无限制复制到每个组件。

### 43.5.2 请求阶段与进度

```text
stage
prefill_worker_id
decode_worker_id
transfer_id
generated_token_count
last_token_id
finish_reason
cancelled / timeout 状态
```

Router 或请求协调模块负责跨组件阶段变化，worker 汇报自己开始、完成或失败的事件。阶段更新需要能处理重复回调和超时重试，避免同一请求被分配两次或在失败后又被旧 worker 改回“运行中”。

### 43.5.3 KV 逻辑元数据与所有权

```text
request_id / kv_id
model 与 KV 配置标识
prompt 位置和已计算 token 数
KV 格式、dtype、layout、分片信息
来源 worker 与目标 worker
transfer_id、有效期、传输状态
```

注意：Prefill worker 内部的物理 block id 通常只在那个 worker 的 KV pool 里有意义。Decode worker 接收数据后会分配自己的目标 block；跨 worker 交接应使用能识别请求、布局和传输的 metadata/handle，而不是把源 worker 的整数 block id 当成目标地址。

### 43.5.4 进程内临时状态

```text
CUDA graph handle
temporary tensor
attention workspace
本地 queue node
stream 的进程内对象
```

这些对象通常不能序列化后交给另一台机器。迁移时应交接可重建的逻辑信息或专门的传输句柄，而不是把本地 Python 对象塞进远程请求。

进程内临时状态包括队列位置、当前批、解码步、采样器/约束状态、流缓冲、连接、锁和临时 tensor 等；这些不能跨进程/故障保留，若与持久请求/KV 元数据混放，重启或迁移会丢失/重复。应把可恢复状态外置并定义重建/幂等/清理规则，临时状态只做单步优化。

## 43.6 第一步：把 Prefill 和 Decode 变成显式阶段

很多教学 engine 把 Prefill 和 Decode 都藏在一个 `step()` 里。第一步是把阶段写进请求状态，让代码和监控都能看出请求在做什么。

一个简化状态可以是：

```text
WAITING_PREFILL
  -> PREFILLING
  -> PREFILL_DONE
  -> WAITING_KV_TRANSFER
  -> READY_FOR_DECODE
  -> DECODING
  -> FINISHED
```

失败、取消和超时也要有明确路径：

```text
PREFILL_FAILED
TRANSFER_FAILED
DECODE_FAILED
CANCELLED
TIMED_OUT
```

教学代码可以用枚举表示这些状态：

```python
class RequestStage:
    WAITING_PREFILL = "waiting_prefill"
    PREFILLING = "prefilling"
    PREFILL_DONE = "prefill_done"
    WAITING_KV_TRANSFER = "waiting_kv_transfer"
    READY_FOR_DECODE = "ready_for_decode"
    DECODING = "decoding"
    FINISHED = "finished"
    FAILED = "failed"
    CANCELLED = "cancelled"
```

每次阶段变化都要记录触发者和时间。再往分布式走时，要考虑回调可能重复、迟到或乱序；状态所有者应检查“当前阶段是否允许这次变化”，而不是无条件覆盖。

## 43.7 第二步：抽象 Model Runner 接口

一个很粗的教学接口可能只暴露：

```python
tokens = model.generate(input_ids, sampling_params)
```

这不方便把 Prefill 和 Decode 放到不同 worker，因为它把整段生成过程包在一个调用里。可以先在内部抽象出两个执行入口：

```python
class ModelRunner:
    def prefill(self, prompt_token_ids, kv_allocation):
        """计算 prompt，并写入本地 KV。"""

    def decode_step(self, token_id, kv_allocation, position):
        """基于已有 KV 继续生成一步。"""
```

Prefill 完成时，结果不应只告诉 Router“完成了”。还要说明下一阶段所需的内容，例如 prompt 长度、下一 token 的约定、KV 配置和 transfer handle。

Decode 输入也要说明当前 token、位置、采样配置和目标 worker 上已经准备好的 KV。实际框架可能会采用批级接口、异步事件或 connector，而不是这段教学签名。接口设计要表达的重点是：**下一阶段需要什么，谁提供，什么时候算准备好。**

## 43.8 第三步：抽象 KV Cache Manager

PD 改造里，KV 的生命周期要比 worker 的进程名更早设计清楚。至少要知道谁分配 KV，谁暂时持有源 KV，什么时候允许回收源 block，目标侧怎样申请空间，传输失败怎样释放两侧资源。

单机教学 manager 可以先有这样的职责：

```python
class KVCacheManager:
    def allocate(self, request_id, token_count): ...
    def describe(self, request_id): ...
    def pin_for_transfer(self, request_id): ...
    def release_source(self, request_id): ...
    def release_destination(self, request_id): ...
```

跨 worker 时，再加一个传输接口：

```python
class KVTransferConnector:
    def start_transfer(self, request_id, source, destination, metadata): ...
    def transfer_status(self, transfer_id): ...
    def cancel(self, transfer_id): ...
```

这只是教学抽象。真实 connector 可能异步传输、按层传输，并分别运行在 scheduler 和 worker 进程里。关键是让接口能报告 pending、完成、失败和清理状态；不能只返回一个“发送成功”的布尔值。

KV manager 与 connector 还要约定所有权转移时机。传输未完成时源 block 是否继续 pin 住？Decode 确认收到后谁释放？如果连接断开但发送端已经完成，怎样对账？这些约定要靠请求 ID、transfer ID、完成确认和超时清理落实。

## 43.9 第四步：把 Scheduler 拆成两类

统一 engine 常有一个 scheduler，把等待请求和运行请求组装成下一批。逻辑分离后，至少要分别表达 P 和 D 两类任务。

Prefill scheduler 常需要看：

- prompt token 数和长度分布；
- chunk size 与可用 Prefill 容量；
- 前缀缓存是否命中；
- 新请求等待多久、输入 token 处理速度。

Decode scheduler 常需要看：

- 活跃序列数和每轮 decode batch；
- 每个请求的上下文长度与可用 KV block；
- 目标 token 间隔和排队截止时间；
- 新请求准入会不会挤压正在输出的请求。

第一版可以仍在同一进程里运行两个逻辑 scheduler，共用 model runner 和 KV manager。这样能先测调度变化，并确认 P/D 请求状态交接是否合理。此时还没有跨进程 KV 传输，也不能据此宣称已完成 PD 分离。

## 43.10 第五步：引入 Router 状态机

Router 不只是把请求平均发到机器上。它还要知道请求当前在哪个阶段、已分配给哪个 worker、传输是否完成、客户端是否取消，以及超时后能否重试。

概念上可以维护这样的映射：

```text
request_id -> 当前阶段与截止时间
request_id -> prefill worker / decode worker
request_id -> transfer_id 与 KV 所有权状态
request_id -> stream 状态和取消状态
```

请求阶段可以按下面的顺序推进：

```text
RECEIVED
  -> PREFILL_ASSIGNED
  -> PREFILL_RUNNING
  -> PREFILL_DONE
  -> TRANSFER_RUNNING
  -> DECODE_ASSIGNED
  -> DECODING
  -> FINISHED
```

Router 不应持有 CUDA tensor，也不必承担所有计算。它管理的是协调所需的轻量状态与事件。早期可以先把 Router 写成进程内模块；请求阶段稳定后，再考虑独立服务或状态存储。

单机阶段就要考虑超时、重复回调和旧 worker 的迟到消息。分布式后可以进一步用 lease、generation/epoch 或幂等 request/transfer ID 防止过期 worker 覆盖新状态。

## 43.11 第六步：把 Worker 角色显式化

原来的全能 worker 可能同时接请求、做 Prefill、做 Decode、分配 KV 和维护 stream。拆分时把职责变成明确的角色。

**Prefill worker**通常接收 prompt，执行 Prefill，写入本地 KV，报告计算结果和可交接的 KV 信息。它完成阶段工作后，应该按约定释放或移交资源，不再无期限保留整个请求。

**Decode worker**接到分配后，先确认 KV 已经在自己可访问的位置，再恢复请求进度和采样状态，然后继续生成并输出 token。正常路径不应重新计算全部 prompt；某些失败恢复策略可以选择重算，但那是成本与可恢复性之间的明确取舍。

**Router/Coordinator**做请求路由和状态推进；**Gateway**处理客户端连接；**KV connector**处理 KV 交接。原型可以把多个角色放在一个进程，职责仍应分清。

## 43.12 第七步：先做 Same-Node PD

从逻辑分离走到真实 worker 分离时，可以先在同一节点部署 Prefill 和 Decode worker，再扩大到节点间传输。这样便于控制网络拓扑变量，排查 KV 布局、状态机和资源回收问题。

但“同节点”本身不等于“资源互不干扰”。如果两个 worker 实际共用同一张 GPU、同一 scheduler 或相同显存配额，干扰可能还在。要验证 P/D 是否用到了明确区分的 GPU 资源和调度路径。

一个可操作的验证顺序是：先在同进程逻辑分池，再使用同节点不同 GPU 或明确的隔离配置，随后测 KV 传输和故障清理，最后才评估跨节点。若同节点方案都无法满足 SLO，先找到原因再扩大拓扑。

## 43.13 第八步：接入 KV Transfer

KV transfer 是 Prefill 到 Decode 的数据路径，不只是把一个 metadata 字典发过去。可以按以下步骤理解：

```text
1. Prefill 完成并固定本次交接所需的 KV。
2. 记录请求 ID、KV 布局和 transfer ID。
3. Decode 准备目标空间或给出可接收的资源信息。
4. Connector 开始搬运或映射 KV。
5. 接收端确认数据可用且布局匹配。
6. Router 将请求标记为 READY_FOR_DECODE。
7. 双方按确认结果释放不再需要的源/目标资源。
```

不要假设消息按请求到达顺序完成。Prefill A 先完成，不代表 A 的传输先结束；不同请求的传输也可能并行或重试。接收端要按 request/transfer ID 找到对应数据，而不是从 FIFO 队列里盲取“下一块”。vLLM 的 KV transfer README 将数据 pipe、请求查找缓冲区和 connector 分成不同抽象，并明确说明生产端与消费端处理顺序可能不同。[vLLM KV transfer README](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/README.md)。

还要验证模型版本、token 位置、KV dtype、layout、分片和 block 配置兼容。Decode 未确认 KV ready 前不能开始读取。传输失败或请求取消时，要清理源端 pin、接收端部分写入和等待队列。

## 43.14 第九步：重新设计 Streaming 路径

单机 engine 可能直接把 Decode token 写入 HTTP response。PD 分离后，Decode worker 不一定和客户端连接在同一进程甚至同一节点，需要决定 token 怎样返回。

一种简单方式是 Decode worker 把 token 事件发回 Gateway，由 Gateway 转发给客户端。它便于集中处理鉴权、连接断开、流式协议和 trace，但 Gateway 也要承受转发流量。

也可以让 worker 直接维护客户端连接，减少中间转发，但扩缩容、连接所有权和 worker 故障后的恢复更复杂。还有消息队列或专用 stream channel 等设计，换来更强解耦，也会多出组件和排队。

无论选哪种方式，都要明确 token 顺序、结束标志、客户端取消、连接断开、超时和重连语义。若 Decode 已经向客户端发出若干 token，worker 失败后通常不能简单从头重试，否则可能重复输出。需要支持恢复时，要定义 resume cursor、已发序号和采样状态。

## 43.15 第十步：引入 Backpressure

P/D 分离把一个执行池拆成多段队列。请求可能排在 Router、Prefill、KV transfer、Decode 准入或流式发送环节。如果 Prefill 一直接单，而 Decode 或传输处理不过来，系统会积累等待中的 KV 和请求。

有用的反压信号包括：

- Prefill 和 Decode 的预计排队时间，而不只是队列长度；
- Decode 可用 KV block、显存压力和准入能力；
- transfer queue 中的请求数、字节数和等待时间；
- 请求截止时间和租户优先级；
- 超时、取消与重试的增长情况。

Router 可以据此延迟或拒绝新请求、限制长 Prefill 并发、改选有容量的 Decode worker，或让低优先级任务等待。具体动作要避免无限重试和队列来回转移。

反压是端到端机制：Decode 的容量信号要能影响 Prefill 接收速度，Router 的准入也要尊重下游状态。只在入口设一个很大的队列，无法防止拥塞扩散。

## 43.16 第十一步：加完整观测

没有分阶段观测时，PD 服务出问题很难区分“算得慢”还是“等得久”。每个请求都应带同一个 request ID，最好记录以下时间：

```text
request_received
router_assigned_prefill
prefill_started / prefill_finished
transfer_started / transfer_finished
router_assigned_decode
decode_started / first_token
last_token / request_finished
```

同时记录失败、取消、重试和回收事件。指标至少覆盖：

- Prefill 队列等待、执行时间、输入 token 处理速率；
- Decode 准入等待、活跃序列、TPOT/inter-token latency；
- transfer 等待、执行时间、数据量、成功和失败；
- KV 可用容量、分配失败和清理延迟；
- worker 健康、fallback、超时、取消和重试比例；
- 按模型、请求长度、租户和拓扑区分的 SLO 达成情况。

延迟最好用 trace 或请求事件关联，指标用直方图和分组分位数看整体趋势。不要把 request ID 直接当作高基数监控标签；它适合日志或 trace，聚合指标要选有限维度。

当前 vLLM 的 KV connector 接口体现了 scheduler-side 与 worker-side 的职责分离，并能报告异步发送/接收完成和失败；这说明生产路径要把 transfer 状态纳入引擎协作，而不是只记录一次网络调用。[vLLM V1 KVConnector 源码](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/kv_connector/v1/base.py)。该源码标注为实验性接口，具体签名会变化。

## 43.17 第十二步：灰度和回滚

先对新请求灰度，不要一开始把所有流量切到 PD。可以按模型、租户、输入长度、集群或请求比例选择实验流量。每种方式都要确保对照组有可比的工作负载。

回滚策略要区分请求处于哪个阶段：

- 尚未开始 Prefill：可直接改路由或退回统一服务；
- Prefill 已完成但 KV 未交接：可能需要重算，也可能先完成传输后再接管；
- 传输中：要停止或等待传输，并清理部分数据；
- Decode 已开始且 token 已发给客户端：通常只能让当前流结束或明确终止，不能假装它从未发生。

因此系统要同时支持“新请求停止进入 PD”和“已进入 PD 的请求按明确策略收敛”。回滚前要知道两侧 KV 何时释放、重试是否重复计费、客户端会看到什么错误。

## 43.18 一个推荐演进路线

下面是一种便于逐步验证的路线。它适合作为改造计划，不是所有系统都必须经过的固定架构：

**阶段一：整理单机状态。** 给请求增加明确阶段，分开 request metadata、KV metadata 和本地临时对象。

**阶段二：拆逻辑职责。** Model runner 暴露 Prefill/Decode 接口，KV manager 管块生命周期，P/D scheduler 分别管理自己的队列。

**阶段三：加入进程内 Router。** Router 管请求阶段、worker 分配、deadline、取消和错误收敛，先验证状态机。

**阶段四：明确 worker role。** 让部署可以启动 Prefill-only 和 Decode-only worker，同时确保双方的模型与 KV 配置兼容。

**阶段五：same-node PD 原型。** 验证目标 KV 分配、传输确认、状态回调、streaming、取消和失败清理。

**阶段六：生产级 connector 与灰度。** 接入部署版本支持的传输路径，测真实拓扑下的端到端延迟与故障恢复。

**阶段七：逐步扩大范围。** 达到预设目标后再测试跨节点、异构资源、KV 复用或自动扩缩容；每种新增能力都单独验证。

每个阶段都要留有继续、回滚或停止的判定条件。如果更简单的阶段已经满足 SLO，就可以停在更简单的方案。

## 43.19 最小可行 PD 原型

教学原型可以只包含四个角色：

```text
Router
  - request state
  - choose prefill/decode worker
  - stage transitions

PrefillWorker
  - run prefill
  - keep source KV alive until handoff is resolved

DecodeWorker
  - reserve destination KV
  - confirm KV is ready
  - run decode and emit token events

KVTransferConnector
  - identify request and transfer
  - report pending / success / failure
  - support cancellation and cleanup
```

原型的请求流程可以是：

```text
client submits
  -> router creates request state
  -> prefill worker computes prompt
  -> router requests decode capacity
  -> connector transfers KV and reports completion
  -> decode worker starts generation
  -> gateway forwards tokens
  -> request finishes or is cancelled
  -> both sides release owned resources
```

原型可以暂时不做多租户、自动扩缩容、多级 KV cache 和复杂 cache routing；但 request ID、阶段状态、传输失败、客户端取消、超时和资源清理不能省掉。即便只有两台本机 worker，异步失败已经会产生真实的中间状态。

## 43.20 关键接口设计示例

下面伪代码展示交接责任，不是某个框架的真实 API：

```python
class Router:
    def submit(self, request):
        state = request_store.create(request.id, deadline=request.deadline)
        worker = choose_prefill_worker(request)
        state.assign_prefill(worker.id)
        worker.submit_prefill(request.id, request.prompt, request.config)

    def on_prefill_done(self, event):
        state = request_store.get(event.request_id)
        if not state.accept_prefill_result(event.generation):
            return  # 忽略重复或过期事件
        state.record_prefill(event.kv_descriptor, event.next_token_state)
        decode = choose_decode_worker(state)
        transfer_id = connector.start_transfer(
            request_id=state.request_id,
            source=event.source_worker,
            destination=decode.id,
            descriptor=event.kv_descriptor,
        )
        state.wait_for_transfer(transfer_id, decode.id)

    def on_transfer_done(self, event):
        state = request_store.get(event.request_id)
        if state.transfer_id != event.transfer_id:
            return  # 忽略迟到的旧传输事件
        if event.ok:
            state.mark_kv_ready(event.destination_handle)
            assign_decode(state)
        else:
            fail_and_cleanup(state, event.reason)
```

设计接口时注意四点：

1. 回调可能重复或迟到，所以要验证阶段、generation 和 transfer ID。
2. Decode 的目标 KV handle 由目标侧产生；源 worker 的物理 block ID 不能当成远程可用的地址。
3. KV 释放要等传输完成、取消或失败路径确认所有者，不可凭时间猜测。
4. 日志和事件要带 request ID、worker ID 与 transfer ID，才能还原跨进程时间线。

## 43.21 容量规划怎么变

统一服务通常按总请求量和 GPU 资源做容量评估。拆成 P/D 后，要分别理解三种压力：

- **Prefill 计算压力**：看输入 token/s、输入长度分布、并发和前缀缓存命中。
- **Decode 计算与并发压力**：看输出 token/s、活跃序列数、生成长度和每 token 延迟目标。
- **KV 容量与传输压力**：看上下文长度、同时驻留请求数、KV 配置、传输数据量和队列积压。

不能只按一个“每个 Prefill worker 配几个 Decode worker”的固定比例规划。请求长度、缓存命中、到达速率和 SLO 改变后，比例也会变。

上线前用真实或代表性请求记录三池的利用率、等待时间和高分位积压。若 Prefill 完成速度大于 Decode 接收能力，新增 Prefill worker 可能只会让等待中的 KV 更多；若 Decode 有容量但 Prefill 队列很长，扩 Decode 也未必有帮助。

## 43.22 故障处理设计

按请求在哪个阶段失败来定义处理方式：

| 失败位置 | 需要做的事 | 是否可以安全重试 |
| --- | --- | --- |
| Prefill 开始前 | 释放 Router 分配，选择其他 worker 或返回超时 | 通常可以，需限制重试次数 |
| Prefill 计算中 | 取消执行并释放部分 KV | 可换 worker 重算，成本要记录 |
| Prefill 完成、transfer 未开始 | 检查源 KV 是否仍在、是否已被回收 | 视源状态决定传输或重算 |
| KV transfer 中 | 停止/等待传输结果，清理目标部分写入和源端 pin | 只有幂等 transfer 或清理后才能重试 |
| Decode 尚未输出 token | 回收目标 KV，按策略换 worker 或重新计算 | 要确认状态可恢复 |
| Decode 已输出 token | 通知客户端中断或使用明确的续传协议 | 不能无条件从头重试，避免重复 token |
| 客户端取消或超时 | 向 P、transfer、D 广播取消并等待资源回收 | 不能把取消当作普通 worker 错误 |

释放资源本身也需要观测。否则请求报错后，KV block、CPU staging buffer 或 transfer 句柄可能仍然占用容量。实现要有幂等清理、超时兜底和对账指标。

## 43.23 数据一致性问题

把请求从 P 交给 D 时，要保证两边对“下一步从哪继续”理解一致。

**Token 位置**：Decode 的 position 要接在 prompt 和已经处理的 token 后面。错一位可能影响位置编码和模型输出。

**首 token 约定**：有的实现会在 Prefill 末尾采样首 token，有的会把最后位置的 logits 交给 Decode 再采样。必须明确哪边负责采样、Decode 从哪个 token 开始。

**采样状态**：需要继续生成时，要传递必要的 sampling 参数、随机数状态或可复现策略，以及 repetition penalty 等依赖历史 token 的信息。

**KV 与模型配置**：模型权重版本、tokenizer/chat template、RoPE 配置、KV dtype/layout、并行切分和 block 语义要兼容。KV 元数据应带可核验的配置标识，接收方不匹配时拒绝接管。

**流式序号和终止状态**：记录已发 token 数、finish reason 和客户端取消状态，避免恢复时重复发送或在已结束的 stream 上继续写入。

## 43.24 与 Prefix Cache 的关系

若原单机 engine 已经有 prefix cache，迁移时先决定谁负责查找和持有缓存。最简单的第一版通常让 Prefill 池负责 prefix cache 命中，再把本次请求要用的 KV 交给 Decode。

这样系统只有一个主要缓存命中位置，路由和缓存一致性较容易理解。若 Prefill 与 Decode 都有本地副本，或者再加远端 KV store，Router 就要同时考虑多个位置的 locality、命中状态、传输代价和失效策略。

先分别验证 P/D 分离和 prefix cache，再评估两者组合。否则当 TTFT 改变时，很难知道是少算了 prompt、改变了排队，还是增加了远端读取。

## 43.25 与 Chunked Prefill 的关系

Chunked Prefill 可以是统一 engine 到 PD 分离之间的优化，也可以在 PD 架构内继续使用。它把长输入拆成多个小段处理，减少单次 Prefill 对调度循环的占用，但仍需要按系统设计管理每段计算与 Decode 的顺序。

PD 分离里可以先在完整 Prefill 结束后传 KV。这种方式交接边界更简单，但 Decode 必须等到完整 KV 到位。

更复杂的设计可能按 chunk 或 layer 逐步传输，让计算和传输重叠；这会增加部分 KV 的状态、可见性、取消和清理问题。先测完整传输是否已满足目标，再决定重叠传输是否值得增加复杂度。

## 43.26 常见改造反模式

**只拆服务名，不拆状态和资源。** 两边依赖同一个巨大 engine 对象或共享 GPU 队列，调试更难而资源干扰还在。

**把本地 block ID 当成跨节点句柄。** Decode worker 的 KV pool 不认识 Prefill worker 的物理编号；应使用逻辑描述和 transfer handle。

**默认按 FIFO 对接请求。** P/D 完成顺序和传输顺序可能不同，必须用请求/传输 ID 关联数据。

**先做跨节点和远端缓存，再验证同机路径。** 同时引入网络、状态和 KV 生命周期问题，难以定位失败原因。

**忽略取消、清理和超时。** 只测正常生成会漏掉线上常见的资源泄漏路径。

**只看 Prefill 速度或平均延迟。** 还要看 KV 等待、Decode 准入、端到端 SLO、失败率和资源成本。

**没有回退方案。** 新请求无法回统一服务，或已输出部分 token 的请求没有明确终止语义。

## 43.27 面试官会怎么问

### 43.27.1 问：如何把单机 serving engine 升级成 PD 分离？

先显式化请求阶段和 KV 所有权，再把 Model runner、KV manager、Scheduler、Router 和 worker role 的职责分开；随后验证同进程逻辑 P/D、same-node PD，最后根据测量结果扩展到跨节点。

### 43.27.2 问：迁移时最关键的接口是什么？

请求状态交接和 KV connector。Decode 不能依赖 Prefill 进程里的对象引用；它需要可识别的请求/传输 ID、兼容的 KV 描述、目标侧资源和 transfer 成功确认。

### 43.27.3 问：为什么不直接拆两个服务？

因为跨服务后还要解决 KV 数据搬运、请求状态、乱序事件、取消、超时、资源清理和流式连接。只拆 endpoint 不会自动建立这些机制。

### 43.27.4 问：怎样降低上线风险？

先在单进程验证状态机，再做同节点原型；准备分阶段 tracing、反压、故障清理和 fallback；按一类流量灰度，满足预先定义的端到端目标后再扩大。

### 43.27.5 问：容量规划有哪些变化？

分别估算 Prefill 输入工作量、Decode 输出和并发、KV 容量与传输能力。某个池扩容后是否让另一个池或 transfer 队列拥塞，也要一起测。

## 43.28 标准回答模板

面试官问“你如何把单机 serving engine 改造成 PD 分离”，可以按“先状态、再接口、后部署、最后验证”的顺序回答：

```text
我不会先把 prefill() 和 decode() 包成两个服务，因为原来单机对象里隐含了请求进度、KV block 和取消状态。拆开后这些状态必须能安全交接。

我会先把请求生命周期显式化，区分可共享的请求元数据、KV 的逻辑描述和只能留在本地的 CUDA 临时对象。然后拆出 Prefill/Decode 的 Model runner 接口、KV manager 和按请求 ID 工作的 transfer connector，并明确谁负责阶段推进、目标 KV 分配、传输确认和失败清理。

接着在同一进程验证双 scheduler 和 Router 状态机，再做 same-node P/D worker，验证 KV 兼容、乱序完成、取消、streaming 和回收。稳定后才考虑跨节点传输和更复杂的缓存路由。

上线会保留统一服务路径，按明确的流量分组灰度，并观察 Prefill 队列、KV transfer、Decode 准入、TPOT/TTFT、失败率和资源占用。如果传输或状态清理抵消了端到端收益，我会停止扩大或回滚。
```

## 43.29 小练习

1. 画出当前单机 engine 的请求生命周期，标出 request state、KV metadata 和本地临时状态。
2. 设计一个 Prefill 到 Decode 的事件消息，标出 request ID、transfer ID 和配置校验字段。
3. 写出 `PREFILL_DONE`、`TRANSFER_FAILED`、`CANCELLED` 三种情况下的状态转换和资源清理动作。
4. 解释为什么 Prefill worker 的物理 block ID 不能直接发给另一个节点的 Decode worker 使用。
5. 为 same-node 原型设计灰度条件、成功指标和停止条件。
6. 比较完整 Prefill 后传 KV 与按 chunk 传输的实现复杂度和等待路径。
7. 设计客户端已收到部分 token 时 Decode worker 失败的处理方案。
8. 用五分钟向面试官解释“先状态、再接口、后部署”的迁移顺序。

## 43.30 本章总结

单机 engine 迁移到 PD 分离，核心是把同一进程里的隐含状态和资源所有权变成跨 worker 可协调的明确接口。先拆清 request state、Prefill/Decode 阶段、KV 描述与生命周期，再引入 Router、worker role 和异步 transfer。

部署范围可以从进程内逻辑拆分逐步扩大到 same-node 和 cross-node，但每一步都要测真实的队列、传输、SLO 和故障清理。Router 不能代替 KV manager，metadata 不能代替数据，服务名拆开也不能代替资源隔离。

生产就绪还需要反压、取消、超时、幂等清理、完整 tracing、灰度和回滚。先把这些边界讲清楚，再实现功能，系统才有机会在复杂流量下稳定运行。

## 43.31 研究证据记录

版本、第一手来源和边界见[研究记录](../../research/book-24-llm-inference-engine/book24-single-engine-pd-migration-evidence-2026-12-09.md)。

## 本章面试题

**Q1：为什么不能直接把单机 Engine 拆成两个服务？**
回答要点：单机 engine 共享请求/调度/KV/块/模型/worker/状态/流式/取消/错误/生命周期；直接拆服务缺显式阶段/接口/KV 所有权/状态/传输/路由/一致/取消/背压/观测/故障/兼容；会重复/泄漏/错配/无法恢复；需先模块边界/契约/状态。

**Q2：升级 PD 分离前要做哪些模块边界/接口设计？**
回答要点：请求元数据/状态；Prefill/Decode 显式阶段；ModelRunner 接口；KV Cache Manager（分配/块/位置/迁移/释放）；Scheduler 拆分/接口；Router 状态机；Worker 角色；KV Transfer/协议/校验；Streaming/取消/超时/重试/幂等；Metrics/Trace；版本/配置/失败。

**Q3：单机 Engine 的状态怎样拆分到 P/D？**
回答要点：请求元数据/ID/租户/模型/参数/模板/预算；请求阶段/进度/已生成/Token/KV 逻辑/块表/所有权/位置/模型版本；进程内临时状态（队列/批/采样/流/锁/连接）；跨服务所有权/持久/恢复/清理；状态不能只在本地/临时/内存。

**Q4：把 Prefill/Decode 变成显式阶段的实现步骤？**
回答要点：给请求定义阶段/状态/阶段切换/资源/等待；prefill 产生 KV/块/元数据→显式交接/状态/输出；decode 读取/继续；取消/失败/重试/超时/抢占/指标/日志；先同机/单进程重构保留行为/对照全链路；测试边界/状态/输出/释放。

**Q5：如何抽象 ModelRunner/KV Manager 以便 P/D 复用？**
回答要点：ModelRunner 输入 token/位置/KV/块/批/阶段/采样/约束→输出 logits/KV/状态/耗时；KV Manager 分配/块/页/引用/COW/迁移/释放/来源/版本/布局/一致/安全；接口需跨进程/GPU/网络/版本/配置/错误/指标；避免把调度/请求状态塞进模型层或反之。

**Q6：如何把 Scheduler 拆成 P/D 两类并引入 Router？**
回答要点：P Scheduler 按 prefill/输入长度/资源/KV 写/TTFT/批/预算；D Scheduler 按 decode/KV 读/输出/TPOT/带宽/批；Router 按阶段/请求/KV/缓存/负载/租户/模型/SLO 路由、转发、交接、状态跟踪、失败/重试/超时/取消；接口/ID/协议/一致/观测。

**Q7：KV Transfer 接入与 Streaming/Backpressure/观测怎样设计？**
回答要点：Transfer 协议/块/元数据/编码/目标/校验/带宽/异步/完成/失败/超时/取消/重试/幂等/安全；Streaming 路径要等 decode/跨服务/事件/结束/错误/取消；backpressure 队列/容量/拒绝/降级；trace/指标/日志/审计/跨阶段 ID/版本；演练/压测/回滚。

**Q8：同机 PD 到跨节点 PD 的演进/灰度怎么做？**
回答要点：先同机/同集群/单模型/小流量验证接口/状态/KV/一致/流式/取消/故障；再同节点/跨节点/网络/传输/容量/多租户/弹性；灰度按请求/租户/比例/路由/模型；保留混跑/旧 engine/回滚/兼容/双写?/隔离/对照/观测/预算/停止条件。

**Q9：PD 升级中的数据一致性/故障/容量规划怎样做？**
回答要点：请求/KV/块/状态/版本/请求 ID/幂等/重复/部分/超时/丢失/取消/恢复；故障/重试/降级/回混/重算/补偿/审计；容量分别 P/D/传输/队列/峰值/比例/冗余/弹性/硬件/网络/成本；压测/故障注入/演练/口径/边界；不要假设传输可靠/一次成功。

**Q10：面试中怎样讲“从单机升级到 PD”？**
回答要点：先明确目标/瓶颈/指标/约束→模块/接口/状态拆分→同机显式阶段/KV/状态/流式/取消→同机 PD/路由/调度/传输/背压/观测→灰度/容量/故障/跨节点→回滚/安全/成本；给阶段/里程碑/风险/验证/未做项，强调演进不是重写/一刀切。
