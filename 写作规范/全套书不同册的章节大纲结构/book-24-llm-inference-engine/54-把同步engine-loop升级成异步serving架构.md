# 第 54 章：把同步 engine loop 升级成异步 serving 架构 章节大纲

## 本章中心思想

上一章讲了怎样用 benchmark 找瓶颈。假设压测时发现 GPU forward 本身并不长，但 GPU 两轮执行之间总有空档；同时，HTTP 接收、prompt tokenization、detokenization 和慢客户端发送都挤在一条主循环里。

## 小节中心思想与知识范围

## 54.0 本讲范围与资料

中心思想：本章用单机 serving engine 说明怎样从同步教学循环逐步拆出 API 接入、tokenizer、engine core 和流式输出等职责。队列、请求状态和消息是教学模型，不规定必须使用 asyncio、线程、进程或某种 RPC。

## 54.1 本章目标

中心思想：读完后，你应该能：

## 54.2 同步 loop 的隐藏问题

中心思想：教学版 engine 常把所有事情放在一条循环里：

## 54.3 哪些工作应该从主循环拆出去

中心思想：沿一条请求看职责：

## 54.4 最小异步架构

中心思想：先建立四个边界：入口、输入准备、模型执行、输出传输。组件之间只传递完成各自职责所需的消息。

## 54.5 API server 的职责

中心思想：API server 面向网络和调用方，通常负责：

## 54.6 Tokenizer worker

中心思想：Tokenization 可以包括 chat template、文本编码、输入校验和多模态预处理。若长 prompt 或高 QPS 让这些 CPU 工作挤压 API event loop 或 engine host 调度，可以把它们交给 worker pool。

## 54.7 Engine core loop

中心思想：Engine core 仍要保证 scheduler、KV、模型执行和请求进度的一致性。基础模式可以按顺序完成一轮，再处理下一轮；API、tokenizer 和输出传输在旁路运行，不直接阻塞这一轮。

## 54.8 OutputProcessor 不应该直接写网络

中心思想：OutputProcessor 需要处理模型结果、请求进度、采样输出和结束条件。若它直接等待 HTTP socket，把网络慢写带入 scheduler/engine 主路径，就会让一个客户端的网络状况影响其他请求。

## 54.9 Detokenizer 和 stream worker

中心思想：流式输出不应假设“每个 token ID 独立 decode 后拼接”一定得到正确文本。一个字符可能跨多个 token，工具调用标记或停止字符串也可能需要结合前后文判断。

## 54.10 backpressure

中心思想：有界队列能限制内存和未完成工作的数量，但“队列满了”必须有明确处理动作。Python asyncio Queue 在 maxsize 大于零时，put 会等到有空位；maxsize 为零或更小则代表无限队列，而且 asyncio Queue 不能直接作为线程安全队列使用。

### 54.10.1 tokenizer_queue 满

中心思想：这说明入口送来的文本比 tokenizer worker 当前能处理的更多。API server 可以短暂等待，等待超时后执行 admission rejection，也可以根据部署情况增加 tokenizer workers。

### 54.10.2 engine_input_queue 满

中心思想：这说明 tokenization 已经完成，但 engine 没有足够能力接收或处理更多工作。此时应该让 admission control 提前拒绝或延后请求，而不是继续把请求塞到无上限 waiting queue。

### 54.10.3 engine_output_queue 满

中心思想：输出侧跟不上 engine 产生事件的速度时，首先要保证 GPU 调度不会意外卡在慢网络上。可以用有界的逐请求输出缓冲、批量合并、超时和慢消费者取消来隔离。

### 54.10.4 client stream queue 满

中心思想：某个客户端读得慢时，它的积压应有单独上限，不能占满所有请求的共享输出缓冲。可以先合并连续文本块；如果字节数或等待时间超过服务上限，就结束或取消这条请求，并把原因记入 trace。

## 54.11 timeout 和 cancel

中心思想：取消是跨组件的生命周期事件，不是删掉某个字典条目就结束。它可能发生在 tokenization、等待 admission、engine running、GPU step 在途、detokenization 或网络发送期间。

## 54.12 admission control

中心思想：Admission control 要在工作进入昂贵阶段前回答：系统能否在服务目标内接下这条请求？检查内容可以包括：

## 54.13 状态所有权

中心思想：不要把“只有 engine core 能改状态”推广到整个系统。每个组件应拥有自己的状态域，并通过事件和消息交接。

## 54.14 线程、进程还是 asyncio

中心思想：选择并发工具时，先定位工作属于网络等待、CPU 计算还是 GPU 调度，再选隔离方式。

### 54.14.1 asyncio

中心思想：Asyncio 适合大量网络连接、超时管理和流式写入。它不会把同步 CPU 函数自动变成非阻塞工作：若 event loop 里直接执行很长的 Python tokenization，其他协程仍要等它结束。

### 54.14.2 线程

中心思想：线程适合共享内存、阻塞 I/O 或会释放 GIL 的原生扩展工作。线程池接入简单，但共享状态需要同步；若 Python CPU 任务受 GIL 限制，增加线程不一定提高吞吐。

### 54.14.3 进程

中心思想：进程可隔离 worker，也能让纯 Python CPU 工作并行执行；代价包括启动、内存复制或共享、序列化、IPC 和故障恢复。若消息很大或跨进程频率很高，这些代价可能抵消计算收益。

### 54.14.4 实用组合

中心思想：常见教学起点是：async API 处理连接；tokenizer worker pool 处理输入；engine core 独占调度和 KV 状态；output worker 负责解码与流式传输。

## 54.15 异步架构下的指标

中心思想：拆分后，指标应回答积压发生在哪里、请求在哪里花时间、取消之后多久释放资源。用单调时钟记录阶段时长，并通过 request ID 和 trace ID 关联。

### 54.15.1 队列指标

中心思想：对每个队列记录当前长度、高水位、排队时长、生产者等待、超时、拒绝和丢弃计数。队列长度是某个时刻的数量，队列等待是请求经历的时间，两者应一起看。

### 54.15.2 组件耗时

中心思想：至少区分参数校验、tokenization、engine admission 等待、scheduler、GPU forward、detokenization 和 stream send。

### 54.15.3 cancel 和 timeout

中心思想：按原因统计客户端断开、入队超时、整体超时、慢消费者取消和 admission reject。还要观察从取消信号发出到 engine 停止推进、资源安全释放及输出通道关闭分别花了多久。

## 54.16 异步拆分后的 benchmark 对比

中心思想：异步化可能减少某些等待，也可能加入队列、IPC 和调度开销。对比前先提出一个能验证的假设，例如：“detokenization 和 stream send 占用了 engine 主线程；将它们移出之后，GPU step 空档会减少，而且慢客户端不会拖累其他请求。

## 54.17 常见 bug

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 54.18 面试高频问题

中心思想：**问：为什么 serving engine 要从同步 loop 拆成异步架构？**

## 54.19 标准回答模板

中心思想：面试官问“生产级 LLM serving runtime 为什么要异步化”时，可以这样回答：

## 54.20 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 54.21 本章总结

中心思想：异步 serving 的重点是**让可独立推进的工作不互相阻塞，同时为共享状态和失败事件设清楚边界**。

## 54.22 研究证据记录

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
