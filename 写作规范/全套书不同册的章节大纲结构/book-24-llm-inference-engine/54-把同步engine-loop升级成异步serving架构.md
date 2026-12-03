# 第 54 章 把同步 engine loop 升级成异步 serving 架构

## 中心思想与范围

本章把同步 engine loop 拆成 API server、tokenizer worker、scheduler/engine core 与输出通道等异步职责，分析队列、取消传播、背压、异常处理和状态所有权，强调 async 语法本身不等于异步架构。

## 结构与知识范围

### 54.0 本讲范围与资料

本节界定本章的学习范围与责任边界：把同步 engine loop 拆成 API server、tokenizer worker、scheduler/engine core 与输出通道等异步职责，分析队列、取消传播、背压、异常处理和状态所有权，强调 async 语法本身不等于异步架构。

### 54.1 本章目标

本节列出本章的可检验目标，涵盖：同步 engine loop 为什么适合教学但不适合高并发 serving；serving engine 里哪些工作应该异步化；API server、tokenizer、engine、output worker 之间如何通过队列连接；request 生命周期如何跨异步组件流转；streaming 输出如何避免阻塞 GPU 调度。

### 54.2 同步 loop 的隐藏问题

但真正需要卡住 GPU 调度的，也许只有 schedule、build batch、GPU forward、sample 和核心状态更新。

### 54.3 哪些工作应该从主循环拆出去

一个 LLM serving 请求大致经历这些阶段 需要关注：HTTP/gRPC 接入；鉴权、参数校验、限流；prompt tokenization；admission control。

### 54.4 最小异步架构

不要把复杂的 engine 内部对象直接暴露给 API server。

### 54.5 API server 的职责

否则 engine 会继续为已经没人接收的请求生成 token。

### 54.6 Tokenizer worker

真实系统里 tokenizer worker 可以是线程池，也可以是独立进程。

### 54.7 Engine core loop

engine core loop 仍然保持 iteration-level scheduling。

### 54.8 OutputProcessor 不应该直接写网络

HTTP stream 可能被 backpressure 卡住。

### 54.9 Detokenizer 和 stream worker

detokenizer worker 从 output queue 读取 token id，转成 text，再写给对应 client。

### 54.10 backpressure

本节为 tokenizer、engine 输入/输出和客户端 stream queue 设定容量边界，并比较队列满时的等待、超时、拒绝或取消策略。

#### 54.10.1 tokenizer_queue 满

说明入口请求超过 CPU tokenization 能力。

#### 54.10.2 engine_input_queue 满

说明 tokenizer 已经生成了很多请求，但 engine 接不动。

#### 54.10.3 engine_output_queue 满

说明 engine 生成 token 的速度超过输出侧消费能力。

#### 54.10.4 client stream queue 满

本节说明客户端消费慢时 stream queue 如何积压，并比较有界排队、超时、丢弃或取消请求等背压处理。

### 54.11 timeout 和 cancel

cancel 不是简单地从某个 dict 里删掉 request。

### 54.12 admission control

异步架构需要 admission control 需要关注：tokenizer_queue 长度；engine_input_queue 长度；waiting queue 长度；running queue 长度。

### 54.13 状态所有权

API server 不应该直接改 request status。

### 54.14 线程、进程还是 asyncio

本节比较 asyncio、线程和进程处理网络 I/O、共享状态与 CPU 密集工作的适用条件，并权衡 event loop 阻塞、线程同步和 IPC 成本。

#### 54.14.1 asyncio

本节说明 asyncio 适合管理大量网络连接和流式 I/O；CPU 密集工作若阻塞 event loop，应交给线程或进程执行。

#### 54.14.2 线程

本节讨论线程用于可释放 GIL 的 tokenizer、detokenization 和轻量共享内存工作时的收益，并指出共享状态的同步要求。

#### 54.14.3 进程

本节说明进程可隔离 worker 并并行处理 CPU 密集任务，同时要把序列化、IPC 和资源管理成本纳入设计。

#### 54.14.4 实用组合

不要为了“全 async”把 GPU engine loop 写得过于复杂。

### 54.15 异步架构下的指标

本节按队列长度/阻塞/丢弃和各组件耗时观察异步链路，结合 cancel 与 timeout 判断积压位置及延迟来源。

#### 54.15.1 队列指标

本节用各阶段队列长度、阻塞、超时和丢弃计数定位背压发生的位置，区分 tokenizer、engine 与客户端输出通道的积压。

#### 54.15.2 组件耗时

本节按请求校验、tokenization、engine 等待、调度、GPU forward、detokenization 和 stream send 分段计时，以区分 CPU、GPU 与网络瓶颈。

#### 54.15.3 cancel 和 timeout

如果 admission_reject_total 上升，但 p99 延迟稳定，说明限流可能在保护系统。

### 54.16 异步拆分后的 benchmark 对比

说明异步队列或 tokenizer worker 成了新瓶颈。

### 54.17 常见 bug

bug 一：output queue 满导致 engine loop 阻塞。

### 54.18 面试高频问题

回答要点：同步 loop 适合教学，但高并发下 tokenization、detokenization、网络发送、日志和 metrics 都可能阻塞 GPU 主循环。生产系统需要把 API server、tokenizer、engine core、output worker 拆开，让 GPU loop 只等待必须等待的调度、batch 构造、forward、sampling 和状态更新。

### 54.19 标准回答模板

本节梳理“生产级 LLM serving runtime 为什么要异步化”的回答范围，聚焦把同步 engine loop 拆成 API server、tokenizer worker、scheduler/engine core 与输出通道等异步职责，分析队列、取消传播、背压、异常处理和状态所有权，强调 async 语法本身不等于异步架构。

### 54.20 小练习

本节围绕“把同步 engine loop 升级成异步 serving 架构”安排教学实现、负载与指标实验等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 54.21 本章总结

tokenization、detokenization、网络 streaming、日志、metrics、慢 client、cancel 和 timeout 都会影响整体性能和稳定性。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-distributed-engine-upgrade-evidence-2026-12-02.md)。
