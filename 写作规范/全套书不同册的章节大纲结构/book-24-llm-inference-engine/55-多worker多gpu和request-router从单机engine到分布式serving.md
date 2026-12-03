# 第 55 章 多 worker、多 GPU 和 request router：从单机 engine 到分布式 serving

## 中心思想与范围

本章把教学版 serving engine 从单 worker 扩展到多个 worker/GPU 和 request router，说明副本选择、请求路由、负载分布、健康状态、worker 失败与结果汇聚如何影响吞吐、延迟和故障隔离。

## 结构与知识范围

### 55.0 本讲范围与资料

本章聚焦教学版 serving engine 如何从单 worker 扩展到多个 worker、多张 GPU 和 request router。

### 55.1 本章目标

本节列出本章的可检验目标，涵盖：多 worker serving 和单 worker serving 的核心差异；request router 应该根据哪些信息分配请求；为什么不能只用 round-robin；worker load metrics 应该包含哪些指标；KV cache、prefix cache 和 sticky routing 的关系。

### 55.2 为什么需要多个 worker

一个 engine worker 通常绑定一个模型实例。

### 55.3 最小多 worker 架构

router 不应该直接修改 worker 内部 scheduler。

### 55.4 WorkerHandle

router 不需要知道 worker 的所有内部细节。

### 55.5 为什么 round-robin 不够

如果 round-robin 把多个长请求连续打到同一个 worker，这个 worker 的 KV blocks 和 prefill 时间会被打爆。

### 55.6 load-aware routing

load-aware routing 的目标是把请求发给更可能快速完成的 worker。

### 55.7 请求成本估算

但对于 admission control 和 routing，保守估算通常比乐观估算更安全。

### 55.8 least-loaded 也不总是最优

如果前面请求都打到 Worker 0，Worker 0 的 prefix cache 里已经有这段 prompt 的 KV blocks。

### 55.9 sticky routing

sticky routing 指的是相似请求尽量打到同一个 worker。

### 55.10 sticky + load-aware

真实系统会基于 queue size、KV 空间、TTFT、preemption 和错误率做阈值。

### 55.11 多模型和多 adapter 路由

这时 router 可能优先选择已经加载 adapter 的 worker。

### 55.12 Replica parallel 和 tensor parallel

本节比较整模型副本扩展与单请求内 tensor parallel：前者按请求分摊负载，后者拆分模型计算；选择取决于模型尺寸、通信开销和目标吞吐。

#### 55.12.1 Replica parallel

本节比较完整模型副本按请求扩展与副本内 tensor parallel 的切分方式，围绕模型能否单卡容纳、通信开销和请求吞吐选择扩展路径。

#### 55.12.2 Tensor parallel

一个模型被切到多张 GPU 上，一个请求需要多张 GPU 协同完成。

### 55.13 Pipeline parallel 和 expert parallel

更复杂的模型并行还有 pipeline parallel 和 expert parallel。

#### 55.13.1 Pipeline parallel

但在线 decode 场景下，pipeline bubble 和小 batch 会影响效率。

#### 55.13.2 Expert parallel

MoE 模型里，不同 expert 分布在不同 GPU。

### 55.14 worker health check

已经在 unhealthy worker 上执行的请求，要根据语义决定是否重试。

### 55.15 请求重试

对于 LLM generation，请求可能已经向 client stream 了一部分 token。

#### 55.15.1 还没开始输出

如果请求还在 router、input queue 或 prefill 前，没有任何 token 发给 client，可以安全重试到其他 worker。

#### 55.15.2 已经输出 token

如果已经向 client 发送过 token，通常不能透明重试。

#### 55.15.3 deterministic decode

如果 temperature=0，并且模型、版本、随机种子、kernel 行为都完全确定，理论上可以更接近可重试。

### 55.16 worker crash 后如何清理

worker 崩溃时，router 和 API server 要处理三类状态 需要关注：未发送到 worker 的请求；已发送但未输出的请求；已经 streaming 的请求。

### 55.17 分布式状态边界

本节划分 API server 的连接状态、router 的路由状态与 worker 的 engine 状态，说明请求映射、取消和故障恢复需要由哪些组件协作。

#### 55.17.1 API server owns connection state

本节明确 API server 持有客户端连接、流式响应、鉴权配额和断连状态，并将取消信号传给执行请求的 worker。

#### 55.17.2 Router owns routing state

本节把 worker 清单、健康负载快照、请求映射、重试与准入判断归入 router，明确路由状态和连接状态的分工。

#### 55.17.3 Worker owns engine state

router 不应该直接释放 worker 的 KV blocks。

### 55.18 输出路径怎么走

本节比较 worker 直连 API server 与经 router 回传 token 流的输出路径，权衡 router 流量、连接持有位置、延迟和故障处理。

#### 55.18.1 worker 直接回 API server

本节比较 worker 直连 API server 与经 router 回传 token 流的路径，权衡输出延迟、router 带宽和连接状态维护。

#### 55.18.2 worker 输出经过 router

很多系统会让 router 偏控制面，避免所有 token 都经过 router。

### 55.19 全局 admission control

第 54 章讨论的是单 worker admission control。

### 55.20 多 worker benchmark

多 worker benchmark 不能只看总 tokens/s。

### 55.21 常见错误

错误二：router 不看 KV free blocks。

### 55.22 面试高频问题

回答要点：router 负责根据模型能力、worker 健康、负载、KV 空间、延迟、preemption、prefix cache locality 等信息选择 worker。它不应该直接修改 worker 内部 scheduler 或 KV 状态。

### 55.23 标准回答模板

本节梳理“你会怎么设计多 GPU LLM serving 的 request router”的回答范围，聚焦把教学版 serving engine 从单 worker 扩展到多个 worker/GPU 和 request router，说明副本选择、请求路由、负载分布、健康状态、worker 失败与结果汇聚如何影响吞吐、延迟和故障隔离。

### 55.24 小练习

本节围绕“多 worker、多 GPU 和 request router：从单机 engine 到分布式 serving”安排教学实现、负载与指标实验等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 55.25 本章总结

router 要根据 worker 能力、健康状态、负载、KV 空间、延迟、preemption 和 cache locality 做决策。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-distributed-engine-upgrade-evidence-2026-12-02.md)。
