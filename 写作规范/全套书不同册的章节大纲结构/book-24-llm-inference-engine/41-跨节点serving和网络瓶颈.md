# 第 41 章 跨节点 Serving 和网络瓶颈

## 中心思想与范围

本章分析跨节点 serving 中张量/流水/数据并行与 KV transfer 如何穿越互联网络，区分带宽、延迟、collective 和拓扑开销，说明网络进入关键路径的条件、瓶颈诊断及架构代价。

## 结构与知识范围

### 41.0 本讲范围与资料

本节界定本章的学习范围与责任边界：分析跨节点 serving 中张量/流水/数据并行与 KV transfer 如何穿越互联网络，区分带宽、延迟、collective 和拓扑开销，说明网络进入关键路径的条件、瓶颈诊断及架构代价。

### 41.1 本章目标

本节列出本章的可检验目标，涵盖：跨节点 serving 为什么比单机多卡复杂得多；TP、PP、DP、PD 分离在跨节点时分别产生什么网络通信；为什么 TP 通常不适合跨低速网络；KV transfer、remote KV cache 和 prefix sharing 如何受网络影响；带宽、延迟、拥塞、拓扑距离如何影响 TTFT、TPOT 和吞吐。

### 41.2 跨节点 Serving 到底跨了什么

所以不能笼统说“跨节点慢”。要问清楚：跨节点的是请求、激活、KV、权重分片通信，还是控制面 metadata。

### 41.3 网络为什么会进入关键路径

只影响 TTFT 的网络开销，有时还能接受。影响每个 decode step 的网络开销，通常更危险。

### 41.4 带宽和延迟不是一回事

即使每次传的数据不大，如果通信频率极高，延迟也会累积成 TPOT。

### 41.5 常见互联层级

跨节点 serving 通常要尽量把高频同步通信限制在高速互联范围内。

### 41.6 Data Parallel 跨节点

Serving 中的 Data Parallel 通常是多个独立 replica。

### 41.7 Tensor Parallel 跨节点

前者把高频 TP 通信留在节点内，只让 pipeline stage 跨节点传 hidden states。后者每层都可能跨节点 collective，TPOT 更容易变差。

### 41.8 Pipeline Parallel 跨节点

PP 的跨节点通信频率通常低于 TP，因为它不是每层都 collective，而是在 stage 边界传 activation。

### 41.9 TP + PP 组合

大模型 serving 常见组合是节点内 TP、节点间 PP。

### 41.10 PD 分离跨节点

如果网络很差，跨节点 PD 可能把原来的 compute interference 变成 network interference。

### 41.11 KV Transfer 的网络成本

KV transfer 的数据量与 prompt length、层数、KV heads、head dim、dtype 和 TP 切分有关。

### 41.12 Remote KV Cache 的网络成本

Remote KV Cache 和 PD KV transfer 很像，但访问模式可能不同。

### 41.13 Router 也会制造网络瓶颈

这就是 topology-aware routing 和 KV-aware routing。

### 41.14 拓扑距离

同样是“远端”，距离可能完全不同 需要关注：TP collective：尽量同机；PP activation：尽量同 rack 或高性能 fabric；PD KV transfer：最好 topology-aware 配对；remote KV cache：尽量按 locality 分片或复制。

### 41.15 拥塞和尾延迟

LLM serving 很怕 tail latency。

### 41.16 Control Plane 和 Data Plane

设计上要避免控制面阻塞数据面，也要避免数据面拥塞导致控制面心跳误判。

### 41.17 Streaming 输出路径

如果 streaming channel 和大对象 transfer 共用同一拥塞路径，也可能出现用户看到 token 断断续续的问题。

### 41.18 跨节点 Batch 和负载均衡

Continuous batching 在单机内已经复杂，跨节点后更复杂。

### 41.19 Admission Control

跨节点系统更需要 admission control 需要关注：同时进行的 KV transfer 数；每个 worker 的 pending transfer bytes；每个租户的长 prompt 并发；remote cache read/write QPS。

### 41.20 Backpressure

Backpressure 是下游压力向上游传递 需要关注：网络排队；CPU staging buffer 堆积；GPU blocks 预留失败；请求超时。

### 41.21 故障模式

不要让半完成的 KV 长期占用 cache，也不要让 metadata 指向不存在的数据。

### 41.22 观测指标

关键是把延迟拆到阶段，否则只看总 latency 不知道瓶颈在哪。

### 41.23 如何定位网络瓶颈

第一步，看是 TTFT 还是 TPOT 变差。

### 41.24 部署策略

本节围绕“部署策略”梳理：能用 DP 扩吞吐时，优先用 DP；单节点能放下模型时，尽量避免跨节点模型并行；需要 TP 时，优先把 TP 限制在单节点高速互联内。

### 41.25 调优思路

调优跨节点 serving，不要一上来改复杂架构 需要关注：单机单卡；单机多卡 TP；多 replica DP；节点内 TP + 节点间 PP。

### 41.26 常见坑

Serving 对尾延迟敏感，p99 transfer 或 p99 collective 会直接影响用户体验。

### 41.27 面试官会怎么问

回答要点：TP 每层都可能有 all-reduce/all-gather/reduce-scatter，decode 每个 token 都要经过所有层。如果跨节点，通信频率高、延迟累积，会直接影响 TPOT。

### 41.28 标准回答模板

本节梳理“如何设计跨节点 LLM serving”的回答范围，聚焦分析跨节点 serving 中张量/流水/数据并行与 KV transfer 如何穿越互联网络，区分带宽、延迟、collective 和拓扑开销，说明网络进入关键路径的条件、瓶颈诊断及架构代价。

### 41.29 小练习

本节围绕“跨节点 Serving 和网络瓶颈”安排架构或状态图、机制解释、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 41.30 本章总结

跨节点 serving 的核心问题是通信模式。DP 主要跨节点分流请求，通信最少；TP 是高频 collective，通常应限制在单节点高速互联内；PP 跨节点传 activation，适合模型单节点放不下的场景；PD 分离跨节点的关键瓶颈是 KV transfer；remote KV cache 则要比较 fetch 成本和 recompute 成本。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-pd-disaggregation-evidence-2026-12-02.md)。
