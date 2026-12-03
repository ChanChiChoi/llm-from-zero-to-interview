# 第 29 章 SGLang Scheduler 设计

## 中心思想与范围

本章把 SGLang scheduler 放回 runtime 主循环，沿 waiting/running 状态、prefill/decode 调度、KV 容量和新请求接纳解释每轮决策，并分析优先级、公平性、资源利用与响应延迟的取舍。

## 结构与知识范围

### 29.0 本讲范围与资料

本节界定本章的学习范围与责任边界：把 SGLang scheduler 放回 runtime 主循环，沿 waiting/running 状态、prefill/decode 调度、KV 容量和新请求接纳解释每轮决策，并分析优先级、公平性、资源利用与响应延迟的取舍。

### 29.1 本章目标

本节列出本章的可检验目标，涵盖：SGLang scheduler 和普通 continuous batching scheduler 的共同点；SGLang scheduler 为什么必须理解 RadixAttention 命中长度；waiting、running、prefill、decode、finished 等状态如何变化；token budget、sequence budget、KV budget 分别约束什么；cache-aware scheduling 如何影响 TTFT、吞吐和公平性。

### 29.2 先看 scheduler 在 runtime 中的位置

如果说 model runner 是“执行器”，memory pool 是“显存账本”，RadixAttention 是“prefix cache 索引”，那么 scheduler 就是“调度决策者”。

### 29.3 Scheduler 的输入

这些输入说明 scheduler 不是只看“请求列表”。

### 29.4 Scheduler 的输出

所以 scheduler 输出不是简单的 request ids，而是 execution metadata 的源头。

### 29.5 请求状态机

FINISHED：遇到 EOS、stop、max_new_tokens、grammar 完成或其他正常结束条件。

### 29.6 Engine step：调度的基本节拍

Scheduler 不是只在请求到来时运行一次，而是在每个 engine step 运行。

### 29.7 Prefill 和 decode 为什么要一起调度

因此 scheduler 的核心工作就是在 TTFT、TPOT、吞吐和显存之间做取舍。

### 29.8 最小调度策略

真实 SGLang scheduler 的关键就是把这些因素加进去。

### 29.9 Token budget：本轮最多算多少 token

在 SGLang 中，重点是：prefill tokens 应该按未命中 suffix 计算，而不是总 prompt 长度。

### 29.10 Sequence budget：本轮最多跑多少序列

Sequence budget 控制的是“请求数维度”的复杂度，token budget 控制的是“token 计算量维度”的复杂度。

### 29.11 KV budget：能算不代表放得下

SGLang 因为有 RadixAttention，还要注意：有些 KV cache 虽然没有 active request 引用，但作为 prefix cache 保留在 radix tree 中。

### 29.12 Cache hit length 如何进入调度

然后 scheduler 用 `suffix_len` 估算 prefill cost。

### 29.13 Cache-aware admission

Cache-aware admission 可以提升吞吐和 TTFT，但要小心公平性。如果一直优先 cache hit 请求，cache miss 请求可能长期等待。

### 29.14 Decode-first 策略

很多 serving scheduler 会倾向于先保证 running decode。

### 29.15 Prefill 配额和防饥饿

为了避免 waiting 请求长期得不到 prefill，scheduler 可以给 prefill 留预算。

### 29.16 Chunked prefill

如果一次性 prefill，GPU 可能长时间被这个请求占用，其他 streaming 请求 TPOT 抖动。

### 29.17 Structured output 对调度的影响

Structured output 看起来是 sampler 或 grammar backend 的事，但它也会影响 scheduler。

### 29.18 Frontend program 分支对调度的影响

SGLang 的特殊之处在于，它不只服务独立 chat 请求，还可能执行 frontend language 产生的复杂程序。

### 29.19 Streaming 和 abort

如果 scheduler 长时间不调度某个 running 请求，用户看到的输出会卡顿。

### 29.20 Eviction 和调度的交互

当 KV budget 不够时，scheduler 可能触发 eviction。

### 29.21 Tail latency：p99 为什么难

Scheduler 不只是追求平均吞吐，还要控制 p95/p99。

### 29.22 一个完整调度例子

这就是 cache-aware scheduling 的直觉：prompt 总长度不是唯一成本，未命中 suffix 才是本轮 prefill 的关键成本。

### 29.23 一个简化 scheduler 伪代码

本节围绕“一个简化 scheduler 伪代码”梳理：先清理 finished/aborted；Decode 和 prefill 都要进入同一个 token budget；Waiting 请求先做 RadixAttention match；调度 prefill 看 suffix length，而不是 prompt length。

### 29.24 常见误解

不对。Scheduler 要同时处理 prefill、decode、KV cache、RadixAttention、budget、公平性、abort 和 streaming。

### 29.25 面试官会怎么问

回答要点：都要做 iteration-level scheduling、continuous batching、prefill/decode 平衡、token budget、sequence budget、KV cache 管理和 streaming 请求状态更新。

### 29.26 标准回答模板

本节梳理“SGLang scheduler 怎么设计”的回答范围，聚焦把 SGLang scheduler 放回 runtime 主循环，沿 waiting/running 状态、prefill/decode 调度、KV 容量和新请求接纳解释每轮决策，并分析优先级、公平性、资源利用与响应延迟的取舍。

### 29.27 小练习

本节围绕“SGLang Scheduler 设计”安排架构或状态图、调度或系统设计、机制解释等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 29.28 本章总结

SGLang scheduler 的核心不是“把请求凑成 batch”，而是在每个 engine step 做多目标资源分配。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-sglang-runtime-agent-evidence-2026-12-02.md)。
