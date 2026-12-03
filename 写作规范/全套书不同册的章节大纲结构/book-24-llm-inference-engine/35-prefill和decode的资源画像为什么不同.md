# 第 35 章 Prefill 和 Decode 的资源画像为什么不同

## 中心思想与范围

本章比较 prefill 与 decode 的计算、访存和批处理画像，解释输入/输出长度、KV cache 与 scheduler 资源竞争如何影响 TTFT、TPOT 和吞吐，并为 chunked prefill 与 PD 分离建立机制基础。

## 结构与知识范围

### 35.0 本讲范围与资料

本节界定本章的学习范围与责任边界：比较 prefill 与 decode 的计算、访存和批处理画像，解释输入/输出长度、KV cache 与 scheduler 资源竞争如何影响 TTFT、TPOT 和吞吐，并为 chunked prefill 与 PD 分离建立机制基础。

### 35.1 本章目标

本节列出本章的可检验目标，涵盖：Prefill 和 Decode 在输入、输出和执行频率上的差异；为什么 Prefill 更偏大计算，Decode 更偏 KV cache 读取和调度；TTFT、TPOT 分别由哪些阶段主导；为什么长 Prefill 会干扰 Decode streaming；为什么 Decode-first 会导致 Prefill 饥饿。

### 35.2 再看一次生成生命周期

Decode 是“长”的：每次处理少量 token，但重复很多轮。

### 35.3 Prefill 的执行画像

模型要计算这些 token 的 hidden states，并为每层 attention 写入 KV cache。

### 35.4 Decode 的执行画像

Decode 阶段每轮通常只输入上一步生成的 token。

### 35.5 Prefill/Decode 的资源差异假设

本节把 prefill 与 decode 的资源差异作为需按 workload 和硬件检验的工程假设，区分计算、访存、批量形态及状态传输，避免把论文画像写成所有模型的固定结论。

### 35.6 TTFT 为什么主要看 Prefill

其中 prefill time 经常是大头，尤其是长 prompt 场景。

### 35.7 TPOT 为什么主要看 Decode

TPOT 是 time per output token。

### 35.8 长 Prefill 如何干扰 Decode

如果 scheduler 把这个长 prefill 一次性放进 GPU 执行，那么 decode 请求可能长时间得不到调度。

### 35.9 Decode-first 为什么也有问题

为了保护 streaming，很多 scheduler 会偏向 decode。

### 35.10 GPU 利用率视角

这对 kernel、batch shape、CUDA graph、attention backend 都不友好。

### 35.11 KV cache 视角

这导致 Decode 对 KV layout、memory bandwidth 和 cache locality 更敏感。

### 35.12 Batch shape 视角

Prefill batch 和 Decode batch 的 shape 也不同。

### 35.13 Latency SLO 视角

在线系统通常同时有 TTFT SLO 和 TPOT SLO。

### 35.14 成本视角

如果 decode workload 在一张适合大矩阵计算的 GPU 上小 batch 跑，GPU 可能利用率不高。

### 35.15 输入输出比例决定压力

不同业务的 prefill/decode 压力不同。

### 35.16 三类典型 workload

更偏 decode 压力，TPOT、speculative decoding 和 decode pool 重要。

### 35.17 为什么 chunked prefill 还不够

Chunked prefill 可以缓解长 prefill 阻塞 decode。

### 35.18 PD 分离的基本动机

现在可以概括 PD 分离的动机 需要关注：资源倾向不同；延迟指标不同；batch shape 不同；调度目标不同。

### 35.19 PD 分离不是免费午餐

最大问题是 KV cache 如何从 Prefill worker 到 Decode worker。

### 35.20 什么时候不需要 PD 分离

并不是所有系统都需要 PD 分离 需要关注：流量规模小；请求长度短；P/D 干扰不明显；单机 continuous batching 已经满足 SLO。

### 35.21 观测指标

要判断是否需要 PD 分离，先看指标 需要关注：prefill latency；input tokens/s；scheduled prefill tokens；prefill queue time。

### 35.22 面试官会怎么问

回答要点：Prefill 一次处理大量 prompt tokens，更偏大矩阵计算和 KV 写入，影响 TTFT；Decode 每轮每请求通常一个 token，反复读取历史 KV，调度频繁，更影响 TPOT 和 streaming。

### 35.23 标准回答模板

本节梳理“为什么要做 PD 分离”的回答范围，聚焦比较 prefill 与 decode 的计算、访存和批处理画像，解释输入/输出长度、KV cache 与 scheduler 资源竞争如何影响 TTFT、TPOT 和吞吐，并为 chunked prefill 与 PD 分离建立机制基础。

### 35.24 小练习

本节围绕“Prefill 和 Decode 的资源画像为什么不同”安排架构或状态图、机制解释、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 35.25 本章总结

Prefill 更像大块输入计算，影响 TTFT；Decode 更像长时间逐 token 服务，影响 TPOT 和 streaming。二者混合调度会天然产生冲突：prefill 过多会卡 decode，decode-first 又会让 prefill 饥饿。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-pd-disaggregation-evidence-2026-12-02.md)。
