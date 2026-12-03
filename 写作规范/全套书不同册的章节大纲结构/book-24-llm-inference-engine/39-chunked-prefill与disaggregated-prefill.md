# 第 39 章 Chunked Prefill 与 Disaggregated Prefill

## 中心思想与范围

本章区分单引擎内的 chunked prefill 与跨引擎的 disaggregated prefill，说明长 prompt 分块怎样与 decode 调度交错以限制阻塞，并分析 chunk size、KV 传输和 ITL/TTFT 的条件化影响。

## 结构与知识范围

### 39.0 本讲范围与资料

本节界定本章的学习范围与责任边界：区分单引擎内的 chunked prefill 与跨引擎的 disaggregated prefill，说明长 prompt 分块怎样与 decode 调度交错以限制阻塞，并分析 chunk size、KV 传输和 ITL/TTFT 的条件化影响。

### 39.1 本章目标

本节列出本章的可检验目标，涵盖：为什么长 prompt prefill 会成为 serving 瓶颈；Chunked Prefill 解决什么问题；Chunked Prefill 和普通 prefill 的区别；Disaggregated Prefill 和 PD 分离是什么关系；Chunked Prefill 如何影响 TTFT、TPOT 和吞吐。

### 39.2 长 Prompt Prefill 的问题

这就是前面章节说过的 prefill interruption。

### 39.3 为什么不能总是一次性 Prefill

一次性 prefill 的流程很简单 需要关注：实现简单；KV 生成一次完成；状态机简单；没有 chunk 边界管理。

### 39.4 什么是 Chunked Prefill

Chunked Prefill 指的是把一个长 prompt 拆成多个 token chunk，分多次 prefill 执行。

### 39.5 Chunked Prefill 的直觉

可以把长 prompt prefill 想成一个很大的任务。

### 39.6 Chunked Prefill 解决什么问题

第一，降低 prefill 对 decode 的长时间阻塞。

### 39.7 Chunked Prefill 不解决什么问题

如果系统仍然是 unified engine，P/D 仍然会共享同一组 GPU，只是 prefill interruption 被缓解。

### 39.8 Chunked Prefill 和 Continuous Batching

Continuous batching 的核心是：每个 step 动态组合请求，而不是固定一个 batch 从头跑到尾。

### 39.9 Chunk Size 的影响

Chunk size 是 Chunked Prefill 的核心参数。

### 39.10 Chunked Prefill 对 TTFT 的影响

对一个长 prompt 请求来说，first token 必须等完整 prompt 的 KV 都准备好，才能开始生成。

### 39.11 Chunked Prefill 对 TPOT 的影响

Chunked Prefill 可以让 decode step 更频繁地插入，从而降低 TPOT tail latency。

### 39.12 Chunked Prefill 对吞吐的影响

从吞吐角度看，Chunked Prefill 有两面性。

### 39.13 Chunked Prefill 的状态机

一个支持 Chunked Prefill 的请求，不再只有 `WAITING -> PREFILLING -> DECODING`。

### 39.14 Position 和 Attention Mask

虽然 prompt 被切成多个 chunk，但对模型来说，它必须等价于一次性处理完整 prompt。

### 39.15 KV Block 写入

Chunked Prefill 会逐步写入 KV block。

### 39.16 Chunk 边界和 Block 边界

chunk size 和 KV block size 不一定相同。

### 39.17 Disaggregated Prefill 是什么

它通常指把 prefill 阶段从统一 serving engine 中拆出来，使用独立的 prefill workers 或 prefill pool 来处理输入阶段。

### 39.18 Chunked Prefill vs Disaggregated Prefill

本节通过对照表梳理“Chunked Prefill vs Disaggregated Prefill”，围绕维度、Chunked Prefill、Disaggregated Prefill等维度分析机制差异和适用条件。

### 39.19 三种架构对比

特点：P/D 资源隔离，同时 prefill 内部也有更细粒度调度，但 KV transfer 和状态最复杂。

### 39.20 Chunked Prefill 和 KV Transfer

在 PD 分离中，Chunked Prefill 会影响 KV transfer。

### 39.21 流水化 Prefill 和 Transfer

这样 final chunk 完成后，前面的 KV 可能已经传完。

### 39.22 Decode 能不能提前开始

一个常见问题是：Prompt 还没全部 prefill 完，decode 能不能开始？

### 39.23 Prefill Chunk 的调度优先级

关键是不要让长 prompt 饿死短请求，也不要让长 prompt 自己永远跑不完。

### 39.24 Fairness：短请求和长请求

没有 Chunked Prefill 时，长请求一旦开始 prefill，短请求只能等。

### 39.25 Backpressure

Chunked Prefill 和 PD 分离结合时，backpressure 很重要。

### 39.26 Chunked Prefill 的 Metadata

它会影响 scheduler、KV manager、transfer backend 和 request state machine。

### 39.27 Chunked Prefill 的失败处理

第二，chunk 已 prefill，但 transfer 失败。

### 39.28 Chunked Prefill 和 Prefix Cache

Chunked Prefill 可以和 prefix cache 结合。

### 39.29 Chunked Prefill 和 Speculative Decoding

Chunked Prefill 和 speculative decoding 是两类不同优化。

### 39.30 Chunked Prefill 和 Pipeline Parallel

一个长 prompt chunk 仍然可以通过 pipeline parallel 的多个 stage 执行。

### 39.31 实现 Chunked Prefill 的简化伪代码

真实系统还要处理 KV block、position、attention metadata、prefix cache、优先级、abort 和 transfer。

### 39.32 常见实现坑

Chunked Prefill 常见坑包括 需要关注：position id 从每个 chunk 重新开始；chunk 之间 attention mask 不正确；前面 chunk 的 KV 没有加入后续 chunk 的 context；block table 更新不完整。

### 39.33 什么时候应该使用 Chunked Prefill

适合使用 Chunked Prefill 的场景 需要关注：prompt 长度分布长尾明显；系统中短请求和长请求混合；decode streaming 平滑度要求高；unified engine 中 prefill interruption 明显。

### 39.34 如何调参

调参目标不是单点最优，而是在吞吐、TTFT、TPOT 和公平性之间找到平衡。

### 39.35 面试官会怎么问

回答要点：把长 prompt 的 prefill 按 token chunk 切成多次执行，每个 chunk 仍经过完整模型层。它把一个大 prefill 任务拆成多个可调度单元，缓解长 prefill 阻塞 decode 和短请求的问题。

### 39.36 标准回答模板

本节梳理“Chunked Prefill 和 Disaggregated Prefill 有什么区别”的回答范围，聚焦区分单引擎内的 chunked prefill 与跨引擎的 disaggregated prefill，说明长 prompt 分块怎样与 decode 调度交错以限制阻塞，并分析 chunk size、KV 传输和 ITL/TTFT 的条件化影响。

### 39.37 小练习

本节围绕“Chunked Prefill 与 Disaggregated Prefill”安排架构或状态图、机制解释、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 39.38 本章总结

Chunked Prefill 是把长 prompt prefill 切成多个 token chunk 执行，让 scheduler 可以在 chunk 边界做调度决策。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-pd-disaggregation-evidence-2026-12-02.md)。
