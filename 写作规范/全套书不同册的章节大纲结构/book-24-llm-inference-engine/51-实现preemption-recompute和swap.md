# 第 51 章 实现 preemption、recompute 和 swap

## 中心思想与范围

本章围绕 KV block 压力实现 preemption、recompute 与 swap 的状态机，比较暂停请求、重算已处理 token 和搬移 KV 状态的资源/延迟代价，并说明恢复、失败和公平性边界。

## 结构与知识范围

### 51.0 本讲范围与资料

本章聚焦教学版 paged KV cache 在 KV block 压力下的 preemption、recompute 和 swap 状态机。

### 51.1 本章目标

本节列出本章的可检验目标，涵盖：preemption 在推理框架里解决什么问题；preemption、eviction、abort、backpressure 的区别；recompute 和 swap 两种策略的核心差异；为什么 vLLM-like engine 通常更偏向 recompute；scheduler 在什么时机触发 preemption。

### 51.2 preemption 解决的不是算力问题

假设 block pool 里一共有 1000 个 blocks。

### 51.3 四个概念不要混

prefix cache 的 eviction 只应该动没有 active request 引用的 cached blocks。

### 51.4 preemption 的两种策略

被 preempt 的 request 要让出 GPU KV。

### 51.5 为什么通常优先讲 recompute

这会浪费计算，但避免了 CPU KV 存储、异步拷贝、pin memory、带宽竞争和 swap 状态一致性问题。

### 51.6 swap 为什么更复杂

所以 swap 不是“把 tensor `.cpu()` 一下”这么简单。

### 51.7 request 状态机

第 48 章的 continuous batching 已经有 waiting 和 running。

### 51.8 recompute preemption 的最小实现

如果这个 request 命中过 prefix cache，释放时要注意 ref count。

### 51.9 recompute 恢复流程

被 preempt 的 request 不应该回到队尾当成全新请求，也不应该立刻无条件插队。

### 51.10 为什么 output tokens 也要重算

然后直接 decode Y3，模型看不到 Y0/Y1/Y2 的 KV。

### 51.11 scheduler 什么时候触发 preemption

第一个触发点：接纳 waiting 请求前，发现 KV blocks 不够。

### 51.12 victim 选择策略

低优先级、preempt 次数少、上下文短的请求更容易被选中。

### 51.13 preempt 多少个请求

如果 victim 的某些 blocks 是 cached blocks，释放 active ref 后它们可能仍然被 prefix cache 持有。

### 51.14 preemption 和 prefix cache 的关系

cached blocks 没有 active request 使用时，仍然可能留在 block pool 中。

### 51.15 preemption 和 chunked prefill 的关系

这让系统有机会在 iteration boundary 上重新观察 free blocks、finished requests 和 waiting queue。

### 51.16 swap 的最小数据结构

GPU block table 和 CPU block table 都是逻辑 block index 到物理 block id 的映射。

### 51.17 swap out 流程

它会考虑异步 copy、stream、pinned memory 和批量拷贝。

### 51.18 swap in 流程

swap in 成功后，request 可以继续 decode。

### 51.19 swap 的一致性问题

BatchBuilder 后续生成 attention metadata 时，必须用新的 `request.block_table`。

### 51.20 recompute 和 swap 如何选择

swap 可能把瓶颈从 GPU memory 转移到 CPU memory 和总线带宽。

### 51.21 对延迟指标的影响

所以 preemption 指标必须和 TTFT、TPOT、E2E latency 一起看。

### 51.22 需要记录哪些日志

本节通过对照表梳理“需要记录哪些日志”，围绕字段、含义等维度分析机制差异和适用条件。

### 51.23 需要暴露哪些指标

本节通过对照表梳理“需要暴露哪些指标”，围绕指标、含义等维度分析机制差异和适用条件。

### 51.24 压测场景一：突发长 prompt

这个场景用来验证 scheduler 在长 prompt 冲击下是否能保持服务不崩。

### 51.25 压测场景二：长输出 decode 压力

这个场景里 KV cache 压力不是一次性来自 prefill，而是 decode 逐步增长。

### 51.26 压测场景三：prefix cache 占满 blocks

这个场景用来验证 prefix cache eviction 和 preemption 的优先级关系。

### 51.27 常见 bug

bug 一：preempt 后丢失 output tokens。

### 51.28 面试高频问题

回答要点：当 KV cache 空间不足以继续服务当前调度集合时，engine 可以 preempt 一部分 running 请求，释放它们占用的 GPU KV，后续再通过 recompute 或 swap 恢复。它是避免 OOM 的鲁棒性机制，不是性能优化。

### 51.29 标准回答模板

本节梳理“KV cache 不够时 serving engine 怎么办”的回答范围，聚焦围绕 KV block 压力实现 preemption、recompute 与 swap 的状态机，比较暂停请求、重算已处理 token 和搬移 KV 状态的资源/延迟代价，并说明恢复、失败和公平性边界。

### 51.30 小练习

本节围绕“实现 preemption、recompute 和 swap”安排教学实现、负载与指标实验、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 51.31 本章总结

最小教学版建议先实现 recompute：preempt 时释放 request 的 GPU KV blocks，保留 prompt tokens、output tokens 和采样状态；恢复时重新 prefill `prompt + output` 重建 KV。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-distributed-engine-upgrade-evidence-2026-12-02.md)。
