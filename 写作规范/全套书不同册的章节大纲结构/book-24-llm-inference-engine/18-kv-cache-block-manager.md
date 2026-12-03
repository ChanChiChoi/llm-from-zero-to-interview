# 第 18 章 KV Cache Block Manager

## 中心思想与范围

本章围绕 Block Manager 的状态责任设计最小 KV 分配器，说明 sequence 到逻辑/物理 block 的映射、prefill 分配、decode 扩展、释放与容量不足处理如何共同维护 cache 生命周期。

## 结构与知识范围

### 18.0 本讲范围与资料

本节界定本章的学习范围与责任边界：围绕 Block Manager 的状态责任设计最小 KV 分配器，说明 sequence 到逻辑/物理 block 的映射、prefill 分配、decode 扩展、释放与容量不足处理如何共同维护 cache 生命周期。

### 18.1 为什么需要 Block Manager

PagedAttention 需要 physical blocks。

### 18.2 最小 Block Manager 的数据结构

假设 GPU 上一共有 N 个 physical blocks。

### 18.3 Sequence 的 block table

每个请求或 sequence 需要维护自己的 block table。

### 18.4 分配 blocks

这表示：如果 sequence 需要更多 logical blocks，就从 free list 里拿 physical blocks。

### 18.5 Prefill 时如何分配

这比只按请求数限制更准确。因为一个 100 token 请求和一个 8000 token 请求的 cache 需求完全不同。

### 18.6 Decode 时如何扩展

decode 每生成一个新 token，sequence 的 token 数增加 1。

### 18.7 释放 blocks

如果没有 prefix sharing，ref_count 基本就是 1。

### 18.8 block table 和 scheduler 的关系

因此 scheduler 和 block manager 是强耦合的。

### 18.9 block 资源视角下的请求状态

PREFILLING：正在为 prompt 写入 KV block。

### 18.10 block 内部偏移

然后 attention kernel 根据 `physical_block_id` 和 `offset` 找到实际 KV 地址。

### 18.11 Copy-on-write 和 prefix sharing

如果两个请求共享 prefix，它们可以共享前面几个 physical blocks。

### 18.12 Eviction 和 swapping 的直觉

基础 Block Manager 只管理 GPU blocks。

### 18.13 常见 block manager 指标

例如 GPU 显存还没满，但 free blocks 不足，说明 block 池配置或碎片策略可能有问题。

### 18.14 和 MiniEngine 的差距

它让请求的 cache 和 batch 组织解耦：请求持有 block table，scheduler 每轮临时组成 batch，attention kernel 根据 block table 读取 KV。

### 18.15 常见误区

free list 是基础，真实 block manager 还要维护 block table、引用计数、分配策略、释放、共享和指标。

### 18.16 面试追问

本节集中追问“KV Cache Block Manager 负责什么”、“block table 的作用是什么”、“prefill 和 decode 阶段分别如何分配 block”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 18.17 小练习

本节围绕“KV Cache Block Manager”安排教学实现、场景推演、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 18.18 本章小结

PagedAttention 需要 physical KV blocks 和 block table，而 Block Manager 负责管理这些 blocks：分配、扩展、释放、引用计数、共享和资源预算。它把 KV Cache 从普通张量变成可调度资源，是 vLLM 支持高并发、continuous batching 和 prefix caching 的关键基础。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-vllm-scheduler-kv-evidence-2026-12-02.md)。
