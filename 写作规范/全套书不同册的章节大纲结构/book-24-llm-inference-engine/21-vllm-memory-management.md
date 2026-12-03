# 第 21 章 vLLM memory management

## 中心思想与范围

本章梳理 vLLM serving 的显存构成和 KV cache 管理链，围绕 block pool、block size、prefix cache、eviction、admission 与 preemption，说明可用 KV 容量如何限制并发以及不同策略的成本。

## 结构与知识范围

### 21.0 本讲范围与资料

本节界定本章的学习范围与责任边界：梳理 vLLM serving 的显存构成和 KV cache 管理链，围绕 block pool、block size、prefix cache、eviction、admission 与 preemption，说明可用 KV 容量如何限制并发以及不同策略的成本。

### 21.1 本章目标

本节列出本章的可检验目标，涵盖：LLM serving 中 GPU memory 主要被哪些部分占用；为什么 KV Cache 是 memory management 的核心难点；vLLM 如何用 block pool、free queue、block table、ref count 管理 KV Cache；Prefix caching、LRU eviction、preemption、recompute 和 offload 分别解决什么问题；gpu_memory_utilization、max_num_seqs、max_num_batched_tokens 这类参数如何影响显存和性能。

### 21.2 LLM serving 的显存都花在哪里

一个请求越长，占用 KV Cache 越多；并发越高，同时驻留的 KV Cache 越多；输出越长，decode 过程中还会继续追加 KV Cache。

### 21.3 KV Cache 为什么是核心难点

每个 token 在每层 attention 中都要保存 key 和 value。层数越多、hidden size 越大、上下文越长，KV Cache 越大。

### 21.4 从连续 cache 到 block pool

传统思路可能是给每个请求预留一段连续 KV Cache。

### 21.5 Block pool 的基本数据结构

vLLM prefix caching 文档中特别强调，block 对象通常在初始化时一次性创建，避免运行时频繁创建 Python 对象；free queue 可以用 block 内部的双向链表指针维护，便于 O(1) 移动和淘汰。

### 21.6 Page size 和 block size

如果模型是 GQA 或 MQA，KV heads 少于 query heads，`kv_hidden_size` 会下降，KV Cache 显存也会下降。

### 21.7 Prefix cache 如何嵌入 memory management

一个 block hash 不只依赖本 block 的 tokens，还依赖前面 prefix 的 hash。

### 21.8 Free queue 和 LRU eviction

如果某些 blocks 是 full blocks，并且有 hash，它们可以留在 prefix cache 中，供后续请求复用。

### 21.9 Ref count 和共享 blocks

没有 ref count，就可能出现 request A 结束释放了 block，但 request B 还在读这个 block，导致 attention 读到被覆盖的数据。

### 21.10 Preemption 和 recompute

vLLM 优化文档中提到，V1 默认 preemption mode 更偏向 recompute，而不是 swap，因为在对应架构下 recompute 的开销可能更低。

### 21.11 Swap、offload 和多级 KV Cache

更广义的 memory management 不只看 GPU。

### 21.12 Chunked prefill 和 memory budget

如果 prompt 长度是 16000，block size 是 16，就需要约 1000 个 blocks。

### 21.13 参数如何影响 memory management

`gpu_memory_utilization`：控制 vLLM 可以用多少 GPU memory 预分配 cache 或相关资源。

### 21.14 Hybrid KV Cache Manager：为什么混合模型更复杂

如果仍然按“所有层、所有 token、同一种 block 规则”分配，会浪费大量显存，或者无法表达不同层的 cache 需求。

### 21.15 Memory metrics 应该看什么

如果 GPU utilization 不高，但 TTFT 很差，可能是 waiting queue 被 KV block 不足卡住。

### 21.16 常见 OOM 和性能问题

处理思路：降低 `max_num_seqs`，降低 `max_num_batched_tokens`，启用或调优 chunked prefill，增加 tensor parallel 或提高可用 KV cache 预算。

### 21.17 面试官会怎么问

回答要点：把 KV Cache 切成固定大小 blocks，维护 block pool、free queue、request block table、ref count 和 prefix cache hash map。请求逻辑上连续，物理上可以不连续。

### 21.18 标准回答模板

本节梳理“vLLM 是怎么做 memory management 的”的回答范围，聚焦梳理 vLLM serving 的显存构成和 KV cache 管理链，围绕 block pool、block size、prefix cache、eviction、admission 与 preemption，说明可用 KV 容量如何限制并发以及不同策略的成本。

### 21.19 小练习

本节围绕“vLLM memory management”安排场景推演、架构或状态图、机制解释、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 21.20 本章总结

PagedAttention 让请求的逻辑 KV Cache 可以映射到非连续 physical blocks；KV Cache Manager 负责 block pool、free queue、ref count、request block table、prefix cache 和 eviction；scheduler 基于 token budget 和 block budget 做调度，避免显存不可控增长。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-vllm-scheduler-kv-evidence-2026-12-02.md)。
