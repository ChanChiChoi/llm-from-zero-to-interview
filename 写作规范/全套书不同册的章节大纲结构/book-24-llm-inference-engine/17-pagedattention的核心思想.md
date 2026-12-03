# 第 17 章 PagedAttention 的核心思想

## 中心思想与范围

本章从连续 KV 缓冲区的浪费出发解释 PagedAttention 的逻辑块、物理块、block table 与按需分配，用请求增长和共享前缀说明分页映射如何减少碎片并支持动态管理，同时指出其适用边界。

## 结构与知识范围

### 17.0 本讲范围与资料

本节界定本章的学习范围与责任边界：从连续 KV 缓冲区的浪费出发解释 PagedAttention 的逻辑块、物理块、block table 与按需分配，用请求增长和共享前缀说明分页映射如何减少碎片并支持动态管理，同时指出其适用边界。

### 17.1 问题从 KV Cache 开始

如果一个请求上下文很长，它需要大量 cache。如果很多请求同时运行，总 cache 占用会非常大。

### 17.2 连续 KV Cache 的浪费

假设每个请求都预留最大长度 4096 token 的 KV Cache。

### 17.3 操作系统分页的直觉

操作系统不会要求一个进程的虚拟内存全部连续映射到物理内存。

### 17.4 逻辑块和物理块

PagedAttention 把一个请求的 KV Cache 按 token 维度切成固定大小的逻辑块。

### 17.5 Block Table

当 attention 需要读取历史 token 的 KV 时，它先根据 token 位置找到逻辑 block，再通过 block table 找到物理 block。

### 17.6 一个具体例子

请求 A 和 B 的物理块交错分布，但对每个请求来说，逻辑 token 序列仍然是连续的。

### 17.7 PagedAttention 如何减少浪费

物理 block 固定大小，可以从全局 free list 里复用。请求结束后，释放它占用的 blocks，其他请求可以继续使用。

### 17.8 Block Size 的 trade-off

所以 block size 是性能和显存利用率之间的 trade-off。

### 17.9 Attention 如何读取分页 KV

普通 attention 可能假设 KV Cache 是连续张量。

### 17.10 与 `past_key_values` 的区别

第 9 章的最小 KV Cache 使用 `past_key_values`。

### 17.11 与 continuous batching 的关系

PagedAttention 通过 block table 和 block manager，让请求的 cache 独立管理，batch 只是每一轮执行时的临时组织方式。

### 17.12 Prefix Sharing 的基础

prefix caching 后面会单独讲，本章只需要知道：block-based cache 管理让共享更自然。

### 17.13 PagedAttention 不是免费午餐

工程上没有纯收益设计。vLLM 的价值在于这些复杂度换来了高并发场景下更好的显存利用和调度能力。

### 17.14 一个面试级类比

传统 KV Cache 像给每个请求分配一整段连续内存。请求长度不确定时，要么预留太多浪费，要么动态扩容导致碎片。

### 17.14A vAttention：PagedAttention 不是唯一的 KV 管理路线

PagedAttention 是理解 LLM serving memory manager 的核心入口，但它不是唯一可能路线。

### 17.15 常见误区

误区一：PagedAttention 只是更快的 attention。

### 17.16 面试追问

本节集中追问“PagedAttention 的核心思想是什么”、“为什么连续 KV Cache 管理会浪费显存”、“logical block、physical block、block table 分别是什么”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 17.17 小练习

本节围绕“PagedAttention 的核心思想”安排场景推演、架构或状态图、机制解释、机制推理等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 17.18 本章小结

PagedAttention 借鉴操作系统分页，把请求的逻辑 KV Cache 切成固定大小的 logical blocks，并映射到 GPU 上的 physical KV blocks。Block table 负责逻辑到物理的映射。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-vllm-scheduler-kv-evidence-2026-12-02.md)。
