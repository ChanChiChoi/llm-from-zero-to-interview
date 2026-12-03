# 第 49 章 从 list KV cache 升级到 paged KV cache

## 中心思想与范围

本章把教学版 list KV cache 升级为 paged KV cache，围绕逻辑/物理 block、block table、增量分配、释放和容量不足重构状态表示，并说明分页抽象带来的管理能力及未覆盖的生产特性。

## 结构与知识范围

### 49.0 本讲范围与资料

本章聚焦把教学版 `list KV cache` 升级成单机、单模型、单进程内的 paged KV cache。

### 49.1 本章目标

本节列出本章的可检验目标，涵盖：教学版 list KV cache 的结构为什么不适合 online serving；paged KV cache 要新增哪些核心数据结构；request 的 block table 如何维护；prefill 和 decode 阶段分别如何分配 KV blocks；BatchBuilder 为什么需要生成 slot mapping 和 block table。

### 49.2 教学版 list KV cache 长什么样

原因不是 Python list 本身，而是它背后的抽象不对。

### 49.3 list KV cache 的核心问题

请求完成后，Python 对象可能被释放，但 GPU 上的 KV buffer 是否立即复用、如何复用、是否产生碎片，都没有明确抽象。

### 49.4 paged KV cache 的升级目标

升级后的目标是：把 KV cache 从 request 私有 list 改成全局 block pool。

### 49.5 最小数据结构

先不要一上来实现 prefix cache、LRU eviction、swap、preemption。

### 49.6 block size 怎么选

最后一个 block 只用了 1 个 token，剩余 15 个 token 位置属于 block 内部碎片。

### 49.7 计算需要多少 blocks

Block manager 最常用的函数是计算 token 数需要多少 blocks。

### 49.8 can_allocate 不是简单看 prompt length

例如本轮只算前 256 个 prompt tokens，就只保证 256 个 token 对应的 blocks 存在。

### 49.9 分配 blocks

分配函数要保证 request 的 block table 至少覆盖目标 token 数。

### 49.10 prefill 阶段如何使用 paged KV

假设一个请求 prompt 长度为 40，block size 为 16。

### 49.11 decode 阶段如何追加 token

如果 `next_pos` 正好落入一个新 logical block，就会分配新 physical block。

### 49.12 token position 到 physical slot

但对 scheduler 和 BatchBuilder 来说，理解到 block 和 offset 已经足够。

### 49.13 slot mapping 是什么

在教学版连续 KV cache 中，模型可能默认第 i 个 input token 的 KV 写到第 i 个位置。

### 49.14 block table 传给谁

slot mapping 用于写当前 token 的 KV。

### 49.15 BatchBuilder 的改造

真实系统里 prefill chunk、decode、prefix cache、causal mask、attention backend 对 seq len 的定义可能不同。

### 49.16 Scheduler 和 BlockManager 的边界

不要让 scheduler 直接操作 `free_blocks`。

### 49.17 admission control 的变化

失败时 request 仍然留在 waiting queue。

### 49.18 decode 前也要检查 block

很多人会只在 prefill admission 时检查 KV block。

### 49.19 free request 的时机

线上 KV 泄漏的高频来源就是某条异常路径忘记 free。

### 49.20 free 函数要幂等

真实系统里，一个请求可能在多个路径触发 cleanup。

### 49.21 防止 double free

如果 request 的 block table 没有清空，重复 free 会把同一个 block 放回 free list 两次。

### 49.22 block table 的生命周期

面试里如果能把这个生命周期讲清楚，说明你理解的不是概念，而是工程状态流。

### 49.23 和 continuous batching 的结合

如果先调度新请求，再释放上一轮已经完成的请求，就会低估 free blocks，导致不必要的排队。

### 49.24 OOM 应该在哪里被拦住

当然真实系统还可能因为 activation、workspace、fragmentation、CUDA graph 等原因 OOM。

### 49.25 debug log 设计

升级 paged KV cache 后，必须增加 block 维度的日志。

### 49.26 需要观测哪些指标

除了 TTFT、TPOT 和 throughput，还要新增 memory 指标。

### 49.27 压测场景一：短请求高并发

如果请求完成后 free blocks 不回升，说明释放路径有问题。

### 49.28 压测场景二：长 prompt 短输出

这个场景主要验证 prefill block 分配和 token budget 的配合。

### 49.29 压测场景三：长输出 decode

如果只测短输出，很容易漏掉 decode append block 的 bug。

### 49.30 和 prefix caching 的关系

本章第一版 paged KV cache 不实现 prefix caching。

### 49.31 和 preemption 的关系

但如果 block manager 已经统一管理 request 到 blocks 的映射，后续实现 preemption 会清晰很多。

### 49.32 常见 bug

bug 一：分配了 block，但 request 状态更新失败。

### 49.33 面试高频问题

回答要点：因为 online serving 中请求长度和生命周期高度动态，连续预留会浪费显存，动态连续分配会产生碎片。paged KV cache 把逻辑 token 序列映射到固定大小的物理 blocks，使请求逻辑连续但物理不连续，从而提升显存复用和并发能力。

### 49.34 标准回答模板

本节梳理“你如何把一个教学版 KV cache 升级成 paged KV cache”的回答范围，聚焦把教学版 list KV cache 升级为 paged KV cache，围绕逻辑/物理 block、block table、增量分配、释放和容量不足重构状态表示，并说明分页抽象带来的管理能力及未覆盖的生产特性。

### 49.35 小练习

本节围绕“从 list KV cache 升级到 paged KV cache”安排教学实现等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 49.36 本章总结

从 list KV cache 升级到 paged KV cache，是 mini engine 从教学玩具走向 serving engine 的关键一步。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-distributed-engine-upgrade-evidence-2026-12-02.md)。
