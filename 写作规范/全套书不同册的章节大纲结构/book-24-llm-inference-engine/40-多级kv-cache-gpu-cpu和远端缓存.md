# 第 40 章 多级 KV Cache：GPU、CPU 和远端缓存

## 中心思想与范围

本章沿 GPU、CPU、local SSD/NVMe 与远端存储等层级比较 KV cache 的容量、访问延迟与搬运成本，解释热点迁移、淘汰、异步加载和多级缓存策略，并把结论限定到具体系统与 workload。

## 结构与知识范围

### 40.0 本讲范围与资料

本节界定本章的学习范围与责任边界：沿 GPU、CPU、local SSD/NVMe 与远端存储等层级比较 KV cache 的容量、访问延迟与搬运成本，解释热点迁移、淘汰、异步加载和多级缓存策略，并把结论限定到具体系统与 workload。

### 40.1 本章目标

本节列出本章的可检验目标，涵盖：为什么只靠 GPU KV Cache 不够；GPU、CPU、SSD、远端 KV Cache 分别适合存什么；KV offload、swap、remote KV store 和 recompute 的区别；多级 KV Cache 的 promote、demote、prefetch 和 eviction 策略；多级 KV Cache 如何影响 TTFT、TPOT、吞吐和显存利用率。

### 40.2 为什么只靠 GPU KV Cache 不够

以一个大模型为例，单 token 的 KV 可能是几十 KB 到几百 KB。prompt 长度一旦达到几万 tokens，单个请求的 KV Cache 就可能达到 GB 级。

### 40.3 KV Cache 的访问冷热

对一个正在 decode 的请求来说，历史 KV 每一步都要参与 attention。

### 40.4 四个层级的基本画像

多级 KV Cache 不是越多层越好。每加一层，都要付出 metadata、调度、故障恢复和性能抖动的代价。

### 40.5 GPU KV Cache

如果为了缓存更多历史 prefix，把活跃 decode 的 KV 挤出去，通常得不偿失。

### 40.6 CPU KV Cache

如果 decode 每一步都要从 CPU 拉历史 KV，性能会非常差。因为 decode 是高频小步执行，TPOT 对延迟非常敏感。

### 40.7 Local SSD / NVMe KV Cache

因此 SSD KV Cache 更适合“恢复前批量加载”，而不是 decode 过程中频繁访问。

### 40.8 Remote KV Cache

如果远端拉取发生在用户等待首 token 的关键路径上，TTFT 可能明显变差。如果发生在 decode 中间，TPOT 会抖动。

### 40.9 Recompute 也是一个层级

很多人讲多级缓存时只讲 GPU、CPU、SSD、remote store，但在推理系统里，recompute 也应该被看成最后一层。

### 40.10 Offload、Swap、Remote Cache 的区别

本节通过对照表梳理“Offload、Swap、Remote Cache 的区别”，围绕概念、核心含义、典型方向、主要目的等维度分析机制差异和适用条件。

### 40.11 多级 KV Cache 的基本状态机

注意：状态机必须和 scheduler、block manager、prefix cache 一起工作。否则 scheduler 以为 KV 在 GPU，实际已经被换出，就会在 attention kernel 读错地址。

### 40.12 Promote 和 Demote

Promote 和 demote 的难点不是拷贝本身，而是何时拷贝、拷贝多少、是否阻塞用户请求。

### 40.13 Prefetch

Prefetch 是提前把 KV 搬到更快层级 需要关注：GPU 显存被无用 KV 占用；PCIe 或网络带宽被无用 transfer 占用；活跃请求受到干扰；刚 prefetch 的 KV 又被淘汰。

### 40.14 Eviction

在普通缓存里，LRU 是常见策略。但 KV Cache 不能只看最近访问时间。

### 40.15 多级 KV Cache 和 Prefix Cache

Prefix cache 关注的是“相同前缀能不能复用”。

### 40.16 多级 KV Cache 和 PD 分离

PD 分离中，Prefill worker 生成 KV，Decode worker 使用 KV。

### 40.17 多级 KV Cache 和 Chunked Prefill

这在实现上很复杂，因为 decode 开始前必须确保完整 KV 可被 attention kernel 正确访问。

### 40.18 调度器需要知道什么

多级 KV Cache 不能只由 cache manager 自己决定。scheduler 必须感知 KV 的位置和移动成本。

### 40.19 一个成本模型

所以面试里不要把成本模型说成万能公式。它只是帮助解释系统取舍。

### 40.20 正确性：KV 不是普通字节缓存

KV Cache 看起来像一段 tensor，但它不是普通 byte cache。

### 40.21 Metadata 设计

KV metadata 的一致性比 KV tensor 本身更容易出 bug。

### 40.22 引用计数和生命周期

Prefix KV 可能被多个请求共享 需要关注：被 attention 读取；被 prefix cache 命中；被 transfer；被 eviction。

### 40.23 Partial Block 问题

Paged KV Cache 通常按 block 管理。

### 40.24 多租户和安全隔离

公共 system prompt 可以单独标记为 global cache，但必须由平台明确声明，而不是自动跨租户共享。

### 40.25 网络瓶颈

Remote KV Cache 的瓶颈通常不是“能不能传”，而是“传输是否值得”。

### 40.26 压缩和量化

如果面试官问“能不能把远端 KV 压缩存”，回答可以，但要强调正确性和延迟权衡。

### 40.27 和 Attention Kernel 的关系

Attention kernel 通常希望 KV 已经在 GPU 上，并且布局符合预期。

### 40.28 一个简化实现

这个伪代码省略了大量细节，但表达了重点 需要关注：先查 prefix；再看 KV 在哪里；再决定 promote、recompute 或等待；最后构建 GPU block table。

### 40.29 常见策略组合

一个务实的起步版本可以这样做 需要关注：GPU 只保留活跃 decode 和高频 full prefix blocks；CPU 保存 idle session KV 和刚被 preempt 的请求 KV；远端只保存明确可跨 worker 复用的公共 prefix；partial block 不进入全局 cache。

### 40.30 常见坑

decode 每步都跨 PCIe 读历史 KV，TPOT 会非常差。CPU 更适合恢复前 promote，而不是每步在线读取。

### 40.31 观测指标

一个高命中率但远端 fetch 很慢的系统，用户体验可能更差。

### 40.32 调参思路

如果为了提高 cache hit rate 导致 TPOT 抖动，通常是错误优化。

### 40.33 面试官会怎么问

回答要点：GPU 显存容量有限，而 KV Cache 随序列长度和并发增长很快。活跃 decode KV 需要低延迟留在 GPU，但 idle session、可复用 prefix、PD 分离中等待消费的 KV 可以放到 CPU、SSD 或远端。

### 40.34 标准回答模板

本节梳理“设计一个多级 KV Cache”的回答范围，聚焦沿 GPU、CPU、local SSD/NVMe 与远端存储等层级比较 KV cache 的容量、访问延迟与搬运成本，解释热点迁移、淘汰、异步加载和多级缓存策略，并把结论限定到具体系统与 workload。

### 40.35 小练习

本节围绕“多级 KV Cache：GPU、CPU 和远端缓存”安排架构或状态图、机制解释、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 40.36 本章总结

多级 KV Cache 的核心是把 KV 从 GPU 显存中的临时对象，升级成跨层级、跨节点、可迁移、可淘汰、可预取的系统级资源。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-pd-disaggregation-evidence-2026-12-02.md)。
