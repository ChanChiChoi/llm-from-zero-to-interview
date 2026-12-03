# 第 50 章 实现 prefix cache 和 prompt cache

## 中心思想与范围

本章在教学版 paged KV cache 上加入 hash-based prefix cache，说明前缀块的身份、查找、共享、引用与失效条件，并区分 runtime KV 前缀复用和平台 prompt/result/semantic cache。

## 结构与知识范围

### 50.0 本讲范围与资料

本章聚焦在教学版 paged KV cache 上实现第一版 hash-based prefix cache，并澄清它和平台层 prompt cache、result cache、semantic cache 的边界。

### 50.1 本章目标

本节列出本章的可检验目标，涵盖：prompt cache 和 runtime prefix cache 的边界；为什么第一版只缓存 full KV blocks；block hash 需要包含哪些信息；新请求如何查找最长可复用 prefix；cache hit 后 request 的 block table 如何初始化。

### 50.2 先划清边界：prompt cache vs prefix cache

Prefix cache 是 runtime 内部更具体的机制。

### 50.3 为什么必须建立在 paged KV cache 上

没有 paged KV cache，也可以做粗糙的 prompt cache，但很难做细粒度、在线、可调度的 KV prefix cache。

### 50.4 第一版范围

这已经足够解释 vLLM-like prefix caching 的主干。

### 50.5 最小数据结构

真实系统里还会有 free queue、evictable queue、LRU 时间戳、hash collision 处理和多级缓存策略。

### 50.6 ref count 的含义

加入 prefix cache 后，ref count 不再只是“有多少 running request 引用”。

### 50.7 block hash 包含什么

因为 causal attention 下，同一个 block tokens 出现在不同前缀之后，KV 语义不同。

### 50.8 只缓存 full blocks

只缓存 full blocks 可以让 cache entry 稳定、复用边界清晰、实现简单。

### 50.9 把 prompt 切成 full blocks

查 cache 前，需要把 prompt tokens 切成 full blocks。

### 50.10 查找最长命中 prefix

新请求进入后，BlockManager 尝试从开头逐 block 命中。

### 50.11 cache hit 后如何初始化 request

假设新请求 prompt 长度为 1000，block size 为 16，命中前 768 tokens。

### 50.12 只 prefill suffix

命中 prefix 后，scheduler 不能再从 position 0 开始 prefill。

### 50.13 prefill suffix 前还要分配 blocks

如果 cache hit tokens 不是完整 prompt，后续路径和普通 chunked prefill 完全一样。

### 50.14 什么时候把 block 加入 cache

这段代码是教学版，真实实现要处理 output tokens、分支、hash collision 和已有 cache entry。

### 50.15 register_cached_block

如果 request 后续结束，它释放 active ref，但 cached ref 还在，block 不会回到 free list。

### 50.16 request 结束时如何释放

如果某个 block 在 cache 中，`ref_count` 至少还有 cached ref，因此不会进入 free list。

### 50.17 cache eviction 第一版怎么做

第一版可以做一个非常简单的策略：当 free blocks 低于水位线时，清空一部分 cached blocks。

### 50.18 prefix cache 对 scheduler 的影响

所以 scheduler 的 token budget 应该消耗 suffix tokens，而不是完整 prompt tokens。

### 50.19 cache hit 后的状态机

它只是改变了 request 的初始 `num_computed_tokens` 和 `block_table`。

### 50.20 BatchBuilder 需要注意什么

cache hit 后，BatchBuilder 会收到一个从非零 start position 开始的 prefill item。

### 50.21 OutputProcessor 需要注意什么

如果 `new_computed == len(prompt_token_ids)`，说明 prompt prefill 完成，可以采样 first token 或进入 decode。

### 50.22 全 prompt 命中怎么办

假设 prompt 长度正好是 block size 的整数倍，并且所有 full blocks 都命中。

### 50.23 和 result cache 不一样

这时 result cache 直接返回旧答案可能不符合预期，但 prefix cache 仍然可以安全复用 deterministic 的 prompt KV。

### 50.24 cache salt 和租户隔离

即使两个租户 prompt 完全一样，如果共享 cache 导致时延差异可观察，也可能泄露“另一个租户是否请求过相同内容”。

### 50.25 LoRA 和模型版本

同样 token ids，在不同 LoRA 下计算出的 KV 不同。

### 50.26 多模态输入

多模态模型里，prompt token 序列可能包含图片占位符。

### 50.27 日志设计

prefix cache 必须有命中日志 需要关注：cache 到底有没有命中？；命中了多少 tokens？；TTFT 改善是否来自 prefix cache？；cached blocks 是否挤压正常请求？。

### 50.28 指标设计

一个请求命中 1 个 block 和命中 1000 个 blocks，价值完全不同。

### 50.29 压测场景一：固定 system prompt

这是最适合验证第一版 prefix cache 的场景。

### 50.30 压测场景二：长文档多问题

这个场景能体现 prefix cache 的主要价值 需要关注：shared document 前缀命中率高；TTFT cache hit 请求显著低于 miss 请求；token budget 更多留给未命中 suffix；free blocks 会下降，因为 cached blocks 被保留。

### 50.31 压测场景三：低复用随机 prompt

如果随机 prompt 下性能明显变差，说明 cache 注册、hash、eviction 或 ref count 开销过大。

### 50.32 常见 bug

bug 一：block hash 没有包含 parent hash。

### 50.33 面试高频问题

回答要点：主要优化 TTFT，因为它减少重复前缀的 prefill 计算，让请求更快进入 first token。TPOT 发生在 decode 阶段，prefix cache 对它的影响通常是间接的。

### 50.34 标准回答模板

本节梳理“你如何在 paged KV cache 上实现 prefix cache”的回答范围，聚焦在教学版 paged KV cache 上加入 hash-based prefix cache，说明前缀块的身份、查找、共享、引用与失效条件，并区分 runtime KV 前缀复用和平台 prompt/result/semantic cache。

### 50.35 小练习

本节围绕“实现 prefix cache 和 prompt cache”安排教学实现等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 50.36 本章总结

第一版 hash-based prefix cache 可以很简单：只缓存 full blocks，用 parent hash 串起 prefix chain，用 extra hashes 保证模型、tokenizer、LoRA、多租户和多模态条件一致。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-distributed-engine-upgrade-evidence-2026-12-02.md)。
