# 第 23 章 Prefix Caching 与 Prompt Cache

## 中心思想与范围

本章区分平台层 Prompt Cache 与引擎内 Prefix Caching 的缓存对象和边界，解释完整 KV block 的哈希匹配、前缀共享、命中/失效条件与调度影响，并判断适合复用的 workload。

## 结构与知识范围

### 23.0 本讲范围与资料

本节界定本章的学习范围与责任边界：区分平台层 Prompt Cache 与引擎内 Prefix Caching 的缓存对象和边界，解释完整 KV block 的哈希匹配、前缀共享、命中/失效条件与调度影响，并判断适合复用的 workload。

### 23.1 本章目标

本节列出本章的可检验目标，涵盖：Prompt cache、prefix cache、KV cache、result cache、semantic cache 的区别；Prefix caching 为什么主要优化 TTFT，而不是 TPOT；vLLM 为什么只缓存 full blocks；block hash 为什么要包含 parent hash、block tokens 和 extra hashes；新请求命中 prefix cache 后，scheduler 和 KV cache manager 如何处理。

### 23.2 先区分几类缓存

本章重点是 prompt cache 和 prefix cache。

### 23.3 Prompt Cache 是什么

vLLM 的 prefix caching 属于第三类：缓存并复用已经计算好的 KV cache blocks。

### 23.4 Prefix Caching 优化什么指标

如果一个请求有 8000 tokens prompt，其中前 7000 tokens 命中 prefix cache，那么本次真正需要 prefill 的可能只剩后 1000 tokens。

### 23.5 为什么不能只按字符串缓存

同一个字符串在不同 tokenizer、不同 chat template、不同 special token 配置下，可能得到不同 token ids。

### 23.6 vLLM 的核心做法：缓存 full KV blocks

代价是：如果共享前缀长度不是 block size 的整数倍，最后不足一个 block 的部分不能直接命中，需要重新计算。

### 23.7 block hash 为什么需要 parent hash

在 causal attention 中，后面 token 可以 attend 到前面 token。即使当前 block tokens 一样，它们处在不同上下文之后，后续计算不能把两者简单当成同一个前缀结果。

### 23.8 extra hashes 包含什么

因为 LoRA 会改变模型权重。同样 token 在不同 LoRA adapter 下计算出的 K/V 不同。

### 23.9 新请求命中 prefix cache 的流程

一个新请求进入 scheduler 后，KV cache manager 可以先尝试找已经计算过的 blocks。

### 23.10 touch：命中后不能马上被淘汰

当一个请求命中了 cached block，而这个 block 当前没有 active request 使用时，它可能在 free queue 中。

### 23.11 请求结束后为什么 cache 还在

它们没有 active request 引用，可以被分配器拿去复用显存；但在被真正 evict 之前，hash map 仍能找到它们，后续请求可以复用。

### 23.12 Eviction：缓存不是永久的

当 free blocks 不够时，系统需要淘汰 cached blocks。

### 23.13 Prefix cache 和 continuous batching 的关系

对 scheduler 来说，这个请求本轮 prefill 成本更接近 1024 tokens，而不是 8192 tokens。

### 23.14 Prefix cache 和 Prompt Cache 的区别

本节从缓存层次、缓存对象、命中单位和执行路径比较 Prompt Cache 与 runtime Prefix Caching，明确平台复用与 KV 前缀复用不能按同一口径计算。

### 23.15 多模态 prefix cache 的特殊问题

多模态请求通常会把图片、音频或视频变成 placeholder tokens 或 embedding。

### 23.16 cache salt 与多租户安全

假设跨租户共享 cache，攻击者可以构造某个 prompt，然后观察 TTFT 是否显著变低，从而推测其他租户是否请求过相同内容。

### 23.17 Hash 算法和碰撞风险

vLLM 文档提到，新版本默认使用更安全的 hash 算法来降低碰撞风险，并允许配置不同 prefix caching hash algorithm。

### 23.18 Hybrid attention 下的 prefix cache

普通 full attention 模型中，prefix cache 检查比较直观：从左到右扫描 full blocks，遇到第一个 miss 就停止。

### 23.19 命中率为什么低

排查时不要只看业务说“我们的 system prompt 一样”。要看 tokenized prompt 的前缀是否真的一致。

### 23.20 Prefix cache 的副作用

请求结束后保留 blocks 可以提高命中率，但也会占用 cache pool，导致新请求更容易触发 eviction 或 preemption。

### 23.21 什么时候应该启用或重视 Prefix cache

本节依据固定前缀长度、重复请求比例、内容稳定性与 KV 容量判断何时启用 Prefix Caching，并指出变动前缀和低复用负载下的收益限制。

### 23.22 面试官会怎么问

回答要点：prompt cache 是更宽泛的平台层概念，缓存 prompt 前缀处理结果；prefix cache 是 runtime 内部常见实现，复用前缀对应的 KV cache blocks。

### 23.23 标准回答模板

本节梳理“vLLM 的 prefix caching 是什么”的回答范围，聚焦区分平台层 Prompt Cache 与引擎内 Prefix Caching 的缓存对象和边界，解释完整 KV block 的哈希匹配、前缀共享、命中/失效条件与调度影响，并判断适合复用的 workload。

### 23.24 小练习

本节围绕“Prefix Caching 与 Prompt Cache”安排场景推演、调度或系统设计、架构或状态图、机制解释等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 23.25 本章总结

Prompt cache 是大模型推理平台中复用 prompt 前缀处理结果的宽泛概念；prefix caching 是 vLLM-like runtime 中基于 KV cache blocks 的具体实现。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-vllm-scheduler-kv-evidence-2026-12-02.md)。
