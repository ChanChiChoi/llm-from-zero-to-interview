# 第 28 章 RadixAttention 与 Prefix Sharing

## 中心思想与范围

本章解释 RadixAttention 如何用 radix tree 共享多请求或多轮程序的公共 token 前缀，说明节点分裂/合并、KV block 映射、前缀匹配与淘汰如何影响 prefill 复用，并界定它与普通 prefix cache 的关系。

## 结构与知识范围

### 28.0 本讲范围与资料

本节界定本章的学习范围与责任边界：解释 RadixAttention 如何用 radix tree 共享多请求或多轮程序的公共 token 前缀，说明节点分裂/合并、KV block 映射、前缀匹配与淘汰如何影响 prefill 复用，并界定它与普通 prefix cache 的关系。

### 28.1 本章目标

本节列出本章的可检验目标，涵盖：Prefix sharing 为什么是复杂 LLM programs 的核心性能机会；RadixAttention 和普通 prefix cache 的直觉差异；Trie、radix tree、token prefix、KV cache value 分别是什么；Longest prefix match、insert、split、evict 的基本流程；RadixAttention 如何减少 prefill 计算。

### 28.2 Prefix sharing 是什么

Prefix sharing 指多个请求或多个 generation call 共享同一段 token 前缀。

### 28.3 为什么 prefix sharing 能省 prefill

如果两个请求前 8000 个 token 相同，那么这 8000 个 token 的 K/V 在相同模型、相同 tokenizer、相同位置和相同附加条件下也是相同的。

### 28.4 为什么复杂 LLM 程序特别需要 prefix sharing

SGLang 的思路是：frontend language 让程序结构更显式，backend runtime 用 RadixAttention 自动利用共享前缀。

### 28.5 普通 prefix cache 的局限

第 23 章讲过 vLLM 的 prefix caching：它通常基于 KV block hash 复用已经计算过的 full blocks。

### 28.6 Trie 和 radix tree

要理解 RadixAttention，先理解 trie 和 radix tree。

### 28.7 RadixAttention 的数据结构直觉

真实实现会更复杂，尤其要和 GPU memory pool、paged KV layout、并发调度结合。但学习时先抓住这个抽象就够了。

### 28.8 KV cache value 是什么

Radix tree 的 key 是 token prefix，value 不是最终文本答案，而是 KV cache。

### 28.9 Longest prefix match

新请求到来时，RadixAttention 最重要的操作是最长前缀匹配。

### 28.10 为什么需要 split

二者共享 `[A B]`，但从第三个 token 开始分叉。

### 28.11 Insert 流程

当一个请求完成 prefill 或生成了新 token 后，runtime 可以把新 token 序列插入 radix tree。

### 28.12 一个完整例子：多轮 chat

第一次请求结束后，树里可能有

### 28.13 一个完整例子：few-shot batch

`P` 越长，RadixAttention 的收益越明显。

### 28.14 一个完整例子：self-consistency

有 RadixAttention 后，`P` 只需要计算一次，后续分支从同一个 KV prefix 开始 decode。

### 28.15 一个完整例子：Tree-of-Thought

Tree-of-Thought 是 RadixAttention 最直观的例子之一。

### 28.16 RadixAttention 和 attention kernel 的关系

名字里有 Attention，容易让人误以为 RadixAttention 是一种 attention 计算公式。

### 28.17 和 memory pool 的协同

如果 radix tree 里有节点，但 memory pool 中对应 KV 已经被覆盖，就会读错 cache。

### 28.18 Ref count：哪些节点不能淘汰

这和普通缓存不同：普通缓存淘汰最多导致下次 miss；KV cache 如果淘汰了正在运行请求需要读取的内容，会导致错误生成甚至崩溃。

### 28.19 Eviction：为什么通常淘汰叶子

Radix tree 中，内部节点可能被很多子路径共享。

### 28.20 LRU 为什么不总是最优

LRU 的直觉是：最近用过的 prefix 未来更可能再次被用到。

### 28.21 Scheduler 为什么要知道 cache hit length

RadixAttention 的命中结果会改变 scheduler 对请求成本的估计。

### 28.22 Cache-aware scheduling

Cache-aware scheduling 指 scheduler 在选择请求时考虑 cache 命中情况。

### 28.23 Token prefix 完全匹配，不是语义相似

RadixAttention 匹配的是 token prefix 完全一致。

### 28.24 正确性边界

工程上通常需要把这些条件编码进 cache key、cache namespace 或额外 metadata。

### 28.25 多模态场景

但真正送入模型的是视觉 encoder 产生的 embedding 或一组 image tokens。

### 28.26 与 vLLM prefix caching 的对比

SGLang 的 RadixAttention 更强调复杂 LLM program 中的共享前缀自动复用。

### 28.27 RadixAttention 不适合解决什么

如果瓶颈在 decode TPOT，而不是 prefill TTFT，RadixAttention 的收益也可能不明显。

### 28.28 典型收益场景

如果满足这些特征，RadixAttention 很可能明显降低 TTFT 和 prefill 成本。

### 28.29 常见性能现象

这是正常现象。RadixAttention 主要减少 prefill，TPOT 更多取决于 decode step、KV 读取、batch size 和 attention backend。

### 28.30 调试 RadixAttention 的思路

不要只看“开启了 RadixAttention”。开启不代表一定命中，命中也不代表一定提升端到端指标。

### 28.31 面试官会怎么问

回答要点：它是 SGLang runtime 的自动 KV cache 复用机制，用 radix tree 管理 token prefix 到 KV cache 的映射，新请求通过最长前缀匹配复用已有 KV，只对未命中 suffix 做 prefill。

### 28.32 标准回答模板

本节梳理“讲讲 SGLang 的 RadixAttention”的回答范围，聚焦解释 RadixAttention 如何用 radix tree 共享多请求或多轮程序的公共 token 前缀，说明节点分裂/合并、KV block 映射、前缀匹配与淘汰如何影响 prefill 复用，并界定它与普通 prefix cache 的关系。

### 28.33 小练习

本节围绕“RadixAttention 与 Prefix Sharing”安排架构或状态图、机制解释、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 28.34 本章总结

RadixAttention 的核心不是改变 Transformer attention 的计算公式，而是在 serving runtime 中自动管理 prefix sharing。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-sglang-runtime-agent-evidence-2026-12-02.md)。
