# 第 26 章 SGLang 解决什么问题

## 中心思想与范围

本章说明 SGLang 面向复杂、多轮和结构化 LLM 程序时要解决的表达与执行问题，围绕前后端协同、RadixAttention 与 runtime 调度建立问题模型，并区分研究动机、框架实现和性能证据。

## 结构与知识范围

### 26.0 本讲范围与资料

本节界定本章的学习范围与责任边界：说明 SGLang 面向复杂、多轮和结构化 LLM 程序时要解决的表达与执行问题，围绕前后端协同、RadixAttention 与 runtime 调度建立问题模型，并区分研究动机、框架实现和性能证据。

### 26.1 本章目标

本节列出本章的可检验目标，涵盖：SGLang 和 vLLM 的问题出发点有什么不同；为什么复杂 LLM 应用不是一次简单 generate()；SGLang 为什么强调 frontend language 和 backend runtime 协同设计；RadixAttention 要解决什么类型的 KV cache 复用问题；structured generation 为什么是 serving runtime 的一等能力。

### 26.2 从 vLLM 的问题意识说起

这些能力非常适合处理大规模在线请求：聊天、补全、RAG、批量生成、多租户 serving。

### 26.3 复杂 LLM 程序是什么

多个分支共享同一个题目和 few-shot examples。

### 26.4 为什么普通 serving API 不够表达这些程序

SGLang 的思路是：不要只把 LLM 当成黑盒 API，而是把 LLM 调用组织成可执行的程序，并让 runtime 看到这些结构。

### 26.5 SGLang 的核心思想：前后端协同设计

如果只有 runtime，没有程序结构，后端很难知道哪些 LLM 调用可以共享 cache、哪些分支可以并行、哪些输出需要约束。

### 26.6 RadixAttention 解决什么问题

SGLang runtime 会把已经计算过的 prompt 和生成结果对应的 KV cache 保留在 radix tree 中。后续请求或后续 generation call 到来时，runtime 自动做 prefix matching，找到最长可复用前缀，避免重复 prefill。

### 26.7 为什么 radix tree 比单个 cache key 更适合复杂程序

这正适合 Tree-of-Thought、self-consistency、multi-turn chat、agent search 等工作负载。

### 26.8 SGLang 为什么强调 structured generation

Structured generation 的目标是：在 decoding 过程中约束 token 选择，让模型只能生成合法格式。

### 26.9 SGLang 面向哪些 workload

所以 SGLang 不是只为了“把一个 chat endpoint 跑快一点”。它更关注复杂 LLM 应用的程序化表达和 runtime 优化。

### 26.10 SGLang 和 vLLM 的区别：先给直觉

当然二者有重叠：都需要高性能 runtime、KV cache 管理、batching、多 GPU、OpenAI-compatible API。

### 26.11 为什么自动 KV cache 复用很重要

如果每个 sample 都从头 prefill，重复计算 10 次。

### 26.12 SGLang 的前端语言解决什么痛点

SGLang frontend 的目标是让这些结构变成 runtime 可以理解的 program。

### 26.13 OpenAI-compatible API 和 SGLang language 的关系

SGLang 也支持 OpenAI-compatible API。

### 26.14 SGLang 不是解决所有问题的银弹

不一定。它在共享前缀、多次 generation、结构化输出、复杂程序中优势明显；如果只是短 prompt 单次生成，收益可能没那么大。

### 26.15 用一个例子理解 SGLang 的价值

如果用普通 API 手写，容易重复 prefill 长文档、多次传输完整 prompt、结构化输出失败后重试。

### 26.16 和本书后续章节的关系

第 28 章：RadixAttention 与 prefix sharing，讲 radix tree 如何维护 KV cache。

### 26.17 面试官会怎么问

回答要点：它解决复杂 LLM 程序的表达和高效执行问题，通过 frontend language 表达 generation、fork、choices、控制流和结构化输出，通过 runtime 的 RadixAttention、cache reuse、batching 等机制提高执行效率。

### 26.18 标准回答模板

本节梳理“SGLang 解决什么问题”的回答范围，聚焦说明 SGLang 面向复杂、多轮和结构化 LLM 程序时要解决的表达与执行问题，围绕前后端协同、RadixAttention 与 runtime 调度建立问题模型，并区分研究动机、框架实现和性能证据。

### 26.19 小练习

本节围绕“SGLang 解决什么问题”安排架构或状态图、机制解释、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 26.20 本章总结

SGLang 的核心问题意识是：复杂 LLM 应用正在从单次 prompt-response 变成多步、有状态、有控制流、有结构化约束的 LLM programs。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-sglang-runtime-agent-evidence-2026-12-02.md)。
