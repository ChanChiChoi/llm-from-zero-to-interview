# 第 46 章 mini-sglang 学习路线

## 中心思想与范围

本章以 mini-SGLang 项目为路线图，追踪 API、request/tokenizer、scheduler、engine、KV/Radix cache 与 attention backend 的职责，说明它如何帮助理解 SGLang runtime，同时不把教学实现外推为生产等价物。

## 结构与知识范围

### 46.0 本讲范围与资料

本节界定本章的学习范围与责任边界：以 mini-SGLang 项目为路线图，追踪 API、request/tokenizer、scheduler、engine、KV/Radix cache 与 attention backend 的职责，说明它如何帮助理解 SGLang runtime，同时不把教学实现外推为生产等价物。

### 46.1 本章目标

本节列出本章的可检验目标，涵盖：mini-sglang 和 nano-vLLM、tiny-llm 的学习重点有什么不同；为什么 mini-sglang 是理解 SGLang 的过渡项目；应该重点看 mini-sglang 的哪些能力，而不是重复读 vLLM-like 基础模块；Radix Cache 和普通 prefix cache 的区别；Overlap scheduling 解决什么问题。

### 46.2 三个教学项目的分工

如果只读 nano-vLLM，可能会理解 engine 骨架，但对 SGLang 的 prefix/program runtime 特色不够敏感。

### 46.3 mini-sglang 的核心特征

mini-sglang 是 SGLang 的紧凑实现，目标是用更小代码解释现代 LLM serving 系统的复杂性。

### 46.4 和第 34 章的关系

也就是说，第 34 章是“怎么读源码”，本章是“为什么读、读出什么、怎么用它做项目”。

### 46.5 先带着 SGLang 问题读

读 mini-sglang 前，先回忆 SGLang 要解决的问题。

### 46.6 第一重点：Radix Cache

Radix Cache 是 mini-sglang 最值得重点看的能力。

### 46.7 Radix Cache 和 PagedAttention 的关系

很多人会混淆 Radix Cache 和 PagedAttention。

### 46.8 第二重点：Chunked Prefill

mini-sglang 支持 chunked prefill，这和前面第 39 章、tiny-llm 第 2 周内容形成呼应。

### 46.9 第三重点：Overlap Scheduling

mini-sglang 的一个重要能力是 overlap scheduling。

### 46.10 第四重点：Online Serving

nano-vLLM 和 tiny-llm 更偏 offline 或教学执行路径。

### 46.11 第五重点：Interactive Shell

mini-sglang 支持 interactive shell。

### 46.12 第六重点：Tensor Parallelism

mini-sglang 支持 tensor parallel。

### 46.13 第七重点：Kernel Backend

FlashInfer 可以作为这一层的代表来理解。它不是 vLLM、SGLang、TensorRT-LLM 这种完整 serving engine，而是服务 attention、sampling、KV cache 等推理算子的 kernel / backend 组件。

### 46.14 第八重点：Structured Generation

完整 SGLang 很强调 structured generation 和 constrained decoding。

### 46.15 第九重点：Tool / Agent Serving

SGLang 的另一个价值是更适合复杂 LLM program。

### 46.16 mini-sglang 和完整 SGLang 的差距

mini-sglang 是教学项目，不是完整生产系统 需要关注：更多模型架构；更多硬件后端；更完整的分布式部署；更复杂的 grammar backend。

### 46.17 和生产 SGLang 源码怎么衔接

读完 mini-sglang 后，不要直接在完整 SGLang 里乱搜。

### 46.18 适合做的改造练习

构造多个共享 system prompt 的请求，打印 radix tree split、insert、match、evict。

### 46.19 适合写进简历的项目描述

如果你基于 mini-sglang 做过改造，可以这样写 需要关注：SGLang 的特色在哪里；你做过可观测指标；你做过 ablation；你理解 prefix、scheduler、KV、sampler 之间的关系。

### 46.20 常见误区

很多 serving 性能问题不只在 GPU kernel，也在 CPU 调度和 metadata 准备是否阻塞 GPU。

### 46.21 面试官会怎么问

回答要点：tiny-llm 适合理解底层算子和 serving 优化动机，nano-vLLM 适合理解 vLLM-like engine 骨架，mini-sglang 适合理解 SGLang-style runtime，重点是 Radix Cache、prefix sharing、chunked prefill、overlap scheduling、online serving、structured generation 和 tool/agent serving。

### 46.22 标准回答模板

本节梳理“你怎么通过 mini-sglang 学 SGLang”的回答范围，聚焦以 mini-SGLang 项目为路线图，追踪 API、request/tokenizer、scheduler、engine、KV/Radix cache 与 attention backend 的职责，说明它如何帮助理解 SGLang runtime，同时不把教学实现外推为生产等价物。

### 46.23 小练习

本节围绕“mini-sglang 学习路线”安排架构或状态图、机制解释、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 46.24 本章总结

它和 tiny-llm、nano-vLLM 的分工不同：tiny-llm 帮你理解底层计算和 serving 优化动机，nano-vLLM 帮你理解 vLLM-like engine 骨架，mini-sglang 帮你理解复杂 LLM program runtime、prefix sharing、Radix Cache、overlap scheduling、online serving、structured generation 和 tool/agent serving。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-teaching-projects-evidence-2026-12-02.md)。
