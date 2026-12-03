# 第 33 章 SGLang 和 vLLM 的架构对比

## 中心思想与范围

本章在共同请求路径、KV cache、调度、结构化输出和多轮 workload 下比较 SGLang 与 vLLM 的架构选择，区分共同目标、组件边界、缓存/调度策略和版本依赖，不把单一 benchmark 外推为通用排名。

## 结构与知识范围

### 33.0 本讲范围与资料

本节界定本章的学习范围与责任边界：在共同请求路径、KV cache、调度、结构化输出和多轮 workload 下比较 SGLang 与 vLLM 的架构选择，区分共同目标、组件边界、缓存/调度策略和版本依赖，不把单一 benchmark 外推为通用排名。

### 33.1 本章目标

本节列出本章的可检验目标，涵盖：vLLM 和 SGLang 的共同底层问题是什么；二者的问题出发点有什么不同；PagedAttention 和 RadixAttention 的直觉差异；两者 scheduler 都要解决什么，SGLang 额外考虑什么；structured output、tool use、agent workload 为什么更像 SGLang 的主战场。

### 33.2 共同底层问题

本节从问题定位比较 vLLM 与 SGLang：前者侧重通用 serving 的吞吐与 KV 管理，后者强调复杂 LLM 程序、runtime 执行和共享前缀；比较需结合各自目标与版本。

### 33.3 问题出发点对比

本节围绕“问题出发点对比”梳理：PagedAttention；KV block 管理；Continuous batching；OpenAI-compatible serving。

### 33.4 一张总表

这张表是直觉，不是绝对边界。两个项目都在快速演进，很多能力会互相靠近。

### 33.5 PagedAttention vs RadixAttention

当然，真实系统里两者都需要和底层 KV layout 配合。RadixAttention 找到了可复用 prefix，也要依赖 memory pool 或 paged layout 来引用实际 KV。

### 33.6 Prefix cache 对比

它适合 self-consistency、Tree-of-Thought、agent search、多轮 chat 等复杂结构。

### 33.7 Scheduler 对比

两者 scheduler 都要处理 需要关注：Waiting queue；Running requests；Prefill 和 decode 混合；Token budget。

### 33.8 Request 模型对比

SGLang 更常从“程序执行图或多步调用”视角组织系统。

### 33.9 API 和入口对比

这些入口反映了 SGLang 的定位：不仅是通用 chat server，也希望作为复杂 LLM program 的执行 runtime。

### 33.10 Structured output 对比

vLLM 也可以支持 structured outputs，但从本书的讲解主线看，vLLM 部分更集中在 KV memory 和 scheduling，SGLang 部分更集中在 structured generation 和复杂程序控制。

### 33.11 Tool use 和 agent 对比

很多 agent framework 完全可以调用 vLLM 的 OpenAI-compatible API。

### 33.12 Speculative decoding 对比

Speculative decoding 不是 SGLang 独有，很多高性能 serving engine 都在支持。

### 33.13 并行和多 GPU 对比

vLLM 的多 GPU serving 更常围绕通用模型服务吞吐、KV block 管理、worker/executor 和并行配置展开。

### 33.14 性能调优思路对比

SGLang 调优除了这些通用指标，还要看 需要关注：max_num_batched_tokens；max_num_seqs；gpu_memory_utilization；max_model_len。

### 33.15 选型：什么时候优先 vLLM

本节围绕“选型：什么时候优先 vLLM”梳理：主要是标准 chat/completion API；需要快速上线 OpenAI-compatible 服务；高并发通用文本生成；workload 以独立请求为主。

### 33.16 选型：什么时候优先 SGLang

优先考虑 SGLang 的场景 需要关注：多步 LLM program；Self-consistency 或多候选采样；Tree-of-Thought 或搜索式推理；Agent serving。

### 33.17 也可以组合使用

不要为了统一技术栈，把所有 workload 强行塞进同一个 runtime。

### 33.18 面试中容易犯的错误

不准确。vLLM 可以作为 agent 的模型 serving 后端，只是 agent 控制流通常在外部框架。

### 33.19 面试官会怎么问

回答要点：vLLM 更强调高并发通用 LLM serving，核心是 PagedAttention、KV block 管理和 continuous batching；SGLang 更强调复杂 LLM programs，核心是 frontend/runtime 协同、RadixAttention、structured output 和 agent/multi-turn 支持。

### 33.20 标准回答模板

本节梳理“对比一下 SGLang 和 vLLM”的回答范围，聚焦在共同请求路径、KV cache、调度、结构化输出和多轮 workload 下比较 SGLang 与 vLLM 的架构选择，区分共同目标、组件边界、缓存/调度策略和版本依赖，不把单一 benchmark 外推为通用排名。

### 33.21 小练习

本节围绕“SGLang 和 vLLM 的架构对比”安排调度或系统设计、负载与指标实验、机制解释、架构或状态图等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 33.22 本章总结

vLLM 的主线是高并发通用 serving：PagedAttention、KV block manager、continuous batching、scheduler、worker/executor 和调优。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-sglang-runtime-agent-evidence-2026-12-02.md)。
