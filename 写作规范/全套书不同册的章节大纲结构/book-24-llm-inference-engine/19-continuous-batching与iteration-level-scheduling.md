# 第 19 章 Continuous Batching 与 iteration-level scheduling

## 中心思想与范围

本章解释 continuous batching 如何把调度粒度从整批完成降到每个 engine iteration，使已完成请求退出、新请求进入、运行请求继续 decode；同时分析 token/KV 预算、队列公平性与延迟之间的约束。

## 结构与知识范围

### 19.0 本讲范围与资料

本章讨论教学版 continuous batching 和 iteration-level scheduling，不展开 vLLM 真实 scheduler 源码、CUDA graph、worker / executor、multi-step scheduling、prefix cache policy、preemption / swap / recompute 实现、多卡流水、生产级优先级队列或 OpenAI-compatible server 参数全集。

### 19.1 本章目标

本节列出本章的可检验目标，涵盖：为什么传统 static batching 不适合自回归 LLM serving；iteration-level scheduling 为什么出现，它和 request-level scheduling 的区别是什么；continuous batching 每一轮到底调度什么；prefill、decode、token budget 和 KV block budget 如何共同约束调度；为什么 continuous batching 需要 KV Cache block manager 配合。

### 19.2 先看传统 batch 的问题

如果 A、B、C 被固定在同一个 batch 里，A 和 C 很快结束，但 batch 还要陪 B 跑很久。A、C 的计算位置空出来后，如果系统不能动态补入新请求，GPU 利用率会下降。

### 19.3 Orca 提出的 iteration-level scheduling

Orca 论文指出，Transformer 生成模型的 serving workload 具有 multi-iteration 特征：一个请求不是执行一次模型就结束，而是需要多次迭代，每次迭代通常生成一个 token。

### 19.4 Continuous Batching 的核心直觉

本节将 continuous batching 概括为每个 engine step 重新选择运行请求，而不是固定一批请求直至全部结束；关键是动态接纳、退出和 KV/token 预算共同参与调度。

### 19.5 prefill 和 decode 为什么要一起调度

在 LLM serving 中，waiting 请求通常需要先做 prefill，running 请求通常需要继续 decode。

### 19.6 token budget：调度不是只数请求数

它们都是 8 个请求，但 batch B 的 prefill 计算和 KV Cache 需求远大于 batch A。

### 19.7 KV block budget：能算不代表能放下

一个请求能不能进入 prefill，不仅取决于本轮 token budget，还取决于 block manager 是否能给它分配足够的 KV blocks。

### 19.8 一轮 continuous batching 的完整流程

真实系统会复杂得多，例如支持多 beam、LoRA、多模态、prefix cache、chunked prefill、speculative decoding、优先级和抢占，但主干逻辑就是这几步。

### 19.9 为什么 continuous batching 能提高吞吐

短请求完成后，可以在后续 iteration 中移出，新的 waiting 请求可以补入，不必让已完成请求占着 batch 位置。

### 19.10 它的代价和副作用

系统需要维护 waiting、running、finished、aborted 等状态，还要在每轮处理资源分配、释放和异常清理。

### 19.11 常见调度策略

优先保证 running 请求每轮 decode，减少流式输出卡顿，再用剩余 budget 做 prefill。

### 19.12 TTFT、TPOT 和吞吐如何被影响

例如，提高 `max_num_batched_tokens` 可能提升吞吐，但也可能让单轮执行时间变长，导致 TPOT 抖动。

### 19.13 和 dynamic batching 的区别

所以 continuous batching 可以看作是为 LLM 自回归 workload 定制的动态调度机制。

### 19.14 机制与边界：iteration-level scheduling 的本质

请求的生命周期可能持续几秒甚至几十秒，但 execution batch 只存在一个 engine iteration。

### 19.15 最小实现时容易踩的坑

如果 append slot 失败，不能半更新 request length 或 block table，否则后续 attention 会读错位置。

### 19.16 面试官会怎么问

回答要点：它是在每个模型迭代 step 重新组织 batch 的调度机制，允许请求动态加入和退出，适合 LLM 多轮自回归生成。

### 19.17 标准回答模板

本节梳理“vLLM 的 continuous batching 是什么”的回答范围，聚焦解释 continuous batching 如何把调度粒度从整批完成降到每个 engine iteration，使已完成请求退出、新请求进入、运行请求继续 decode；同时分析 token/KV 预算、队列公平性与延迟之间的约束。

### 19.18 小练习

本节围绕“Continuous Batching 与 iteration-level scheduling”安排架构或状态图、机制解释、调度或系统设计、机制推理等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 19.19 本章总结

Continuous batching 是 vLLM-like serving engine 的核心能力之一。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-vllm-scheduler-kv-evidence-2026-12-02.md)。
