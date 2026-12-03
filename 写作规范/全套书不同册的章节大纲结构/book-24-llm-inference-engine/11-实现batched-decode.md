# 第 11 章 实现 batched decode

## 中心思想与范围

本章把 decode 扩展到固定请求 batch，说明 RequestState 如何保存各请求的生成状态，mask、position 与 KV cache 如何随步增长，并处理结束请求、不同采样参数和批内对齐的实现限制。

## 结构与知识范围

### 11.0 本讲范围与资料

本节界定本章的学习范围与责任边界：把 decode 扩展到固定请求 batch，说明 RequestState 如何保存各请求的生成状态，mask、position 与 KV cache 如何随步增长，并处理结束请求、不同采样参数和批内对齐的实现限制。

### 11.1 从单请求 decode 到 batched decode

这里的 batch 维度不是普通离线批处理那么简单。第 `i` 行 token、attention mask、position、KV cache slot 和 request state 必须严格对应。

### 11.2 固定 batch 的前提

真实 continuous batching 会更复杂：每一轮都可能有新请求加入，也可能有旧请求退出。固定 batch 是理解它的第一步。

### 11.3 RequestState 需要哪些字段

最重要的是：每个请求都有自己的 `output_ids`、`finished`、`finish_reason`、`prompt_len` 和 `max_new_tokens`。

### 11.4 batched prefill 后的状态

注意：prefill 已经生成了第一个输出 token。decode loop 应该从这些首 token 继续往后生成。

### 11.5 最小 batched_decode_step

这和单请求 decode 最大区别只是 batch 维度从 1 变成 N，但系统层复杂度高很多。

### 11.6 attention_mask 和 position_ids 如何增长

不同模型对 position 推断和 cache 接口的细节不同。教学版可以依赖模型自动处理，但生产实现不能忽略这个问题。

### 11.7 固定 batch decode loop

这段代码能说明核心流程，但有一个问题：已经 finished 的请求仍然留在 batch 里参与 forward。

### 11.8 finished mask

真实 GPU kernel 的效率不只由行数决定，但这个公式能帮助理解 finished 请求留在 batch 里的直接代价。

### 11.9 compact batch

compact batch 的思路是：每轮只把未完成请求放进 batch。

### 11.10 batch 顺序为什么重要

在 batched decode 中，第 `i` 行 token 必须对应 `past_key_values` 的第 `i` 行 cache。

### 11.11 每个请求不同 max_new_tokens

这也是为什么 `RequestState` 必须保存自己的 `output_ids` 和 `max_new_tokens`。

### 11.12 不同 sampling params

本节说明固定 batch 中每个请求仍保有自己的 sampling 参数，比较逐行应用 logits 处理、按参数分组和批量化处理时需要保持的语义一致性。

### 11.13 固定 batch decode 的完整骨架

它能跑通概念，但不是高效实现，因为 finished 请求仍在 batch 中。

### 11.14 更接近 engine 的循环

真实 vLLM 这类系统不会直接搬整个 `past_key_values`，而是通过 block table 和 cache block 管理请求到物理 cache 的映射。

### 11.15 batched decode 和 continuous batching 的区别

batched decode 只解决“一起生成”的问题；continuous batching 还解决“每轮谁进入、谁退出、资源够不够”的问题。

### 11.16 常见 bug

Bug 二：finished 请求还在追加 token。

### 11.17 常见误区

vLLM 还需要 continuous batching、PagedAttention、block manager、worker/executor 和复杂调度。

### 11.18 面试追问

本节集中追问“Batched prefill 和 batched decode 的输入输出有什么区别”、“Batched decode 中 input_ids 的形状通常是什么”、“为什么 batch row 和 KV Cache 顺序必须一致”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 11.19 小练习

本节围绕“实现 batched decode”安排教学实现、机制推理等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 11.20 本章小结

Batched decode 让多个请求每轮一起生成一个 token。它的关键不只是模型 forward，还包括 request 状态、batch 顺序、KV Cache 对齐、finished mask、逐请求停止条件、position_ids、attention mask 增长和输出回写。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md)。
