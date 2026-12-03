# 第 10 章 实现 batched prefill

## 中心思想与范围

本章把单请求 prefill 扩展为变长输入 batch，围绕 padding side、attention mask、最后有效位置 logits 和批量 tokenizer/model 接口，说明如何让不同长度的输入正确参与同一次计算。

## 结构与知识范围

### 10.0 本讲范围与资料

本节界定本章的学习范围与责任边界：把单请求 prefill 扩展为变长输入 batch，围绕 padding side、attention mask、最后有效位置 logits 和批量 tokenizer/model 接口，说明如何让不同长度的输入正确参与同一次计算。

### 10.1 为什么需要 batched prefill

这样能提高 GPU 利用率，尤其是在多个 prompt 长度接近时。

### 10.2 最小输入示例

模型需要张量输入，不能直接输入三个不同长度的 list。因此要 padding 到同一长度。

### 10.3 padding_side：左 padding 还是右 padding

很多生成场景更偏向左 padding，因为每个序列的最后一个真实 token 对齐在最右侧，取 `logits[:, -1, :]` 更方便。

### 10.4 tokenizer 批量编码

很多 causal LM 没有单独的 pad token，教学和推理中常用 eos token 作为 pad token。但要注意：pad token 只是填充，不应该被 attention 当成有效上下文。

### 10.5 Batched TokenizerWrapper

我们可以给 `TokenizerWrapper` 增加批量接口。

### 10.6 修改 ModelWrapper 支持 attention_mask

第 9 章的 `ModelWrapper` 已经支持 `past_key_values`。现在 prefill 要支持 padding，所以要传 `attention_mask`。

### 10.7 实现 batched_prefill

如果确定使用左 padding，也可以让 sampler 内部取 `logits[:, -1, :]`。但教学上更推荐保留 `gather_last_token_logits`，因为它能显式处理右 padding 和长度差异。

### 10.8 右 padding 下如何取最后真实位置

然后 sampler 可以对 `[batch_size, vocab_size]` 的 logits 采样。

### 10.9 Sampler 兼容 batch

如果右 padding 输入没有先 gather，sampler 内部取 `logits[:, -1, :]` 就会出错。

### 10.10 生成每个请求的首 token

所以 batched prefill 的结果不能只是一个 tensor，还要回填到 request object。

### 10.11 Request 对象如何保存 prefill 结果

真实 serving engine 还会记录每个请求对应的 cache block，而不是直接把整个 `past_key_values` 放在 request 里。

### 10.12 past_key_values 的 batch 维度

如果用了 padding，cache 的 `max_prompt_len` 包含 padded positions；有效 KV 长度仍然要由 attention mask 或 per-request length 来解释。

### 10.13 padding 带来的浪费

所以生产系统常按长度分桶，或用更高效的变长 attention / packed prefill，减少 padding 浪费。

### 10.14 长 prompt、token budget 和 chunked prefill

如果一个请求 prompt 很长，把它和短请求放在同一个 prefill batch 里，会拖慢整个 batch。

### 10.15 最小完整代码骨架

但只要后续要兼容右 padding、packed prefill 或复杂 request state，显式 gather 最后真实位置会更稳。

### 10.16 和生产 engine 的差距

但它已经把多个 prompt 合成 batch，完成了从单请求到多请求执行的第一步。

### 10.17 常见误区

真正执行前还要 padding、attention mask、设备放置、logits 位置选择和 cache 管理。

### 10.18 面试追问

本节集中追问“Batched prefill 的目标是什么”、“为什么不同长度 prompt 需要 padding”、“attention mask 在 batched prefill 中有什么作用”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 10.19 小练习

本节围绕“实现 batched prefill”安排教学实现、机制推理、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 10.20 本章小结

Batched prefill 把多个 prompt 合并成一个 batch，一次模型 forward 得到每个请求的首 token logits 和初始 KV Cache。关键难点包括 padding、attention mask、最后真实 token logits 的选择、batch 维度上的 cache 理解，以及长短 prompt 混合带来的 padding 浪费。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md)。
