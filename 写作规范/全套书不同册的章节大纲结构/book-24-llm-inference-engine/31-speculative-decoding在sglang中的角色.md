# 第 31 章 Speculative Decoding 在 SGLang 中的角色

## 中心思想与范围

本章在 SGLang serving 情境下讲清 speculative decoding 的 draft/propose、target verify、接受长度和输出提交，区分 greedy 与随机采样下的正确性条件，并分析额外计算、临时 KV 状态和 workload 对收益的影响。

## 结构与知识范围

### 31.0 本讲范围与资料

本节界定本章的学习范围与责任边界：在 SGLang serving 情境下讲清 speculative decoding 的 draft/propose、target verify、接受长度和输出提交，区分 greedy 与随机采样下的正确性条件，并分析额外计算、临时 KV 状态和 workload 对收益的影响。

### 31.1 本章目标

本节列出本章的可检验目标，涵盖：Speculative decoding 主要解决 decode 阶段什么问题；Draft model、target model、verify、accept length 分别是什么；为什么 speculative decoding 通常优化 TPOT，而不是 prefill；SGLang 中 EAGLE、EAGLE3、MTP、Standalone、NGRAM 等方案的大致定位；接受率、draft 成本、verify 成本如何共同决定收益。

### 31.2 为什么 decode 阶段慢

Prefill 可以通过 batching、prefix cache、RadixAttention、chunked prefill 等优化减少重复计算。

### 31.3 核心思想：先猜，再验

如果 draft 猜得准，一轮 target verify 可以接受多个 token。

### 31.4 Draft 和 target

但现代 serving engine 中，draft source 不一定是普通小模型，也可能是 EAGLE、MTP、NGRAM 等不同机制。

### 31.5 Verify 和 accept length

如果 accept length 经常是 0 或 1，speculative decoding 可能不但没收益，还会增加 draft 开销。

### 31.6 为什么它不改变输出分布

经典 speculative decoding 的一个重要目标是：加速的同时保持 target model 的输出分布不变或尽量等价。

### 31.7 最小伪代码

但它已经表达了主干：draft 提案，target 验证，接受前缀。

### 31.8 主要优化什么指标

原因是 prefill 本来就是一次处理 prompt 多 token，而 speculative decoding 解决的是 decode 每轮只出一个 token的问题。

### 31.9 收益取决于什么

Speculative decoding 的收益不是必然的。

### 31.10 接受率为什么会变化

这就是为什么 SGLang 文档中会有 adaptive speculative decoding：真实流量的 accept length 会随时间变化，固定 speculative steps 不一定总是最优。

### 31.11 SGLang 支持的 speculative decoding 类型

本节通过对照表梳理“SGLang 支持的 speculative decoding 类型”，围绕方法、Draft 来源、直觉等维度分析机制差异和适用条件。

### 31.12 EAGLE / EAGLE3 的定位

它的直觉是：用更适合 speculative 的 draft 机制生成候选 token，target model 再验证。

### 31.13 Standalone draft model

Standalone 是最容易理解的 speculative decoding。

### 31.14 NGRAM speculative decoding

它从已有上下文或历史生成中找重复片段，作为 draft tokens。

### 31.15 MTP：Multi-Token Prediction

如果模型结构或权重支持 MTP，就可以把多 token prediction 接入 speculative decoding 流程。

### 31.16 Adaptive speculative decoding

Adaptive speculative decoding 解决的是固定 speculative steps 不适合动态 workload 的问题。

### 31.17 Speculative decoding 和 scheduler

这就是为什么 speculative decoding 不是简单在 sampler 前加一个小模型，而是 runtime 调度路径的一部分。

### 31.18 和 KV cache 的关系

Speculative decoding 对 KV cache 有额外要求。

### 31.19 和 RadixAttention 的关系

但要注意：speculative 生成的未接受 token 不应该插入 RadixAttention 作为可复用正式 prefix。

### 31.20 和 structured output 的关系

原因是 draft token 也必须满足 grammar 约束，否则 target verify 很可能拒绝或 runtime 无法接受。

### 31.21 和 streaming 的关系

如果 speculative round 本身有额外 draft/verify 开销，first token 甚至可能不变或略受影响。

### 31.22 参数调优直觉

`num_steps` 太小：接受率可能高，但每轮前进少。

### 31.23 关键监控指标

如果只看 output tokens/s，可能忽略 p99 变差或显存风险。

### 31.24 常见性能现象

现象三：低 temperature 收益明显，高 temperature 收益下降。

### 31.25 OOM 和显存问题

Speculative decoding 的本质是用额外计算和显存换更少 target decode 轮数。显存不足时，收益可能被反噬。

### 31.26 什么时候适合开启

本节围绕“什么时候适合开启”梳理输出较长、Decode 是主要瓶颈、Draft 接受率高等关键内容，说明其在请求执行或资源管理中的作用。

### 31.27 和 PD 分离的关系

这里先给一个直觉：speculative decoding 主要优化 decode，所以它更直接影响 decode worker 或 decode 资源池。

#### 31.27.1 MTP、EAGLE、NEXTN 与 DSpark：draft 来源要分层

这个公式只用于解释趋势：接受长度越长越有利，draft 越贵越会抵消收益。真实系统还要加入 batch、KV cache、scheduler、streaming、grammar mask 和通信开销。

### 31.28 常见误解

不对。Draft source 只是提出候选，target model 负责验证，最终质量以 target 为准。

### 31.29 面试官会怎么问

回答要点：它用便宜 draft source 先生成多个候选 token，再用 target model 并行验证，若接受多个 token，就相当于一次 target verify 前进多个 token，减少主模型 decode 轮数。

### 31.30 标准回答模板

本节梳理“SGLang 中 speculative decoding 的角色是什么”的回答范围，聚焦在 SGLang serving 情境下讲清 speculative decoding 的 draft/propose、target verify、接受长度和输出提交，区分 greedy 与随机采样下的正确性条件，并分析额外计算、临时 KV 状态和 workload 对收益的影响。

### 31.31 小练习

本节围绕“Speculative Decoding 在 SGLang 中的角色”安排核心逻辑伪代码、机制解释、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 31.32 本章总结

Speculative decoding 的核心是“先猜，再验”。它通过便宜的 draft source 生成候选 token，再用 target model 并行验证，从而在接受率足够高时减少主模型 decode 轮数。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-sglang-runtime-agent-evidence-2026-12-02.md)。
