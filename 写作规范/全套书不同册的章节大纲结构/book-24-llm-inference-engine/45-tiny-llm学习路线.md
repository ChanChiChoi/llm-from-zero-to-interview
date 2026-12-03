# 第 45 章 tiny-llm 学习路线

## 中心思想与范围

本章沿 tiny-llm 的课程/项目路径观察从模型前向到 serving 的能力扩展，区分其模型计算、采样、KV、批处理、分页注意力与应用主题，判断哪些适合作为本册机制学习入口及其硬件边界。

## 结构与知识范围

### 45.0 本讲范围与资料

本节界定本章的学习范围与责任边界：沿 tiny-llm 的课程/项目路径观察从模型前向到 serving 的能力扩展，区分其模型计算、采样、KV、批处理、分页注意力与应用主题，判断哪些适合作为本册机制学习入口及其硬件边界。

### 45.1 本章目标

本节列出本章的可检验目标，涵盖：tiny-llm 和 nano-vLLM 的学习重点有什么不同；为什么 tiny-llm 适合系统工程师学习 LLM inference serving；应该按什么顺序读 tiny-llm 的课程和源码；如何从 attention、RoPE、GQA、RMSNorm、MLP 过渡到完整模型推理；如何从单请求 generate 过渡到 KV cache 和 continuous batching。

### 45.2 tiny-llm 和 nano-vLLM 的区别

本节通过对照表梳理“tiny-llm 和 nano-vLLM 的区别”，围绕项目、更适合学习、阅读主线等维度分析机制差异和适用条件。

### 45.3 tiny-llm 的课程式结构

tiny-llm 的一个优点是路线非常课程化 需要关注：Attention；RoPE positional encoding；Grouped Query Attention；RMSNorm 和 MLP。

### 45.4 推荐阅读顺序

tiny-llm 最好按课程顺序读，而不是按目录随便跳。

### 45.5 第一阶段：从 Attention 开始

这个差异是后面 KV cache、FlashAttention、continuous batching 和 PD 分离的基础。

### 45.6 第二阶段：RoPE 和位置

RoPE 是很多 decoder-only LLM 的关键组件。

### 45.7 第三阶段：Grouped Query Attention

GQA 是现代 LLM serving 非常重要的结构。

### 45.8 第四阶段：RMSNorm 和 MLP

RMSNorm 和 MLP 看起来更偏模型结构，但也影响推理性能。

### 45.9 第五阶段：组装 Qwen-like 模型

读到 Qwen3 model 时，要从组件视角切换到完整 forward 视角。

### 45.10 第六阶段：Generate Response

有了模型 forward，还不等于有推理服务 需要关注：prompt 如何 tokenize；第一次 forward 输入的是完整 prompt 还是最后 token；新 token 如何 append；eos 如何判断。

### 45.11 第七阶段：Sampling

Sampling 把 logits 变成 next token。

### 45.12 第八阶段：KV Cache

KV cache 是从“模型推理”进入“推理系统”的分水岭。

### 45.13 第九阶段：量化 Matmul

tiny-llm 包含 quantized matmul and linear，这是系统工程师很值得看的部分。

### 45.14 第十阶段：FlashAttention

FlashAttention 通过分块和在线 softmax，避免把完整 attention score materialize 到显存。

### 45.15 第十一阶段：Continuous Batching

Continuous batching 是从单请求 generate 到 serving engine 的关键一步。

### 45.16 第十二阶段：Chunked Prefill

Chunked prefill 是处理长 prompt 和 decode 抖动的重要技术。

### 45.17 第十三阶段：Paged Attention

tiny-llm 的第 3 周进入 paged attention，非常适合作为从 fixed KV cache 到 block-based KV cache 的过渡。

### 45.18 tiny-llm 和本书章节映射

可以把 tiny-llm 当成本书前半部分的代码练习索引。

### 45.19 适合做的改造练习

每轮记录 waiting、running、batch size、prefill token 数和 decode request 数。

### 45.20 适合写进简历的项目描述

如果你基于 tiny-llm 做过实战，可以这样写 需要关注：你不是只跑了 demo；你理解每个模型组件的 shape 和推理作用；你知道 KV cache 为什么改变复杂度；你做过 batching、chunked prefill 或 paged attention 相关实验。

### 45.21 常见误区

MLX 是实现环境，真正可迁移的是推理系统思想：KV cache、batching、attention 优化、block 管理。

### 45.22 面试官会怎么问

回答要点：适合从底层实现理解 LLM inference serving 的演进路径：先实现 attention、RoPE、GQA、RMSNorm、MLP、模型加载、generate 和 sampling，再加入 KV cache、量化 matmul、FlashAttention、continuous batching、chunked prefill 和 paged attention。

### 45.23 标准回答模板

本节梳理“你怎么通过 tiny-llm 学推理系统”的回答范围，聚焦沿 tiny-llm 的课程/项目路径观察从模型前向到 serving 的能力扩展，区分其模型计算、采样、KV、批处理、分页注意力与应用主题，判断哪些适合作为本册机制学习入口及其硬件边界。

### 45.24 小练习

本节围绕“tiny-llm 学习路线”安排架构或状态图、机制解释、教学实现、状态机建模等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 45.25 本章总结

它的价值在于把推理系统拆成一条清晰演进线：先实现 attention、RoPE、GQA、RMSNorm、MLP、模型加载、generate 和 sampling，再引入 KV cache、量化 matmul、FlashAttention、continuous batching、chunked prefill 和 paged attention。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-teaching-projects-evidence-2026-12-02.md)。
