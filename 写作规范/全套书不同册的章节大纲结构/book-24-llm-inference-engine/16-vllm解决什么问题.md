# 第 16 章 vLLM 解决什么问题

## 中心思想与范围

本章从 MiniEngine 的能力边界解释 vLLM 面对的问题，聚焦 PagedAttention、KV block 管理、continuous batching 与调度如何应对变长请求、缓存碎片和动态批处理，并区分论文贡献与版本实现。

## 结构与知识范围

### 16.0 本讲范围与资料

本节界定本章的学习范围与责任边界：从 MiniEngine 的能力边界解释 vLLM 面对的问题，聚焦 PagedAttention、KV block 管理、continuous batching 与调度如何应对变长请求、缓存碎片和动态批处理，并区分论文贡献与版本实现。

### 16.1 为什么要从 MiniEngine 过渡到 vLLM

本节从 MiniEngine 已具备的基础链路及其批处理、KV 管理和调度限制出发，说明转向 vLLM 所要解决的并发、显存效率与请求动态变化问题。

### 16.2 vLLM 的核心定位

它不是完整 AI Infra，也不是完整企业推理平台。它可以提供 HTTP server 和 API 兼容能力，但它的核心价值仍然在模型执行、调度和内存管理。

### 16.3 vLLM 之前的痛点

其中 `A_t` 是第 `t` 轮仍在 decode 的请求数。可以用几类问题理解 vLLM 的架构动机：KV block 如何分配和回收，scheduler 每轮选择哪些请求，兼容前缀如何复用，请求结束或失败后怎样清理状态，以及运行指标如何揭示瓶颈。

### 16.4 PagedAttention 解决什么

它的直觉来自操作系统虚拟内存分页：不要要求一个请求的 KV Cache 在物理显存中连续存放，而是把 KV Cache 切成固定大小的 block，通过映射表把逻辑 token 位置映射到物理 block。

### 16.5 Continuous Batching 解决什么

Continuous batching，也叫 iteration-level scheduling，解决动态请求流问题。

### 16.6 vLLM 和 MiniEngine 的对比

这个对比能帮助你理解 vLLM 不是“更复杂的 generate”，而是把 MiniEngine 的痛点系统工程化解决。

### 16.7 vLLM 不只是 PagedAttention

面试里只说“vLLM 用 PagedAttention 提升吞吐”是不够的。要能讲请求如何进入、如何分配 block、如何调度 prefill/decode、如何释放 cache。

### 16.8 vLLM 的请求视角

这和我们前面写的 MiniEngine 生命周期相同，只是每个环节更精细、更高效。

### 16.9 为什么 KV Cache 是 vLLM 的核心

LLM serving 的显存大头通常包括模型权重和 KV Cache。

### 16.10 为什么调度是 vLLM 的核心

只有 KV Cache 管理还不够。请求还需要被合理调度。

### 16.11 vLLM 适合什么场景

例如，极致低延迟单请求、特定硬件上的 TensorRT-LLM 优化、复杂结构化生成和 agent runtime，也可能选择其他框架或组合方案。

### 16.12 vLLM 与其他 runtime 的关系

vLLM 的优势在于通用 LLM serving、PagedAttention、continuous batching、生态和易用性。

### 16.13 如何阅读 vLLM 源码

例如看到 block table，就问：它是不是把逻辑 token block 映射到物理 KV block？看到 scheduler，就问：它这轮选择了哪些 prefill 和 decode？

### 16.14 常见误区

vLLM 的核心是 serving engine：KV Cache 管理、调度、batching、worker/executor 和 streaming，不是简单加速单次 generate。

### 16.15 面试追问

本节集中追问“vLLM 主要解决什么问题”、“为什么 KV Cache 管理是 LLM serving 的核心”、“PagedAttention 的直觉是什么”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 16.16 小练习

本节围绕“vLLM 解决什么问题”安排架构或状态图、机制解释、机制推理等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 16.17 本章小结

vLLM 解决的不是“如何调用模型生成文本”这么简单的问题，而是高并发 LLM serving 的系统问题：KV Cache 如何高效管理，请求如何动态调度，finished 请求如何释放资源，新请求如何加入运行中的 batch，显存如何更高效利用。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-vllm-scheduler-kv-evidence-2026-12-02.md)。
