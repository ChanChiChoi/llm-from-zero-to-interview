# 第 44 章 nano-vLLM 学习路线

## 中心思想与范围

本章把 nano-vLLM 作为轻量教学项目来阅读，围绕入口、engine、scheduler、sequence、block manager 和 model runner 等模块映射前面学过的生成、KV 与调度机制，并注明项目版本和实现简化。

## 结构与知识范围

### 44.0 本讲范围与资料

本节界定本章的学习范围与责任边界：把 nano-vLLM 作为轻量教学项目来阅读，围绕入口、engine、scheduler、sequence、block manager 和 model runner 等模块映射前面学过的生成、KV 与调度机制，并注明项目版本和实现简化。

### 44.1 本章目标

本节列出本章的可检验目标，涵盖：为什么 nano-vLLM 适合作为 vLLM-like 源码入门；阅读 nano-vLLM 应该按什么顺序；LLM、LLMEngine、Scheduler、Sequence、BlockManager、ModelRunner 分别对应推理框架里的什么模块；如何从一次 generate() 调用追踪到 prefill、decode、KV cache 和 sampling；如何通过 nano-vLLM 理解 continuous batching 和 block-based KV 管理。

### 44.2 先明确学习目标

读教学项目源码，最忌讳两件事 需要关注：多租户；分布式控制面；复杂异步 streaming；完整 OpenAI-compatible API。

### 44.3 推荐先看项目结构

本节通过对照表梳理“推荐先看项目结构”，围绕nano-vLLM 模块、推理框架概念、重点问题等维度分析机制差异和适用条件。

### 44.4 推荐阅读顺序

线上排查推理问题时，你通常也不会先看模型层，而是先问：请求有没有进来？排队多久？

### 44.5 第一遍：只追踪一次 generate

第一遍阅读只做一件事：追踪一次 `generate()`。

### 44.6 第二遍：读 Sequence

`Sequence` 是理解 serving engine 的关键。

### 44.7 第三遍：读 Scheduler

Scheduler 是 serving engine 的大脑。

### 44.8 第四遍：读 Block Manager

如果你能从 nano-vLLM 的 block manager 讲到生产级 vLLM 的 PagedAttention，就说明已经抓住了主线。

### 44.9 第五遍：读 Model Runner

`ModelRunner` 是 engine 和模型之间的桥。

### 44.10 第六遍：读 Attention

读 attention 时，重点不是重新学习 attention 公式，而是搞清楚 KV cache 如何被访问。

### 44.11 第七遍：读 Sampler

扩展功能时，sampler 接口就是一个合适的切入点：它把模型 logits 与具体采样策略隔开，也为后续的请求级参数、结构化输出和推测解码保留了替换空间。

### 44.12 第八遍：读模型结构

最后再看 models/qwen3. 需要关注：embedding；decoder layers；attention 层如何接收 position 和 KV cache；MLP。

### 44.13 把 nano-vLLM 映射回本书前面章节

本节通过对照表梳理“把 nano-vLLM 映射回本书前面章节”，围绕本书章节、nano-vLLM 观察点等维度分析机制差异和适用条件。

### 44.14 一轮 Engine Step 应该怎么理解

这就是 continuous batching 的核心。

### 44.15 读 Prefix Cache 时看什么

nano-vLLM 支持 prefix caching，这是连接 vLLM 和 SGLang 思想的重要入口。

### 44.16 读 Tensor Parallel 时看什么

nano-vLLM 也可以作为 tensor parallel 入门。

### 44.17 nano-vLLM 和生产级 vLLM 的差距

nano-vLLM 的价值在于小，不在于完整 需要关注：API server 能力不足；异步 streaming 能力不足；多模型、多 LoRA、多租户能力不足；调度策略相对简单。

### 44.18 适合做的改造练习

把离线 `generate()` 包一层服务接口，理解 offline inference 和 online serving 的差异。

### 44.19 适合写进简历的项目描述

如果你基于 nano-vLLM 做过改造，可以这样写项目描述 需要关注：你读了哪些模块；你画出了什么请求路径；你改了什么策略；你压测了什么指标。

### 44.20 面试官会怎么问

回答要点：适合学习 vLLM-like serving engine 的核心骨架，包括 LLM API、engine loop、sequence state、scheduler、KV block manager、model runner、attention 和 sampler。它代码量小，便于从一次 generate 调用追踪到 prefill、decode、KV cache 和 sampling。

### 44.21 标准回答模板

本节梳理“你怎么通过 nano-vLLM 学 vLLM”的回答范围，聚焦把 nano-vLLM 作为轻量教学项目来阅读，围绕入口、engine、scheduler、sequence、block manager 和 model runner 等模块映射前面学过的生成、KV 与调度机制，并注明项目版本和实现简化。

### 44.22 小练习

本节围绕“nano-vLLM 学习路线”安排架构或状态图、机制解释、教学实现、负载与指标实验等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 44.23 本章总结

它的价值不是完整复刻生产级 vLLM，而是用较小代码展示 serving engine 的核心骨架：`LLM` API、engine loop、sequence state、scheduler、block manager、model runner、attention 和 sampler。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-teaching-projects-evidence-2026-12-02.md)。
