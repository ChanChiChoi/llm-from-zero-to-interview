# 第 27 章 SGLang Runtime 总览

## 中心思想与范围

本章建立 SGLang runtime 的请求路径地图，说明 OpenAI/native/offline/frontend 入口如何进入请求状态、tokenizer、scheduler、engine、worker、KV/radix cache、输出与 metrics，并区分稳定抽象和版本实现。

## 结构与知识范围

### 27.0 本讲范围与资料

本节界定本章的学习范围与责任边界：建立 SGLang runtime 的请求路径地图，说明 OpenAI/native/offline/frontend 入口如何进入请求状态、tokenizer、scheduler、engine、worker、KV/radix cache、输出与 metrics，并区分稳定抽象和版本实现。

### 27.1 本章目标

本节列出本章的可检验目标，涵盖：SGLang Runtime 在整个 SGLang 系统中的位置；OpenAI-compatible API、native API、offline engine 和 frontend language 的关系；一个请求在 SGLang Runtime 内部会经过哪些模块；Scheduler 为什么要同时理解 prefill、decode、cache 和 grammar；RadixAttention、memory pool、model runner、sampler 分别负责什么。

### 27.2 先给一张总览图

第一，SGLang Runtime 不只是 HTTP server。HTTP server 只是入口，真正复杂的是后面的调度、cache、模型执行和采样。

### 27.3 Runtime 在 SGLang 系统中的位置

因此，SGLang 的关键设计不是“前端语法好用”或“后端 serving 快”二选一，而是前后端协同。

### 27.4 SRT 是什么

SGLang Runtime 常被简称为 SRT，可以理解为 SGLang 的 serving runtime。

### 27.5 四种入口：OpenAI API、native API、offline engine、frontend language

native API 可以直接传 `text`、`input_ids`、`sampling_params`、`stream`、structured output 参数等。

### 27.6 请求进入 runtime 后发生什么

本节围绕“请求进入 runtime 后发生什么”梳理：更强调跨请求、跨 generation 调用的 prefix cache reuse；更强调复杂程序产生的并行和分支；更强调 structured output 是 runtime decoding 的一部分；更强调 native API、offline engine、frontend language 共享同一套执行后端。

### 27.7 Request state：请求不是一段字符串

因为 decode 是逐 token 进行的。一个请求不会一次 forward 完就结束，而是在很多 scheduler iteration 中不断被调度、生成、暂停、继续和最终释放。

### 27.8 Tokenization 和 chat template

如果同一个对话历史，因为 chat template、空格、特殊 token、system prompt 拼接方式不同，生成出的 token 序列不同，那么 prefix cache 就无法命中。

### 27.9 Sampling params：生成行为如何进入 runtime

所以 scheduler 做决策时，不能只看 prompt 长度，也要考虑输出长度预算、结构化约束和请求是否接近完成。

### 27.10 Scheduler 的核心职责

Scheduler 是 runtime 的中枢 需要关注：等待队列中的新请求；已经完成 prefill、正在 decode 的请求；长 prompt prefill 对 decode 的影响；KV cache 剩余空间。

### 27.11 Prefill 调度

如果没有 prefix cache，prompt 有多少 token，prefill 就要计算多少 token。

### 27.12 Decode 调度

Continuous batching 的核心就是：每一轮都重新组织 batch，让完成的请求退出，让新的请求进入，尽量保持 GPU 忙碌。

### 27.13 Memory pool：KV cache 从哪里来

SGLang Runtime 需要为请求分配 KV cache 空间，用来保存每层 attention 的 key/value。

### 27.14 RadixAttention 在 runtime 中的位置

RadixAttention 不是 attention kernel 本身，而是一套自动 KV cache reuse 机制。

### 27.15 Model runner 负责什么

它负责把 scheduler 选出的 batch 转成模型可执行的张量，然后调用 attention、MLP、norm、logits head 等计算。

### 27.16 Attention backend 和 kernel

Runtime 的性能很大程度取决于 attention backend。

### 27.17 Sampler：logits 到 token

如果设置 structured output，sampler 还必须考虑当前 grammar state 下哪些 token 合法。

### 27.18 Structured output 在 runtime 里的位置

SGLang 支持用 JSON schema、regex、EBNF、structural tag 等方式约束输出。

### 27.19 Streaming 输出

生成 token 后，runtime 需要把 token 转成文本增量，并通过 SSE、HTTP chunk 或其他协议返回。

### 27.20 Offline engine 为什么重要

从架构上看，offline engine 的价值是把 runtime 能力从“必须通过 HTTP server 使用”中解耦出来。

### 27.21 SGLang Runtime 和 vLLM Runtime 的相似点

SGLang Runtime 和 vLLM Runtime 有很多相似点。

### 27.22 SGLang Runtime 和 vLLM Runtime 的差异点

这不是绝对边界。两个项目都在演进，也会互相吸收能力。

### 27.23 一个请求的端到端例子

这个例子说明：一个看似简单的 JSON 输出请求，会经过 scheduler、cache、model runner、sampler 和 grammar backend 多个模块。

### 27.24 SGLang Runtime 的关键指标

如果线上服务慢，不要只看 QPS。要按这几层拆，才能知道慢在 tokenize、queue、prefill、decode、grammar mask、streaming 还是网络。

### 27.25 常见误解

不对。OpenAI-compatible API 只是入口之一，runtime 的核心是调度、cache、模型执行和采样。

### 27.26 面试官会怎么问

回答要点：入口包括 OpenAI-compatible API、native `/generate`、offline engine 和 frontend language；进入 runtime 后经过 request parsing、tokenization、scheduler、RadixAttention、memory pool、model runner、sampler、grammar backend 和 streaming output。

### 27.27 标准回答模板

本节梳理“SGLang Runtime 是怎么工作的”的回答范围，聚焦建立 SGLang runtime 的请求路径地图，说明 OpenAI/native/offline/frontend 入口如何进入请求状态、tokenizer、scheduler、engine、worker、KV/radix cache、输出与 metrics，并区分稳定抽象和版本实现。

### 27.28 小练习

本节围绕“SGLang Runtime 总览”安排架构或状态图、机制解释、场景推演等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 27.29 本章总结

SGLang Runtime 是 SGLang 的执行核心。它不是简单的 HTTP wrapper，也不是单独一个 RadixAttention 数据结构，而是一套完整的 LLM serving engine。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-sglang-runtime-agent-evidence-2026-12-02.md)。
