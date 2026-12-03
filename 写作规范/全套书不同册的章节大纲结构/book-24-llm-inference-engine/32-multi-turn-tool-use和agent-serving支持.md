# 第 32 章 Multi-turn、Tool Use 和 Agent Serving 支持

## 中心思想与范围

本章把单轮生成扩展为带历史、分支与工具调用的多轮 agent serving，说明 chat template、tool schema/parser、工具权限执行、结果回灌、prefix reuse 与流式状态如何协作并受安全边界约束。

## 结构与知识范围

### 32.0 本讲范围与资料

本节界定本章的学习范围与责任边界：把单轮生成扩展为带历史、分支与工具调用的多轮 agent serving，说明 chat template、tool schema/parser、工具权限执行、结果回灌、prefix reuse 与流式状态如何协作并受安全边界约束。

### 32.1 本章目标

本节列出本章的可检验目标，涵盖：Multi-turn chat 在 runtime 中为什么不是普通单请求；Tool use 的请求、生成、解析、执行、回灌流程是什么；SGLang tool parser、structured output、tool_choice 分别解决什么问题；Agent serving 为什么会产生多次 generation 和树状 prefix sharing；RadixAttention 如何帮助多轮和 agent trajectory 复用 KV cache。

### 32.2 从单轮 chat 到多轮状态

从 OpenAI-compatible API 看，请求是 `messages` 列表。

### 32.3 多轮 chat 的 runtime 状态

很多系统会把应用层状态放在上层服务或 agent framework 中，而 SGLang Runtime 负责高效执行每次 generation。

### 32.4 Chat template 为什么影响 cache

Multi-turn serving 的 cache 命中率，很多时候不是 runtime 算法问题，而是 prompt 拼接稳定性问题。

### 32.5 Tool use 的基本流程

注意：工具执行通常不在 LLM runtime 内部完成。

### 32.6 Tool schema 是什么

在 SGLang 中，tool use 可以结合 tool parser、chat template、structured output 和 tool choice 来实现更可靠的函数调用。

### 32.7 Tool parser 的作用

有的输出 JSON。 有的输出特殊 tag。

### 32.8 Tool choice

SGLang 文档提到 tool_choice 可通过 EBNF grammar 等方式实现更可靠的工具调用行为。

### 32.9 Tool call 的结构化约束

本节围绕“Tool call 的结构化约束”梳理：JSON schema 约束 arguments；Structural tag 约束 begin/end 标签；EBNF 约束 tool_choice；Parser 解析模型专属格式。

### 32.10 工具执行不等于模型推理

Tool use 往往跨越 LLM runtime 和应用系统边界。

### 32.11 Agent loop 是什么

Agent loop 是多轮 tool use 的泛化。

### 32.12 Agent trajectory 的 prefix sharing

只对新增 observation 和下一轮 user/tool message 后的 suffix 做计算。

### 32.13 Agent serving 和普通 chat serving 的差异

因此 agent serving 不能只按单次 chat completion 的 QPS 来评估。

### 32.14 Scheduler 面临的新问题

同一个 agent session 的后续 generation 如果打到同一个 runtime，更容易命中 prefix cache。

### 32.15 Session-aware routing

在多副本 serving 中，同一个 session 如果每轮都打到不同 runtime，prefix cache 命中会变差。

### 32.16 Context growth 和裁剪

如果每轮裁剪策略不稳定，token prefix 会变化，cache 命中下降。

### 32.17 Tool result 回灌

工具结果通常作为 `role=tool` message 回到模型上下文。

### 32.18 Tool errors 和恢复

Serving runtime 需要支持 abort、timeout 和资源清理。

### 32.19 Parallel tool calls

Parallel tool calls 能降低 agent wall-clock latency，但会增加外部系统压力和错误处理复杂度。

### 32.20 Agent search 和分支

这类 workload 比普通 chat 更接近 SGLang 论文里的复杂 LLM programs。

### 32.21 Agent serving 的指标

这些指标要分层看，否则很难判断慢在模型、runtime、工具还是 agent 逻辑。

### 32.22 安全边界

Tool use 和 agent serving 必须考虑安全。

### 32.23 和 speculative decoding 的关系

Agent 场景中 speculative decoding 可能有帮助，也可能收益有限。

### 32.24 和 structured output 的关系

Tool use 几乎天然需要 structured output。

### 32.25 和 RadixAttention 的关系

Multi-turn、tool use 和 agent serving 都是 RadixAttention 的典型收益场景。

### 32.26 常见工程坑

后果：token prefix 变化，cache 命中率下降。

### 32.27 面试官会怎么问

回答要点：Agent workload 包含多次 generation、工具调用、结构化输出、多轮历史和分支控制流。SGLang 的 frontend/runtime 协同、RadixAttention、structured output、scheduler 能更好地表达和执行这些复杂 LLM programs。

### 32.28 标准回答模板

本节梳理“SGLang 如何支持 multi-turn、tool use 和 agent serving”的回答范围，聚焦把单轮生成扩展为带历史、分支与工具调用的多轮 agent serving，说明 chat template、tool schema/parser、工具权限执行、结果回灌、prefix reuse 与流式状态如何协作并受安全边界约束。

### 32.29 小练习

本节围绕“Multi-turn、Tool Use 和 Agent Serving 支持”安排架构或状态图、机制解释、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 32.30 本章总结

Multi-turn、tool use 和 agent serving 是 SGLang 问题意识的集中体现：LLM 应用正在从单次生成变成多步、有状态、有工具、有分支的程序。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-sglang-runtime-agent-evidence-2026-12-02.md)。
