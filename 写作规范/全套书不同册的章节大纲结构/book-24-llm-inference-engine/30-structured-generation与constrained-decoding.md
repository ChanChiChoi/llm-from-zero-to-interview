# 第 30 章 Structured Generation 与 Constrained Decoding

## 中心思想与范围

本章解释 structured generation/constrained decoding 如何把 JSON schema 或 grammar 约束转为 token-level 合法集合，追踪 grammar state 与 tokenizer 边界的交互，区分格式合法、语义正确和工具权限。

## 结构与知识范围

### 30.0 本讲范围与资料

本节界定本章的学习范围与责任边界：解释 structured generation/constrained decoding 如何把 JSON schema 或 grammar 约束转为 token-level 合法集合，追踪 grammar state 与 tokenizer 边界的交互，区分格式合法、语义正确和工具权限。

### 30.1 本章目标

本节列出本章的可检验目标，涵盖：为什么“prompt 里要求输出 JSON”不等于可靠结构化输出；Structured generation 和后处理 parse/retry 的区别；Constrained decoding 在 logits 到 token 的哪个阶段生效；JSON schema、regex、EBNF、structural tag 分别适合什么场景；Grammar state、valid token mask、sampler 的关系。

### 30.2 为什么结构化输出重要

LLM 在应用里经常不是最终用户直接阅读的聊天机器人，而是系统链路中的一个组件。

### 30.3 后处理和重试的问题

一次失败可能让请求多跑一遍，TTFT 和 E2E latency 都变差。

### 30.4 Constrained decoding 的核心流程

这就是 structured output 属于 runtime 的原因：它直接参与 token selection。

### 30.5 Grammar state 是什么

Grammar state 表示当前已经生成的 token prefix 在约束规则中的位置。

### 30.6 Token-level 约束比字符级约束更难

Tokenizer 可能把 `Paris` 切成一个 token，也可能切成多个 token；不同模型 tokenizer 不一样。

### 30.7 SGLang 支持哪些结构化约束

不同 backend 支持的约束类型和性能特点可能不同。

### 30.8 JSON schema

JSON schema 适合定义结构化对象 需要关注：信息抽取；表单填充；函数参数；评测结果。

### 30.9 Regex

如果只是要模型输出 A/B/C/D，regex 或 choices 比 JSON schema 更轻。

### 30.10 EBNF grammar

本节围绕“EBNF grammar”梳理：DSL 生成；简化 SQL 片段；命令语言；固定格式推理步骤。

### 30.11 Structural tag

它的直觉是：当模型触发某个 begin tag 时，中间内容必须满足某个 schema，然后以 end tag 结束。

### 30.12 Choices

如果任务可以表达成 choices，不要上来就用复杂 JSON schema。越简单的约束通常越稳定、越快、越容易调试。

### 30.13 Structured output 在请求里怎么传

关键是：这些参数最终都会进入 runtime 的 grammar backend，而不是只作为 prompt 文本。

### 30.14 Runtime 内部执行链路

如果 token 生成了，但 grammar state 没更新，下一步 mask 就会错。

### 30.15 Grammar mask 和 sampler 的顺序

常见直觉是：grammar mask 应该在最终采样前生效，保证非法 token 不会被采到。

### 30.16 如果合法 token 集合为空怎么办

理论上，grammar backend 应该避免进入无合法 token 状态。

### 30.17 Constrained decoding 不保证事实正确

Constrained decoding 只能保证形式合法，不保证内容正确。

### 30.18 Prompt 仍然重要

即使用了 constrained decoding，也应该在 prompt 中明确说明输出格式。

### 30.19 Structured output 对性能的影响

因此线上要监控 structured output 请求占比、grammar compile latency、mask latency 和失败率。

### 30.20 对 scheduler 的影响

Scheduler 如果完全把它当普通 decode 请求，可能低估 decode step latency。

### 30.21 Streaming 下的结构化输出

Structured output 和 streaming 可以一起使用，但要注意用户看到的是逐步形成的结构。

### 30.22 Tool call 和 agent 的关系

Agent 场景中，structured output 很关键。

### 30.23 和 RadixAttention 的关系

Structured output 和 RadixAttention 是不同层面的优化。

### 30.24 常见错误

Grammar backend 必须和当前模型 tokenizer 对齐，否则 valid token mask 可能不正确。

### 30.25 如何选择约束方式

本节围绕“如何选择约束方式”梳理：固定分类：choices；简单格式：regex；标准对象：JSON schema；自定义语法：EBNF。

### 30.26 调试 structured output

排查结构化输出问题，可以按下面顺序 需要关注：确认请求是否真的传入 json_schema、regex、ebnf 或 structural_tag；确认 grammar backend 是否支持该约束类型；确认 schema 或 grammar 本身合法；确认 tokenizer 与模型一致。

### 30.27 面试官会怎么问

回答要点：它是在每一步 decode 时根据 grammar state 计算合法 token 集合，把非法 token logits mask 成负无穷，让 sampler 只能选择满足 JSON schema、regex、EBNF 等约束的 token。

### 30.28 标准回答模板

本节梳理“SGLang structured generation 怎么实现”的回答范围，聚焦解释 structured generation/constrained decoding 如何把 JSON schema 或 grammar 约束转为 token-level 合法集合，追踪 grammar state 与 tokenizer 边界的交互，区分格式合法、语义正确和工具权限。

### 30.29 小练习

本节围绕“Structured Generation 与 Constrained Decoding”安排请求流程图、机制解释、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 30.30 本章总结

Structured generation 是复杂 LLM 应用走向生产的关键能力。它解决的不是“模型会不会说人话”，而是“模型输出能不能被程序可靠消费”。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-sglang-runtime-agent-evidence-2026-12-02.md)。
