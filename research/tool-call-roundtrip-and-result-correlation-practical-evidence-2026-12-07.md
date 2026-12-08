# 工具调用往返与结果关联：接口证据和教学支架

研究日期：2026-12-07

适用范围：第二十二册第二章；核对工具调用请求、客户端执行结果、调用标识、消息历史延续和错误回传。API 字段随端点及版本变化，正文应把字段作为供应商合同呈现。

## 核心证据

| 主张 | 证据与来源 | 支持范围与边界 |
| --- | --- | --- |
| 工具调用是应用与模型之间的多步交互：请求带工具声明，模型可返回调用请求，应用执行后回送结果，模型再给最终回答或提出后续调用。 | OpenAI [Function calling](https://developers.openai.com/api/docs/guides/function-calling)；University of Maryland CMSC389A [Tool Use in LLMs](https://www.cs.umd.edu/class/fall2026/cmsc389A/tool-use.html) 的课程说明、消息轨迹和练习 | OpenAI 文档是 API 主张依据；课程材料支持教学顺序和消息轨迹的呈现，不取代具体 API 文档。不同 API 对调用和结果使用不同消息结构。 |
| OpenAI Chat Completions 的模型调用对象有 `tool_calls[].id`，工具结果用 `tool_call_id` 对应；一次响应可以没有调用、一个调用或多个调用。 | OpenAI [Function calling](https://developers.openai.com/api/docs/guides/function-calling)；[Create chat completion API 参考](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) | 适用于 Chat Completions 工具调用合同；不应直接套用到 Responses。模型产生的参数仍须由应用校验，不能把结构化输出当作授权。 |
| OpenAI Responses 的 `function_call` 同时可能包含输出项 `id` 与结果关联用的 `call_id`；回送 `function_call_output` 时使用该调用的 `call_id`。手动维护历史时还需按文档保留/续接先前响应内容。 | OpenAI [Function calling](https://developers.openai.com/api/docs/guides/function-calling)；[Create a model response API 参考](https://developers.openai.com/api/reference/resources/responses/methods/create)；[Conversation state](https://developers.openai.com/api/docs/guides/conversation-state?api-mode=responses) | 不同状态管理方式的历史承载方式不同。正文只说明需依据端点连续提供相关上下文，不将某个 SDK 示例写成唯一方式。 |
| Anthropic Messages 用 assistant `tool_use.id` 与 `tool_result.tool_use_id` 关联；客户端往返须保留原 assistant 调用消息，并为调用返回匹配结果。失败可用 `is_error` 标示；模型可能再次调用，应用须限制循环。 | Anthropic [Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls) | 这些字段和错误语义是 Anthropic Messages 合同；不能外推成跨平台通用的 `is_error` 字段。重试上限由应用控制。 |
| Gemini Interactions 用 `function_call.id` 关联 `function_result.call_id`；官方示例展示通过 `previous_interaction_id` 延续交互。 | Google AI Studio [Function calling with the Gemini API](https://aistudio.google.com/docs/function-calling) | 仅按当前 Interactions 示例描述；不与其他 Gemini API 模式混为一谈。 |

## 教学与工程边界

UMD 的工具调用课程按模型响应、应用执行、结果回传和下一轮生成追踪消息，并将 tool block 当作 assistant 消息中的结构化块处理。这个组织方式适合本章用“订单查询”走一遍调用标识；它是教学支架，不是生产效果证据。

本轮检索未找到针对“跨供应商调用 ID 关联”具有可复现任务、版本、基线和结果数据的生产案例，因此正文不声称某字段方案能提升延迟、成功率或可靠性。实践建议限于官方接口合同直接支持的动作：按字段对应结果、保留所需对话上下文、识别工具失败，并由应用限制调用轮数。复杂并发、恢复和执行可靠性由后续章节处理。

## 维护提示

本页的 OpenAI、Anthropic、Gemini 文档均为持续更新的 API 页面。字段或交互模式变化时，应重新核对具体端点、API 模式和 SDK 版本；课程内容仅用于教学组织，不作为字段验收依据。
