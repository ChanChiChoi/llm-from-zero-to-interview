# 第二十二册第 20 章：Function Calling 与 MCP 边界证据

核验日期：2026-12-07

## 本章新增核验点

1. Provider Function Calling 是模型 API 与应用之间的调用往返。以 OpenAI Responses API 为例，模型输出 `function_call` 项，应用执行后用 `function_call_output` 和原 `call_id` 回填；Anthropic Messages 与 Gemini Interactions 采用各自不同的内容块/step 及结果关联字段。因此字段示例必须标明供应商和端点，不能写成跨 API 通用格式。
2. MCP Tools 规范定义 Client 侧的 `tools/list` 和 `tools/call`，工具描述包含 `name` 与 `inputSchema`，调用结果使用 MCP 自己的 JSON-RPC 响应合同。其 JSON-RPC request ID 对应 MCP 一次请求/响应，不等于 provider 的会话调用 ID。
3. 当前规范允许 MCP Server 的可见工具集合按请求凭据/授权范围变化；Client 和 Host 的工具筛选与缓存必须考虑实际认证主体。模型产生的参数或 schema 合规不能替代 Host/Server 的身份、租户、资源、业务授权检查。
4. Host 可把 MCP 工具投影成模型工具，但 schema 字段支持、名称、调用标识、结果内容类型和错误表达在两种合同之间可能不等价。适配层需保留映射并在 Server 侧保留最终验证。
5. 具体集成的执行位置存在产品差异。OpenAI Agents SDK 文档同时介绍 Hosted MCP 与应用本地连接 MCP Server 的路径；它们移动的是连接、凭据、审批和观测责任，不能当成所有 MCP Host 的统一运行方式。

## 主要证据

| 证据级别 | 来源 | 支持的结论 |
| --- | --- | --- |
| A：当前协议规范 | [MCP 2026-07-28 Server Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) | 工具声明、`tools/list`、`tools/call`、结果内容与 `isError`、按授权凭据变化的可见集合。 |
| A：当前 API 官方指南 | [OpenAI Function Calling](https://developers.openai.com/api/docs/guides/function-calling) | 模型/API 与应用的多步工具调用流程；Responses `function_call`/`function_call_output` 与 `call_id` 示例；strict schema 是该 API 的行为。 |
| A：当前 API 官方指南 | [Anthropic Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls) | Messages API 用 `tool_use` 和 `tool_result` 内容块关联客户端工具调用；错误由 `is_error` 表达。 |
| A：当前 API 官方指南 | [Gemini Function Calling](https://aistudio.google.com/docs/function-calling) | Interactions API 使用 `function_call` / `function_result` step，回填时提供调用 ID；接口历史/状态管理依该 API 合同。 |
| A：官方 SDK 集成说明 | [OpenAI Agents SDK MCP](https://openai.github.io/openai-agents-python/mcp/) | Hosted MCP 与应用本地 stdio/HTTP 连接的产品实现差异；由 API 托管时连接由 Responses API 持有。 |

## 边界

- API 字段、Hosted MCP 能力、SDK 行为会随版本变化；正文的精确字段例子绑定上表的官方端点，后续更新需重新核对。
- 本轮没有运行 MCP Server 或模型 API 集成，也没有测量延迟、token 或成功率；正文仅给出应测量的工程指标，不声称确定的性能收益。
- 简化的 MCP 调用链用于讲清角色和消息边界，不是包含所有现代协议 `_meta` 字段的可直接发送报文。
