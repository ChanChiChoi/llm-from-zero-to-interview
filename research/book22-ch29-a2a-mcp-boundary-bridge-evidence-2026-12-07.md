# 第二十二册第 29 章：A2A 与 MCP 边界、桥接证据

核验日期：2026-12-07

## 本章核验点

1. MCP 的交互参与者是 Host、Host 内的 Client 和提供能力的 Server；常见 Server primitives 包括 Tools、Resources 和 Prompts。官方文档将 Tool 描述为可被模型请求调用的操作、Resource 描述供应用作为上下文的数据、Prompt 描述可发现的消息模板。MCP 不规定 Host 如何使用 LLM 或管理完整业务流程。
2. A2A 的交互对象是 Client 与远端 Agent Server。Agent Card、Message、Task、Part、Artifact 支持发现、任务交互和结果交付；远端可以视为黑盒实现。
3. MCP `2026-07-28` Tasks extension 页面当前标注 Draft，extension ID 为 `io.modelcontextprotocol/tasks`。Client 按请求声明支持后，Server 可选择让 `tools/call` 返回异步 Task handle；当前支持方法是 `tools/call`，后续用 `tasks/get` 轮询，并可使用 `tasks/update`、`tasks/cancel`。Server 是逐请求的 Task 创建方。该合同的跟踪对象附着于 MCP 请求，不等同于 A2A 的多轮 Agent Message/Context/Task/Artifact 数据模型。
4. Function Calling 描述模型 API 与应用之间的函数调用往返；应用侧代码执行函数并把结果回传。它可以在应用内与 MCP 或 A2A 组合，但不取代二者的网络/服务交互合同。
5. 将 Agent Skill 与 MCP Tool、或 MCP Tool 与 A2A 服务互相包装时，调用方需明确处理输入结构、Task/异步状态、Artifact/内容类型、调用者身份和错误类别。

## 主要证据

| 证据级别 | 来源 | 支持的结论 |
| --- | --- | --- |
| A：当前 A2A 版本化规范 | [A2A Protocol v1.0.1 Specification](https://a2a-protocol.org/v1.0.1/specification/) | A2A 对象模型、消息/任务/Artifact 以及服务端与客户端责任。 |
| A：A2A 官方比较指南 | [A2A and MCP](https://a2a-protocol.org/v1.0.1/topics/a2a-and-mcp/) | MCP 的工具/资源连接与 A2A Agent 间协作是互补边界；可以组合但没有唯一部署拓扑。 |
| A：MCP 当前版本架构文档 | [MCP Architecture Overview 2026-07-28](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture) | Host/Client/Server 角色、MCP 关注 context exchange 而不规定 LLM 管理，以及 MCP primitives。 |
| A：MCP 当前版本规范 | [MCP Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) | Tools 的能力发现和调用合同、工具与模型交互边界。 |
| A：MCP 当前版本规范 | [MCP Resources](https://modelcontextprotocol.io/specification/2026-07-28/server/resources) | Resource 的应用驱动上下文使用模式。 |
| A：MCP 当前版本规范 | [MCP Prompts](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts) | Prompt 模板的发现、参数化和用户控制意图。 |
| A：MCP 可选扩展草案 | [MCP Tasks Extension 2026-07-28](https://tasks.extensions.modelcontextprotocol.io/specification/2026-07-28/tasks) | Draft 状态、`tools/call` 异步执行、任务句柄、轮询/更新/取消和能力协商。核验日为 2026-12-07。 |
| A：官方模型 API 文档 | [OpenAI Function Calling](https://developers.openai.com/api/docs/guides/function-calling) | Function Calling 的模型请求—应用执行—结果回传流程。 |

## 工程推断与边界

- “两协议没有完整透明映射”是根据当前 A2A 与 MCP 规范分别定义不同数据模型、状态和调用责任得出的工程推断；本章因此要求桥接适配器明确映射及丢失语义，不把该推断描述为标准章节的原文结论。
- MCP Tasks extension 当前是 Draft，且明确限定当前支持方法为 `tools/call`；其状态和任务模型可能继续演进。正文将该状态限定为核验日的版本事实，不把草案推广到所有已部署 MCP 服务。
- 本轮未实现或运行 A2A—MCP 桥接、MCP Tasks 扩展或 Function Calling 集成；正文中的采购拓扑用于说明选择边界，没有声称该组合已经部署或测量。
