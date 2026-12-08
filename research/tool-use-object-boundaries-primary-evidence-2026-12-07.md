# 工具调用对象与责任边界：官方资料核验

- 核验日期：2026-12-07
- 用途：支撑第二十二册第一章对模型调用请求、执行者、协议对象和能力包的边界说明。
- 版本口径：MCP 以 `2026-07-28` 规范为准；A2A 以 `v1.0.1` 文档为准；供应商 API 与 Agent Skills 以本次核验到的官方文档为准。

## 官方资料与证据

| 来源 | 核验事实 | 适用范围与边界 |
| --- | --- | --- |
| [OpenAI Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling) | 模型响应可包含零个、一个或多个 tool call；应用/调用方执行函数，把结果按调用标识提交，再继续模型交互 | 属于 OpenAI API 的当前调用合同；具体字段和托管工具路径不能作为所有供应商统一格式 |
| [Gemini Function Calling 指南](https://aistudio.google.com/docs/function-calling) | 模型可返回结构化函数调用名和参数；手动流程由应用执行，并将带调用关联信息的 function result 送入后续交互 | Gemini SDK/API 可能提供不同交互模式或托管工具；本章只用它支撑结构化请求与执行责任的区分 |
| [Anthropic Tool Use 指南](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)；[Server Tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/server-tools) | client tools 的代码由应用执行并回传 `tool_result`；server tools 由 Anthropic 基础设施执行，响应中包含执行结果，调用方不需回传 client `tool_result` | 这是 Anthropic 的产品接口划分；不能按字段名推广到其他 API |
| [MCP Tools 规范（2026-07-28）](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) | MCP server 可暴露 tools；client 通过 `tools/list` 发现并用 `tools/call` 调用；规范说明交互模型由实现决定，并建议给用户保留可拒绝工具调用的控制 | 支撑 MCP tool 是 server 暴露的协议对象；协议不规定所有产品必须采用同一用户确认界面 |
| [A2A Core Concepts（v1.0.1）](https://a2a-protocol.org/v1.0.1/topics/key-concepts/) | Task 是有状态、可跟踪的工作单元；Agent Card、Message、Part、Artifact 有各自协议角色 | 支撑 A2A Task 不等于普通单次 function call；不在本章展开 Task 生命周期 |
| [Agent Skills Specification](https://agentskills.io/specification) | Skill 至少是含有 `SKILL.md` 的目录，可选带脚本、参考文档和资源 | 这是可移植文件格式合同；不自动决定宿主发现、执行、授权或产品语义 |
| [Simon Willison: How coding agents work](https://simonwillison.net/guides/agentic-engineering-patterns/how-coding-agents-work/) | 用文本标记的调用请求说明 agent harness 如何识别、执行并回填工具结果 | 仅作为教学示例，不作为 Function Calling、MCP 或供应商 API 的规范证据 |

## 本章采用的教学组织

- 用天气查询贯穿模型提出调用、应用/服务执行和结果回填，作为示例而非供应商 API 事实。
- 用“没有调用请求、参数不正确、未授权/未执行、结果未正确回到模型”四类现象，帮助读者沿责任链定位问题；这是工程排查组织建议，不替代后续章节的具体恢复、安全或 schema 机制。
- 将 Function call、MCP Tool、A2A Task 和 Skill 包放在不同接口层次上讲解，避免把相似命名混成同一对象。
