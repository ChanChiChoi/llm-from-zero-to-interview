# 第二十二册第 22 章：MCP Prompts 模板与输入往返证据

核验日期：2026-12-07

## 本章新增核验点

1. MCP Prompt 是 Server 向 Client 暴露的结构化消息模板；Client 用 `prompts/list` 发现可见模板，用 `prompts/get` 取回模板内容并提供参数。列表可能按请求授权变化；Prompt 设计为 user-controlled，指用户决定何时使用，不指用户是内容作者。
2. Prompt 消息 role 仅 `user` 或 `assistant`，内容可以是文本、图片、音频、Resource 链接或嵌入的 Resource。`assistant` role 不授予覆盖 Host 策略的地位。
3. `prompts/get` 参数在 `2026-07-28` schema 中是字符串到字符串的映射，不是 Function Calling 的 JSON Schema；Host/Server 需自行完成语义和格式校验。
4. Completion 提供 `ref/prompt` 或资源模板的候选补全；它与初始参数填写和 MRTR 额外输入往返不同。Completion 是建议列表，不是授权或验证结果；敏感建议需控制范围、验证并限流。
5. `prompts/get` 可返回 `resultType: "input_required"` 并使用 MRTR 让 Client 获取额外输入后重试；重试使用新 JSON-RPC ID。Client 对 `requestState` 只能原样回送；若 Server 将其用于授权、资源或业务逻辑，必须校验完整性并考虑身份、过期时间和重放边界。
6. MCP Prompt 提供消息模板，不执行外部动作、不管理多步工作流状态。Tool、应用 Workflow 和 Agent Skills 各有不同的触发与执行主体；Skill 格式要求至少一个 `SKILL.md`，其他目录可选。

## 主要证据

| 证据级别 | 来源 | 支持的结论 |
| --- | --- | --- |
| A：当前协议规范 | [MCP Prompts 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts) | `prompts/list`/`prompts/get`、user-controlled 定义、消息 role 与内容类型、授权可见集合、参数化内容、MRTR 接入和输入校验。 |
| A：协议 Schema | [MCP Schema 2026-07-28](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/schema/2026-07-28/schema.json) | Prompt 请求参数值、输入响应、返回消息的结构定义。 |
| A：当前协议规范 | [MCP Completion 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/completion) | Prompt/ResourceTemplate 参数候选补全、已解析参数上下文、限流和敏感建议安全要求。 |
| A：当前协议规范 | [MCP MRTR 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr) | `InputRequiredResult`、`inputResponses`、新请求 ID、`requestState` 信任与完整性边界。 |
| A：格式规范 | [Agent Skills specification](https://agentskills.io/specification) | Skill 目录最小组成、必需的 `SKILL.md` 及可选支持目录。 |

## 边界

- 规范和 Schema 结论绑定 `2026-07-28`；Prompt 列表和 API 行为后续变化时需复核。
- 正文 JSON 仅展示 `prompts/get` 的 result 核心字段，没有完整 JSON-RPC 外层报文或请求 `_meta`；示例不是可直接发送的请求。
- 本轮未运行 MCP Client/Server，也未接入模型 API 验证具体 Host 如何组合 Prompt 与会话策略。
