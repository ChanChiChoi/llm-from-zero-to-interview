# 第二十二册第 20 章精修记录

## 本轮范围

- 任务类型：中心不变重写；直接修改原章节文件。
- 依据：完整对照本章正文、有效 02a 章节设计及已加载的正文教学、研究证据、代码与引用和验收规范。未用旧 `progress/` 记录决定跳章或保留旧稿。
- 教学目标：让初学者能从一条具体调用链讲清 Function Calling 和 MCP 各自处于哪一层，再能讨论桥接实现与工程代价。

## 写作决定

- 保持 02a 的 20.1–20.4 标题、顺序与中心思想。
- 用“查询团队文档”贯穿说明模型 API 返回调用请求、MCP Client 发现/调用 Server 能力、Host 转换并回填结果的完整路线。
- 以 OpenAI Responses API 做最小字段示例，并对照 Anthropic Messages 与 Gemini Interactions 的字段差异；把 provider `call_id` 和 MCP JSON-RPC request ID 分开解释。
- 把 schema 转换、同名工具、错误/内容类型、身份授权和执行位置变成可排查清单；补充何时直接用 Function Calling、何时评估 MCP、以及组合后的实测指标。
- 简化流程文本明确为教学示意，不冒充可直接发送的完整 MCP JSON-RPC 报文。正文没有声称示例集成已运行。

## 研究依据

- 研究记录：[Function Calling 与 MCP 边界证据](../../research/book-22-tool-protocol-ecosystem/book22-ch20-function-calling-mcp-boundaries-evidence-2026-12-07.md)。
- 核对 MCP `2026-07-28` Tools 规范、OpenAI Function Calling 官方指南、Anthropic tool-call 处理指南、Gemini Function Calling 官方指南及 OpenAI Agents SDK 的 MCP 集成文档。
- 重点核验调用层次、字段/ID 的 API 归属、`tools/list` 与 `tools/call`、MCP 按凭据变化的工具可见集合、结果错误边界和本地/托管式连接差异。

## 验收

- 正文 20.1–20.4 标题与有效 02a 一致。
- Markdown 相对链接、代码围栏、行尾空白与编号检查通过；章节标题与 02a 一致，`git diff --check` 通过。
- 未运行测试、模型 API 调用或 PDF 构建；没有性能数据。

## 状态

第 20 章正文精修完成。模型 API 与 MCP Server 的真实桥接、授权/审批流程和性能指标仍需在目标产品与环境中验证。
