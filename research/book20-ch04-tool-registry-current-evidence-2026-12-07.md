# 第 20 册第 4 章：工具目录与调用合同的当前资料核对

核对日期：2026-12-07

本记录保存本章修订所用的新资料事实和适用边界。协议字段和行为仅适用于所标注的产品文档或固定版本，不推广为所有 Agent 的统一要求。

## OpenAI Function Calling

来源：[Function Calling 文档](https://developers.openai.com/api/docs/guides/function-calling)

- 文档描述了函数定义中的名称、用途说明、输入参数 schema 和 strict 设置；工具调用往返示例要求应用执行函数逻辑，并把结果关联到调用 ID 后送回模型。由此可支持本章“模型提议调用，实际执行责任要看集成方式”的说明。
- strict mode 可令函数调用参数遵守受支持的 schema。文档列出的要求包括：参数中的每个对象设置 `additionalProperties: false`，`properties` 下的字段全部列入 `required`；若字段允许为空，可把 `null` 加入其类型。
- 这是该 API 的 schema 约束，不等于资源授权、路径检查、业务规则校验、确认或执行隔离。不同 API 模式有各自默认行为，工程实现应核对正在使用的接口配置。
- 文档建议用清楚的函数名称和参数说明、较少地暴露首轮工具，并在工具多时考虑延迟加载或工具搜索；这些是产品工程建议，不是通用协议强制规则。

## OpenAI Agents SDK 工具发现

来源：[Agents SDK 工具文档](https://openai.github.io/openai-agents-python/tools/)

- 文档介绍了 hosted tool search 与 deferred loading：当工具面较大时，模型可以在运行中按需加载相关工具或命名空间，以减少初始提供的工具定义。
- 是否使用 hosted search、工具如何执行、由哪个 API 承担搜索，受 SDK/API 模式与模型支持范围影响；不能仅从该功能推出所有 Tool Registry 必须实现工具搜索。

## MCP 2026-07-28 Tools 规范

来源：[MCP 2026-07-28 Tools 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)

- Tool 定义包含唯一名称、可选说明、输入 schema、可选输出 schema 和可选 annotations。服务器可按请求携带的授权信息返回当前可用工具集合；工具列表也可能随时间变化。
- 调用结果可包含结构化或非结构化内容。若服务器声明 `outputSchema`，该版本要求服务端结果符合该结构，客户端应验证。
- 该规范称敏感工具调用应有人在环中且用户应有拒绝能力；确认提示是 SHOULD 级建议，协议没有规定唯一的人机交互方式。因此本章将确认解释为需要按风险设计的治理环节，而非每种实现都必然弹出的统一 UI。
- 来自不可信服务器的 tool annotations 必须按不可信信息处理。该要求不能替代对工具返回正文、权限判断和外部内容的完整安全治理。

## 适用边界

- 本章把 Tool Registry 当作分析职责的逻辑目录；上述来源并未规定通用 Registry 的唯一存储结构、元数据字段、授权模型或执行架构。
- `schema` 只检查约定的数据形状；它不能证明调用者有权访问目标，也不能保证业务动作安全。
- 工具可见、参数合法、策略授权、用户确认、执行成功和任务验收是不同阶段。来源中的术语与状态仅用于相应 API/协议，书中归纳的分阶段模型属于工程设计解释。
