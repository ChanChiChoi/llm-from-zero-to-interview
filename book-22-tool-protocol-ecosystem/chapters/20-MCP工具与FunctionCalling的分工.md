# 第 20 章 MCP Tool 与 Function Calling 的分工

接入工具时，常会同时遇到两种“工具”：模型 API 里的 function/tool，以及 MCP Server 暴露的 Tool。它们可以指向同一项业务能力，但处在调用链的不同位置：Function Calling 规定模型怎样把“我想调用什么、参数是什么”交给应用；MCP 规定 Host 一侧的 Client 怎样发现 Server 能力并按协议请求它。理解这一层次差别，就能看懂两者如何组合，也能发现组合时需要由应用负责的映射工作。下文的 Function Calling 指 provider/model API 的客户端工具调用合同；具体字段均以对应 API 为准。[第 18 章](18-MCP角色消息与无会话生命周期.md)说明了 Host、Client 与 Server 的角色，[第 19 章](19-MCP服务端合同与最小实现.md)说明了 MCP Server 的能力合同。

## 20.1 模型可见的 Function Calling 合同

以“查团队文档”为例。应用把可用函数的名称、用途和参数描述发送给模型。模型读到用户问题后，可以返回一项结构化调用请求，例如选择 `search_docs` 并给出查询词。这个输出仍然是模型提出的请求：应用要解析参数、检查用户和当前任务是否允许这项操作，再由自己的代码或服务执行。执行结果回到模型会话后，模型才可以依据结果继续回答。

API 为这轮往返定义了自己的消息形状和关联标识。例如，OpenAI Responses API 用 `function_call` 项返回 `call_id`、`name` 和 `arguments`，应用执行后用同一 `call_id` 提交 `function_call_output`；Anthropic Messages API 的客户端工具调用使用 `tool_use` block，并由 `tool_result.tool_use_id` 指回原调用；Google Interactions API 的示例则把 `function_call` step 的 ID 放入 `function_result.call_id`。这些都是各自 API 的合同，不是可互换的通用字段。[OpenAI Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)、[Anthropic 工具调用处理说明](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)和 [Google Interactions API 指南](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/capabilities/interactions/developer-guide?hl=en)分别展示了这些往返方式。

普通的客户端函数调用中，模型负责产生调用请求，应用负责执行并回填结果。某些 provider 也提供在其基础设施内执行的 server-side 或 hosted tools；这种产品功能改变了具体执行位置，但仍不能据此把某一家 API 的字段和行为说成通用 Function Calling 标准。Function Calling 描述模型 API 与应用之间的调用输出合同，本身不提供跨 Server 的能力目录、发现协议或业务授权机制。University of Maryland 的 [Tool Use 课程 notes](https://www.cs.umd.edu/class/fall2026/cmsc389A/tool-use.html)用“应用声明可用函数—模型请求调用—应用执行—结果回填”的四步路径讲解这一点；它是课程的教学说明，不是协议规范。

## 20.2 MCP 的服务发现与工具请求

MCP 的交互发生在 Host 内的 Client 与 MCP Server 之间。Client 可以发 `tools/list` 请求，取得本次请求可见的工具名称、描述和 `inputSchema`；选定一项后，再发 `tools/call`，携带原工具名和参数。Server 返回的 `CallToolResult` 含结果内容，也可以用 `isError` 标出工具执行失败。MCP `2026-07-28` 规范还要求请求带相应版本和客户端能力等元数据；JSON-RPC request ID 用来把协议响应关联回该请求。[MCP Tools 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)

这条路径与模型输出调用请求不是一回事：`tools/list` 是 Client 向 Server 询问“你提供什么能力”，`tools/call` 是 Client 向 Server 发送一项具体请求；它们都不规定某个 provider 的模型会生成什么 function call，也不规定 Host 必须使用某种模型 API。模型可以参与选择哪项能力，但把模型输出接到 MCP Client 的桥接逻辑属于 Host 或其 SDK 的实现。

认证信息可能影响 Client 本次可看到哪些工具；MCP 工具规范允许 Server 按逐请求凭据返回不同列表。MCP 也定义了可用于 HTTP transport 的授权机制，但这不等于应用已经完成了具体业务动作的主体、租户、资源和权限判断。Client 是否向模型展示某个 Tool、是否放行一次调用，以及 Server 能否执行该领域操作，是几个不同的检查点。[MCP Authorization 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization)

## 20.3 一种常见组合映射及其边界

一个 Host 可以把 MCP Server 上发现的工具转换成模型 API 可见的 function schema。假设 MCP Server `docs-prod` 发布了 `search_docs`，输入是 `query`。Host 可以把它呈现为模型工具 `docs.search_docs`，同时保存这项模型工具对应的 Server 身份和原始 MCP 工具名。模型返回调用后，Host 查表找到目标 Server，再通过 MCP Client 发起 `tools/call`。MCP 结果回来后，Host 将结果转换为当前模型 API 接受的 tool output 并续接会话。过程可以概括如下：

| 阶段 | 一侧的对象 | Host 的工作 | 另一侧的对象 |
| --- | --- | --- | --- |
| 能力发现 | `docs-prod` 的 `search_docs` 描述，其 `inputSchema` 声明 `query: string` | 转换可见字段；记录 Server 身份、原工具名和本地采用的 schema 版本 | 模型 API 中的 `docs.search_docs` function schema |
| 调用路由 | provider 返回 `call_id: "call_17"`、名称 `docs.search_docs` 和参数 `{"query":"访问控制"}` | 按映射找到原工具；校验或转换参数；保留 API 调用 ID | MCP `tools/call`，使用独立 JSON-RPC ID `52`、原名 `search_docs` 和相同查询参数 |
| 结果回填 | MCP ID `52` 对应的结果含 `content` 和 `isError: false` | 将协议响应与原调用对应，按 API 能接受的格式编码结果/错误 | provider 对应的 function/tool result，关联回 `call_id: "call_17"` |

这张表描述一种 Host 桥接方式，不是 MCP 的附加要求。OpenAI Agents SDK 的本地 MCP 接入就是一个具体例子：SDK 可把 Server 工具放进 Agent 的 function-tool 流程；开启 Server 前缀后，模型看到的名称可以与原 MCP 名称不同，而 SDK 仍向原 Server 调用原名称。它的 `HostedMCPTool` 又提供另一条由 Responses API 托管远端发现和调用的产品路径。[OpenAI Agents SDK 的 MCP 接入文档](https://openai.github.io/openai-agents-python/mcp/)说明了这两种实现选择；其他 Host 可以采用不同方案。

映射时要分别处理几类不等价信息：

- **名称和参数 schema。** Host 常需加命名空间，避免不同 Server 发布同名工具。MCP 的 `inputSchema` 与某个 provider function schema 看起来都使用 JSON Schema 形状，也不表示支持完全相同的约束或元数据。比如 OpenAI strict mode 对 schema 结构有具体限制。转换时应检查字段、必填条件、枚举和嵌套对象是否能表达；无法无损转换的约束要在 Host 或 Server 侧保留校验，不能静默丢掉。[OpenAI Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)
- **调用 ID。** provider 的调用 ID 用于把模型会话中的结果配回模型请求；MCP 的 JSON-RPC ID 用于配对一次 Client—Server 请求和响应。二者用途不同，不应直接假设相等。Host 应保留从 provider 调用到 `(Server, MCP 工具名, JSON-RPC 请求)` 的对应关系，尤其在一次模型响应含有多个调用或并行请求时。
- **返回内容和错误。** MCP 结果可以包含不同类型的 content block，并以 `isError` 标记执行错误；provider 的结果字段和可接受内容各不相同。OpenAI Responses 示例用 `function_call_output` 回填文本或 JSON，Anthropic 的 `tool_result` 可使用字符串或内容块，Google Interactions 示例以 `function_result.result` 回填对象。若把图像或结构化块压成一段文本，类型与可继续处理的信息可能丢失；若把执行错误包成普通成功字符串，模型和应用也可能误判状态。Host 应按具体 API 规定编码内容，并保留错误状态和协议层错误的区别，而不是把所有失败都压成同一种结果。[MCP Tools 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)、[OpenAI Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)、[Anthropic 工具调用处理说明](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)、[Google Interactions API 指南](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/capabilities/interactions/developer-guide?hl=en)

因此桥接要回答的不是“字段能不能复制”，而是“原合同里的语义能否在目标合同中表达”。MCP Server 仍应验证到达 `tools/call` 的参数；模型输出符合 provider schema，也不能代替业务校验或授权。若目标 API 无法表达某项约束，Host 必须采取额外校验或拒绝暴露该工具，不能让模型端 schema 的近似转换成为唯一防线。

## 20.4 原语差异与选型问题

| 维度 | Provider Function Calling | MCP Tool |
| --- | --- | --- |
| 发布与发现 | 应用在模型 API 请求中提供该 API 支持的工具定义；如何管理定义由应用决定 | Server 通过 `tools/list` 向 MCP Client 发布能力描述；可按请求凭据返回可见集合 |
| 消息接口 | 模型/API 输出 provider 特定的调用请求与关联 ID；应用按该 API 回填结果 | Client 以 MCP JSON-RPC 请求 `tools/call`；Server 按协议返回工具结果或错误 |
| 上下文能力 | Function schema 描述一个可调用函数及参数 | MCP 还定义 Resources、Prompts 等其他原语，分别承担数据读取和提示模板等用途；不能把它们都压成 Tool |
| 执行与授权 | 客户端工具通常由应用执行；provider-hosted tools 是特定 API 的例外。工具定义本身不授予业务权限 | Client 将调用路由给 Server，Server 执行业务操作；MCP transport 授权不能代替应用与 Server 的业务权限检查 |

如果一个应用使用单一模型 API，并且函数由应用自己定义、维护，直接使用 provider 的 Function Calling 往往已经能完成模型请求与结果回填。若工具能力由独立团队维护，或需要被多个 Host/Client 通过共同的发现和调用接口复用，MCP 可以提供额外的 Server—Client 合同；若还需要以 Resource 或 Prompt 形式发布能力，它也提供了相应原语。此时仍要选择模型 API、向模型展示哪些工具，并实现或采用一层把模型调用连接到 MCP Client 的桥接。

选择哪一层，不会自动决定授权策略、用户界面、工具粒度或执行安全，也没有通用证据证明采用 MCP 就一定降低总成本或延迟。MCP 与 Function Calling 分别解决相邻但不同的问题：前者使 Host 与工具 Server 有共同的能力发现和请求接口；后者使应用能接收模型提出的结构化调用请求并延续模型会话。把它们组合起来时，映射和校验就是应用需要承担的明确工作。
