# 第 20 章：MCP Tool 与 Function Calling 的分工

用户问：“帮我找团队文档里关于灰度发布的说明。”系统要让模型提出搜索请求，再到文档服务里真正搜索，最后把结果交回模型整理。这里有两份容易混在一起的合同：一份告诉模型“可以请求哪些函数、参数怎么写”；另一份告诉应用“怎样找到某个工具服务，并按共同格式调用它”。前者是 Function Calling，后者可以是 MCP。

先记住一条边界：模型返回调用请求，不代表代码已经执行；MCP Server 发布一个工具，也不代表模型一定能看见或调用它。两边之间的筛选、转换、授权和执行由 Host/应用承担。下面所说的 Function Calling，主要指模型/API 返回调用请求、应用执行并回填结果的客户端工具模式；供应商托管工具是另外一种具体产品实现。

## 20.1 模型可见的 Function Calling 合同

应用先把一部分工具定义随请求交给模型。定义通常包含名称、用途和参数格式。模型看到用户的问题后，可以继续回答，也可以返回一个结构化调用请求。应用收到请求后，才决定是否执行以及由谁执行；执行结果再按该 API 的要求交回模型，模型据此继续回答。[OpenAI 的 Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)把它描述为“给模型工具—接收调用—应用执行—回填结果—模型继续”的多步往返。

以 OpenAI Responses API 为例，模型可以返回这样的调用项：

```json
{
  "type": "function_call",
  "call_id": "call_17",
  "name": "search_docs",
  "arguments": "{\"query\":\"灰度发布\"}"
}
```

应用解析参数并完成检查后，执行搜索，再用同一个 `call_id` 把结果交回该 API：

```json
{
  "type": "function_call_output",
  "call_id": "call_17",
  "output": "找到 3 篇文档，其中 1 篇介绍灰度比例和回滚条件。"
}
```

这里的 `call_17` 用来把结果配回模型会话中的那次调用。Anthropic Messages API 使用 `tool_use` / `tool_result` 内容块，Gemini Interactions 使用 `function_call` / `function_result` step；字段和历史续接方式都属于各自 API 的合同，不能把某家接口的 JSON 原样搬到另一家。[Anthropic 工具调用处理说明](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)、[Gemini Function Calling 指南](https://aistudio.google.com/docs/function-calling)。

这份合同告诉应用“模型请求做什么”，但不自动运行你的代码，也不证明请求已获授权。`query` 符合字符串格式，只说明形状合规；应用仍要使用当前登录人的身份、租户和资源权限决定能否搜索。模型提出“删除文档”也只是一个待检查的请求，不能因为它出现在 `function_call` 里就直接执行。

## 20.2 MCP 的服务发现与工具请求

如果搜索逻辑放在独立的文档服务里，应用需要知道服务地址、有哪些能力以及该怎样请求。MCP 在 Host 内的 Client 与 Server 之间提供这份共同合同。Client 可以发 `tools/list` 询问 Server 当前提供的工具；拿到 `search_docs` 及其 `inputSchema` 后，再用 `tools/call` 请求调用。Server 返回的结果可以含文本或其他内容块，也可以用 `isError` 表示工具执行失败。[MCP Tools 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)

把前面的搜索串起来，MCP 这一侧大致是：

```text
MCP Client -> MCP Server：tools/list
MCP Server -> MCP Client：search_docs，参数包含 query
MCP Client -> MCP Server：tools/call，name=search_docs，arguments={query: "灰度发布"}
MCP Server -> MCP Client：搜索结果或工具执行错误
```

MCP 的 JSON-RPC 请求 ID 负责把某个 Client 请求和 Server 响应配对；它解决的是 MCP 消息往返。它不等于上节模型 API 返回的 `call_id`，也不负责把结果续接到模型会话。Client/Host 需要分别保留这两边的关联关系。

MCP 也不要求每个 Host 都把 Server 工具交给某个模型。一个普通应用可以直接调用 MCP 工具；带模型的 Host 可以挑选一部分工具给模型看。MCP 规定能力怎样发布和请求，不替模型 API 规定调用消息，也不替应用决定用户界面和业务权限。当前 MCP 规范允许工具集合随请求所带授权范围变化；因此 Client 缓存工具列表时，不能把一个身份查到的工具集合误用到另一个身份上。

## 20.3 一种常见组合映射及其边界

Host 可以在中间做一层适配，把 MCP Server 提供的能力转换成模型 API 可见的函数。一次查询可以按下面的顺序走：

1. Host 的 MCP Client 通过 `tools/list` 发现文档 Server 的 `search_docs`。
2. Host 只把当前用户和当前任务允许使用的工具放入模型请求；为了区分多个 Server 的同名工具，可以呈现为 `docs.search_docs`。
3. 模型返回 provider 专属的调用项。Host 保留它的 `call_id`，并通过自己的映射记录目标 Server、原 MCP 工具名和适配后的参数。
4. Host 执行本地格式检查、用户授权和必要的确认，再由 MCP Client 向原 Server 发 `tools/call`。Server 仍要做自己的参数、身份和业务权限检查。
5. Host 收到 MCP 结果后，按当前模型 API 的格式回填，并把结果关联到原 `call_id`。模型再根据结果组织回答。

```text
用户问题
  -> Host 把选定的函数定义发给模型
  <- 模型返回 function_call（provider call_id）
  -> Host 按映射调用 MCP Client
  -> MCP Client 向目标 Server 发送 tools/call（JSON-RPC id）
  <- MCP Server 返回结果
  -> Host 转成 provider 要求的结果格式，并关联回 provider call_id
  <- 模型继续回答
```

适配时要保留的内容不止是函数名和参数：

| 检查点 | 容易发生的问题 | Host 应做的事 |
| --- | --- | --- |
| 名称与参数 | 两个 Server 都有 `search_docs`；目标模型 API 不接受某个 schema 约束 | 给模型工具加稳定命名空间；转换后检查必填项、枚举、嵌套对象和约束，Server 仍做最终校验。不同 API 对 schema 的支持并不完全相同；例如 OpenAI strict mode 有自己的结构要求，不能把它当作所有 Function Calling 接口的通用要求。[OpenAI 指南](https://developers.openai.com/api/docs/guides/function-calling) |
| 调用标识 | 把 provider 的 `call_id` 直接当作 MCP JSON-RPC ID，或并行请求时配错结果 | 保存“provider call → Server/工具 → MCP 请求”的映射。两种 ID 处于不同往返中，独立生成和管理。 |
| 结果与错误 | 把图片、结构化内容块压成普通文字；把失败伪装成成功文本 | 按目标 API 能表达的类型编码结果，并保留工具执行失败。MCP 工具结果中的 `isError`、JSON-RPC 协议错误与 provider 的结果格式不是同一个字段合同。[MCP Tools 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) |
| 身份与授权 | 把模型参数中的 user ID 当成真实身份，或者只因工具已显示给模型就允许执行 | 身份从认证会话取得；Host 和 Server 都按真实主体、租户、资源和动作检查权限。高影响操作还要按产品要求展示并等待用户确认。 |
| 执行位置 | 以为所有 MCP 集成都由应用进程自己连接 Server | 明确工具实际运行在哪一侧。以 OpenAI Agents SDK 为例，既有应用本地通过 stdio/HTTP 连接 Server 的方式，也有由 Responses API 托管远端 MCP 往返的方式；两者的网络、凭据、审批和观测责任不同。[Agents SDK MCP 集成说明](https://openai.github.io/openai-agents-python/mcp/) |

这类映射不是“复制 schema，再改一个字段名”。它是两份合同之间的适配层：如果 provider schema 表达不了 Server 的约束，Host 要补校验；如果 provider 结果格式装不下 MCP 的内容类型，Host 要选择保留、转换或拒绝，而不能静默丢失。MCP Server 也不能因为 Host 已经检查过就取消服务端授权。

## 20.4 原语差异与选型问题

| 问题 | Function Calling | MCP Tool |
| --- | --- | --- |
| 面向哪一侧 | 模型 API 与应用之间：应用提供定义，模型可能返回调用请求，应用按该 API 继续会话 | Host 内的 MCP Client 与 Server 之间：Client 发现 Server 能力并按协议请求 |
| 谁提供能力定义 | 当前应用按模型 API 的格式传入；字段形状随供应商与端点而变 | MCP Server 通过 `tools/list` 发布描述和输入 schema |
| 谁实际执行 | 客户端工具通常由应用执行；供应商托管工具是特定产品路径 | 接收 `tools/call` 的 MCP Server 执行工具 |
| 还能表达什么 | Function schema 描述可调用项及参数 | MCP 还定义 Resource 和 Prompt 等原语；它们分别用于提供可读取内容和可发现的消息模板，不应都硬转成 Tool |
| 是否带来权限 | 工具定义不授予业务权限 | Server/transport 授权与业务操作授权仍须按实际系统检查 |

单个应用维护少量函数、只需接入一个模型 API 时，直接用该 API 的 Function Calling 往往更简单，少一层服务发现和桥接。能力由独立团队维护、要供多个 Host 复用，或者还需要发布 Resource/Prompt 时，MCP 可以提供统一的 Client—Server 接口；如果模型要选择并调用这些 MCP 能力，就还要有 Host 适配或明确采用供应商托管集成。

组合后也会多出工作：工具描述可能增加模型请求上下文，桥接会增加转换与排错点，远程 Server 会引入网络延迟和可用性依赖。是否值得，按目标系统测量：记录工具清单大小、模型请求 token、桥接耗时、Server 耗时、调用成功率、错误类型和用户确认步骤，不要预设 MCP 必然降低成本或延迟。

面试时可以这样说明：Function Calling 是模型向应用提出结构化调用请求的合同；MCP 是应用侧 Client 和工具 Server 之间发现、调用能力的合同。Host 可以把 MCP 工具映射成模型函数，但要分别保存两种调用 ID，并在转换后重新做 schema、身份、权限、错误和结果类型检查。若只有一个应用和少量自有函数，我会先用 provider API；若要让多种 Host 复用独立维护的 Server，再评估 MCP，并用实际延迟、失败率和维护成本决定是否增加这层协议。

## 本章面试题

**Q1：模型可见的 Function Calling 合同由什么组成？**
回答要点：工具名、描述、输入 JSON Schema/参数约束、可选输出 schema、调用选择控制和结果回传格式；由模型 API/应用渲染给模型，模型生成调用参数。它不保证服务端权限/执行，只是模型侧接口。

**Q2：MCP 的服务发现与工具请求解决什么？**
回答要点：Host 通过 MCP Client 连接 Server，列出/发现工具/资源及能力，收到模型调用后向 Server 发 tools/call，并把结果回填模型；它标准化应用与外部能力的连接，独立于具体模型是否支持 function calling。

**Q3：一种常见组合映射是什么？**
回答要点：MCP Server 暴露工具→Host/Client 将其名称/描述/schema 渲染为模型 function definitions→模型返回调用→应用/Client 转成 MCP tools/call→结果作为工具响应回填→模型继续。映射层需处理命名/参数/结果/错误/版本差异。

**Q4：映射会丢失哪些语义？**
回答要点：模型侧 JSON Schema 与 MCP 输入/内容类型/注释/资源可能不完全对应；多内容块、MRTR、资源引用、错误结构和扩展能力可能被简化。映射前需定义转换规则并测试，不然模型可能看不到关键能力/错误。

**Q5：原语差异与选型问题有哪些？**
回答要点：Function Calling 侧重模型生成调用；MCP 还提供 Resource/Prompt/通知/能力协商/传输；A2A 面向 Agent 任务。选型看是否需要工具发现/上下文资源/多客户端复用/远程服务/跨 Agent 任务，不只看模型 API 是否支持工具。

**Q6：Function Calling 与 MCP 是替代关系吗？**
回答要点：不是。模型 API 的 function calling 是调用生成/回传层，MCP 是 Host 到能力服务的协议层；可组合也可分别使用。只接一个工具时直接 function calling 更简单；多工具/多宿主复用时 MCP 有价值。

**Q7：托管执行与本地/远程 MCP 怎样组合？**
回答要点：模型服务可能托管部分工具（搜索/代码等），本地/远程 MCP Server 提供企业能力；Host 合并候选集并授权，结果统一回填。不同来源/执行位置的安全、数据、日志和计费需分开管理。

**Q8：怎样处理两套协议的错误/结果格式差异？**
回答要点：Host 适配器把 MCP 协议错误/工具内容块/状态映射成模型可读结果和错误；保留原始错误/内容/来源，在必要时做截断/引用。不能把所有内容都压成 success 或丢错误码。

**Q9：MCP 价值是否一定大于直接 API 集成？**
回答要点：若工具数量少、客户端单一、无需复用/发现，直接 function calling/API 更简单；多个 Host/工具、需要标准化发现/资源/提示/远程连接时 MCP 减少重复。还要考虑协议版本和治理成本。

**Q10：面试中怎样比较 Function Calling 与 MCP？**
回答要点：先画模型-宿主-能力链：function calling 在模型接口层，MCP 在宿主-工具连接层；再讲组合方式、能力（工具/资源/Prompt/协议）、治理/版本/授权和适用场景，不把两者当同名概念或互相替代。
