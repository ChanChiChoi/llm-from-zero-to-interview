# 第 29 章 A2A 与 MCP：互补协议边界

采购方希望询问几家供应商的报价、核对保险材料，再生成一份对比结果。采购应用既要读取自己的库存和采购规则，也可能需要联系由供应商独立维护的 Agent。前一种连接可能是 Host 通过 MCP 使用内部工具和上下文；后一种连接可能是 A2A Client 与远端 Agent 交换消息、跟踪任务并接收结果。

A2A 与 MCP 因而不是同一个调用接口的两种写法。MCP 主要约定 AI 应用如何发现并使用 Server 提供的工具、资源和提示模板；A2A 约定 Client 如何与另一个 Agent 服务交互。官方比较材料也把二者描述为可以组合的协议，但它给出的“工具通常离散、Agent 通常更自主”是典型场景的描述，不是判断协议的强制门槛。[A2A 与 MCP 官方比较](https://a2a-protocol.org/v1.0.1/topics/a2a-and-mcp/)

## 29.1 连接对象与协议原语

理解边界时，先看每个协议把谁放在通信两端，以及双方交换什么对象。

| 对照项 | MCP | A2A |
| --- | --- | --- |
| 通信角色 | Host 是管理 AI 交互的应用；Host 内的 Client 与 MCP Server 通信 | A2A Client 向 A2A Server 发请求；Server 背后可以是一个 Agent 或一套 Agentic system |
| 主要发现对象 | MCP Server 的能力与资源 | Agent Card 所描述的 Agent 身份、接口、能力、Skills 和安全要求 |
| 核心原语 | Tools、Resources、Prompts | Message、Task、Part、Artifact，以及 Agent Card |
| 主要交互 | Client 发现并请求 Tool，读取 Resource，或取得 Prompt 模板 | Client 发送 Message；Server 可直接返回 Message，也可创建 Task 并通过状态和 Artifact 表达后续工作 |

MCP 的三个 Server 原语用途不同。Tool 是模型可以请求执行的操作；Resource 是 Host 可以按应用需要加入上下文的数据；Prompt 是 Server 提供、通常由用户选择的消息模板。规范用“模型控制”“应用控制”“用户控制”概括三者的常见控制关系，但 Host 如何呈现或使用它们由具体实现决定。[MCP Server 原语说明](https://modelcontextprotocol.io/specification/2026-07-28/server)

在采购例子中，Host 可以通过 MCP Tool 查询自有库存，通过 Resource 读取采购规则，还可以让用户选择一个供应商对比 Prompt。这些能力仍属于采购应用一侧的连接合同。若采购方要联系外部供应商 Agent，则 A2A Client 可先读取它的 Agent Card，再发送一条询价 Message。远端可以直接返回答复，也可以建立 Task；若需要补充交付地区，Agent 可在 Task 交互中请求输入，最后用 Artifact 交付报价或检查结果。[A2A v1.0.1 规范](https://a2a-protocol.org/v1.0.1/specification/)

两侧的词不能只看表面相似。A2A 的 `Message` 表示通信内容，`Task` 跟踪一项工作，`Part` 承载消息或产物中的内容，`Artifact` 表示 Task 的交付物。MCP Tool、Resource、Prompt 则描述 Host 与 MCP Server 之间不同用途的能力。一个远端 Agent 可以自行使用 MCP、私有 API 或其他内部实现；A2A 不要求调用方了解或指定它的内部工具栈。A2A 对象的状态和关联关系见[第 27 章](27-A2ATask生命周期与多轮交互.md)与[第 28 章](28-A2AMessagePart与Artifact数据模型.md)。

## 29.2 调用合同、上下文与任务责任

MCP 的 Host 负责管理一个或多个 Client，并决定从 Server 发现哪些能力、哪些内容进入模型上下文，以及模型提出 Tool 调用后由什么流程送到 Server。MCP Client 按协议向 Server 请求能力或执行调用。Server 返回数据或工具结果，但不会因此接管 Host 的完整对话流程，也不会自动知道采购应用的全部业务目的。[MCP 架构概览](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture)

A2A 的 Client 面对的是远端 Agent 服务合同。它向服务发送 Message；若 Server 创建了 Task，就需要保存并使用服务端分配的任务标识，观察状态、按要求提供后续输入，并处理任务产物。`contextId` 可以把相关 Message 和 Task 归为一组，但不承诺远端永久保存完整对话；Task 状态、消息历史和 Artifact 各自有明确边界。调用方负责决定是否委派、何时等待或继续，以及如何验收远端结果。[A2A Task 与 Message 语义](https://a2a-protocol.org/v1.0.1/specification/)

“任务长短”不是协议分界。A2A 的 `SendMessage` 可以只返回一个 Message，不必每次都创建 Task。另一方面，MCP `2026-07-28` 有一个可选的 Tasks 扩展：客户端在该次请求中声明扩展能力、Server 也宣告支持后，Server 可以让 `tools/call` 返回异步任务句柄，Client 再通过扩展操作查询任务、提交执行期间所需的输入，或请求取消。截至 2026-11-30，该扩展页面仍标记为 Draft；它的 Task 是为某个 MCP 请求提供延迟结果的句柄，不等同于 A2A 的 Message、Context、Task 和 Artifact 组合。[MCP Tasks 扩展](https://tasks.extensions.modelcontextprotocol.io/specification/2026-07-28/tasks)

因此，是否需要 Task、是否需要多轮输入，应看调用方需要共享和跟踪的合同，而不是为任务长度划一条秒数线。协议也不替应用完成以下工作：

- **决定执行内容。** Host 选择向模型暴露哪些 MCP 能力；A2A Client 选择联系哪个远端 Agent、发送哪些材料，以及怎样处理返回内容。
- **确认业务身份与授权。** Agent Card 可以声明认证要求，A2A Server 仍按自己的授权模型检查请求；MCP 的连接和工具合同也不能替应用判断某个用户能否执行具体业务动作。跨协议时，应用必须明确调用者凭据与主体怎样传递，不能把 A2A 的 `ROLE_USER` 当成终端用户身份。
- **提供完整 Runtime。** 任务规划、运行资源、人工确认、重试、隔离和恢复由实际 Host、Server 或运行平台实现。使用 A2A 或 MCP 本身不保证结果正确，也不保证产品行为相同。

## 29.3 组合模式与各协议单独适用的情况

如果采购应用只需要查询自己的库存、读取规则文档并执行固定订单检查，Host 直接使用 MCP 可能已满足需要。引入 A2A 不会自动让这个内部操作变成值得委派的远端 Agent 任务。

如果采购方要与一家独立供应商 Agent 询价，并需要接收它的澄清、任务状态或交付物，A2A 可以提供远端 Agent 的发现和交互合同。供应商 Agent 内部怎样访问报价系统由它自己决定；采购方不必因此使用 MCP。如果远端服务只是一个边界清楚的工具接口，调用方也可以按合适的工具合同直接接入，而不必为了“Agent 化”再引入 A2A。

两种协议也可以组合。比如采购助手先用 MCP 读取自己的库存与采购规则，再用 A2A 向两家供应商 Agent 发送报价请求。每家 Agent 可用自己的 MCP Server 查内部库存或供应商政策，也可以使用完全不同的实现。上游只依赖对方公开的 A2A 合同，不共享各 Agent 内部的工具权限。Google Developers 的供应链助手教程给出了类似的具体实现路线：ADK 应用通过 MCP 接入数据库和知识服务，并发现、调用远端 Agent；这是一个工程示例，不构成所有系统都必须采用的拓扑[Developer’s Guide to AI Agent Protocols](https://developers.googleblog.com/developers-guide-to-ai-agent-protocols/)。教程中的示意 Agent Card 使用顶层 `url` 字段，可以用来观察发现与调用流程，但不能当作 A2A v1.0.1 的字段示例；该版本把接口 URL 放在 `supportedInterfaces` 中，具体结构应以[固定版本规范](https://a2a-protocol.org/v1.0.1/specification/)为准。

可以把选择压缩成一个问题：需要互操作的对象是什么？若是 Host 与外部工具、数据或提示模板，先看 MCP；若是调用方与一个需要公开自身 Agent 合同的远端服务，先看 A2A；若两种边界都存在，就在对应边界分别使用协议。没有依据要求所有 Agent 内部都用 MCP，也没有理由要求所有系统同时部署 A2A 和 MCP。

## 29.4 映射和桥接会丢失什么

同一项能力有时可以通过两种协议暴露，但“可以适配”不表示能直接复制字段或完整保留原语义。设想供应商的 Agent Card 声明了一个报价 Skill，Agent 会在资料不全时询问交付地区，之后返回状态更新和多部分报价 Artifact。采购方若把它包装成一个 MCP Tool `get_quote`，就要另外定义输入 schema、如何继续补充信息、怎样存放任务标识，以及结果如何返回给 Host。A2A 和 MCP 没有规定一个可自动完成所有这些转换的通用桥接格式。

常见的语义收缩包括：

| 被映射的信息 | 转换时需要重新约定的内容 | 丢弃差异可能造成的结果 |
| --- | --- | --- |
| Agent Card / Skill 与 MCP Tool | Skill 是远端 Agent 能执行的行为描述；MCP Tool 需要可供 Client 调用的名称、输入合同和结果形状 | 只复制 Skill 名称和描述，可能没有表达真实参数、交互方式或服务要求 |
| Task 状态与多轮消息 | A2A Task 可关联多个 Message、Context 和 Artifact；MCP Tasks 扩展跟踪的是某个 MCP 请求的异步执行 | 只把最终返回值交给 Host，会隐藏等待输入、任务进度或终止原因；只传 task ID 也没有定义跨协议续接方式 |
| Artifact 与工具结果 | A2A Artifact 可包含多个 Part，并与 Task 关联；MCP Tool 返回自己的 CallToolResult，Resource 则是可读取内容 | 把文件、文本和结构化数据压成单段字符串，会失去内容类型、Artifact 标识或增量更新关系 |
| 调用身份与错误 | A2A Server 的认证/授权、MCP Server 的工具调用、Host 的用户策略各有责任 | 把调用者身份省略，可能令下游无法按原主体授权；把不同协议错误折叠为同一种失败，也会改变恢复方式 |

桥接并不必然造成损失。适配器可以把必要状态保存在应用侧、把多个 Artifact 转成有明确类型的结果，并把身份和错误映射写成双方认可的合同。但这些行为是桥接实现额外承担的责任。特别是 A2A 的 `Task` 与 MCP Tasks 扩展虽然都使用 Task 一词，其状态类别和跟踪对象并不相同；该扩展截至 2026-11-30 仍标记为 Draft。若不能保证调用方仍能看到所需的任务状态、内容和权限边界，就应保留原协议接口，或把适配层的限制明说清楚。

## 29.5 与 Function Calling 及本册其他章节的关系

Function Calling 处在模型/API 与应用之间。应用在模型请求中提供可用函数定义，模型可能返回一项带参数的调用请求；应用再决定是否执行函数，并把输出关联回该调用。这个流程描述模型 API 的调用合同。OpenAI 的 Function Calling 指南展示了这一往返，但具体字段与行为仍以所用供应商 API 为准。[Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)

应用可以把 Function Calling 与 MCP 或 A2A 串起来：模型先提出一个函数调用，Host 执行相应逻辑；如果逻辑要访问外部工具，Host 的 MCP Client 可以向 MCP Server 发请求；如果逻辑要委派给另一个 Agent，应用的 A2A Client 可以向远端 Agent 发送 Message。模型/API 调用请求、MCP Client—Server 消息和 A2A Client—Agent 交互属于不同的合同边界。

本册[第 17 章](17-MCP解决的问题与协议边界.md)说明 MCP 的承诺与边界；[第 20 章](20-MCP工具与FunctionCalling的分工.md)细讲模型 Function Calling 与 MCP Tool 的映射；[第 24 章](24-MCP集成模式与部署边界.md)讨论 MCP 接入和部署取舍；[第 25 章](25-A2A解决的问题与协议边界.md)介绍 A2A 的互操作对象。当前章把这些视角放在一起，重点判断 Agent 与工具、应用与模型 API 分别处于哪条连接上。读者据此应能说明选用单一协议的理由、描述两者的组合路径，并指出跨协议桥接需要显式保留哪些状态、内容和责任。
