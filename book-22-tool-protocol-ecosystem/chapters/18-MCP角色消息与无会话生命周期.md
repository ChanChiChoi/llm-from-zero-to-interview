# 第 18 章 MCP 角色、消息与无会话生命周期

上一章解释了 MCP 想解决的互操作问题与协议边界。本章把这些边界放进一条可追踪的连接路径：谁发起请求，消息怎样配对，服务器如何声明支持什么，以及新版本为何不再依赖协议 session。[第 17 章](17-MCP解决的问题与协议边界.md)讲动机；本章以 MCP `2026-07-28` 为现行 core 参照。

## 18.1 Host、Client 与 Server 的职责

可以把一次 MCP 交互想成 Host 应用中的一个协议 Client 去询问某个 MCP Server：Client 发起协议请求，Server 根据请求返回结果或错误，Host 决定这些信息如何参与用户正在进行的模型交互。三种角色是职责边界，不要求对应三台机器或三个独立进程；一个应用进程可以同时承载多个连接器或协议角色。

| 角色 | 主要职责 | 在交互中的位置 |
| --- | --- | --- |
| Host | 承载 AI 产品交互，决定连接哪些 Server、用户选择或授权什么，以及哪些内容进入模型上下文 | 管理用户体验与应用策略 |
| Client | 在 Host 内实现 MCP 协议，构造请求、处理响应并维护该 SDK/连接器所需的本地对象 | 通过传输向 Server 发送 MCP 消息 |
| Server | 声明自己支持的能力，处理收到的协议请求并返回相应结果 | 提供 Resources、Prompts、Tools 等能力 |

角色分开后，问题就容易定位：如果模型没看到某项资源，先看 Host 如何挑选上下文；如果 `tools/list` 返回了不符合预期的能力，检查 Client 请求与 Server 声明；如果一次工具执行失败，再看 Server 返回的是协议错误还是工具结果中的执行错误。MCP 规范把 Host 定义为发起连接的 LLM 应用，把 Client 定义为 Host 中的连接器，把 Server 定义为提供上下文和能力的服务；这描述逻辑职责，不等于规定统一的部署拓扑。[MCP `2026-07-28` 规范概览](https://modelcontextprotocol.io/specification/2026-07-28)

## 18.2 JSON-RPC 消息与请求关联

MCP Client 与 Server 使用 JSON-RPC 2.0 消息。读一个请求时，可以先找三样东西：`method` 说明要做的操作，`params` 携带操作参数，`id` 标识这一次需要响应的请求。现代 MCP 还会在请求参数中带上协议元数据；它仍是同一条 JSON-RPC 消息，不是另一种调用协议。[JSON-RPC 2.0 规范](https://www.jsonrpc.org/specification)；[MCP Base Protocol](https://modelcontextprotocol.io/specification/2026-07-28/basic/index)

| 消息 | 关键字段 | 作用与方向 |
| --- | --- | --- |
| Request | `jsonrpc`、`id`、`method`、可选 `params` | Client 发给 Server，发起一次操作；现代 MCP 的 ID 必须是字符串或整数，不能为 `null` |
| Response | `jsonrpc`、原请求的同一 `id`，以及 `result` 或 `error` | Server 返回操作结果或错误；两者不能同时出现。现代 MCP 的 `result` 带 `resultType`，如 `complete` 或 `input_required` |
| Notification | `jsonrpc`、`method`、可选 `params`，没有 `id` | 单向通知，不等待 Response；具体方向由 MCP 方法和模式规定 |

因此，Response 里的 ID 是“这是谁的回复”，不是用户会话 ID、业务任务 ID 或工具副作用的标识。同一 Client 可以同时发出多个待处理请求，依靠各自不同的 ID 把到达顺序不同的 Response 放回对应请求。MCP 当前规范还要求每个活跃请求的 ID 不与该发送方其他未完成请求重复。[MCP Base Protocol：Messages](https://modelcontextprotocol.io/specification/2026-07-28/basic/index)

对请求处理失败和工具本身执行失败，也要看清它们落在哪一层。若方法不存在、参数结构不合法或协议版本不受支持，Server 返回 JSON-RPC `error`。若 `tools/call` 的消息格式正确，但查询 API 报错或业务校验没通过，MCP 可以正常返回 JSON-RPC `result`，并在工具结果中标记 `isError: true`，附上可读的执行错误。前者表示 RPC 请求没能按合同处理；后者表示协议调用已经完成，但被调用的能力没有成功完成业务操作。[MCP Tools：Error Handling](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)

JSON-RPC 通用规范允许请求发起方发起 Request；MCP `2026-07-28` 将核心请求方向限定为 Client 到 Server，Server 通过 Response 回答。通知可以单向流动，但 Server 不能在处理请求之外另起一个 JSON-RPC Request 去找 Client。当一次工具或资源操作需要用户补充信息时，Server 可在该次响应中返回 `input_required`；Client 收集输入后重新发送该操作，形成多轮往返。这个 `id` 关联每一轮独立请求，因此重发时使用新的 ID。[MCP Base Protocol：Message Patterns](https://modelcontextprotocol.io/specification/2026-07-28/basic/index)；[MCP `2026-07-28` 发布说明](https://blog.modelcontextprotocol.io/posts/2026-07-28/)

## 18.3 `server/discover`、逐请求元数据与能力

在旧的 `initialize` 生命周期中，Client 会先做握手，在连接开始时协商版本和能力；之后的消息沿用这次协商结果。MCP `2026-07-28` 不再用握手建立协议上下文，而是要求每个请求自带处理它所需的版本和 Client 能力信息。这样，Server 可以只依据当前请求处理它，无须从同一连接上之前发生过什么来推断 Client 身份或能力。[MCP Versioning and Compatibility](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning)

现代请求的 `_meta` 中，`io.modelcontextprotocol/protocolVersion` 和 `io.modelcontextprotocol/clientCapabilities` 必须提供；`io.modelcontextprotocol/clientInfo` 是可选信息。使用 HTTP 传输时，同一协议版本也放在 `MCP-Protocol-Version` 请求头中。Server 如果不支持该请求声明的版本，规范要求它返回 `UnsupportedProtocolVersionError` 并列出自己支持的版本；Client 再决定是否选用双方都支持的版本重试。[Versioning and Compatibility](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning)

现代 Server 必须实现 `server/discover`，用于一次查询它支持的协议版本、能力和身份信息；但 Client 不必把它当作每个操作的强制前置。Client 可以先调用 discover，再按已知能力决定如何使用 Server；也可以直接发出一个 RPC，在版本不匹配时处理错误。Server 的 `serverInfo` 是它自报的软件名称和版本，适合显示、记录与调试，不是经过协议验证的身份凭据，不能拿来单独作安全判断。[MCP Discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)

这样，“发现服务器”与“认证服务器”就不会混为一谈：discover 回答的是协议互操作问题，例如双方说哪版协议、Server 声明哪些能力；认证和授权仍须根据传输方式及组织自己的规则处理。旧版初始化回答了一次连接如何协商，现代元数据回答每个请求按什么版本和客户端能力处理。更广义的接口兼容治理见[第 15 章](15-工具接口版本与兼容治理.md)。

## 18.4 无协议 session 与应用状态

Stateless 的准确含义是：`2026-07-28` 版协议不提供一个隐含的、由前后请求共同延续的 MCP session。Server 不应因为两个请求经过同一条连接，就推断它们属于同一用户对话；版本、Client 能力和跨请求需要的状态都应从当前请求或应用自身的数据中明确获得。一个进程可以持续运行、一条传输可以保持打开，但这本身不构成协议 session。

这不要求业务应用无状态。比如创建购物篮时，Server 可以返回一个 `basket_id`；添加商品时，Client 把该 ID 作为普通参数再次发给 Server。Server 仍可以把篮子内容存在数据库里，只是不能依赖“前一个 MCP 请求是谁发的”来自动找到它。这个句柄是定位应用状态的引用，不自动代表持有者已获准访问；服务仍需按请求主体检查权限。[MCP Tools：Stateful Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)

有些 SDK 会提供名为 `ClientSession` 的对象，供应用持续使用 Client API。Go SDK 的生命周期文档就同时说明：它保留这样的 SDK 对象，同时把 `2026-07-28` 描述为没有握手、逐请求携带元数据的无状态协议。判断协议在线上是否有 session，应看实际线协议和版本规范，不能只看某个 SDK 类名。[MCP Go SDK：Lifecycle](https://go.sdk.modelcontextprotocol.io/protocol/)

## 18.5 通用能力与可选扩展

除具体的工具、资源和提示操作外，MCP 还定义一些横跨多种请求的通用设施。例如进度通知可以报告长操作走到哪里，取消可以表达停止仍在处理的请求，分页游标让 Client 分批读取列表或资源，缓存提示帮助判断列表结果能否暂存，订阅则让 Client 请求接收后续变化通知。这些设施帮助 Client 与 Server 配合，但不会自动规定应用如何呈现进度、是否继续等待或怎样处置业务副作用。当前基础协议还定义了错误处理和参数补全等通用部分；具体组件可按应用需要实现。[MCP Base Protocol Overview](https://modelcontextprotocol.io/specification/2026-07-28/basic/index)

订阅的消息路径也要按版本理解：在 `2026-07-28` 中，Client 主动打开 `subscriptions/listen` 长请求流，并指定要接收的通知类型；Server 通过这条流发送相应的变化通知。因此，“无协议 session”不等于“没有长连接”：通知流由 Client 的显式请求建立，不是 Server 任意发起的独立 RPC 请求。[MCP `2026-07-28` 发布说明](https://blog.modelcontextprotocol.io/posts/2026-07-28/)；[MCP Go SDK：Lifecycle—Subscriptions](https://go.sdk.modelcontextprotocol.io/protocol/)

现代协议也把一些较专门的功能放在可选扩展里，例如长时间任务的 Tasks、通过 MCP 发现和消费的 Skills，以及嵌入式交互界面的 MCP Apps。支持某项扩展时，Client 在能力元数据中声明支持，Server 在 discover 能力中声明支持；若一方没有支持，双方要退回核心协议可行的行为或拒绝这项请求。扩展目录里存在某项能力，不等于任意 Client 和 Server 都已实现它。[MCP Extensions](https://modelcontextprotocol.io/specification/2026-07-28)；[Versioning and Compatibility：Extension Negotiation](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning)

按 `2026-07-28` 规范，Roots、Sampling 和 Logging 被标记为 deprecated。旧版 Server 或 SDK 仍可能保留对应接口；维护部署时应按它实际协商的协议修订和弃用状态判断行为，不把这些旧能力写成所有现代 MCP 应用都必须实现的核心功能。[MCP Base Protocol Overview](https://modelcontextprotocol.io/specification/2026-07-28/basic/index)
