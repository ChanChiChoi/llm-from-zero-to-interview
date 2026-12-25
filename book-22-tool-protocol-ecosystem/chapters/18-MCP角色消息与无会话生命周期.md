# 第 18 章：MCP 角色、消息与无会话生命周期

客服助手收到一句话：“帮我查一下工单 2187 现在由谁负责。”模型可能判断要调用工单工具，但模型发出的工具调用、Host 与 MCP Server 之间的协议消息，是两段不同的交互。本章跟着这次查询走一遍，弄清每个环节由谁负责、请求和响应怎样配对，以及新版本 MCP 为什么不再要求协议 session。

本章按 MCP `2026-07-28` 版讲现代流程。旧资料中的 `initialize` 握手和 `Mcp-Session-Id` 属于较早的协议版本；理解兼容旧服务时仍有用，但不能把它们当成现代流程的必经步骤。

## 18.1 Host、Client 与 Server 的职责

先把三个角色放到刚才的工单查询里看。

| 角色 | 在这次查询里做什么 | 出问题时先查哪里 |
| --- | --- | --- |
| Host | 承载客服助手，决定连接哪些 Server、用户是否要确认，并决定哪些返回内容可以交给模型 | 工单内容没有进入模型上下文，检查 Host 的选择、过滤和授权策略 |
| Client | 在 Host 内按 MCP 格式发送请求、接收响应，并把协议结果交还给 Host | 请求没发出去、响应对不上，检查 Client 的请求构造、连接和解析 |
| Server | 对外提供工单查询等能力，按请求调用自己的服务并返回结果 | 请求已到达但结果错误或超时，检查 Server 的能力实现及其后端依赖 |

三个角色是职责，不是三台机器。一个客服产品进程可以同时运行 Host 和多个 MCP Client；MCP Server 则可能是本机子进程，也可能是远端服务。排障时沿着“Host 是否决定调用 → Client 是否发出协议请求 → Server 是否正确处理”往下查，比一开始就盯着模型提示词更容易找到断点。[MCP 规范概览](https://modelcontextprotocol.io/specification/2026-07-28)

还要区分模型工具调用和 MCP 请求。模型可以输出“调用 `get_ticket`，参数是 `2187`”这样的结构化意图；Host 判断是否允许执行后，才由 MCP Client 把它变成发往 Server 的 `tools/call` 请求。模型的输出不是 MCP 消息，也不会自动替代 Host 的授权和用户确认。

## 18.2 JSON-RPC 消息与请求关联

Client 与 Server 之间的 MCP 消息采用 [JSON-RPC 2.0](https://www.jsonrpc.org/specification)。读一条请求，先认三个字段：`method` 表示要做什么，`params` 携带参数，`id` 用来和响应配对。下面是一次简化的工单查询；示例中的工单和姓名均为教学用虚构数据，并省略了传输层 HTTP 请求头等信息。

```json
{
  "jsonrpc": "2.0",
  "id": "ticket-query-17",
  "method": "tools/call",
  "params": {
    "name": "get_ticket",
    "arguments": { "ticket_id": "2187" },
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {}
    }
  }
}
```

Server 必须把同一个 `id` 放进对应响应。现代版用 `resultType` 标明本轮是已经完成，还是还需要 Client 补充输入；响应表示“工单已查到”时，数据在 `result` 中；例如：[MCP Tools：调用与响应](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)

```json
{
  "jsonrpc": "2.0",
  "id": "ticket-query-17",
  "result": {
    "resultType": "complete",
    "content": [
      { "type": "text", "text": "负责人：林晓；状态：处理中" }
    ],
    "isError": false
  }
}
```

`ticket-query-17` 只负责把这条响应和那条请求对应起来。它不是用户 ID、客服会话 ID，也不保证工单查询只执行一次。重试、幂等和副作用控制要由调用方和业务接口另外设计。现代 MCP 的请求 ID 必须是字符串或整数，不能为 `null`；同一发送方不能让两个尚未完成的请求共用一个 ID。[MCP Base Protocol：消息](https://modelcontextprotocol.io/specification/2026-07-28/basic/index)

定位错误时，要看失败发生在哪一层：

| 观察到的结果 | 含义 | 排查方向 |
| --- | --- | --- |
| JSON-RPC `error` | 这条协议请求没有按约定完成，例如方法不存在、参数不合法或版本不支持 | 检查方法名、消息格式、参数和协议版本 |
| JSON-RPC `result` 中 `isError: true` | 协议调用已得到结果，但工具执行没有完成业务目标，例如工单后端超时 | 检查工具实现、依赖服务和业务错误信息 |
| `resultType: "complete"` 且 `isError: false` | 本轮工具调用完成；仍需判断返回内容是否满足产品要求 | 检查数据是否正确、是否足够，以及 Host 怎样呈现 |

不要只看到 HTTP 200 就判断调用成功：HTTP 传输成功、JSON-RPC 请求成功、业务操作成功，是不同层次的证据。具体的状态码和协议错误还要结合所用传输与方法来看。

有些操作执行到一半需要用户补充输入。假设客服要发送一条回复，Server 发现还缺少用户确认。现代 MCP 不让 Server 在原调用之外另发一条 JSON-RPC 请求，而是把“需要确认”作为本次响应的一种结果返回。Client 展示确认界面，拿到用户选择后，用新的 `id` 重发原操作，并附上 `inputResponses`；如果 Server 给了 `requestState`，Client 原样带回。Server 要把收到的 `requestState` 当作外部输入：如果它会影响权限、数据访问或业务判断，就要验证其完整性；同时仍需验证用户回答和当前权限，不能把用户点击确认当成授权通过。[MCP 多轮往返请求（MRTR）](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr)

JSON-RPC 通知没有 `id`，因此不等待与它配对的响应。MCP 允许双方按规则发送通知，但 Server 不能主动另起 JSON-RPC 请求；需要 Client 提供信息时走上面的 MRTR。不要把“通知没有响应”理解成“Server 可以随时向 Client 发任何消息”。[MCP 消息模式](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns)

## 18.3 `server/discover`、逐请求元数据与能力

旧版 MCP 在连接开始时先执行 `initialize`，一次协商协议版本和能力；现代版不再依赖这次握手。每条现代请求都携带处理该请求所需的协议元数据：`protocolVersion` 和 `clientCapabilities` 必须提供，`clientInfo` 是可选的推荐信息。使用 HTTP 时，请求头也会带协议版本，供传输层处理。

Server 必须实现 `server/discover`，让 Client 可以一次查询 Server 支持的协议版本和能力。要注意“Server 必须提供”与“Client 每次都必须调用”不是一回事：Client 可以先 discover 再选择用法，也可以直接发起操作，在版本不兼容时处理 `UnsupportedProtocolVersionError`。例如客服产品启动时先 discover 一次，之后按当前请求的元数据调用工具；不必在每次查工单前重新探测。[MCP Discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)

`server/discover` 的结果会在 `result` 中列出 `supportedVersions` 和 Server 能力。Server 的软件名称和版本放在响应 `_meta` 的 `io.modelcontextprotocol/serverInfo` 中，不是 `DiscoverResult` 正文里的身份凭据。`serverInfo` 是 Server 自报的信息，适合展示、日志和调试；协议没有替它验明身份，不能依据它授予权限或改变安全策略。协议版本和能力说明双方能怎样说话，不等于认证用户，也不等于业务授权。

因此，遇到兼容问题时可以按这个顺序检查：请求携带的版本是否受支持；Server 声明的能力是否包含当前操作；双方是否满足所用扩展的要求。只有在协议和能力确认之后，再继续看业务权限与数据结果。[MCP 版本与兼容性](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning)

## 18.4 无协议 session 与应用状态

现代 MCP 不要求 Server 记住“这个连接之前是谁、做过什么”才能处理下一条请求。刚才的查询请求带了工单号，Server 可以据此查数据库；如果下一步要继续处理同一张工单，Client 再显式传入工单号或 Server 返回的任务句柄。协议不保存隐含会话，不代表业务系统不能保存工单、审批或购物车状态。

看一个面试中常见的部署问题：服务运行在三台实例后面，下一次请求可能落到另一台。只要这一轮请求自带协议版本、能力和业务所需参数，MCP 核心不要求负载均衡器把它粘回上一台实例。但如果业务状态只存在某一台机器的内存里，换实例仍会丢状态；团队需要数据库、共享缓存或显式句柄来保存和定位状态。协议无会话解决的是“协议请求不能依赖隐式连接记忆”，并不替业务系统解决数据持久化和一致性。[MCP `2026-07-28` 变更说明](https://modelcontextprotocol.io/specification/2026-07-28/changelog)

同样，SDK 里名为 `ClientSession` 的对象可能只是应用长期持有的客户端 API 对象。不能仅凭类名断定线上仍有 MCP session；应检查实际协议版本、请求元数据和传输消息。反过来，HTTP 长流也不自动等于协议 session：订阅流由 Client 显式打开，生命周期由该请求和传输连接决定。

## 18.5 通用能力与可选扩展

协议除了工具调用，还提供一些通用机制。它们帮助双方传递状态或减少重复工作，但不会替团队决定业务策略。

| 机制 | 实际能帮什么 | 团队仍要负责什么 |
| --- | --- | --- |
| 进度与取消 | 让调用方看到长请求进展，或表达停止请求 | 处理取消时机；判断已发生的外部副作用能否撤销 |
| 分页与缓存提示 | 分批读取较长列表；根据响应提示决定是否缓存 | 正确续取下一页；依据数据更新频率和权限设置缓存边界 |
| `subscriptions/listen` | Client 打开一条长请求流，并订阅明确列出的变更通知 | 管理流的连接、重连与刷新数据；流断开后重新订阅，不能假设错过的事件会自动补发 |
| 错误响应 | 说明协议层或能力调用层遇到的问题 | 把错误转成用户可理解的提示，并按风险决定是否重试 |

可选扩展则增加更专门的功能。比如 MCP Apps 提供对话中的交互界面；Tasks 扩展支持长时间运行的任务；Skills over MCP 用于发现和读取工作流说明。要使用某个扩展，Client 与 Server 都要显式声明支持，并按扩展规则处理不支持时的回退或报错。规范目录中有某个扩展，不代表线上两个组件已经实现它。[MCP 扩展总览](https://modelcontextprotocol.io/extensions/overview)；[`subscriptions/listen` 订阅规则](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions)

按 2026-07-28 版资料，MCP Apps 为 Stable，Tasks 和 Skills over MCP 处于 Beta；Roots、Sampling、Logging 标记为 deprecated。维护现有系统时，应结合实际协议版本、SDK 和能力声明判断能否使用，不能只凭旧教程或扩展名称推断部署行为。

面试时可以用一条请求链路检查自己是否真正理解了本章：Host 为什么决定调用该工具？Client 发出的 JSON-RPC 请求里，哪个字段把响应配回去？协议错误和工具业务失败分别看哪里？版本、能力与身份信息从哪里来、哪些字段不能当作安全凭据？如果请求落到另一台实例，哪些数据必须显式携带或外置保存？把这些问题讲清楚，才算从“知道 MCP 有什么角色”走到了能排查真实接入问题。

## 本章面试题

**Q1：MCP 的 Host、Client 与 Server 职责怎样分？**
回答要点：Host 是面向用户的应用，决定 UI、上下文、工具选择/授权/安全并管理 Client；Client 维持与某个 Server 的连接、发送请求/接收响应；Server 提供工具、资源、Prompt 等能力并处理调用。一个 Host 可连多个 Server。

**Q2：MCP 的 JSON-RPC 消息如何关联请求与响应？**
回答要点：请求带唯一 id（以及方法/参数），响应通过同一 id 关联结果或错误；通知无 id 不等响应。并发/交织请求时依赖 id 关联，不能按到达顺序配对；缺失/重复 id 会出错。

**Q3：无会话生命周期下状态应放在哪里？**
回答要点：协议无状态/逐请求握手使 Server 不必维护隐式会话；认证/上下文/参数/前置状态需随请求显式提供或由应用/Server 外部状态管理。应用要保存任务、缓存和用户上下文，不能假设 Server 记得上一请求。

**Q4：server/discover 与逐请求元数据、能力协商的作用是什么？**
回答要点：server/discover（按 2026-07-28 参考版本）用于发现 server 能力/协议/版本等信息；请求可携带协议版本/客户端元数据；初始化/能力声明让双方知道可用功能。具体字段随版本，必须核对规范而非硬编码旧握手。

**Q5：为什么通用能力与可选扩展要分开？**
回答要点：核心能力（工具/资源/Prompt/传输/错误）是互操作基础；扩展（订阅/任务/通知/特定认证等）可能可选/版本化。Host/Server 应声明并协商能力，缺失扩展时降级或拒绝，不能假设所有实现支持。

**Q6：MCP 消息协议错误与业务错误怎样区分？**
回答要点：JSON-RPC/协议错误表示方法/参数/协议层失败；工具调用返回的业务结果可包含 isError/业务失败/内容。应用需分别处理协议异常与业务失败，并保留调用/工具信息，不能把工具文本全当成功。

**Q7：通知和初始化/更新事件有什么用途？**
回答要点：通知可告知工具/资源列表变化、日志/进度/完成等；Host/Client 据此刷新或订阅。丢失/重复/乱序通知需通过重新发现/版本校验恢复，不应仅依赖一次通知就相信状态。

**Q8：传输方式对协议语义有什么影响？**
回答要点：stdio/HTTP 等只负责消息传输，请求/响应/通知/认证/取消语义仍由协议合同定义；不同传输的并发、超时、重连、会话能力和安全边界不同。更换传输不能假设旧行为全部保留。

**Q9：怎样实现一个最小 MCP 连接而不误解协议？**
回答要点：Host 选择 Server 传输、发送初始化/发现/能力消息并声明版本、列出/调用工具或读取资源、处理 id 关联/错误/通知、响应取消/关闭并记录 trace；认证/授权和业务验证在应用/Server 正确接入。

**Q10：怎样验证 MCP 实现的互操作性？**
回答要点：对照目标规范版本测试握手/版本协商、方法/字段/错误、并发 id、取消/通知/重连、不同传输、工具/资源/Prompt 返回类型和边界；用官方 schema/参考实现/互操作用例，不以单次 demo 成功代替。
