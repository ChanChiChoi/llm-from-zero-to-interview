# 第二十二册第 18 章：MCP 消息与无会话生命周期证据

## 研究问题与范围

- 研究日期：2026-12-07。
- 读者任务：从一次普通 MCP 请求中识别 Host、Client、Server、JSON-RPC 消息、版本元数据、发现、补充输入和跨请求状态；能据协议与业务边界定位故障。
- 版本范围：以 MCP `2026-07-28` 规范为当前协议参照；较早 `2025-11-25` 及以前的 `initialize` 生命周期仅作兼容对照。
- 检索范围：MCP 官方规范、MCP 官方发布与迁移资料、维护者 SDK 生命周期说明，以及初学者教程。事实性结论优先由对应版本的规范原文支持。
- 检索词包括：`MCP 2026-07-28 server/discover response _meta serverInfo`、`MCP resultType input_required requestState subscriptions/listen`、`JSON-RPC request IDs MCP modern`、`MCP beginner host client server JSON-RPC`。

## 核心发现

### 消息和错误层次

现代 MCP 消息以 JSON-RPC 2.0 为基础。Request 携带字符串或整数 ID，且活动中的请求 ID 不能重复；Response 复用请求 ID，以 `result` 或 `error` 返回。MCP 结果通过 `resultType` 区分完整结果和需要补充输入的结果。工具执行层失败可以出现在正常 JSON-RPC result 中并以 `isError` 表达，因此诊断应区分 JSON-RPC 协议错误、工具执行结果和传输层状态。

- [MCP Base Protocol：Overview](https://modelcontextprotocol.io/specification/2026-07-28/basic/index)：消息、ID、结果类型、错误、无状态和元数据规范。该规范支持协议层事实；它不说明某一具体产品怎样显示消息或重试。
- [JSON-RPC 2.0 Specification](https://www.jsonrpc.org/specification)：通用 JSON-RPC 消息格式与请求/响应关联。MCP 在自身规范中进一步收紧现代 ID 规则。
- [MCP Server Features：Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)：工具调用格式、`isError`、`input_required` 与新的请求 ID 规则。页面中的天气和 GitHub 账号仅是协议示例，不支持任何生产效果主张。

### `2026-07-28` 发现和逐请求元数据

每条现代请求都提供协议版本和 Client 能力；`clientInfo` 是可选的推荐字段。Server 必须实现 `server/discover`，但 Client 可选择直接请求并处理不支持版本的错误。discover 结果提供版本与能力，身份信息以响应 `_meta['io.modelcontextprotocol/serverInfo']` 承载。该身份由 Server 自报，协议不验证；只适用于展示、日志和调试，不能作为行为控制或安全依据。

- [MCP Discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)：固定修订版中的请求与响应结构、Server 实现要求、Client 可选调用及 `serverInfo` 的信任边界。
- [MCP Versioning and Compatibility](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning)：现代与旧版术语、逐请求版本/能力、版本不匹配及扩展协商。
- [MCP Go SDK：Lifecycle](https://go.sdk.modelcontextprotocol.io/protocol/)：说明同一 SDK 可以提供 `ClientSession` API 对象，同时服务不同协议生命周期；它是特定 SDK 的实现文档，不应推广成所有 SDK 的对象模型。
- [MCP TypeScript SDK：Supporting revision 2026-07-28](https://ts.sdk.modelcontextprotocol.io/v2/migration/support-2026-07-28)：记录 `serverInfo` 在响应 `_meta` 中、`clientInfo` 可选及 SDK 内部 MRTR 处理。适合核对该 SDK 的迁移行为；协议普遍要求以规范原文为准。

### 多轮补充输入、业务状态与无会话边界

MRTR 将需要 Client 输入的场景放在原始 `tools/call`、`prompts/get` 或 `resources/read` 的 `input_required` 响应中。Client 收集对应输入后重试原调用；每轮是独立请求，使用新的 JSON-RPC ID，原样回传不透明的 `requestState`。Server 收到回传的 `requestState` 必须当作攻击者控制的数据；若它影响授权、资源访问或业务判断，应校验完整性并拒绝验证失败的数据。协议无会话不等于业务应用无状态，跨请求状态应使用显式业务标识或受保护状态。

- [MCP Multi Round-Trip Requests](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr)：MRTR 生命周期、请求重试、输入响应及 `requestState` 的验证和重放边界。
- [MCP Base Protocol：Statelessness](https://modelcontextprotocol.io/specification/2026-07-28/basic/index)：明确连接本身不能代表对话/会话；跨请求状态需显式 ID；长流仍是其自身请求的响应流。
- [MCP 官方 2026-07-28 发布说明](https://blog.modelcontextprotocol.io/posts/2026-07-28/)：概述移除握手和协议 session、逐请求元数据以及 MRTR。发布说明适合了解改动动机，不替代规范细节。

### 订阅与可选扩展

`subscriptions/listen` 是 Client 主动发起的长请求，Server 只应发送 Client 订阅过滤器明确请求且 Server 支持的通知；断线后需重新建立订阅。它说明“没有隐含协议 session”并不等于“所有传输都是短连接”。扩展需要在双方能力中显式声明；扩展阶段会随时间变化，写作时应标注日期。

- [MCP Message Patterns：Subscriptions](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions)：过滤器、确认、通知关联、取消与断线处理。
- [MCP Extensions Overview](https://modelcontextprotocol.io/extensions/overview)：可选扩展机制和阶段；截至研究日期，MCP Apps 为 Stable，Tasks 和 Skills over MCP 为 Beta。
- [MCP Base Protocol：Overview](https://modelcontextprotocol.io/specification/2026-07-28/basic/index)：适用层级及已弃用能力状态。规范目录状态可变，需在后续维护时重新核验。

## 讲解来源与使用边界

- [Microsoft MCP for Beginners：Introduction](https://github.com/microsoft/mcp-for-beginners/blob/main/00-Introduction/README.md) 将 Host、Client、Server、Model 和 JSON-RPC 放进初学者课程结构，适合作为角色词汇的教学入口。该材料按 2025 年版生命周期组织，不能用来描述 `2026-07-28` 现代生命周期。
- [Microsoft MCP for Beginners：First Server](https://github.com/microsoft/mcp-for-beginners/blob/main/03-GettingStarted/01-first-server/README.md) 提醒读者认识 SDK 自动构造的 JSON-RPC envelope，并在日志或 Inspector trace 中识别它。该教学点可用于强调“知道协议字段如何读”而不是要求新手手工实现协议栈；版本行为仍以 MCP 当前规范为准。
- 规范及 SDK 页面提供协议消息和实现依据，不提供对某种组织讲解顺序可普遍提升学习效果的实验。因此采用一次合成工单查询作为讲解支架属于教学设计，不作已验证学习效果主张。
- 本章没有找到可支持 MCP 本身必然降低延迟、提升生产效率或减少接入成本的可比数据；相关效果不应从规范功能推导。

## 未解决边界

- 不同 SDK 对自动 discover、扩展协商和连接对象的 API 封装不同；正文只描述协议要求，不把某个 SDK 默认行为推广到所有实现。
- 协议能力声明不证明后端真实可用、当前用户有业务权限，也不替代组织级认证和授权设计。
- 工具与订阅接口说明的具体 HTTP 行为取决于传输和实现；本章只讲完成目标所需的消息/请求边界。
