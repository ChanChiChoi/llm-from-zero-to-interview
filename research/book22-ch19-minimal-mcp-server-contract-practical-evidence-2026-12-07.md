# 第二十二册第 19 章：MCP Server 合同与最小实现证据

## 研究问题与范围

- 研究日期：2026-12-07。
- 读者任务：能把一个领域数据服务映射为 Tool、Resource、Prompt，读懂 `list/call/read/get` 合同，并按目标传输检查最小 Server 的行为和失败边界。
- 协议范围：MCP `2026-07-28`。
- 实现范围：官方 MCP TypeScript SDK v2；核对到发布版本 `2.4.0`。Node.js/Zod 示例是教学实现，不能代表其他 SDK 或生产平台。
- 检索词包括：`MCP TypeScript SDK v2 registerTool registerResource registerPrompt serveStdio`、`MCP 2026-07-28 cacheScope private ttlMs pagination`、`MCP TypeScript SDK v2 tool input validation isError protocol error`、`MCP stdio Streamable HTTP 2026-07-28 transport cancellation`、`MCP beginner first server JSON-RPC inspector`。

## 协议与实现发现

### 三种原语与领域服务边界

MCP Tools 是模型可调用的操作；Resources 是应用选择并读取的只读数据；Prompts 是 Client 可展示给用户的消息模板。相同业务数据可以被不同原语复用，但控制者、输入和输出合同不同。注册一个接口不会自动带来认证、授权、用户确认或副作用治理。

- [MCP Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)：工具声明、调用、结果内容和错误标记。
- [MCP Resources](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)：URI 资源与读取结果结构。
- [MCP Prompts](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts)：消息模板、发现与获取。
- [MCP Server Features Overview](https://modelcontextprotocol.io/specification/2026-07-28/server/index)：Prompt、Resource、Tool 的控制归属。
- [MCP Server Features Overview](https://modelcontextprotocol.io/specification/2026-07-28/server/index)：组件控制归属和 Server 能力范围。

### list、缓存和变化

`server/discover` 回答支持的协议版本和能力；工具、资源、Prompt 的 list 方法各自返回可发现条目，调用/读取/获取方法才执行具体操作。现代 MCP 可对分页 list 使用不透明 cursor；`2026-07-28` 中 `server/discover`、各类 list 和 `resources/read` 的完整结果必须提供 `ttlMs`、`cacheScope`。TTL 是 freshness hint 而非数据不变承诺；`public/private` 表示是否可跨授权上下文共享。缓存由 Client 或中间层决定，通知需通过 Client 显式打开的 `subscriptions/listen` 获取。

- [MCP Discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)：discover 请求与能力结果。
- [MCP Pagination](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/pagination)：支持分页的操作、opaque cursor 和错误处理。
- [MCP Caching](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/caching)：缓存结果、TTL 和 scope 的协议语义。
- [MCP Subscriptions](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions)：变更订阅过滤器、确认和 stream 生命周期。

### SDK v2.4.0 的 Server 写法

官方 TypeScript SDK v2 提供 `McpServer`、`registerTool`、`registerResource`、`registerPrompt` 和 `serveStdio(factory)`。Node.js 20+、ESM、Zod 4 和 `tsx` 是该教程给出的最小开发环境；SDK 由 Zod schema 导出 JSON Schema、做运行时参数验证并推导 callback 类型。固定 SDK 主版本非常重要，因为 v1 和 v2 的包名、注册 API、参数和错误包装并不相同。

- [TypeScript SDK v2 Build your first server](https://ts.sdk.modelcontextprotocol.io/v2/get-started/first-server)：可按步骤追踪工具 schema、handler、stdio 与 Inspector 操作。
- [TypeScript SDK v2 Resources](https://ts.sdk.modelcontextprotocol.io/v2/servers/resources)：静态 URI 资源和 `{ contents: [...] }` 读取回调。
- [TypeScript SDK v2 Prompts](https://ts.sdk.modelcontextprotocol.io/v2/servers/prompts)：`argsSchema` 和 `{ messages }` 回调。
- [TypeScript SDK v2 Errors](https://ts.sdk.modelcontextprotocol.io/v2/servers/errors)：工具错误与协议错误在该 SDK 中面向不同调用者。
- [TypeScript SDK v2 Schema Libraries](https://ts.sdk.modelcontextprotocol.io/v2/advanced/schema-libraries)：schema 到 JSON Schema、调用前验证及输入类型推导。
- [TypeScript SDK Release History](https://github.com/modelcontextprotocol/typescript-sdk/releases)：研究日期可见稳定 v2 发布线及 2.4.0 发布记录；后续维护时版本仍须重新核实。

该 SDK 将工具参数 schema 校验失败及 handler 失败呈现为模型可见的 `isError: true` 工具结果；Resource/Prompt callback 失败则使用协议错误通道。此映射属于 SDK 实现，不应推广为所有语言实现都一致。业务规则、用户授权和真实后端结果仍由 Server/应用检查。

### 传输与取消

stdio 由 Client 启动子进程，以单行 JSON-RPC 在 stdin/stdout 传递消息；stdout 不能混入普通日志，日志写 stderr。Streamable HTTP 中每个 JSON-RPC 请求是独立 POST，响应为单个 JSON 或该请求自己的 SSE 流；现代修订移除了 GET stream endpoint 和协议 session。stdio 使用取消通知，HTTP 通过关闭对应响应流取消，语义与消息层分离。HTTP 实现还需处理协议要求的 Origin 验证和适当认证。

- [MCP stdio Transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio)：进程启动、换行 framing、消息通道、取消与关闭。
- [MCP Streamable HTTP Transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)：POST、JSON/SSE、版本请求头、现代取消与 HTTP 安全要求。
- [TypeScript SDK v2 Serve over stdio](https://ts.sdk.modelcontextprotocol.io/v2/serving/stdio)：SDK factory、stdout/stderr 和 Inspector 实践。
- [MCP Inspector](https://modelcontextprotocol.io/docs/tools/inspector)：开发期连接 Server、查看和调用工具。

截至 2026-12-07，Inspector 文档列出的运行环境为 Node.js 22.23.4+、24.22.1+ 或 26.12.1+；它比官方 Server 入门教程给出的 Node.js 20+ 要求更高。该差异会影响开发者能否运行 Inspector，但不是 MCP Server 代码自身的最低运行要求。

## 讲解来源及证据边界

- 官方 SDK 的 “Build your first server” 以一个工具、安装、输入 schema、stdio、Inspector 操作逐步展开，可支持初学者操作路线；其教程本身不是多原语生产架构或生产效果证据。
- Microsoft [MCP for Beginners](https://github.com/microsoft/mcp-for-beginners) 提供角色词汇、Client/Server 和 JSON-RPC 的入门组织线索；课程中的旧版握手示例不能作为 `2026-07-28` 行为依据。
- 当前资料没有给出本地术语表示例在真实生产负载下的准确率、时延、吞吐或成本数据。代码只说明一种 API 接法，不推导生产性能或减少开发成本的结论。
- 未执行代码或测试，因此 SDK 示例的 API 依据来自 v2.4.0 发布材料和官方当前教程；文档一致性不等同于本地编译/运行验证。

## 未解决边界

- 不同 SDK 可能对注册、schema 验证、默认缓存和异常包装采用不同 API 或行为；协议规范与某个 SDK 的行为须分开描述。
- HTTP 认证、企业策略、后端授权、幂等、重试和真实数据隐私超出本章最小代码范围，不能由 MCP Server registration 替代。
- 教学术语表仅用合成数据，不能据此代表动态数据库、权限相关列表或大规模分页目录的缓存与可用性设计。
