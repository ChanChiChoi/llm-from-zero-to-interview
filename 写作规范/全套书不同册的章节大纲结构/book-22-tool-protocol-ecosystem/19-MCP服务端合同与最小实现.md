# 第 19 章 MCP 服务端合同与最小实现

本章将 MCP Server 从抽象协议端点落实为实现者需要提供的工具/资源/Prompt 声明与请求处理合同，使读者能理解最小互操作服务由哪些部分组成。以官方 MCP TypeScript SDK v2 对 `2026-07-28` 的教程为实现参照；SDK 的语言、依赖和便利 API 是实现选择，不是协议强制要求，也不代表生产平台架构。

## 19.1 把领域操作映射为 MCP 能力

本节说明 Server owner 如何决定哪些领域操作暴露为 Tool、哪些数据组织成 Resource、哪些可复用消息模板成为 Prompt，并为其提供清楚名称、描述、输入结构和结果语义。映射需要保留领域边界、错误和授权要求，不能仅把内部函数名原样公布。

## 19.2 声明能力与处理 list/call/read/get

本节覆盖 server/discover 及 Tools、Resources、Prompts 各自的 list 与调用/读取/获取合同，说明能力声明决定客户端可以发现哪些操作。Tool list 与资源集合可受每请求授权影响；缓存 TTL、pagination 与 list-change 通知改变客户端发现行为，但不等同于请求执行结果。

## 19.3 Tool 输入、结果内容与协议错误

本节说明 `inputSchema`、参数校验、`CallToolResult.content`、错误标记与 JSON-RPC protocol error 的区别，并解释 Server 可以如何向上游返回清晰可处理的执行结果。SDK 可在 handler 前验证 schema，但业务正确性和外部副作用策略仍由工具实现和 Runtime 负责；不要把某 SDK 的异常包装写成规范统一行为。

## 19.4 MRTR 与需要额外输入的操作

本节解释现行协议如何用 `input_required`、`inputRequests`、`requestState` 与 `inputResponses` 完成多轮交互，替代旧版请求处理中 server-to-client 独立请求。重试请求有新 JSON-RPC ID，opaque request state 的保存和校验由具体实现负责；这是协议级往返模式，不等同于完整工作流/任务状态机。

## 19.5 传输绑定和互操作检查

本节比较 stdio 的子进程标准流 framing 与 Streamable HTTP 的 POST/JSON 或 request-scoped SSE，说明 transport 决定消息承载、元数据、取消/终止方式，不改消息语义。协议实现需要对照目标 SDK 与版本检查 client/server 互操作；SDK Inspector、教程程序和 transport 细节属于开发验证工具/实践。
