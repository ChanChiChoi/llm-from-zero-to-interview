# 第二十二册第 21 章：MCP Resources 选择与新鲜度证据

核验日期：2026-12-07

## 本章新增核验点

1. Resource 用 URI 唯一标识，ResourceTemplate 用 URI 模板描述可参数化地址；模板描述不是已读取的数据。Resource 描述字段包括 `name`、可选 `title`/`description`/`mimeType`/`annotations`/`size`；模板 MIME 类型仅在匹配资源类型一致时才适合提供。
2. `resources/list` 与 `resources/templates/list` 用于发现描述，`resources/read` 用具体 URI 读取。单次读取可返回多个内容项；每项可包含文本 `text` 或 Base64 二进制 `blob`，MIME 类型提示格式但不替 Host 做解码、模型适配或权限判断。
3. Resources 是 application-driven：Host 可通过 UI 显式选择、搜索/过滤或自动规则决定如何把资源纳入应用上下文；协议不强制 UI。Server 公布的资源集合可以按请求授权范围变化。
4. `subscriptions/listen` 取代旧 `resources/subscribe` 路径。资源清单变化通知与某个 URI 内容更新通知是不同事件；订阅消息不携带更新正文，Client 收到后需重新 list/read。通知与缓存提示互补，通知会使相关新鲜缓存失效。
5. 列表分页使用不透明 `nextCursor`，页面大小由 Server 决定；客户端不得解析或改写 cursor。`ttlMs` 是新鲜度提示，不是数据保持不变的保证；`cacheScope: "private"` 的缓存不得跨授权上下文共享，Server 不能仅靠此字段实施权限控制。
6. URI 不自动授予文件/数据访问权限。当前规范要求 Server 校验 URI、检查敏感资源权限并防止 `file://` 路径穿越；`https://` 资源用于 Client 可直接从网页获取的场景。Roots 在 `2026-07-28` 协议版已弃用且此前仅为信息提示，本章为聚焦资源地址安全，不再展开其使用细节。

## 主要证据

| 证据级别 | 来源 | 支持的结论 |
| --- | --- | --- |
| A：当前协议规范 | [MCP Resources 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/server/resources) | application-driven 交互、按凭据变化的可见集合、list/read/template、文本和二进制内容、URI scheme、安全要求、资源更新通知。 |
| A：当前协议规范 | [MCP Subscriptions 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions) | `subscriptions/listen` 过滤、确认、通知关联、取消，以及旧 subscribe RPC 的替代关系。 |
| A：当前协议规范 | [MCP Pagination 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/pagination) | 不透明 cursor、Server 确定页大小、`nextCursor` 流程及错误处理。 |
| A：当前协议规范 | [MCP Caching 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/caching) | `ttlMs` 新鲜度语义、`cacheScope` 公私范围、授权上下文隔离、通知与缓存的失效关系。 |
| A：当前协议规范 | [MCP Roots 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/client/roots) | Roots 弃用日期及其作为信息提示而非访问控制的边界；正文保留简洁，研究记录用于事实追溯。 |

## 边界

- 协议字段、缓存和通知规则绑定 `2026-07-28` 规范版；后续版本或特定 SDK 行为更新时需重新核对。
- 正文的 JSON 是协议结构示意，不包含请求 `_meta` 中必需的版本、Client 信息和能力字段；没有运行 MCP Server，也没有验证 Host/模型的多模态适配。
- 本轮没有检索质量、模型上下文刷新、缓存命中或延迟数据；正文列出的是工程检查项，不代表某种策略已被实测证明优于其他策略。
