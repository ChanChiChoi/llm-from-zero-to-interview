# 第二十二册第 41 章：能力组合生命周期与撤销研究记录

## 研究范围

- 核验日期：2026-12-08。
- 章节主题：跨 Skill、Plugin、MCP Server、Connector、身份和宿主策略追踪发布、调用、升级、缓存、撤销和恢复。
- 教学案例：Agent 通过 CRM Connector 和 MCP Server 生成客户月报。
- 核对 Agent Skills 规范、MCP 2026-07-28 规范、OAuth RFC 7009 和当前 ChatGPT 自定义 MCP 帮助页。Help Center 页面显示最近更新于核验日前 5 天，因此更新旧稿中基于 2026-12-01 页面口径的 ChatGPT 例子。

## 已核实事实

### 1. 能力组合包含多个独立发布和授权对象

Agent Skills 规范定义 Skill 目录、`SKILL.md`、可选脚本/参考/资源；它不定义 Plugin、MCP Server、Connector、身份凭据或宿主策略的统一发布和授权流程。章节因此把月报任务拆为独立组件及其引用、连接、授权和执行关系。

来源：[Agent Skills specification](https://agentskills.io/specification)。

### 2. MCP 工具发现不等于组织审批或业务访问授权

MCP Tools 规范规定 `tools/list` 返回当前可用工具集，该集合可随时间变化，也可按请求携带的授权上下文变化；它不应按连接状态或同连接其他请求副作用变化。Server 可声明 `listChanged`，若如此应向已通过 `subscriptions/listen` 明确请求 `toolsListChanged` 的 Client 通知工具变化。MCP 本身不规定唯一的用户交互/管理员审批流程。

来源：[MCP Tools 规范 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)、[MCP Subscriptions 规范 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions)。

### 3. MCP 缓存时长提示不是内容稳定承诺

MCP Caching 规范定义 `ttlMs` 为 Client 可把缓存结果视为新鲜的时间提示，不保证底层结果在这段时间内不变；Server push notification 与 TTL 可以配合。接到相关通知会使缓存结果过期。工具目录变化通知需相应能力声明和客户端订阅；刷新列表不等于取得新权限或审批。

来源：[MCP Caching 规范 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/caching)、[MCP Tools 规范 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)。

### 4. OAuth refresh/access token 撤销行为不同

RFC 7009 要求授权服务器支持 refresh token 撤销，并建议支持 access token 撤销。若授权服务器不支持 access token 撤销，撤销 refresh token 不会立即使已经签发的 access token 失效。该标准描述 token 与 authorization server 的行为，不会取消已经在途的请求、撤回已复制数据或回滚远端业务副作用。

来源：[RFC 7009: OAuth 2.0 Token Revocation](https://www.rfc-editor.org/info/rfc7009/)。

### 5. ChatGPT 当前动态工具、快照与管理员更新行为

当前 ChatGPT Help Center 页面（本次抓取显示更新于核验日前 5 天）说明：

- `Use dynamic tools` 开启时，每条连接发现自己的工具，工作区管理员可审阅并选择启用新工具。
- 关闭时使用共享工具/输入快照，直到管理员审阅并发布更新。
- 在线 MCP 定义与冻结快照不一致时，工具调用可能报错；向后兼容变化可能继续工作，不兼容变化需要管理员/所有者从工作区设置刷新。
- 当前错误不会自动提示更新，也不会主动通知管理员。
- 业务版和 Enterprise/Edu 管理员可以刷新现有自定义 Server 工具列表；Enterprise/Edu 管理员还可以配置具体动作和访问组。

章节仅用前四点解释产品中的特定缓存/快照路径，不将其说成 MCP 协议通用合同。

来源：[Connecting custom MCP servers in ChatGPT](https://help.openai.com/en/articles/12584461-connecting-custom-mcp-servers-in-chatgpt)。

## 证据边界与正文处理

- 生命周期表是工程设计检查路径，不是任何协议规定的统一状态机。
- 兼容性分接口、行为和权限变化分析；发布/审批、工具发现、用户授权和服务端对象权限不是同一状态。
- 事故演练需要区分未来调用、排队调用、在途副作用、已提交数据和撤销生效；只停用包不能代替身份或服务端处置。
- ChatGPT 例子已按当前 Help Center 口径更新，产品版型、动态工具和固定快照状态仅说明 ChatGPT。
- 本轮未连接 CRM 或 ChatGPT 租户，未执行 OAuth 撤销、MCP 工具刷新或数据副作用。
