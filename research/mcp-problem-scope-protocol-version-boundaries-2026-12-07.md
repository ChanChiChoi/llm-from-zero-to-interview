# MCP 解决的问题与协议边界：研究证据

日期：2026-12-07
范围：第二十二册第 17 章正文修订。聚焦 MCP 互操作动机、Host/Client/Server 与三类 Server 原语、协议责任边界、`2026-07-28` 生命周期和当前扩展状态。

## 证据与适用范围

| 来源 | 本章采用的事实 | 边界 |
| --- | --- | --- |
| [MCP Specification Overview, 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28) | MCP 旨在标准化 LLM 应用连接外部数据源和工具；使用 JSON-RPC 2.0 连接 Host、Host 内 Client 与提供能力的 Server；LSP 是设计灵感之一；规范列出当前核心功能与安全原则。 | 规范描述协议要求及目标，不量化开发成本、延迟、故障率等收益。正文将重复集成减少写成动机和机会，不报告固定收益。 |
| [MCP Server Features Overview](https://modelcontextprotocol.io/specification/2026-07-28/server) | Prompts、Resources、Tools 的控制归属分别概括为 user-controlled、application-controlled、model-controlled。 | “控制归属”描述原语如何使用，不等于模型本身拥有外部网络权限；Host 的具体交互和执行流程仍取决于实现。 |
| [MCP Tools specification, 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) | MCP Tools 可被模型发现与调用；Host 可决定 UI 和确认流程；工具列表按请求授权可变化；当前核心支持 `input_required` 及重试。 | 单个原语规范不能替代完整 Host 交互、服务业务规则或企业授权设计。 |
| [OpenAI Function Calling](https://developers.openai.com/api/docs/guides/function-calling) | 模型 API 可返回结构化工具调用请求，由应用执行后回传结果。 | 这是 OpenAI API 的一个实现样例，仅用来说明模型—应用层与 MCP client—server 层可组合，不把它写成跨供应商通用字段格式。 |
| [MCP Security and Trust & Safety](https://modelcontextprotocol.io/specification/2026-07-28) | 规范要求关注用户同意、数据隐私、工具安全，并明确协议本身无法在协议层强制全部安全原则，建议实现方建立同意流程和访问控制。 | 本章据此说明实现职责，不把安全要求误写为 MCP 能自动执行的企业授权。 |
| [MCP 2026-07-28 Specification Release](https://blog.modelcontextprotocol.io/posts/2026-07-28/)；[MCP 2026-07-28 Tools specification](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) | `2026-07-28` 移除 `initialize` 握手和 `Mcp-Session-Id` 协议会话；请求带版本和能力元数据；支持 `server/discover`、长时订阅流，以及由 `input_required` 表达的多轮请求。旧版本采用握手生命周期。 | 发布文档含维护者对架构效果的说明；本章只写规范机制，并明确不从“无会话”推导普遍性能收益。 |
| [MCP Subscriptions, 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions) | Client 通过 `subscriptions/listen` 主动开启订阅并声明通知类型。 | 长时订阅流不等于旧协议会话，也不构成任意时刻 Server 可主动发起请求的通道。 |
| [MCP Extensions Overview](https://modelcontextprotocol.io/extensions/overview) | 截至核验日，MCP Apps 为 Stable，Tasks 和 Skills over MCP 为 Beta；扩展有不同生命周期，需 opt-in 和双方支持，SDK 不必全部实现。 | 成熟阶段会随维护变化；该状态是 2026-12-07 的官方目录快照。实现者应核对具体扩展、版本和 SDK。 |

## 教学组织依据

本章用“两种应用 × GitHub/Jira”的集成问题说明 MCP 的互操作动机，再沿一次“Host 收到模型工具调用请求—MCP Client 调用外部 Server—结果回到 Host/模型”的路径解释角色关系。之后用责任表区分协议连接合同、模型规划、业务实现、授权、结果可信度和 Runtime 职责。购物篮 `basket_id` 用于说明无协议会话后，业务状态仍可由应用通过显式句柄保存。

这些均为教学场景，不声称来自生产案例。互操作是否减少某团队实际工作量、部署是否改善性能或可靠性，需针对其应用数、数据源、适配层、授权/版本差异测量；本章不提供未经来源支持的节省比例或性能数字。
