# 企业能力接入控制面：研究证据

日期：2026-12-07
范围：第二十二册第 16 章正文修订。关注能力来源、按请求暴露、策略执行边界、变更传播与审计。协议事实以标注版本的官方资料为准；供应商实现是示例，不是唯一架构。

## 证据与适用范围

| 来源 | 本章采用的事实 | 边界 |
| --- | --- | --- |
| [MCP Registry About](https://github.com/modelcontextprotocol/registry/blob/main/docs/modelcontextprotocol-io/about.mdx) | 截至核验日官方 Registry 仍标记 Preview，目标是公开可访问的 MCP Server 元数据；包含发布者命名空间和发现信息。 | 不证明收录服务在线、行为安全或经企业审批。内部私有目录是企业治理选择，不是 Registry 的功能承诺。 |
| [A2A v1.0.1 Specification](https://a2a-protocol.org/v1.0.1/specification/) | Agent Card 描述 Agent、接口、能力和认证方案；可用 JWS 签名；安全方案帮助 client 连接；协议要求 Agent 按自身授权模型限制每个操作和可见资源。 | 签名校验证明的是签名完整性及其密钥对应关系；组织还需信任密钥来源。A2A 不替组织定义完整业务授权模型。 |
| [OpenAI Tool search](https://developers.openai.com/api/docs/guides/tools-tool-search) | Responses API 提供 hosted 与 client-executed 两种搜索；client-executed 允许应用按其控制的项目/租户状态检索并返回候选工具。 | API 和模型支持范围随产品文档变化；不能把该机制外推成跨供应商能力，也不等于后端授权。 |
| [Anthropic Tool search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool) | `defer_loading` 控制工具定义何时进入模型上下文；请求仍包含完整工具定义以供 API 搜索并展开。 | 这是 Anthropic Messages API 当前实现细节；只说明上下文加载行为，不证明后端服务授权。 |
| [MCP Tools 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) | `tools/list` 返回当前请求可用工具；集合可依请求授权变化，但不能因连接状态/其他请求产生隐式变化。 | 仅覆盖 MCP 列表及协议行为，不规定完整企业目录、审批或业务级权限。 |
| [MCP Authorization 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) | 对 HTTP transport 的 MCP 授权流程以 OAuth 资源服务器和 access token 为核心；授权服务器实现超出协议范围。 | 传输访问授权与订单等业务资源授权不同；不能从取得 MCP token 推出具体业务操作均已获准。 |
| [OPA Agent Tool Calling](https://www.openpolicyagent.org/docs/agent-tool-calling)；[OPA Integrating OPA](https://www.openpolicyagent.org/docs/integration) | OPA 官方示例将 harness 作为 policy enforcement point（PEP），OPA 作为 policy decision point（PDP）；决策接口与策略管理可分离。 | 这是 OPA 示例和部署选择，PEP/PDP 职责可由其他系统实现；不能直接推导所有授权判断都必须集中到 OPA。 |
| [Envoy External Authorization](https://www.envoyproxy.io/docs/envoy/latest/configuration/http/http_filters/ext_authz_filter) | Envoy HTTP filter 可调用外部 HTTP/gRPC 服务决定是否放行请求。 | 这是 HTTP 网关实现示例，不替代业务服务对资源状态和权限的最终检查。 |
| [MCP Caching 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/caching)；[MCP Subscriptions 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions) | `ttlMs` 是 freshness hint 而非数据不变保证；`cacheScope: "private"` 不能跨授权上下文共享。`subscriptions/listen` 通过订阅过滤器传递 client 明确请求的变更通知。 | 缓存与通知不能撤销已进入模型上下文的旧定义、已授权会话或正在执行的业务动作。组织仍需实现其更新/撤销路径。 |
| [OpenTelemetry GenAI execute_tool conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/execute-tool.md) | 截至核验日约定状态为 Development；工具参数与结果标注为 Opt-In，来源提示这些字段可能含敏感值。 | 语义约定是观测数据建模，不规定企业必须记录或保留这些内容。字段配置应按数据分类决定。 |
| [W3C Trace Context](https://www.w3.org/TR/trace-context/)；[OWASP Logging Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html) | Trace Context 用于跨服务传播和关联追踪；OWASP 建议避免直接记录访问令牌、密码及不应采集的敏感个人数据，并保护日志完整性与访问。 | Trace ID 不是身份凭证。日志字段、保留时间与法定义务须由组织及适用合同/法规确定，本章未规定通用审计 schema。 |
| [Microsoft Enterprise Architecture for Agentic AI](https://marketingassets.microsoft.com/adobe/assets/urn%3Aaaid%3Aaem%3Adf6bcc77-5a5c-46c4-8272-b3dbbb668806/original/as/Enterprise-Architecture-for-Agentic-AI.pdf) | 可作为“hub 汇聚身份、策略、资产、审计与遥测、workload 使用受治理端点”这一厂商架构组织方式的例子。 | 厂商建议，不是 MCP/A2A 标准或唯一拓扑；本章不从中推断性能或市场实践占比。 |

## 教学组织依据

全章使用售后助手的能力组合（内部订单 API、物流 MCP Server、承运商 A2A Agent），并在第 16.4 节具体追踪一次 `cancel_order(A-317)`：模型输出调用请求、应用把请求与可信身份关联、PDP 产生允许/拒绝决定、PEP 执行拦截/放行、后端再次检查资源状态并执行。后续用同一案例解释候选集合、缓存刷新、任务版本和撤销，帮助初学者沿对象与责任流理解控制面。

本例为教学设计，不声称源自真实生产事故或某厂商唯一方案。没有加入通用缓存 TTL、撤销传播延迟、审计字段/保留期限或性能收益数字，因为这些取决于具体部署，所列来源不支持统一数值结论。
