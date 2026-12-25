# 工具身份、委派与授权边界证据

研究日期：2026-12-07

适用范围：第二十二册第十二章。核对 OIDC 登录声明与资源访问 token 的用途、OAuth 受众与 token exchange、MCP HTTP 授权及 token passthrough 风险、授权决策接口，以及一个厂商的 Agent 委派实践。

## 检索范围

直接阅读 OpenID Foundation、IETF RFC Editor、IETF Datatracker、MCP 官方规范与安全指南、Microsoft Learn、AWS Security Blog 和 OWASP 的一手规范或官方实践资料。章节中的 U17、T1、A-104 和 `order-tool` 是教学场景；没有连接任何真实身份提供商、订单 API 或授权服务。

## 来源与证据边界

| 来源 | 资料类型与核对范围 | 可支持的结论 | 不支持的结论 |
| --- | --- | --- | --- |
| [OpenID Connect Core 1.0](https://openid.net/specs/openid-connect-core-1_0.html) | OpenID Foundation 最终规范；认证流程、ID Token、`aud` 校验与 Access Token | ID Token 是发给 OIDC client 验证的认证声明；Access Token 用于访问受保护资源。两者用途不同，client 应验证 ID Token 的 issuer、audience、有效期等要求。 | 不表示成功登录就自动获准访问任意业务对象；也不规定订单归属或业务状态如何授权。 |
| [RFC 9700：OAuth 2.0 Security Best Current Practice](https://www.rfc-editor.org/rfc/rfc9700.html) | IETF BCP；OAuth 安全建议与访问令牌受众限制 | 建议限制 access token 的权限并将其绑定到预期资源，资源服务器应验证 token 面向自身。 | 不表示短有效期、scope 或 audience 单独足以授权某个订单或业务动作。 |
| [RFC 8707：Resource Indicators for OAuth 2.0](https://www.rfc-editor.org/rfc/rfc8707.html) | IETF Standards Track RFC；`resource` 参数 | OAuth client 可向授权服务器指明受保护资源，以支持签发面向该资源的 token。 | 不强制所有授权服务器采用相同内部实现，也不代替资源服务器执行对象级权限检查。 |
| [RFC 8693：OAuth 2.0 Token Exchange](https://www.rfc-editor.org/rfc/rfc8693.html) | IETF Standards Track RFC；token exchange、subject/actor、模拟与委派语义 | 定义 OAuth token exchange 协议和相关 subject/actor 表达；可用于申请供下游资源使用的 token。 | 不定义所有部署通用的 JWT claim 集合、`act` profile、权限衰减策略或授权服务器行为。 |
| [Microsoft Entra OBO flow](https://learn.microsoft.com/en-us/entra/identity-platform/v2-oauth2-on-behalf-of-flow) | Microsoft 官方产品文档；中间层代表用户调用下游 API | 中间层验证面向自身 API 的 assertion，再申请面向下游 API 的 token；不能把面向其他受众的 token 直接用于下游 API。 | 不代表所有 OAuth/OIDC provider 使用相同端点、配置或 token claim。 |
| [MCP Authorization，2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) | MCP 官方规范；HTTP transport 上的 OAuth 授权边界 | 规范定义 MCP HTTP transport 的 OAuth 授权要求，并要求 token 对应其目标 MCP server。 | 不提供完整企业身份平台或下游业务 API 的对象级授权规则。 |
| [MCP Security Best Practices](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices) | MCP 官方安全指南；token passthrough | 将接受发给其他资源的 token 并原样转发列为安全反模式；server 应为其下游调用遵循正确受众边界。 | 不替具体部署决定是否支持 token exchange、用户委派或何种身份代理方案。 |
| [AuthZEN Authorization API 1.0](https://openid.net/specs/authorization-api-1_0-final.html) | OpenID Foundation 最终规范；PDP/PEP 请求和决定接口 | 授权请求可携带 subject、resource、action、context；接口响应包含布尔 `decision`，可选 context 的语义由实现定义。 | 不规定组织内部具体授权策略，也不让 PDP 接口自动成为实际阻止未授权请求的 enforcement point。 |
| [AWS Cognito token exchange for agents](https://aws.amazon.com/blogs/security/delegate-user-access-to-ai-agents-with-amazon-cognito-token-exchange/) | AWS 官方产品实践文章，2026-11-24；用户与 Agent 委派示例 | 展示 Cognito 某种 token exchange 实现，可用 `sub` 表示用户、`act` 表示行动服务，并按产品配置申请受限下游权限。 | 属于特定产品实现，不是所有 JWT 或 OAuth token 的通用 claim 约定；实际 actor 取决于执行交换的组件。 |
| [OWASP Authorization Patterns Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Patterns_Cheat_Sheet.html) | OWASP 安全指南；资源服务授权检查与策略实施 | 强调在可信主体、资源和动作上执行授权检查，不能假定网关或前端覆盖所有访问路径。 | 不替代项目对租户关系、资源状态、业务动作和授权策略的具体定义。 |

## 教学场景边界

U17 取消 A-104 的链路、`sub=U17`、`act.sub=order-tool`、`aud=orders-api`、`scope=orders.cancel` 等字段只用于帮助读者理解主体、行动服务、目标资源和动作如何分开。RFC 8693 允许表达 subject/actor 语义，但章节字段表不是 RFC 8693 的统一 token 格式；`act` claim 的形状与含义取决于具体授权服务器和 token profile。示例中还假定订单服务可以读取权威租户、归属和订单状态；实际系统须核对资源 API、策略源、租户模型、token audience 与撤销/过期行为。
