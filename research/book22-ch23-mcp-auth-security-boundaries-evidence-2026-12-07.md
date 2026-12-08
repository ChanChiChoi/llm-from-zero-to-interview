# 第二十二册第 23 章：MCP 授权与安全边界证据

核验日期：2026-12-07

## 本章新增核验点

1. MCP Authorization 是可选的 transport-level 能力，规范定义 HTTP-based transport 的 OAuth 流程；HTTP 实现支持时 SHOULD 遵守。stdio transport SHOULD NOT 复用此流程，通常从环境取得凭据。
2. 客户端授权和 token 请求都 MUST 带 RFC 8707 `resource` 参数，标识适用的 MCP Server；HTTP 请求用 `Authorization: Bearer` 头发送 token，不能放 URL query；Server MUST 验证 token 是为自身签发，且 MUST NOT 接受或转发不发给自身的 token。
3. Token audience/transport authorization 不等同于具体业务对象授权。服务端仍需以真实主体、租户、资源与动作检查指标查询或工单写入权限。
4. Token passthrough 是明确禁止的反模式。Confused deputy 风险需限定到安全指南描述的条件组合：代理对第三方服务共用静态 client ID、允许 MCP Clients 动态注册、第三方授权服务器通过 Cookie 记忆同意、代理没有按 MCP Client 实施独立同意。
5. MCP `2026-07-28` 将 Dynamic Client Registration 标为 deprecated，保留兼容；规范建议 Client 与 Authorization Server 支持 Client ID Metadata Documents。仍有 DCR 的代理需重点检查逐 Client consent。
6. 远程 Client 如自动请求 MCP Server 提供的 OAuth metadata URL，可能被 SSRF 诱导访问内网、云 metadata、localhost 或重定向目标；服务端部署的 Client 应按环境限制出站目标并处理 DNS/redirect 风险。
7. Streamable HTTP MUST 验证 Origin 防止 DNS rebinding；本地 Server SHOULD 绑定 loopback 并 SHOULD 配置连接认证。若启用 `x-mcp-header`/`Mcp-Param-*` 参数镜像，处理正文的 Server MUST 比较 header 与 body，避免网关路由与执行采用不同值。
8. 本地 stdio Server 是以用户权限启动的子进程，协议并未提供 OS 级 sandbox；本地一键配置必须完整展示将执行的命令、说明执行代码风险、获得明确同意并允许取消。Roots 是信息提示，且 `2026-07-28` 版已弃用，不能承担访问控制。

## 主要证据

| 证据级别 | 来源 | 支持的结论 |
| --- | --- | --- |
| A：当前协议规范 | [MCP Authorization 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) | HTTP/stdio 授权范围、角色、发现、DCR 与 Client ID Metadata Documents、resource 指标、Bearer 请求头、token audience 和状态码。 |
| A：当前协议规范 | [MCP Authorization Security Considerations](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization/security-considerations) | token 受众验证、PKCE、token 存储和传输安全等 MUST/SHOULD 要求。 |
| A：当前安全指南 | [MCP Security Best Practices](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices) | Confused deputy 攻击条件和 per-client consent、token passthrough、SSRF 与本地 Server 命令同意。 |
| A：当前协议规范 | [MCP Streamable HTTP 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http) | Origin 校验、loopback、连接认证建议、Mcp-Param header 映射和 header/body 一致性验证。 |
| A：当前安全指南 | [MCP Local Server Security](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/local-server-security) | 本地 stdio 同信任域、子进程继承环境/文件/网络权限，以及 OS/运行方式负责隔离。 |
| A：当前协议规范 | [MCP Roots 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/client/roots) | Roots 弃用状态及其信息提示而非访问控制的边界。 |
| A：IETF 标准 | [RFC 8707 Resource Indicators](https://www.rfc-editor.org/rfc/rfc8707) | OAuth `resource` 参数标识 token 预期的受保护资源，支持对受众的绑定。 |

## 边界

- 规范性要求与安全指南分别标注；安全风险只在对应部署条件存在时成立，不推广为所有 MCP Server 的必然漏洞。
- 协议细节绑定 `2026-07-28`，包括 DCR 状态、Mcp-Param 行为和 Roots 生命周期。后续规范修订需复核。
- 本轮没有执行 OAuth 授权流程、部署远程/本地 Server 或做渗透测试；章节给出检查位置，不声称目标实现已通过安全验证。
