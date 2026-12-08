# 第 22 册第 49 章研究证据：MCP 企业能力平台

核查日期：2026-12-08

研究范围：面向企业内多 Host/Agent 接入多个 MCP Server 的目录、身份、工具/资源数据通路、发布、运行故障与部署拓扑；重点核验 MCP `2026-07-28` 当前合同。目标读者为初学者和需要讨论系统设计取舍的工程师。

检索方式：2026-12-08 使用 Web 搜索与官方文档站点定向检索，中英文关键词以英文为主，包含 `MCP 2026-07-28 stateless transport metadata tools list cache authorization security`、`MCP enterprise registry governance`、`MCP hosting strategy gateway authorization`、`enterprise MCP architecture governance Cloudflare`、`MCP Gateway control plane data plane`、`RFC 9110 idempotent methods`。随后打开 MCP 官方规范、官方 Registry、AWS Prescriptive Guidance、Cloudflare 工程文章、Microsoft MCP Gateway 项目页和 RFC Editor 原文；技术事实优先按协议规范与标准核验，企业架构案例只归纳作者明确报告的实践。产品文档按访问日期记录，不对未标发布日期的页面推测版本日期。

## MCP 协议合同与安全边界

- [MCP Specification `2026-07-28`](https://modelcontextprotocol.io/specification/2026-07-28)：定义 Host、Client、Server、JSON-RPC 及 Resources、Prompts、Tools 等协议对象；该版本的 core 使用无状态、自包含请求模型。规范定义互操作合同，不要求企业必须部署 Registry、Gateway、统一审批或某种控制面/数据面拓扑。
- [Transports overview](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports)：传输层负责消息如何封装、投递、传递请求元数据和发出取消/结束信号；它不改变协议消息语义。stdio 与 Streamable HTTP 是不同绑定。
- [Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)：`2026-07-28` 移除 Streamable HTTP GET 流端点和协议级 Session；客户端将每条 JSON-RPC 请求/通知作为独立 POST，服务器对请求返回 JSON 对象或该请求范围内的 SSE 流。该版本的 HTTP 请求会携带协议元数据及 `Mcp-Method`、适用时的 `Mcp-Name` 等镜像字段；正文仍是协议事实来源，字段冲突应被拒绝。
- [Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)：`tools/list` 返回当前请求者可用的工具，集合可随时间及请求所带授权变化。结果可以通过 `ttlMs` 与 `cacheScope` 声明缓存条件；列表变更通知需要客户端订阅对应通知流。规范建议应用清楚展示模型可见工具，并允许人拒绝调用；确认界面和企业策略仍由实现决定。
- [Authorization](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization)：MCP Authorization 是受保护 HTTP transport 上的可选授权合同，用来让 Client 代表资源所有者访问受保护 Server；stdio 实现不应照搬该 HTTP OAuth 流程。它没有定义企业租户隔离、对象级业务权限或退款审批规则。
- [Security Best Practices](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices)：讨论 confused deputy、token passthrough、SSRF、本地 Server compromise、OAuth URL 验证等具体风险及缓解方式。该文档指导 MCP 实现的安全检查，不替具体组织完成威胁建模。
- [RFC 9110, Section 9.2.2](https://www.rfc-editor.org/rfc/rfc9110#section-9.2.2)：HTTP 幂等性指相同请求重复执行对服务器的预期效果与执行一次相同；标准建议对非幂等操作，除非能确认实际语义幂等或原请求未执行，否则不要自动重试。HTTP 方法属性不自动证明具体退款业务操作可安全重复。

## 目录与企业部署

- [The MCP Registry](https://modelcontextprotocol.io/registry/about)：截至 2026-12-08 仍标注为 preview；定位为公开可访问 MCP Server 的官方 metadata 仓库，`server.json` 提供名称、定位/安装信息、描述及能力等发现材料。它不是企业私有 Server 的组织准入、租户策略或业务授权系统。
- [AWS MCP Hosting Strategy](https://docs.aws.amazon.com/prescriptive-guidance/latest/mcp-strategies/mcp-hosting-strategy.html)：按本地、远端和 Gateway 描述托管选择。本地部署便于访问用户本机资源，但软件分发、版本和运维更分散；远端托管便于集中管理访问和升级；Gateway 提供统一入口和路由，需同时处理身份与下游资源权限。该页是 AWS 的架构指导，不是 MCP 规范要求或跨供应商性能评测。
- [AWS MCP Governance Strategy](https://docs.aws.amazon.com/prescriptive-guidance/latest/mcp-strategies/mcp-governance-strategy.html)：建议分别考虑到 Server 和下游资源的身份授权、工具级授权、限流、运行指标及部署/分发管理；区分用户委派访问与工作负载/机器间授权，并建议为下游能力使用明确限定用途的凭据。此为 AWS 面向企业的实践建议。
- [Cloudflare: Scaling MCP adoption](https://blog.cloudflare.com/enterprise-mcp)：Cloudflare 工程团队报告了集中维护远端 Server、先审批、统一模板、写操作默认拒绝、审计、CI/CD、密钥管理以及按群体暴露只读/读写能力的内部实践。它说明一个团队如何组织平台，不能证明所有企业都应选择远端部署或相同治理分组。
- [Microsoft MCP Gateway](https://microsoft.github.io/mcp-gateway/)：该项目将 Gateway 描述为针对 MCP `2026-07-28` 的 Kubernetes 反向代理与管理层，提供逐请求路由/授权，并将控制面 Server 生命周期管理与处理请求的数据面分开。它是一个实现示例，不是协议新增角色或通用架构标准。

## 证据边界

上述规范支持协议角色、请求封装、身份传递和工具发现行为；供应商指导与工程博客支持其作者明确陈述的部署经验和设计选项。它们不能证明某一拓扑在所有企业更快、更安全或更便宜。目录可见性、Server 认证、工具级准入、下游业务对象权限和副作用审批是不同控制点；最终应按组织的身份、数据分类、网络、合规和运维约束设计并验证。
