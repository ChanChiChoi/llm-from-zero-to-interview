# 第 23 章：MCP 授权、安全与信任边界

假设用户让助手完成三件事：读取本地服务日志、查询远程监控里的错误率、创建一张故障单。不要把“用户同意了这项任务”理解成“一切都安全了”。本机程序能读哪些文件、远程令牌能访问哪个 MCP Server、用户能否读取指定服务的数据、是否确认创建工单，分别由不同的边界检查。

本章沿着这项排障任务走一遍。读完后，遇到“令牌有效但工单被拒绝”“远程 Server 连不上”“本地工具索要不必要的权限”等问题，能判断该查 Host、OAuth、MCP Server、业务 API，还是操作系统。

## 23.1 Host、Client、Server 与用户同意

Host 是用户实际使用的应用，例如桌面助手或 IDE。它管理界面和用户身份，内部的 MCP Client 与 MCP Server 通信。Server 再通过自己的程序访问文件、数据库或业务 API。用户面对的是一项任务，系统里却有多个需要单独判断的决定：

| 发生在哪一步 | 用户要判断什么 | 这一步不代表什么 |
| --- | --- | --- |
| 配置本地 Server | 是否信任这段程序在本机运行 | 不代表它以后能无条件读取所有文件 |
| Host 向模型展示工具或资源 | 是否让当前对话使用这些能力或数据 | 不代表每次工具调用都已获业务授权 |
| 连接受保护的远程 MCP Server | 是否允许 Client 为当前资源申请访问令牌 | 不代表用户能访问所有项目、服务或记录 |
| 创建故障单等副作用操作 | 是否确认这次提交的内容和目标项目 | 不代替服务端的写入权限校验 |

MCP Tools 规范建议 Host 让用户知道哪些工具会提供给模型、何时发生调用，并保留拒绝调用的能力；需要确认时，应用可以按操作风险设置交互。因此，产品可以让只读错误率查询免确认，但在创建或关闭工单前展示动作和目标项目。规范给出的是 SHOULD 级建议，并没有规定所有工具都必须每次弹窗。[MCP Tools 用户交互说明](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)

本地 Server 的“一键配置”有更具体要求：如果 Client 会按配置命令启动本地代码，必须在执行前展示未截断的完整命令，说明这会在用户设备上运行程序，要求明确同意并允许取消。确认启动命令，只说明用户同意运行这个进程；它不能代替对后续高影响动作的审核。[MCP Security Best Practices：Local MCP Server Compromise](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices)

## 23.2 HTTP Authorization 与 OAuth 资源边界

远程 MCP Server 需要登录时，可以按 HTTP transport 的 MCP Authorization 规范使用 OAuth。把参与方想成三个角色：Client 代表用户发请求；MCP Server 是受保护资源的服务端；Authorization Server 在需要时与用户交互并签发访问令牌。MCP 授权是可选能力；实现 HTTP 授权时 SHOULD 遵守该流程。stdio 不使用同一套 HTTP OAuth 流程，通常从本地进程环境取得凭据。[MCP Authorization 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization)

实际接入时，工程师可以按这条线路检查：

1. Client 从 MCP Server 发布的受保护资源信息中发现对应的授权服务器，再按 OAuth 流程申请访问。
2. 请求授权和令牌时，Client 都带 `resource` 参数，说明令牌要交给哪个 MCP Server。它使用该 Server 的规范 URI；不要把它当成对所有下游系统通用的令牌。
3. Client 取得访问令牌后，在每个 HTTP 请求的 `Authorization: Bearer ...` 请求头中携带。令牌不能放在 URL 查询参数里。
4. MCP Server 验证令牌是否有效、是否为自己签发或面向自己。验证失败时请求应被拒绝；不能因为调用方声称令牌有效就继续转发。

这道检查回答的是“请求能不能进入这个 MCP Server”。它还没回答“这个人能不能看支付服务的指标”或“能不能在生产项目创建故障单”。这些问题必须由 MCP Server 或下游业务 API 根据真实用户、租户、目标对象和动作再检查。只知道请求有有效 scope，也不能跳过对象级业务规则。[MCP Authorization 安全考虑](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization/security-considerations)

遇到状态码时也要区分：令牌缺失、无效或过期通常是 `401 Unauthorized`；身份已识别但 scope 或业务权限不足通常是 `403 Forbidden`。检查日志时应同时记录请求目标、主体、授权结果和业务对象，避免只看到“OAuth 成功”就误判整次操作已获准。[MCP Authorization 错误处理](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization)

## 23.3 Token Passthrough 与 Confused Deputy

现在看指标 MCP Server：它收到发给自己的令牌，随后要访问监控平台。两段连接分别属于 MCP Server 和监控平台。Server 不能把收到的入站令牌不经检查地转交给监控平台。

这类做法叫 **token passthrough**：Server 接受一个并非为自己签发的令牌，再把它原样传给下游。风险是令牌可能本来是发给其他服务的，MCP Server 若没有验证受众，就可能越过本来该有的资源边界；下游日志也会难以判断究竟是谁发起请求、谁做了权限检查。MCP 规范明确禁止接受或转发不属于自己的令牌。正确做法是先验证入站令牌，再按监控平台的认证设计取得适用于下游服务的独立凭据。[MCP Authorization 安全考虑](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization/security-considerations)

**Confused deputy（困惑代理）**是另一种具体问题：一个代理服务持有访问第三方 API 的能力，却没确认“当前是哪一个 MCP Client 在请求、该用户是否同意这次第三方授权”，于是替来路不明的请求使用了自己的权限。MCP 安全指南列出一组会共同造成风险的条件：

- 代理对第三方授权服务器共用一个静态 OAuth Client ID；
- 代理同时允许各个 MCP Client 动态注册自己的 Client ID；
- 第三方授权服务器用 Cookie 记住“用户已同意这个静态 Client ID”；
- 代理没有在每个 MCP Client 进入第三方授权前，独立记录并检查用户同意。

四项条件同时出现时，第三方的旧同意可能被误当成当前 MCP Client 的同意。工程上的控制点是代理要逐个 MCP Client 展示调用方身份、请求的第三方 scope 和回调地址，并保存每个用户的同意记录。不是说所有代理或静态 Client ID 都有漏洞；风险来自同意身份被混用。

协议 `2026-07-28` 已将 Dynamic Client Registration（DCR）标为 deprecated，只为兼容旧授权服务器保留；当前规范建议 Client 和 Authorization Server 支持 Client ID Metadata Documents。若企业仍运行 DCR 兼容路径，应确认逐 Client 的同意检查仍有效。[MCP Security Best Practices：Confused Deputy](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices)、[MCP Authorization 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization)

## 23.4 远端和本地部署的攻击面

看 Server 部署在哪里。远程 HTTP 会经过网络和授权发现；本地 stdio 会启动一段本机程序；本地 HTTP 会打开一个能从网络栈访问的监听端口。排查安全问题时先确认属于哪一种：

| 部署方式 | 常见风险 | 该检查什么 |
| --- | --- | --- |
| 远程 Streamable HTTP | 假冒端点、令牌发错对象、OAuth 发现请求被引向内网 | 确认 HTTPS 与服务器来源；校验授权 URL 和重定向；服务端部署的 Client 限制出站目标，防止访问私网、云元数据和 localhost。 |
| 本地 stdio 子进程 | 安装恶意或被接管的程序；程序继承当前用户能读的文件、环境变量和网络权限 | 检查来源和版本；看清启动命令和环境变量；运行时用最小 OS 权限、容器或沙箱限制它能读写和连接的范围。stdio 本身不是沙箱。 |
| 本地 Streamable HTTP | 网页借 DNS rebinding 访问本机服务 | Server 验证 `Origin`；本机部署时只监听 loopback；仍应配置适当的连接认证。 |

OAuth 发现值得单独检查：MCP Client 可能根据 Server 提供的 metadata URL 去请求授权服务器。如果 Client 运行在公司服务器上，恶意或配置错误的 URL、DNS 变化或重定向可能诱使它访问公司内网或云元数据地址。应按实际网络限制目的 IP 和出站访问，并检查重定向，不能只验证最初的域名。[MCP Security Best Practices：SSRF](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices)

Streamable HTTP 还可把部分工具参数映射到 `Mcp-Param-*` 请求头，供网关或中间层识别。若网关按请求头里的 tenant 路由，而 Server 按 JSON 请求体里的 tenant 执行，两边看到不同值就会发生错路由。启用这种映射时，Client、网关和 Server 要采用一致来源；Server 必须校验请求头与正文相符，不符就拒绝。[Streamable HTTP 请求头映射与校验](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)

本地 stdio 的关键点是：Server 作为当前用户的子进程运行，能够访问该用户可读的文件、环境变量和网络。协议没有在进程外面自动套一个隔离层；若需要隔离，必须由 Host 或机器运维者通过 OS 权限、容器或沙箱实现。Roots 只提供路径提示，不限制 Server 实际能访问什么；在 `2026-07-28` 规范中 Roots 已弃用。[MCP Local Server Security](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/local-server-security)、[MCP Roots 规范](https://modelcontextprotocol.io/specification/2026-07-28/client/roots)

## 23.5 协议边界之外的控制

把“谁负责什么”列出来，能避免把一个安全措施误当成另一层的替代品：

| 责任方 | 必须处理的问题 | 典型做法 |
| --- | --- | --- |
| Host 产品 | 用户知道将暴露什么、正在执行什么吗？高影响动作能否拒绝或确认？ | 显示工具和 Server 来源；按风险展示待执行操作、目标对象和提交内容。 |
| MCP Client | 连接哪个 Server？令牌发给谁？远程发现 URL 是否安全？ | 按目标 Server 申请 token；保护 token；对服务端部署的 Client 实施 SSRF 和出站网络控制。 |
| MCP Server 与下游 API | 当前主体能否操作这个具体对象？令牌是否为此服务签发？ | 验证 token audience；按主体、租户、对象和动作做业务授权；使用适用于下游 API 的凭据。 |
| Host 与系统运维 | 本地程序实际能碰到哪些数据和网络？ | 核实来源并固定版本；限制环境变量、文件权限、进程权限和网络访问。 |
| 组织运行平台 | 凭据怎样轮换、撤销和调查？ | 安全存储令牌，限制生命周期，保留可关联主体和业务对象的审计记录。 |
| 模型与内容处理层 | 日志、网页或 Tool 返回中是否夹带不可信指令？ | 把外部内容当作数据处理；不要用模型的“我有权限”替代服务端校验。 |

回到故障单：用户同意创建，不能让模型直接调用成功；Host 还要展示待提交项目和内容，MCP Server 要验证令牌属于自己，工单 API 要核验用户的项目写权限。本地日志读取则由操作系统文件权限和 Server 自己的路径校验约束。每一层都只证明自己负责的那一件事。

面试时可以这样回答：我会按“用户是否同意、token 发给哪个资源、业务对象是否授权、代码运行时能访问什么”逐层检查。MCP HTTP OAuth 解决 Client 到受保护 Server 的传输授权，不替代业务对象权限；入站 token 不能 passthrough；本地 stdio 也不自带沙箱。出现代理时再检查静态 Client ID、DCR 和 per-client consent 是否可能把同意混在一起。这样既能指出风险，也能说明各项控制应该落在哪一层。

## 本章面试题

**Q1：MCP 中 Host、Client、Server 与用户同意怎样形成授权边界？**
回答要点：Host 面向用户并决定工具/资源使用与同意，Client 按 Host 策略连接 Server，Server 暴露能力并按令牌/权限校验。用户同意是动作/连接授权的一部分，不替代 Server/策略验证或沙箱。

**Q2：MCP 的 HTTP Authorization 与 OAuth 资源边界是什么？**
回答要点：远程 MCP 可用 HTTP 认证/OAuth 获取访问令牌，令牌受众/scope 应指向目标 Resource Server；Client/Server 校验 issuer/audience/scope 和过期，Token 不向无关服务发送。具体授权流按规范/产品。

**Q3：Token Passthrough 为什么危险？**
回答要点：把用户/客户端令牌原样转给另一个服务可能让接收方使用不属于其受众的权限、越权访问或泄露；应由资源服务校验 audience/scope，必要时换取下游令牌/服务身份。不能默认透传。

**Q4：Confused Deputy 在 MCP 中怎样发生？**
回答要点：有权限的 Client/Server 被恶意或低权限请求诱导，替调用者执行其无权动作（如利用服务身份/缓存/授权）；防法包括 token audience/scope、主体绑定、每动作授权、确认和最小权限，不能只靠调用方自报身份。

**Q5：远程和本地 MCP 部署的攻击面有什么不同？**
回答要点：远程涉及网络暴露、认证/授权、TLS、跨域/重放、多租户和远端数据；本地涉及进程/stdio、文件系统/本地凭据、插件/命令执行和宿主边界。两者都可能被恶意 Server/Client/内容攻击，需对应隔离。

**Q6：为什么 MCP 协议边界之外还需要控制？**
回答要点：规范定义消息/对象和部分授权机制，但不保证业务授权、输入安全、结果可信、沙箱、审计或所有实现一致；Host/Server/企业策略必须补权限、校验、确认、隔离和监控。

**Q7：OpenID/OAuth 的 scope/audience 怎样与工具权限结合？**
回答要点：令牌 scope/audience 限制可访问资源/动作范围，工具级策略再按资源/参数/风险检查；小 scope 令牌减少泄露影响，但还有用户/租户/对象 ACL。不能只看“已登录”。

**Q8：MCP Server 自身权限与用户权限如何区分？**
回答要点：Server 可能用服务凭据访问后端；必须避免成为越权代理（用户无权数据通过 Server 泄露）。应传递/校验用户授权或按用户/租户过滤，服务权限最小化并审计，不能把服务身份当所有用户授权。

**Q9：怎样设计 MCP 安全测试？**
回答要点：测未授权访问、错误 audience/过期令牌、scope 提升、token 泄露/透传、跨租户资源、恶意 Server/Client、注入内容触发工具、重放/取消/重连、本地进程/文件访问；预期拒绝/隔离并记录审计。

**Q10：怎样回答‘MCP 自带安全吗’？**
回答要点：不。MCP 提供协议/授权机制框架（如 OAuth 资源边界），安全取决于部署、令牌/scope/audience、Server 实现、宿主策略、沙箱和内容信任。既要遵循规范，也要做独立授权/隔离/测试。
