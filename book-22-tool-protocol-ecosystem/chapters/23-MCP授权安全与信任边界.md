# 第 23 章 MCP 授权、安全与信任边界

贯穿本章的是一个合成的排障任务：用户让助手读取自己选定的本地服务日志，向远程指标服务查询该服务最近十分钟的错误率，并在确认后创建故障单。看上去是一件事，实际经过 Host、MCP Client、多个 MCP Server、操作系统和业务 API。安全判断要沿着请求走一遍：用户让谁看到什么，令牌允许访问哪个资源，哪个服务检查具体业务动作，程序运行时能碰到哪些本地资源。

MCP 规定了部分通信和 OAuth 边界；Host 的用户界面、Server 对业务对象的授权和操作系统对进程的约束，仍由各自的实现负责。本章会把协议 MUST/SHOULD、官方安全指南和应用策略分开说明。

## 23.1 Host、Client、Server 与用户同意

Host 是承载助手的应用，例如桌面助手或 IDE；它管理用户交互，并在内部运行一个或多个 MCP Client。Client 按 MCP 协议连接 Server，发现并调用其能力。Server 暴露工具、资源等能力，最终通过自己的程序或下游服务读取数据、执行操作。Host 可以决定向模型展示哪些工具，但工具说明本身不能限制 Server 实际能访问的资源。

回到排障任务，用户可能要作出几种不同的决定：

| 用户决定 | 具体问题 | 它解决什么 |
| --- | --- | --- |
| 配置或启动本地 Server | 我是否信任这段本机运行的程序？ | 允许启动进程；不等于批准它以后所有操作 |
| 让 Host 暴露某项数据或能力 | 是否把选定日志交给助手，或允许它看到某个工具？ | 限定当前 Host 提供给模型的上下文和入口 |
| 授权远程 MCP 服务 | 是否让 Client 代表我访问这个受保护服务？ | 取得该资源服务器认可的访问凭据；不自动同意每一项业务动作 |
| 确认一次有副作用的操作 | 是否真的创建这张故障单，内容发给哪个项目？ | 让用户审核一项具体操作；服务端仍须检查调用者权限 |

MCP Tools 通常由模型发现和调用，但规范不规定统一的用户界面。规范 SHOULD 保留人拒绝工具调用的能力；应用 SHOULD 显示模型可用的工具、工具调用发生时给出明显提示，并在适当操作前请求确认。这是协议的交互建议，不是“每个工具每次调用都必须弹窗”的硬性规则。产品可按动作后果设计确认，例如只读错误率查询可与创建或关闭故障单采用不同交互。具体规则仍需由产品和组织定义。[MCP Tools 规范的用户交互说明](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)保留了实现自行选择 UI 的空间。

安装本地 Server 是另一个不同的决定。若 Client 支持一键配置并启动本地 Server，MCP 安全指南要求它在运行前展示未经截断的完整命令、说明命令会在用户系统上执行代码、取得明确同意并提供取消选项。这项要求针对一键配置流程；用户确认安装，不等于已经批准每次读文件或每次写入工单。[MCP 安全最佳实践](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices)进一步建议告知本地进程将继承哪些系统权限。

## 23.2 HTTP Authorization 与 OAuth 资源边界

MCP 的 Authorization 规范定义的是受保护 HTTP Server 的传输层 OAuth 流程。这里有三个角色：MCP Client 作为 OAuth Client 发起请求；MCP Server 作为 Resource Server 接收受保护请求；Authorization Server 与用户交互（如需要）并签发访问令牌。Authorization Server 可以由 Server 所属方运行，也可以是另一项服务。

2026-07-28 规范将此授权机制列为可选能力。实现 HTTP-based transport 授权时 SHOULD 遵循这套流程；stdio transport SHOULD NOT 使用同一 OAuth 流程，通常从进程环境取得凭证。因此，“本地 Server”不自动意味着某一种认证方式：本地 stdio、部署在本机的 HTTP Server、远程 Streamable HTTP Server 处于不同传输边界。[MCP Authorization 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization)明确限定了适用范围。

一次 HTTP 授权可按下面的关系理解：

1. Client 先从受保护资源元数据中发现该 MCP Server 对应的授权服务器，再准备请求用户授权。
2. Client 在授权请求和 token 请求中都带 RFC 8707 的 resource 参数，标出自己要访问的 MCP Server。该值是目标 Server 的 canonical URI，不是“这次会访问的所有服务”的通配符。
3. Client 获得 token 后，把它放在每个 HTTP 请求的 Authorization 请求头中；不要放到 URL query 中。
4. MCP Server 验证 token 的签发者、有效性和目标资源。规范要求 Server 确认 token 是发给自己的；token 可以通过 audience 声明核验，也可以用其他方式确认接收方，因此不能把某种 JWT 格式当作唯一实现。

在例子中，Host 的 Client 向远程指标 MCP Server 发起查询，请求的 token 目标是该 MCP Server。Client 应只申请完成指标查询所需的权限；Server 必须验证这个 token 确实适用于自身。[Authorization 安全条款](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization/security-considerations)还要求安全保存 token、保护授权服务器通信、使用 PKCE 等 OAuth 安全控制。

token 有效，表示当前请求通过了相应的认证和资源边界检查；它不自动证明用户可以读取任意团队的指标、任意日志，或创建某个项目的工单。Scope 也不能替代服务端针对真实主体、业务对象和动作执行的授权检查。指标 MCP Server 仍应确认当前调用者能否查看目标服务；工单服务仍应检查该身份是否可以在指定项目创建记录。这些业务权限由 MCP Server 或下游业务 API 的所有者落实。

## 23.3 Token Passthrough 与 Confused Deputy

一个 MCP Server 可以同时扮演两种身份：面对 MCP Client 时，它是 Resource Server；请求下游工单系统时，它又是 OAuth Client。两段请求属于不同的资源边界。面向 MCP Server 的入站 token 不应直接转给工单 API；Server 必须为下游取得适用于工单 API 的独立凭据。具体凭据可以代表用户，也可以代表服务，取决于下游授权系统和产品设计，MCP 不规定唯一的委派方案。

MCP 把 token passthrough 明确列为禁止的反模式：Server 接受一个并非为自己签发的 token，再把它原样传给下游。若 Server 没有核对 token 的目标资源，下游可能把面向别处的凭据当成自己的访问凭证；即使下游拒绝，原样传递也会模糊哪个组件完成了检查、请求代表谁、审计记录该归到谁。正确边界是先验证发给 MCP Server 的入站 token，再使用由下游授权服务器签发的独立 token。[MCP Authorization 安全条款](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization/security-considerations)明确禁止把收到的 Client token pass through 到上游 API。

Confused deputy（困惑代理）关注的是另一种混淆：代理服务器把自身对第三方服务的能力错误地用于某个 MCP Client 的请求。MCP 安全指南给出了一组具体条件：代理用同一个静态 client ID 访问第三方授权服务器；代理又允许各 MCP Client 动态注册；第三方授权服务器用 consent cookie 记住以前对这个静态 client ID 的同意；代理在把请求送往第三方授权服务器前，没有单独确认当前 MCP Client 已获用户同意。这样，第三方看到的是代理的共同身份和已有同意，不能正确反映当前发起请求的 MCP Client。

这组条件说明，代理或静态 client ID 本身并不代表一定有漏洞；风险来自多个身份和同意状态被混用。2026-07-28 版 MCP 将 Dynamic Client Registration 标为 deprecated，仅为向后兼容保留。客户端应先用现成的预注册信息；若没有，则在授权服务器支持时使用 Client ID Metadata Documents；DCR 是兼容回退。新实现一般应采用 Client ID Metadata Documents。仍支持旧 DCR 流程的代理，必须保留针对每个 MCP Client 的同意检查和相应的 OAuth 防护。具体条件和处理责任见[MCP Security Best Practices 的 Confused Deputy 条目](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices)。

## 23.4 远端和本地部署的攻击面

部署位置决定了请求会经过哪些信任边界。同一项 MCP 能力使用不同 transport 时，风险和控制点也随之改变。

| 部署方式 | 主要边界 | 需要检查的事项 |
| --- | --- | --- |
| 远程 Streamable HTTP | Client 到网络端点；Client 按服务器提供的发现信息访问授权端点 | 校验 HTTPS、Authorization 和目标资源；验证 Origin；检查发现 URL 和重定向，防止服务端运行的 Client 被诱导访问其内部网络 |
| 本地 stdio 子进程 | Host 启动的操作系统进程 | 安装来源和启动命令；传入的环境变量；进程用户可读写的文件与外连能力；是否通过 OS 级隔离缩小权限 |
| 本地 Streamable HTTP | 浏览器/网络请求到本机监听端口 | 验证 Origin；限制监听到 loopback；为连接设置适当认证；不要把“只监听 localhost”当作用户身份认证 |

Streamable HTTP 规范要求 Server 对所有入站连接验证 Origin；若收到的 Origin 无效，必须返回 403。本地运行的 Server SHOULD 只监听 loopback，并 SHOULD 为连接实现认证。Origin 检查用于阻止网页借 DNS rebinding 等方式向本地服务发起请求；它不等于用户登录或业务授权。[Streamable HTTP 安全要求](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)也规定该传输将每条 JSON-RPC 请求独立发送为 HTTP POST。

OAuth 发现也会让 Client 跟随 Server 提供的资源元数据和授权服务器元数据地址。如果一个运行在公司网络中的 Client 会按这些地址发起请求，错误的目标 URL、DNS 变化或重定向可能把请求带到原本不应访问的内部服务。MCP 安全指南要求部署在服务端的 Client 考虑 SSRF，并建议按网络环境验证 URL 和重定向、限制出站网络。这里应控制的是 Client 实际可以访问的网络目标；不能只凭 URL 看起来像公开域名就信任它。[MCP 安全最佳实践的 SSRF 说明](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices)列出了这些元数据来源和部署条件。

HTTP 请求头也参与认证和路由。Bearer token MUST 放在 Authorization 请求头，MUST NOT 放进 URL query。2026-07-28 Streamable HTTP 规范还允许工具 schema 明确将部分参数映射为 `Mcp-Param-*` 请求头，并限定可映射的字段类型与 schema 路径；Client 必须从 `tools/list` 中排除带有无效映射的工具定义。这类映射只是请求参数的传递方式，不是授权凭据。处理请求体的 Server 必须验证映射头与 JSON-RPC 请求体中的对应参数一致；校验失败时须返回 `400 Bad Request` 和 `HeaderMismatch`。这可以避免中间层按请求头路由、而 MCP Server 按请求体执行时，各自依据不同值处理同一请求。映射不能授予业务权限，也不能绕过 Server 的校验。[Streamable HTTP 安全要求](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)规定了映射和校验行为。

stdio 则不是沙箱。常见本地 MCP Server 作为当前用户的子进程启动，能够访问该用户有权访问的环境变量和文件，也能使用其网络权限；Host 和 Server 在同一 OS 信任域中运行，stdio transport 本身不隔离它们。需要限制文件、凭据或网络访问时，应由 Host 和机器操作者设置操作系统级权限或隔离。MCP Roots 在 2026-07-28 已 deprecated，且规范说明它只是 Server 可参考的路径信息，不强制 Server 留在这些目录中。因此 Roots 不能替代文件权限、容器或系统沙箱。[Local Server Security](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/local-server-security)说明了进程继承权限的边界；[Roots 规范](https://modelcontextprotocol.io/specification/2026-07-28/client/roots)明确指出 Roots 不是访问控制机制。

## 23.5 协议边界之外的控制

同一请求需要多个层次各自执行职责。把职责分开，能看出某个安全措施究竟保护了哪条边界：

| 控制所在位置 | 它应回答的问题 | 它不能替代什么 |
| --- | --- | --- |
| Host | 用户知道哪些数据和工具会暴露吗？能否拒绝调用或审核高影响操作？ | Server 对业务对象的授权；本机进程隔离 |
| MCP HTTP Authorization | token 是否由可信授权服务器签发，且是为这个 MCP Server 准备的？ | 某个用户能否读取指定团队的对象或执行指定业务动作 |
| MCP Server 与下游业务 API | 当前主体对真实对象和动作是否有权限？是否使用面向下游服务的凭据？ | Host 对用户展示和收集同意的责任 |
| Runtime 与操作系统 | 本地进程能读取哪些文件、环境变量，能连到哪些网络？ | OAuth 对远程资源的授权 |
| 组织的身份与运维平台 | 凭据怎样签发、保管、轮换和撤销？操作如何留痕并用于调查？ | 模型在运行时正确理解不可信内容 |
| 模型与内容处理层 | 日志、网页或工具结果中是否包含可能影响模型判断的指令？ | 对模型输出的业务授权和最终动作强制 |

套回排障任务：日志阅读器的 OS 权限限制它实际能读取的文件；远程指标 Server 检查 token 后还要按用户和服务资源做业务授权；创建故障单前，Host 可以把目标项目和待提交内容展示给用户，但工单 API 仍要检查写入权限。日志中出现的恶意指令还需要按不可信内容处理，不能因为它来自“已连接的 MCP Server”就把它当成可信政策。

用户确认、OAuth 授权、业务授权和运行时隔离解决不同问题：用户确认表明用户对当前可见操作作出了选择；OAuth token 说明请求可访问某个受保护资源；业务 API 决定主体能否对特定对象执行某项操作；OS 或 Runtime 限制本地代码的实际访问范围。模型输出中的“我已获得同意”或工具结果里的某个标签都不能代替这些边界上的校验。各层如何和身份、最小权限及内容风险衔接，分别见[第 12 章：工具身份与授权模型](12-工具身份与授权模型.md)、[第 13 章：工具风险与最小权限控制](13-工具风险与最小权限控制.md)和[第 42 章：不可信内容与提示注入边界](42-不可信内容与提示注入边界.md)。
