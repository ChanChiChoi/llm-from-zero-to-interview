# 第 49 章 MCP 企业能力平台系统设计

一家公司的客服工作台、数据分析助手和代码 Agent 都要连接内部 MCP Server：有的只读订单和知识库，有的能准备退款或创建工单。设计平台时，难点不只是让 Server 能回答 `tools/list`，还要回答：谁能发现这项能力、哪个用户可以调用它、请求最终访问了哪一类数据、版本变化后 Host 会看见什么，以及调用失败时怎样知道操作是否已经发生。

本章把这些问题放在一个请求路径中讨论。MCP `2026-07-28` 规范定义 Host、Client、Server、消息与 transport 等互操作合同；企业 Registry、Gateway、租户策略、审核和日志保留则属于组织设计。平台可以围绕 MCP 建治理层，但不能把自选架构写成 MCP 强制组件。[MCP `2026-07-28` 规范](https://modelcontextprotocol.io/specification/2026-07-28)

## 49.1 需求边界、主体与系统责任

先说清楚系统为谁服务、保护什么，再画组件。假设客服人员在工作台中查询订单并准备退款：订单和政策由两个 Server 提供，提交退款是带副作用的操作；财务团队只需只读分析，客服组才可以准备退款，最终提交还要当前用户确认。这里的“客服组”和规则是教学设定，企业实际权限由业务负责人定义。

| 主体或组件 | 本平台需要说清的责任 | 不是它单独负责的事情 |
| --- | --- | --- |
| 企业应用与 Host | 认证当前用户，决定何时把工具或资源纳入模型上下文，并提供操作提示和用户确认 | MCP 不替 Host 规定界面，也不替产品决定每条结果是否进入模型上下文 |
| MCP Client | 在 Host 内连接 Server，发送请求并关联 JSON-RPC 响应 | 不应被假设为企业身份策略或数据源权限的唯一执行点 |
| 企业私有目录 | 保存经组织准入的 Server 元数据、责任人、版本、适用租户和审核状态 | 目录中的 Server 可见不等于当前主体获准调用 |
| 可选 Gateway 与策略服务 | 在需要统一网络入口时认证请求、逐次授权、路由、限流并关联审计 | 不是 MCP 规范要求，也不能代替 Server 或业务后端授权 |
| MCP Server 与后端 | 暴露 Tools、Resources、Prompts，并在实际访问数据或提交动作时执行服务端检查 | 遵守协议格式不代表服务代码、来源数据或业务权限天然安全 |
| 身份、密钥与观测服务 | 管理用户或工作负载身份、面向目标资源的凭据，以及受控的追踪与审计 | 不应把原始密钥、所有工具参数和完整结果无差别写入日志 |

MCP 规范把 Host 定义为发起连接的 LLM 应用、Client 定义为 Host 中的连接器、Server 定义为提供上下文和能力的服务。Registry、审批工作流和 Gateway 是企业可选的治理设计；是否需要它们取决于 Server 数量、数据边界和组织责任。需求至少要明确租户隔离、用户身份、读写动作、敏感数据、网络位置、确认点、故障责任和审计保留范围。若题目还要求 Agent 规划、完整执行沙箱或通用跨协议控制面，应把那部分拆给运行时或第 16 章，而不是把所有问题塞进 MCP Server。[MCP 架构概览](https://modelcontextprotocol.io/specification/2026-07-28)

## 49.2 Server 接入、目录发现与能力快照

企业私有目录首先解决“组织批准了哪些 Server、由谁负责、应该怎样找到它们”。它可以保存 Server 名称、所有者、发布版本、endpoint、transport、支持的 MCP 协议修订、可用环境、数据分类、认证类型、风险评审、获准租户、运维状态和紧急停用入口。除规范中的工具能力字段外，这些是企业治理元数据；字段应按组织实际的审核与运维流程设计。

接入过程可以从服务所有者提交元数据开始，依次核验来源和依赖、协议/transport 兼容性、工具与资源 schema、凭据要求、网络路径、数据处理说明和负责团队，再进入隔离测试、预发布与受限范围上线。把“登记”“技术可用”“完成安全审核”“租户已启用”和“当前用户可调用”分成不同状态。健康探测只能说明端点在探测时有响应，不能证明权限、业务正确性或数据新鲜度。

组织自己的目录也不能与官方 MCP Registry 混为一谈。截至 2026-12-01，官方 Registry 文档仍将服务标为 preview；它是面向公开可访问 Server 的元数据仓库，发布 `server.json` 中的名称、位置和安装信息。它可以帮助发现候选，但没有替企业完成私有 Server 的租户准入、内部风险审批或业务数据授权。[官方 MCP Registry 说明](https://github.com/modelcontextprotocol/registry/blob/main/docs/modelcontextprotocol-io/about.mdx)

目录中的版本信息和 Host 实际收到的工具列表也不是一回事。MCP Server 通过 `tools/list` 返回当前对请求方可用的工具；规范允许这个集合随时间变化，也允许它依据每个请求所带的授权而不同。若 Server 声明 `listChanged`，并且客户端订阅了相应通知，变化时可通知客户端；这不是所有 Server 都承诺的实时更新机制。因此，Host 或 Gateway 缓存工具快照时，需要考虑主体/租户可见性、Server revision、schema 内容和缓存时效，失效通知不可用时还要有重新拉取或过期策略。[MCP Tools 与列表变化](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)

目录要帮助平台把候选 Server 映射到具体网络 endpoint 和责任人；模型可见的清单要来自相应 Client/Server 请求。撤销接入时，除更新目录状态，还要阻止新请求、失效相关的工具列表缓存，并识别已提交但仍在进行的操作。MCP 不替组织定义完整的发布或撤销状态机，平台需要记录自己执行的变更边界。

## 49.3 身份、连接授权与工具级策略

一个客服请求至少穿过三段身份边界：客服用户到工作台 Host，Host/MCP Client 到 MCP Server，Server 到订单或退款后端。若平台以一个共享服务身份访问下游，Server 仍要确认该用户、租户和 Agent 是否能执行这项具体操作；不能只因为 Gateway 成功认证，就把请求当成已授权。

| 检查位置 | 要验证的问题 | 常见责任方 |
| --- | --- | --- |
| Host 接入 | 当前用户是谁、属于哪个租户、使用哪个应用或 Agent？ | 企业 IdP 与应用 |
| Client 到 Server | 该请求能访问哪个受保护的 MCP endpoint？token 面向的 resource 是否正确？ | MCP Client、授权服务、Server 或 Gateway |
| 工具可见性 | 该主体能否看到本次请求中的某个工具或资源？ | Host 策略、Server 的请求级目录或 Gateway |
| 业务对象和动作 | 当前用户能否读取这笔订单、准备退款或提交退款？ | MCP Server 和后端业务服务 |
| 高风险确认 | 是否需要展示目标、金额和副作用，等待用户批准？ | Host 的交互流程与服务端执行策略 |

MCP Authorization 规定的是受保护 HTTP transport 的授权机制，基于 OAuth 相关规范的选定子集；Authorization 是可选功能。文档建议 HTTP 实现按该规范执行，而 stdio 实现应使用其自身凭据方式，不要把 HTTP OAuth 流程生搬过去。该协议机制帮助 Client 代表资源所有者请求受保护 Server，却没有给企业提供完整的租户、行级数据或退款业务授权模型。[MCP Authorization](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization)

实现委派时，应明确 token 的目标资源和下游身份转换。发给 MCP Server 的 access token 不能仅因为 Gateway 能读到，就原样转交给无关后端；Server 应验证 token 面向自己，并按下游系统的委派方式取得相应凭据。若无法保留用户身份，就要明说使用的是受限的工作负载身份，并在服务端重新执行租户与对象权限。MCP 安全指南专门讨论 confused deputy 与 token passthrough 风险。[MCP Security Best Practices](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices)

策略可按用户、Agent/Host、tenant、server、tool、数据分类和动作类型组合，但执行分工要明确：工具清单或 Gateway 策略可以减少模型看见的操作，业务 Server 仍必须在访问记录或提交副作用时做最终检查。比如“看得见 commit_refund”不能作为提交授权；即使 Host 已展示确认，也应确认批准仍对应当前订单、金额和请求。

## 49.4 工具、资源与结果的数据通路

用一笔“先查订单，再准备退款，等待用户确认后提交”的请求沿链路走一遍，可以看出目录、授权和执行各自在何处生效。

1. 用户进入客服 Host。Host 认证用户，读取会话租户与应用策略，再判断本轮哪些能力可能相关。模型计划调用工具不等于 Host 已授权，也不等于 Server 已收到调用。
2. MCP Client 向候选 Server 发送能力发现请求。`tools/list` 给出当前请求方可用的工具定义；若要读退款政策等上下文，Client 另按 Server 的 Resource 合同读取。Tools、Resources 的交互责任不同，Host 决定如何呈现和纳入上下文。[MCP Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)、[MCP Resources](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)
3. Host 根据请求需要把获准工具的名称、说明和输入 schema 暴露给模型。工具定义影响模型选择，却不授予后端权限。若请求前的目录或缓存过期，Client 应重新发现而不是执行已撤销或不匹配版本的工具定义。
4. 模型提出 `tools/call` 后，MCP Client 把请求发给对应 Server。若接入 Gateway，它可以逐请求核验目标、调用者、租户和工具策略，并路由到目录当前允许的 endpoint；Server 和后端仍需验证业务身份、数据范围与副作用规则。[MCP Tools: Calling Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
5. Server 返回 Tool 结果或错误。Host 应保留足以把结果关联回调用的请求标识和来源信息，并按用途筛选、脱敏或限制大小后再决定哪些内容进入模型上下文。资源读取也应按其 URI、访问权限、版本和来源处理，不能因为 Resource 是“上下文数据”就默认安全。
6. 模型结合已纳入的结果，向用户展示退款预览。只有用户确认与业务授权都有效时，Host 才请求提交；Server 再次验证当前订单状态与批准信息，并执行后端副作用。
7. 结果回到用户后，平台保存必要的调用状态、决策和来源关联。完整工具输入/输出可能含个人信息或商业数据，应按最小必要原则控制记录和保留。

本章参照的 `2026-07-28` core 采用无连接会话的自包含请求模型，不要求旧版初始化握手或 session affinity。Streamable HTTP 将每条 JSON-RPC 请求作为独立 POST 发送，响应可以是 JSON，也可以是只承载该请求消息的 SSE 流；Server 不会独立发起 JSON-RPC 请求，Client 也不会发送 JSON-RPC 响应。请求体的 `_meta` 携带协议版本、Client 信息与能力；HTTP transport 还要求在请求头中镜像协议版本和方法，并在适用时镜像工具名或资源 URI。Gateway 可以用这些头预路由或观察请求；接收 Server 必须校验头体一致，企业 Gateway 若据此路由也应做一致性检查，消息体仍是协议事实来源。[MCP Transports](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports)、[Streamable HTTP 请求元数据](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)

无连接会话不等于没有长连接通知：Client 可显式发送 `subscriptions/listen`，打开独立的 SSE 响应流以接收工具或资源变更通知；它不是旧式连接会话。若 `tools/call` 需要异步执行，双方也可使用 MCP Tasks 扩展：Client 按请求声明支持，Server 决定是否返回任务句柄。该扩展当前单独发布且仍标为 Draft，不能当成所有 Server 都实现的 core 能力。[Streamable HTTP 通知订阅](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)、[MCP Tasks 扩展](https://tasks.extensions.modelcontextprotocol.io/specification/2026-07-28/tasks)

## 49.5 发布控制、兼容与执行隔离

企业平台还要处理“谁把 Server 放进来、更新后哪些 Host 会受影响、出了问题怎样停用”。协议兼容只回答消息和能力能否交互，不表示 Server 的源代码、依赖、凭据、数据处理和可用性具有相同信任水平。

发布流程至少需要把 Server owner、代码或镜像来源、依赖版本、endpoint、协议修订和 transport 绑定到一个可复核 revision。升级前比较 tool name、描述、schema、授权范围和副作用合同；在受限租户或测试 Host 中验证后再扩大范围，并保留回滚或紧急停用路径。SemVer 可以是工程团队使用的版本信号，但不能替代对真实 schema、行为和权限变化的检查。

运行隔离要按服务风险与数据边界分层。平台可以把只读知识查询和可提交退款的 Server 分配到不同访问策略、工作负载身份、网络出口和配额；本地 stdio Server、远端 Server 与集中托管 Server 的凭据、出站网络和管理员可见性不同。MCP 安全最佳实践提醒关注本地 Server compromise、SSRF、token 误用及其他 MCP 特定风险；容器、文件系统和进程级沙箱的具体实现属于 Runtime 设计，本章只确定平台必须核验的边界。[MCP 安全最佳实践](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/security_best_practices)

Cloudflare 工程团队记录的一种内部实践是：由中央团队管理远端 MCP Server，创建 Server 前经过治理审批，平台模板提供默认拒绝写操作、审计日志、CI/CD 和密钥管理；不同群体可看到同一业务 Server 的不同工具集合。该文章能说明某团队如何将审批和默认策略嵌入平台，不证明所有企业都应采用相同部署或权限分组。[Cloudflare：企业 MCP 参考架构](https://blog.cloudflare.com/enterprise-mcp/)

## 49.6 故障处理、追踪与审计

把错误分成可恢复类型，比对所有失败都统一重试更可靠。

| 失败情况 | 需要区分的状态 | 处理方向 |
| --- | --- | --- |
| 目录或工具快照过期 | Server revision 已变化、工具不再可见，还是权限已撤销？ | 刷新清单并重新授权；不要拿旧 schema 继续提交 |
| 认证或授权失败 | 凭据过期/受众不匹配，还是主体确实没有业务权限？ | 返回可区分的拒绝原因；需要时重新认证，不能绕过拒绝改用更宽身份 |
| 传输或协议错误 | 请求格式、路由、transport 还是 Server 可用性故障？ | 依据 JSON-RPC 错误和 transport 状态排查；仅当请求安全且服务可恢复时重试 |
| Tool 执行错误 | 后端 API 失败、参数语义错误、业务状态不允许，还是 Server 部分成功？ | 返回足够修正的信息；对副作用检查真实业务状态，不猜测操作是否发生 |
| 超时但没有回执 | Server 尚未收到、正在执行，还是后端已提交而响应丢失？ | 使用业务状态查询或受支持的幂等键判断；没有安全依据时不自动重复写操作 |
| 返回内容过大或含敏感数据 | 哪些字段是完成任务所必需，哪些只能存于受控 Artifact？ | 在进入模型上下文和日志之前做按需投影、脱敏和保留策略 |

当前 Tools 规范区分标准 JSON-RPC 协议错误与 Tool 执行错误：前者包括未知工具、格式错误或 Server 错误，后者可包括 API 失败、输入校验和业务逻辑错误；执行错误在 Tool 结果中表达，客户端应避免把它们混成“可重试网络错误”。对会造成副作用的操作，HTTP 方法是否幂等也不能代替后端业务幂等合同；只有在已确认安全或具备去重机制时才重试。[MCP Tool 错误模型](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)、[RFC 9110：安全与幂等方法](https://www.rfc-editor.org/rfc/rfc9110#section-9.2.2)

一次工具调用的追踪记录可关联租户/主体、Host 或 Agent、Server 与 revision、tool 名称和 schema revision、JSON-RPC 请求 ID、策略版本、授权结果、开始/结束时间、错误分类以及是否有副作用回执。参数和结果可能含敏感数据，不应默认全文落盘。OpenTelemetry 的 GenAI Execute Tool 语义约定目前仍标为 Development；其中工具参数和结果属性为 Opt-In，并明确提醒可能包含敏感信息。平台应按诊断需要决定是否记录，并限制脱敏、访问和保留范围。[OpenTelemetry Execute Tool 约定](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/execute-tool.md)

区分三种用途：Trace 帮助重建一次请求的调用路径；Audit 回答谁在何时基于哪条策略做了什么；Metrics 汇总错误、延迟和容量变化。三者都不能单独证明最终答案正确。工具任务结果和安全属性要用独立任务与评分方法验证，参见[工具与 Agent 基准的设计](46-工具与Agent基准的设计.md)。

## 49.7 参考架构与实现选项的边界

企业不必强制所有 Host 走同一个拓扑。根据 Server 数量、租户隔离、网络边界和审计责任，可以选择以下组合。

| 形态 | 请求路径与收益 | 主要成本和适用条件 |
| --- | --- | --- |
| Host 直连 | Host 的 MCP Client 直接连本地或远端 Server；路径短，容易从少量 Server 开始。 | 每个 Host 要管理自己的 endpoint、凭据、工具清单和可见性；较难统一盘点、停用与审计。适合少量、边界清楚的团队集成。 |
| 集中共享 Gateway | 多个 Host 连统一入口，由 Gateway 按工具/Server 元数据路由；可集中认证、策略、配额与观测。 | Gateway 成为关键授权边界和故障域；必须验证它没有错误转发 token、打破租户隔离或隐藏 Server 版本。适合需要统一控制入口的组织。 |
| 租户或网络域隔离 Gateway | 不同敏感级别、地域或业务单元使用各自入口和 Server 池。 | 能把数据和策略边界放到网络部署上，但目录、升级、监控和运维会出现更多实例。适合隔离要求真实存在且能由组织维护的边界。 |
| 控制面与数据面分离 | 控制面登记 Server、审核版本、发布策略；数据面只接收请求、验证当前策略并路由到健康实例。 | 两面解耦便于独立扩展和发布，但要设计策略同步、缓存失效、回滚与控制面不可用时的数据面行为。它是部署设计，不是 MCP core 的新组件。 |

这些选择不是规范规定的“唯一正确架构”。AWS Prescriptive Guidance 将本地运行、远端托管和 MCP Gateway 作为不同 hosting 选择，指出它们在本机资源、身份、版本和集中控制上的取舍；Cloudflare 描述了集中治理并区分只读/读写入口的实际内部部署；Microsoft MCP Gateway 项目则展示一种把无状态请求路由数据面与 Server 生命周期控制面分开的 Kubernetes 实现。这些来源分别是厂商架构建议和具体实现，支持比较方案时应问的问题，不是普遍性能结论。[AWS MCP Hosting Strategy](https://docs.aws.amazon.com/prescriptive-guidance/latest/mcp-strategies/mcp-hosting-strategy.html)、[Cloudflare 企业 MCP 架构](https://blog.cloudflare.com/enterprise-mcp/)、[Microsoft MCP Gateway](https://microsoft.github.io/mcp-gateway/)

UC Berkeley 2026 年春季的 Context Engineering 课程把 Tool/MCP 模式拆成 registry-side 的名称、schema、权限、发现和版本，以及 execution-side 的执行器、重试、限流、结果归约和来源标签；它还列出工具重叠、描述含糊、原始结果未裁剪和权限过宽等常见失败。这个教学组织有助于把“登记能力”和“执行请求”分开分析，但不是统一企业平台标准。[UC Berkeley Lecture 21：Fundamentals of Context Engineering](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_21.pdf)

最后把请求链路复述一遍：Host 基于当前主体发现获准能力，Client 按 MCP 合同发送请求，Gateway（若部署）在每次调用时路由并执行平台策略，Server 与后端再次检查业务权限，Host 再决定如何呈现结果。企业平台的核心是让这条路径中的主体、版本、授权、数据和失败状态可解释；它不取代 MCP Server 的业务责任，也不承诺 Agent 的最终判断质量。
