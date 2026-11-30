# 第 24 章 MCP 集成模式与部署边界

本章沿着一个假设的订单查询任务看 MCP 集成：订单系统已有 REST API，内部文档系统也有自己的接口；一个 Host 想让助手先查订单，再读对应的退款规则。问题不只是把两个 API 改写成工具，还包括如何保留它们原来的输入、错误和权限语义，Host 如何管理两个 Server，以及何时值得增加 Adapter 或聚合代理。

MCP 的 data layer 统一了客户端和服务端之间的发现与消息合同，transport 决定消息如何到达对端。协议适配能复用连接方式，但不会自动统一底层服务的业务规则、授权、可靠性或数据格式。[MCP 架构概览](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture)明确把范围放在 context exchange；应用如何使用模型上下文仍由 Host 和应用实现决定。

## 24.1 既有系统的 MCP Adapter

多数集成不是从零开发一个业务系统，而是在已有服务前面加一层 MCP Adapter。Adapter 接收 MCP 请求，将它映射到原 REST API、数据库或领域服务，再把结果转换回 MCP 内容。假设订单系统原有按订单编号查询、读取事件和取消订单三个接口，Adapter 可以把它们呈现为三个语义明确的 MCP Tools；若订单记录还可通过稳定 URI 读取，也可以暴露为 Resource。适合解释“如何按订单流程总结问题”的 Prompt 则是消息模板，不负责执行查询或取消。

三类能力解决不同的问题：Tool 表示可以请求执行的操作，Resource 表示可寻址并可读取的内容，Prompt 表示一组可发现的消息模板。它们不是 REST 动词的机械映射。一个 GET 接口可能提供 Tool 查询，也可能返回一个 URI Resource；关键是 Host 和模型看到的合同是否准确表达了底层能力。更详细的 primitive 定义见[第 20 章：MCP 工具与 Function Calling 的分工](20-MCP工具与FunctionCalling的分工.md)、[第 21 章：MCP Resources](21-MCPResources上下文资源.md)和[第 22 章：MCP Prompts](22-MCPPrompts可发现的提示模板.md)。

Adapter 转换请求时，至少要检查这些语义有没有改变：

| 转换位置 | 要保留的含义 | 常见失真 |
| --- | --- | --- |
| 输入参数 | 字段必填性、标识符格式、日期与时区、枚举值、分页方式 | 把内部订单 ID 当成用户可见编号；把本地日期默认为 UTC |
| 输出结果 | 字段含义、空值、分页、时间戳、来源和适用范围 | 把“没有权限”或“结果不完整”压成“没找到订单” |
| 身份与权限 | 实际调用者、所访问的数据对象和动作 | 用 Adapter 的服务身份覆盖所有终端用户，导致下游失去用户隔离 |
| 错误 | 是输入无效、业务拒绝、上游失败还是请求合同错误 | 把所有失败都返回为空结果，或把暂时失败当成确定的“无数据” |

MCP Tools 规范把请求结构问题和工具执行失败分开：未知工具或不符合调用 schema 的请求属于 JSON-RPC 协议错误；API 失败、参数校验和业务规则失败可以作为带错误标记的工具结果返回，让 Client 有机会把可行动信息交还模型。Adapter 应保留足以判断“该改参数、该换权限还是稍后重试”的信息，而不是把所有上游状态改写成同一种成功文本。[Tools 规范的错误处理部分](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)说明了这一 wire-level 区分。

映射完成后，MCP Server 仍然是现有服务的适配层，而不是新的业务事实来源。订单 API 决定订单能否被读取或取消；Adapter 负责说明 MCP 参数对应哪个业务输入、输出保留什么信息，并把身份和错误沿调用链传递。若底层系统更新字段、权限或错误规则，Adapter 也要随之维护。协议的标准化边界减少了每个 Host 重新实现连接协议的需要，但不会消除每个 Adapter 对后端语义的理解和维护成本。

## 24.2 Host 连接多个 Server 与能力组合

一个 Host 连接多个 MCP Server 时，通常为每个 Server 建立独立 MCP Client。Client 分别发现对应 Server 支持的版本和 capabilities，再请求它的 Tools、Resources 或 Prompts。Host 汇总这些结果，筛选出与当前任务相关的能力，交给模型或应用流程使用。Server 之间不因接入同一个 Host 就变成了一个共同的服务，也不会自动共享凭据或用户权限。[MCP 架构概览](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture)用 VS Code 连接远程 Sentry 和本地文件系统 Server 展示了这种一对多 Host/client 结构。

设想订单 Server 和文档 Server 都提供名为 search 的 Tool。MCP 规范建议 tool name 在单个 Server 内唯一，但不同 Server 可以独立使用相同名字。Host 因而需要为路由保留足够的来源信息，例如以“Server 标识 + Server 内原始 tool name”作为内部键。提供给模型的名字可以加前缀来避免碰撞；收到调用后，Host 再用内部映射将它送回原 Server 和原工具名。

| 模型可见名称示例 | 内部来源与原名称 |
| --- | --- |
| orders__search | 订单 Server / search |
| docs__search | 文档 Server / search |

前缀只是应用层消歧方式，不是 MCP wire protocol 强制格式。OpenAI Agents SDK 的 MCP 配置就提供可选的 Server 名称前缀，并在实际调用时映射回原 Server/tool name；这能说明一种实现路径，不能推成所有 Host 必须这样做。[OpenAI Agents SDK MCP 文档](https://openai.github.io/openai-agents-python/mcp/)还展示多个 Server 的连接管理、连接失败时选择严格失败或仅暴露成功子集，以及按 Agent 或运行筛选工具的做法。

Host 组合能力时需要保留三种关系：能力来自哪个 Server、模型看到的别名指向哪个原始定义、执行结果属于哪次请求和哪个来源。若模型看到经过裁剪或重命名的 schema，Host 还要确保参数回传时对应的原始 schema 和下游工具保持一致。Resource 的 URI 和 Prompt 的名称也应保留来源，避免两个 Server 都有“当前文档”或“总结”时，Host 无法确定内容来自哪里。

不必把所有已连接能力都放进每次模型请求。Host 可以按任务筛选、静态配置可见集合，或提供按需发现机制；这些做法会改变上下文大小、发现步骤和模型可见范围，适合性需针对任务评估。Rodrigues 与 Vas 论文 v2 撤回了其 v1 中无法追溯的工具数量与选择准确率分析，以及依赖该分析提出的 10–15 个工具预算；本章不从这项研究推出通用工具数阈值。目录、能力目录治理和更广的接入控制面分别由[第 10 章](10-能力发现与模型可见工具集.md)、[第 16 章](16-企业能力接入控制面.md)和[第 49 章](49-MCP企业能力平台系统设计.md)展开；本节只处理 Host 管理 MCP 连接和调用映射的责任。

## 24.3 stdio、Streamable HTTP 与服务边界

stdio 和 Streamable HTTP 使用同一 MCP data-layer message semantics，差异在于进程如何启动、请求怎样传输，以及凭据和连接落在哪个边界。可把它们理解为同一套 MCP 请求换了两种通道，而不是两套不同的 Tool/Resource 语义。

| 维度 | stdio | Streamable HTTP |
| --- | --- | --- |
| 常见部署 | Host 在本机启动 Server 子进程 | Client 连接本地或远程 HTTP endpoint |
| 消息通道 | Client/Server 通过 stdin/stdout 交换换行分隔的 JSON-RPC 消息；日志可写 stderr | 每条 Client JSON-RPC 请求通过独立 HTTP POST 发送 |
| 生命周期 | Client 负责启动、关闭、等待退出和进程异常后的处理 | Server 独立运行；HTTP 请求/响应由服务端点处理 |
| 数据层 | MCP methods、请求和结果合同 | 相同 MCP methods、请求和结果合同 |
| 部署依赖 | 进程用户、环境、文件和本机网络权限 | 网络可达性、HTTP 路由、TLS 与适用的认证方式 |

[stdio 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio)规定 Server 的 stdout 只能写有效 MCP 消息；普通日志应走 stderr。Client 管理本地进程的生命周期。Streamable HTTP 则要求请求发到 MCP endpoint 的 POST 路径，Server 可对一条请求返回单个 JSON 对象，或返回与该请求关联的 SSE 流。[Streamable HTTP 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)的 2026-07-28 修订移除了 GET stream 和协议层 session；持续变更通知通过 Client 选择订阅的 subscriptions/listen 流传递。

该版本把协议设计为无状态：每条请求带所需的 protocol metadata，Server 不应靠某个 HTTP 连接隐式记住工具调用之间的应用状态。若一个应用任务需要多轮关联，状态由应用显式管理，或使用另行定义的扩展合同；不能假设所有 transport 都天然提供同一种长会话。对 Server 的安装、凭据和运行时权限仍要按具体部署判断，MCP 的 data-layer 兼容不意味着 stdio 与 HTTP 的安全边界相同。授权和本机进程风险的进一步说明见[第 23 章：MCP 授权、安全与信任边界](23-MCP授权安全与信任边界.md)。

因此，选择 transport 时要问：Server 必须读取用户本机文件或调用本机程序吗？是否需要由服务提供方集中升级？Client 能否访问远程 endpoint？凭据由谁保管、如何按调用者隔离？这些问题决定部署方式；没有可靠依据可以仅凭协议 overhead 给所有工作负载排序。本地通信通常少一段网络路径；远端部署则增加网络与服务端运维边界，但可以让多个 Client 访问同一个运行中的服务。具体结果取决于部署，而不是 MCP 对某个 transport 的通用性能保证。

## 24.4 聚合代理与能力网关

当一个 Host 要逐个配置许多下游 MCP Server 时，团队可能在前面放一个 Proxy Aggregator：聚合器分别连接多个下游 Server，向上游 Client 提供一个 MCP endpoint，并把收到的调用路由到正确的 Server。这样可以简化 Client 配置，也能在一个位置组织能力发现和管理；同时它增加一个网络跳点，并成为新的可用性与兼容性边界。

路由首先需要命名空间。若订单 Server 和文档 Server 都暴露 search，聚合器可以把它们呈现为 orders__search 和 docs__search，并保存别名到原始 Server、原始工具名和原始 schema 的映射。对 Resources 和 Prompts，也要保留来源标识，不能只合并显示名称后丢掉真实拥有者。名称改写、schema 转换和版本兼容都属于聚合器自己的合同，不能声称由 MCP 自动完成。

聚合器还需要把错误边界讲清。订单 Server 超时、文档 Server 拒绝访问、模型提供了不合规参数，代表不同原因；如果它们都被折叠成“未找到结果”，模型和调用者就无法采取正确恢复动作。MCP Tools 规范已经区分 JSON-RPC 层面的请求错误与 Tool 执行错误，聚合器应在增加映射时保留来源和失败类别。对有副作用的调用，超时只说明聚合器没有及时收到响应，不能据此断定下游尚未执行。AWS Builders’ Library 以资源创建为例说明，响应丢失后重试可能重复产生副作用；安全重试需要下游 API 明确的幂等合同和稳定请求标识。这是下游 API 的工程合同，不能因调用封装在 MCP Tool 中就假定自动去重。聚合器应依据该合同决定是否重试。[AWS Builders’ Library：Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/)

身份和授权也不能因为单一 endpoint 而合并成一个全局权限。聚合器收到的凭据面向聚合器自身；每个下游 Server 仍有自己的认证、授权和业务对象策略。聚合器若代用户访问下游，必须按各服务的 OAuth/身份合同取得适合该下游的凭据并保留调用者关联，不能把面向聚合器的入站 token 直接转发。[第 23 章](23-MCP授权安全与信任边界.md)讨论了该 token 边界。

架构模式论文把 Proxy Aggregator 作为样本中的一种设计模式，并指出集中路由可简化客户端配置、但会带来单点故障、额外调用跳点、上游失败映射与名称碰撞等代价。[Rodrigues 与 Vas 的论文 v2](https://arxiv.org/abs/2606.30317)基于 15 个 Server 样本提出这一分类；它是设计语言，不是规范或最佳实践标准。v2 已撤回无法追溯的工具数量分析和据此提出的工具数预算，因此这里不采用固定工具阈值，也不声称聚合器必然改善工具选择。

采用聚合器前，可以先确认自己确实需要单入口、统一路由或共同治理。若只有少数彼此独立的 Server，Host 直接连接可能更容易保持清晰的身份和故障边界；若统一代理变成唯一必经点，就要为其单独设计升级、配置、版本兼容、连接失败时的部分可用策略和运营责任。大型 Gateway 控制面与 Registry 的设计属于[第 49 章](49-MCP企业能力平台系统设计.md)的主线，本节只讨论调用路径上的代理取舍。

## 24.5 何时采用 MCP 与仍需承担的工作

是否采用 MCP，取决于它能否提供有价值的复用边界。若同一个能力要供不同 Host 或 Agent 使用，且工具/资源定义需要通过协议发现和调用，MCP Adapter 可以将连接合同集中维护。若只有一个应用、一个稳定的内部 API 和一套调用方，直接调用 API 可能更简单；额外添加 MCP Server 会增加适配层、进程或服务部署、错误映射和版本维护。

| 情况 | 可考虑的选择 | 主要原因 |
| --- | --- | --- |
| 一个应用内部直接调用已有业务 API | 直接 API | 调用路径短，不必为了协议复用再维护一层 Adapter |
| 多个兼容 Host 需要复用同一能力合同 | MCP Server | 可复用发现与请求/结果交互；各 Host 仍需实现自己的 MCP Client |
| 能力访问本机文件、CLI 或本地应用 | stdio 等本地集成 | Server 与数据所在的操作系统环境接近；进程权限和分发由操作者负责 |
| 多个 Client 访问统一托管的服务 | Streamable HTTP | 可从网络访问同一 MCP endpoint；服务端身份、凭据、更新和租户边界需要明确设计 |
| 许多独立 Server 需要单入口和集中路由 | 评估聚合 Gateway | 可减少连接配置，但会增加路由、授权、兼容和故障管理职责 |

表中的选择是评估起点，不代表协议路线图。MCP 只规范 Client 与 Server 之间的交互合同；你仍需判断底层 API 是否稳定、Adapter 有没有保留用户与业务对象的权限、工具输出是否足以恢复错误、Host 如何选择上下文，以及新增服务由谁升级和维护。接入 MCP 不是业务数据模型统一、调用者已获授权、模型已选对工具或运行时已隔离的证明。

Cloudflare 在 2026 年公开的一个内部案例选择由平台团队集中维护远程 Server 模板，并用目录门户处理发现和工具可见性；AWS 的托管策略材料则并列讨论 local、remote 和 gateway。两个来源分别展示特定组织与厂商的方案，都没有证明所有团队应该采用同一拓扑。[Cloudflare 工程案例](https://blog.cloudflare.com/enterprise-mcp/)可作为一个组织如何权衡本地维护与集中治理的例子；[AWS MCP hosting strategy](https://docs.aws.amazon.com/prescriptive-guidance/latest/mcp-strategies/mcp-hosting-strategy.html)也明确说各托管方式有取舍、没有适用于所有场景的单一选择。最终应按复用对象、用户身份、数据位置、网络边界和维护能力作决定，并把未由 MCP 解决的工作留在对应的应用、Server 和运行时层。
