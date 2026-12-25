# 第 24 章：MCP 集成模式与部署边界

假设订单系统已经有 REST API，退款规则放在文档系统里。助手要回答“这个订单能不能退款”，需要先查订单，再读对应规则。工程师面对的任务不是把所有接口机械改名，而是决定哪些能力要由 MCP 暴露、Host 怎样连接它们、身份和错误如何传递，以及是否值得再加一个统一网关。

本章按这条调用路径讲四种常见选择：给既有系统加 Adapter、让 Host 连接多个 Server、选择 stdio 或 Streamable HTTP、在多个 Server 前加聚合网关。最后用复用、数据位置、权限和维护成本判断 MCP 是否值得采用。

## 24.1 既有系统的 MCP Adapter

大多数团队已经有 REST API、数据库或内部服务。MCP Adapter 是一层翻译程序：它接收 MCP 请求，将参数交给已有系统，再把结果转换成 MCP Client 能理解的响应。订单系统不需要因为接入 MCP 就重写业务逻辑，但 Adapter 必须准确说明旧接口在做什么。

例如订单 API 已经能按订单编号查询、读取事件和取消订单。Adapter 可以把这些能力分别暴露为 MCP Tool；退款规则文档可以按 URI 读取为 Resource；“检查退款资格并列出证据”可以做成可选的 Prompt 模板。不要仅按 REST 的 GET/POST 机械决定类型：选择对象时要看它的实际职责。

| 需要保留的含义 | Adapter 要检查什么 | 失真后会怎样 |
| --- | --- | --- |
| 输入 | 订单编号格式、必填项、时区、分页和枚举 | 把内部 ID 当成用户看到的订单号，查错对象 |
| 身份与权限 | 当前真实用户、租户、订单归属和动作权限 | 所有人都用 Adapter 的服务账号访问，绕过用户隔离 |
| 输出 | 空值、结果范围、时间和来源 | “没有权限”被改成“订单不存在”，后续判断出错 |
| 错误 | 参数不合规、业务拒绝、服务超时和请求协议错误 | 所有失败都变成空结果，模型无法选择正确恢复方式 |

MCP 把请求结构错误和工具执行失败分开。未知工具或不合规请求属于 JSON-RPC 协议错误；上游 API 失败、参数校验失败或业务规则拒绝可以作为 `isError: true` 的 Tool 结果返回。Adapter 应保留足够信息，让 Host 知道该改参数、检查权限，还是稍后重试。[MCP Tools 错误处理规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)

做第一个 Adapter 时，可以先选一个只读、调用频率高的场景，从头走一遍：确认业务接口、写出 MCP 参数、把调用用户身份带到正确的权限检查、明确成功与失败结果，再用 Host 检查调用链是否按预期路由。不要一开始就把整个后端 API 目录全部公开；那会扩大授权和维护范围，也让 Host 很难筛选。

## 24.2 Host 连接多个 Server 与能力组合

一个 Host 可以连接订单 Server、文档 Server 等多个 MCP Server。通常 Host 为每个 Server 建立对应的 MCP Client，由 Client 分别发现该 Server 的版本、能力和工具列表。它们只是由同一个 Host 协调，并不会因此共享身份、凭据、业务数据或运行状态。[MCP 架构概览](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture)

假如订单 Server 和文档 Server 都有一个叫 `search` 的工具，Host 需要知道每次模型调用应回到哪一个 Server。可以把模型可见名称变成 `orders__search` 和 `docs__search`，同时保留“模型别名 → 原 Server → 原始工具名”的内部映射。

| 模型看到的名称 | Host 应保留的来源映射 |
| --- | --- |
| `orders__search` | 订单 Server / `search` |
| `docs__search` | 文档 Server / `search` |

前缀是 Host 的一种命名方式，不是 MCP 消息格式的强制字段。OpenAI Agents SDK 就提供可选的 Server 前缀，执行时仍会调用原 Server 和原工具名；这只是一个具体产品的实现例子。[OpenAI Agents SDK MCP 文档](https://openai.github.io/openai-agents-python/mcp/)

Host 也不必每次把所有已发现能力都交给模型。它可以按当前任务只暴露订单查询和规则读取，避免无关工具占用上下文，也减少模型选错入口的机会。对每个已暴露能力，Host 要保留来源、模型可见 schema 与原始 schema 的对应关系，以及结果属于哪一次调用。遇到“模型调错 Server”或“看起来有权限却被拒绝”时，检查这几项映射和当前调用者，而不是只看模型生成的工具名。

## 24.3 stdio、Streamable HTTP 与服务边界

stdio 和 Streamable HTTP 是把 MCP 消息送到 Server 的两种方式。它们使用相同的 MCP 消息语义，差别在于 Server 如何运行、Client 如何连接，以及由谁管理网络和凭据。[MCP 架构概览](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture)

| 问题 | stdio | Streamable HTTP |
| --- | --- | --- |
| Server 在哪里运行 | 通常由 Host 在本机启动为子进程 | 作为独立服务，Client 通过 MCP endpoint 访问 |
| 消息怎么走 | Client 写入 stdin，Server 从 stdout 返回换行分隔的 JSON-RPC 消息；普通日志写 stderr | Client 对每条 JSON-RPC 请求发送 HTTP POST；Server 返回 JSON，或返回与该请求关联的 SSE 流 |
| 谁管生命周期 | Host 启动、监控和关闭本地进程 | 服务运维方负责部署、升级、可用性和网络入口 |
| 重点边界 | 本地程序能访问的文件、环境变量和网络权限 | TLS、认证、用户/租户隔离、网络路由和服务端可用性 |

使用 stdio 时，Server 不能把调试日志写入 stdout，否则 Client 可能把日志误当成 MCP 消息；Server 进程异常退出时，Host 还要处理断连和重启。[stdio 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio)

使用 Streamable HTTP 时，Client 每条请求都用 POST，Server 可以返回一个 JSON 对象，也可以返回这条请求对应的 SSE 流。MCP `2026-07-28` 移除了 GET stream 和协议层 session；需要跨请求保留业务状态的系统应明确管理业务状态，不能假设 HTTP 连接替它记住了前一次调用。[Streamable HTTP 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)

选择时先看数据和调用环境：能力只需要访问用户本机文件，stdio 常更直接，但需要管理进程来源和本地权限；多个用户要访问同一个远程订单服务，Streamable HTTP 更符合部署边界，但要设计服务身份、用户授权、租户隔离、监控和升级。两者没有跨部署场景都成立的性能排序；实际延迟和可用性取决于网络、服务位置和运维方式。

## 24.4 聚合代理与能力网关

如果 Host 要分别配置和管理很多远程 Server，团队可以在前面加一个聚合代理或 MCP Gateway：Host 只连接这个入口，Gateway 再把请求路由到订单、文档等下游 Server。

```text
Host / MCP Clients
        |
        v
MCP Gateway
   /         \
订单 Server   文档 Server
   |              |
订单 API       文档系统
```

统一入口的好处是减少 Host 配置点，并能集中实现连接路由、认证策略或调用观测。代价是多了一段网络请求和一处故障边界；Gateway 需要为同名工具建立命名空间，并保留原 Server、schema、身份和错误来源。若订单服务超时、文档服务拒绝访问、Gateway 请求格式错误都被压成“无结果”，Host 就无法决定是改参数、检查权限还是重试。

还要处理不确定的执行结果：Gateway 调用下游创建退款申请后超时，只能说明 Gateway 没及时收到回复，不能断定下游没有执行。是否可以安全重试，要看下游 API 有没有幂等键或其他去重合同；MCP 不会自动为副作用调用去重。[AWS Builders’ Library：Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/)

Gateway 也不能把所有用户变成一个共用的“系统账号”。它必须保留当前调用者和租户，按下游服务的身份合同使用对应凭据；面向 Gateway 的入站 token 不能直接转发给下游。身份和 token 边界的详细检查见[第 23 章](23-MCP授权安全与信任边界.md)。

有些研究把 Proxy Aggregator 作为一种 MCP Server 架构模式。相关论文 v2 对 15 个独立 Server 样本进行模式归纳，并明确撤回了 v1 中无法追溯的工具数量分析；它适合提供设计词汇，不是行业部署比例或 Gateway 必然更优的证据。[MCP Server Architecture Patterns 论文 v2](https://arxiv.org/abs/2606.30317)

公开案例也只能说明特定组织怎么选。Cloudflare 描述了由平台团队维护远程 Server 模板和集中入口的内部方案；AWS 把本地、远程和 Gateway 并列为托管选项，并指出不同选择都有代价。[Cloudflare 企业 MCP 案例](https://blog.cloudflare.com/enterprise-mcp/)、[AWS MCP Hosting Strategy](https://docs.aws.amazon.com/prescriptive-guidance/latest/mcp-strategies/mcp-hosting-strategy.html)。可以从这些案例发现值得评估的做法，但不能直接推成所有团队的最佳架构。

## 24.5 何时采用 MCP 与仍需承担的工作

是否使用 MCP，先看要复用什么，以及谁来维护接口：

| 当前情况 | 可以先评估 | 主要原因 |
| --- | --- | --- |
| 一个应用直接调用少量自有 API | 直接 API 或 Function Calling | 路径短，避免为了协议复用多维护一层 Adapter |
| 同一能力需要被不同 Host 发现和调用 | MCP Server | Host 可按共同协议发现并请求能力；Server 仍由能力团队维护 |
| 能力依赖用户本机文件或 CLI | 本地 stdio 集成 | Server 可在文件或程序所在机器运行；必须处理本地进程权限与分发 |
| 多个用户访问同一个托管业务服务 | Streamable HTTP | Client 可以连接独立 MCP endpoint；需要明确认证、租户和服务运维 |
| Server 数量多且确有统一路由、审计或访问治理需求 | 评估 MCP Gateway | 可减少入口配置，但会增加一个需要维护的路由和故障边界 |

落地时可以先接一个只读业务流程，确认四件事：Host 是否能找到能力；调用是否被送到正确 Server；用户身份和业务对象权限是否保留；失败时是否能判断应修改、重试还是停止。之后再量模型请求中的工具描述大小、端到端延迟、Server 故障率、授权/审批流程、升级工作量和问题排查成本。只看到“接入标准”并不能证明这些指标变好了。

面试时可以这样回答：我先看有多少 Host 要复用能力、后端数据在哪、身份由谁持有，再决定是直接 API、MCP Adapter、本地 stdio、远程 HTTP 还是 Gateway。MCP 统一的是 Client—Server 的发现和消息合同，不会替我统一业务数据、权限或失败恢复。若加 Adapter 或 Gateway，我会把用户身份、工具来源、错误类型和副作用重试合同逐项保留下来，并用目标系统的调用量、延迟、失败率和维护工作评估收益。

## 本章面试题

**Q1：既有系统的 MCP Adapter 起什么作用？**
回答要点：把已有 API/数据库/工具包封装为 MCP Server/工具/资源，处理认证、参数/结果映射、错误/分页/限流和协议版本，无需重写后端；Adapter 自身也会引入语义映射、权限和安全风险，需测试。

**Q2：Host 连接多个 Server 时怎样组合能力？**
回答要点：Host 管理多个 Client/连接，把各 Server 工具/资源聚合到用户候选与上下文，处理命名冲突、权限/确认、配额/超时、结果融合和版本差异；不是把多个 Server 输出无条件拼在一起。

**Q3：stdio、Streamable HTTP 与服务边界有什么区别？**
回答要点：stdio 通过本地进程标准输入输出，适用于本地工具/宿主子进程，边界涉及进程/文件/环境；Streamable HTTP 通过 HTTP 提供远程/多客户端连接，边界涉及认证、网络、多租户/扩展。协议语义需一致但部署/安全不同。

**Q4：聚合代理与能力网关是什么？**
回答要点：聚合层/网关可把多个 MCP Server/工具统一目录、鉴权、路由、限流、审计和策略执行，对 Host 呈现聚合能力；也增加单点、版本/权限缓存和映射复杂度，需设计隔离/故障转移。

**Q5：何时采用 MCP，何时直接 API/本地工具更好？**
回答要点：多个 Host/工具需标准化发现/调用/资源/Prompt、跨团队复用或远程服务时 MCP 有价值；单应用少量工具直接 function calling/API 更简单，工具极敏感/需深度宿主集成时自建可能更可控。

**Q6：MCP Adapter 怎样映射复杂 API？**
回答要点：把实体/动作设计成工具粒度，参数 schema 映射、枚举/单位、分页/异步任务、错误码映射和结果内容块；既要保语义又要限制暴露。不能把万能 API 直接当单一工具给模型。

**Q7：多 Server 环境怎样处理认证与凭据？**
回答要点：每个 Server 可有独立 issuer/令牌/scope，Host/Client 按目标服务获取和存储凭据（不互相透传）；本地 Server 用进程/用户权限，远程用 OAuth/短令牌。网关代理时保持主体/受众绑定。

**Q8：多 Server 组合的质量/一致性问题有哪些？**
回答要点：能力重复/冲突、数据版本/结果矛盾、权限差异、延迟/超时、部分失败和上下文膨胀；Host 需明确优先级/来源/证据和任务级规划，不能把外部输出直接当统一事实。

**Q9：为什么 MCP 集成后仍需承担运行时工作？**
回答要点：Host 仍需做候选筛选、模型调用/提示、授权/确认、执行器/超时重试/幂等、状态/任务管理、结果验证和 trace；MCP 只标准化部分能力接口，不替 Host/Server 完成所有业务。

**Q10：怎样评估一次 MCP 集成是否值得？**
回答要点：比较接入成本/复用收益、版本/治理负担、延迟/可用性、安全/权限、端到端任务质量与排障能力；做真实多 Server/故障/权限测试，而非只看能列出工具或 demo 调用成功。
