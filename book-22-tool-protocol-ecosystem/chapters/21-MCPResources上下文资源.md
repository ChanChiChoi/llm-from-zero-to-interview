# 第 21 章 MCP Resources：可发现的上下文资源

上一章讨论了 MCP Tool 如何描述和执行一项操作。本章转向另一种能力：让 Host 能按地址发现并读取一段数据。MCP 将它称为 Resource。读到 Resource 并不等于内容已经进入模型会话；Client 取得内容后，仍由 Host 决定是否展示给用户、交给模型，或保留在应用侧。[第 19 章](19-MCP服务端合同与最小实现.md)介绍了 Server 的通用发现和读取合同。这里用一份虚构的软件发布说明，串起 Resource 的标识、读取、选择与更新。

## 21.1 Resource、ResourceTemplate 与 URI

一个 Resource 是可用 URI 标识的数据入口。固定资源可以对应一份具体发布说明，例如 `release://2026.11/notes`。如果 Server 要提供许多版本的说明，可以发布模板 `release://{version}/notes`：模板描述一族可构造的 URI；Client 选定版本后，仍要对具体 URI 发起读取。两者在 MCP 中分别通过 `resources/list` 和 `resources/templates/list` 发现。

| 对象 | 标识形式 | 表示什么 | 后续读取 |
| --- | --- | --- | --- |
| Resource | `uri` | 一个具体、可读取的资源 | `resources/read` 携带该 URI |
| ResourceTemplate | `uriTemplate` | 一类可由参数构造的资源地址 | 先得到具体 URI，再调用 `resources/read` |

Resource 描述可包含 `name`，以及用于展示的 `title`、`description`、`icons`、`mimeType`、`annotations` 和大小（字节）等可选字段。Template 也有名称和描述；只有匹配资源都共享同一种 MIME 类型时，模板才适合公布统一 MIME 类型。`annotations` 中的 `audience`、`priority` 和 `lastModified` 是帮助客户端筛选、排序或展示的提示，不是权限授予，也不能证明内容真实或未被修改。[MCP Resources 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)

URI 的作用是标识和定位，不自动构成访问权限。Resource 可以使用自定义 scheme；`file://` 表示类似文件系统的资源，不保证它对应某个物理文件。规范对 `https://` 的使用也有特定建议：只有当 Client 能自行直接获取该网页时，Server 才应把它作为这种网络资源地址；若内容需要经 MCP Server 读取，应使用合适的其他 URI scheme。客户端或服务器可以按自己的规则校验 URI 和用户权限，但不能只凭字符串就认定访问安全。

容易混淆的是 MCP Roots。它曾用于 Client 告诉 Server 哪些文件目录与工作有关，但 `2026-07-28` 版已将 Roots 弃用；规范明确它只是信息提示，不是访问控制，也不强制 Server 限制在这些目录内。新实现不应把 Roots 当成文件授权边界。[MCP Roots 规范](https://modelcontextprotocol.io/specification/2026-07-28/client/roots)

## 21.2 List、Read 与内容块

Resource 的发现和取回是两个动作。Server 可以通过 `resources/list` 返回当前可见的固定资源；通过 `resources/templates/list` 返回可参数化的地址模式。Client 读取其中一项时，调用 `resources/read` 并传入具体 URI。列表给出的是可供应用选择的描述，不包含对话已经加载了哪些内容的信息。

以发布说明为例，Client 可能先看到资源 `release://2026.11/notes`，名称为“11 月发布说明”，MIME 类型为 `text/markdown`；用户选中它后，Host 才读取正文。一次 `resources/read` 可以返回多个 `contents` 项，例如一个目录资源对应多份文件。每项都有自己的 URI 和可选 MIME 类型，正文可以是文本 `text`，也可以是 Base64 编码的二进制 `blob`。因此，图像可以由 `image/png` 与二进制内容表示；MIME 类型说明数据格式，实际如何解码、展示或传给某个模型 API，仍由 Host 的适配逻辑决定。MCP Resource 的 `contents` 结构不是一个自动适用于所有模型 API 的多模态输入格式。[MCP Resources 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)

这也解释了 Resource 与 Tool 的差异：Resource 描述的是按地址读取的数据接口；Tool 描述的是一次可调用操作。某个 Host 可以用 Tool 执行检索，再把检索到的文档作为 Resource 暴露或读取，但协议没有要求所有搜索结果都采用 Resource，也没有要求所有 Resource 都由模型主动请求。一个 Resource 读取请求可以成功返回内容；模型是否会看到它，是后续 Host 决策。

## 21.3 Host 驱动的资源选择

MCP 把 Resource 的使用设计成 application-driven：Host 决定怎样把上下文纳入应用。Host 可以提供文件树或资源选择器，让用户明确挑选；也可以让用户搜索、过滤列表；还可以根据当前任务或模型的选择自动加载。协议不要求采用哪一种界面，也不替产品决定是否自动读取。[MCP Resources 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)

仍以发布说明为例，Host 可以在用户问“本月改了什么”时，展示可用版本让用户选择，再把所选说明加入对话。另一种 Host 可能依据用户当前打开的版本页面自动读取对应 URI。两种流程都要由应用决定资源内容如何进入模型会话；Server 返回列表不会替应用完成检索相关性排序、上下文预算或模型输入转换。MCP 官方 Filesystem Server 也把“Client 读取文件后选择附到模型上下文或显示给用户”作为 Resource 的使用方式之一，而不是自动把文件经 Tool 结果转交模型。[Filesystem Server 文档](https://github.com/modelcontextprotocol/servers/blob/main/src/filesystem/README.md)

资源列表可按当前请求的授权信息变化，因此 Client 看到的资源只说明 Server 在这次请求中公布了哪些描述。Host 仍要在实际读取时使用合适身份；列表可见性本身不构成对内容的授权。协议中的 URI、MIME 类型和注解也不能替代 Host 的权限判断或 Server 的内容访问控制。

## 21.4 更新通知、订阅与缓存

“可发现”不代表列表和内容永远不变。MCP 区分资源集合变化与某个资源内容变化：Server 若在 `resources` 能力中声明 `listChanged`，并且 Client 在 `subscriptions/listen` filter 中请求 `resourcesListChanged`，集合变化时 Server 可发送对应通知。单个 URI 的更新则要求 Server 同时声明 `resources.subscribe`；Client 把关注的 URI 列入 `resourceSubscriptions`，再通过 `subscriptions/listen` 接收 `notifications/resources/updated`。MCP `2026-07-28` 用同一个长请求流承载两类通知，Server 不应发送 Client 未请求的通知类型。[MCP Resources 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)；[MCP Subscriptions 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions)

两种通知让 Client 知道“列表或某个资源需要重新查看”，但通知本身不携带新正文。收到列表变更后，Client 可以再次调用 `resources/list`；收到单项更新后，可以再次调用 `resources/read`。协议不会因为通知就替 Host 清掉已经缓存的模型上下文，或保证下游模型立刻看到新版本。旧版 `resources/subscribe` RPC 不应和 `2026-07-28` 的 `subscriptions/listen` 混作同一合同。

当前版本还在 `resources/list`、`resources/templates/list` 和 `resources/read` 的结果中提供缓存提示。`ttlMs` 表示 Server 建议 Client 将该结果视为新鲜的时间长度；`0` 表示应立即视为过期。`cacheScope` 为 `public` 或 `private`，指示缓存能否跨授权上下文共享；`private` 结果不能和另一组凭据下的缓存混用。这些字段帮助 Client 做缓存决策，但不是数据一致性协议，也不保证通知及时送达或缓存一定自动刷新。[MCP `2026-07-28` schema](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/schema/2026-07-28/schema.json)；[MCP 修订记录](https://modelcontextprotocol.io/specification/2026-07-28/changelog)

## 21.5 资源与检索、来源信任的分工

Resource 解决“应用怎样发现并读取这份数据”，不解决“哪份数据最相关”。RAG 系统可以先用检索、过滤或排序找候选内容，再决定由 Tool 返回结果、由 Resource URI 暴露片段，或直接由 Host 组织模型输入；这些选择属于应用的检索和上下文设计，MCP 不规定向量索引、排序指标或检索质量。读取某个 URI 也不自动生成段落级引用；Host 如果要在回答中提供出处，还需要保留来源标识、片段位置等适合自身数据源的信息。

Resource 内容同样不因使用 MCP 而成为可信指令。网页、文件或数据库记录里可能有过期陈述或面向模型的恶意文字；MIME 类型、URI 和 `lastModified` 注解都不能证明内容可信。Host 应按来源和任务处理这些数据，让模型把它们作为待分析内容，而不是自动提升为更高优先级的指令。提示注入和资源来源追踪分别见[第 42 章](42-不可信内容与提示注入边界.md)和[第 43 章](43-工具结果来源追踪与引用.md)。
