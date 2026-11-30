# 第 26 章 A2A Agent Card：能力描述与发现

延续[第 25 章的供应商询价与合规审查场景](25-A2A解决的问题与协议边界.md)，采购应用先要判断某个远端 Agent 是否适合这项工作，再确定怎样连接。A2A 的 `AgentCard` 是服务发布的自描述清单：它说明 Agent 的身份、能力、接口和交互要求，帮助客户端发现候选服务并准备请求。它不是一次调用本身，也不能证明描述真实、结果可靠或调用者已获准访问。以下按 A2A v1.0.1 规范文档说明字段；其中接口的 `protocolVersion` 是线协议版本 `1.0`，不是规范修订号 `1.0.1`。[A2A v1.0.1 规范](https://a2a-protocol.org/v1.0.1/specification/)

## 26.1 Agent Card 中的身份、能力与 Skill

Agent Card 把几种用途不同的信息放在同一份 JSON 文档中。读卡片时要分清“服务是谁”“它声明能做什么”“协议允许怎样交互”以及“连接需要什么认证”：这些信息共同帮助客户端作出发现和连接判断，但彼此不能替代。

| 卡片内容 | 客户端可以据此判断什么 | 不能据此推出什么 |
| --- | --- | --- |
| `name`、`description`，以及可选的 `provider` | 服务的名称、用途和提供方说明 | 通过名称或提供方字段完成身份认证 |
| `capabilities` | 是否声明支持 streaming、push notifications、扩展等 A2A 交互能力 | Agent 在业务领域中的专业程度或结果质量 |
| `skills` | Agent 声明的聚焦任务；每项包含必需的 `id`、`name`、`description`、`tags`，也可带 `examples`、媒体类型和安全要求 | 该项任务已通过准确率、覆盖率或安全性测试 |
| `defaultInputModes`、`defaultOutputModes` | Agent 默认支持哪些输入和输出媒体类型 | 这些媒体类型已经定义了完整的业务字段和校验规则 |
| `securitySchemes`、`securityRequirements` | 建立交互时应考虑的认证方案和安全要求 | 当前客户端拥有某项 skill 的业务权限 |

在 v1.0.1 中，Card 必须包含 `name`、`description`、`supportedInterfaces`、Agent `version`、`capabilities`、默认输入/输出媒体类型和 `skills`；`provider`、`securitySchemes` 与 `securityRequirements` 等字段可选。`capabilities` 对象本身必需，但其中各项交互能力标志可以不出现。

`capabilities` 描述协议交互特征，例如客户端能否使用流式响应；`AgentSkill` 描述更具体的任务，例如“比对供应商证书”。Skill 的 `inputModes` 和 `outputModes` 可以覆盖 Agent 的默认媒体类型，但媒体类型只标明内容格式范围，不等于一份完整的业务 schema。[A2A AgentCard 与 AgentSkill 定义](https://a2a-protocol.org/v1.0.1/specification/)

以教学设定中的采购应用为例，一项 Skill 可以把“比对供应商证书”写得具体一些：从提交的证书中识别供应商、证件类别和有效期，并按请求中的清单列出缺项。`supplier`、`certificate`、`compliance` 这样的标签，以及一两个典型请求示例，帮助客户端或目录把任务描述和查找意图对齐。若描述只写“提供企业智能服务”，候选项就难以区分。协议提供这些描述字段，却不规定搜索排序算法，也不保证示例中的任务在真实输入上一定成功。A2A Python Quickstart 用一个简单的文本 Skill 展示了 `id`、说明、标签、示例和媒体类型如何组合；它是教学例子，不是质量测评。[Agent Skills 与 Agent Card Quickstart](https://a2a-protocol.org/v1.0.1/tutorials/python/3-agent-skills-and-card/)

因此，Card 适合做第一轮匹配：排除任务范围或输入输出类型明显不合的服务，再进入连接与调用验证。若选择会影响采购或合规决定，调用方还应按自己的标准测试代表性请求和返回结果；不能把 Agent 的自我描述当成验证结论。

## 26.2 supportedInterfaces、协议版本与传输选择

`supportedInterfaces` 是有序列表。每个 `AgentInterface` 至少给出一个服务 `url`、`protocolBinding` 和 `protocolVersion`，也可以声明 `tenant`。多个接口可以暴露同一 A2A 功能的不同 binding；列表顺序表达服务端的偏好。

客户端不能只拿第一条 URL 就直接发送请求。它要从列表中选择自己支持的第一个传输方式；如果多个接口都支持，则优先使用排位更前的接口，并采用那一项对应的 URL。若接口声明了 `tenant`，客户端必须在请求中使用完全相同的值；若没有声明，则省略该字段。`tenant` 是供服务端解释的路由标识，格式与路由含义由服务端决定，不是访问控制凭证。[A2A 接口声明与客户端选择规则](https://a2a-protocol.org/v1.0.1/specification/)

读版本信息时，还要区分三个层次：Agent Card 的 `version` 标识 Agent 自身的版本；某个 `AgentInterface.protocolVersion` 标识该接口提供的 A2A 线协议版本；本章引用的 v1.0.1 则是规范文档修订号。假设供应商 Card 的第一项接口是客户端不支持的 gRPC，第二项是它支持的 HTTP+JSON 且 `protocolVersion` 为 `1.0`，客户端应按规范选择后者并使用其 URL，而不是把规范修订号写进请求版本字段。

因此，Card 的连接信息需要被整体理解：binding 决定消息如何承载，协议版本决定双方按哪套线合同通信，URL 指向相应服务入口，tenant（若有）补充路由上下文。任一项与客户端能力或部署配置不匹配，都可能让“找到了卡片”仍然无法建立有效交互。

## 26.3 Well-Known URI、目录与私有发现

A2A 规范定义了三种发现路径，并规定了标准 well-known URI。它并没有要求每个 Agent 都由一个全球统一的目录检索。

| 发现路径 | 客户端从哪里取得 Card | 常见适用情形与维护点 |
| --- | --- | --- |
| Well-Known URI | 已知服务域名下的 `/.well-known/agent-card.json` | 适合由服务方控制域名、希望直接公开发现的服务；客户端仍需知道或先取得该域名 |
| 策展目录或 Registry | 组织、平台或市场维护的目录及其查询接口 | 适合集中登记、按 Skill 或标签查找；目录的发布、授权、搜索和更新 API 属于具体部署合同 |
| 直接或私有配置 | 客户端配置文件、环境配置或预先提供的 Card URL/内容 | 适合关系固定或网络隔离的系统；接口和卡片更新需要同步到客户端 |

标准路径是 `https://{agent-server-domain}/.well-known/agent-card.json`。客户端通过它从已知域名获取 Card；路径统一了 Card 在域名下的位置，却不会自动为客户端提供 Agent 名录、语义搜索或跨组织信任判断。[A2A Agent Discovery 指南](https://a2a-protocol.org/v1.0.1/topics/agent-discovery/)指出，策展目录可以按能力筛选服务，但当前 A2A 规范没有规定目录必须提供的通用 API。若企业建设私有 Registry，需要自行约定谁能发布和查询、如何更新失效记录、目录返回的 Card 指向哪个可达网络入口。

发现方式要符合组织边界和网络条件。一个客户端已经知道合作方域名时，可以直接访问 well-known URI；如果要在许多内部 Agent 中按任务筛选，私有目录可能更合适；若两端是少量静态关系，预先配置也可能足够。目录增加集中维护能力，也增加一个需要管理的服务；静态配置简单，但服务 URL 或卡片变更时要推动配置更新。这些是部署取舍，不是 A2A 对某一种发现架构的规定。

## 26.4 公开卡片与认证扩展卡片

公开 Card 供客户端初步发现与建立连接。若服务不希望向所有访问者公开完整的 Skill、配置或内部入口，可在公开 Card 中声明 `capabilities.extendedAgentCard`，再向完成认证的客户端提供 Extended Agent Card。

扩展卡片不是换一个 URL 的任意 JSON。A2A 定义了 `GetExtendedAgentCard` 操作：公开 Card 必须声明支持该能力；客户端要使用公开 Card 声明的安全方案认证后才能请求。服务端可以根据客户端的认证身份返回不同的 Skill 或配置，客户端则应在该认证会话期间，或卡片版本变化前，以扩展卡片替代缓存中的公开版本。服务端还应避免在卡片中暴露不必要的敏感信息，并按身份保护扩展内容。[A2A Extended Agent Card 与访问控制要求](https://a2a-protocol.org/v1.0.1/specification/)

这里有两个独立判断：认证回答“请求者是谁或怎样证明身份”，授权回答“该请求者现在能对什么资源或动作做什么”。认证通过后拿到更完整的 Card，不等于服务必须允许调用其中描述的每项 Skill；Server 仍要在调用时执行自己的授权策略。类似地，若卡片签名通过验证且客户端信任相应密钥，JWS 可以帮助检查文档完整性和签署来源，但不能证明 Skill 的实际质量，也不会授予调用权限。

产品集成也可能把发现和执行配置分开。ServiceNow 社区的一篇实测文章分别描述了获取外部 Agent Card 与调用运行端点的地址和凭据；文章同时注明其产品实现针对 A2A v0.3，因此只能作为特定平台的配置示例，不能代替 v1.0.1 的协议规则。[ServiceNow 外部 A2A Agent 集成实践](https://www.servicenow.com/community/ceg-ai-coe-articles/servicenow-as-a-primary-a2a-agent-discovering-and-invoking/ta-p/3528579)

## 26.5 缓存、更新与发现结果的时效

Agent Card 相比调用请求通常变化较少，重复下载可以使用 HTTP 缓存。服务端应根据卡片预期变化频率设置 `Cache-Control` 的 `max-age`，并提供由 Agent `version` 或卡片内容散列得到的 `ETag`；也可以提供 `Last-Modified`。客户端应遵守 HTTP 缓存语义。卡片过期后，客户端应使用 `If-None-Match` 或 `If-Modified-Since` 进行条件请求；若服务端没有缓存头，客户端可以按自身实现采用默认缓存期限。[A2A 缓存规范](https://a2a-protocol.org/v1.0.1/specification/)

例如，供应商更换了调用 URL、下架一项证书审查 Skill，或调整了认证方案，旧 Card 可能仍留在客户端或 Registry 缓存中。较长的 `max-age` 能减少重复获取，但会让变更更晚传播；较短的期限让客户端更频繁地重新验证，也不能保证下一次请求时服务一定可达。对端点迁移或能力撤销这类敏感变更，服务提供方、目录维护者和客户端需要配合更新 Card 版本或内容、控制缓存期限，并按部署支持的机制清理或重新验证缓存。

缓存只决定客户端复用哪一版发现信息。它不能确认卡片对应的端点当前健康，也不能替 Server 判断某个调用者此刻是否有权执行任务；这些检查仍发生在实际连接和请求处理中。客户端可把缓存卡片用于初步选择和连接准备，但不能把它作为授权或服务可用性的凭证。
