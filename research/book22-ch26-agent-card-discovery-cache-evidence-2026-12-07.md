# 第二十二册第 26 章：Agent Card 发现与缓存证据

核验日期：2026-12-07

## 本章核验点

1. A2A v1.0.1 的 Agent Card 包含服务名称和描述、ordered `supportedInterfaces`、Agent `version`、`capabilities`、默认输入/输出媒体类型和 `skills` 等字段；`provider`、认证方案、安全要求、签名等字段可选。`capabilities` 描述 streaming、push notifications、Extended Agent Card 等协议交互能力；`AgentSkill` 描述较具体的任务能力。Skill 的描述、标签和示例是发现信息，不是质量测试证据。
2. Agent Card 的 `supportedInterfaces` 列表按偏好排序。每项声明 URL、protocol binding 和 protocol version；客户端按顺序选择第一个可支持的接口并使用对应 URL。接口声明 `tenant` 时，客户端请求要带上完全相同的值；它是路由信息，不是访问凭证。Agent 自身 `version`、接口 `protocolVersion` 与文档修订版本需区分。
3. A2A 规范给出标准 well-known URI `/.well-known/agent-card.json`，也允许 Registry/Catalog 和直接预配置等发现方式。当前规范没有统一定义 curated registry 的目录查询 API。敏感 Card 或目录需要按组织身份、网络与授权策略保护。
4. Agent 可在公开 Card 的 `capabilities.extendedAgentCard` 声明认证扩展卡片支持。`GetExtendedAgentCard` 请求需按公开 Card 声明的安全方案进行认证；服务可按已认证的身份返回不同 Skill 或能力。客户端应将认证版卡片限制在对应会话或版本范围内使用。认证扩展卡片不取代每次业务请求上的授权。
5. Agent Card 可选使用 JWS 签名。验证要依赖客户端认可的公钥来源；签名可支持完整性与签署密钥来源核验，但不证明能力质量或访问权限。
6. A2A v1.0.1 建议 Agent Card endpoint 使用标准 HTTP 缓存：服务端可提供适当的 `Cache-Control: max-age` 和 `ETag`，可提供 `Last-Modified`；客户端缓存失效后可用 `If-None-Match` 或 `If-Modified-Since` 重新验证。缓存时长影响更新传播速度与重复请求量，不代表服务运行状态或授权状态。

## 主要证据

| 证据级别 | 来源 | 支持的结论 |
| --- | --- | --- |
| A：当前版本化规范 | [A2A Protocol v1.0.1 Specification](https://a2a-protocol.org/v1.0.1/specification/) | AgentCard、AgentSkill、AgentInterface 字段；协议版本/接口选择/tenant；JWS；GetExtendedAgentCard 认证；HTTP 缓存规则。 |
| A：官方发现指南 | [A2A Agent Discovery](https://a2a-protocol.org/v1.0.1/topics/agent-discovery/) | Well-known URI、curated registry、私有配置三类发现模式；Registry API 尚未标准化；敏感卡片防护与缓存操作指南。 |

## 证据边界

- 卡片内容是服务对外发布的声明。目录匹配、签名验证和缓存机制都不能代替业务能力评估、组织信任审批或真实请求验证。
- A2A 规范描述协议合同，不定义某家企业的 Registry API、卡片审批工作流、最大缓存期限或紧急撤销产品机制。
- 本轮未连接 A2A 服务、Registry 或认证端点；没有验证任何具体服务的可用性、身份、能力或运行性能。
