# 第二十二册第 25 章：A2A 协议边界证据

核验日期：2026-12-07

## 本章核验点

1. 本章引用 A2A v1.0.1 版本化规范；`AgentInterface.protocolVersion` 描述接口暴露的协议版本，规范示例使用 `1.0`。版本化文档修订号与接口字段中的协议版本不是同一个字段。
2. Agent Card 描述 Agent 身份、接口、能力/技能、认证要求等信息。发现路径可以是 well-known URI、注册表或私有配置；规范没有统一规定企业 registry 的查询 API。卡片用于发现和配置交互，不构成能力质量或业务授权的证明。
3. A2A 的核心对象包括 Message、Part、Task、Artifact。Message 可以用于无状态的简单交互；需要跟踪的工作可用有生命周期的 Task 表达。Part 可承载文本、文件内容或引用及结构化数据；Artifact 表示任务交付内容。具体交互是否支持轮询、SSE、推送等能力，应检查服务声明和实现。
4. A2A Client 只依据公开接口、消息、Task 状态与交付物和远端协作；协议并不公开远端模型、提示词、内部工具、记忆或规划器。Card 的自我描述需要接入方按来源、版本和组织信任规则核查。
5. Task 的 `completed` 是协议状态，不等价于事实正确、业务合规或用户批准。结果真实性与质量验收属于应用责任。
6. A2A 的认证借用常见 Web 身份机制；Agent Card 可说明认证方案，Client 在协议外取得凭证并按 binding 传递，Server 负责认证及依据自身策略授权。协议不代替数据最小化、用户审批、业务流程、恢复/补偿策略。
7. A2A 与 MCP 解决不同的交互边界：A2A 面向独立 Agent 间的通信与任务协作；MCP 面向 Host/Agent 与工具、资源等能力的连接。Function Calling 则描述模型 API 给应用提出函数调用请求，真正执行函数并控制权限的是应用。不同层可组合，但组合拓扑由应用决定。

## 主要证据

| 证据级别 | 来源 | 支持的结论 |
| --- | --- | --- |
| A：当前版本化规范 | [A2A Protocol v1.0.1 Specification](https://a2a-protocol.org/v1.0.1/specification/) | AgentInterface 的 `protocolBinding`、`protocolVersion` 和 A2A 数据模型/操作语义。 |
| A：协议概念指南 | [Core Concepts](https://a2a-protocol.org/v1.0.1/topics/key-concepts/) | Client、Server 黑盒视角、Agent Card、Task、Message、Part、Artifact 与交互更新方式。 |
| A：协议流程指南 | [Life of a Task](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/) | 简单 Message 与有状态 Task 的选择，`contextId`/`taskId` 及 Task 生命周期。 |
| A：协议发现指南 | [Agent Discovery](https://a2a-protocol.org/v1.0.1/topics/agent-discovery/) | Agent Card 字段和多种发现方式；注册表 API 不是当前规范统一定义的接口。 |
| A：协议安全指南 | [Enterprise Features](https://a2a-protocol.org/v1.0.1/topics/enterprise-ready/) | TLS、认证凭证传递和 Server 授权职责。 |
| A：协议比较指南 | [A2A and MCP](https://a2a-protocol.org/v1.0.1/topics/a2a-and-mcp/) | MCP 面向工具/资源交互、A2A 面向 Agent 间协作，以及二者可以组合。 |

## 证据边界

- 所引用页面是 v1.0.1 版本化文档，适用于本章当前协议术语与合同说明；实现接入时仍需核对双方实际支持的版本、binding 与扩展。
- Agent Card 内容的可信度、业务字段含义、调用身份是否获准、Artifact 是否正确，不能仅由协议规范推出。
- 本轮未连接任何 A2A Server、未执行请求、未验证具体实现或测量性能。正文中的采购场景用于讲解边界，不代表一个已部署系统。
