# 第二十二册第 30 章：A2A 身份、授权与卡片信任证据

核验日期：2026-12-08

## 研究问题与范围

面向具备 JSON、HTTP 和一般 API 使用经验的初学者，核对 A2A v1.0.1 中 Agent Card、端点身份验证、请求认证、服务端授权、任务内授权与发现文本信任边界。读者需要据真实的采购 Agent 接入链，区分 Card 声明、凭据、授权决策和任务状态；同时核实固定版 schema、官方实现示例及近期 Agent Card 安全研究的适用范围。

本轮按模块 03 检索版本化 A2A 规范与固定版协议模型，补查官方 SDK 签名示例、规范字段差异记录和预印本原文。检索词包括：A2A v1.0.1 authentication authorization securityRequirements AUTH_REQUIRED; Agent Card JWS JCS trusted JWKS; A2A card schema security sample mismatch; We Have All the Cards 2611.18887 Agent Card manipulation.

## 主要证据

| 证据级别 | 来源 | 支持的结论与边界 |
| --- | --- | --- |
| A：版本化协议规范 | [A2A Protocol v1.0.1 Specification](https://a2a-protocol.org/v1.0.1/specification/) | 生产通信使用 HTTPS/TLS；Client 应校验服务端证书；Client 通过 Card 发现认证要求、带外取得凭据并按 binding 在每次请求中发送；Server 必须认证每次请求；授权逻辑由实现按身份与本地策略决定；Agent 可用 AUTH_REQUIRED 将任务内授权交给 Client；规范建议凭据经安全带外通道传给请求方，并在链式传递时绑定到原始 Agent。规范还定义 JWS/JCS 卡片签名、签名校验步骤和信任密钥要求。 |
| A：固定版协议模型 | [v1.0.1 a2a.proto](https://github.com/a2aproject/A2A/blob/v1.0.1/specification/a2a.proto) | AgentCard 与 AgentSkill 各自有 security_requirements；ProtoJSON 使用 securityRequirements，SecurityRequirement 以 schemes 包裹方案与 StringList scopes。它固定了字段模型；这不代表每个 SDK 都没有序列化或互操作缺陷。 |
| B：项目问题记录 | [A2A 仓库 Issue #2044](https://github.com/a2aproject/A2A/issues/2044) | 报告 v1.0 文本示例中字段 security 与规范 proto 的 security_requirements/ProtoJSON securityRequirements 及其 wrapper 形状不一致。此记录支持“示例存在复制风险”，不能取代固定版 schema，也不能据此断言所有实现均受影响。 |
| A：官方 SDK 工程示例 | [A2A Python SDK Samples](https://a2aproject.github.io/a2a-python/samples/) | 示例允许 Client 配置受信 JWKS URL 和算法，并演示端点被改写、签名被剥离、jku 不受信时的验证失败。它说明一种实现检查方式，不代表协议要求唯一的密钥库策略或完整生产密钥生命周期。 |
| A：官方安全示例 | [A2A Go Agent Card Signing Sample](https://github.com/a2aproject/a2a-samples/blob/main/samples/go/agents/sign-and-verify-agent-card/README.md) | 明确区分卡片签名验证与用户请求认证，并警示把外部 AgentCard 文本直接放入 LLM prompt 的注入风险。示例使用的密钥生成、JWKS 发布方式不应直接外推为生产方案。 |
| B：预印本与实验数据 | [Guirao Aguilera et al., “We Have All the Cards” (arXiv:2611.18887v1)](https://arxiv.org/abs/2611.18887v1) | 作者从 36.1 million 个探测域名中收集 310 张公开 Card，标注为 282 benign、27 suspicious、1 malicious；另建真实卡片受控扰动集与合成攻击集。最佳判别配置在受控真实卡扰动上的报告值为 97.0% security recall、1.7% false-positive rate；合成攻击集不同 judge 的 recall 为 25.8%–92.3%。这些是指定语料/变体/模型的实验结果，不能估算生态发生率、真实线上攻击成功率或生产防护效果。 |

## 对正文的知识映射

- “端点是谁”：TLS 按受信 CA 校验证书；Agent Card 是发现与配置用的服务声明。
- “Card 谁签的、内容是否被改”：JWS 校验签名，JCS 统一签名输入；只有在公钥与服务方之间建立受信关联后，签名才支持服务来源信任。
- “谁在调用”：Client 从已声明方案带外取凭据，每个 A2A 请求携带凭据；Server 对每次请求认证。
- “是否允许做事”：认证后的授权判定仍由服务端本地策略作出；Skill 或 Card 字段不是授权令牌。
- “任务中途还缺什么”：AUTH_REQUIRED 是 Task 状态和授权协助合同，不等同于初始 A2A 端点认证；客户端需按原 Task 继续观察，敏感凭据避免沿 Agent 链传播。
- “Card 是否能影响模型”：schema、TLS、JWS 和授权分别处理结构、端点/内容完整性和动作许可；它们都不能单独证明自然语言描述安全或真实。

## 未验证边界

- 未连接任何 Agent、Registry、OAuth Provider、JWKS endpoint 或下游业务系统；未验证具体供应商身份、策略决策、密钥撤销时效或任务恢复表现。
- 未运行 SDK 样例。其行为仅按官方公开样例说明读取，不构成本地复现。
- 安全预印本为 v1 预印本；公开采集范围、人工标签、受控变体和模型 judge 均限制了可外推结论。正文仅用它说明发现阶段攻击面及评估边界。
