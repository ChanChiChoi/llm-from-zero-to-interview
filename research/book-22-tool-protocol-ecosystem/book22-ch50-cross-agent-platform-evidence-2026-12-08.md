# 第 22 册第 50 章研究证据：跨 Agent 协作平台

核查日期：2026-12-08

研究范围：跨 Agent 委派决策、Agent 发现、A2A Message/Task 与异步状态、凭据委派、幂等恢复、结果验收和系统成本。研究用于确认协议事实与可引用的实践边界，不为某一种编排拓扑背书。

检索方式：2026-12-08 使用 Web 搜索和官方资料定向检索，关键词包括 `A2A v1.0.1 Agent Card discovery task lifecycle streaming asynchronous identity authorization`、`A2A messageId idempotency task terminal state`、`RFC 8693 subject actor token exchange`、`multi-agent collaboration controlled evaluation cost baseline`、`multi-agent research system orchestration token cost`。优先打开 A2A 官方 v1.0.1 规范与主题指南、RFC Editor 原文、同行评审论文和作者工程报告。协议版本按官方发布与规范文档记录；论文结论按原实验范围描述；工程博客只代表其团队的具体实现经验。

## A2A 发现、任务与身份合同

- [A2A v1.0.1 发布记录](https://github.com/a2aproject/A2A/releases/tag/v1.0.1)：v1.0.1 是 2026-05-26 发布的规范修订版。规范修订号的 patch 部分与请求使用的 `A2A-Version` Major.Minor 值不是同一概念；不要由 1.0.1 推断线上头字段应是 1.0.1。
- [A2A v1.0.1 Specification](https://a2a-protocol.org/v1.0.1/specification/)：定义 Agent Card、Message、Task、Artifact、请求版本和 HTTP 层协议交互。它定义跨 Agent 互操作对象，不定义企业平台的任务图调度器、长期存储、通用授权策略或业务结果真伪判断。
- [Agent Discovery](https://a2a-protocol.org/v1.0.1/topics/agent-discovery/)：Agent Card 可包含服务身份、端点、认证方案、接口、能力和 skills；可经 well-known URL、受控目录或直接配置发现。Card 是 Agent 发布的描述材料，不是对端质量证明或调用许可；敏感 Card 应受保护，凭据应通过协议外渠道取得，端点与服务身份需要核验。
- [Life of a Task](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/) 与 [Key Concepts](https://a2a-protocol.org/v1.0.1/topics/key-concepts/)：Message 用于交互，Task 表示需跟踪状态的工作；`taskId` 标识某个 Agent 创建的任务，`contextId` 关联该 Agent 侧相关交互，Artifact 承载输出。终态任务不能重启，后续修订应创建新任务；`contextId` 不是跨 Agent 共享数据库或平台根任务号。
- [Streaming and Async](https://a2a-protocol.org/v1.0.1/topics/streaming-and-async/)：实现可支持 SSE 进度更新、查询/订阅任务状态和 push notification；可用方式取决于 Agent 的能力声明与部署。协议交互本身不替平台保存依赖图、保证断线后的持久恢复或调度重试。
- [Enterprise Features](https://a2a-protocol.org/v1.0.1/topics/enterprise-ready/)：身份认证由传输/HTTP 层承载；Agent Card 的认证声明不是令牌。接收方仍负责请求授权和企业策略执行。
- [A2A Python Quickstart](https://a2a-protocol.org/v1.0.1/tutorials/python/1-introduction/)：官方动手教程依次实现 Agent Skills/Card、Executor、服务端、客户端交互和流式/多轮任务，可用作从概念到最小实现的初学者练习路径。
- [RFC 8693: OAuth 2.0 Token Exchange](https://www.rfc-editor.org/rfc/rfc8693.html)：`subject_token` 指被代表的主体，`actor_token` 指代其行动的参与方；授权服务器决定是否签发、针对哪个资源以及包含哪些 scope。该标准不自动规定业务权限继承或撤销如何传播。

## 协作价值、成本与评估边界

- [Kim et al., “Capable language models can outgrow the benefits of collaboration,” Nature Machine Intelligence (2026)](https://www.nature.com/articles/s42256-026-01268-y)：2026-07-24 发表；作者在固定任务提示、工具和计算预算下比较 260 种系统配置、六个基准、五类架构和三个模型家族。研究报告协作收益因任务和单 Agent 能力而异。可据此说明需要同任务基线和成本对齐；不可推广为所有多 Agent 系统必然无收益或必然有收益。
- [Anthropic, “How we built our multi-agent research system” (2025)](https://www.anthropic.com/research/multi-agent-research-system)：作者描述以协调器并行分派独立研究方向的工程系统，并报告其 BrowseComp 设置中的 token 用量、工具调用和模型选择与表现有关。这是特定团队和评测任务的经验例子，不是通用成本或性能保证。

## 证据边界

A2A 官方资料支持消息、任务、发现和传输层身份的协议事实；RFC 支持令牌交换中的主体/行动者语义；论文和工程报告支持各自实验及系统观察。它们不替某个企业决定多 Agent 是否划算，也不证明 Agent Card 的自述、Task 完成或多方答案一致即可作为业务正确性证据。系统上线评估仍需使用本企业授权边界、任务数据、单 Agent/固定流程基线、实际延迟与成本进行验证。
