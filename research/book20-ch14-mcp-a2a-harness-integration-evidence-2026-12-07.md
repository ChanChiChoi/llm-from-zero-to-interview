# MCP、A2A 与 Harness 集成：当前合同与工程证据

核验日期：2026-12-07  
证据状态：source-backed。本文记录当前协议定义、工程缺陷研究和讲解资料支持的事实及边界；本轮未连接任何 MCP/A2A 服务，也未运行协议 SDK。

## 官方规范与资料

| 来源 | 版本/日期 | 可支持的内容 | 不能据此推出 |
|---|---|---|---|
| [MCP Specification](https://modelcontextprotocol.io/specification/2026-07-28)、[MCP Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)、[MCP Authorization](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) | 固定规范 2026-07-28，2026-12-07 访问 | MCP 连接 Host、Client 和 Server；Server 可提供 tools、resources、prompts；2026-07-28 core 使用无协议会话的请求，并按请求携带版本和能力信息；工具清单可受请求授权影响；HTTP transport 授权是可选能力，stdio 应从环境取得凭据。 | 规范不替 Host 执行任务策略、OS 隔离或业务验收；schema 通过不证明参数有权或返回内容可信；不能把新版本行为套在旧实现上。 |
| [MCP 2026-07-28 release notes](https://blog.modelcontextprotocol.io/posts/2026-07-28/)、[Tasks extension](https://tasks.extensions.modelcontextprotocol.io/specification/2026-07-28/tasks) | Maintainer 发布说明和扩展页面，2026-12-07 访问；Tasks 页面标注 Draft | 发布说明描述无会话核心、能力发现和 Trace Context；Tasks 是独立 opt-in 扩展，需要 client/server 声明支持，server 可以对调用返回 task handle，并提供查询/更新/取消操作。 | 不代表每个 SDK/server 已实现扩展；取消请求不能证明执行停止或已完成的副作用撤销。 |
| [A2A Specification v1.0.1](https://a2a-protocol.org/v1.0.1/specification/)、[What is A2A](https://a2a-protocol.org/v1.0.1/topics/what-is-a2a/) | 固定文档 v1.0.1，2026-12-07 访问 | AgentCard 描述身份、能力、skill、接口和认证要求；Message 用于发起/补充/状态沟通；Task 保存远端状态；Artifact 表示与 Task 关联的输出；CancelTask 是取消请求，服务端不保证成功。 | AgentCard 是能力声明，不单独证明可信、可用或当前用户获权；Artifact/COMPLETED 不是调用方验收；远端取消不能回滚业务副作用。 |
| [Google Developers: Developer’s Guide to AI Agent Protocols](https://developers.googleblog.com/developers-guide-to-ai-agent-protocols/) | Google Developers Blog，2026-04 公开资料，2026-12-07 访问 | 教程用 Agent Card、远端 Agent 发现与委派消息解释 A2A 的连接路径，可作为入门讲法和实现示例。 | 教程示例不是跨产品兼容性、可靠性或效果实测。 |

## MCP 工程缺陷研究

He 等，[Understanding Bugs in Model Context Protocol Development Frameworks: An Empirical Study](https://doi.org/10.1145/3847119)，ACM Transactions on Software Engineering and Methodology，2026，DOI 10.1145/3847119。

论文人工分析四个 MCP 开发框架（FastMCP、Go SDK、Python SDK、TypeScript SDK）中 535 个已解决缺陷。该样本中，报告的常见症状是协商失败 32.5%、执行错误 26.2%、部署失败 18.5%；主要原因包括框架实现缺陷 48.4%、协议/规范违反 14.4%、身份验证/授权缺陷 11.6%。作者还分析了其中 246 个适合自动修复的缺陷。

可用于章节的工程判断：MCP 排障要分别看版本/能力协商、调用执行、部署环境和认证授权，不要只检查模型回答。统计范围仅限论文收集的四个框架 issue/修复记录；这些比例不是所有 MCP server 的生产故障率，也不表示故障风险随类别而等比例分布。

## 可用于入门的说明方式

- A2A 官方概念页从跨供应商 Agent 协作需要重复点对点集成的任务切入，随后介绍 AgentCard 与 Task。它可支持通俗讲解路径，但没有证明某种教程安排能提升所有读者学习效果。
- Google Developers 的协议指南从厨房/采购 Agent 示例说明发现远端 Agent、读取 AgentCard 和发消息的过程。它是官方实现教学材料，不代表该示例已通过生产部署验证。
- 本章订单重试故事、工具清单、追踪表和故障流程是教学构造，用于把协议对象映射到 Harness 的授权、状态和验收步骤；不应写成企业案例或协议自带能力。

## 需要保留的工程边界

1. 将“远端声明了什么”“本地策略允许什么”“实际执行了什么”“本地如何验收”分别记录。
2. 本地 task ID、MCP 请求/响应 ID、A2A Task 的 id 与消息中的 taskId 承担不同用途；按实际对象保留名称，不能用一个通用 ID 覆盖。
3. 请求超时、远端状态未更新或取消未确认时，副作用状态可能是 unknown。写操作需按业务接口检查幂等保证或先查询业务状态；传输层 request ID 不自动提供业务幂等。
4. Trace 可连接本地任务与已观察到的远端请求；不应默认保存 OAuth token、客户数据或所有原始文本，也不能据关联 ID 推断授权。
5. 本轮未实际连接或运行任何 MCP Host/Server、A2A Client/Agent 或 SDK；未验证版本兼容、账户授权、性能、安全或线上副作用。

