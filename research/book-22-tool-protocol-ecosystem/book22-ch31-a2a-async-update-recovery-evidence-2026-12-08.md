# 第二十二册第 31 章：A2A 异步更新与失败恢复证据

核验日期：2026-12-08

## 研究问题与范围

面向具备 JSON、HTTP 和一般 API 使用经验的初学者，核对 A2A v1.0.1 的阻塞/非阻塞请求、流式更新、任务订阅、Push Notification、幂等性、取消及断线恢复合同。重点确认 Task 状态、操作错误与传输故障的差异，以及协议承诺与业务持久化/副作用控制之间的边界。

先对照此前核验的[第 27 章 Task 生命周期证据](book22-ch27-task-lifecycle-multiturn-evidence-2026-12-07.md)，复用 Task history 可选且不保证完整、historyLength 是响应上限等结论；本轮再检索 A2A v1.0.1 规范与固定版 a2a.proto、官方 Python streaming/multiturn 教程和官方 .NET SDK 安全说明。检索词包括：A2A v1.0.1 returnImmediately blocking default; SendMessage idempotency messageId; SubscribeToTask initial Task event terminal state; push notification webhook SSRF retries duplicate; A2A InMemoryTaskStore production persistence.

## 主要证据

| 证据级别 | 来源 | 支持的结论与边界 |
| --- | --- | --- |
| A：版本化协议规范 | [A2A Protocol v1.0.1 Specification](https://a2a-protocol.org/v1.0.1/specification/) | SendMessageConfiguration 字段定义规定 returnImmediately 默认 false 时等待终态/中断态，true 时创建 Task 后即返回；流、订阅、轮询和 push 的对象与错误边界；SubscribeToTask 只适用于非终态任务且首事件是当前 Task 快照；Get/Send/Cancel 的幂等语义；Push 尝试投递、认证、重复通知、SSRF 和接收端处理建议；historyLength 上限及错误分类。 |
| A：官方任务流程指南 | [A2A Life of a Task](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/) | 用 Task 生命周期与关联上下文解释状态化工作、终态及后续交互；不提供应用持久化、Webhook 最终送达或业务重试保证。 |
| A：固定版协议模型 | [v1.0.1 a2a.proto](https://github.com/a2aproject/A2A/blob/v1.0.1/specification/a2a.proto) | SendMessageConfiguration 的字段注释与 bool 默认值语义；TaskStatus/TaskState 的状态枚举。该固定 schema 与字段定义用于对照实现，不证明某 SDK 的运行时行为。 |
| A：官方教程/教学实现 | [A2A Python Streaming & Multi-Turn 教程](https://a2a-protocol.org/v1.0.1/tutorials/python/7-streaming-and-multiturn/) | Currency Agent 教学示例演示 Task 状态、Artifact 和多轮交互，并在 DefaultRequestHandler 中使用 InMemoryTaskStore。它是学习消息流程的样例，不是进程重启后状态持久化或完整事件重放的证据。 |
| A：官方 SDK 安全说明，具体实现 | [A2A .NET SDK Security Guide](https://github.com/a2aproject/a2a-dotnet/blob/main/docs/security.md) | 该 SDK 文档将 Webhook/认证、URL SSRF 校验、租户范围、持久化存储、重试与缓冲限制等责任交给应用层，并说明默认 sender/store 不构成 durable 或 exactly-once 保证。该说明针对当前 .NET SDK 分支，不能推广为所有 A2A SDK 的实现合同。 |

## 关键发现与正文映射

- v1.0.1 规范内存在 SendMessage 立即返回的概述性表述；同版 SendMessageConfiguration 与固定版 proto 对 returnImmediately=false/省略的具体语义则规定等待 Task 终态或中断态。正文保留这处规范阅读陷阱，按具体字段合同讲解，并提醒验证所用 SDK 的行为。
- SubscribeToTask 返回订阅时的 Task 快照作为首事件，减少 GetTask 与 SubscribeToTask 之间的状态竞态；它并未承诺重放断线期间的所有事件。
- SendMessage 只能按服务自身合同实现 messageId 去重；A2A 不要求所有服务通过 messageId 保证去重。CancelTask 的幂等也不等于补偿已完成的业务副作用。
- Push 的投递方向是 Agent 向 Client 提供的 URL 发 HTTP 请求；发送端需做目标校验与认证，接收端需验证来源/Task ID 并幂等处理。协议至少要求尝试投递，并不保证最终送达。
- Task 适合读取当前状态和已有产物；historyLength 限制返回上限、服务可返回更少，且 Task.history 不保证是完整事件账本（详见第 27 章证据记录），不能替代应用级审计、事件记录和恢复快照。

## 未验证边界

- 未运行 A2A Python 或 .NET 示例；未部署 webhook、流服务或 Task store；未测量延迟、吞吐、重试或恢复成功率。
- .NET 安全指南来自滚动的 main 分支文档，适合作为具体 SDK 的实践边界示例；引用时保留实现范围，不视为 A2A 协议规定。
- A2A 规范不保证具体服务的存储耐久性、最终 webhook 到达、重复消息去重、取消成功或业务副作用回滚。目标服务必须提供相应合同和运行证据。
