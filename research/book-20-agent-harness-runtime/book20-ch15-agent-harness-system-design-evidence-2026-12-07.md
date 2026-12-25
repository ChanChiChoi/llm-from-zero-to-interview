# 第十五章 Agent Harness 系统设计：外部资料与证据边界

检索日期：2026-12-07  
证据状态：source-backed。资料用于支撑当前公开 API、框架行为和架构指南中的具体主张，不表示存在适用于所有 Agent 产品的唯一实现。

## 研究问题与范围

本章以教学构造的登录错误修复任务讲解系统设计。研究问题是：任务入口、模型循环、执行环境、持久状态、运行轨迹和验收各自有哪些公开责任合同？进程中断或外部操作回执丢失后，系统能据什么恢复？

本次复核了 OpenAI Agents API、Google ADK、LangGraph、Microsoft Azure Architecture Center 和 AWS Agentic AI Lens 的当前官方文档。未运行 SDK、服务或示例工程；不据此推断闭源产品内部架构，也不提出通用 SLO、容量值或上线阈值。

## 直接来源支持的内容

| 正文主张 | 来源支持 | 边界 |
|---|---|---|
| Harness、环境和应用可以拥有不同责任；自管环境由应用安排启动、重连、关闭和文件保存。 | OpenAI Agents API 架构和 Sandbox 生命周期文档说明托管 Harness、执行环境、应用服务和 self-hosted environment 的工作关系。 | 这是该 API 的合同和实现示例。其他托管产品的 session、compute、文件生命周期需单独核查。 |
| session、turn 或接口连接不直接等于业务任务完成。 | OpenAI Agents API 区分 session 与 turn，并将进度流、webhook、工具回执和环境状态作为不同事件；自管环境文档要求应用协调启动/停止并检查具体工具结果。把业务完成交给本应用验收器，是结合任务契约得到的系统设计推论。 | 不推广为其他 SDK 的对象名或状态规则；该 API 的会话对象本身也不定义本书教学任务的业务验收条件。 |
| 会话状态和大文件可有不同保存机制。 | ADK State 文档要求通过事件系统支持的更新路径记录状态变化；ADK Artifacts 文档把文件化、版本化内容交由 artifact service 保存。 | ADK API 设计，不要求其他系统使用同名组件或相同存储结构。 |
| checkpoint/retry 不能单独提供外部副作用 exactly-once。 | LangGraph Fault tolerance 文档说明节点 retry 会从节点开头重新运行，具有至少一次执行语义；副作用在 checkpoint 边界之外。它建议先持久化幂等键，并把缺失确认视为未知，查询 provider。 | 具体是 LangGraph 当前执行合同及建议；是否能去重取决于外部 provider 是否支持该键和状态查询。 |
| 编排复杂度应按任务需求选择。 | Azure Architecture Center 对直接模型调用、单 Agent 多工具和多 Agent 编排给出适用条件，并描述多 Agent 增加的协调、延迟、成本和故障模式。 | 厂商架构指南，不是跨行业实证结果或硬性规则。 |
| Agent 行为配置、可观测性和人工审查应成为架构考虑。 | AWS Agentic AI Lens 的原则包括 bounded agents、端到端动作 trace、版本化行为配置、按行动后果配置人类监督和显式合同。 | AWS Well-Architected 指导，不是认证、安全保证或适用于所有任务的控制清单。 |

## 来源卡

### OpenAI Agents API（官方动态文档，访问日期 2026-12-07）

- [Architecture](https://developers.openai.com/api/docs/guides/agents-api/architecture)：介绍 Harness、Environment 和 Application server 的责任关系，包含无环境、OpenAI 托管环境和自管环境。
- [Run and continue sessions](https://developers.openai.com/api/docs/guides/agents-api/sessions)：说明 session/turn 的基本区别及进度交互方式。
- [Sandbox lifecycle](https://developers.openai.com/api/docs/guides/agents-api/environments/lifecycle)：指出自管计算资源需应用启动、重连和释放；空闲事件本身不保证可以安全关停；环境 ID 不会自动恢复替换计算资源上的文件；删除 session 与停止 provider compute 是分开的操作。

### Google Agent Development Kit（官方文档，访问日期 2026-12-07）

- [State](https://adk.dev/sessions/state/)：说明 state 通过事件系统记录、持久化；直接修改对象可能绕开事件历史和存储。
- [Event Loop](https://adk.dev/runtime/event-loop/)：说明 Runner 如何接收和处理事件，并继续运行逻辑。
- [Artifacts](https://adk.dev/artifacts/)：说明 artifact service 的保存、读取和版本能力，以及适合保存文件化数据的场景。

### LangGraph（官方框架文档，访问日期 2026-12-07）

- [Fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)：说明 retry 从节点函数开头重跑、外部副作用需要幂等保护，以及 provider 确认丢失时应将状态视作未知并查询。
- 同一页面的 recovery 文档说明检查点仅保存实际提交的节点状态，不能自动覆盖节点中的外部调用。

### 架构指南（官方文档，访问日期 2026-12-07）

- [Microsoft Azure Architecture Center：AI agent orchestration patterns](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/ai-agent-design-patterns/)：比较直接模型调用、单 Agent 多工具和多 Agent 编排，并说明按任务结构选择复杂度。
- [AWS Agentic AI Lens：Design principles](https://docs.aws.amazon.com/wellarchitected/latest/agentic-ai-lens/design-principles.html)：建议显式合同、端到端动作可追踪、行为配置版本化，以及与动作后果相称的人类监督。

## 本章的教学构造与未验证边界

- “无效会话应返回认证错误、有效会话仍保留原行为”的登录问题是教学构造，不是实际生产案例。
- task、run、workspace、artifact、effect record 等应用层对象是便于教学的模型；它们不等同于各个 SDK 或协议中的同名对象。
- worker 容量示例只使用给定的平均任务率和平均运行时长做单位换算，不代表真实峰值、队列时延或资源配置；部署必须用目标环境的测量校准。
- 任务完成条件、权限规则、数据保留期和发布阈值必须由具体业务与风险要求定义。官方指南不提供可直接复制的统一值。
- 未在本仓库运行任何 Agent SDK 或外部集成，正文不能作为可互操作性或生产可靠性的实测结论。
