# 第 29 章：A2A 与 MCP：互补协议边界

采购应用要读取内部采购规则、查询自己的库存，还要询问外部供应商 Agent 的报价。虽然这些操作都可能由 AI 助手发起，但通信两端并不相同：读取公司工具和资料，是应用连接工具或上下文服务；向供应商 Agent 委派报价审核，则是应用连接另一套 Agent 服务。

MCP 和 A2A 分别为这些连接约定交互合同。MCP 主要描述 Host 如何发现和使用 Server 提供的 Tools、Resources 和 Prompts；A2A 描述 Client 怎样与远端 Agent 交换消息、跟踪任务和接收结果。它们可以组合，也可以分别使用。[A2A 与 MCP 官方比较](https://a2a-protocol.org/v1.0.1/topics/a2a-and-mcp/)

## 29.1 连接对象与协议原语

先看通信的两端。MCP 中，Host 是管理 AI 应用的程序；Host 内的 Client 与 MCP Server 通信。Server 可以提供数据库查询 Tool、采购规则 Resource 或审查模板 Prompt。A2A 中，Client 向提供 Agent 服务的 Server 发请求；Server 后面可以是一只 Agent，也可以是一套系统。

用采购场景理解两边交换的对象：

- **MCP Tool：** 一项可以请求执行的操作，例如查询采购订单或库存。Server 描述名称和输入格式，Client 发起调用并接收结果。
- **MCP Resource：** 一份应用可以读取的上下文资料，例如采购规则或供应商目录。Host 决定怎样把它展示给用户或加入模型上下文。
- **MCP Prompt：** Server 提供的一套消息模板，例如“按公司规则检查这批证书”。Host 可以让用户发现和选择它。协议不规定具体界面。
- **A2A Agent Card：** 远端 Agent 对外说明服务身份、接口和声明能力的卡片。
- **A2A Message、Task、Part、Artifact：** Message 传一轮通信；需要跟踪的工作可以用 Task 表示；Part 装消息或结果内容；Artifact 交付 Task 的产物。

所以，不能因为两个协议都出现“工具”“任务”或“消息”这样的词，就把对象直接对应起来。MCP Tool 是 Host 到 Server 的操作接口；A2A Agent 是另一个远端服务，可能在内部组合多种工具、模型或私有系统。调用方不需要先知道对方内部用了什么，才能按公开的 A2A 合同通信。[MCP 架构概览](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture)、[MCP Server 原语](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)、[A2A 核心概念](https://a2a-protocol.org/v1.0.1/topics/key-concepts/)

## 29.2 调用合同、上下文与任务责任

当采购应用通过 MCP 查询库存时，它要发现可用的 Tool，按输入 schema 组织参数，再由 MCP Server 返回结果。Host 决定哪些工具或资料进入当前应用流程，也要处理用户确认和结果显示。MCP 本身不负责理解整笔采购的商业目的，也不替 Host 完成全部对话和业务审批。

当采购应用通过 A2A 委派供应商审核时，它发送 Message；若服务端建立了 Task，调用方还要保存任务标识、查看状态、按要求补充输入，并在完成后读取 Artifact。A2A 的 `contextId` 可以把多轮消息和多个 Task 关联起来，但并不保证对方保存了全部聊天记录。调用应用仍要决定何时委派、什么信息可以外发，以及返回结果能不能进入采购流程。[A2A Message 与 Task 语义](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/)

这里有一个容易混淆的新情况：MCP 在 `2026-07-28` 规范修订中提供了可选 Tasks 扩展。它允许支持扩展的 Server 把 `tools/call` 作为异步请求处理，先返回任务句柄，再由 Client 用 `tasks/get` 查询结果，也可用扩展操作处理执行中的输入或取消请求。截至本章核验日 `2026-12-07`，该扩展页面仍标为 Draft；Server 逐次决定是否创建扩展 Task，当前扩展支持范围是 `tools/call`。[MCP Tasks 扩展](https://tasks.extensions.modelcontextprotocol.io/specification/2026-07-28/tasks)

因此，“只要有长任务就选 A2A”并不准确。MCP Tasks 扩展和 A2A Task 都能让调用方跟踪未立即返回的工作，但它们附着的合同不同：MCP 扩展跟踪某个 MCP 请求的异步执行结果；A2A Task 是 Agent 间任务交互模型的一部分，可以关联 Message、Context、状态和 Artifact。是否使用其中一种，要看调用双方和需要共享的状态，而不是按任务持续多少秒来划线。

两种协议也都不会替应用提供完整 Runtime。应用仍需决定任务怎样路由、身份怎样传递、哪些操作需要用户批准、失败后是重试还是人工处理，以及结果由谁验收。协议定义双方能观察和交换什么，业务流程仍由实际系统负责。[MCP Tasks 扩展](https://tasks.extensions.modelcontextprotocol.io/specification/2026-07-28/tasks)、[A2A 规范](https://a2a-protocol.org/v1.0.1/specification/)

## 29.3 组合模式与各协议单独适用的情况

如果采购助手只需要读取规则、查询库存和执行固定的订单查询，Host 使用 MCP 连接这些能力可能就够了。再加 A2A 不会自动改善这些单一工具调用。

如果采购方要联系由供应商团队独立运行的 Agent，并希望它澄清需求、报告任务进展或交付报价文件，那么 A2A 提供了更合适的 Agent 间合同。供应商 Agent 内部如何访问库存或报价系统由它自己实现；上游不因为使用 A2A 就必须要求对方内部采用 MCP。

当两类边界都存在时，可以组合使用：采购助手通过 MCP 读取自己的采购规则，再通过 A2A 把询价交给供应商 Agent；供应商 Agent 可以在内部用 MCP 查自己的库存，也可以使用其他实现。A2A 与 MCP 官方指南也展示了“Agent 间用 A2A，Agent 内部连接工具用 MCP”的组合例子，但没有规定所有系统都要照此部署。[A2A 与 MCP 组合说明](https://a2a-protocol.org/v1.0.1/topics/a2a-and-mcp/)

实际选型时可以先问：需要互操作的两端是谁？Host 与工具、数据源或提示模板通信，先看 MCP；应用与独立远端 Agent 通信，先看 A2A；两类对象都要连接，就在各自边界使用相应合同。协议选择依据是参与者和所需交互，不是“Agent”标签或产品热度。

## 29.4 映射和桥接会丢失什么

系统有时会把一个 A2A Agent 的 Skill 包装成 MCP Tool，也可能把一个普通工具接口包装成 A2A 服务。技术上可以编写适配器，但两个协议没有提供完整的通用转换规则。适配时要逐项确认哪些信息保留、哪些需要另行约定。

- **把 Skill 包成 Tool：** Tool 需要明确的输入参数和调用结果。若远端 Agent 原本会多轮询问、返回 Task 状态或给出多个 Artifact，包装成一次 `tools/call` 时，适配层必须说明如何保存任务 ID、怎样让用户补充信息、怎样传回结果。若只返回一段最终文本，调用方就看不到原来的进度和内容类型。
- **把 Tool 包成 Agent：** 一个简单的库存查询可以被 Agent 服务包装，但外面加上 Agent Card 并不会自动让它具备规划、多轮任务或交付物管理。需要这些行为时，适配服务还得真正实现对应状态和业务流程。
- **身份和错误转换：** A2A Client 的调用身份、MCP Host 的用户身份和下游系统账号可能不是同一个主体。适配器要明确凭据代表谁、按哪个身份授权；也要区分参数错误、权限拒绝、远端拒绝任务和下游失败，避免把不同情况都压成“调用失败”。
- **结果和产物转换：** A2A Artifact 可以由多个 Part 构成并关联某个 Task；MCP Tool 返回自己的结果内容。若转换时把文件、结构化数据和说明文字拼成一个字符串，Artifact ID、内容类型或分块关系就可能丢失。

两份规范分别定义 MCP 和 A2A 的对象与操作，没有定义跨协议的完整字段和状态一一映射。因此，上述语义保留责任是根据两套协议合同差异得出的工程结论：桥接层应把自己保存的状态、用户输入方式、身份传递、错误分类和结果结构写清楚，并用代表性调用验证。若上层仍需要 A2A 的 Task、Message 或 Artifact 语义，就不应悄悄把它们丢掉。[A2A 数据模型](https://a2a-protocol.org/v1.0.1/specification/)、[MCP Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)

## 29.5 与 Function Calling 及本册其他章节的关系

Function Calling 描述模型 API 与调用它的应用之间的往返：应用提供函数定义，模型可能返回带参数的函数调用请求；真正执行函数的是应用代码，之后应用把执行结果交回模型。Function Calling 本身并不自动建立模型与远端服务之间的 A2A 或 MCP 连接。[OpenAI Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)

同一个采购助手可以把几层调用串起来：模型提出“查询库存”的函数调用，应用选择通过 MCP 调用库存 Server；如果用户要求向外部 Agent 询价，应用使用 A2A 发送任务。模型/API 的函数请求、MCP 的 Host—Server 交互和 A2A 的 Client—Agent 交互是不同合同边界，各自需要自己的身份、参数、错误处理和结果验证。

可以用一句话区分：“Function Calling 是模型向应用提出调用请求；MCP 是应用连接工具和上下文能力；A2A 是应用与独立 Agent 交换任务和结果。”落地时再补充两点：MCP 有自己的可选 Tasks 扩展，A2A 也可能在内部使用 MCP；如果把协议桥接起来，要明确保留哪些状态、身份、错误和 Artifact 信息。

本册[第 17 章](17-MCP解决的问题与协议边界.md)介绍 MCP 的整体边界，[第 20 章](20-MCP工具与FunctionCalling的分工.md)细讲 Tool 与 Function Calling，[第 24 章](24-MCP集成模式与部署边界.md)讨论 MCP 接入与部署，[第 25 章](25-A2A解决的问题与协议边界.md)介绍 A2A 的互操作对象。本章把这些对象放到同一张工程图上，帮助读者先判断“正在连接谁”，再选择对应的交互合同。

## 本章面试题

**Q1：MCP 与 A2A 连接对象和原语有什么不同？**
回答要点：MCP 连接 Host/Client 与工具/上下文 Server，原语是 Tool/Resource/Prompt 与消息/能力协商；A2A 连接 Agent 与 Agent，原语是 Agent Card、Message、Task、Part、Artifact 与任务生命周期。一个偏 Agent-to-tool，一个偏 Agent-to-Agent。

**Q2：调用合同、上下文与任务责任怎样分配？**
回答要点：MCP Server 负责暴露/执行能力并按请求返回结果，Host 负责模型交互/授权；A2A 服务端 Agent 承担任务执行/状态/结果，客户端负责委派/验收。上下文可在两协议中传递，但任务所有权/生命周期和最终责任不同。

**Q3：A2A 与 MCP 有哪些常见组合模式？**
回答要点：Agent 通过 MCP 使用工具/资源，再通过 A2A 与其他 Agent 委派任务；或 A2A 远端 Agent 内部用 MCP 接工具/资源。也可 Host 同时接 MCP Server 和 A2A Agent。组合时保持会话/任务 ID/身份/权限/结果验收。

**Q4：什么时候单独用 MCP 或 A2A？**
回答要点：只需调用外部工具/数据/资源、无需另一个自主 Agent 时 MCP 足够；需要跨团队/厂商 Agent 任务/异步产物时 A2A；若只是本地单文件/单 API，直接 function calling/HTTP 更简单。

**Q5：映射和桥接 A2A 与 MCP 会丢失什么？**
回答要点：MCP 工具调用通常是请求/响应/资源读取，A2A 有长期 Task/多轮/产物/异步/取消；桥接可能把长任务压成一次调用、丢状态/取消/授权上下文、把 Task 当 Tool。需保留 task/message/artifact/权限/错误语义并明确限制。

**Q6：协议桥接为什么不能自动共享身份/权限？**
回答要点：两个协议/组织的主体/令牌/audience/委托不同；把 MCP 令牌透传给 A2A 远端或反之会越权/受众错误。需按目标服务重新授权/换取 token、权限衰减和审计。

**Q7：A2A 与 Function Calling 的关系是什么？**
回答要点：Function Calling 是模型生成调用请求的 API 层；A2A 是 Agent 间任务协议。客户端 Agent 可先由模型决定委派，再生成 A2A 请求；远端任务结果回填/后续模型处理。层次不同，不能互相替代。

**Q8：为什么不能把所有 MCP 工具都包装成 A2A Agent？**
回答要点：Tool 是无状态/有状态操作，Agent 有目标/规划/任务/状态/验收；包装会引入任务调度/权限/成本/延迟，且简单工具直接调用更高效。只有当需要自主执行/多步/跨组织时才有意义。

**Q9：组合系统的状态与验收应怎样管理？**
回答要点：区分工具结果、A2A Task 状态和本地任务目标；不因远端 completed 自动验收本地任务，检查 Artifact/证据/约束/副作用。保存跨协议 ID 关联（trace/task/tool call）与错误/恢复。

**Q10：怎样评估 MCP+A2A 组合方案？**
回答要点：按场景测协议边界、工具/任务成功率、长任务/取消/重试、身份/授权/数据流、结果验收/冲突和成本；与只用 function calling/MCP/A2A 或内部 Agent 基线比较，说明协议开销与适用条件。
