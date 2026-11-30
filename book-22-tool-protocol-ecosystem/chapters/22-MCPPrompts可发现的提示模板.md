# 第 22 章 MCP Prompts：可发现的提示模板

设想一个支持团队反复处理“整理某个服务在一段时间内的故障信息”任务。服务端可以提供一份带参数的消息模板，让用户从 Host 的命令菜单中选用；需要查询实时指标时，模型再提出工具调用，由 Host 和工具服务完成。理解这两个动作的分界，就能看清 MCP Prompt 是什么：它交换的是结构化消息模板，不是一个会自行运行的工作流。

本章按 MCP `2026-07-28` 规范说明 Prompt 的发现与取回、用户如何控制是否使用、参数补全和额外输入往返，以及它与 Tool、应用 Workflow、Agent Skills 的边界。

## 22.1 Prompt 定义与结构化消息

MCP Server 可以在 `server/discover` 中声明自己提供 Prompts。Host 通过 `prompts/list` 获取当前可用的 Prompt 清单，再以 `prompts/get` 按名称取回某一个 Prompt，并提交它所需的参数。列表描述可以包括名称、给用户看的标题和说明、图标以及参数列表；参数列表让 Host 知道应该向用户收集哪些值。列表支持分页和缓存提示，也可能因当前请求携带的授权不同而不同，所以它描述的是这个请求可见的 Prompt，而不必是全局统一的目录。[MCP Prompts 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts)

以“整理服务故障摘要”为例，清单可以提供 `incident-summary`，并声明需要 `service` 和 `time_range` 两个必填参数。用户选择它并填写“支付服务”和“最近一小时”后，Host 请求 `prompts/get`。Server 返回一组按顺序排列的消息，例如一条 `user` 消息：“总结支付服务最近一小时的故障；如果需要实时指标，请查询对应服务和时间范围。” 到这里，MCP 交付的是消息内容；是否把它加入当前对话、怎样呈现给模型，由 Host 决定。

Prompt 消息的 `role` 只有 `user` 和 `assistant`，内容可以是文本、图片、音频、资源链接或嵌入在消息中的资源；`resource` 内容块可以直接把资源内容带进消息，`resource_link` 则只提供地址，Host 是否以及如何另外读取由 Client 决定。多条消息可以共同构成一个模板，但协议没有 `system` 或 `developer` 角色；即使返回一条 `assistant` 消息，也不能据此把它当成可覆盖 Host 策略的高优先级系统指令。参数声明也不同于函数调用的 JSON Schema：MCP 参数项说明名称、可选描述和是否必填，实际提交的参数值是字符串。若某个值需要符合日期、枚举或数值格式，应由描述和应用自己的校验逻辑说明、检查，不能假设协议提供了类型约束。它也不是模型 API Function Calling 的调用合同，二者的映射见[第 20 章](20-MCP工具与FunctionCalling的分工.md)。[MCP Server concepts](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/docs/docs/2026-07-28/learn/server-concepts.mdx)

由此可把一次使用分成四步：Server 发布 Prompt 定义；Host 显示并收集参数；Host 用 `prompts/get` 取得消息；Host 决定如何将消息交给模型。最后一步不是 MCP 对界面或模型 API 的统一规定，Host 可以按自己的产品行为处理消息内容。

## 22.2 用户控制与模板内容

规范所说的 **user-controlled**，是指用户决定何时使用某个 Prompt，不是指用户编写了它。Prompt 内容由 Server 提供；Host 可以把它显示为斜杠命令、菜单项、按钮，或采用其他界面。MCP 不强制某一种交互方式。Server 若在 `prompts` 能力中声明 `listChanged`，清单变化时，规范建议它向已通过 `subscriptions/listen` 的 `promptsListChanged` filter 订阅的 Client 发送 `notifications/prompts/list_changed`。该通知只提示重新获取清单，不代替用户选择或通过 `prompts/get` 取得内容。[MCP Prompts 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/prompts)；[MCP Subscriptions 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/subscriptions)

用户主动选择可以让调用意图更清楚，却不能证明模板安全、准确或可信。用户点选“整理故障摘要”，只表示选择了这份任务模板；若模板内容要求读取生产指标，实际查询仍应由另一个工具接口完成，并按应用与服务的授权规则检查。Prompt 不能授予指标访问权，也不能让 Host 跳过自己的策略。反过来，Prompt 中即使写了“调用 `query_metrics`”，那仍是发给模型的内容，不是一次已经发生的 `tools/call`。

这一区分也说明为什么 Prompt 的“用户可控”不能简化成“用户完全控制了最终指令”。Server 可能提供不准确或不合适的内容；Host 负责决定是否呈现、如何与现有对话组合，以及哪些内容可以提交给模型。用户选择是交互上的控制点，不是对来源、权限或后续动作的安全背书。

## 22.3 参数、补全和提示内容的边界

Prompt 参数用于把可变化的信息填入模板，例如服务名称、时间范围或输出语言。它们描述本次 `prompts/get` 要求的输入，不代表模型已经判断任务需要什么，也不代表完整对话历史或长期记忆。若参数 `time_range` 需要使用 ISO 时间戳，协议的字符串值本身不会验证格式；Server 或 Host 需要按自己的业务约定检查。

MCP 的 Completion 是面向参数输入的候选补全。Host 可以发送 `completion/complete`，告知目标 Prompt、正在补全的参数名称、用户已输入的部分字符串，并可附上其他已填写参数作为上下文。Server 返回候选值，Host 可以用适合自己的界面展示。比如填写服务名 `pay` 时，Server 可建议 `payments-api`。这只是帮助用户填写的候选列表，不等同于参数的类型 schema、权限检查或动作授权；某个候选出现在列表里，也不证明用户有权访问对应数据。[MCP Completion 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/utilities/completion)

Completion 与 `prompts/get` 的多轮输入请求解决的是不同问题：

| 机制 | 何时使用 | Host 与 Server 交换什么 | 它不表示什么 |
| --- | --- | --- | --- |
| Prompt 参数 | 用户开始一次 Prompt 请求时 | `prompts/get` 的参数名和值；当前协议中值为字符串 | 函数式 JSON Schema 或模型已经理解参数语义 |
| Completion | 用户正在填写某个参数时 | 部分输入、参数名、可选的其他已填写参数；Server 返回候选值 | 必须选择的白名单、输入校验或授权结果 |
| MRTR 额外输入 | Server 发现完成 `prompts/get` 还缺少输入时 | `input_required` 响应、客户端收集的 `inputResponses`，以及可选的原样 `requestState` | 自动补全、模型推理或长期工作流状态 |

在 `2026-07-28` 规范中，`prompts/get` 可以通过 Multi Round-Trip Requests（MRTR）返回 `InputRequiredResult`。Host 收集该请求所需的信息后重试原操作，使用新的 JSON-RPC 请求 ID，并按规范回送 `inputResponses` 和服务器给出的不透明 `requestState`。额外信息可以来自用户或客户端可用的其他来源；`requestState` 只由 Server 理解，Client 不应解析或改写。MRTR 让一次 Prompt 请求可以往返补充信息，但没有定义跨任务的流程编排、对话持久化或通用工作流引擎。[MCP MRTR 规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr)

三种机制对应三个不同阶段：参数提供本次请求的初始值，Completion 帮助填写字段，MRTR 处理 Server 在请求过程中发现的额外输入；它们都不替代模型随后对消息的理解与推理。MCP Prompt 也不因此成为工具参数合同、完整会话状态或可安装的能力包。

## 22.4 与 Tool、Workflow 和 Skill 的比较

可以沿“谁发起、交付什么、谁执行副作用”三个问题来区分这些对象：

| 对象 | 常见发起方式 | 主要交付 | 外部动作由谁执行 |
| --- | --- | --- | --- |
| MCP Prompt | 用户在 Host 中选择，再由 Host 请求 `prompts/get` | 一条或多条结构化消息 | Prompt 不执行；后续动作由工具或应用完成 |
| MCP Tool | 常见 Agent 循环中，模型提出调用意图，再由 Host 转发 `tools/call` | Server 执行后的结果或错误 | MCP Server 执行业务操作；Host 和服务按各自边界处理策略与授权 |
| 应用 Workflow | 用户、事件或应用逻辑启动 | 多个步骤、判断和状态组成的流程 | 应用或 Runtime 协调实际操作 |
| Agent Skill | 由具体 Host 按其发现和触发机制加载 | 可复用任务指引及可选的脚本、引用资料和资源 | Host 决定加载和运行条件；需要的实际操作仍依赖可用工具或执行环境 |

因此，同一件事可以由多个对象配合完成：用户先选“整理故障摘要”Prompt；返回的消息指导模型检查时间范围；模型提出 `query_metrics` 调用；Host 转发给有权限的 Server；最后应用把工具结果和对话交给模型生成摘要。课程中的 MCP 示例也用这种方式追踪了“用户选择 Prompt—Host 取回消息—模型提出工具调用—Host 转发并回填结果”，并分别标出了 Prompt 与 Tool 的控制者。[University of Maryland CMSC389A MCP notes](https://www.cs.umd.edu/class/fall2026/cmsc389A/MCP.html)

若要让固定的多步流程严格按顺序运行、保存业务状态、重试失败步骤或处理中断，应由应用 Workflow 或 Agent Runtime 负责。Prompt 可以作为人选择的入口，也可以提供模型可见的工作指引；它本身不保证步骤执行、不保存跨请求状态，也不负责确认工具是否可用。

Agent Skill 则需要按具体格式或产品理解。以开放的 Agent Skills 格式为例，它将 `SKILL.md` 指引放在一个目录中，并可带上 `scripts/`、`references/`、`assets/` 等支持文件；它描述怎样完成重复任务，加载和执行方式由 Host 决定。这样的目录包与 MCP `prompts/get` 返回的消息列表不是同一种协议对象。产品也可能把 Prompt、Skill、Workflow 等名称用于不同功能，比较时要查清具体格式、触发机制和执行主体。[Agent Skills specification](https://agentskills.io/specification)

一句话概括：MCP Prompt 让 Server 能发布由用户选择、可带参数的消息模板；它可以与资源和工具配合，却不等于工具调用、工作流执行或 Skill 包。
