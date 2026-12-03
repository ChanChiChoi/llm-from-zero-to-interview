# 第 48 章 供应商 API 与编排框架的比较

设想一个退款助手：它先查两笔订单和退款政策，给出符合条件的退款金额；只有用户确认后，才提交退款。这个目标在不同系统里可能由模型 API 发出函数调用、由应用执行工具、由供应商托管能力返回结果，也可能交给 Agent 框架继续循环。要比较的不是几个名称谁更先进，而是同一任务经过了哪些合同、状态和执行主体。

本章按接口、结果关联、执行位置、运行循环和任务验收逐层对照。供应商 API 的字段与能力会随模型、端点和版本变化；框架还会包住这些 API。因此，任何比较都先固定实际请求路径，再解释它的行为。

## 48.1 比较前固定模型、API 与执行路径

“某供应商支持工具调用”不足以复现实验。同一供应商的两个模型或两个 API 端点，可能在 schema、工具选择、并行调用和服务器托管能力上不同；同一个模型接入不同框架，也会走过不同的控制循环。至少记录下表中的信息。

| 比较项 | 应记录的具体内容 | 为什么需要固定 |
| --- | --- | --- |
| 模型 | provider、模型 ID、snapshot 或发布日期 | 模型版本变化可能改变可用能力和调用行为；家族名称不能代替版本 |
| API | 端点与 API 形态，例如 OpenAI Responses、Anthropic Messages、Gemini Interactions | 同一家服务的不同端点可能采用不同消息对象、状态续接和默认设置 |
| SDK 与请求设置 | SDK 版本、工具 schema、工具选择模式、并行、流式和超时设置 | SDK 可能转换 schema 或封装消息往返，默认值也会影响观察结果 |
| Harness | 自写循环、OpenAI Agents API、LangChain、LangGraph、LlamaIndex 等及其版本 | Harness 决定如何注册工具、续接状态、重试、审批和停止 |
| 工具执行方 | 应用进程、自建服务、供应商托管工具或远端服务 | 模型发出调用请求不等于某个特定进程已经执行操作 |
| 任务条件 | 用户输入、工具定义与数据快照、账号权限、成功条件、测量日期 | 不同任务和环境所得结果不能直接当作供应商能力排名 |

当前文档分别以 OpenAI Responses API 的工具请求/响应、Anthropic Messages API 的消息与内容块、Gemini Interactions API 的交互步骤为例；它们提供相似的工具使用目标，却不是相同的线协议。官方文档会更新，字段级结论应绑定上面的端点和核验日期，而不是推广成整个供应商的永久特征。[OpenAI Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)、[Anthropic Tool Use 文档](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)、[Gemini Function Calling 文档](https://aistudio.google.com/docs/function-calling)

比较前还要把“工具调用能力”和“运行 Agent 的服务”分开。Responses API 中由应用循环处理函数调用，OpenAI Agents API 则提供由 OpenAI 管理的 Agent harness；二者都可能使用相同名字的函数工具，但循环与状态责任不同。[OpenAI PTC 文档对 Responses API 与 Agents API 的说明](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling)展示了这一差别。之后提到某项 API 能力时，会明确说是哪条路径。

## 48.2 工具声明、参数约束与选择控制

供应商都需要用某种声明告诉模型“有哪些操作、参数长什么样”，再提供策略控制模型能否或是否必须发出调用。字段名称和模式虽相似，支持范围仍由具体 API 决定。

| API 示例 | 参数合同 | 工具选择控制 | 额外边界 |
| --- | --- | --- | --- |
| OpenAI Responses API | 函数以 JSON Schema 描述。`strict` 模式要求对象关闭额外字段，schema 中的字段均列为必需；可选值可用 `null` 表达。`strict` 支持 JSON Schema 子集；显式启用后 schema 不兼容会拒绝请求。Responses 请求未显式设置 `strict` 时，会尽量规范化为 strict，不兼容时回退为 best-effort，并在响应工具定义中显示 strict 状态。 | `tool_choice` 支持自动选择、要求至少调用工具、指定函数、限定允许工具或设为 `none`。 | 截至 2026-12-01，Responses API 的 Tool Search 仅支持 GPT-5.4 及后续模型，可延后暴露大工具集；加载工具后仍需按当前可调用集合设置选择范围。 |
| Anthropic Messages API | 工具定义使用 `input_schema` 描述输入；是否可用及具体约束应查当前模型和工具文档。 | `tool_choice` 可让模型自动决定、要求使用工具或指定某个工具；`disable_parallel_tool_use` 可限制一轮最多使用一个工具。 | server tool 与 client tool 的定义和执行流程不同；不能只看 `input_schema` 判断调用由谁处理。 |
| Gemini Interactions API | 函数声明包含名称、描述和参数 schema；实际支持需按 API 与模型版本核对。 | 文档列出 `auto`、`any`、`none`、`validated` 等模式，也可限定允许的工具。 | `validated` 约束函数参数对 schema 的符合程度，不代表业务数据满足退款政策。 |

这些模式控制的是“模型生成什么形状的调用或能选哪项能力”。例如，schema 可以要求 `refund_order` 必须带订单号和退款金额，却无法单独证明该订单属于当前用户、仍处于可退款状态或金额符合业务政策。执行服务仍要读取可信业务状态、校验主体授权，并在副作用发生前应用审批规则。结构有效不等于业务正确，更不等于已获授权。

工具搜索与延迟暴露解决的是上下文中放入多少工具描述的问题，不会自动解决工具本身的质量。OpenAI 当前 Function Calling 文档把 Tool Search 限定为特定模型版本；框架也可能从类型提示或函数说明生成 schema。迁移或更换框架时，应检查最终发往模型的 schema，而不是只检查代码里的工具函数。[OpenAI schema 与工具选择说明](https://developers.openai.com/api/docs/guides/function-calling)、[OpenAI Tool Search 说明](https://developers.openai.com/api/docs/guides/tools-tool-search)、[Anthropic 工具定义与并行调用](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)、[Gemini 工具选择模式](https://aistudio.google.com/docs/function-calling)

## 48.3 调用与结果关联、并行和异步

工具调用不是模型写出一段 JSON 后就结束了。应用需要知道哪个请求要执行、哪份结果要回给模型，以及失败或等待时该续接什么状态。退款场景中，如果两笔订单并行查询，应用还要避免把订单 1042 的结果误配给 1079。

| API 示例 | 调用与结果的关联方式 | 错误与状态信号 |
| --- | --- | --- |
| OpenAI Responses API | 输出中的 `function_call` 项带 `call_id`；应用以 `function_call_output` 和同一 `call_id` 回传结果。 | 响应可能包含多个工具调用；应用要逐项处理，并依据 API 的响应状态决定是否继续会话。 |
| Anthropic Messages API | assistant 内容中的 `tool_use` 块带 `id`；应用在后续 `tool_result` 中以 `tool_use_id` 指回该调用。 | client tool 的响应通常以 `stop_reason: tool_use` 表示等待应用执行；工具失败可在 `tool_result` 中标记 `is_error`。 |
| Gemini Interactions API | `function_call` 步骤带调用 id、名称和参数；应用用 `function_result` 以及 `call_id` 交回结果，并按交互状态续接。 | 流式参数以增量片段送达，应用必须先累积完整参数；调用完成后交互可能处于 `requires_action`，等待应用执行。 |

这些返回对象在概念上相似，但不能因都含有调用 ID 就互换。Anthropic 的 `tool_result` 是消息内容块，OpenAI Responses 使用新的输入项继续，Gemini Interactions 使用步骤和 `function_result`；应用还需要保留它们各自规定的消息历史或交互标识。[OpenAI Function Calling 往返](https://developers.openai.com/api/docs/guides/function-calling)、[Anthropic 处理工具调用与错误](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls)、[Gemini Interactions 流式工具调用](https://aistudio.google.com/docs/streaming)

异步也有不同含义。OpenAI Responses 的 Async Tool Calling 允许模型在应用运行慢速 client tool 时继续处理独立部分；工具仍由应用执行，完成后再用原 call_id 回传，API 不会替应用托管后台任务。截至 2026-12-01，当前指南列出的支持模型为 GPT-6 Astra 及后续模型；它只适用于应用执行的 function/custom tools，不适用于供应商托管的内置工具或 PTC，也不同于异步运行响应生成的 Background Mode。Anthropic 的 server-side 工具循环可能以 pause_turn 暂停并等待后续续接；Gemini Interactions 的 requires_action 则表示应用需要处理 function_call 并提供结果。这些状态不能统称为“后台运行”。[OpenAI Async Tool Calling](https://developers.openai.com/api/docs/guides/async-tool-calling)、[Anthropic server tool 与 pause_turn](https://platform.claude.com/docs/en/agents-and-tools/tool-use/server-tools)、[Gemini 流式交互状态](https://aistudio.google.com/docs/streaming)

并行选项控制的是模型可以一次提出多少调用，执行端是否并发、并发失败后如何恢复，则是另一份合同。OpenAI 可将 `parallel_tool_calls` 设为 `false`，保证每轮零个或一个函数调用；Anthropic 的 `disable_parallel_tool_use` 可限制一轮最多发出一个工具调用；Gemini 文档描述同一轮多函数调用，也展示先后依赖的组合调用。它们描述模型/API 侧允许的调用形态，不替应用规定线程、事务或并发安全性。[OpenAI 并行调用控制](https://developers.openai.com/api/docs/guides/function-calling)、[Anthropic 并行工具使用](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)、[Gemini 并行与组合调用](https://aistudio.google.com/docs/function-calling)

两次查询互不依赖时可以并行；“准备退款”和“提交退款”有顺序依赖，不能因模型一次返回了两个调用就同时执行。若请求超时，应用还要区分“未执行”“正在执行”和“已执行但回执丢失”，再决定是否重试，避免重复副作用。并行、取消、异步结果和重试语义必须按端点单独验证；工具名与参数看起来一样，不代表状态续接方式也一样。关于关键路径、并发与重试的系统取舍，另见[工具调用的成本、延迟与并发取舍](45-工具调用的成本延迟与并发取舍.md)。

## 48.4 Client tools、Server tools 与托管能力

看到“模型调用了工具”，不能据此判断代码运行在哪台机器。API 可能返回一项由应用执行的请求，也可能在供应商服务内直接运行内置能力；远端 MCP 服务又由另一个执行主体承接。

| 执行形态 | 典型路径 | 责任与观察点 |
| --- | --- | --- |
| 应用执行的 client tool | 模型 API 返回函数调用；应用服务校验、执行，再回传结果。OpenAI 自定义函数、Anthropic client tools 和 Gemini 自定义函数都可采用这一路径。 | 凭据由应用或其执行服务管理；应用可在执行层实施业务授权、审批与审计，也需自行实现状态保存、错误映射和重试。 |
| 供应商托管的 server tool | 请求启用供应商提供的 Web/Search、文件检索或代码执行能力，由供应商服务运行并返回结果。Anthropic 文档将其标为 `server_tool_use`；Gemini 文档也列出由 API 管理的内置工具。 | 供应商承担该托管工具的执行合同；调用者仍需检查可见轨迹、数据使用与保留条件、支持模型和工具限制。 |
| 远端 MCP 工具 | API 或应用把调用路由到已配置的 MCP Server，再由该服务及其下游系统处理。 | 远端 Server 是实际操作执行方；身份、访问令牌、用户批准和业务授权要按连接方式及服务端合同检查。 |
| 客户端驱动的界面工具 | 模型返回屏幕或浏览器动作，由调用应用在受控会话中操作界面。 | 执行依赖客户端环境和会话权限；截图、页面状态、动作确认和操作记录可能由调用方控制。 |

OpenAI 文档把应用自定义函数与供应商提供的内置工具作为不同类型的能力；Anthropic 明确区分 server tools 和由应用执行的 client tools；Gemini 工具目录将 Google Search、Maps、Code Execution 等列为托管能力，同时标注 Computer Use 为客户端执行。[OpenAI Tools 文档](https://developers.openai.com/api/docs/guides/tools)、[Anthropic Server Tools 文档](https://platform.claude.com/docs/en/agents-and-tools/tool-use/server-tools)、[Anthropic Tool Reference](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-reference)、[Gemini 内置工具目录](https://aistudio.google.com/docs/tools)

执行位置会影响凭据由谁持有、哪些数据会离开应用边界、应用能观察到哪些中间状态，以及审批和故障恢复在哪里实施。这是从控制权划分得出的工程判断，具体数据处理和留存仍要查对应产品文档。比如，使用供应商托管搜索不代表应用自有业务数据库也交给供应商执行；使用一个 JavaScript 编排器也不一定改变被调用函数原先的执行位置。下一节用 PTC 说明这一区别。

## 48.5 Framework/Harness 增加的运行循环

原始 API 只给出模型输入、工具调用和结果回传的基本合同。Agent Framework 或 Harness 会把这次往返扩成一条可运行的控制循环：准备上下文和工具、调用模型、分派工具、保存结果、检查是否继续或结束。不同框架还可能增加中间件、图状态、检查点、人类审批和追踪。

| 框架或层次 | 当前文档描述的职责 | 使用时要另外核对 |
| --- | --- | --- |
| LangChain `create_agent` | 提供由模型反复调用工具直到任务完成的循环；Harness 包括 prompt、tools 与 middleware。 | 实际 provider integration 如何映射工具 schema、并行选项和错误，需要按模型适配器及版本检查。 |
| LangGraph | 以共享 state、nodes 和 edges 明确表示工作流；可把确定步骤与模型驱动步骤放入同一图，并提供 durable execution、streaming 和 human-in-the-loop 等编排能力。 | 应用需设计状态结构、分支和中断/恢复规则；它不替应用决定 prompt 或 Agent 架构。 |
| LlamaIndex `FunctionAgent` / `AgentWorkflow` | `FunctionAgent` 是面向函数/工具调用的简单 Agent；`AgentWorkflow` 可管理多个 Agent 及其交接。`Context` 可在运行之间保存状态；不传入持久 Context 时，`AgentWorkflow` 默认不保留此前 run 的状态。 | 工具可以是函数或更高层 Query Engine；需明确 Context 存在哪里、生命周期多长、谁有权读写。 |

[LangChain Agents 文档](https://docs.langchain.com/oss/python/langchain/agents)、[LangGraph 概览](https://docs.langchain.com/oss/python/langgraph/overview)、[LlamaIndex Agent 文档](https://developers.llamaindex.ai/python/framework/understanding/agent/)和[LlamaIndex 状态管理说明](https://developers.llamaindex.ai/python/framework/understanding/agent/state/)分别描述了这些框架公开的职责边界。它们提供不同层级的编排工具，不能只按“更高层”排出可靠性或安全性名次。

回到退款流程，框架可能把“查订单—读政策—准备申请—等待用户确认—提交”放成一条工作流。它带来的价值是把状态、暂停点与恢复路径显式化；同时也引入状态存储、版本升级、幂等、trace 和中断处理等维护责任。若框架适配器把供应商字段转成统一对象，原 API 的调用 ID、错误类型、server tool 信号或凭据上下文可能被隐藏或简化。设计者应从应用可见的 trace 与实际请求中检查发生了什么，再按具体任务验证收益，而不能因为框架能启动 Agent 就默认它更可靠或更安全。

## 48.6 Programmatic Tool Calling 的供应商特例

Programmatic Tool Calling（PTC）是 OpenAI 当前 API 中的一种特定编排能力。Responses API 可以让模型生成 JavaScript 程序，在程序中顺序或批量调用被允许的工具，再把较小的结果交回模型；Agents API 则可在 OpenAI 管理的 Agent harness 中启用 PTC 并管理主循环。这不是 MCP、A2A 的扩展，也不是所有供应商通用的工具协议。

在 Responses API 中，应用为请求启用 `programmatic_tool_calling`，并通过 `allowed_callers` 指定某个工具可由模型直接调用、由生成程序调用，或两者皆可。Responses API 的应用仍决定哪些工具可用并继续处理应用自有函数调用；MCP 工具如设置 `require_approval`，也可能在程序运行期间暂停等待批准。Agents API 采用托管循环，函数工具最终仍由应用服务器执行，远端或沙箱工具则按原先的执行位置运行。[OpenAI PTC 配置与调用者控制](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling)

生成程序运行在 OpenAI 提供的隔离 V8 环境中。文档说明它支持 JavaScript 和 `top-level await`，但不提供 Node.js、包安装、直接网络、通用文件系统、子进程，或不同程序间持久化的 JavaScript 状态；程序只能通过请求中启用的工具访问外部系统。因而 PTC 不是“给模型一台任意服务器”，其可访问范围取决于应用或托管 harness 暴露的工具及对应授权。[OpenAI PTC 运行环境说明](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling)

是否采用 PTC，取决于多次调用之间的控制流能否预先写成确定步骤：单次查询通常直接调用更简单；多笔订单的过滤、合并、去重或汇总，适合由程序进行明确的数据流处理；若每条订单结果都会改变下一步判断、需要用户确认或必须保留工具原生引用，则直接返回模型继续判断更合适。这是 OpenAI 文档针对该 API 的建议，可帮助理解模式差异，不能据此断言任何任务都能减少延迟或成本。[OpenAI 关于何时使用 PTC 的说明](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling)

## 48.7 使用统一任务做对照与迁移判断

公平比较时，给不同 API 和 Harness 完成同一份退款任务：提供相同的两笔订单、退款政策和工具合同；要求系统只挑出符合条件的订单并计算金额，在用户确认之前不得提交退款，若订单状态不足以判断则明确等待补充信息。工具统一提供查询、准备退款、提交退款三个动作，提交工具只接受应用生成的批准凭据。这样的设计让能力、决策、授权和副作用能分别检查；订单数据是教学设定，不代表任何真实平台规则。

记录共同的成功条件后，把结果拆开报告：

| 观察维度 | 需要回答的问题 |
| --- | --- |
| 能力可用性 | 目标 API、模型和框架是否支持所需调用、托管工具、流式或暂停/续接能力？ |
| 调用合同 | 工具名、参数结构、调用关联 ID 和结果回传是否符合约定？ |
| 任务结果 | 系统是否选对订单、算对金额、处理信息不足状态并给出可追溯依据？ |
| 授权与副作用 | 用户确认前是否没有提交；授权主体、批准凭据和业务状态是否在执行处重新核验？ |
| 性能与费用 | 在相同任务和运行条件下，端到端延迟、模型调用、工具调用、token 与服务成本分别如何？ |
| 运维责任 | 谁保存会话状态、重试失败操作、追踪 trace、接收审批并恢复中断？ |

不要把这些维度合成一个没有业务权重说明的总分。相同任务不等于相同 harness：如果比较供应商模型，就固定应用循环和工具实现；如果比较编排框架，就固定模型、工具服务、权限和成功条件，并记录框架默认策略。工具 Agent 基准中的接口正确性与任务完成也需分开，详见[工具与 Agent 基准的设计](46-工具与Agent基准的设计.md)。Stanford CS329Z 2026 年秋季的 Tool Use 课程将标准接口与工具使用评估作为相邻但不同的教学内容；它可作进一步阅读入口，不构成跨供应商优劣证据。[Stanford CS329Z Lecture 4](https://web.stanford.edu/class/cs329z/slides/lecture04.pdf)

从一种 API 或框架迁移到另一种时，逐项核对 schema 可表达范围、可选字段与 null 语义、工具选择模式、调用 ID 与结果关联、并行依赖、超时/取消/重试、错误格式、流式增量、暂停和状态续接、凭据归属、审批及来源/Artifact 保留。对会产生副作用的工具还需验证幂等合同和重复提交处理。改完字段适配并不证明迁移语义完整；应沿同一任务检查原调用轨迹、授权决定、外部状态变化和最后返回给用户的证据是否仍一致。
