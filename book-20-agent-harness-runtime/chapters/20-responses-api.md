# 第 20 章：Responses API：从消息接口到可编排的响应对象

本章沿一项代码修复任务讲 OpenAI Responses API。假设用户报告“登录后页面又跳回登录页”，代码 Agent 需要读取路由代码、运行测试，再把发现告诉用户。我们会跟着这项任务看请求怎样发出、模型怎样提出工具调用、应用怎样回传结果，以及 API 的响应状态和对话记录分别能证明什么。

读完后，你应能读懂 Response 和输出项的基本结构，走完自定义工具的往返，选择多轮上下文的保存方式，并判断流式、后台、用量和数据保留的边界。这里讲的是供应商 API 合同；通用任务状态和 workspace 设计分别见[第十七章](17-long-running-agent与checkpoint.md)、[第十八章](18-context-folding上下文折叠.md)和[第二十一章](21-persistent-workspace与状态边界.md)。OpenAI 文档会变动，涉及字段、模型资格、价格和数据政策时，以部署时的[官方 API 文档](https://developers.openai.com/api/docs/)为准。

## 20.1 从一项代码修复任务开始

应用先把用户任务和可用工具说明发给 Responses API。例如，代码 Agent 可以声明自己有一个 <code>read_file</code> 工具，参数是文件路径。模型可能先要求读取 <code>src/login.py</code>，也可能直接给出文字答复。

Responses API 把一次接口回复称作 Response。Response 不只是回答文字，它还可能包含工具调用、拒绝、结构化结果、多模态内容、状态和用量。应用要读懂这些部分，才能决定下一步怎么做。

先记住整条调用链：

1. 应用把用户任务和工具定义发给 API。
2. API 返回一个 Response；其中可能有文字，也可能有一个或多个工具调用。
3. 如果模型提出了自定义函数调用，应用检查参数和权限，再由自己的执行器实际运行它。
4. 应用把执行结果交回 API，让模型根据结果继续回答。
5. 应用检查最终 Response，并独立完成测试或其他任务验收。

OpenAI 仍支持 Chat Completions；当前迁移指南建议新集成优先考虑 Responses。迁移时不能只替换 URL 和字段名，还要适配输出结构、工具往返、对话状态和流式事件。[迁移指南](https://developers.openai.com/api/docs/guides/migrate-to-responses)

## 20.2 先看 Response 的整体状态

把 Response 想成一次接口调用的结果单。它带有响应 ID、模型、生成状态、输出项和用量。当前 API reference 列出的生成状态包括 <code>queued</code>、<code>in_progress</code>、<code>completed</code>、<code>failed</code>、<code>cancelled</code> 和 <code>incomplete</code>。前两个常见于后台请求；最终状态要结合错误和不完整原因一起看。[Create Response reference](https://developers.openai.com/api/reference/resources/responses/methods/create)

读到一个 Response，先问两件事：

1. **这次 API 生成结束了吗？** 查看外层的 <code>status</code>、<code>error</code> 和 <code>incomplete_details</code>。
2. **它返回了什么？** 查看 <code>output</code> 里的每一项，并按 <code>type</code> 处理。

不要假设 <code>output[0]</code> 一定是最终文字，也不要假设一个 Response 只含一段消息。SDK 的 <code>output_text</code> 帮助字段适合只需要显示文字的场景；遇到工具、多模态内容或推理相关项时，应用仍要检查完整输出项。

<code>status=completed</code> 只说明这一次 API Response 已完成。它不能单独证明工具已经执行、文件已经写入、测试已经通过，或用户要求的任务已经验收。代码 Agent 的宿主应用还要检查真实的执行回执和验收结果。

## 20.3 输出项告诉应用“这是什么”

<code>output</code> 是一组有类型的输出项（item）。每项表达一种内容或动作。常见类型如下：

| 输出项 | 它表示什么 | 应用要做什么 |
|---|---|---|
| <code>message</code> | 面向用户或后续处理的消息 | 检查其中的内容部分；需要文字时再决定怎样显示 |
| <code>function_call</code> | 模型要求应用执行某个自定义函数 | 校验函数名、参数、权限和业务条件；模型只是提出请求，还没有执行 |
| 托管工具项 | 请求或记录 OpenAI 托管工具的工作 | 按该工具自己的合同读取状态和结果 |
| <code>reasoning</code> | 与推理模型请求相关的状态 | 不要把它当作完整、可展示的思维过程；续接时按当前模型文档保留所需项 |
| 多模态项 | 图像、音频、文件等内容 | 按内容类型和模型能力处理，不能当普通文字拼接 |

消息自身的 <code>content</code> 也可能分成多个部分，例如普通文字或拒绝标记。若要求模型按 JSON Schema 返回结构化结果，可以使用 Structured Outputs。Schema 能约束受支持条件下的输出形状，但拒绝、不完整响应、API 错误和业务规则仍要由应用处理；字段齐全不等于内容真实或操作安全。[Structured Outputs 指南](https://developers.openai.com/api/docs/guides/structured-outputs)

## 20.4 自定义函数调用要由应用真正执行

继续看登录问题。模型请求读取 <code>src/login.py</code> 后，应用不能直接相信这个路径。它要确认工具名在允许列表中、路径仍位于授权 workspace 内，再执行读取。模型返回的参数符合 JSON Schema，也不能替代权限检查。

| 步骤 | 谁在做什么 | 应用要留下什么证据 |
|---|---|---|
| 1 | 应用发送任务和工具定义 | 请求 ID、可用工具范围 |
| 2 | API 返回 <code>function_call</code> | 工具名、参数和 <code>call_id</code> |
| 3 | 应用检查参数及权限，调用本地工具 | 策略决定、执行开始和结束记录 |
| 4 | 工具返回内容或错误 | 结果、错误类型和必要的操作回执 |
| 5 | 应用以 <code>function_call_output</code> 回传结果，并带回原 <code>call_id</code> | 工具结果与调用的关联 |
| 6 | API 根据结果生成后续 Response | 新输出项和最终生成状态 |

<code>call_id</code> 用来把工具结果对应到模型先前提出的调用。若一次 Response 包含多个调用，应用逐项验证；是否并行执行要由应用根据工具副作用和并发安全性决定。自定义函数由你的应用执行，Responses API 负责传递调用与结果。OpenAI 托管工具有自己的执行流程，不能把它们都套成“应用收到 function_call 后自行运行”。[Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)

## 20.5 流式输出是一串带名字的事件

默认情况下，应用等模型生成完后才收到整个 Response。设置 <code>stream=true</code> 后，接口会通过服务器发送事件（Server-Sent Events，SSE）逐步发送进展。客户端可以先显示生成中的文字，也可以缓冲结构化数据，等完整后再处理。[Streaming API responses 指南](https://developers.openai.com/api/docs/guides/streaming-responses)

常见事件可以这样读：

| 事件例子 | 可以做什么 | 还不能据此认定什么 |
|---|---|---|
| <code>response.created</code>、<code>response.in_progress</code> | 显示请求已开始或仍在生成 | 最终任务已经成功 |
| <code>response.output_item.added</code> | 为新输出项创建缓冲区 | 输出项已经完整 |
| <code>response.output_text.delta</code> | 逐段显示文字，或先暂存 | 当前文字一定是最终答复 |
| <code>response.function_call_arguments.delta</code> | 累积函数参数片段 | JSON 已完整，可以马上执行 |
| <code>response.output_item.done</code> | 读取完整输出项并进入下一步校验 | 自定义工具已经执行 |
| <code>response.completed</code>、<code>response.failed</code>、<code>response.incomplete</code> | 更新 API Response 的最终状态 | 外部动作已提交或任务验收已通过 |

例如，函数参数刚收到 <code>{"path":"src/</code> 时还只是半段内容。应用应等到对应调用项完整，再解析、校验和执行。流事件中的 <code>sequence_number</code> 标识事件顺序，不是数据库提交编号或工具回执。[Streaming events reference](https://developers.openai.com/api/reference/resources/responses/streaming-events)

## 20.6 多轮对话有三种常见保存方式

登录问题可能需要多轮处理：先读文件，再查测试，再总结修复。下一次请求必须带上模型需要的历史信息。应用可以从三种路线中选一种：

| 做法 | 谁保存前文 | 适合什么情况 | 需要注意什么 |
|---|---|---|---|
| 手工回放 | 应用保存并挑选要带回的输入和输出项 | 想自己裁剪历史，或需要控制保存方式 | 不能只复制最终文字；工具项和推理模型所需内容要按当前合同保留 |
| <code>previous_response_id</code> | OpenAI 按前一个 Response ID 关联上下文 | 想续接一条响应链 | 先前输入仍计入输入用量；顶层 <code>instructions</code> 不会自动延续 |
| Conversations API | OpenAI 按 Conversation ID 保存对话项 | 要跨请求、设备或工作运行保存同一段对话 | 对话状态仍不是你的任务 checkpoint、代码 workspace 或测试回执 |

若使用 <code>previous_response_id</code>，首轮 <code>input</code> 里的 developer message 会沿响应链保留；顶层 <code>instructions</code> 只作用于当前请求，下一轮需要时要重新发送。手工回放让应用能筛选上下文，但要自己保存、整理并提交所需的输出项。Conversations API 则用一个可持续使用的 ID 保存 message、工具调用和结果等对话项。[Conversation state 指南](https://developers.openai.com/api/docs/guides/conversation-state)

这三种方式管理的是模型看到的对话。任务是否完成、仓库改了哪个版本、测试是否通过、外部工单是否更新，仍要保存在应用自己的状态系统里。

## 20.7 <code>store</code> 只控制一部分数据保留

部署前要分开问三个问题：API 数据是否用于训练、滥用监测日志保留多久、功能运行需要保存哪些应用状态。它们不是同一个开关。

按当前文档，Responses Response 默认存储；设置 <code>store=false</code> 会关闭这类 Response 的常规应用状态存储。设置 <code>store=true</code> 时，响应数据至少保存 30 天，并受页面所列例外约束。滥用监测日志另有默认保留规则，符合资格的组织还可以申请 Modified Abuse Monitoring 或 Zero Data Retention。

Conversation 对象和它保存的对话项是另一类状态：官方数据表将其列为保留到删除，且当前不符合 Zero Data Retention 资格。后台处理也需要临时存储请求数据，即使设置了 <code>store=false</code> 或启用了 Zero Data Retention。默认完成窗口的临时磁盘暂存约为 10 分钟；其他后台窗口的处理条件应查当前 Data controls 文档。API 数据默认不用于训练，与服务为完成请求而暂存或保留数据，是两个不同问题。

因此，不能看到 <code>store=false</code> 就对用户承诺“平台没有保存任何数据”。敏感数据上线前，按组织和项目的实际保留配置、所用工具、文件类型与处理模式核对[Data controls 文档](https://developers.openai.com/api/docs/guides/your-data)。

## 20.8 后台响应要按异步任务处理

普通请求会等 Response 返回；耗时较长的请求可以设置 <code>background=true</code>，立即拿到 Response ID，再轮询查询或用 webhook 接收结果。拿到 ID 只表示 API 已接受请求，不表示生成完成。应用应持久化 ID，并处理排队、生成、完成、失败、不完整和取消等状态。[Background mode 指南](https://developers.openai.com/api/docs/guides/background)

当前 API 还允许用 <code>background_options.completion_window</code> 选择 <code>soonest</code>、<code>2h</code> 或 <code>8h</code> 窗口。<code>2h</code> 和 <code>8h</code> 需要后台模式、Standard processing，并且创建请求时要省略流式设置或设为 <code>false</code>；可用模型和价格会变，部署时查看当期文档。默认 <code>soonest</code> 窗口才支持创建时同时设置 <code>stream=true</code> 的后台流式。若连接中断，可用最后收到的事件序号 <code>sequence_number</code> 作为 <code>starting_after</code> 续读；创建时没有打开流式，就不能事后补开。

后台响应的取消接口只适用于后台请求。取消 Response 生成不等于撤销应用已经执行的函数、数据库写入或其他外部动作。应用要把 API 取消状态和它自己的副作用回执分别处理。后台模式即使使用 <code>store=false</code> 或 Zero Data Retention，也会为了处理请求和取回结果而临时存储数据；各完成窗口的具体条件见[Background mode](https://developers.openai.com/api/docs/guides/background)与[Data controls](https://developers.openai.com/api/docs/guides/your-data)。

## 20.9 用量和错误要放回整条任务里看

Response 的 <code>usage</code> 提供模型输入、输出和相关 token 细分。参考文档还列出可用时由托管工具上报的用量信息。应用自定义工具的服务成本、重试、数据库和人工处理则在应用自己的系统里核算；最终账单应以实际计费记录为准。使用 <code>previous_response_id</code> 也不会让链中以前的输入 token 自动免费。价格随模型和处理方式变化，查[官方 Pricing 页面](https://developers.openai.com/api/docs/pricing)，不要把旧价格写成长期规则。

失败时同时检查 HTTP/API 错误和 Response 的 <code>status</code>、<code>error</code>、<code>incomplete_details</code>。<code>incomplete</code> 表示本次输出没有完整结束，要按具体原因决定是否重试、缩短输出或请求补充；<code>failed</code> 则要进入错误恢复。不要用失败前已经出现的一段文本，覆盖最终失败状态。

反过来，即使 Response 是 <code>completed</code>，应用也要确认是否还有待执行的工具调用、工具结果是否有效、测试是否通过。接口完成只是整项工作的一个检查点。

## 20.10 从 Chat Completions 迁移时按任务核对

一次可控迁移可以先让旧、新客户端各跑一组相同任务，再逐步切流。重点是核对行为，不只是编译通过：

| 原来的做法 | Responses 中的处理 | 发布前要验证 |
|---|---|---|
| 从 <code>choices[0].message.content</code> 取文本 | 遍历 <code>response.output</code>；只要文字时可用 SDK 的 <code>output_text</code> | 拒绝、工具和多模态结果没有被丢掉 |
| 在消息中查函数调用 | 处理 <code>function_call</code> 与关联的 <code>function_call_output</code> | 参数验证、调用 ID、并行执行和工具错误 |
| 自己拼接多轮消息 | 手工回放、<code>previous_response_id</code> 或 Conversations API | 指令是否延续、历史怎么保存、token 用量如何变化 |
| 假设一次请求只返回一个最终对象 | 处理不同类型和数量的输出项 | 工具项、结构化结果和最终状态 |
| 按文本 delta 接收流 | 处理 Responses 的带类型事件 | 断流、不完整参数、终态和后台恢复 |

准备发布时，至少覆盖纯文字、拒绝、结构化输出、一个和多个工具调用、工具失败、流式中断、后台轮询或 webhook、取消和状态续接。比较完整输出项、任务验收结果、延迟、用量和错误，不要只比较两段答复像不像。[官方迁移指南](https://developers.openai.com/api/docs/guides/migrate-to-responses)

## 20.11 面试回答与动手练习

面试官问“Responses API 和 Chat Completions 有什么区别”时，可以用登录问题沿调用链回答：Responses 返回一个带状态的 Response，其中 <code>output</code> 是若干有类型的输出项；模型提出自定义函数调用后，应用仍要校验并执行，再用原 <code>call_id</code> 回传结果；流式事件和多轮状态也要按各自的合同处理。最后说清边界：<code>completed</code> 不是任务验收，<code>store=false</code> 不是数据路径全关闭，API 会话也不是代码 workspace。

再说明迁移时会怎样验证：固定同一批任务与工具权限，检查所有输出项和最终测试结果，记录延迟、用量、错误以及取消后的真实副作用。这样回答展示的是你知道系统哪一层负责什么，而不是只背字段名。

在[练习 35EO](../../配套资料/EXERCISES.md)中，沿一次 <code>read_file</code> 请求追踪模型提出调用、应用验证和执行、结果回传、最终 Response 状态；然后分别设想网络断流、后台取消和 <code>store=false</code>，写出应用还需要保存哪些状态。完成后，你应能在代码评审中指出接口结果、工具执行回执和任务验收证据各在哪里。

## 本章面试题

**Q1：Responses API 的 Response 对象整体状态包含什么？**
回答要点：response ID、状态（in_progress/completed/incomplete/failed 等）、输出 items、usage、错误/结束原因、模型/创建信息、可能的会话/前序引用等；具体字段依 API 版本。应用要按状态/items 判断，不只看文本。

**Q2：Typed output items 为什么比只取文本更有用？**
回答要点：items 区分 message、reasoning/encrypted、function call、工具输出等类型，带 ID/角色/参数/状态；应用能据此处理工具调用、状态续接和审计。字段类型/保留策略按版本核对，不能假定隐藏推理可读。

**Q3：自定义 function call 的往返生命周期是什么？**
回答要点：模型返回 function_call item（name/arguments/call_id）→应用解析/授权→自行执行真实函数→把对应 function_call_output（call_id/结果）作为输入回送→模型继续。API 不替你执行工具或确认副作用。

**Q4：流式输出的事件模型要注意什么？**
回答要点：SSE 事件有类型（response created、output item added/delta、function call args、completed/error 等），客户端要按事件类型/sequence 组装并处理断线/取消；只解析文本 delta 会漏工具/状态/错误。

**Q5：多轮对话有哪些保存方式？**
回答要点：服务端保存会话/前序响应 ID、应用保存全部 item 再回传、或无状态重建；各自影响状态续接、存储期限/隐私和兼容性。要按目标 API/模型/参数选，不把一种方式当通用语义。

**Q6：store 参数控制哪些保留，不能控制哪些？**
回答要点：store 通常控制该响应是否由服务端保存以便后续检索/续接，不等于不保存/不处理所有数据（日志、滥用监控、供应商其他政策可能仍适用），也不等于应用自己的文件/日志/缓存被删除；需查看官方数据使用/保留文档。

**Q7：后台响应（background）应怎样处理？**
回答要点：长任务可能异步返回 running/queued 状态和 response ID；应用按轮询/Webhook/流式终态处理，保存终态/错误/用量，不能把“请求已接受”当完成。需要取消/超时应按 API 合同并检查副作用。

**Q8：取消、错误、超时和重试的状态怎样映射？**
回答要点：区分 HTTP 错误、response failed/incomplete、output 截断、工具输出失败、客户端断线；重试要幂等/不重复执行工具调用，保存 previous response/请求 ID。不能把网络超时直接当模型未执行。

**Q9：怎样处理工具输出和上下文成本？**
回答要点：工具输出作为 input item 回送，可能很大/敏感；要截断/摘要/引用、控制 token/预算，保留 call_id 和来源。不要把所有工具输出无限堆历史，尤其含凭证/个人数据。

**Q10：Responses API 的状态边界是什么？**
回答要点：API 状态/历史不等于应用任务状态、workspace 文件或外部系统事实；恢复/完成还需检查工具回执、文件/diff/测试和业务状态。API 版本/模型/存储策略变化后合同需重新核对。
