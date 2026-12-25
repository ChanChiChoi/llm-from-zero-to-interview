# 第 24 章：Claude Sonnet 5.5 工具回合中的状态续接与拒答处理

本章用 Claude Messages API 的 `claude-sonnet-5-5` 作为例子，解决一个写代码的 Agent 经常遇到的问题：模型刚调用完工具，服务断开了；恢复后，应用怎样接着对话，又怎样确认文件确实改了、测试确实跑了？本章的接口规则按 Anthropic 当前公开文档核对，日期为 2026-12-07；其他云平台和后续版本要按各自的接口合同检查。

假设工单 742 要修复一个日期解析问题、运行测试，但不允许提交代码。Agent 运行时会同时处理几种不同的记录：模型对话、工具执行回执和代码工作区。它们不能互相代替。

| 时点 | 发生的事 | 后续排查要看什么 |
| --- | --- | --- |
| 开始 | 宿主把工单、工具说明和工作区版本 `r17` 发给模型 | 本轮请求到底包含了哪些指令和工具 |
| 读取 | 模型返回 `tool_use`，要求读取文件；宿主检查权限，在 `r17` 上读取后返回配对的 `tool_result` | 工具调用 ID、实际读取的文件和工作区版本 |
| 修改 | 模型提出补丁；宿主检查补丁范围，再写入并形成版本 `r18` | 实际写入的补丁、执行时间和结果 |
| 测试 | 宿主在 `r18` 上运行测试并保存结果，没有提交 | 命令、退出状态和被测试的版本 |
| 中断后恢复 | 用户又改了代码，工作区成为 `r19` | 重新检查 `r19`，不能拿 `r18` 的测试结果验收 `r19` |

这个过程先记住两条：模型提出工具调用，不等于工具已经执行；对话记录还在，也不等于文件仍是原来的版本。只有宿主的实际执行记录和当前工作区检查，才能回答工单是否完成。

断线后的恢复还会遇到跨轮次任务的 checkpoint，见[第 17 章](17-long-running-agent与checkpoint.md)；代码工作区与对话历史如何分开管理，见[第 21 章](21-persistent-workspace与状态边界.md)。

## 24.1 一次工具调用里，模型和宿主各做什么

模型不会直接替应用运行自定义工具。它返回一个结构化的 `tool_use`，表示“我想调用这个工具，并使用这些参数”。宿主程序收到后，才负责检查权限、执行操作，再把结果用对应的 `tool_result` 发回模型。Anthropic 提供的 server tools 是另一种情况，由 Anthropic 在自己的服务端运行；不要把两种执行位置混为一谈。[Anthropic 的工具调用说明](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)列出了完整的来回过程。

```text
模型返回：tool_use(id="调用-17", name="read_file", input=...)
宿主检查权限，并实际读取文件
宿主返回：tool_result(tool_use_id="调用-17", content=...)
模型收到结果后继续回答或提出下一次工具调用
```

上面是流程示意，不是完整 API JSON。关键在于 `tool_use.id` 和 `tool_result.tool_use_id` 必须对应同一次调用。宿主还要另外记录实际执行的对象和结果。模型生成了 `run_tests`，不能证明测试已运行；只有执行器的回执才说明命令、版本和退出状态。

以工单 742 为例，宿主可以把一次写操作记录成：工单号、工具调用 ID、目标仓库、权限检查结果、补丁摘要、工作区版本、执行结果。测试回执也要写明测试运行在哪个版本上。这样断线重试时，宿主可以查清补丁是否已经写入，避免只凭模型的上一条消息重复执行。

工具定义与调用注册可参见[第 4 章](04-工具系统与tool-registry.md)，宿主如何核对权限与隔离危险操作见[第 8 章](08-权限模型与安全沙箱.md)。

## 24.2 续接时保留接口返回的消息块

Sonnet 5.5 的一条 assistant 消息可能由不同类型的内容块组成，例如 `thinking`、`redacted_thinking`、`tool_use` 和 `text`。收到工具调用后，宿主把这一轮的 assistant 内容块按 API 返回的顺序保存；工具执行结束后，在对话末尾追加对应的 `tool_result`，再发起下一次请求。续接时不能只拿屏幕上显示的文字，自己拼出一条新的 assistant 消息。

初学时可以把这些内容块看成协议消息的一部分：界面为了易读可以只显示部分文字，程序保存和续接时仍要按 API 的要求处理完整内容块。某些 thinking block 默认没有可显示的正文，`redacted_thinking` 也不会提供可读推理；这不表示消息损坏。Anthropic 要求工具回合中的 thinking block 按原样随 assistant 回合传回。[Sonnet 5.5 迁移说明](https://platform.claude.com/docs/en/models/sonnet-5-5/whats-new-sonnet-5-5)和[保留 thinking 的说明](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking)解释了这一续接合同。

同时要保持前文稳定。前缀检查会比较 `system`、工具定义和此前所有消息。如果应用修改、插入或删除了旧消息，保存下来的 thinking block 可能不再匹配；Sonnet 5.5 对这类情况可能返回 400，也可能丢弃不匹配的 block 后继续处理。因此，普通续接应沿用原有指令、工具定义和历史，只向末尾追加消息。如果业务必须更改旧指令或工具定义，就用新的对话上下文开始，不要假定旧状态仍然有效。[前缀检查指南](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks)说明了检查范围和两种可能结果。

换模型或换账户也要重新看状态兼容性。目标模型无法读取的 thinking block 可能被 API 丢弃，而请求仍然成功；Sonnet 5.5 的这些 block 还绑定生成它的账户或关联账户。应用不要只看 HTTP 请求成功，就认为模型拿到了完整历史。日志应至少记录请求使用的模型、账户或 provider，以及是否发生模型切换。跨模型兼容表和账户范围以[官方保留状态文档](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking)为准，不要把某一组模型的兼容性推广到所有云平台。

thinking block 是续接对话用的接口状态，不是代码仓库快照，也不是工具执行回执。即使这类 block 完整回传，宿主仍要查询当前文件和测试结果；不能从模型的消息推断一次写操作是否生效。

当长任务需要裁剪或压缩上下文时，接口消息块还要服从全局上下文管理策略，见[第 18 章](18-context-folding上下文折叠.md)。

## 24.3 Sonnet 5.5 的 thinking 设置和工具选择

如果应用升级后仍发送 `thinking: {"type": "disabled"}`，Sonnet 5.5 会返回 400。若需求是“不在第一次工具调用之前先做一段 upfront thinking”，应使用 `thinking: {"type": "between_tools"}`。该模式接受 `low`、`medium` 和 `high` effort；`xhigh` 或 `max` 与它一起使用会返回 400。它也不接受额外的 `display`、`budget_tokens` 或 `block_binding` 字段。若确实要用 `xhigh` 或 `max`，应改用 adaptive thinking，而不是继续叠加 `between_tools`。这些条件见[Sonnet 5.5 接口变更说明](https://platform.claude.com/docs/en/models/sonnet-5-5/whats-new-sonnet-5-5)。

`between_tools` 只改变工具调用前的 thinking 行为，不表示工具之间不会再有进度消息。模型仍可能通过 `thinking` block 返回工具间更新；客户端如果只显示 `text` block，长任务的界面可能看起来像停住了。界面可以把进度摘要展示给用户，协议续接仍应保存 API 返回的完整 assistant 内容块。

还有一个容易在迁移时踩到的限制：Sonnet 5.5 不支持强制指定某一个工具，也不支持 `tool_choice` 的 `any` 模式，这些设置会返回 400。`auto` 和 `none` 受支持。可以在指令里说明何时应使用 `run_tests`，但这只是告诉模型什么情况下提出工具调用；宿主仍要独立执行权限检查。结构化输出或严格 schema 能限制参数格式，也不能替宿主授权。[工具调用文档](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)说明了 client tool 的执行责任仍在应用一侧。

## 24.4 拒答和 fallback 是两种不同的结果

拒答不等于网络请求失败。Anthropic Messages API 可以正常返回 HTTP 200，同时把 `stop_reason` 设为 `refusal`。`stop_details.category` 可能提供拒答类别，也可能为空。应用应先区分这条结果和超时、429、过载或服务端错误，再决定怎样提示用户或记录任务状态。[拒答和 fallback 文档](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback)给出了当前字段定义。

Anthropic 提供的 server-side fallback 是一项带 beta 配置、且受 provider 和模型合同限制的能力；各拒答类别的目标模型由相应路由规则决定。它不是“任何错误都换模型重试”的开关。当前文档说明，这条 server-side 路由由安全分类器的拒答触发，模型限流、过载或服务端错误不会触发它。准备启用前，要核对实际调用的 API surface、请求模型允许的目标和参数兼容性，不要把 Claude API 的配置照搬到其他托管方。

开启 fallback 后，记录最终响应的 `model`、`fallback` 内容块和 `usage.iterations`，才能查出哪个模型实际返回了结果、期间发生了几次尝试。流式响应也不能只保存最初的 `message_start`：如果中途发生 fallback，后续事件会标出路由边界和实际服务模型。使用 client tools 时，如果收到的工具调用块没有完整结束，不要把不完整的动作交给执行器；若此前某项外部操作已经执行，先查执行回执和外部系统，再决定是否重试。fallback 改变的是回答模型，不会替宿主扩大用户权限或抹去已有副作用。[官方 fallback 响应说明](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback)列出实际模型和每次尝试的记录位置。

## 24.5 把一次工单验收到同一个版本上

面试官问“断线后怎样继续这个 coding-agent 任务”，可以按以下顺序回答：

1. 保存模型原样返回的 assistant 内容块，延续时不改写旧的 `system`、工具定义和历史；若要改变这些前置，另开新的对话上下文。
2. 每次 client tool 调用都由宿主检查权限、实际执行，并保存调用 ID、目标对象和执行回执；不要把 `tool_use` 当成执行结果。
3. 文件、补丁和测试都绑定工作区版本。恢复后先检查当前 diff，必要时重跑测试，再给工单验收。
4. 遇到拒答时记录 `stop_reason` 和可用的类别；如果启用了 fallback，再记录实际服务模型和每次尝试。重试前检查已有外部副作用。

回到工单 742：`r18` 上的测试通过只能证明 `r18` 上测试通过；用户改动后工作区已经是 `r19`，宿主必须查看 `r19` 的 diff、重新确认测试结果，并检查没有提交，才能回答任务已完成。这个区分——模型说了什么、宿主执行了什么、当前系统是什么状态——是把模型 API 接进企业 Agent 时最重要的排障习惯之一。

## 本章面试题

**Q1：一次工具调用中模型和宿主各自负责什么？**
回答要点：模型生成消息/工具调用/参数和状态；宿主解析/授权/执行工具、处理确认/权限/幂等、维护 workspace/diff/测试和外部状态；CLI/工具结果回传后模型继续。模型不能代替真实执行或任务验收。

**Q2：续接对话为什么必须保留接口返回的消息块？**
回答要点：thinking/工具调用/工具结果等块有签名/顺序/角色约束；删除或改写会破坏续接/模型条件。应原样保存并在下一轮按 API 要求回传，区分可见文本与 opaque 状态。

**Q3：thinking 设置和工具选择怎样影响安全路由？**
回答要点：thinking enabled/adaptive/budget 等设置影响是否产生思考及上下文，但不能替代权限/责任；工具选择由模型提议，宿主仍需检查工具/参数/风险。拒答后路由/模型可能变化，要记录实际响应模型/字段。

**Q4：拒答和 fallback 是什么不同结果？**
回答要点：拒答是模型/内容策略拒绝或受限响应；fallback 是请求被路由/降级到另一模型/路径。两者可能同时发生但结果/原因/模型不同，要记录实际模型/结束原因和是否修改了任务状态。

**Q5：怎样核对实际使用的模型路由？**
回答要点：看响应中的 model/结束原因/headers/错误/路由日志，不只看请求指定值；不同版本/账户/安全策略可能路由到别的模型。不能把请求模型名当实际模型，也不能假设路由后能力/安全相同。

**Q6：工具循环中断后怎样续接与验证？**
回答要点：保留消息块/工具调用 ID/结果/状态，核对哪些工具已执行及外部状态，再决定重传结果或重试；重试注意幂等，不重复写/发。续接后用 workspace/diff/测试/业务验收确认任务，而非只看到回复文本。

**Q7：状态、签名和消息顺序有哪些常见错误？**
回答要点：删掉 thinking/redacted 块、重排消息、修改工具结果、跨模型/prompt 前缀改动、只带摘要不带必要块、把签名当可读内容；会引发拒绝/丢弃/不连续。应按 API 文档原样保留和迁移兼容性检查。

**Q8：权限、确认和工具副作用在 Claude 工具循环中怎么分工？**
回答要点：模型提出工具 call；宿主检查权限/风险/确认、执行工具并记录回执/副作用；结果作为 tool_result 返回。审批不替代沙箱，Claude 端状态不替代文件/外部状态。

**Q9：怎样把一次工单验收到同一版本？**
回答要点：任务契约/代码 revision、工具执行回执、diff/hash、测试命令/环境/结果、消息/模型版本和外部状态关联同一 task/run ID；变更后用新版本重跑受影响验证，不能拿旧测试证明新 diff。

**Q10：面试时怎样安全地讲清 thinking state 与任务验收？**
回答要点：区分模型消息/thinking/工具调用、宿主执行/workspace/外部状态和验收证据；保留接口块、续接安全、权限/幂等/未知处理，以 artifact/测试/业务状态验收；说明拒答/fallback 实际模型和路由。
