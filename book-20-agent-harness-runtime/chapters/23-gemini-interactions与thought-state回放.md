# 第 23 章：Gemini Interactions：跨轮状态与恢复边界

Agent 正在处理工单 742：先查工单，再准备添加一条评论并总结。它刚请求工单系统写入评论，宿主进程就在此时断线。重连后，模型的对话、SSE 事件、未完成的生成和评论写入，可能处在四种不同状态。

Gemini Interactions API 为对话续接、事件流恢复和长解码续接提供不同的信息。本章沿工单例子逐个确认它们能恢复什么，以及什么时候必须向外部工单系统核实。API 返回“已完成”不等于评论已经写入，也不等于任务已通过业务验收。

## 23.1 一次断线，先确定要恢复哪件事

先把问题说具体：你是要让模型继续读之前的对话、继续接收事件、继续没生成完的答复，还是确认工单评论是否已经提交？每个问题都要查不同的标识或系统：

| 你要恢复什么 | 查看什么 | 它解决什么 |
|---|---|---|
| 服务端保存的对话历史 | 前一轮的 Interaction ID，下一轮传入 <code>previous_interaction_id</code> | 让服务端取回之前的输入与输出 |
| 中断的事件流 | 最近一个事件的 <code>event_id</code> | 从对应位置继续接收事件 |
| 尚未完成的长解码 | <code>requires_continuation</code> 状态和返回的 <code>continuation_token</code> | 继续同一次尚未结束的生成 |
| 工具调用与结果的对应关系 | function call 的 <code>id</code> 和结果的 <code>call_id</code> | 确认结果属于哪一次模型工具请求 |
| 工单评论是否真的写入 | 工单系统中的查询结果、审计记录或幂等键 | 确认外部系统的真实状态 |

Interaction ID 指向一条 Gemini Interaction；它不是工单状态、文件快照或整个 Agent runtime 的备份。工具调用 ID 也只帮助把模型请求和宿主回传的结果配对，不会替工单系统证明评论已经保存。[Interactions API v1 reference](https://aistudio.google.com/api-reference/interactions-api?api-version=v1)

## 23.2 选择由谁保存对话历史

如果使用有状态续接（stateful），应用保存前一轮已完成 Interaction 的 ID，并在下一轮请求中传入 <code>previous_interaction_id</code>。服务端取回对话历史，应用不必重新提交所有旧消息。下面假设应用已经初始化 <code>client</code>，并选定实际可用的 <code>MODEL_ID</code>：

```python
first = client.interactions.create(model=MODEL_ID, input="查看工单 742")
second = client.interactions.create(
    model=MODEL_ID,
    input="根据刚才查到的内容，准备一条评论",
    previous_interaction_id=first.id,
)
```

这段示例只演示历史怎样续接。工具定义、系统指令和生成配置是当前 Interaction 的设置；如果下一轮仍需要它们，就要在下一次请求里重新传入。服务端取回的是对话，不是宿主之前作出的权限决定和外部操作回执。[Interactions API overview](https://aistudio.google.com/docs/interactions-overview)

如果选无状态重放（stateless），应用自己保存并在每次请求中提交完整所需历史。这样应用能控制历史存在哪、保留多久，但必须保留协议要求的步骤；只发摘要或最终答复可能丢掉函数调用、结果或 thinking state。

先选择一个适合应用的数据管理方式，再统一实现。不要有的请求传 <code>previous_interaction_id</code>，有的又把不完整摘要当作全部历史，除非你已经验证过切换时每一项都能对上。

## 23.3 模型提出工具调用后，外部动作仍由宿主负责

工单 742 的模型回复中出现 <code>function_call</code> step，表示模型请求宿主调用 <code>add_comment</code>。它不是工单评论写入成功的回执。宿主应按顺序完成：

1. 读取调用名称、参数和调用 <code>id</code>。
2. 检查当前用户是否有权评论工单 742，并校验评论内容。
3. 调用工单服务；若服务支持幂等键，使用可恢复的键值，并持久化请求与回执。
4. 把结果放入 <code>function_result</code>，并将原调用 ID 放在 <code>call_id</code> 中回传。

风险窗口发生在第三步之后：工单服务可能已经写入评论，但宿主还没来得及保存回执就崩溃。重连时再次看到模型请求，不能说明第一次没有成功。先查询工单记录或使用服务的幂等机制；无法确认时保留“结果未知”，不要直接重复写入。权限、未知副作用与恢复流程见[第八章](08-权限模型与安全沙箱.md)和[第十七章](17-long-running-agent与checkpoint.md)。

Gemini 也能在 API 服务端运行 Google Search、Code Execution 等托管工具；媒体处理还会出现 <code>processing_call</code> 和 <code>processing_result</code>。这些 step 与应用自定义的 <code>function_call</code> 执行位置不同。查看输出时要先认清是哪类工具、由谁执行、结果在哪里核验。[Function calling 和 streaming 指南](https://aistudio.google.com/docs/streaming)

## 23.4 Thought summary 可以没有，signature 不要自行改写

Thinking 模型的 Interaction 会在 steps 中返回独立的 <code>thought</code> step。它的 <code>summary</code> 是可选的简要摘要，可能为空，也不等同于完整的内部推理过程。不要把它当成向用户展示的完整思路。[Gemini thinking guide](https://aistudio.google.com/docs/thinking)

<code>signature</code> 是服务端用来维持多轮推理连续性的加密协议数据。使用 <code>previous_interaction_id</code> 的有状态方式时，服务端会管理 thought steps 和签名；无状态重放时，必须把收到的 thought steps 原样带回。应用不需要解码、显示、裁剪或重新生成签名。

这对工程落地的意义很简单：如果业务需要无状态重放，就把原始协议步骤和签名作为不可改写的数据保存；若不想管理这部分历史，优先评估服务端续接方式。不要只保存可读的 summary。

## 23.5 流式断开和后台运行是两种连接方式

设置 <code>stream=true</code> 后，Interactions API 用服务器发送事件（SSE）逐步返回状态和 steps。文本和函数参数可能分多次到达；参数要累积完整后才能解析和执行。每个事件的 <code>event_id</code> 可用于恢复事件流，但这只续接“收到了哪些事件”，不会再次执行或确认宿主工具的副作用。[Streaming interactions](https://aistudio.google.com/docs/streaming)

任务可能超过普通 HTTP 连接的等待时间时，可创建后台 Interaction。接口会返回 Interaction ID，应用再轮询状态、接收事件或重新连接。后台方式需要 <code>store=true</code>；与 <code>store=false</code> 组合会报错。[Background execution](https://aistudio.google.com/docs/background-execution)

常见状态可以按下一步动作理解：

| 状态 | 现在发生什么 | 应用下一步 |
|---|---|---|
| <code>in_progress</code> | 服务端仍在生成或执行 | 等待、轮询或读取事件 |
| <code>requires_action</code> | 等调用方提供输入或工具结果 | 检查请求，按规则授权并回传 |
| <code>requires_continuation</code> | 这次长解码还需继续 | 按合同原样提交 <code>continuation_token</code> |
| <code>completed</code> | 这条 Interaction 已结束 | 再检查工单回执和业务验收 |
| <code>incomplete</code> | 交互结束但结果不完整 | 查看原因，决定是否补充请求或失败恢复 |
| <code>failed</code> / <code>cancelled</code> | 交互失败或被取消 | 进入错误处理；另查外部动作是否已执行 |

<code>event_id</code>、<code>continuation_token</code> 和 <code>previous_interaction_id</code> 分别恢复事件读取、未完成生成和对话历史。不要拿它们互相替代，也不要把其中任何一个当成工单写入凭证。[API 状态参考](https://aistudio.google.com/api-reference/interactions-api?api-version=v1)

## 23.6 输出上限太低，会把思考和答复一起截断

<code>max_output_tokens</code> 是这次响应的硬上限，thinking token 也计入其中。如果模型在思考期间就用完上限，状态可能是 <code>incomplete</code>，用户看到的答复可能被截断甚至为空；已经生成的 thinking token 仍可能计费。要降低成本或延迟时，先按目标模型文档调低 <code>thinking_level</code>，不要把输出上限压到任务无法完成。[Thinking 与 token limits](https://aistudio.google.com/docs/thinking#token-limits)

排查“后台跑了很久但用户只收到空答复”时，除了看用户可见的文本，也要看 Interaction 状态、错误、用量和输出上限。不要把一条空文本直接解释成模型没有处理请求。

## 23.7 存储期限决定对话历史能不能取回

Interactions 默认使用 <code>store=true</code> 保存资源，以支持服务端续接和后台运行。当前官方文档列出付费层保留 55 天、免费层 1 天；付费项目可选择 7、14、28 或 55 天的窗口，并能按 ID 删除记录。这些是访问日公开的服务合同，部署时要重新核对账户和项目设置。

设置 <code>store=false</code> 后，应用不能再靠 <code>previous_interaction_id</code> 续接这条 Interaction，也不能用后台执行。应用须自行保存需要的对话历史和任务状态。无论采用哪种方式，删除 Gemini Interaction 都不会自动删除宿主日志、工作区文件或已经写入工单的评论；每类记录都有各自的所有者和清理机制。[Data storage and retention](https://aistudio.google.com/docs/interactions-overview#data-storage-retention)

SDK 的默认 API 版本也可能变化。接入记录应固定实际 SDK 版本、使用的 API revision/version 和 model ID，升级时重新核对请求字段与状态处理。[Google Gen AI Python SDK release history](https://github.com/googleapis/python-genai/releases)

## 23.8 面试回答：断线后如何避免重复操作

如果面试官问“Gemini Agent 写工单时断线，怎么恢复”，可以这样答：

> 我先区分当前要恢复的是对话、事件流、未完成生成，还是工单副作用。对话用 previous_interaction_id 或应用保存的完整历史；SSE 使用 event_id；只有 requires_continuation 才使用 continuation_token。工具调用结果通过原 call_id 关联。但这些都不能证明评论已经保存，所以我会先查询工单系统或检查幂等键，再决定是否重试。最后把 API 状态、工具回执和业务验收分别记到任务记录里。

这个回答把 API 给的恢复标识用在正确的对象上，也说明了外部动作由哪个系统证明。实际接入时，固定 API/SDK/model 版本，并分别演练流中断、服务端续接、重复工具请求、无状态重放和 retention 到期。其他来源、版本与未验证边界见[Gemini Interactions 当前证据记录](../../research/book-20-agent-harness-runtime/gemini-interactions-state-evidence-2026-12-07.md)。

## 本章面试题

**Q1：一次断线后先要确定恢复哪件事？**
回答要点：区分模型上下文/对话历史是否保存、工具调用是否已执行、输出/response 是否完成、外部任务/workspace 状态；先记录状态再决定续接、重放工具结果或查询外部事实，不能把断线当任务未执行。

**Q2：对话历史的保存由谁负责？**
回答要点：可能由服务端会话/前序交互 ID 管理，也可能由客户端回传历史/状态块；取决于 Gemini API surface/model/参数。要确认状态归属、存储期限、兼容前缀和跨会话恢复规则。

**Q3：模型提出工具调用后外部动作为什么仍由宿主负责？**
回答要点：Gemini 只生成函数调用/参数和状态，实际工具执行、权限/确认、幂等和副作用由应用/执行器完成；回传 observation 后模型继续。把 API 响应当动作已执行会漏真实状态。

**Q4：Thought summary 和 signature 是什么关系？**
回答要点：summary 是可见的摘要/思考内容，可能缺失/为空；signature 是协议需要的 opaque 状态，用于验证/续接，不能把它当可读思维或自行改写/删除。回放需按 API 版本原样带回。

**Q5：流式断开和后台运行有什么不同？**
回答要点：流式连接断开可能只丢客户端连接/事件，模型或服务端任务可能继续；后台/异步交互有状态/ID 需轮询/查询终态。要按各自协议区分取消、重连、恢复和计费。

**Q6：输出上限太低为什么会同时截断思考和答案？**
回答要点：max output tokens 包含思考/最终输出等，若预算太小可能在思考阶段触顶，返回 incomplete/no complete answer；需要提高输出预算/调整 thinking level 或重试，不能把截断文本当完整答案。

**Q7：存储期限怎样影响对话历史能否取回？**
回答要点：服务端保存的交互/响应可能有过期/保留设置；过期后 previous ID 无法续接，需要客户端保存必要历史/重建。摘要/签名也受保存和模型兼容限制，不能假设永久可用。

**Q8：重启/回放请求怎样避免重复工具操作？**
回答要点：保存工具调用/结果和 state/signature，只回放已确认结果而非重新执行；若工具调用未确认/副作用未知，先查外部状态/幂等键，必要时人工。续接时使用相同对象/版本/参数。

**Q9：处理 interrupted/incomplete 输出时怎样验收？**
回答要点：检查返回状态、finish reason/incomplete、缺失字段和部分工具结果；不要把部分文本当完成，重试/续接前核对已执行动作和上下文；最终任务需测试/文件/外部状态验证。

**Q10：面试时怎样说明 Gemini 恢复边界？**
回答要点：先说哪类状态/哪一层断了，分别查服务端交互状态、宿主工具结果和 workspace/外部副作用；再选择用签名/历史续接、重传 observation 或新请求；强调 signature 是协议状态、thought summary 是摘要、API 状态不等于任务完成。
