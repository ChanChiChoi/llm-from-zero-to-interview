# 第 27 章：A2A Task 生命周期与多轮交互

[第 25 章](25-A2A解决的问题与协议边界.md)介绍了 A2A 的通信合同，[第 26 章](26-A2AAgentCard能力描述与发现.md)说明了怎样发现并连接服务。连接后，采购系统发出一条 Message，远端 Agent 可以直接回复，也可以把需要持续跟踪的工作建成 Task。

沿用供应商准入场景：采购方先询问要准备哪些证书，之后提交多份文件，请远端 Agent 核对名称、有效期和缺失项。如果材料不齐，采购方还要补交文件；如果核对结束，采购方可能再发起一项新的审查。下面会用这个过程区分 Message、Task 和几个常见标识。

本章按 A2A v1.0.1 规范说明对象和状态；规范修订号是 `1.0.1`，接口使用的线协议版本是 `1.0`。A2A 没有规定工作超过几秒必须建立 Task，选择取决于服务的能力，以及调用方是否需要单独跟踪、继续补充输入或观察状态。[A2A v1.0.1 规范](https://a2a-protocol.org/v1.0.1/specification/)

## 27.1 立即消息与可跟踪任务

如果采购方只问“这类供应商通常要提交哪些证书”，Agent 可以直接返回一条 Message。问题简单、答案能立即给出时，额外创建 Task 可能只会增加一个需要记录和查询的对象。

如果采购方交来多份证书，要求逐项核对有效期，并希望稍后查看进展、补充缺失文件或取回审查报告，Agent 可以把这项工作表示为 Task。Task 有自己的状态和标识，调用方可以继续查询或交互；Message 则负责传递一轮请求、说明或补充信息。结果文件通常作为该 Task 的 Artifact 返回。

选择时不要只看响应快慢。更实际的问题是：这项工作是否需要被单独跟踪？是否可能等待输入或授权？调用方是否需要收到处理中状态？完成后是否要取得可关联的结果？如果都不需要，直接 Message 可能足够；如果需要持续跟踪，Task 更合适。不同 Agent 可以只返回 Message、每次都返回 Task，或先用 Message 澄清，再创建 Task。A2A 指南把这几种方式都作为可行的实现模式。[A2A Life of a Task](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/)

## 27.2 messageId、taskId 与 contextId 的不同范围

一轮交互中常会出现几个看起来相似的标识。可以把它们记成三个问题：`messageId` 回答“哪条消息”，`taskId` 回答“哪项工作”，`contextId` 回答“这些消息和工作属于哪组相关交互”。

- **`messageId`：** 标识一条 Message，由创建该消息的一方生成。用户补交文件时，这条新消息有自己的 `messageId`。
- **`taskId`：** 标识服务端创建的一项 Task。新任务的 `taskId` 由 Server 生成；Client 后续携带它时，是在指向一个已经存在的任务，不是自行给新任务指定 ID。
- **`contextId`：** 把相关 Message 和一个或多个 Task 逻辑上归在一起。Server 可以生成并返回它；Client 也可以提供，但只有 Server 接受时才能使用。调用方通常应把 Server 生成的值当作不透明标识，不解析其中含义。

例如，远端 Agent 创建了 `task-C42`，并把它放在 `context-C7` 中。采购方补交一张证书时，新 Message 生成新的 `messageId`，并携带已有的 `taskId=task-C42`，告诉 Server 这是原任务的补充。Client 也可以同时提供 `contextId=context-C7`；如果同时提供，两者必须指向同一个 Task 上下文。只提供 `taskId` 时，Server 会从该 Task 推出对应 `contextId`。[A2A 多轮交互与 ID 语义](https://a2a-protocol.org/v1.0.1/specification/)

如果采购方要开始一项相关但不同的新工作，例如“在证书审核之外，再检查供应商制裁名单”，可以沿用同一个 `contextId`，但不要复用已完成的 `taskId`。新消息还可以使用 `referenceTaskIds` 指明它依赖哪一个前序 Task。这样既能看出两项工作相关，也能分别查询它们的状态和结果。

这些 ID 只提供协议层的关联。`contextId` 不会自动带上完整对话、已上传文件或远端的内部记忆。Client 应明确说明新请求依赖什么信息，不能只因为 ID 相同就假定所有内容都被保存并可继续使用。

## 27.3 Task 状态：处理中、等待与结束

Task 的 `status.state` 告诉调用方 Server 报告的工作处于哪一类状态。入门时可以按“接收与处理、等待条件、结束”来理解：

| 状态 | 直白解释 | 类别 |
| --- | --- | --- |
| `TASK_STATE_UNSPECIFIED` | 状态未知或不确定 | 未知值，不代表处理已经开始 |
| `TASK_STATE_SUBMITTED` | Server 已接收并确认任务 | 已受理 |
| `TASK_STATE_WORKING` | Agent 正在处理 | 处理中 |
| `TASK_STATE_INPUT_REQUIRED` | Agent 需要更多输入才能继续 | 等待输入，可继续交互 |
| `TASK_STATE_AUTH_REQUIRED` | Agent 正等待认证或授权条件 | 等待外部条件，可继续处理授权请求 |
| `TASK_STATE_COMPLETED` | Server 报告任务成功结束 | 终态 |
| `TASK_STATE_FAILED` | 任务因错误结束 | 终态 |
| `TASK_STATE_CANCELED` | 任务在完成前取消 | 终态 |
| `TASK_STATE_REJECTED` | Agent 决定不执行任务 | 终态 |

不要把这些状态理解为每个任务都必须逐一经过的固定路线。一个简单任务可能很快结束；一个需要补材料的任务会停在 `INPUT_REQUIRED`；也有任务会直接失败或被拒绝。`SUBMITTED` 表示任务已被接收和确认，不保证 Agent 已经开始处理；明确表示正在处理的是 `WORKING`。`UNSPECIFIED` 的意思是状态未知，不能拿来当作“刚开始”。

`INPUT_REQUIRED` 不是错误。如果 Agent 发现供应商缺少有效期证明，可以把 Task 置于这个状态，并通过随状态返回的 Message 说明需要补什么；采购方随后可以把文件发到同一个 Task。

`AUTH_REQUIRED` 的字段名容易让人只想到“用户还没登录”。规范的任务内授权流程还可能表示 Agent 需要调用方协助取得下游 API 凭证，或需要人工批准一项敏感动作。看到这个状态，要查看随状态提供的说明，再决定由谁联系用户、获取凭证或拒绝授权；不能把“状态变成 AUTH_REQUIRED”理解成操作已经获批。[A2A TaskState 与任务内授权](https://a2a-protocol.org/v1.0.1/specification/)

状态里还有两个辅助信息：可选的 `message` 解释这个状态或提出请求；可选的 `timestamp` 记录该状态被记录的时间。阅读时要把状态、说明和时间分开。尤其是 `TASK_STATE_COMPLETED` 只表示 Server 报告协议任务成功结束，不代表报告事实准确、审核完整或符合采购规则，业务系统仍要检查 Artifact 和相应证据。

## 27.4 多轮交互、任务细化与终态不可重启

如果任务还没结束，Client 可以用新 Message 继续这项工作。比如 Task 进入 `INPUT_REQUIRED`，采购方补交材料时，把新消息关联到原 `taskId` 和 `contextId`。这样 Server 知道这份文件是为原来的证书核对补交的，而不是一项全新的请求。

如果任务已经进入 `COMPLETED`、`FAILED`、`CANCELED` 或 `REJECTED`，它就处于终态，不能再往里面添加新消息，也不能把旧任务重新打开。采购方若想基于已完成结果继续做制裁名单检查，应发起一条新的 Message，并可以：

1. 沿用原 `contextId`，把它放在同一组相关交互中；
2. 在 `referenceTaskIds` 中列出前一个 Task，说明新请求参考什么；
3. 让 Server 为新工作返回 Message，或创建有新 `taskId` 的 Task。

旧 Task 保留原来的状态和 Artifact，新 Task 表示新的工作。这样在审计或排查时，可以分清“第一次核对提交了什么、产生了什么结果”和“后来又要求了什么”。A2A 任务指南也把终态后的修改建模为同一个 `contextId` 下的新交互，而不是重启旧任务。[A2A Task refinement 与终态语义](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/)

`contextId` 和 `referenceTaskIds` 用途也不同：前者把一组交互关联起来，后者指出某条新消息具体参考哪些旧任务。若新请求依赖某个旧文件或报告，应用还应明确引用那个 Artifact；不能指望 Agent 仅凭相同的 `contextId` 就猜对需要使用的版本。

## 27.5 Task 历史与协议上下文的边界

Task 可以包含 `history`，用于返回与任务执行相关的 Message。但它不保证是完整聊天记录。任务开始前的消息可能不在里面，处理中用于说明进度的临时消息也可能不会保存；哪些消息进入历史由 Agent 实现决定。客户端断开后再重连，还可能错过一部分流式状态消息。因此，不能把“有 `contextId`”理解成“服务端永久保存了整个对话”。[A2A Task history 规范](https://a2a-protocol.org/v1.0.1/specification/)

Client 查询 Task 时可以通过 `historyLength` 指定最多返回多少条最近消息。设置为 `0` 表示不请求历史；设置为正数时，Server 返回的数量不能超过这个数，但可以更少。省略参数只表示客户端没有设置上限，Server 仍可按自己的默认策略决定返回多少条，不等于一定返回全部历史。

如果采购应用需要复原一次审核的完整过程，例如提交过哪些证书、用户何时批准、Agent 使用了哪一版结果，就要在 A2A 之外设计审计记录和保存期限。可以用 `taskId`、`contextId` 和 `messageId` 作为关联键，但还要单独定义哪些事件必须落库、哪些结果需要长期保留，以及谁能查看。A2A 提供任务追踪和可选历史，不自动提供完整审计、无限期记忆或可重放能力。

## 本章面试题

**Q1：A2A 中立即消息与可跟踪任务有什么区别？**
回答要点：立即消息可只交换一次消息/响应（如问答/通知），可跟踪任务用于较长执行：返回 task ID、状态和多轮/异步更新，客户端可查询/流式/取消。选择取决于任务时长/是否需要状态/产物，规范定义 Task 生命周期。

**Q2：messageId、taskId 与 contextId 的作用范围有何不同？**
回答要点：messageId 标识一条 Message；taskId 标识一个任务及其状态/产物；contextId 关联多轮相关任务/会话上下文（字段依规范版本）。它们不能混用：结果/取消按 taskID，消息/轮次按 message/context 关联。

**Q3：A2A Task 的状态有哪些类别？**
回答要点：状态通常涵盖提交/工作中（submitted/working）、需要输入（input-required）、需要授权（auth-required）、完成（completed）、失败（failed）、取消（canceled）等；具体枚举/状态机按 v1.0.1 规范。终态不可随意重启，需新任务/上下文。

**Q4：多轮交互和任务细化怎样工作？**
回答要点：服务端可返回需要输入/授权或工作中状态，客户端发送后续 Message（引用 taskId/contextId）补充信息；服务端更新任务/产物。不是把全部历史当一次无状态请求，需保留任务 ID/状态和授权变化。

**Q5：为什么终态任务不能重启/复用？**
回答要点：completed/failed/canceled 等表示该任务生命周期结束，旧状态/产物/授权可能已变化；重新启动会让幂等/结果/审计混乱。新目标应创建新任务（可按 contextId 关联），并明确旧产物是否引用。

**Q6：A2A Task 历史与协议上下文边界是什么？**
回答要点：协议可提供任务历史/消息/产物供跟踪；协议上下文不等于完整模型上下文/记忆/运行时状态，应用仍需保存计划、工具执行、权限/预算和外部副作用。不要把 Task 历史当完整可恢复状态。

**Q7：如何用 Task ID 处理异步/断连恢复？**
回答要点：保存 taskId/context/message 与状态，客户端通过查询/订阅/SSE/推送恢复；服务端需持久化任务/状态/产物与幂等。断连不等于任务失败，恢复后按状态继续/取结果。

**Q8：Task 状态与业务成功是什么关系？**
回答要点：协议 completed 表示 Agent 报告任务完成并给出产物/结果，不证明业务正确/已完成验收/权限合规；客户端需检查 Artifact/证据/业务状态。失败/取消也要看是否部分副作用。

**Q9：A2A 的消息/任务怎样和工具/Runtime 状态关联？**
回答要点：远端 Agent 可内部用工具/Runtime 执行并生成 Task/Artifact；调用方通常只看到协议状态/结果，除非约定 trace/证据。企业跨 Agent 需任务 ID 关联与审计/验收，不把远端 completed 当本地完成。

**Q10：怎样评估 A2A Task 生命周期实现？**
回答要点：测创建/轮询/流式/推送、input-required/auth-required 往返、多轮上下文、取消/失败/终态、重复/乱序/断线、幂等与恢复、产物/权限/验收；按规范版本和不一致场景测试。
