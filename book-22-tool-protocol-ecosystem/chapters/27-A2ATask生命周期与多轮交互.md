# 第 27 章 A2A Task 生命周期与多轮交互

[第 25 章](25-A2A解决的问题与协议边界.md)介绍了 A2A 如何约定远端 Agent 之间的消息和任务对象，[第 26 章](26-A2AAgentCard能力描述与发现.md)说明调用方如何先发现服务。连接建立后，调用方发出一条 Message，服务端可以直接回复一条 Message，也可以建立一个有状态的 Task，让双方继续跟踪这项工作。两种返回方式解决的交互需要不同；A2A v1.0.1 没有规定任务超过多少秒就必须创建 Task。[A2A v1.0.1 规范](https://a2a-protocol.org/v1.0.1/specification/)；本文讨论的是规范修订版 `1.0.1`，其中的线协议版本为 `1.0`。

以下继续使用供应商准入的例子：采购方先询问某个供应商还缺哪些材料，之后再委托远端 Agent 对提交的证书做逐项比对。这个过程可以看清一条 Message、一个 Task 和一组相关交互各自代表什么。

## 27.1 立即消息与可跟踪任务

采购方第一次问“这类供应商通常要提交哪些证书”，远端 Agent 可以直接用一条 Message 回答。若问题自包含，双方不需要持续观察一个工作的状态，Task 就没有提供必要价值。即使不创建 Task，Message 仍可带 `contextId`，参与一组相关交互；“直接消息”不等于此后的对话必然互不相关。

当采购方进一步提交多份证书，要求 Agent 比对名称、有效期和缺失项，并希望之后补交材料、查看进展或取回一份结果时，服务端可以把这项工作作为 Task 返回。Task 为这项工作提供可查询的状态和后续交互位置。Message 仍是双方传递的一条通信内容；Task 则是有生命周期的工作对象，能关联状态、后续消息和任务结果。A2A 的 `SendMessage` 操作允许 Agent 在直接回复 Message 与创建 Task 之间选择；Task 返回后，处理还可以在该次响应结束后继续。[A2A Send Message 与异步处理语义](https://a2a-protocol.org/v1.0.1/specification/)

所以选择标准不是“快请求用 Message，慢请求用 Task”，而是这项工作是否需要被单独跟踪、后续输入或状态更新。一个简单的询问可以立即用 Message 完成；一个复杂请求也可能不需要暴露 Task；有些 Agent 会先用 Message 澄清范围，确认要做的工作后再创建 Task。A2A 指南把这些实现概括为 message-only、task-generating 和混合模式，并用 Message 澄清后转 Task 的方式展示混合交互。[Life of a Task 指南](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/) 开发者文章也以航班和酒店两个目标说明：所有来回都只靠 Message 时，后续指代容易含混；反过来，每轮都建 Task 又会把交互切得过细。该文章发表于 v1.0.1 之前，可用于理解这个设计取舍，协议字段和规则仍以当前规范为准。[Tasks 与 Messages 的开发者讲解](https://discuss.google.dev/t/a2a-protocol-demystifying-tasks-vs-messages/255879)

## 27.2 messageId、taskId 与 contextId 的不同范围

这些标识回答的是不同问题：`messageId` 指明哪条通信，`taskId` 指明哪项有状态的工作，`contextId` 则把若干相关消息和任务归到同一组交互中。它们不是三个可互换的“会话 ID”。

| 标识 | 标识对象 | 由谁产生 | 适合回答的问题 |
| --- | --- | --- | --- |
| `messageId` | 一条 Message | 创建这条 Message 的一方 | 这条具体通信是哪一条？ |
| `taskId` | 一个 Task | 创建新 Task 的服务端 | 当前要查询或续接的是哪项工作？ |
| `contextId` | 多条相关 Message 和一个或多个 Task 的逻辑集合 | Agent 可以生成；Client 也可以提供由 Agent 接受的值 | 这次交互与哪些上下文相关？ |

假设服务端建立了 `task-C42`，并把它放进 `context-C7`。随后采购方补交一份文件时，新 Message 会有自己的 `messageId`，并可携带 `taskId=task-C42` 与 `contextId=context-C7`，表示这条消息是针对该任务、且属于同一组交互。这里的 ID 仅为教学用标签，不是 A2A 规定的格式。规范规定新建 Task 的 ID 由服务端生成；Client 提交一个 ID 来创建新 Task 并不受支持。Client 若只在续接消息中提供 `taskId`，服务端可从被引用的 Task 推得其 `contextId`；两者都提供时必须一致。[A2A 多轮交互与标识语义](https://a2a-protocol.org/v1.0.1/specification/)

`referenceTaskIds` 是 Message 上可选的任务引用列表。它适合在一个新请求中明确指出相关的前序 Task，例如“基于刚才的证书比对，再补查制裁名单”。这个字段表达关联线索，并不把原 Task 改成新工作，也不自动保证服务端存有完整对话或能访问此前的全部材料。`contextId` 同样只表示逻辑分组：Agent 可以用它来管理自己的对话上下文，但协议本身不规定必须保存什么内部记忆、保存多久或怎样取回。任务关联与实际保留范围仍要分别理解。

## 27.3 Task 状态：处理中、等待与结束

Task 的 `status.state` 表明服务端报告的当前生命周期类别。A2A v1.0 定义了以下枚举；线上名称包含 `TASK_STATE_` 前缀：

| Task 状态 | 含义 | 生命周期类别 |
| --- | --- | --- |
| `TASK_STATE_UNSPECIFIED` | 状态未知或无法判定；这是枚举的零值 | 未知，不是一个实际处理阶段 |
| `TASK_STATE_SUBMITTED` | Task 已成功提交并获确认 | 已受理 |
| `TASK_STATE_WORKING` | Agent 正在处理 Task | 处理中 |
| `TASK_STATE_INPUT_REQUIRED` | Agent 需要额外输入才能继续 | 中断，等待输入 |
| `TASK_STATE_AUTH_REQUIRED` | 继续所需的认证或授权条件尚待满足 | 中断，等待外部条件 |
| `TASK_STATE_COMPLETED` | Task 已成功结束 | 终态 |
| `TASK_STATE_FAILED` | Task 因错误结束 | 终态 |
| `TASK_STATE_CANCELED` | Task 在完成前被取消 | 终态 |
| `TASK_STATE_REJECTED` | Agent 决定不执行该 Task | 终态 |

`UNSPECIFIED` 常见于协议枚举的默认值，但其含义是“未知或不确定”，不能拿来表示“刚刚开始”。`SUBMITTED` 只说明任务已提交并获确认，也不能直接解读成 Agent 已开始执行；表示正在积极处理的是 `WORKING`。`INPUT_REQUIRED` 与 `AUTH_REQUIRED` 是等待外部条件的中断状态，不等同于失败。若因缺少证书而进入 `INPUT_REQUIRED`，状态所附的 Message 可以说明需要补交哪份文件。

`AUTH_REQUIRED` 的枚举说明用“需要认证”概括，但 v1.0.1 的任务内授权章节还用它表示 Agent 在工作途中请求调用方协助满足授权条件。例如，Agent 可能需要 OAuth access token 才能访问下游 API，也可能需要人类批准某项破坏性操作。因此它不只是“A2A 客户端尚未登录”的状态。Agent 应在状态附带的 Message 中说明所需授权，除非双方已通过带外方式或扩展约定；状态本身只报告工作正在等待授权条件，并不代表某个操作已经获准。[A2A TaskState 与任务内授权语义](https://a2a-protocol.org/v1.0.1/specification/)

状态类别不是一张适用于所有 Agent 的完整迁移图。协议列出每种状态的含义，也规定终态 Task 不能再接收消息；但不能仅凭状态名称就推断每个实现都必须沿某条固定序列经过全部状态。阅读一次状态更新时，还要把 `TaskStatus` 的三个组成部分分开：必需的 `state` 是生命周期状态；可选的 `message` 是与该状态关联的说明或请求；可选的 `timestamp` 记录状态被记下的时间。说明文字不是状态本身，时间戳也不是完整事件历史。Task 进入 `COMPLETED` 说明协议工作已成功结束，并不证明证书比对结论准确、完整或符合采购方的业务标准。[A2A TaskState、TaskStatus 与任务内授权定义](https://a2a-protocol.org/v1.0.1/specification/)

## 27.4 多轮交互、任务细化与终态不可重启

多轮交互可能发生在同一 Task 内，也可能在同一 `contextId` 下开始一个新 Task。两者的区别取决于原工作是否仍在进行，以及新消息要继续哪一项工作。

在证书比对的例子中，Agent 发现缺少一份有效期证明，可以把现有 Task 状态更新为 `INPUT_REQUIRED` 并附上说明。采购方补交材料时，将新 Message 指向原 `taskId` 和 `contextId`，就是针对该项仍未结束的工作提供输入。v1.0 规范明确规定，处于 `INPUT_REQUIRED` 的 Task 可通过携带相同 `taskId` 与 `contextId` 的新消息继续交互；这使补交材料仍属于原来那项比对工作，而不另造一项结果记录。[A2A 多轮交互模式](https://a2a-protocol.org/v1.0.1/specification/)

等到 Task 进入 `COMPLETED`、`FAILED`、`CANCELED` 或 `REJECTED`，它就已到终态，不能重新启动，也不能接受后续消息。如果采购方之后要求“在已完成的证书检查基础上，再比对供应商的制裁名单”，这是一项新的工作：Client 在新 Message 中沿用原 `contextId`，并可用 `referenceTaskIds` 明确引用旧 Task；服务端再按请求返回 Message，或创建一个有新 `taskId` 的 Task。旧 Task 的终态仍代表原始工作的结局，新 Task 代表新的细化或后续工作。A2A 的 Life of a Task 指南明确把终态后的 refinement 表述为同一 context 下的新交互，不能重启旧 Task。[Task refinement 与不可变终态](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/)

因此，`contextId` 可以把这两个 Task 放在同一相关交互组里，`referenceTaskIds` 则能在新 Message 上指明具体依赖哪一个旧 Task。前者是较宽的分组，后者是明确引用；它们都不会把两个 Task 合并为一个，也不意味着服务端一定保有可供新请求重放的全部输入和结果。调用方需要明确指出想继续的工作，服务端仍依据实际可用的上下文处理；若信息不足，可以要求进一步澄清。

## 27.5 Task 历史与协议上下文的边界

Task 可以带有 `history`，其中保存与该 Task 执行有关的部分 Message。但 `history` 是可选字段，而且规范明确说明，并非所有 Message 都保证被持久化：任务创建前的消息可能不在历史中，执行期间的临时信息也可能不保存。Agent 决定哪些消息写入 Task history。因此，“同一个 `contextId`”不能被当作“服务端保留了完整聊天记录”的承诺。

获取 Task 时，Client 可以用 `historyLength` 请求返回最近多少条历史消息。这个参数给的是返回条数上限；服务器可以施加更低的限制。未设置该参数也不保证返回所有历史，服务器可以采用自己的默认范围。[A2A Task history 与 historyLength 语义](https://a2a-protocol.org/v1.0.1/specification/) 因而，Task history 适合作为协议交互的一部分供客户端查看，不能自动充当可审计、可完整重放的记录。

如果采购应用需要在争议发生时复原“当时提交了哪些材料、Agent 看到了哪些指令、每一轮具体返回了什么”，它必须另行约定并实现自己的保存、访问和保留规则。A2A 提供 Task、Message、Context 之间的关联标识，也提供可选的任务历史；是否完整持久化、怎样查询以及保存多久，仍是部署双方或应用自身的合同。把这层边界讲清，才能正确使用 Task 做跟踪，同时避免把协议中的关联能力误当成记忆、审计或质量保证。
