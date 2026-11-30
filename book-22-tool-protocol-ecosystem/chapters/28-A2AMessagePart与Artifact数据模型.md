# 第 28 章 A2A Message、Part 与 Artifact 数据模型

[第 27 章](27-A2ATask生命周期与多轮交互.md)说明了一项工作如何由 Task 跟踪，以及后续消息怎样关联到 Task。接下来需要看清消息里装的是什么：A2A 用 Message 表达一轮通信，用 Part 承载其中的内容；当 Agent 为 Task 产出结果时，则用 Artifact 承载交付物。Message 和 Artifact 都可以由多个 Part 组成，但二者回答的问题不同。本文按 A2A v1.0.1 的协议数据模型展开。[A2A v1.0.1 规范](https://a2a-protocol.org/v1.0.1/specification/)

继续以供应商准入为例：采购方把核对要求和保险证明交给远端 Agent，Agent 在 Task 中完成检查，再返回一份面向人的说明和一份机器可读结果。沿这条数据路径，可以理解协议如何容纳不同内容，而不把业务字段或安全策略误当成标准字段。

## 28.1 Message 的角色、关联与元数据

Message 是 Client 与 Server 之间的一次通信。A2A v1.0.1 的 Message 有三个必需字段：由创建者产生的 `messageId`、表示协议发送方向的 `role`，以及承载内容的 `parts`。可选字段包括 `contextId`、`taskId`、`metadata`、`extensions` 和 `referenceTaskIds`。[A2A Message 与 Role 定义](https://a2a-protocol.org/v1.0.1/specification/)

| 字段 | 在通信中回答什么 | 使用时要记住什么 |
| --- | --- | --- |
| `messageId` | 这是哪一条 Message？ | 由创建消息的一方产生，用来标识该条消息。 |
| `role` | 消息沿哪个协议方向发出？ | `ROLE_USER` 表示 Client 发给 Server，`ROLE_AGENT` 表示 Server 发给 Client；不是实际用户身份、组织角色或权限。 |
| `parts` | 这条消息包含哪些内容？ | 每个 Part 选一种内容形式；一条 Message 可以把不同形式的 Part 放在一起。 |
| `contextId`、`taskId` | 消息属于哪组交互或哪项工作？ | 它们表达与上下文或 Task 的关联，细节见[上一章](27-A2ATask生命周期与多轮交互.md)。 |
| `metadata`、`extensions`、`referenceTaskIds` | 有无补充信息、扩展或关联任务？ | Metadata 是可扩展对象；extensions 用 URI 标识；`referenceTaskIds` 指出消息提及的相关 Task。 |

`role` 尤其容易被误读。在 A2A 中，`ROLE_USER` 是 Client 到 Server 的协议消息，`ROLE_AGENT` 是反向消息；其中的 “USER” 并不说明消息必定由现实中的最终用户亲自撰写。类似地，A2A 的核心 Message 没有必需的 `sender`、`recipient` 或 `intent` 字段。部署可以把组织内部的发送方名称、路由意图或跟踪信息放进协商好的应用 metadata，但别的 A2A 实现不一定理解这些键。它们不能替代协议定义的 `role` 和关联 ID。

比如，采购方可在一条 Message 中放入“请核对保险证明有效期”的文本 Part，再放入指向 PDF 的 URL Part。下面只展示 Message 的内容形状；URL 和文件名是教学用值，业务字段并未由 A2A 规定：

```json
{
  "messageId": "msg-procurement-17",
  "role": "ROLE_USER",
  "parts": [
    {
      "text": "请核对保险证明的有效期，并指出还缺哪些材料。",
      "mediaType": "text/plain"
    },
    {
      "url": "https://files.example.org/vendor/insurance.pdf",
      "filename": "insurance.pdf",
      "mediaType": "application/pdf"
    }
  ]
}
```

A2A 将 Message 用于发起 Task、澄清和后续交互；当 Task 有结果要交付时，规范建议用关联到 Task 的 Artifact 表达结果。也就是说，Agent 可以用 Message 询问“请补交有效期证明”，而完成的证书比对表更适合成为 Artifact。两者都能包含 Part，但 Message 是通信回合，Artifact 是工作产物。[A2A Messages and Artifacts 语义](https://a2a-protocol.org/v1.0.1/specification/)

## 28.2 Part 的互斥内容类型与媒体信息

Part 是 Message 或 Artifact 内部最小的内容容器。A2A v1.0.1 用一个统一的 Part 结构表示四种内容：`text`、`raw`、`url` 和 `data`。它们是互斥的：每个 Part 必须且只能选择一种主体内容。读取时看哪个成员存在，不依赖自造的 `kind` 或嵌套的 `file` 对象。[A2A v1.0.1 Part schema](https://a2a-protocol.org/v1.0.1/specification/)

| 主体字段 | 装载什么 | 读者应注意什么 |
| --- | --- | --- |
| `text` | 一段字符串 | 适合说明、要求或文本结果；它自身不说明这段文字是否可信或可执行。 |
| `raw` | 文件的原始字节 | JSON 表示中编码为 base64 字符串，文件内容直接进入协议载荷。 |
| `url` | 指向文件内容的 URL | Part 携带的是引用，不是文件字节；使用方必须能够按部署约定访问该位置。 |
| `data` | 任意 JSON 值 | 可以是对象、数组、字符串、数字、布尔值或 `null`；应用仍要约定和校验其业务含义。 |

Part 还可以有 `mediaType`、`filename` 和 `metadata`。`mediaType`（MIME 类型）可以用于四种 Part，帮助接收方理解内容格式，例如 `application/pdf` 或 `application/json`；`filename` 可为文件内容提供名称；`metadata` 是可选的 Part 级补充信息。它们不会把 `data` 自动变成带校验规则的业务 schema，也不会保证对端支持该媒体类型。客户端要结合 Agent Card 的输入/输出声明及双方的业务合同，判断格式是否能互通。

例如，原始上传方式可把 PDF 字节放在 `raw` 中；用 URL 时，Message 只带文件位置，载荷更小，但接收方必须能访问该位置。无论哪一种，`mediaType` 只是发送方标注的格式；接收方仍要确认内容能否解析、实际内容是否符合预期。A2A 统一了容器形状，没有替双方定义保险证明里的“到期日”“供应商名称”等业务字段。

这里也能看出版本差异的重要性。旧版示例可能用 `kind: "file"`、`kind: "text"` 或 `file.fileWithUri` 表示内容；本章依据的 v1.0.1 模型改为 `text`、`raw`、`url`、`data` 成员之一决定内容类型，不再用这些旧式 discriminator 和嵌套文件包装。互操作时应以目标 A2A 版本的固定 schema 为准，不能把旧 JSON 示例当作当前 wire contract。[固定版本 `a2a.proto`](https://github.com/a2aproject/A2A/blob/v1.0.1/specification/a2a.proto)与 [A2A 101 的 v0.3.0/v1.0 Part 对照](https://aiengineeringfromscratch.com/manual-a2a-101)

## 28.3 Artifact 作为 Task 的具体产物

Artifact 是 Agent 为一项 Task 产出的结果。它必须包含 `artifactId` 和一个或多个 Parts；`artifactId` 只要求在所属 Task 内唯一。`name`、`description`、`metadata` 和 `extensions` 是可选字段。一个 Artifact 可以由文本、文件内容、结构化 JSON 或这些形式的组合构成，具体取决于交付任务。[A2A Artifact 定义](https://a2a-protocol.org/v1.0.1/specification/)

回到供应商准入：Task 可以返回一份 Artifact，其中一个文本 Part 概述“检查了哪些证书、还缺哪些材料”，另一个 `data` Part 提供供采购系统读取的检查结果。例如，双方可以约定 JSON 包含 `expiryDate` 和 `missingItems`。这些键是教学示例里的业务 schema，不是 A2A 的固定字段；协议负责把这个 JSON 值装入 Part，不替接收方定义日期格式、缺项语义或通过条件。

| 对象 | 它承载的内容 | 关键标识 | 在本例中的作用 |
| --- | --- | --- | --- |
| Message | 通信内容和一轮往返 | `messageId` | 提交核对要求、补充文件或澄清问题。 |
| Part | Message 或 Artifact 中的一段内容 | 没有通用 Part ID | 分别装载文本、文件字节、URL 引用或 JSON 值。 |
| Artifact | 关联 Task 的交付结果 | `artifactId`，在该 Task 内唯一 | 返回可供采购人员阅读、也可供系统处理的检查结果。 |

状态说明和结果产物也要分开。TaskStatus 中附带的 Message 可以说明“正在比对”或“还需要一份材料”；实际交付结果则由 Artifact 及其中的 Parts 表示。若把整个结果只塞进状态文字，调用方就难以将“工作进展说明”与“任务产物”作为不同对象处理。A2A 的消息与 Artifact 设计正是为这两种用途提供不同容器。[A2A Messages and Artifacts 语义](https://a2a-protocol.org/v1.0.1/specification/)

## 28.4 Artifact 更新、分块与既有产物引用

较大的产物可以随任务更新逐块发出。`TaskArtifactUpdateEvent` 至少关联 `taskId`、`contextId` 和一个 Artifact；`append` 与 `lastChunk` 是可选标记。若 `append` 为 `true`，当前内容应追加到先前发送且 `artifactId` 相同的产物上；若 `lastChunk` 为 `true`，表示这是该 Artifact 的最后一块。[A2A TaskArtifactUpdateEvent 定义](https://a2a-protocol.org/v1.0.1/specification/)

想象 Agent 边检查文件边形成一份长报告：它可以先发出名为 `certificate-review` 的 Artifact，后续事件继续使用同一个 `artifactId` 并设置 `append: true`，让调用方把 Part 追加到同一产物。若又要交付一个独立的结构化结果，就使用另一个 `artifactId`。`lastChunk` 说明一个 Artifact 的分块到此结束，不代表整个 Task 已完成；Task 是否结束仍要看它自己的状态。A2A 101 手册用分块测试日志和独立 JSON 摘要展示了这种读法：日志通过同一 Artifact 的多次更新逐段增长，摘要则是另一项产物。这个捕获示例帮助理解对象关系，不要求所有服务都采用测试日志形式。[A2A 101：Artifact 与分块示例](https://aiengineeringfromscratch.com/manual-a2a-101)

此处只解释事件中各对象的含义，不展开事件通过 streaming 或 push 怎样到达、掉线后如何恢复；这些属于更新投递机制。对接双方还应针对其所用 binding 和实现核对具体的分块组装约定，尤其不要把未被协议明确定义的实现细节说成通用规则。

后续 Task 若要根据已有结果进行细化，新的 Message 可以用 `referenceTaskIds` 指向前序 Task。若要指出该 Task 内具体哪一个 Artifact，可按官方 Life of a Task 指南的建议，在 Part metadata 中携带 `taskId` 和 `artifactId`；但这是通过通用 metadata 达成的约定，不是 Part 的第五种内容类型，也没有标准 `ArtifactRef` 对象。协议指南还指出，跨 Task 的产物变更/版本关系由 Client 管理，A2A 没有一个自动追踪 Artifact 历史版本的内置字段。[Life of a Task：引用既有 Artifact](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/)

## 28.5 文件引用与结构化载荷的边界

`raw` 与 `url` 都可以承载文件，但数据经过协议的方式不同。`raw` 把字节放进 Part；在 JSON 中要先做 base64 编码，因而更适合文件大小和载荷限制允许内联传输的场景。`url` 只提供文件位置，不把文件内容包含在本次 Message 里；消费方必须能访问该 URL。URL 的有效期、访问凭证、下载方式和内容保留由服务或应用的约定决定，不能仅凭 Part 中有一个 URL 就假设对方可访问。

`data` 的灵活性也有边界。它能放任意 JSON 值，适合传递结构化的检查结果；但 A2A 不会由 `mediaType: "application/json"` 推断出必须有哪些键、如何校验日期，也不会自动拒绝缺字段的数据。双方若要交换可互操作的业务对象，仍需明确 schema 版本、必填字段和验证责任。若使用方只认定某一个 JSON 形状而不校验，就会把“传输成功”错当成“业务数据有效”。

最后，文件或 JSON 的结构正确也不代表内容可信或可以安全执行。`mediaType` 和 `filename` 是描述信息，`url` 是引用，`data` 是载荷容器；它们都不是来源证明、访问授权或恶意内容检测。A2A 的数据模型负责让双方用相同的外层结构交换内容，不替应用确认文件是否可访问、JSON 是否满足业务规则，或内容是否值得信任。理解这条边界，才能把 Message、Part 与 Artifact 当作可靠的协议对象来使用，同时把应用 schema 和内容治理留给真正负责它们的那一层。
