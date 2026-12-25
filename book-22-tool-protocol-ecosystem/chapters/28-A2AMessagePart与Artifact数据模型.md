# 第 28 章：A2A Message、Part 与 Artifact 数据模型

[第 27 章](27-A2ATask生命周期与多轮交互.md)讲了 Task 怎样跟踪一项工作。本章继续看实际交换的内容：采购方怎样把要求和文件发给供应商审核 Agent，Agent 又怎样把检查结果交回来。

A2A 用三个层次承载这些内容：Message 表示双方的一轮通信；Part 是 Message 或 Artifact 里面的一段具体内容；Artifact 是 Task 产出的交付物。看起来都能装文本或文件，但它们在流程中负责的事情不同。本章按 A2A v1.0.1 的数据模型说明。[A2A v1.0.1 规范](https://a2a-protocol.org/v1.0.1/specification/)

## 28.1 Message 的角色、关联与元数据

采购方给 Agent 发一条请求时，这条通信就是一个 Message。最先看三个字段：`messageId` 标识这条消息，`role` 表示它从哪一方发出，`parts` 承载消息内容。

- `messageId` 由创建这条消息的一方生成。采购方补发材料时，会有一条新的 Message，也就有新的 `messageId`。
- `role` 的 `ROLE_USER` 表示 Client 发给 Server，`ROLE_AGENT` 表示 Server 发给 Client。这里的 “USER” 是协议方向，不说明是谁亲自敲了这段文字，也不是账号角色或权限。
- `parts` 是消息正文的容器。一个 Message 可以同时包含说明文字和文件，例如“请核对保单有效期”以及一份保单 PDF。

Message 还可以有 `contextId` 和 `taskId`，表明它属于哪组交互或哪项工作；`referenceTaskIds` 可以列出相关的前序 Task。`metadata` 和 `extensions` 可携带双方约定的补充信息或扩展。它们都不能替代认证和授权；如果应用在 metadata 里自定义了字段，其他 A2A 服务也未必认识这些字段。[A2A Message 与 Role 定义](https://a2a-protocol.org/v1.0.1/specification/)

下面展示的是一个 Message 对象的数据模型片段，不是完整的 JSON-RPC 请求。它把一段文本和一个文件 URL 放在同一条消息里：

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

Message 用来发起工作、澄清问题或补充信息。Agent 可以在状态消息中说“还缺有效期证明”，但这类说明不是最终交付物。任务完成后，检查报告等结果通常由 Task 关联的 Artifact 承载。两者都能包含 Part，区别在于 Message 是通信，Artifact 是工作产物。[A2A Messages and Artifacts 语义](https://a2a-protocol.org/v1.0.1/specification/)

## 28.2 Part 的互斥内容类型与媒体信息

Part 是装一段内容的小容器。A2A v1.0.1 为它定义四种主体内容：文本 `text`、内联文件字节 `raw`、文件 URL `url` 和结构化 JSON `data`。一个 Part 必须且只能选择其中一种；如果同一条请求需要文字和文件，就把它们放成两个 Part，而不是把两种主体内容塞进同一个 Part。

| 字段 | 里面放什么 | 接入时检查什么 |
| --- | --- | --- |
| `text` | 一段字符串 | 文字本身是否完整、清楚；内容是否可信仍需另行判断。 |
| `raw` | 文件的原始字节 | JSON 中会把 bytes 编码为 base64；确认文件大小和载荷限制。 |
| `url` | 指向文件内容的位置 | 接收方能否按部署约定访问该 URL；此处只有引用，没有文件本身。 |
| `data` | 任意 JSON 值，例如对象或数组 | 双方是否约定了业务结构、字段含义和校验规则。 |

Part 还可带 `mediaType`、`filename` 和 `metadata`。例如，`mediaType: "application/pdf"` 告诉接收方发送方认为这是一份 PDF；`filename` 提供文件名。媒体类型能帮助程序选择解析方式，但不能保证 Agent 支持该格式，也不能证明内容实际符合标注。

比如，采购方使用 `raw` 时，文件字节随本次消息一起传输；改用 `url` 时，消息更小，但接收方必须能取得 URL 指向的文件。两者的可达性和传输方式不同，具体选哪种要根据文件大小、网络访问方式和双方合同决定。

`data` 也不会自动成为业务 schema。即使它的媒体类型是 `application/json`，A2A 仍不知道 `supplierId` 是否必填、到期日采用哪种格式、缺失证书应当怎样表示。接收方需要按双方约定验证结构和业务含义。[A2A v1.0.1 Part 定义](https://a2a-protocol.org/v1.0.1/specification/)

## 28.3 Artifact 作为 Task 的具体产物

Task 用来跟踪一项工作；Artifact 用来承载这项工作产生的结果。比如 Agent 完成供应商证书核对后，可以返回一份可供采购人员阅读的报告，也可以返回一份采购系统能继续处理的 JSON 结果。这些都是 Task 的产物，可通过 Artifact 交付。

Artifact 必须有 `artifactId` 和至少一个 Part。`artifactId` 在所属 Task 范围内唯一；`name`、`description`、`metadata` 和 `extensions` 可以提供额外说明。Artifact 里的 Part 仍使用上一节的四种内容类型，因此报告可以是文字、文件或结构化数据。[A2A Artifact 定义](https://a2a-protocol.org/v1.0.1/specification/)

采购方和服务方可以另行约定 JSON 结果里包含 `expiryDate`、`missingItems` 等字段。A2A 只负责把这些 JSON 内容放进 Artifact 的 Part，不负责规定日期怎么写、缺项怎样编码或什么条件算审核通过。调用方必须检查这些业务字段，不能只因为 Artifact 格式正确就接纳结果。

把几个对象放在一起记：

- Message：采购方发起核对、补充文件或询问进度。
- Part：Message 或 Artifact 内部的一段文本、文件或结构化数据。
- Task：被持续跟踪的一项审核工作。
- Artifact：这项审核交付的检查报告或机器可读结果。

状态说明和交付物也要分开。TaskStatus 中的 Message 可以说明“正在检查”或“还缺一份文件”；完成后的审核结果则由 Artifact 表示。前者用于沟通进展，后者用于取回工作成果。

## 28.4 Artifact 更新、分块与既有产物引用

如果报告很大或 Agent 边处理边生成内容，它可以通过 `TaskArtifactUpdateEvent` 报告 Artifact 已生成或更新。事件包含 `taskId`、`contextId` 和 Artifact；还可以带 `append` 与 `lastChunk`。

- `append: true` 表示把当前 Artifact 内容追加到先前发送、且 `artifactId` 相同的 Artifact 中。
- `lastChunk: true` 表示当前是这个 Artifact 的最后一块。

例如，Agent 分段生成一份长审核报告，可以在多个更新里继续使用同一个 `artifactId`，让 Client 按追加语义组装内容。如果它另行交付一个机器可读 JSON 结果，则使用不同的 `artifactId`。`lastChunk` 只表示这个 Artifact 的内容块已结束，不表示 Task 已完成；Task 是否结束仍看 Task 自己的状态。[A2A TaskArtifactUpdateEvent 定义](https://a2a-protocol.org/v1.0.1/specification/)

如果后续任务要基于旧结果继续处理，Client 可以在新 Message 的 `referenceTaskIds` 中引用前一个 Task。若要进一步指出旧 Task 中的哪一个 Artifact，A2A Life of a Task 指南建议把 `taskId` 和 `artifactId` 放在 Part 的 metadata 中。这是双方对 metadata 的约定，不是 Part 的新内容类型，也没有一个内置的通用 Artifact 引用对象。跨 Task 的 Artifact 版本关系也由 Client 管理；A2A 不会自动替调用方判断哪一版结果是最新且可接受的。[A2A Life of a Task：引用和跟踪 Artifact](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/)

本节只解释事件和产物之间的关系。更新怎样送达、断线后怎样恢复，属于后续异步更新章节；接入时要结合服务声明、binding 和实现检查分块处理，不要把某个 SDK 的实现方式误当作所有 A2A 服务都必须采用的规则。

## 28.5 文件引用与结构化载荷的边界

`raw` 和 `url` 都能表示文件，但传输过程不同：`raw` 把文件字节放进请求载荷；`url` 只把文件的位置放进请求，接收方还要访问该地址。选用 URL 时，双方需要约定地址有效多久、谁能访问、文件何时删除，以及请求使用什么身份。一个能解析的 URL 也不代表文件内容可靠。

结构化 `data` 适合让系统读取检查结果，但格式可解析不等于符合业务要求。服务方和调用方应约定 schema 版本、必填字段、日期和金额格式、错误表示，并由接收方在进入业务流程前校验。若检查结果不符合约定，要能拒绝、补问或转人工处理。

最后记住：`mediaType`、`filename`、`url` 和 `data` 都是数据交换合同的一部分，不是文件来源证明、访问授权或恶意内容检测。A2A 统一了外层数据容器；文件可不可达、载荷是否符合业务 schema、内容是否可信，仍由具体应用和安全控制负责。

## 本章面试题

**Q1：A2A Message 的角色、关联与元数据包含什么？**
回答要点：消息含 role（用户/Agent 等）、parts（内容块）、messageId、taskId/contextId 关联以及扩展元数据；用于在任务上下文中传递指令/输入/回复。字段按规范版本，元数据需校验/限制以免注入/泄露。

**Q2：Part 的互斥内容类型与媒体信息是什么？**
回答要点：Part 可表示文本、文件/URL、结构化数据等不同类型（具体字段/类型按规范）；带 mediaType/文件名/元数据用于客户端选择解析/展示。一个消息可有多个 parts，各自的内容/类型/大小需校验。

**Q3：为什么 Part / 文件内容可能是提示注入面？**
回答要点：外部 Agent 的消息、网页、文档、图像/音频可携带指令或恶意内容；客户端/Agent 应视作不可信输入，只作为数据进入上下文/需来源标签，不能改变本地系统指令、工具权限或自动执行。

**Q4：Artifact 在 A2A 中是什么？**
回答要点：Artifact 是 Task 产出的具体结果/交付物（文档、结构化结果、文件、报告等），与 Task 关联、可带名称/描述/parts/元数据；它区别于过程消息/状态，需版权/完整性/来源/验收管理。

**Q5：Artifact 更新、分块与引用怎样处理？**
回答要点：长/大 Artifact 可能分块或多次更新，需 artifact ID/索引/版本/完成标志；客户端拼装并校验完整性/顺序/媒体类型，避免把部分产物当最终。引用既有产物用 URI/ID/版本，避免复制失配。

**Q6：文件引用与结构化载荷边界是什么？**
回答要点：文件/URL 引用只给位置/媒体信息，客户端需权限/下载/校验，不保证内容可信或可用；结构化载荷可直接解析但需 schema/大小/注入校验。大文件应引用而非塞消息，结合访问控制/保留。

**Q7：Message、Part 与 Artifact 的关系怎样区分？**
回答要点：Message 是交互内容（指令、输入、回复），Part 是消息内容块；Artifact 是任务交付物（与任务关联、可能多块/更新）。不要把过程消息当结果，也不要把 Artifact 自动当已验证/正确。

**Q8：多模态 A2A 消息需哪些额外处理？**
回答要点：媒体类型/大小/分辨率/音频视频/文件格式、内容安全/隐私/版权、URL 权限/过期、文字提取/引用；Agent 可能只支持部分模态，需协商/拒绝/降级，避免把任意文件交给工具/模型。

**Q9：A2A Message/Artifact 的隐私与保留是什么？**
回答要点：内容可能含个人信息/合同/凭据/企业数据，跨组织传输需授权/最小化/加密/保留/删除；日志/trace 不默认保存全部。接收方遵守来源限制，权限撤销/删除要传播。

**Q10：怎样评估 A2A 数据结构实现？**
回答要点：测多 Part/类型、缺失/超大/非法媒体、schema/元数据、Artifact 分块/更新/引用、任务关联、注入内容、跨组织权限/删除和客户端渲染；不能只测纯文本单消息。
