# 第 28 章 A2A Message、Part 与 Artifact 数据模型

本章解释 A2A 如何把通信回合、承载内容的片段和任务交付物分成不同对象，使文本、文件引用与结构化数据能够进入统一协议合同。章节以 v1.0.1 规范模型为准，重点区分“向对方说什么”与“任务产出了什么”，不把 Part 的格式声明误当成内容可信或可安全执行的保证。

## 28.1 Message 的角色、关联与元数据

本节说明 Message 由 messageId、role、一个或多个 Parts 组成，并可关联 contextId、taskId、扩展和 metadata。ROLE_USER 与 ROLE_AGENT 表明协议消息的发送方；关联字段帮助确认消息属于哪个上下文或任务，但不提供权限判断，也不保证消息自动写入 Task history。

## 28.2 Part 的互斥内容类型与媒体信息

本节覆盖 Part 的四类互斥承载方式：文本、内联原始字节、URL 文件引用或 JSON 结构化 data，以及 filename、mediaType 和 metadata 等描述字段。一个 Part 只能选择一种主体内容；媒体类型有助于解释载荷类型，但不保证接收方支持、能解析或应信任该内容。

## 28.3 Artifact 作为 Task 的具体产物

本节说明 Artifact 通过 artifactId、可选名称/描述、一个或多个 Parts 与 metadata 表达任务的实际交付物。它与一般消息中的说明或进度文本不同：Artifact 附属于 Task 并承载可检索结果；artifactId 在单个任务内唯一，不应与 taskId、messageId 或文件 URI 混用。

## 28.4 Artifact 更新、分块与既有产物引用

本节讨论 TaskArtifactUpdateEvent 如何报告产物生成或更新，以及 append、lastChunk 对增量内容重组的含义。它还梳理后续 Task 引用既有 Artifact 或说明产物变化时的对象关系；此处只界定协议数据和关联，更新投递、断线恢复与数据留存放在异步交互章。

## 28.5 文件引用与结构化载荷的边界

本节区分内联 bytes 与 URL 引用带来的传输/可达性差异，以及任意 JSON data 的灵活性与调用方校验责任。协议提供内容容器，不保证文件 URL 可访问、其内容无恶意或符合业务 schema；服务端请求伪造、内容注入和数据来源治理由安全章节处理。
