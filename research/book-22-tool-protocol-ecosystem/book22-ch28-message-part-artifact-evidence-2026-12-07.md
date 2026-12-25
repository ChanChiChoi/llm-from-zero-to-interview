# 第二十二册第 28 章：A2A Message、Part 与 Artifact 证据

核验日期：2026-12-07

## 本章核验点

1. `Message` 必需字段是 `messageId`、`role`、`parts`；`ROLE_USER` 表示 Client 到 Server，`ROLE_AGENT` 表示 Server 到 Client。`contextId`、`taskId`、metadata、extensions、referenceTaskIds 等支持关联或扩展，不等于认证或授权字段。
2. A2A v1.0.1 `Part` 恰好包含一种主体内容：`text`、`raw`、`url` 或 `data`。`raw` 是 bytes，JSON 序列化时使用 base64；`url` 指向文件内容；`data` 可以是任意 JSON 值。Part 还可带 `metadata`、`filename`、`mediaType`，这些描述字段不验证载荷真实性、业务 schema 或对端解析能力。
3. `Artifact` 表示 Task 的产出，必需 `artifactId` 和至少一个 Part；`artifactId` 在所属 Task 内唯一。文本、文件、结构化 JSON 都可通过 Parts 交付，具体业务字段由应用另行约定。
4. `TaskArtifactUpdateEvent` 关联 `taskId`、`contextId` 和 Artifact。`append: true` 表示对先前同 `artifactId` 的 Artifact 内容追加；`lastChunk: true` 表示该 Artifact 的最后一块，不等同于 Task 完成状态。
5. 后续交互可用 Message 的 `referenceTaskIds` 指向旧任务。官方 Life of a Task 指南建议在 Part metadata 中提供 `taskId`/`artifactId` 以进一步明确既有 Artifact；这是 metadata 约定，协议没有专用的通用 ArtifactRef 对象。跨 Task 的 Artifact 版本链由 Client 管理，不是 A2A 自动追踪能力。
6. 文件 URL 可达性、访问身份、有效期、内容安全以及 JSON 业务 schema 校验属于应用/部署合同，不能从 Part 的外层类型推出。

## 主要证据

| 证据级别 | 来源 | 支持的结论 |
| --- | --- | --- |
| A：当前版本化规范 | [A2A Protocol v1.0.1 Specification](https://a2a-protocol.org/v1.0.1/specification/) | Message、Role、Part、Artifact 和 TaskArtifactUpdateEvent 的字段及语义；Part 的 oneof 内容和媒体元数据；Artifact ID 的唯一范围。 |
| A：协议流程指南 | [Life of a Task](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/) | 既有 Artifact 引用示例、Part metadata 约定、Client 负责管理跨任务产物版本。 |

## 证据边界

- 规范定义数据容器和事件字段，不规定采购审核报告 schema、文件 URL 生命周期、文件授权方式或内容可信等级。
- `append` 和 `lastChunk` 的协议说明未替具体客户端实现提供断线恢复保证；更新的投递和持久化策略应以所用 binding/实现及后续异步更新章节为准。
- 本轮未运行 A2A 服务、文件下载或载荷 schema validator；示例数据仅用于说明数据模型。
