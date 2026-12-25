# 第二十二册第 27 章：A2A Task 生命周期与多轮交互证据

核验日期：2026-12-07

## 本章核验点

1. A2A `SendMessage` 可以返回直接 Message，也可以返回 Task。Task 用于可跟踪的工作，但协议不设统一持续时长阈值；实现可以采用 message-only、task-generating 或混合模式。
2. `messageId` 标识由消息创建方生成的一条 Message；新 Task 的 `taskId` 由 Server 生成，Client 携带 `taskId` 时必须引用已有 Task。`contextId` 将相关 Task 与 Message 逻辑分组，Agent 可用它维护内部上下文，也可设置过期/清理；协议 ID 不保证完整上下文已保存。
3. 新 Message 可携带现有 `taskId` 继续/细化尚未终结的任务；只带 taskId 时 Server 从 Task 推断 contextId；两者都提供时必须一致。`referenceTaskIds` 用于显式引用相关的旧任务。终态 Task（COMPLETED、FAILED、CANCELED、REJECTED）不能接收后续消息；完成后的 refinement 应作为同一 context 下的新交互/新 Task。
4. A2A v1.0.1 的 TaskState 包括 UNSPECIFIED、SUBMITTED、WORKING、INPUT_REQUIRED、AUTH_REQUIRED、COMPLETED、FAILED、CANCELED、REJECTED。INPUT_REQUIRED 与 AUTH_REQUIRED 是中断等待类别；AUTH_REQUIRED 在任务内授权章节也涵盖调用方获取凭证或人工授权条件。TaskStatus 中 `state` 必需，`message` 和 `timestamp` 可选。
5. Task history 是可选字段，并非所有消息或任务创建前消息都保证保存；流断开重连也可能错过状态消息。`historyLength` 为 0 请求不返回历史；正数是最近消息上限；省略表示客户端不设上限，但服务端返回数量按实现决定。完整审计、保留周期和重放仍应由应用单独设计。
6. `TASK_STATE_COMPLETED` 表示协议报告的任务成功结束，不证明交付物的业务正确性或质量。

## 主要证据

| 证据级别 | 来源 | 支持的结论 |
| --- | --- | --- |
| A：当前版本化规范 | [A2A Protocol v1.0.1 Specification](https://a2a-protocol.org/v1.0.1/specification/) | SendMessage 返回类型；Task/Message/TaskStatus/TaskState；ID 生成和匹配语义；AUTH_REQUIRED；终态消息限制；任务历史与 historyLength。 |
| A：协议流程指南 | [Life of a Task](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/) | Message 与 Task 的实现模式、任务细化、终态不可重启及相关交互放入同一 context。 |

## 证据边界

- 规范枚举和交互规则不代表每个任务必须经过同一条固定状态路线；具体工作何时建 Task、何时请求输入或由哪个 Agent 执行，取决于服务与应用设计。
- Context 关联不等于 Agent 必须保存全部历史；实际可用的 Task history、Artifact 生命周期、清理策略和审计保留期限需查看服务合同或另外设计。
- 本轮未运行 A2A Client/Server 或状态机测试；正文讲解的是协议模型，没有声称某个 Agent 实现符合规范。
