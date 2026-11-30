# 第 27 章 A2A Task 生命周期与多轮交互

本章围绕 A2A 如何将一轮消息延伸为可跟踪任务，说明 Message 与 Task 的返回差异、任务标识的作用、状态类别和后续交互方式。中心是调用双方共享的 Task 合同；不同 Agent 何时创建任务由其能力和应用策略决定，规范不设统一时长阈值，也不定义任务内部的计划。

## 27.1 立即消息与可跟踪任务

本节辨析即时、自包含交互可以用 Message 表达，而需要持续跟踪、更新或额外输入的工作可以由 Task 承载。官方指南用简单交互与有状态任务说明这一差别，但不存在规定“超过多少秒必须建 Task”的通用门槛；实现可以选择 message-only、task-generating 或混合模式。

## 27.2 messageId、taskId 与 contextId 的不同范围

本节明确 messageId 标识单条消息，taskId 标识服务端创建的特定工作，contextId 将多个 Task 与独立 Message 组织在同一交互上下文。referenceTaskIds 可让新消息引用前序任务；这些标识建立协议关联，不意味着客户端必然共享远端内部记忆或完整对话历史。

## 27.3 Task 状态：处理中、等待与结束

本节完整组织 A2A v1.0 的状态模型：SUBMITTED 与 WORKING 表示任务已接收或正在处理；INPUT_REQUIRED 与 AUTH_REQUIRED 表示需要外部输入或授权的中断；COMPLETED、FAILED、CANCELED 与 REJECTED 是终态，UNSPECIFIED 是枚举零值。需区分任务状态、状态附带的 Message 和状态更新时间，避免把等待输入误认为失败或把 completed 当成结果质量保证。

## 27.4 多轮交互、任务细化与终态不可重启

本节讨论在相同 contextId 下通过新 Message 继续交互、引用原任务并据其结果发起 refinement 的语义。进入终态的 Task 不会重新启动；后续修改应创建新 Task 并保留关联，而不是覆写旧任务状态，以便调用方区分原始交付与新的工作请求。

## 27.5 Task 历史与协议上下文的边界

本节区分可查询的 Task history、独立 Message 与 contextId 的逻辑分组作用，并说明规范不保证所有通信 Message 都持久写入任务历史。应用如需完整审计或可重放上下文，须单独明确保留和读取合同，不能从 contextId 的存在推导出服务端保存完整对话。
