# 第 24 章：Claude Sonnet 5.5 工具回合中的状态续接与拒答处理 章节大纲

## 本章中心思想

本章用 Claude Messages API 的 `claude-sonnet-5-5` 作为例子，解决一个写代码的 Agent 经常遇到的问题：模型刚调用完工具，服务断开了；恢复后，应用怎样接着对话，又怎样确认文件确实改了、测试确实跑了？

## 小节中心思想与知识范围

## 24.1 一次工具调用里，模型和宿主各做什么

中心思想：模型不会直接替应用运行自定义工具。它返回一个结构化的 `tool_use`，表示“我想调用这个工具，并使用这些参数”。宿主程序收到后，才负责检查权限、执行操作，再把结果用对应的 `tool_result` 发回模型。

## 24.2 续接时保留接口返回的消息块

中心思想：Sonnet 5.5 的一条 assistant 消息可能由不同类型的内容块组成，例如 `thinking`、`redacted_thinking`、`tool_use` 和 `text`。

## 24.3 Sonnet 5.5 的 thinking 设置和工具选择

中心思想：如果应用升级后仍发送 `thinking: {"type": "disabled"}`，Sonnet 5.5 会返回 400。若需求是“不在第一次工具调用之前先做一段 upfront thinking”，应使用 `thinking: {"type": "between_tools"}`。

## 24.4 拒答和 fallback 是两种不同的结果

中心思想：拒答不等于网络请求失败。Anthropic Messages API 可以正常返回 HTTP 200，同时把 `stop_reason` 设为 `refusal`。

## 24.5 把一次工单验收到同一个版本上

中心思想：面试官问“断线后怎样继续这个 coding-agent 任务”，可以按以下顺序回答：

## 本章面试题

中心思想：本节提供 Harness/Runtime、工具/权限/状态、评估/恢复和 Provider 合同的机制、设计与故障题，并给回答要点。
