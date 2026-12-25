# 第 23 章：Gemini Interactions：跨轮状态与恢复边界 章节大纲

## 本章中心思想

Agent 正在处理工单 742：先查工单，再准备添加一条评论并总结。它刚请求工单系统写入评论，宿主进程就在此时断线。重连后，模型的对话、SSE 事件、未完成的生成和评论写入，可能处在四种不同状态。

## 小节中心思想与知识范围

## 23.1 一次断线，先确定要恢复哪件事

中心思想：先把问题说具体：你是要让模型继续读之前的对话、继续接收事件、继续没生成完的答复，还是确认工单评论是否已经提交？每个问题都要查不同的标识或系统：

## 23.2 选择由谁保存对话历史

中心思想：如果使用有状态续接（stateful），应用保存前一轮已完成 Interaction 的 ID，并在下一轮请求中传入 <code>previous_interaction_id</code>。

## 23.3 模型提出工具调用后，外部动作仍由宿主负责

中心思想：工单 742 的模型回复中出现 <code>function_call</code> step，表示模型请求宿主调用 <code>add_comment</code>。

## 23.4 Thought summary 可以没有，signature 不要自行改写

中心思想：Thinking 模型的 Interaction 会在 steps 中返回独立的 <code>thought</code> step。它的 <code>summary</code> 是可选的简要摘要，可能为空，也不等同于完整的内部推理过程。

## 23.5 流式断开和后台运行是两种连接方式

中心思想：设置 <code>stream=true</code> 后，Interactions API 用服务器发送事件（SSE）逐步返回状态和 steps。文本和函数参数可能分多次到达；参数要累积完整后才能解析和执行。

## 23.6 输出上限太低，会把思考和答复一起截断

中心思想：<code>max_output_tokens</code> 是这次响应的硬上限，thinking token 也计入其中。如果模型在思考期间就用完上限，状态可能是 <code>incomplete</code>，用户看到的答复可能被截断甚至为空；已经生成的 thinking token 仍可能计费。

## 23.7 存储期限决定对话历史能不能取回

中心思想：Interactions 默认使用 <code>store=true</code> 保存资源，以支持服务端续接和后台运行。当前官方文档列出付费层保留 55 天、免费层 1 天；付费项目可选择 7、14、28 或 55 天的窗口，并能按 ID 删除记录。

## 23.8 面试回答：断线后如何避免重复操作

中心思想：如果面试官问“Gemini Agent 写工单时断线，怎么恢复”，可以这样答：

## 本章面试题

中心思想：本节提供 Harness/Runtime、工具/权限/状态、评估/恢复和 Provider 合同的机制、设计与故障题，并给回答要点。
