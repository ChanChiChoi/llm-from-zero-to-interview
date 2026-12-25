# 第二十册第二章：Runtime 状态与所有权公开证据

检索日期：2026-12-07。这里记录 API/SDK 合同和观测规范的事实边界，供章节区分会话历史、运行恢复、工作区现状、执行回执与任务验收使用。

## Agents API、Agents SDK 与 Responses API 的托管责任

- OpenAI 当前 Agents 文档把 Agents API、Agents SDK、Responses API 列为不同入口：Agents API 运行托管 harness 并保存 session 配置、turns 和 items；SDK 的 runner 在应用中运行循环，应用控制部署、存储、审批和运行时集成；Responses API 可直接调用模型，也可由应用据此构建 Agent。
- 文档明确提醒 Agents API session、SDK session、Responses conversation 和 sandbox 是不同资源；其运行环境和工具执行也不同。
- 来源：[OpenAI Agents runtime options](https://developers.openai.com/api/docs/guides/agents)，[Agents API overview](https://developers.openai.com/api/docs/guides/agents-api/overview)（官方文档，检索于 2026-12-07）。
- 边界：这是 OpenAI 当前公开产品合同；应用业务验收、workspace 真值和特定外部副作用的对账规则仍要按应用设计，不能从“保存 session”推断它们已自动恢复。

## Session 与身份验证

- OpenAI Agents SDK Sessions 文档说明，SQLite session id 用于选择会话历史，不认证用户，也不授权访问。应用须对每次会话访问授权并保护数据库文件、存储和备份；文档另说明 SQLite backend 不验证存储行的真实性，也不检测外部篡改、删除、重排或重放。
- 来源：[OpenAI Agents SDK — Sessions](https://openai.github.io/openai-agents-python/sessions/)（官方 SDK 文档，检索于 2026-12-07）。
- 边界：这是 SQLite session backend 的公开信任边界；其他存储后端要按各自合同核查。

## RunState 与恢复范围

- OpenAI Agents SDK RunState 文档把 `RunState` 描述为可序列化的 Agent 运行快照与人工审批暂停/恢复边界，包含继续一次中断运行所需的信息，例如上下文、用量、中断状态、模型响应和审批状态。
- 来源：[OpenAI Agents SDK — Run State](https://openai.github.io/openai-agents-python/ref/run_state/)（官方 API 参考，检索于 2026-12-07）。
- 边界：该对象只界定 SDK run 的恢复能力；不证明外部文件、远程进程、API 副作用或业务任务验收已自动恢复。

## GenAI trace 字段的数据敏感性

- OpenTelemetry GenAI spans 文档已迁移到独立 `semantic-conventions-genai` 仓库，当前文档标记为 Development。其 span 字段表把部分输入/输出消息、系统指令、工具定义列为 Opt-In；对生成输出内容及工具定义还提醒可能含敏感信息。
- 来源：[OpenTelemetry GenAI semantic conventions — spans](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)（开发中约定，检索于 2026-12-07）。
- 边界：这是开发中的可观测字段约定，不是强制数据采集规则；字段是否启用、脱敏和保留仍由部署方决定。

## Provider/API 的地域能力差异

- 阿里云 Model Studio 的 Qwen3.7 Plus 能力页面标记最近更新于 2026-12-04，并按地区和 deployment scope 分列能力。Virginia 的 Global scope 列出 Structured Output 和 Web Search 支持；同区域 US scope 将两项列为不支持。
- 来源：[Alibaba Cloud Model Studio — Qwen3.7 Plus](https://www.alibabacloud.com/help/en/model-studio/qwen3-7-plus)（供应商官方文档，页面更新于 2026-12-04，检索于 2026-12-07）。
- 边界：能力表随版本和地域变化；调用前应以实际 endpoint、部署范围和当前合同复核，不把它外推成所有 Provider 的行为。
