# 第十九册第十章：Agent 执行与审计证据

研究日期：2026-12-04

本记录保存本章实质修改涉及的外部事实、当前实现和证据边界，不记录正文编辑流水。

## Trace 内容采集与脱敏

- OpenTelemetry GenAI spans 当前语义约定标记为 Development。提示词、模型输入/输出、工具定义/参数/结果、检索查询等内容采集由显式 opt-in 控制；常规默认路径不采集内容。生产环境可把内容单独存放并仅在 trace 中记录受控引用。来源：[GenAI semantic conventions: spans](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)。证据类型：规范仓库当前文本；状态可能变化，实施时须按版本复核。
- OpenAI Agents SDK 当前 tracing 文档称 `trace_include_sensitive_data` 默认值为 `True`，关闭后会省略相应模型输入/输出等内容。来源：[Agents SDK tracing](https://openai.github.io/openai-agents-python/tracing/)。证据类型：产品 SDK 当前公开文档；仅适用于其当前实现，不代表其他 SDK 默认值。
- 同一 SDK 文档说明 trace processors 是独立观察者：一个处理器回调失败不会阻止其他处理器继续运行；`add_trace_processor()` 也会保留默认 OpenAI exporter。因此，仅把 redactor 注册在 exporter 前面不能构成失败关闭的脱敏链路。需要脱敏成功后才发送时，应以应用自有 exporter 将复制、脱敏、发送放进同一个回调，且在序列化或脱敏失败时丢弃该批次。来源同上。证据类型：产品实现文档；需按锁定 SDK 版本复核。

## Agent 工作流评估

- OpenAI 当前 Agent workflow evaluation 指南建议用单次 trace 定位偏离预期的位置（例如工具、参数或审批），再将代表性输入及已观察失败整理为可重复评估；最终回答和重要中间动作都可设置检查，并在改动前后使用相同样本复跑。来源：[Evaluate agent workflows](https://developers.openai.com/api/docs/guides/agent-evals)。证据类型：官方流程指导，不定义具体项目的业务真值、分母、安全放行阈值或统计结论。

## 事务授权与外部副作用

- OWASP Transaction Authorization 指南强调授权过程按顺序完成、授权数据不能在确认后被修改，并在实际执行交易前再次核验授权。这支持正文对“确认要绑定当前对象与参数版本，执行前仍需鉴权”的工程要求。来源：[Transaction Authorization Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Transaction_Authorization_Cheat_Sheet.html)。证据类型：安全工程指导，不证明某一系统已落实控制。

## 证据使用边界

以上资料支撑 trace 采集边界、当前 SDK 行为、评估流程和事务授权设计。它们不能证明目标 Agent 的真实任务成功率、权限安全性、回放完整性或生产效果；这些需要由项目自己的执行日志、业务后端状态、授权事件和代表性回归样本核验。章节中的五条审计轨迹及数值是合成教学数据，不是上述资料中的实验结果。
