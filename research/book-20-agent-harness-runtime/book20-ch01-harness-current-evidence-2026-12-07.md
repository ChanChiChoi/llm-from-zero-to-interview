# 第二十册第一章：Harness 的公开实现证据

检索日期：2026-12-07。以下资料用于支撑“模型提议、运行时控制、工具执行、状态与验收应分开理解”这一教学说明。公开 SDK 只代表相应实现，不是行业统一接口。

## 运行循环与停止条件

- OpenAI Agents SDK 的 `Running agents` 文档描述了一个具体循环：调用当前 Agent 的模型；若输出为最终答复则返回；若请求 handoff 则切换 Agent 和输入；若包含工具调用则执行并把结果附回，再继续循环。超过 `max_turns` 会引发 `MaxTurnsExceeded`。这支持把工具结果、最终答复和轮数上限作为不同运行分支来讲解。
- 来源：[OpenAI Agents SDK — Running agents](https://openai.github.io/openai-agents-python/running_agents/)（官方文档，检索于 2026-12-07）。
- 边界：这说明该 SDK 的公开行为，不足以证明其他 SDK 具有相同接口或控制顺序。

## Trace 内容与敏感数据

- OpenAI Agents SDK 的 tracing 文档把一次工作流记录为 trace，并以 span 组织执行片段。文档指出，生成 span 和函数调用 span 可能保存输入与输出；当前文档说明 `trace_include_sensitive_data` 默认值为 `True`，可设置为 `False`。其文档还提醒，自定义处理器的脱敏失败不自动保证后续 exporter 收不到原始数据。
- 来源：[OpenAI Agents SDK — Tracing](https://openai.github.io/openai-agents-python/tracing/)（官方文档，检索于 2026-12-07）。
- 边界：具体默认值和处理管线属于该 SDK 的当前公开实现；不能当作其他产品默认值。日志设计仍需单独评估字段、访问和保留策略。

## 工具调用经过的运行时管线

- OpenAI Agents SDK 的工具文档说明，直接调用装饰工具暴露的原始 Python 函数会绕过该 SDK 工具运行时中的 schema 校验、上下文注入、guardrail、超时、失败处理和 tracing。
- 来源：[OpenAI Agents SDK — Tools](https://openai.github.io/openai-agents-python/tools/)（官方文档，检索于 2026-12-07）。
- 边界：这里描述的是该 SDK 的包装函数行为，不表示所有工具框架都以相同方式实现。

## 用户确认与执行隔离

- OpenCode `dev` 分支的 `SECURITY.md` 明确说明当前项目不为 Agent 提供 sandbox；其权限系统旨在让用户了解并确认命令或文件操作，不提供安全隔离。该文档建议需要真正隔离时在 Docker 容器或虚拟机中运行。
- 来源：[OpenCode `SECURITY.md`（dev 分支）](https://github.com/anomalyco/opencode/blob/dev/SECURITY.md)（官方仓库文件，检索于 2026-12-07）。
- 边界：`dev` 分支内容会变化；这只是该项目的安全边界声明，不证明某个容器配置已正确加固，也不能外推到其他产品。

## 固定工作流与动态 Agent 的选择

- Anthropic 的文章把预定义代码路径中的 LLM/工具编排称为 workflow，把由模型动态决定过程和工具使用称为 agent，并建议先采用最简单可行的方案；文章指出复杂度可能带来延迟与成本的交换。
- 来源：[Anthropic — Building effective agents](https://www.anthropic.com/research/building-effective-agents)（2024-12-19 发布，检索于 2026-12-07）。
- 边界：页面明确提示 2024 年所描述的工具生态已发生变化。因此本章只引用架构区分和取舍原则，不据此陈述当前产品功能或市场状态。
