# Claude Sonnet 5.5 thinking 状态续接与拒答路由证据

核对日期：2026-12-07。用于第二十册第二十四章。以下内容来自 Anthropic 当前公开文档，是接口合同核对，不代表对实际 endpoint、SDK 或其他云平台的本地实测。

## 官方接口事实

- Claude API 的模型 ID 为 `claude-sonnet-5-5`；adaptive thinking 默认开启，Claude API 的默认 effort 为 `high`。Sonnet 5.5 不接受 `thinking.type=disabled`；`thinking.type=between_tools` 是关闭 upfront thinking 的方式，在 `low`、`medium`、`high` 下可用，和 `xhigh`、`max` 一起使用会返回 400。该模式还不接受 `display`、`budget_tokens` 和 `block_binding` 等附加 thinking 字段。工具之间的进度更新仍以 `thinking` block 返回。
- Sonnet 5.5 不支持 `tool_choice=any` 或指定单个 tool；这两类强制选择返回 400。`auto` 与 `none` 可用。严格 schema 用于约束参数形式，不能替代应用自身的权限检查。
- Client tools 的调用流程由应用执行：模型返回 `tool_use`，应用运行工具，再用匹配 `tool_use.id` 的 `tool_result` 把结果送回。Anthropic server tools 运行在 Anthropic 服务端，执行位置不同。
- Sonnet 5.5 的 thinking block 应在工具回合中按原顺序和原内容传回。前缀检查覆盖 `system`、tools 与此前所有消息；前缀不匹配可能返回 400，也可能由 API 丢弃不匹配的 block 后继续。无法读取某 thinking block 的模型切换可能静默丢弃 block。Sonnet 5.5 生成的 blocks 还与原账户或关联账户绑定。
- Refusal 是正常的 HTTP 200 响应，通过 `stop_reason="refusal"` 标识；`stop_details.category` 可为 null。Server-side fallback 是带 beta 配置的路由能力，适用范围依 API surface、模型和类别而定；安全分类器 refusal 可触发它，限流、过载或服务端错误不会触发这条路由。
- 开启 fallback 后，应读取响应中的实际 `model`、fallback block 和 `usage.iterations`。流式请求可能在开始响应后才发生路由变化，最终事件需用于识别实际服务模型和尝试记录。

## 来源

- [What's new in Claude Sonnet 5.5](https://platform.claude.com/docs/en/models/sonnet-5-5/whats-new-sonnet-5-5)：model ID、thinking 模式迁移、进度 block、强制工具选择和 thinking block 模型/前缀关系。
- [Thinking](https://platform.claude.com/docs/en/build-with-claude/thinking)：thinking 配置和工具回合说明。
- [Preserved thinking](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking)：消息块续接、模型切换和账户/平台边界。
- [Prefix checks on thinking blocks](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks)：前缀比较范围、400 与静默丢弃两种情况及显式行为控制。
- [Tool use with Claude](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)：client tool 与 server tool 的执行归属及 `tool_use` / `tool_result` 往返。
- [Refusals and fallback](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback)：拒答字段、fallback beta 范围、触发条件和响应/流式尝试记录。

## 证据边界

这些资料说明 Anthropic 当前发布的 API 行为，不保证其他 provider、云托管 surface 或未来版本具有相同合同。本章不声明已调用实际 API 或运行 SDK 示例。应用仍须以运行时收到的完整响应、宿主工具执行回执、当前工作区状态和验收结果判断任务是否完成。
