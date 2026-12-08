# 第 20 册第 7 章：上下文管理与记忆压缩的当前资料与适用边界

核对日期：2026-12-07

本记录保存本章精修涉及的新资料事实、实践视角和来源边界。厂商 API 合同仅适用于对应接口、文档版本与平台；研究基准结果仅适用于论文声明的任务和设置。

## OpenAI 会话与请求输入

来源：[OpenAI Agents SDK Sessions](https://openai.github.io/openai-agents-python/sessions/)、[OpenAI Agents API 概览](https://developers.openai.com/api/docs/guides/agents-api/overview)、[OpenAI API Counting tokens](https://developers.openai.com/api/docs/guides/token-counting)

- Agents SDK 启用 session 后，runner 默认将读取的会话历史与本轮新输入合并；`session_input_callback` 可在调用模型前筛选或调整输入条目。筛选旧历史本身不会把它们重新保存为新消息。
- Agents SDK `SQLiteSession` 文档说明，session ID 用于选择历史记录，不负责认证用户或授权用户访问；应用需自行校验归属并保护数据库及备份。
- 当前 Agents API 概览将其描述为 OpenAI 托管的 harness，由服务端管理 session、编排、上下文压缩和恢复；应用仍提供工具并选择执行环境。该行为属于当前 Agents API 合同，不可外推到 SDK session 或其他 provider。
- OpenAI API 的 token counting endpoint 接收与 Responses API 相同类型的输入，并返回该模型将收到的 token 数；计数包括消息角色和边界等请求结构 token。实际请求结束后的 usage 是对应调用的计量值。不同模型、平台和多模态内容应使用各自的计数方法。

## Anthropic Messages API 压缩合同

来源：[Compaction on demand](https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand)、[Compaction at a token threshold](https://platform.claude.com/docs/en/build-with-claude/compaction-threshold)、[Compaction and preserved thinking blocks](https://platform.claude.com/docs/en/build-with-claude/compaction-thinking-blocks)

- On-demand compaction 是独立摘要请求，需在请求及后续带回压缩记录的请求中使用 `compact-2026-09-04` beta header。返回值包含可读摘要和签名；它替代被总结的消息，后续请求应原样携带。成功摘要调用的 `stop_reason` 为 `compaction`。
- Threshold compaction 使用 `compact_20260112` 策略放入 `context_management.edits`，对应的 beta header 为 `compact-2026-01-12`。默认按 150,000 input tokens 触发；`input_tokens` 是当前支持的 trigger，配置值至少为 50,000。具体暂停和后续裁剪行为由请求配置决定。
- 同一请求不能同时使用 on-demand `compaction` 和 threshold `context_management`。压缩会替换被总结的对话消息；摘要不会保留原消息中的图片、文档、上传文件和抓取 URL 的原始负载。后续仍需这些内容时，应用须在其他存储保留原始材料并重新附加。
- 这是 Anthropic Messages API 的当前合同，带 beta、模型、云平台和状态格式限制。签名记录若被修改或未按要求原样回传，后续请求可能失败；Thinking block 的保留还有独立要求。

## 上下文选择的工程实践视角

来源：[Anthropic, Effective context engineering for AI agents](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)

- Anthropic 的工程文章将 context engineering 描述为反复整理下一次模型调用需要的信息，并建议限制冗余输出、使用压缩和结构化笔记来支持长任务。
- 文章报告的是 Anthropic 的工程观察和建议，包括 context rot、以高信号材料为目标、先保留相关信息再迭代减少冗余；它不是对所有模型、读者或任务都有效的独立比较实验。正文据此说明实践问题，不把它写成普遍效果保证。

## 不可信输入与评估边界

来源：[OWASP LLM01:2025 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)、[LongHarness Bench](https://arxiv.org/abs/2609.38137)

- OWASP LLM01:2025 把文件、网页等外部内容列为间接 prompt injection 来源；建议分离并标记不可信内容，同时指出 RAG、微调和 prompt 层保护不能完全消除风险。实际文件、命令、网络和 secret 权限仍应由独立执行边界控制。
- LongHarness Bench 论文提出针对长上下文 harness 的效果与效率基准。其结果支持在特定 benchmark、模型与 harness 设置下比较策略，不构成对任意生产 Agent 的普遍因果结论。
