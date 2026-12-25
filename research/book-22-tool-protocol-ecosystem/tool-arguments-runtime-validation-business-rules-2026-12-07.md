# 工具参数候选、运行时校验与业务授权证据

研究日期：2026-12-07

适用范围：第二十二册第五章。核对工具参数生成时约束、输入校验、对象授权及错误恢复的官方资料，并为贯穿示例中的会议室预订流程提供工程边界。

## Provider 的 schema 约束

| 接口 | 官方资料与证据 | 正文采用的边界 |
| --- | --- | --- |
| OpenAI Function Calling | [Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling) 说明 `strict:true` 要求对象 `additionalProperties:false`，所有 properties 列入 `required`；可用 `null` 表示语义可选字段。Responses 会尝试规范化 schema，不兼容时可回退 best-effort non-strict；Chat Completions 默认非 strict。指南建议不要让模型填写应用已知的参数。 | 只说明结构符合性和减少模型负责生成的已知字段；不推断实时资源、业务规则和权限得到验证。不同接口默认行为需分开。 |
| Anthropic Messages | [Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use) 说明支持时 `tool_use.input` 严格遵循输入 schema，并指出特定内置工具不能设置 `strict:true`；同页列出 JSON Schema 受限子集。 | 正文不暗示整个 JSON Schema 全部支持，也不把参数满足 schema 等同于业务有效。 |
| Gemini Function Calling | [Google AI Studio Function Calling](https://aistudio.google.com/docs/function-calling)、[Gemini Enterprise Agent Platform Function Calling](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/tools/function-calling) 展示不同 API 产品的函数调用设置。后者描述 `AUTO`、`VALIDATED`、`ANY`，并说明 `VALIDATED` 约束参数 schema；具体字段与行为需看选用的产品/模型。 | 正文避免将 AI Studio、Vertex/Gemini Enterprise 等产品的模式名称与字段直接互换，只概括为“某些模式可约束结构”，要求读者按目标端点核对。 |

## 输入校验、状态与授权

| 主题 | 来源 | 可支持的结论 |
| --- | --- | --- |
| 输入校验 | [OWASP Input Validation Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Input_Validation_Cheat_Sheet.html) | 对预期格式使用解析器，并在业务处理或存储前验证解析后的值。工具执行前运行时校验是应用责任。 |
| 对象级授权 | [OWASP API1:2023 Broken Object Level Authorization](https://api-security.owasp.org/editions/2023/en/0xa1-broken-object-level-authorization/) | 每个根据请求中对象 ID 访问记录的操作都应检查已登录主体是否可以对该对象执行请求动作；ID 的格式、随机性或存在性不能替代检查。 |
| 可修复工具错误 | [UMD CMSC389A Fall 2026 Tool Use](https://www.cs.umd.edu/class/fall2026/cmsc389A/tool-use.html) | 教学示例在验证失败时不执行工具，而是返回错误结果给模型以便修订。它说明一种协议使用方式，不代表任意业务错误都应交给模型重试。 |

会议室预订中的“先检查、提交时处理状态冲突”是工程上把业务规则应用到示例的说明。实际系统需要依据自身的数据库事务、预订服务和冲突合同实现；本轮未将其描述为任一供应商或所有预约系统的统一保证，也未声称模型/schema 能避免并发竞争。

## 未验证边界

本轮没有开展跨供应商参数错误率、时延或业务校验效果比较。strict/constrained generation 的可用模型、schema 子集、默认行为和错误响应可能变化，集成时应以目标端点最新文档及应用侧验证为准。
