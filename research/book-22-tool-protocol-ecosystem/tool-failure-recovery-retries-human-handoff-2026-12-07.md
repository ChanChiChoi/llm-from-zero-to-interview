# 工具调用失败恢复、重试与人工接管证据

研究日期：2026-12-07

适用范围：第二十二册第七章。核对错误回传、API 限流、重试策略、HTTP 幂等语义、幂等键提案状态及人工审核流程。

## Provider 与标准合同

| 主题 | 当前主要来源 | 可支持的结论与边界 |
| --- | --- | --- |
| OpenAI API 错误与限流 | [Error codes](https://developers.openai.com/api/docs/guides/error-codes)、[Rate limits](https://developers.openai.com/api/docs/guides/rate-limits)、[Python library reference](https://developers.openai.com/api/reference/python) | 错误码区分临时 rate limit、额度/支出限制和模型暂时过载；临时限制可按 `Retry-After` 等待，缺失时使用有界退避与 jitter。官方 SDK 会自动重试特定 429/503，但次数、长延迟和设置依 SDK 版本配置核实；应用自有重试应计入 SDK 尝试预算，避免嵌套放大。 |
| Anthropic tool result | [Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls) | client tool 失败用对应 `tool_result` 和 `is_error:true`；模型可能再次提出调用，所以应用应限制恢复循环。服务端工具失败由平台在结果中呈现，不应套用客户端回填流程。 |
| Gemini Interactions API v1 | [Interactions API v1](https://ai.google.dev/api/interactions-api-v1) | `function_result` 有可选 `is_error`；Interaction 级 `failed`、`incomplete`、`requires_continuation` 是不同状态，不能与单次工具结果失败混为一谈。 |
| HTTP 幂等 | [RFC 9110 §9.2.2](https://www.rfc-editor.org/rfc/rfc9110.html#section-9.2.2)、[RFC 6585 §4](https://www.rfc-editor.org/rfc/rfc6585.html#section-4) | HTTP 幂等说明重复同一请求的预期服务器效果；客户端不应在没有语义幂等或未应用证据时自动重试非幂等请求。429 表示请求频率过高，响应可以包含 `Retry-After`。HTTP 方法的属性不能替代工具本身合同。 |
| Idempotency-Key | [IETF draft-09](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/09/) | 截至 2026-12-07，draft-09（2026-11-21 更新）仍为 Active Internet-Draft，尚非 RFC。提案描述由客户端为一次意图生成唯一值，并规定重复值、参数变化和有效期需按资源合同处理。不能据 header 名称推断服务已实现该合同。 |

## 重试与审批实践

| 主题 | 来源 | 正文采用的解释 |
| --- | --- | --- |
| 超时、退避与随机抖动 | [AWS Builder Library: Timeouts, retries, and backoff with jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/) | 重试可能增加下游负载；超时不证明副作用未发生；退避和 jitter 用来减缓重试冲击。文章是 AWS 实践经验，不是对所有系统的固定参数建议。 |
| 以标识保证安全重试 | [AWS Builder Library: Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/) | 客户端提供的同一操作标识可让服务识别同一次意图并返回语义一致结果，依赖服务端合同与可靠实现；不是只加客户端字段就能得到的性质。 |
| 人工审核 | [OpenAI Agents SDK: Guardrails and human review](https://developers.openai.com/api/docs/guides/agents/guardrails-approvals) | SDK 可在敏感工具副作用前暂停，应用审批/拒绝后从同一可恢复状态继续。这是 SDK 实现示例，不构成所有工具调用 API 的统一机制。 |

会议室预订超时的四步方案是将上述服务合同原则应用到示例：首次尝试持久记录操作标识；有服务端幂等合同才按同一键安全重放；超时后优先查询权威状态；无法证明成功或未执行时停止自动操作并人工核实。未将此方案宣称为任一供应商的自动保障。

## 未验证边界

本轮没有对具体业务系统的重试效果、幂等窗口或审批策略做实测。任何 retry 次数、退避上限、操作键有效期和人工升级条件均需依据服务 SLO、接口合同和业务风险另行确定。
