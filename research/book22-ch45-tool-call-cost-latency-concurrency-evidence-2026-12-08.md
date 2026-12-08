# 第 22 册第 45 章：工具调用成本、延迟与并发——研究证据

研究日期：2026-12-08

本记录保存本章所用的来源事实及适用范围。章节修改、状态和验收记录存放于 `progress/`。

## 主要证据

### OpenAI：延迟和成本测量

- 来源：[OpenAI API — Latency optimization](https://developers.openai.com/api/docs/guides/latency-optimization)；[OpenAI API — Cost optimization](https://developers.openai.com/api/docs/guides/cost-optimization)
- 证据：延迟指南区分首 token 时间与从用户请求到完整结果的端到端等待，并建议按代表性请求观察 p50、p95、任务类型、模型、服务条件和 token 用量。指南还分别讨论减少请求、输入和输出、并行化、流式显示及后台模式。成本指南把减少请求、控制 token 和按质量目标选择模型列为可比较方向。
- 章节用途：支持按完整任务记录等待、用量、失败和结果质量，并把供应商价格/模型差异与本地任务指标分开。
- 边界：这是 OpenAI API 的优化指南；其模型、计价与接口行为不能直接推广到所有服务。p50/p95 是测量建议，不是适用于所有任务的 SLO。

### OpenAI：Tool Search、Async Tool Calling、Background Mode 与 WebSocket

- 来源：[Tool Search](https://developers.openai.com/api/docs/guides/tools-tool-search)；[Async tool calling](https://developers.openai.com/api/docs/guides/async-tool-calling)；[Background mode](https://developers.openai.com/api/docs/guides/background)；[WebSocket Mode](https://developers.openai.com/api/docs/guides/websocket-mode)
- 证据：Tool Search 延后加载工具定义，减少未使用工具预先占据上下文的可能，但要执行发现步骤；截至 2026-12-08 查阅时，Responses API 文档列出 GPT-5.4 及之后模型支持该工具。Async Tool Calling 让模型可在应用执行工具时继续处理独立工作；工具仍由应用执行，随后以原始 `call_id` 回传；截至研究日期，文档列出 GPT-6 及之后的模型支持。Background Mode 将 Responses API 请求或多轮工作流后台运行；WebSocket Mode 为多轮、工具密集请求提供持久连接与续行机制。
- 章节用途：区分延迟加载、应用异步工具执行、后台模型响应和长连接续行，并将这些标为特定 API 能力。
- 边界：支持模型、字段与续行行为会变动；延迟或费用收益取决于任务和负载。章节不把这些能力描述为 MCP 或 Agent 系统的统一协议保证。

### MCP Tasks Extension

- 来源：[MCP Tasks Extension — Specification](https://tasks.extensions.modelcontextprotocol.io/specification/2026-07-28/tasks)
- 证据：Tasks 扩展可让支持的请求返回任务句柄并由客户端查询状态或获取结果；取消请求表示协作式取消意图，收到确认不保证终态一定为 `cancelled`。研究检查时，官方扩展页将 2026-07-28 Schema 标记为 Draft。
- 章节用途：说明后台任务应以显式任务状态管理，连接或取消确认不能替代执行状态。
- 边界：能力仅适用于协商并实现相应扩展的客户端和服务端；Draft 状态及支持范围需在部署时重查。

### OpenAI：提示缓存和工具上下文

- 来源：[OpenAI API — Prompt Caching](https://developers.openai.com/api/docs/guides/prompt-caching)；[OpenAI API — Tool Search](https://developers.openai.com/api/docs/guides/tools-tool-search)
- 证据：缓存复用要求相关请求的合格前缀精确匹配；工具名称、描述、schema、顺序及相关上下文变化可能影响匹配。Tool Search 指南建议在代表性请求上比较任务完成、输入 token 与延迟。
- 章节用途：支撑“工具定义和上下文大小会影响输入处理，而延迟加载及压缩需要连同正确性一起测”的实践建议。
- 边界：缓存门槛、有效期、价格和匹配细节依模型及服务版本变化；正文只陈述 OpenAI 特定文档中的行为，不外推到其他供应商。

### Google：扇出请求的尾部延迟

- 来源：[Google Research — The Tail at Scale](https://research.google/pubs/the-tail-at-scale/)
- 证据：论文讨论大规模在线服务中，负载和系统规模下慢请求尾部对交互延迟的影响，包括跨多个后端扇出请求的场景。
- 章节用途：帮助说明当结果必须等待所有必需地区查询时，慢尾查询会影响整体关键路径。
- 边界：论文的系统与工作负载不是 Agent 调用基准；本章不引用其特定数值作为现代 Agent 的性能预期。

### HTTP、幂等与服务限流

- 来源：[RFC 9110 — HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.html)；[RFC 6585 — Additional HTTP Status Codes](https://www.rfc-editor.org/rfc/rfc6585.html)；[IETF Idempotency-Key HTTP Header Field, draft-ietf-httpapi-idempotency-key-header-09](https://datatracker.ietf.org/doc/html/draft-ietf-httpapi-idempotency-key-header)
- 证据：RFC 9110 描述 HTTP 方法的幂等语义，并限制对非幂等方法的自动重试；RFC 6585 定义 429 Too Many Requests，并允许服务端用 `Retry-After` 提示等待时长。Idempotency-Key 文档截至 2026-12-08 仍是 Active Internet-Draft，说明该头可协助 POST/PATCH 一类非幂等方法抵御重复请求。
- 章节用途：支持在副作用请求超时后先核查业务状态、只按服务合同使用幂等机制，以及遵守限流提示并限制重试。
- 边界：Draft 不是已发布 RFC；HTTP 方法属性或通用请求头不保证某个后端业务接口已实现幂等。应核对目标服务的合同和实现。

### AWS：超时与重试工程经验

- 来源：[AWS Builders’ Library — Timeouts, retries, and backoff with jitter](https://builder.aws.com/content/3EumjoZascWd1oZiEgL8ORlv3qE/timeouts-retries-and-backoff-with-jitter)
- 证据：AWS 工程文讨论超时选择、重试预算、幂等副作用和抖动退避，并指出超时/失败不证明副作用没有完成。
- 章节用途：支撑超时后先查真实业务状态，以及对暂时故障设置有限重试和抖动。
- 边界：这是 AWS 的工程经验，不是适用于每个 API 的唯一退避策略；重试仍要依目标服务合同与业务语义决定。

### OpenAI：程序化工具调用与多 Agent

- 来源：[OpenAI API — Programmatic Tool Calling](https://developers.openai.com/api/docs/guides/tools-programmatic-tool-calling)；[OpenAI API — Multi-agent](https://developers.openai.com/api/docs/guides/responses-multi-agent)
- 证据：PTC 允许模型生成程序组合工具，并将可预测数据处理、过滤和聚合作为候选用例，同时要求应用决定允许哪些工具、逐次检查参数权限，并对高影响操作执行应用级审批。Multi-agent 文档将委派定位于独立工作流，建议将短任务、依赖步骤留在主流程并测量质量、延迟和成本。
- 章节用途：说明程序编排、直接模型判断和 Agent 委派各自适合的工作形态，以及产品特性不能替代授权。
- 边界：两项来源描述 OpenAI 特定 API 能力和当前建议；不构成跨框架固定语义，也不意味着程序化调用或多 Agent 总能带来性能收益。

