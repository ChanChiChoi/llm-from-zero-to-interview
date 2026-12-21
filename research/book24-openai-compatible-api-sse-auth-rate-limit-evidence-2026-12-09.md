# OpenAI-compatible API、SSE、错误处理与限流鉴权研究证据

- 检索日期：2026-12-09。
- 用途：支撑第二十四册第 57 章对 Chat Completions 教学子集、SSE 事件边界、流式结束与错误、HTTP 错误分层、鉴权、限流和请求生命周期的说明。
- 边界：OpenAI API 文档说明 OpenAI 自己的 endpoint、字段和行为；不等于所有兼容服务必须完全一致。本文未部署 API server、反向代理或限流器，也未做连接断开、重试、配额或并发实验。

## 来源与可支持的结论

### OpenAI Chat Completions API Reference

- 来源：[Create chat completion](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)，2026-12-09 检索。
- 支持：Chat Completions endpoint 仍有公开 API reference；新项目文档建议评估 Responses API。字段支持会因模型不同而变化；`max_tokens` 已标为 deprecated，改用 `max_completion_tokens`。流式 chunk 的 `finish_reason` 可以为 `stop`、`length`、`tool_calls`、`content_filter` 或已弃用的 `function_call`；`stream_options.include_usage` 可在 `[DONE]` 前产生 usage chunk，若流中断则可能收不到该 chunk。
- 不支持：不能把 Chat Completions 的字段、chunk 或结束原因推广为所有 OpenAI-compatible 服务的默认行为，也不能用某个模型支持的字段推断其他模型都支持。

### OpenAI Streaming API responses guide

- 来源：[Streaming API responses](https://developers.openai.com/api/docs/guides/streaming-responses)，2026-12-09 检索。
- 支持：OpenAI 文档说明其 streaming 响应通过 HTTP streaming/SSE 传递；该指南当前侧重 Responses API，而非 Chat Completions 的所有 chunk 细节。
- 不支持：不要将 Responses API 的事件名称或事件序列和 Chat Completions chunk 混为一谈。SSE 传输格式与具体 JSON payload 是两个层次。

### WHATWG HTML Living Standard：Server-sent events

- 来源：[HTML Standard §9.2 Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html)，2026-12-09 检索。
- 支持：SSE event stream 使用 UTF-8 与 `text/event-stream`；事件字段逐行解析，空行触发事件派发；多个 `data:` 行会以换行拼接；结尾没有空行的未完成 event 不会派发。SSE 规范不规定 OpenAI 风格 `[DONE]` sentinel。
- 不支持：SSE 规范不决定某服务的 chunk JSON schema、finish_reason、HTTP error body 或断连后是否恢复生成。

### OpenAI API Error Codes 与 Rate Limits guides

- 来源：[Error codes](https://developers.openai.com/api/docs/guides/error-codes)；[Rate limits](https://developers.openai.com/api/docs/guides/rate-limits)，2026-12-09 检索。
- 支持：OpenAI 文档中的 429 包含请求速率、余额/支出限制等不同原因；其 503 包含临时模型过载，并建议遵守 `Retry-After`（存在时），否则采用延迟、退避和 jitter。其速率限制维度包括 RPM、RPD、TPM、TPD，以及某些图像/音频计量。
- 不支持：不能据此定义所有企业服务的统一 429/503 语义。教学版 API 应明示自己的错误 code、可重试条件、`Retry-After` 行为和租户配额边界。

### IETF RFC 6750 与 RFC 9110

- 来源：[RFC 6750 Bearer Token Usage](https://www.rfc-editor.org/rfc/rfc6750)；[RFC 9110 HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110)，2026-12-09 检索。
- 支持：Bearer token 的持有者能够使用该 token 访问受保护资源，因此 token 必须在存储和传输中受到保护；RFC 9110 定义 HTTP status semantics 与 HTTP 版本共享的基本语义。
- 不支持：RFC 不替具体 serving 产品决定模型权限、租户配额、幂等行为或 SSE 中断后的恢复策略。

## 写作限制与工程判断

1. 本章示例是一个明确标注的教学子集，不应声称实现完整 OpenAI 兼容性。请求字段、错误体、finish reason 和流式事件均须建立可版本化的契约。
2. 区分 HTTP SSE framing 与 JSON chunk payload；`[DONE]` 是所选 API 契约的 sentinel，不属于 SSE 通用标准。chunk 不保证等于单个模型 token。
3. stream headers/status 发出后无法再用一个新的 HTTP status 表示后续故障；流内错误事件、截断、终止 sentinel 是否使用由 API 契约定义，客户端必须检查传输完成状态。
4. 在鉴权和限流流程里区分 headers/body 上限、JSON 校验、tokenize 后长度检查、租户 rate limit 和系统容量 admission。具体顺序需兼顾成本、泄漏和准确性。
5. token 配额入场时可以保留估算额度、完成后按实际 usage 结算或返还；必须定义拒绝后、取消、失败和流未送达 usage chunk 等路径。不要把客户端收到最终 usage 当成服务端账务数据可靠性的唯一条件。
6. concurrency slot 代表资源占用时，应等 engine 确认取消/完成并释放相关资源后再归还，避免客户端断连后引擎仍运行却提前释放容量账本。
7. request_id 用于单次请求关联，trace_id 用于跨服务链路追踪，idempotency_key 需要明确重放语义。高基数 request_id 不要作为 metrics label。
8. 401、403、413、429、503 的映射需以服务自己的契约为准；429 可能是速率、额度或支出限制，503 可表示短暂容量/依赖故障。重试应按 error code、`Retry-After`、请求是否已产生副作用和 stream 是否已开始来判断。
9. 不在未验证的教学代码里硬编码对外字段上限、RPM/TPM 数值或安全 header 清单；示例参数应明确为本服务配置。
