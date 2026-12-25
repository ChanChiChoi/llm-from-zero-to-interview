# 第 57 章：OpenAI-compatible API、流式协议、错误码和限流鉴权

一个用户点下“发送”后，服务端要在几十个环节里把请求安全地送到模型，再把结果交回来。普通 JSON 接口会等完整答案生成后再响应；流式接口会先发出响应头，再一点点传回输出。用户如果中途关掉页面，生成任务还可能留在 GPU 上继续占资源。

所以 API 层不只是“把 HTTP 请求转成模型输入”。它还要回答：这个调用方是谁、能不能访问指定模型、请求会占多少资源、客户端如何判断生成结束、失败后能否重试，以及请求取消后资源何时真正释放。

本章以 `/v1/chat/completions` 的教学子集为例，把一条请求从 HTTP 到 EngineRequest、从 SSE chunk 到取消回收完整走一遍。这里的重点是做出**明确、可测试、能解释的接口契约**，而不是把某家 API 的全部功能照搬进来。

## 57.0 本讲范围与资料

本章讲一个面向文本生成的 OpenAI-compatible API 子集，覆盖请求校验、Chat Completions、SSE、错误、鉴权、限流、取消和日志。它不是 OpenAI API 的完整复刻。

截至本章检索时，[OpenAI Chat Completions API reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) 仍说明 `/chat/completions` 的请求与响应结构；文档同时建议新项目评估 Responses API，并注明参数支持会因模型不同而变化。例子里应区分当前字段与旧字段，例如当前 reference 将 `max_tokens` 标为 deprecated，并使用 `max_completion_tokens`。实际兼容前要锁定目标 SDK、API 版本和模型能力。

SSE 的事件分隔和文本格式按 [WHATWG HTML Standard 的 Server-sent events 章节](https://html.spec.whatwg.org/multipage/server-sent-events.html)说明；HTTP 状态码语义参考 [RFC 9110](https://www.rfc-editor.org/rfc/rfc9110)，Bearer token 的风险边界参考 [RFC 6750](https://www.rfc-editor.org/rfc/rfc6750)。OpenAI 的[错误码说明](https://developers.openai.com/api/docs/guides/error-codes)和[限流说明](https://developers.openai.com/api/docs/guides/rate-limits)用来校准一个重要事实：同一个 HTTP 状态码可能涵盖不同业务原因，具体 error code 和重试行为要看服务契约。

本章的教学流程如下：

```text
请求进入 -> 鉴权与校验 -> 变成内部请求 -> 资源准入 -> engine 生成
    -> JSON 响应或 SSE 输出 -> 完成/取消/失败确认 -> 结算 usage 并回收资源
```

## 57.1 本章目标

读完后，你应该能够：

1. 解释兼容 API 怎样降低接入成本，以及为什么必须公布兼容边界。
2. 说明 Chat Completions 与文本 Completions 的输入和预处理差别。
3. 讲清 messages 如何经过模型 chat template 和 tokenizer。
4. 用一条 SSE 事件解释 `data:`、空行、delta 和结束标志。
5. 区分响应头发出前后的错误处理方式。
6. 设计认证、模型权限、token 额度和并发名额的检查顺序。
7. 说明断连后取消请求、回收 KV 和归还名额之间的先后关系。
8. 用 request ID、trace ID、usage 与分层指标定位线上问题。

## 57.2 为什么要兼容 OpenAI API

很多 SDK、业务服务、评测工具和开发者工具已经能发送 OpenAI 风格的请求。提供兼容接口，可以复用客户端接入方式，降低用户第一次调用的成本。

不过，“请求 JSON 长得像”只代表表面兼容。真正接入前还要确认字段是否有同样语义。例如客户端传入一个 JSON 输出模式参数，如果服务端忽略了它，调用依然可能返回 200，但业务拿到的却不是 JSON。

上线一个兼容接口前，至少写清三类字段：

| 字段状态 | 服务端行为 | 调用方需要知道的事 |
|---|---|---|
| 支持 | 按文档语义执行 | 支持哪些模型、哪些组合也要写清楚 |
| 不支持 | 返回稳定错误 | 不应假装成功后静默忽略 |
| 忽略 | 明确告知调用方该字段不生效 | 不能让字段看似生效、实际没有影响 |

兼容性还包括 stream chunk、错误对象、结束原因和模型名解析。每一项都应能通过契约测试或集成测试验证。OpenAI 官方目前仍提供 Chat Completions reference，同时建议新项目评估 Responses API；兼容服务应把自己支持的接口版本写清楚，而不是笼统宣称“完全兼容”。

## 57.3 常见 endpoint

文本生成服务常见入口可能包括：

```text
GET  /v1/models
POST /v1/chat/completions
POST /v1/completions
```

有的服务也提供 embeddings、音频或图像相关接口，但它们的请求体和资源成本不同，可以单独设计。本章聚焦两个文本生成入口：

- `/v1/chat/completions` 接收带 role 的多轮 messages，服务端通常要调用对应模型的 chat template。
- `/v1/completions` 接收已经组织好的 prompt 文本，是传统文本补全接口。旧 API 的字段和模型兼容情况应以目标服务文档为准。

一个教学版 chat 请求可以是：

```json
{
  "model": "demo-chat",
  "messages": [
    {"role": "user", "content": "KV cache 为什么能减少重复计算？"}
  ],
  "max_completion_tokens": 128,
  "stream": true
}
```

这个 JSON 只是本章使用的兼容子集示例。不同服务或模型可能要求不同字段；例如当前 OpenAI Chat Completions reference 已将 `max_tokens` 标为旧字段，并建议使用 `max_completion_tokens`。

## 57.4 Chat Completions 和 Completions

两个接口最终都要让模型拿到 token IDs，但到达 tokenizer 之前的工作不同。

```text
chat/completions: messages -> chat template -> prompt text/token IDs
completions:      prompt text ----------------> token IDs
```

Chat 请求包含角色和消息顺序。API 层不能只把 `content` 字符串拼起来，否则可能丢掉 system/developer 指令、assistant 历史、tool 调用结果或多模态内容。Completions 的输入更直接，但也需要检查空 prompt、编码方式和最大长度。

无论哪种接口，进入 engine 前都应形成内部统一表示。接口结构可以不同，engine 不必直接依赖 HTTP JSON 的每个字段。

## 57.5 Chat template

模型训练时可能看到特定的消息边界标记、角色标记和 assistant 起始标记。API 层要按这个模型对应的 chat template 将 messages 转为模型认识的输入。

下面只是帮助理解的简化例子，**不是可直接用于任意模型的真实模板**：

```text
<|user|>
KV cache 为什么能减少重复计算？
<|assistant|>
```

真实模板应从模型 tokenizer 或模型配置取得，不能在 API server 里按角色手写一套通用模板。否则可能漏掉 assistant generation prefix、tool result 格式或模型专用的终止标记。

处理 messages 时，还要依据服务支持范围校验角色和 content 形态。只支持纯文本的教学服务可以明确拒绝 image、audio、tool call 等结构；若宣称支持，就必须按协议解析并保留其语义。模板渲染后再 tokenize，token 数才包含模板带来的标记。

## 57.6 请求字段校验

请求进入 tokenizer 或 GPU 之前，先做低成本检查。接入时要对照本服务的 schema，而不是照抄一份字段清单后假设所有模型都支持它。

建议按这个检查顺序逐步收窄请求：

1. **HTTP 层**：请求方法、Content-Type、body 字节大小、连接和读取超时。
2. **JSON 层**：body 是否为合法 JSON，对象结构和字段类型是否正确。
3. **业务层**：model 是否存在，messages 是否非空，角色是否受支持。
4. **参数层**：token 上限、temperature 等参数是否在该服务公布的取值范围内。
5. **模型层**：参数组合是否被指定模型支持；不支持的字段是拒绝还是忽略，必须固定下来。

例如，不能把 `max_completion_tokens` 当作永远存在、永远可用的字段；兼容旧客户端时可以单独定义 alias 和弃用策略。也不要未经说明将 `max_tokens` 自动映射为新字段，因为不同模型对输出 token 上限的计数语义可能不同。

字段检查与 context length 检查是两件事。字段类型可以先检查；真实 prompt token 数要等模板渲染和 tokenizer 完成后才能准确获得。

## 57.7 从 API request 到 EngineRequest

API request 是面向调用方的协议对象；EngineRequest 是面向调度和生成的内部对象。两者分开后，可以在不让 scheduler 依赖 HTTP 细节的情况下维护 API 兼容层。

一个内部请求通常需要表达这些信息：

| 内部字段 | 用途 |
|---|---|
| request_id / trace_id | 关联一次执行与跨服务链路 |
| tenant_id / policy_id | 应用模型权限、配额和审计策略 |
| model revision | 确保路由到加载了兼容模型版本的 worker |
| prompt token IDs | engine 实际处理的输入 |
| sampling parameters | 本次生成的有效参数 |
| output token budget | 生成限制和成本预留 |
| cancellation handle | 断连或超时后通知 engine 取消 |
| deadline / priority | 调度和超时判断所需信息 |

内部结构不应保存原始 API key，也不应把整份 HTTP request 对象直接传进 GPU scheduler。API 层可先把兼容字段规范化，再生成 engine 能理解的稳定请求对象。

## 57.8 非流式响应

非流式请求会等到生成结束，再一次性返回完整响应：

```text
接收 JSON -> engine 运行 -> 收集输出 -> 计算 usage -> 返回 JSON
```

它适合短响应、批处理调用或客户端不需要增量展示的场景。用户体验主要看端到端延迟；长回答可能让客户端较长时间没有任何响应体。

实现时要设置请求截止时间，并决定超时后如何取消 engine 请求。超时响应返回给客户端，不表示 GPU 上的计算已经停止。服务端仍要等待或确认任务终止，并在资源释放后更新并发与 KV 状态。

## 57.9 流式响应

流式响应会在生成过程中把小段结果发给客户端。Chat Completions 常见做法是在 HTTP body 中使用 SSE 格式：每个事件是一段 UTF-8 文本，事件之间用空行分开。SSE 本身只定义传输格式；chunk 里的 JSON 字段以及 `[DONE]` 是 API 契约的一部分。

一个教学版文本 stream 可以长这样：

```text
data: {"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{"content":"KV cache"},"finish_reason":null}]}

data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]

```

客户端按顺序解析事件，再按接口语义处理每个 `delta`。不要假设一个 chunk 就对应一个模型 token；服务端可以按任意合适的片段输出文本。当前 OpenAI Chat Completions 还支持更丰富的 delta 内容和可选的 usage chunk；教学版若只支持文本，就应直接说明自己的范围。

## 57.10 SSE 的几个坑

SSE 最常见的问题不是 JSON 内容错，而是客户端和中间代理没有及时收到完整事件。按事件边界、代理行为和请求生命周期逐项检查。

### 57.10.1 每个事件要以空行结束

SSE 事件以空行结束。缺少空行时，客户端可能继续缓存当前事件；如果连接在空行前结束，这个未完成事件不会被按完整事件派发。

```text
data: {"delta":"hello"}

```

这里第二个换行形成空行。WHATWG 规范规定 SSE 使用 UTF-8、`text/event-stream`，并由空行触发 event dispatch；多条 `data:` 行会在事件数据中用换行拼接。

### 57.10.2 不要缓存响应

服务端应设置正确的 `Content-Type: text/event-stream`，并配置反向代理和网关不要把整段响应缓存到结束后才转发。否则模型可能已经生成了多个 delta，客户端却只在最后一次性收到。

具体 header 和 proxy 配置要按实际 HTTP 版本、框架和网关确认。不要无条件添加 HTTP/1.x 的 hop-by-hop `Connection` header 到 HTTP/2 响应；SSE 标准也不规定某个代理产品的 buffering 开关。

调试时用能显示原始字节到达时序的客户端，分别检查 API server 直连和经过网关两条路径。只看服务端日志“已 yield chunk”还不能证明浏览器已经收到。

### 57.10.3 处理 client disconnect

客户端关页或网络断开后，服务端要把取消信号传给 engine。通常需要完成几个状态变化：

```text
连接断开 -> 标记 cancel requested -> scheduler 停止排入新步骤
          -> engine 确认请求终止 -> KV 与执行资源释放 -> 归还并发名额
```

不能只在 HTTP handler 里取消写 socket 就认为生成结束。若 GPU 任务仍在运行，提前归还并发名额会让系统误以为容量已空出；若取消信号丢失，请求可能继续消耗 KV cache。

实现应处理取消和正常完成同时发生的竞态，例如最后一个 token 与断连几乎同时到达。请求终态和资源释放都要幂等，避免重复回收。

### 57.10.4 delta 不是完整文本

`delta` 表示本次新增的内容。客户端需要按协议把可拼接的增量组合起来；服务端无需每次重发完整历史文本。

```text
delta 1: "KV"
delta 2: " cache"
拼接后: "KV cache"
```

chunk 是传输分片，可能一次包含多个 token，也可能把一个可读词拆成不同片段。支持 tool call 或多模态时，delta 还可能包含结构化字段，不能简单将每个 delta 都当作普通文本追加。

## 57.11 finish_reason

`finish_reason` 是面向客户端的结束原因，服务端应把内部结束状态映射到已公布的协议值。不要把内部 enum、异常类名或某个框架专有字符串直接暴露给调用方。

| 内部结束状态 | API 子集可以映射成 | 说明 |
|---|---|---|
| 遇到 EOS 或已配置 stop | `stop` | 正常停止 |
| 达到输出 token 上限 | `length` | 输出被上限截断 |
| 发起工具调用 | `tool_calls` | 仅当接口支持 tool calling 时返回 |
| 内容安全策略终止 | `content_filter` | 仅在服务真实支持该判断时返回 |
| engine error / client cancel | 按契约返回错误或关闭流 | 不要伪装成正常 `stop` |

OpenAI Chat Completions reference 当前列出 `stop`、`length`、`tool_calls`、`content_filter` 和 deprecated 的 `function_call` 等取值。一个只有文本生成的兼容子集可以只实现适用的几项，但要说明尚未支持的结束类型。

## 57.12 Usage 统计

计费、配额和容量分析都依赖 usage，因此要说清每个字段的计算口径。

- prompt token 数来自最终送入模型的 token IDs；chat template 新增的特殊 token 也算在内。
- completion token 数来自 engine 的实际生成记录；是否包含不可见的 reasoning、音频等 token，要按模型与服务的对外口径定义。
- 预留的最大输出 token 数是准入估算，不等于最后的实际 completion usage。

非流式响应通常能在完整结束后返回 usage。流式接口可以选择提供最终 usage chunk；OpenAI Chat Completions 的 `stream_options.include_usage` 会在 `[DONE]` 前加入该 chunk，但如果 stream 中断或取消，客户端可能收不到它。因此计费与服务端审计应以服务端已确认的生成记录为准，不能把“客户端收到了最后一个 usage chunk”当作唯一账务依据。

## 57.13 错误响应格式

在 headers 发出前，服务端可以返回 JSON 错误对象。建议提供稳定机器码、可读说明、关联 ID 和可选字段名：

```json
{
  "error": {
    "message": "max_completion_tokens exceeds this model's limit",
    "type": "invalid_request_error",
    "param": "max_completion_tokens",
    "code": "output_limit_exceeded"
  },
  "request_id": "req_7f3a"
}
```

具体字段名要按目标兼容协议定下来。`request_id` 若是兼容层额外字段，应在文档里声明。错误信息可帮助用户修复问题，但不能把内部堆栈、worker IP、API key、完整 prompt 或部署细节暴露给调用方。

## 57.14 错误码分层

错误码要告诉调用方“请求是否有效、能否重试、该改什么”。下表是教学服务可采用的分层方式，HTTP status 与机器码组合才是完整语义；不能只看一个 status 就盲目重试。

### 57.14.1 400 Bad Request

请求结构、字段类型、参数取值或模型参数组合不合法时，可以返回 400，并给稳定的 `code` 和相关 `param`。这类错误通常需要调用方修改请求后再提交。

400 用于请求格式/参数/JSON Schema/字段类型/必填/未知或非法值等客户端可修正错误；响应应给出参数位置/错误码/简短原因，不泄露内部栈/密钥，日志保留 request ID 便于排障。不要把模型执行失败/超时/限流混成 400，否则客户端会错误重试或用户无法修复。

### 57.14.2 401 Unauthorized

缺少凭证、凭证格式错误、无效或已撤销时，返回认证失败。不要在错误消息中回显凭证内容；服务端记录 key 的内部 ID 即可。

401 表示未认证/凭证缺失、过期或无效，响应通常含 WWW-Authenticate/可读信息；应避免透露 key 是否存在/租户/内部细节。客户端可重新认证，但不要自动无限重试；日志/审计记录认证失败/来源/IP/request ID，注意限流/防暴力破解和隐私。

### 57.14.3 403 Forbidden

认证成功但当前 tenant/user 无权访问请求中的模型或功能时，返回权限错误。这样可以将“身份无效”与“身份有效但没有这项权限”分开处理。

403 表示已认证但无权限（模型/租户/资源/工具/端点/用途受限），通常不应通过重试解决；响应给出可理解权限原因/请求 ID 但不泄露其他租户/策略内部。检查鉴权/角色/模型权限/租户隔离/审计；区分 401 与 403 对客户端/监控/安全告警很重要。

### 57.14.4 413 Context Length Exceeded

本节标题沿用大纲中的叫法，但要区分 HTTP 413 的标准语义和服务自定义的 context error：RFC 9110 中 413 表示请求内容过大；某些 API 可能把超出模型上下文的请求也映射到 413，另一些 API 会返回 400 加专用错误码。

教学服务可明确选择自己的映射，并在 API 文档和 SDK 中保持一致。建议把 token 长度超限标成可机器识别的 `context_length_exceeded`；body 字节数超过网关上限则单独使用 `request_body_too_large`。不能默认所有 OpenAI-compatible 服务都用同一个 HTTP status 表达 context length error。

### 57.14.5 429 Rate Limit

429 可以表示调用方触发速率、token、并发或预算策略；具体原因应通过稳定 `code` 区分。OpenAI 当前错误文档中 429 也涵盖速率以及余额/支出等限制；遇到 `Retry-After` 时，调用方应遵守其等待时间。对余额或预算耗尽这类条件，单纯重试通常不会解决问题。

429 表示限流/配额/并发/速率或 token 预算超限，应返回可读错误/错误码与 Retry-After/重试建议；区分用户配额、租户共享限流、服务过载和依赖限流。日志/指标按租户/端点/原因统计，避免把 429 当 5xx 重试放大；客户端应按退避/预算/队列/降级处理。

### 57.14.6 503 Service Unavailable

服务当前无法处理请求，例如没有可用 worker、模型正在加载或系统暂时过载。若能确定是短暂状态，可返回 `Retry-After`；若原因是模型名错误或配置长期缺失，就应返回更准确、不可重试的错误。OpenAI 的错误说明把临时模型过载列为 503 示例，但各 API 的错误分类可能不同。

503 表示服务暂时不可用（过载/维护/无健康副本/依赖不可用/模型未就绪），需带 Retry-After/request ID；与 429 的客户端限流、500 内部错误、504 超时区分。监控/告警/降级/容量/健康检查关联；不能把“服务已满”全部归为 429 或无限重试。

## 57.15 流式错误怎么处理

流式处理有一个决定客户端行为的界线：HTTP headers/status 一旦发送，服务端就不能再把同一响应改成新的 HTTP status。应该根据错误发生时请求处于哪个状态来设计处理方式。

### 57.15.1 stream 开始前错误

如果尚未发出响应头，鉴权失败、字段非法、模型权限不足、token 长度超限或入场失败，都可以返回对应 status 和普通 JSON 错误。

这也是为什么可以先做能在 tokenizer/engine 之前完成的检查，并在确实有结果后再开始 stream。若为了“立刻返回”过早发出 200，后续失败就失去普通 HTTP 错误表达方式。

流开始前错误可用普通 HTTP 状态/JSON 错误返回（如校验/鉴权/限流/队列拒绝），客户端尚未建立 SSE，可统一解析；要保证 Content-Type/错误 schema/请求 ID 一致，避免先返回 200 再发错误或半开流。日志/指标/重试分类应与非流式一致。

### 57.15.2 stream 开始后错误

如果服务已经发出 200 和部分 token，后续 worker 故障不能再改为 HTTP 500。兼容层可以定义一个 SSE `event: error`，携带可公开的错误对象，再关闭响应；是否追加结束 sentinel，必须按本服务协议明确约定。客户端还要区分“收到了正常终止事件”与“连接意外截断”。

```text
event: error
data: {"error":{"code":"worker_failed","message":"generation interrupted"}}

```

已经展示给用户的部分输出不能靠透明重试无痕覆盖。重试可能产生重复内容，也可能得到不同回答；服务应向调用方报告中断状态，由上层决定是否重新请求。

## 57.16 鉴权

常见调用方式是在 HTTPS 请求头里发送 bearer 凭证：

```text
Authorization: Bearer <token>
```

RFC 6750 指出，任何拿到 bearer token 的一方都能使用该凭证，因此必须保护它在传输和存储中的安全。本书的工程处理建议是：

1. 通过 TLS 保护外部传输。
2. 不把 API key 放进 URL query、访问日志或错误响应。
3. 日志中仅记录凭证内部 ID 或受控的不可逆标识。
4. 支持撤销和轮换，并限制 key 的 tenant、模型和权限范围。
5. 在读取大型 body 和调用 tokenizer/GPU 前，尽早完成凭证解析与认证。

body 大小上限可以由网关在应用代码之前拦截；因此“先鉴权还是先读 body”的具体执行顺序取决于服务器架构，但未经认证的请求不应触发昂贵模型工作。

## 57.17 权限模型

认证回答“调用者是谁”，授权回答“这个身份能做什么”。先解析出 tenant 和凭证策略，再检查请求访问的模型、功能和资源范围。

```text
请求身份 -> tenant / project -> model allowlist -> 参数与功能权限
```

一种最小授权策略可以包括：

| 策略项 | 检查时机 |
|---|---|
| 是否能调用该模型或模型版本 | model 名称解析后、tokenizer 前 |
| 是否能使用 tools、structured output 等功能 | 校验字段时 |
| 最大输出 token 和每请求预算 | 参数校验与资源预留时 |
| 最大上下文长度 | 完成模型对应的 tokenizer 计数后 |
| 租户级请求/token/并发额度 | 请求准入与生成期间 |

模型权限可以尽早检查；准确的 context length 需要渲染模板并 tokenize 后才能判断。把两类检查混成一个“validate”步骤，会导致权限拒绝也占用 tokenizer 或把 token 长度估错。

## 57.18 限流维度

LLM 请求成本差异很大。一个很短的请求和一个长上下文、高输出上限的请求，即使 QPS 相同，对 tokenizer、KV cache 和 GPU 的压力也不同。

| 维度 | 保护什么 | 例子 |
|---|---|---|
| RPM / RPD | 请求数量与 API 处理开销 | 防止大量很短的请求造成控制面压力 |
| TPM / TPD | 输入与输出 token 预算 | 控制更接近模型工作量的用量 |
| 每模型 / 每租户额度 | 隔离不同模型成本和客户配额 | 防止一个 tenant 挤占其他 tenant 的预算 |
| 并发请求数 | 正在运行的请求与 KV/执行槽 | 防止慢请求长期占住容量 |
| body/context/output 上限 | 单请求最大开销 | 限制超大 payload 或超长生成 |

OpenAI 的限流指南列出 RPM、RPD、TPM、TPD，以及部分图像和音频使用的限流维度；企业服务是否需要并发限制或额外预算，要按自身负载和资源模型决定。限流项、作用范围和重置周期都应写进服务契约。

## 57.19 token-based rate limit

token 限额可以采用“先预留、结束后结算”的办法。请求进入 tokenizer 后可获得输入 token 数；输出成本还未知，可以按请求允许的最大输出量预留预算。

```text
提交请求 -> 检查剩余额度 -> 预留输入与输出预算 -> 开始生成
完成/取消/失败 -> 读取服务端实际 usage -> 结算并返还未用额度
```

这只是一个实现模式。若预留最大输出 token 太保守，短回答也会暂时占用过多预算；若按平均值预留，长回答并发时又可能超额。服务要说明预留策略和完成后的修正时机。

多 API server 共同服务一个 tenant 时，限额更新需要有共享且原子的一致性边界，否则每台 server 都按本地余额接单会让总额度被突破。被拒绝的请求可返回带原因的 429；若提供 `Retry-After`，它应表达可执行的重试时间。请求取消后也不能直接假设 token 费用为零，应按已经实际完成的生成量结算。

## 57.20 concurrency limit

并发限制保护正在运行的请求和它们占用的执行资源。一个 request slot 需要有清楚的开始与结束定义。

| 请求状态 | 并发 slot 状态 | 处理动作 |
|---|---|---|
| 准入前被拒绝 | 未占用 | 不需要释放 |
| engine 接收并开始执行 | 已占用 | 记录 owner、request ID 和 deadline |
| 客户端断连，取消待确认 | 仍占用 | 发 cancel，等待 engine/scheduler 确认停止 |
| 完成、失败或取消已确认，资源已回收 | 可释放 | 幂等归还 slot 并结算预算 |

单机教学代码可以用 `try/finally` 保证 handler 退出路径都会执行清理；但如果取消只是被发出、GPU 任务还没停止，`finally` 过早运行仍会造成容量账本错误。生产系统还需要处理 server crash 后的租约过期或控制面恢复。

若服务有多个 API server，纯进程内 semaphore 只能限制单个 server 的并发，不能天然提供租户全局上限。应明确限制是 per process、per worker 还是全局，并选择相应协调方式。

## 57.21 admission control 和 rate limit 的区别

这两个控制点都能拒绝请求，但拒绝原因不同：

| 控制点 | 问题 | 典型原因 | 修复方向 |
|---|---|---|---|
| rate limit | 这个 tenant 是否超过约定额度 | RPM/TPM/预算达到限制 | 等待窗口重置、降低调用量或调整配额 |
| admission control | 系统当前是否有资源接收请求 | worker 不健康、队列/显存容量不足、当前过载 | 扩容、恢复 worker、减轻负载或稍后重试 |

HTTP status 可按产品语义选择并固定下来；调用方还应检查稳定 `error.code`、`Retry-After` 和请求是否已经开始执行。不要把所有拒绝都叫 `rate_limit_exceeded`，否则调用方可能在系统没有可用 worker 时无意义地扩大自己的配额。

## 57.22 request_id、trace_id 和 idempotency_key

三个 ID 解决不同问题。它们都不能替代彼此，也不应全部塞进高基数的 metrics label。

### 57.22.1 request_id

request_id 关联 API 层理解的一次调用。服务端应生成唯一 ID，返回给调用方，并用于应用日志、取消请求映射和客服排障。

重试通常会产生新的 request_id，因为这是新的一次执行尝试。若客户端传入一个关联 ID，也要区别“调用方提供的 correlation ID”和服务端控制的 request ID，避免撞 ID 或伪造内部记录。

request_id 是单次请求的唯一标识，用于日志/trace/错误/usage/审计/客户端支持；应服务端生成或校验客户端传入并防碰撞/注入，贯穿 HTTP→队列→engine→worker→stream/工具，响应/错误中返回。不要把它与 trace_id/会话/用户/idempotency_key 混用，并注意隐私/保留。

### 57.22.2 trace_id

trace_id 用于把同一调用经过的多个服务联系起来，例如 gateway、API server、tokenizer、router、worker 和响应流。每一跳要传递或按可信规则创建 trace context，并限制敏感字段进入 span。

request_id 可用于一次请求的业务日志；trace_id 面向跨服务的分布式 trace。指标则优先用 endpoint、model family、status、error code 等有限取值聚合，不要把每个唯一 ID 都作为 label。

### 57.22.3 idempotency_key

idempotency key 用来让客户端在不确定请求是否已被接收时安全重试，但服务端必须先定义具体语义。

至少要按 tenant 隔离 key，保存请求内容摘要，并区分“首次执行中、已完成、已失败、过期”。同一个 key 如果对应不同请求体，应返回冲突；同一个 key 的 stream 已经发出部分内容时，服务端要么保留可重放的事件，要么明确不支持恢复，不能假装只会执行一次。

非流式请求可以在保留期内重放已完成结果；流式请求想要从断点恢复，则还要实现事件 ID、响应缓存和客户端续传协议。若没有这些能力，文档应把幂等范围限制在尚未开始执行的请求或特定状态。

## 57.23 日志和隐私

Prompt、response、API key 都可能含敏感信息。默认日志应只保留排障所需的元数据：request ID、tenant 内部 ID、模型版本、prompt/completion token 数、状态码、稳定错误码、TTFT、端到端耗时和结束原因。

完整 prompt/response 调试要有明确开关、访问控制、保留期限和审计记录。API key 不能落到 access log；错误日志不能无意中打印原始请求 body。多租户系统还要检查 trace 和指标是否泄漏客户身份或内容。

## 57.24 API 层指标

API 层指标要和 engine 指标放在一起看，但 label 保持低基数。下面是可考虑的观测项：

| 指标 | 用途 |
|---|---|
| 请求数、成功率、HTTP status / error code 分布 | 判断调用失败来自参数、权限、配额还是服务故障 |
| body/schema/auth/permission 拒绝数 | 观察 API 层是否挡住了非法或未授权请求 |
| admission reject、队列等待和并发数 | 区分额度限制与当前容量不足 |
| stream 首字节时间、TTFT、断连数、流中故障数 | 定位响应是否及时送达和 stream 是否可靠 |
| prompt/output token 计数与 usage 差异 | 检查 tokenizer、结算和配额口径 |
| engine 完成/取消确认时间 | 判断断连后的资源释放是否及时 |

request ID 和 trace ID 应放在日志或 trace 中用于单条排查，不应作为每个时序指标的 label；唯一值会让时序数据库产生高基数。API 成功率也不能只用 engine tokens/s 替代。

## 57.25 OpenAI-compatible 不等于完全相同

把支持范围写成表格，SDK 使用者才知道实际会发生什么：

| 功能 | 示例状态 | 文档要说明的内容 |
|---|---|---|
| `model`、`messages`、`stream` | 支持 | 允许的模型名、消息角色和流式 chunk schema |
| `max_completion_tokens` | 支持或按模型限制 | 上限口径、与旧 `max_tokens` 的迁移关系 |
| `tools` / `response_format` | 明确支持或拒绝 | 不要返回成功却忽略语义 |
| `usage` | 支持 | stream 是否提供最终 usage、断连时如何处理 |
| 未知字段 | 明确拒绝、忽略或版本化接受 | 让 SDK 升级时的兼容行为可预测 |

OpenAI 官方参数文档也注明支持情况可能随模型变化。兼容服务应公开自己的 API subset 和模型能力矩阵；一味追求字段数量会让调用方误以为未实现的语义可用。

## 57.26 最小请求处理流程

可以按下面的执行顺序实现第一版：

```text
1. 网关限制连接、body 大小和读取时间
2. API server 创建 request_id / trace context
3. 校验 Authorization，解析 tenant 与凭证策略
4. 解析 JSON，校验 schema 和基础字段
5. 检查模型权限与字段支持范围
6. 使用模型 chat template 渲染 messages
7. tokenizer 计算实际输入长度，检查上下文限制
8. 预留 token / 预算配额，申请并发名额
9. admission control 检查队列、worker、KV 容量
10. 构造内部 EngineRequest 并提交 engine
11. 非流式等待 JSON 结果；流式则发送 SSE delta
12. 完成、失败或断连时通知 engine，并等待终态确认
13. 以服务端实际 usage 结算，确认 KV/执行资源释放后归还名额
14. 记录低敏感度日志、metrics 和 trace
```

某些步骤可由 gateway、API server 或 scheduler 分别负责，具体部署结构会改变实现顺序。需要保持的工程条件是：未经认证不启动昂贵模型工作；准确长度基于目标模型 tokenizer；stream 开始前尽量完成可以同步返回 HTTP 错误的检查；取消、资源回收、计费和名额释放有明确终态。

## 57.27 常见错误

1. **只检查 HTTP 200 和 JSON 字段名。** 还要验证实际语义、stream 结束、usage 和模型能力。
2. **把旧 `max_tokens` 当作所有模型的当前字段。** 应按目标 API 和模型维护字段兼容表。
3. **自己手写一份通用 chat template。** 使用目标模型 tokenizer/config 中的模板。
4. **把一个 stream chunk 当成一个完整 token。** chunk 是传输片段，不能按词或 token 对齐假设解析。
5. **SSE event 没有空行终止。** 客户端可能一直等不到事件。
6. **把 `[DONE]` 说成 SSE 标准。** 它是特定 API 的约定，服务必须定义自己的正常结束信号。
7. **断连只关闭 HTTP socket。** 还要取消 engine 工作，并等待资源真实回收。
8. **在取消信号发出时立即归还并发 slot。** 引擎可能尚未停止，导致容量统计过早下降。
9. **把流式 usage chunk 当作唯一账务来源。** 断连可能让客户端收不到最后的 usage。
10. **把所有 429 都当成稍后重试。** 错误可能表示预算耗尽，需看稳定 error code。
11. **把 413 固定解释为上下文超限。** HTTP 状态语义和 API 自定义错误码要分开说明。
12. **用 request ID 做 metrics label。** 这会造成高基数指标；单请求信息放日志和 trace。
13. **没有定义幂等 key 对流式重试的行为。** 用户可能重复看到部分输出或重复执行请求。
14. **把 API key 或完整 prompt 写入普通访问日志。** 应遵守数据最小化和权限控制。

## 57.28 面试高频问题

### 57.28.1 为什么要做 OpenAI-compatible API？

它能复用已有 SDK 和调用习惯，但接口兼容不是字段长得像。要公开支持的字段、具体模型能力、stream payload、错误码和版本行为。新项目还要评估目标提供方当前推荐的接口形态。

兼容 OpenAI API 可复用客户端/SDK/网关/工具与生态、降低接入和培训成本，也便于多模型/多云路由；但只保证所选子集/字段/流式/错误/兼容版本，不保证行为/性能/质量/工具完全一致。应明确兼容矩阵、差异、测试、版本和迁移，不把兼容当完全相同。

### 57.28.2 请求怎么从 HTTP 进入 engine？

先限制 body 和连接成本，再认证身份、解析 JSON、校验字段和模型权限。之后用指定模型的 chat template 把 messages 渲染成 prompt，再 tokenize，检查上下文和配额，申请资源准入，构造内部 EngineRequest，最后提交到 engine。原始 API key 和 HTTP 对象不应进入 scheduler。

请求经 HTTP/网关/认证/租户/限流→JSON 解析/字段校验/模型与参数映射→模板/tokenizer/上下文长度/预算→队列/准入/EngineRequest→调度/prefill/decode/采样→流式或 JSON 响应→usage/日志/trace/ts→释放/计费。各步错误/超时/取消/连接断开需传播，协议和引擎状态分离。

### 57.28.3 SSE 断开后怎么释放资源？

HTTP 连接断开是取消流程的起点，不是 GPU 工作已经停止的证据。API 层发送 cancel，scheduler 阻止后续步骤，engine 确认请求结束并回收 KV 后，服务再结算实际 usage 和归还并发资源。过程要幂等，避免取消与正常完成竞态导致重复释放。

客户端断开/SSE 关闭后，API 层要检测并传播取消到队列/engine/worker：停止生成、移除请求、释放 KV/块/槽位/连接/输出缓冲、停止流/工具/计费，并记录请求状态/usage；要确认服务端没有继续生成/写日志/占用并发，处理重复断开/半开/重连/异步回调，测试慢断开与取消传播。

### 57.28.4 如何区分 429 和服务过载？

不能只靠状态码猜原因。服务应提供稳定错误码，并区分 tenant 配额、预算限制与系统暂时没有接收能力。调用方再依据 `Retry-After`、错误码和请求执行状态决定等待、修改参数或稍后重试。

429 是主动限流/配额/速率/并发拒绝，通常有明确配额/Retry-After，服务可能仍健康；服务过载可能表现为 503/超时/排队延迟/资源饱和/错误率上升；两者可同时存在但根因/处理不同。按租户/端点/原因/资源指标区分，避免把过载误报 429 或把限流当故障扩容。

## 57.29 标准回答模板

面试官问“你会怎样把 LLM engine 包装成一个生产可用的兼容 API”，可以按下面顺序回答，并替换成自己项目的接口和数据：

> 我会先定义兼容子集和模型能力矩阵，标清支持、拒绝和旧字段迁移规则。请求到达后，网关先限制 body 大小和读取时间，API 层生成 request ID 并认证调用方，检查 tenant 与模型权限，再校验 JSON 和参数。Chat messages 会使用对应 tokenizer 的 chat template 渲染，再通过 tokenizer 计算上下文长度和预算；之后才进入 rate limit、并发名额和 engine admission。
>
> 非流式请求等完整结果再返回 JSON。流式请求使用 SSE，按空行结束每个事件，chunk 按契约携带 delta；正常结束标记与错误事件也要有文档。headers 发出后，服务端不能再改 HTTP status，因此要区分 stream 开始前后的故障。客户端断连后我会发送 cancel，并等 engine 确认停止、KV 回收后再结算实际 usage 和归还并发 slot。
>
> 指标方面，我会同时看 API status/error code、TTFT、流中断、admission 拒绝、实际 token usage 和 engine 终态时间。request ID 放日志和 trace，不放高基数 metrics label。遇到限流和过载时，调用方会根据稳定错误码和 `Retry-After` 采取不同动作。

如果项目没实现幂等流恢复或 usage final chunk，要直接说明边界和补齐方案，不要声称协议语义已经完整。

## 57.30 小练习

### 57.30.1 练习一：走一条请求

给一个 `stream=true` 的 chat 请求画出 API 到 engine 的流程。标出每一步需要哪些字段、哪些操作会访问 tokenizer/GPU，以及响应头在哪个位置发出。

### 57.30.2 练习二：排查客户端收不到增量

API 日志显示 engine 每隔一段时间产出 delta，但浏览器只在请求结束后看到完整答案。按顺序检查直连 response、SSE 空行、代理 buffering、Content-Type 和客户端解析逻辑。说明每项检查能区分什么原因。

### 57.30.3 练习三：模拟断连资源泄漏

客户端收到 3 个 chunk 后断网。列出请求状态、cancel 信号、engine 终态、KV 回收、usage 结算和并发 slot 的先后关系；再说明如果 engine 没确认取消就先释放 slot，会造成什么容量问题。

### 57.30.4 练习四：设计错误契约

分别为无效 key、无模型权限、context 超限、tenant token 额度耗尽、worker 暂时无可用容量设计 status、稳定 `code`、用户处理建议和是否可重试。特别说明 413 的 HTTP 含义以及你选择的 context length 映射。

### 57.30.5 练习五：实现一个兼容性表

列出服务支持的 `model`、`messages`、`stream`、输出 token 上限、`usage` 和工具调用字段，写清每个模型是否支持，以及未支持参数会被拒绝还是忽略。

## 57.31 本章总结

1. 兼容 API 的价值是降低接入成本；真正兼容还要对齐字段语义、错误、stream 和结束状态。
2. Chat 请求要经过模型对应的 chat template 和 tokenizer；只有完成 tokenization 后才知道准确的输入长度。
3. SSE 用 UTF-8 文本和空行边界传事件；`[DONE]` 等 payload 约定属于具体 API，不属于 SSE 标准。
4. 发送 HTTP headers 后无法再修改 status；流中错误要靠已公布的事件语义表达。
5. 客户端断连后要取消 engine，并等待生成与 KV 等资源确认释放，再更新 usage 和并发额度。
6. 鉴权、模型授权、rate limit、系统 admission 是不同检查；错误码和重试建议要具体、可机器判断。
7. request ID 和 trace ID 放日志/trace；metrics label 保持低基数；prompt 与凭证遵守数据最小化。
8. 生产 API 的质量要用客户端、代理、错误路径和断连场景验证，不是只看一次成功的 HTTP 请求。

## 57.32 研究证据记录

- 本轮来源版本、支持范围和未验证边界见[研究记录](../../research/book-24-llm-inference-engine/book24-openai-compatible-api-sse-auth-rate-limit-evidence-2026-12-09.md)。

## 本章面试题

**Q1：为什么设计 OpenAI-compatible API 而不是完全自研协议？**
回答要点：利用客户端/SDK/工具/生态/迁移/网关/评测/多云，降低接入/培训/集成成本；但字段/流式/工具/错误/usage/模型名/停止/格式/版本/行为并非完全一致/随时间变；需明确兼容目标/子集/差异/兼容测试/版本/文档，不能声称完全兼容。

**Q2：Chat Completions/Completions 请求字段怎样校验/映射？**
回答要点：model/messages/role/content/max_tokens/temperature/top_p/stop/stream/stream_options/tools/tool_choice/response_format/usage/seed/频率惩罚/$多模态；校验类型/范围/必填/未知/长度/上下文/租户/模型；映射模板/tokenizer/采样/停止/工具/流式/订单/错误；版本/差异/默认。

**Q3：从 HTTP 请求到 EngineRequest 的生命周期是什么？**
回答要点：接入/认证/租户/限流/校验/解析→模型/模板/tokenize/长度/预算/队列/准入→调度/prefill/decode/采样/约束→流/响应/usage/结束/错误→释放/计费/日志/审计；请求 ID/trace/取消/超时/断连/重试/幂等；异步/队列/状态/客户端断开/KV。

**Q4：SSE 流式响应有哪些协议/实现坑？**
回答要点：Content-Type 事件流/事件/ data/空行/心跳/注释/flush/缓存/代理/压缩/分块/断连/重连/事件顺序/重复/结束标记/错误/usage；delta 不是完整文本/累积/最后 chunk/流中错误/HTTP 状态/Sup 无法改；客户端/网关/超时/缓冲/取消/释放/KV/指标；测试各种客户端/网络。

**Q5：错误响应格式/错误码分层/流中错误怎样设计？**
回答要点：400/401/403/404/413/422/429/500/503/504 等区分请求/认证/权限/上下文/限流/服务/超时/模型/工具/内部；JSON error 对象/message/type/code/param/请求 ID/重试提示；流前 HTTP/流中 error 事件+结束/部分输出；不泄露栈/密钥/租户；日志/audit/告警/客户端处理。

**Q6：流式请求在流开始前/开始后出错怎么返回？**
回答要点：流开始前用 HTTP 错误/JSON/不打开流；开始后已发 200/head/chunk 无法改状态，需发送 error 事件/错误块/结束/usage/连接关闭/日志/客户端识别；部分输出/内容/去重/重试/幂等/收费；不要静默截断/当成功/发送 SSE 不完整；协议/测试/文档。

**Q7：鉴权/租户/模型权限/配额/限流/并发/Token 限流怎样做？**
回答要点：API key/JWT/租户/用户/角色/模型/端点/工具/数据权限；每租户/用户/模型/请求的 QPS/并发/token/上下文/输出/费用配额；令牌桶/滑动窗口/并发计数/队列/公平/优先级/突发/超时；401/403/429/Retry-After/错误；审计/密钥/轮换/日志脱敏；限流/准入/排队/降级。

**Q8：Request ID、trace ID、idempotency key 和日志隐私怎样设计？**
回答要点：请求/响应/流/错误/trace span/日志带 request ID/trace/租户/模型/版本；idempotency key 去重/缓存/并发/状态/过期/幂等副作用/重试；日志不记录完整提示/令牌/个人数据；采样/脱敏/保留/访问/审计；跨服务/客户端/排障/计费；流/异步/重试一致。

**Q9：API 兼容性/流式/usage/限流如何测试？**
回答要点：契约/字段/默认/校验/错误码/header/流式事件 [DONE]/delta/usage/停止/长度/工具/多模态/工具/SSE/断连/慢客户端/并发；与官方 SDK/客户端/参考/回归/版本差异/兼容矩阵；压测 QPS/并发/尾/错误/429/资源/成本；日志/指标/安全/隔离；记录版本/已知差异/文档。

**Q10：面试中怎样设计推理服务 API 层？**
回答要点：需求/客户端/模型/协议/SLO/安全/租户/预算→API/协议/兼容子集/鉴权/校验/限流/队列/路由→Engine/流式/错误/取消/超时/预算/usage→日志/trace/审计/计费/配额/密钥→部署/灰度/版本/测试/压测/回滚/兼容/边界；区分引擎/API/平台职责；不把兼容当完全相同。
