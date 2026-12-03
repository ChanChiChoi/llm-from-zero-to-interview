# 第十一册第二章结构研究：多轮聊天服务

检索日期：2026-12-01

## 研究问题与范围

研究“设计 ChatGPT 服务”这一系统设计面试案例应围绕哪些读者任务组织，重点核查多轮状态、流式事件与恢复、请求幂等，以及服务系统与模型推理内部的责任边界。研究对象是文本聊天服务的架构和面试教学组织；不据此推断 OpenAI 或其他厂商的未公开内部架构，也不替代推理平台、RAG、Agent、安全和评估专章的研究。

检索平台：网页搜索及来源原文页面。检索词包括 `Design ChatGPT system design interview`、`ChatGPT service streaming reconnect context cost`、`SSE Last-Event-ID WHATWG`、`OpenAI Responses streaming sequence_number background resume`、`OpenAI conversation state stateless previous_response_id`、`HTTP Idempotency-Key IETF draft`、`Google SRE overload retries`。中英文主题词交叉检索。筛选系统设计面试组织材料、协议标准、当前官方接口文档和通用可靠性资料；未使用搜索结果中的流量估算或未核验的产品规模数字。

## 外部主题与组织发现

| 主题 | 来源发现及其支持范围 | 边界与结构启示 |
| --- | --- | --- |
| 面试题的核心范围 | Hello Interview 的《Design ChatGPT》将 LLM 视为被调用的黑盒，范围设为文本输入/输出和保存会话；其公开结构包含需求、核心实体、接口、高层设计，再展开流式输出、断线恢复、GPU 调度、用户配额、长会话成本和取消。 | 这是一个公开教学样例，能说明一条常见的面试组织路线，不能证明唯一或普遍最优的编排，也不覆盖本册可能需要的深入工程讨论。其页面中的规模估算是作者在特定日期的假设，不作为本书容量事实。 |
| SSE 事件游标与重放 | WHATWG HTML Living Standard 规定 `id` 与 EventSource 重连时的 `Last-Event-ID` 请求头行为。它没有规定服务端必须保存事件、保存多久、如何鉴权或如何补发。 | 应清楚区分传输层游标、应用事件序号、事件缓冲/日志和响应持久状态；重连语义属于应用设计，不能由 SSE 标准单独保证。 |
| 流式接口与序号 | OpenAI 当前 Responses 文档说明流式调用使用 SSE，并列出语义事件及 `sequence_number`。OpenAI Background mode 文档支持以最后事件序号作为 `starting_after` 恢复已创建为流式的后台响应。 | 这些是单一供应商当前公开 API 能力；接口和字段可能变化，不能把 `starting_after`、事件名称或供应商持久化承诺写成通用协议。它们可作为当前实现对比的例子。 |
| SSE 与 WebSocket 的选择 | OpenAI 文档同时说明 SSE 流式响应，也提供用于长时、多轮工具工作流的 WebSocket 模式。 | 不能把 SSE 或 WebSocket 宣称为所有聊天系统的标准答案；应根据消息方向、持续连接、控制频度、恢复模型和应用状态需求选择。当前章节把 WebSocket 重点关联实时语音/双向交互，可补上它也可能用于文本工具工作流的条件，但是否在本章展开要待全书边界审视。 |
| 多轮上下文与状态所有权 | OpenAI Conversation state 文档指出单次文本生成请求本身可按无状态请求处理，多轮上下文可由调用方显式提供，也可用 `previous_response_id` 等供应商能力链接。 | 供应商托管的响应链与产品自己的会话/权限/删除状态不是同一概念。章节应说明会话状态由哪一层拥有、如何重建上下文，并把厂商接口作为版本化示例。 |
| 非幂等请求重试 | IETF HTTPAPI 工作组的 `Idempotency-Key` Internet-Draft -09（2026-11-21 发布，状态仍为 Internet-Draft）说明客户端键用于识别同一请求的重试；服务端应定义键的生命周期/过期策略，对并发重复请求与已完成后的重试分别处理。 | 这是尚未成为 RFC 的工作草案，不应称为已定稿标准。它支持把幂等键、请求指纹、并发去重、重试回放和计费对象作为一个完整设计问题，而不是只给 API 增加一个 header。 |
| 过载与重试 | Google SRE 资料讨论重试如何放大故障、队列/动态超时/负载丢弃，以及尽早失败、服务降级和公平性。 | 这些是通用在线服务可靠性原则，不是 LLM 专属方案。章节可用它们解释聊天服务在模型或数据库过载时的决策，但模型池具体调度应与推理平台内容区分。 |

## 来源记录

### 系统设计面试组织

- **标题：** [Design ChatGPT](https://www.hellointerview.com/learn/system-design/problem-breakdowns/chatgpt)
- **作者/机构：** Hello Interview
- **日期/版本：** 页面于 2026-12-01 访问；页面未提供稳定版本号。
- **类型与阅读范围：** 系统设计面试教学；阅读问题范围、功能需求、非功能需求、高层设计、潜在深挖和预期级别部分。
- **支持：** 公开的一种案例拆解顺序及它选择的文本聊天范围、关键深挖主题。
- **不支持：** 不能证明该顺序提升学习效果，不能证明文中规模数字当前有效，也不能代表任何厂商实际架构。

### 官方流式与会话接口

- **标题：** [Streaming API responses](https://developers.openai.com/api/docs/guides/streaming-responses)；[Responses streaming events](https://developers.openai.com/api/reference/resources/responses/streaming-events)
- **作者/机构：** OpenAI
- **日期/版本：** 页面于 2026-12-01 访问；在线文档持续更新，未见固定文档版本号。
- **类型与阅读范围：** 官方 API 指南/参考；阅读 SSE 流式说明、事件类型和 `sequence_number` 字段。
- **支持：** 当前公开 Responses API 的 SSE 流和事件字段示例。
- **不支持：** 其他厂商/自建服务必须采用相同事件，也不支持这些事件拥有通用保存或重放语义。

- **标题：** [Background mode](https://developers.openai.com/api/docs/guides/background)
- **作者/机构：** OpenAI
- **日期/版本：** 页面于 2026-12-01 访问；在线文档持续更新。
- **类型与阅读范围：** 官方 API 指南；阅读后台响应状态、取消和流断开后以 `starting_after` 恢复的部分。
- **支持：** 当前供应商接口对特定后台流的恢复方式及该方式的先决条件。
- **不支持：** 所有 SSE 应用天然有后台任务、事件留存或相同恢复期限。

- **标题：** [Conversation state](https://developers.openai.com/api/docs/guides/conversation-state)
- **作者/机构：** OpenAI
- **日期/版本：** 页面于 2026-12-01 访问；在线文档持续更新。
- **类型与阅读范围：** 官方 API 指南；阅读手动传入历史、`previous_response_id` 以及 WebSocket continuation 相关部分。
- **支持：** 当前 API 的多轮上下文传递方式及单次请求/托管响应链的接口差异。
- **不支持：** 产品层会话权限、删除、租户隔离或保存保证可以直接交给该接口处理。

- **标题：** [WebSocket mode](https://developers.openai.com/api/docs/guides/websocket-mode)
- **作者/机构：** OpenAI
- **日期/版本：** 页面于 2026-12-01 访问；在线文档持续更新。
- **类型与阅读范围：** 官方 API 指南；阅读持续连接、流复用和长时工具工作流适用场景。
- **支持：** 当前供应商在特定多轮工具工作流中公开提供 WebSocket 模式。
- **不支持：** WebSocket 对所有聊天请求都比 SSE 更快或更合适；页面中的厂商性能结果不能外推到其他模型、负载和网络。

### 协议、幂等与可靠性

- **标题：** [Server-sent events — HTML Living Standard](https://html.spec.whatwg.org/dev/server-sent-events.html)
- **作者/机构：** WHATWG
- **日期/版本：** Living Standard；页面于 2026-12-01 访问。
- **类型与阅读范围：** Web 平台协议规范；阅读 `Last-Event-ID`、事件 `id` 和重连示例。
- **支持：** 浏览器 EventSource 的传输格式和重连游标行为。
- **不支持：** 业务事件日志、授权、持久化、顺序恢复策略和响应状态机。

- **标题：** [The Idempotency-Key HTTP Header Field, draft-ietf-httpapi-idempotency-key-header-09](https://datatracker.ietf.org/doc/html/draft-ietf-httpapi-idempotency-key-header)
- **作者：** Jayadeba Jena、Sanjay Dalal、Dmitrii Tishkin
- **日期/版本：** -09 版本发布于 2026-11-21；2026-12-01 页面仍标为 Active Internet-Draft，非 RFC。
- **类型与阅读范围：** IETF HTTPAPI 工作组 Internet-Draft；阅读键/请求指纹、键生命周期、完成后重试和并发重复请求部分。
- **支持：** 草案建议的 HTTP 幂等键语义及资源方职责。
- **不支持：** 该提案已成为正式标准，或某一 API 的具体键保留时长。

- **标题：** [Production Services Best Practices](https://sre.google/sre-book/service-best-practices/)；[Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/)
- **作者/机构：** Google SRE
- **日期/版本：** 在线 SRE Book 页面于 2026-12-01 访问；内容为通用服务可靠性材料。
- **类型与阅读范围：** 工程实践书籍；阅读 SLO、重试放大、队列、过载保护、动态超时和负载降级部分。
- **支持：** 通用在线服务可靠性与过载机制的解释。
- **不支持：** 某个聊天产品的真实故障率、特定 GPU 集群配置或适用于所有服务的固定阈值。

## 待核边界

- 本记录支持第二章结构和概念关系审视，不构成对当前章节每条技术主张的逐句事实审稿；正式正文精修时需按 02/03 对具体主张重新核验。
- 安全、评估、RAG、Agent、推理调度与模型缓存的专题事实应在各自章节研究，不以本记录替代。
- Internet-Draft、OpenAI 在线文档及产品接口会变化，正文若保留其字段/事件名，应标注访问日期或接口版本并在交付前复核。

## 正文精修补查：事件、恢复与重复请求

检索与原文核对日期：2026-12-01。检索词包括 SSE streaming events sequence number、Last-Event-ID reconnect、WebSocket bidirectional protocol、Idempotency-Key latest draft、OpenAI background stream resume。优先核对 WHATWG、IETF、OpenAI 当前文档，并以既有 Google SRE 记录补足容量和过载边界。

- **OpenAI：《Streaming API responses》**：<https://developers.openai.com/api/docs/guides/streaming-responses>。当前指南说明该 API 通过 SSE 增量传输模型响应，并提醒流式内容在完整响应尚未生成时更难审核。本章据此说明流式带来的审核时序取舍，不把 OpenAI 的接口当作通用协议。
- **OpenAI：Responses streaming events**：<https://developers.openai.com/api/reference/resources/responses/streaming-events>。当前参考列出带类型的响应事件和 sequence_number。正文里的 r-17 与 response.created/output_text.delta 等白鹭事件字段是教学设计；供应商字段只作为当前产品 API 示例。
- **OpenAI：Background mode**：<https://developers.openai.com/api/docs/guides/background>。当前页面说明断线恢复可将最后事件的 sequence_number 作为 starting_after，但需在创建时启用流式，并且非流式创建的响应之后不能再改为流式读取。这是特定 API 对恢复的承诺，不意味着 SSE 一般提供事件持久化或重放。
- **WHATWG：《HTML Standard — Server-sent events》**：<https://html.spec.whatwg.org/multipage/server-sent-events.html>。规范定义 text/event-stream 格式及 EventSource 重连时发送 Last-Event-ID 的行为。应用是否留存事件、校验用户权限、补发还是返回完整快照，仍由应用层设计；这是从规范未定义这些业务语义得出的范围判断。
- **IETF RFC 6455：《The WebSocket Protocol》**：<https://www.rfc-editor.org/rfc/rfc6455.html>。标准定义 WebSocket 客户端与服务端的双向通信协议。本章只据此说明传输能力；事件序号、对话状态、计费和恢复仍属于应用层契约。
- **IETF HTTPAPI：《The Idempotency-Key HTTP Header Field》-09**：<https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/>。Datatracker 在 2026-12-01 显示最新 -09 版本于 2026-11-21 发布，状态仍为 Internet-Draft。草案讨论幂等键、请求指纹、键生命周期、已完成重试与并发重复请求的处理。本章标明其不是正式 RFC，并把白鹭的去重行为表述为 API 服务端必须自行发布的契约。

上述核验只支撑协议、恢复和重试语义，不支持白鹭的生产吞吐、费用、审核效果或模型质量。章节中的容量和成本数字均为教学假设；部署配置需要在实际模型、事件存储和负载下测量。
