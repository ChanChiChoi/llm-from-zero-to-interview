# Gemini Interactions 状态与恢复合同：2026-12-07 复核

检索日期：2026-12-07。复核 Gemini Developer API Interactions 的会话续接、工具往返、thinking state、SSE 恢复、后台状态、输出限制和保存期限。来源为 Google AI Studio 当前文档、API reference 和官方 Google Gen AI SDK release history。没有向 Gemini API 发请求，也没有运行 SDK。

## 当前官方证据

| 主题 | 当前文档支持 | 边界 |
|---|---|---|
| Interactions 定位 | 官方 overview 称截至 2026-06 GA，并推荐新项目使用。当前文档也指出原 generateContent 仍受支持。[Interactions overview](https://aistudio.google.com/docs/interactions-overview) | 这是访问日的公开产品描述；不表示每种模型或账户功能都相同。 |
| 服务端对话续接 | 创建后续 Interaction 时传入前一 Interaction 的 ID 为 previous_interaction_id，服务端取回 conversation history。tools、system_instruction、generation_config 是当前 Interaction 的配置，下一轮需要时须重发。[Server-side state](https://aistudio.google.com/docs/interactions-overview#server-side-state) | 只恢复对话历史，不包含宿主 task、权限、工作区或外部系统回执。 |
| 无状态历史 | 客户端可在后续请求中自己提交完整历史。[Interactions overview](https://aistudio.google.com/docs/interactions-overview) | Thinking guide 要求原样保留所收到的 thought blocks；摘要不能替代协议历史。 |
| 工具调用配对 | FunctionCallStep.id 标识一次调用，FunctionResultStep.call_id 要匹配该 ID。[Interactions API v1 reference](https://aistudio.google.com/api-reference/interactions-api?api-version=v1) | API 表示请求和回传，不替宿主执行工具或证明外部副作用恰好执行一次。 |
| Thought signature | 当前 thinking guide 称 thought step 含必有的加密 signature；summary 可选，可能为空。stateful 使用 previous_interaction_id 时服务器处理 thought 与 signature；stateless 时必须原样回传全部 thought blocks，built-in tool steps 也可能有签名。[Thinking guide](https://aistudio.google.com/docs/thinking) | API reference 的 ThoughtStep 将 signature 列为 string，但未标 required，文档详细度不一致。书稿采用安全的操作结论：不解码、删除、改写或补造收到的签名；依赖缺省字段行为需针对具体版本验证。 |
| Interaction 状态 | API v1 reference 列出 in_progress、requires_action、completed、failed、cancelled、incomplete、requires_continuation。最后一种要求在下一请求提交本次 token。[Interactions API v1 reference](https://aistudio.google.com/api-reference/interactions-api?api-version=v1) | 状态范围绑定参考中列出的 API 版本；状态完成不证明外部工单/数据库动作已经发生。 |
| SSE 恢复 | Streaming guide 通过 SSE 暴露 typed events、step start/delta；API event schema 带 event_id，文档说明该 token 用于从此事件恢复 stream。[Streaming](https://aistudio.google.com/docs/streaming)、[API v1 reference](https://aistudio.google.com/api-reference/interactions-api?api-version=v1) | 事件恢复不重新执行宿主工具，不证明工具副作用成功。 |
| Background execution | 设置 background=true 后立即返回 Interaction ID，可轮询状态、stream 进展或重新连接；必须 store=true，store=false 会返回 400。[Background execution](https://aistudio.google.com/docs/background-execution) | 模型列表、服务等待时间和账户资格变化；本记录没有账户验证。 |
| Thinking token 上限 | max_output_tokens 包括 thought tokens；它是硬上限，思考阶段触顶可能 incomplete、截断或空答复，已产生的 thought token 仍计费；降低 thinking_level 是减少成本/延迟的官方建议。[Thinking guide](https://aistudio.google.com/docs/thinking#token-limits) | 不写模型特定固定最大值，因模型配置和 API revision 可变化。 |
| 数据存储 | 默认 store=true。当前文档列付费层 55 天、免费层 1 天；付费项目可设 7、14、28、55 天；store=false 与后台和 previous_interaction_id 续接不兼容。可按 Interaction ID 删除。[Data storage and retention](https://aistudio.google.com/docs/interactions-overview#data-storage-retention) | 账户、项目、保留设置与产品政策需按部署日确认；删除 Gemini 记录不等于删除宿主日志或外部副作用。 |
| SDK 版本 | [官方 Python SDK releases](https://github.com/googleapis/python-genai/releases) 现已推进到 v3.7.0；v3.0.0 的 release note 记录默认 Developer API version 从 v1beta 切到 v1。 | 章节不固定历史版本或默认值，只建议部署时记录 SDK、API revision/version 和 model ID。 |

## 教学组织选择

正文以“工单评论已发出、宿主断线、回执未知”为同一故障演练，将不同恢复值分别贴到对话、事件流、解码、工具往返和外部工单对象上。使用动作顺序、状态对照和面试答法解释字段，不从 API schema 或模型思维机制直接开篇。此处是章节组织取舍，不声称固定教学效果。

## 未验证边界

- 未在具体项目、模型、地区和 SDK 版本下发请求。
- 未复现 SSE 断线恢复、后台轮询、SDK 自动续接或 signature 重放。
- 保留窗口、模型可用性、API revision 和 SDK 默认值会更新；生产部署须核查当前官方文档。
- signature 是否省略可接受的字段标记存在当前 guide/reference 描述颗粒度不一致；书稿不依赖缺省行为。
