# 工具调用合同、执行归属与副作用重试证据

研究日期：2026-12-07

适用范围：第二十二册第十一章。核对当前供应商 API 中 client/hosted 工具执行与调用结果关联方式、MCP 错误边界、HTTP 方法幂等语义、服务级幂等实践和 `Idempotency-Key` 草案状态。

## 检索范围

通过网页直接阅读 OpenAI、Anthropic、Google、MCP、RFC Editor、AWS Builders’ Library 与 IETF Datatracker 的一手资料。检索主题包括工具执行与结果关联字段、server/client tool 归属、`tools/call` 错误分类、RFC 9110 幂等语义、同一业务请求的安全重放，以及 `Idempotency-Key` 当前版本。只采用来源明确支持的接口事实和实践经验；本轮没有对任何供应商 API 或真实退款系统进行调用或本地实验。

## 来源与证据边界

| 来源 | 资料类型与核对范围 | 可支持的结论 | 不支持的结论 |
| --- | --- | --- | --- |
| [OpenAI Function Calling](https://developers.openai.com/api/docs/guides/function-calling)、[OpenAI Using tools](https://developers.openai.com/api/docs/guides/tools) | 官方 API 文档；工具往返、`tool_call_id`、Responses `call_id`、自定义函数与 built-in tools | 自定义 Function Calling 的示例由应用执行代码并回传结果；Chat Completions 用 `tool_call_id`，Responses 输出 `call_id` 用于提交函数结果；built-in tools 是平台提供的另一类能力。 | 不能把不同 OpenAI API 的调用字段混用；也不能据工具名字推断凭据持有方、数据处理地点或所有副作用责任。 |
| [Anthropic Tool reference](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-reference)、[Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls) | 官方 Messages API 文档；server/client tools、`tool_use`/`tool_result` 和 `is_error` | Anthropic 文档把其 server tools 定义为在 Anthropic 基础设施执行，把 client tools 定义为由应用执行；client tool 结果以对应 `tool_use_id` 回填，错误可用 `is_error` 表示。当前工具类型和版本需逐项查对应文档。 | 不代表其他 provider 或远端 MCP server 使用相同的运行模型、字段或部署责任。 |
| [Gemini Function Calling](https://aistudio.google.com/docs/function-calling) | Google 官方 API 文档；Interactions 的 `function_call`、应用函数执行与 `function_result` 示例 | 自定义 function call 可由应用解析名称和参数、执行函数，再按 `call_id` 返回 `function_result`。 | 不代表 Gemini API 与 OpenAI/Anthropic 的消息合同同构；产品工具与自定义函数仍须分别按其文档判断。 |
| [MCP 2026-07-28 Tools 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) | 官方协议规范；`tools/call` 与 Error Handling | `tools/call` 报告工具执行结果；规范区分 JSON-RPC protocol errors（例如未知工具、请求格式错误、server errors）和带 `isError: true` 的 tool execution errors（如输入校验、API 与业务错误）。 | MCP 的错误形状不等于供应商 Function Calling 的错误对象，也不替代业务层定义的重试、幂等和授权合同。 |
| [RFC 9110 §9.2.2](https://www.rfc-editor.org/rfc/rfc9110.html#section-9.2.2) | IETF Standards Track RFC，2022-06 | HTTP 方法幂等关注多个相同请求对服务器的预期效果是否与单次请求相同；RFC 将 PUT、DELETE 和安全方法列为幂等方法。 | 不证明某个具体 POST、退款服务或复合工作流实现了业务层去重；也不等同于响应字节必须相同。 |
| [AWS：Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/) | Amazon Builders’ Library 工程实践文章 | AWS 描述了调用方提供请求标识、按 caller 与 request ID 识别重试、对业务变更与 key 记录采用原子协调，以及相同 ID 搭配不同参数时返回校验错误的经验；文章也提醒参数相同不必然代表用户表达的是同一意图。 | AWS 的服务设计经验不是每个 API 已支持相同行为的证明；不能将参数 hash 或相同业务对象/金额当作普遍可靠的意图标识。 |
| [IETF `Idempotency-Key` draft-09](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/) | Datatracker 状态与草案正文；页面显示 draft-09，2026-11-21 更新，Active Internet-Draft，预期 2027-05-25 到期 | 截至 2026-12-07 仍不是 RFC；草案把 key 定义为客户端生成、供资源识别同一请求后续重试的值，并规定不得将同一 key 用于不同请求 payload，建议资源定义 key 有效期。 | 不代表服务端已实现该头字段，也不构成可对任意 HTTP 服务盲目重试的保证；实际支持、key 范围、保留时间和错误响应需查目标资源合同。 |

## 教学例子的边界

章节中 `refund-request-8f31` 及退款超时后的状态路径是解释请求意图、Provider 调用关联 ID、业务幂等标识和 Runtime 任务 ID 区别的合成教学设定，不代表某个供应商的实际退款接口。对真实服务，必须查清调用状态查询是否权威、重复请求响应、key 的 caller/tenant 范围、参数一致性和有效期；没有服务级保证时，超时可能意味着状态未知，不能推断为“未执行”。
