# 工具结果回填与模型上下文：接口字段和内容载体证据

研究日期：2026-12-07

适用范围：第二十二册第六章。核对自定义函数调用结果与原请求的关联字段、结果消息形态、可接受的多模态内容及工具托管执行边界。

## API 结果合同

| API | 官方资料 | 已核实内容与范围 |
| --- | --- | --- |
| OpenAI Chat Completions / Responses | [Function Calling](https://developers.openai.com/api/docs/guides/function-calling)、[Migrate to Responses](https://developers.openai.com/api/docs/guides/migrate-to-responses) | Chat Completions 中以 tool call `id` 对应 `tool_call_id`；Responses 的 `function_call` 有独立 `call_id`，应用用 `function_call_output.call_id` 关联结果。普通 function output 常用字符串；图片和文件可以传对应内容对象。不同 API 形态不应混同。 |
| Anthropic Messages | [Handle tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls) | client tool 的结果以 `tool_result.tool_use_id` 关联 `tool_use.id`，放在后续 `user` 消息；相关工具结果必须紧接工具请求，结果块要排在该消息内容块前部。`content` 可以是文本或支持的 `text`、`image`、`document`、`search_result` 块，失败时可用 `is_error`。server tool 由 Anthropic 执行，不要求 client 以同样方式回填。 |
| Gemini Interactions v1 | [Function calling with the Gemini API](https://aistudio.google.com/docs/function-calling)、[Interactions API v1 reference](https://ai.google.dev/api/interactions-api-v1) | 应用使用 `function_result.call_id` 匹配 `function_call.id`；有状态续接示例使用 `previous_interaction_id`。结果以 `result` 承载，文档展示直接字符串、对象及由 text/image/document 等内容项组成的数组。此处特指 Interactions API，不把它的字段套到 Gemini 的其他端点。 |

## 教学与工程边界

UMD 的 [Tool Use in LLMs](https://www.cs.umd.edu/class/fall2026/cmsc389A/tool-use.html) 展示从工具调用到应用执行、按 ID 回传结果再让模型续答的交互循环；它用于解释教学直觉，provider 的字段仍以各家当前 API 参考为准。模型可消费的内容取决于具体回填的文本、对象或内容块；只传文件名或应用内部标识不能假定文件内容已经进入模型上下文。

用户问“房间是否适合轮椅通行”的示例把多模态结果承载原则应用到假设的楼层平面图工具。资料并未证明图片一定能回答该问题；图像标注清晰度、模型可用输入类型及工具本身数据质量仍是独立边界。

本轮未声称某一种 provider 的回填对象在其他 API 中通用，也未对多模态结果的识别准确率作跨产品结论。
