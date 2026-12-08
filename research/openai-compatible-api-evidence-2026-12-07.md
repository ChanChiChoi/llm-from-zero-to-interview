# OpenAI-Compatible API 迁移：2026-12-07 官方合同复核

检索日期：2026-12-07。复核对象是 OpenAI SDK/Chat Completions 或 Responses 格式连接到其他服务时，调用方可能实际依赖的 endpoint、字段、工具、reasoning、流式、会话、错误和用量。使用各供应商官方文档；没有向任何 endpoint 发请求，没有运行 SDK 或迁移测试。

## 当前官方合同与边界

| 主题 | 复核事实 | 边界 |
|---|---|---|
| 接口复用范围 | OpenAI 当前迁移指南仍写明 Chat Completions 受支持，并建议新项目使用 Responses；Responses 用 typed items，与 Chat Completions 的 messages/choices 结构不同。[Migrate to Responses](https://developers.openai.com/api/docs/guides/migrate-to-responses) | OpenAI 对自身接口的说明，不给其他服务兼容性背书。 |
| Anthropic OpenAI SDK compatibility | [OpenAI SDK compatibility](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk)，2026-12-07 访问。页面称兼容层主要用于测试和比较 Claude 能力，多数场景不是长期生产方案；建议完整能力使用原生 Claude API。当前文档写明 system/developer 消息会从会话任意位置提取、合并到顶层 system；function-tool strict 忽略；reasoning_effort 忽略；音频与文件输入返回 400；不少不支持字段静默忽略。 | 限定为 Anthropic 该 compatibility layer，不外推到 Claude Messages API 或其他供应商。模型相关限制还需按页面细节核验。 |
| Gemini compatibility | Google 当前兼容文档从 Gemini OpenAI compatibility 页面跳转到 AI Studio 文档；推荐已使用 OpenAI 库者可复用，新的集成优先考虑 Gemini API。其 reasoning_effort 映射表按 Gemini 家族和模型列出差异，xhigh 并非所有模型支持。[Gemini OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai) | 在线页面、模型映射与 beta 范围会变；本文只用它说明 reasoning 参数需按具体模型核对，不写稳定的全局映射。 |
| DeepSeek Responses | [Using the Responses API](https://api-docs.deepseek.com/guides/responses_api/)，2026-12-07 访问。当前文档写明 previous_response_id 与 conversation 不支持，store 始终 false，background 不支持；parallel_tool_calls 被忽略且并行调用始终启用。Responses SSE 的终态为 response.completed / response.incomplete / response.failed，不发送 data: [DONE]。 | 只对该服务文档和当下实现成立；没有在真实账户或 SDK 上 probe。 |
| 兼容测试 | 各官方文档都区分 endpoint、字段支持条件、错误与扩展参数；单次 SDK 请求成功并不能推出工具/流式/会话等应用行为。 | 本记录没有进行端到端测试，所有未明示合同保留为未知。 |

## 教学组织选择

正文用一个真实样式的迁移任务串起检查：将代码 Agent 从原接口切到 Anthropic 兼容层，发现字段变化后决定是否继续；以 DeepSeek Responses 的状态/终止合同作第二个短例子。采用最小接入代码、差异表、工具流程、测试矩阵和面试回答。删去不影响读者做迁移决策的论文定量发现及多供应商字段目录，不声称讲解顺序有普遍学习效果。

## 未验证边界

- 未在 Anthropic、Gemini 或 DeepSeek 账号中提交真实请求。
- 未验证当前 SDK 版本、区域、模型、workspace、速率限制、账单和 staging 行为。
- 兼容合同、模型能力、字段默认值、错误、限流、价格与服务条款会更新；部署日应再次核对官方文档。
