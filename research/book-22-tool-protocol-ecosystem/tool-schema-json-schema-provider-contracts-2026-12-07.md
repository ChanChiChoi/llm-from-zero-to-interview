# 工具 Schema 与 JSON Schema 约束：标准语义和 API 合同

研究日期：2026-12-07

适用范围：第二十二册第三章。核对 Draft 2020-12 对对象、字段、组合与注释的定义，以及 OpenAI、Anthropic、Gemini 对工具输入 schema 和结构化输出的当前支持范围。

## 标准语义

| 主题 | 证据 | 可支持的结论 |
| --- | --- | --- |
| Draft 2020-12 | JSON Schema [Draft 2020-12 入口](https://json-schema.org/draft/2020-12/)、[Specification Links](https://json-schema.org/specification-links) | 2020-12 是 JSON Schema 的一个明确 dialect/release；schema 可用 `$schema` 指明目标 dialect。 |
| 对象字段 | [Object reference](https://json-schema.org/understanding-json-schema/reference/object) | `properties` 描述字段但不自动要求出现；`required` 约束字段存在；额外属性默认允许，`additionalProperties: false` 才关闭。缺字段与值为 `null` 是不同情形。 |
| 注释和默认值 | [Annotations](https://json-schema.org/understanding-json-schema/reference/annotations) | `description` 和 `default` 属于注释词汇；校验过程不会因 `default` 缺失就自动填充值。 |
| 组合 | [Boolean combination](https://json-schema.org/understanding-json-schema/reference/combining)、[Conditional validation](https://json-schema.org/understanding-json-schema/reference/conditionals) | `allOf` 要求通过所有子 schema，`anyOf` 要求至少一个，`oneOf` 要求恰好一个；`allOf` 不是面向对象继承。分支 schema 是否允许未知字段会改变实际匹配集合。 |
| `pattern` 与 `format` | Draft 2020-12 [Validation vocabulary](https://json-schema.org/draft/2020-12/json-schema-validation) | `pattern` 不会自动锚定到完整字符串；2020-12 区分 `format-annotation` 与 `format-assertion`。常见 validator 不一定默认把 `format` 当作硬断言。 |

## Provider 合同与实施行为

| 接口 | 当前官方资料 | 支持范围和边界 |
| --- | --- | --- |
| OpenAI Chat Completions / Responses function tools | [Function Calling](https://developers.openai.com/api/docs/guides/function-calling)、[Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses) | `strict: true` 要求对象 `additionalProperties: false`，并将所有 property 列入 `required`；语义上可选的参数可用 `null` 类型表示。Chat Completions 未设置 strict 时默认非 strict；Responses 未设置时会尝试规范化，不能兼容时回退为 best-effort non-strict。可用 schema 不等于完整 Draft 支持。官方说明微调模型的 schema 首次会额外处理后缓存，schema 变化可能增加延迟。 |
| Anthropic Messages strict tool use 与 Structured Outputs | [Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)、[Structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) | 两类功能共享受限 schema 子集：支持有限形式的 `anyOf`/`allOf`，不支持 `oneOf`、数值上下界及字符串长度约束；对象需将 `additionalProperties` 设为 false。不支持特性会导致请求拒绝。SDK helper 可移除部分约束并写入字段描述；如果调用的 helper 实际执行校验，则它还会按原 schema 做本地检查，不能把描述文字当远端硬约束。grammar 首次编译增加延迟，缓存 24 小时；改变 schema 结构或工具集合会失效。 |
| Gemini Function Calling | [Function calling](https://aistudio.google.com/docs/function-calling) | 函数参数只接受 OpenAPI schema 子集；复杂参数 schema 可能超过状态机分支/嵌套限制并被 `400` 拒绝。 |
| Gemini Structured Outputs | [Structured outputs](https://aistudio.google.com/docs/structured-output) | 使用独立的 `response_format.schema`，不是函数工具的 `parameters`。文档明确 `minLength`、`maxLength`、`uniqueItems` 等不由受约束生成器强制，需要应用校验。 |

## 教学和工程判断

JSON Schema 官方 Understanding JSON Schema 文档用可通过/不可通过的对象实例解释 `required`、额外字段和组合条件；这些例子支持在正文用同一个 `find_order` 参数对象走查校验边界。工具参数 schema 应以一个稳定输入对象作为锚点，再分别观察字段缺失、`null`、未声明字段和多分支匹配。

按供应商所述的缓存和复杂度行为推导，稳定 schema、把订单号等运行期数据作为参数值传入，通常比每次请求动态生成 schema 更易控制兼容性和处理延迟；这是由 API 文档推出的工程建议，不是跨平台实测结论。本轮未找到带有公开任务、版本、基线及可复现实验的跨供应商生产比较，因此不报告 strict 模式能降低多少失败率、增加多少延迟，也不把社区文章中的未核验数字写入正文。

## 维护提示

API 的支持子集、strict 默认行为、schema 编译和缓存都可能随端点与产品版本变化。复核时区分工具输入参数、结构化输出 schema、API 接受范围、生成时约束和应用侧 validator；不能由一个入口推断另一个入口的合同。
