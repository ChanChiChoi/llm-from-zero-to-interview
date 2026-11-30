# 第 3 章 工具 Schema 与 JSON Schema 约束

工具定义要让模型知道可以提出什么请求，也要让接收方知道参数长什么样。本章以 JSON Schema Draft 2020-12 说明常见结构约束，再区分标准 schema、各 API 支持的 schema 子集，以及业务系统最终要检查的内容。工具输入 schema 描述的是调用参数；它不自动约束工具返回结果，也不替代业务判断或授权。

## 3.1 工具描述、输入 schema 与输出约定

一个工具接口通常有几个不同部分：名称标识要调用的能力；描述解释这项能力适用于什么任务；输入 schema 描述模型提出调用时应提供哪些参数，以及参数的结构；输出约定则说明执行方返回什么结果、调用方怎样消费它。

例如，一个订单查询工具可以叫 `find_order`，描述为“按订单号查询订单状态”，并要求参数对象中包含字符串类型的 `order_id`。这四项信息解决的问题不同：名称供接口识别，描述供人和模型理解用途，schema 约束输入结构，输出约定帮助应用解释查询结果。

不同 API 对这些字段的命名和放置方式并不统一：OpenAI function 工具把输入约束放在 `parameters`，Anthropic Messages 使用 `input_schema`，Gemini Function Calling 使用 `parameters`。这些字段描述的是工具输入；不要因它们使用 JSON Schema 或相近格式，就推断结果也被同一 schema 约束。[OpenAI Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)、[Anthropic 工具定义](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)、[Gemini Function Calling 指南](https://aistudio.google.com/docs/function-calling)

在 JSON Schema 中，`description` 是解释性信息，帮助理解 schema 或引导模型；它不等同于 `type`、`required` 或 `maximum` 这类结构断言。比如写着“数量最多 20”的描述，并不会自动让所有 validator 拒绝数量 21。要检查这样的值，须使用受支持的约束关键字，并确认实际 validator 或生成 API 确实执行了它。[JSON Schema Core](https://json-schema.org/draft/2020-12/json-schema-core)

## 3.2 JSON 对象、字段存在性与值约束

JSON Schema 描述的是数据结构和值。工具参数常是 `object`：`properties` 为对象中的字段定义 schema，`required` 单独列出必须出现的字段。一个字段在 `properties` 中出现，并不自动意味着它必填；一个字段值为 `null`，也不等于这个字段缺失。[JSON Schema 对象指南](https://json-schema.org/understanding-json-schema/reference/object)

| 关键字 | 它约束什么 | 读者需要注意什么 |
| --- | --- | --- |
| `type` | 值的类型，例如对象、字符串、整数、数组或布尔值 | 字符串形式的数字不会自动变成数字 |
| `properties` | 对象中已命名字段各自的结构 | 默认不要求这些字段出现 |
| `required` | 对象必须包含的字段名 | 约束“是否存在”，不单独规定该字段的值类型 |
| `additionalProperties` | 未在对应对象 schema 中声明的额外字段 | 标准默认允许额外字段；`false` 才表示拒绝它们 |
| `enum` | 值必须等于列举项之一 | 只能检查候选值是否属于集合，不能判断该选项是否符合当前业务意图 |
| `minimum`、`maximum`、`minItems` | 数字范围或数组长度 | API 端未必支持，或未必在生成时强制执行 |

例如，若 `required` 只列出 `query`，那么缺少 `limit` 可以仍然符合 schema；但若 `limit` 的 schema 是整数，显式提供 `"limit": null` 就不符合这个类型。只有把 `null` 列入允许的类型，`null` 才是有效值。`default` 也是 schema 中的注释信息；是否补上默认值，需要消费数据的程序另行实现。[JSON Schema 对象指南](https://json-schema.org/understanding-json-schema/reference/object)、[JSON Schema 验证词汇](https://json-schema.org/draft/2020-12/json-schema-validation)

字符串和数字也有相应关键字，例如 `pattern`、`minimum` 和 `maximum`。按 Draft 2020-12，`pattern` 中的正则表达式不默认锚定到整个字符串；若要表达整个值都必须匹配，应按需要加 `^` 和 `$`。`format` 的角色还取决于 validator 使用的 vocabulary：它可能提供日期、邮箱等语义注释，也可能作为断言执行。因此，不能只看到 schema 写了 `format: date` 就断言所有验证器都会拒绝无效日期。[JSON Schema 验证词汇](https://json-schema.org/draft/2020-12/json-schema-validation)

## 3.3 组合、条件与互斥字段的表达

当参数结构有分支时，可以用组合 schema 表达不同条件。理解这些关键字时，可以先把它们和普通逻辑对应起来：

- `allOf`：数据必须同时通过列出的每个子 schema。
- `anyOf`：数据通过其中一个或多个子 schema 即可。
- `oneOf`：数据必须恰好通过一个子 schema。
- 条件 schema `if`、`then`、`else`：某个条件成立时，再应用对应分支的约束。

设想一个查找工具可以按订单号或邮箱查询。若接口规定恰好选择一种查找方式，`oneOf` 可描述互斥分支；若业务允许两种条件同时出现，`anyOf` 的逻辑不同。只有写清分支中哪些字段必填、哪些字段不允许同时出现，schema 才表达了预期的输入关系。若所有分支都宽松地忽略额外字段，同一个对象可能同时匹配多个分支，从而不符合 `oneOf`。

`allOf` 也不是面向对象语言里的继承。它只是要求同一份输入分别满足多个 schema；对象属性是否额外，还要结合 `properties`、`additionalProperties` 等关键字各自所在的 schema 位置理解。把几个简单 schema 拼在一起，不保证就能得到想象中的“子类”。[JSON Schema 组合指南](https://json-schema.org/understanding-json-schema/reference/combining)、[JSON Schema 条件指南](https://json-schema.org/understanding-json-schema/reference/conditionals)

这些组合能力能描述更丰富的分支，但也让人、validator 和模型 API 更难保持一致。应先确认任务是否真的需要复杂分支；有时明确的模式字段加简单条件，比嵌套多层组合更易读。若要把同一 schema 发给多个 provider，还须分别核对其可用关键字和组合限制，不能仅因为 schema 在标准中有效就认为每个端点都接受它。

## 3.4 标准 schema 与模型 API 支持子集

JSON Schema Draft 2020-12 规定了一套通用语义；模型 API 只实现其中一部分，或在 schema 输入到生成机制前进行转换。以下是截至 2026-11-30 核验的几种具体合同：

| 接口 | 工具输入 schema 的公开约束 | 额外注意 |
| --- | --- | --- |
| OpenAI Chat Completions / Responses function tools | 使用 JSON Schema 描述参数。strict 模式要求每个 object 设 `additionalProperties: false`，并把 `properties` 中所有字段列为 `required`；若业务上可选，可用包含 `null` 的类型表示。 | Chat Completions 默认非 strict；Responses 在省略 strict 时会尝试规范化成 strict 兼容形式，不兼容时可能回退到 best-effort 非 strict。strict 子集不支持全部标准关键字。[Function Calling](https://developers.openai.com/api/docs/guides/function-calling)、[Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses) |
| Anthropic Messages tool use | 工具使用 `input_schema`；`strict: true` 可以对受支持子集启用符合 schema 的受约束生成。 | 当前文档列出 `oneOf`、数值上下界、字符串长度等限制。Anthropic SDK helper 可把部分不支持的约束移入描述文字，并在相应 helper 验证时再按原 schema 检查；描述文字本身不是硬约束。[Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)、[Structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) |
| Gemini Function Calling | 函数参数放在 `parameters`；官方文档说明其只支持 OpenAPI schema 的子集。 | 复杂或深层 schema 可能被接口拒绝，须针对当前端点检查。[Function calling](https://aistudio.google.com/docs/function-calling) |

Gemini 的 `response_format.schema` 用于 structured output，是另一种输入位置和用途；该模式支持 JSON Schema 子集，但官方也指出部分约束（例如 `minLength`、`maxLength`、`uniqueItems`）不会由其受约束生成机制强制执行，需要调用方自行验证。不要把 structured-output schema 的关键词表直接当作 Gemini 工具参数 `parameters` 的完整支持表。[Gemini Structured Outputs](https://aistudio.google.com/docs/structured-output)

这类差异不只是字段名不同：API 可能限制哪些 schema 能提交，选择是否启用 strict 约束生成，或由 SDK 转换 schema。Anthropic 文档例如说明其 helper 会把部分不支持的约束从实际 schema 中移除并写入描述，再由本地验证 helper 检查原 schema；Google structured-output 文档则列出生成机制不会强制的约束。应用应确认实际发送的 schema 和后续验证行为，而不是把“本地 schema 文件”误当成服务端一定按原样执行的合同。[Anthropic Structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)、[Gemini Structured Outputs](https://aistudio.google.com/docs/structured-output)

## 3.5 结构合规并不等于调用正确

回到 `find_order`：参数中的 `order_id` 是字符串，结构上可能有效，但订单号可能不存在；订单也可能不属于当前用户，或当前状态不允许执行后续操作。Schema 只能检查它所表达、并且实际 validator 执行的结构条件，无法仅凭参数对象确认这些业务事实。

可以把检查分成三层：

1. **数据结构**：参数是否是可解析的 JSON，字段和类型是否符合实际使用的 schema。
2. **业务语义**：引用的对象是否存在，状态是否允许当前动作，参数是否符合用户实际请求。
3. **授权策略**：当前用户、租户或主体是否有权读取该对象或执行该动作。

例如 `status: "cancelled"` 可以是合法枚举值，但不能说明这位用户有权取消对应订单；`order_id` 也可以是合规字符串，却不一定是用户所指的订单。应用应依据实际数据、业务状态和授权关系作出后续判断。OpenAI strict 与 Anthropic strict tool use 描述的是受支持 schema 下的参数结构符合性；Google 文档也提醒调用方仍需验证 schema 合规但语义错误的输出。[OpenAI Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)、[Anthropic Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)、[Gemini Structured Outputs](https://aistudio.google.com/docs/structured-output)

因此，“通过 schema 校验”只回答参数是否符合某些可检查的形状和值约束。它不证明工具选择正确、参数符合用户意图、业务允许该操作或调用者已获授权。下一章讨论模型怎样选择工具与调用方式；参数的业务语义校验和工具权限分别在第五章与第十二章展开。
