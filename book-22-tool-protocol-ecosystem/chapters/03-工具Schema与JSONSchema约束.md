# 第 3 章：工具 Schema 与 JSON Schema 约束

工具定义要让模型知道可以提出什么请求，也要让接收方知道参数长什么样。本章以 JSON Schema Draft 2020-12 说明常见结构约束，再区分标准 schema、各 API 支持的 schema 子集，以及业务系统最终要检查的内容。工具输入 schema 描述的是调用参数；它不自动约束工具返回结果，也不替代业务判断或授权。

## 3.1 工具描述、输入 schema 与输出约定

一个工具接口通常有几个不同部分：名称标识要调用的能力；描述解释这项能力适用于什么任务；输入 schema 描述模型提出调用时应提供哪些参数，以及参数的结构；输出约定则说明执行方返回什么结果、调用方怎样消费它。

例如，一个订单查询工具可以叫 `find_order`，描述为“按订单号查询订单状态”，并要求参数对象中包含字符串类型的 `order_id`。这四项信息解决的问题不同：名称供接口识别，描述供人和模型理解用途，schema 约束输入结构，输出约定帮助应用解释查询结果。

不同 API 对这些字段的命名和放置方式并不统一：OpenAI function 工具把输入约束放在 `parameters`，Anthropic Messages 使用 `input_schema`，Gemini Function Calling 使用 `parameters`。这些字段描述的是工具输入；不要因它们使用 JSON Schema 或相近格式，就推断结果也被同一 schema 约束。[OpenAI Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)、[Anthropic 工具定义](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview)、[Gemini Function Calling 指南](https://aistudio.google.com/docs/function-calling)

在 JSON Schema 中，`description` 是解释性注释，能帮助人或模型理解字段，但它不等同于 `type`、`required` 或 `maximum` 这类可验证条件。比如描述写着“最多查 20 条”，不会自动让 validator 拒绝 21。要检查这样的值，必须使用受支持的约束关键字，并确认实际 validator 或生成 API 确实执行了它。[JSON Schema Draft 2020-12](https://json-schema.org/draft/2020-12/)、[Annotations](https://json-schema.org/understanding-json-schema/reference/annotations)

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

把这些规则放回 `find_order`：它必须收到订单号，可选地返回摘要或事件明细。以下是标准 Draft 2020-12 schema 的示意，展示的是参数对象，不是可原样复制到任一家 API 的完整工具定义：

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "properties": {
    "order_id": {
      "type": "string",
      "pattern": "^ORD-[0-9]{6}$"
    },
    "view": {
      "type": "string",
      "enum": ["summary", "events"]
    }
  },
  "required": ["order_id"],
  "additionalProperties": false
}
```

按这份 schema，`{"order_id":"ORD-104208","view":"events"}` 通过：订单号是符合格式的字符串，`view` 也是列出的选项。`{"view":"events"}` 不通过，因为 `order_id` 没出现；`{"order_id":"ORD-104208","view":null}` 不通过，因为 `view` 只允许字符串枚举；多传 `tenant_id` 也不通过，因为这里明确关闭了额外字段。若希望缺少 `view` 时使用默认视图，消费参数的程序要自行设置；JSON Schema 的 `default` 注释不会在校验时自动补值。[JSON Schema 对象指南](https://json-schema.org/understanding-json-schema/reference/object)、[Annotations](https://json-schema.org/understanding-json-schema/reference/annotations)

字符串和数字还有 `pattern`、`minimum`、`maximum` 等约束。`pattern` 默认只要求表达式能在字符串中匹配；上例加上 `^` 和 `$`，才要求整个订单号符合格式。`format` 则要看 validator 使用的 vocabulary 和配置：它可以只是日期、邮箱等语义注释，也可以作为断言执行。因此，看到 `format: date` 不能直接推断所有验证器都会拒绝无效日期。[JSON Schema Validation vocabulary](https://json-schema.org/draft/2020-12/json-schema-validation)

## 3.3 组合、条件与互斥字段的表达

当参数有分支时，组合 schema 用来说明输入必须通过哪些条件。可以先把关键字对应到熟悉的逻辑：

- `allOf`：数据必须同时通过列出的每个子 schema。
- `anyOf`：数据通过其中一个或多个子 schema 即可。
- `oneOf`：数据必须恰好通过一个子 schema。
- 条件 schema `if`、`then`、`else`：某个条件成立时，再应用对应分支的约束。

继续看订单查询：假设工具可以按订单号查，也可以按邮箱查；每个分支都要求自己的字段，并且没有禁止出现另一个分支的字段。结果如下：

| 输入参数 | 匹配分支数 | `oneOf` | `anyOf` |
| --- | ---: | --- | --- |
| 只有 `order_id` | 1 | 通过 | 通过 |
| 只有 `email` | 1 | 通过 | 通过 |
| 同时有 `order_id` 和 `email` | 2 | 不通过：必须恰好匹配一个分支 | 通过：至少匹配一个分支即可 |
| 两个字段都没有 | 0 | 不通过 | 不通过 |

因此，`oneOf` 不只是“二选一”的文字说明：validator 会检查输入到底通过了几个分支。若产品规定两种查询条件不能同时出现，就要在 schema 中明确该规则；仅在描述里写“选一个”不能强制执行。分支还要列明必填字段和额外字段规则，否则实际匹配结果可能和设计者预想不同。[JSON Schema 组合指南](https://json-schema.org/understanding-json-schema/reference/combining)

`allOf` 也不是面向对象语言里的继承。它只是要求同一份输入分别满足多个 schema；对象属性是否额外，还要结合 `properties`、`additionalProperties` 等关键字各自所在的 schema 位置理解。把几个简单 schema 拼在一起，不保证就能得到想象中的“子类”。[JSON Schema 组合指南](https://json-schema.org/understanding-json-schema/reference/combining)、[JSON Schema 条件指南](https://json-schema.org/understanding-json-schema/reference/conditionals)

这些组合能力能描述更丰富的分支，但也让人、validator 和模型 API 更难保持一致。应先确认任务是否真的需要复杂分支；有时明确的模式字段加简单条件，比嵌套多层组合更易读。若要把同一 schema 发给多个 provider，还须分别核对其可用关键字和组合限制，不能仅因为 schema 在标准中有效就认为每个端点都接受它。

## 3.4 标准 schema 与模型 API 支持子集

JSON Schema Draft 2020-12 定义关键字的通用含义，但这还不能告诉你一个工具请求一定能否发出去。接入模型 API 时分开核对三个问题：validator 按标准怎样解释 schema；当前端点接受哪些关键字和组合；启用的生成模式是否真的强制这些条件。`strict` 是各家 API 的参数名，不是一个跨平台、含义完全相同的开关。

截至 2026-12-07，主要 API 的工具参数合同有这些差异：

| 接口 | 参数入口与受约束生成 | 关键兼容条件 |
| --- | --- | --- |
| OpenAI Chat Completions / Responses function tools | 参数使用 JSON Schema；模型实际生成工具调用时，`strict: true` 会让参数遵循受支持的 schema。 | strict 要求每个 object 设 `additionalProperties: false`，并把 `properties` 中所有字段列入 `required`。业务上可选的值，要把 `null` 作为允许类型，同时仍列入 `required`。Chat Completions 未设置时默认非 strict；Responses 未设置时会尝试规范化为 strict 兼容形式，无法兼容时回退到 best-effort 非 strict。strict 不支持标准中的全部关键字。[Function Calling](https://developers.openai.com/api/docs/guides/function-calling)、[Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses) |
| Anthropic Messages tool use | 工具参数放在 `input_schema`；`strict: true` 对受支持子集使用受约束生成。 | 当前共享限制文档支持有限形式的 `anyOf`、`allOf`，但不支持 `oneOf`、数值上下界和字符串长度约束；对象须设 `additionalProperties: false`。包含不支持特性的 schema 会被拒绝。需要互斥判断或这些数值/长度条件时，应用仍须自行验证，不能把它们只写进描述文字。[Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)、[JSON Schema limitations](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) |
| Gemini Function Calling | 函数参数放在 `parameters`；该入口只接受 OpenAPI schema 的一个子集。 | 深层或复杂 schema 可能超过生成约束的复杂度上限并返回 `400`。先缩小对象和分支，再按当前端点核对关键字。[Function calling](https://aistudio.google.com/docs/function-calling) |

回看 3.2 的 `view`：标准 schema 允许调用方省略它，但 OpenAI strict 要求 `properties` 中的字段都出现在 `required`。要保留“用户可以不选视图”的语义，就把 `view` 列入 `required`，并允许它的类型为字符串或 `null`；应用再把 `null` 解释成默认视图。线上字段此时是显式 `null`，不是缺失字段。这个差异会影响参数解析与默认值逻辑，不能只改 schema 而不改消费代码。[OpenAI Function Calling](https://developers.openai.com/api/docs/guides/function-calling)

还要分清工具参数与结构化输出。Gemini 的 `response_format.schema` 是约束模型文本输出的另一条入口，不是函数工具的 `parameters`；它也有独立的 JSON Schema 支持表。当前 structured-output 文档明确说明 `minLength`、`maxLength`、`uniqueItems` 等关键字不会由受约束生成机制执行，需要应用校验。不能用这张表推断 Gemini 函数参数的完整能力。[Gemini Structured Outputs](https://aistudio.google.com/docs/structured-output)

SDK 也可能在发送前改写 schema。Anthropic 的 structured-output helper 文档说明，特定 helper 会移除不支持的约束、把约束信息补进字段描述，并在该 helper 执行校验时按原 schema 检查结果；描述文字本身仍不是 API 的硬约束。这种 helper 行为不能泛化到所有工具调用路径。直接发送工具 schema 时，应用要按端点文档检查并补做未受支持条件的本地验证。[Anthropic Structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)

schema 也会影响请求处理成本。Anthropic 文档说明首次使用某个 schema 时要编译 grammar，之后缓存 24 小时；改变结构或工具集合会让缓存失效。OpenAI 文档将“首次处理后缓存、变动可能增加延迟”的说明限定在微调模型上。Gemini 文档说明复杂函数 schema 可能因状态机分支或嵌套超过限制而被拒绝。这些是特定 API 的行为，不可拿来推算跨平台固定延迟。根据这些合同，一个实用做法是让结构保持稳定，把订单号作为参数值传入，而不是每次请求都把不同订单号改写成新的枚举 schema；部署前用目标端点测首请求延迟、稳定请求延迟和拒绝错误。[OpenAI Function Calling](https://developers.openai.com/api/docs/guides/function-calling)、[Anthropic Structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)、[Gemini Function calling](https://aistudio.google.com/docs/function-calling)

## 3.5 结构合规并不等于调用正确

回到 `find_order`：`{"order_id":"ORD-104208"}` 可以通过前面的格式检查，但数据库里未必有这笔订单；即便订单存在，它也可能属于另一个租户，或者当前状态不允许继续操作。Schema 无法仅凭参数对象查询数据库、推断当前用户，或裁定业务是否允许。

可以把检查分成三层：

1. **数据结构**：参数是否是可解析的 JSON，字段、类型和值约束是否符合本地实际执行的 schema。Provider strict 模式只覆盖它所支持的子集，应用需要在执行边界再次检查关键条件。
2. **业务语义**：引用的对象是否存在，状态是否允许当前动作，参数是否符合用户实际请求。
3. **授权策略**：当前用户、租户或主体是否有权读取该对象或执行该动作。租户身份最好从已验证的认证上下文取得，而不是接受模型在参数中自行声明的 `tenant_id`。

例如某个状态字符串可以符合 `enum`，但不代表当前用户有权取消对应订单；`order_id` 也可能是格式正确但不存在的编号。应用要结合实际数据、状态和认证身份再决定是否执行。OpenAI strict 与 Anthropic strict tool use 提供的是受支持 schema 子集上的结构约束，Google 也提醒结构合规不等于语义正确。[OpenAI Function Calling 指南](https://developers.openai.com/api/docs/guides/function-calling)、[Anthropic Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)、[Gemini Structured Outputs](https://aistudio.google.com/docs/structured-output)

因此，“通过 schema 校验”只回答参数是否符合某些可检查的形状和值约束。它不证明工具选择正确、参数符合用户意图、业务允许该操作或调用者已获授权。下一章讨论模型怎样选择工具与调用方式；参数的业务语义校验和工具权限分别在第五章与第十二章展开。

## 本章面试题

**Q1：工具描述与输入 schema 各自解决什么问题？**
回答要点：描述帮助模型理解何时使用、能做什么与边界；schema 约束参数结构/类型/必填/枚举等。描述不能替代 schema 校验，schema 也不能保证工具语义/权限；两者应一起版本化并写入模型可见定义。

**Q2：JSON Schema 的 required、type 和 enum 分别约束什么？**
回答要点：required 指定对象必填字段；type 约束类型（string/number/array/object 等）；enum 限定允许取值。它们能拦住缺字段/错类型/非法枚举，但不检查对象是否存在、金额合理或用户是否有权。

**Q3：怎样在 schema 中表达组合、条件与互斥字段？**
回答要点：可用 oneOf/anyOf/allOf、if/then/else、not、dependentRequired 等表达多个合法分支或条件必填；但不同模型/API 只支持 JSON Schema 子集，复杂 schema 可能无法被模型正确生成或校验器支持。

**Q4：标准 JSON Schema 与模型 API 支持子集为什么会有差异？**
回答要点：完整 JSON Schema 包含引用、正则/格式、条件和复杂嵌套；模型服务的 structured outputs/function calling 常只支持一部分（如 strict 模式对 additionalProperties/required 的要求）。落地前要核对目标 API 文档并用支持子集验证。

**Q5：为什么结构合规不等于调用正确？**
回答要点：schema 只描述形状，不验证语义、状态、权限或业务规则。参数可能格式正确但对象不存在、数量/金额错误、缺少业务前置条件或违反用户意图；需额外业务校验、授权和确认。

**Q6：输出 schema 约定有什么用途和局限？**
回答要点：输出 schema 让模型返回可解析字段，便于程序消费/校验和错误分类；但模型仍可能生成结构正确而内容错误的结果，或 schema 未覆盖特殊错误/空结果状态。需校验、来源检查和失败分支。

**Q7：工具 schema 应怎样处理缺省值和可选字段？**
回答要点：在 schema 中明确哪些字段可选/默认值及约束，应用执行时按业务规则补默认或要求用户确认；模型不应擅自编造缺省。缺必要信息时澄清/拒绝比用猜测值执行更安全。

**Q8：参数范围约束应放在哪一层？**
回答要点：schema 可表达类型/最小最大值/长度/枚举；跨字段业务规则（如起始时间早于结束时间、总额≤预算）、资源归属和权限需运行时/业务服务校验。不要试图用 schema 表达全部业务规则。

**Q9：为什么工具 schema 需要版本与废弃管理？**
回答要点：字段增删/类型/语义变化会破坏模型提示、客户端解析和执行器；应版本化 schema、保留兼容期、标明废弃字段并让模型和校验器同步迁移。否则旧请求可能被新执行器误解释。

**Q10：怎样验证一个工具的 schema 是否可靠？**
回答要点：用正/负例测必填、类型、枚举、边界、复合分支和缺失字段；检查目标模型/API 是否支持 schema 特性；对执行端做业务/权限反例。记录校验失败类型和错误反馈，避免只测模型生成的 happy path。
