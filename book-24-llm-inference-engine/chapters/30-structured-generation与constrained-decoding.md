# 第 30 章：Structured Generation 与 Constrained Decoding

设想退换货助手要把用户的话交给后续工单系统。工单系统需要明确字段：订单号、问题类型、是否需要人工处理。模型回答“这看起来像商品破损……”对人有帮助，但程序不知道该怎样可靠地拆字段。

本章讲两件事：怎样规定模型输出的结构，以及 Runtime 怎样在生成过程中执行这些规定。先从接口会遇到的问题开始，再看 grammar state 和 token 选择；重点始终是“格式可靠了之后，还要检查什么”。

## 30.0 本讲范围与资料

本章说明 JSON Schema、regex、EBNF、structural tag 和有限候选输出的适用场景，以及 SGLang 当前相关入口和 grammar backend 的边界。不展开形式语言理论，也不把某个 backend 的实现顺序写成所有版本通用规则。

- [SGLang Structured Outputs 文档](https://docs.sglang.io/docs/advanced_features/structured_outputs.md)
- [SGLang Sampling Parameters](https://docs.sglang.io/docs/basic_usage/sampling_params.md)
- [SGLang Frontend Language 教程](https://docs.sglang.io/docs/references/frontend/frontend_tutorial.md)
- [XGrammar Constrained Decoding 说明](https://github.com/mlc-ai/xgrammar/blob/main/docs/start/constrained_decoding.md)
- [XGrammar 论文](https://arxiv.org/abs/2411.15100)
- [本章研究证据和版本边界](../../research/book-24-llm-inference-engine/book24-structured-generation-evidence-2026-12-09.md)

在线文档于 2026-12-09 核对。接口字段、grammar backend 支持范围和实现细节要按实际部署版本确认。

## 30.1 本章目标

读完后，你应该能：

1. 解释为什么“请输出 JSON”不等于接口一定能可靠消费。
2. 说清 constrained decoding 如何在生成时使用格式约束。
3. 区分 JSON Schema、regex、EBNF、structural tag 和有限候选任务。
4. 根据不同调用入口找到参数位置，并核对当前 backend 支持什么。
5. 区分结构合法、事实正确、业务合规和工具有权限。
6. 排查结构化输出的格式错误、延迟变化和流式解析问题。

## 30.2 为什么结构化输出重要

模型输出有时要直接进入程序。例如退换货助手可能要输出：

```json
{
  "order_id": "A1024",
  "issue_type": "damaged_item",
  "needs_human_review": true
}
```

下游工单系统想要的是稳定字段和数据类型。如果模型多写一句说明、漏掉字段、把布尔值写成字符串，程序就可能解析失败或走错分支。

结构化输出把结果格式写成可检查的接口约定。它很适合信息抽取、分类、表单填充、工具参数和工作流路由；内容是否真实、字段含义是否符合业务，还要单独判断。

## 30.3 后处理和重试的问题

一种做法是先让模型自由回答，再尝试解析 JSON；失败就修复或重试。这对 demo 有时够用，服务量增加后问题会变明显：

- 错误要等完整回答生成后才能发现，白白消耗了生成时间。
- 重试会增加延迟和模型调用量，也可能再次失败。
- 自动修复可能悄悄改变内容。例如把“不确定的日期”强转成一个整数或日期值，反而制造错误。
- 如果模型总加解释文字，后处理代码就会越来越复杂。

Constrained decoding 把一部分格式检查提前到生成过程。它能减少结构错误，但不会替代业务校验，也不保证失败重试一定消失。

## 30.4 Constrained decoding 的核心流程

普通生成每一步都会从模型给出的候选 token 中选下一个。启用约束后，Runtime 还会检查当前输出走到哪一步、哪些 token 能继续形成合法结构。

```text
已生成的内容
    ↓
约束状态判断：哪些 token 可以接着出现？
    ↓
屏蔽会破坏结构的候选 token
    ↓
Sampler 从剩余候选中选下一个 token
    ↓
更新约束状态，再处理下一步
```

如果输出正在 JSON 的字符串字段里，当前允许的内容和输出到对象结束位置时不同。每生成一个 token，约束状态都要跟着更新。

## 30.5 Grammar state 是什么

Grammar state 可以理解成“填写表单填写到哪一步了”。退换货助手可能正在生成订单号，接下来允许继续订单号字符串，也可能已经结束了订单号、应该输出下一个字段。

它需要回答一个实用问题：**按当前已经生成的内容，哪些 token 还能让输出满足约束？** Runtime 或 grammar backend 为每条受约束的请求维护相应状态；不同请求可以处在不同字段和阶段。

这里的“grammar”是输出规则。它可以描述 JSON 对象，也可以描述一个简单的标签列表或自定义语法。

## 30.6 Token-level 约束比字符级约束更难

Schema 和 regex 通常按字符或结构表达，模型生成的单位却是 token。一个 token 可能刚好等于一个完整单词，也可能只覆盖一部分字符，甚至一次跨过标点和字段边界。实际切法取决于模型 tokenizer。

因此，后端不能只说“下一个字符应该是引号”，它要能判断词表中的哪些 token 接在当前状态后仍合法。XGrammar 等后端会把约束与 tokenizer 结合，逐步提供合法 token mask。

工程上先确认 tokenizer 和模型是一套，再看 backend 对该约束语法的支持。换模型但沿用旧 grammar 配置，不能假定边界行为不变。

## 30.7 SGLang 支持哪些结构化约束

当前 SGLang 文档列出的约束与 backend 支持大致如下；这是在线文档的当前口径，不是永久兼容承诺。

| 约束 | 常见用途 | 当前文档列出的 backend 支持 |
|---|---|---|
| JSON Schema | 标准对象、字段、类型和枚举值 | XGrammar、Outlines、llguidance |
| Regex | 短字符串、简单模式或固定格式 | XGrammar、Outlines、llguidance |
| EBNF | 自定义语法、命令或小型 DSL | XGrammar、llguidance；XGrammar 也支持其文档列出的 Lark 语法方言 |
| Structural tag | 普通文本中触发受约束的函数/工具片段 | 文档提供相应示例，具体格式与入口需核对 backend 版本 |

同一个约束名在 OpenAI 兼容 API、native `/generate` 和 Offline Engine 中的传法不一定相同。选 backend 时看支持范围、模型/tokenizer 兼容性和实测表现。

## 30.8 JSON schema

退换货工单是 JSON Schema 的典型场景：`order_id` 必须是字符串，`issue_type` 只能从预先定义的分类里选，`needs_human_review` 必须是布尔值，必要字段不能缺失。

Schema 适合告诉程序：哪些字段存在、各字段是什么类型、哪些值允许出现。它特别适合信息抽取、表单、函数参数和评测结果。

上线前要让 schema 尽量贴合真实业务：字段是否必填；空值如何表示；枚举新增后怎样兼容旧服务；长备注的最大长度是否合理。越复杂的 schema 越需要单独验证，不能只检查它能否通过 JSON 语法解析。

## 30.9 Regex

Regex 适合短而明确的文本形式。例如只允许一个工单优先级标签：`low`、`normal` 或 `urgent`；也可以校验受限的编号格式。

它的优点是简单。若要用 regex 表达很多层嵌套对象、可选字段和复杂业务规则，规则会很难读和维护。这时优先考虑 JSON Schema 或 EBNF。

先把业务输出缩小到真正需要的形式，再选择 regex；不要因为字符串很短就用一个包含大量例外分支的超长表达式。

## 30.10 EBNF grammar

EBNF 适合输出有明确层次、但又不只是标准 JSON 对象的任务。比如一条工单分类命令必须由“类别、优先级、是否升级”几个有顺序的部分组成。

可以把 EBNF 理解成一份简短的语言说明：先有哪些规则，每条规则可以由哪些固定文本或子规则组成。它比一个短 regex 更适合表达层次结构，但写错规则时也更需要仔细排查。

不同 backend 对语法方言的支持可能不同。SGLang 当前文档特别说明，XGrammar 的 EBNF/Lark 支持有自己的格式和版本条件；不能假定任意通用 parser 的语法都能直接照搬。

## 30.11 Structural tag

有些场景需要模型先写普通说明，之后才可能发起工具调用。Structural tag 可以用触发标记来说明：一旦输出开始进入某个工具标签，里面的参数部分必须符合指定结构。

```text
普通说明……
<function=lookup_order>{符合 schema 的参数}</function>
```

这样，普通回答和结构化工具参数可以按不同规则处理。要在真实项目中明确允许哪些触发标签、每个标签的参数 schema、调用是否可以重复，并确认选择的 API 和 backend 支持对应格式。

标签和参数格式合法，只说明输出容易被解析。工具是否真实存在、当前用户是否有权限、参数值是否安全，仍由应用的 allow-list 和权限逻辑决定。

## 30.12 Choices

如果任务只允许有限几个结果，例如“退款”“补发”“转人工”，业务上这是一个 choices 任务。先确认它需要的是“生成受限字符串”，还是“从现成候选答案中选一个”，两者可能适合不同接口。

| 需求 | 可考虑的方式 |
|---|---|
| native `/generate` 生成一个有限标签 | 用适合当前 backend 的 regex 或 EBNF 描述允许值 |
| frontend 程序从候选项里做选择 | 评估 SGLang frontend 的 `select` 接口 |
| 未来分类项会增长，且还要返回多个字段 | 把分类和其他字段放进 JSON Schema |

当前 low-level Sampling Parameters 文档列出 JSON Schema、regex、EBNF 和 structural tag 等字段，但没有把 `choices` 列成同一组 `/generate` grammar 参数。frontend 的 `select` 是另一个 API 概念。接入时按自己使用的入口核对字段，不要把名字相近的能力当成同一个接口。

## 30.13 Structured output 在请求里怎么传

先确定调用入口，再找参数：

| 调用入口 | 当前文档中的示例形式 | 需要核对 |
|---|---|---|
| OpenAI 兼容 API | JSON Schema 或 structural tag 放在相应的 `response_format` | 当前接口支持的 `response_format` 类型与具体对象结构 |
| native `/generate` | 约束放在请求的 `sampling_params`，如 `json_schema`、`regex` 或 `ebnf` | 该版本的字段名、格式、backend 支持和参数校验 |
| Offline Engine | 把受支持的 sampling 参数交给 `generate` 调用 | Python API 与服务 API 的字段是否一致 |
| Frontend program | 使用 frontend 的生成或选择接口 | 任务是生成受限格式还是从候选中选择 |

示例代码常常随接口版本更新。开始开发时先复制当前官方文档里与自己入口相同的示例，再改成业务 schema；不要把 OpenAI `response_format`、`/generate` `sampling_params` 和 frontend `select` 混成一套写法。

## 30.14 Runtime 内部执行链路

可以按这几步理解一条受约束请求：

1. Runtime 检查请求并识别约束类型。
2. 选择的 grammar backend 解析或编译规则；能否复用既有编译结果取决于实现。
3. 为请求准备约束状态。
4. 模型给出下一步候选后，backend 根据当前状态提供合法 token 集合。
5. Sampler 在受约束的候选范围内选择 token，Runtime 推进约束状态。
6. 请求结束或取消后，清理该请求的生成和约束状态。

模型状态和 grammar 状态是两份相关但不同的状态：一个跟踪 token/KV 生成进度，另一个跟踪结构规则走到哪里。每个选出的 token 都要让两边保持同步。

## 30.15 Grammar mask 和 sampler 的顺序

Grammar mask 的目的不是改变业务分类，而是防止最终选出的 token 违反输出约束。直觉上，后端为不允许的 token 提供屏蔽信息；sampler 只能从剩余的合法候选中作出选择。

Sampling 过程中还可能有 repetition penalty、temperature、top-k、top-p 和自定义 logit processor。不同 backend 和执行路径的操作顺序可能不同，所以不要把某张教学流程图当成 SGLang 所有版本的固定 sampler 顺序。

工程上的验收点是：在当前 backend 和采样配置下，最终选出的 token 仍符合规则。若同时配置自定义处理器，要特别检查它是否会把允许的候选全部压掉。

## 30.16 如果合法 token 集合为空怎么办

没有可选 token 时，请求就无法按当前约束正常继续。不要默默关闭约束或把这次结果当成成功 JSON；调用方需要知道结构化输出没有完成。

排查顺序可以从简单处开始：

1. schema、regex 或 grammar 是否本身写错。
2. 当前输出前缀是否已经进入无法完成的状态。
3. backend 是否支持用到的语法特性，版本是否匹配。
4. tokenizer、stop 条件、min/max token 设置是否与输出规则冲突。
5. 自定义 logit processor 是否把本来合法的 token 都屏蔽了。

具体版本如何返回这类错误，以服务日志和 API 响应为准。调试时不要为了“让请求成功”就直接退回无约束生成，否则下游可能误把无保证的结果当作合格数据。

## 30.17 Constrained decoding 不保证事实正确

Schema 可以要求工单包含字符串类型的订单号和布尔类型的人工审核标记，但不能单靠格式规则确认订单号真实存在，也不能判断商品到底有没有损坏。

所以至少要分成三层检查：

| 层次 | 要回答的问题 | 例子 |
|---|---|---|
| 结构 | 输出能不能按约定解析？ | 必填字段存在、类型正确 |
| 事实 | 内容是否有依据？ | 订单号能否在订单系统中查到 |
| 业务与权限 | 操作是否被允许？ | 是否达到退款条件，用户是否有权发起 |

Constrained decoding 主要帮助第一层；事实和业务规则需要检索、后端验证或人工审核。对工具调用还必须在执行前做权限校验。

## 30.18 Prompt 仍然重要

格式约束告诉模型“允许输出什么形状”，prompt 仍要告诉模型“这次任务要提取什么、依据什么信息、遇到缺失时怎样表示”。SGLang 当前文档也建议在 prompt 中说明目标格式，以改善输出质量。

例如，Schema 只要求 `issue_type` 是三个标签之一；如果 prompt 没解释分类标准，格式仍然会合法，但模型可能选错标签。

实践中把职责拆开：prompt 写任务、依据和缺失值规则；schema 写字段和类型；应用代码检查真实性与业务条件。

## 30.19 Structured output 对性能的影响

结构化输出可能需要解析/编译约束，并在生成时维护状态、产生 token mask。后端会用不同方式优化这些步骤，开销取决于约束复杂度、缓存命中、backend、模型和硬件。

因此两个极端说法都不可靠：“一定很慢”或“完全没有开销”。XGrammar 论文在特定实验中报告了显著优化，但不能把单项结果当成所有业务 schema 的保证。

线上先按普通请求和受约束请求分组，对比端到端延迟、TTFT、后续 token 延迟、吞吐和错误率。若 backend 没有暴露 grammar compile/mask 的独立指标，就不要凭空创建指标名；可以在应用侧记录约束类型和请求阶段耗时。

## 30.20 对 scheduler 的影响

受约束请求也会占用 prefill、decode 和 KV cache。它们还可能有不同的单步处理成本，所以在同样 token 数下，业务体验不一定完全相同。

但不能由此推断 Scheduler 一定直接读取 schema 大小或 grammar 复杂度。更实用的做法是先按请求类型看队列、TTFT、后续 token 延迟和错误率；若大流量受约束请求确实造成长尾，再考虑分开限流、隔离队列或在成本估算里增加观测到的差异。

这属于服务容量管理决策，要用生产工作负载验证，不是打开 JSON Schema 后必须采取的固定调度动作。

## 30.21 Streaming 下的结构化输出

模型可以边生成边返回 JSON 片段，但中途片段通常还不是完整对象：可能刚输出开括号，字段只写了一半，或者还没到必填字段。

前端可以把片段逐步展示；程序要等到本次生成完成并确认正常结束后，再把完整内容当 JSON 解析和校验。如果业务需要边收边处理，就要专门定义增量协议，不能把任意 JSON chunk 当成完整数据。

还要处理流中断、取消和格式未完成的情况。用户已经看到部分输出，不代表后端对象已经通过完整校验。

## 30.22 Tool call 和 agent 的关系

Agent 需要把模型输出转成下一步动作。Structural tag 或受约束 JSON 可以让工具名和参数更容易解析，例如 `lookup_order` 工具要求字符串订单号。

成功解析参数后，应用仍要检查：工具是否在允许列表；字段是否符合接口范围；当前用户是否有权限；这次调用是否需要人工确认。**格式允许调用，不等于权限允许调用。**

对业务动作保留服务端验证和审计。不要把 prompt 中“只能查自己的订单”当成真正的访问控制。

## 30.23 和 RadixAttention 的关系

二者解决的问题不同：

| 能力 | 解决的问题 |
|---|---|
| RadixAttention / prefix cache | 重复请求能否复用相同输入前缀对应的 KV 状态 |
| Structured generation | 输出能否遵守指定字段或语法 |

如果很多抽取请求共享同一段指令和说明文字，这段**实际进入模型输入 token 序列**的前缀可能适合复用。通过 request metadata 传入的 Schema 不一定等于 prompt 里的文本，不能假定 schema 参数本身会成为 Radix cache 的前缀。

同一请求可以同时使用两种能力：Runtime 复用输入上下文，grammar backend 约束生成结构；应用继续做事实校验。

## 30.24 常见错误

| 错误 | 常见结果 | 更好的处理 |
|---|---|---|
| 只在 prompt 里写“输出 JSON” | 偶尔有解释文字或字段类型错误 | 使用当前入口支持的 schema/grammar，并验证最终对象 |
| 把不同 API 的字段混用 | 请求被拒绝或约束根本没生效 | 对照 OpenAI、native 和 frontend 各自文档 |
| 用 regex 描述太复杂的嵌套对象 | 规则难维护、调试困难 | 选择 JSON Schema 或 EBNF |
| 假定结构合法就代表事实正确 | 错误数据进入工单系统 | 做订单查询、业务校验和异常转人工 |
| 每个 streaming chunk 都解析成完整 JSON | 中间片段不断报错 | 等生成完成后解析，或定义增量协议 |
| 不确认 backend/tokenizer 就升级模型 | 约束行为变化或失败 | 用目标版本和模型做回归样例验证 |
| 工具参数格式正确就直接执行 | 越权或危险操作 | 在服务端做工具 allow-list、权限和参数检查 |

## 30.25 如何选择约束方式

从任务需求选最直接的表达方式：

| 任务 | 优先评估 | 例子 |
|---|---|---|
| 从有限标签里分类 | Choices、regex 或小型 EBNF，按调用入口选 | `refund`、`replace`、`human_review` |
| 返回标准字段对象 | JSON Schema | 订单号、问题类型、审核标志 |
| 输出简单编号或短格式 | Regex | 固定前缀的工单编码 |
| 输出自定义分层命令 | EBNF | 由多个有限动作构成的流程语言 |
| 普通文本中触发工具片段 | Structural tag | 触发后生成受 schema 约束的参数 |

不要为了追求“能力最强”就选最复杂的 grammar。需求简单、规则短、调用入口明确，通常会更容易维护和定位。

## 30.26 调试 structured output

按“是否生效 → 是否兼容 → 是否完整 → 内容是否正确”的顺序查：

1. 确认请求确实走了结构化输出入口，参数传到了正确位置。
2. 检查本次只启用预期的约束字段，backend 支持该类型。
3. 用最小 schema 或最简单 regex 先跑通，再逐步加字段和规则。
4. 核对 tokenizer、模型、grammar backend 与版本。
5. 检查 stop 条件、最大输出长度和业务缺失值规则。
6. 确认 streaming 客户端等到完整对象后再解析。
7. 将格式错误、事实校验失败、权限拒绝分别计数，不要合并成一个“模型失败”。
8. 受约束请求变慢时，按 schema 类型/backend 分组比较 TTFT、后续 token 延迟和端到端时间。

同一条错误样例要能在离线或测试环境重放。保存请求参数、模型版本和脱敏后的必要输入，避免只记录最后一段错误 JSON 而丢掉复现条件。

## 30.27 面试官会怎么问

**问题一：Constrained decoding 做了什么？**

说明后端根据当前约束状态给出合法 token 范围，生成每一步都不能选出会破坏目标结构的 token。

**问题二：JSON Schema 能保证模型答案正确吗？**

不能。它约束字段、类型和可选结构；订单是否存在、分类是否符合政策，要由检索和业务校验决定。

**问题三：JSON Schema、regex、EBNF 怎样选？**

短枚举或格式可用 regex/候选选择；标准对象用 JSON Schema；自定义分层语法再考虑 EBNF。还要核对部署 backend 支持。

**问题四：为什么 tokenization 会影响 constrained decoding？**

语法按字符串表达，模型按 token 生成，一个 token 可能覆盖部分字符或跨过结构边界；后端必须按具体 tokenizer 计算合法 token。

**问题五：怎么让工具调用更可靠？**

格式约束只帮助解析；执行之前还要做工具 allow-list、权限、参数和风险校验，并保留拒绝或人工确认路径。

## 30.28 标准回答模板

面试时可以这样回答：

> Constrained decoding 是在生成过程中执行结构约束。应用通过当前 API 支持的 JSON Schema、regex、EBNF 或 structural tag 描述输出形式；grammar backend 根据已经生成的内容维护约束状态，并在每一步给出可继续的 token 范围，Sampler 只能从满足约束的候选中选 token。这样能降低结构解析失败，但不能保证订单信息、事实或业务判断正确。工程上我会先确认 API 字段和 backend 兼容，再按请求类型比较 TTFT、后续 token 延迟和错误率，最后在应用层验证数据与工具权限。

这段回答讲清机制、收益、边界和上线验证；如果对方追问具体参数，再补目标版本的调用示例。

## 30.29 小练习

1. 为退换货工单定义字段：`order_id`、`issue_type`、`needs_human_review`。说明每个字段的类型和允许值。
2. 把“只输出一个优先级标签”分别写成业务 choices 和一个可由当前 backend 实现的约束方式，并说明入口差异。
3. 设计一个工具调用结构，再列出执行前必须做的四项权限或参数检查。
4. 解释为什么 `issue_type` 符合枚举，也不能证明分类正确。
5. 设计一次 A/B 对比，比较普通输出和结构化输出的端到端延迟、格式失败率、事实错误率与人工审核率。
6. 设计流式 JSON 的客户端处理步骤，区分临时展示内容和可提交给工单系统的完整对象。

## 30.30 本章总结

Structured generation 把输出格式变成 Runtime 可以执行的约束；constrained decoding 在生成过程中根据当前状态限制下一步 token，让结构更可靠地被程序消费。

真正上线时还要分清四件事：**API 参数是否传对、backend 是否支持、结构是否完整、事实与动作是否通过业务校验。** 约束减少格式错误，但不替代 prompt、数据验证、权限控制和真实负载下的性能测量。

下一章进入 Speculative Decoding，看看系统如何尝试减少主模型逐 token 生成的等待。

## 本章面试题

**Q1：Structured Generation 与 Constrained Decoding 解决什么问题？**
回答要点：让输出满足 JSON Schema/正则/语法/枚举/工具 schema/固定格式，通过约束 token/logit/syntax automaton 而非只靠提示，减少解析失败/格式漂移/重试/无效内容；适用于工具/API/结构化数据/代码/Agent；但有性能/兼容/语义/质量/安全边界。

**Q2：Constrained Decoding 的常见实现机制是什么？**
回答要点：把语法/schema 编译成 FSM/CFG/PDA/自动机/状态；每步按当前状态允许 token 集合 mask logits/选择/转状态，保证生成合法；需 tokenizer/词表对齐/多 token/前缀/缓存/grammar/并行/内核；实现有后端/版本/开销/编译/容错。

**Q3：JSON Schema/正则约束为什么不能保证业务语义？**
回答要点：约束只保证结构/类型/语法合法，不保证字段值正确/对象存在/业务规则/权限/一致性/事实/安全；模型仍可编造/错值/漏意图；需 schema/业务校验/工具权限/确认/结果验证/测试，不能把约束当正确性/安全。

**Q4：约束解码对性能/吞吐/延迟有哪些影响？**
回答要点：语法状态/允许 token 计算/mask/词表/编译/缓存、解码步/拒绝/重试、批内不同约束/状态、内核/CPU/GPU 开销、token 选择限制可能增步数/长输出/不自然/质量；需按规则复杂度/批/长度/模型/硬件测 TTFT/TPOT/吞吐/成功率/成本。

**Q5：语法/自动机与 tokenizer 怎样对齐/处理多 token？**
回答要点：模型 token 可能跨字符/多字节/多 token 组成一个语法单元；约束须按 token 词表/前缀/状态转移处理，考虑 partial token/prefix/accept/非法/候选计算；tokenizer/版本/特殊 token/Unicode/空白；错误会拒绝合法/允许非法/状态不同步。

**Q6：SGLang 等框架的结构化生成怎样与调度/缓存结合？**
回答要点：语法/约束状态/编译/有限状态/缓存/预计算允许 token、请求阶段/批/流式/取消/重试/失败；前缀缓存/共享/多约束/多请求/批调度/资源；错误/不兼容/版本/质量/安全；结构化输出不自动绕过采样/工具权限。

**Q7：约束解码的质量/多样性/安全风险有哪些？**
回答要点：强约束可能让模型输出合法但内容差/重复/不自然/长度膨胀/错误对象；不同约束/词表/模型/版本质量不同；过度约束/矛盾/不可满足 schema/拒绝/卡死；生成内容仍可能注入/敏感/工具越权，需语义/安全/权限验证。

**Q8：约束解码的错误/失败怎样检测/恢复？**
回答要点：schema/grammar 编译失败/不可满足/无合法 token/长度达到/模型错误/解析/业务/超时/取消/流式中断；需明确错误/降级/重试策略/允许 fallback/人工/不静默输出非法；保留请求/约束/版本/输出/错误/日志/metrics；测试/回滚。

**Q9：怎样评估一个 constrained decoding 方案？**
回答要点：固定模型/任务/规则/提示/长度/硬件，比较无约束/提示/约束/不同后端；测 schema/语法通过率、内容正确/质量、解析成功、重试、TTFT/TPOT/吞吐、token/步数/成本、失败/超时/安全；覆盖复杂嵌套/枚举/正则/Unicode/工具/多轮/长输出，保存样本/版本。

**Q10：面试中怎样讲结构化生成而不只说“加 grammar”？**
回答要点：先定义约束对象/语法/词表/状态/实现/开销；再说合法不等于正确/安全，需业务/权限/验证；结合调度/批/流式/缓存/失败/重试/降级/观测；给场景/权衡/测量和版本/模型/生态边界。
