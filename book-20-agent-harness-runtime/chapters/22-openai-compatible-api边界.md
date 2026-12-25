# 第 22 章：OpenAI-Compatible API：字段相似，语义要逐项核对

一个代码 Agent 已经用 OpenAI SDK 连接模型服务：它读用户的 bug 描述、调用 <code>search_files</code> 搜代码，再把结果整理成答复。团队想换一家服务，于是先改了 <code>base_url</code>、API key 和 model 名称。请求发出去了，但这能说明工具参数仍受严格约束、对话历史还能续接、流式结果也能正确收尾吗？不能。

“请求发出去了”只证明调用方和某个接口完成了通信。本章用一次迁移讲清楚还要核对哪些内容：目标 endpoint、字段实际作用、工具往返、流式结束、对话状态、错误和用量。这里讨论从调用方看服务合同；服务端怎样实现兼容协议见[第二十四册第五十七章](../../book-24-llm-inference-engine/chapters/57-openai-compatible-api流式协议错误码和限流鉴权.md)。

## 22.1 先说清楚你要复用哪一层

“兼容”不是全功能相同的保证。先分开看三件事：

| 层次 | 你要确认什么 | 请求成功后仍不知道什么 |
|---|---|---|
| 地址和认证 | SDK 是否能把请求发到目标地址，认证是否通过 | 目标服务有没有你要的 API |
| 字段和返回结构 | 具体 endpoint 接受哪些字段、返回什么对象 | 同名字段是否执行相同的动作 |
| 应用行为 | 工具、历史、流式和错误能否按应用预期工作 | 任务质量和账单是否与原服务相同 |

例如，Anthropic 的兼容层可以复用官方 OpenAI SDK；文档要求改地址、API key 和模型名。但它也明确说，该兼容层主要用于测试和比较 Claude 模型能力，多数场景不应当作长期生产方案；要用完整能力，应转向原生 Claude API。[Anthropic OpenAI SDK compatibility](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk)

最小接入大致只改这三项：

```python
client = OpenAI(
    api_key="你的 Claude API key",
    base_url="https://api.anthropic.com/v1/",
)
response = client.chat.completions.create(
    model="目标 Claude 模型名",
    messages=[{"role": "user", "content": "帮我排查登录回跳问题"}],
)
```

这段代码只展示 SDK 接入形状，不证明实际应用所依赖的工具、字段或生产合同都能复用。还要确认你调用的是 <code>chat/completions</code>、<code>responses</code>、embeddings 还是其他 endpoint。OpenAI 自己也把 Chat Completions 和 Responses 分别定义；后者使用不同的输出项和流式事件。[OpenAI API migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses)

## 22.2 字段发得出去，不代表它照原样生效

继续看代码 Agent 的请求。它把一条新的 <code>developer</code> 指令放在对话中途，要求工具只读登录模块；工具定义还设置了 <code>strict</code>，希望参数严格符合 schema。

Anthropic 当前兼容文档对这些字段有明确说明：

| 应用依赖 | 当前兼容层说明 | 可能影响 |
|---|---|---|
| 中途改变 developer/system 指令 | 这类消息会合并并移到对话开头 | 指令在对话中的原位置丢失，行为可能改变 |
| 工具参数严格符合 schema | 函数的 <code>strict</code> 字段会被忽略 | 应用不能依赖它来保证参数形状 |
| 使用 <code>reasoning_effort</code> | 字段会被忽略 | 代码虽然发送了设置，模型并未按它调整 |
| 传入音频或文件内容 | 当前兼容层返回 400 | 必须换输入路径或调用原生 API |
| 使用未支持的普通字段 | 有些字段静默忽略 | 光看 HTTP 200 不一定发现行为已经改变 |

这些行为都是 Anthropic 对其兼容层的当前说明，不代表其他供应商也这样处理。[兼容层限制与字段表](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk)

同一个字段在不同模型上也可能有不同限制。比如 Gemini 的兼容文档按模型列出 <code>reasoning_effort</code> 与 Gemini thinking 设置的对应关系，并标出部分模型不支持 <code>xhigh</code>。所以迁移记录必须带上具体 endpoint 和 model；不能只写“Gemini 支持 reasoning_effort”。[Gemini OpenAI compatibility](https://ai.google.dev/gemini-api/docs/openai)

## 22.3 工具调用要核对完整往返

应用如果依赖 <code>search_files</code>，至少要走一次真实的工具调用链，确认以下各步都成立：

1. 服务接受工具名称、描述和参数定义。
2. 模型返回的调用里有应用能识别的工具名和调用 ID。
3. 参数按预期解析；应用仍执行自己的权限和路径检查。
4. 宿主真正运行工具，并把结果按该服务的格式回传。
5. 模型能根据工具结果继续回答；工具失败时应用能识别错误。

“请求包含 tools 字段”不能证明以上五步都能工作。Anthropic 文档说明兼容层会忽略工具定义中的 <code>strict</code>；如果业务依赖严格结构化输出，需改用服务明确支持的 schema 能力，或在宿主执行前验证并拒绝不合格参数。[Anthropic 工具和 structured output 限制](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk)

也要核对服务究竟由谁执行工具：有的接口只把调用提议交还应用，有的则会运行服务托管工具。名称相似不代表执行责任相同。凡是会读文件、写数据库、发工单或触发部署的工具，都要确认授权、回执和重试规则仍在应用掌控之中；通用宿主责任见[第四章](04-工具系统与tool-registry.md)。

## 22.4 流式和多轮状态也要做实际检查

流式请求不要只检查“能不能收到第一段文字”，还要检查事件怎样结束、错误怎样出现、函数参数何时完整，以及断线后能不能恢复。

例如，DeepSeek 的 Responses 文档说明，它用语义化 SSE 事件并以 <code>response.completed</code>、<code>response.incomplete</code> 或 <code>response.failed</code> 结束；该接口文档明确没有 <code>data: [DONE]</code> 结束消息。流解析器若只等 <code>[DONE]</code>，就可能一直等不到结束。[DeepSeek Responses API](https://api-docs.deepseek.com/guides/responses_api/)

多轮历史要确认由谁保存。DeepSeek 当前 Responses 文档不支持 <code>previous_response_id</code> 或 <code>conversation</code>，并将 <code>store</code> 固定为 false；应用要自己带回所需历史。文档还说明 <code>parallel_tool_calls</code> 会被忽略，工具调用始终并行启用。依赖服务端续接或关闭并行的客户端若不改逻辑，就会改变行为。[DeepSeek Responses 支持范围](https://api-docs.deepseek.com/guides/responses_api/)

最后核对错误和计费。记录目标服务对无效参数是拒绝、静默忽略，还是转换成其他字段；检查用量中的输入、输出、缓存和托管工具是否分别计量。服务商的 <code>usage</code> 字段名称即使相同，也不能单独证明口径和最终价格相同。账单应按具体模型、工具和处理方式对照目标服务的当前计费说明。

## 22.5 按应用依赖写兼容测试

不用穷举 API 全部字段。先列出当前 Agent 真正依赖的功能，再对每项设计一个能看出行为的测试。

| 测试场景 | 要看见的证据 |
|---|---|
| 普通文本请求 | endpoint、model、实际返回类型和错误 |
| 中途改变指令 | 指令的顺序和作用是否保留 |
| 工具调用 | 调用 ID、参数校验、执行结果和后续答复 |
| 结构化输出 | 无效字段、拒绝和不完整结果怎样表现 |
| 流式输出 | 事件顺序、完整 item、终止标志和错误 |
| 对话续接 | 前文由客户端还是服务端保存；新请求是否带齐所需信息 |
| 用量和成本 | token 口径、工具用量、价格及限额 |

以第一项为例，客户端收到 HTTP 成功只说明服务接受并处理了某种请求。工具测试则要真的由宿主执行一个无害操作，再确认结果能关联到原调用。流式测试至少包含一次正常结束和一次连接中断；若服务不支持续读，应用就按该限制设计恢复。

在测试和上线记录里保存 SDK 版本、base URL、endpoint、model、区域或工作空间、日期、请求、原始响应/事件和最终业务结果。先在 staging 对比，再逐步切流；若错误率、工具成功率、任务验收、延迟或实际费用偏离预期，暂停扩大流量并查具体差异。一次兼容测试只覆盖实际跑过的组合，不能证明所有模型和字段都等价。

## 22.6 面试回答：我会怎样判断能否替换

面试官问“OpenAI-compatible 服务能不能直接替换”，可以这样答：

> 我会先确认应用调用的是哪个 endpoint，以及代码依赖了哪些字段和行为。换 base URL 后，我会按目标服务文档核对角色顺序、工具 schema、reasoning 参数、流式终态、历史续接、错误和 usage。然后用相同任务跑一组定向测试，检查工具是否真的执行、结果是否能关联、失败是否能恢复、账单口径是否一致。文档没写或测试没覆盖的部分，我会标成未知，不当作兼容保证。最后在 staging 验证，再逐步切流。

如果需要记录迁移结论，可以用四种团队状态：文档明确支持、有条件或需转换、文档明确不支持、目前未知。它们只是沟通标签，不是协议标准。每项结论都写清 endpoint、model、文档日期和实际测试证据。

练习见[35EQ](../../配套资料/EXERCISES.md)：选一个目标服务，把你当前项目依赖的工具、reasoning、流式、会话和 usage 列出来，给每项设计一个最小可观察测试，并标记哪些结论只来自文档、哪些已经在 staging 验证。

## 本章面试题

**Q1：复用 OpenAI-Compatible API 前要先说清复用哪一层？**
回答要点：可能是请求字段、SDK/客户端、工具调用/流式事件、JSON 响应、reasoning 字段、会话/状态、用量/错误或模型语义；各层兼容度不同。先列应用依赖，再逐项核对目标 endpoint。

**Q2：字段能发送出去为什么不代表照原样生效？**
回答要点：服务端可能忽略未知字段、截断/映射推理或工具字段、改变默认/最大 token、流式事件/错误码不同；请求被接受/200 不证明语义一致。需读目标文档并用固定测试请求验证。

**Q3：工具调用兼容要核对哪些完整往返？**
回答要点：工具定义/schema、调用名/参数 JSON、call_id/关联、并行调用、工具结果回传格式、后续消息角色、错误/拒绝和停止原因；只测模型能否生成函数名不够，要测试执行器/响应解析/回传全链。

**Q4：流式和多轮状态如何实测兼容？**
回答要点：抓取事件类型/顺序/delta/工具事件/终态/错误，测试断线/取消/拼接；多轮测试历史保存、前序 ID/签名/状态 item 回放、system/工具变更和上下文截断。不同兼容端点可能不支持服务端状态。

**Q5：兼容性测试应该怎么写？**
回答要点：以应用真实依赖写契约测试：请求 schema、响应字段、工具往返、流式、错误/超时、用量/计费、状态续接、上下文上限、权限/数据保留；固定版本/模型/配置，保存请求/响应样本，覆盖失败与降级。

**Q6：迁移到兼容 API 的常见隐藏差异是什么？**
回答要点：模型/版本不同、reasoning/thought 字段不可读或需回传、工具/并行调用支持不同、上下文/token 计费口径、默认温度/最大 token、系统/角色限制、流式事件命名、错误码/限流、数据保留/区域和 SDK 行为。

**Q7：用量、token 和计费怎样核对？**
回答要点：按响应 usage 字段/账单核对输入、输出、缓存、reasoning/工具 token 和单位价格，注意字段名/是否含思考/四舍五入/失败请求；不同端点可能不返回相同细分，不能直接按 token 数比价。

**Q8：reasoning/thinking 字段在兼容 API 中有什么风险？**
回答要点：同名 effort/thinking 可能映射不同预算/行为，或不支持被忽略；状态/signature/encrypted content 的保存/回传要求不同。把字段当通用语义会改变成本/质量/上下文，应在目标模型实测并保留原始响应。

**Q9：兼容 API 的错误和降级怎样设计？**
回答要点：区分不支持字段、限流、上下文超限、工具格式、模型不可用、内容过滤和网络错误；返回明确错误/降级到支持功能，不静默丢字段或把失败当空回答。记录 provider/model 和请求 ID 方便排障。

**Q10：面试时怎样判断能否替换供应商？**
回答要点：先列应用使用的所有能力/字段/状态/工具/流式/计费/保留/合规依赖，再做逐项兼容测试和固定任务评测，比较质量/成本/延迟/安全/恢复；能发请求不等于可替换，保留回退和差异清单。
