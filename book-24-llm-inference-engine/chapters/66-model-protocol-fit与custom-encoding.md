# 第 66 章：Model Protocol Fit：权重能加载，不等于模型能正确服务

## 66.0 本章范围与证据

一个新模型在服务端启动成功，curl 也收到 HTTP 200，这能证明它接对了吗？不能。服务可能把用户消息套成了错误模板、漏掉生成起始标记、把工具调用当普通文本，或者在流式响应里漏发 usage。

Model protocol fit 可以先理解为“整条请求链路是否说同一种协议语言”：模型、tokenizer/processor、runtime 和 API 都要对输入、状态和输出有一致解释。本章按真实请求经过的顺序检查这些边界，不把“兼容”当成只看一个开关的结论。来源与版本边界见[研究记录](../../research/book-24-llm-inference-engine/book24-model-protocol-fit-evidence-2026-12-09.md)。

## 66.1 Model protocol fit 的问题

想象客户端发送了一条 user message，服务返回了一段流畅文本，但回答把用户消息继续补完了，没有真正开始 assistant response。HTTP 层没有报错，模型也正常生成；问题出在输入模板与模型训练时看到的格式不一致。

Model protocol fit 就是按层找这类问题：消息如何变成模型输入、运行时如何管理状态、生成结果如何变成 API 事件、工具动作如何由宿主执行。它是工程上的检查方法，不是一个官方通用兼容等级。

## 66.2 五类契约对象

可以把一次请求拆成五个需要逐项核对的契约：

| 契约层 | 要核对什么 | 一个常见故障 |
| --- | --- | --- |
| Artifact | 权重、配置、tokenizer/processor 是否来自兼容版本 | 权重能读，但 tokenizer 版本不匹配 |
| Encoding | role、special token、媒体内容和生成起点怎样编码 | assistant 起始标记或 stop token 错位 |
| Runtime state | position、mask、KV/cache、grammar state 如何保存 | cache 恢复后从错误位置继续生成 |
| API protocol | 请求字段、响应字段、SSE 顺序、usage 和错误语义 | 客户端收不到结束事件或 usage |
| Host policy | tool 权限、幂等、回放和回滚规则 | 模型提议未经授权就触发外部动作 |

一层通过不代表下一层也通过。模型文件能加载，只覆盖了 artifact 检查的一部分。

## 66.3 Tokenizer 与 chat template 是逐 token 契约

客户端通常传的是结构化消息；模型实际读取的是按模型约定拼成的 token 序列。role 标记、消息结束符、assistant 起始位置和 stop token 都会影响模型接下来做什么。

用 Transformers 时，可以让 tokenizer 按 checkpoint 模板把消息直接转成输入 token：

~~~python
messages = [{"role": "user", "content": "你好，请介绍一下服务的健康检查。"}]
model_input = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
)
~~~

`add_generation_prompt=True` 会在模板支持时补上“接下来由 assistant 说话”的起始部分。更稳妥的做法是让模板直接 tokenize；若先渲染成字符串再单独 tokenize，要确认不会重复添加模板已经放进去的 BOS/EOS 等 special token。[Transformers chat template 使用说明](https://huggingface.co/docs/transformers/en/chat_templating)。

做回归时保存三样东西：原始 messages、模板渲染结果、最终 token ids。只比较解码后的文字，发现不了 token 边界和生成起点已经变化。

## 66.4 Custom encoding 的影响

有些模型不直接使用通用 chat template，而是要求调用专用编码器和解析器。DeepSeek-V4-Flash-DSpark 的模型卡说明该发布不附 Jinja 格式的 chat template，而是提供 `encoding` 目录中的 Python 编码和解析示例。这说明有些模型的输入和输出边界是发布 artifact 的一部分，不是服务层可随便替换的格式。[模型卡中的编码说明](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark)。

把 custom encoding 看成一条明确的转换链：

~~~text
API messages
  -> 模型专用 encoder
  -> token ids / media markers
  -> model generation
  -> 模型专用 parser
  -> API content / reasoning / tool event
~~~

编码器可能改变 special token、媒体占位、reasoning channel、工具边界和长度统计。检查时覆盖 encode/decode round-trip、未知 token、stop 条件、grammar、cache key 和错误输入；不支持的输入应明确报错或走已声明的降级路径，不能静默地变成普通文本。

## 66.5 多模态与上下文计量

文字消息的字符数或文本 token 数，不一定等于模型实际处理的全部输入。多模态消息中的 `content` 可能是文本、图片、音频或视频片段的列表；processor 负责媒体预处理、模板和 tokenization。图片分辨率、视频抽帧或音频切分都可能改变实际序列和计算量。[Transformers 多模态模板说明](https://huggingface.co/docs/transformers/main/chat_templating_multimodal)。

上线前要用实际 processor 检查一次请求：媒体读取是否成功、尺寸/帧数是否符合模型支持范围、最终 input 长度和显存估算是否包含媒体路径。不要只按“用户发了 200 个文本 token”来判断多模态请求是否能装进上下文。

## 66.6 API 兼容与事件语义

“OpenAI-compatible”表示某服务实现了 API 的一部分约定，不自动表示所有 endpoint、字段和行为都一致。以 vLLM 当前文档为例，Chat Completions 需要 text-generation 模型具有 chat template；文档还说明 `user` 参数会被忽略，parallel tool call 的实际返回依赖模型能力。[vLLM OpenAI-compatible server 支持范围](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/)。

| 请求场景 | 需要核对的外部行为 |
| --- | --- |
| 非流式文本 | content、finish reason、错误响应、usage |
| SSE 流式 | event 顺序、chunk 内容、结束事件、usage 所在位置 |
| Tool call | call id、参数格式、是否允许并行调用 |
| 取消与超时 | 客户端断开后服务是否停止计算并回收状态 |
| 多模态字段 | endpoint 是否支持、字段格式是否与 processor 一致 |

为兼容范围做一张表：原生支持、经 adapter 转换、降级、不支持。adapter 要记录字段转换和信息损失，并用客户端实际消费事件的方式回归。

## 66.7 工具调用需要独立状态

模型发出 tool call，表示“我建议调用这个工具”，不是“宿主已授权执行”。把流程拆开：

~~~text
模型生成 tool call
  -> parser 校验 call id / tool name / arguments
  -> host policy 检查权限、参数范围和幂等键
  -> executor 执行并记录回执
  -> 将 tool result 按模型模板回灌
~~~

回放要覆盖 JSON 不完整、参数越权、工具超时、重复 call id、客户端取消和重复响应。权限拒绝、格式错误和执行失败要返回不同错误状态；不能把 parser 识别到 tool name 当成执行授权。

## 66.8 Cache 与跨版本状态

prefix cache、KV cache、latent state 和候选模块状态，只有在相关输入与内部表示兼容时才能复用。缓存键和恢复记录要绑定模型 revision、tokenizer/template、position、dtype、adapter、grammar 及租户隔离信息。

同一段可见文本换了模型版本，可能映射到不同 token id、position 或 cache layout。宁可失去一次 cache hit 并重算，也不要把不兼容状态继续交给新版本解释。发布过程中无法迁移的进行中请求应排空或从最后提交状态重算。

## 66.9 Golden request 与 conformance 回放

为模型准备一组固定请求，发布前后按同样方式重放：

| 请求类型 | 要发现的问题 |
| --- | --- |
| 普通文本、多轮对话、Unicode | role、模板、换行和归一化变化 |
| assistant prefix / JSON 结构化输出 | 生成起点、字段边界和 stop token |
| 工具调用 | call id、arguments、权限拒绝和回灌格式 |
| 流式、取消、超时 | event 顺序、重复 chunk、取消后的资源回收 |
| 图片/音频/视频 | processor 输入、媒体长度和模型限制 |
| 长上下文与 cache 命中 | 截断、position、prefix cache 和恢复状态 |

记录 request hash、模型与 runtime revision、编码后的 token ids、媒体摘要、响应/event 序列、usage、finish reason、错误和最后状态。Golden replay 证明这些样例符合预期，不代表模型回答质量在所有输入上相同。

## 66.10 Preflight、发布和灰度

在启动大模型计算前，先做便宜的 preflight：model id/revision 是否匹配、encoder/template 是否存在、请求字段是否被支持、参数和上下文预算是否合法、cache schema 是否兼容。发现不支持就返回可定位的错误，或按公开规则路由/降级；不要静默删字段或把特殊 token 当普通文字处理。

发布可以按下面的次序推进：离线 golden replay、单请求和结构化回归、shadow、低比例 canary、逐步扩大。Shadow 用来比较输出和事件，但不发给真实用户，也不执行工具副作用。协议错误先修好，再判断性能。

## 66.11 回滚与版本状态

回滚不是只把 model URL 切回旧值。要恢复一组匹配的权重、tokenizer/processor、template 或 custom encoding、adapter、runtime、cache schema 和路由配置。

| 请求状态 | 回滚处理 |
| --- | --- |
| 尚未开始生成 | 路由到旧版本重新处理 |
| 已生成但未提交的临时候选 | 丢弃临时状态，再走兼容路径 |
| 已提交部分输出 | 在旧版本排空，或从可安全恢复的 committed prefix 重算 |
| 工具正在执行 | 查询幂等回执，确认真实外部状态后再恢复对话 |

版本切换记录要包含旧/新配置、回放结果、受影响请求和回滚原因。能力降级也要能在响应或运维 trace 中看见。

## 66.12 面试回答与练习

回答“为什么模型权重能加载，却不能正确服务”时，可以这样组织：

> 我会按输入、运行时和输出逐层查。先固定模型与 tokenizer/processor revision，再核对 chat template、special token 和 assistant 生成起点；然后检查 position、KV/cache 和 grammar state；最后看 endpoint 字段、SSE event、usage、finish reason 和 tool call 是否符合客户端契约。新增模型要跑 token-level golden request、结构化输出、工具权限、取消和多模态回放；发布时先 shadow/canary，回滚时一起恢复编码、runtime 与 cache schema。

练习：

1. 为一个新模型写一条 user message，保存模板渲染结果和 token ids，说明 generation prompt 加在哪里。
2. 设计一个工具参数不完整且客户端中途取消的回放，标出 parser、policy、executor 和 cache 的预期状态。
3. 选一个 OpenAI-compatible endpoint，逐字段写出原生支持、adapter 转换、降级和不支持的项目。

## 66.13 本章小结

正确服务一个模型，需要让消息编码、模型输入、运行时状态、API 事件和宿主策略共同保持预期语义。chat template/custom encoding、多模态 processor、cache 和 tool call 都跨越组件边界。用版本化的 golden request 验证行为，用 preflight 和灰度拦截问题，并在回滚时恢复整套兼容状态。

## 本章面试题

**Q1：Model Protocol Fit 和 Custom Encoding 要解决什么问题？**
回答要点：权重能加载(base model/架构/张量/设备)不等于 serving 能正确执行：tokenizer/词表/模板/位置/特殊 token/停止/attention/位置编码/多模态/量化/kernel/并行/协议/工具/输出格式/上下文/版本/模型结构差异会导致错误/乱码/错位/质量/性能；需检查/适配/测试/边界。

**Q2：模型结构/位置/注意力/并行适配为什么影响 serving？**
回答要点：RoPE/位置插值/滑动/窗口/MLA/GQA/MQA/混合/递归/长上下文/attention 实现/层/头/维度/精度/量化/激活/kernel/模型代码/路径；并行 TP/PP/EP/MP/隐藏/词表/输出层/通信；不匹配→错位/质量/性能/显存/OOM/错误；需版本/配置/测试/实现。

**Q3：Tokenizer/模板/特殊 token/停止/词表/协议怎样影响正确服务？**
回答要点：词表大小/token ID/特殊 token/padding/eos/bos/模板/角色/工具/JSON/多模态 placeholder/位置/停止 token/字符串/解码/Unicode/编码；与权重/训练/模型卡/API/协议/客户端/兼容；错→乱码/截断/格式/工具/输出/安全/评测；需版本/映射/兼容/测试。

**Q4：权重/精度/量化/格式/引擎/kernel 兼容有哪些问题？**
回答要点：权重格式（safetensors/GGUF/量化/AWQ/GPTQ/FP4/NF4/INT8）/精度/校准/模型结构/kernel/后端/硬件/GPU/CUDA/版本/并行/显存/性能/精度误差/质量；加载成功≠算子/质量/性能正确；需配置/校验/基准/回退/权限/许可/安全/供应商/版本；不要混用不同量化模型/配置。

**Q5：多模态/工具/结构化输出/Agent 协议适配要测什么？**
回答要点：图像/音频/视频编码/分辨率/帧数/时间戳/位置 token/placeholder/融合/工具/检索/协议/结构化/约束/思考/多轮/流式/取消/上下文/状态/权限/错误；引擎支持≠宿主/Runtime/平台支持；工具执行/权限/副作用独立；协议字段/版本/兼容/测试/质量/安全/边界。

**Q6：为什么“权重能加载”仍可能输出错误/质量下降？**
回答要点：模型结构/配置/位置/层/头/量化/精度/tokenizer/模板/特殊 token/输入处理/attention/kernel/并行/后端/位置编码/缩放/归一化/残差/训练/后训练/微调/版本不同；加载/logits/shape 对不代表语义/kernel/数值/模板；需输出/质量/回归/对照/逐层/小样本/任务测试。

**Q7：Custom Encoding/接口适配在 serving 中怎样设计？**
回答要点：明确模型/权重/tokenizer/模板/输入输出/特殊 token/工具/协议/停止/多模态/上下文/状态/流式/错误/usage；适配层/映射/校验/版本/兼容/降级/回退/隔离/权限/安全；不同模型/客户端/API 不要硬编码/混；编码/解码/模板/约束/流式/多字节/位置/长度/测试/文档/审计。

**Q8：怎样测试 Model Protocol Fit/自定义编码？**
回答要点：固定模型/权重/tokenizer/模板/配置/硬件/引擎/版本/输入/seed，对照参考/训练/官方/API；测 token/模板/位置/停止/特殊 token/多模态/工具/结构化/流式/取消/长/短/边界/语言/Unicode/编码/错误/质量/延迟/显存；回归/版本/灰度/回滚/日志/证据/未知；不能只测加载/一条输出。

**Q9：协议适配失败的常见症状/排障顺序？**
回答要点：症状：乱码/重复/截断/停止/格式/工具/答非所问/质量/显存/延迟/崩溃/流式/多用/位置/上下文/多模态/错误；排障：模型/权重/tokenizer/模板/特殊/位置/量化/后端/引擎/版本/配置/输入/长度/并行/协议/客户端/工具/权限；逐层隔离/最小输入/对照/日志/trace/版本/回滚/文档。

**Q10：面试中怎样讲 Model Protocol Fit 与 Custom Encoding？**
回答要点：区分权重加载 vs 端到端正确服务；列 tokenizer/模板/位置/特殊/量化/kernel/并行/多模态/工具/协议/版本；给失败模式/排障/测试/适配/契约/回退；结合具体模型/框架/版本/接口/权限/边界；不把“加载成功/API 通”当正确/质量/安全。
