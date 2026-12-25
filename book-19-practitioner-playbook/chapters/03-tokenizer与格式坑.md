# 第 3 章：Tokenizer、模板与训练格式

很多“模型不听话”的故障，根因不在模型结构，而在输入和监督边界。模型不停生成，可能是训练样本没有教它生成协议要求的结束标记，或线上停止配置不匹配；模型复述用户问题，可能是 user 的文字意外进入训练目标；模型忽略 system 指令，可能是训练和推理使用了不兼容的 chat template；工具调用无法解析，可能是训练数据里的 schema、工具名和线上协议不一致。

这些问题很隐蔽，因为训练过程通常仍然能够运行，loss 也可能正常下降。格式错不是“字符串长得不漂亮”，而是改变了模型看到的序列、角色和目标。一个 token 级别的偏差会在数百万条样本和多轮生成中累积，最后表现为能力退化、成本上升或外部动作错误。

本章把格式处理看成一条有契约的数据流：消息经过模板渲染成为序列，tokenizer 把序列映射为 token ID，collator 生成 attention mask 和 labels，损失函数只在规定位置监督，推理侧再按兼容的协议解析角色、工具和停止边界。读者将看到 special token、BOS/EOS/PAD、assistant-only loss、chat template、截断、中文/代码/数学 tokenization、多模态占位符和工具调用如何在同一条链上相互影响。

本章以故障复现、观测与修复为主；训练侧字段契约、SFT/偏好/工具/多模态样本结构及 tokenizer 扩展流程见[第五册第三章](../../book-05-llm-training/chapters/03-tokenizer与数据格式.md)。Tokenizer 算法和指标比较见[第二册第三章](../../book-02-advanced-100/chapters/03-tokenization数据与预训练进阶.md)。

## 3.1 先建立序列协议

先从一个常见故障开始：客服模型读得到订单问题，却把用户的问题复述一遍才回答。此时先别调模型参数，先沿着这条请求检查模型实际收到什么、训练时学会了什么。

原始对话可能是：

```json
[
  {"role": "system", "content": "只依据订单记录回答；查不到就说明"},
  {"role": "user", "content": "订单 A17 到哪里了？"},
  {"role": "assistant", "content": "订单 A17 已发货，预计明天送达。"}
]
```

把同一条样本从头到尾追踪，能看到格式故障藏在哪一层：

| 阶段 | 这条样本变成什么 | 这一层要查什么 |
| --- | --- | --- |
| 消息 | 三条带 `system`、`user`、`assistant` 角色的记录 | role 和内容有没有在清洗、拼接时丢失 |
| 模板 | 目标模型定义的角色标记、分隔符和结束边界 | 训练与线上是否按兼容模板渲染，assistant 起点是否正确 |
| Tokenizer | 一串整数 token ID | special token 是否映射正确，长度是否超限 |
| 训练标签 | 模型可读到完整上下文，但只有合同要求的答案位置参与训练 | user 内容是否被错误地作为答案目标；结束标记是否有监督 |
| 推理与解析 | 线上 prompt、停止条件和输出解析 | 线上模板、停止 ID 和工具/业务协议是否与训练约定兼容 |

表中的模板和 token ID 由具体模型决定，本章不把某一种模型的控制 token 假装成通用格式。后文会沿同一故障说明如何打印这些中间结果。训练与推理的协议字段若不兼容，系统就可能发生协议漂移：例如训练把工具结果当作 `tool` 角色，线上却拼成普通 user 文本；或者训练监督了一种结束标记，推理侧监听另一种停止条件。

读者在本章要掌握的不是背诵 token 名，而是这条检查顺序：**原始消息 → 模板文本 → token ID → attention mask 与 labels → 截断结果 → 推理停止和解析配置**。其中 attention mask 决定输入位置如何参与计算；labels 决定哪些目标位置参与训练。模型能“看见”用户消息，不表示它应该把用户消息也学成自己的回答。

## 3.2 Tokenizer 改变的是计算单位

Tokenizer 把模板文本切成模型词表中的 token，并把每个 token 映射为整数 ID。模型处理的是这串 ID，不是人眼看到的“汉字数”“词数”或“代码行数”。BPE 和 Unigram 是常见子词算法；SentencePiece 是可训练、应用 BPE 或 Unigram 等方法的工具包；byte-level 描述输入单位或算法变体，常与 BPE 组合使用。实际切分还受规范化、预分词、词表和后处理配置影响。[BPE 论文](https://arxiv.org/abs/1508.07909)、[SentencePiece 论文](https://arxiv.org/abs/1808.06226)和 [Transformers tokenizer 文档](https://huggingface.co/docs/transformers/main/tokenizer_summary)分别支持这些算法与工具的区分。

例如同一段中文说明、JSON 参数或 Python 代码，换一个 tokenizer 后可能变成不同数量的 token。token 多了会更快占满上下文窗口，也会改变批处理长度、推理计算和缓存占用。因此估算客服长文成本时，要用线上实际模型配套的 tokenizer 跑真实请求样本，不能拿英文短句的平均值外推中文文档。

不要只报全局平均。把真实流量抽样后，按语言、领域和格式切片，并记录每条样本的原始长度、token 数、是否被截断和任务结果：

| 切片 | 建议一起记录 | 这样能发现什么 |
| --- | --- | --- |
| 中文 | 字符数、token 数、长文截断率、术语样例 | 中文请求是不是更容易超预算，关键术语是否被不稳定地切开 |
| 英文 | 词数、token 数、大小写和缩写样例 | 英文平均值是否掩盖代码或产品缩写 |
| 代码 | 文件/片段类型、token 数、截断位置 | 代码符号和缩进是否让上下文预算失真 |
| 数学 | 符号与 LaTeX 样例、token 数 | 公式边界是否在目标 tokenizer 中被拆散 |
| 多语言 | 每种语言单独统计，不合并稀有语言 | 大语种是否掩盖小语种成本和截断问题 |
| 工具 JSON | schema 版本、token 数、解析通过率 | 字段变更是否让 prompt 变长或动作格式失败 |

token 数能帮助估算上下文和成本，但不能单独判断 tokenizer 好坏，也不能推出模型效果。若要比较两个 tokenizer，固定同一批线上样本，分别记录 token 用量、截断率和任务结果。2026 年一项覆盖 9 种语言、约 200 个模型的研究，也没有发现单一内在 tokenizer 指标能在其评估范围内稳定预测下游表现；这不代表所有 tokenizer 都一样好，只说明要按目标任务实测。[研究论文](https://aclanthology.org/2026.findings-emnlp.96/)

## 3.3 Special token 是协议字段

`BOS`、`EOS`、`PAD`、`UNK`、role token、tool token 和多模态 placeholder 都是协议的一部分。它们不能仅按“词表中几个保留 ID”处理，因为每个 ID 在训练、生成、padding、停止和跨模态对齐中承担不同语义。

常见字段包括：

- `BOS`：序列开始，是否需要由模板或 tokenizer 添加必须明确；
- `EOS`：某个 tokenizer 或模型协议定义的结束标记；它是否表示消息结束、assistant 轮次结束或整段序列结束，须看协议；
- `PAD`：批处理对齐用的填充，不应作为真实内容参与 loss；
- `UNK`：无法映射的未知符号，出现比例过高说明词表或输入处理有问题；
- role token：标记 system、user、assistant、tool 的边界；
- tool token：标记调用名称、参数、结果或调用结束；
- image/audio/video token：承载跨模态特征插入位置。

检查 special token 时至少要验证：每个 ID 是否符合该模型协议，若多个 token 有意共用 ID 是否已明确记录，训练和推理是否使用兼容映射，decode 是否能恢复边界，padding 和停止配置是否与模板一致，模型词表大小和 embedding 行数是否匹配。

PAD 与 EOS 共用 ID 时，标签屏蔽可能产生误伤；具体例子和排查方式见 3.4。

结束标记也不总是同一种边界。协议可能分别表示“当前消息结束”“assistant 轮次结束”和“交出控制权给工具”；某个格式可以用不同 token 表示，也可能由外层字段表达。不要把所有结束标记都直接叫作 EOS。先从模型或 API 的协议文档确认标记含义，再分别核对训练目标、解析器和停止配置。

## 3.4 BOS、EOS 和 PAD 的不同责任

### 3.4.1 BOS

有些模型由模板插入 BOS，有些模型由 tokenizer 的 `add_special_tokens` 插入。两者同时开启会产生重复 BOS，全部关闭又可能造成训练和推理边界不同。必须在渲染前后分别打印 token 序列，不要只看 decode 后的文本，因为某些 special token 在 decode 时会被隐藏。

实现中要确认 BOS 是模板添加还是 tokenizer 的 add_special_tokens 添加；两边同时开启会出现重复 BOS，全部关闭又可能丢失序列边界。检查渲染文本不够，应打印 input_ids 与模板版本，在训练、推理和评估各跑同一固定消息核对 token 序列。

### 3.4.2 EOS 与轮次边界

有的协议用 EOS 表示序列结束；有的聊天协议还会区分消息结束、assistant 轮次结束和工具交接。模型什么时候该停，取决于协议如何映射这些边界，以及生成器监听哪些停止条件。下面几种情况可能让模型不停生成或过早停止：

1. 任务要求 assistant 生成结束标记，但样本中缺少该标记。
2. 任务要求模型生成结束标记，但它存在于 input，却在实际 loss 目标中被设为 `-100`。
3. 推理配置的 `eos_token_id` 与训练使用的 ID 不同。
4. 多轮模板没有提供协议要求的消息结束边界，或把消息结束与 assistant 轮次结束混为一谈。
5. stop string 与 token 级 EOS 不一致，文本层停止没有覆盖所有分词形式。

EOS 既可能表示 assistant 轮次结束，也可能是序列停止或多个停止 token 之一；模板与生成参数要使用同一结束约定。EOS 被 mask 或漏掉会让模型学不到收尾、生成多余轮次或被截断，应检查结束 token 的位置、loss 目标和生成停止原因。

### 3.4.3 PAD

PAD 用于把不同长度的样本放入同一个 batch。常见做法是用 attention mask 标记 padding，并在损失目标中忽略对应位置；但 attention mask 与 loss mask 是不同字段，框架也可能用显式长度或位置元数据代替某个字段。关键是分别验证 padding 是否按预期影响可见上下文，以及对应目标是否实际进入损失。

若 `pad_token_id` 与 `eos_token_id` 共用一个 ID，风险取决于 collator 如何辨认 padding。Transformers v5.24.0 的 `DataCollatorForLanguageModeling(mlm=False)` 示例会按 ID 相等屏蔽 labels；真实 EOS 若碰巧使用同一 ID，也可能一起变成忽略目标。按实际 padding 位置或长度生成 labels 的实现则有机会区分两者。这个固定版本的实现只用于说明一条具体路径，不能代表所有 collator。排查时同时保存 input IDs、attention mask、生成的 labels 和 generation 停止配置。[Transformers v5.24.0 collator 源码](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/data/data_collator.py#L3403-L3410)

### 3.4.4 预测位置和标签怎样对齐

语言模型在某个位置输出对下一个 token 的预测。训练代码需要把这个预测和“下一个 token”对应的 label 对齐。这个错位操作叫 causal shift：有些模型头部会做，有些训练代码会预先做。若两处都 shift，模型学到的目标就会错开。Transformers v5.24.0 的 GPT-2 头是一个固定版本例子：它取前一位置的 logits 和后一位置的 labels 计算损失。其他模型的实现要查对应源码，不能从 GPT-2 推出所有模型都一样。[GPT-2 源码](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/models/gpt2/modeling_gpt2.py#L3474-L3484)

用六个位置的简化序列看清楚上下文与训练目标的区别：

| 位置 | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| 输入 token | BOS | user | 问题 | assistant 头 | 答案 | EOS |
| attention mask | 1 | 1 | 1 | 1 | 1 | 1 |
| labels | `-100` | `-100` | `-100` | `-100` | 答案 ID | EOS ID |

假设任务只监督答案和 EOS，且模型头部负责 shift：位置 3 的预测对应答案，位置 4 的预测对应 EOS。因此这条样本只有答案和 EOS 两处目标；用户问题仍然是上下文，但不进入 loss。如果一个 batch 最终没有任何有效目标，例如全是 padding 或所有答案位置都被忽略，就没有可以计算平均训练损失的目标。应在数据处理阶段发现并隔离，不能靠给空分母补一个小数把数据问题伪装成正常 loss。

## 3.5 Chat template 是模型协议，不是普通 prompt

Chat template 把消息列表变成模型训练和推理时看到的具体序列。它决定角色标签、换行、special token、assistant 起始位置、工具调用语法和结束边界。即使两个模型来自同一个基础模型，它们也可能使用不同格式；调用框架时应读取目标模型随附的模板，不要把一个模型的示例模板复制给另一个模型。[Transformers v5.24.0 模板说明](https://huggingface.co/docs/transformers/v5.24.0/en/chat_templating)

下面两个片段只是**抽象伪格式，用来说明相同语义可以对应不同模板，不对应任何具体模型**：

```text
<bos><system>只依据订单记录回答<user>订单 A17 到哪里了？<assistant>订单 A17 已发货。<eos>
```

```text
### System:
只依据订单记录回答
### User:
订单 A17 到哪里了？
### Assistant:
```

人类能看出它们表达的是同一段对话，但模型按 token、角色和位置的统计模式继续序列。若训练时用第一种模板、线上却送入第二种模板，生成行为就可能改变。模板兼容不一定要求每个字符都一样，但角色边界、assistant 生成起点、结束语义、工具字段和媒体位置必须符合目标模型协议。

把训练和线上各取一条固定消息，打印渲染文本后逐项比对：

1. system、user、assistant、tool 的角色边界；
2. assistant 生成起点；
3. 消息结束、assistant 轮次结束和工具交接边界；
4. tool call 名称、参数和 observation 的结构；
5. 多模态 placeholder 与媒体位置；
6. BOS 添加方式、是否自动截断，以及空消息如何处理。

Transformers 的 `apply_chat_template` 会根据具体模板处理消息。若先把模板渲染成字符串再单独 tokenizer，要避免重复添加模板已经包含的 special tokens。线上开始生成新 assistant 回复时，`add_generation_prompt` 可能会在末尾加上 assistant 起始标记；是否生效取决于目标模型的模板。[模板调用说明](https://huggingface.co/docs/transformers/v5.24.0/en/chat_templating)

模板变更应和模型版本一起管理。旧 checkpoint 能成功加载，只说明张量形状兼容，不说明它熟悉新模板。模板版本应写入评估记录、trace 和 release manifest。

## 3.6 Assistant-only loss：看见不等于被监督

以订单样本为例：模型训练时应读到 system 的限制和 user 的订单号，但通常只在 assistant 答案及任务要求的结束边界上计算损失。labels 中的 `-100` 是常见框架用来表示“这个位置不作为预测目标”的忽略值。

检查时把三件事分开：

- **attention mask**：padding 位置是否被正确标出，模型处理上下文时是否按预期忽略填充。
- **loss mask**：system、user、答案和结束边界中，哪些位置被声明为监督目标，labels 是否按合同设置。
- **causal shift**：模型某个位置的预测是否与下一个目标 token 对齐，shift 是否恰好发生一次。

TRL v1.19.0 的 SFT 文档支持用 `assistant_only_loss=True` 只计算 assistant 回复的损失，但该功能要求对话模板能标记生成区间（模板中提供 `{% generation %}` 与 `{% endgeneration %}`）；部分已知模型模板由 TRL 自动适配。不能只看配置开关；还要抽一条样本，回放实际 labels，确认 assistant 答案被保留、user/system 位置被忽略。[TRL SFT 文档](https://huggingface.co/docs/trl/v1.19.0/en/sft_trainer)

再用前面的六位置 toy 序列做一次人工核对：输入里保留 BOS、user 问题、assistant 起点、答案和 EOS；labels 只保留答案与 EOS 两个目标，其余位置为 `-100`。如果模型头部做 shift，assistant 起点位置的输出预测答案，答案位置的输出预测 EOS。这样可以直接回答两个排障问题：目标答案有没有训练信号？user 问题有没有错误地变成训练目标？没有 assistant 目标的样本通常应标为“不适用”或“未知”，而不是误报成覆盖率为零。

多轮对话还要决定监督哪几轮 assistant。只监督最后一轮可以节省目标 token，但会让早期 assistant 行为没有训练信号；监督所有 assistant 轮次则需要确保每一轮 role、结束边界和上下文都正确。选择哪一种，要和训练目标及数据构成一致。

## 3.7 多轮、工具和结构化输出的边界

多轮对话的格式错误经常发生在单轮样本无法暴露的地方：上一轮 assistant 缺少协议要求的轮次结束标记，tool result 被当成 user，下一轮 assistant 起始 token 丢失，或历史被截断后 role 不闭合。排查时要把一条完整多轮样本 decode 出来，并在每个 role 边界标出 labels 和 attention mask。

工具调用再增加三类协议字段：工具名、参数 schema 和结果 observation。训练数据应该明确模型是在“请求工具”，还是在“看到工具结果后回答”；二者不能只靠自然语言中的“调用一下”区分。

一个工具调用生命周期可以写成：

```text
assistant -> tool_call(name, arguments)
executor -> tool_result(call_id, content, status)
assistant -> final_answer 或 next_tool_call
```

必须验证：

- `name` 是否存在于当前工具注册表；
- 参数是否符合当前 schema，而不是旧版本 schema；
- `call_id` 是否唯一且与 observation 对应；
- tool result 是否被当作不可信数据处理；
- 工具调用和自然语言是否有清晰边界；
- 生成失败时是否允许重试以及如何避免重复副作用。

结构化输出也不能只检查 JSON 是否可解析。JSON 可以语法正确，却缺字段、类型错误、枚举值非法或违反业务约束。协议检查应分成语法、schema、语义和权限四层。以 OpenAI API 为例，Function Calling 使用 JSON Schema 定义工具参数，Structured Outputs 可约束符合支持范围的 schema；官方示例也展示了拒绝和不完整响应的处理。应用还要自行校验 schema 没表达的业务条件和权限，这是把生成结果接入真实动作时的工程要求。[Function Calling 文档](https://developers.openai.com/api/docs/guides/function-calling)和[Structured Outputs 文档](https://developers.openai.com/api/docs/guides/structured-outputs)说明的是该 API 的公开行为，不能直接推断其他服务或本地模型的协议。

## 3.8 截断是任务策略，不是简单切掉尾部

上下文超过最大长度时，系统必须决定删掉什么。简单保留前 `L_max` 个 token 可能截掉最新问题、assistant 起始位置、EOS、工具 schema 或图像 placeholder；简单保留后缀又可能丢掉 system 约束和必要的历史证据。

截断策略应先写优先级，再实现：

1. 保留不可替代的系统约束和安全策略。
2. 保留当前用户问题及其必要附件。
3. 保留工具 schema 和当前动作所需状态。
4. 保留能够支撑回答的检索证据。
5. 对较旧对话做摘要或按轮次删除。
6. 保留 assistant 生成起点和合法结束边界。

多模态输入还要把文本 token 与视觉、音频或视频特征的占位关系作为不可拆分单元。截掉 placeholder 而保留特征，或保留 placeholder 而截掉对应特征，都会让模型输入错位。

截断前后应记录：原始长度、保留长度、删除区间、被删除的角色、是否删除了证据、是否保留了协议要求的结束边界、是否改变了 labels。不能只记录最终 token 数，否则无法解释某类长输入为什么突然失败。

## 3.9 中文、代码和数学的 token 预算

中文字符、代码符号和数学控制序列的 token 数可能相差很大。中文专业词可能被切成多个 token，代码的缩进、括号和运算符也会占上下文，LaTeX 的反斜杠命令则可能形成复杂边界。要回答“这个请求能放进多长上下文”，就用目标模型的 tokenizer 测真实业务样本。

例如用线上 tokenizer 统计两批各 1,000 个 Unicode 字符的样本：客服中文说明得到 1,400 个 token，Python 代码片段得到 1,700 个 token。这个假设例子说明：字符数相同，不代表 token 预算相同；代码切片在这个样本里多用了 300 个 token。它不能证明中文 tokenizer 更好，也不能代表其他数据。实际排查还要看样本分布、P95 长度、截断比例和任务结果。跨语言报告时，必须明确字符按 Unicode 码点还是 UTF-8 字节统计；UTF-8 字符占 1 到 4 个字节，不是每个汉字都固定 3 字节。[RFC 3629](https://www.rfc-editor.org/rfc/rfc3629)

按中文、代码、数学、工具 JSON 和多语言分别保存代表样本及 token ID。版本升级后重新跑同一批样本，查看长度、关键术语切分、截断比例和任务表现。token 少一些可以降低上下文占用，但不是质量更好的充分证据；过度合并是否有害，也需要在目标任务上验证。

建议建立小型领域词表：产品术语、代码 API、数学符号、工具字段、法律条款和多语言实体。逐项查看 token ID、decode round trip 和长度。Tokenizer 更新后，即使词表大小变化不大，也可能改变领域文本的切分，影响旧 checkpoint 的输入协议。

## 3.10 多模态 placeholder 与特征对齐

多模态模型会把文本和媒体一起送入模型，但图像、音频、视频怎样变成特征、怎样与文本位置对应，取决于具体模型。一个 `<image>` 标记可能对应多组 crop 或 patch 特征；另一个架构可能先把图像特征压缩后再接入语言模型。因此不能统一要求“图像标记数量必须等于特征组数量”。[LLaVA](https://arxiv.org/abs/2304.08485)与 [BLIP-2](https://arxiv.org/abs/2301.12597)给出了不同的视觉特征连接设计。

排查“模型像没看见图”时，选一条真实请求，按顺序保留这些证据：

| 检查点 | 记录内容 | 要回答的问题 |
| --- | --- | --- |
| 原始请求 | 图片/音视频引用、顺序和可访问状态 | 输入媒体是否真实存在，顺序是否符合用户请求 |
| 模板结果 | placeholder 所在消息与位置 | 目标模型模板是否按协议插入媒体位置 |
| Tokenizer 与媒体索引 | token ID、媒体索引及对应消息 | 文本中的位置是否还能关联到正确媒体 |
| 编码器输出 | 特征组数、形状和处理状态 | 媒体是否成功解码和编码 |
| 截断前后 | placeholder、媒体和特征映射的变化 | 截断是否只留下占位符或只留下特征 |
| 标签 | placeholder 是否按任务合同作为训练目标 | 边界 token 是否被错误当作应生成文本 |

只有模型协议明确要求一标记对应一组特征时，数量相等才是必要检查之一。多图样本还要核对顺序，避免第一张图的特征配到第二个位置。检查 attention mask、媒体特征拼接和任务标注后，再判断是否属于视觉识别能力问题；不能一开始就把错答归因于模型看图能力。

## 3.11 版本和 checkpoint 兼容性

格式协议的版本需要和模型权重一起记录。一个可复现的训练 manifest 至少应包括：

```text
model_revision
tokenizer_revision
vocab_size
special_token_map
chat_template_revision
collator_revision
label_mask_policy
padding_side
truncation_policy
tool_schema_revision
multimodal_placeholder_revision
```

改变 tokenizer 可能改变 embedding 行数和输出层；改变 special token ID 可能让旧 labels 指向错误语义；改变模板可能让旧 checkpoint 接收不同的 role 序列；改变 padding side 可能影响位置编码和生成对齐。加载 checkpoint 成功只说明张量形状兼容，不说明输入协议兼容。

新旧版本比较时，要固定一批原始消息，分别记录渲染文本、token ID、special token 位置、labels 和生成结果。不能只比较最终回答，因为中间序列的变化可能正是问题来源。

## 3.12 格式故障的最小复现

格式问题应先用一条短样本复现，不要一开始在大训练和长对话中猜测。推荐使用包含 system、user、assistant、协议要求的结束边界、PAD、工具或媒体的最小样本，逐层保存：

1. 原始 messages。
2. 模板渲染文本。
3. token ID 和 decode 结果。
4. 每个 token 的 role 标签。
5. attention mask。
6. labels 和 `-100` 位置。
7. 截断前后的区间。
8. 推理侧的 prompt 和 stop 配置。

若这个样本在训练 collator 和线上推理路径中分别渲染，应该逐字段对比，而不是只比较字符串长度。最小复现还要保留 tokenizer 和模板版本，否则后续重新运行时可能已经无法复现。

一个常见的“复述 user”事件可以这样定位：先看生成；再 decode 训练样本；发现 role 正常；继续看 labels；发现 user 位置有真实 token；修复 collator；在一个小数据集上重新训练；最后用多轮、长输入和工具样本回归。每一步都应有一个能支持或否定假设的观察结果。

## 3.13 格式指标怎样用于排障

这些指标是为了告诉你该看哪些位置，不是为了凑一个格式总分。逐条记录固定回归样本中的观察值和触发样本；当没有适用样本或没有足够证据时，明确记为“不适用”或“未知”。

| 检查项 | 看什么、怎样人工核对 | 没有分母或样本时 | 发现异常后先做什么 |
| --- | --- | --- | --- |
| 模板一致性 | 固定一组消息，比较训练/线上渲染后的角色边界、assistant 起点、结束语义、工具和媒体位置；记录通过数与总样本数 | 样本集为空时记“未知”，不能报 100% | 按同一 tokenizer decode 两边输入，找到第一个协议差异 |
| Assistant 目标覆盖 | 在应训练的 assistant 内容和结束边界中，数实际进入 loss 的位置；注意控制 token 是否属于目标要先由任务合同说明 | 样本没有 assistant 目标时记“不适用”或“未知” | 查看模板生成区间、labels、忽略值和 causal shift |
| Prompt 泄漏 | 查看本应只作上下文的 system/user 位置是否进入 loss；assistant-only SFT 通常不应有这类目标 | 任务没有上下文位置时记“不适用” | 抽出泄漏 token，检查标签生成规则和模板边界 |
| PAD 泄漏 | 用 attention mask 或真实长度定位 padding，再检查对应 labels 是否仍进入损失；PAD/EOS 共用 ID 时不能只靠 token ID 判断 | batch 没有 padding 时记“不适用” | 对照 input IDs、attention mask 和 collator 输出 labels |
| 结束边界覆盖 | 对任务要求模型生成的边界，检查样本中是否存在、是否作为目标监督、线上生成器是否监听相同边界 | 任务不要求该边界时记“不适用” | 查训练目标、模板语义、stop ID/string 与解析规则 |
| 有效损失目标数 | 查看经过 shift 和忽略值规则后，真正送进损失函数的目标位置 | 目标数为零时不是零损失，而是无有效训练目标 | 阻断或隔离该样本/batch，核对 shift 是否重复 |
| 媒体映射符合性 | 按模型要求逐条比 placeholder 位置、媒体顺序、特征组和形状 | 没有媒体样本时记“不适用”；应该有媒体却未编码时记“失败/未知” | 从原始媒体开始重放模板、编码和截断路径 |

`labels` 中非 `-100` 的数量不一定等于最终参与 loss 的目标数；模型头可能再做 shift。不同类型的格式故障也不能简单合并成一个总分：模板角色错乱、PAD 泄漏和媒体顺序错误会产生不同后果，应该报告具体失败项与触发样本。

## 3.14 四个典型格式事故

| 现象 | 先看哪条证据 | 常见原因 | 修复后怎样确认 |
| --- | --- | --- | --- |
| SFT 后复述用户 | labels 中 system/user 位置以及 assistant 目标位置 | 上下文 token 被当作预测目标，或模板标记的生成区间不正确 | 重跑固定样本的 labels 审计，再比较复述率与答案任务表现 |
| 生成到最大长度 | 样本里的任务结束边界、该边界是否进入 loss、生成停止配置 | 结束目标被删/被 mask，或线上监听了错误 stop ID/string | 用同一 prompt 检查结束 token 是否生成、解析器是否正确停止 |
| JSON 合法但工具动作错 | schema 版本、工具名、参数类型/枚举、call ID 和权限结果 | 只检查能否 parse，没检查结构、业务条件或副作用边界 | 加入旧 schema、缺字段、非法值和越权样例做回归 |
| 模型像没看到图 | placeholder 到媒体索引、编码器特征和截断前后映射 | 媒体未加载、索引/顺序错、特征没拼入或占位与媒体被截断拆开 | 用多图顺序、缺图和长上下文样例追踪同一映射链 |

每种故障都先用最小复现支持或排除假设，再修改 collator、模板或 serving 配置。一次只改一层，并用相同输入比较修复前后中间证据和最终任务结果；不要靠增加最大生成长度、反复训练或更换模型掩盖协议问题。

## 3.15 一个 toy 格式审计示例

下面的 Python 示例使用 toy tokenizer 和明确声明的一对一媒体映射教学协议，不代表任何具体模型的内部实现。它故意构造模板不一致、错误 labels、截断丢结束标记和映射不一致，同时演示 assistant 目标位置、padding 位置和空分母边界。脚本检查同一序列位置上的 labels 与 mask，不模拟模型头部的 causal shift；实际系统还要按目标模型确认 logits 和 labels 如何对齐。压缩比只报告观测值，不使用统一的 token/字符阈值判断合格与否。

代码状态：**静态审阅，未运行**。

```python
import re
from typing import Dict, List, Optional, Tuple


SPECIAL_IDS = {
    "<pad>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<system>": 3,
    "<user>": 4,
    "<assistant>": 5,
    "<image>": 6,
    "<tool>": 7,
}
VOCAB = dict(SPECIAL_IDS)


def strict_int(value: object) -> bool:
    return type(value) is int


def safe_ratio(numerator: int, denominator: int) -> Optional[float]:
    if not strict_int(numerator) or not strict_int(denominator):
        raise ValueError("ratio arguments must be integers")
    if numerator < 0 or denominator < 0:
        raise ValueError("ratio arguments must be non-negative")
    if denominator == 0:
        if numerator == 0:
            return None
        raise ValueError("a positive numerator requires a non-zero denominator")
    if numerator > denominator:
        raise ValueError("numerator cannot exceed denominator")
    return round(numerator / denominator, 3)


def validate_special_ids(mapping: Dict[str, int]) -> None:
    if not mapping:
        raise ValueError("special token map must not be empty")
    values = list(mapping.values())
    if any(not strict_int(value) or value < 0 for value in values):
        raise ValueError("special token ids must be non-negative integers")
    # Aliased IDs such as PAD=EOS may be valid under a declared model contract.


def pieces(text: str) -> List[str]:
    return re.findall(r"<[^>]+>|[A-Za-z_]+|\d+|[\u4e00-\u9fff]|[^\s]", text.lower())


def token_id(piece: str) -> int:
    if piece not in VOCAB:
        VOCAB[piece] = 100 + len(VOCAB) - len(SPECIAL_IDS)
    return VOCAB[piece]


def encode(text: str) -> List[int]:
    return [token_id(piece) for piece in pieces(text)]


def render_train(messages: List[Dict[str, str]], add_eos: bool = True) -> List[Tuple[str, str]]:
    sequence: List[Tuple[str, str]] = [("<bos>", "control")]
    for message in messages:
        role = message["role"]
        tag = f"<{role}>"
        if tag not in SPECIAL_IDS:
            raise ValueError(f"unknown role: {role}")
        sequence.append((tag, "control"))
        for piece in pieces(message["content"]):
            sequence.append((piece, role))
        if role == "assistant" and add_eos:
            sequence.append(("<eos>", "assistant_eos"))
    return sequence


def render_infer_mismatch(messages: List[Dict[str, str]]) -> List[Tuple[str, str]]:
    sequence: List[Tuple[str, str]] = []
    for message in messages:
        sequence.append(("###", "control"))
        sequence.append((message["role"] + ":", "control"))
        for piece in pieces(message["content"]):
            sequence.append((piece, message["role"]))
    return sequence


def labels_assistant_only(sequence: List[Tuple[str, str]], padded_len: int) -> List[int]:
    if padded_len < len(sequence):
        raise ValueError("padded_len cannot be shorter than sequence")
    labels = [
        token_id(piece) if role in {"assistant", "assistant_eos"} else -100
        for piece, role in sequence
    ]
    labels.extend([-100] * (padded_len - len(labels)))
    return labels


def labels_all_tokens(sequence: List[Tuple[str, str]], padded_len: int) -> List[int]:
    if padded_len < len(sequence):
        raise ValueError("padded_len cannot be shorter than sequence")
    labels = [token_id(piece) for piece, _ in sequence]
    labels.extend([SPECIAL_IDS["<pad>"]] * (padded_len - len(labels)))
    return labels


def ratio_from_positions(labels: List[int], positions: List[int]) -> Optional[float]:
    numerator = sum(labels[index] != -100 for index in positions)
    return safe_ratio(numerator, len(positions))


validate_special_ids(SPECIAL_IDS)
messages = [
    {"role": "system", "content": "只回答助手内容"},
    {"role": "user", "content": "解释 Transformer"},
    {"role": "assistant", "content": "Transformer 是 注意力 和 MLP 组成"},
]

train_sequence = render_train(messages, add_eos=True)
infer_sequence = render_infer_mismatch(messages)
input_ids = [token_id(piece) for piece, _ in train_sequence]
padded_len = len(input_ids) + 4
attention_mask = [1] * len(input_ids) + [0] * (padded_len - len(input_ids))
input_ids.extend([SPECIAL_IDS["<pad>"]] * (padded_len - len(input_ids)))
correct_labels = labels_assistant_only(train_sequence, padded_len)
bad_labels = labels_all_tokens(train_sequence, padded_len)

# Demonstrate one collator behavior when PAD and EOS share an ID.
shared_pad_eos_id = 2
shared_ids = [shared_pad_eos_id, shared_pad_eos_id]  # real EOS, then padding
shared_attention_mask = [1, 0]
id_based_labels = [
    -100 if value == shared_pad_eos_id else value for value in shared_ids
]
position_based_labels = [
    value if visible else -100
    for value, visible in zip(shared_ids, shared_attention_mask)
]

prompt_positions = [
    index
    for index, (_, role) in enumerate(train_sequence)
    if role in {"system", "user", "control"}
]
assistant_positions = [
    index
    for index, (_, role) in enumerate(train_sequence)
    if role in {"assistant", "assistant_eos"}
]
pad_positions = [index for index, visible in enumerate(attention_mask) if visible == 0]

samples = {
    "en": "the quick brown fox explains attention",
    "zh": "中文客服需要覆盖错别字",
    "code": "def add(a, b): return a+b",
    "math": "L = - log p(y | x)",
}
token_counts = {name: len(encode(text)) for name, text in samples.items()}
code_point_counts = {name: len(text) for name, text in samples.items()}
utf8_byte_counts = {name: len(text.encode("utf-8")) for name, text in samples.items()}
tokens_per_code_point = {
    name: round(token_counts[name] / code_point_counts[name], 3)
    for name in samples
    if code_point_counts[name]
}
tokens_per_utf8_byte = {
    name: round(token_counts[name] / utf8_byte_counts[name], 3)
    for name in samples
    if utf8_byte_counts[name]
}

truncated = train_sequence[:18]
critical_missing = (
    not any(piece == "<assistant>" for piece, _ in truncated)
    or not any(piece == "<eos>" for piece, _ in truncated)
)
placeholder_count = pieces("<image> <image> 请比较两张图").count("<image>")
image_feature_count = 1

label_summary = {
    "seq_len": len(train_sequence),
    "padded_len": padded_len,
    "assistant_coverage": ratio_from_positions(correct_labels, assistant_positions),
    "prompt_loss_rate": ratio_from_positions(correct_labels, prompt_positions),
    "bad_prompt_loss_rate": ratio_from_positions(bad_labels, prompt_positions),
    "bad_pad_loss_rate": ratio_from_positions(bad_labels, pad_positions),
    "eos_label_ok": correct_labels[
        [piece for piece, _ in train_sequence].index("<eos>")
    ] == SPECIAL_IDS["<eos>"],
}

template_match = [piece for piece, _ in train_sequence] == [
    piece for piece, _ in infer_sequence
]
checks = {
    "special_ids_valid": all(
        strict_int(value) and value >= 0 for value in SPECIAL_IDS.values()
    ),
    "template_match": template_match,
    "assistant_mask_ok": (
        label_summary["assistant_coverage"] == 1.0
        and label_summary["prompt_loss_rate"] == 0.0
    ),
    "bad_mask_detected": (
        label_summary["bad_prompt_loss_rate"] is not None
        and label_summary["bad_prompt_loss_rate"] > 0.0
        and label_summary["bad_pad_loss_rate"] is not None
        and label_summary["bad_pad_loss_rate"] > 0.0
    ),
    "eos_supervised": label_summary["eos_label_ok"],
    "truncation_preserves_boundaries": not critical_missing,
    "media_alignment_under_toy_protocol": placeholder_count == image_feature_count,
    "shared_id_case_shows_id_mask_bug": id_based_labels[0] == -100,
    "position_mask_preserves_real_eos": position_based_labels[0] == shared_pad_eos_id,
}

print("special_ids=", SPECIAL_IDS)
print("token_counts=", token_counts)
print("tokens_per_code_point=", tokens_per_code_point)
print("tokens_per_utf8_byte=", tokens_per_utf8_byte)
print("input_ids_head=", input_ids[:12])
print("attention_mask=", attention_mask)
print("label_summary=", label_summary)
print(
    "shared_pad_eos=",
    {
        "id_based_labels": id_based_labels,
        "position_based_labels": position_based_labels,
    },
)
print("template_match=", template_match)
print("train_prefix=", " ".join(piece for piece, _ in train_sequence[:12]))
print("infer_prefix=", " ".join(piece for piece, _ in infer_sequence[:12]))
print("truncation=", {"max_len": 18, "critical_missing": critical_missing})
print(
    "multimodal=",
    {
        "declared_protocol": "one_placeholder_per_feature_group",
        "placeholders": placeholder_count,
        "image_features": image_feature_count,
    },
)
print("checks=", checks)
print("all_checks_pass=", all(checks.values()))

assert checks["special_ids_valid"]
assert checks["assistant_mask_ok"]
assert checks["bad_mask_detected"]
assert checks["eos_supervised"]
assert checks["template_match"] is False
assert checks["truncation_preserves_boundaries"] is False
assert checks["media_alignment_under_toy_protocol"] is False
assert safe_ratio(0, 0) is None

try:
    safe_ratio(1, 0)
except ValueError:
    pass
else:
    raise AssertionError("positive numerator with zero denominator is invalid")

empty_assistant = [("<bos>", "control"), ("<user>", "control"), ("hello", "user")]
empty_labels = labels_assistant_only(empty_assistant, len(empty_assistant))
assert ratio_from_positions(empty_labels, []) is None
```

示例中的 `all_checks_pass=False` 是有意的：它表达这个构造样本里模板不同、截断丢失 toy 协议规定的 EOS，且两处 placeholder 对应一组特征、不符合本例声明的一对一映射；这不是所有模型都应采用的媒体数量规则。同时，`assistant_mask_ok=True` 表示本例的 assistant 目标位置被保留，prompt 位置被忽略；共享 PAD/EOS ID 的小片段还展示按 token ID 相等处理可能屏蔽真实 EOS，而按 attention 位置处理可以保留它。这些断言只检查 toy 例子的预期状态，代码尚未运行；真实项目应按自己的协议保留失败样本、版本和修复动作，不因局部检查通过就把整条格式链路判为可用。

## 3.16 复盘和回归

格式事故的复盘需要保存“模型当时实际看到了什么”，而不是只写“模板错了”。一份可复现记录应包含：

```text
原始 messages
模板版本和渲染文本
tokenizer 版本、词表大小和 special token map
token ids 与 decode 结果
attention mask、labels 和 role spans
截断前后区间
模型和 checkpoint 版本
推理 stop 配置
工具或多模态 schema 版本
失败样本和修复后的对照输出
```

回归集至少覆盖：单轮、多轮、空消息、长上下文、只读回答、工具调用、工具结果、中文、代码、数学、多图、缺图、PAD 较多的 batch 和需要 EOS 的生成任务。每个样本都要声明哪些检查适用，避免把没有媒体的文本任务错误地计入媒体一致率，也避免把没有 assistant target 的输入误判为 mask 失败。

格式回归通过率只有在测试集非空且每条测试有明确判定时才有定义。没有测试记录不是全通过；没有实际媒体样本不是媒体一致率为 1；没有 assistant 监督位置不是 assistant 覆盖率为 0。保持 `unknown` 和 `not_applicable` 的区别，才能知道下一步是修代码、补测试还是调整任务定义。

## 3.17 资料与证据边界

本章的机制和工程方法参考以下资料。公开接口与论文结论用于指导检查，不替代目标 checkpoint、tokenizer 和 serving 路径上的实测：

- 子词算法与工具边界：Sennrich 等人的 [BPE 论文](https://arxiv.org/abs/1508.07909)、Kudo 与 Richardson 的 [SentencePiece 论文](https://arxiv.org/abs/1808.06226)，以及 [Transformers tokenizer 文档](https://huggingface.co/docs/transformers/main/tokenizer_summary)。论文中的词表和语言结果不自动适用于当前 tokenizer。
- Tokenizer 指标证据：[ACL 2026 研究](https://aclanthology.org/2026.findings-emnlp.96/)分析约 200 个、覆盖 9 种语言的模型；它不支持把某个内在 tokenizer 指标当作跨任务性能保证。
- 模板与训练字段：[Transformers v5.24.0 chat template 文档](https://huggingface.co/docs/transformers/v5.24.0/en/chat_templating)说明消息渲染和生成起点；[TRL v1.19.0 SFT 文档](https://huggingface.co/docs/trl/v1.19.0/en/sft_trainer)说明 conversational dataset 和 assistant-only loss 的配置边界，包括模板 generation 标记要求。
- Mask 和 shift 实现边界：[Transformers v5.24.0 collator](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/data/data_collator.py#L3403-L3410)展示了该固定版本按 `pad_token_id` 屏蔽 labels 的具体路径；同版 [GPT-2 模型头](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/models/gpt2/modeling_gpt2.py#L3474-L3484)展示了该模型头部的 label shift。它们是固定 revision 的实现例子，不代表所有 collator 或模型头。
- 工具调用与结构化输出：[OpenAI Function Calling](https://developers.openai.com/api/docs/guides/function-calling)和 [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)用于说明该 API 的公开 schema 边界；符合 schema 仍不等于业务动作安全。
- 多模态接口例子：[LLaVA](https://arxiv.org/abs/2304.08485)和 [BLIP-2](https://arxiv.org/abs/2301.12597)展示不同的视觉特征与语言模型连接设计，不能据此假定不同模型的 placeholder、feature 和 projector 兼容。
- UTF-8 计数口径：[RFC 3629](https://www.rfc-editor.org/rfc/rfc3629)规定 UTF-8 的字节编码边界；统计 token/字符时仍须明确“字符”指 Unicode 码点还是字节。

这些资料不能证明某份训练数据的 labels 正确、线上一定使用了相同模板，也不能从 API 成功响应推断模型内部如何处理隐藏状态。结论应来自固定样本、版本 manifest、token 序列、labels 和目标系统回归结果。

## 3.18 本章小结

Tokenizer 和格式不是训练前的琐碎准备，而是模型协议。special token 定义协议边界，chat template 决定角色序列，labels 和 loss mask 决定哪些位置构成学习目标，attention mask 决定输入可见性，causal shift 决定预测与目标怎样对齐，截断策略决定哪些信息留下，多模态映射和工具 schema 则约束媒体与结构化动作如何进入系统。

排查这类问题时，最有效的方法是从一条原始消息开始，逐层保存渲染文本、token ID、decode、role、attention mask、loss mask、labels、截断区间和推理配置。先证明训练目标与推理协议兼容，再讨论模型能力；用最小样本和边界断言定位问题，再扩展到真实数据。只有协议映射、标签目标和停止规则都符合任务合同，格式问题才会从“模型很怪”变成可定位、可修复、可回归的工程问题。

## 本章面试题

**Q1：Tokenizer 为什么是协议而不只是切词工具？**
回答要点：Tokenizer 决定 token ID、特殊 token、边界、序列长度和模型可接收的输入格式；训练、微调、推理和评估必须共享同一 tokenizer/版本与模板。换 tokenizer 或模板会改变模型看到的位置和统计模式，模型权重相同也可能行为不同。

**Q2：BOS、EOS、PAD 各自的责任是什么？**
回答要点：BOS 标记序列或样本起点，EOS 标记轮次/序列结束，PAD 只在批处理中补齐长度并应被 mask。它们由模板还是 tokenizer 添加必须核对，重复或缺失会改变边界、生成停止和 loss；检查渲染后的 token ID，而不是只看可读文本。

**Q3：为什么 Chat template 不能当普通 prompt 随意改？**
回答要点：模板决定角色标签、assistant 起点、工具调用语法、媒体 placeholder 和结束符，是模型训练和推理协议的一部分。训练用一套、线上一套会改变生成行为和停止边界；模板应版本化并和模型 checkpoint 一起发布。

**Q4：Assistant-only loss 的边界和 shift 为什么会出错？**
回答要点：Causal shift 后，目标 token 来自前一位输入；assistant 标签要落在模型实际生成的 assistant 区间，system/user/tool 和 prompt 部分应忽略。模板渲染、mask 位置或 ignore_index 配错会让模型在非目标位置学习，或 loss 分母不是实际监督 token 数；应打印对齐样本核对。

**Q5：截断为什么是任务策略而不是简单切尾？**
回答要点：截断会丢问题条件、系统约束、工具结果或 assistant 后半段，也可能在 token 边界破坏格式；应按任务保留优先级（系统约束、当前问题、关键证据、历史摘要）并记录截断率与丢失内容。对长文档可检索/分段，不能静默截掉关键字段。

**Q6：比较两个 tokenizer 应看什么指标？**
回答要点：同一批任务上比较 token 用量、截断率、上下文覆盖、格式合法率、延迟/成本和任务结果，并按语言、代码、数字和长文本切片。2026 年覆盖约 200 个模型、9 种语言的研究也没有发现单一内在指标能稳定预测下游表现，因此不能只看压缩率。

**Q7：中文、代码和数学的 token 预算有什么不同？**
回答要点：中文、英文、代码标点和数字的切分差异会让同样文本产生不同 token 数；代码缩进、标识符和长数字也可能被拆成多段。预算应按实际 tokenizer 统计，保留特殊 token 和模板开销，并检查截断对语法、数值和结构的影响。

**Q8：多模态 placeholder 与特征对齐要注意什么？**
回答要点：占位符必须在正确位置、数量与视觉特征 token 对齐，模板中的图像/音频边界要与模型期望一致；错误对齐会把媒体特征接到错误 token 或破坏轮次。应保存渲染序列、placeholder 位置、媒体版本和特征长度，并用单图/多图/多轮请求验证。

**Q9：Tokenizer/模板变更时 checkpoint 兼容性怎么验证？**
回答要点：加载成功只证明张量形状兼容，不证明模型熟悉新 tokenizer/模板。应在固定样本上比较 parse 率、assistant 起点、工具调用格式、生成停止、长度分布和任务指标；保存旧/新版本 manifest，必要时回滚或做适配训练。

**Q10：格式故障的最小复现和回归应怎么设计？**
回答要点：固定输入消息、模板、tokenizer、模型/版本、解码参数和截断配置，打印渲染文本与 token ID，定位 BOS/EOS/模板/mask 的差异；回归覆盖空消息、多轮、工具调用、长输入、多图和特殊字符。修复后重跑所有受影响格式切片。
