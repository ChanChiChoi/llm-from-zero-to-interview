# 第十九册第三章：Tokenizer、模板与训练格式的证据记录（2026-12-04）

## 研究范围

本轮围绕章节里的序列协议、token 统计、chat template、assistant-only loss、PAD/EOS 标签处理、causal shift、多模态映射和结构化输出边界核验公开证据。以下资料用于界定公开接口或固定版本实现；具体 checkpoint 与线上数据仍须按本项目 manifest 和样本轨迹验证。

## 核验结果

| 主张 | 证据与支持范围 | 边界 |
| --- | --- | --- |
| Chat model 仍按 token 序列运行；不同模型可有不同 chat format；模板可添加 assistant 起始提示；模板已经含 special token 时，再做普通 tokenizer 编码可能重复添加 | [Transformers v5.24.0 chat templates](https://huggingface.co/docs/transformers/v5.24.0/en/chat_templating)，重点核对消息渲染、`add_generation_prompt` 和重复 special token 说明 | 具体 role token、结束边界与模板行为以目标模型文件为准；v5.24.0 是本轮核验的固定文档版本，文档页面提示之后已有 v5.25.0 |
| `assistant_only_loss=True` 需要模板提供 generation span 标记；TRL 对部分已知模板提供适配；prompt-completion 与 conversational 数据入口并不完全相同 | [TRL v1.19.0 SFT Trainer](https://huggingface.co/docs/trl/v1.19.0/en/sft_trainer)，核对 assistant-only loss 段落及 `{% generation %}` / `{% endgeneration %}` 条件 | 设置项本身不证明每条样本的 labels 正确；须导出目标样本的 labels 做审计 |
| `DataCollatorForLanguageModeling(mlm=False)` 在固定实现路径中按 `pad_token_id` 相等关系把对应 labels 置为 `-100` | [Transformers v5.24.0 collator 源码](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/data/data_collator.py#L3403-L3410) | 这是该 collator 与版本的行为，不代表其他 collator；若 PAD 与 EOS 共 ID，按 ID 屏蔽可能误伤真实 EOS，实际结果要看输入 padding 位置及标签构造方式 |
| GPT-2 模型头在该固定实现中将前一位置 logits 与后一位置 labels 对齐后计算 causal language-model loss | [Transformers v5.24.0 GPT-2 源码](https://github.com/huggingface/transformers/blob/v5.24.0/src/transformers/models/gpt2/modeling_gpt2.py#L3474-L3484) | 只说明 GPT-2 该版本实现；不能外推到所有模型或训练器，排查须查项目实际 loss 路径 |
| 单一 tokenizer 内在指标不能稳定预测所有评估范围内的下游模型表现 | [ACL Anthology 2026 Findings 论文](https://aclanthology.org/2026.findings-emnlp.96/)：摘要报告约 200 个、覆盖 9 种语言的模型，并在模型家族、任务和语言范围中未发现能稳定预测的单一指标 | 该结果不证明 tokenizer 设计无关紧要；只约束“用单一内在分数代替目标任务评估”的主张 |
| 多模态模型可以采用不同的视觉特征连接路径 | [LLaVA](https://arxiv.org/abs/2304.08485)描述视觉编码器与语言模型连接；[BLIP-2](https://arxiv.org/abs/2301.12597)描述用 Querying Transformer 桥接冻结图像编码器与语言模型 | 两个架构例子足以反驳统一的一标记一特征计数假设，但不定义其他模型的 placeholder/feature 契约 |
| 统计 token/字符时必须明确字符口径；UTF-8 字节数不等于 Unicode 码点数 | [RFC 3629](https://www.rfc-editor.org/rfc/rfc3629)定义 UTF-8 编码结构 | 本章的业务 token 样本仍应由对应 tokenizer 实测；字符数不能替代 token 数 |
| API schema 约束与业务授权不是同一检查；拒绝和未完成输出需由调用方识别处理 | [OpenAI Function Calling](https://developers.openai.com/api/docs/guides/function-calling)说明 function tool 的 JSON Schema 参数；[Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)提供拒绝和 incomplete response 处理示例 | “仍需应用检查 schema 以外的业务规则和权限”是工程推论：schema 有限地约束字段结构，不能独自证明动作有权限或符合业务状态 |

## 对正文讲解的影响

- 用单条订单问答样本串起消息、模板、token ID、labels、截断和线上停止配置，避免先用符号定义整条管线。
- 用位置表展示上下文与目标的区别；保留必要的 causal shift 概念，但先讲哪一个位置预测下一个 token。
- 用固定版本源码解释实现细节，并显式写出版本与模型边界。
- 把 token 比率和格式覆盖检查转为人工可核的样本数、位置、边界和失败动作；空集合区分“不适用”和“未知”。
- 1,000 字符/1,400 token 与 1,000 字符/1,700 token 是正文中的**教学假设值**，不是研究或生产实测数据。

