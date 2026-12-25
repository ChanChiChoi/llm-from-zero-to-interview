# 第25册：assistant_behavioral_response SFT 分支证据记录

## 研究问题

核对自然语言 assistant-response SFT 与当前 raw-action-event SFT 的数据/模板边界，并为响应型训练代码确认 chat-template、assistant loss mask、生成评估和小模型 revision 的官方接口依据。

## 来源与证据

1. **Transformers Chat Templates 文档**，Hugging Face 官方文档，2026-12-09 查阅：[Chat templates](https://huggingface.co/docs/transformers/main/chat_templating)、[Text LLM chat template basics](https://huggingface.co/docs/transformers/main/en/chat_template_basics)。文档说明不同模型使用各自模板；`apply_chat_template(tokenize=True)` 会直接生成模型控制 token；推理 prompt 应按模型模板追加 assistant generation header；训练时通常不追加 generation prompt。实现据此分别编码 prompt 与完整 prompt/answer，检查 prompt token 必须是完整序列的严格前缀，并在 assistant-only 模式屏蔽前缀 loss。若前缀不匹配就报错，不猜 mask。
2. **TRL SFTTrainer 文档**，Hugging Face 官方文档，2026-12-09 查阅：[SFTTrainer](https://huggingface.co/docs/trl/sft_trainer)。`assistant_only_loss=True` 需 chat template 包含 `{% generation %}` 和 `{% endgeneration %}` 标记；prompt-completion 数据的 completion-only loss 是另一种数据接口。当前分支采用显式前缀 mask，不依赖 TRL 的 generation 标记，但仍需目标容器用实际 tokenizer 预检并核对 token 数。
3. **Transformers Generation 文档**，Hugging Face 官方文档，2026-12-09 查阅：[Generation API](https://huggingface.co/docs/transformers/main_classes/text_generation)。`num_beams=1`、`do_sample=False` 对应 greedy decoding。响应分支固定该参数生成开发/保留集候选，便于人工复核；它只固定解码方式，不代表行为评价。
4. **Qwen2.5-0.5B-Instruct 固定 revision**，Qwen 官方 Hugging Face 仓库：[固定模型 revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2)。本项目将它作为响应型 SFT 到 PPO 的同模型小型实验支线，便于沿用 PPO 分支所需的 policy base；这不是显存、兼容性或客服效果保证。
5. **PEFT v0.22.0 源码**，Hugging Face 官方仓库：[PeftModel gradient-checkpoint preparation](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/peft_model.py#L3432-L3467)。实现包含在 gradient checkpointing 场景下启用 embedding 输出梯度的准备逻辑。响应型 LoRA 训练入口在 gradient checkpointing 打开时显式调用基础模型 `enable_input_require_grads()`；是否与目标环境精确锁定的 Transformers/PEFT/模型组合兼容，仍需用户容器确认。

## 项目决策与边界

- 既有 `raw_action_event` SFT 训练 benchmark 动作名；偏好、RM、PPO 的目标是自然语言 `assistant_behavioral_response`。两种 target mode 分开准备、训练和评价，不得共享标签或分数。
- 现有 `b25-cust-ch-015` 至 `b25-cust-ch-026` 共 12 条响应型样本均为手写合成草案，覆盖六个 challenge family。`candidate_behavior_for_review` 只是待审提示，不是 approved target。只有独立 review file 对样本写明人工最终答案、项目行为约定已审、个人学习训练资格已开，并将整个 family 放入唯一 split 后，准备脚本才导出 train/dev/holdout。
- 三个 split 都必须非空且 family 隔离。样本少、family 少或答案质量不足时脚本失败；不得靠随机逐行拆分掩盖近邻泄漏。当前 review gates 仍关闭，所以没有可训练响应数据。
- `train_sft_behavioral_response.py` 默认模型为固定 revision 的 0.5B Instruct，支持 full/LoRA、dev 生成和冻结后的 holdout eval-only。它显式要求 prompt token 是 full conversation 的严格前缀、assistant end token 保留、超长样本不截断，并输出不含答案、模型来源和 family 的盲化预测；独立 rubric packet/audit 工具负责人工评分和隐藏 family 切片。运行报告不会将语言模型 loss 当作安全、政策正确率或晋级结论。
- 训练结果、合成 policy、角色卡或安全草案都不构成企业审批、部署资格、业务动作授权或真实客户数据结论；即使个人项目 reviewer 开训练门，也只用于学习链路演练。

## 未验证项

本次没有加载 tokenizer/model、安装依赖、导出任何数据、训练或运行 generation。Transformers 5.27.0、Qwen tokenizer 的 prefix 行为、V100 实际显存与生成结果均须在用户目标容器验证；合成 pilot 的样本量也不足以支持泛化结论。
