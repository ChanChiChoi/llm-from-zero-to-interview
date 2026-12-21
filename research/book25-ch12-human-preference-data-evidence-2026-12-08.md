# 第十二章：人工偏好数据收集与审计证据

## 研究范围

- **检索日期：** 2026-12-08。
- **问题：** 怎样把同一客服流程输入下的候选输出转成可追溯、可审计的人工偏好记录，并保留分歧、平局、安全边界和方法适配差异。
- **适用边界：** 研究支持偏好样本设计、人工标注流程和后续方法接口；不证明本地草案已获业务批准，也不提供客服策略或训练效果结果。

## 方法与数据采集来源

### OpenAI：InstructGPT 人类反馈训练

[Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) 将标注者示范 SFT 与模型输出排序区分为两个信号：先用示范训练监督策略，再对同一 prompt 的模型输出收集人工比较、训练 reward model，并用 PPO 更新策略。论文说明标注者接受筛选与 onboarding，并使用具体任务说明；在其数据中，标注者彼此只在约 73% 的比较上保持一致。这个数字只属于该研究的任务和人群，不能作为本项目应达到的合格阈值。

论文展示的比较界面先逐条对输出评分和标注元数据，再按同一 prompt 排序，并鼓励质量相近时选择 tie；其 reward-model 训练会丢弃 ties。训练标注和最终评估采用的优先级并不相同：训练阶段较偏帮助性，最终评价强调真实性与无害性；论文也讨论良性请求可能被过度拒绝。支持本项目把 rubric、目标人群、标注阶段和决策规则做版本化，并把 tie/无法判断保留为不同状态，而不是强迫每对样本产生 chosen/rejected。

论文还明确指出，模型对齐到的是研究者设计的说明及其选定标注者表达的偏好，并不等于抽象、普遍的“人类价值”。本项目的人工记录因此必须注明受托角色和 rubric 版本；不能泛称“人类共识”。

### Anthropic：帮助性/无害性偏好与奖励模型的局限

[Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback](https://arxiv.org/abs/2204.05862) 说明其偏好模型和 RL 策略会通过新增人工反馈迭代更新；研究也检查偏好模型在不同输出分布上的鲁棒性。论文报告了奖励模型分数和真实人类偏好不总是一致、比较关系未必能完全压成单一传递排序，以及过度优化某个目标可能让帮助性或无害性落后等问题。

这些观察支持本项目保留独立人工留出比较、报告多维 rubric 与拒答/良性邻接结果，不把 reward-model 分数当作人类偏好的替代真值。该论文模型、规模和标注流程与本项目不同，其定量结果不可直接移植。

## 训练数据格式与实现接口

- Hugging Face TRL 的[数据格式文档](https://huggingface.co/docs/trl/dataset_formats)将 pairwise preference 描述为共享同一 prompt 的 `prompt`、`chosen`、`rejected`，并建议尽量明确保存 prompt；它同时区分只有单条 completion 与标签的 unpaired preference。文档列出的 DPO、KTO、RewardTrainer 等消费格式不同，因此不能把一个 JSON schema 不加转换地声称兼容所有算法。
- 当前 [RewardTrainer 文档](https://huggingface.co/docs/trl/main/reward_trainer)说明其可接受显式或隐式 prompt 的 preference 数据以及标准文本/对话式格式；[DPOTrainer 0.21.0 文档](https://huggingface.co/docs/trl/v0.21.0/dpo_trainer)推荐显式 prompt。TRL 文档和接口会随版本变化；此处只记录 2026-12-08 的文档状态。第十三至十六章锁定具体依赖时仍须核对目标版本，并从项目 canonical record 生成相应适配视图。

## 对本项目的设计含义

1. 一个偏好标签只回答某一 prompt、rubric 和受托评价角色下的比较结果；不是脱离条件的绝对质量真值。
2. 安全、未授权事实和副作用边界作为不可被风格分数抵消的硬约束；两项都违规、上下文不足或没有实质差别时，不应伪造 winner。
3. 训练候选应来自明确记录来源和生成配置的模型输出；手写合成候选只能先演练 rubric 与采集流程，不能标成模型输出，也不能宣称已经采集人类偏好。
4. 保留每位标注者的原始决定、平局、信心、原因与分歧；一致率是数据诊断而不是标签正确性的证明。
5. 将候选 prompt 的 family 与源知识/规则版本纳入 lineage，避免同一 challenge family 同时进入偏好训练和保留评估。

## 未解决事项

- 当前个人项目没有外部标注者、获批生产政策或经训练模型生成的候选输出；本研究不替它们补齐。
- 本地草案选择的 1–3 信心档、最少独立标注人数、硬约束优先顺序和是否允许训练，都是项目治理选择，尚待使用者审核；不是来源论文要求。
- 偏好收集训练接口需等 RM、DPO、KTO 等章节确定具体依赖版本后再固定。

## 候选生成 API 补充（2026-12-09）

Hugging Face Transformers 的 [v5.21.0 chat template 文档](https://huggingface.co/docs/transformers/v5.21.0/chat_templating)与[Tokenizer API](https://huggingface.co/docs/transformers/v5.21.0/main_classes/tokenizer#transformers.PreTrainedTokenizerBase.apply_chat_template)说明 apply_chat_template 可按 tokenizer 保存的模板将消息列表转换为 token IDs；add_generation_prompt=True 可在模板支持时追加 assistant 回复起始前缀，return_tensors/return_dict 控制返回形式。前缀的具体 token 内容依赖具体模型模板。项目候选生成脚本按模型 tokenizer 处理消息，并记录模板 hash、模型/tokenizer revision、采样参数、逐候选 seed、软件版本和候选文本 hash。此接口说明不代表 Qwen checkpoint、Transformers 5.27.0 与用户容器兼容性已经验证。
