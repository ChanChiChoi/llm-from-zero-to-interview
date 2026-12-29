# 第六章训练信号格式与数据边界：研究证据

## 2026-12-26 · 蒸馏时由谁生成前文

核对 [TRL 官方 GKD 源码](https://github.com/huggingface/trl/blob/main/trl/experimental/gkd/gkd_trainer.py)（main 下载文件 SHA-256 `91bf06a8ea198ba643d84eaa3bca1af0b3d161e9173384bbf1b335873a709ead`）。第 276–281 行对两组分数做温度缩放，353–354 行对齐下一词元预测，425–428 行按 `lmbda` 选择是否由学生生成。它支持区分谁生成轨迹、谁给分布反馈，不证明项目学生模型的学习效果。实际实现仍以运行时版本为准。

## 2026-12-26 · 两种监督范围

复核 [TRL 官方 SFT 文档源码](https://github.com/huggingface/trl/blob/main/docs/source/sft_trainer.md) 的 assistant_only_loss 与 completion_only_loss。前者依据助手消息区间，后者依据提示和补全的分界。项目 train_sft_raw_event.py 的同名 assistant_only 用前缀对齐和 -100 自行实现，只监督末尾补全。EncodedSFTDataset 按 labels[1:] 统计下一词位置，不是简单统计整个输入的非填充位置。

## 研究问题与范围

- **日期：** 2026-12-08。
- **问题：** 面向第25册客服流程项目，核实 SFT/CPT、偏好/奖励、prompt-only RL、Verifier/过程监督和蒸馏各自常见的数据形状；确认聊天模板、损失 mask 与 trainer 格式之间的依赖，以及哪些接口结论会随库版本变化。
- **检索：** 英文关键词包括 Hugging Face TRL dataset formats、SFTTrainer assistant-only loss、DPO dataset format、RewardTrainer preference format、GRPO prompt-only dataset、GKD prompt-completion、Transformers chat templates、causal language modeling dataset、RLHF practical walkthrough。来源以 Hugging Face 官方文档、固定方法教程和框架作者的工程说明为主。
- **适用边界：** 本记录用于支持“训练信号应按目标和 trainer 分别适配”的数据格式说明；不证明本项目任何候选标签已审核、不等于训练器运行验证，也不把动态文档中的当前参数名冻结为后续实验 API。

## 来源与支持范围

| 来源 | 本轮核对内容 | 支持的主张 | 不支持的结论 |
| --- | --- | --- | --- |
| [Transformers chat templates](https://huggingface.co/docs/transformers/main/chat_templating) | role/content 消息、模型专属模板、apply_chat_template、生成提示及训练预处理注意事项 | 聊天消息先表示为结构化消息，再依据具体模型模板渲染为控制 token；不同模型格式可能不同，重复添加特殊 token 有风险 | 某个模型在本项目目标数据上的训练效果；未锁版本时的永久模板 API |
| [TRL dataset formats](https://huggingface.co/docs/trl/en/dataset_formats) | language modeling、prompt-only、prompt-completion、preference、unpaired preference 示例与 trainer 类型索引 | SFT、偏好、prompt-only rollout 和蒸馏存在不同数据视图；显式 prompt/chosen/rejected 与单 completion/label 是不同格式 | 所有 TRL 版本接口完全一致；一个字段集合必然适用于所有 trainer |
| [TRL SFTTrainer](https://huggingface.co/docs/trl/main/sft_trainer) | prompt-completion 的 completion-only loss；assistant-only loss 与模板 generation markers 条件 | 训练字段形状和哪些 token 进入损失需要分别检查；assistant-only loss 依赖支持对应 mask 的聊天模板 | 当前模型模板已经支持 mask，或项目转换数据已运行成功 |
| [TRL DPOTrainer](https://huggingface.co/docs/trl/en/dpo_trainer) | preference 数据形状和显式 prompt 推荐 | DPO 使用同一 prompt 下的 chosen/rejected 候选；对话格式可经 chat template 处理 | 项目中的某个待审政策 reference 已构成 chosen/rejected 偏好 |
| [TRL RewardTrainer](https://huggingface.co/docs/trl/main/reward_trainer) | preference pair 格式、standard/conversational 形态与评分目标说明 | 奖励模型训练可使用偏好比较数据；数据格式应按具体 trainer 转换 | 偏好分数是绝对正确性，或一个奖励值能代表所有项目目标 |
| [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer) | prompt 样本、环境参数、reward functions 和环境 reward 的说明 | 在线策略生成可由 prompt 驱动，环境或 reward 函数可以从训练侧状态取得任务参数与奖励 | 本项目有可用 verifier、reward 或已审批动作策略 |
| [TRL GKDTrainer](https://huggingface.co/docs/trl/gkd_trainer) | GKD 的 on-policy 学生输出与教师反馈、on/off-policy 混合说明 | 仅保存教师答案文本与学生 on-policy/token-feedback 训练数据并非同一种信号 | 当前项目具有教师 logits、可用教师模型或已运行蒸馏实验 |
| [Transformers causal language modeling](https://huggingface.co/docs/transformers/en/tasks/language_modeling) | causal LM 数据准备、data collator 和训练示例 | CPT/DAPT 语料可按自回归语言建模数据处理；需明确输入文本和 causal labels | 任意项目文本都具有合法纳入语料的使用权限 |
| [Hugging Face: Illustrating RLHF](https://huggingface.co/blog/rlhf) | 面向工程的 prompt、模型采样、候选生成、人工排序和 reward-model 数据流程说明 | 可作理解偏好数据从候选生成到人工比较的实践讲解入口 | 所有公司均采用相同流程；本项目已完成任一人类偏好收集步骤 |

## 对章节写作的技术结论

1. TRL 文档按 trainer 区分语言建模、prompt-completion、显式偏好、未配对偏好和 prompt-only 输入。第六章将其归纳为训练信号层级，不把框架表格当成通用 schema 标准。
2. SFT conversational 数据和 completion-only 目标、assistant-only mask 是有关联但不同的选择。实际输出需先核对模型 tokenizer 的 chat template，再检查序列渲染与 labels mask。
3. DPO 与 RewardTrainer 可使用相似的候选比较内容，但训练器/版本的数据格式要求不应假定完全相同。项目内部应保留显式 prompt 和原始候选/评审记录，由各实验 adapter 转换。
4. GRPO prompt-only 是策略可见输入的一种数据视图；环境读取到的额外 task columns 属于训练执行上下文，不能因此把 verifier 参考值拼进策略 prompt。奖励正确性还取决于项目规则是否已审核。
5. GKD/Distillation 的实际数据形状随 trainer 变化；学生轨迹、教师生成文本与逐 token 分布需区别保存。框架文档更新较快，后续执行章节必须锁定实际安装版本并重新核接口。
6. 教程和框架文档只支持格式机制，不使本项目未审核的 challenge/reference 自动获得 train/eval eligibility。数据来源、目标语义和 family 隔离仍以项目合同为准。

## 未解决边界

- TRL main 文档可能要求从源码安装，latest stable 文档参数可能不同；本章只说明概念级格式，后续训练章节实施时需查实际选定版本。
- 项目当前无已审核的 preference dataset、reward label、prompt-only reward contract、PRM step labels、teacher outputs 或 logits。本研究不把这些写成已有数据资产。
- assistant-only masking 必须对选定 Qwen revision 的实际 template 和目标训练包运行后确认；当前没有 tokenizer 渲染结果。
- DAPT 候选材料须继续核对来源使用权与 train/dev 去重边界；模型卡或仓库 LICENSE 不能替代逐资产许可判断。
