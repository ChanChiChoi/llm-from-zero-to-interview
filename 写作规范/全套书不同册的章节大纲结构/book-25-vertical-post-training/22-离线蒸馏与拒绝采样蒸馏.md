# 第二十二章：用教师输出和软目标压缩垂域行为

本章是当前工作地图，不是固定结构。围绕已选定的 Qwen2.5-3B-Instruct 教师与 Qwen2.5-0.5B-Instruct 学生，先分别跑通回答序列蒸馏、全词表 logit 蒸馏和教师拒绝采样蒸馏。教师生成样本只从已审批 train prompts 出发，并须人工准入；dev/holdout 保留原有人工目标。若模型/tokenizer 兼容、候选覆盖、显存或评估结果暴露新的工程问题，再拆分/合并小节或插入新章节。

## 22.1 先定蒸馏合同和实验对照

- 固定师生模型 ID、不可变 revision、tokenizer/chat template 和目标任务；对照裸学生、人工目标 SFT、教师答案序列蒸馏与 logit 蒸馏。
- 区分 response/sequence KD、逐 token soft-target KD、教师候选 rejection-SFT、章23 的 student on-policy/GKD。它们的教师输入、训练前缀、监督信号与成本不同。
- 写清教师质量不是 gold；数据来源仍需人工核验，tokenizer 相同也不能推出行为质量相同。

## 22.2 从审批后的 train prompts 生成教师示范

- 使用固定 revision 的 3B 教师，只读取 train 行的 prompt 部分，不能把该行 assistant 参考目标暴露给教师。
- 生成一条或多条教师候选，记录 seed、温度、top-p、token 上限、教师 revision、输入和候选 hash。
- 生成包明确标为 pending；按项目行为合同审核事实、流程、人设、拒答、注入处理及未知项；只有通过项可进入 train，dev/holdout 的人工目标原样保留。

## 22.3 运行 response/sequence KD

- 将审核后的教师回答转成既有 response-SFT 格式，训练学生；教师回答是示范来源，不是自动金标准。
- 对照相同学生的人工目标 SFT 与教师序列 KD，使用相同 dev/holdout prompts 和盲化 rubric，比较任务正确性、证据边界、安全、人设及遗忘。
- 展示生成、人工审核、train-only 导出、LoRA 训练、dev 自回归输出审核的完整命令和 artifact lineage。

## 22.4 运行全词表 logit 蒸馏

- 在固定的人审 prompt/response token 序列上运行教师和学生，对 assistant next-token 位置计算温度化 `KL(p_teacher || p_student)`；显式写出 causal shift、assistant-only mask、温度平方因子，以及与人工 hard-target CE 的混合权重。
- 在 preflight 对照 vocab-to-ID 映射、tokenizer backend、chat template 和每条 train/dev 样本 token IDs；不兼容即停止该全词表分支，保留失败报告并选择兼容师生模型。
- 报告全词表 logits/softmax 的显存下界、实际峰值、序列长度、batch、梯度累积、教师与学生计算成本；KL/CE 仅作为训练诊断，不代替行为评估。

## 22.5 用教师候选做 rejection-sampling distillation

- 复用第18章的候选打分、校准、排序、人工绝对审核和 train-only 导出门；候选生成者改为独立的 3B 教师，并在 lineage 中标 `candidate_role=teacher`。
- 和第18章 current-policy self-sampling 分清：教师来源模型、候选错误分布、选择器/人工审核以及学生起点都必须写入报告。
- 比较 K、拒绝率、候选重复、judge 分歧、审核后改写率、覆盖率和学生结果；judge 高分不自动成为训练标签。

## 22.6 比较结果并决定是否进入下一阶段

- 用相同固定数据和评估口径比较 base、人工 SFT、sequence KD、logit KD 与教师 rejection-SFT；同时记任务指标、行为 rubric、跨语言切片、通用能力回归、模型/adapter 大小、训练峰值和推理延迟。
- 归因教师遗漏、教师错误、温度/目标混合、tokenizer 不兼容、过滤偏差、学生容量不足、训练分布与生成分布差异；不因 student-teacher match 提升就晋级。
- 若当前 challenge family 不足以区分方法，先补充同项目、带独立攻关点并经过审核的 prompts；若序列蒸馏与 rejection 形成相同审核/错误模式，可按证据合并；若 logit 训练显存/对齐问题成为独立攻关线，可新拆节/章节。

## 与下一章的边界

本章对 teacher 在固定 prompt 或固定响应前缀上离线生成并蒸馏；第23章再让 student 用自己的策略采样状态，并在这些状态上接受 teacher token 分布反馈，处理 train/inference distribution mismatch 与 GKD 目标选择。
