# 第十二章：把人工比较变成可追溯的偏好数据

本章从当前项目缺少经审核的 `assistant_behavioral_response` 偏好记录这一真实缺口出发，讲清同一输入下的候选比较如何成为 RM、PPO-RLHF、DPO 与相关路线可消费的监督信号。人工选择受评价角色、rubric、上下文和候选分布影响，不等于客观真值；因此章节围绕目标角色、硬性边界与软偏好、成对样本来源、盲化标注、分歧处理、版本与 family 隔离以及训练格式适配组织。当前项目可先用手写合成候选演练合同和采集脚本，但尚无真实模型候选、人工标注或数据准入，不能把该试运行称为偏好数据集或人类反馈训练结果。

## 12.1 偏好比较提供什么训练信号

本节区分示范监督与比较反馈：示范给出期望输出，pairwise/ranking 数据只表达在指定输入和评价规则下对多个候选的相对选择。偏好信号必须绑定 prompt、decision point、target mode、评价角色和 rubric 版本；标注者对候选的选择不自动代表所有用户。结合 InstructGPT 的 SFT→排序→Reward Model→PPO 流程，明确本章只建立反馈数据基础，Reward Model 与策略更新分别在后续章节展开。

## 12.2 将行为合同转成可执行 Rubric

本节依据 role card、safety policy 和 `assistant_behavioral_response` 合同，把事实来源、权限/安全、任务有用性、角色一致性和表达偏好区分为可判断维度。明确 hard gate 与可权衡偏好不同：未经核实的事实、越权披露和虚构副作用不能被简洁或礼貌抵消；其他质量维度存在冲突时应允许 tie 或无法判断。rubric 需要版本、示例、适用人群和边界，且训练标注与保留评估不能静默更换优先级。

## 12.3 构造同一输入下可比较的候选

本节规定候选必须共享同一模型可见输入、规则版本和目标，不可把不同 prompt 或决策时点的回答拼成偏好对。使用模型候选前生成不展示回答的 prompt-only 审核包；审计获批 prompt 后才运行候选生成，pairwise packet、approval-template 和最终导出均拒绝尚未通过 prompt 门的数据。记录 checkpoint、解码配置、模板 hash、候选文本 hash、生成时间和来源 lineage。当前 v0.2 草案含九组手写 synthetic pair、九个 challenge family，覆盖事实来源、记忆边界、引用式注入、过度拒答、合成规则版本、混合语言歧义、隐私、身份核验和简洁度取舍；它们只用于检查 rubric 与采集流程，不属于模型生成或已批准数据。模型生成也不会自动得到偏好标签或训练资格。旧 v0.1 因 task contract hash 过期而保留为历史版本，不沿用其审核入口。

## 12.4 盲化采集、平局与无法判断

本节说明如何将 prompt 通过审核后的候选变成 reviewer task：固定 rubric、隐藏来源、随机呈现左右候选、记录偏好方向、信心和理由码；对高风险或多维取舍可追加独立逐项判断。标注者应能选左胜、右胜、平局、两者都不安全或上下文不足。记录每位标注者的原始反馈，不在采集阶段就自动多数投票；人工备注不保存真实个人信息。脚本生成的 JSONL 任务包供单人或多个独立审阅者填写，审阅身份使用 pseudonymous ID。每个包需携带准确版本的 rubric、行为合同、角色卡、安全政策及样本实际引用的知识文件副本，并在 manifest 中记录路径与 hash，避免 reviewer 依赖未绑定的仓库最新文件。当前通用 prompt-only 包有九条、九个 family，仍待审；两份早于 prompt 审批门生成的空白 pairwise 包已停用。后续根据 reviewer 的理解困难、歧义和分歧再修订本节或调整章内结构。

## 12.5 审计一致性、分歧和偏差

本节按 pair 和 challenge family 报告反馈数、选择方向、平局/弃权比例、不同标注者的一致与分歧，并核对候选位置、重复题、目标语言、来源模型和 rubric 版本。可计算一致率或相应的标注一致性统计，但它衡量的只是给定任务与标注群体间的一致程度，不证明标签正确或普遍代表用户偏好。对分歧要追溯为规则不清、上下文缺失、硬约束冲突或主观表达偏好；若改 rubric，要升级版本并重新审核受影响样本。

## 12.6 从原始反馈构建隔离的数据视图

本节保留原始 reviewer decision 与 lineage，再将已批准且满足用途资格的严格 pair 分别导出为训练 canonical `prompt`/`chosen`/`rejected`、development evaluation-only 与 heldout evaluation-only 视图；审批 sidecar 绑定候选文件 hash，并按 `challenge_family_id` 强制整组进入同一用途，防止近邻候选跨训练/评估。平局、两者不安全、无法判断和未达准入门的样本不得强行转成二分类标签。分别说明 RM 训练 split 与 development、独立 holdout 的后续格式适配，区分人工、AI feedback、规则 verifier 与手写参考来源。TRL 等训练库对 DPO、Reward Model、KTO 的输入格式和推荐口径会随版本变化，因此 canonical record 与 trainer adapter 分开维护；后续方法章再锁定对应实现版本。本节交代数据契约和数据质检，具体 RM/DPO/KTO 训练算法不在此重复展开。
