# 第十四章：用奖励驱动在线策略更新：PPO、RLOO 与 REINFORCE++

本章把已审核的项目请求送入策略模型重新采样，再用 Reward Model 或经过审核的可验证奖励更新模型。PPO、RLOO、REINFORCE++ 与 REINFORCE++-baseline 均已有相应数据入口或复用方式、代码和命令；REINFORCE++ 两支是单卡教学参考循环。所有分支的人工准入、目标容器实跑和项目行为评估仍待完成。方法不因目录位置而锁定：如果数据、实现或运行结果暴露出独立问题，可以继续拆分、合并或调整顺序。

本章把 PPO、RLOO、REINFORCE++ 放在一起，是因为它们都从 prompt-only 输入出发，在线生成新 completion，并用标量奖励形成策略梯度更新。它们与第十五、十六章从固定 chosen/rejected 或 desirable/undesirable 反馈离线更新的路线不同。这里的分类服务于项目实验组织，不意味着这些方法在所有定义或文献中构成单一算法家族。

## 14.1 从固定偏好对转向在线采样

沿第十二、十三章的偏好审核和 Reward Model，明确两条分支的输入差别：离线偏好优化消费已标注 completion；在线策略更新从 prompt 重新生成 completion，再用奖励打分。说明在线采样要回答什么项目问题，例如固定偏好数据是否覆盖目标行为、策略新输出是否出现新的错误，以及奖励是否能可靠捕获这些错误。用 PPO 原论文及 RLHF 实践材料解释这一分支的动机与限制，不把论文榜单结果写成客服质量保证。

## 14.2 检查策略、参考模型、奖励与价值模型

本节先建立各角色共同的兼容性门，再区分 PPO 的 critic 要求和 critic-free 分支的输入。不同策略分支尽量使用同一任务定义、奖励版本、策略初始化和 prompt 来源；任何差异都写入 run manifest。

### 14.2.1 对齐策略模型与项目任务

核对 policy 和 reference 的模型 ID/revision、tokenizer、chat template、assistant target mode、精度、设备及输入长度。项目 response policy、raw-action JSON policy 与通用 Instruct 起点代表不同目标，不能只因底座相同就视为可互换；未完成的项目 SFT 只能由明确标记的通用模型 pilot 暂代。

### 14.2.2 审核 Reward Model 或可验证奖励

奖励必须来自与当前任务匹配、版本和训练血缘可追溯的 Reward Model，或由人工审核过的可验证规则产生。核对 RM base、tokenizer、target mode、训练偏好 split、audit v0.3 的 challenge-family 隔离证据、人工来源文件一致性与准入凭证；共享 RL 准入校验要求 frozen-holdout/external 使用人类偏好评估，本地 frozen-holdout 必须含完整的 `evaluation_source_provenance`。PPO、RLOO 与 REINFORCE++ 的 admission v0.2 还要显式记载 RM 训练反馈来源和 audit 评估反馈来源，并由 runner 对照 manifest/audit 校验。development 只用于选型；只有 frozen-holdout/external 可作为晋级审计，且未经审计的 RM、手写 pilot、与 train/validation family 重叠的 holdout prompt 不能进入可晋级的策略更新。程序只能核实已登记的分组 ID 和提交文件之间的一致性，人工仍须确保 holdout 在选型期间保持封存。

### 14.2.3 区分 critic 与 critic-free 依赖

PPO 需要 value/critic 支持 advantage 估计，需核对 value 初始化、训练对象、目标与日志；RLOO、REINFORCE++ 和 baseline 变体不训练 PPO 式 critic，但仍需奖励、policy/reference log-prob、KL 约束实现和可追溯的 rollout。章节正文要把共享组件和算法专属组件分开说明。

## 14.3 建立隔离的 prompt-only rollout 与奖励合同

只从获准的训练 prompt 池采样，不把 chosen、rejected、dev 或 holdout completion 当作策略输入。固定 prompt 家族、模板 hash、生成预算、每个 prompt 的采样数、停止条件、Reward Model 或 verifier 版本和评分范围。对奖励信号做抽样人工审计，检查它是否奖励冗长、空洞安抚、无根据承诺、过度拒绝或格式投机；奖励器本身若尚未通过准入，只能进行不可晋级的流程演练。

### 14.3.1 为多教师蒸馏保留领域训练池

说明可用 `--challenge-families` 从获准 preference train split 生成一个或多个领域的 prompt-only pool。为每个后续 RL teacher 保留独立 prompt pool、family 清单与 PPO run 目录；SFT adapter、底座 revision 和 Reward Model 起点应按后续 MOPD 方案固定。保存 prompt/source hash 与 teacher lineage，说明 family 声明只支持路由和血缘核对，不等于已验证教师能力。章节组织及是否需要扩成单独流程，随 PPO 运行和第23章 distillation 结果调整。

## 14.4 PPO：保留 critic 与 GAE 的更新路线

本节围绕 PPO 更新环中“奖励如何变成受限策略更新”组织内容，分别解释奖励 shaping、critic/GAE 与 clipped optimization，再落到日志和项目错误检查。

### 14.4.1 参考策略 KL 与奖励 shaping

从 RM 序列分数出发，说明 KL 惩罚或 shaping 怎样约束 policy 偏离 reference，以及 KL estimator、系数和目标值如何改变有效奖励。区分训练时 KL 控制与训练后人工评估；RM 分数增加但人工偏好下降时，优先检查奖励与 KL 的共同作用，而非直接调大更新步数。

### 14.4.2 Value/critic、GAE 与回报

梳理 value 对 token 级状态价值的估计、终止奖励回传、GAE advantage 和 return target 的关系。核对 critic 的输入/输出、冻结或训练范围、value loss 与梯度；低资源配置如冻结 backbone、只训练 score head 要作为待验证方案单独记录。

### 14.4.3 Clipped policy 更新与资源配置

解释 importance ratio、clip range、PPO epoch、minibatch、学习率、梯度累积和 response 长度怎样共同控制更新幅度、样本复用与显存。以一次实际 batch 追踪 policy loss 与 value loss，标明计算对象和日志来源，不以参数表代替执行过程。

### 14.4.4 从运行日志发现策略退化

读取 reward、KL、approx-KL、clip fraction、policy/value loss、梯度范数、EOS 比例、生成长度与空回答计数，并关联人工 rubric、过度拒绝和通用能力回归。判断 reward 上升而人工质量下降、KL 突增或 value loss 发散等情况是否要求停止。

## 14.5 锁定版本并跑通 PPO 短实验

本节把固定实现转成用户可在目标容器执行的分阶段交付，强调先核 API 和依赖，再运行最小 rollout，最后才启动训练。

### 14.5.1 单独锁定旧版 PPO 环境

当前 PPO 代码锚点为 TRL v1.9.0 的 experimental PPO API；它与第十三章 Reward Model 的 TRL 1.19.0 环境分开锁定。记录 Python、PyTorch、Transformers、TRL、PEFT 与 CUDA 依赖组合，并逐项核对 PPOTrainer、PPOConfig、模型包装和 PEFT reference 行为；换版本时不能沿用旧命令假设。

### 14.5.2 按阶段验证目标容器

提供环境探针、模型/adapter/tokenizer 兼容预检、空更新或小样本 rollout、极短训练的递进命令。检查数据输入、eval dataloader 构造、模板生成和单卡可见性；每阶段失败时保留错误日志，避免把导入成功写成 PPO 已跑通。

### 14.5.3 固定产物和低资源实验边界

保存依赖锁、命令、配置、prompt pool manifest、模型与 tokenizer hash、日志、checkpoint、峰值显存和运行时间。为第23章多教师蒸馏保留共同 SFT adapter/checkpoint hash、来源 run report hash、每个 teacher 的训练 family IDs 及最终 artifact inventory。value backbone 冻结、只训练 score head是低资源候选，必须由用户实跑验证，不能预先写成适配 V100 或可晋级。

## 14.6 RLOO：按同一 prompt 的其他样本构造 leave-one-out baseline

本节从无 critic 的策略梯度角度解释 RLOO，并把 baseline 数学、组内采样和实际资源代价连起来。

### 14.6.1 Leave-one-out baseline 怎样形成 advantage

对同一 prompt 采样多个 completion 并分别打分；对其中一个 completion，以同组其他样本的平均奖励作为 baseline，再用自身奖励减去 baseline 得到 advantage。解释组大小、奖励相同导致的零信号、采样方差和偏差边界，不能把这个 leave-one-out 公式写成任意 group mean。

### 14.6.2 Prompt-only 数据和在线生成合同

TRL v1.19.0 将 RLOOTrainer 输入列为 prompt-only。明确训练 prompt 的来源与 split，固定每个 prompt 的生成数、采样温度、最大长度、停止条件、奖励函数和 reference log-prob；训练数据本身没有 chosen/rejected 也不表示它是离线 DPO 数据。

### 14.6.3 短跑日志与 PPO 对照

记录组大小、奖励均值/方差、advantage 分布、KL、响应长度、生成吞吐、峰值显存和人工质量。与 PPO 的 value/critic 训练成本、样本复用和质量变化并列检查；单卡兼容性要按固定 Trainer 源码和目标容器验证后再写启动结论。

## 14.7 REINFORCE++ 与 REINFORCE++-baseline：比较全局归一化和组采样

两种变体都要有独立运行记录，避免把 REINFORCE++、其 baseline 版本与 RLOO 的组内统计写成同一个算法。

### 14.7.1 REINFORCE++ 的全局 advantage normalization

解释单 prompt 单 completion 的 k1 KL reward shaping、reward-to-go 与全局有效 token normalization；对照论文表达和参考实现的归一化分母，记录低方差、异常长 completion 与 batch 小造成的风险。用一个短 token 轨迹把 RM 终止分数、逐 token KL、mask、反向累计和全局统计对应起来。

### 14.7.2 REINFORCE++-baseline 的组采样分支

单独描述多 completion prompt group、group mean subtraction、全局归一化与 k2 KL loss；用数值例子区分“减含自身的组均值”和 RLOO leave-one-out。明确固定 completion 预算与固定 prompt 覆盖会形成不同成本对照，不能将两种采样协议写成同等预算。

### 14.7.3 固定实现版本并判断单卡可迁移性

采用 Transformers/PEFT/PyTorch 单卡参考循环分别运行两个方法；逐项固定 base/SFT 起点、reference policy、RM、prompt pool、优化 epoch、LoRA、依赖和人工准入。当前脚本按 prompt 逐条生成，并按真实 prompt 长度计算 token log-prob，优先保证采样与 token 对齐清楚；吞吐和显存仍须实测。脚本记录 reward、组内差异、global advantage statistics、k1/k2 KL、clip、长度、资源与 artifact lineage。标明它不是 OpenRLHF Ray/vLLM 分布式复现；真实依赖、显存和行为仍待目标容器验证。

## 14.8 建立可比较但不强行等同的实验协议

本节共享任务合同和盲评口径，同时显式保留各算法的采样、模型和计算差异。

### 14.8.1 固定共同比较条件

冻结策略初始化、训练 prompt 家族、奖励版本、独立人工 holdout、chat template、最大生成预算和人工 rubric。若某算法无法使用相同 reward/reference 或 group size，记录具体差异，不通过静默变更数据来追求表面公平。

### 14.8.2 比较模型行为、回归与成本

在相同 holdout 输入上盲评正确性、帮助性、安全、过度拒绝、角色一致性、格式、长度与知识回归。报告 RM 自评分与人工判断的一致/分歧、样本量和切片；另记 critic/value、reference、prompt group、显存、训练耗时和生成 token 成本，不能把 RM 自评分当唯一终评。

## 14.9 诊断、停止、回滚与迭代

本节把运行信号归入奖励质量、策略稳定、任务行为和资源兼容四类，并规定如何形成可复核的下一轮实验。

### 14.9.1 从异常信号定位故障类别

逐项归因 RM 分数上升但人工评价下降、KL 突增、奖励投机、空回答、截断、格式漂移、过度拒绝、优势方差失控、通用能力回退和 OOM。区分数据错误、奖励器偏差、模板/实现 bug、更新过强和设备不足，避免把所有失败都归结为学习率。

### 14.9.2 保留失败证据并开展一次定向改进

每轮只改变一个主要因素，保留配置、数据/model hash、软件版本、日志、失败样例索引、资源峰值和人工审核结果。遇到可复现退化就停止、回滚并归档；下一轮要针对已经定位的问题补奖励审核、样本覆盖或实现修复。

## 14.10 形成阶段结论并决定下一步

分别给 PPO、RLOO、REINFORCE++ 和 REINFORCE++-baseline 记录已实践证据、晋级/淘汰/受阻状态与原因。结果可以不进入后续 checkpoint，但每项方法仍要真实完成数据准备、运行、评价、问题分析和一次改进尝试。下一阶段是否继续 DPO 变体、RLAIF 或安全样本更新，按这些运行结果和新问题决定；本章和后续目录继续保持可修订。

## 本章研究边界

- PPO 与 RLHF 机制按 [PPO 原论文](https://arxiv.org/abs/1707.06347)、[InstructGPT 论文](https://cdn.openai.com/papers/Training_language_models_to_follow_instructions_with_human_feedback.pdf) 和 [TRL v1.9.0 PPO 文档](https://huggingface.co/docs/trl/v1.9.0/en/ppo_trainer)核查；当前章内 PPO 脚本仍需用户目标容器运行。
- RLOO 的动机、REINFORCE-style 在线更新和 TRL prompt-only 数据契约分别见 [RLOO 论文](https://aclanthology.org/2024.acl-long.662/)、[TRL v1.19.0 RLOO 文档](https://huggingface.co/docs/trl/v1.19.0/rloo_trainer)与[数据格式表](https://huggingface.co/docs/trl/v1.19.0/dataset_formats)。
- REINFORCE++ 两个变体的定义依据[原论文 v9](https://arxiv.org/abs/2501.03262)；当前 OpenRLHF estimator 名称依据[0.10.2 训练指南](https://openrlhf.readthedocs.io/en/latest/agent_training.html)。论文和工具文档都不证明该实现已经在本项目目标机器运行。
- 本章不预设哪种在线方法更好。项目结论必须来自同一任务合同下的真实运行、隔离评估和错误复盘。
