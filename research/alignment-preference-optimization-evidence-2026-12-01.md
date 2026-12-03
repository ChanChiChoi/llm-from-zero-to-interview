# Alignment 与偏好优化论文证据（2026-12-01）

本记录仅汇总本次联网核对的论文事实、来源和证据边界，不记录逐章审阅状态。

| 来源 | 本次核对的内容 | 证据边界 |
| --- | --- | --- |
| [InstructGPT](https://arxiv.org/abs/2203.02155) | 论文描述示范数据、人工比较、reward model、PPO 的流程，并在其 API prompt 分布和人工评估中比较模型输出。 | 结论受论文模型、提示分布、标注员和评估协议限制；不能推广为所有任务下的模型大小排名或普遍价值对齐。 |
| [DPO](https://arxiv.org/abs/2305.18290) | 论文用偏好数据直接训练策略，基于其设定避免单独拟合 reward model 再做 RL 的两阶段流程；摘要报告指定任务实验。 | 仍依赖偏好数据、理论设定、参考模型与具体训练实现；论文结果不构成普遍算法排序。 |
| [A General Theoretical Paradigm to Understand Learning from Human Preferences](https://arxiv.org/abs/2310.12036) | 论文分析 RLHF 和 DPO 中的偏好学习近似，给出 PsiPO 框架及其 identity 特例。 | 理论分析与示例实验有各自假设；本章仅用它说明 IPO 类目标关注偏好差距与正则化，不作通用优越性结论。 |
| [KTO](https://arxiv.org/abs/2402.01306) | 论文提出用单样本 desirable / undesirable 二元反馈进行训练的目标，并报告 1B 至 30B 范围的实验。 | 论文结果依具体任务、模型和设置；实际用户日志的曝光偏差和标签含义不由该论文解决。 |
| [ORPO](https://arxiv.org/abs/2403.07691) | 论文提出不需额外 reference 模型的单阶段偏好优化目标，结合 SFT 与偏好信号，并报告特定模型和 benchmark 结果。 | 不应把“无额外 reference”推成总训练成本更低或在任意设置下更优。 |
| [SimPO](https://arxiv.org/abs/2405.14734) | 论文以回答序列平均 log-prob 构造隐式 reward，加入目标间隔并报告 reference-free 训练结果。 | 长度归一化与论文评测不能消除所有任务中的长度影响；需按本地任务分层复测。 |
| [Constitutional AI](https://arxiv.org/abs/2212.08073) | 摘要描述基于原则的批评和修订、监督训练以及 AI 偏好反馈流程。 | AI 反馈受原则覆盖、judge 可靠性和人类监督方式限制，不能直接等同于独立专家判断。 |
| [Explaining Length Bias in LLM-Based Preference Evaluations](https://arxiv.org/abs/2407.01085) | 作者分析受控设置下回答长度如何通过信息量影响偏好评估，并提出长度区间对齐方案。 | 结果是特定评估方法下的研究发现；不意味着每个 judge 都存在同样方向或大小的长度偏差。 |

本次只保留支撑第九章教学说明的主张。实验案例和数字均在正文中标记为教学构造；没有把论文表格结果改写成项目实测。

