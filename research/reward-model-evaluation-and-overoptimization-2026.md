# Reward Model 评估与过度优化：来源证据

检索日期：2026-10-29。

本记录只保存联网核验得到的知识点、来源版本和证据范围，不记录书籍修改过程、逐讲状态或工作交接。InstructGPT 与摘要反馈流程的来源范围另见 [`rlhf-preference-and-policy-optimization-2026.md`](rlhf-preference-and-policy-optimization-2026.md)。

## RewardBench 的数据覆盖与限制

- Lambert et al., “RewardBench: Evaluating Reward Models for Language Modeling,” [arXiv:2403.13787v2](https://arxiv.org/abs/2403.13787v2)，v2 于 2024-06-08 修订；论文 HTML：<https://arxiv.org/html/2403.13787>。
  - 实际阅读范围：摘要、§1 Introduction、§5.2 Limits of Current Reward Models、附录 A Limitations。
  - 来源支持：RewardBench 使用 prompt/chosen/rejected 样本，覆盖 chat、reasoning 和 safety；部分比较针对细微但可验证的错误（如 bug 或事实错误）。作者报告受测 reward models 在 refusal、reasoning 和 instruction following 等方面有不同表现。
  - 限制：作者指出，除特定子集外，chosen/rejected 样本主要通过半自动方式构造并人工复核；部分领域格式可能产生对人或模型的伪相关；benchmark 结果与下游训练效果的相关关系尚未解决；使用过 AlpacaEval 或 MT Bench 数据的模型可能存在污染风险。
  - 证据等级：source-backed（该版本评测集设计、受测类别及作者明确列出的限制）。
  - 适用边界：基准只能说明受测数据、模型和评分设置下的表现，不能单独证明 RM 对当前 policy rollout 的可靠性或下游训练收益。

## RewardBench v2 与统一比较接口

本节复核日期：2026-12-17。

- Lambert et al., “RewardBench 2: Evaluating Reward Models as Judges of LLM Responses,” [arXiv:2506.01937](https://arxiv.org/abs/2506.01937)，2025-06。
  - 实际阅读范围：摘要、benchmark 任务与数据设计说明、结果解释及限制相关章节。
  - 来源支持：论文提出以更具挑战性、主要来自未见 human prompts 的评估样本测试 reward models，并讨论 reward-model 指标与下游 best-of-N / RLHF 表现的关系。这里的相关性是论文在其模型、数据和实验设置中的报告，不是任意领域中的保证。
  - 适用边界：benchmark 分数不能代替客服项目的人工 preference、pointwise rubric、关键失败与候选来源审计；不能据其结果直接推断本项目 GRM 或标量 RM 的优劣。
  - 证据等级：source-backed（该论文提出的样本设计和其所报告的实验关系）。
- AllenAI, [RewardBench official repository](https://github.com/allenai/reward-bench)。
  - 实际阅读范围：仓库 README 的 inference、模型适配与数据格式说明。
  - 来源支持：官方实现提供统一推理流程和数据格式适配，以便在同一 benchmark 数据组织下运行不同类别的 reward models。
  - 适用边界：该统一接口是 benchmark 工程设计的实例，不证明不同训练标签或 rubric 可视为等价。本项目仍须核验 pair/candidate ID、文本 hash、family split 与各模型训练 lineage。
  - 证据等级：source-backed（官方仓库当前公开的工程接口说明）。

## 提示式 pairwise judge 的位置诊断与人工对照

本节复核日期：2026-12-17。

- Shi et al., “Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge,” [IJCNLP-AACL 2025](https://aclanthology.org/2025.ijcnlp-long.18/)。
  - 实际阅读范围：ACL Anthology 论文摘要与出版信息。
  - 来源支持：论文研究 pairwise/listwise judge 的位置偏差，报告该偏差会因 judge、任务和候选质量差距而不同。它支持在交换候选顺序后分别观察位置一致性和候选一致性；不能由两次顺序推理推断位置偏差已被消除。
  - 适用边界：来源为 MTBench/DevBench 等设定的探索性研究，不提供本项目 Qwen judge 的预期指标或阈值。
  - 证据等级：source-backed（论文摘要所述研究范围与主要结论）。
- Brocai and Becker, “Pair Difficulty Matters: Rethinking Pairwise LLM-as-a-Judge Evaluation and Consistency,” [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2676/)。
  - 实际阅读范围：ACL Anthology 论文摘要与出版信息。
  - 来源支持：作者在受控模拟和两个人工评分语料上报告，位置偏差、传递性与 pairwise agreement 等常用 proxy 与 gold 排名准确性的相关性较弱；并建议按排序差距分层，并尽量对照人工排序。
  - 适用边界：结论针对作者使用的 Bradley–Terry 排序几何、语料和评估设置；不表示位置一致性无用，也不提供本项目的置信区间或稳定阈值。
  - 证据等级：source-backed（论文摘要所述分析和实验结果）。
- 设计含义：同候选比较应把“是否作出稳定选择、选择覆盖率、与独立人工选择的一致性、交换顺序诊断”分别报告。稳定地重复同一个选择是可靠性诊断，不能取代与人工偏好结果的效度对照。

## Reward Model 过度优化的合成研究

- Gao, Schulman, and Hilton, “Scaling Laws for Reward Model Overoptimization,” [arXiv:2210.10760v1](https://arxiv.org/abs/2210.10760)，2022-10-19；论文 HTML：<https://arxiv.org/html/2210.10760>。
  - 实际阅读范围：摘要、§1、§2.1 Synthetic Data Setup、§3.2–3.6 与 KL penalty 相关结果。
  - 来源支持：论文用固定的 6B reward model 作为合成 gold 信号，为较小 proxy reward models 生成偏好标签，再通过 RL 或 best-of-n 优化 proxy。作者报告，在该合成设定中 gold reward 对优化强度可呈先升后降的关系；函数形式依优化方法变化，结果也受 reward model 参数量、数据集大小、policy 尺寸和 KL 系数影响。
  - 限制：gold RM 代替人类判断；方法、数据、模型和训练超参数均特定于论文。作者关于 KL penalty 的观察在其 RL 配置下未显示 gold-reward/KL frontier 有可测改善，并指出结果可能对超参数敏感。因此它支持监测 proxy 与 gold 指标的分离，不支持通用优化阈值，也不证明 KL 是普适修复办法。
  - 证据等级：source-backed（合成环境的方法和论文报告的曲线/条件）。
  - 适用边界：论文不能单独证明所有真实人类偏好任务都存在同形曲线；gold RM 不是独立人类评审。

## 生命周期

RewardBench v2 的评估类别和限制：active；Gao 等人的实验结论：historical（方法论示例，适用于理解代理优化风险，不能外推为当前模型排名）。跨任务的 RM 校准、policy rollout 泛化和 KL 风险仍须按具体数据、标注协议、模型及独立任务 verifier 核验。
