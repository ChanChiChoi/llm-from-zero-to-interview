# 论文贡献判断：本轮核验的来源证据

检索日期：2026-12-01

## 研究范围

核验论文贡献评价中原创性、重要性、正确性、证据、适用范围、数据/评测贡献和实践价值的关系。重点区分通用阅读框架与特定会议、赛道的审稿标准，并使用 FlashAttention、LoRA 和 DPO 原论文检查方法、系统和训练论文的事实边界。

## 来源与支持范围

| 来源 | 核验位置 | 可支持的判断 | 边界 |
| --- | --- | --- | --- |
| [NeurIPS 2026 Reviewer Guidelines](https://neurips.cc/Conferences/2026/ReviewerGuidelines) | General、Theory、Use-Inspired、Negative Results | 2026 主会以质量、清晰度、重要性和原创性等维度组织审稿；不同贡献类型下解释标准不同。官方明确指出原创性不要求每篇工作都提出完全新方法，评估既有方法、展示新洞见或效率改进也可能有价值。 | 这是 NeurIPS 2026 当届审稿指南，不是所有会议/年份的统一评分公式，也不能代替对论文事实的核对。 |
| [NeurIPS 2026 Evaluations & Datasets Reviewer Guidelines](https://neurips.cc/Conferences/2026/EvaluationsDatasetsReviewerGuidelines) | Datasets and Data Resources、Benchmark Design and Benchmark Analysis、Evaluation Methodology and Metrics | 数据集贡献要说明其评估用途、支持哪些 claim、依赖什么假设和有哪些限制；benchmark 的原创性可以来自任务设计、评估设置或揭示已有基准属性，不要求必须超过 baseline。可执行工具、数据集与分析论文的代码和元数据要求也不同。 | 要求仅适用于该年该赛道；不能推广为所有研究投稿的强制政策。 |
| [ICLR 2026 Reviewer Guide](https://iclr.cc/Conferences/2026/ReviewerGuide) | Contribution / significance 提示 | ICLR 2026 指南将重要性描述为对社区提供新颖、相关、具影响力知识，不要求一定达到 SOTA。 | 同样是特定会期的审稿指引，不是所有工程项目的采纳准则。 |
| Tri Dao 等，[FlashAttention 原论文 v2](https://arxiv.org/html/2205.14135) | 摘要、Theorem 1、实验、Limitations | 主方法以分块和在线统计减少 HBM 读写，计算标准稠密 attention 的数学结果；论文给出的 FLOPs 仍为二次阶，额外内存为线性阶。BERT-large 结果绑定相同初始化、72.0% MLM 目标、8 张 A100、平均 10 次运行；attention benchmark 绑定一张 A100 40 GB、dropout 和 padding mask。作者还指出逐种 attention 写 CUDA kernel 有工程成本，可能不跨 GPU 架构迁移。 | 理论结论属于论文分析假设；实测收益只覆盖报告的模型、输入和测量协议。表中“±”不能仅凭显示推定为标准差或置信区间。 |
| Edward Hu 等，[LoRA 原论文 v2](https://arxiv.org/html/2106.09685v2) | 摘要、Method、Experiments、Rank ablations | LoRA 冻结预训练权重并训练低秩更新矩阵；论文分别报告 trainable parameters、GPU memory、质量、throughput 与 adapter latency，且包含 rank 和目标层等实验。 | 结果受论文的模型、任务、rank、训练配方和硬件限制；可训练参数数量减少不能直接推成任意部署中的显存同比下降或质量等价。 |
| Rafael Rafailov 等，[Direct Preference Optimization 原论文 v3](https://arxiv.org/html/2305.18290v3) | 摘要、method、experiments、appendix | DPO 将偏好优化写成基于 chosen/rejected pair 和 reference policy 的直接训练目标；实验覆盖论文指定的情感控制、摘要和单轮对话设置，并讨论 GPT-4 判断与人工评估。 | 这不支持所有偏好数据、任务或训练器上普遍优于 PPO 的结论；需单独核对偏好分布、模型、评估器和实现细节。 |
| Pineau 等，[Improving Reproducibility in Machine Learning Research](https://jmlr.org/papers/v22/20-303.html) | 摘要与 2021 JMLR 论文元数据 | 该文汇报了 NeurIPS 2019 可复现性计划的代码提交政策、复现挑战与 checklist 等组成部分，说明报告透明度和复现材料是社区质量工作的一部分。 | 是特定会议年份计划的回顾报告，不证明某个 checklist 自动验证论文结果。 |

## 本轮可复用的核对结论

1. 贡献类型决定应要求什么证据：理论、使用导向、系统、数据集、评估协议和负结果不能用同一张性能表评价。
2. 原创性、重要性、技术正确性、证据强度、覆盖范围和实际价值彼此相关但不可互相替代；会议标准可以提供问题清单，不能输出脱离场景的总分。
3. 数据或 benchmark 的贡献在于它支持了哪些新的评估判断、依赖什么假设以及边界在哪里；仅有样本数或一个更高分并不够。
4. FlashAttention 案例必须分开记录 exact 主方法、block-sparse 近似扩展、访存理论、attention benchmark、模型训练和工程迁移成本。
5. 本记录只有来源核验，没有在本地复现 LoRA、DPO、FlashAttention 或任何会议评审流程。
