# 数据归因与估值：实用证据记录

检索日期：2026-12-01。用于第九册第十章正文精修。以下只记录论文正式页面支持的研究事实、阅读范围和适用边界；未运行论文代码或复现实验。

## 小规模试验能否筛选预训练数据

- **来源：** Magnusson et al., “DataDecide: How to Predict Best Pretraining Data with Small Experiments,” ICML 2025，[PMLR 正式论文页](https://proceedings.mlr.press/v267/magnusson25a.html)。
- **阅读范围：** 正式摘要。
- **来源支持：** 作者在 25 种语料、不同去重/过滤处理、最多 100B tokens、最大 1B 参数模型和三个随机种子的受控实验中，研究小规模结果对较大模型的预测能力。摘要报告，在论文设置中，150M 模型的单尺度排序对 1B 模型数据配方两两比较约有 80% 判断正确；连续 likelihood proxy 对若干 benchmark 的可预测性也在特定算力预算下进行了报告。
- **边界：** 这些比例对应论文语料、模型规模、训练配方与评估任务。它们说明小实验可以帮助排序和缩小候选，不保证迁移到其他项目，更不能免去目标配置下的复核。

## 使用 proxy 优化数据配比

- **来源：** Xie et al., “DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining,” NeurIPS 2023，[arXiv 正式页面](https://arxiv.org/abs/2305.10429)。
- **阅读范围：** 摘要与实验设置概述。
- **来源支持：** DoReMi 用 280M 参数 proxy 通过 Group DRO 得到域权重，再为 8B 模型重采样训练；作者在 The Pile 和 GLaM 的指定实验中报告困惑度、few-shot 准确率及训练步数结果。
- **边界：** 论文展示的是特定数据、proxy 和训练配置。工程上可借鉴“便宜代理先缩小范围、目标配置复核”的路线，不能把论文权重当成其他数据池的默认配比。

## Influence functions：样本影响诊断线索

- **来源：** Koh and Liang, “Understanding Black-box Predictions via Influence Functions,” ICML 2017，[arXiv 正式页面](https://arxiv.org/abs/1703.04730)。
- **阅读范围：** 摘要和方法概述。
- **来源支持：** 作者使用 influence functions 追踪训练样本与模型预测的关系，并在论文中的线性模型和卷积网络实验里展示模型解释、调试和数据错误检测等用途；论文也讨论现代模型中的近似实现和理论失效情形。
- **边界：** 分数依赖模型、目标预测、梯度/Hessian-vector 近似及其适用条件。它可以帮助排序待检查样本，不是大模型完整训练轨迹的精确因果归因。

## Data Shapley：依赖目标效用的贡献分摊

- **来源：** Ghorbani and Zou, “Data Shapley: Equitable Valuation of Data for Machine Learning,” ICML 2019，[arXiv 正式页面](https://arxiv.org/abs/1904.02868)。
- **阅读范围：** 摘要及方法概述。
- **来源支持：** 论文在监督学习预测任务中定义训练数据点的 Shapley 价值，并提出 Monte Carlo 与基于梯度的估计方法；实验覆盖生物医学、图像和合成数据。
- **边界：** 贡献分摊依赖训练算法、效用指标、数据参与者集合和估计过程。分数不是脱离任务的固定“数据价格”；候选规模变大时估计成本与误差也需要纳入决定。

## 数据属性的受控比较

- **来源：** Longpre et al., “A Pretrainer’s Guide to Training Data: Measuring the Effects of Data Age, Domain Coverage, Quality, & Toxicity,” NAACL 2024，[ACL Anthology 正式论文页](https://aclanthology.org/2024.naacl-long.179/)。
- **阅读范围：** 正式摘要和论文元数据。
- **来源支持：** 论文报告了 28 个从头预训练的 1.5B 模型，对比数据时间、质量/毒性过滤与领域组成。摘要指出时间差可能带来性能退化、过滤存在基准收益和毒性风险的取舍，且不同过滤效果不能仅从领域属性预测。
- **边界：** 结论限于论文语料、筛选方式、模型和评估设置。它支持按目标做受控比较，不提供适用于所有项目的统一过滤阈值。

## 工程用法

本章把治理硬门、候选筛选、匹配预算对照、目标与护栏复测、决策账本组合成教学流程。这是为复查和资源分配设计的工程建议，不是上述论文共同规定的标准。相似度、验证损失、proxy 排名、Influence 或 Shapley 分数只能提供条件化线索；最终动作要回到项目自己的授权状态、数据版本、训练预算和独立评估证据。
