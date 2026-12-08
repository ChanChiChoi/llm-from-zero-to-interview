# 第十六册第十二章：Reasoning 综合复习的研究证据

检索日期：2026-12-03

## 推理时计算的评估对象

| 来源 | 可支持的结论 | 证据边界 |
|---|---|---|
| Hariri et al., *Test-Time Scaling in Reasoning LLMs: Inference Regimes, Evaluation, and Reproducibility*（arXiv:2608.04001，v2 于 2026-08-31 修订）https://arxiv.org/abs/2608.04001 | 论文区分单轨迹延展、完整候选生成后投票/验证、前缀状态搜索等推理策略；主张把完整推理流程作为评估对象，并将端到端表现与固定候选池诊断分开，按协议报告计算量和不确定性。 | 这是预印本提出的分析框架和评估建议，不是行业标准；论文的模型、任务、实现和样本仍限定其经验结论。正文只借用其评估边界，不把建议写成统一强制规范。 |

## 验证器分数的校准

| 来源 | 可支持的结论 | 证据边界 |
|---|---|---|
| Guo et al., *On Calibration of Modern Neural Networks*（ICML/PMLR 2017）https://proceedings.mlr.press/v70/guo17a.html | 校准关注预测置信度能否代表真实正确概率；ECE 以分组后的置信度与准确率差异近似总体校准误差。报告 ECE 时应说明分箱方案，因为它属于分组估计。 | 原文的实验对象是图像和文档分类网络，不能把其实验结果直接外推为 LLM 验证器的表现；正文仅用其说明指标含义和校准评估边界。 |
| Brier, *Verification of Forecasts Expressed in Terms of Probability*（1950）https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml | Brier 提出基于概率预测与实际结果的概率评分；二元事件下常用的 Brier 分数可解释为预测概率与 0/1 结果之间的平方误差平均。 | Brier 分数用于概率预测评分，不会单独说明业务错误的严重度，也不等同于排序准确率。正文没有据此推断模型置信度必然可信。 |

## 公开系统描述及评估范围

| 来源 | 可支持的结论 | 证据边界 |
|---|---|---|
| Google DeepMind, *Accelerating Mathematical and Scientific Discovery with Gemini Deep Think*（2026-02-11）https://deepmind.google/blog/accelerating-mathematical-and-scientific-discovery-with-gemini-deep-think/ | 发布方将 Aletheia 描述为使用自然语言验证器发现候选解问题、迭代生成和修订的数学研究代理，并说明系统允许承认未能解决问题；配图展示小问题进入修订、大问题返回生成器的流程。 | 这是系统发布方的公开描述，不是独立复现或针对其他任务的有效性证明。正文明确把它作为职责拆分的工程示例，而非效果保证。 |
| OpenAI, *OpenAI o1 System Card*（页面更新于 2024-12-05）https://openai.com/index/openai-o1-system-card/ | 系统卡分别报告不当内容拒绝和良性问题过度拒绝相关评估；同时注明评估对应特定模型检查点，生产表现可能受系统更新、参数和系统提示等因素影响。 | 这些是特定模型与评估套件的报告，不能证明其他模型或部署系统具有相同性能。正文仅借此说明安全指标和评估版本应分别报告。 |

## 证据使用边界

- 预印本用于提出协议和评估区分；未经过行业标准采纳的内容应标为研究建议。
- 发布方博客和系统卡支持的是发布方描述或该系统的公开评估范围，不属于目标系统的独立验证。
- 校准指标是诊断工具；报告时需说明样本、分箱或评分口径，不能用一个分数代替候选排序、业务风险和权限检查。
- 合同金额、成本权重、审计字段和任务标签均为教学构造，不代表真实部署测量。
