# 负结果与实验报告的统计和工程证据（2026-12-01）

## 不确定性与等效判断

- NIST/SEMATECH 的[均值置信限说明](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm)把区间估计解释为对总体均值估计不确定程度的描述；NIST 关于[置信区间的覆盖率说明](https://itl.nist.gov/div898/handbook/prc/section1/prc14.htm)以重复抽样解释 95% 等覆盖水平。上述页面讨论的是特定统计条件下的均值估计；LLM 评测若存在配对请求、用户内重复、时间段相关或分层抽样，须按实际设计选统计方法。
- NIST/SEMATECH 的[样本量选择说明](https://itl.nist.gov/div898/handbook/ppc/section3/ppc333.htm)将目标精度、总体波动、已有信息、抽样成本与资源约束纳入样本量决策，并说明若样本数超过可用资源，就必须接受精度取舍。该页提供通用统计设计示例，不是 LLM 评测所需样本数的现成配方。
- Lakens 的[等效检验实践指南](https://doi.org/10.1177/1948550617697177)说明，TOST 用预先设定的上、下等效界限判断效果是否小到实践上可忽略；界限应基于最小有意义效应。单纯没有显著差异不能证明等效。文章面向心理学中的 t 检验、相关和荟萃分析；书中仅迁移其决策逻辑，不将其作为特定 LLM 指标的完整分析处方。

## 机器学习评测中的变异来源

- Hagmann、Meier 与 Riezler 的[机器学习推断可复现性研究](https://arxiv.org/abs/2302.04054)讨论训练运行、超参数以及数据属性引入的评估变化，并展示方差分解和混合效应模型等分析办法。研究使用特定 NLP 摘要任务；其中的统计模型需按具体数据结构判断，不能作为全部 LLM 项目的默认方法。

## 零事件与低频风险

- Hanley 与 Lippman-Hand 的[零分子/零事件分析](https://jhanley.biostat.mcgill.ca/c607/ch08/zero_numerator.pdf)指出，n 次试验观察到 0 次事件并不代表事件风险为零；在相应二项/独立试验假设下，95% 上界可用约 3/n 作近似。该近似无法纠正样本聚类、依赖性、漏检或目标攻击分布覆盖不足，报告须同时呈现分母和事件定义。

## 在线实验的数据有效性信号

- Microsoft Research 的[SRM 诊断指南](https://www.microsoft.com/en-us/research/publication/diagnosing-sample-ratio-mismatch-in-online-controlled-experiments-a-taxonomy-and-rules-of-thumb-for-practitioners/)将观察到的样本比例偏离预设比例视为多类数据质量问题的症状，强调先查根因；它不是单一原因的诊断结论，也不提供对所有业务实验通用的自动修复方案。

## 负结果作为研究贡献的边界

- [NeurIPS 2026 Reviewer Guidelines](https://neurips.cc/Conferences/2026/ReviewerGuidelines)把理解负结果列为贡献类型之一；指南同时要求贡献有充分重要性和严谨支撑。此项描述的是 2026 会期评审标准，不应泛化为所有会议或企业实验的强制政策。
