# 在线实验指标与干扰设计证据

核验日期：2026-11-26。记录在线实验中观察窗口、比例指标与用户间干扰的原始方法来源。来源可支持的方法与条件不等于已在本项目复现；论文中的模拟或平台结果不能直接外推为所有 LLM 产品的收益。

## 重复观测与观察窗口

- **来源与版本：** Ankargren、Frånberg、Schultzberg，*It’s About Time: What A/B Test Metrics Estimate*，[arXiv:2411.06150](https://arxiv.org/abs/2411.06150)。核对 arXiv 论文摘要、累计与固定窗口指标的估计对象说明及比较结论。
- **支持事实：** 论文比较重复观测实验中的累计指标（曝光后截至当前的全部数据）与固定观察窗口指标。累计指标的估计对象会依赖 treatment 随曝光时间变化的效果曲线、用户进入实验的时间分布和实验停止时间；固定窗口指标针对统一的曝光后时间长度。
- **证据边界：** 论文指出两种指标存在速度、估计对象和统计功效上的取舍，没有对所有实验都更优的一种。具体窗口应按结果成熟时间、处理效果随时间的变化和项目决策目标确定，不能把累计指标或固定窗口当作通用默认值。

## 比例指标与实验单位

- **来源与版本：** Budylin 等，[Consistent Transformation of Ratio Metrics for Efficient Online Controlled Experiments](https://doi.org/10.1145/3159652.3159699)，WSDM 2018。核对 ACM 论文摘要与 ExP Platform 的作者材料入口。
- **支持事实：** 论文研究由非用户级行为汇总得到的比例型在线实验指标，并提出一致变换以支持估计与方差改进。作者在数百个大型线上实验上的特定平台评估中报告，与回归调整结合时灵敏度最高提升约 34%。
- **证据边界：** 34% 是该平台、指标、变换与比较基线下的结果，不是任意 LLM 实验可期待的提升。分析必须保持随机单位、分子/分母定义、用户聚合和不确定性计算的一致；将请求行直接当作独立随机单位可能夸大有效样本量。

## 两阶段随机与溢出影响

- **来源与版本：** Basse、Feller，[Statistical Inference and Power Analysis for Direct and Spillover Effects in Two-Stage Randomized Experiments](https://doi.org/10.1111/biom.13782)，*Biometrics* 79(3), 2370–2381 (2023)。核对 Oxford Academic 期刊页面摘要与文章信息。
- **支持事实：** 两阶段随机实验适用于一个集群中的个体结果可能受其他成员 treatment 分配影响的场景。论文在随机化推断框架下建立直接效应与溢出效应的估计、检验和功效分析方法。
- **证据边界：** 设计依赖群组定义、群组内随机策略和干扰结构假设；它比普通用户级 A/B 多一层分配与分析要求。选用两阶段设计前应先明确可能相互影响的人群，不能只因普通 A/B 发现差异不稳定就直接切换。

## 方法核验入口

- CUPED 与实验前协变量边界仍以[原论文及作者提供入口](https://exp-platform.com/cuped/)为准；本轮用于核对方法来源，没有复现其平台方差下降结果。
- 连续监测和自适应分配的有效性仍以[Always Valid Inference](https://arxiv.org/abs/1512.04922)所述的序贯检验过程与停止规则为边界；“可随时查看”不等于固定终点 p 值在任意停止下依然有效。
- Switchback 的时间块和推断仍受[Design and Analysis of Switchback Experiments](https://doi.org/10.1287/mnsc.2022.4583)中的 carryover 持续阶数假设影响；简单轮换不构成对干扰或残留效应的自动修复。

## 2026-11-27 补充核验：分流质量、预实验协变量与连续监测

### Sample Ratio Mismatch

- **来源与版本：** Microsoft Research, [Diagnosing Sample Ratio Mismatch in Online Controlled Experiments](https://www.microsoft.com/en-us/research/publication/diagnosing-sample-ratio-mismatch-in-online-controlled-experiments-a-taxonomy-and-rules-of-thumb-for-practitioners/)，原始研究发表于 KDD 2019；Microsoft Research 页面于 2026-11-27 复核。
- **支持事实：** SRM 是实际随机单位计数与预先配置分配比例不符的信号，可能由多类数据质量和实验运行问题造成；研究建议定位根因，而不是在不解释原因时直接忽略。
- **证据等级：** source-backed（原始研究及作者机构页面）。
- **边界：** SRM 是诊断信号，不指出唯一根因；发现比例异常本身不能证明 treatment 有效或无效。

### CUPED 与实验前数据

- **来源与版本：** Deng、Xu、Kohavi、Walker, [Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data](https://ai.stanford.edu/~ronnyk/2013-02CUPEDImprovingSensitivityOfControlledExperiments.pdf)，WSDM 2013 原文，复核日期 2026-11-27。
- **支持事实：** CUPED 利用 treatment 前的协变量降低在线实验指标波动；其目标是提升灵敏度，方法效果依赖协变量对实验期指标的预测关系。
- **证据等级：** source-backed（原始论文）。
- **边界：** 原文报告的 Bing 平台方差下降是特定指标和实验条件下的结果，不是新项目的效果承诺；实验后变量不能冒充预实验协变量。

### 连续查看与序贯推断

- **来源与版本：** Johari、Pekelis、Walsh, [Always Valid Inference: Bringing Sequential Analysis to A/B Testing](https://arxiv.org/abs/1512.04922)，复核日期 2026-11-27；另核对其 [Operations Research 期刊版本](https://pubsonline.informs.org/doi/10.1287/opre.2021.2135)。
- **支持事实：** 在用户连续监看结果并据此决定何时停止时，固定样本量下的常规 p 值与置信区间不再自动保持原有错误率保证；预先设计的序贯方法可以为持续监测提供相应推断。
- **证据等级：** source-backed（方法论文及期刊版本）。
- **边界：** 采用序贯方法仍需预设误差控制、停止策略和指标范围；安全事故触发的紧急暂停是运行控制动作，不等于统计显著性结论。
