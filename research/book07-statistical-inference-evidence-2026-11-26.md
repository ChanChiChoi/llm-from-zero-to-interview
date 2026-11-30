# 第七册第十章统计推断资料核验（2026-11-26）

本文只记录本轮核对到的研究事实、方法范围和证据边界。

## ACL 2018：NLP 统计检验选择

Rotem Dror、Gili Baumer、Segev Shlomov、Roi Reichart 的 ACL 2018 论文提出 NLP
统计显著性检验选择流程，并讨论任务设置、评价指标和数据结构怎样影响检验选择。
论文的适用重点是具体 NLP 实验中的比较；章节据此强调先确认配对关系、分析单位和
观测依赖，再根据问题选检验，不能只按“准确率/连续分数”名称套用方法。

- 原始论文与元数据：[ACL Anthology P18-1128](https://aclanthology.org/P18-1128/)
- DOI：[10.18653/v1/P18-1128](https://doi.org/10.18653/v1/P18-1128)
- 证据边界：该文是方法综述与实践指南，不替代对现代 LLM 任务、judge 误差、线上
  用户聚类和当前分配机制的具体判断；多模型跨多个数据集的重复性另有研究问题。

## Noisy but Valid：有噪声 judge 下的二元失败率认证

Feng 等人的 ICLR 2026 论文研究“模型失败率是否低于预设安全阈值”的 pass/fail
认证。方法用小型人工标注集估计 judge 的 TPR/FPR，再把这些估计的不确定性带入
大批 judge 标签上的方差修正阈值。论文报告其理论保证依赖建模与抽样假设；定理给出
的第一类错误上界含有随 judge 样本量和人工校准正、负样本数量变化的近似误差项，
因此不能泛化成任意任务、任意样本规模下精确等于名义错误率的通用校正。

论文指出，正态近似在校准样本很小（例如 $n_M<5$）或罕见失败时可能不够准确；
主观任务中的人工意见分歧可能要求将真实标签建模为潜变量；judge 选择应与最终评估
数据分开，重复使用校准集时需处理多重比较。论文也量化了有限样本估计 TPR/FPR
带来的 Oracle Gap，并通过 Jigsaw、Hate Speech 和 SafeRLHF 设置进行实验。

- ICLR 2026 论文全文：[OpenReview PDF](https://openreview.net/pdf?id=hEhxreaLdU)
- 会议页面：[ICLR Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/08a67eb74bfb9ded9e949dd52973e997-Abstract-Conference.html)
- 证据边界：结论对象是二元失败事件与阈值认证，不是任意连续质量指标或任意 LLM
  judge 分数的 p 值修正；主体标签本身若不稳定，需先定义人工判定协议和分歧处理。

## 在线实验中连续查看结果

Ham、Bojinov、Lindon、Tingley 的设计型置信序列论文指出，固定样本量方法在数据
持续到达时反复查看并选择停止点，会破坏常规显著性保证并使第一类错误失控。论文
为多类随机实验构造在时间上具有统一错误控制的置信序列，并讨论在线实验的风险
监测应用。

- 原始论文：[arXiv:2210.08639](https://arxiv.org/abs/2210.08639)
- 证据边界：连续监测需使用与设计、目标估计量和停止规则相匹配的方法；该工作不
  使任意中途查看都有效，也不把风险事故处置和统计显著性停止混为一谈。

## 2026-11-27 补充核验：配对二分类、聚类和多重比较

### McNemar 检验

- **来源与版本：** NIST Dataplot [McNemar Test 说明](https://itl.nist.gov/div898/software/dataplot/refman1/auxillar/mcnemar.htm)，复核日期 2026-11-27。
- **支持事实：** 配对二分类比较关注两种不一致组合（旧系统正确而新系统错误，及其反向）；常用大样本统计量以不一致配对计数为基础，二项分布可用于精确检验。
- **证据等级：** source-backed（NIST 方法说明）。
- **边界：** 配对单位定义错误、同一用户/题目内依赖、选择性缺失或事后多重比较不会被 McNemar 检验修复；小样本时应固定并记录精确双侧 p 值的实现约定。

### 聚类设计效应

- **来源与版本：** Eldridge 等，[Sample size calculations for stepped wedge and cluster randomised trials: a unified approach](https://pmc.ncbi.nlm.nih.gov/articles/PMC4687983/)，并核对 [Cluster-randomized Studies in Educational Research](https://pmc.ncbi.nlm.nih.gov/articles/PMC5450430/) 的设计效应说明，复核日期 2026-11-27。
- **支持事实：** 固定集群大小 $m$、共同组内相关系数 $\rho$ 的常见简化设计效应为 $1+(m-1)\rho$，聚类通常会增加达到相同功效所需的样本总量。
- **证据等级：** source-backed（方法论文与教程）。
- **边界：** 该设计效应是固定/近似等集群大小和特定相关结构下的规划简化；集群大小差异、重复测量、少量集群或复杂随机化需要更合适的方差和样本量方法。把 $n/DE$ 说成“等效独立观测数”只适合作数量级直觉，不能替代按实际随机单位分析。

### FDR 的原始定义与依赖条件

- **来源与版本：** Benjamini 与 Hochberg, [Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)，1995 原始论文；另核对 Benjamini 与 Yekutieli [依赖下的 FDR 方法](https://doi.org/10.1214/aos/1013699998)，复核日期 2026-11-27。
- **支持事实：** BH 控制的是被拒绝假设中错误发现的期望比例；原始保证建立在独立检验条件下，BY 调整适用于更一般的检验依赖情形，但更保守。
- **证据等级：** source-backed（原始方法论文）。
- **边界：** FDR 与 family-wise error rate 限制不同的错误对象。它们都不代表每个发现各自有固定错误概率，也不能修复事后选择指标、切片或停止时点造成的适应性。
