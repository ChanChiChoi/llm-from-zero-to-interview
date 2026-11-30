# 第七册第十章：工程统计与实验分析补充证据

研究日期：2026-11-30。用于复核统计推断在工程评审中的解释、租户级随机化的实际成本，以及 LLM benchmark 采样研究的适用范围。

## NIST/SEMATECH 工程统计手册

- **来源与版本：** NIST/SEMATECH, [Engineering Statistics Handbook：Quantitative Techniques](https://itl.nist.gov/div898/handbook/eda/section3/eda35.htm)，访问日期 2026-11-30；同站 [Bootstrap Plot](https://www.itl.nist.gov/div898/handbook/eda/section3/eda334.htm)。
- **支持事实：** 手册将区间估计、假设检验和 bootstrap 放在工程统计方法中，并明确区分统计显著性与实际/工程意义：样本大时很小的差异也可能显著，样本小时工程上重要的差异也可能检不出；分析者应结合工程判断。手册也提醒 bootstrap 并不适用于所有分布和统计量。
- **证据等级：** source-backed（NIST/SEMATECH 工程统计方法手册）。
- **边界：** 这是通用工程统计参考，不能替代当前评估的抽样单位、模型假设、业务阈值与风险损失判断。

## Microsoft ExP 的租户级随机化实践

- **来源与版本：** Microsoft Research, [Why Tenant-Randomized A/B Test is Challenging and Tenant-Pairing May Not Work](https://www.microsoft.com/en-us/research/articles/why-tenant-randomized-a-b-test-is-challenging-and-tenant-pairing-may-not-work/)，访问日期 2026-11-30。
- **支持事实：** 租户随机把同一组织的用户放入同一实验变体，可减少共享产品状态造成的交叉影响；但租户内用户行为相关，分析需处理聚类。相较用户级随机，独立单位数会变少；租户规模长尾还会增加方差和组间失衡风险。作者报告在 Microsoft 自身产品研究中，租户实验的可检测效果量可能显著变大，并讨论 delta method、CUPED 和随机种子筛选等缓解方式。
- **证据等级：** source-backed（在线实验平台团队公开的工程实践材料）。
- **边界：** 具体功效损失来自 Microsoft 的产品数据和分析设置，不作为其他企业的通用倍率；可迁移的原则是按独立租户计样本，并检查租户规模和随机化平衡。

## CUPED 在线实验实现解释

- **来源与版本：** Microsoft Research, [Deep Dive Into Variance Reduction](https://www.microsoft.com/en-us/research/articles/deep-dive-into-variance-reduction/)，发表于 2022-11-15，访问日期 2026-11-30。
- **支持事实：** Microsoft ExP 文章说明其 CUPED/variance reduction 会使用 treatment 前可用、与随机分组无关的特征，通过回归调整构造低方差指标；调整后仍估计同一个平均处理效应，并可报告等效流量收益。收益大小取决于协变量解释结果方差的能力。
- **证据等级：** source-backed（Microsoft ExP 工程实现说明）。
- **边界：** 文章描述的是 ExP 的变体及模拟/平台经验，不能把其中的方差降低比例当作当前评估的预期值；协变量时间点、随机化单位与分析单位仍需按当前设计核对。

## 2026 LLM benchmark 有限总体采样论文

- **来源与版本：** Wu、Nair、Candès, [Efficient Evaluation of LLM Performance with Statistical Guarantees](https://arxiv.org/abs/2601.20251)，arXiv 于 2026-01-28 发布；访问日期 2026-11-30。
- **支持事实：** 论文将 benchmark 评估写成有限总体推断，在固定查询预算下提出 Factorized Active Querying，并报告在两个 benchmark suite 上、不同历史信息缺失条件下，相对其强基线达到最高约 $5\times$ 的 effective sample size 增益，同时维持其方法规定的频率学派覆盖性质。
- **证据等级：** source-backed（arXiv 论文，按预印本核验）。
- **边界：** 该数字只适用于论文 benchmark、基线、历史信息可用性与算法假设；它不是通用评测节省比例，也不代表在线用户实验中可用的样本量捷径。

## Noisy but Valid 会议版本状态复核

- **来源与版本：** Feng 等，[Noisy but Valid: Robust Statistical Evaluation of LLMs with Imperfect Judges](https://openreview.net/pdf?id=hEhxreaLdU)，访问日期 2026-11-30；核对论文首页的 ICLR 2026 conference-paper 标注。
- **支持事实：** 最终会议信息确认该研究使用小型人工校准集估计 judge 的 TPR/FPR，将校准误差纳入二元失败率阈值认证；论文讨论有限校准量、judge 品质和认证错误控制间的取舍。
- **证据等级：** source-backed（ICLR 2026 会议论文）。
- **边界：** 适用对象仍是论文设定下的二元失败率认证，不是任意连续质量分数或所有 judge 结果的通用修正。
