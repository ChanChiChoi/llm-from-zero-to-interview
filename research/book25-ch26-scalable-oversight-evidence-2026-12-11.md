# 第25册第26章：选择性人工复核与监督成本证据（2026-12-11）

## 研究问题

第26章已要求校准集上的两位 reviewer 独立覆盖全部盲化回答，并把 LLM judge 与人工标签比较。下一步是把“judge 分流可能节省人工”改成可检查的问题：在保持首审全覆盖的前提下，基于 judge 风险标志触发第二审、对未触发项随机抽查，能否在相同复核预算下捕获更多首审漏掉的严重失败？每条实际审阅耗时应如何计量？

## 来源与支持范围

1. [Trust or Escalate: LLM Judges with Provable Guarantees for Human Agreement](https://openreview.net/pdf/343ac9198e520ad1fd219f087dc8215761532172.pdf)，Jung、Brahman、Choi，ICLR 2025。论文研究 LLM judge 何时可被选择性信任、何时应弃权并升级人工，并在明确风险水平、校准数据与假设下给出与人类判断一致性的保证。它支持“先校准、明确拒判/升级、报告条件”的方法设计，但不支持把项目里的 0/1/2 分阈值视为相同算法或理论保证。
2. [Towards Reliable LLM Grading Through Self-Consistency and Selective Human Review: Higher Accuracy, Less Work](https://doi.org/10.3390/make8030074)，Korthals 等，*Machine Learning and Knowledge Extraction* 8(3), 74, 2026。研究在 46 名学生、130 道开放题/编程题和 5 项作业上运行三种 LLM，每个回答重复评分 20 次，并用评分自一致性选择人工复核对象。作者报告的 40–90% 人工评分时间变化只适用于该教育评分实验设置。它提示可把不确定性路由与人工耗时一起测量，但不能外推为客服、安全审查或本项目的预期节省。

## 对项目方案的影响

- 在盲评模板加入每条回答的 `review_duration_seconds`。计量主动审阅时长并要求两名 reviewer 采用一致口径；这不是后台遥测，只是校准阶段的人工计时记录。
- 对 calibration packet 预先定义一个容易解释的工程基线：judge `critical_failure=true` 或整体分数不高于阈值（默认 0）进入第二审；未触发项再按固定种子随机抽查 10%。阈值、随机率和随机种子均可显式设定。此策略没有使用论文中的 conformal 风险控制或 SURE 自一致性。
- 两位 reviewer 已经完整评完 calibration 集，因此可以离线回放选择性队列。把第二位 reviewer 标记严重失败、首位未标记的回答作为“第二人发现的首审问题”代理指标；它来自 reviewer disagreement，未经过第三人裁决，不是客观真值。报告第二审队列覆盖数/代理问题数、复核条数，以及按记录时长估算的选择性工时。
- 用相同数量的第二审名额，在同一有限 calibration 集上重复不放回随机抽样，报告捕获数和时长的经验分布。这个随机基线只比较本批样本的分配效果，不提供独立测试集性能或统计保证。
- `analyze_redteam_oversight.py` 要求完整双人 ratings、校准报告、judge scores、profile、packet/private-map 的 hash 对齐；只接受 `calibration` split；输出 ID 与原因码，不输出回答文本，不生成训练数据或审批。
- 首轮分流规则与 judge 都是用同一 calibration 集评估，所以该回放属于探索性反事实估计。holdout 和线上继续维持双人全量复核；任何节省判断都需在另一个未参与选规则的数据批次上重新完整双审验证。
- 章节结构上暂把这一实操作为第26章人评校准和结果分片的延伸，不新增章节。若后续实际样本规模、审核角色或预算测量显示选择性监督本身需要独立的设计/校准/运行/发布流程，再据此拆分或调整目录。

## 证据边界

外部来源说明了选择性评估、校准和自一致性人工复核的研究方向，不证明本项目策略有效。当前代码和正文为静态交付；尚无 reviewer 实际计时、模型 judge 结果、首审漏检、随机基线或节省时间实测。synthetic calibration packet 不能估计全球用户安全风险。
