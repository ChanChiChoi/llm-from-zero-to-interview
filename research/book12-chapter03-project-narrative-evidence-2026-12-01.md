# 第十二册第三章：项目叙事、评估与复盘依据

- 核对日期：2026-12-01
- 用途：核对项目叙事中有关 AI 风险生命周期、研究可复核性、版本记录和 LLM judge 偏差的主张。
- 证据等级：NIST 为官方框架资料；ACL Anthology 收录的会议论文为同行评审研究；The Turing Way 为公开的社区指南。实践建议会标明它是本书的工程化应用，不冒充来源中的硬性规则。

## 来源与支持范围

1. [NIST AI RMF Core](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/) 与 [AI RMF 1.0 原文](https://doi.org/10.6028/NIST.AI.100-1)
   - NIST 将 Govern 作为贯穿风险管理的职能，并将风险管理放在 AI 系统生命周期中；框架是自愿使用的，相关函数不构成固定的逐步检查清单。
   - 截至 2026-12-01，NIST 官方页面说明 AI RMF 1.0 正在更新。
   - 本章只借用 1.0 中的治理与生命周期视角来解释项目复盘，不把它说成招聘要求，也不宣称 1.0 是后续修订的最终版本。

2. [Zhou et al., “Mitigating the Bias of Large Language Model Evaluation,” CCL 2024](https://aclanthology.org/2024.ccl-1.101/)
   - 论文在其研究任务中观察到 judge 可能偏好更冗长、更流畅的回答，即使这些表面特征不等于更好的指令遵循；作者研究了校准方法。
   - 该结果支持检查 LLM judge 是否过度奖励表达风格；不能据此推断每个 judge、每种任务都具有同样强度的偏差。

3. [Shi et al., “Judging the Judges: A Systematic Study of Position Bias in LLM-as-a-Judge,” IJCNLP-AACL 2025](https://aclanthology.org/2025.ijcnlp-long.18/)
   - 论文在成对和列表比较任务中研究候选位置偏差，报告偏差会因 judge 和任务而异，并受候选答案质量差距影响。
   - 本章建议在校准时交换候选答案顺序，是由位置偏差结果推导出的工程敏感性检查，不是论文规定的通用面试或上线规则。

4. [The Turing Way: Guide for Reproducible Research](https://book.the-turing-way.org/reproducible-research/reproducible-research/) 与 [Version Control](https://book.the-turing-way.org/reproducible-research/vcs/)
   - 指南说明可复现研究涉及可用于重跑分析的数据与代码；版本控制记录文件变化，帮助追溯版本、协作审阅与复核结果。
   - 本章据此说明项目材料和交接记录如何支持复核；这类研究实践可以迁移到工程叙事，但不意味着每个团队必须采用单一工具。

## 边界

- 项目案例中的指标、数字和系统路径均为教学构造，不是外部实测结果。
- 本章的差值、平均值、延迟和单位成功任务成本公式为教学记法，不是 NIST、ACL 或 The Turing Way 的标准公式。
- 评估协议、对照设计和因果归因须按具体任务与数据判断；公开论文结论不自动证明某个团队项目的局部结果。
