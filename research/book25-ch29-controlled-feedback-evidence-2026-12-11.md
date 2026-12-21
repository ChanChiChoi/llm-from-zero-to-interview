# 第29章受控反馈与持续后训练：研究证据（2026-12-11）

## 研究问题与范围

核对客服建议系统在交付后如何收集和评估反馈、开展人工升级/事件响应，以及监测结果如何进入后续改进。重点用于设计本项目的受控反馈事件合同和离线流程，不寻找“线上学习”的单一行业标准，也不推导可直接套用的监控阈值。检索日期：2026-12-11。检索词：NIST AI RMF GenAI Profile MANAGE 4.1 post-deployment feedback incident response; NIST AI 800-4 challenges deployed AI monitoring; NIST AIRC post-deployment feedback measurement method。

## 一手来源与支持范围

### NIST AI RMF Generative AI Profile, NIST AI 600-1

- 来源：[官方 PDF](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf)，National Institute of Standards and Technology，2024。重点核对 MANAGE 4.1、MG-4.1-002 至 MG-4.1-007，PDF 第44–45页附近。
- MANAGE 4.1 将部署后监测计划与用户/其他 AI 参与者反馈收集和评价、申诉/覆盖、停用、事件响应、恢复与变更管理放在同一项管理要求中。
- MG-4.1-002 建议建立并评估部署后监测流程；MG-4.1-004 提及用主动学习识别模型失败或意外输出；MG-4.1-006 提醒跟踪数据集修改来源；MG-4.1-007 提及确保负责监测的人能判断问题并及时升级。
- 证据边界：这是风险管理框架及建议行动，不是本项目可直接复制的流程、SLA、审计规范或阈值，也不证明主动学习一定适合此客服工作流。

### NIST AI 800-4, *Challenges to the Monitoring of Deployed AI Systems*

- 来源：[NIST 出版页面](https://www.nist.gov/publications/challenges-monitoring-deployed-ai-systems-center-ai-standards-and-innovation)；[DOI](https://doi.org/10.6028/NIST.AI.800-4)。Rao 等，发布于 2026-03-06。
- 报告说明部署后监测可用于确认真实场景中的可靠运行、追踪未预期输出/漂移、观察新情境下的意外后果；同时指出稳健监测的最佳实践、经验证方法和通用术语仍分散且处于发展中。
- 证据边界：报告提供监测问题分类和研究议程，不提供适用于本项目的普适漂移检测阈值，也不支持把合成事件模拟描述成现场监测。

### NIST AIRC Metrology Center: Post-deployment Feedback

- 来源：[NIST AIRC 测量方法目录](https://airc.nist.gov/metrology/)，条目“Post-deployment Feedback”。
- 条目把部署后反馈说明为通过评分、投诉和事故分析识别真实影响，并指出涉及用户/利益相关者等人类参与者的研究可能需要知情同意、数据保护以及法律或伦理审批。
- 证据边界：该条目是测量方法索引的定义和参考入口，不替代具体组织的数据保护、隐私、法律或研究审批。

## 对第25册项目的设计映射

- 既有第28章服务契约不保存请求正文，没有反馈 endpoint；没有 frozen 候选、服务实际运行或用户反馈。这些是本地源码/文件状态，不是 NIST 文档所证明的外部事实。
- 因此第29章先采用无正文、人工编写、`synthetic_manual` 的事件夹具，练习区分客服操作、用户自报、系统核验结果、人工裁定；示范重复事件幂等及模型/提示/服务/政策版本血缘缺失时不能归因。
- 对接受、编辑、拒绝、升级、工单结果或点赞不直接自动建 SFT/DPO/RM/RL 标签，是针对本项目缺少行为验证、因果归属、冻结模型和真实数据授权的保守工程决策；不能声称这是 NIST 明文要求或行业唯一做法。
- 由 NIST 风险管理和反馈测量来源支持在本章纳入人审升级、事件复盘、数据更正/删除来源追踪与上线前授权问题；具体字段、分流路由和本项目冻结门是项目合同设计，而非来源标准字段。

## 未解决问题

尚未决定真实系统中的用户/客服告知与收集依据、权限和留存时长、纠正/删除如何传到派生样本、什么业务结果可用于因果归属、漂移阈值与最小反馈量、是否采用 A/B 或影子部署。必须等真实服务合同和用户环境输出出现后再定。本研究不构成合规/法律结论；项目运行状态与本地结果记入 `progress/`。

## 2026-12-16 补充：部署后监测分类与证据边界

### 本轮检索

- **检索日期：** 2026-12-16。
- **范围：** 复核 NIST 在 2026 年发布的部署后 AI 监测报告，并对照 GenAI Profile 的反馈、变更和数据来源管理要求。
- **来源：** [NIST AI 800-4 PDF](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.800-4.pdf)、[NIST 发布说明](https://www.nist.gov/news-events/news/2026/03/new-report-challenges-monitoring-deployed-ai-systems)、[NIST AI 600-1 PDF](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf)。核对 AI 800-4 的 executive summary、monitoring category 与 challenge 部分，以及 AI 600-1 的 MANAGE 4.1。

### 核验结果

- NIST AI 800-4 于 2026 年 3 月发布，将部署后监测归为六类：functionality、human factors、operational、security、compliance、large-scale impacts。报告基于 2025 年 NIST 工作坊和文献综述整理分类，主要贡献是梳理监测挑战、缺口和开放问题，不是给每类规定统一 KPI。
- 报告归纳的挑战涉及模型/服务漂移、分布式日志、human-AI feedback loops、政策环境、人类监测负担；开放问题包括监测节奏、用户负担、风险级别和自动化监测与人工验证的组合。可以据此组织项目检查清单，不能据此虚构一个行业默认阈值或宣称本地模拟覆盖真实监测。
- NIST AI 600-1 的 MANAGE 4.1 将部署后监测、用户/相关 AI 参与者反馈、申诉与覆盖、停用、事件响应、恢复和变更管理相连；MG-4.1-004 提及用主动学习识别模型失败或意外输出，MG-4.1-006 提及跟踪数据修改来源。这些是建议行动，不是本项目事件 schema 的字段标准。

### 对本项目的用途和边界

- 第29章用六类作为复盘索引，将任务质量、人机操作、服务遥测、安全红队、数据治理和广泛影响分开，避免把“接受率”压成唯一业务质量指标。
- 将六类映射为本项目的离线评估、人因反馈、服务遥测、安全测试、数据治理和影响分析，是项目组织检查问题的设计选择。NIST 来源不证明该映射适配真实生产流量，也不证明六分类方案在该项目更有效。
- 真实采集授权、访问、留存、删除/更正、因果归因、阈值、采样周期和 A/B/影子部署仍须由未来服务合同与数据审核确定；本研究不是法律判断或部署验收。
