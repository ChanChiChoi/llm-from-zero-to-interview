# 第十九册第十三章：项目交付与团队协作的证据边界

## 软件交付指标

DORA 当前资料列出五项软件交付性能指标：变更前置时间、部署频率、失败部署恢复时间、变更失败率、部署返工率。官方建议按单个应用或服务理解这些指标，并提醒团队不要只用一个总分，也不要把统一目标机械地施加给所有团队。早期“四项指标”资料不能代替当前五项定义。

- [DORA：软件交付性能指标](https://dora.dev/guides/dora-metrics/)
- [DORA：指标演变记录](https://dora.dev/insights/dora-metrics-history/)

边界：这些指标观察软件交付过程，不衡量生成答案的正确性、任务价值或权限安全。跨业务差异很大的服务不宜只按指标数值排名。

## 事故响应和责任分工

Google SRE 的事故响应资料强调在事件中明确协调、沟通和操作职责，并记录影响、缓解措施、用户沟通和交接。迁移到大模型应用时，还需具体定义生成质量、数据权限、工具副作用、人工确认与模型版本等对象。

- [Google SRE：Incident Management Guide](https://sre.google/resources/practices-and-processes/incident-management-guide/)
- [Google SRE：Managing Incidents](https://sre.google/sre-book/managing-incidents/)

PMI 对 RACI 的说明将角色分为 Responsible、Accountable、Consulted、Informed，并建议每项工作有明确的 Accountable。RACI 帮助明确谁执行和谁决策，不替代技术判断或安全控制。

- [PMI：Stakeholder Management and RACI](https://www.pmi.org/blog/stakeholder-management-raci)

## AI 风险框架

NIST AI RMF 1.0 将风险工作组织为 Govern、Map、Measure、Manage 四项功能；Govern 横跨其他功能，它们不构成必须线性走完的检查清单。NIST 将 AI RMF 定位为自愿使用框架，不能据此直接推导某个产品已合规。NIST AI 600-1 生成式 AI Profile 于 2024-07-26 发布；截至 2026-12-04，官方页面显示 AI RMF 1.0 正在修订。

- [NIST AI RMF 1.0 正文](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf#page=25)
- [NIST AI RMF 状态页](https://www.nist.gov/itl/ai-risk-management-framework)
- [NIST AI 600-1 发布页](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)

## 面向初学者的例子组织

Google Technical Writing Two 的示例代码指南建议给出可运行示例、解释如何运行及其输出，并使用不同复杂度的示例。这属于写作指南，不能被当成对所有学习者都成立的因果结论。

- [Google Technical Writing Two：Sample code](https://developers.google.com/tech-writing/two/sample-code)
- [Google Technical Writing Two：课程总结](https://developers.google.com/tech-writing/course-summaries/two)

Zeitlhofer 与 Zumbach 2026 年发表的研究比较了数学方程学习中不同的例题和解题顺序；研究包含 124 名参与者，部分“先解题再看例题”的序列优于只看例题的条件。其任务是数学方程学习，不能直接外推到大模型工程教学或企业项目能力。

- [Zeitlhofer & Zumbach (2026)：Sequencing problem solving and worked examples…](https://www.sciencedirect.com/science/article/pii/S0883035526001102)

## 章节内公式的性质

章节中的成功率、配对差值、请求成本、分位数和证据完整度公式用于解释样本单位、分母和状态处理。它们是本书的工程记账示例，不是 DORA、NIST、PMI 或其他机构发布的统一项目评分标准。插值算法、权重和上线阈值需要由具体系统的合同、风险和运行条件明确约定。
