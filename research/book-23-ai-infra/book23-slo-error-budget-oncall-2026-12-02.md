# SLO、错误预算与生产值班的实践依据

检索日期：2026-12-02

## 发现

### SLI、SLO 与错误预算

Google SRE Workbook 将 SLI 视为服务水平的观测指标，常见事件型定义为 good events / total events；SLO 是目标百分比，错误预算是 100% 减去该目标。来源建议选择少量、代表关键用户功能的 SLI，并允许按不同工作负载类别设置目标。其关于 latency 的例子按“在阈值内完成的请求比例”定义，而非只看平均延迟。窗口可用滚动或日历对齐，选择取决于服务与用户体验需要。

来源：[Implementing SLOs](https://sre.google/workbook/implementing-slos/)，[Service Level Objectives](https://sre.google/sre-book/service-level-objectives/)

### Error-budget policy 的组织边界

Google SRE 将错误预算作为可靠性和发布速度之间的治理机制，并公开了“超过预算时暂停部分发布、优先可靠性工作”等具体政策示例；该政策也列出跨团队故障、范围外流量及安全/紧急修复等例外。该材料是 Google 的组织实践范例，不能据此推断所有团队耗尽预算都必须执行完全相同的冻结规则。

来源：[Error Budget Policy for Service Reliability](https://sre.google/workbook/error-budget-policy/)，[Production Services Best Practices](https://sre.google/sre-book/service-best-practices/)

### Burn rate 与 SLO 告警

Google SRE Workbook 将 burn rate 定义为相对 SLO 预算速度的消耗率；示例中 99.9% SLO 的错误预算率为 0.1%，1% 错误率对应 10 倍 burn rate。Workbook 介绍多窗口、多 burn-rate 策略：长窗口判断累积影响，短窗口确认告警时预算仍在消耗；同时说明单纯固定持续时间可能让严重短时错误漏报。文档提供 99.9% SLO 的 page/ticket 参数作为起始配置，而不是跨服务强制阈值。

来源：[Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/)

### 事故响应与复盘

Google SRE Workbook 将事故管理分成响应协调、响应者和利益相关方之间的沟通、维持响应控制等职责，并举 Incident Commander、Communications Lead、Operations Lead 作为角色示例。Google incident guide 强调角色结构、清晰沟通渠道和基于事故情境分工。它们是可借鉴的组织实践，不代表任何规模团队必须设立独立岗位。

来源：[Incident Response](https://sre.google/workbook/incident-response/)，[Incident Management Guide](https://sre.google/resources/practices-and-processes/incident-management-guide/)

## 证据边界

- 本次资料主要来自 Google SRE 官方书籍与 Workbook；其模型和参数是成熟实践参考，不是行业监管标准或唯一可行实现。
- SLI 的请求分母、好事件定义、用户/平台责任边界、SLO 窗口、预算耗尽后的发布政策均需服务 owner、产品和相关团队明确约定。
- AI Infra 的在线推理、长时训练、数据新鲜度和离线评估并非同一种工作负载；来源中的请求驱动例子需映射到相应 job、记录或用户操作单位。
- Burn rate 公式建立在同一 SLO 口径、坏事件率和统计窗口之上。不同窗口、分母变化、排除规则或服务类别混合会改变解释。
- 事故严重度标签、值班响应时间和 runbook 要求应与组织风险、人员负荷、服务承诺及权限体系相符；不从来源例子推导通用门槛。
