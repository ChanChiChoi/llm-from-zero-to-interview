# 第23册第51章：审计、日志留存、事故复盘和变更管理研究记录

日期：2026-12-02

## 范围

核对 Kubernetes 审计策略和后端、日志与 trace 关联、NIST 事件响应现行版本、SRE 复盘实践和 DORA 交付指标定义。用于修订第51章，不提供固定留存期限或法律结论。

## 来源与证据

| 来源 | 证据等级 | 可用于正文的事实 | 边界 |
|---|---|---|---|
| [Kubernetes Auditing](https://kubernetes.io/docs/tasks/debug/debug-cluster/audit/) | 官方产品文档 | 审计事件由 kube-apiserver 生成，audit policy 决定记录事件和级别；Metadata、Request、RequestResponse 的正文范围不同；不配置 audit policy file 时不会记录事件。日志/webhook 后端有缓冲与丢弃相关参数，导出错误应纳入监测。 | Kubernetes API 审计不等于应用、模型、数据访问和所有外部服务的统一审计；记录请求/响应正文可能暴露秘密。 |
| [NIST SP 800-61 Rev. 3](https://csrc.nist.gov/pubs/sp/800/61/r3/final)；[NIST 发布说明](https://csrc.nist.gov/news/2025/nist-revises-sp-800-61) | NIST 官方指南 | Rev. 3 于2025年4月最终发布，取代 Rev. 2；指南将事件响应建议纳入 CSF 2.0 风险管理活动，覆盖组织准备、检测、响应和恢复。 | 该指南提供建议，不替代组织事件分级、合同义务或具体监管要求。 |
| [OpenTelemetry Logging specification](https://opentelemetry.io/docs/specs/otel/logs/)；[Context propagation](https://opentelemetry.io/docs/concepts/context-propagation/) | 官方规范/文档 | Logs 可携带 TraceId、SpanId 和 Resource context，以关联跨组件日志与 trace；关联提升诊断能力。 | Trace 关联不是主体认证或授权证明；传播的 baggage 和自定义属性需评估敏感性，telemetry 不能代替持久审计。 |
| [Google SRE: Postmortem Culture](https://sre.google/sre-book/postmortem-culture/)；[SRE Workbook: Postmortem Culture](https://sre.google/workbook/postmortem-culture/) | 官方 SRE 实践资料 | 复盘应记录事件影响、处理、贡献原因和后续行动；blameless 聚焦系统性改进。复盘触发条件应预先定义，且没有适用于所有组织的一刀切流程。 | Google 的具体流程和文化属于实践例子，不应原样当作所有组织的硬标准。 |
| [DORA software delivery metrics](https://dora.dev/guides/dora-metrics/)；[DORA metrics history](https://dora.dev/insights/dora-metrics-history/) | 官方研究项目指南 | 当前五项指标为 change lead time、deployment frequency、failed deployment recovery time、change fail rate、deployment rework rate；当前口径把恢复指标限定为失败部署后的恢复，而非所有事故的通用 MTTR。指标宜按单个应用/服务和上下文解释。 | 这些指标用于软件交付表现分析，不是审计合规门槛，也不宜用于个人排名；AI Infra 需先界定可比的变更和服务边界。 |

## 修订边界

- 不使用统一的审计覆盖率、日志留存合规率、行动项关闭率或综合 hard gate 作为所有平台的验收门槛。
- 删除旧稿大型 Python 治理审计 demo；通过策略表、事件字段、事故案例和检查问题讲清方法。
- 留存期限需按数据类别、合同、法域、业务目的和调查要求确定，不写固定通用天数。
- 事故时间指标要声明起止定义和服务范围；不能把 MTTD、MTTA、MTTR 与 DORA failed deployment recovery time 混用。
- 校验日期为2026-12-02；NIST、DORA 和 OpenTelemetry 资料可能更新，实施时按目标版本复核。
