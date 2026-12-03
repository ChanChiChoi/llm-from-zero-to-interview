# 第 58 章 设计一个 AI Infra 可观测性平台

本章把 AI Infra 可观测性设计为一套遥测数据平台与运维工作台，重点说明数据如何产生、采集、治理、存储、查询、关联、告警并进入事故响应。覆盖训练、推理、数据、评估、RAG/Agent、模型发布和集群资源等工作负载。

第44章解释 signals、指标语义、日志/trace、关联和 SLI/SLO 基础；第45、46章详述训练与推理故障定位；第47、48章展开 SLO 与成本治理；第43章讨论 RAG/Agent trace。本章聚焦统一平台架构、数据路由、权限/留存、多租户、遥测管道可靠性和工作台闭环，不重复这些章节的领域细节。

## 58.0 本章范围与学习目标

界定平台能力和上下游。读者应能设计信号从 SDK/exporter 到 collector、存储和告警/查询的路径，说明统一关联键、高基数、敏感内容、采样、成本和管道故障如何影响观测质量。

## 58.1 题目理解与章节边界

把题目拆为遥测采集/转发、统一数据治理、检索与关联、告警/SLO、事故联动和成本/隐私治理；不重新讲 metric、log、trace 的定义，也不替代训练/推理/Agent 内部诊断章节。

## 58.2 需求澄清与工作负载

澄清用户角色、集群/租户、信号类型、数据速率/峰值、交互与批作业、查询延迟、留存、区域、隐私等级和外部后端。区分告警热路径、在线排障、长期趋势、审计和账单数据的时效及完整性要求。

## 58.3 平台目标与数据契约

定义可发现、可关联、可查询、可治理和管道故障可见等目标。每类数据记录 owner、schema/版本、时间边界、实体键、敏感级别、采样/聚合方式、保留和消费方；区分诊断遥测、审计事件与成本账单证据。

## 58.4 总体架构

设计 instrumentation/agents/exporters、edge collectors、regional gateways、缓冲/队列、治理处理、按信号或负载分离的后端、查询/API、告警/SLO、dashboard 和 incident/change 集成。说明控制面目录/策略与数据面采集/传输/存储职责。

## 58.5 Instrumentation 与采集入口

连接应用 SDK、GPU/系统 exporter、Kubernetes、训练/推理运行时、网关、数据/评估/发布平台。说明上下文传播、资源属性、版本/环境识别、批作业和异步消息的 trace context 与业务 ID 关联；避免将所有信息塞入单一 request ID。

## 58.6 信号目录与 Metric Contract

提供可搜索的指标/事件 schema 目录、owner、单位、instrument/聚合、事件分母、时间窗口、维度和版本治理。仅列少量领域示例，指向第44章的 signal semantics；GenAI semantic conventions 的成熟度需按版本核验。

## 58.7 Ingestion 与 Collector Pipeline

按接收、规范化、处理、导出描述 OTel Collector 或等价管道。说明 receiver/processor/exporter、资源属性、背压、批处理、限流、重试、队列、WAL/消息队列和数据丢弃策略；不能假设多个 pipeline 自动具备独立故障域。

## 58.8 路由、过滤、脱敏和采样

在采集/网关阶段按信号、租户、区域、数据级别和目的地路由；执行 schema 变换、脱敏、过滤、限采和采样。审计事件/计费证据不能简单沿用 trace 采样；采样决策需可解释，并管理 tail sampling 的状态/路由代价。

## 58.9 存储、索引与查询路径

按访问模式区分时序指标、日志检索、trace、事件流、profile 和成本记录的存储/索引。说明标签、索引、时间分区、热冷数据和关联入口的权衡；关注查询 fan-out、超时、部分结果和跨后端授权。

## 58.10 统一关联与实体图

建立 trace/span、request/job/attempt/run/experiment/deployment/model/dataset/tenant/cluster 等稳定关系。使用 trace context、日志 TraceId/SpanId、业务 ID 和版本引用连接信号；用实体映射/事件时间线支持告警向 trace、发布或作业下钻。高基数 ID 不作为无界 metrics label。

## 58.11 训练和推理系统数据接入

接入作业状态、GPU/通信/数据加载、checkpoint/恢复和在线请求阶段数据；领域指标定义与诊断交由第45、46章。采集上下文绑定 job/attempt/rank/step 或 model/endpoint/release 等，但按聚合与检索需要控制维度。

## 58.12 RAG/Agent、评估、模型质量与成本接入

让 RAG/Agent spans、评估 run、质量结果、模型发布事件和账单/资源用量通过稳定引用汇入。说明 prompt、工具参数、文档内容的敏感边界；成本账单不依赖抽样 trace 作为唯一数据源，质量分数也不等于运行健康度。

## 58.13 SLO 与告警

围绕用户或作业目标定义 SLI/SLO、错误预算和 burn-rate 告警；内部资源指标用于定位原因。支持分组、去重、抑制、升级、owner/runbook 和恢复通知；具体窗口/阈值按服务目标、负载和响应能力定义。

## 58.14 Dashboard 与排障工作台

为平台 SRE、训练/推理工程师、数据/模型团队提供不同视图；统一时间范围、租户/服务/版本切片、数据新鲜度/丢弃提示和关联链接。排障顺序从影响范围到变更/状态事件，再到聚合分布、trace/log 样例和资源明细。

## 58.15 高基数与基数预算

解释 label 组合产生时序、ID/用户/prompt/doc 等无界维度的风险。定义指标维度审查、SDK/backend 限制、聚合、采样、trace/log 承载和异常增长治理；不把单一产品实践数字当作通用容量阈值。

## 58.16 隐私、权限与数据隔离

将 prompt、输出、检索文本、工具参数、用户 ID、内容引用和审计数据分级；默认最小采集，敏感内容显式 opt-in、单独授权与留存。说明租户隔离、字段级查询授权、脱敏/删除请求和访问审计；reference URI 也可能暴露元信息。

## 58.17 留存、采样与成本治理

按指标、日志、trace、事件、审计、质量证据和账单设留存/精度/采样策略。区分可重算趋势、短期调试数据、必须保留的审计与财务证据；估算写入、索引、查询、跨区和长期保留成本并按 owner/tenant 归因。

## 58.18 多租户与区域数据面

设计组织/项目/环境隔离、身份传播、限额、区域路由和数据驻留。说明共享 collector/backend 的成本优势与嘈杂邻居/跨租户泄漏风险；跨区复制和全局查询需考虑一致性、延迟、授权和删除要求。

## 58.19 平台可靠性与自我观测

监控 collector 接收/拒绝、队列容量/积压、导出错误、端到端延迟、后端可用性、采样/丢弃量和目录新鲜度。设计故障隔离、重试上限、持久队列/缓冲、数据丢失告警和降级模式；承认遥测系统无法在所有失效下保证零丢失。

## 58.20 Incident 与变更集成

把告警、部署/路由/模型版本变更、训练失败、数据质量事件和人工响应组成有序时间线。连接 incident、owner、runbook、操作和后续行动项；保留证据链接与事件 ID，不将聊天记录作为唯一状态来源。

## 58.21 查询 API 与治理控制面

定义指标目录、schema/版本、查询/下钻、告警规则、采样/留存政策、访问授权、数据导出和审计 API。控制面配置变更需审计、校验兼容性并渐进应用；数据面支持高吞吐采集与后端隔离。

## 58.22 端到端事故走读

以推理延迟告警或训练吞吐下降为例，从 SLO 症状、时间线和最近变更开始，逐步下钻到队列、运行阶段、trace/log 和资源信号。再走读 collector 堵塞/后端中断时的缓冲、丢弃提示、告警及恢复补传/去重。

## 58.23 核心取舍

比较统一 schema 与领域扩展、全量细节与成本/隐私、实时告警与批分析、共享与隔离、集中后端与按信号分库、强缓冲与资源占用、跨区全局查询与驻留约束。

## 58.24 系统设计面试回答框架

按用户/工作负载、采集与 schema、管道/缓冲、存储/查询、关联方式、告警/SLO、权限/成本、多租户和管道自身可靠性组织回答。用一个告警排障和一个 collector 故障串起端到端闭环。

## 58.25 常见误区

纠正“一个大后端存所有信号”“request ID 放进 metrics label”“trace 是成本账本”“全量存 prompt 才能排障”“成功采集就代表平台健康”“SLO 只监控 GPU/CPU”“collector 队列等于零丢失”“一个 dashboard 满足所有角色”等误区。

## 58.26 练习

设计多源遥测管道、metric/schema 目录、request/job/version 关联模型、跨租户隐私策略、collector 堵塞告警、SLO 事件时间线并估算一项留存成本。练习不规定固定 cardinality、采样比例或统一保留天数。

## 58.27 本章小结

总结平台如何把异构遥测数据变成可查询、可关联、受权限和成本策略约束的运维证据，并能观察自身数据丢失/积压；强调诊断遥测、审计/成本证据和模型质量结果具有不同完整性与留存要求。

## 研究来源与边界

- OpenTelemetry Collector architecture、scaling 和 resiliency：接收/处理/导出管线、按负载拆分扩展、队列/WAL/消息队列的恢复边界：<https://opentelemetry.io/docs/collector/architecture/>、<https://opentelemetry.io/docs/collector/scaling/>、<https://opentelemetry.io/docs/collector/resiliency/>。
- OpenTelemetry Logs Data Model：TraceId/SpanId 与日志记录字段的关联语义：<https://opentelemetry.io/docs/specs/otel/logs/data-model/>。
- OpenTelemetry GenAI semantic conventions：敏感内容采集的默认策略、显式选择和当前 convention 版本：<https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md>、<https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/README.md>。
- OpenTelemetry sampling：head/tail sampling 的决策边界与运营代价：<https://opentelemetry.io/docs/concepts/sampling/>。
- Prometheus metric naming practices：高基数维度会扩张时序，指南属于 Prometheus 实践建议：<https://prometheus.io/docs/practices/naming/>。
- Google SRE Workbook：按 SLO/error budget burn rate 设计告警：<https://sre.google/workbook/alerting-on-slos/>。

以上来源用于校准具体项目/标准的对象和行为。本章的统一平台架构、租户边界、存储布局和恢复策略是系统设计方案，不代表存在统一的企业可观测性 schema。信号量、留存、阈值、采样率和 SLO 均由真实工作负载、隐私要求、值班能力和成本预算决定。

## 研究证据记录

本章的来源版本、证据边界和未验证项见[研究记录](../../../research/book23-observability-platform-design-2026-12-02.md)。
