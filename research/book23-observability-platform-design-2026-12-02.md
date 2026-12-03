# 第23册第58章研究记录：AI Infra 可观测性平台设计

研究日期：2026-12-02。本文记录本次为统一 AI Infra 可观测性平台设计核验的官方文档和适用边界，不记录章节修改日志或进度。

## 核心发现

1. **Collector 是可组合管道，不是天然可靠的消息总线。** OpenTelemetry Collector 以 receivers、processors、exporters 组成 pipeline；处理器可变换或丢弃数据。同一 receiver 接入多个 pipeline 时会共享接收实例并 fan-out；同步传播中一个慢 processor 可能阻塞其他相关 pipeline。应根据吞吐和故障隔离目标拆分信号/负载。[Collector architecture](https://opentelemetry.io/docs/collector/architecture/)
2. **遥测转发可缓冲重试，但缓冲存在边界。** Collector exporter 的内存队列、指数退避重试、持久队列/WAL 和消息队列可以按可靠性需要组合；队列满、重试窗口结束、磁盘故障或后端长期不可用仍可能导致数据丢失。Collector 文档建议监控拒绝数据、队列容量/大小等自指标并按负载扩缩。[Collector resiliency](https://opentelemetry.io/docs/collector/resiliency/)、[Collector scaling](https://opentelemetry.io/docs/collector/scaling/)
3. **Trace sampling 有代表性和完整性取舍。** OpenTelemetry 区分尽早决策的 head sampling 与依据整条/大部分 trace 决策的 tail sampling；tail sampling 可利用慢/错等结果信号，但需要状态和资源，并要求同一 trace 的 spans 被路由到能共同决策的采样器。采样不适用于不可丢失的审计/财务证据。[Sampling](https://opentelemetry.io/docs/concepts/sampling/)、[Agent-to-gateway tail sampling pattern](https://opentelemetry.io/docs/collector/deploy/other/agent-to-gateway/)
4. **GenAI 内容字段敏感且可能体量很大。** 当前 OpenTelemetry GenAI semantic conventions 文档建议默认不捕获 instructions、inputs、outputs，需 opt-in；生产场景可将内容存入受控外部存储并在 span 记录引用，但引用本身也可能泄露存储元信息。GenAI conventions 当前标为 Development，应核对集成所固定的版本。[GenAI spans](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)、[GenAI conventions README](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/README.md)
5. **日志与 trace 可通过上下文直接关联。** OpenTelemetry Logs Data Model 定义 Timestamp/ObservedTimestamp、TraceId、SpanId、Resource、Attributes 和 EventName 等字段；有 SpanId 时应同时有 TraceId。现有日志格式不一定全部承载这些字段，因此采集转换应保留而非臆造上下文。[Logs Data Model](https://opentelemetry.io/docs/specs/otel/logs/data-model/)
6. **Prometheus 的基数警告是特定后端实践指导，不是普适数值上限。** 每组 label 值组合形成一个时间序列；无界 user/request/prompt 等字段会增加存储和查询成本。Prometheus 文档提供的是其 metric label 命名与实践建议，其他后端成本模型和产品限额可能不同。[Metric and label naming](https://prometheus.io/docs/practices/naming/)
7. **SLO burn-rate alerting 是目标驱动方法，非固定阈值表。** Google SRE Workbook 用相对 SLO 消耗速度定义 error-budget burn rate，并讨论检测速度/精确度等取舍；示例中的数值依赖服务 SLO 窗口和团队愿意消耗的预算比例。[Prometheus Alerting: Turn SLOs into Alerts](https://sre.google/workbook/alerting-on-slos/)

## 工程归纳与边界

- 以“按信号、负载、敏感级别、区域分路由”作为统一平台设计，是为避免一个 collector/backend 成为所有工作负载的共同瓶颈；具体拆分要由测量后的容量和团队运维能力决定。
- 诊断 telemetry、审计事件、成本账单和模型质量评估具有不同的完整性、延迟、采样与留存要求；trace sampling 不能直接用作账单或合规记录的唯一来源。
- Trace ID、Span ID、job/attempt/run、ModelVersion、Deployment 等是不同身份域。统一关联应保留边界和版本引用，不把所有 ID 变成 metrics label。
- SLO 的目标、错误预算、窗口、good event 判定、告警阈值、采样比例、保留期限、跨租户隔离和区域路由均需按服务/组织条件确定。
- 本研究未连接任何遥测后端、做 collector 压测、校验具体 GenAI SDK 的 schema 实现或测量基数成本；正文给出系统设计方法，不构成容量承诺。
