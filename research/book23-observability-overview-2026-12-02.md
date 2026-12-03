# 第23册第44章研究记录：AI Infra 可观测性总览（2026-12-02）

## 范围与方法

- 范围：OpenTelemetry signals 与 metrics/log/trace/event 语义、Prometheus 时间序列/高基数/直方图、SRE SLI/SLO 告警方法，以及 GenAI 指标的当前成熟度。
- 来源优先级：OpenTelemetry、Prometheus、Google SRE 官方规范和文档；不据此宣称任一具体企业平台的指标布局。
- 读者起点：已有训练、推理和平台基础，需要将工作负载观测与故障定位、SLO、成本治理连接起来。
- 证据边界：标准语义、SDK 行为、后端行为不是一回事；文中的产品示例需标版本/状态。没有运行 exporter、建立 trace 或做生产 benchmark。

## 研究发现及正文处理

| 主题 | 核验发现 | 正文决定 |
| --- | --- | --- |
| Observability 概念 | OTel primer 将可观测性描述为从外部观察系统、针对未知问题提问与排障；需要足够 instrumentation。 | 44.0–44.1 以要解决的问题组织信号，不把“装了监控”当成全部。 |
| Signal 状态 | OTel Signals 当前列 traces、metrics、logs、baggage；Events 是特定类型 log，当前处于开发/提案阶段，profiles 也未定为稳定核心信号。 | 44.5–44.8 将领域状态事件纳入运维时间线，但不声称 OTel Event 是成熟通用 signal。 |
| Metrics model | OTel 指标有 instrument/event、time series 与 OTLP stream 层，支持 counter、gauge、histogram 和 exponential histogram；metrics SDK cardinality limit 可产生 overflow attribute。 | 44.2–44.4 解释类型、聚合、边界和属性位置；不规定跨系统统一时间序列上限。SDK overflow 属于实现行为，可作为例子，不写成数据绝无丢失。 |
| Metric/trace link | OTel exemplar 可附 trace_id/span_id 和测量值，帮助从指标定位样例 trace；它不是每条观测的完整索引。 | 44.8 说明 exemplar 的抽样/代表性边界。 |
| Prometheus label 基数 | 每个 label-name/value 组合形成时间序列，ID、邮件等无界值会使存储和查询成本急增。Prometheus naming/practices 是社区建议，不是所有 metric backend 的硬规范。 | 44.4 把高基数字段放入受控日志/trace/事件引用；有界属性只按查询需求保留。引用 Prometheus 指南时注明其为实践建议。 |
| 直方图和分位数 | Prometheus histogram 将观测按桶汇总，可在后端基于桶估算聚合分位数；summary 可在客户端算 quantile 但难以跨实例聚合。尾部分位数受 bucket/resolution 与窗口影响。 | 44.3 解释分布和聚合取舍，不宣称 p99 精确或因果解释；具体桶依负载与成本选择。 |
| Logs | OTel log record 含 Timestamp、ObservedTimestamp、TraceId、SpanId、Severity、Body、Resource、Attributes、EventName。JSON 本身不保证 schema 稳定；结构化日志更易关联和规模化查询。 | 44.5 给字段语义；事件可作为有稳定 EventName 的 log record 表达，业务事件是否进入独立事件存储是架构选择。 |
| GenAI metrics | 当前 OpenTelemetry semantic-conventions-genai 仓库列有 client operation duration、token usage、time to first chunk / time per output chunk、server request duration、time to first token、per-output-token 等指标，均标为 Development。各指标对 client/server、chunk/token、开始/结束边界有具体定义。 | 44.10 只用作互操作方向示例，注明 Development 和测量边界；不把 TTFT 与首 chunk 或 TPOT 与每 chunk 时间视为完全同义。 |
| AI 专属自定义信号 | 训练吞吐、loss、GPU利用率、KV cache、数据质量、eval 分数、RAG/Agent 结果与成本通常跨应用/运行时/供应商提供，名称/窗口/定义可能不同。 | 44.9–44.13 将其作为平台 metric contract 的领域实例，要求版本、单位、样本范围和采集源，不伪称均有稳定标准命名。 |
| SLO 告警 | Google SRE Workbook 以用户影响的 SLI 和错误预算 burn rate 设计告警，展示多窗口 burn rate；推荐值是场景起点，不是普适阈值。 | 44.14–44.15 区分 SLI/SLO/诊断信号，提示按服务目标与值班能力设置告警。训练/批任务需 job-level SLIs。 |

## 来源

1. OpenTelemetry, Signals: https://opentelemetry.io/docs/concepts/signals/
2. OpenTelemetry, Observability primer: https://opentelemetry.io/docs/concepts/observability-primer/
3. OpenTelemetry, Metrics: https://opentelemetry.io/docs/concepts/signals/metrics/
4. OpenTelemetry, Metrics Data Model: https://opentelemetry.io/docs/specs/otel/metrics/data-model/
5. OpenTelemetry, Logs: https://opentelemetry.io/docs/concepts/signals/logs/
6. OpenTelemetry, Logs Data Model: https://opentelemetry.io/docs/specs/otel/logs/data-model/
7. Prometheus, Metric and label naming: https://prometheus.io/docs/practices/naming/
8. Prometheus, Instrumentation practices: https://prometheus.io/docs/practices/instrumentation/
9. Prometheus, Histograms and summaries: https://prometheus.io/docs/practices/histograms/
10. Google SRE Workbook, Monitoring Systems with Advanced Analytics: https://sre.google/workbook/monitoring/
11. Google SRE Workbook, Prometheus Alerting: Turn SLOs into Alerts: https://sre.google/workbook/alerting-on-slos/
12. OpenTelemetry GenAI Semantic Conventions, metrics YAML (live source; consulted 2026-12-02): https://github.com/open-telemetry/semantic-conventions-genai/blob/main/model/gen-ai/metrics.yaml

## 未验证范围

- 未检查任何具体 OTel SDK、collector/exporter、metric backend 的版本配置、限额或数据保留行为。
- GenAI metric convention 是动态的 development 文档；集成时必须固定 commit/release，复核字段状态和边界。
- 本研究未建立通用 GPU/NCCL/训练 goodput 或在线质量阈值；这些应按 workload、采集源、硬件/软件版本和服务目标验证。
- 采样带来的代表性、成本与隐私取舍属于平台策略，不存在可由单一固定比例覆盖的通用最优值。

