
# 第 20 章研究记录：训练日志、指标、事件与状态追踪（2026-12-02）

## 研究问题
核验 OTel 信号与 event 的边界、Prometheus 指标类型及 label/cardinality 成本、Kubernetes Job 控制器与训练平台状态机的关系、MLflow 实验追踪范围和 PyTorch profiler 能力；重审旧稿中机械覆盖率与计时相加公式。

## 主要发现
1. **OpenTelemetry signals** 当前列出 traces、metrics、logs、baggage；events 被描述为一种特殊日志类型，且 Signals 页面将 events / profiles 标为开发或提案阶段。因此，平台可定义自己的领域生命周期事件，但不应把该领域对象直接等同于所有后端一致支持的独立 telemetry signal。[OTel Signals](https://opentelemetry.io/docs/concepts/signals/)、[OTel Logs](https://opentelemetry.io/docs/concepts/signals/logs/)
2. **Prometheus metric types**：counter 累计增加、可因重启归零；gauge 表示可上下变动的当前值；histogram 记录观测分布；summary 在客户端计算滑窗分位数。指标分类应匹配问题与查询方式。[Prometheus Metric Types](https://prometheus.io/docs/concepts/metric_types/)
3. **指标 cardinality** 由每个指标的唯一属性组合数驱动内存/存储成本。每 rank 观察有诊断价值，但 job/attempt/rank/step 等高变化标签组合会迅速扩大时间序列规模，应选择性采集、聚合、限制维度和设置留存。[OpenTelemetry Metrics](https://opentelemetry.io/docs/concepts/signals/metrics/)、[Prometheus Instrumentation Practices](https://prometheus.io/docs/practices/instrumentation/)
4. **Kubernetes Job** 控制器按 Job/Pod API 语义处理失败、replacement、backoff 和终态；这些字段并不自动代表“训练已从 checkpoint 恢复”。训练平台应保存自己的 job/attempt 视图，并关联底层 Job、Pod 和 worker 事件。[Kubernetes Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/)
5. **MLflow Tracking** 用 run 记录参数、指标、运行元信息和 artifacts；它补充实验结果追踪，不替代面向 job/attempt/rank 和调度生命周期的实时运维观测。[MLflow Tracking](https://mlflow.org/docs/latest/tracking/)
6. **PyTorch Profiler** 可观察 CPU/设备活动、算子和 kernel、形状/内存等信息，并支持 schedule 只采集长训练过程中的指定窗口；启用形状/调用栈等记录会产生额外开销，trace 需按需采集。[PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html)
7. step wall-clock latency 与各子阶段的 profiling 时间不能简单求和，因为流水、异步 I/O、GPU kernel 与通信可以重叠。分解分析应依据同一时间轴上的 profile/trace 或明确定义的互斥阶段。
8. checkpoint freshness 可作为某些运行策略下的运维信号，但阈值应来自作业容忍的数据损失、保存策略和最近事件；固定年龄并不适合所有作业。

## 对正文的修订决定
- 将 logs、metrics、domain events、traces、profiles、experiment tracking 分层定义，明确它们的存储和采集语义不同。
- 使用 job/attempt/worker/rank/step/run 等关联键，同时分别说明 Prometheus label 基数风险。
- 不把单个 rank 日志率、事件迁移率、trace 阶段覆盖率形式化为统一验收门槛。
- 删除 step time 各部分机械求和、固定指标阈值、固定留存天数和 16 条坏样本 demo。
- 把 K8s Job 控制器状态、平台训练状态、launcher retry 和应用 checkpoint resume 拆开说明。
- 以任务目标/SLO/资源预算/安全要求来定义告警与留存策略。

## 来源与未验证边界
来源为 OpenTelemetry、Prometheus、Kubernetes、MLflow 与 PyTorch 官方文档，截至 2026-12-02 检索。未在仓库接入具体遥测后端、运行 profiler 或验证指标成本；正文提供的是架构与建模建议，不是经压测的平台容量参数。

## 2026-12-08 复核补充

1. **OpenTelemetry Signals 与 Logs** 当前页面列出 traces、metrics、logs、baggage；Events（特定类型的 log）和 Profiles 标为开发或提案阶段。Logs 文档说明 event 是一种 log，且 JSON 格式本身不保证字段 schema 稳定；结构化日志需要稳定的字段名、类型和语义。Context propagation 可将 trace/span context 跨进程和服务传递，并支持日志与 trace 的关联。[OTel Signals](https://opentelemetry.io/docs/concepts/signals/) [OTel Logs](https://opentelemetry.io/docs/concepts/signals/logs/) [Context Propagation](https://opentelemetry.io/docs/concepts/context-propagation/)
2. **OpenTelemetry Metrics** 的 cardinality 是唯一属性组合数。SDK 为属性组合维护聚合状态，因此高 cardinality 会增加内存成本；官方 SDK 可设置 cardinality limit，达到上限后可能将测量归并到 overflow 数据点并丢弃部分属性，按属性过滤/分组的查询会受到影响。[OTel Metrics](https://opentelemetry.io/docs/concepts/signals/metrics/)
3. **Prometheus metric types** 当前文档说明 Counter 单调递增或在重启时归零，Gauge 可上可下，Histogram 按桶记录观测及计数/总和，Summary 在采集端暴露时间窗口分位数及计数/总和。Prometheus 对部分传统类型的处理与客户端 API/ exposition 语义有区别，不能在架构说明中将这些概念过度简化为后端强制静态类型。[Prometheus Metric Types](https://prometheus.io/docs/concepts/metric_types/) [Histograms and Summaries](https://prometheus.io/docs/practices/histograms/)
4. **Kubernetes Job** 控制器按 Pod/Job API 处理失败、重试、backoff 和终态；官方文档明确说明，即使并行度和 completions 均为 1、Pod restartPolicy 为 Never，同一个程序也可能被启动两次。Job 的重试或 Pod replacement 不能证明训练程序已加载 checkpoint。[Kubernetes Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/)
5. **PyTorch Profiler 2.15** 可观察模型算子、CPU/device 活动、输入形状、调用栈等，并支持以 wait/warmup/active/repeat 调度采集训练步骤窗口；详细采集有额外开销，应按需打开。[PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html)
6. **MLflow Tracking** 的 run 记录参数、指标、时间等元数据和 artifacts，Tracking API 支持记录实验输入数据集信息。平台仍需要显式关联 job/attempt、运行拓扑、rank 日志和平台事件。[MLflow Tracking](https://mlflow.org/docs/latest/tracking/) [MLflow Tracking API](https://mlflow.org/docs/latest/tracking/tracking-api/)

本轮未接入遥测后端、运行训练、profile 采集或 cardinality 压测。Prometheus、OpenTelemetry、Kubernetes、MLflow 和 PyTorch 具体行为以运行环境锁定版本的官方文档为准；正文的仪表盘、事件 schema 和采样建议属于平台设计方法，不构成具体存储容量、阈值或成本承诺。
