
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
