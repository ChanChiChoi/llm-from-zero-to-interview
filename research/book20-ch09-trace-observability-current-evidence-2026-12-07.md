# 第 20 册第 9 章：Trace、日志、回放与可观测性的当前资料与适用边界

核对日期：2026-12-07

本记录保存本章涉及的标准、SDK 文档和工程团队报告。标准定义共同数据语义；SDK 文档只约束相应产品及其版本；工程团队报告是作者对自有系统的经验陈述，不是独立效果实验。章节中的 `task-42` 时间线和指标样例均为教学构造。

## OpenTelemetry Trace、Metrics 与采样

来源：[OpenTelemetry Traces](https://opentelemetry.io/docs/concepts/signals/traces/)、[Trace Data Model](https://opentelemetry.io/docs/specs/otel/trace/data-model/)、[Metrics](https://opentelemetry.io/docs/concepts/signals/metrics/)、[Sampling](https://opentelemetry.io/docs/concepts/sampling/)

- OpenTelemetry 将 Trace 表示为关联的 spans；span 带有操作名、父 span、起止时间、属性、事件、链接和状态。Span event 是附在 span 上、带时间戳的单点记录；links 可表达不能用单一父子关系说明的关联或因果关系。
- Span 状态有 `Unset`、`Ok`、`Error`。`Unset` 是默认值，状态描述 span 这一项操作，不等于 Agent 的业务任务状态或验收结果。
- Metric cardinality 是一条指标所跟踪的不同属性组合数量；OpenTelemetry Metrics SDK 当前文档列出默认上限 2000（可配置）。达到上限后，SDK 将多余组合汇总到 overflow 数据点，总体计数不丢，但按被折叠属性筛选/分组会低估相应子集。
- Head sampling 尽早决定是否采集，便宜但无法根据之后才出现的错误决定是否保留；tail sampling 根据一条 trace 中全部或大部分 span 作决定，可以偏向保留错误或慢运行，但需要状态、缓存和额外处理资源。两种策略可组合，采样会损失部分单次诊断材料，不能作为脱敏机制。

## W3C Trace Context

来源：[W3C Trace Context Recommendation](https://www.w3.org/TR/trace-context/)

- `traceparent` 和 `tracestate` 用于跨服务传递 trace 关联信息，不用于业务认证或授权。规范要求 trace 关联字段不承载个人身份数据；`tracestate` 可能包含供应商数据，应避免放敏感内容。
- 公共入口不应盲目照做来访采样标志。规范讨论了未经限制的采样传播可能造成资源消耗、监控数据污染及观测服务成本风险。

## OpenTelemetry GenAI 语义约定

来源：[Semantic conventions for generative client AI spans](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)

- 文档在 2026-12-07 查看时仍标为 `Development`，不是稳定不变的跨实现合同。
- 约定将模型指令、用户消息、输出及工具定义视为可能敏感且体积较大的内容，建议 instrumentation 默认不采集，确有需要时由用户明确 opt in。生产场景可以把内容存入外部存储，只在 span 保存引用；URI 方案、访问控制、加密和保留策略由应用实现。
- 上述内容采集要求属于持续演进的 GenAI 语义约定；实际 SDK 是否支持以及默认行为需单独核对。

## OpenAI Agents SDK 的 Trace 数据路径

来源：[OpenAI Agents SDK Tracing](https://openai.github.io/openai-agents-python/tracing/)

- 截至核对日，SDK 文档将 `trace_include_sensitive_data` 默认值列为 `True`；generation/function spans 可能包含模型或工具输入输出。开发者可关闭对应采集。
- `add_trace_processor()` 增加额外处理器，但保留默认 OpenAI exporter。默认 provider 将处理器视为独立观察者；一个处理器回调出错时会继续其他处理器。因此，一个先运行但失败的脱敏处理器不能保证默认 exporter 看不到原文。
- 文档建议在依赖脱敏才能发送时替换默认处理器：用应用自有 exporter 将复制、脱敏和发送放在同一条路径，复制、序列化或脱敏失败时丢弃该批数据。
- 这些是当前 Agents SDK 文档与特定实现的行为，不可推广到其他 SDK、版本或自建 exporter。部署时要检查准确版本、处理顺序、后端和错误策略。

## Agent 运行的工程观测实践

来源：[Anthropic, How we built our multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system)

- Anthropic 报告其研究系统使用生产 Trace 排查 Agent 搜索失败，并监控决策模式和 Agent 交互结构，同时不监控单次对话内容以维护隐私。
- 这是 Anthropic 对其自有系统的工程报告；它支持“结构化决策和交互迹象可以辅助排障”的实践观察，不证明纯结构信息可解决所有任务的诊断，也不提供跨团队的独立效果比较。

## 日志数据最小化

来源：[OWASP Logging Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html)

- 日志应排除或遮蔽不应保存的敏感内容，并为日志机密性、完整性、可用性和访问权限制定控制。具体字段、保留周期和敏感数据分类要由系统的数据治理要求决定。

