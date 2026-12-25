# 工具调用追踪、审计、隐私与评估证据

研究日期：2026-12-07

适用范围：第二十二册第十四章。核对 trace/span 标识关系、OpenTelemetry GenAI 工具执行字段、trace 采样与缺失、W3C 追踪头隐私、审计和载荷治理，以及单次 trace 与重复评估的用途差别。

## 检索范围

本轮直接阅读 W3C Trace Context、OpenTelemetry 官方 trace data model、sampling 文档和 GenAI Execute Tool semantic convention、OWASP Logging Cheat Sheet、OpenAI Evaluate agent workflows 官方文档，以及 UC Berkeley 分布式系统 record/replay 技术报告。章节中的 `task-57`、`call-92`、`exec-203` 和订单查询均为合成教学例子；没有接入真实追踪后端或重放生产请求。

## 来源与证据边界

| 来源 | 资料类型与核对范围 | 可支持的结论 | 不支持的结论 |
| --- | --- | --- | --- |
| [OpenTelemetry Traces Data Model](https://opentelemetry.io/docs/specs/otel/trace/data-model/) | OpenTelemetry 官方数据模型；Trace ID、Span ID、Parent Span ID、trace completeness | 一条 trace 中的 descendant spans 共享 Trace ID；每个 child span 有自己的 Span ID 并引用 Parent Span ID；采样、丢数、延迟到达或局部查询可能使收集结果缺少 root 或中间 span；传播 trace context 与导出 span 数据是不同操作。 | 一个 Trace ID 或 sampled 标志不能保证后端已收到完整 trace，也不能证明业务操作已执行或成功。 |
| [W3C Trace Context](https://www.w3.org/TR/trace-context/) | W3C Recommendation；HTTP `traceparent`、`tracestate` 和隐私 | 追踪头用于 trace correlation；规范禁止把个人身份或其他敏感信息放入这些字段，并说明它们可带来跨请求关联风险。 | 不定义各厂商/provider/tool/task 的业务 ID 映射，也不认证用户或授权请求。 |
| [OpenTelemetry GenAI Execute Tool semantic convention](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/execute-tool.md) | OpenTelemetry GenAI 官方 convention 文档；执行 span、属性和字段要求级别 | 工具执行 span 可使用 `gen_ai.operation.name`、`gen_ai.tool.name`、仅在 provider 提供时的 `gen_ai.tool.call.id`、可用时的 conversation ID；错误有对应 `error.type`；arguments/result 是 opt-in 并注明可能含敏感数据。网页当前显示 `Development`。 | 不能将演进中的约定写成所有供应商协议的必填日志格式，也不能假设 provider 一定提供工具调用 ID。 |
| [OpenTelemetry Sampling](https://opentelemetry.io/docs/concepts/sampling/) 与 [Traces Data Model](https://opentelemetry.io/docs/specs/otel/trace/data-model/) | OpenTelemetry 官方采样说明与数据模型；head/tail sampling 和 trace 缺口 | 采样影响哪些 span/trace 被保留；head sampling 不会先查看完整 trace，导出或采集缺口也可能造成 fragment。 | 不能从“trace 未找到”推出该工具没有执行；采样策略和后端数据完整性需按部署核查。 |
| [OWASP Logging Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html) | OWASP 应用日志指南；日志用途分离、审计轨迹、敏感字段和保护 | 运行诊断、审计和交易日志通常用途不同，可分别规划；特定 PCI DSS 审计日志示例以时间顺序和可追溯交易支持复核；access token、密码、敏感个人数据等通常应从日志中排除、遮盖、散列或加密，日志也应防止未授权访问、修改和删除并按义务处理留存。 | 不为所有 Agent 应用规定统一审计字段、retention 年数或 trace 数据采集强度；也不保证任意日志天然具备不可抵赖性。 |
| [OpenAI：Evaluate agent workflows](https://developers.openai.com/api/docs/guides/agent-evals) | OpenAI 官方评估指南；trace 检查与重复评估 | 单次 trace 可用于诊断具体运行中工具选择、参数或审批步骤；观察到的失败可转成代表性测试样例，执行同一批用例以检查变更前后回归。 | 单次 trace 不能推出总体成功率或因果效果；该指南的 SDK/API 操作属于 OpenAI 产品实践。 |
| [UC Berkeley EECS-2024-4：Application-Integrated Record-Replay of Distributed Systems](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2024/Archive/EECS-2024-4.pdf) | Berkeley 技术报告；分布式系统 logging、tracing 和 record/replay 之间的故障复现权衡 | 报告讨论日志和追踪对故障路径的可见性取决于记录位置/字段，选择性追踪可能遗漏特定故障；更强的 record/replay 可以保存更多执行所需上下文，但涉及记录开销与实现条件。 | 该报告针对分布式系统和其 aiRR 设定，不是 Agent 追踪的标准，也不能推导所有 record/replay 方案具有相同性能成本。 |

## 教学例子边界

`task-57`、`call-92`、`exec-203` 和服务 span 的映射只是说明不同系统 ID 需要显式关联的合成例子。实际项目应核对 provider 是否给出 call ID、执行器如何分配执行 ID、消息队列是否改变 trace parent、哪些服务被采样，以及审计来源是否位于实际授权和副作用执行边界。记录 arguments/results、完整模型提示或 replay payload 前，应由数据分类、访问权限、采样/留存和合规要求决定；不能把 trace 完整、审计充分或可重放当成一个结论。
