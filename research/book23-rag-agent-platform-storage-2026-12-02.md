# 第23册第43章研究记录：RAG/Agent 知识库、工具与 Trace 存储

- 检索日期：2026-12-02
- 范围：知识库与来源生命周期、Agent 工具定义/执行、trace/span、跨服务关联、回放、durable run state、memory、隐私、sampling、审计和成本归因。
- 读者：已有大模型训练/推理基础、需要构建平台与系统设计能力的 AI/ML 工程师。
- 检索方式：官方协议、标准、框架文档及相关语义约定；同时检查课程/tutorial/公开技术讲解材料，用于选择初学者可以追踪的状态路径。
- 证据边界：未连接或运行任何具体 Agent/RAG 平台。本章的架构建议是跨来源的工程归纳，协议字段与 SDK 行为仅作为注明版本的实现例子。

## 核心发现及正文决定

| 主题 | 核验发现 | 正文处理与证据范围 |
| --- | --- | --- |
| 资产边界 | RAG/Agent 运行既有知识库和工具定义等配置资产，也有来源文档与派生片段、长任务持久状态和 trace/audit 证据。可观测 trace 记录操作，不自动持有后续恢复所需的完整状态或外部依赖。 | 43.1、43.15–43.19 区分配置、内容、运行状态和观测证据；后两类在具体实现中可以关联但不能相互替代。 |
| 知识与引用链 | 文档/内容版本、解析和分块会影响 retrieval 结果；Citation 需要回到生成时的内容版本和位置。第42章已讲向量索引，不在本章重复 ANN 机制。 | 43.2–43.10 聚焦源同步、权限传播、prompt assembly 和 citation lineage；删除/撤权跨派生层清理是工程要求，具体传播机制产品相关。 |
| Trace 和 Span | OpenTelemetry 将 span 视作某个操作的记录，可用父子关系和 trace context 在服务间关联；W3C Trace Context 定义 traceparent/tracestate 的 HTTP 传播格式。Trace 是可观测数据结构，不等同 run-state checkpoint。 | 43.15–43.18 讲 trace 图、跨服务关联与复放边界。trace ID 不作身份/授权 token。 |
| GenAI 语义 | OpenTelemetry GenAI 语义约定包含 Agent、workflow、retrieval、tool execution 等操作与模型/用量属性；当前一般注册表指出相关条目已迁至 GenAI convention repo，部分 well-known operation 值标为 Development。提示、查询、工具参数/结果可能含敏感内容。 | 43.16 作为可互操作字段参考，不把其视作固定成熟 API，要求关联 instrumentation/convention 版本并默认最小采集。 |
| MCP Tool 契约与版本 | MCP 2026-07-28 规范将工具作为有名称、描述和 JSON Schema input/output 的服务能力；工具注解需按信任边界处理，服务器负责输入验证、访问控制、限流和输出清洗，客户端应对敏感动作提供确认。该版本的协议不依赖隐式跨调用会话状态；需跨调用状态的 server 应返回显式 handle，后续调用继续提供它。 | 43.12–43.14 明确协议版本日期，区分 schema、授权、审批和幂等，不把协议 schema 等同权限控制或通用产品契约。 |
| MCP 工具错误 | 规范区分 JSON-RPC/协议层错误与可供模型调整输入的工具执行错误；对输入校验、业务失败和 API failure 的恢复策略不同。 | 43.14 根据错误类型决定是否可重试，并特别说明超时不能证明副作用未发生。 |
| Agent tracing 实例 | OpenAI Agents SDK 把一次 runner/workflow 作为 trace，并为 model generation、function tool、guardrail、handoff 等操作创建 span；其文档也有 tracing payload 开关、导出 flush 行为和 Zero Data Retention 条件。 | 43.16 只将其作为产品实例，不把默认记录行为外推至其他平台。 |
| Run state / human approval | OpenAI Agents SDK 的 RunState 可序列化含运行输出与中断/审批状态的 snapshot；文档提醒可信存储、版本标记、不要接受客户端替换的运行快照，并建议有副作用操作使用目的地支持的稳定幂等键。 | 43.19、43.14 使用其佐证持久状态、schema 版本和重复副作用处理；具体字段仅适用于该 SDK。 |
| Sampling | OpenTelemetry 文档区分 head 与 tail sampling：head 在请求开始阶段决定，低开销但不能按最终错误筛选；tail 可在完整 trace 后据错误/延迟筛选，代价是缓冲、状态和运维。按 trace ID 的概率采样可以保留整条 trace，而非随机丢 span。 | 43.23 解释代价和证据完整性，删除固定采样率、固定脱敏阈值和通用 retention 天数。 |

## 来源

1. W3C, “Trace Context” Recommendation：https://www.w3.org/TR/trace-context/
2. OpenTelemetry, “Trace semantic conventions”：https://opentelemetry.io/docs/specs/semconv/general/trace/
3. OpenTelemetry, “Gen AI attribute registry”（当前版本 1.45.0，部分条目指向 GenAI conventions repository）：https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/
4. OpenTelemetry, “Sampling”：https://opentelemetry.io/docs/concepts/sampling/
5. Model Context Protocol, “Specification, 2026-07-28”：https://modelcontextprotocol.io/specification/2026-07-28
6. Model Context Protocol, “Tools, 2026-07-28”：https://modelcontextprotocol.io/specification/2026-07-28/server/tools
7. Model Context Protocol Blog, “The 2026-07-28 Specification”：https://blog.modelcontextprotocol.io/posts/2026-07-28/
8. OpenAI Agents SDK, “Tracing”（动态官方文档，检索于 2026-12-02）：https://openai.github.io/openai-agents-python/tracing/
9. OpenAI Agents SDK, “Run State”（动态官方 API 文档，检索于 2026-12-02）：https://openai.github.io/openai-agents-python/ref/run_state/
10. OpenAI Agents SDK, “Human in the loop”（含 state storage、approval 和幂等处理建议）：https://openai.github.io/openai-agents-python/human_in_the_loop/
11. LangChain, “LangSmith Observability / Tracing” 文档，作为 run/span 组织和 RAG/Agent 跟踪的行业解释入口：https://docs.langchain.com/langsmith/observability

## 证据边界和未核项

- MCP 2026-07-28 是本轮检索到的当前规范修订；实际连接器、SDK 和部署可能仍支持较旧协议版本，正文没有把新字段当成跨版本通用接口。
- OpenTelemetry GenAI 语义约定仍持续演进，且检索到的通用属性登记页标记部分字段迁往 GenAI convention repository；集成时应固定语义约定/SDK 版本并复核状态。
- SDK trace 默认可能采集模型或工具输入输出，是否关闭及何时导出均是产品实现行为，不代表平台默认策略；正文推荐按字段和环境做采集控制。
- 回放是否确定取决于模型 API、随机性、provider 更新、检索快照、外部工具状态和时间等条件；本轮没有任何端到端回放实验。
- 没有建立通用的 trace 完整率、敏感字段脱敏率、最大保留时间或成本门槛；应根据业务 SLO、合规要求、数据目的和运行负载制定。

