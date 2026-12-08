# 第 22 册第 44 章：工具、检索、记忆与 Agent Runtime 协同——研究证据

研究日期：2026-12-08

本记录保存本章正文修订所用的来源事实和适用边界。章节修改与验收状态记录于 `progress/`。

## 主要证据

### Model Context Protocol：Resources 与 Tools

- 来源：[MCP Specification — Resources (2026-07-28)](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)；[MCP Specification — Tools (2026-07-28)](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)
- 证据：Resources 以 URI 标识共享数据，供 Host 按应用需要纳入上下文；Tools 是可由模型请求调用的能力。协议为两种对象定义不同接口，但不规定 Host 必须采用哪一种用户交互方式，也不意味着所有 Tool 都有写入副作用。Tool 结果可包含文本、结构化内容、Resource links 或嵌入的 Resource。
- 章节用途：支撑 Resource、Tool 和 RAG 上下文的区分；说明实际副作用、权限和上下文选择仍要看 Host 与服务端实现。
- 边界：协议版本标为 2026-07-28；接口语义可能随版本变化，部署时应核对协商使用的版本和服务端合同。

### OpenAI Agents SDK：运行循环

- 来源：[OpenAI Agents SDK — Running agents](https://openai.github.io/openai-agents-python/running_agents/)
- 证据：该 SDK 的 Runner 循环会调用当前 Agent；模型输出若包含工具调用则执行工具、追加结果并再次调用；输出达到最终结果条件时结束；运行可由 `max_turns` 限制。文档描述的是 SDK 行为。
- 章节用途：作为一个具体例子说明 Runtime 怎样组织模型—工具—结果的多轮控制流和停止条件。
- 边界：该循环不是 MCP 或 Agent Runtime 的跨产品标准，章节将其明确标成 SDK 示例。

### LangGraph：Memory 的线程内外区分

- 来源：[LangChain Docs — Memory overview](https://docs.langchain.com/oss/python/concepts/memory)
- 证据：文档把短期记忆描述为 Agent state 中的线程级信息，通过 thread-scoped checkpoints 持久化；长期记忆通过 store 跨线程保存和读取。
- 章节用途：说明任务状态与跨会话复用信息在应用中可以采用不同保存范围。
- 边界：这是 LangGraph 的框架概念与接口，不是跨框架统一的 Memory 标准，也不代替组织对权限、时效、删除和审计的设计。

### Anthropic：Workflow 与 Agent 的设计取舍

- 来源：[Anthropic — Building effective agents](https://www.anthropic.com/research/building-effective-agents)
- 证据：文章区分预设工作步骤的 Workflow 与模型动态决定下一步的 Agent，并提出按任务是否能分解、是否需要动态决策来选择结构；多轮搜索是其讨论的可选场景之一。
- 章节用途：支撑固定检索管线与 Agent 驱动检索应按任务需要取舍，而不是默认使用更复杂的模式。
- 边界：这是 Anthropic 的工程建议，不是适用于所有模型、数据和成本设置的普遍性能定律。

### RAG 原始研究

- 来源：[Lewis et al., “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks” (NeurIPS 2020)](https://arxiv.org/abs/2005.11401)
- 证据：论文提出将生成模型与外部检索内容结合的 RAG 架构，并在知识密集型任务上研究它。论文中的模型、语料和训练设置是特定研究实现。
- 章节用途：支撑 RAG 的基础解释，即外部检索内容可在生成时作为额外依据。
- 边界：论文架构不等于现在所有企业“知识库问答”产品的固定组件或效果保证；本章不把该研究结果外推至当前具体系统。

