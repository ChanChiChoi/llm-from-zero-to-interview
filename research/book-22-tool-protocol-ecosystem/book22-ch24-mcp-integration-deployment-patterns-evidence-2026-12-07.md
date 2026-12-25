# 第二十二册第 24 章：MCP 集成与部署模式证据

核验日期：2026-12-07

## 本章新增核验点

1. MCP 聚焦 AI 应用与 Server 间的 context exchange，不规定 Host 如何使用模型或管理上下文。Host 可连接一个或多个 Server，通常为每个 Server 建立对应的 Client；data layer 定义 JSON-RPC 方法与 primitives，transport layer 负责连接、消息封装与认证。
2. 当前协议的 stdio transport 由 Client 启动 Server 子进程，stdin/stdout 承载换行分隔的 JSON-RPC 消息，日志写 stderr，stdout 不得混入非协议文本。Streamable HTTP 对每条 Client 请求用独立 POST；可返回 JSON 或针对该请求的 SSE 流。
3. Streamable HTTP `2026-07-28` 修订移除 GET stream 和协议 session；跨请求业务状态需由应用显式管理。Local stdio 与远程 HTTP 的消息合同一致，但进程权限、身份、网络、服务生命周期及可观测性边界不同。
4. MCP 工具错误分为协议请求结构问题与可行动的工具执行错误；Adapter/Gateway 映射时应保留来源和错误类别。副作用调用的超时不等于下游未执行，是否安全重试取决于下游幂等合同。
5. 多 Server 组合会出现同名工具，Host 可应用层添加命名空间并保存回源映射；名称前缀不是 MCP wire contract 的强制形式。OpenAI Agents SDK 以可选 Server 前缀为当前产品实现例子，调用时映射回原始 Server 和 tool name。
6. arXiv v2 研究将 Proxy Aggregator 归为其小样本分类之一，样本为 15 个独立 Server；v2 撤回 v1 中无法追溯的工具数量分析。该论文可用于模式发现，不能作为行业采用比例、固定工具数阈值或普遍最佳架构依据。
7. Cloudflare 公开其内部集中维护远程 Server 模板/门户的案例；AWS Prescriptive Guidance 把本地、远程和 Gateway 并列并说明各有取舍。这些是特定组织/厂商实践，不证明单一架构适合所有组织。

## 主要证据

| 证据级别 | 来源 | 支持的结论 |
| --- | --- | --- |
| A：当前协议概览 | [MCP Architecture Overview 2026-07-28](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture) | MCP 范围、Host/Client/Server、一个 Host 管理多个 Clients、data/transport layer 区别。 |
| A：当前协议规范 | [stdio transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio) | 子进程生命周期、stdin/stdout framing、stderr 日志与 stdout 限制。 |
| A：当前协议规范 | [Streamable HTTP transport](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http) | 每请求 POST、JSON/SSE 响应、版本修订和传输安全边界。 |
| A：当前协议规范 | [MCP Tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) | Tool 描述、用户可见交互建议、协议错误与工具执行错误分类。 |
| A：官方 SDK 文档 | [OpenAI Agents SDK MCP](https://openai.github.io/openai-agents-python/mcp/) | 工具 namespacing/Server name prefix 与原工具名回映的一种实现方式。 |
| B：同行预印本/行业经验论文 | [MCP Server Architecture Patterns v2](https://arxiv.org/abs/2606.30317) | 基于 15 个独立 Server 的模式分类；v2 撤回 v1 不可追溯的工具数分析。 |
| B：厂商内部案例 | [Cloudflare Enterprise MCP](https://blog.cloudflare.com/enterprise-mcp/) | Cloudflare 组织自行采用集中团队、远程 Server 模板和 Portal 的实践示例。 |
| B：厂商实践指南 | [AWS MCP Hosting Strategy](https://docs.aws.amazon.com/prescriptive-guidance/latest/mcp-strategies/mcp-hosting-strategy.html) | Local、remote、gateway 三种部署选项及其差异；无单一通用拓扑。 |
| A：工程实践资料 | [AWS Builders’ Library: Idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/) | 响应超时后重试的副作用风险及幂等合同的必要性。 |

## 边界

- 2026-07-28 transport 行为与 SDK 产品例子可能随版本变化；引用只说明当前核验到的合同。
- 论文和 Cloudflare/AWS 案例适合作为候选模式与工程问题提示，不外推行业普遍分布、成功率、性能或“最佳实践”。
- 本轮未运行 MCP Adapter、Gateway、各 transport 或下游 API；正文提出的是设计与测量检查项，不是已验证的部署结果。
