# 工具注册表与能力描述：协议字段、发现层次和治理边界

研究日期：2026-12-07

适用范围：第二十二册第九章。核对 MCP Tools 描述和发现响应、官方 MCP Registry 范围与状态、OpenAI tool search、Anthropic 工具描述建议，并区分协议/平台字段与企业内部治理字段。

## 当前接口与目录合同

| 系统 | 当前官方资料 | 可支持的结论与边界 |
| --- | --- | --- |
| MCP Tools | [2026-07-28 Tools spec](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) | `Tool` 有 `name`、可选 `title`/`description`、`inputSchema` 和可选 `outputSchema`。`tools/list` 返回请求当时可用集合，集合可随授权变化；可以有列表变更通知、分页和缓存。工具列表是 MCP server 对该 client 的发现响应，不是全企业目录。 |
| 官方 MCP Registry | [About the MCP Registry](https://github.com/modelcontextprotocol/registry/blob/main/docs/modelcontextprotocol-io/about.mdx)、[Authentication](https://github.com/modelcontextprotocol/registry/blob/main/docs/modelcontextprotocol-io/authentication.mdx) | 截至 2026-12-07 官方说明仍为 Preview。它是公开 MCP server 的集中元数据目录，保存名称、安装/远端定位和发现信息；包代码由 npm/PyPI 等包仓库承载。官方 Registry 不面向私有 server，也不托管、执行或扫描 server 代码。发布命名空间验证不是代码安全或运行健康证明。 |
| OpenAI Responses Tool Search | [Tool Search](https://developers.openai.com/api/docs/guides/tools-tool-search) | 当前官方指南说明只有 GPT-5.4 及后续模型支持 Responses `tool_search`；延期定义可以在运行中检索并加载。Hosted search 和 client-executed search 的治理责任不同；当候选由租户、项目或权限上下文决定时，client lookup 由应用控制。模型 API 可见的当前定义不等同于内部目录。 |
| Anthropic Messages 工具描述 | [Define tools](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools) | 其当前建议要求清楚说明能力、何时用/不用、参数和限制；建议合并相关操作减少选择歧义，同时为独立权限、副作用或业务合同保留拆分理由。这是 Anthropic 的设计建议，不是通用协议要求。 |

## 治理字段与实现边界

| 主题 | 证据 | 正文采用的边界 |
| --- | --- | --- |
| 企业额外元数据 | MCP Registry server.json 明确服务公共发现字段；[Microsoft Enterprise Architecture for Agentic AI](https://marketingassets.microsoft.com/adobe/assets/urn%3Aaaid%3Aaem%3Adf6bcc77-5a5c-46c4-8272-b3dbbb668806/original/as/Enterprise-Architecture-for-Agentic-AI.pdf)讨论企业代理架构中的治理与所有权实践。 | owner、on-call、内部分类、支持状态、审批提示可以是组织自定义目录字段；不声称它们是 MCP/供应商规范要求。 |
| 能力粒度 | Anthropic 官方 `Define tools` 建议 consolidate related operations；MCP 本身只规定 server 工具描述和调用契约，没有规定工具必须按源代码函数拆分或某个固定数量。 | 按用户任务、权限边界、副作用与错误合同决定拆分。provider 的模型选择建议不应凌驾于独立授权/副作用控制边界。 |

本章会议日历目录卡片是解释企业内外目录字段差异的假设例子；它不是 MCP `Tool` 对象或 server.json 的标准序列化。不同层之间可有映射，但应保留各自的责任和更新来源。

## 未验证边界

本轮未评估任何企业私有 Registry 的可用性、检索准确性、owner 数据完整度或授权效果，也未比较不同 tool-search 方案的延迟/成本。模型范围和 Preview 状态变化时，集成需重新检查官方文档。
