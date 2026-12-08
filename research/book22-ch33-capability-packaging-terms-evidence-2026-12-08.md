# 第二十二册第 33 章：能力封装对象与术语边界研究记录

## 研究范围

- 核验日期：2026-12-08。
- 章节目标：沿“会议纪要、待办和跟进邮件”案例，区分 Skill、Tool/Action、MCP Server、Connector、Workflow 和 Plugin 在系统中的责任层次。
- 规范基线：MCP `2026-07-28`；Agent Skills 当前开放文件格式。产品例子仅代表对应产品当前文档中的实现，不推广为行业通用定义。
- 研究问题：Skill 格式是否带来执行权限；工具发现/调用由哪些对象承担；MCP Server 是否必须远程部署；MCP 用户同意要求；Connector 的数据路径；Workflow 和 Plugin 在产品中的分工。

## 已核实事实

### 1. Skill 文件格式与宿主执行

Agent Skills 开放格式要求 Skill 目录至少含 `SKILL.md`；必需 frontmatter 字段为 `name` 与 `description`，`scripts/`、`references/`、`assets/` 为可选目录。`allowed-tools` 是可选的实验字段，不同 Agent 实现支持可能不同，因此不能据此推断任何宿主或外部服务的权限已经授予。

OpenAI API 的 Skills 文档说明 Responses API 可通过本地执行或托管容器使用 Skills。托管 Shell 可以附加已上传的 Skill 版本；本地 Shell 从运行环境中的本地文件路径提供 Skill。Agent Skills 文件格式与 API 产品如何发现、挂载和运行是不同层次。

来源：[Agent Skills 规范](https://agentskills.io/specification)、[OpenAI API Skills 文档](https://developers.openai.com/api/docs/guides/tools-skills)。

### 2. MCP 角色、传输与操作接口

MCP `2026-07-28` 将 Host 说明为 LLM 应用/协调者，Client 是 Host 内部连接 Server 的组件，Server 提供上下文和能力；文档本身把 Clients 描述为 Host 内的 “Connectors”。该规范把 stdio 和 Streamable HTTP 列为标准传输，并说明 Server 可以是本地进程或远程服务。MCP .NET SDK v2 的指南示范了本地子进程 stdio 和远程 Streamable HTTP；这些是 SDK 例子，不构成产品必须采用的部署方式。

MCP Server 可暴露 Resources、Prompts 和 Tools；Resources 为客户端提供上下文数据，Tools 可用 `tools/list` 发现，再以 `tools/call` 请求执行。Tool 的接口描述和服务端实际处理程序仍是不同对象。

来源：[MCP 2026-07-28 架构](https://modelcontextprotocol.io/specification/2026-07-28/architecture)、[MCP 传输概览](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports)、[MCP Tools 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)、[MCP Resources 规范](https://modelcontextprotocol.io/specification/2026-07-28/server/resources)、[MCP .NET SDK v2 传输指南](https://csharp.sdk.modelcontextprotocol.io/v2/concepts/transports/transports.html)。

### 3. MCP 工具调用的人类同意要求

MCP `2026-07-28` 总规范的安全原则要求 Host 在调用 Tool 前取得用户明确同意；Tools 章节没有规定唯一 UI 模式，建议应用清楚展示可用工具、调用发生时给出提示，并为操作提供确认机会。文章把模型产生的调用请求、Host 的用户同意流程、Server 的身份/业务授权检查区分开，不把其中任何一项当作另外两项的替代。

来源：[MCP 2026-07-28 Specification 的安全原则](https://modelcontextprotocol.io/specification/2026-07-28)、[Tools 的用户交互模型](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)。

### 4. 具体产品对 Action、Connector 和 Plugin 的用法

- OpenAI GPT Actions 文档将 Actions 定义为 ChatGPT 用户通过自然语言访问 REST API 的机制，说明 Function Calling 用于选择 API 调用并生成 JSON 输入，Action 随后执行 API 请求；文档还描述开发者可指定认证机制。这是 ChatGPT 的产品概念，不等于所有平台中的 Action 定义。
- OpenAI ChatGPT/Codex Plugin 文档将 Plugin 描述为可发现、安装、分享和发布的组合包，可包含 Skills、MCP Server 和产品支持的 lifecycle hooks；MCP Server 可为支持的宿主返回可选 UI 资源。不能把 Server 返回 UI 说成每个 Plugin 都自带 UI。
- Microsoft 365 Copilot 区分 synced connectors（同步/索引外部内容到 Microsoft Graph）和 federated connectors（通过 MCP 查询时实时取回，内容不预先索引）。联邦 Connector 可提供读或写工具；写操作在源系统执行，受用户权限及产品确认流程约束。该词在 Microsoft 产品语境下的范围不能推广为跨产品规范。

来源：[GPT Actions 文档](https://developers.openai.com/api/docs/actions/introduction)、[OpenAI Plugin 架构](https://developers.openai.com/plugins/concepts/plugins)、[Microsoft 365 Copilot Connectors 概览](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/overview)、[联邦 Connector 概览](https://learn.microsoft.com/en-us/microsoft-365/copilot/connectors/federated-connectors-overview)。

## 证据边界与正文处理

- 章节中的 Skill、Tool/Action、MCP Server、Connector、Workflow 与 Plugin 是按责任层次组织的解释框架，不意味着产品之间存在名称一一映射或通用的生命周期/API。
- MCP、Agent Skills 和 OpenAI/Microsoft 产品页面会更新；正文中的协议/产品例子带版本或官方文档链接，不把产品行为写成开放格式的保证。
- Function Calling 产生调用意图，不代表业务操作已执行；MCP Host 用户同意与 Server 授权检查是不同控制点。
- Microsoft Connector 示例只用于说明同步数据与实时查询的路径差异，并不说明两者的实时性、成本、覆盖或可靠性在所有任务中的绝对优劣。
- Plugin 可以组合多类能力；是否含 UI、Hooks、MCP Server 或 Skill，以及不同分发途径可用什么功能，按该产品的当前文档判断。
