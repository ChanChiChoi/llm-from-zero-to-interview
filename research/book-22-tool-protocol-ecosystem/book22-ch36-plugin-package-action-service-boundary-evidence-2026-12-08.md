# 第二十二册第 36 章：Plugin、Action 与服务边界研究记录

## 研究范围

- 核验日期：2026-12-08。
- 章节主题：区分可安装扩展包、Agent 可调用的 Action/Tool、API/MCP 服务，以及包内 Skill、Hook、UI 等组合能力。
- 研究问题：Plugin 一词在 OpenAI 与 Microsoft 365 Copilot 文档中指什么；各层 Manifest 描述什么；包内文件和远端服务是否同一交付物；打包、安装、认证、工具调用和业务副作用应如何分层验收。
- 研究来源优先采用 OpenAI Developers 和 Microsoft Learn 当前官方文档；所有产品行为按具体产品、API、运行时、目标表面和核验日期限定。

## 已核实事实

### 1. OpenAI ChatGPT/Codex Plugin 是分发包，可组合但不等于执行服务

当前 OpenAI Plugin architecture 将 Plugin 描述为 ChatGPT 与 Codex 用户可发现、安装、共享和发布的 package。它可以包含 Agent Skills、MCP Server 配置、二者组合，以及在相应 Codex Runtime 执行的 lifecycle hooks。ChatGPT 与 Codex 共用一个目录，但单项能力可能受具体产品表面限制；例如网页安装不会把 Hook 脚本部署到本地执行环境。

官方架构文档说明，Skill 提供可复用工作流、示例与参考资料；MCP Server 提供实时信息、认证、受控动作和结构化结果；两者可分别使用或组合。MCP Server 可返回可读文本或结构化结果，无需 UI；只有检查、比较、编辑、确认等交互确实有帮助时，才适合增加可选 UI。

当前 Plugin build 文档说明，安装或启用 Plugin 不会自动信任其 Hook；Codex 会跳过尚未由用户审阅并信任的当前 Hook 定义。正文把 Hook 范围限定为 OpenAI Plugin/Codex Runtime 具体行为，不作为所有 Plugin package 的通用机制。

来源：[Plugin architecture](https://developers.openai.com/plugins/concepts/plugins)、[Skills](https://developers.openai.com/plugins/concepts/skills)、[Package your plugin](https://developers.openai.com/plugins/build/plugins)。

### 2. Microsoft 365 Copilot 区分外层 package、Agent manifest 与 Action plugin manifest

Microsoft 的 Plugin overview 当前明确区分：

- `manifest.json`：Microsoft 365 app package 的身份、元数据和能力声明；
- Declarative agent manifest：Agent 指令、知识和 actions，并可引用或内嵌 API/MCP plugin manifest；
- API/MCP plugin manifest：Agent Action 的 API/MCP 连接、工具/函数和认证配置；它不是外层 app manifest；
- API/MCP Server：单独托管的远端服务。

文档另说明，远端 MCP Server 可在 app manifest 的 `agentConnectors` 中直接配置。这条 package-level 路径不同于 Declarative Agent actions 使用的 API/MCP plugin manifest。具体使用哪条路径应按目标体验支持的产品合同决定。

来源：[What is a Microsoft 365 Copilot plugin?](https://learn.microsoft.com/en-us/plugins/overview)、[API and MCP plugin manifest schema 2.4](https://learn.microsoft.com/en-us/microsoft-365/copilot/extensibility/plugin-manifest-2.4)。

### 3. Microsoft 的 MCP Tool 发现方式依清单层和目标宿主而异

Microsoft 当前 Declarative Agent API/MCP plugins 文档说明：Declarative Agent 使用 MCP plugin actions 时，Copilot 默认在运行时向 MCP Server 动态获取工具；开发者也可以将工具集合固定在 plugin manifest 中。REST API plugin 采用 manifest 定义的工具。

这项默认不能直接推广到 app manifest `agentConnectors`：package-level 远端 MCP 配置的动态发现需要相应 app manifest 版本和目标宿主支持；静态工具描述文件应与 Server 的 `tools/list` 保持一致。工具清单配置、远端实际工具、目标宿主支持是不同的兼容检查。

来源：[MCP and API plugins for declarative agents](https://learn.microsoft.com/en-us/plugins/overview-plugins?tabs=mcp)、[Configure remote MCP servers for Microsoft 365 Copilot plugins](https://learn.microsoft.com/en-us/plugins/configure-plugin-mcp-servers)。

### 4. package 结构与远端服务生命周期分开

Microsoft 的 remote MCP server 配置说明：app package 中可以放 `agentConnectors` 连接声明和可选静态工具描述文件，MCP Server 仍独立运行；配置文件不会部署服务，也不会代替用户认证、授权或服务端业务权限。当前 package 文档要求先选支持该组件和目标体验的 packaging route，并验证准备发布的确切版本 ZIP。

OpenAI 当前架构文档也明确 web 安装不部署 Hook 脚本，产品包中的可执行组件必须在相应的 Runtime 可用。由此，安装包、远端 Server、用户连接凭据、本地 Hook Runtime 和业务操作许可应分别核对。

来源：[Configure remote MCP servers](https://learn.microsoft.com/en-us/plugins/configure-plugin-mcp-servers)、[Package your plugin for Microsoft 365 Copilot](https://learn.microsoft.com/en-us/plugins/package-plugin)、[OpenAI Plugin architecture](https://developers.openai.com/plugins/concepts/plugins)。

### 5. 发布验证应绑定精确包、目标表面和运行结果

Microsoft 当前验证指南要求测试准备发布的精确版本 Artifact，记录包身份、组件版本、endpoint 和 connection reference，并在支持的安装路线、测试身份和每个声称支持的体验中验证实际行为。Schema 检查、provision 命令或一次看似合理的模型回答，均不足以单独证明这条链路已通过。

来源：[Test and validate your plugin for Microsoft 365 Copilot](https://learn.microsoft.com/en-us/plugins/validate-plugin)。

## 证据边界与正文处理

- “Plugin package”“API/MCP plugin action”等术语按 OpenAI、Microsoft 的具体产品语境说明，不抽象成全行业唯一标准。
- app manifest、Declarative Agent manifest、API/MCP plugin manifest 的名称相似，但Schema、版本和宿主用途不同；章节用于解释层次关系，不替代任一产品操作指南。
- Microsoft MCP Tool 动态发现的默认行为与 app manifest `agentConnectors` 的版本/宿主条件分开表述，避免把一条路线的行为迁移到另一条路线。
- 本轮未安装 Plugin、连接 MCP/API 服务、运行 Hook、打包 ZIP 或执行发布验证。
