# 第 36 章 Plugin 与 Action 的封装层级

[第 34 章](34-AgentSkills开放文件格式与渐进披露.md)介绍了 Skill 文件怎样组织，[第 35 章](35-宿主中的Skill发现触发与执行.md)追踪了宿主怎样发现和执行它们。本章再向外看一层：产品怎样把 Skill、可调用操作、连接配置和可选界面组合成一个可分发的扩展包。

理解这类系统时，先把三个问题分开：用户安装的是什么，Agent 实际可以调用什么，真正连接业务系统并执行读写的代码又运行在哪里。一个 Plugin package 可以包含或引用能力，但它本身不一定是 Agent 的执行器，也不一定承载后端服务。

## 36.1 可安装扩展包与可调用动作

假设产品团队要提供“会议跟进”能力。用户可以安装一个扩展包；Agent 读取其中的 Skill，知道怎样从纪要提取决定和负责人；Agent 还可能调用 `find_attendees` 查询参会者，或调用 `save_draft` 保存邮件草稿。实际查询和保存仍须交给宿主提供的工具或远端 API/MCP 服务。

这条链路涉及三个不同层次：

| 对象 | 主要职责 | 读者要辨认什么 |
| --- | --- | --- |
| Plugin package | 让用户或管理员发现、安装、共享或发布一组能力 | 包的身份、包含哪些文件、引用哪些服务、面向哪些宿主 |
| Action/Tool | 描述 Agent 可请求的一项操作及其输入、输出 | 操作名称和参数如何映射到 API 函数或 MCP Tool |
| API/MCP 服务 | 接收请求、执行程序逻辑、访问业务数据并返回结果 | 服务部署位置、身份验证、业务授权及实际副作用 |

用“Action”统称 Agent 能调用的一项操作，是本章的教学坐标；具体产品也可能称它为 Tool、Function 或 action。Package 的安装解决能力如何进入产品，Action 的调用解决一次请求怎样表达和路由，服务则执行真正的查询或更改。三者可能由不同团队维护，更新节奏和权限边界也可能不同。

把一次会议跟进跑一遍：用户安装扩展包；宿主向 Agent 提供包中 Skill 和 Action 的描述；模型选择查询参会者的 Action 并构造参数；宿主依据接口调用远端服务；宿主或服务按产品/API 合同检查身份与权限，再由服务返回数据；模型再写草稿。用户“安装了 Plugin”并不表示这条链路的每一步都已完成，也不表示 `save_draft` 已经获得用户批准。

## 36.2 Manifest 的分层与引用关系

Manifest 是产品用来描述某一层对象的文件，不是一个跨产品通用的“Plugin 配置表”。同一个安装包里可以有包级清单、Agent 清单和 Action 集成清单；它们分别回答“这个包是谁”“Agent 能做什么”“某项操作怎样接到服务”。

Microsoft 365 Copilot 的文档把这几个层次明确分开：

| 清单层 | 描述对象 | 常见内容 |
| --- | --- | --- |
| Microsoft 365 app manifest（`manifest.json`） | 可安装的 app/plugin package | 包身份、元数据及支持的能力入口 |
| Declarative agent manifest | 包内的 Agent | Agent 指令、知识、能力和 actions；action 条目引用或内嵌 API/MCP plugin manifest |
| API/MCP plugin manifest | Agent 可用的一类 Action 集成 | API 或 MCP Server 连接、函数/工具描述和认证配置 |
| API/MCP Server | 运行中的远端服务 | 实际处理请求、检查身份并访问业务系统的程序 |

以支持客服查单的产品为例，外层 `manifest.json` 让 Microsoft 365 识别和安装这个包；Declarative agent manifest 说明 Agent 的任务指令，并列出它可用的 Action；被引用的 API/MCP plugin manifest 再描述某个操作怎样连接 REST API 或 MCP Server。API/MCP Server 本身独立运行，不会因为这几个 JSON 文件被打进 ZIP 就自动进入包里。Microsoft 当前文档也区分另一种 package-level MCP 连接：它通过 app manifest 的 `agentConnectors` 配置，不是 Agent actions 中引用的 API/MCP plugin manifest。[Microsoft 365 Copilot 插件与清单分层说明](https://learn.microsoft.com/en-us/plugins/overview)；[API 和 MCP plugin manifest schema](https://learn.microsoft.com/en-us/microsoft-365/copilot/extensibility/plugin-manifest-2.4)

这个例子只说明 Microsoft 这套产品里的引用关系。其他产品也有包清单和服务连接描述，但文件名、嵌套方式、哪些字段引用哪些对象、哪些层可单独安装，都要以目标产品的文档为准。不能看到 `manifest.json` 或 `plugin.json` 就假定它们描述同一种对象。

## 36.3 Plugin 如何组合 Skill、MCP Server 与界面

是否需要把多种能力放进一个 package，取决于用户任务。OpenAI 的 ChatGPT/Codex 插件文档把 Skill 和 MCP Server 的分工说得很清楚：Skill 提供可复用的流程、例子和参考资料；MCP Server 则连接外部系统，提供实时数据和受控操作。两者可以各自工作，也可以组合起来；界面只有在用户需要查看、比较、编辑或确认结构化结果时才增加价值。[OpenAI Plugin architecture](https://developers.openai.com/plugins/concepts/plugins)；[Skills 与 MCP Server 的配合](https://developers.openai.com/plugins/concepts/skills)

对于会议跟进任务，可以按下面的需要选择组合：

- 如果宿主已有可读会议记录、可写草稿等工具，只需告诉模型使用顺序和输出约定，可以只装一个或多个 Skill。
- 如果模型需要查询新的参会者名单、日历或邮件系统，就需要能暴露相应操作并负责认证的 API/MCP 集成。
- 如果模型要遵循“取回名单—提取待办—生成邮件—检查收件人”的固定流程，同时访问服务端数据，可以把 Skill 和 MCP Server 配在同一个 Plugin package 里。
- 如果用户需要检查收件人、编辑正文并确认保存，交互界面可能有帮助；如果结果能用普通文本清楚表达，就不必为了 package 看起来完整而加 UI。

因此，“Plugin 包含 Skill”和“Plugin 包含 MCP Server”不是同义关系。前者告诉模型怎样工作，后者提供连接和动作；界面是面向用户的呈现选择，不是每个 Action 的必需组件。OpenAI 文档把“只含 Skills”“只含 MCP Server”“二者组合”和“MCP Server 加 UI”列为不同的产品形态。这是该产品的设计指南，不是每个 Plugin 标准都要求支持的四种类型。

## 36.4 依赖安装与服务部署的边界

打包时，要区分实际放进 package 的文件和指向外部环境的连接信息。Skill、图标、模板、工具描述文件等静态资源可以作为包内容；远端 API/MCP Server 的 URL、工具清单或认证引用则只是连接声明，除非包文档明确规定了服务代码的分发方式，否则不能当成服务本身。

Microsoft 的 Copilot Cowork 打包指南说明，外层 ZIP 可以包含 `manifest.json`、图标、Skill 文件夹及被引用的工具描述文件；`agentConnectors` 指向的 MCP Server 仍独立运行。指南还提醒，ZIP 文件并不自动适用于所有 Microsoft 产品路线，组件和目标体验必须匹配。Microsoft 的 API/MCP plugin 文档也把服务端/API 描述为在 Microsoft 365 之外托管。[Package your plugin for Microsoft 365 Copilot](https://learn.microsoft.com/en-us/plugins/package-plugin)；[MCP 和 API plugins for declarative agents](https://learn.microsoft.com/en-us/microsoft-365/copilot/extensibility/overview-plugins?tabs=mcp)

OpenAI 的 Plugin package 也能同时包含 Skill 目录、MCP 连接配置和可选资源；但包含 hook 脚本不等于所有产品表面都能运行它。当前打包指南说明，网页安装不会把 hook 脚本部署到本地执行环境，安装或启用也不会自动信任 hook。文档对具体支持面的几处说明并不完全一致：结构说明把随包 hooks 限定为手动安装的 Codex 桌面插件，后面的 Runtime 说明又称 hooks 可在包括 ChatGPT Work 与 Codex 的运行环境加载。两处共同确认的是脚本必须在目标执行环境中可用，且用户需审阅并信任当前 hook 定义；迁移时应按目标表面复核当前支持范围。[OpenAI Package your plugin](https://developers.openai.com/plugins/build/plugins)

服务接口和包文件也可能按不同方式更新。Microsoft 当前文档称，Declarative Agent 中的 MCP Action 默认可在运行时从 Server 动态发现工具，也可由开发者固定工具集合；REST API Action 则使用 manifest 中定义的工具。这一默认只适用于 Declarative Agent 的 actions；app manifest 中 package-level `agentConnectors` 的动态发现还取决于 manifest 版本和目标宿主支持。它说明了一个产品里“更新服务端工具”和“重新打包 Agent”可能不是同一动作，但这不是 MCP 对所有宿主的统一更新语义。[Microsoft MCP 和 API plugin 文档](https://learn.microsoft.com/en-us/microsoft-365/copilot/extensibility/overview-plugins?tabs=mcp)

所以安装包进入目录、用户安装包、用户完成服务认证、Agent 能调用 Action、服务端成功执行，是需要分别观察的状态。用户完成安装，仍可能缺少可用终端、正确凭据、管理员连接设置或相应的写入授权。

## 36.5 产品中的 Plugin 多义性

同一个产品文档里也可能在不同层次使用 Plugin。以下对照依据 2026-11-30 可查的产品文档；产品、API/CLI 和目标表面不同，支持范围也可能不同。比较时要先问它指的是“用户安装的包”，还是“Agent 调用的某项集成”。

| 产品语境 | Plugin 常指什么 | 相关 Action 如何归属 |
| --- | --- | --- |
| ChatGPT/Codex | 可发现、安装、分享和发布的扩展包；可组合 Skills、MCP Server、可选 UI 和特定 Runtime hooks | 操作通过包中配置的 MCP Server 或宿主工具暴露；不同产品表面对具体组件的支持可能不同 |
| Microsoft 365 Copilot：外层 Plugin | 面向用户安装和管理的 app package | 包可以包含 Declarative Agent；其中引用的 API/MCP actions 仍通过 Agent 提供，并非变成与 Agent 并列的独立能力 |
| Microsoft 365 Copilot：API/MCP plugin | 给 Declarative Agent 提供一组 API/MCP actions 的集成清单 | Agent 从该清单取得可调用操作；API/MCP Server 独立运行 |
| Microsoft 365 Copilot：package-level `agentConnectors` | app manifest 中配置的远端 MCP 连接路径 | 这是直接在包级注册 Connector 的另一条路线，不应与 Declarative Agent 的 API/MCP plugin manifest 混为一谈 |

OpenAI 文档把 Plugin 作为产品分发包，并说明 ChatGPT 与 Codex 可共享目录中的条目，但具体能力仍可能只适用于某些表面。Microsoft 文档则同时称可安装 package 和 Agent 内 API/MCP action 集成为 Plugin，并明确区分两种清单。两者的 Plugin 一词都必须带着产品语境阅读；不能由名字推断安装方式、Action 是否独立，或服务代码是否打包。[OpenAI Plugin architecture](https://developers.openai.com/plugins/concepts/plugins)；[Microsoft 365 Copilot Extensibility FAQ](https://learn.microsoft.com/en-us/microsoft-365/copilot/extensibility/faq)

## 36.6 从能力清单到可发布扩展

把“会议跟进”整理成可发布扩展时，可先从目标体验和用户任务开始，再决定组合方式：

1. 写清目标产品、宿主表面和用户希望完成的任务，例如在企业 Copilot 中根据会议纪要起草后续邮件。
2. 列出任务需要的指引、数据和动作。区分可直接打包的 Skill/模板、引用的 API/MCP 操作、需要独立部署的服务，以及可选的用户界面。
3. 按目标产品使用对应的 package、Agent 和 Action 清单，检查每层的身份与引用路径；确认 Skill 目录、图标、工具描述、服务地址和认证配置都指向实际存在的资源。
4. 单独部署并检查外部服务，包括 endpoint、工具定义、认证和业务授权。若产品支持动态发现，确认它是否与固定清单的使用方式相符。
5. 生成准备发布的精确包，在目标产品路线和测试身份下安装并走完真实链路：Agent 是否出现、Skill 是否可读、Action 是否可选、服务是否完成预期操作、结果是否返回；有 UI 时也要在声称支持的表面确认其可用。
6. 记录包版本、引用的服务/工具版本、目标表面、已测场景和限制。商店提交、管理员审核或目录共享要求按该产品路线核对，不把一家厂商的发布策略写成全行业门槛。

静态 Schema 检查只能说明某层清单符合相应的结构约束；它不能证明 ZIP 里的引用路径都有效、服务能连接、用户获得正确权限，或 Action 在目标宿主完成业务任务。Microsoft 当前验证指南要求把组件检查、准确的版本化 ZIP、安装身份、权限及目标体验中的真实运行行为对应起来；若 ZIP 未变但远端服务发生变化，也要复测相关运行链路。发布判断要落到这条端到端链路，而不是只检查包里有没有一个叫 `plugin` 的目录或文件。[Test and validate your plugin for Microsoft 365 Copilot](https://learn.microsoft.com/en-us/plugins/validate-plugin)
