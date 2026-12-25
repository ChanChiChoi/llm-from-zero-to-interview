# 第 36 章：Plugin 与 Action 的封装层级

第 35 章跟着一个 Skill 看了宿主怎样找到并使用一套任务指引。本章再向外看一层：用户安装的扩展包里可以装什么，Agent 实际能调用什么，连接业务系统的程序又在哪里运行。

还是用“会议跟进”来说明。扩展包可以放入一份教 Agent 整理会议记录的 Skill，声明一个查询参会者的 Action，并配置一个独立运行的邮件服务。若用户还要检查并编辑草稿，产品可以再提供界面。这几样东西可以组合，但它们不是同一个对象，也不一定由同一套程序执行。

## 36.1 可安装扩展包与可调用动作

先分清用户装的包、Agent 发出的操作请求和真正处理请求的服务：

| 对象 | 它负责什么 | 会议跟进中的例子 |
| --- | --- | --- |
| Plugin package | 让用户或管理员发现、安装、共享或发布一组能力 | 一份包含 Skill、连接配置和必要资源的扩展包 |
| Action/Tool | 描述 Agent 可以请求的一项操作，以及它需要什么输入、会返回什么 | `find_attendees` 查询参会者，`save_draft` 保存邮件草稿 |
| API/MCP 服务 | 接收宿主转来的请求，访问业务系统并返回结果 | 邮件服务校验用户身份后查询参会者或保存草稿 |

“Action”在本章只是方便读者对齐概念的统称；具体产品可能叫 Tool、Function 或 action。操作描述告诉模型可以请求什么，宿主负责按接口把请求交给服务，服务才访问日历或邮件数据。服务可能由另一个团队部署和维护。

把会议跟进跑一遍：管理员或用户安装扩展包后，宿主才有机会把其中的 Skill 和 Action 提供给 Agent；模型按指引整理记录，需要时请求 `find_attendees`；宿主检查请求并转给服务；服务按自己的身份与业务规则返回名单；模型再起草邮件。保存或发送邮件还要遵循相应的写入权限。安装包并不等于每一步都已配置，更不等于某个写操作已获批准。

## 36.2 Manifest 的分层与引用关系

`Manifest` 可以理解为某一层的说明文件：它告诉产品这个对象是谁、包含或连接什么。它不是一份跨产品通用的“Plugin 总清单”。在一个扩展系统里，外层安装包、Agent 和 Agent 可调用的 API/MCP 集成，可能分别有自己的清单。

Microsoft 365 Copilot 的文档把这几层明确分开：

| 清单 | 它描述什么 | 会议跟进中要看什么 |
| --- | --- | --- |
| Microsoft 365 app manifest（`manifest.json`） | 可安装 app package 的身份、元数据和能力入口 | 包的身份、支持的能力，以及是否通过 `agentConnectors` 连接远端 MCP 服务 |
| Declarative agent manifest | Agent 的指令、知识和 actions | 会议跟进流程，以及它能请求哪些 Action |
| API/MCP plugin manifest | Agent 某个 Action 集成的连接方式 | API 或 MCP Server 地址、工具描述和认证配置 |
| API/MCP Server | 正在处理请求的服务 | 身份校验、业务授权、日历或邮件系统的实际访问 |

前面三行是不同层次的配置，最后一行是运行中的服务。Microsoft 文档还指出，Declarative agent manifest 可以引用 API/MCP plugin manifest；另一种做法是在 app manifest 中用 `agentConnectors` 配置 package-level 的远端 MCP 连接。这两条路线不是同一份 manifest 的不同写法，应该先确认目标产品表面支持哪一条。[Microsoft 365 Copilot 对 Plugin 与 Manifest 分层的说明](https://learn.microsoft.com/en-us/plugins/overview)；[API/MCP plugin manifest schema](https://learn.microsoft.com/en-us/microsoft-365/copilot/extensibility/plugin-manifest-2.4)。

这个例子不代表其他产品也采用同样的文件名和嵌套关系。排查 Action 不可用时，先问自己正在看哪一层：包清单负责安装入口，Agent 清单负责可用能力，Action 清单负责连接描述，服务负责真正处理请求。看错层，就容易把正确的文件改到错误的位置。

## 36.3 Plugin 如何组合 Skill、MCP Server 与界面

组合方式取决于任务缺少什么。Skill 说明流程；MCP Server 可以提供实时数据和受控操作；界面帮助用户检查或编辑结构化结果。以会议跟进为例：

| 任务需要 | 可以采用的组成 | 为什么 |
| --- | --- | --- |
| 宿主已有所需工具，只缺少一套稳定的处理步骤 | 只放 Skill | Skill 教模型何时调用已有工具、按什么顺序处理、结果应包含什么 |
| 需要查询实时参会者或保存邮件草稿，但流程简单 | 只接 MCP Server | 服务提供数据和操作，模型可以根据请求直接调用 |
| 流程有多个步骤，还要访问实时数据 | Skill 加 MCP Server | Skill 说明怎样组合工具，Server 提供可控操作并执行请求 |
| 用户需要检查、比较、编辑或确认草稿 | 在适合的 MCP 工作流上增加可选 UI | 只有交互能帮助用户完成任务时，界面才带来额外价值 |

如果宿主已有可用工具，打包一套指引就够了；如果要读写日历或邮件，就需要接入能认证用户并执行相应操作的服务。Skill 可以告诉模型“先查名单，再生成草稿”，但它本身不会访问名单。反过来，MCP Server 暴露了 `find_attendees`，也不会自动告诉模型在什么任务中调用它、怎样处理缺少的负责人。

界面也不是每个 Plugin 的必需品。普通文本或结构化结果能让用户判断时，增加 UI 只会多出前端、部署和兼容工作；若用户需要逐项修改收件人或确认长列表，UI 才可能减少操作成本。OpenAI 当前 Plugin 文档把 Skills 作为工作流指引、MCP Server 作为实时数据与受控操作来源，并把 UI 作为可选组件；建议从满足任务的最小组合开始。[OpenAI Plugin architecture](https://developers.openai.com/plugins/concepts/plugins)；[Skills 与 MCP Server 的分工](https://developers.openai.com/plugins/concepts/skills)。

## 36.4 依赖安装与服务部署的边界

把文件装进包和把服务部署好，是两件事。扩展包可以携带 Skill、图标、模板、连接配置或工具描述；连接配置里写了一个 MCP Server 地址，并不会把服务器程序也放进 ZIP。服务仍要在某处运行，能被目标宿主访问，并完成自己的身份与业务授权配置。

OpenAI 当前 Plugin 文档说明，一个包可以组合 Skills、MCP Server 和生命周期 Hook。Hook 会在配置的 Codex Runtime 阶段执行；其能力能否使用，取决于脚本是否在当前执行环境中。通过网页安装 Plugin 不会自动部署这些本地脚本，安装或启用 Plugin 也不会自动信任 Hook；用户仍需审阅并信任当前 Hook 定义。[OpenAI Plugin architecture](https://developers.openai.com/plugins/concepts/plugins)；[OpenAI Plugin 打包与 Hook 说明](https://developers.openai.com/plugins/build/plugins)。

Microsoft 365 Copilot 的路径也把包和服务分开：外层 Microsoft 365 app package 通过 `manifest.json` 声明能力；若连接远端 MCP Server，包中保存连接信息和可选的静态工具描述，Server 仍独立运行。Declarative Agent 的 API/MCP Action 又有自己的 manifest。静态工具清单要与 Server 实际提供的工具一致；若使用动态发现，则要确认目标 app manifest 版本和宿主支持这种方式。[Microsoft Plugin packaging](https://learn.microsoft.com/en-us/plugins/package-plugin)；[远端 MCP Server 的配置与运行要求](https://learn.microsoft.com/en-us/plugins/configure-plugin-mcp-servers)。

因此，发布前至少分开确认这些状态：包是否可安装、连接配置是否有效、远端服务是否可达、用户是否完成认证、Agent 是否看到 Action、写操作是否获得相应权限。一个状态通过，不能证明下一个状态也已经通过。

## 36.5 产品中的 Plugin 多义性

下表按 2026-12-08 核对的官方文档比较具体语境。它不是为所有产品规定统一术语。看到“Plugin”时，先确认文档说的是用户安装的扩展包，还是某个 Agent 调用的集成动作。

| 产品语境 | Plugin 通常指什么 | Action 与服务在哪里 |
| --- | --- | --- |
| ChatGPT/Codex | 用户发现、安装、共享或发布的包；可以包含 Skill、MCP Server 和特定 Runtime Hook | MCP Tool 由 Server 提供；Hook 由目标 Codex Runtime 执行。不同表面不一定支持包内每项能力 |
| Microsoft 365 Copilot：外层 app package | 用户安装和管理的 Microsoft 365 app package | 包可以声明 Skill、Connector 或 Agent；具体 Action 仍由其中的 Agent 或连接配置提供 |
| Microsoft 365 Copilot：API/MCP plugin | 给 Declarative Agent 使用的一项 API/MCP Action 集成 | Action 经 Agent 提供，Server 在 Microsoft 365 之外运行；它本身不是可独立安装的外层包 |
| Microsoft 365 Copilot：`agentConnectors` | app manifest 中直接配置远端 MCP 连接的路线 | 这是 package-level Connector，与 Declarative Agent 引用的 API/MCP plugin manifest 分开处理 |

OpenAI 文档把 Plugin 描述为 ChatGPT 和 Codex 可发现的分发包，也提醒包内某些能力取决于运行表面；Microsoft 文档同时使用外层安装包和 Agent 内 Action 集成这两种语境。名称相同不代表安装方式、清单结构、权限或服务生命周期相同。[OpenAI Plugin architecture](https://developers.openai.com/plugins/concepts/plugins)；[Microsoft 365 Copilot Plugin 分层说明](https://learn.microsoft.com/en-us/plugins/overview)；[Microsoft 365 MCP 与 API plugins](https://learn.microsoft.com/en-us/plugins/overview-plugins?tabs=mcp)。

## 36.6 从能力清单到可发布扩展

把会议跟进做成可发布扩展，可以沿着一次真实任务准备和验收：

1. **确定使用范围。** 记录目标产品与界面、目标用户，以及要完成的任务，例如在企业 Copilot 中根据会议记录起草邮件。
2. **列出任务需要的组件。** 明确哪些是流程指引、哪些是实时数据或写操作、哪些服务需要独立部署、用户是否需要编辑草稿的界面。
3. **核对各层引用。** 确认包清单、Agent 清单、Action 清单分别指向实际存在的文件、endpoint、工具描述和认证配置；不要把密钥写进分发包。
4. **准备测试环境。** 用目标产品支持的打包路线生成候选包，准备允许和受限的测试身份、非生产数据，以及可观察的预期结果。
5. **安装确切版本并走真实任务。** 在要声称支持的每个产品表面安装同一个版本，测试正常查询、需要写入的操作、用户拒绝、数据缺失和服务超时；核对工具是否出现、权限提示是否符合预期、业务系统是否发生了正确副作用。
6. **保存发布证据。** 记录包版本、清单引用、服务与工具版本、测试身份、目标表面、输入场景和结果。外层包与远端服务可独立更新，两边的版本要能还原。

静态 Schema 检查只能说明清单符合相应结构；它不能证明 ZIP 中的路径有效、Server 可以连接、用户有正确权限，或目标宿主真的完成了任务。Microsoft 的当前验证指南要求对准备发布的精确版本包、安装路线、测试身份和每个目标体验的运行结果留证；在 Cowork、Chat 或其他表面通过一次，不自动证明另外的表面也通过。[Microsoft Plugin testing and validation](https://learn.microsoft.com/en-us/plugins/validate-plugin)。

面试中可以这样概括：我先按包、Agent、Action 和服务分清责任，再按目标宿主选择 Skill、MCP 和可选界面；最后用准确版本的包和真实身份验证发现、调用、授权和业务副作用。只校验 Manifest，不足以证明扩展可以发布。

## 本章面试题

**Q1：可安装扩展包与可调用动作有什么区别？**
回答要点：Plugin 是可安装/分发的扩展包，可含 manifest、工具/Skill/MCP 配置、UI/资源；Action 是可被调用/执行的业务操作或插件暴露的动作。包是分发/部署单位，Action 是动作接口，二者层次不同。

**Q2：Plugin Manifest 的分层与引用关系是什么？**
回答要点：Manifest 描述包身份/版本/作者/兼容宿主、入口/组件、依赖（Skill/工具/MCP server/服务）、权限/配置和 UI/资源引用；它声明组成而非授予执行权限。字段依产品/规范，需版本/来源校验。

**Q3：Plugin 如何组合 Skill、MCP Server 与界面？**
回答要点：插件包可携带 Skill 指引/工具定义、启动或连接 MCP Server、提供设置/界面/命令，由宿主安装后加载；各组件仍有各自权限/执行边界。不能因插件安装自动信任所有脚本/服务器/用户数据。

**Q4：为什么依赖安装与服务部署是不同边界？**
回答要点：安装是宿主本地/包管理过程，可能写文件/运行安装脚本；服务部署是后端/云端启动、网络/数据库/秘密管理。插件可能需要两者，权限/回滚/运维/版本不同，不能把安装成功当服务可用。

**Q5：产品中 Plugin 多义性是什么？**
回答要点：不同产品把插件叫扩展、连接器、应用、集成、MCP 包或工具集；能力/权限/安装/托管方式不同（本地代码、远程服务、纯配置）。跨产品比较要先看实际对象/接口/执行位置，不能按名字对应。

**Q6：为什么 Plugin 是权限/安全高风险面？**
回答要点：它可在宿主执行代码/启动服务/接网络/访问文件/扩大工具集合，供应链/恶意更新/依赖漏洞/权限过大风险高；需来源/签名/审查/最小权限/沙箱/确认/更新撤销。

**Q7：从能力清单到可发布扩展要经过什么？**
回答要点：定义包身份/组件（Skill/工具/MCP/UI）/依赖/权限/安装部署说明/版本/支持宿主与许可；打包/签名/测试（正常/失败/权限/卸载）/发布审查/版本发布/撤销；保留来源和反馈。

**Q8：Plugin 安装后如何控制权限？**
回答要点：宿主按 manifest/策略只授予必要工具/文件/网络/凭据；高风险/未授权动作需确认/沙箱；用户/组织可禁用/卸载/限制范围。包内声明权限不能自动批准，运行时再检查。

**Q9：Plugin 版本升级/卸载要注意什么？**
回答要点：版本兼容/依赖/迁移/数据/服务/缓存和回滚；卸载应清理文件/进程/凭据/连接但保留审计，处理进行中的任务/外部副作用。升级失败/撤销要传播到宿主工具/MCP/UI。

**Q10：怎样评估一个 Plugin 生态/包？**
回答要点：测安装/配置/依赖/部署、发现/触发、工具/Skill/MCP 集成、权限/沙箱、网络/文件访问、错误/卸载/升级/回滚、许可/来源/签名与用户体验；记录宿主/版本和失败切片。
