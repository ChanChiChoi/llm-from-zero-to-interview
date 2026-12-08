# 第二十二册第 35 章：宿主中的 Skill 发现、触发与执行研究记录

## 研究范围

- 核验日期：2026-12-08。
- 章节主题：Agent Skills 文件进入具体 Agent 宿主后，如何被发现、选择、读取，并由可用的执行环境完成操作。
- 研究问题：开放文件格式是否规定目录发现和自动触发；Claude Code、OpenAI API、MCP Skills Extension 各自有哪些发现/挂载合同；Skill 的文字指引、支持资源、脚本、用户授权和 Runtime 之间如何区分；跨宿主移植如何分层排查。
- 本轮研究聚焦官方文档中的当前产品合同和协议要求；产品行为均按对应产品、API、运行模式及查阅日限定。

## 已核实事实

### 1. 通用 Skill 文件格式不规定宿主的发现与执行流程

Agent Skills Specification 定义最小目录、`SKILL.md`、frontmatter 及渐进披露等格式内容。它不为所有宿主规定共同的扫描目录、候选更新方式、调用触发器、Shell 或脚本权限。章节因此把“文件存在、宿主发现、模型选中、文件读取、程序执行、任务结果”分开讲解。

来源：[Agent Skills Specification](https://agentskills.io/specification)。

### 2. Claude Code 的发现位置和调用控制属于该产品合同

Claude Code Skills 文档列出个人、项目、组织目录及插件等加载方式，也说明 Skills 可由 MCP Server 提供；文档要求该功能使用 Claude Code v2.1.331 或更高版本，并通过 MCP Resources 提供支持文件。普通 Skill 可由用户用 `/skill-name` 调用，也可能由 Claude 按描述自行调用。`disable-model-invocation: true` 用来阻止模型自行调用；`user-invocable: false` 隐藏用户的斜杠命令入口，两项行为不同，且都是 Claude Code 控制项，不属于 Agent Skills 通用规范。

来源：[Claude Code Skills](https://code.claude.com/docs/en/skills)、[Control who invokes a skill](https://code.claude.com/docs/en/skills#control-who-invokes-a-skill)、[Skills from MCP servers](https://code.claude.com/docs/en/skills#skills-from-mcp-servers)。

### 3. OpenAI API 的三种接入方式有不同挂载合同

Responses API Hosted Shell 接受已上传 Skill 的 `skill_reference` 附件及版本引用；模型获得可用 Skill 的名称、描述和路径后，可依据任务决定是否通过 Shell 读取正文。Local Shell 不接受 Hosted Shell 的 `skill_reference`，而由调用方从受控运行路径提供 Skill 文件。Agents API 使用沙箱中的 Skill 目录，并通过 `environment.capability_directories` 注册父目录；harness 扫描 `SKILL.md` 并提供候选元数据。文档也允许开发者在提示中明确要求使用某 Skill，以减少依赖模型自行判断。以上是具体 API/运行模式，不可泛化为文件格式要求。

来源：[OpenAI API Skills Guide](https://developers.openai.com/api/docs/guides/tools-skills)。

### 4. MCP Skills Extension 的传输路径与安全要求

Skills Extension 当前标为 Beta，基于 MCP `2026-07-28` 或更高基础协议。服务器声明扩展后提供 `skills/list` 和 `skills/get`；Skill 文件通过基础 `resources/read` 读取；`resources/directory/read` 为可选能力。扩展定义文件传输映射，不提供 Skill 脚本 Runtime，也不决定模型按何种语义选择 Skill。

扩展要求宿主把 MCP 来源的 Skill 当作不可信输入并标出来源；远端 Skill 的名称按来源隔离；文件读取限制在来源服务器；远程 frontmatter 不可静默扩大本机工具或文件权限；可能触发本地代码执行的内容需要明确的逐 Skill 用户授权。若宿主持久化批准，批准绑定当时资源集合的 URI 与摘要；后续集合变化时须重新取得批准。`resources: "dynamic"` 无法绑定到固定内容集合；摘要用于核对清单与读取内容一致，不构成来源信任。

来源：[MCP Skills Extension Beta Specification](https://skills.extensions.modelcontextprotocol.io/specification/beta/skills)，特别是 [Security Considerations](https://skills.extensions.modelcontextprotocol.io/specification/beta/skills#security-considerations)。

## 证据边界与正文处理

- Claude Code、OpenAI API 和 MCP Extension 的发现、触发、读取与权限差异只说明这些具体产品和接口，不推广为 Agent Skills 格式的普遍规则。
- Claude Code 的 MCP Skill 最低版本及 Beta 扩展状态均可能变化；正文标记核验日期并保留官方文档链接。
- 资源摘要能核对内容一致性，不足以证明内容、服务器或中间代理可信；正文没有把摘要误称为来源认证。
- 章节使用一次会议记录跟进任务连接发现、选择、加载和执行步骤；它是解释链路的教学场景，不声称来自真实生产案例或测得收益。
- 本轮未启动 Claude Code、OpenAI API、MCP 客户端/服务器、Skill 脚本或安全评测。
