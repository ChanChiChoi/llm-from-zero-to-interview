# OpenCode v2.4.5 Runtime 合同与工程实践证据

检索日期：2026-12-07  
证据范围：官方发布记录、官方产品文档、固定版本安全声明，以及 Cloudflare 工程团队公开的实践复盘。该记录保存产品事实、来源和适用边界，不记录正文修改历史。

## 版本边界

- [OpenCode v2.4.5 Release](https://github.com/anomalyco/opencode/releases/tag/v2.4.5)：2026-12-04 发布；release 页面列出的短提交号为 891bb1b。本次检索时页面将其标为 Latest。
- 本章讨论固定在 v2.4.5。配置、权限、工具、Session、Snapshot 和 Compaction 文档在 2026-12-07 访问；文档为动态页面，后续内容可能变化。
- 本次没有启动 OpenCode 或执行代码，所有运行路径都属于基于公开合同的架构分析，不是本地运行观察。

## 公开产品合同

### 配置、项目指令和 Agent

- [Config](https://opencode.ai/docs/config#locations)：直接配置按全局、外层项目、当前子目录、系统级顺序合并；随后合并发现的 .opencode 配置。macOS managed preferences 优先级最高。项目配置和系统配置的普通设置合并，与 policies 的优先级规则不同。
- [Policies](https://opencode.ai/docs/policies#precedence)：策略按更高授权源覆盖低授权源；managed preferences、系统配置及 Console 工作区策略高于用户和项目文件。工具策略的 deny 可以硬拦权限检查。工具策略 allow 不能单独授权工具执行，仍由 Agent 权限决定。
- [Instructions](https://opencode.ai/docs/instructions)：AGENTS.md 为项目指导文本，按工作区目录范围发现并进入模型上下文；不提供 OS 文件权限或进程隔离。
- [Agents](https://opencode.ai/docs/agents)：Build 是默认主要编码 Agent；Plan 用于探索和规划，但可写自己的 plan 文件，shell 仍需按权限规则处理。子 Agent 在 child Session 中运行；父级 subagent 权限控制能启动哪些 Agent，子 Agent 按自身配置权限执行。

### 工具、权限与安全

- [Tools](https://opencode.ai/docs/tools)：内置工具覆盖文件读取、搜索、编辑、shell、web、交互、subagent、Execute/Code Mode、Session 和 worktree 等。可见工具受 Agent、配置、插件和 MCP 连接影响，不是永久固定清单。
- Execute/Code Mode 的 JavaScript 环境没有直接文件系统、imports 或 timers；工具组合仍通过工具目录完成。内置工具与 MCP 工具继续做各自权限检查；插件工具按其声明的权限合同执行。
- [Permissions](https://opencode.ai/docs/permissions)：规则使用 action、resource、effect；effect 为 allow、deny、ask。最后匹配规则胜出，多个待检查资源中任一 deny 会拒绝，存在 ask 时需要确认。Shell 资源使用 scanner 解析的命令文本。
- Shell scanner 对复合语法的解析是 best effort。Shell 命令使用宿主用户的文件、进程和网络权限。
- [v2.4.5 SECURITY.md](https://raw.githubusercontent.com/anomalyco/opencode/v2.4.5/SECURITY.md)：OpenCode 明确声明本体不对 Agent 做 sandbox；权限 UX 帮用户了解和确认动作，不提供安全隔离；建议需要真正隔离时使用外部 Docker 或 VM。

### 扩展、API 与运行状态

- [MCP servers](https://opencode.ai/docs/mcp-servers)：MCP server 可提供工具、prompt、resource 和 instruction；连接的 MCP 工具会消耗模型上下文。
- v2.4.5 Release 记录 MCP 断连恢复：工具目录可以保留断连 server 的工具，下一次调用时重连；新 Session 可用保存的工具列表启动；server 不存在或端点返回 404/410 时会被移除。
- [Plugins](https://opencode.ai/docs/plugins)：插件可由包或本地目录加载，可扩展服务端、桌面端或 TUI 能力；插件版本、来源和目录需要单独治理。
- [Skills](https://opencode.ai/docs/skills)：Skill 是可加载的任务指导和相关资源，不等于一个独立可执行工具。
- [Web](https://opencode.ai/docs/cli/web)：Web UI 与 TUI 使用同一服务，默认仅监听本机并要求密码保护；远程访问和网络暴露需要部署方确认。
- [API reference](https://opencode.ai/docs/api)：HttpApi 被标为 experimental，参考页覆盖选定的 instance routes。
- [SDK overview](https://opencode.ai/docs/build/sdk)：@opencode/sdk 将 OpenCode host 嵌入调用方进程，以内存 HTTP router 调用且不打开 HTTP listener；与走网络的 Client 是不同部署拓扑。
- [Snapshots](https://opencode.ai/docs/snapshots)：每个模型步骤前后尝试捕获快照，best effort；文件范围限于 Git worktree 内 Session active directory 的合格文件。Git 忽略文件、active directory 外路径、Git metadata、数据库、进程等不受快照恢复。
- [Compaction](https://opencode.ai/docs/compaction)：压缩会用摘要替换模型后续请求中的早期对话，默认保留约 15,000 tokens 的近期部分；压缩有损，较早消息仍可储存在 Session，但不一定发送给模型。

## 工程团队实践案例

- [Cloudflare: Orchestrating AI Code Review at scale](https://blog.cloudflare.com/ai-code-review/)（2026-04-20）是 Cloudflare 发布的第一手系统复盘，早于本章固定的 OpenCode V2 版本。
- 该系统在 OpenCode 外部用 CI 进程组织任务，读取 JSONL 事件流以追踪 token 用量、错误和重试；OpenCode 插件通过 SDK 创建专门审查 Session。系统另有 diff 风险分层、多 Agent 协作、审查结果结构化、重试/超时和模型故障切换。
- Cloudflare 报告 2026-03-10 至 2026-04-09 的数据：5,169 个仓库、48,095 个合并请求、131,246 次审查运行；审查耗时中位数 3 分 39 秒，成本中位数 0.98 美元。这是特定团队对特定系统的自报数据，不是 OpenCode 单体功能或普遍效果。
- 该案例能支持“生产化 Agent 还需要编排、日志、失败处理、成本监控和人类验收”等工程观察，不能作为 OpenCode V2.4.5 的 API 合同或跨团队基准。

## 证据边界

- 官方产品文档支持公开合同和配置方法，不证明某一生产部署使用了相同配置或得到相同执行结果。
- 固定版本源码和 Release 只能支持相应 revision 的实现与发布变化；本次没有做完整仓库安全审计。
- Cloudflare 复盘提供一个企业系统的第一手经验和自报指标，不能外推到其它 Agent、任务类型或团队成本。
- 本次没有运行模型、工具、MCP、测试、插件或真实 coding task，也没有测量性能、安全性或代码质量。
