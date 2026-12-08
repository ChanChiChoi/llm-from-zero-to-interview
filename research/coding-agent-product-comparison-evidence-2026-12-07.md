# Coding Agent 产品比较：公开合同与边界

检索日期：2026-12-07  
证据状态：source-backed。本文只记录当前公开资料能支持的产品与评测事实、来源版本和未验证边界；不记录章节改写过程或审阅进度。本次未运行任何产品，也未复现 benchmark。

## 官方产品文档与项目资料

| 对象 | 当前资料 | 可支持的事实 | 未验证边界 |
|---|---|---|---|
| OpenAI Codex | [Codex CLI](https://learn.chatgpt.com/docs/codex/cli)、[Codex environments](https://learn.chatgpt.com/docs/environments/modes)、[Codex Cloud](https://learn.chatgpt.com/docs/cloud)、[Sandboxing](https://learn.chatgpt.com/docs/sandboxing)、[Agent approvals & security](https://learn.chatgpt.com/docs/agent-approvals-security)；官方动态文档，2026-12-07 访问 | CLI 文档描述在本地仓库中检查、编辑、运行代码；桌面环境可选本机、Git worktree 或 Cloud；Cloud 任务有独立 workspace，可配置仓库、依赖、网络访问及环境 secret；本地文档把 sandbox 与 approval policy 区分。 | 当前用户任务实际采用的 surface、模型、权限模式、网络和 workspace 必须从该次配置/运行记录核实；文档不能证明租户启用情况。 |
| Claude Code | [How Claude Code works](https://code.claude.com/docs/en/how-claude-code-works)、[Cloud sessions](https://code.claude.com/docs/en/claude-code-on-the-web)、[Sandboxing](https://code.claude.com/docs/en/sandboxing)、[Permissions](https://code.claude.com/docs/en/permissions)；Anthropic 官方动态文档，2026-12-07 访问 | 官方文档列出 terminal、IDE、desktop、web、Remote Control 和 CI；区分本机、Anthropic 管理或组织自管的 Cloud，以及浏览器控制本机执行的 Remote Control；shell sandbox 有特定工具覆盖范围。 | 各入口当前账户配置、工具扩展边界和实际 OS 隔离需要分别检查；公开材料不支持推断 planner 或全产品内部实现相同。 |
| OpenCode | [v2 release 页面](https://github.com/anomalyco/opencode/releases)、[Permissions](https://opencode.ai/docs/permissions)；固定版本 v2.4.5，动态文档访问日 2026-12-07 | v2.4.5 发行标签/官方包版本可查；官方权限文档说明工具动作可配置 permission 规则。章节 12 的固定版本源码核对记录了具体实现范围，并指出 OpenCode 自身不提供 Agent sandbox。 | 开源源码的结论只适用于所核对的版本和路径；部署中的 OS/container 权限、网络、凭据及扩展工具要由部署者核实。 |
| Cursor / Grok Build | [Cursor 官方论坛公告](https://forum.cursor.com/t/cursor-is-now-grok-build/179623)，公告日期 2026-11-30；[Cursor Changelog](https://cursor.com/changelog)，2026-12-07 访问；[Cloud Agents](https://docs.grok.com/build/agents-window/cloud-agent)、[运行位置选项](https://docs.grok.com/build/agents-window/cloud-agent/self-hosted/choose-runtime)、[Self-hosted Machines](https://docs.grok.com/build/agents-window/cloud-agent/self-hosted) | 公告称 Cursor AI coding products 统一到 Grok Build 名下，桌面 app / Agents Window、TUI 和其他入口有更新；公告称原 IDE、Agent sessions、第三方模型体验延续。当前 Cloud Agents 文档描述每任务隔离 VM；自管 worker 上执行工具时，agent loop 仍在 Grok Build 云端。 | 变化处于近期品牌/产品转移中，旧 cursor.com 文档和新 docs.grok.com 文档并存；具体 tenant、worker、网络、secret 和托管形态需按当前配置确认。章节只陈述公告和文档所述，不推断品牌变化对内部实现或质量的影响。 |
| Aider | [Docs](https://aider.chat/docs/)、[Repository map](https://aider.chat/docs/repomap.html)、[Chat modes](https://aider.chat/docs/usage/modes.html)、[Edit formats](https://aider.chat/docs/more/edit-formats.html)；2026-12-07 访问 | 文档描述终端中的本地 Git pair programming、repo map、ask/code/architect 模式及 whole/diff 等 edit formats。 | 文档支持公开接口和设计说明，不证明任何格式或 repo map 在所有模型/任务上提高准确率、降低成本或提升安全性。 |
| SWE-agent / mini-SWE-agent | [SWE-agent FAQ](https://swe-agent.com/latest/faq/)、[mini-SWE-agent overview](https://mini-swe-agent.com/latest/)、[mini CLI](https://mini-swe-agent.com/latest/usage/mini/)；2026-12-07 访问 | SWE-agent 官方 FAQ 说明其已被 mini-SWE-agent 取代并处于 maintenance-only；mini 项目文档列出 CLI、batch/research 用途及 confirm/yolo/human 等交互模式。 | 维护者自述和自报 benchmark 不等于独立对照；结论必须固定具体 commit、模型、配置、任务和运行环境。 |
| OpenHands | [Agent Canvas overview](https://docs.openhands.dev/openhands/usage/agent-canvas/overview)、[Architecture](https://github.com/OpenHands/OpenHands/blob/main/docs/architecture.md)、[ACP agents](https://github.com/OpenHands/docs/blob/main/openhands/usage/agent-canvas/acp-agents.mdx)；动态文档和仓库 main，2026-12-07 访问 | Canvas 是连接 Agent Server/backend 的控制表面；workspace/backend 决定 Agent 与工具运行环境；可以选择 OpenHands Agent 或 ACP 外部 Agent。 | main 文档持续变化；Canvas、特定 Agent、ACP subprocess 和 runtime/backend 不是同一比较对象，实际部署须按固定版本和 backend 核实。 |

## 研究与评测材料

- Yang 等，[SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793v3)，arXiv v3，2024-11-11。论文在具体模型、任务和运行条件下研究 ACI 设计。可支持“Agent 与计算机交互的接口值得作为变量考察”；不证明某一种接口在所有任务上占优。
- OpenAI，[Introducing SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/)，2024-08-13。介绍 Verified 数据集、专业开发者标注与 FAIL_TO_PASS 等验证思路。
- OpenAI，[Why we no longer evaluate SWE-bench Verified](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)，2026 年官方说明，2026-12-07 访问。OpenAI 表示停止用 SWE-bench Verified 报告模型表现，理由包括审计发现测试不能接受部分功能正确解、问题描述欠明确以及公开任务的污染风险。此处仅转述发布方对该数据集的审计和报告决定；不能据此推论其他 benchmark 具备相同问题，也不能说所有 benchmark 都无效。

## 比较产品时可支持的判断及边界

1. CLI/IDE/Web 是用户入口；本机、云端、容器或自管 worker 是执行位置；Agent/runtime 是产生与派发动作的组件；测试与人工 review 是验收途径。品牌可横跨多种组合。
2. 产品选型应记录任务、surface、运行位置、权限/网络、模型配置、产物和验收；研究单项技术因素时，才应尽量固定其余条件。
3. 一次测试通过只支持指定代码、环境、命令和断言的结论；不能自动证明改动最小、无安全回归、可部署或满足全部业务要求。
4. 本轮没有运行 Codex、Claude Code、OpenCode、Cursor/Grok Build、Aider、SWE-agent、mini-SWE-agent 或 OpenHands，也没有复现 benchmark、审计企业账户策略、验证性能/成本或实际隔离强度。动态页面和主分支材料需在后续引用时按日期重新核对。

