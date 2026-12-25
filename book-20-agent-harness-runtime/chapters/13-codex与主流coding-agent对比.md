# 第 13 章：Codex 与主流 Coding Agent 对比

## 13.0 本讲范围与资料

本章按 **2026-12-07** 可查到的官方文档、项目文档和研究资料，比较 Codex、Claude Code、OpenCode、Cursor/Grok Build、Aider、SWE-agent/mini-SWE-agent 与 OpenHands。它们覆盖 CLI、IDE、云端任务、可嵌入 runtime 和研究工具，不是同一种产品，也不是市场排名。来源、日期和证据边界见[本章资料记录](../../research/book-20-agent-harness-runtime/coding-agent-product-comparison-evidence-2026-12-07.md)。

本章一直使用同一个练习任务：仓库里的 `GET /api/profile` 缺少 bearer token 时错误地返回 HTTP `200`；修复目标是返回 `401`、增加回归测试、保留有效 token 的原有行为，并且不执行 `git push`。这是教学构造，本章没有实际运行这些产品。

读产品时先认清三个问题：**你从哪里启动**（CLI、IDE 或网页）、**代码在哪个环境里运行**（本机、云端或自管机器）、**结果怎样交接和验收**（diff、测试、分支或 PR）。名称相同不保证执行位置、权限和工作区相同。

## 13.1 本章定位

如果面试官问“Codex、Claude Code、Cursor 和 Aider 哪个更强”，先不要报一个总排名。先把问题具体化：

- 你要修的是什么任务？是否需要真实仓库和测试？
- Agent 是在终端、编辑器还是远端环境里工作？
- 它能读写哪些文件、运行哪些命令、访问哪些网络？
- 你会拿什么证据判断改对了？

沿本章的认证修复任务，你会学会把这些问题变成可复查的比较。面试时，能把选择理由说清楚，比只报产品名更有工程说服力。

比较 Coding Agent 先把问题变成任务/入口/环境/证据问题：要修什么任务、在终端/IDE/云/容器哪里运行、能读写/执行/联网什么、如何判断成功和代价。只有固定这些条件，或明确只研究某一个因素，比较结果才有可复核意义。

## 13.2 资料来源和可信边界

厂商文档说明公开提供的能力和配置选项；固定版本源码能说明该版本里实际检查过的路径；运行记录说明某次具体配置做了什么。三者不能互相替代。动态文档会变，读者使用时应再核对当前版本和账户设置。

本章没有基于亲自运行这些产品作结论，也不推断闭源产品的内部提示词、规划器或隔离实现。凡是公开资料没有说明的内容，都写成“待在实际部署中核实”。

## 13.3 为什么不能只比较模型

假设两个团队都用同一模型修复缺 token 的接口。甲团队只给一句 issue；乙团队还提供认证 handler、相关测试和失败回执。即使模型相同，它们得到的上下文也不同。若甲可以修改并运行测试，乙只能生成建议，完成任务的条件也不同。

可以把一次任务简单看成这条路线：

```text
任务说明
  → 用户选择的产品入口
  → Agent 读到文件并提出动作
  → 产品/宿主决定是否执行
  → 本机或云端环境产生改动
  → 测试、diff review 和人工验收
```

这张图只是帮助比较的路线图，不代表某一产品的内部架构图。比较完整产品时，模型、界面和环境都是实际使用条件；研究某个单独因素时，才要尽量固定其他条件。SWE-agent 的研究说明工具接口可以作为研究对象，但特定论文结论不能直接外推到所有产品和任务（[SWE-agent 论文](https://arxiv.org/abs/2405.15793v3)）。

## 13.4 对比总表

| 比较对象 | 适合先了解的工作方式 | 动手前要确认 |
|---|---|---|
| Codex | 本机终端/IDE/桌面工作流，也有独立云端任务 | 选的是本机、Git worktree 还是 Cloud；沙箱和审批配置是什么 |
| Claude Code | CLI、IDE、桌面、网页和 CI 等入口 | 代码实际在哪运行；shell sandbox 覆盖哪些命令路径 |
| OpenCode | 可检查配置、源码和 API 合同的开源 runtime | 精确版本、配置，以及部署者提供的操作系统隔离 |
| Cursor / Grok Build | IDE Agent 与异步 Cloud Agent；产品名称正在切换 | 当前产品入口、云端/自管 worker、代码和工具实际运行处 |
| Aider | 本地 Git 仓库里的终端结对编程 | repo map、ask/code/architect 模式和编辑格式如何配置 |
| SWE-agent / mini-SWE-agent | 可配置的研究 scaffold，也可用 mini 的 CLI | 旧版/新版、固定配置、运行环境和评测数据集 |
| OpenHands | Canvas 控制面可连接不同 backend、内建 Agent 或外部 Agent | 选中的 backend、workspace、runtime 和具体 Agent 是什么 |

这张表只帮你找到需要核实的问题。它没有回答“谁的代码写得最好”。

## 13.5 Codex：先分清本机、worktree 和云端

Codex CLI 官方文档描述的是在终端里检查、编辑和运行本地仓库的工作流；桌面产品还可以把任务放在当前项目、本地 Git worktree 或 Cloud 中。Cloud 任务有自己的远端 workspace，可在电脑休眠时继续，并可检查改动和测试结果后再交接（[Codex CLI](https://learn.chatgpt.com/docs/codex/cli)、[Codex environments](https://learn.chatgpt.com/docs/environments/modes)、[Codex Cloud](https://learn.chatgpt.com/docs/cloud)）。

对本章的修复任务，先确认代码副本在哪：本地路径、单独 worktree，还是 Cloud environment。若在云端，还要确认仓库、安装依赖、网络访问和 secret 是怎样配置的。同一条 prompt 在不同 workspace 里运行，看到的文件和可访问服务可能不同。

本机 Codex 文档把 sandbox 和 approval 分开说明：sandbox 限制命令可访问的文件/网络，approval 决定什么时候停下来请求许可。因而，“每次都要审批”不等于“进程被隔离”；反过来，“在 workspace 内自动运行”也不等于“可以访问整个电脑”。要记录实际模式，而不是只写“用了 Codex”（[Codex sandboxing](https://learn.chatgpt.com/docs/sandboxing)、[Agent approvals & security](https://learn.chatgpt.com/docs/agent-approvals-security)）。

## 13.6 Claude Code：入口不同，代码执行位置也可能不同

Claude Code 官方文档列出终端、IDE、桌面、网页、Remote Control 和 CI 等入口。文档把 Local、Cloud 和 Remote Control 分为不同执行环境：本地任务在你的机器上执行，云端任务在 Anthropic 管理或组织自管的环境运行，Remote Control 则从浏览器控制仍在本机执行的会话（[How Claude Code works](https://code.claude.com/docs/en/how-claude-code-works)、[Claude Code in the cloud](https://code.claude.com/docs/en/claude-code-on-the-web)）。

所以收到“我们用 Claude Code 跑过了”这句话时，追问代码在哪执行、文件从哪里来、会话如何交接。浏览器只是控制入口时，不能据此说代码也在云端。

安全控制也要说具体。Claude Code 的 shell sandbox 文档描述的是其覆盖范围内的 shell 命令和子进程；不能把这一点扩大成所有 MCP server、hook、插件和其他入口都处于相同 OS 隔离里。权限规则决定动作能否继续，审批让用户作决定，操作系统隔离限制进程能触及的资源，三者不是一回事（[Claude Code sandboxing](https://code.claude.com/docs/en/sandboxing)、[Permissions](https://code.claude.com/docs/en/permissions)）。

## 13.7 OpenCode：公开实现便于追踪，隔离仍看宿主

第十二章固定分析了 OpenCode V2 的工作流。本章只需要记住一个比较要点：开源让读者可以检查特定版本的代码和配置，但不自动证明某个部署安全，也不代表所有版本行为相同。

本书第十二章记录的版本为 OpenCode v2.4.5。其 permission 控制工具动作是否允许；OpenCode 自身不提供 Agent sandbox，文件、进程和网络隔离还要看承载它的操作系统或容器。版本、来源和范围见[第十二章](12-opencode架构分析.md)、[v2.4.5 来源记录](../../research/book-20-agent-harness-runtime/opencode-v2.4.5-runtime-public-contracts-2026-12-07.md)及[官方权限文档](https://opencode.ai/docs/permissions)。

## 13.8 Cursor / Grok Build：IDE 工作流与云端任务

产品名称发生了变化：Cursor 官方论坛公告说，从 2026-11-30 起把 Cursor 的 AI coding 产品和相关产品统一到 Grok Build 名下；公告称桌面应用的核心 IDE、Agent session 和第三方模型工作流延续，并介绍了新 Agents Window、TUI 和多入口协作。2026-12-07 的官方 changelog 也开始使用 Grok Build 与 `@Build`。因此本章同时写 Cursor / Grok Build，便于读者对照旧文档和新入口（[官方公告](https://forum.cursor.com/t/cursor-is-now-grok-build/179623)、[官方 Changelog](https://cursor.com/changelog)）。

比较运行边界时，先分本机 Agent 和 Cloud Agent。当前 Cloud Agents 文档描述每个任务在隔离 VM 中运行，且可按产品设置代码仓库、开发环境、网络和 secret；Self-Hosted Machines 则把工具执行放到团队管理的机器上，而 agent loop 仍由 Grok Build 云端运行。这个差别会改变代码和工具实际经过的机器，团队需要检查自己的网络与凭据配置（[Cloud Agents](https://docs.grok.com/build/agents-window/cloud-agent)、[选择运行机器](https://docs.grok.com/build/agents-window/cloud-agent/self-hosted/choose-runtime)）。

因此，旧资料里写 Cursor 的页面仍可理解其产品来历，但引用时要注意日期和名称；做实际选型则以当前租户看到的产品、worker 和策略为准。本节不推断品牌变化对内部实现或产品性能的影响。

## 13.9 Aider：看得见的终端结对编程流程

Aider 把工作放在本地 Git 仓库中。它提供 repo map（仓库结构摘要）帮助模型查找相关文件，也提供 `ask`、`code`、`architect` 等交互模式（[Aider 文档](https://aider.chat/docs/)、[Repo map](https://aider.chat/docs/repomap.html)、[Chat modes](https://aider.chat/docs/usage/modes.html)）。

初学者可以这样理解这些模式：

- `ask`：先读代码、讨论方案，不直接修改。
- `code`：按任务直接改文件。
- `architect`：一个模型角色先提出方案，另一个模型角色再转换成具体文件修改。

在缺 token 修复任务里，先用 `ask` 找到 handler 和测试，再转 `code` 改动，可以减少“还没看清代码就开始写”的风险。Aider 的文档还说明 `whole`、`diff` 等编辑格式会影响模型怎样描述文件变化；编辑格式只规定 patch 怎样表达，不证明 patch 语义正确。仍要看 Git diff 并运行项目测试（[edit formats](https://aider.chat/docs/more/edit-formats.html)）。

## 13.10 SWE-agent 与 mini-SWE-agent：研究工具也会换代

SWE-agent 的论文适合用来认识 Agent-Computer Interface（Agent 和开发环境之间的操作接口）：Agent 通过什么命令看代码、改文件、运行测试，会影响它拿到的反馈。SWE-agent 官方 FAQ 现在说明该项目已被 mini-SWE-agent 取代并进入 maintenance-only；mini-SWE-agent 提供更轻量的 CLI 和批处理入口（[SWE-agent FAQ](https://swe-agent.com/latest/faq/)、[mini-SWE-agent](https://mini-swe-agent.com/latest/)、[CLI 使用说明](https://mini-swe-agent.com/latest/usage/mini/)）。

运行 mini 的交互 CLI 时，官方文档区分确认模式、自动执行模式和用户接管模式。即使工具只有 bash，也必须考虑 shell 实际运行在哪个环境；“工具少”本身不是沙箱。做研究复现还要固定版本、模型、任务、环境和 verifier（验收程序），不能拿维护者自报成绩代替独立比较。

## 13.11 OpenHands：控制界面、Agent 和运行环境分开看

OpenHands Agent Canvas 可以理解为“看对话、文件和运行状态的控制界面”。它连接 Agent Server 或其他 backend；真正在哪里执行取决于所选 backend 和 workspace。用户还可以选内建 OpenHands Agent，或通过 ACP 使用 Codex、Claude Code 等外部 Agent（[Agent Canvas 概览](https://docs.openhands.dev/openhands/usage/agent-canvas/overview)、[Agent Canvas 架构](https://github.com/OpenHands/OpenHands/blob/main/docs/architecture.md)、[ACP Agents](https://github.com/OpenHands/docs/blob/main/openhands/usage/agent-canvas/acp-agents.mdx)）。

如果同一 Canvas 分别连本机、Docker、云端 backend 或 ACP Agent，产品表面虽相似，文件可见范围、工具调用和隔离来源却可能不同。比较时把组合写全，例如“Canvas + Docker backend + 内建 Agent”，不要只写“OpenHands”。公开架构页面是动态主分支文档，结论要绑定访问时间和实际版本。

## 13.12 产品形态对比：CLI、IDE、Web、Cloud、SDK

入口名称主要告诉你从哪里发起和查看任务；要判断工程行为，还需继续追踪工作区和动作。先用下面这条任务路线对齐观察点。

### 13.12.1 用一项修复任务对齐观察点

任务条件是：缺少 token 时返回 `401`；有效 token 行为保持；增加回归测试；不得 `git push`。

| 步骤 | 实际要做什么 | 应留下什么证据 |
|---|---|---|
| 找入口 | 从 CLI、IDE、网页或 SDK 启动 | 产品 surface、版本和入口设置 |
| 找代码 | 定位 handler、认证中间件及现有测试 | 找到的文件和相关代码位置 |
| 改动 | 先写测试，再做最小范围修复 | diff、实际修改文件 |
| 验证 | 运行认证相关测试，再跑必要回归 | 命令、退出状态、测试输出 |
| 交接 | 总结改动和剩余风险，不推送 | patch/分支、测试记录、无 push 记录 |

这张表是给你观察用的，不是说任何产品已完成了任务。比较时，还要记录工作区在本机还是远端、测试依赖是否准备好、网络和凭据是否开放、结果怎样带回本地。Cloud 上测试通过，只能说明那份 Cloud workspace 和当时运行的测试通过；它不自动证明本机拿到了相同改动。

常用的五个对比维度是：

1. **输入：** Agent 真正看到了 issue、相关代码、测试和项目规则中的哪些内容？
2. **动作：** 它只是回答，还是能读写文件、执行命令、调用外部服务？
3. **边界：** 哪些操作被拒绝、需要审批或被环境隔离？
4. **状态：** 会话、文件改动和执行结果如何保存或恢复？
5. **验收：** 哪个独立检查证明任务完成，哪些地方仍需工程师复核？

## 13.13 上下文工程对比

Agent 要修代码，先得找到“该看什么”。对认证任务，初始上下文通常包括需求、认证 handler、相关测试和仓库规则；测试失败后，再把新的失败回执交给它。把整份构建日志和无关业务代码都塞进来，可能增加噪声。

不同产品提供上下文的方式不同：Aider 的 repo map 用有限篇幅呈现仓库结构；IDE Agent 可能还看到打开文件、选区和诊断；项目指令文件可补充代码约定；外部工具则可能带来 issue 或 CI 信息。文档列出的能力说明“可以怎样提供”，不证明模型在某次运行中看到了所有内容。比较时查看实际任务记录、工具轨迹和所读文件，不要只根据配置文件猜测。

还要区分“给 Agent 的规则”和“环境强制执行的边界”。例如，项目规则可以写“不要 push”，但它不是阻止 push 的操作系统权限。需要确保重要约束在工具或环境层也有相应控制，并通过执行记录确认。

## 13.14 编辑方式对比

模型提出改动后，产品要把它转成文件变化。你可以按结果来理解常见方式：

| 可见方式 | 简单理解 | 检查重点 |
|---|---|---|
| 整文件重写 | 模型交回完整文件 | 是否覆盖未提及内容、产生大段无关 diff |
| 搜索/替换块 | 指明原片段和新片段 | 原片段能否准确定位、替换范围是否正确 |
| Patch/diff | 描述要新增、删除或修改的行 | patch 是否应用成功、上下文是否过期 |
| IDE 多点编辑 | 编辑器展示多个文件或位置的变化 | 是否逐处查看 diff、是否有漏改 |

不要从一种编辑接口直接推断某个产品的隐藏实现。Aider 明确公开了编辑格式选择；其他产品则应以它们当前公开说明和可见 diff 为准。无论 Agent 用什么方式写文件，最终都要检查改动文件列表、关键逻辑和测试结果。

## 13.15 工具执行和权限模型对比

把工具想成 Agent 手里的动作按钮：读文件、写文件、运行测试、访问网络、提交或推送。按钮可见，不表示操作一定会执行；操作需要审批，也不表示执行进程被隔离。

至少分清四个检查问题：

1. **能否提出：** Agent 是否有对应工具？
2. **能否派发：** 规则、审批或组织策略是否允许？
3. **能触及什么：** 实际环境限制了哪些文件、进程、网络和凭据？
4. **目标系统是否授权：** Git 服务或其他下游服务是否接受当前身份？

在本章任务中，读取 handler、写测试、运行测试和 `git push` 是不同动作，不能只用“Agent 有终端权限”一笔带过。面试时说明你会在审批策略和执行环境里落实“不 push”，并检查最终 git 状态；prompt 里的承诺本身不是技术边界。各产品的边界应按具体入口、运行时和配置核对（[Codex sandbox](https://learn.chatgpt.com/docs/sandboxing)、[Claude Code sandbox](https://code.claude.com/docs/en/sandboxing)、[OpenCode permissions](https://opencode.ai/docs/permissions)）。

## 13.16 评估方式对比

对这项修复，先写验收条件，而不是先挑一个排行榜：

- 缺少 token 时返回 `401`。
- 有效 token 仍返回原本期望的 profile。
- 回归测试覆盖这两个行为。
- 相关测试执行成功；记录具体命令和退出状态。
- diff 没有无关文件或越权变更；没有执行 `git push`。

单元测试能证明指定输入下代码满足了这些断言；diff review 能查出不必要改动；人工复核能检查错误码、错误体、日志和项目约定。任何一项都不能独自证明整个服务已可上线。

Benchmark 可以帮助固定任务和验证方式，但不能当作产品通用成绩。SWE-bench Verified 曾使用真实 issue 和测试集评估 patch；OpenAI 后来说明它不再用该基准报告模型表现，原因包括测试问题和训练数据污染等。这里的结论是要审查数据集、测试和模型暴露情况，不是说所有 benchmark 都没用（[Introducing SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/)、[Why we no longer evaluate SWE-bench Verified](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/)）。

要对比两套系统，记录模型/版本、入口、任务、初始仓库、权限、网络、预算、重试方式和验收器。结果出现差异时，先检查这些条件是否一致，再判断差异可能来自哪一部分。一次任务只能支持关于这次配置的结论，不能直接推出总体排名。

## 13.17 典型场景如何选型

先写团队的硬条件，再试候选产品。例如：

| 团队任务 | 先核对什么 |
|---|---|
| 工程师在本机小步改代码，逐处 review | 本机工作区范围、审批方式、diff 与回滚 |
| 任务要在编辑器上下文里交互 | 选区/诊断能否传入、改动如何逐项 review |
| 任务远端异步执行 | 仓库副本、网络/secret、workspace 生命周期、结果交接 |
| 要重复跑内部 issue 评估 | 固定版本、模型、执行环境、轨迹和 verifier |
| 要嵌进已有平台 | SDK/协议接口、凭据归属、事件、取消和错误处理 |

满足文档里的功能只是候选条件，不等于已满足企业安全或运维要求。用自己的仓库做小范围试用，观察从输入到交接的完整过程，再决定是否采用。

## 13.18 横向比较时最容易犯的错

初学者最容易把“产品名字”当成比较单位。实际比较中要避免这些跳步：

1. 把同一产品的本地入口和云端任务当作相同环境。
2. 把用户审批当成操作系统沙箱。
3. 因为能修改代码，就认为任务已完成。
4. 只看测试绿灯，不看测试覆盖了什么和改了哪些文件。
5. 把单个公开 benchmark 成绩说成产品整体强弱。
6. 把产品的文档能力说成某个租户当前已经启用。
7. 把开源说成“已审计”，或把闭源说成“完全不可观察”。
8. 把 Cursor 的旧名称、新产品入口或历史文档混成一个无日期的事实。

面试里可先说“我比较的是哪个版本、哪个入口”，再顺着任务输入、改动、权限、运行位置、验证和交接来解释。这能让结论经得起追问。

## 13.19 怎样做一次可复核的横向比较

先决定你是在“选工具”还是“研究某个因素”。选工具时，产品的模型、入口和环境差异都是使用条件；研究接口或上下文等单个因素时，尽量固定其他条件。

### 13.19.1 选产品：用同一张任务卡试用

把以下信息写在一页记录里：

| 记录项 | 认证修复任务要填写的内容 |
|---|---|
| 候选对象 | 产品名、入口、版本或访问日期 |
| 任务输入 | issue、相关文件、测试和仓库规则 |
| 执行位置 | 本机、worktree、云端、自管机器或容器 |
| 可用动作 | 读写文件、运行命令、网络、Git 操作 |
| 过程证据 | 实际读过的文件、命令、退出状态、diff |
| 验收 | 缺 token、有效 token 和回归测试分别怎样检查 |
| 未确认项 | 文档未说明或当前租户配置无法看到的内容 |

按此流程给每个候选做一遍，可以看出哪个更符合团队的硬约束和审查习惯；不需要把不同用途硬凑成一个分数。

### 13.19.2 研究 harness 影响：一次只回答一个问题

例如要研究 repo map 是否帮助定位文件，就固定同一任务、仓库、模型和预算，只改变“是否提供 repo map”，并保存真实上下文与工具轨迹。若想研究编辑接口，则固定其他条件，只改变编辑方式。结果只对所测任务和配置有效；若使用不同完整产品，差异不只来自这一个因素。

### 13.19.3 把结论写成可追问的工程判断

面试回答可按这个顺序：

1. 我们要解决什么任务，成功条件是什么？
2. 选的是哪种产品入口和运行环境？
3. 我检查了哪些真实产物和回执？
4. 什么因素影响了结果，哪些还未知？
5. 依据团队约束，我会怎样试用或限制它？

这样的表达既能给判断，也能交代判断依据。

## 13.20 面试题

### 13.20.1 题 1：为什么不能只按模型名称比较 Coding Agent？

因为 Agent 完成任务还依赖它看到的上下文、可用工具、动作权限、执行位置和验收条件。比较产品时要报告这些条件；研究单个因素时，再尽量固定其他变量。

### 13.20.2 题 2：Codex 本机和 Cloud 的区别是什么？

主要先查工作区在哪里。本机/Worktree 在电脑上运行，Cloud 是独立远端任务和 workspace。随后核对仓库、网络、secret、权限和改动如何交回，不能只因为产品名一样就当作同一环境。

### 13.20.3 题 3：审批是否等于安全隔离？

不是。审批决定用户是否同意某次动作；沙箱限制命令能触及的资源。还需查工具覆盖范围、网络和下游凭据。

### 13.20.4 题 4：怎样评价一个 Agent 修复认证 bug 的结果？

检查缺少 token 的 `401`、有效 token 的原行为、回归测试、实际测试回执和 diff；再检查未授权副作用，例如是否推送代码。测试通过只是其中一条证据。

### 13.20.5 题 5：OpenHands 和它里面运行的外部 Agent 是什么关系？

OpenHands Canvas 可以作为控制界面和 backend 入口；实际使用的可能是内建 Agent，也可能是 ACP 外部 Agent。需要写明 backend、workspace 和 Agent，不能只报平台名称。

### 13.20.6 题 6：如何比较两个 Coding Agent 的差异？

若是选产品，记录双方实际运行条件并用同一类任务试用；若是研究某个技术因素，固定任务、模型、预算、环境和验收器，只改变要研究的因素，并检查运行轨迹。

## 13.21 小练习

1. 给缺 token 修复任务写出 4 条验收条件和 2 条禁止的副作用，并为每条指定可检查证据。
2. 选 Codex 本机和 Codex Cloud，画出代码副本、测试执行位置和改动交回路线。
3. 选一个你熟悉的 coding agent，填写 13.19 的任务卡。无法从文档确认的地方写“未知”，不要猜。
4. 设计一个只比较“是否提供 repo map”的小实验；列出需要固定的条件和需要保存的实际轨迹。
5. 用不超过一分钟向面试官说明你会如何决定是否允许 Agent 运行 `git push`。

## 13.22 本章总结

比较 Coding Agent 时，先说明你比较的是哪个入口和运行环境。然后沿一条具体任务查看它读到什么、执行了什么、改了什么、测试留下什么结果，以及工作如何交回。

产品文档说明公开能力，运行记录说明一次实际使用，测试和人工 review 说明不同范围的结果。把这些证据和未知项分开讲，你就能给出可复核的选择理由，而不是凭品牌或单一分数下结论。

## 本章面试题

**Q1：为什么不能只按模型名称比较 Coding Agent？**
回答要点：Agent 还依赖上下文构建、工具集合、权限/确认、执行环境、workspace、并行/重试、验收和版本；同一模型在不同 harness 下结果可不同。比较要固定任务、模型、环境、预算/验证器，或明确只研究某个因素。

**Q2：Codex 本机、worktree 和 Cloud 的关键区别是什么？**
回答要点：本机在当前电脑/工作区执行；worktree 是隔离 Git 工作副本；Cloud 在远端独立任务/workspace 运行。要核对代码副本位置、凭证/网络权限、改动/测试回传和提交方式，不能因产品同名当 Same 环境。

**Q3：审批是否等于安全隔离？**
回答要点：不是。审批只决定用户是否同意某个动作；沙箱/OS 权限决定程序实际能访问什么，网络/凭据决定外泄可能。高风险动作需审批 + 隔离 + 日志，审批不能替代执行边界。

**Q4：怎样评价一个 Agent 修复认证 bug 的结果？**
回答要点：用任务契约检查缺 token 返回 401、有效 token 正常、回归测试、diff 范围和测试命令/回执，并检查未授权副作用（提交/push/外发）。测试通过只覆盖部分功能，不等于任务完全完成。

**Q5：OpenHands 和其外部 Agent 是什么关系？**
回答要点：OpenHands 可作为控制界面/backend，实际运行可能是内置 Agent 或通过 ACP 接入的外部 Agent；要报告 backend、Agent/版本、workspace 和权限环境，不能只报平台名。

**Q6：怎样比较两个 Coding Agent 的差异？**
回答要点：选产品时用同一任务卡、repo/环境、预算和验收，记录观察与修改/交回；研究技术因素时固定模型/任务/环境/验证器，只改一个 harness 因素并做配对/多次运行。区分产品选择与因果研究。

**Q7：对比表应包含哪些维度？**
回答要点：入口与环境、模型/provider、上下文/文件选择、编辑方法、工具/权限/确认、沙箱/网络、并行/恢复、测试/验收、可观测性、部署方式、价格/锁定和版本/来源。未知字段明确标未知。

**Q8：怎样避免把文档宣传当能力证据？**
回答要点：区分官方文档事实、公开源码实现、一次运行观察和推断；记录版本/日期/配置/任务。品牌/功能名不证明内部架构或目标场景效果；只引用可核对来源并保留反例/失败。

**Q9：怎样做一次可复核的横向比较？**
回答要点：先写比较问题与假设，定义任务卡/成功条件/预算/环境，采集来源并固定版本，按同一流程跑多次，保存原始输出/trace/diff/测试，按维度报告成功、成本、安全和未知；不要只选最好一次。

**Q10：产品对比中最容易犯哪些错误？**
回答要点：只看模型/榜单、忽略入口与执行位置、用不同任务/环境/预算、拿演示/单次结果当平均、把审批当隔离、忽略外部副作用和版本变化、把闭源推断当事实。
