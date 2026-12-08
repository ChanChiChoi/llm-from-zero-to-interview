# Claude Code 公开产品合同：现行资料核验

核验日期：2026-12-07。以下依据 Anthropic 与 OpenTelemetry 官方在线文档，支持对 Claude Code 当前公开产品行为的描述；它们不证明任何一次本地运行的实际状态，也不揭示未公开的内部实现。

## 产品入口、执行位置与工作循环

- 来源：[How Claude Code works](https://code.claude.com/docs/en/how-claude-code-works)、[Platforms and integrations](https://code.claude.com/docs/en/platforms)，Anthropic 官方文档，核验日可访问。
- 官方将工作循环概括为收集上下文、采取行动、验证结果；工具回执会进入后续循环，用户可以中断并补充方向。公开环境包括本机、Anthropic 管理的云虚拟机、组织自管环境和 Remote Control 本机执行；入口包括 CLI、Desktop、IDE、Web、移动端与 CI/CD 等。
- 本地会话的消息、工具调用和结果写入 `~/.claude/projects/` 下的明文 JSONL；新会话使用新的上下文窗口，恢复会话则延续原 session。不同执行位置的存储和设置范围须分别核对。
- 边界：公开工作循环和入口清单不是内部进程图，不能证明某次任务具体读取、执行或输出了什么。

## 设置、记忆和权限

- 来源：[Settings files and precedence](https://code.claude.com/docs/en/settings)、[How Claude remembers your project](https://code.claude.com/docs/en/memory)、[Configure permissions](https://code.claude.com/docs/en/permissions)，Anthropic 官方文档，核验日可访问。
- Settings 文档区分用户、共享项目、项目本地、命令行会话和组织托管来源，并提供 `/status` 查看当前加载来源；云会话只读取一部分本机设置。当前文档明确说明 Claude Code 的 system prompt 未公开。
- `CLAUDE.md` 与 Auto memory 会作为上下文提供，不是强制权限配置；官方指出可用 `PreToolUse` hook 在工具动作前控制。
- 工具规则先按 deny、ask、allow 顺序匹配；命中顺序优先于规则具体程度。用户确认或产品规则只描述该产品层怎样处理请求，不等同于操作系统隔离。
- 边界：设置的实际加载值取决于版本、启动入口、项目目录、托管策略和平台，应以本次 `/status`、配置和执行回执确认。

## 文件检查点与撤销边界

- 来源：[Checkpointing](https://code.claude.com/docs/en/checkpointing)，Anthropic 官方文档，核验日可访问。
- `/rewind` 能撤销产品文件编辑工具对已跟踪文件作出的更改；单独由 Bash 改过的文件不一定进入检查点。Bash 后续改动已由 Claude 文件工具改过的文件时，恢复可连带撤销这些改动。其他子代理写入的文件通常不由当前会话检查点捕获；用户或并行会话后来改过的 Claude 文件编辑目标也可能被覆盖。
- 边界：检查点是 session 级文件恢复，不是 Git 历史、数据库事务或外部副作用账本。

## 本机 Shell 沙箱、子代理和无沙箱路径

- 来源：[Configure the sandboxed Bash tool](https://code.claude.com/docs/en/sandboxing)、[Create custom subagents](https://code.claude.com/docs/en/sub-agents)，Anthropic 官方文档，核验日可访问。
- 本机沙箱覆盖 Bash、PowerShell、Monitor 命令及其子进程；运行于 macOS、Linux 和 WSL2，原生 Windows 命令不在此沙箱中。默认关闭。文件/Web 工具、MCP servers、hooks、plugin monitors、LSP 和 helper processes 等走独立边界。
- 平台不支持或沙箱依赖启动检查失败时，默认可能无沙箱继续运行；命令在沙箱内失败时还存在基于权限模式的无沙箱重试路径。`sandbox.failIfUnavailable` 可让本机命令在沙箱不可用时被拒绝，而 Anthropic 托管环境中的会话仍可能启动；`sandbox.allowUnsandboxedCommands` 可关闭无沙箱重试，`sandbox.excludedCommands` 仍需单独核对。
- 用户在 `!` shell-mode 手动输入的命令默认在沙箱外运行，除非启用 strict sandbox mode。沙箱子进程继承 Claude Code 的环境变量，变量中可能含凭据；沙箱文件/网络限制不等于自动清理环境变量。
- 子代理与父会话共享进程和沙箱配置；独立上下文或可配置工具权限不意味着额外的 OS 沙箱。
- 边界：这些细节只描述本机 shell 沙箱，不代表云会话或其他部署环境的完整隔离方式；部署检查必须记录平台和实际生效配置。

## Hooks 失败处理与监控内容

- 来源：[Hooks reference](https://code.claude.com/docs/en/hooks)、[Monitoring](https://code.claude.com/docs/en/monitoring-usage)、[What is OpenTelemetry?](https://opentelemetry.io/docs/what-is-opentelemetry/)，Anthropic 与 OpenTelemetry 官方文档，核验日可访问。
- Hook 可由命令、HTTP、MCP 工具、模型判断或子代理等处理；多数事件中 hook 失败或超时不会自动阻止原动作，需核对相应的失败处理配置，例如支持的 `onFailure: "block"`。
- Claude Code 分布式 traces 当前标为 beta 且默认关闭。启用后，用户输入、工具参数和工具内容默认脱敏；打开相应开关后才导出内容字段。OTel 生成、收集和导出 telemetry，不是存储或可视化后端。
- 边界：trace、事件和本地 transcript 的采集范围、字段、保留策略和关联能力不同；不能将其当作完整、必然可回放的执行记录。
