# 第 20 册第 6 章：终端执行与命令安全的当前资料与适用边界

核对日期：2026-12-07

本记录保存本章依赖的外部技术事实和来源边界。产品功能只适用于相应产品文档所描述的版本与平台；操作系统接口语义不能自动视为 Agent 执行器已经落实的保证。

## 命令解释、授权与工具范围

来源：[OWASP OS Command Injection Defense Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/OS_Command_Injection_Defense_Cheat_Sheet.html)、[Claude Code permissions](https://code.claude.com/docs/en/permissions)、[OWASP LLM06:2025 Excessive Agency](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/?lang=us)、[OWASP ASI02:2026 Tool Misuse and Exploitation](https://genai.owasp.org/agentic-applications-2026/asi02-tool-misuse-and-exploitation/)

- OWASP 命令注入指南建议能用语言库或专用 API 时优先使用；必须启动进程时，应分开传程序与参数、校验输入。结构化参数不能代替业务授权、文件权限、网络隔离或资源限制。
- Claude Code 当前权限文档说明，规则匹配命令文本；产品会解析一部分 Shell 组合写法并检查拆出的子命令，但绝对路径、包装器和 `sh -c` 等写法会影响文字规则的匹配。该产品行为不是通用 Shell 解析合同，也不是操作系统安全边界。
- OWASP 2025 LLM 风险列表使用 LLM06: Excessive Agency；2026 Agentic Applications 列表使用 ASI02: Tool Misuse and Exploitation。它们是不同分类体系，编号不可跨列表直接比较。两者都强调按任务最小化工具、权限和自主性，对高影响动作保留下游授权与必要确认。

## 沙箱、容器与网络边界

来源：[Claude Code sandboxing](https://code.claude.com/docs/en/sandboxing)、[Docker Engine security](https://docs.docker.com/engine/security/)、[OWASP SSRF Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html)

- Claude Code 文档截至核对日说明，其 Shell 沙箱可配置启用：macOS 使用 Seatbelt，Linux 和 WSL2 使用 bubblewrap；沙箱覆盖 Shell 命令及其子进程，不覆盖 Claude Code 文件工具、MCP server 和 hooks；原生 Windows 上的命令不在该沙箱中。这些是产品当前公开实现，不可推广成其他产品的保证。
- Claude Code 的内置代理按请求主机名进行网络放行，默认不终止或检查出站 TLS 的加密内容。宽域名允许规则不能证明加密请求内容安全；其安全文档还说明域名判断存在 domain-fronting 等局限。更严格的流量检查需要额外的、符合威胁模型的代理配置。
- Docker 文档要求结合守护进程、内核接口、权限模式、挂载和 socket 配置评估容器。仅仅“运行在容器里”不能证明宿主资源不可达。
- OWASP SSRF 指南指出，仅做域名 allowlist 不能防止 DNS rebinding。对由服务端替用户发起的 URL 请求，应校验解析目标并保证实际连接使用经过校验的地址，且重定向、重试遵守同一策略。该建议针对 SSRF 请求路径，不是任意 Shell 出站流量的完整控制方案。

## 资源限制、超时和进程清理

来源：[Linux cgroup v2（6.18 文档）](https://docs.kernel.org/6.18/admin-guide/cgroup-v2.html)、[Python subprocess](https://docs.python.org/3/library/subprocess.html)

- Linux cgroup v2 的 `cpu.max` 控制一段时间内可使用的 CPU 带宽；`memory.max` 是主要内存上限，但内核文档说明内存占用可能暂时超过设定值，达到上限且不可回收时会在相应 cgroup 内触发 OOM 处理。
- 向非根 cgroup 的 `cgroup.kill` 写入 `1` 会用 SIGKILL 终止该 cgroup 及其后代进程；`cgroup.events` 中 `populated` 为 `0` 表示该 cgroup 子树内没有存活进程。这是 Linux cgroup v2 语义，其他平台有各自机制。
- Python `subprocess.run(timeout=...)` 超时后会终止并等待其直接启动的 child process；文档提醒部分平台的初始进程创建阶段不可中断。此 API 说明本身不证明任意子孙进程、外部服务或先前副作用都已清理。使用 `Popen.communicate(timeout=...)` 是不同接口，超时时调用方须自行处理终止。

## 执行命令的副作用与当前风险分类

来源：[npm CLI v12 scripts](https://docs.npmjs.com/cli/v12/using-npm/scripts/)、[npm ci](https://docs.npmjs.com/cli/v12/commands/npm-ci/)、[git reset](https://git-scm.com/docs/git-reset)、[git clean](https://git-scm.com/docs/git-clean)、[OWASP LLM06:2026 Unbounded Consumption](https://genai.owasp.org/llm2026/llm062026-unbounded-consumption/)

- npm CLI v12 文档说明，本地安装相关命令会运行项目定义的生命周期脚本；`npm ci` 会移除已有 `node_modules` 后安装；`npm run test` 会运行对应的 `pretest`、`test` 和 `posttest`。依赖自身安装脚本还受 npm 当前版本和许可配置影响，不能概括成任何安装都会无条件运行全部依赖脚本。
- `git reset --hard` 会重置 index 和工作树，可能覆盖本地修改；`git clean` 删除未跟踪文件，递归和忽略文件范围取决于参数。
- OWASP 2026 LLM06: Unbounded Consumption 建议用户配额、硬预算、资源管理、沙箱、排队动作限制和 Agent 回路熔断器。指南不给所有任务共用的秒数、内存或并发阈值。

## 凭据与日志

来源：[OpenAI Agents API sandbox security](https://developers.openai.com/api/docs/guides/agents-api/environments/security)、[OWASP Logging Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html)

- OpenAI Agents API 安全文档提醒，Agent 生成的代码可以读取其执行环境中的环境变量；应用 API key 应放在执行环境之外，第三方身份应由可信服务或代理提供。该材料针对对应 Agents API 环境；一般原则是进程能读到其环境实际持有的秘密。
- OWASP Logging 指南要求按用途控制日志字段，并保护日志中的敏感数据、访问权限和保留。命令输出、完整日志和引用对象也可能含凭据、个人信息、路径或其他机密，应该在回传和持久化前执行相应治理。
