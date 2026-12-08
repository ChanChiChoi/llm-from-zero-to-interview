# 第 20 册第 8 章：权限模型与安全沙箱的当前资料与适用边界

核对日期：2026-12-07

本记录保存权限、确认、沙箱和工具执行路径相关的外部资料，以及这些资料能支持的主张。产品行为按对应文档核对日期和平台理解；案例中的显示名修复流程及审阅账本均为教学构造，不代表生产测量或真实执行。

## OWASP 对过宽 Agent 能力的分类与建议

来源：[OWASP LLM06:2025 Excessive Agency](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/?lang=us)、[OWASP LLM03:2026 Excessive Agency](https://genai.owasp.org/llm2026/llm032026-excessive-agency/)、[OWASP ASI02: Tool Misuse and Exploitation](https://genai.owasp.org/agentic-applications-2026/asi02-tool-misuse-and-exploitation/)

- OWASP 2025 LLM 风险目录将 Excessive Agency 编为 LLM06:2025，指出过宽功能、过宽权限和过多自主性是常见根因；建议缩小扩展集合与单个扩展功能，避免开放式 Shell/URL 工具，按最小权限连接下游系统，在下游执行授权，并对高影响操作要求用户批准。
- 当前 2026 LLM 风险目录的页面标题将 Excessive Agency 编为 LLM03:2026；2026 Agentic 应用目录另列 ASI02: Tool Misuse and Exploitation。不同版本和目录的编号不可混用。
- 这些是 OWASP 风险分类和安全建议，不是对某个产品实现的安全认证，也不能证明具体部署已经落实控制。

## 不可信仓库中的 Git 命令

来源：[OWASP AI Agent Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html)

- Git 读取仓库配置；包括 `core.fsmonitor`、`diff.external`、`diff.<driver>.textconv`、filter driver、签名验证程序及 pager 等配置可让 Git 启动外部程序。OWASP 资料列出 `git status`、`git diff`、`git log`、`git show` 等自动查看命令也可能触发这些路径。
- 对不可信或 Agent 可写的工作区，建议把 Git 本身（含 IDE/Agent 宿主自动执行的 Git）放在沙箱内，不把这些命令默认视为纯只读；命令行参数加固不能替代隔离。
- 这是对仓库配置执行行为的防御建议。不同 Git 版本、配置、过滤器和执行集成会影响具体触发路径，不能只凭命令名称判断实际行为。

## 对一次具体操作的用户确认

来源：[OWASP Transaction Authorization Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Transaction_Authorization_Cheat_Sheet.html)、[OWASP AI Agent Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html)

- OWASP 交易授权指南提出用户应能识别并确认对交易有意义的数据（What You See Is What You Sign），并要求授权过程由服务端执行。
- OWASP Agent 安全资料进一步建议执行组件核实确认属于当前主体和准确工具调用、仍然有效且尚未使用；目标或参数变化时重新确认，并在执行前原子地检查和消费确认记录。
- 将交易确认原则应用到 Agent 补丁、文件或远端写操作，是本章采用的工程设计推论。规范化摘要、短时有效和单次使用的实现仍需按系统并发、重放和故障模型验证，不应说成 OWASP 定义的 Agent 通用 API。

## Claude Code Shell 沙箱的当前合同

来源：[Claude Code sandbox 文档](https://code.claude.com/docs/en/sandboxing)、[Claude Code permissions 文档](https://code.claude.com/docs/en/permissions)

- 截至核对日，内置 Shell 沙箱默认关闭；启用后覆盖受控的 Shell 命令及其子进程，不自动覆盖内建文件/Web 工具、MCP 服务器、hooks 等外部执行路径。支持平台和具体配置有范围限制。
- 文档默认规则中，写入范围通常限制在工作目录、临时目录及显式开放目录，但读取仍可覆盖本机大部分文件，包括 `~/.ssh` 和 `~/.aws/credentials`；子进程继承运行器环境变量，可能包括 Secret。网络直接路由被代理控制，但 allowed domains 和权限模式共同影响出站行为。
- 当平台不支持沙箱或启动依赖检查失败时，默认可能不带沙箱执行；配置 `sandbox.failIfUnavailable=true` 可将其设为启动失败。产品文档建议通过实际行为探针确认隔离，不应只看配置开关或界面标签。
- 以上只描述该产品、文档核对日和所述本地 Shell 沙箱。不能外推为 Claude Code 所有工具、云环境或其他 Agent 平台的通用合同。

## SSRF、凭据和生成代码环境

来源：[OWASP SSRF Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html)、[OpenAI Agents API Sandbox security](https://developers.openai.com/api/docs/guides/agents-api/environments/security)

- SSRF 防护必须结合实际网络连接目标来设计。仅检查用户提交的 URL 文本或域名无法覆盖解析结果、重定向和连接地址变化带来的风险；控制应落在适用的网络请求边界。
- OpenAI Agents API 的安全说明指出，沙箱中运行的生成代码可访问其环境文件、环境变量和网络；应用自己的 API key 应保留在沙箱外，出站连接应按批准范围控制，第三方凭据可由受信任代理提供。
- Agents API 资料是 OpenAI 当前托管环境的合同示例，不能推出任意容器或本地执行器也有相同边界。通用工程原则是检查真实进程可读的文件、继承的环境变量与网络出口。

