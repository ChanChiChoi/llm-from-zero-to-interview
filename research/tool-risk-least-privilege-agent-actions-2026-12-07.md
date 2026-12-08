# 工具风险与最小权限控制证据

研究日期：2026-12-07

适用范围：第二十二册第十三章。核对 Agent 工具风险分类、能力和权限收窄、逐次执行授权、高影响动作审批、任务累计预算，以及 Progent 的策略机制和评测边界。

## 检索范围

本轮检索 OWASP GenAI Security Project 的 LLM03:2026 与 Agentic Applications 2026 ASI02、OWASP Authorization/Transaction Authorization 指南、OpenAI Agent 构建实践、Anthropic Claude Code auto mode 说明和 Progent v3 原文。优先查看官方指南、维护方安全指南和论文全文；章节中的 R-804、订单状态、示意调用和策略规则均为教学设定，没有连接真实客服、订单或 Agent 系统。

## 来源与证据边界

| 来源 | 资料类型与核对范围 | 可支持的结论 | 不支持的结论 |
| --- | --- | --- | --- |
| [OWASP LLM03:2026 Excessive Agency](https://genai.owasp.org/llm2026/llm032026-excessive-agency/) | OWASP GenAI Security Project 指南；风险原因、示例与缓解措施 | 将 excessive functionality、excessive permissions、excessive autonomy 列为常见根因；建议只提供必要工具和功能、避免开放式工具、限制下游权限、保留用户授权上下文、对高影响动作审批，并在每次请求路径上作完整授权检查。 | 不规定适用于所有业务的固定风险等级、工具拆分粒度、审批阈值或生产安全保证。 |
| [OWASP ASI02: Tool Misuse and Exploitation](https://genai.owasp.org/agentic-applications-2026/asi02-tool-misuse-and-exploitation/) | OWASP Agentic Applications 2026 指南；工具误用、级联与治理建议 | 将合法工具在原权限范围内被不安全使用与特权升级等风险作区分；建议按工具配置最小权限、范围/速率/出站限制、对高影响动作作人工确认、在执行前检查参数与意图，并设置预算和监控。 | 不说明某个模型一定会误用工具，也不提供经过行业验证的统一“安全预算”数值。 |
| [OWASP Authorization Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html) | OWASP 应用授权指南；默认拒绝、逐请求权限检查 | 未找到匹配允许规则时应拒绝，并在每个请求上验证权限；权限最小化可以减少不必要访问。 | 不定义 Agent 特有的模型工具接口合同或业务授权规则。 |
| [OWASP Authorization Patterns](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Patterns_Cheat_Sheet.html) | OWASP 服务级授权架构指南；PEP/PDP、服务和 Gateway 检查 | 资源服务应靠近受保护操作执行检查，核对对象与租户；PEP 仍负责执行决定，网关全流量覆盖不是默认事实。 | 不意味着所有授权都必须集中到一个远程 PDP，也不替代项目确定权威资源状态。 |
| [OWASP Transaction Authorization](https://cheatsheetseries.owasp.org/cheatsheets/Transaction_Authorization_Cheat_Sheet.html) | OWASP 交易授权安全指南；审批对象、服务端校验、执行前复核 | 用户应能识别重要交易数据；授权应服务端执行，交易数据需受保护，并在每次交易执行时检查其已获授权。 | 不规定所有 Agent 调用都需要弹窗；交易模型、认证强度和审批要求需依风险和业务流程确定。 |
| [OpenAI：A Practical Guide to Building AI Agents](https://openai.com/business/guides-and-resources/a-practical-guide-to-building-ai-agents/) | OpenAI 官方工程实践指南，页面当前标注 2026-01-15；工具设计、运行限额和人工介入 | 指南建议使用明确定义、复用且可测的工具，针对失败阈值与高风险/不可逆动作设置人工介入；书中据此支持把审批作为某些执行路径上的控制点。 | 这是 OpenAI 的设计指导，不是跨产品的强制规范或效果研究；不能据此声称某一阈值普遍最优。 |
| [Anthropic：How we built Claude Code auto mode](https://www.anthropic.com/research/claude-code-auto-mode) | Anthropic Engineering 文章，2026-03-25；Claude Code 的自动权限模式和威胁边界 | 作者说明逐项批准可能导致用户点击习惯化，并报告其产品中观察到的批准疲劳；可作为“审批次数过多会影响注意力”的产品工程观察。 | 不是受控的跨产品用户研究，不可外推具体疲劳比例或普遍因果效应；该模式的分类器与沙箱也不是通用保障。 |
| [Progent v3](https://arxiv.org/abs/2504.11703v3) 与[全文](https://arxiv.org/html/2504.11703v3) | arXiv 预印本，v3 于 2026-05-14 修订；策略表示、确定性执行、策略范围扩张/收缩、基准评估与威胁模型 | 论文提出按工具名和参数制定符号规则、每次调用由独立模块判定；将扩大允许调用集合的更新与收窄区分，扩张需要依配置审批；作者报告 AgentDojo、ASB 实验及 LangChain、OpenAI Agents SDK 集成。 | 仍是研究原型和作者报告的评测；不证明普遍生产有效性。论文明确不覆盖任务所需权限范围内的误导行为，也不处理纯文本输出攻击。 |

## 教学设定与边界

R-804 的物流查询、改地址、退款，以及策略只允许查询该订单的示意规则，用来把“风险因素”映射到“返回字段、对象边界、写入能力、状态复核、数量限制和人工流程”。它们不是某家企业的既有安全等级或生产配置。组织必须结合敏感数据定义、租户隔离、履约状态、资金流程、恢复能力、监管要求和用户预期确定具体控制。正文中的“自主性预算”是解释跨调用对象、金额、次数、时间或成本限制的设计用语，不宣称它是统一协议字段或有通用阈值。
