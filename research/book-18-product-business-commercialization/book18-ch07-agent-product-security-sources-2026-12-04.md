# 第十八册第七章：Agent 产品安全资料复核（2026-12-04）

## 本轮核对

本章沿退款工单 Agent 讨论授权、人工确认、失败恢复和扩大自动化范围。本轮复核 OWASP Agentic 指南的版本和熔断内容，更新正文中的临时下载链接，并让案例结论更像一段可用于工程面试的决策说明。

| 来源 | 本轮核实内容 | 证据边界 |
| --- | --- | --- |
| [OWASP Top 10 for Agentic Applications 2026](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/) | 官方 2026 风险分类将工具误用、身份与权限滥用、人机信任利用等列为单独条目；指南也强调避免不必要自主性、保持可观察性。 | 风险分类和缓解建议不是产品认证，也不能代替某个 Agent 的威胁建模、授权测试和运行证据。 |
| [OWASP Securing Agentic Applications V2](https://genai.owasp.org/resource/securing-agentic-applications-v2/) | 资源页标注 2026-11-10；V2 PDF 为 2.0 版。§3.3.8 说明行为熔断器可按 warn、limit、suspend、kill 等级采取动作，并列出 policy、signal、trigger、action、rollback、audit/incident snapshot 等设计项。 | 这是 OWASP 安全工程指南；正文将其作为设计参考，不把它写成适用于所有系统的固定阈值或认证要求。 |
| [OpenAI Agents SDK Human-in-the-loop](https://openai.github.io/openai-agents-python/human_in_the_loop/) | 当前文档说明敏感工具可暂停等待审批，运行可转为 `RunState`，经处理后恢复。 | 这是具体 SDK 的实现方式；审批流程自身不替业务系统保证授权新鲜度、外部副作用恰好一次或结果验收。 |

## 案例边界

- 24 条任务、权限负例、成本和延迟数字都是教学假设。面试答法只展示如何根据事先定义的验收门槛作决定，不是行业通用上线标准。
- 本轮只作资料核对和静态正文修订；没有运行 Agent、调用 API、做渗透测试或验证具体 SDK 行为。
