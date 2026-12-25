# 补充篇第 60 章项目表达与系统设计研究记录

检索日期：2026-12-09。研究关注项目评测、Agent 权限边界和请求追踪；本章是通用面试/工程指导，不将任何单一厂商工具包装成唯一标准。

## 主要发现

1. OpenAI 当前 evaluation best practices 将应用评测拆为目标、数据集、指标、运行对比和持续评测；强调任务专用样本、覆盖生产分布、结合人工判断、把线上失败补进回归数据。单个分数不能代替错误分析。
2. OpenAI Agent evals 文档建议用 trace 查看模型调用、工具调用、guardrail 和 handoff 在哪里偏离预期，再把真实失败变成重复测试；检查不仅覆盖最终答案，也覆盖中间工具选择和参数。
3. OWASP 2026 Excessive Agency 指出 Agent 风险常来自工具功能过多、权限过大和自治程度过高；建议最小化工具及权限、用严格 schema 验证工具输入，并对高影响动作要求审批、完整授权校验和调用监控。
4. OpenTelemetry 的 Trace semantic conventions 用 span 表示系统内/系统间的具体操作，供跨服务关联和分析；本章只建议保存请求 ID、阶段耗时和可诊断字段，不规定唯一追踪工具或 schema。
5. 本章中的简历 bullet 和评测数字是教学示例。候选人必须用本人真实数据、真实职责和可复现测量替换；不能把示例数字复制成个人成果。

## 来源与边界

| 来源 | 检索内容 | 可支持的结论 | 边界 |
| --- | --- | --- | --- |
| [OpenAI Evaluation Best Practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) | 目标、样本、指标、对照、持续评测 | 应用级 eval 的实操工作流 | 是一份厂商指南，不代表唯一评测框架 |
| [OpenAI Evaluate Agent Workflows](https://developers.openai.com/api/docs/guides/agent-evals) | trace、工具选择/参数、回归案例 | 用执行 trace 定位 Agent 失败，再固化为测试 | 该示例围绕 OpenAI Agents SDK |
| [OWASP LLM03:2026 Excessive Agency](https://genai.owasp.org/llm2026/llm032026-excessive-agency/) | 工具最小化、schema、权限、审批和监控 | Agent 工具安全设计要点 | 风险目录，不替代系统 threat modeling |
| [OpenTelemetry Trace semantic conventions](https://opentelemetry.io/docs/specs/semconv/general/trace/) | spans 与跨服务 tracing 解释 | 追踪系统操作的通用方式 | 状态为 Mixed；应按项目规范与数据治理选字段 |

## 未验证边界

- 未部署 eval harness 或 agent tracing 工具；本轮只核对官方指南。
- 未基于真实企业流量给出具体样本量、准确率目标或 SLO 阈值。
- 不建议把本章的案例指标、项目规模或业务结果直接复制到个人简历。
