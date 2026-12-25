# 第十七册第十二章 Agent 综合系统设计：正文研究证据

研究日期：2026-12-04

## 研究问题与范围

本轮核对第十二章系统设计与讲解组织所涉及的 Agent 执行闭环、工具边界、guardrail 覆盖、trace 与工作流评估。教学主线沿用第十一章合成任务：U-13 在租户 `t-017` 下审核合同 `C-21:v7`，合同保留期为 90 天，教学政策 `P-DP-4:v3` 的上限为 30 天；若超限，只能创建 `pending_review` 工单。这里的主体、编号、版本、期限、时限和条款位置均为教学设定，不代表真实客户、政策或生产效果。

## 核对到的工程事实

- [OpenAI，《A Practical Guide to Building Agents》](https://openai.com/business/guides-and-resources/a-practical-guide-to-building-agents/)（2026-01-15）面向产品和工程团队，讨论 Agent 使用条件、工具、指令、编排和 guardrails；指南称其经验来自多次客户部署，并建议以渐进方式建设编排。正文借此支持先从有明确任务边界的单 Agent/workflow 设计开始，再按实际约束增加协作复杂度。该指南不是对所有任务收益的独立对照研究，不能据此宣称某种架构普遍更优。
- [OpenAI Agents SDK Tools](https://openai.github.io/openai-agents-python/tools/)（2026-12-04 页面核阅）区分 OpenAI 托管工具、本地/运行时工具、FunctionTool、Agent-as-tool 等类型；FunctionTool 可以按参数类型和注释构造 schema。文档还说明，绕过工具运行时直接调用包装函数会跳过 SDK 的校验、guardrail、超时、错误处理和 tracing 等路径。它支持“工具接口、宿主运行时和业务授权不是一回事”的讲解；具体能力会随 SDK 版本变化。
- [OpenAI Agents SDK Guardrails](https://openai.github.io/openai-agents-python/guardrails/)（2026-12-04 页面核阅）区分输入、输出和 tool guardrails 的触发位置。当前文档说明 tool guardrails 使用 FunctionTool 执行路径，本地 MCP 可配置相应检查；handoff、若干 hosted tools、内建执行工具及 `Agent.as_tool()` 并非全部经过相同的 tool-guardrail pipeline。正文将其用于提醒按真实调用路径逐一核对控制覆盖，不将单个 SDK hook 说成应用级完整授权。
- [OpenAI Agents SDK Tracing](https://openai.github.io/openai-agents-python/tracing/)（2026-12-04 页面核阅）把一次 workflow 表示为 trace，并用 spans 记录模型生成、工具调用、guardrails、handoff 和自定义事件等运行操作。它能帮助定位一轮执行在哪里偏离预期；业务对象是否持久化、租户是否匹配、最终工单状态如何，仍需由外部服务查询和业务验收证明。Tracing 还受配置与组织数据保留策略等条件限制。
- [OpenAI Evaluate agent workflows](https://developers.openai.com/api/docs/guides/agent-evals)（2026-12-04 页面核阅）建议用 trace 诊断单次失败，把失败案例变成可重复测试，并在 prompt、tool 或 workflow 改动前后重复评测；检查范围包括最终响应和重要中间动作，例如工具调用及 handoff。正文据此把 trace、外部状态与回归样本分开讲：trace 用于定位过程，验收器检查任务结果，复测检查变更是否引入回归。
- [OpenAI Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)（2026-12-04 页面核阅）介绍 LLM judge 与人工标注各自的成本、可扩展性和偏差限制，建议采用清楚的 rubric，并对 judge 与人类标注的一致性进行校准。正文保留“开放任务可使用 rubric、人工抽样和 judge”的条件性表述，不把 judge 分数当成业务状态真值。

## 证据边界

- 外部资料支持这里所述的公开接口、文档建议和实践视角；本章合同轨迹、事件、工单 ID、阈值、输出与评估样本是教学案例，不构成本地运行、生产经验或任何模型/框架的性能比较。
- OpenAI 实务指南属于厂商对工程团队的指导和其部署经验总结，不是跨行业的独立对照试验；本文只据此引用渐进式编排建议，不外推收益幅度。
- Agents SDK 的 tools、guardrails 和 tracing 文档会随实现迭代。记录的是 2026-12-04 页面所述行为；版本升级后应按所用工具类型重新确认 guardrail 覆盖与 tracing 输出。

## 上游证据入口

- [第十章 Agent 评估研究记录](book17-ch10-agent-evaluation-evidence-2026-12-04.md)：工作流评测、trace 指标和验收器边界。
- [第十一章 Agent 安全研究记录](book17-ch11-agent-security-evidence-2026-12-04.md)：指令边界、工具授权、外部副作用及安全 benchmark 范围。
