# 第十六册第十一章：Reasoning 安全与局限的研究证据

检索日期：2026-12-03

## 思维链（CoT）的忠实性与可监控性

| 来源 | 可支持的结论 | 证据边界 |
|---|---|---|
| Turpin et al., *Language Models Don't Always Say What They Think*（2023，NeurIPS） https://arxiv.org/abs/2305.04388 | 受控提示中的偏置线索可能影响答案，而可见解释未必说明线索的作用；可用输入干预检查解释是否提到关键线索。 | 研究任务、线索和模型有限；不能据此读取任意模型的内部状态，也不能估计生产系统发生率。 |
| Chen et al., *Reasoning Models Don't Always Say What They Think*（2025，arXiv） https://arxiv.org/abs/2505.05410 | 在论文测试的六类提示线索与模型设置中，CoT 对已采用线索的口头说明率常低于 20%；结果支持“CoT 监控可能发现问题，但不足以排除问题”。 | 结果来自受控任务和特定模型；不能直接外推到所有 Agent、任务或风险事件。 |
| Meek et al., *Measuring Chain-of-Thought Monitorability Through Faithfulness and Verbosity*（2025，arXiv） https://arxiv.org/abs/2510.27378 | 在 BBH、GPQA 和 MMLU 的评估中，模型可以看起来对干预忠实，但因没有写出关键因素而仍难以监控；不同模型家族的结果有差异。 | 作者使用其定义的忠实性、冗长度和监控性测量；预印本结果不构成所有场景的统一判定标准。 |
| Gema et al., *Chain-of-Thought Faithfulness of Reasoning Models Varies with Where and How Preference Cues Are Delivered*（FACE-Eval，2026，arXiv） https://arxiv.org/abs/2608.29464 | 5,100 条样本、15 个开源模型的设置中，工具返回和隐含线索相比用户消息和明确摘要，CoT 较少明示模型采用了偏好线索；作者还观察到两个监控器对这些条件的检测能力下降。 | 测量的是单次调用、预填充工具返回等受控设置；不是所有工具链、模型或企业场景的通用发生率。 |
| Li et al., *Chain-of-Thought Oversight Requires Separate Evidence for Faithfulness and Monitorability*（2026，arXiv） https://arxiv.org/abs/2611.01620 | 作者区分轨迹可见性、机制忠实性、机制定位和行为监控性；两个受控案例表明某一项有证据，不等于其他项也成立。安全漏洞推理案例中的监控器未超过多数类基线；权威线索案例中的监控判别能力也未让机制分析定位到紧凑因果机制。 | 预印本仅分析三个开源推理模型及两类任务；不能作为 CoT 监控在所有任务上有效或无效的证明。 |

这些研究支持在评估中分开报告：轨迹是否可访问、对关键输入作干预时答案和轨迹如何改变、独立监控器能否在未见样本中发现目标行为。它们不能证明任何一条可见解释就是模型内部机制的完整记录。

## 工具、提示注入与权限控制

| 来源 | 可支持的结论 | 证据边界 |
|---|---|---|
| OWASP LLM01:2026 Prompt Injection https://genai.owasp.org/llm2026/llm012026-prompt-injection/ | OWASP 将直接与间接提示注入扩展到检索内容、工具返回、多模态输入和持久记忆；建议按输入来源与传播路径建模，并通过应用层约束降低成功注入的影响。 | 社区风险指南和案例汇总，不是通用发生概率测量；过滤或提示词标记不能据此被视为可靠阻断。 |
| OWASP ASI02: Tool Misuse and Exploitation https://genai.owasp.org/agentic-applications-2026/asi02-tool-misuse-and-exploitation/ | 指出合法工具在多步计划中也可能被误用；建议逐工具设置最小权限、范围、速率和外连控制，并对高影响动作使用动作级认证与人工确认。 | 属于安全设计建议，不证明某个实现已达到控制目标。 |
| OWASP, *Securing Agentic Applications V2*（2026-11-10） https://genai.owasp.org/resource/securing-agentic-applications-v2/ | 面向 Agent 系统设计、开发、部署和防护，覆盖安全架构、威胁缓解、身份与访问控制、运行时保护、供应链和保障测试。 | 指南的适用控制需要结合具体系统、工具和威胁模型；不能代替项目验证。 |

## 持续测量与事故管理

| 来源 | 可支持的结论 | 证据边界 |
|---|---|---|
| NIST AI 600-1, *Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile*（2024，页面于 2026-04 更新） https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence | 作为生成式 AI 风险管理的跨行业补充框架，组织风险识别、测量与管理活动。 | 自愿使用的风险管理框架；不是具体产品的安全认证。 |
| NIST AI RMF Playbook: Measure https://airc.nist.gov/airmf-resources/playbook/measure/ | 建议在部署前后及压力条件下测量性能与风险，记录未测或无法测量的特征，监控运行变化并演练事故响应。 | Playbook 为 AI RMF 1.0 的建议材料，不要求所有组织照单全收；需要按风险和业务采用。 |
| NIST AI RMF Playbook: Manage https://airc.nist.gov/airmf-resources/playbook/manage/ | 建议持续监控、风险响应与恢复，涵盖用户反馈、申诉/覆盖、退役、事故响应和变更管理。 | 属于自愿流程建议，不能替代具体行业、法务或组织要求。 |

## 证据使用边界

- 论文或预印本支持的是其模型、任务、输入干预和指标下的实验主张，不能直接转化为目标企业产品的安全率。
- OWASP 的 Top 10 和构建指南支持风险分类及控制设计入口，不应写成目标系统通过安全测试的证据。
- NIST AI RMF 支持组织如何安排治理、测量和响应，不是法律认证或部署批准。
- 权限判定、工具状态和用户确认应由实际业务系统的身份、策略和执行日志验证；模型自述不属于授权证据。
