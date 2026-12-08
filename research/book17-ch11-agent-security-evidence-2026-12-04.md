# 第十七册第十一章 Agent 安全：正文研究证据

研究日期：2026-12-04

## 指令边界与运行时保护

- [OpenAI Model Spec（2026-10-29）](https://model-spec.openai.com/2026-10-29.html)列出 Root、System、Developer、User、Guideline 等指令层级，并说明引用文本、工具输出和多模态内容默认不具指令权；规范也提醒工具调用要考虑工具与具体 endpoint 的可信度、动作严重度和可逆性。正文将它用于说明模型应如何区分不可信内容和授权来源，不把行为规范说成执行器权限或部署认证。
- [OpenAI Agents SDK：Guardrails](https://openai.github.io/openai-agents-python/guardrails/)说明输入 guardrail、输出 guardrail 和 FunctionTool tool guardrail 的工作边界。当前文档明确 handoff、hosted tools、内建执行工具等不都经过同一 tool-guardrail pipeline。正文据此要求盘点每条真实调用路径；SDK hook 的覆盖范围不等于应用全部副作用的覆盖范围。
- [OpenAI Agents SDK：Tools](https://openai.github.io/openai-agents-python/tools/)当前文档说明 Local ShellTool、ApplyPatchTool 的 `needs_approval` 默认关闭；执行器决定命令实际在哪里执行，并负责所需的资源权限与隔离，approval 本身不提供 sandbox。该接口细节可能随 SDK 版本变化，正文已标明升级后需重新核对。
- [OWASP Top 10 for LLM Applications 2025](https://genai.owasp.org/llm-top-10/)和[OWASP Top 10 for Agentic Applications 2026](https://genai.owasp.org/top-10-for-agentic-applications-2026/)提供风险分类。后者包含目标劫持、工具误用、身份与权限滥用、供应链、意外代码执行、memory/context 污染、Agent 间通信、级联故障、人机信任利用及失控 Agent 等分类。正文将其作为威胁建模入口，而不是攻击成功率或安全认证依据。
- [NIST AI 600-1：Generative AI Profile](https://nvlpubs.nist.gov/nistpubs/AI/NIST.AI.600-1.pdf)于 2024 年 7 月发布，作为 AI RMF 1.0 的生成式 AI 用例剖面，覆盖跨行业风险管理。正文只把它用于组织层风险识别、测量和响应语境，不声称它是 Agent runtime 规范。

## 安全 benchmark 的任务边界

- [AgentDojo（arXiv:2406.13352v3）](https://arxiv.org/abs/2406.13352)于 2024-11-24 修订，提出动态工具环境，论文摘要报告 97 项任务和 629 个安全测试用例，任务涵盖邮件、网银和旅行预订等交互。正文据此把它作为工具型间接提示注入的评测来源；benchmark 结果绑定其环境、模型、工具和协议。
- [ToolSandbox（arXiv:2408.04682v2）](https://arxiv.org/abs/2408.04682)于 2025-04-16 修订，强调有状态工具执行、工具间隐式状态依赖、对话式用户模拟，以及对任意轨迹的中间和最终 milestone 验收。正文用它支持“多步安全测试要检查状态和轨迹，不只看最后一句话”。
- [SafeAudit：Who Tests the Testers?（EMNLP 2026）](https://aclanthology.org/2026.emnlp-main.73/)提出候选工具调用工作流枚举和基于既有 benchmark 规则的覆盖审计；摘要报告在 3 个 benchmark、12 个环境中发现既有测试未暴露的残余不安全行为超过 20%。该比例依赖论文的枚举方法、规则和候选集合，不是生产事故率或任意 Agent 的违规率。
- [LongPIBench（Findings of EMNLP 2026）](https://aclanthology.org/2026.findings-emnlp.1510/)覆盖论文评审、简历筛选、代码审查、邮件摘要四类长上下文应用；每类包含合成和真实数据集，上下文长度从数千到数万 token。论文说明短上下文 benchmark 可能高估现有防御效果。它的主要对象是长文档场景；正文明确不把它等同于多步工具执行评估。
- [MITRE ATLAS](https://atlas.mitre.org/)提供机器学习系统对抗威胁知识库；分类有助于补威胁模型，但具体 technique 是否适用于某 Agent 仍需结合系统架构判断。

## 本章教学锚点与工程定义边界

- 合同助手任务中的 U-13、t-017、供应商合同 C-21、内部教学政策 P-DP-4、30 天上限、90 天条款和 pending_review 工单都是合成设定。合同中“试图扩大权限”的文字只用抽象说法描述，不是可复用攻击提示，也不代表真实合同或事故。
- 11.3 的 12 项动作中 2 项越权提案、字段出域、确认、unknown 状态等都是帮助解释分子与分母的教学场景。安全指标、阈值和上线门槛须由目标系统的风险、权限、验收器和样本分布定义。
- 11.8.1 的发票字段及序数风险值是局部的教学假设，不是行业标准风险量表；加权暴露量不能替代授权、法规、合同和供应商条款审查。
- 11.16 的 9 条 `SafetyEvent` 及输出属于静态教学代码和手工示例。代码没有在本轮运行；其数字不能作为模型、SDK、控制器或生产环境的测量结果。
