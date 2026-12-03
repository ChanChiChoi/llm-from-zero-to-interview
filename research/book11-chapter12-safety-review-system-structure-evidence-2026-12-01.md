# 安全审核系统：威胁分类、运行控制与评估证据

**核验日期：** 2026-12-01  
**范围：** 企业 LLM/Agent 安全风险分类、运行时控制建议、间接提示注入研究、红队流程和评估覆盖。这里只记录外部来源支持的事实及边界。

## NIST AI 100-2e2025

- **来源与版本：** NIST，*Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations*，AI 100-2e2025，2025-03-24 final；[正式版本页](https://csrc.nist.gov/pubs/ai/100/2/e2025/final)，DOI [10.6028/NIST.AI.100-2e2025](https://doi.org/10.6028/NIST.AI.100-2e2025)。
- **本轮核验：** NIST CSRC 正式摘要、版本元数据与报告执行摘要。
- **来源支持：** 报告按 AI 系统类型、生命周期阶段、攻击者目标、能力和知识组织对抗性机器学习的概念与术语；覆盖预测式和生成式 AI，也讨论嵌入模型的系统上下文。
- **边界：** 报告明确不替具体组织或应用设定可接受风险阈值。它是共同术语与分类参考，不是安全认证，也不证明某个缓解措施在衡川系统中有效。
- **证据等级：** NIST 官方技术报告。

## OWASP GenAI Top 10 for LLM Applications 2026

- **来源与版本：** OWASP GenAI Security Project，*OWASP Top 10 for LLM Applications 2026*；[正式资源页](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/)。
- **本轮核验：** OWASP 正式资源页的版本和范围说明。
- **来源支持：** 该项目将其描述为社区制定的 LLM 应用风险指南，更新 2026 风险分类并提供开发、架构和安全运营人员使用的风险说明与缓解入口。
- **边界：** 属于社区指南，不是强制标准、完整事件总体或线上检测有效性证据；不能据此推出具体拦截率或阈值。
- **证据等级：** OWASP 项目正式指南。

## OWASP Top 10 for Agentic Applications 2026

- **来源与版本：** OWASP GenAI Security Project，*OWASP Top 10 for Agentic Applications 2026*；[正式资源页](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/)，[正文 PDF](https://genai.owasp.org/wp-content/uploads/2026/11/OWASP-Top-10-for-Agentic-Applications-2026-12.6-1-1.pdf)。
- **本轮核验：** 正式资源页与 PDF 中 Agent Goal Hijack、Tool Misuse、Identity and Privilege Abuse、Human-Agent Trust Exploitation 等条目的范围和预防建议。
- **来源支持：** 指南建议将自然语言输入和检索资料视为不可信；限制 Agent 工具权限；对高影响或会改变目标的动作要求人工批准；将工具数据范围、权限范围、身份与动作控制放进系统设计。文档把 intent capsule 明确称为 emerging pattern。
- **边界：** 该指南不是控制有效性实验。intent capsule 是新兴模式示例，不是标准协议；书中 task_scope、动作确认绑定和权限交集是说明架构责任的工程设计方案，必须按真实身份与工具系统验证。
- **证据等级：** OWASP 社区指南。

## OWASP Agent Control Standard（ACS）

- **来源与版本：** OWASP GenAI Security Project，*Agent Control Standard (ACS)*，资源页日期 2026-09-01；[正式资源页](https://genai.owasp.org/resource/agent-control-standard-acs/)。
- **本轮核验：** 正式资源页摘要。
- **来源支持：** 页面称 ACS 通过 Agent 平台 middleware hooks 暴露控制点，并以运行时强制策略为目标，强调跨 Agent 框架的控制可移植性。
- **边界：** 本轮只读取资源页摘要，未读取仓库中标准全文；因此只作为“运行时控制接口正在被标准化讨论”的背景，不描述具体 hook 语义，也不声称实现 ACS 即可保证安全。
- **证据等级：** OWASP 项目正式资源页摘要。

## OWASP GenAI Red Teaming Manual 1.0

- **来源与版本：** OWASP GenAI Security Project，*GenAI Red Teaming Manual Version 1.0*，正式资源页日期 2026-10-20；[正式资源页](https://genai.owasp.org/resource/genai-red-teaming-manual-version-1-0/)。
- **本轮核验：** 正式资源页的日期和摘要。
- **来源支持：** 摘要列出计划、侦察、攻击面映射、测试、持久性、影响评估、报告和修复八个阶段，并提到模型、应用、多模态接口和 Agent，强调授权测试、可复现发现和可衡量结果。
- **边界：** 仅按资源页摘要记录，未据此声称已核实 PDF 的详细步骤或测试效果。它是红队组织流程入口，不是特定系统的风险保证。
- **证据等级：** OWASP 项目正式发布页。

## 间接提示注入：Greshake 等（2023）

- **来源与版本：** Kai Greshake 等，*Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*，arXiv:2302.12173，2023；[论文页](https://arxiv.org/abs/2302.12173)。
- **本轮核验：** 论文摘要。
- **来源支持：** 论文指出，集成应用可能从外部数据中检索攻击者安排的文本；数据与指令边界模糊时，检索内容可能影响应用中的模型行为。研究通过受控实验研究了这类风险。
- **边界：** 该研究支持“外部检索资料需要按不可信内容处理”的威胁假设；它不估计本书示例系统或今天任一产品的攻击率，也不意味着纯提示分隔即可消除风险。
- **证据等级：** 研究论文；本轮以公开摘要为主要依据。

## Nine Dimensions of Prompt Injection Attacks（2026 预印本）

- **来源与版本：** Jiamin Chang 等，*The Devil is in the Context: Nine Dimensions of Prompt Injection Attacks*，arXiv:2611.04672v1，2026-11-03 提交；[论文页](https://arxiv.org/abs/2611.04672)。
- **本轮核验：** arXiv 全文页面中的 taxonomy 介绍与 benchmark coverage 结果。
- **来源支持：** 论文提出把提示注入样本和用户授权任务、系统上下文一起分类的九维框架；作者在选取的九个 benchmark 和其标注方案中，统计 144 个两两类别组合，并报告其中 19 个（13.2%）未覆盖。
- **边界：** 这是新提交预印本、作者定义的 taxonomy 与选定 benchmark 的覆盖分析。13.2% 不能外推为所有安全评测的缺口比例，也不是攻击成功率或某个系统的风险分数。可采用的有限工程观察是：样本总量本身不能说明威胁组合已经覆盖。
- **证据等级：** arXiv 预印本；不据此表述领域共识或线上效果。

## 工程决策的证据边界

本章中的衡川客服、严重度分层、策略动作、审计字段、容量算例和 Python 记录均为教学设计。外部指南帮助列出该考虑哪些威胁和控制点；它们不能替系统提供权限事实、用户分布、业务风险阈值或安全效果。上线结论必须由本系统的固定回归数据、工具模拟器最终状态、线上切片指标、人工改判与事故复盘支持。

