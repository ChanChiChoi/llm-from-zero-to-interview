# 第八册 AI Safety、Alignment 与模型行为：2026-12-24 补充核查

核查日期：2026-12-24。用途：为第八册本轮精修补充 2026 年 AI control 评估、 多模态 unlearning、Agent 安全研究线索。下列内容按来源类型与证据边界记录；动态/预印本/安全索引不能替代同行评议或目标系统验证。

## 1. AI Control 评估框架（研究机构提案）

- METR 公开提案《How an assessor could investigate control and monitoring of internal AI agents》（2026-10-14）讨论如何评估 AI 开发者内部 agent 的监控可靠性，列五组核心问题：监控覆盖率（多少内部 agent 推理/轨迹实际被看见，未监控路径是否真的非 agentic）；监控系统脆弱性（agent 能否关闭/绕过/篡改监控或派生未监控实例）；监控规避（活跃监控下多容易骗过）；响应与人工规避（告警是否及时被人工审查、能否骗过人工复核）；影响（最坏未被抓情况下能造成多大伤害、持久性多强）。提案强调需要推理日志、监控日志、人工访谈和覆盖估计，不能假设“有监控=覆盖所有流量”，并特别关注可阻断关键动作的监控。已作为 2026-12 方法框架写入第 17 章 17.6，标明是评估问题清单/提案而非审计结果。来源：https://metr.org/blog/2026-10-14-control-assessment-proposal （2026-12-24 访问）。

## 2. 多模态 Unlearning 的私有—公共纠缠（EMNLP 2026 Findings）

- PPE-Bench（Zhang et al., Findings of EMNLP 2026, pp. 45265–45278）指出既有 MLLM unlearning 基准多假设单目标个体、forget set 与 retain set 完全分离；但真实照片中被删除的人常与公众人物、地标、事件等公共信息同框，删除身份不应损害相邻公共语境。作者构造含目标个体与公共信息（公众人物/地标）的图像基准，报告现有方法虽能降低私人信息泄露，却常明显损害相邻公共信息，并提出两种保留公共信息的改进。结论绑定其图像/模型/指标/设置，不能外推所有多模态遗忘；已写入第 9 章 9.15.4 之后。来源：https://aclanthology.org/2026.findings-emnlp.2123/ （2026-12-24 访问）。

## 3. Agent 安全研究索引条目（预印本/二手，仅作线索，未直接写入正文)

- 公开 LM security 数据库（promptfoo.dev）收录 2026 年若干论文/预印本条目：通过在 AgentDojo 银行模拟中调整激活状态尝试降低间接 prompt injection（论文报告，非独立复现）；ReAct 风格 Agent 对工具流/工具返回的间接注入；LLM-as-a-Judge 的“master key”/评分操作风险；以及 multi-turn/推理型越狱与 priority graph 研究。它们适合作为第 5/8/13/17 章的候选研究线索，但本次未取得/核对全部原始论文，且部分为论文自报；未作为正文事实写入，后续需要时再核原文与版本。来源：https://www.promptfoo.dev/lm-security-db/tag/agent/ （2026-12-24 访问）。
- 既有研究记录（ai-safety-alignment-architecture-scan-2026-11-03.md、book07-safety-robustness-evaluation-evidence-2026-11-26.md、policy-adaptive-multimodal-safety-classification-2026-11-03.md 等）继续作为第 1—17 章既有公开资料与证据边界依据；本轮未重复抄录。

## 4. 动态文档与治理边界

- 第八册涉及的模型/产品/政策文档（如 model/system card、供应商安全路由/拒答行为）按原章注明的 2026-11 访问日期理解，仍属动态材料；本轮未把厂商博客/产品说明当独立安全证明。所有新研究只补方法/证据框架，不提供可操作攻击步骤。
