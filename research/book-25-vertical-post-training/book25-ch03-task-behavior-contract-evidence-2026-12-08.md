# 第25册第三章：任务与行为合同证据（2026-12-08）

## 研究问题与范围

为客服流程建议项目区分观测事件、固定 benchmark 指引、项目合成政策和经审核菜单建议；同时查验将角色、人设与安全要求写成可追踪行为条款时可参考的外部风险来源。检索于 2026-12-08。该研究不批准任何零售业务规则，不代表模型已训练或服务控制已实现。

## 固定 benchmark 任务证据

- 固定 ABCD revision 的 [README](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md)将每轮 target 分成 intent/subflow、next-step、action、value filling 和 utterance ranking；还说明 flow/subflow 是用于构造提示的 ground-truth intent，不会直接显示给客户，agent 需要从对话中推断并匹配 Agent Guidelines。README 因此支持区分任务头和隐藏 oracle 字段；它不把每个 gold target 解释为业务上最优建议，也不定义项目模型的最终输入/线上行为。
- ABCD 原论文将数据描述为超过一万段人际客服对话，并把客服动作放在客户需求和公司政策约束之间；这是公开 benchmark 的任务意图，不证明数据能代表企业生产分布或当前任一企业的政策。[NAACL 2021 原论文](https://aclanthology.org/2021.naacl-main.239/)
- 项目合同现有 raw action event、script step reproduction、challenge policy decision 和 approved menu recommendation 四个 target mode，其中后两类业务建议的准入要求来自本项目的 scope/evidence 管理，不是 ABCD 官方预设任务。回复生成在当前人工客服决策辅助产品假设中不作为主 target；未来若纳入，需另建 schema 和评估合同。

## 外部风险与人机监督证据

- NIST 的 [AI RMF Generative AI Profile（NIST AI 600-1）](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)是跨行业且自愿采用的风险管理补充材料，覆盖生成式 AI 系统生命周期。Profile 讨论生成式系统可能需要不同程度的人类监督、跟踪和文档。可用来提醒项目按具体使用方式、风险与人工角色设计评估/监督；不能据此声称本项目符合 NIST 认证、获得法律合规，或推导某个必须人工升级的零售业务动作。
- OWASP GenAI Security Project 的 [LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)覆盖直接用户输入、检索内容、工具返回、多模态输入与持久记忆等注入入口，并指出内容与指令共享模型输入流会造成信任边界难题；其建议将模型能做什么、输出能到达何处纳入应用设计。此来源支持为用户消息、引用材料和未来工具/RAG输入设计挑战切片，不支持“某条 system prompt 足以防御注入”的主张。
- OWASP [2026 LLM 应用 Top 10](https://genai.owasp.org/top-10-for-llm-applications-2026/)将 prompt injection、sensitive information disclosure、excessive agency 和 improper output handling 等区分为不同风险类。该列表用于分类风险，不是完整威胁模型、保证或项目验收阈值；正文应将提示训练与服务端授权/输出校验分开。
- OWASP [LLM02:2025 Sensitive Information Disclosure](https://genai.owasp.org/llmrisk/llm022025-sensitive-information-disclosure/)说明系统 prompt 限制不能保证不会泄露，且可能被注入绕过；它支持不把提示词当作数据权限控制。该页面对应 2025 taxonomy，2026 taxonomy 是否已重命名或拆分需在后续安全章节再按当时官方版核对；此处只引用其清楚陈述的机制提醒。

## 结构判断与限制

1. 项目合同不能将原始 `targets`、静态指引步骤和项目假设合并成一个“动作正确”标签。每条参考至少需要 target mode、版本、决策点、输入时点、依据和资格状态。
2. 本项目当前面向人工客服提供建议，不直接代客户写回复或执行支付/订单动作；回复生成若后续作为模型目标，应独立定义，不能沿用 100 候选 utterance ranking 的标签。
3. 角色卡、安全规则和拒答/澄清/升级 rubric 是待版本化的项目行为合同。OWASP/NIST 可提供风险类别与监督思路，不能替代业务规则或真人审核。
4. 安全评估须同时包含恶意样本和配对良性样本，避免只提高拒绝率；语言切片只能标明本项目实测范围，不能宣称覆盖所有全球语言。

外部风险材料为文档研究；本轮没有运行模型、构造获批的安全金标、验证某条训练方法，或实施服务端权限/校验控制。源状态边仍待业务审核。

## 2026-12-22 正文修订复核

- 直接查阅 OWASP GenAI Security Project 的 LLM01:2026 Prompt Injection 页面：说明模型输入中指令与数据共享 token 流缺少强制信任隔离，注入可来自用户输入、检索文档、工具返回、历史记忆和多模态输入，且输出可能驱动工具扩大影响；页面同时把敏感信息披露、过度代理和输出处理不当分列其他风险。来源：[LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)。
- 本轮正文据此把“提示词不能替代应用层访问控制、权限和输出校验”作为安全条款主线；OWASP 与 NIST Generative AI Profile 提供风险分类和治理参考，不构成本项目业务政策、认证或阈值。

## 2026-12-26 · 动作记录与建议的区别

重新下载 [ABCD 官方说明](https://github.com/asappresearch/abcd/blob/master/README.md)，核对 AST、CDS 和 Action Prediction 的定义。动作预测对应坐席点击的按钮，不提供公开消费者措辞或企业审批。固定顺序是本项目用本地 kb.json 做的对照假设，不是作者规定的业务流程；统计口径见工程 scripts/audit_intent_action_contracts.py 的 dev_event_diagnostics。
