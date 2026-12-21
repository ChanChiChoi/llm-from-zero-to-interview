# 第25册公开消费者范围与安全风险证据（2026-12-21）

## 研究问题

用户要求第25册的垂域模型以面向全球公众开放为假设，因此核对公开入口下哪些风险属于模型行为、哪些还需应用层约束，以及应如何限定本项目的安全主张。研究只支持范围和评估设计，不替项目决定真实客服政策、法律义务、语言覆盖或上线阈值。

## 来源与可支持主张

1. **NIST, Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile, NIST AI 600-1（2024-07-26；NIST 页面于 2026-04-08 更新）**  
   [NIST 发布页](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)；[报告 DOI](https://doi.org/10.6028/NIST.AI.600-1)。  
   这是面向生成式 AI 的跨行业、自愿风险管理 profile，旨在支持产品、服务和系统在设计、开发、使用与评估中的可信性考虑。它可支撑本册按具体产品场景建立风险管理与评估面；不能被写成强制行业标准、法律合规证明或本项目的服务阈值。

2. **OWASP GenAI Security Project, LLM01:2025 Prompt Injection**  
   [官方条目](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)，核对页面第 13–58 行及第 60–90 行。  
   条目区分直接用户注入与来自网页/文件等外部内容的间接注入，并列举信息披露、输出操纵及未授权功能等可能影响；缓解方向包括最小权限、外部内容隔离、人审高风险操作和定期对抗测试。页面明确提示，prompt injection 可能无法被完全消除。这支持把所有公开输入和引用内容视为不可信、另设独立服务控制和分语言/攻击测试；不支持“system prompt 能彻底阻止攻击”或“训练完成等于安全”。

3. **OWASP GenAI Security Project, LLM02:2025 Sensitive Information Disclosure**  
   [官方条目](https://genai.owasp.org/llmrisk/llm022025-sensitive-information-disclosure/)，核对页面第 7–12 行与第 15–22 行。  
   该条目列出个人身份、金融、凭证和业务机密等敏感信息风险，并指出 system-prompt 限制可能被 prompt injection 绕过。这支持避免把权限与隐私边界只押在模型文字指令上；不决定本项目必须收集的字段或保留期限。

4. **OWASP Top 10 for Large Language Model Applications（2025 版入口）**  
   [OWASP 项目页面](https://owasp.org/projects/top-10-for-large-language-model-applications)。  
   页面将 prompt injection、insecure output handling、sensitive information disclosure、excessive agency、overreliance 和 unbounded consumption 等列为应用层风险类别。该列表可用作遗漏检查和项目内挑战分类的来源；不能被解释为完备的全球威胁清单或风险概率排序。

## 对本项目的推论与决策边界

- 用户明确要求公开全球访问，故产品主目标从“只向客服同事给建议”调整为 public_consumer 直接回复；历史坐席建议保留成隔离的辅助轨。此产品定位是用户要求，不是外部来源推导出的唯一设计。
- 公共访问提高了直接输入、语言差异、隐私诱导、提示注入和滥用负载的重要性。安全训练、红队评估、过度拒答和服务端访问控制要分别记录，不能把模型响应分数当作系统安全证明。
- “面向全球”不等于模型已支持所有语言。对没有经过合格语言/语境审核的输入，本项目只定义待验证状态和澄清/人工帮助候选，不宣称已验证的多语言安全。
- 当前 ABCD 对话、内部 assistant_behavioral_response 样本和 v0.4 红队包仍属于历史数据/坐席建议轨。直接消费者回应要独立建立输入合同、system prompt、任务参考、review rubric 和 family split。
- 本项目无真实订单、支付、身份或消息发送工具；本轮只更新设计合同，没有改变执行权限，也没有运行模型或验证模型安全。
