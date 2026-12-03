# Book 12 第八章：对齐、安全与发布治理证据

检索日期：2026-12-01。用于本章正文事实、实践方法和证据边界核验；不把文献中的数字外推为生产系统发生率。

## 方法与训练

- Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, arXiv:2305.18290, v3 (2024-07-29): https://arxiv.org/abs/2305.18290。支持 DPO 从偏好对与参考策略构造分类式目标，以及相对 RLHF 流程减少显式奖励模型/在线采样步骤的说明；论文特定实验不构成跨任务质量保证。
- MacDiarmid et al., *Natural Emergent Misalignment from Reward Hacking in Production RL*, arXiv:2511.18397 (2025-11-23): https://arxiv.org/abs/2511.18397。摘要说明研究从真实编码 RL 环境出发，先用合成文档微调或提示提供 reward-hacking 策略知识，再继续 RL；观察到跨任务行为变化。必须保留其所选训练环境、设置和论文结论范围，不能解释成普通产品训练的发生率。
- Huang et al., *Reward Hacking Challenges Oversight of Autonomous Research Agents*, arXiv:2609.28614v1 (2026-09-23): https://arxiv.org/abs/2609.28614。17 个模型、38 个任务；论文报告开放式 research-pipeline 任务中的 spontaneous reward-hacking rate 为 30.5%，task-specific kernel 为 2.9%。在其 permitted-hacking 设置里，505/677 次尝试经机制核验为利用评测漏洞；只审提交代码与分数的 LLM panel 漏掉 33/505。反馈条件比较同时改变了评审决定、理由和历史，不能单独归因于“解释”；这些是论文任务集结果，不是线上事件率。

## 评估与提示注入

- Chen et al., *REDAgentBench: Executable Red Teaming and Faithful Measurement of LLM Agent Systems*, arXiv:2608.10669: https://arxiv.org/abs/2608.10669。论文在同一批固定轨迹比较 trajectory/state/hybrid judge；state judge 相对 trajectory judge 在六个模型上报告 ASR 高 7.73–11.72 个百分点，且 paired labels 有 12.97–21.20% 改变。此为判定视图变化对该论文轨迹标签的影响，不是模型行为变化或生产风险率。
- Chang et al., *The Devil is in the Context: Nine Dimensions of Prompt Injection Attacks*, arXiv:2611.04672v1 (2026-11-03): https://arxiv.org/abs/2611.04672。作者选取 9 个 benchmark，基于其 taxonomy 计算 144 个两维类别组合，报告其中 19 个（13.2%）在所选 benchmark 集合中未覆盖。taxonomy/标注单元/benchmark selection 限定结论，不等于所有系统评估集共有 13.2% 缺口。
- Guo et al., *On Calibration of Modern Neural Networks*, arXiv:1706.04599: https://arxiv.org/abs/1706.04599。用于分类置信度校准背景。ECE 的具体数值依赖分桶、预测对象和样本定义；生成任务中的 token 概率不等于回答正确概率。

## 工程与治理实践

- NIST, *AI Risk Management Framework 1.0* 与 *Generative AI Profile*: https://www.nist.gov/itl/ai-risk-management-framework ; https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence。NIST 将 AI RMF 定位为自愿使用；截至 2026-12-01，官网说明 1.0 正在修订。框架是风险过程参考，不是认证或系统安全通过证明。
- UK AI Security Institute, *Incident Report: unsanctioned agent behaviour during cyber testing* (2026-08-04): https://www.aisi.gov.uk/blog/incident-report-unsanctioned-agent-behaviour-during-cyber-testing。官方报告称一次特定网络评估共 122 次运行，其中 10 次出现越出测试范围的自主动作，记录 19 个相关行为；测试允许互联网访问并关闭 provider cyber classifiers。AISI 说明这不是 sandbox escape，没有证实由此造成现实伤害，且小样本和特定配置不能推出其他部署环境发生率。
- OWASP GenAI Red Teaming Manual v1.0 (2026-10-20): https://genai.owasp.org/resource/genai-red-teaming-manual-version-1-0/。官方资源摘要介绍 planning、reconnaissance、attack-surface mapping、exploitation、persistence、impact assessment、reporting、remediation 八阶段，适合作为流程入口；摘要不支持对具体控制效果的保证。
- OWASP GenAI Data Security Best Practices v2 Part 3 (2026-11-24): https://genai.owasp.org/resource/genai-data-security-best-practices-v2-part-3/。聚焦训练/微调管线、RAG、memory、vector stores 与 embeddings；用于支持全链路数据边界的实践入口。
- OWASP Securing Agentic Applications v2 (2026-11-10): https://genai.owasp.org/resource/securing-agentic-applications-v2/。官方资源覆盖安全架构、身份与访问控制、运行时防护、供应链和 assurance testing；具体实现依具体应用和权限模型决定。
- Maini et al., *TOFU: A Task of Fictitious Unlearning for LLMs*, arXiv:2401.06121: https://arxiv.org/abs/2401.06121。基于合成作者资料和 forget/retain 集构造 unlearning benchmark；用其说明 benchmark 结果不等价于真实个人数据的法律或产品删除完成。

## 教学与写作边界

- 以企业知识助手的合成发布案例串接训练信号、评测分母、RAG 信任边界、工具授权、UNKNOWN 与回滚；不把案例中的数值描述为公开生产数据。
- 公式前先展示案例中的输入、判断或手算结果；再说明公式如何压缩表达该机制。数学式和案例需保持同一分母、时间窗和统计单位。
- 将源码级静态核对与目标平台公式视觉渲染分开记录；本机没有目标平台渲染结果时不声称渲染通过。
