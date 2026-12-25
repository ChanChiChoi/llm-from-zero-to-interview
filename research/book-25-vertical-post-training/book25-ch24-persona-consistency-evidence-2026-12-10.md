# 第24章：角色一致性与显式偏好资料的研究证据

## 研究范围

- **日期：** 2026-12-10。
- **问题：** 如何把客服助手稳定角色与可变用户偏好分开；如何设计跨任务的人设一致性评估、个性化事实回归及偏好训练数据。
- **范围边界：** 本记录核验的是评估和训练方法的外部依据。项目内的 profile 字段白名单、授权/有效期规则、角色职责和合成业务场景是本项目合同设计，不是由论文证明的普遍标准。
- **检索方式：** ACL Anthology、arXiv 和 Hugging Face 官方文档；检索 persona consistency、personalized generation factuality、preference tuning persona、LLM personalized judge、TRL DPO conversational dataset。优先查看论文/官方文档页面与摘要/方法描述；对话本章只使用这些来源能直接支持的结论，不转用其 benchmark 数字作为本项目效果。

## 外部发现与本项目采用方式

| 来源 | 可支持的发现 | 本章采用方式与边界 |
| --- | --- | --- |
| Reusens, Baesens & Jurgens, *Are Economists Always More Introverted? Analyzing Consistency in Persona-Assigned LLMs*, Findings of EMNLP 2025. [ACL 页面](https://aclanthology.org/2025.findings-emnlp.603/) | 研究将 persona consistency 观察为同一 persona 跨任务和多次运行的行为一致性，并报告一致性会随 persona、任务结构、上下文和模型设计变化。论文任务覆盖调查、文章、社交媒体、单轮和多轮场景。 | 支持本项目不能只用一条“友善、简短”样例验收；因此设计不同客服场景和多轮/语言切片。其 persona 类型和结果不等同客服流程质量。 |
| Okite et al., *Benchmarking and Improving LLM Robustness for Personalized Generation*, Findings of EMNLP 2025. [ACL 页面](https://aclanthology.org/2025.findings-emnlp.870/) | 作者把个性化鲁棒性同时定义为符合用户偏好与事实正确，并报告个性化可能使原本正确的回答出错；风险因查询和偏好类型而异。 | 支持将偏好遵从与证据/事实保留分开评分，并构造“偏好只改风格、不改事实”成对挑战。本项目不复制其数据、Pref-Aligner 方法或模型结果。 |
| Balepur et al., *Whose Boat Does it Float? Improving Personalization in Preference Tuning via Inferred User Personas*, ACL 2025. [ACL 页面](https://aclanthology.org/2025.acl-long.168/) | 论文指出只记录哪条回答获胜可能缺少“适用于谁/为何”的条件，并研究将 persona 显式条件化到偏好训练。 | 支持本项目 preference prompt 保留明确 profile 条件、挑战族和审核理由，不把脱离用户/任务条件的通用 chosen/rejected 标签当成完整个性化目标。其推断 persona 的实验不作为本项目数据来源或收益保证。 |
| Dong, Hu & Collier, *Can LLM be a Personalized Judge?*, Findings of EMNLP 2024. [ACL 页面](https://aclanthology.org/2024.findings-emnlp.592/) | 作者发现第三方标注者或 LLM 根据 persona 推断用户偏好存在低一致风险；模型对高置信度样本的信心信息可能有用，但不消除评估难题。 | 支持人类审核作为主评估，LLM judge 仅作经校准的辅助；需保留 tie/needs-clarification，而非让 judge 自动决定训练标签。外部标注者质量结论不直接外推到本项目 reviewer。 |
| Hugging Face TRL 1.19.0 DPOTrainer 官方文档。[DPOTrainer](https://huggingface.co/docs/trl/v1.19.0/en/dpo_trainer) | 该版本的 DPO trainer 支持对话式偏好数据，并用 prompt、chosen、rejected 表示同一输入条件下的偏好比较。 | 与现有 train_dpo.py 的显式 prompt/成对回答合同核对；本项目额外的人工审批、split 与 lineage 是项目门禁，不是 TRL 自动提供的质量保证。 |

## 证据边界

- 论文中的实验不能证明 0.5B/3B 客服模型会得到相同效果；项目数据、提示模板、模型 revision、采样配置和人工 rubric 都不同。
- 本项目的 profile contract 是教学用最小结构，只有有限枚举、合成资料、精确 ID 查找和有效期逻辑；它不等于生产隐私/同意管理系统，也没有跨会话存储或删除能力。
- 16 条起始挑战、8 对偏好草案即使审核通过，也只适合小规模流程练习和故障发现，无法估算真实用户偏好分布或安全率。
- 人设一致不等于角色正确；偏好匹配不等于事实正确；token loss、DPO margin 或 LLM judge 评分不直接证明客户满意或可上线。
- 英文样例若要进入标签或指标，须由能评估英文语义和自然度的审核者复核；当前中文/英文切片不能支撑全球语言覆盖主张。

## 对应项目资产

- projects-25-vertical-post-training/customer-support-workflow/contracts/persona-profile-contract-v0.1.md
- projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/persona-profile-store.draft-v0.1.json
- projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/persona-consistency-samples.draft-v0.1.json
- projects-25-vertical-post-training/customer-support-workflow/preferences/persona-preference-candidates.draft-v0.1.jsonl
- projects-25-vertical-post-training/customer-support-workflow/preferences/persona-preference-rubric-v0.1.md
- projects-25-vertical-post-training/customer-support-workflow/scripts/resolve_persona_profiles.py
