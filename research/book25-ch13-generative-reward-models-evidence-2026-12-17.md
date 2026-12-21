# 第13章生成式奖励模型（GRM）：研究证据（2026-12-17）

## 研究问题与范围

核对生成式奖励模型（Generative Reward Model, GRM）与传统标量奖励模型、LLM-as-a-judge 的关系；了解 rubric、原则生成、critique、逐回答打分、分数提取、GRM 后训练方式与推理成本。项目语境是 `assistant_behavioral_response` 内部客服流程建议。来源只支持方法说明和作者报告的实验范围，不证明本项目标签、模型、数据量或收益。

检索日期为 2026-12-17。检索词包括 `generative reward model`、`pointwise GRM`、`DeepSeek-GRM SPCT`、`rubric reward model`、`DeepSeek-V4 GRM`、`critic reward model`、`PEFT LoRA causal LM`、`Transformers chat template training`。优先检查 arXiv、ACL Anthology 与 Hugging Face 官方文档的原文/固定版本。

## 方法与一手证据

| 来源 | 证据与可支持主张 | 边界 |
| --- | --- | --- |
| Liu et al., *Inference-Time Scaling for Generalist Reward Modeling*, arXiv:2504.02495v3（2025-09-25）[论文](https://arxiv.org/abs/2504.02495)、[全文](https://arxiv.org/html/2504.02495) | 论文区分 reward 生成范式（scalar、semi-scalar、generative）与评分模式（pointwise、pairwise）。Pointwise GRM 可对单条或多条回答各自生成评价，再从文本提取分数；论文以自适应 principles、critique、分项 reward 形成 DeepSeek-GRM 路线。Self-Principled Critique Tuning（SPCT）使用拒绝式微调和 rule-based online RL 训练 reward 生成行为；推理时可并行采样并投票，或由 meta-RM 引导投票。 | 这是论文所述 DeepSeek-GRM/SPCT 实现和其评测任务，不是所有 GRM 的必要定义或通用训练配方。论文报告在特定 RewardBench 等基准上的结果，不可外推至小型客服数据。 |
| DeepSeek-AI, *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*, arXiv:2606.19348v1（2026-04-26）[论文](https://arxiv.org/abs/2606.19348)、[§5.1.1 全文](https://arxiv.org/html/2606.19348#S5.SS1) | §5.1.1 表示易验证任务可用 rule-based verifier/test；较难验证的任务使用 rubric-guided RL data 和 GRM 评价 policy trajectory。报告进一步称 actor network 本身兼任 GRM，并直接对该 GRM 做 RL 优化。 | 报告该段没有公开完整评分 schema、数据标注/生成细节、reward 到策略更新的完整接口、独立校准细节和全部训练参数；不能将此说成可逐项复现的 recipe，也不能把作者的稳健性主张当成独立验证结论。 |
| Yu et al., *Self-Generated Critiques Boost Reward Modeling for Language Models*, NAACL 2025 [论文页与摘要](https://aclanthology.org/2025.naacl-long.573/) | Critic-RM 研究以“生成并筛选 critique，再联合微调 critique generation 与 reward prediction”为一类方法；表明 critique 可以作为 RM 训练目标的一部分，而不等同于仅用预设 prompt 调用 judge。 | 论文的模型、数据和实验条件特定；摘要所报基准提升不是客服任务的预计收益。它不是 DeepSeek-GRM/SPCT，也不意味着 critique 天然忠实。 |

## 关键区分与失败边界

- **标量 RM：** 常见接口是 `(prompt, candidate) -> scalar`，常以同 prompt 的偏好 pair 训练。它推理短、接口直接，但单个数值难以检查究竟依据了事实、权限、安全还是措辞。
- **生成式 RM：** 输入候选、任务上下文和 rubric，语言模型逐项生成判断、短 critique/证据及最终可提取分数。它可以按 pointwise 给每个 candidate 评分，也可以将多个 candidate 置于同一输入做 pairwise 选择；“generative”与“pointwise”分别是生成范式和评分组织方式，不是同一个分类轴。
- **LLM-as-a-judge：** 这是使用语言模型评分的一类评估做法。若只是零样本/提示式调用，它未必是经过后训练的 GRM；当模型经生成式评分数据或专门目标训练，才属于本章要比较的训练路线。输出 JSON 或自然语言解释本身也不足以证明它已成为可靠的 reward model。
- **Critic-RM 与 SPCT：** Critic-RM 论文把生成 critique 与 reward prediction 联训；DeepSeek-GRM/SPCT 进一步把原则/critique 生成接入 online RL 和 inference-time scaling。二者应按具体论文名区分。DeepSeek-V4 报告所说 actor 同时充任 GRM 是另一种角色共享设计；不能与“单独训练一个 GRM adapter”混为一谈。
- **风险：** 生成输出比单标量评分多一次或多次自回归解码，格式与解析会失败且推理成本更高。论文也报告其在某些可验证任务上仍可能落后 scalar RM，复杂/专门领域、计数和原则权重会导致错评；标注本身也可能和审核者判断不一致。分数与 critique 结构化并不保证理由忠实。

## 工程接口来源

Hugging Face 官方 [Transformers chat template 文档](https://huggingface.co/docs/transformers/main/chat_templating)说明消息序列由对应 tokenizer 的 chat template 转成训练和推理 token；`add_generation_prompt` 会影响 assistant 回复起始边界，故模板和 prompt/completion mask 必须一致。[PEFT LoRA 文档](https://huggingface.co/docs/peft/package_reference/lora)说明 `target_modules="all-linear"` 是将 LoRA 应用于线性层的一种配置接口，不表示该配置对所有任务最优。这些文档支持接口用法，不支持本地模型兼容性、显存或效果结论。

结构化评价分数要被用作策略 reward，必须另行规定怎样从 criteria 产生标量；论文中的 GRM 机制没有要求使用本项目的某个均值/权重口径。生成引文能被程序检查是否为候选/上下文中的字符串，但字符串存在不等于它支持对应结论，仍需人工检查 critique 的证据忠实度。评分器比较需要同一候选和 rubric，记录 JSON schema 通过率、逐维度误差、严重失败漏报、人工一致性、生成 token 与延迟/显存，避免只比较训练损失或一个 aggregate accuracy。
