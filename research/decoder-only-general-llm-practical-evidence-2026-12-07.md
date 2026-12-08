# Decoder-only 通用 LLM：实战讲解证据

**检索日期：** 2026-12-07
**用途：** 支持第 16 章解释架构、预训练目标和任务格式的区别，以及 decoder-only 的工程优势和选型边界。
**证据范围：** 使用原论文或其预印本；跨论文比较不视为同一数据、同一训练预算或同一服务条件下的统一排名。

## 研究发现

| 主题 | 一手来源与版本 | 来源支持的内容 | 证据等级与边界 |
| --- | --- | --- | --- |
| Transformer 的 Encoder-decoder 及 Decoder-only 信息流 | Vaswani et al., *Attention Is All You Need*, arXiv:1706.03762，https://arxiv.org/abs/1706.03762 | 原始 Transformer 使用 encoder 处理输入、decoder 自回归生成目标；Transformer 概念不等于 decoder-only。 | **高：** 原始研究论文。仅说明原始设计结构，不推断今天部署的主流比例。 |
| Decoder、Encoder-decoder 和 Prefix LM 的输入输出形式 | Raffel et al., *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer*, arXiv:1910.10683v4，https://arxiv.org/abs/1910.10683 | 论文将输入与目标拼接到语言模型序列中做 text-to-text；区分 decoder-only causal LM、prefix LM 和 encoder-decoder，并分别比较结构与预训练目标。作者指出参数规模与处理输入/目标的计算量无法用同一个简单对齐同时匹配。 | **高：** 原始研究论文。结论限于 T5 论文所测数据、规模、任务与训练配方。 |
| Next-token prompting / few-shot 可行性实例 | Brown et al., *Language Models are Few-Shot Learners*, arXiv:2005.14165，https://arxiv.org/abs/2005.14165 | GPT-3（175B）在不做梯度更新的设置中，把指令和少量示例放在上下文内测翻译、问答、填空等任务；论文也记录了失败任务与训练数据方法学问题。 | **高：** 原始研究论文。说明特定模型和评测中的可行性，不证明任意任务可靠，也不把结果单独归因于 decoder-only。 |
| 架构、目标与多任务微调交互 | BigScience Architecture & Scaling Group, *What Language Model Architecture and Pretraining Objective Work Best for Zero-Shot Generalization?*, arXiv:2204.05832v1，https://arxiv.org/abs/2204.05832 | 研究比较 causal/non-causal decoder-only 和 encoder-decoder、autoregressive/MLM 目标及多任务微调；其无监督预训练后评测中 causal decoder + autoregressive objective 较强；加入多任务微调后，masked objective 的非因果可见模型表现更好。 | **高：** 大规模原始研究论文。结论依赖该研究的 C4、T0/EAI 任务、提示、模型比较配置和微调条件；论文指出任务与 prompt 会影响结果。 |
| 新近 Encoder-decoder LLM 对比 | Zhang et al., *Encoder-Decoder or Decoder-Only? Revisiting Encoder-Decoder Large Language Model*, arXiv:2510.26622v1，https://arxiv.org/abs/2510.26622 | 比较约 150M–8B 参数的 RedLLM 和 DecLLM，使用 RedPajama V1 与 FLAN；作者报告 DecLLM 在其预训练 compute-optimal 比较中较强，RedLLM 微调后在部分任务上达到可比或更好表现，并报告其设置中的推理效率优势。 | **中：** arXiv 预印本，非已定稿共识。结果受模型实现、训练配方、规模、任务、硬件和计量条件限制，正文明确标注预印本。 |

## 对正文表述的约束

1. Decoder-only 描述主干信息流；它不意味着完整产品没有 tokenizer、服务调度、工具执行器或校验层。
2. 架构、目标函数、prompt/任务格式分开描述。Next-token 训练接口可以用于多种任务，但不自动统一任务质量标准、损失掩码或可靠性要求。
3. 训练时完整样本可并行计算各位置预测；自回归部署时，后续 token 仍依赖已生成 token。两者不冲突。
4. GPT-3 的 few-shot 结果不能独立证明 decoder-only 是通用 LLM 主流的唯一原因；规模、数据、目标、后训练、硬件和生态共同作用。
5. 比较架构必须报告参数/计算预算、输入输出长度、目标、后训练、提示、任务指标和推理环境；跨论文结果不拼成直接 leaderboard。
