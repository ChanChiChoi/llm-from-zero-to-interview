# Attention mask 与训练模式：正文教学证据

> 本文件记录正文机制与工程约定的来源边界，不记录章节修改状态。

## 来源与主张边界

| 来源 | 类型 | 可支持的内容 | 证据边界 |
| --- | --- | --- | --- |
| [Attention Is All You Need，v7](https://arxiv.org/html/1706.03762v7) | Transformer 原论文 | Decoder 屏蔽未来位置、右移目标输入；mask 在 attention 内阻止读取未来 token | 因果可见性不等于监督目标位置；后者由训练标签和 loss 决定 |
| [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/html/1810.04805v2) | BERT 原论文 | BERT 在各层使用左右上下文形成双向表示，并以 masked LM 目标预测抽取位置 | 不是“所有 BERT 派生模型只做 MLM”或“所有双向模型不能生成”的普遍结论 |
| [Unified Language Model Pre-training for Natural Language Understanding and Generation](https://arxiv.org/abs/1905.03197) | UniLM 原论文 | 使用不同 self-attention mask 表达单向、双向、Seq2Seq 可见性；Seq2Seq 目标让 source 双向、target 可见 source 和 target 前缀 | UniLM 同时使用不同 cloze/预测目标；mask 不能单独定义整套 loss 与训练样本构造 |
| [UL2: Unifying Language Learning Paradigms](https://arxiv.org/abs/2205.05131) | UL2 原论文 | 组合多类 denoising/pretraining objective，支持把模型架构和训练目标视为不同设计轴 | 具体目标混合、模型、消融和结果限定于论文设置 |
| [Transformer 语言模型没有显式位置编码仍学到位置信息](https://aclanthology.org/2022.findings-emnlp.99/) | Findings of EMNLP 2022 论文 | 特定 causal LM 实验中，causal attention 的可见前缀可提供隐式位置信号 | 不能推广为任意架构都不需要显式位置表示 |
| [PyTorch 2.15 `torch.nn.Transformer`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Transformer.html) | 固定版本官方 API | 该 API 的 boolean mask 中 `True` 表示禁止参与 attention | 对象是 PyTorch 2.15 的 `src/tgt/memory` mask；不能套用到其他 API |
| [PyTorch 2.15 SDPA](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) | 固定版本官方 API | 该 API 的 boolean `attn_mask` 中 `True` 表示参与 attention | 与 `torch.nn.Transformer` 极性相反；调用前必须按版本核实 shape、广播和语义 |
| [PyTorch 2.15 变长 Attention 教程](https://docs.pytorch.org/tutorials/intermediate/variable_length_attention_tutorial.html) | 固定版本官方教程 | 使用累积序列边界表达 packed tensor 中独立文档/序列 | 具体实现和 kernel 能力依赖该教程版本及所选后端 |
| [Mistral 7B，v1，第 2 节](https://arxiv.org/html/2310.06825v1) | Mistral 7B 论文 | 其 v0.1 架构表列 `window_size=4096`、`context_len=8192`；解释多层可让窗口外信息逐层传播 | 是该论文版本的配置与机制解释，不代表当前同名家族每个 revision 具有相同窗口或有效上下文 |

## 教学锚点与推理边界

- 用客服对话的 prompt 和生成回复追踪“谁能读谁”，先画小型 query/key 可见矩阵，再给出 mask 的数学表示。
- 将 attention visibility、padding validity、segment boundary、position ID、label/loss mask 分别对应到读取边、填充 token、样本边界、坐标编号、监督位置，避免一个“mask”词覆盖所有语义。
- Causal LM 的常见对齐是输入位置 $i$ 预测 $x_{i+1}$ 。这是本文采用的零基索引讲解约定；不同代码变量/图示可能将 label shift 显式移位或隐含在数据管线里。
- Prefix LM 的核心是前缀双向、目标因果；它不等于训练目标。UniLM 用相似可见性配合多种训练任务，UL2 更直接展示同一框架可混合多个去噪目标。
- Packing 先由数据语义决定跨样本读取是否允许：独立样本通常要隔离 attention 和跨边界 label，连续 stream 则可能有意跨边界。EOS token 本身不构成硬隔离。
- 局部窗口的多层传播能力不等于单层全局读取，也不保证具体事实经过多层仍可检索；评估应使用业务任务，而不是只看名义窗口长度。
- 全遮蔽行在数学上无法形成正常 softmax 分布；不同框架可作不同安全处理，所以正文要求确认实际 API 的行为并检查有效 query 的可见 key。
