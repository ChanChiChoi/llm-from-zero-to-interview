# Self-Attention 面向初学者的教学锚点与证据边界

检索日期：2026-12-07。

## 本章采用的讲解支架

本章沿用“日期解析失败”排查单：配置、解析函数和调用输入分别位于不同位置。讲解按当前 token 需要更新表示的过程展开：列出 Query、候选 Key 与 Value，跟踪分数、缩放、softmax 和加权结果，再连接因果 mask、张量形状、代码和长上下文验收。二维向量、配置行和日志行只是人为构造的教学例，不代表真实模型对代码的内部编码或实际 attention pattern。

教学组织参考 Stanford CS224N 2024 Transformer 课件的单 token self-attention 过程图（逐步产生 Q/K/V、比较 query-key、归一化、加权 values）和因果 mask 图，以及 Harvard NLP 的 Annotated Transformer 对缩放、softmax 维度、mask 与代码操作顺序的并列说明。两份材料用于选择讲解顺序，不作为新实验或性能证据：

- [Stanford CS224N 2024 Lecture 8: Self-Attention and Transformers](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1244/slides/cs224n-2024-lecture08-transformers.pdf)，自注意力和因果遮罩页。
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)，scaled dot-product、mask、softmax 与代码说明。

## 算子定义与张量流程

- 来源：[Attention Is All You Need](https://arxiv.org/html/1706.03762v7)，Vaswani 等，arXiv v7。核对 §§3.2.1–3.2.3、§4。
- 支持事实：缩放点积 attention 用 Query 与所有 Key 点积，除以 Key 维度平方根，沿 Key 位置应用 softmax，再对 Value 加权求和；多头以独立线性投影并行执行。decoder 的 causal mask 将非法未来位置在 softmax 前屏蔽。
- 证据等级：原始论文中的算子定义、架构说明和复杂度分析。
- 边界：论文中的模型和实验是原始 Transformer 的机器翻译设定；点积分数方差解释采用各分量独立、均值 0、方差 1 的简化假设。公式定义不表示学出的向量具有可直接读取的自然语言语义。

## 从跨序列读取到序列内部读取

- 来源：[Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/html/1409.0473)，Bahdanau、Cho 与 Bengio，arXiv v7；[Attention Is All You Need](https://arxiv.org/html/1706.03762v7)。
- 支持事实：Bahdanau 等人的 RNN encoder-decoder 翻译模型在生成目标位置时，对输入 annotations 形成软对齐并加权构造 context；Transformer 将 self-attention 用于同一序列中各位置间的读取。
- 证据等级：原始论文中的架构定义及机器翻译实验。
- 边界：早期固定长度向量瓶颈和注意力改进结论限于相应的翻译模型与实验，不是所有序列系统的普遍比较。

## Mask、双向编码和框架实现

- 来源：[BERT 原论文](https://arxiv.org/html/1810.04805)，§3 和附录 A.1；[PyTorch scaled_dot_product_attention 官方文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)。
- 支持事实：BERT 以 masked-language-modeling 训练左右文表示；PyTorch 的 scaled dot-product attention 文档展示了 scale → mask → softmax → 与 Value 相乘的流程，并特别说明其布尔 mask 语义与 MultiheadAttention 的 padding mask 不同。
- 证据等级：原始论文训练目标与当前框架 API 合同。
- 边界：框架布尔 mask 语义属于具体 API，不是所有 Attention 实现共用的约定。本章代码是手写布尔上三角遮罩并将禁用 score 设为负无穷；示例静态审阅、未运行。

## 权重与解释的适用边界

- 来源：[Attention is not Explanation](https://arxiv.org/html/1902.10186v3)，Jain 与 Wallace，§§4–6；[Attention is not not Explanation](https://arxiv.org/html/1908.04626v2)，Wiegreffe 与 Pinter，§§2–5。
- 支持事实：前者在所测 RNN 文本任务中发现注意力分布与某些特征重要性测量不稳定一致，并展示输出近似但权重分布不同的情况；后者指出结论依赖解释定义和诊断设计，并展示在其 RNN 设定中可用的诊断方式。
- 证据等级：指定模型、任务与诊断协议下的研究结果及方法论分析。
- 边界：这些论文主要研究 RNN attention，不可直接推出所有 Transformer/LLM 热图都可解释或都不可解释。当前层权重精确表示 Value 混合系数；最终决策解释需要目标模型、任务和干预证据。

## 长上下文位置敏感性

- 来源：[Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/html/2307.03172v3)，Liu 等，§§2–4。
- 支持事实：论文在多文档问答与合成键值检索中改变相关信息的位置；所测模型常对中段证据表现更差，对开头或结尾证据表现更好。
- 证据等级：原论文指定模型、任务与长度设置下的端到端评测。
- 边界：性能差异不能单独归因于某个 attention head、权重或算子，也不代表所有模型和任务均有相同曲线。本章据此提出固定内容、控制证据位置的验收办法。

## Attention 的位置对数量与 kernel 数据搬运

- 来源：[FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/html/2205.14135v2)，Dao 等，§§2–3。
- 支持事实：标准密集 attention 的 token-pair 关系数随序列长度平方增长；FlashAttention 通过分块与重计算减少 GPU 高带宽显存与片上存储间读写，并计算标准 attention 的数学目标。
- 证据等级：原始算法、IO 复杂度分析与论文实验。
- 边界：位置关系数量、具体 kernel 中间张量的实际驻留和墙钟性能是不同指标。论文性能数字不可外推到未测硬件与配置。

