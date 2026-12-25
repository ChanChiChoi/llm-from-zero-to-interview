# Transformer 归纳偏置与状态记忆：实战讲解证据

**检索日期：** 2026-12-07
**用途：** 支持第 14 章对卷积局部性、序列顺序、递归状态、注意力回查和键值记忆测试的解释。
**证据范围：** 优先核对原论文；本记录总结的是论文明确给出的定义和实验，不把合成任务外推为真实业务保证。

## 研究发现

| 主题 | 一手来源与版本 | 来源支持的内容 | 证据等级与边界 |
| --- | --- | --- | --- |
| 卷积的平移等变性和权重共享 | Cohen & Welling, *Group Equivariant Convolutional Networks*, arXiv:1602.07576，https://arxiv.org/abs/1602.07576 | 卷积可利用平移等对称性；等变意味着变换输入时特征图相应变换，不等同于分类输出对变换不变。 | **高：** 原始研究论文。标准卷积在有限边界、填充和下采样实现下的精确性质依赖实现；正文限定为边界处理等条件合适时。 |
| Transformer 需要位置线索来表达顺序 | Vaswani et al., *Attention Is All You Need*, arXiv:1706.03762，https://arxiv.org/abs/1706.03762 | 原始 Transformer 以位置编码补充 attention；文中说明位置机制与 attention 子层并列使用。 | **高：** 原始论文。有关无位置、无 mask self-attention 的置换等变性质为基于运算定义的推导；正文明确条件，不套用于 causal mask。 |
| 集合 attention 可利用置换对称性 | Lee et al., *Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks*, PMLR 97, 2019，https://proceedings.mlr.press/v97/lee19d.html | Set Transformer 将 attention 用于 permutation-invariant 集合输入。 | **高：** 同行评审论文。只用于解释某些任务希望对输入顺序不敏感，不推断所有 Transformer 都自动具备集合不变性。 |
| S4 的状态空间序列计算 | Gu, Goel & Ré, *Efficiently Modeling Long Sequences with Structured State Spaces*, arXiv:2111.00396，https://arxiv.org/abs/2111.00396 | S4 利用结构化状态空间参数化处理长序列；状态递归与完整序列计算的卷积视角相关。 | **高：** 原始研究论文。训练、推理的实际效率依赖具体实现和硬件，章节只陈述计算形式，不给普遍速度排名。 |
| Mamba 的选择机制与并行计算 | Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, arXiv:2312.00752v1，https://arxiv.org/abs/2312.00752v1 | 令部分 SSM 参数成为输入的函数，使状态更新可按输入选择；作者设计硬件感知的并行 recurrent-mode 算法。 | **高：** 原始研究论文。摘要中的吞吐/质量比较依赖指定模型、实现、任务和硬件；第 14 章不外推为服务普遍性能承诺。 |
| 自然文本关联回忆切片 | Arora et al., *Zoology: Measuring and Improving Recall in Efficient Language Models*, arXiv:2312.04927v1，https://arxiv.org/abs/2312.04927v1 | 以“上下文中重复出现、训练语料频率受限的 bigram/n-gram token”作为 AR Hit 启发式切片；论文报告该切片约占 Pile 验证 token 的 6.4%，并解释被比较的 gated convolution 与 attention 间平均困惑度差距的约 82%。 | **高：** 原始论文结果。6.4% 和 82% 属于特定数据、切片定义和被比较模型；启发式不等于对每个 token 的真实认知机制作因果标注。 |
| 状态预算与多查询键值回查 | Arora et al., *Simple linear attention language models balance the recall-throughput tradeoff*, arXiv:2402.18668v1，https://arxiv.org/abs/2402.18668v1 | MQAR 训练使用 256 token、4–64 个键值对；评测使用 1,024 token、4–256 个键值对。论文改变架构和递归状态规模，观察回查准确率与状态预算关系；对形式化的因果递归模型和精确 associative recall 给出空间下界。 | **高：** 原始论文实验和理论。定理针对形式化任务、因果递归结构及有限精度/有界状态元素假设；不能据此断言固定形状模型无法完成常见历史问答。 |

## 对正文表述的约束

1. “可访问”不等于“正确检索”；应把表示、检索和生成三个阶段分开。
2. KV cache、递归隐藏状态和外部事件库不是同一种记忆。KV cache 保存模型计算中的逐位置 key/value 表示；外部事件库才可能保留可审计的原始业务记录。
3. 固定形状状态在模型配置固定时不随输入位置数扩展，但可保存的信息还受数值精度、状态更新、任务和读出机制影响。不要写成所有递归架构必然遗忘。
4. 回查评测应控制键值是否见过、历史长度、目标距离、重复键更新语义和一次输入中的查询数量；报告准确率时同时报告内存和延迟。
5. 若问题涉及合规或配置审计，模型输出不应代替确定性事实源；真实系统仍需验证检索、权限和结果新鲜度。
