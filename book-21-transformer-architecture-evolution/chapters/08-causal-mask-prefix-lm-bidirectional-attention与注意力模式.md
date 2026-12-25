# 第 8 章：Causal Mask、Prefix LM、Bidirectional Attention 与注意力模式

## 8.1 可见性规则改变信息流

设想客服助手正在学习这段对话：用户说“订单扣款了，为什么还没发货？”，助手接着回答“我先帮你查一下”。训练时，模型会把 token 表示变成 query、key、value，再用 query 对 key 打分。每个 query 应该能读取哪些 key，取决于本章讨论的可见性规则。

先用四个位置 $0,1,2,3$ 讲因果规则。query 所在的行只能读取自己和前面的列，未来列被屏蔽。矩阵的行是 query，列是 key，$1$ 表示可读，$0$ 表示不可读：

| query/key | $k_0$ | $k_1$ | $k_2$ | $k_3$ |
| --- | ---: | ---: | ---: | ---: |
| $q_0$ | 1 | 0 | 0 | 0 |
| $q_1$ | 1 | 1 | 0 | 0 |
| $q_2$ | 1 | 1 | 1 | 0 |
| $q_3$ | 1 | 1 | 1 | 1 |

被屏蔽的位置并没有从输入中删除，只是不能向这个 query 提供信息。若某行原始注意力分数为 $[0,\ln 3,2,1]$ ，而该行只允许读取前两个位置，那么 softmax 前把后两个分数改成负无穷：

~~~math
S_{1,:}+M_{1,:}=[0,\ln 3,-\infty,-\infty],\qquad
A_{1,:}=[1/4,3/4,0,0].
~~~

注意力权重的最后两项是零，所以未来 key 不会影响这一行的加权结果。一般写法是：

~~~math
M_{ij}=\begin{cases}
0,&\text{允许读取},\\
-\infty,&\text{禁止读取},
\end{cases}
\qquad
A_{ij}=\mathrm{softmax}_j(S_{ij}+M_{ij}).
~~~

Attention mask 只约束读取边，不会自动删除 token，也不会自动决定这个 token 是否计入训练损失。这三个决定需要分开检查。

## 8.2 因果注意力与 next-token 对齐

自回归模型按已有内容预测下一个 token。训练时可以一次把整段文本送进模型以并行计算；因果 mask 保证每个位置仍只能读取当前和之前的 token，不会偷看未来。对位置 $i$ 来说，允许读取的位置规则是 $j\le i$ ：

~~~math
V_{ij}^{\mathrm{causal}}=\mathbf{1}[j\le i].
~~~

还有一个容易混淆的细节：在位置 $i$ 输入的是已知 token $x_i$ ，该位置的输出用来预测下一个 token $x_{i+1}$ 。所以当前位置可以看见自己，因为 $x_i$ 已经提供给模型；它不能看见正在预测的 $x_{i+1}$ 。训练目标把输入和标签错开一位：

~~~math
\mathcal{L}_{\mathrm{next}}=-\sum_{i=0}^{n-2}
\log p_\theta(x_{i+1}\mid x_0,\ldots,x_i).
~~~

例如输入为 $x_0,x_1,x_2,x_3$ ，位置 $1$ 读取 $x_0,x_1$ ，预测目标是 $x_2$ 。训练时其他位置也可以并行计算。实际 loss 通常还会按有效目标 token 数做平均；如果只监督助手回复，prompt token 仍然可见，但不一定计入 loss。原始 Transformer decoder 使用右移目标输入并遮住未来位置来保证预测只依赖已有前缀。[Attention Is All You Need，第 3.1、3.2.3 节](https://arxiv.org/html/1706.03762v7)

有些图把允许区域画成严格下三角，有些画成包含对角线的下三角。差异往往来自画的是“当前输入位置可见范围”还是“目标 token 对齐后的预测范围”。读图时要一起看 label shift，不能只凭三角形判断模型能否偷看答案。

## 8.3 双向注意力与去噪目标

现在换一个任务：系统要判断这条订单记录是“已退款”还是“还在处理中”。模型应该先读完整条记录，再根据左右两边的线索分类。双向注意力允许每个有效 token 读取同一段输入中的左右上下文。

BERT 是这类双向 encoder 的代表。它通过 masked language modeling（掩码语言建模）挑出部分输入 token，让模型结合两侧上下文恢复被挑中的内容；训练 loss 只对相应目标位置计算。[BERT，摘要与第 3.1 节](https://arxiv.org/html/1810.04805v2)

因此，“能读取哪些位置”和“预测哪些位置”是两个不同的问题。双向 mask 不会自己指定监督标签，也不会自动变成逐 token 自回归生成器。双向表示常用于分类、抽取或去噪重建；要生成任意长续写，还需要与生成目标和解码规则相匹配。

## 8.4 Prefix LM：前缀双向，目标因果

再看一个摘要任务：把用户问题和订单记录当成输入前缀，模型根据这整段上下文生成摘要。前缀内部可以互相读取；生成的目标 token 可以读取完整前缀和已经生成的目标前缀；前缀不能读取尚未生成的答案。

假设前缀有两个位置、目标有两个位置。先看实际可见矩阵，比一上来背分段公式更直观：

| query/key | $k_0$ | $k_1$ | $k_2$ | $k_3$ |
| --- | ---: | ---: | ---: | ---: |
| prefix $q_0$ | 1 | 1 | 0 | 0 |
| prefix $q_1$ | 1 | 1 | 0 | 0 |
| target $q_2$ | 1 | 1 | 1 | 0 |
| target $q_3$ | 1 | 1 | 1 | 1 |

设前缀长度为 $P$ ，query 位置为 $i$ 、key 位置为 $j$ 。表格对应的规则是：前缀只读前缀，目标读完整前缀和目标中不晚于自己的位置。

~~~math
V_{ij}^{\mathrm{prefix}}=
\begin{cases}
1,&i<P,\ j<P,\\
1,&i\ge P,\ j<P,\\
1,&i\ge P,\ P\le j\le i,\\
0,&\text{otherwise}.
\end{cases}
~~~

UniLM 用不同 self-attention mask 表达单向、双向和 sequence-to-sequence 可见性；其 Seq2Seq 模式里 source 内部双向，target 可读取完整 source 和目标前缀。该模型的训练还包含不同的 cloze 预测任务，所以一张 Prefix/Seq2Seq 可见矩阵并不能告诉你完整的标签和 loss 设计。[UniLM，第 2 节与 Figure 1](https://proceedings.neurips.cc/paper/2019/file/c20bb2d9a50d5ac1f713f8b34d9aac5a-Paper.pdf)

## 8.5 四种常见结构形态与注意力模式

“Encoder-only / Decoder-only”是架构形态，“双向 / 因果 / Prefix LM”是信息可见性或训练方式。它们经常一起出现，但不能单靠一个名字推断目标、loss 和推理流程。

| 常见形态 | Self-attention 读取范围 | 额外跨序列读取 | 例子与用途提示 |
| --- | --- | --- | --- |
| Encoder-only | 输入 token 双向读取 | 通常没有独立 cross-attention | BERT 常配合 MLM，适合形成整段输入表示 |
| Decoder-only | 同一 token stream 按因果顺序读取 | 通常没有独立 cross-attention | GPT-1 使用自回归 decoder 语言模型；现代训练目标和对话 loss 需看具体配方 |
| Encoder-decoder | Encoder 双向读取 source；decoder 对 target 因果读取 | decoder 可读取 encoder 的 source 表示 | 原始 Transformer、T5、BART；输入理解与目标生成分两条栈 |
| Prefix LM 单栈 | 前缀内部双向；目标读取完整前缀和目标历史 | 没有独立 cross-attention | UniLM 的 Seq2Seq mask 是一类实现；单栈共享 self-attention 规则 |

GPT-1 的论文描述了基于 Transformer decoder 的自回归语言模型；BART 用双向 encoder 和自回归 decoder 做去噪 seq2seq；UL2 则在预训练中组合多种去噪目标。这些例子分别说明架构与训练目标可以不同方式组合，不能把“某种 mask”当成全部训练 recipe。[GPT-1](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)、[BART](https://aclanthology.org/2020.acl-main.703/)、[UL2](https://arxiv.org/abs/2205.05131)

## 8.6 Attention、padding、loss 与 position 是不同约束

训练一段客服对话时，同一批数据会同时带有若干规则。工程排查要问“这个标记作用在哪一步”，不要看到一个名叫 `mask` 的张量就假设它包办全部语义。

| 约束 | 它回答的问题 | 例子 |
| --- | --- | --- |
| Attention visibility | 这个 query 能否读取这个 key？ | 因果、双向、Prefix 或局部窗口边 |
| Padding validity | 哪些位置只是为了凑齐 batch 而补出来？ | 有效 token 不读取 padding key；padding 目标通常也不计 loss |
| Label/loss mask | 哪些预测目标参与训练？ | 指令微调中 prompt 可见，但通常只监督助手回复 |
| Segment boundary | 哪些 token 属于同一独立训练样本？ | packing 时避免互相独立的样本串读 |
| Position ID | 每个 token 使用哪个位置编号？ | 编号影响位置表示，不代替 attention 或 loss mask |

例如，模型生成回复时可以读取 system/user prompt，但训练 loss 只在 assistant 回复位置计入。prompt token 没被从输入里删掉，也没有因此成为预测目标。位置编号正确同样不会自动阻止不同样本互相读取。

不同 API 还会把“attention mask”用于不同形状的张量：有的只表示 key 是否有效，有的表示每个 query-key 对能否连接。读代码时确认张量形状、query/key 轴、布尔值方向和广播规则，再确认 loss 使用哪些 label。

## 8.7 Packed sequence：先确定样本边界语义

Packing 把多条短序列放进同一个 token buffer，可以减少 padding 和空算。先问数据目标：这些样本应该互相独立，还是本来就要当成一段连续文本？答案决定跨样本 attention 是否允许。

如果两条样本需要独立训练，应分别应用 causal 规则并阻止 A 读取 B、B 读取 A。假设 A 有两个 token，B 有三个 token，行是 query、列是 key：

| query/key | $A_0$ | $A_1$ | $B_0$ | $B_1$ | $B_2$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| $q_{A_0}$ | 1 | 0 | 0 | 0 | 0 |
| $q_{A_1}$ | 1 | 1 | 0 | 0 | 0 |
| $q_{B_0}$ | 0 | 0 | 1 | 0 | 0 |
| $q_{B_1}$ | 0 | 0 | 1 | 1 | 0 |
| $q_{B_2}$ | 0 | 0 | 1 | 1 | 1 |

这叫 block-diagonal causal mask。检查时还要看 label shift：不能让 A 末尾位置意外预测 B 的首个 token，除非数据目标明确把两者当连续流。position ID 是否在 B 开始时重置，是另一项需与训练约定核对的决定。插入 EOS 可以提示边界，但除非遮罩或模型结构另外处理，它本身不会禁止跨边界读取。

如果任务就是学习连续文本流，让后一段文本条件于前面的文本，那么跨文档读取可能是有意的。PyTorch 2.15 的变长 attention 教程用累积序列边界来表示 packed tensor 中不同文档的逻辑范围；具体 kernel/API 约定要按实际版本核对。[PyTorch 2.15 变长 attention 教程](https://docs.pytorch.org/tutorials/intermediate/variable_length_attention_tutorial.html)

## 8.8 Local 与 sparse attention 改变直接读取范围

全量注意力允许每个有效 query 读取所有规则允许的位置。局部因果窗口只读取最近 $w$ 个 token（包括自身）。当窗口宽度 $w=3$ 时，最早位置只能看到很短前缀；窗口填满后，每个新位置直接看到最近三个 token。

~~~math
V_{ij}^{\mathrm{window}}=\mathbf{1}[0\le i-j<w].
~~~

多层堆叠可以逐层传递信息：较早 token 的内容先影响窗口内后续 token，再经更深层继续向后传播。Mistral 7B v0.1 论文配置的 `window_size` 为 4,096，`context_len` 为 8,192，并解释信息可经多层传播到单层窗口之外。这不是一层可以直接访问 8,192 个 token 的意思，也不保证某个旧事实经过多层后仍被保留或正确使用。[Mistral 7B v0.1，第 2 节](https://arxiv.org/html/2310.06825v1)

局部、稀疏和全局连接各自如何影响复杂度与硬件开销，见[第 10 章](./10-o-n2-attention的计算与显存瓶颈.md)、[第 19 章](./19-Sliding-Window与稀疏注意力.md)和[第 26 章](./26-稀疏与块稀疏Attention.md)。

## 8.9 实现时核对 API、位置偏移和有效行

把禁止位置的分数加上负无穷后，softmax 会把它们变成零权重。但若某个有效 query 一行的所有 key 都被屏蔽，数学上的 softmax 输入会全是负无穷，不能形成正常概率分布。框架可能有安全处理，也可能返回非有限值；工程上要看目标 API 的定义，并保证有效 query 至少有一个可见 key。

布尔 mask 的方向也可能反过来。PyTorch 2.15 的 `torch.nn.Transformer` 中，布尔 mask 为 `True` 表示禁止参与 attention；`torch.nn.functional.scaled_dot_product_attention` 中，`True` 表示允许参与。将一个接口的 mask 原样传给另一个接口，会把可见关系反过来。[PyTorch 2.15 Transformer API](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Transformer.html)、[PyTorch 2.15 SDPA API](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)

带 KV cache 的 decode 可能只有一个新 query，却对应很多历史 key；chunked prefill、滑动窗口和 prefix cache 也可能改变 query/key 的绝对偏移。此时要按 query 和 key 的真实位置构造矩形可见关系，不要把等长训练时的三角矩阵直接套上去。KV cache 生命周期见[第 11 章](./11-kv-cache长上下文推理和显存增长问题.md)，attention kernel 见[第 20 章](./20-FlashAttention与PagedAttention.md)。

一次上线前的快速核对可以这样做：打印一条短请求的 token、position ID 和可见矩阵；用一个已知答案的 toy case 确认 query 不能读目标 token；对 padding、packing 边界和增量 decode 各检查一次；最后对齐 API 版本和 mask 极性。

## 8.10 自测：从一条可见边追到训练目标

1. 在输入位置 $i$ 预测下一个 token $x_{i+1}$ 时，因果 attention 为什么能读取当前位置？右移标签解决什么问题？
2. 前缀和目标各有两个位置时，Prefix LM 的可见矩阵是什么？该矩阵本身没有指定什么？
3. 为什么 prompt token 可以被模型读取，却不计入指令微调 loss？position ID 能否代替 attention mask？
4. 两条 packed 样本若应彼此独立，哪些 attention 边和 shifted-label 转移要检查？若目标是连续文本流，规则可能怎样变化？
5. 多层局部窗口为什么能传递较远信息？为什么不能因此说它等价于全量注意力？
6. 线上遇到生成时复读或利用了不该看到的后文，你会先检查哪些可见矩阵、API 极性、cache offset 和 label 对齐？

面试回答可以按“任务要什么信息—query 能看哪些 key—哪些 token 计 loss—实现怎样证明规则正确”这个顺序讲。这样能把 mask、训练目标和服务实现分开说明，而不是只背 encoder/decoder 名称。

因果、双向、Prefix LM、encoder-decoder 和局部窗口定义了不同的信息读取范围；padding、loss、样本边界和 position ID 又约束不同对象。分析模型时，应分别核对架构、可见性、监督目标和 API 实现。

## 本章面试题

**Q1：Attention 的可见性规则如何改变信息流？**
回答要点：Causal、bidirectional 和 prefix mask 决定每个 query 能读哪些 key，从结构上限制信息传播路径。改变 mask 就改变了当前 token 可条件化的历史范围，进而影响训练目标和推理用途。

**Q2：因果注意力如何与 next-token prediction 对齐？**
回答要点：每个位置只能看到自身及之前的 token，预测下一个 token；这样一次前向对所有位置产生一致的自回归训练信号，也保证生成时不会偷看未来。

**Q3：双向注意力适合什么目标？**
回答要点：适合编码、去噪（如掩码语言模型）或需要完整双向上下文的表示学习；它牺牲了单次自回归生成接口，但可让每个位置同时利用左右信息。

**Q4：Prefix LM 的注意力模式是什么？**
回答要点：前缀部分使用双向注意力，后续生成部分使用因果注意力；训练目标通常只对需要预测的后缀计算。它把可双向编码的上下文和自回归输出结合，但实现要处理 mask 与 loss 对齐。

**Q5：Causal、Prefix 和 Bidirectional 的 mask 有什么区别？**
回答要点：Causal 下三角可见；Bidirectional 全可见；Prefix 在输入前缀内部全可见、后缀对前缀可见且后缀内部因果。还要与 padding mask、位置和 loss mask 分开实现。

**Q6：Attention mask、padding mask、loss mask 是一回事吗？**
回答要点：不是。Attention mask 控制读取哪些位置；padding mask 防止 pad token 影响注意力和统计；loss mask 决定哪些 token 参与目标计算。实现中可能由不同张量/函数生成，需要逐项核对。

**Q7：Packed sequence 为什么容易出错？**
回答要点：把多个样本拼成一条序列时，若不隔离样本间的 attention mask、位置重置和 loss 边界，后一个样本会读到前一个样本，或位置编码错位。必须使用 document boundary mask 并核对样本 ID。

**Q8：Local 与 sparse attention 如何改变可见范围？**
回答要点：局部窗口只让 query 看最近一段；稀疏模式（扩张、block、global）在减少计算的同时保留某些远距离连接。它们改变可达路径，模型是否学会使用这些路径需要任务验证。

**Q9：实现时最容易核对错哪些项？**
回答要点：mask 形状和广播方向、pad/未来位置、位置 id 起点与重置、loss shift、packing 边界、float 精度下 mask 值。最好用小矩阵打印可见模式并做单元测试。

**Q10：从一条可见边追到训练目标，应怎样推理？**
回答要点：先画 query→key 的可见关系，再看每个位置的监督标签和 loss mask，确认当前输出条件于哪些 token、预测哪个 token；两者错位会导致训练目标泄漏或无效。
