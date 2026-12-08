# 第二章：Self-Attention 的信息路由本质

## 2.1 本章定位

上一章用一条日期解析故障说明 Transformer 为什么需要在不同 token 之间传递信息。本章继续跟踪同一类排查任务：配置写着 `DATE_FORMAT = "%Y-%m-%d"`，调用方却传入 `2026/12/07`。假设配置、函数和调用都已经放进模型当前输入，本章要回答：模型内部怎样让正在处理调用位置的表示，取得其他位置的信息？

读完后，你应该能顺着一条 attention 计算说清楚：当前位置怎样和候选位置比较、分数怎样变成权重、权重怎样混合内容；也能判断因果 mask 挡住了什么、注意力权重说明了什么、长上下文为什么仍可能漏掉关键信息。

我们先跟着排查请求走一遍，再看公式和代码。公式是把已经看懂的动作压缩成准确写法，不是理解的起点。

## 2.2 本章与相邻章节的边界

这里聚焦一次单头 Self-Attention 读取。下一章讲多头怎样使用不同投影；第 8 章展开不同 mask；第 10、11、13 章分别深入 attention 成本、KV cache 和长上下文中的信息利用。本章会交代必要联系，但不提前展开那些完整专题。

## 2.3 为什么需要 Self-Attention

处理 `parse_date` 调用时，读者可能需要结合三个位置：日期格式配置、解析函数怎样读取配置、调用方给了什么字符串。如果当前位置只能带着一个已经压缩过的摘要，分散的信息未必容易保留下来。

早期的机器翻译模型让编码器先读完整个源句，再由解码器生成译文。Bahdanau 等人的注意力方法让解码器每生成一个目标词，都能根据当前状态从源句各位置读取信息，减轻把整句压进单个固定向量的负担。Transformer 把加权读取用于同一序列内部：当前位置可以从当前输入里符合规则的其他位置汇总信息。[Bahdanau 等人的原论文](https://arxiv.org/html/1409.0473)；[Transformer 原论文](https://arxiv.org/html/1706.03762v7)

可以先记住这三个连续动作：

```text
当前位置提出匹配条件
    -> 与候选位置逐个比较
    -> 按比较结果混合候选内容
```

这是一种计算路径，不是模型已经读懂了代码的证明。若配置根本没有放进输入，Self-Attention 无法从仓库里自行打开那个文件；若信息都在输入中，模型也仍可能比较错、混合错，或在后续层里没有正确使用它。

## 2.4 Query、Key、Value：把一次读取拆成两部分

假设模型正在更新 `parse_date` 调用位置的表示。Attention 把参与这次计算的向量分成三种角色：

- **Query（查询向量）**：当前位置用来和候选位置比较的表示。
- **Key（键向量）**：候选位置用来参与比较的表示。
- **Value（值向量）**：候选位置中实际交给当前位置混合的表示。

Query 和 Key 决定“哪些候选位置得到较大权重”；Value 决定“拿这些权重混合什么内容”。它们是由模型投影得到的向量，并不是模型里真的写着一段中文问题、文件标签或答案。

下面用两个候选位置走一次算术。向量是为了教学而人为指定的，不是任何已训练模型对代码片段的真实表示：

| 跟踪对象 | 向量 | 本次计算中的作用 |
| --- | --- | --- |
| 当前 Query | `q=[1,0]` | 与两个 Key 比较 |
| `DATE_FORMAT` 所在位置的 Key | `k_1=[1,0]` | 得到较高匹配分数 |
| 无关日志位置的 Key | `k_2=[0,1]` | 得到较低匹配分数 |
| 配置位置的 Value | `v_1=[2,0]` | 供最终加权混合 |
| 日志位置的 Value | `v_2=[0,4]` | 供最终加权混合 |

投影可写成：

```math
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
```

`X` 是各位置当前的输入表示，`W_Q`、`W_K`、`W_V` 是训练得到的投影矩阵。三个矩阵让模型可以分别学习匹配所需的表示，以及随后要传递的表示。一个向量不必同时承担这两种角色。

对上表的 Query 和 Key 做点积，得到分数 `[1,0]`。例子中的 Query 和 Key 各有两维，所以 $d_k=2$。标准计算会把分数除以 $\sqrt{d_k}$，结果约为 `[0.707,0]`。经过 softmax 后，两个位置的权重约为 `[0.67,0.33]`。再用这两个权重混合 Value：

```math
0.67[2,0]+0.33[0,4]\approx[1.34,1.32]
```

输出是一个混合后的向量，不是把配置那一行原样复制给当前位置。真实模型的向量维度通常更大，也由训练决定；这组数只用来让每一步能手算。

## 2.5 Attention score：比较分数还不是概率

上例里，Query 与 Key 的点积形成候选分数。一般写成：

```math
s_{ij}=q_i^\top k_j
```

$s_{ij}$ 表示第 $i$ 个 Query 和第 $j$ 个 Key 的未归一化分数。点积会同时受向量方向和长度影响；它可以用于本层计算，但不能直接读成“这个 token 的语义重要性”。

若序列有 $N$ 个位置，全连接 self-attention 会为每个 Query 和候选 Key 形成分数：

```math
S=QK^\top,\qquad S\in\mathbb{R}^{N\times N}
```

看矩阵时，**一行对应一个 Query**：这一行列出它与各 Key 的分数。**一列对应一个候选 Key**：这一列列出不同 Query 和该 Key 的匹配分数。一列的数值不是整个模型对该 token 的最终重要性排名。

分数还不是权重。对每个 Query 的那一行沿候选 Key 位置做 softmax，才得到非负且总和为 1 的混合系数。被 mask 禁止的位置在 softmax 前被挡掉，不会参与这一行的混合。

## 2.6 为什么要缩放点积分数

如果 Query 和 Key 的向量维度变大，点积要把更多维度上的乘积加起来，数值幅度也可能变大。把幅度很大的分数直接送进 softmax，权重容易变成“一个位置几乎占满、其他位置接近零”；这会让 softmax 落到梯度较小的区域，训练时不利于调整权重。

Transformer 原论文采用的做法，是在 softmax 前除以 Key 向量维度的平方根：

```math
A=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)
```

原论文给出一个简化的尺度解释：假设 Query 和 Key 的每个分量彼此独立、均值为 0、方差为 1，未缩放点积的方差会随维度 $d_k$ 增加；除以 $\sqrt{d_k}$ 后，在这个假设下，分数方差回到约 1。[原论文第 3.2.1 节](https://arxiv.org/html/1706.03762v7)

因此，缩放的目的不是让分数直接变成概率，而是避免点积的典型尺度仅因为维度增加就一起变大。真实网络里的向量不一定满足上述简化假设，所以它是设计动机，不是对所有训练配置都成立的稳定性保证。

## 2.7 Softmax 权重能不能叫“重要性”

对第 $i$ 个 Query，权重在所有允许读取的 Key 位置之间归一化：

```math
a_{ij}=\frac{\exp(s_{ij})}{\sum_{m=1}^{N}\exp(s_{im})},
\qquad
o_i=\sum_{j=1}^{N}a_{ij}v_j
```

这条公式可以翻成一句话：先让每个候选位置获得一份权重，再按权重比例把它的 Value 混入当前位置的输出。因果 mask 或其他 mask 会先决定哪些候选位置能参与。

因此，$a_{ij}$ 准确描述“这一层、这个 head 用多大系数混合第 $j$ 个 Value 到第 $i$ 个输出”。它本身不能证明“输入中的哪段文字造成了最后的答案”。Value 已经经过投影，结果之后还会进入残差路径、归一化、前馈层和其他 Transformer 层。

这也是调试时要小心使用 attention 热图的原因。Jain 与 Wallace 在若干 RNN 文本任务里发现，注意力权重不总与其他特征重要性测量一致；Wiegreffe 与 Pinter 则指出，可解释性结论取决于“解释”的定义和测试方法。这两项工作都不是对所有 Transformer 的直接定论。稳妥做法是把权重当作**局部混合记录**；若要声称它解释了模型最终决策，还要针对目标模型、任务和干预方法提供证据。[Jain 与 Wallace](https://arxiv.org/html/1902.10186v3)；[Wiegreffe 与 Pinter](https://arxiv.org/html/1908.04626v2)

## 2.8 从单个位置到整批张量

前面只手算一个 Query 和两个 Key。实际程序一次处理一批序列、多个位置和多个 head。先认清形状即可：

- $B$：一批里有多少条序列。
- $N$：每条序列有多少个 token。
- $D$：每个 token 表示向量的宽度，通常叫 hidden size。
- $H$：attention head 的数量。
- $d_h$：一个 head 中 Query、Key、Value 向量的宽度。

标准多头结构中，常有 $D=H d_h$。例如 $B=2$、$N=4$、$D=8$、$H=2$ 时，输入形状是 `[2,4,8]`。投影和重排后，Q/K/V 形状是 `[2,2,4,4]`；每个 head 为 4 个 Query 位置各自和 4 个 Key 位置比较，于是 score 形状为 `[2,2,4,4]`。权重与 V 相乘后回到各 head 的 `[2,2,4,4]`，拼接两个 head 的结果再投影，回到 `[2,4,8]`。

最后两维很有用：分数矩阵的倒数第二维是 Query 位置，最后一维是候选 Key 位置。因此代码通常沿最后一维 softmax。这个形状说明每个位置产生一行读取结果；它不意味着实现一定会把所有分数矩阵完整写入显存。多头的投影意义见[第三章](03-qkv-attention-head与表示子空间.md)。

## 2.9 用一段短代码看清计算顺序

下面是一个简化的单头因果 Self-Attention。输入 `x` 是 `[batch, seq_len, hidden_size]`，输出宽度回到 `hidden_size`。代码只演示 Q/K/V 投影、打分、屏蔽未来位置、softmax 和 Value 混合；它不是完整 Transformer block，也不是生产推理实现。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleHeadCausalSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, head_dim: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.out_proj = nn.Linear(head_dim, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, hidden_size]
        _, seq_len, _ = x.shape

        q = self.q_proj(x)  # [batch, seq_len, head_dim]
        k = self.k_proj(x)  # [batch, seq_len, head_dim]
        v = self.v_proj(x)  # [batch, seq_len, head_dim]

        # 每个 query 位置与每个 key 位置比较
        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(k.shape[-1])

        # 对角线以上是“未来位置”；当前 token 不可读取它们
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))

        # 最后一维是候选 key 位置；沿它归一化
        weights = F.softmax(scores, dim=-1)
        out = weights @ v  # [batch, seq_len, head_dim]
        return self.out_proj(out)
```

示例状态：静态审阅，未运行。用形状 `[B,N,D]` 的输入，投影后 Q/K/V 为 `[B,N,d_h]`，`q @ k.transpose(-2,-1)` 形成 `[B,N,N]` 分数，softmax 仍为 `[B,N,N]`，与 `v` 相乘得到 `[B,N,d_h]`，最后映射回 `[B,N,D]`。

读代码时可从下向上追一个位置：如果当前位置是序列中的第 3 个 token，mask 会让它看不到第 4 个及之后的 token；它只在允许的候选 Key 上分配权重；再把这些权重用于 Value。PyTorch 的注意力接口也把 Q/K/V、mask、softmax 及加权结果组织成同一路径，但具体 mask API 有不同语义，不能把某个 API 的布尔值规则当成所有实现都相同。[PyTorch scaled dot-product attention 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

## 2.10 Causal Attention 和双向 Attention

Self-Attention 说明怎样计算读取，mask 才决定哪些位置能够互相读取。

在因果 Attention 中，第 $i$ 个位置只能读到 $i$ 及之前的位置。把序列位置从左到右排开，允许读取的形状像一个下三角：靠前的位置不能偷看右边的未来。这样训练时每个位置才能学习根据前缀预测下一个 token，生成时也能按同一个可见规则逐步工作。

BERT 的双向编码器注意力允许当前位置结合左、右上下文。它用 masked language modeling 选出部分位置作为预测目标，输入中这些位置会被替换成 `[MASK]`、随机 token，或保留原 token，再训练模型恢复目标词。双向设计适合其表示学习目标，不说明它对所有生成任务都更合适。[BERT 原论文](https://arxiv.org/html/1810.04805)

面试里不要只说“Decoder 用 causal、Encoder 用双向”，还应补上目的：**因果可见范围配合前缀续写；双向可见范围配合被遮盖词的恢复等目标。**Prefix LM、padding mask 和更复杂组合见[第 8 章](08-causal-mask-prefix-lm-bidirectional-attention与注意力模式.md)。

## 2.11 一层 Attention 只更新中间表示

Attention 的输出是每个位置对 Value 的加权混合，并不是最终文字答案。一个 Transformer block 通常还会把子层输出与原表示走一条残差连接（把旧表示加回去），再做归一化和逐位置前馈变换。不同模型会采用不同的具体布局，本章先抓住层间关系：Attention 负责跨位置混合信息，后续子层继续变换每个位置的表示。

如果堆叠多层，下一层处理的已不是最初 token 向量，而是经过前面若干次混合和变换的表示。我们可以把 Attention 权重理解为“本次局部混合用了哪些系数”，不能把一层中的某个大权重直接当成完整模型的推理过程。

## 2.12 Attention 与外部检索有什么不同

两者看起来都像“用 Query 去找内容”，但它们发生在不同位置：

| Attention | 外部检索 |
| --- | --- |
| 对当前输入中各 token 的表示计算权重 | 到搜索索引或向量库中找文档片段 |
| 通常对候选 Value 做加权混合 | 通常先选出若干文档，再把原文放入模型输入 |
| 是模型内部的计算 | 是模型外部的数据访问步骤 |

比如日期配置不在当前输入中，attention 无法直接读取仓库。应用可以先用代码搜索定位配置，再把命中片段放进请求；随后 Transformer 才能在这份输入里计算 Self-Attention。RAG 把外部检索和模型生成接起来，但两者不是一个机制。

## 2.13 为什么能连到远处，不等于能可靠使用远处信息

“当前位置可以和上下文里的位置建立 Attention 连接”说的是计算路径允许这种信息交互；它不保证模型在具体任务中总能找准、保留并用好信息。

Lost in the Middle 研究在多文档问答和键值检索任务里移动相关证据的位置。论文所测模型常在证据靠近输入开头或结尾时表现更好，在长输入中间位置变差；结论属于论文中的模型、任务和上下文设置，不足以说明某个 head 一定没读取中间 token。[原论文](https://arxiv.org/html/2307.03172v3)

企业验收长上下文问答时，可以把同一条关键信息分别放在开头、中段、末尾，保持其余材料和问题尽量一致，再比较正确率、引用位置是否准确、输入变长后延迟和成本怎样变化。这比只检查“模型窗口支持多少 token”更能回答系统是否会用这些信息。Lost in the Middle 的更完整实验范围在[第 13 章](13-长距离依赖与lost-in-the-middle.md)讨论。

## 2.14 为什么 Attention 的位置关系数随长度平方增长

如果每个 Query 都和所有允许的 Key 比较，$N$ 个位置就会产生约 $N^2$ 个位置对。把输入长度加倍，成对位置数大约变成四倍；因果模式虽然屏蔽未来半边，增长阶仍然是平方级。对每一对还要做向量点积，所以具体计算量也受每个 attention 头的向量宽度等配置影响。

这里说的是密集 attention 的位置关系数量，不等于每个 GPU 实现都要把完整 $N\times N$ 矩阵存下来。FlashAttention 通过分块处理和重新计算中间结果，减少 GPU 外部显存与芯片内小型高速存储之间的数据搬运，同时保持标准 attention 的数学目标；它优化数据搬运，不是把所有位置对改成线性数量。[FlashAttention 原论文](https://arxiv.org/html/2205.14135v2)

计算量、显存与 kernel 见[第 10 章](10-o-n2-attention的计算与显存瓶颈.md)和[第 20 章](20-FlashAttention与PagedAttention.md)；逐 token 推理中保存的 KV cache 另见[第 11 章](11-kv-cache长上下文推理和显存增长问题.md)。

## 2.15 排查与面试时容易混淆的四件事

1. **高分不等于复制。** 分数经 softmax 变成权重，权重再混合 Value。
2. **权重不等于最终解释。** 它只记录当前层、当前 head 的局部混合系数。
3. **可见不等于可靠。** mask 允许读某个 token，不保证任务会稳定用好它。
4. **计算关系不等于缓存账本。** $N^2$ 描述位置对数量；完整矩阵是否写入显存、推理时 KV cache 占多少，是不同实现和成本问题。

## 2.16 面试题：把机制讲清楚再谈取舍

### 题 1：Self-Attention 的一次读取怎样完成？

参考回答：当前位置先生成 Query，候选位置各自有 Key 和 Value。Query 与 Key 产生分数；按 mask 排除不允许读取的位置后，对每个 Query 的候选分数做 softmax；得到的权重再用于混合 Value。输出是新的中间表示，不是最终答案。

### 题 2：为什么 Q、K、V 要分开？

参考回答：Q 和 K 一起决定“怎样计算匹配分数”，V 决定“匹配后混合什么内容”。分开投影让模型可以分别学习这两件事。它们是向量计算角色，不是模型里真实存在的文本查询或标签。

### 题 3：为什么除以 $\sqrt{d_k}$？

参考回答：点积把多个维度上的乘积加起来，维度越大，分数幅度可能随之变大；过大的 softmax 输入可能让权重很尖、梯度变小。按原论文给出的独立、零均值、单位方差假设，除以 $\sqrt{d_k}$ 可控制分数方差。这个动机有假设条件，不是对所有模型状态的保证。

### 题 4：attention 热图能不能说明模型为什么答错？

参考回答：热图显示某层某个 head 混合 Value 时使用的系数，可以作为排查线索；它不单独证明哪些原始输入造成最终答案。还需结合模型层、后续计算、反事实输入和目标任务评测。

### 题 5：长上下文都允许读取了，为什么中间信息仍会漏？

参考回答：mask 和连接范围说明计算图允许访问哪些位置；实际利用能力要通过任务测量。可以把同一证据放在输入开头、中间和结尾，对照正确率和引用质量。Lost in the Middle 只支持其特定模型与实验设置中的位置敏感性，不证明某个 head 的内部原因。

### 题 6：Self-Attention 和 RAG 的检索有什么区别？

参考回答：Self-Attention 在当前请求里已有的 token 表示之间计算并混合 Value；外部检索先到索引或仓库找内容，再把结果放进请求。资料不在输入时，要先通过外部检索取得它。

## 2.17 小练习：沿着输入和状态追一遍

1. 沿用日期解析任务，列出当前要更新的位置和三个候选信息位置，并说明哪些位置是当前输入实际包含的。
2. 不看正文，用自己的话解释 Query、Key、Value 各自参与哪一步；再说它们不是什么。
3. 使用 `2.4` 的数字，手算分数、softmax 权重与加权 Value。只修改 Value 时，说明哪些量改变、哪些保持不变。
4. 手画长度为 4 的因果 mask，标出第 3 个位置能读和不能读的位置，并指出代码里 softmax 沿哪一维归一化。
5. 设计一个长上下文位置测试：控制证据内容和问题不变，只改变证据位置；列出正确率、引用准确率、延迟和成本中你会记录的指标。
6. 解释为什么 $N^2$ 的位置对计数，不能直接告诉你 GPU 上某种融合实现实际占用多少显存。

## 2.18 本章总结

Self-Attention 的一次读取可以按顺序讲清楚：当前位置用 Query 与候选 Key 算分数；mask 决定哪些位置能参与；softmax 把每行分数变成混合权重；权重乘到 Value 上，得到新的中间表示。缩放项控制点积分数的尺度，具体动机带有原论文的统计假设。

Attention 热图是局部混合记录，不是最终预测的完整解释；允许访问也不等于任务一定用得好。密集位置对随上下文长度平方增长，具体显存、kernel 性能和推理缓存还需分开测量。

下一章继续追踪同一条信息路径，说明多头怎样用多组投影并行读取，以及这些 head 的实际作用和边界。
