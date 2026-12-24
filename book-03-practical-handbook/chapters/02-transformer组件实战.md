# 第 2 章：Transformer 组件实战

第 1 章里，我们看到一个训练样本怎样变成张量、损失和梯度。现在把视线移到语言模型的入口：程序拿到的是一串整数 token id，但整数本身既不是词义，也没有“前一个、后一个”的位置关系。Transformer 必须先把这些离散编号变成向量，并让向量带上模型需要的位置线索。

本篇按数据进入模型的顺序展开：tokenizer 产出 id，embedding 查表得到向量，位置机制补上顺序信息，最后检查 padding 和权重共享如何影响输入与输出。完成后，你应该能从一小段文本追到 `[B,T,D]` 的 hidden states，知道张量各维代表什么、哪些位置有效，以及这些表示还不能说明什么。这里的向量是模型内部用来计算的表示，不是能直接读成人类语义的标签。

```mermaid
flowchart LR
    A["原始文本"] --> B["Tokenizer：token id [B,T]"]
    B --> C["Embedding 查表"]
    C --> D["加入位置表示"]
    D --> E["输入 hidden states [B,T,D]"]
    B --> F["padding 与特殊 token 约定"]
    F --> E
```

图中 `[B,T,D]` 的 `B` 是 batch 大小，`T` 是 token 数，`D` 是模型宽度。下一部分会从这组向量出发，解释当前位置怎样从其他位置读取信息，以及 padding 和因果约束怎样限制这种读取。

## 2.1 Token Embedding 与位置表示：让离散序列进入连续空间

### 2.1.1 token id 是索引，不是有序特征

Tokenizer 把文本变成整数序列，例如：

```text
我 -> 125
爱 -> 876
你 -> 42
```

这些数字的大小没有语义。编号 876 不比编号 42 “更强”，相邻编号也不意味着两个 token 相似。如果把 [125, 876, 42] 当作普通浮点特征输入线性层，模型会被迫把编号的数值关系当成可学习规律的一部分。

Embedding 的职责是用一个可学习矩阵把离散 id 映射成向量。设词表大小为 $V$，模型隐藏维度为 $D$，token embedding 矩阵为：

```math
E\in\mathbb{R}^{V\times D}
```

输入 token id 为 $i$ 时，输出就是矩阵的第 $i$ 行：

```math
e_{i}=E_{i,:}
```

若一个 batch 的 token id 形状为 $[B,T]$，查表后得到：

```math
\mathrm{Embedding}(X)\in\mathbb{R}^{B\times T\times D}
```

其中 $B$ 是批次大小， $T$ 是序列长度， $D$ 是 hidden size。后续层接收的不是 token id，而是这组 $D$ 维向量。

例如，若 id 42 对应的 embedding 行是 $[0.3,-0.1]$，每次查到 id 42 都会先得到这个向量；它还没有包含“第几个 token”的信息，也不能直接读成某个语义标签。反向传播时，输入中出现的 id 会把梯度传回对应行；稍后会看到，这也会影响词表参数量和 padding 的处理。

### 2.1.2 查表与 one-hot 矩阵乘法是同一个数学运算

设词表只有 5 个 token，id 为 2 的 one-hot 向量是：

```math
u_{2}=[0,0,1,0,0]
```

用行向量表示时：

```math
u_{2}E=E_{2,:}
```

所以 one-hot 乘法与索引查表在数学上等价。工程实现不应真的构造 $[B,T,V]$ 的 one-hot 张量，因为 $V$ 可能达到数万乃至数十万；直接读取需要的行可以避免大量零值存储和乘法。

下面用一个小矩阵验证两种写法的结果一致：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(7)
vocab_size = 5
hidden_size = 3
input_ids = torch.tensor([[0, 2, 4], [1, 2, 3]], dtype=torch.long)

embedding = nn.Embedding(vocab_size, hidden_size)
lookup = embedding(input_ids)
one_hot = F.one_hot(input_ids, num_classes=vocab_size)
one_hot = one_hot.to(dtype=embedding.weight.dtype)
matmul = one_hot @ embedding.weight

print("lookup_shape=", tuple(lookup.shape))
print("one_hot_shape=", tuple(one_hot.shape))
print("outputs_close=", torch.allclose(lookup, matmul))
```
输出的关键不变量是：

```text
lookup_shape= (2, 3, 3)
one_hot_shape= (2, 3, 5)
outputs_close= True
```

nn.Embedding 的输入应是整数索引，通常使用 torch.long；每个索引必须满足 $0\le i\lt V$。将索引先转成浮点数不会让 embedding 获得更丰富的信息，反而会导致接口错误。

### 2.1.3 参数量和梯度的稀疏访问

Embedding 矩阵的参数量为：

```math
N_{\mathrm{token}}=VD
```

例如 $V=100000,D=4096$ 时：

```math
N_{\mathrm{token}}=100000\times4096=409{,}600{,}000
```

如果权重以 BF16 保存，每个元素占 2 bytes，裸权重约为 819.2 MB。训练显存还要加上梯度、优化器状态、临时激活以及可能的 FP32 master copy；不能把这个数字当成训练显存总量。

下面观察哪些行收到梯度：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch
from torch import nn

torch.manual_seed(3)
embedding = nn.Embedding(10, 4)
input_ids = torch.tensor([[1, 1, 4], [7, 4, 4]], dtype=torch.long)
loss = embedding(input_ids).pow(2).mean()
loss.backward()

row_norms = embedding.weight.grad.norm(dim=-1)
used_rows = [i for i, value in enumerate(row_norms) if value > 0]
print("used_rows=", used_rows)
print("unused_row_0_norm=", round(row_norms[0].item(), 6))
```
在没有额外正则项、且只计算这一个 batch 损失时，used_rows 应包含 1、4、7，未出现的行没有这次损失的直接梯度。若使用权重衰减、共享输出头或其他正则项，未出现行仍可能被更新；“未被索引访问”和“最终参数绝对不变”是两个不同命题。

### 2.1.4 padding_idx、attention mask 和 loss mask

变长序列通常需要 padding：

```text
样本 A: [12, 35, 98, 77]
样本 B: [21, 43,  0,  0]
```

如果 0 是 padding token，可以写：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
from torch import nn

vocab_size = 100
d_model = 32
token_embedding = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=d_model,
    padding_idx=0,
)
```
`padding_idx` 只规定 embedding 参数这一层的梯度行为：该行不接收常规 lookup 梯度，新建的 PyTorch embedding 通常把它初始化为零。加载 checkpoint 或手动改过权重后，这一行不一定仍为零。它也不负责修改 attention 的可见性或训练标签；这些是另外两层协议。PyTorch 2.15 的接口说明见 [Embedding 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Embedding.html)。

| 机制 | 解决的问题 | 作用位置 |
| --- | --- | --- |
| padding_idx | padding 行是否由常规 loss 更新 | embedding 参数 |
| attention mask | query 能否读取某个 key | attention score |
| loss mask | 某个目标位置是否计入损失 | loss reduction |

一个 batch 可能同时需要三者。只设置 `padding_idx`，padding key 仍可能被 attention 读取；只设置 attention mask，padding 位置仍可能进入 token loss。实际的 `pad_token_id` 应从 tokenizer 和数据配置读取，不能假定总是 0；有些 decoder-only tokenizer 没有独立的 padding token，而是在批处理时复用已有 token id。注意：复用 id 后仍须单独记录哪些位置是 padding。

### 2.1.5 位置表示为什么必不可少

Token embedding 只按 id 查表；同一个 token 出现在两个位置时，查到的基础向量相同。Attention 本身不会从整数编号推断先后顺序。更准确地说，不带位置线索的 self-attention 对 token 排列具有置换等变性：一起重排输入和对应的可见关系，输出也会按同样顺序重排。对于语言，顺序会改变含义：

```text
我 喜欢 你
你 喜欢 我
```

因此，模型需要在某处获得位置关系。最直观的办法是把位置向量加到 token embedding 上：

```math
H_{b,t}=E_{x_{b,t}}+P_{t}
```

其中 $x_{b,t}$ 是第 $b$ 个样本第 $t$ 个 token 的 id， $P_{t}$ 是位置 $t$ 的向量。这里的位置向量直接加到表示上，是绝对位置表示的一种形式。另一种做法是在 attention 计算相似度时改造 query 和 key；RoPE 属于后一类，放在本章下篇讲。

可学习位置表为：

```math
P\in\mathbb{R}^{T_{\max}\times D}
```

它有 $T_{\max}D$ 个位置参数，超过 $T_{\max}$ 时不能直接索引。position_offset 可以让增量推理从历史长度开始取位置，但不能突破位置表的最大长度。

### 2.1.6 Learned positional embedding 的实现

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch
from torch import nn

class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, max_seq_len, pad_token_id=None):
        super().__init__()
        if vocab_size <= 0 or d_model <= 0 or max_seq_len <= 0:
            raise ValueError("vocab_size, d_model and max_seq_len must be positive")
        kwargs = {}
        if pad_token_id is not None:
            kwargs["padding_idx"] = pad_token_id
        self.token = nn.Embedding(vocab_size, d_model, **kwargs)
        self.position = nn.Embedding(max_seq_len, d_model)
        self.max_seq_len = max_seq_len

    def forward(self, input_ids, position_offset=0):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("input_ids must use an integer dtype")
        if position_offset < 0:
            raise ValueError("position_offset must be non-negative")
        batch_size, seq_len = input_ids.shape
        end = position_offset + seq_len
        if end > self.max_seq_len:
            raise ValueError("learned position table is too short")
        positions = torch.arange(
            position_offset,
            end,
            device=input_ids.device,
            dtype=torch.long,
        )
        positions = positions.view(1, seq_len).expand(batch_size, seq_len)
        return self.token(input_ids) + self.position(positions)

torch.manual_seed(42)
input_ids = torch.tensor([[4, 8, 2, 0], [9, 3, 0, 0]], dtype=torch.long)
module = TokenAndPositionEmbedding(
    vocab_size=20,
    d_model=8,
    max_seq_len=16,
    pad_token_id=0,
)
hidden = module(input_ids)
offset_hidden = module(input_ids[:, :2], position_offset=4)

print("hidden_shape=", tuple(hidden.shape))
print("offset_hidden_shape=", tuple(offset_hidden.shape))
print("position_table_shape=", tuple(module.position.weight.shape))
```
输出形状为：

```text
hidden_shape= (2, 4, 8)
offset_hidden_shape= (2, 2, 8)
position_table_shape= (16, 8)
```

这里 offset 只改变位置索引；token embedding 的 padding 行仍由 padding_idx 管理。若采用左 padding，还要决定真实 token 的 position ids 是否跳过 padding；不同模型和 serving runtime 的约定并不一致，不能只把 torch.arange(seq_len) 当成普适答案。

### 2.1.7 Sinusoidal encoding 是固定函数

[Transformer 原论文](https://arxiv.org/abs/1706.03762)给出了一种不增加可训练位置参数的编码。对位置 $p$、维度索引 $i$ 和模型维度 $D$：

```math
PE_{p,2i}=\sin\left(\frac{p}{10000^{2i/D}}\right)
```

```math
PE_{p,2i+1}=\cos\left(\frac{p}{10000^{2i/D}}\right)
```

它可以在运行时计算更长的位置，但“可计算”不等于“模型在更长位置上保持同样质量”。频率范围、训练长度、数值精度和任务分布都会影响外推。

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import math
import torch

def sinusoidal_position_encoding(seq_len, d_model, device=None, dtype=torch.float32):
    if seq_len < 0 or d_model <= 0:
        raise ValueError("seq_len must be non-negative and d_model positive")
    if d_model % 2 != 0:
        raise ValueError("this implementation expects an even d_model")
    positions = torch.arange(
        seq_len, device=device, dtype=torch.float32
    ).view(seq_len, 1)
    pair_index = torch.arange(
        0, d_model, 2, device=device, dtype=torch.float32
    )
    inv_frequency = torch.exp(
        -math.log(10000.0) * pair_index / d_model
    )
    angles = positions * inv_frequency.view(1, -1)
    encoding = torch.zeros(
        seq_len, d_model, device=device, dtype=torch.float32
    )
    encoding[:, 0::2] = torch.sin(angles)
    encoding[:, 1::2] = torch.cos(angles)
    return encoding.to(dtype=dtype)

encoding = sinusoidal_position_encoding(seq_len=4, d_model=8)
print("encoding_shape=", tuple(encoding.shape))
print("position_zero=", encoding[0].tolist())
```
位置 0 的偶数维为 0，奇数维为 1，这是由该公式直接得到的，不是训练结果。固定 encoding 与 token states 相加后，整体 shape 仍是 $[B,T,D]$。

### 2.1.8 输出头与 token embedding 权重共享

语言模型最终需要把 hidden state 映射回词表 logits。设 $H$ 的形状为 $[B,T,D]$，输出矩阵为 $W_{\mathrm{out}}\in\mathbb{R}^{D\times V}$：

```math
Z=HW_{\mathrm{out}}+b
```

权重共享（weight tying）常令：

```math
W_{\mathrm{out}}=E^\top
```

这样输入 embedding 和输出分类空间使用同一组参数，减少一份 $VD$ 参数，并施加一种表示空间约束。它不是 nn.Embedding 的默认行为；共享时必须让两个计算路径真正引用同一个 Parameter，而不是复制数值后各自注册。

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch
from torch import nn

vocab_size = 100
d_model = 16
embedding = nn.Embedding(vocab_size, d_model)
output_bias = nn.Parameter(torch.zeros(vocab_size))
hidden = torch.randn(2, 4, d_model)
logits = hidden @ embedding.weight.transpose(0, 1) + output_bias

print("logits_shape=", tuple(logits.shape))
print("tied_parameter_count=", embedding.weight.numel() + output_bias.numel())
```
共享输入输出权重会让输入侧和输出侧梯度相加到同一个参数上；这也是它与“初始化相同的两份矩阵”在训练语义上的区别。是否共享取决于模型架构和 tokenizer 设计，不能由参数量估算反推。

### 2.1.9 左右 padding 与增量位置

右 padding 常见形式是：

```text
真实 token: [12, 35, 98, 77, 0, 0]
```

左 padding 则是：

```text
padding:    [0, 0, 12, 35, 98, 77]
```

对绝对位置 embedding，左 padding 会带来一个选择：真实 token 使用物理列位置 2、3、4、5，还是重新编号为 0、1、2、3。右 padding 通常让真实 token 从位置 0 开始；左 padding 若不跳过 pad，较短样本的真实 token 就会带上更大的位置编号。选择哪种编号必须与训练和推理实现一致，否则同一个 prompt 可能因 batch 中其他样本的长度不同而获得不同位置。

实现时，要把下面这些约定放在一起检查：

1. padding 是左侧还是右侧；
2. position ids 是否跳过 padding；
3. attention mask 如何屏蔽 padding key 和无效 query；
4. loss mask 是否保留有效目标；
5. 增量解码时新 token 的 cache position 如何计算。

position ids、因果 mask 和 KV Cache 的绝对位置必须彼此一致。没有确认目标模型训练与 runtime 的约定前，不能因为某段代码用了 `arange` 就把它推广为所有 decoder-only 模型的规则。KV Cache 的容量和增量解码会在推理优化一章继续展开。

### 2.1.10 从输入 id 到 hidden state，逐项核对

输入层最容易出现“shape 合法、含义错位”的问题。对一批 token，至少沿着下列顺序检查：

| 检查对象 | 需要确认什么 | 一个典型错误信号 |
| --- | --- | --- |
| `input_ids` | 整数类型，且每个值都在词表范围内 | embedding 越界，或 tokenizer 与 checkpoint 不匹配 |
| token embedding | 输出是 `[B,T,D]`，相同 id 查到同一行 | 误把 id 当连续浮点特征 |
| `position_ids` | 每个有效 token 的位置符合训练约定 | 左 padding 改变真实 token 的位置编号 |
| `padding_idx` | 只控制该行的 lookup 梯度 | 误以为它自动屏蔽 attention 和 loss |
| attention/loss mask | 分别控制可读取的 key 和参与监督的目标 | padding 虽不更新 embedding，却仍影响 loss |

这个表是检查顺序，不是说每个错误都会报异常。Tokenizer 与 checkpoint 不匹配时，id 可能仍在合法范围内，程序也能正常运行，但每个 id 取到的向量已不再对应预期 token。

下面的短例只检查 `padding_idx` 的梯度约定：损失只经过 embedding lookup 时，0 行不应收到梯度。它没有测试 attention 或 loss mask；若参数还经过权重衰减、输出头共享等路径，最终参数是否变化要另行判断。

> 代码状态：静态审阅，未运行（2026-11-16）

```python
import torch
from torch import nn

embedding = nn.Embedding(5, 3, padding_idx=0)
input_ids = torch.tensor([[0, 2]], dtype=torch.long)
embedding(input_ids).sum().backward()

assert torch.count_nonzero(embedding.weight.grad[0]).item() == 0
assert torch.count_nonzero(embedding.weight.grad[2]).item() == 3
```

用一个极小的数值例子把查表和位置相加接起来。假设两个 token 的 embedding 分别是 $E_{\text{云}}=[1,0]$、 $E_{\text{模型}}=[0,1]$，位置向量为 $P_{0}=[0.1,0]$、 $P_{1}=[0,0.2]$。序列“云、模型”进入 block 前变成 $[1.1,0]$、 $[0,1.2]$；若只交换 token、位置仍按序列列号递增，输入就变成 $[0.1,1]$、 $[1,0.2]$。词向量集合相同，位置配对不同，后续 attention 因而能区分顺序。这个手算例只说明表示里怎样同时携带 token 身份和位置，不代表模型已经理解“云模型”的语义；语义关系要通过训练目标和数据学出来。

同一 token 在一个 batch 出现多次时，它对应的 embedding 行会累加来自多个位置的梯度；未出现的行通常没有这次 loss 的直接梯度。不过，稀疏访问不等于优化器一定使用稀疏存储，权重衰减或共享输出头也可能更新其他行。扩词表时必须同时处理新 token 的向量初始化、输出头维度、checkpoint 和 tokenizer revision；只替换 tokenizer，id 仍可能有效，却会把原来的向量解释成另一个 token。

调试时，先选两三个手工 token，从原始文本追到 tokenizer 输出、embedding 行和 position id；再检查真实 tokenizer 的特殊 token、padding 方向和最大长度。若 tokenizer 把一个汉字拆成多个子词，`T` 会随之变化，后续 attention 的计算量和 next-token loss 的有效位置数也会变化。下篇将从同一组 hidden states 出发，说明 attention 怎样在明确的可见范围内组合信息。

上一部分把文本变成了 `[B,T,D]` 的向量。向量里有 token 身份和位置线索，但每个位置还没有根据上下文更新自己的表示。注意力（attention）负责这一步：当前位置拿自己的查询向量（query，Q）与各个键向量（key，K）比较，得到一组权重，再用这些权重混合值向量（value，V）。要用于自回归语言模型，还必须规定哪些位置可以被读取；这就是掩码（mask）的职责。

注意力不是在模型里寻找“最重要词语”的独立模块，而是一组可以逐步计算的运算：由 Q 和 K 得到权重，再用权重混合 V。我们先手算，再扩展到多头注意力、交叉注意力、因果掩码、填充掩码和 PyTorch 接口。读完后，你应能从张量形状判断分数沿哪两个序列维计算、softmax 对哪个轴归一化，以及布尔掩码中的 True 究竟表示“可见”还是“屏蔽”。这些检查能证明局部计算符合约定，不能单独证明模型学会了语言。

```mermaid
flowchart LR
    A["hidden states [B,T,D]"] --> B["Q、K、V 投影"]
    B --> C["缩放点积与 softmax"]
    C --> D["按权重汇聚 V"]
    E["任务可见性规则"] --> F["causal / padding / segment mask"]
    F --> C
    D --> G["contextual states"]
```

Attention 的输出仍会送回 `[B,T,D]` 接口，但它只完成了跨位置的信息交换。下一部分会把这一子层放进 residual、归一化和逐 token 前馈计算中，组成可堆叠的 Transformer block。

## 2.2 缩放点积注意力（scaled dot-product attention）：从相似度到信息汇聚

### 2.2.1 Q、K、V 是三个不同的角色

假设当前要处理一个位置，它需要从前面的 token 中取回有用信息。模型先把各位置的表示投影成三组向量：query（查询，Q）表示当前位置用来匹配的向量，key（键，K）参与匹配，value（值，V）是匹配后要汇聚的内容：

```math
Q=XW_{Q},\qquad K=XW_{K},\qquad V=XW_{V}
```

可以把 Q/K/V 暂时理解为“用什么找、拿什么匹配、匹配后取什么”。它们只是三组由训练得到的向量，不是网络里可直接读出的自然语言问题、标签或答案。

单头自注意力常用的张量形状为：

| 张量 | shape | 含义 |
| --- | --- | --- |
| $Q$ | $[B,T_{q},d_{k}]$ | 每个 query 位置的向量 |
| $K$ | $[B,T_{k},d_{k}]$ | 每个 key 位置的向量 |
| $V$ | $[B,T_{k},d_{v}]$ | 每个 key 位置的内容向量 |

自注意力中 $T_{q}=T_{k}=T$，且 Q、K、V 都来自同一段输入 $X$；交叉注意力中，Q 与 K/V 可以来自不同序列，因此 $T_{q}$ 与 $T_{k}$ 不必相同。这里的 $T_{q}$、 $T_{k}$ 分别是查询序列长度和键/值序列长度。

### 2.2.2 点积、缩放和 softmax

先计算 query 与每个 key 的相似度：

```math
S_{b,a,c}=\frac{Q_{b,a,:}K_{b,c,:}^{\top}}{\sqrt{d_{k}}}
```

这里 $a$ 是 query 位置， $c$ 是 key 位置。将所有位置写成矩阵：

```math
S=\frac{QK^\top}{\sqrt{d_{k}}}
```

得到 $S\in\mathbb{R}^{B\times T_{q}\times T_{k}}$。再对 key 维度做 softmax：

```math
A_{b,a,c}=\frac{\exp(S_{b,a,c})}{\sum_{r=1}^{T_{k}}\exp(S_{b,a,r})}
```

最后用注意力权重汇聚 Value：

```math
O_{b,a,:}=\sum_{c=1}^{T_{k}}A_{b,a,c}V_{b,c,:}
```

因此 $A$ 的每个 query 行在没有 dropout 时和为 1， $O$ 的形状是 $[B,T_{q},d_{v}]$。

用两个位置手算一次。令一个 query 为 $q=1$，两个 key 为 $k_{1}=\ln3$、 $k_{2}=0$，且 $d_{k}=1$，所以缩放因子是 1。两项 score 为 $[\ln3,0]$；指数后是 $[3,1]$，归一化权重因此为 $[3/4,1/4]$。若 value 分别是 $v_{1}=[2,0]$ 和 $v_{2}=[0,2]$，输出就是 $[1.5,0.5]$。Attention 没有“选中”一个 value，而是按权重混合了两份内容；后面的 output projection 还会继续变换这个结果。

为什么要除以 $\sqrt{d_{k}}$？如果每个 $q_{j},k_{j}$ 近似零均值、单位方差且相互独立，则点积的方差近似为 $d_{k}$：

```math
\mathrm{Var}(q^\top k)\approx d_{k}
```

缩放后：

```math
\mathrm{Var}\left(\frac{q^\top k}{\sqrt{d_{k}}}\right)\approx 1
```

这不是所有训练状态下的精确统计定律，而是说明 softmax logits 随维度放大的原因。归一化层、初始化和相关性会改变真实分布，但缩放仍是 [Transformer 原论文](https://arxiv.org/abs/1706.03762)采用的标准 attention 定义。

### 2.2.3 手写 attention，并把 mask 语义写进函数

下面的实现把布尔 mask 定义为 keep mask：True 表示允许 query 读取该 key，False 表示屏蔽。函数只处理 shape 可广播到 scores 的 mask；它不替调用者验证 query 是否至少有一个可见 key。

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import math
import torch

def scaled_dot_product_attention(q, k, v, keep_mask=None):
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k must have the same key dimension")
    if k.shape[-2] != v.shape[-2]:
        raise ValueError("k and v must have the same key length")

    scores = q @ k.transpose(-2, -1)
    scores = scores / math.sqrt(q.shape[-1])

    if keep_mask is not None:
        keep_mask = keep_mask.to(dtype=torch.bool, device=scores.device)
        scores = scores.masked_fill(
            ~keep_mask,
            torch.finfo(scores.dtype).min,
        )

    weights = torch.softmax(scores, dim=-1)
    output = weights @ v
    return output, weights, scores

torch.manual_seed(7)
q = torch.randn(2, 4, 8)
k = torch.randn(2, 4, 8)
v = torch.randn(2, 4, 6)
output, weights, scores = scaled_dot_product_attention(q, k, v)

assert output.shape == (2, 4, 6)
assert weights.shape == (2, 4, 4)
assert torch.allclose(
    weights.sum(dim=-1),
    torch.ones(2, 4),
    atol=1e-6,
)
print("output_shape=", tuple(output.shape))
print("weights_shape=", tuple(weights.shape))
```
这个例子只使用 self-attention 的 $T_{q}=T_{k}=4$，但函数本身也支持 $T_{q}\ne T_{k}$。`torch.softmax` 沿最后一维，也就是 key 维归一化；若误沿 query 维归一化，得到的就不是“每个 query 如何分配给各 key”的权重。

### 2.2.4 mask 应在 softmax 前应用

设一个位置不可见。将其 score 设为很小的有限数 $m_{\mathrm{min}}$，再做 softmax：

```math
A_{b,a,c}\approx0\quad (M_{b,a,c}=0)
```

教学实现常使用 torch.finfo(scores.dtype).min；某些实现使用负无穷或 additive mask。选择哪一个要看 dtype 和 kernel 的行为，但所有方案都要面对同一个边界：如果某个 query 的所有 key 都被屏蔽，归一化没有合法的分母，结果可能是 NaN 或无意义的均匀分布。

不要在 softmax 之后简单把权重置零来代替 mask。这样会破坏可见位置的归一化，除非你随后重新归一化，而且重新归一化又要处理全零行。更稳妥的做法是：在进入 softmax 前，保证每个有效 query 至少有一个可见 key。

### 2.2.5 PyTorch 缩放点积注意力接口（SDPA）的边界

PyTorch 提供 `torch.nn.functional.scaled_dot_product_attention`，通常简称 SDPA。它可能选择数学实现、节省显存的 memory-efficient 实现或 Flash 后端；具体计算内核（kernel）取决于设备、dtype、输入形状和版本。应按 [PyTorch 2.15 SDPA 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)核对接口和后端条件。运算目标仍是缩放点积注意力，但中间张量是否显式物化不能从 API 名字推断；融合实现的浮点顺序也可能不同，因此对照时应使用合理容差，而不是要求逐位相等。

布尔掩码的语义必须核对目标接口：SDPA 的布尔 `attn_mask` 中 True 表示参与注意力计算，False 表示屏蔽；这与 `MultiheadAttention.key_padding_mask` 的 True 表示屏蔽相反。浮点掩码则作为加性偏置（additive bias）加到注意力分数上。若传入 `is_causal=True`，不能同时传 `attn_mask`；需要同时表达因果和填充约束时，应按目标接口支持的方式合成掩码。

还有两个容易被模块封装遮住的细节。第一，SDPA 会严格按照传入的 `dropout_p` 应用 dropout（随机失活），不会读取外层模块的 `training` 状态；模型进入 eval 模式时，调用方应显式传入 0.0。第二，若要固定使用某个融合后端（fused backend），应按当前 PyTorch 文档检查输入限制；“函数调用成功”本身不证明实际走了预期内核。下面的数值对照使用 `dropout_p=0.0`，比较的是无 dropout 的注意力：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import math
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(q, k, v, keep_mask=None):
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k must have the same key dimension")
    if k.shape[-2] != v.shape[-2]:
        raise ValueError("k and v must have the same key length")
    scores = q @ k.transpose(-2, -1)
    scores = scores / math.sqrt(q.shape[-1])
    if keep_mask is not None:
        keep_mask = keep_mask.to(
            device=scores.device,
            dtype=torch.bool,
        )
        scores = scores.masked_fill(
            ~keep_mask,
            torch.finfo(scores.dtype).min,
        )
    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights, scores

torch.manual_seed(13)
q = torch.randn(2, 3, 5, 8)
k = torch.randn(2, 3, 5, 8)
v = torch.randn(2, 3, 5, 8)
keep_mask = torch.tril(
    torch.ones(5, 5, dtype=torch.bool)
).view(1, 1, 5, 5)

manual, _, _ = scaled_dot_product_attention(q, k, v, keep_mask)
official = F.scaled_dot_product_attention(
    q, k, v, attn_mask=keep_mask, dropout_p=0.0
)
print("shape=", tuple(official.shape))
print("manual_matches_official=", torch.allclose(
    manual, official, atol=1e-6
))
```
这段代码把对照所需的手写函数一并放入围栏，因此可以单独复制运行。两种实现都使用相同的 keep-mask 语义；差异只应来自数值误差和 PyTorch 选择的 attention kernel。

缩放项不改变同一行分数的排序，却会改变 softmax 分布的尖锐程度。分数整体放大时，最大项的概率更接近 1，其他项的梯度也更容易变小。除以 $\sqrt{d_{k}}$ 的动机，是在常见独立初始化假设下控制点积方差；这有助于不同 head_dim 下的分数保持在可优化的尺度，但不保证训练期方差恒为 1，因为 Q、K 会逐渐相关，归一化、初始化和数据都会改变它们的分布。若分布异常，除了看输出形状，还要检查分数的均值、标准差、极值及 softmax 是否沿 key 维计算。

一个 query 行的权重和为 1，因此输出位于参与汇聚的 value 的凸组合范围内；加入 dropout 后，训练时权重可能被随机置零并缩放，行和就不再严格等于 1。多头的 output projection 还会进一步混合通道，所以不能把最终 hidden state 当成某个 token value 的简单平均。解释 attention 图时，应把它当成特定输入、层、head 和 mask 下的权重观测，而非自动得到的因果解释。

在实际 decoder 中，当前位置通常只能访问自己及以前的 key。于是上面的两个 key 例子若第二个是未来位置，mask 会在 softmax 前移除它，剩下权重为 $[1,0]$，输出变成 $[2,0]$。训练中可以一次并行计算所有 query，但必须用同一条可见性约束；生成时则通常逐步追加新的 key/value。二者共享 attention 数学定义，差别在数据可见范围和缓存执行方式。

Attention 权重只描述：在当前输入、层、head 和 mask 下，这个 query 如何分配给可见 key。它不是来源引用，也不能单独解释模型为什么作出某个决定。两个位置即使权重相近，value 内容仍可能完全不同；要诊断输出异常，应同时看 score 范围、权重分布、value 和聚合输出，而不只看一张热图。

排查异常时，把计算拆成三处观察：QK 分数是否过大或过于接近，掩码后不可见位置是否确实退出归一化，以及加权汇聚后的输出是否异常。训练时 dropout 会改变归一化后的权重行和，所以检查掩码协议时应关闭 dropout；不能把 dropout 后权重和不再为 1 直接判为实现错误。

## 2.3 多头注意力（multi-head attention, MHA）：把一个相似度空间拆成多个子空间

### 2.3.1 从单头到多头

单头注意力只有一个 $d_{k}$ 维的相似度空间。多头注意力把模型维度 $D$ 分成 $H$ 个注意力头（head），每个头使用 $d_{h}=D/H$ 个通道独立计算，再把结果拼回去：

```math
D=H d_{h}
```

第 $h$ 个 head 可以写成：

```math
\mathrm{head}_{h}=
\mathrm{Attention}(QW_{h}^Q,KW_{h}^K,VW_{h}^V)
```

所有 head 拼接后再投影：

```math
\mathrm{MHA}(X)=
\mathrm{Concat}(\mathrm{head}_{1},\ldots,\mathrm{head}_{H})W^O
```

不同 head 可以在不同参数子空间中学习局部关系、长距离关系或其他统计模式。这是结构上的可能性，不代表每个 head 都能被人类稳定地赋予一个语义标签；是否出现可解释的 head，需要通过激活、消融和下游任务实验验证。

标准实现通常用三个 $D\to D$ 的线性层一次性产生 Q、K、V，再重新组织最后一维，而不是为每个 head 单独创建 Python 模块；这与 [Transformer 原论文](https://arxiv.org/abs/1706.03762)中的多头结构一致。只要 $D$ 固定，改变 $H$ 会改变每个 head 的维度和计算组织，但不会自动把四个投影矩阵的参数量乘以 $H$。

### 2.3.2 逐步核对张量形状

以 self-attention 为例：

| 张量 | shape | 含义 |
| --- | --- | --- |
| $X$ | $[B,T,D]$ | 输入 hidden states |
| $Q,K,V$ | $[B,T,D]$ | 三组线性投影 |
| 拆头后的 $Q,K,V$ | $[B,H,T,d_{h}]$ | 每个 head 的序列表示 |
| scores | $[B,H,T,T]$ | query-key 分数 |
| head output | $[B,H,T,d_{h}]$ | 每个 head 汇聚后的值 |
| 合并后的 output | $[B,T,D]$ | 拼接并输出投影前 |

拆头是：

```math
[B,T,D]\to[B,T,H,d_{h}]\to[B,H,T,d_{h}]
```

合并是：

```math
[B,H,T,d_{h}]\to[B,T,H,d_{h}]\to[B,T,D]
```

transpose 通常只改变 stride，不保证新视图在物理内存中连续。合并前调用 contiguous 再 view，或者直接使用 reshape，是为了明确处理这一点。

### 2.3.3 一个可读的 MultiHeadAttention 实现

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import math
import torch
import torch.nn.functional as F
from torch import nn

def scaled_dot_product_attention(
    q,
    k,
    v,
    keep_mask=None,
    dropout_p=0.0,
    training=True,
):
    scores = q @ k.transpose(-2, -1)
    scores = scores / math.sqrt(q.shape[-1])
    if keep_mask is not None:
        keep_mask = keep_mask.to(dtype=torch.bool, device=scores.device)
        scores = scores.masked_fill(
            ~keep_mask,
            torch.finfo(scores.dtype).min,
        )
    weights = torch.softmax(scores, dim=-1)
    weights = F.dropout(
        weights,
        p=dropout_p,
        training=training,
    )
    return weights @ v, weights

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        batch_size, seq_len, _ = x.shape
        x = x.view(
            batch_size,
            seq_len,
            self.num_heads,
            self.head_dim,
        )
        return x.transpose(1, 2)

    def merge_heads(self, x):
        batch_size, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, seq_len, self.d_model)

    def forward(self, x, keep_mask=None):
        batch_size, seq_len, _ = x.shape
        q = self.split_heads(self.q_proj(x))
        k = self.split_heads(self.k_proj(x))
        v = self.split_heads(self.v_proj(x))
        output, weights = scaled_dot_product_attention(
            q,
            k,
            v,
            keep_mask=keep_mask,
            dropout_p=self.dropout.p,
            training=self.training,
        )
        output = self.merge_heads(output)
        output = self.out_proj(output)
        return output, weights

torch.manual_seed(42)
x = torch.randn(2, 5, 12)
mask = torch.tril(
    torch.ones(5, 5, dtype=torch.bool)
).view(1, 1, 5, 5)
mha = MultiHeadAttention(d_model=12, num_heads=3)
output, weights = mha(x, keep_mask=mask)

print("output_shape=", tuple(output.shape))
print("weights_shape=", tuple(weights.shape))
print("row_sum_shape=", tuple(weights.sum(dim=-1).shape))
```
输出形状为：

```text
output_shape= (2, 5, 12)
weights_shape= (2, 3, 5, 5)
row_sum_shape= (2, 3, 5)
```

在 dropout 为 0 且每个 query 至少有一个可见 key 时，weights 沿最后一维应接近全 1。若在训练模式下对 weights 使用 dropout，dropout 后的权重行不一定仍然和为 1；检查 mask 时应关闭 dropout，避免把正则化行为误判成 mask 错误。

### 2.3.4 自注意力（self-attention）与交叉注意力（cross-attention）

本节代码的 Q、K、V 都来自同一个输入 $X$，因此是自注意力。交叉注意力则允许查询序列与键/值序列长度不同：

```math
Q\in\mathbb{R}^{B\times T_{q}\times d_{k}},\qquad
K\in\mathbb{R}^{B\times T_{k}\times d_{k}},\qquad
V\in\mathbb{R}^{B\times T_{k}\times d_{v}}
```

其分数形状为 $[B,H,T_{q},T_{k}]$，而不是强行写成 $[B,H,T,T]$。decoder 生成时，query 可以来自 decoder 当前 hidden，key/value 可以来自 encoder 输出；多模态模型中，key/value 也可能来自视觉或音频编码器。

如果实现把同一个 `seq_len` 同时当作 query 和 key/value 长度，交叉注意力在 $T_{q}\ne T_{k}$ 时就会出现 reshape 或掩码对齐错误。工程接口应分别记录 query length 和 key length。

### 2.3.5 参数量与复杂度

标准 MHA 有四个主要投影矩阵：

```math
W_{Q},W_{K},W_{V},W_{O}\in\mathbb{R}^{D\times D}
```

忽略 bias 时：

```math
N_{\mathrm{MHA}}\approx4D^2
```

如果 $D=512,H=8$，改成 $H=16$ 后，四个矩阵的形状仍然是 $[512,512]$，参数量不会自动翻倍；head_dim 从 64 变成 32，可能改变 kernel 效率和每个子空间的表达容量。

attention 分数矩阵的计算复杂度近似为：

```math
O(BHT^2d_{h})=O(BT^2D)
```

Q、K、V 和输出投影的线性层还带来：

```math
O(BTD^2)
```

朴素实现通常显式保存 $[B,H,T,T]$ 的权重或中间分数；FlashAttention 一类 kernel 可以减少中间显存和读写，但不应被描述为自动消除了标准 attention 的二次计算项。

把维度带入一次，可以同时检查 shape 和参数量。设 batch 为 2、序列长度 $T=3$、模型维度 $D=12$、head 数 $H=3$，则每个 head 的维度 $d_{h}=4$。输入 $[2,3,12]$ 经过 Q/K/V 投影仍各是 $[2,3,12]$，拆头后成为 $[2,3,3,4]$，scores 是 $[2,3,3,3]$，每个 query 对同一 head 的三个 key 打分。拼接三个 4 维 head 后回到 $[2,3,12]$，再通过输出投影。四个 $12\times12$ 矩阵共有 $4\cdot144=576$ 个权重，不含 bias；若把 head 数改成 6、每头降为 2 维，投影矩阵形状和这个参数数仍然不变。改变的是子空间切分、每头可表达的维度和 kernel 工作方式，不能把“head 翻倍”简单说成“参数翻倍”。

cross-attention 更能检验是否把形状想清楚。若两个 decoder query 读取五个 encoder token，则 scores 的末两维是 $[2,5]$，整体可为 $[B,H,2,5]$；每个 query 得到五个权重，再汇聚对应的五个 value。mask 的 key 维必须是 5，而不是 query 长度 2。任何强行把所有张量 reshape 成 $[B,H,T,T]$ 的实现，都只适用于 self-attention 的特例，遇到图像 patch、音频帧或 encoder-decoder 输入时会失败。

多头结构提供多个可学习的投影空间，但没有硬性规定第 1 个 head 必须看语法、第 2 个必须看长距离依赖。若要判断某个 head 对模型是否有作用，可以固定输入做 head 消融（head ablation），观察任务指标和输出变化，并控制随机性；只可视化某一层的注意力热图不能证明这个 head 是模型决策的唯一原因。

分组查询注意力（grouped-query attention，GQA）让多个 query head 共享较少的 key/value head；多查询注意力（multi-query attention，MQA）可看作 KV head 数更少的一类配置。若 $H_{q}=8,H_{kv}=2$，每组四个 query head 共享一组 key/value 表示，但 query score 仍按 query head 分开计算。它改变了 Q 与 KV head 数量之间的约定，不能直接套用本节假设 Q/K/V head 数相同的实现；实现时要明确每个 query head 对应哪个 KV head。第 6 章会用 cache shape 和容量例子说明它们对推理的影响，见[KV Cache 篇](06-推理优化实战.md)。

### 2.3.6 针对实现的局部测试

下面的代码片段检查 2.3.3 中的 `MultiHeadAttention` 实现；它复用前面的类定义，并关闭 dropout 以便结果确定。检查内容包括 shape、保留掩码和输出格式，不再重复实现注意力层。

> 代码片段状态：静态审阅，未运行（2026-11-16）；需先运行 2.3.3 的类定义。

```python
import torch

torch.manual_seed(5)
mha = MultiHeadAttention(d_model=16, num_heads=4)
x = torch.randn(2, 6, 16)
mask = torch.tril(
    torch.ones(6, 6, dtype=torch.bool)
).view(1, 1, 6, 6)
output, weights = mha(x, keep_mask=mask)

future = torch.triu(
    torch.ones(6, 6, dtype=torch.bool),
    diagonal=1,
).view(1, 1, 6, 6).expand_as(weights)

assert output.shape == x.shape
assert weights.shape == (2, 4, 6, 6)
assert torch.allclose(
    weights.sum(dim=-1),
    torch.ones_like(weights.sum(dim=-1)),
)
assert weights.masked_select(future).abs().max().item() < 1e-6
print("mha_contract_ok=True")
```
这个检查不能证明模型训练有效，但能把 shape、归一化、因果方向和输出接口四个问题从端到端 loss 中分离出来。若有一项失败，先修好对应的实现约定，再讨论模型质量。

序列长度对中间 score 张量的影响是平方级的。一个 head、单条长度 1024 的序列有 $1024^2$ 个分数；若有 8 个 head，便是 8,388,608 个元素，按 FP16/BF16 的 2 bytes 计算约 16 MiB。长度增至 4096 后，同一张量约有 134,217,728 个元素、256 MiB。这个估算只计算一层的一份 score，不含 batch、softmax 中间量、反向传播保存的内容和其他激活，因此不能当作完整显存估算。head 数增加时，这部分存储也按比例增加；序列长度翻倍时，分数元素数约增至四倍。这也是长上下文实现需要关注 kernel 是否真的生成整张矩阵的原因。

比较 head 配置时应把参数、算子和质量分别记录。改变 $H$ 而保持 $D$ 会改变 $d_{h}$ 与并行分组，但投影参数量不变；改变 $D$ 才会明显改变线性层参数和计算量。不同 head 数还可能改变支持的 fused kernel、张量并行切分和对齐要求。一个局部 MHA 单测通过只证明指定 shape、mask 和 dtype 下接口成立，不保证不同 head 配置有相同速度或任务效果。

在实现中，拆头和合头的轴顺序是常见的静默错误来源。输入 $[B,T,D]$ 先按 $[B,T,H,d_{h}]$ 解释，再转成 $[B,H,T,d_{h}]$；若把 head 与 token 两轴交换，矩阵乘法仍可能成功，却会让一个 head 混合不同 token 的内容。transpose 通常只改变 stride，直接 view 可能报错；reshape 必要时会复制，但两者都不能修复错误的轴顺序。用 $B=1,T=2,H=2,d_{h}=2$ 跟踪一个 $[a,b,c,d]$ 向量如何拆分，并以每个位置和通道都不同的递增数值检查转置和合并，错误会比随机输入更容易定位。

多头权重还受输出投影影响。即使两个 head 的权重矩阵相同，只要它们的 V 投影不同，输出仍可能不同；反过来，权重分布不同也不保证最终 hidden state 一定不同。解释某个 head 的作用时，最好同时查看其投影输入、权重、聚合后的 head output，并对该 head 做固定样本消融。可视化只是观测，不是解释的终点。

## 2.4 注意力掩码（attention mask）：把可见性写成明确的协议

### 2.4.1 因果掩码（causal mask）与填充掩码（padding mask）解决不同问题

因果掩码解决时间方向的信息泄漏。令 $i$ 是 query 位置， $j$ 是 key 位置，保留掩码（keep mask）为：

```math
M^{\mathrm{causal}}_{i,j}=
\begin{cases}
1,&j\le i\\
0,&j>i
\end{cases}
```

它是下三角矩阵。位置 $i$ 可以读取自己和历史 key，不能读取未来 key。

填充掩码解决 batch 对齐产生的无效 key。设 $p_{b,j}=1$ 表示第 $b$ 个样本的 key 位置 $j$ 是有效 token：

```math
M^{\mathrm{pad}}_{b,j}=p_{b,j}
```

为了广播到 scores，通常把它变成 $[B,1,1,T_{k}]$。两个 keep mask 组合时使用逻辑与：

```math
M^{\mathrm{combined}}_{b,h,i,j}
=
M^{\mathrm{causal}}_{i,j}\land M^{\mathrm{pad}}_{b,j}
```

这只约束 key 维度。padding query 仍然可能对有效 key 产生输出；通常由 loss mask 忽略这些 query 的训练目标，或者在下游把无效位置清理掉。不要把“不能读取 padding key”和“padding query 不运行”混成一个机制。

### 2.4.2 从 mask 形状推导广播

当 scores 形状为 $[B,H,T_{q},T_{k}]$：

| mask | 形状 | 作用 |
| --- | --- | --- |
| causal keep mask | $[1,1,T_{q},T_{k}]$ | 所有样本、所有 head 共用 |
| padding key mask | $[B,1,1,T_{k}]$ | 每个样本屏蔽自己的 padding key |
| 局部 query-key mask | $[B,1,T_{q},T_{k}]$ | 每个样本独立约束 |
| per-head mask | $[B,H,T_{q},T_{k}]$ | 每个 head 单独约束 |

只要广播规则成立，mask 不必物理复制到每个 batch 和 head。过早 expand 可能制造很大的逻辑视图或中间张量；优先保留最小广播形状，交给 kernel 处理。

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch

batch_size = 2
num_heads = 4
query_len = 5
key_len = 5

causal = torch.tril(
    torch.ones(query_len, key_len, dtype=torch.bool)
).view(1, 1, query_len, key_len)

tokens = torch.tensor([
    [12, 35, 98, 0, 0],
    [21, 43, 77, 64, 0],
])
padding = (tokens != 0).view(batch_size, 1, 1, key_len)
combined = causal & padding

scores = torch.randn(batch_size, num_heads, query_len, key_len)
masked_scores = scores.masked_fill(
    ~combined,
    torch.finfo(scores.dtype).min,
)

print("scores_shape=", tuple(scores.shape))
print("causal_shape=", tuple(causal.shape))
print("padding_shape=", tuple(padding.shape))
print("combined_shape=", tuple(combined.shape))
print("masked_shape=", tuple(masked_scores.shape))
```
输出的 shape 依次是 $[2,4,5,5]$、 $[1,1,5,5]$、 $[2,1,1,5]$、 $[2,1,5,5]$、 $[2,4,5,5]$。

### 2.4.3 keep mask、block mask 和 additive mask

同一个“不可见位置”可以用三种常见协议表达：

| 形式 | 可见位置 | 屏蔽位置 | softmax 前的处理 |
| --- | --- | --- | --- |
| keep bool | True | False | 对 False 填最小值 |
| block bool | False | True | 对 True 填最小值 |
| additive float | 0 | 很小负数 | 直接加到 score |

最危险的不是选择哪一种，而是把一种语义传给期待另一种语义的接口。例如手写函数若使用反向 keep mask 填值，而调用者传入的是 block mask，结果会把可见位置全部屏蔽。

建议在函数名或变量名中带上语义，例如 keep_mask、block_mask、additive_bias，不要只写 mask。在跨模块传递时，把 shape 和 True 的含义写进注释或数据结构。

### 2.4.4 PyTorch 不同接口的布尔语义

PyTorch 的不同 attention 接口并不自动共享布尔 mask 约定；以下对照对应 [PyTorch 2.15 SDPA](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) 与 [MultiheadAttention](https://docs.pytorch.org/docs/2.15/generated/torch.nn.MultiheadAttention.html) 文档：

| 接口 | 参数 | bool True 的含义 |
| --- | --- | --- |
| functional SDPA | attn_mask | 允许参与 attention |
| nn.MultiheadAttention | attn_mask | 禁止该 query-key 位置 |
| nn.MultiheadAttention | key_padding_mask | 该 key 是 padding，忽略 |

因此，一个 keep causal mask：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch

keep_causal = torch.tril(
    torch.ones(4, 4, dtype=torch.bool)
)
block_causal = ~keep_causal
print("keep_true_count=", int(keep_causal.sum()))
print("block_true_count=", int(block_causal.sum()))
```
传给官方模块前还要核对 dtype、device 和 batch/head 广播规则。尤其不要因为两个接口都叫 attn_mask，就默认 True 的语义一致。

### 2.4.5 全 mask 行是一个独立异常状态

如果某个 query 的所有 key 都被屏蔽，softmax 没有合法的概率分布。可能的结果包括 NaN、全零或由特定计算内核（kernel）产生的其他边界值。常见原因是填充掩码与因果掩码组合错误、首个有效 query 被屏蔽、key length 为零，或外部过滤器把所有候选都删掉。

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch

keep_mask = torch.tensor([
    [[
        [True, False, False],
        [True, True, False],
        [False, False, False],
    ]]
])
visible_count = keep_mask.sum(dim=-1)
bad_rows = visible_count == 0
print("bad_rows=", bad_rows.tolist())
```
系统应先决定空候选时该怎么办：跳过该 query、返回明确错误、使用安全哨兵（sentinel）key，还是让上层重新规划。把全屏蔽行默默交给 softmax，会把数据错误变成 NaN，也更难找到问题原因。

### 2.4.6 在 softmax 前应用 mask 的完整函数

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch

def apply_keep_mask(scores, keep_mask):
    keep_mask = keep_mask.to(
        device=scores.device,
        dtype=torch.bool,
    )
    try:
        keep_mask = torch.broadcast_to(keep_mask, scores.shape)
    except RuntimeError as exc:
        raise ValueError("query/key mask shape is not broadcastable") from exc
    if (keep_mask.sum(dim=-1) == 0).any():
        raise ValueError("every query must keep at least one key")
    return scores.masked_fill(
        ~keep_mask,
        torch.finfo(scores.dtype).min,
    )

scores = torch.randn(1, 2, 3, 3)
mask = torch.tensor(
    [[
        [True, False, False],
        [True, True, False],
        [True, True, True],
    ]]
).view(1, 1, 3, 3)
masked = apply_keep_mask(scores, mask)
weights = torch.softmax(masked, dim=-1)
print("masked_shape=", tuple(masked.shape))
print("row_sums=", weights.sum(dim=-1).tolist())
```
这里显式广播后再检查每个 query 是否有可见 key，因此既支持
$[1,1,T_{q},T_{k}]$ 的 causal mask，也支持 $[B,1,1,T_{k}]$ 的 padding-key mask。
这个检查只确认每个 query 有一个 key；它不确认该 key 是语义上正确的 key。mask 的正确性仍需用确定性样例验证。

带 KV Cache 的非方形 attention 还要特别小心。PyTorch 2.15 的 SDPA 在 $T_{q}\ne T_{k}$ 时，`is_causal=True` 使用左上对齐的因果 bias。若 cache 已有 4 个 key、当前只输入 1 个新 query，正确的绝对位置可见集合通常是 5 个 key 全部可见；把这个局部形状 $[1,5]$ 直接交给左上对齐规则，却只会开放第一个格子。此时不能假定接口会从 cache 长度推断新 query 的绝对位置。应按目标接口构造与绝对 query/key position 一致的 mask，或使用已核对的 right-aligned causal bias；SDPA 的 `is_causal=True` 与显式 `attn_mask` 不能在同一次调用中同时使用。接口细节见 [SDPA 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)，这里的因果可见集合是由生成位置定义推出来的。

### 2.4.7 mask 的测试矩阵

一个可复用的单元测试至少覆盖：

1. 未加 mask 时，权重每行归一化；
2. causal mask 后，所有未来位置权重为零；
3. padding mask 后，所有 padding key 列权重为零；
4. 两种 mask 组合后，既不看未来也不看 padding；
5. keep mask 转 additive bias 后，输出在允许的数值误差内一致；
6. 全 mask 行抛出明确错误，而不是产生静默 NaN；
7. CPU 与目标 GPU 上的 dtype、device 和广播行为一致；
8. 接入官方模块时，True 的语义通过短序列测试确认。

测试应关注权重和状态，而不只比较一个最终 logits。最终 logits 可能因为初始化、dropout 或低精度差异而不同，但未来位置出现非零权重是明确的协议失败。

手算一个三 token 的例子，可以看清因果与填充掩码怎样组合。令所有未屏蔽分数都为 0，只有因果约束时，三行 softmax 权重依次为 $[1,0,0]$、 $[1/2,1/2,0]$、 $[1/3,1/3,1/3]$：越靠后的 query 能看到的历史 key 越多。若第三列是 padding，填充 keep mask 为 $[1,1,0]$，与因果掩码取逻辑与后，第三行变成 $[1/2,1/2,0]$。第三个 query 仍产生输出；它是否参与语言模型损失，要由 loss mask 决定。仅把 padding embedding 设为零或设置 `padding_idx`，都不会自动屏蔽第三列。

全 mask 行并非只有奇怪输入才会出现。假如左 padding 的两个位置均标为无效，而实现又要求第一个 query 只能看当前位置及以前，那么第一个有效 query 之前可能没有任何允许 key；若同时把 padding key 全部排除，softmax 行就没有合法元素。数据处理规则必须说清楚：是跳过无效 query、在输入端裁掉左 padding、使用模型约定的 sentinel，还是直接报错。不同选择会影响位置编号和 KV Cache，不能在 attention 函数里默默把全屏蔽行改成均匀分布。

接口适配时，先写一条长度为 3 的确定性序列，手算应该允许的格子，再调用目标函数。若把保留掩码直接交给期待屏蔽掩码的 API，程序通常不会报错，只会把允许项变成禁止项；最终 logits 可能依然有限，却已泄漏未来信息或丢弃历史证据。最小回归用例应检查实际权重为零的位置和行和，并把“布尔 True 的意义”与掩码形状一起写入接口说明。

文档问答与长文档训练还会遇到打包序列（packed sequence）：为了减少 padding，把多段互不相关的文本拼入同一条 token 序列。单纯的下三角因果掩码会允许后一个片段读取前一个片段；如果训练时要求片段彼此隔离，就必须加分段/块掩码（segment/block mask）。以两段长度分别为 2 和 1 的序列为例，第三个 token 按因果规则可以看到前两个；但如果它属于第二段，就只能访问自身和第二段允许的前缀。掩码不只是张量 shape，也体现了数据边界和训练目标的约定。

增量推理时，掩码的 key 轴包含缓存历史；query 长度、缓存长度、key 总长度和掩码形状必须一起核对。非方形因果对齐的具体例子已在 2.4.6 说明；这里要记住的是，形状能广播不代表可见位置符合生成协议。

padding 的 key mask 与 query 是否有效要分别表达。右 padding 序列 $[a,b,\text{pad}]$ 中，真实 query 可以屏蔽第三列；padding query 自己仍会对前两列计算输出，除非另有机制跳过它。训练时通常由 loss mask 排除 padding 目标，推理或下游 pooling 则还要避免把 padding hidden state 纳入汇总。把 key mask 扩成对称矩阵，或错误屏蔽整个 padding 行，都可能改变有效 token 的输出。

掩码形状不只由序列长度决定，也取决于任务。Encoder 输入通常允许双向读取；自回归训练不能读取未来目标；前缀语言模型（prefix-LM）可以让 prompt 按约定互看，而让生成部分保持因果可见。先画出允许读取的格子，再映射到张量 shape，可以避免把一种模型的下三角掩码当成所有 Transformer 的固定模板。

若 batch 内每条序列长度相同且没有无效位置，通常只需广播一份 causal mask；不要为每个样本复制完整矩阵。反之，若使用不同长度、prefix 目标或 packed segments，广播本身不会自动表达这些差异，需要把每条样本的边界纳入 mask。检查 mask 时同时观察其 dtype、device、广播形状和 True/False 语义，避免数据搬运或隐式转换掩盖问题。

现在，注意力计算的输入、权重、可见范围和输出已经连成一条路径：Q/K 决定怎样匹配，掩码规定允许读取哪些位置，权重再把 V 汇聚成新的上下文表示。多头输出合并后仍回到 `[B,T,D]`；下一部分会解释它怎样经残差、归一化和前馈层成为可堆叠的 Transformer block。

前两篇分别说明了输入怎样变成向量，以及一个位置怎样在可见性约束下读取其他位置。现在要把这些运算组成可重复堆叠的一层：注意力先让 token 之间交换信息，前馈网络再逐个位置变换通道；残差连接和归一化则规定这些变换怎样接回主干。

本节先说明两个子层各自做什么，再比较 Pre-LN 与 Post-LN 的数据路径，并用数值例子算一遍残差梯度和参数量。读完后，你应能沿 `[B,T,D]` 检查一个基础 Transformer block 的输入、子层和输出，也知道逐层检查张量形状和数值能证明什么、不能证明什么。接下来把 RoPE、RMSNorm 和 SwiGLU 等现代 decoder 常见组件放回这副骨架中。

```mermaid
flowchart LR
    A["hidden states [B,T,D]"] --> B["Pre-LN"]
    B --> C["Attention：跨位置读取"]
    C --> D["Residual 相加"]
    D --> E["Pre-LN"]
    E --> F["FFN：逐位置变换"]
    F --> G["Residual 相加"]
    G --> H["输出 [B,T,D]"]
```

## 2.5 Transformer 模块（block）：残差、归一化与逐 token 的非线性

### 2.5.1 Attention 与 FFN 的分工

注意力负责 token mixing（位置间的信息混合）：当前位置从其他位置读取信息。FFN 负责 channel mixing（单个位置内部的通道混合）：对每个位置的隐藏维度独立进行非线性变换。一个 block 的输入输出通常保持相同：

```math
X\in\mathbb{R}^{B\times T\times D}
\longrightarrow
Y\in\mathbb{R}^{B\times T\times D}
```

输入输出 shape 相同，才可以堆叠多个 block。若 attention 输出、FFN 输出或残差分支的维度不一致，应在模块边界立即报错，不要等到几十层之后才从 loss 异常倒推。

### 2.5.2 FFN 的数学形态

普通两层 FFN 可以写成：

```math
\mathrm{FFN}(X)=
\phi(XW_{1}+b_{1})W_{2}+b_{2}
```

若中间维度为 $D_{\mathrm{ff}}$，则：

```math
W_{1}\in\mathbb{R}^{D\times D_{\mathrm{ff}}},
\qquad
W_{2}\in\mathbb{R}^{D_{\mathrm{ff}}\times D}
```

每个 token 使用同一组 $W_{1},W_{2}$，但 token 之间不在 FFN 内直接交互。GELU、SiLU 或 SwiGLU 是不同的非线性和门控选择，不改变 FFN 作为逐位置变换的基本角色。

### 2.5.3 Pre-LN 与 Post-LN：归一化放在残差分支的哪里

Post-LN 的一种写法是：

```math
Y=\mathrm{LN}\left(X+\mathrm{Attn}(X)\right)
```

```math
Z=\mathrm{LN}\left(Y+\mathrm{FFN}(Y)\right)
```

Pre-LN 则是：

```math
Y=X+\mathrm{Attn}(\mathrm{LN}(X))
```

```math
Z=Y+\mathrm{FFN}(\mathrm{LN}(Y))
```

两者都保留残差，但归一化所在位置不同。Pre-LN 的残差主干显式保留输入 $X$，不必先经过归一化和子层变换；Xiong 等人的 mean-field 分析在其研究的架构中发现，Post-LN 初始化时靠近输出层的预期梯度较大，而 Pre-LN 梯度较平稳，并报告了特定训练设置下的实验结果，见[原论文](https://arxiv.org/abs/2002.04745v2)。这解释了 Pre-LN 为何成为常见选择，但不构成对所有深度、初始化和训练方案的无条件保证。比较两者时，应固定参数量、学习率和训练预算，并观察梯度范数、激活范围和验证损失。

### 2.5.4 LayerNorm、Dropout 与训练模式

本章使用层归一化（LayerNorm）的 `LayerNorm(D)` 配置，因此统计量沿每个 token 的最后一个隐藏维计算；PyTorch 2.15 文档将方差定义为有偏估计（`correction=0`），并说明训练和评估时都使用当前输入的统计量，见 [LayerNorm 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html)。对一个 token 向量 $x\in\mathbb{R}^{D}$：

```math
\mu=\frac{1}{D}\sum_{j=1}^{D}x_{j},\qquad
\sigma^2=\frac{1}{D}\sum_{j=1}^{D}(x_{j}-\mu)^2
```

```math
\mathrm{LN}(x)_{j}=
\gamma_{j}\frac{x_{j}-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_{j}
```

它不跨 batch 估计统计量，因此输入可以是 $[B,T,D]$，每个 token 的最后一维独立处理。Dropout（随机失活）在训练模式下随机置零并做尺度补偿，在评估模式下表现为恒等映射；这是 [PyTorch 2.15 Dropout 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html)描述的模块行为。检查 attention mask 或残差等价性时要调用 eval 或将 dropout 设为 0，否则随机性会污染对照。

### 2.5.5 一个 Pre-LN decoder block

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import math
import torch
from torch import nn

class FeedForward(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class BlockAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.0):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, keep_mask=None):
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = self.k_proj(x).view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(x).view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)
        if keep_mask is not None:
            scores = scores.masked_fill(
                ~keep_mask.to(dtype=torch.bool, device=x.device),
                torch.finfo(scores.dtype).min,
            )
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        out = weights @ v
        out = out.transpose(1, 2).contiguous()
        out = out.view(batch_size, seq_len, self.d_model)
        return self.out_proj(out), weights

class PreLNBlock(nn.Module):
    def __init__(self, d_model, num_heads, mlp_ratio=4, dropout=0.0):
        super().__init__()
        if d_model <= 0 or mlp_ratio <= 0:
            raise ValueError("d_model and mlp_ratio must be positive")
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = BlockAttention(d_model, num_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_model * mlp_ratio, dropout)

    def forward(self, x, keep_mask=None, return_weights=False):
        if keep_mask is None:
            raise ValueError("decoder block requires keep_mask; callers must include causal visibility")
        attn_out, weights = self.attn(self.ln1(x), keep_mask)
        x = x + attn_out
        ffn_out = self.ffn(self.ln2(x))
        x = x + ffn_out
        if return_weights:
            return x, weights
        return x

torch.manual_seed(42)
x = torch.randn(2, 5, 16)
mask = torch.tril(
    torch.ones(5, 5, dtype=torch.bool)
).view(1, 1, 5, 5)
block = PreLNBlock(16, 4, mlp_ratio=4, dropout=0.0)
block.eval()
y, weights = block(x, keep_mask=mask, return_weights=True)

assert y.shape == x.shape
assert weights.shape == (2, 4, 5, 5)
print("block_output_shape=", tuple(y.shape))
print("block_weights_shape=", tuple(weights.shape))
```
这个 block 尚未包含 RoPE、KV Cache 或 RMSNorm；组合新组件时要逐层替换，并保留这些 shape 断言。由于它用于 decoder，调用时必须传入因果 keep mask（并按需与 padding mask 组合）；省略 mask 会让未来位置可见，因此实现会明确报错。

### 2.5.6 残差连接的梯度路径

残差更新 $Y=X+F(X)$ 对输入的雅可比矩阵（Jacobian）为：

```math
\frac{\partial Y}{\partial X}
=I+\frac{\partial F(X)}{\partial X}
```

其中 $I$ 是恒等映射。即使子层的局部 Jacobian 在某些方向上很小，恒等项也提供了一条直接路径；这解释了残差为什么有助于深层优化，但不意味着任何残差网络都不会梯度消失或爆炸。初始化、归一化、学习率和激活仍然会影响第二项。

残差还让每个子层更像在当前表示上学习增量。若要研究某个子层是否真正贡献信息，可以比较完整 block 与只保留残差路径的消融，而不是只看某一层的激活均值。

### 2.5.7 参数量与计算量

标准 self-attention 的四个投影忽略 bias 约为：

```math
N_{\mathrm{attn}}\approx4D^2
```

普通 FFN 的主要参数量约为：

```math
N_{\mathrm{ffn}}\approx2D D_{\mathrm{ff}}
```

当 $D_{\mathrm{ff}}=4D$：

```math
N_{\mathrm{ffn}}\approx8D^2
```

因此一个标准 block 的主参数量约为：

```math
N_{\mathrm{block}}\approx12D^2
```

这只是估算，不包括 bias、norm、嵌入、输出头和门控变体。计算复杂度还要区分序列长度 $T$ 与 hidden size $D$：

```math
C_{\mathrm{attn}}\approx O(BT^2D)+O(BTD^2)
```

```math
C_{\mathrm{ffn}}\approx O(BTDD_{\mathrm{ff}})
```

长序列主要放大 $T^2$ 项；较大 hidden size 和 FFN 扩展比例则放大线性投影。显存瓶颈还受到是否物化 attention matrix、激活保存、KV Cache 和并行策略影响。

### 2.5.8 Block 的诊断顺序

当一个 block 的 loss、梯度或输出异常时，可以按数据路径检查：

1. 输入是否真的是 $[B,T,D]$；
2. q/k/v 拆头后是否为 $[B,H,T,d_{h}]$；
3. mask 是否能广播到 $[B,H,T,T]$；
4. 每个有效 query 是否至少有一个可见 key；
5. norm 是否沿最后一维工作；
6. residual 相加前两项 shape 是否相同；
7. 训练和评估模式是否符合当前测试；
8. 参数量是否与配置中的 $D,H,D_{\mathrm{ff}}$ 相符。

这套顺序先检查各层的输入输出约定，再看数值范围，最后才比较训练曲线。这样可以把“Transformer 不收敛”拆成几个能逐一排查的问题。

两个 token 的小例子能分清 block 内两类计算的职责。令 $x_{1}=[1,0]$、 $x_{2}=[0,1]$。逐位置 FFN 分别计算 $F(x_{1})$ 和 $F(x_{2})$：两行共用同一组参数，但第二行不会在 FFN 内直接读取第一行；交换两行输入，输出也只会交换顺序。Attention 则先按 Q/K 权重汇聚其他位置的 V，再把上下文表示送入 FFN。因此前者做 token 间的信息交换，后者做单个 token 内部的非线性变换。

残差的局部效果可用一维数值跟算。令某子层 $F(x)=0.2x$，输入 $x=2$，普通分支输出 0.4，残差结果为 $y=x+F(x)=2.4$；导数为 $dy/dx=1+0.2=1.2$，其中 1 来自恒等路径。若子层导数为 $-0.9$，残差后的导数是 0.1。恒等项提供直接的信号和梯度通路，却不保证梯度恒接近 1 或训练一定稳定；深层表现仍受归一化位置、初始化、学习率和分支尺度影响。

实际排错时，可以把症状映射到子层职责：

| 观察到的现象 | 优先检查 | 一个隔离检查 |
| --- | --- | --- |
| 改变可见上下文 token 后，目标位置表示不变 | attention 权重、mask、V 是否进入汇聚 | 固定权重和 V，只改变一个允许读取的位置 |
| 单独运行 FFN 时，一个位置的输出受其他位置影响 | 线性层或归一化是否误沿时间轴计算 | 交换两行输入，确认输出只随行交换 |
| block 输出 shape 正确但数值异常 | mask 是否有全屏蔽行、norm 轴、残差是否被覆盖 | 打印各子层输出范数并检查最后一维归一化 |
| 深层训练不稳定 | Pre-LN/Post-LN 路径、梯度和激活尺度 | 固定数据、参数量与更新预算，再比较验证曲线 |

注意力的主要交互发生在 $T$ 轴，FFN 的扩展与压缩发生在 $D$ 轴，残差相加要求两条分支回到同一 $[B,T,D]$。若归一化误沿时间维或 batch 维计算，shape 仍可能合法，但某个 token 的表示会受 padding 长度影响；因此还要用同一 token 配上不同 padding 情况，确认这种无关变化不会改写它的归一化结果。

到这里，基础 block 的输入输出和内部数据路径已经连起来。现代 decoder 会替换其中的位置编码、归一化和前馈层实现，但仍要遵守同一组张量形状和残差连接约定；接下来逐一检查这些替换怎样改变计算。

上一部分搭好了 block 骨架。这一部分看三个会改变具体计算、但不改变 `[B,T,D]` 外部接口的组件：旋转位置编码（RoPE）把位置信息写进 query-key 匹配，均方根归一化（RMSNorm）改变归一化方式，SwiGLU（一种以 SiLU 为门控激活的 GLU 前馈结构）改变前馈网络的计算路径。理解它们时，重点不是记住模型名称，而是看清每个组件替换了什么、引入了什么假设、怎样检查实现。

读完后，你应能手算一次 RoPE 旋转和 RMSNorm/SwiGLU 的小例子，检查增量解码时位置偏移量（position offset）是否与键值缓存（KV cache）长度一致，并把这些组件组合成一层可以逐步检查的 decoder block。局部数值和 shape 检查不能代替模型能力或长上下文效果评估。

```mermaid
flowchart LR
    A["hidden states [B,T,D]"] --> B["RMSNorm"]
    B --> C["Q/K/V 投影"]
    C --> D["RoPE 旋转 Q 与 K"]
    D --> E["受 mask 约束的 Attention"]
    E --> F["Residual 相加"]
    F --> G["RMSNorm → SwiGLU"]
    G --> H["Residual 相加"]
    H --> I["输出 [B,T,D]"]
```

## 2.6 旋转位置编码（RoPE）：把位置关系写进 Q、K 的几何变换

### 2.6.1 为什么 self-attention 需要位置机制

如果不加位置机制，自注意力只按 token 内容计算，不会知道它们的先后顺序。例如“猫追狗”和“狗追猫”包含同样的三个 token，只是顺序不同；没有位置信号时，注意力看到的集合与两两内容基本一致，置换输入只会置换输出，无法表达“谁在前、距离多远”。因果 mask 也只限制当前位置不能看未来，并不告诉模型两个可见位置相隔几步。

位置机制可以通过给隐藏状态加位置向量、在注意力分数上加相对位置偏置，或改变 Q/K 的表示来注入顺序。RoPE 属于后一种：它不把位置表直接加到隐藏状态上，而是按位置旋转每个注意力头的 Q、K，使点积带有相对位置相位；因此同一句话换一个起始偏移后，Q/K 的绝对角度变了，但模型仍能通过相对差学习“相邻/远处/前后”的关系。

### 2.6.2 二维旋转和偶奇维配对

对二维向量 $(x_{0},x_{1})$，角度为 $\theta$ 的旋转是：

```math
\begin{bmatrix}
x'_{0}\\
x'_{1}
\end{bmatrix}
=
\begin{bmatrix}
\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta
\end{bmatrix}
\begin{bmatrix}
x_{0}\\
x_{1}
\end{bmatrix}
```

即：

```math
x'_{0}=x_{0}\cos\theta-x_{1}\sin\theta,\qquad
x'_{1}=x_{0}\sin\theta+x_{1}\cos\theta
```

RoPE 把 head_dim 的维度按 $(0,1),(2,3),\ldots$ 两两分组。对位置 $p$ 和第 $i$ 个二维组，常见频率为：

```math
\omega_{i}=\mathrm{base}^{-\frac{2i}{d_{h}}},\qquad
\theta_{p,i}=p\omega_{i}
```

因此 cos/sin 缓存的形状是 $[T,d_{h}/2]$，应用到 q、k 后 shape 不变。

### 2.6.3 位置旋转如何产生相对距离

设 $R_{p}$ 是位置 $p$ 对每个二维平面施加的旋转，并用 $\mathbf{q}$、 $\mathbf{k}$ 表示 query 和 key 向量。旋转矩阵满足正交性和复合关系：

```math
R_{p}^\top R_{r}=R_{r-p}
```

于是：

```math
(R_{p} \mathbf{q})^\top(R_{r} \mathbf{k})
=\mathbf{q}^\top R_{p}^\top R_{r} \mathbf{k}
=\mathbf{q}^\top R_{r-p}\mathbf{k}
```

内积中出现了 $r-p$，也就是两个位置的相对距离；这一构造见 [RoFormer 原论文](https://arxiv.org/abs/2104.09864)。这个推导说明 RoPE 具有相对位置结构；它不等于证明模型在任意长度、任意任务上都会保持性能，训练长度和频率外推仍然需要实验。

这个推导还说明一个有用的局部不变量：若把参与比较的两个位置同时平移 $c$，旋转差仍然是 $r-p$：

```math
(R_{p+c}\mathbf{q})^{\top}(R_{r+c}\mathbf{k})=\mathbf{q}^{\top}R_{r-p}\mathbf{k}
```

例如比较位置 $(0,1)$ 与 $(4,5)$，两组位置差都为 1；对固定的 $\mathbf{q}$、 $\mathbf{k}$ 和同一组频率，它们产生相同的相对旋转项。这个关系可用于检查 RoPE offset：只给当前 query 加偏移、却没有让 cache key 保留原来的逻辑位置，会改变实际距离。它只说明固定向量的 RoPE 内积性质，不保证整个模型在改变 padding、mask、窗口边界或其他位置机制后保持输出不变。

### 2.6.4 cos/sin cache 与 offset

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch
from torch import nn

class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, max_seq_len=2048, base=10000.0):
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError("head_dim must be a positive even integer")
        if max_seq_len <= 0 or base <= 0:
            raise ValueError("max_seq_len and base must be positive")
        self.max_seq_len = max_seq_len
        pair_index = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = base ** (-pair_index / head_dim)
        positions = torch.arange(
            max_seq_len, dtype=torch.float32
        ).view(-1, 1)
        frequencies = positions * inv_freq.view(1, -1)
        self.register_buffer(
            "cos_cached",
            frequencies.cos(),
            persistent=False,
        )
        self.register_buffer(
            "sin_cached",
            frequencies.sin(),
            persistent=False,
        )

    def forward(self, seq_len, offset=0, device=None, dtype=None):
        if seq_len < 0 or offset < 0:
            raise ValueError("seq_len and offset must be non-negative")
        end = offset + seq_len
        if end > self.max_seq_len:
            raise ValueError("RoPE cache is too short")
        cos = self.cos_cached[offset:end]
        sin = self.sin_cached[offset:end]
        if device is not None:
            cos = cos.to(device=device)
            sin = sin.to(device=device)
        if dtype is not None:
            cos = cos.to(dtype=dtype)
            sin = sin.to(dtype=dtype)
        return cos, sin

rope = RotaryEmbedding(head_dim=8, max_seq_len=32)
cos, sin = rope(seq_len=6, offset=4, dtype=torch.float32)
print("cos_shape=", tuple(cos.shape))
print("sin_shape=", tuple(sin.shape))
```
register_buffer 让缓存随模块迁移到设备，但不把它们当作可训练 Parameter。persistent=False 表示它们不进入 state_dict；恢复模型时需要用同样配置重新构造。是否采用 persistent=False 是 checkpoint 设计选择，不能据此断言所有实现都一样。

### 2.6.5 应用到 q 和 k，不应用到 v

假设 q、k 形状为 $[B,H,T,d_{h}]$，cos、sin 为 $[T,d_{h}/2]$。先把缓存扩成 $[1,1,T,d_{h}/2]$，再对偶奇维旋转：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch

def apply_rope(x, cos, sin):
    if x.ndim != 4 or x.shape[-1] % 2 != 0:
        raise ValueError("x must have shape [B,H,T,D] with even D")
    if cos.shape != sin.shape or cos.ndim != 2:
        raise ValueError("cos and sin must share shape [T,D/2]")
    if (x.shape[-2], x.shape[-1] // 2) != tuple(cos.shape):
        raise ValueError("RoPE cache shape does not match x")
    even = x[..., 0::2]
    odd = x[..., 1::2]
    cos = cos.to(device=x.device, dtype=x.dtype).view(
        1, 1, cos.shape[0], cos.shape[1]
    )
    sin = sin.to(device=x.device, dtype=x.dtype).view(
        1, 1, sin.shape[0], sin.shape[1]
    )
    rotated_even = even * cos - odd * sin
    rotated_odd = even * sin + odd * cos
    output = torch.empty_like(x)
    output[..., 0::2] = rotated_even
    output[..., 1::2] = rotated_odd
    return output

q = torch.randn(2, 4, 6, 8)
cos = torch.ones(6, 4)
sin = torch.zeros(6, 4)
rotated = apply_rope(q, cos, sin)
assert torch.equal(rotated, q)
print("rotated_shape=", tuple(rotated.shape))
```
在 sin 为 0、cos 为 1 的特例下，输出应与输入完全相同；这是一个简单但有价值的实现测试。RoPE 作用在 q、k，是因为位置要改变 query-key 匹配；v 表示被汇聚的内容，通常不做同样的旋转。具体架构若旋转 v，必须以该架构的定义为准，不能把常见实现写成数学必然性。

### 2.6.6 把 RoPE 接入 attention

下面的示例把 `RotaryEmbedding` 和 `apply_rope` 的最小定义一并放入围栏，可以单独运行。生产实现还应根据目标模型的旋转布局、缓存策略和 dtype 约定补充更严格的接口检查。

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import math
import torch
from torch import nn

class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, max_seq_len=2048, base=10000.0):
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError("head_dim must be a positive even integer")
        if max_seq_len <= 0 or base <= 0:
            raise ValueError("max_seq_len and base must be positive")
        self.max_seq_len = max_seq_len
        pair_index = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = base ** (-pair_index / head_dim)
        positions = torch.arange(
            max_seq_len,
            dtype=torch.float32,
        ).view(-1, 1)
        frequencies = positions * inv_freq.view(1, -1)
        self.register_buffer(
            "cos_cached",
            frequencies.cos(),
            persistent=False,
        )
        self.register_buffer(
            "sin_cached",
            frequencies.sin(),
            persistent=False,
        )

    def forward(self, seq_len, offset=0, device=None, dtype=None):
        if seq_len < 0 or offset < 0:
            raise ValueError("seq_len and offset must be non-negative")
        end = offset + seq_len
        if end > self.max_seq_len:
            raise ValueError("RoPE cache is too short")
        cos = self.cos_cached[offset:end]
        sin = self.sin_cached[offset:end]
        if device is not None:
            cos = cos.to(device=device)
            sin = sin.to(device=device)
        if dtype is not None:
            cos = cos.to(dtype=dtype)
            sin = sin.to(dtype=dtype)
        return cos, sin

def apply_rope(x, cos, sin):
    if x.ndim != 4 or x.shape[-1] % 2 != 0:
        raise ValueError("x must have shape [B,H,T,D] with even D")
    if cos.shape != sin.shape or cos.ndim != 2:
        raise ValueError("cos and sin must share shape [T,D/2]")
    if (x.shape[-2], x.shape[-1] // 2) != tuple(cos.shape):
        raise ValueError("RoPE cache shape does not match x")
    even = x[..., 0::2]
    odd = x[..., 1::2]
    cos = cos.to(device=x.device, dtype=x.dtype).view(
        1, 1, cos.shape[0], cos.shape[1]
    )
    sin = sin.to(device=x.device, dtype=x.dtype).view(
        1, 1, sin.shape[0], sin.shape[1]
    )
    output = torch.empty_like(x)
    output[..., 0::2] = even * cos - odd * sin
    output[..., 1::2] = even * sin + odd * cos
    return output

class RoPEAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len=2048):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len)

    def forward(self, x, keep_mask=None, position_offset=0):
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x).view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = self.k_proj(x).view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(x).view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)

        cos, sin = self.rope(
            seq_len,
            offset=position_offset,
            device=x.device,
            dtype=q.dtype,
        )
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)
        if keep_mask is not None:
            scores = scores.masked_fill(
                ~keep_mask.to(device=x.device, dtype=torch.bool),
                torch.finfo(scores.dtype).min,
            )
        weights = torch.softmax(scores, dim=-1)
        output = weights @ v
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_len, self.d_model)
        return self.out_proj(output), weights

torch.manual_seed(42)
x = torch.randn(2, 6, 32)
mask = torch.tril(
    torch.ones(6, 6, dtype=torch.bool)
).view(1, 1, 6, 6)
attention = RoPEAttention(32, 4, max_seq_len=64)
output, weights = attention(x, keep_mask=mask)

assert output.shape == x.shape
assert weights.shape == (2, 4, 6, 6)
print("output_shape=", tuple(output.shape))
print("weights_shape=", tuple(weights.shape))
```
增量推理时，若 KV Cache 已包含 past_len 个位置，新 q/k 的 position_offset 应从 past_len 开始。offset 只改变 cos/sin 的切片，不改变 q/k 的局部 shape；同时 attention mask 的 key length 也要与“历史缓存加新 token”的长度一致。只给 RoPE 传 offset、却仍用长度为 1 的局部 mask，是另一个独立的 shape 错误。

### 2.6.7 位置布局和工程边界

实现前先确认维度怎样配对。有的代码把偶数维和奇数维组成一对，有的先取前半维和后半维；两种都能表示二维旋转，但索引顺序、cos/sin 缓存和旋转函数必须使用同一种布局。布局不匹配时，shape 仍可能完全正确，算出的相位却对应错了通道。

前面的相对位置结论可以用一个二维小例子复核。令 $q=k=[1,0]$，toy 频率取 1，位置 0 的角度为 0，位置 1 的角度取 $\pi/3$。位置 1 的 key 旋转为 $[1/2,\sqrt3/2]$，与位置 0 的 query 点积是 $1/2$；若两者处在同一位置，点积为 1。角度只是方便手算的假设，不是任何模型的真实频率。实际 head 会组合多个频率，score 还要经过投影并除以 $\sqrt{d_{h}}$。

增量解码要同时更新位置、缓存和 mask。假设已有 3 个 cache token，现在追加 2 个 token，它们通常使用 position id 3、4；query 长度为 2，key 长度为 5，所以 score 的末两维是 $[2,5]$。若新 token 的 RoPE 位置仍从 0、1 开始，shape 不会报错，但它们会被当成历史开头；若 mask 仍只有 2 列，也没有覆盖缓存中的 3 个 key。调试时同时记录 query 绝对位置、cache 长度、key 总长和 mask shape。

RoPE 具有相对位置的代数性质，不等于模型具备任意长度的上下文能力。增加 cos/sin 缓存长度只能避免位置索引越界；RoPE scaling 会改变频率或位置映射，不同方法和版本不能只凭名称互换。是否能从训练长度外推，还取决于训练分布、相位变化、精度和具体检索任务。评估应固定模型 revision 与配置，按距离区间设置长距离目标和干扰项，而不是只检查更长位置 id 能通过代码。

不同频率覆盖不同距离尺度：高频维度随位置变化更快，低频维度变化更慢。短序列可能暴露不出偏移错误；可以用位置差 1、8、64 的合成向量检查相位和 q·k 的变化，但这只验证实现公式，不能替代长文档检索质量评估。RoPE cache 若不写入 checkpoint，恢复时也必须用相同的 `head_dim`、`base`、频率缩放配置和最大位置重建；保存模型 revision 与这些配置，比单独保存一张 cos/sin 表更能说明模型身份。

批量解码还要分清物理 cache slot 与逻辑位置。若长度分别为 3 和 5 的 prompt 左侧补齐到 5 列，短样本的两个 pad slot 是否占用 cache 位置、有效 token 从哪个 position id 开始，取决于模型和 runtime 的协议。测试应覆盖不同长度、左右 padding 和追加 token，并同时打印物理 slot 与逻辑位置；传错位置通常不会报 shape 错，只会让 Q/K 以错误相位相乘。

## 2.7 均方根归一化（RMSNorm）与 SwiGLU：现代 decoder block 的两个改造

### 2.7.1 LayerNorm 和 RMSNorm 的数学差异

上一部分已经定义了层归一化（LayerNorm）：它先减去均值，再按标准差缩放。均方根归一化（RMSNorm）不做中心化，只计算 root mean square（均方根）；这一设计及其动机见 [RMSNorm 原论文](https://arxiv.org/abs/1910.07467)：

```math
r(x)=\sqrt{\frac{1}{D}\sum_{j=1}^{D}x_{j}^2+\epsilon}
```

```math
\mathrm{RMSNorm}(x)_{j}=
w_{j}\frac{x_{j}}{r(x)}
```

因此 LayerNorm 有 scale 和 bias 两组参数，RMSNorm 的常见实现只有一个 scale $w$。RMSNorm 的“更简单”不等价于“所有任务都更好”；它改变了归一化的对称性和数值路径，架构选择应通过训练稳定性、质量和吞吐实验判断。

取一个可复算的向量 $x=[1,3]$，令 LayerNorm 的 scale 为 1、bias 为 0，并暂时忽略很小的 epsilon。它先减去均值 2，再除以标准差 1，得到 $[-1,1]$。RMSNorm 的均方根是 $\sqrt{(1^2+3^2)/2}=\sqrt5\approx2.236$，输出约为 $[0.447,1.342]$。两者都控制尺度，但只有 LayerNorm 在这一步把均值移到 0；看到 RMSNorm 输出均值不为 0，不足以判定实现有错。

### 2.7.2 低精度下的实现

归一化的平方、求均值和开方容易受到低精度舍入影响。常见工程实现先用 FP32 计算平方均值，再把结果转换回输入 dtype：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch
from torch import nn

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        if d_model <= 0 or eps <= 0:
            raise ValueError("d_model and eps must be positive")
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        input_dtype = x.dtype
        x_float = x.float()
        mean_square = x_float.pow(2).mean(dim=-1, keepdim=True)
        normalized = x_float * torch.rsqrt(mean_square + self.eps)
        normalized = normalized.to(dtype=input_dtype)
        return normalized * self.weight.to(dtype=input_dtype)

torch.manual_seed(42)
x = torch.randn(2, 3, 8)
norm = RMSNorm(8)
y = norm(x)
rms = torch.sqrt(y[0, 0].pow(2).mean())
print("output_shape=", tuple(y.shape))
print("first_token_rms=", round(rms.item(), 5))
```
如果 weight 初始为 1 且 eps 很小，输出 token 的 RMS 会接近 1；它不保证 token 的均值接近 0，这正是它与 LayerNorm 的一个可观察差别。

epsilon 让接近零的向量也有有限分母。以 $x=[0,0]$、 $\epsilon=10^{-6}$ 为例，分母是 $10^{-3}$，输出仍为有限的零向量。低精度实现常把平方、均值和开方提升到 FP32，再把激活转回原 dtype；这能改善归约数值，但具体误差和速度仍取决于实现与硬件。比较两个实现时，应固定输入、检查有限值和误差，也记录输出 dtype。

### 2.7.3 SwiGLU 的门控结构

普通 FFN 是一条激活路径：

```math
Y=W_{2}\phi(XW_{1}+b_{1})+b_{2}
```

SwiGLU 使用两条上投影分支；门控线性单元（gated linear unit，GLU）变体在 Transformer 前馈层中的形式与实验背景见 [Shazeer 的原论文](https://arxiv.org/abs/2002.05202)：

```math
G=\mathrm{SiLU}(XW_{g}),\qquad
U=XW_{u}
```

再逐元素门控并下投影：

```math
Y=(G\odot U)W_{d}
```

其中 SiLU（也称 Swish）是 sigmoid-weighted linear unit，按元素定义为：

```math
\mathrm{SiLU}(z)=z\sigma(z)
```

$G$ 可以理解为门控信号， $U$ 是候选特征；这个解释帮助理解计算图，但不应把每个通道的数值直接解释成离散“开关”。门控是连续乘法，梯度也会同时经过两条路径。

一个标量例子可以看出它为何不是开关。令 $x=1$，gate、up、down 三个投影的权重依次为 1、2、1，则 $\mathrm{SiLU}(1)\approx0.731$，up 分支为 2，输出约为 $0.731\times2=1.462$。当 $x=-1$ 时， $\mathrm{SiLU}(-1)\approx-0.269$，up 分支为 $-2$，乘积约为 0.538。负输入没有被直接清零；这是连续门控带来的非线性。

### 2.7.4 参数量为什么常用约 $8D/3$

普通 $4D$ FFN 的两层线性参数量忽略 bias 为：

```math
N_{\mathrm{FFN}}\approx D(4D)+(4D)D=8D^2
```

SwiGLU 有 gate、up、down 三个矩阵，若中间维度为 $H_{\mathrm{ff}}$：

```math
N_{\mathrm{SwiGLU}}\approx DH_{\mathrm{ff}}+DH_{\mathrm{ff}}+H_{\mathrm{ff}}D
=3DH_{\mathrm{ff}}
```

令两者近似相等：

```math
3DH_{\mathrm{ff}}\approx8D^2
\quad\Longrightarrow\quad
H_{\mathrm{ff}}\approx\frac{8D}{3}
```

真实配置还会把 $H_{\mathrm{ff}}$ 向硬件友好的倍数取整，也可能加入 bias、张量并行切分或不同的扩展比例。这个公式用于估算参数量，不是规定所有 LLM 必须使用同一个 hidden dimension。

取 $D=12$ 作一次数值核对：普通 FFN 的中间维为 $4D=48$，两矩阵共有 $12\cdot48+48\cdot12=1152$ 个权重；SwiGLU 若取 $H_{\mathrm{ff}}=8D/3=32$，三个矩阵也共有 $3\cdot12\cdot32=1152$ 个权重。实际实现若把 32 向上取整到硬件要求的倍数，应按取整后的维度重算。参数相近不代表中间激活、计算量或速度相同。

### 2.7.5 SwiGLU 实现

> 代码状态：静态审阅，未运行（2026-11-16）

```python
import torch
import torch.nn.functional as F
from torch import nn

class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout=0.0):
        super().__init__()
        if d_model <= 0 or hidden_dim <= 0:
            raise ValueError("d_model and hidden_dim must be positive")
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        value = self.up_proj(x)
        return self.dropout(self.down_proj(gate * value))

def swiglu_hidden_dim(d_model, multiple_of=256):
    if d_model <= 0 or multiple_of <= 0:
        raise ValueError("d_model and multiple_of must be positive")
    raw = (8 * d_model + 2) // 3
    return multiple_of * ((raw + multiple_of - 1) // multiple_of)

torch.manual_seed(42)
x = torch.randn(2, 5, 12)
hidden_dim = swiglu_hidden_dim(12, multiple_of=8)
mlp = SwiGLU(12, hidden_dim)
y = mlp(x)

print("hidden_dim=", hidden_dim)
print("output_shape=", tuple(y.shape))
print("parameter_count=", sum(p.numel() for p in mlp.parameters()))
```
输入输出都保持 $[B,T,D]$。当 $D=12$、multiple_of=8 时，向上取整后的 hidden_dim 是 32；不带 bias 的参数量是 $3\times12\times32=1152$。

这里只算了参数，还没有算 gate/up 中间激活和临时 buffer。训练时这些值可能需要为反向传播保留；推理时较宽的 FFN 也可能成为矩阵计算热点。应在相同 batch、dtype 和序列长度下查看实际 profile，再判断该优化 FFN、attention kernel 还是激活存储，不能只凭参数量猜瓶颈。

### 2.7.6 现代 decoder block 的组合

Pre-RMSNorm、RoPE attention、SwiGLU 和 residual 可以写成：

```math
Y=X+\mathrm{Attn}(\mathrm{RMSNorm}(X))
```

```math
Z=Y+\mathrm{SwiGLU}(\mathrm{RMSNorm}(Y))
```

下面组合前面三个组件，结构可在 [LLaMA 论文](https://arxiv.org/abs/2302.13971)中找到公开实例。为便于读者复制核对，围栏中包含这四个组件的最小实现；它们沿用前文已经解释过的公式，但示例不依赖前文代码块的执行状态。本例将 dropout 仅用于 SwiGLU 输出，不包含 attention dropout，也不是完整的训练配置：

> 代码状态：静态审阅，未运行（2026-11-16）

```python
import math
import torch
import torch.nn.functional as F
from torch import nn

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        if d_model <= 0 or eps <= 0:
            raise ValueError("d_model and eps must be positive")
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        x_float = x.float()
        mean_square = x_float.pow(2).mean(dim=-1, keepdim=True)
        normalized = x_float * torch.rsqrt(mean_square + self.eps)
        return normalized.to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)

class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, max_seq_len=2048, base=10000.0):
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError("head_dim must be a positive even integer")
        if max_seq_len <= 0 or base <= 0:
            raise ValueError("max_seq_len and base must be positive")
        self.max_seq_len = max_seq_len
        pair_index = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = base ** (-pair_index / head_dim)
        positions = torch.arange(max_seq_len, dtype=torch.float32).view(-1, 1)
        frequencies = positions * inv_freq.view(1, -1)
        self.register_buffer("cos_cached", frequencies.cos(), persistent=False)
        self.register_buffer("sin_cached", frequencies.sin(), persistent=False)

    def forward(self, seq_len, offset=0, device=None, dtype=None):
        end = offset + seq_len
        if seq_len < 0 or offset < 0 or end > self.max_seq_len:
            raise ValueError("RoPE position range is invalid")
        cos = self.cos_cached[offset:end]
        sin = self.sin_cached[offset:end]
        if device is not None:
            cos, sin = cos.to(device=device), sin.to(device=device)
        if dtype is not None:
            cos, sin = cos.to(dtype=dtype), sin.to(dtype=dtype)
        return cos, sin

def apply_rope(x, cos, sin):
    if x.ndim != 4 or x.shape[-1] % 2 != 0:
        raise ValueError("x must have shape [B,H,T,D] with even D")
    if tuple(cos.shape) != (x.shape[-2], x.shape[-1] // 2):
        raise ValueError("RoPE cache shape does not match x")
    even, odd = x[..., 0::2], x[..., 1::2]
    cos = cos.to(device=x.device, dtype=x.dtype).view(1, 1, *cos.shape)
    sin = sin.to(device=x.device, dtype=x.dtype).view(1, 1, *sin.shape)
    output = torch.empty_like(x)
    output[..., 0::2] = even * cos - odd * sin
    output[..., 1::2] = even * sin + odd * cos
    return output

class RoPEAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len=2048):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len)

    def forward(self, x, keep_mask=None, position_offset=0):
        batch_size, seq_len, _ = x.shape
        def split_heads(values):
            return values.view(
                batch_size, seq_len, self.num_heads, self.head_dim
            ).transpose(1, 2)

        q = split_heads(self.q_proj(x))
        k = split_heads(self.k_proj(x))
        v = split_heads(self.v_proj(x))
        cos, sin = self.rope(
            seq_len,
            offset=position_offset,
            device=x.device,
            dtype=q.dtype,
        )
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if keep_mask is not None:
            scores = scores.masked_fill(
                ~keep_mask.to(device=x.device, dtype=torch.bool),
                torch.finfo(scores.dtype).min,
            )
        weights = torch.softmax(scores, dim=-1)
        output = (weights @ v).transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_len, self.d_model)
        return self.out_proj(output), weights

class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout=0.0):
        super().__init__()
        if d_model <= 0 or hidden_dim <= 0:
            raise ValueError("d_model and hidden_dim must be positive")
        self.gate_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.up_proj = nn.Linear(d_model, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        value = self.up_proj(x)
        return self.dropout(self.down_proj(gate * value))

def swiglu_hidden_dim(d_model, multiple_of=256):
    if d_model <= 0 or multiple_of <= 0:
        raise ValueError("d_model and multiple_of must be positive")
    raw = (8 * d_model + 2) // 3
    return multiple_of * ((raw + multiple_of - 1) // multiple_of)

class ModernDecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len=2048, dropout=0.0):
        super().__init__()
        hidden_dim = swiglu_hidden_dim(d_model, multiple_of=8)
        self.attn_norm = RMSNorm(d_model)
        self.attn = RoPEAttention(
            d_model=d_model,
            num_heads=num_heads,
            max_seq_len=max_seq_len,
        )
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden_dim, dropout=dropout)
        self.hidden_dim = hidden_dim

    def forward(self, x, keep_mask=None, position_offset=0):
        if keep_mask is None:
            raise ValueError("decoder block requires keep_mask; callers must include causal visibility")
        attn_out, weights = self.attn(
            self.attn_norm(x),
            keep_mask=keep_mask,
            position_offset=position_offset,
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, weights

torch.manual_seed(7)
x = torch.randn(2, 8, 48)
mask = torch.tril(
    torch.ones(8, 8, dtype=torch.bool)
).view(1, 1, 8, 8)
block = ModernDecoderBlock(48, 6, max_seq_len=64)
block.eval()
y, weights = block(x, keep_mask=mask)

assert y.shape == x.shape
assert weights.shape == (2, 6, 8, 8)
print("block_shape=", tuple(y.shape))
print("weights_shape=", tuple(weights.shape))
print("ffn_hidden_dim=", block.hidden_dim)
```
这个 block 仍然缺少完整模型的 token embedding、输出头、KV Cache 和训练 loss；它是结构实验，不应被称为一个可直接部署的语言模型。

### 2.7.7 组件级证据和整机级结论

到这里可以区分三种结论：

- 形状结论：输入 $[B,T,D]$ 是否能经过各模块并返回同形状输出；
- 数值结论：mask 后未来权重是否为零、RMSNorm 的尺度是否有限、两种实现是否在误差内一致；
- 能力结论：模型是否在真实语言任务上提升，需要训练集、验证集、长上下文和生成质量实验。

前两种可以用本章的小测试验证，第三种不能由某个 toy forward 得出。把 shape 断言通过写成“Transformer 已经理解语言”，是把证据等级偷换了。

### 2.7.8 一条完整的 shape 路径

对现代 decoder block，可以沿下面的路径追踪：

```text
input_ids                 [B,T]
token embedding           [B,T,D]
q/k/v projection          [B,T,D]
split heads               [B,H,T,d_h]
RoPE on q/k               [B,H,T,d_h]
attention scores          [B,H,T,T]
attention output          [B,H,T,d_h]
merge heads               [B,T,D]
RMSNorm + residual        [B,T,D]
SwiGLU hidden             [B,T,H_ff]
SwiGLU output             [B,T,D]
```

这份形状记录应与代码中的每次 view、transpose、矩阵乘法和残差相加对应。遇到 shape error 时，沿这条路径逐步定位，通常比直接修改 reshape 参数更可靠。

### 2.7.9 组件回归实验的最小集合

一个小型 Transformer 组件库至少应保留以下回归测试：

1. embedding 输入为 long，输出为浮点且形状为 $[B,T,D]$；
2. padding_idx 行在无额外正则的测试中梯度为零；
3. sinusoidal 位置 0 的偶数维为 0、奇数维为 1；
4. attention 权重沿 key 维归一化；
5. causal mask 的未来权重为零；
6. MHA 拆头后再合并能恢复形状；
7. RoPE 的单位旋转与输入相同；
8. RoPE offset 取到 cache 的对应切片；
9. RMSNorm 输出尺度有限，且不被误判为零均值；
10. SwiGLU 输出形状与输入相同；
11. block 的 residual 输出仍为 $[B,T,D]$；
12. CPU、目标 GPU 和目标 dtype 的数值差异在预设容差内。

这些测试不能替代训练和评估，但能为后续实现 KV Cache、GQA、FlashAttention 和量化提供稳定的局部基线。

上面的手算分别检查归一化定义、零值边界、门控关系和参数预算。它们能帮助定位组件实现中的错误，但只提供局部数值证据；整层是否有效，还要在下一章的小 GPT 训练中结合 loss、固定生成样例和验证集判断。

---

## 本章面试题

**Q1：token id 为什么不能直接当有序数值特征？Embedding 做了什么？**
回答要点：token id 是词表索引，大小顺序没有语义；直接当连续数值会让模型误解相近 id 相似。Embedding 是一个可训练查找表，把每个 id 映射成 d 维向量，等价于 one-hot 乘矩阵；不同 token 的向量通过学习得到，不需要人工定义语义距离。

**Q2：token embedding 为什么常与输出头权重共享？有什么条件？**
回答要点：输出 logits 可写成 h 与 embedding 矩阵的转置相乘，共享可减少参数量、让输入表示和输出分布一致，并缓解小词表/小模型训练。要求隐藏维度与词表 embedding 对齐，且对 padding/特殊 token 的梯度处理合理；大模型也常用不共享的 LM head 或不同缩放，需按模型配置和实验决定。

**Q3：padding_idx 做了哪些事？padding token 的 embedding 还会被更新吗？**
回答要点：padding_idx 指定 pad token，其 embedding 行通常保持零（初始化零且梯度被屏蔽/不更新），避免 pad 学习语义；但 input_ids 中的 pad 仍会参与位置/注意力计算，必须用 attention mask 屏蔽，且 labels 中设为 ignore_index(-100) 不参与 loss。三个字段/掩码要同步，错一个就可能学到 pad 或泄漏标签。

**Q4：位置表示为什么必不可少？learned positional embedding 和 sinusoidal encoding 有什么区别？**
回答要点：自注意力本身对 token 顺序置换等变，没有位置就无法区分“AB”和“BA”。learned positional embedding 是可训练位置表，简单但受训练最大长度限制；sinusoidal 用固定 sin/cos 函数按位置和维度生成，可泛化到未见长度但在某些任务/现代模型里表现不同；RoPE 则改变 Q/K 表示，详见下一部分。

**Q5：左 padding 与右 padding 对位置编号/增量解码有什么影响？**
回答要点：右 padding 通常让真实 token 从位置 0 开始，生成时在末尾追加；左 padding 若按物理列数编号，真实 token 的位置会依赖 batch 中填充长度，导致同一输入在不同 batch 下位置不同，生成/位置偏置会变化。应跳过 pad 用真实位置计数（attention mask 配合 position ids），或使用右 padding/打包序列并保持训练推理一致。

**Q6：如何逐项核对从 input_ids 到 hidden state 的 shape 和数值？**
回答要点：输入 ids 形状 [B,T]，embedding 后 [B,T,D]，加位置向量仍 [B,T,D]；检查 dtype/device、mask 形状能否广播到 [B,1,1,T] 或 [B,1,T,T]，padding 位置是否被屏蔽、位置编号是否连续、特殊 token/EOS 是否正确、embedding scaling（如 √D）是否与模型一致。最后用一个小 batch 打印各步 shape 并检查 pad 不影响有效位置输出。 ## 继续阅读与资料边界 Token embedding 和位置表示的结构可以对照 [Transformer 原论文](https://arxiv.org/abs/1706.03762)；`padding_idx` 等接口行为按 [PyTorch 2.15 Embedding 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Embedding.html)核对。论文描述的是结构与方法，PyTorch 文档描述的是指定版本的 API；二者都不说明任意 tokenizer、checkpoint 或 serving runtime 的位置和 padding 约定。

**Q7：Q、K、V 分别扮演什么角色？为什么自注意力里它们都来自同一输入仍需要三套投影？**
回答要点：Query 表示当前 token 想找什么信息，Key 表示各历史位置提供的匹配特征，Value 是实际聚合的内容；同一输入经三套不同线性投影得到不同子空间，使“匹配关系”和“被读取内容”可分别学习。用同一投影会让匹配与内容强绑定、表达受限；cross-attention 中 Q 来自解码端、K/V 来自编码端。

**Q8：缩放点积注意力为什么除以 sqrt(d_k)？softmax 前还应做哪些标准处理？**
回答要点：若 q/k 各维独立方差约 1，点积方差约 d_k，std≈sqrt(d_k)；不缩放会使 logits 过大、softmax 饱和、梯度变小，除以 sqrt(d_k) 使尺度稳定。mask 必须在 softmax 前施加（把不可见位置 logit 置 -inf 或加一个足够小的 bias），并检查全 mask 行/数值稳定、dtype 和 upper-triangular 因果 mask 的广播方向。

**Q9：mask 为什么不能在该在 softmax 前施加的时候放到 softmax 后？**
回答要点：softmax 会对所有位置归一化；如果先 softmax 再把不可见位置置零，剩余可见位置的权重和为 1 但分母包含了未来/填充位置，权重被错误缩小；重归一化还会引入额外偏差。正确做法是 softmax 前把不可见 logit 设为 -inf（或很大的负值），并确保全 mask 行被单独处理，避免 NaN。

**Q10：多头注意力怎样改变张量形状？为什么最后要拼接并投影？**
回答要点：输入 [B,T,D] 经 Q/K/V 投影后 reshape 为 [B,H,T,d_h]（D=H*d_h），每个头独立做 attention 得 [B,H,T,d_h]；拼接头得到 [B,T,D]，再过输出投影 W_O 混合各头信息。不同头学习不同关系（位置/语法/复制等），拼接+投影让各头结果组合；注意 head 顺序和 reshape/transpose/contiguous 不能写错。

**Q11：因果 mask、padding mask、keep mask 和 additive mask 的语义如何区分？**
回答要点：因果 mask 屏蔽未来位置；padding mask 屏蔽 batch 填充位（通常形状 [B,1,1,T] 或 [B,T]）；不同库/接口用布尔 true=保留还是 true=屏蔽不一致（SDPA 的 attn_mask 还有布尔/浮点、causal 参数）。additive mask 通常 0 表示保留、-inf 表示屏蔽。实现要统一语义并用小矩阵测试，不能把 True 当保留/屏蔽混用。

**Q12：全 mask 行为什么危险？如何写 mask 的局部测试矩阵？**
回答要点：若某个 query 的所有 key 都被屏蔽，softmax 的 -inf 会得到 NaN/除以零；可能由 padding 长度/裁剪/上三角和 padding 叠加造成。测试应覆盖：无 mask、纯 causal、纯 padding、左/右 padding、单 token、全 pad 样本、因果+padding 组合、全 mask 行的显式异常；检查输出 shape、被屏蔽位置权重为 0、可见位置权重和为 1、反向梯度有限。 ## 继续阅读与资料边界 Scaled dot-product attention 与 multi-head attention 的原始定义见 [Transformer 论文](https://arxiv.org/abs/1706.03762)。布尔 mask、dropout 参数和后端选择边界按 [PyTorch 2.15 SDPA 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)核对；`nn.MultiheadAttention` 的输入输出与 mask 语义见 [PyTorch 2.15 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.MultiheadAttention.html)。这些来源描述接口和公式，不证明目标硬件实际使用了哪种 kernel，也不提供任务质量或速度结论。

**Q13：Transformer block 中 attention 与 FFN 的分工是什么？为什么需要残差和归一化？**
回答要点：Attention 负责跨 token 路由/混合上下文信息，FFN 对每个位置独立做非线性特征变换；残差提供恒等梯度/信息通路，使深层可训练；LayerNorm/RMSNorm 控制激活尺度，稳定优化。Pre-LN 把 norm 放在子层输入前，残差主干更直接；要沿 shape 和梯度路径理解，而不是只背组件名。

**Q14：Pre-LN 与 Post-LN 有什么区别？为什么现代 decoder 常用 Pre-LN？**
回答要点：Post-LN：x_{l+1}=Norm(x_l+F(x_l))，归一化在残差相加之后；Pre-LN：x_{l+1}=x_l+F(Norm(x_l))。Pre-LN 保留恒等残差路径，深层梯度更好回传，但主干方差可能累积，常需 final norm/残差缩放；Post-LN 在深层/大学习率下更敏感。具体模型可能混合，面试要能写出公式和梯度路径。

**Q15：LayerNorm 和 RMSNorm 的数学差异是什么？低精度实现要注意什么？**
回答要点：LayerNorm 对每个 token 的 hidden 维去均值、除以标准差并 affine；RMSNorm 不去均值，只除以均方根，通常无 bias、计算更省。低精度下要算均值/平方和在合适精度，注意 epsilon 位置、除法/开方数值稳定、dtype 转换和 kernel 行为；两者在数值上不等价，换 norm 要做回归测试。

**Q16：RoPE 怎样把位置写进 Q/K？cos/sin cache 与 offset 在生成时怎样用？**
回答要点：把 Q/K 的偶奇维度配对视为二维向量，按位置 m 旋转角度 m·θ_i；带相对位置性质（q_m^T k_n 依赖 m-n）。推理时按当前位置取 cos/sin，或预计算 cache 并按 offset 索引；KV Cache 中历史 K 已带位置旋转，新 token 的 query 用当前位置旋转，offset 错位会让缓存注意力算错；RoPE 只作用于 Q/K，不作用于 V。

**Q17：SwiGLU 的结构和 8D/3 的参数量来源是什么？**
回答要点：SwiGLU 用 gate 投影和 up 投影相乘再经 down 投影：FFN(x)=W_down(SiLU(W_gate x) ⊙ W_up x)，比普通两矩阵 FFN 多一个投影；为匹配普通 d_ff≈4D 的参数量，把中间宽度取约 8D/3（并做整除对齐）。它提升表达/门控能力，但中间激活和计算更多，需固定参数量/预算比较，不能只换结构就说更强。

**Q18：为什么现代 decoder 组件要按完整 shape 路径做审计？最小回归测试应包含什么？**
回答要点：每层 shape/位置/RoPE offset/mask/dtype 都可能在某处错位而代码仍运行；审计应从 token id/position→embedding→Q/K/V→attention→残差/norm→FFN→logits 逐步打印/断言形状，并测试：单 token/小序列、因果 mask 下未来不影响当前、padding 不影响有效输出、KV cache 解码与全序列前向结果一致、RoPE/权重共享/初始化、dtype/设备一致，以及简单数值手算对照。 ## 继续阅读与资料边界 - Transformer 原论文：[Attention Is All You Need](https://arxiv.org/abs/1706.03762)，用于原始 block、residual、LayerNorm、逐位置 FFN 和 sinusoidal encoding 的结构定义。 - [RoFormer](https://arxiv.org/abs/2104.09864)，用于 RoPE 的旋转构造和相对位置推导。 - [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)，用于 RMSNorm 的定义。 - [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)，用于 GLU/SwiGLU 前馈结构及论文实验背景。 - [LLaMA 论文](https://arxiv.org/abs/2302.13971)，用于公开模型中 RMSNorm、RoPE 与 SwiGLU 组合的例子。 - PyTorch 2.15 的 [LayerNorm](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html) 与 [Dropout](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html) 文档，用于核对归一化轴、方差口径和训练/评估模式行为。 论文结果受其数据、模型和训练条件约束；本篇的手算和代码用于解释局部机制，不能替代真实模型上的训练、长上下文评估或硬件 profile。

---

## 延伸阅读与证据边界

Token embedding 和位置表示的结构可以对照 [Transformer 原论文](https://arxiv.org/abs/1706.03762)；`padding_idx` 等接口行为按 [PyTorch 2.15 Embedding 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Embedding.html)核对。论文描述的是结构与方法，PyTorch 文档描述的是指定版本的 API；二者都不说明任意 tokenizer、checkpoint 或 serving runtime 的位置和 padding 约定。

Scaled dot-product attention 与 multi-head attention 的原始定义见 [Transformer 论文](https://arxiv.org/abs/1706.03762)。布尔 mask、dropout 参数和后端选择边界按 [PyTorch 2.15 SDPA 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)核对；`nn.MultiheadAttention` 的输入输出与 mask 语义见 [PyTorch 2.15 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.MultiheadAttention.html)。这些来源描述接口和公式，不证明目标硬件实际使用了哪种 kernel，也不提供任务质量或速度结论。

- Transformer 原论文：[Attention Is All You Need](https://arxiv.org/abs/1706.03762)，用于原始 block、residual、LayerNorm、逐位置 FFN 和 sinusoidal encoding 的结构定义。
- [RoFormer](https://arxiv.org/abs/2104.09864)，用于 RoPE 的旋转构造和相对位置推导。
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)，用于 RMSNorm 的定义。
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)，用于 GLU/SwiGLU 前馈结构及论文实验背景。
- [LLaMA 论文](https://arxiv.org/abs/2302.13971)，用于公开模型中 RMSNorm、RoPE 与 SwiGLU 组合的例子。
- PyTorch 2.15 的 [LayerNorm](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html) 与 [Dropout](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Dropout.html) 文档，用于核对归一化轴、方差口径和训练/评估模式行为。

论文结果受其数据、模型和训练条件约束；本篇的手算和代码用于解释局部机制，不能替代真实模型上的训练、长上下文评估或硬件 profile。
