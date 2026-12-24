# 第 3 章：从零训练小 GPT

从零训练一个小 GPT，重点不在于用几行代码生成一段看起来像文本的内容，而在于完整跑一遍从数据到生成的过程：原始文本怎样变成 token，token 怎样组成训练样本，模型怎样在因果约束下计算 logits，loss 怎样产生梯度，参数怎样更新，生成时又怎样从概率分布中选出下一个 token。

这个过程中的任何一步出错，都可能让程序“正常运行”却学错目标。例如，y 没有向右移动时，交叉熵仍然可以计算；causal mask 方向写反时，张量形状仍然可以对齐；验证集和训练集共享文档时，验证 loss 仍然会下降。只有把数据约定、张量形状、训练目标和实验记录放在一起看，才知道一次训练结果能说明什么。

本章保留五个连续的实验阶段，并将正文收成两个部分：第一部分从 token 数据和训练样本走到一次参数更新；第二部分检查生成、checkpoint、评估和 tokenizer 公平比较。每一阶段的结果会成为下一阶段的输入，读者可以沿着同一个 next-token 目标检查数据、模型和结果。代码用于教学，公式用于定义模型或估算数量；局部检查通过，只说明相应的约定成立，不代表模型已经具备通用语言能力。

| 部分 | 要回答的问题 | 留下的结果 |
| --- | --- | --- |
| 数据与训练 | 原始文本怎样变成训练窗口，模型又如何完成一次参数更新？ | 无泄漏的数据约定、训练轨迹和模型状态 |
| [生成与评估](03-从零训练小gpt.md) | 模型怎样生成文本，如何检查 checkpoint、评估结果和 tokenizer 对照？ | 固定配置的样例、可复核的评估证据和公平比较结论 |

本章使用三类证据。概率分解、attention 和交叉熵来自模型定义或原始论文；Embedding、CrossEntropyLoss、AdamW、保存加载和 tokenizer 接口以 PyTorch、Hugging Face 官方文档为准；小语料上的 loss、生成文本和参数量是教学实验，必须记录随机种子、数据、版本、dtype 和设备后才有复现意义。

先看整条实验路径，再进入每个实现细节。先按文档或其他独立单位划分 train/validation，再拟合 tokenizer 和构造窗口，避免把验证信息带进词表或让相邻窗口跨过 split 边界。若使用已发布的 tokenizer，则固定它的版本与文件，不在验证集上重新拟合。模型训练只看训练段，validation 用来观察泛化和选择 checkpoint；固定 prompt 的生成样例则检查 loss 数字看不到的行为。

```mermaid
flowchart LR
    A["原始文档"] --> B["去重并按独立单位切 train/validation"]
    B --> C["仅用 train 拟合，或固定 tokenizer 版本"]
    C --> C1["train 与 validation token ids"]
    C1 --> D["各自在 split 内取错位一位的 x、y 窗口"]
    D --> E["causal GPT 与 next-token loss"]
    E --> F["梯度更新与 checkpoint"]
    F --> G["validation loss + 固定 prompt 生成"]
    G -->|"定位问题并调整"| E
```

图中回环表示一次实验可以根据 validation 和生成样例继续改进，但不能把 validation 结果反复用于训练后仍称为独立验证集。若根据它选择超参数或 checkpoint，它承担的是模型选择角色；最终结论还应使用未参与选择的测试集或明确收窄范围。

## 3.1 Token 数据约定：从文本到 next-token 样本

### 3.1.1 先确定模型究竟预测什么

模型不能直接把一段文字当作数值输入。分词器（tokenizer）先把文本切成离散单元 token，再用整数 id 表示每个 token。token 不一定是一个汉字或一个完整单词：字符级示例把单个字符当作 token，BPE 则可能把常见片段合成一个 token。设编码后的序列为：

```math
d_{0},d_{1},\ldots,d_{N-1},\qquad d_{i}\in\{0,1,\ldots,V-1\}
```

其中 $N$ 是 token 数， $V$ 是词表大小， $d_{i}$ 是第 $i$ 个位置的 token id。自回归语言模型（autoregressive language model）要做的是：给定已有前缀，估计下一个 token 的条件概率。于是整段序列的概率可以按位置分解为：

```math
p_\theta(d_{0},\ldots,d_{N-1})
=\prod_{i=0}^{N-1}p_\theta(d_{i}\mid d_{0},\ldots,d_{i-1})
```

这里 $i=0$ 时前缀为空；每向右一步，前缀就多包含一个 token。训练时把连续 token 切成输入 $x$ 和目标 $y$，让第 $j$ 个输入位置预测紧跟其后的 token：

```math
x_{j}=d_{s+j},\qquad y_{j}=d_{s+j+1},\qquad j=0,\ldots,T-1
```

这里 $s$ 是窗口起点， $T$ 是上下文长度。模型一次前向就能同时处理 $T$ 个预测位置，但因果掩码必须确保第 $j$ 个位置看不到右侧输入。窗口末尾也必须留有真实的下一个 token；否则最后一个位置没有监督目标。

把 $x$ 看成题目、把 $y$ 看成逐位置答案有助于入门，但要记住每个位置都有自己的答案：第 $j$ 个位置只能使用 $x_{0}$ 到 $x_{j}$，不能读取未来输入。数据管线、因果掩码和损失汇总必须沿用同一套位置编号，否则模型可能学到错误目标，loss 仍然照样算得出来。

### 3.1.2 字符级 tokenizer：简单，但要明确代价

字符级 tokenizer 把 Unicode 字符当作离散单位。例如：

```text
输入：我爱机器学习
序列：我、爱、机、器、学、习
```

这个方案容易实现和检查，陌生单词也不会因为缺少整词条目而无法编码，因此适合第一次追踪完整训练流程。代价是序列通常更长：英文词和代码标识符会被拆成多个位置，模型要经过多步才能利用整个词的信息。这里选字符级只是为了让输入可见，不代表它适合所有任务或生产场景。

词表必须是确定的。若从头拟合字符词表，只用训练文本建立映射；验证集或推理 prompt 遇到未见字符时，按事先约定的未知 token 策略处理，不把验证文本并入词表。一个最小实现如下：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class CharCodec:
    stoi: dict[str, int]
    itos: dict[int, str]

    @classmethod
    def from_text(cls, text: str) -> "CharCodec":
        if not isinstance(text, str) or not text:
            raise ValueError("text must be a non-empty string")
        chars = sorted(set(text))
        stoi = {ch: index for index, ch in enumerate(chars)}
        itos = {index: ch for index, ch in enumerate(chars)}
        return cls(stoi=stoi, itos=itos)

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        unknown = sorted(set(text) - self.stoi.keys())
        if unknown:
            raise ValueError(f"unknown characters: {unknown}")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        if not isinstance(ids, list):
            raise TypeError("ids must be a list")
        try:
            return "".join(self.itos[index] for index in ids)
        except KeyError as exc:
            raise ValueError(f"unknown token id: {exc.args[0]}") from exc

train_text = "hello\nhello transformer\n"
codec = CharCodec.from_text(train_text)
ids = codec.encode("hello")
recovered = codec.decode(ids)

assert recovered == "hello"
assert codec.decode(codec.encode(train_text)) == train_text
print("vocab_size=", len(codec.stoi))
print("ids=", ids)
print("roundtrip_ok=", recovered == "hello")
```
`stoi` 把字符串映射为整数，`itos` 执行反向映射。先排序字符不是语言学规则，而是为了让相同训练文本稳定地产生相同 id。只用训练集拟合词表时，验证文本或 prompt 可能出现未见字符；编码器必须明确选择报错、映射到未知 token，或扩充词表并重新训练。把未知字符静默映射到任意已有 id，会让程序继续运行，却把错误变成难以定位的训练噪声。

### 3.1.3 先切分独立文档，再编码和拟合词表

先决定哪些文本彼此独立，再切 train/validation；不要先把全文拼成一条 token 流后按字符位置切开。常见的独立单位是文档、用户或时间窗口，具体选哪一种取决于你希望模型面对什么样的“新数据”。如果目标是泛化到新文档，就应让同一文档及其近重复版本只出现在一个 split。切分完成后，只用训练部分拟合自建 tokenizer，再分别编码 train 和 validation；若使用预训练 tokenizer，则固定它的版本和文件，不用 validation 重新拟合。

下面的例子展示字符映射与整数张量的接口。实际多文档语料应先按上面的规则拆分，再把 `train_text` 替换为训练文档内容。

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch

train_text = "hello\nhello transformer\n"
chars = sorted(set(train_text))
stoi = {ch: index for index, ch in enumerate(chars)}
ids = [stoi[ch] for ch in train_text]
data = torch.tensor(ids, dtype=torch.long)

assert data.dtype == torch.long
assert int(data.min()) >= 0
assert int(data.max()) < len(chars)
print("data_shape=", tuple(data.shape))
print("data_dtype=", data.dtype)
```
编码结果是整数索引。PyTorch embedding 接收这类索引；本章统一使用 `torch.long`，避免标签 dtype 与交叉熵接口不一致：[PyTorch 2.12 Embedding 文档](https://docs.pytorch.org/docs/2.12/generated/torch.nn.Embedding.html)。

按连续位置切分只适用于确实代表时间顺序的一条长流；它不适用于把许多独立文档简单拼在一起的语料。同一篇文档或其近重复版本跨 split 时，验证 loss 可能高估对新文档的泛化能力。去重研究在特定语料和模型设置中观察到文本重叠及记忆风险；这说明要检查重叠，并不意味着任何 overlap 都必然让分数虚高：[Lee 等，ACL 2022](https://aclanthology.org/2022.acl-long.577/)。

切分前应统一必要的文本规范化，并识别重复或近重复文档；按独立单位分配 split 后，再拟合训练 tokenizer、编码并在各自 split 内取窗口。这样可以同时控制文档重叠、词表泄漏和跨边界窗口。对于小实验，至少记录：

| 记录项 | 为什么需要它 |
| --- | --- |
| 原始语料版本和 hash | 判断两次实验是否使用同一数据 |
| tokenizer 版本、词表大小和特殊 token | 解释 token 数和输出类别变化 |
| train/val 切分规则 | 判断是否存在文档或时间泄漏 |
| 每个 split 的 token 数 | 解释 loss 的统计稳定性 |
| 是否去重及去重范围 | 判断重复样本是否夸大验证结果 |

### 3.1.4 向右移动一位的标签

设一段序列为：

```text
token：h e l l o
```

当 block_size=4 时，输入与标签是：

```text
x：h e l l
y：e l l o
```

第 0 个位置的 logits 负责预测 e，第 1 个位置负责预测第 2 个字符 l，依此类推。错误地使用 y=x 仍然会得到合法的交叉熵，但训练目标变成“复制当前 token”，而不是 next-token prediction。

切片实现是：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
def make_example(source, start, block_size):
    if not isinstance(start, int) or isinstance(start, bool):
        raise TypeError("start must be an integer")
    if (
        not isinstance(block_size, int)
        or isinstance(block_size, bool)
        or block_size <= 0
    ):
        raise ValueError("block_size must be a positive integer")
    end = start + block_size
    if start < 0 or end >= len(source):
        raise ValueError("source is too short for this start and block_size")
    x = source[start:end]
    y = source[start + 1:end + 1]
    return x, y

source = list("hello transformer")
x, y = make_example(source, start=0, block_size=8)
assert x[1:] == y[:-1]
assert x[0] == "h"
assert y[-1] == source[8]
print("x=", "".join(x))
print("y=", "".join(y))
print("shift_ok=", x[1:] == y[:-1])
```
若源序列长度为 $L$，有效起点必须满足 $s+T\lt L$，合法起点是 $0$ 到 $L-T-1$，共 $L-T$ 个。因此随机采样应使用 `torch.randint(0, L - T, ...)`：`high` 不包含在候选范围内，且必须有 $L>T$。

例如 $L=5,T=3$ 时，起点只能是 0 或 1。起点 1 的标签最后一个位置是 $d_{4}$；若误把右开区间上界写成 $L-T+1=3$，就可能抽到起点 2，并访问不存在的 $d_{5}$。把这个小例子与切片代码对照，比只记一个边界公式更容易发现 off-by-one 错误。

### 3.1.5 从随机起点构造 batch

固定长度连续 block 不需要 padding，因此 batch 的两个核心张量形状为：

```math
X\in\mathbb{Z}^{B\times T},\qquad
Y\in\mathbb{Z}^{B\times T}
```

其中 $B$ 是 batch size， $T$ 是 block size。每个样本可以从不同起点开始，但同一条样本内部仍然保持连续顺序。下方代码用 `torch.long` 表示 token id；这也是本章模型前向和交叉熵标签的统一 dtype。

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch

def get_batch_from_source(source, batch_size, block_size, device="cpu", generator=None):
    if source.ndim != 1 or source.dtype != torch.long:
        raise ValueError("source must be a one-dimensional torch.long tensor")
    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer")
    if (
        not isinstance(block_size, int)
        or isinstance(block_size, bool)
        or block_size <= 0
    ):
        raise ValueError("block_size must be a positive integer")
    valid_starts = source.numel() - block_size
    if valid_starts <= 0:
        raise ValueError("source must contain at least block_size + 1 tokens")

    starts = torch.randint(
        low=0,
        high=valid_starts,
        size=(batch_size,),
        generator=generator,
    )
    x = torch.stack([
        source[int(start):int(start) + block_size]
        for start in starts
    ])
    y = torch.stack([
        source[int(start) + 1:int(start) + block_size + 1]
        for start in starts
    ])
    return x.to(device), y.to(device)

torch.manual_seed(7)
source = torch.arange(20, dtype=torch.long)
xb, yb = get_batch_from_source(source, batch_size=3, block_size=5)

assert xb.shape == (3, 5)
assert yb.shape == (3, 5)
assert torch.equal(xb[:, 1:], yb[:, :-1])
print("x_shape=", tuple(xb.shape))
print("y_shape=", tuple(yb.shape))
print("shift_ok=", torch.equal(xb[:, 1:], yb[:, :-1]))
```
这里的 generator 可以用来把采样随机性从全局随机状态中分离出来。为了复现实验，还要记录 Python、NumPy、PyTorch、CUDA 和 DataLoader worker 的随机状态；只调用一次 torch.manual_seed 并不能保证所有硬件和 kernel 都逐位一致。

### 3.1.6 Dataset 接口与连续流接口

`get_batch_from_source` 直接从一维 token 流抽样，适合教学和能放入内存的小语料。若希望接入标准 DataLoader，可以把合法起点作为样本索引：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch
from torch.utils.data import Dataset

class TokenWindowDataset(Dataset):
    def __init__(self, token_ids, block_size):
        if token_ids.ndim != 1 or token_ids.dtype != torch.long:
            raise ValueError("token_ids must be a one-dimensional long tensor")
        if (
            not isinstance(block_size, int)
            or isinstance(block_size, bool)
            or block_size <= 0
        ):
            raise ValueError("block_size must be a positive integer")
        if token_ids.numel() <= block_size:
            raise ValueError("token_ids must contain block_size + 1 tokens")
        self.token_ids = token_ids
        self.block_size = block_size

    def __len__(self):
        return self.token_ids.numel() - self.block_size

    def __getitem__(self, index):
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("index must be an integer")
        if not 0 <= index < len(self):
            raise IndexError("dataset index out of range")
        end = index + self.block_size
        x = self.token_ids[index:end]
        y = self.token_ids[index + 1:end + 1]
        return x, y

tokens = torch.arange(12, dtype=torch.long)
dataset = TokenWindowDataset(tokens, block_size=4)
x0, y0 = dataset[0]
x_last, y_last = dataset[len(dataset) - 1]
assert len(dataset) == 8
assert torch.equal(x0[1:], y0[:-1])
assert x_last[-1].item() == 10
assert y_last[-1].item() == 11
print("dataset_size=", len(dataset))
print("first_item=", x0.tolist(), y0.tolist())
print("last_item=", x_last.tolist(), y_last.tolist())
```

`Dataset.__len__` 返回可采样窗口的数量，不是原始 token 数。窗口数量比 token 数少一个 `block_size`，会影响每个 epoch 的步数和 token 预算。这里的 `TokenWindowDataset` 按 PyTorch map-style `Dataset` 的要求实现了 `__len__` 和 `__getitem__`；流式数据应使用 iterable-style 接口，并另外处理 worker 分片：[PyTorch 2.12 数据加载文档](https://docs.pytorch.org/docs/2.12/data.html)。对于超大语料，实际系统可能使用 mmap、流式读取、预先打包的 shard 或按 token 数调度，而不是把全部文本读进一个 Python 列表。
### 3.1.7 数据管线的局部验证

训练前应先验证局部不变量，而不是等 loss 不下降后再猜原因。最小检查包括：

1. decode(encode(text)) 是否恢复原文，或在约定的 normalization 下恢复等价文本；
2. data.dtype 是否为整数索引类型；
3. 所有 id 是否满足 $0\le d_{i}\lt V$；
4. 每个 x 和 y 是否长度相等；
5. x[:,1:] 是否等于 y[:,:-1]；
6. 起点最大值是否仍能取出完整的 y；
7. train/val 是否按独立单位切分；
8. 验证采样是否没有从训练区间借用 token。

下面的零依赖检查把第 4、5、6 项写成了可运行的检查规则。它不依赖 PyTorch，因此可以在尚未安装深度学习依赖时先运行：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
def window_ids(ids, block_size, starts):
    if (
        not isinstance(block_size, int)
        or isinstance(block_size, bool)
        or block_size <= 0
    ):
        raise ValueError("block_size must be a positive integer")
    if len(ids) <= block_size:
        raise ValueError("ids must be longer than block_size")
    limit = len(ids) - block_size
    windows = []
    for start in starts:
        if not isinstance(start, int) or isinstance(start, bool):
            raise TypeError("start must be an integer")
        if not 0 <= start < limit:
            raise ValueError(f"invalid start: {start}")
        x = ids[start:start + block_size]
        y = ids[start + 1:start + block_size + 1]
        if len(x) != block_size or len(y) != block_size:
            raise AssertionError("incomplete window")
        if x[1:] != y[:-1]:
            raise AssertionError("labels are not shifted by one position")
        windows.append((x, y))
    return windows

ids = list(range(11))
windows = window_ids(ids, block_size=4, starts=[0, 3, 6])
assert windows[-1] == ([6, 7, 8, 9], [7, 8, 9, 10])
try:
    window_ids(ids, block_size=4, starts=[7])
except ValueError:
    invalid_start_rejected = True
else:
    invalid_start_rejected = False

print("window_count=", len(windows))
print("shift_contract_ok=", all(x[1:] == y[:-1] for x, y in windows))
print("invalid_start_rejected=", invalid_start_rejected)
```
这段检查通过，只能说明窗口长度、错位关系和边界正确；它没有说明语料是否代表目标任务，也没有说明 tokenizer 的切分质量。数据格式约定和数据质量要分别判断。

切分边界也决定窗口能看到什么。假设 12 个 token 先拼成一条流，再把前 8 个位置当作训练部分；如果训练窗口仍从整条流采样，起点 7 的标签会读到 validation 的 token。正确做法是先按约定的独立单位切分，再只在各自 split 内构造窗口。对文档语料，拼接后的窗口可能跨过文档边界，使后一篇文档以上一篇结尾为上下文；只有目标确实允许这种连续建模时才应这样做。EOS 是边界标记，本身不会重置 causal attention；也可以按文档采样，或用明确的 attention mask 隔离文档。某项预训练研究在特定设置中观察到文档内 mask 的收益和隔离开销，这不代表所有 packing 都有害：[ACL 2024 研究](https://aclanthology.org/2024.acl-long.427.pdf)。

如果数据按原始字节读取，还要避免从多字节 UTF-8 字符中间截断；按 Python Unicode 字符切分与按字节切分并不相同。原始文件 hash、解码错误处理和换行规范化也应进入数据版本记录。

文本窗口定义清楚后，下一步是让模型对每个输入位置给出词表分数，再用右移后的标签计算 loss。接下来的训练部分从这组输入和目标开始，带你跟完一次完整的参数更新。

字符级文本已变成成对的输入与下一个 token 标签。本节把这对张量送进 GPT，跟踪 embedding、因果注意力、前馈层和语言模型头，最后看交叉熵怎样驱动一次优化器更新。读完后，你应能沿 `[B,T] → [B,T,D] → [B,T,V]` 检查形状，并解释 loss、梯度和 token 预算各自表示什么。

## 3.2 最小 GPT：从 token id 到训练 loss

### 3.2.1 一次前向传播经过哪些形状

字符级 GPT 的数据流可以写成：

```text
input_ids             [B, T]
token embedding       [B, T, D]
position embedding    [T, D]
Transformer blocks    [B, T, D]
final normalization   [B, T, D]
lm head               [B, T, V]
targets               [B, T]
cross entropy         scalar
```

$B$ 是 batch size， $T$ 是上下文长度， $D$ 是 hidden size， $V$ 是词表大小。Transformer block 的输入输出都保持 $[B,T,D]$，只有最后的语言模型头把 hidden 维度映射成词表类别。

沿着这条路径读代码时，可以逐层问：当前张量表示什么，下一层需要什么形状？例如 embedding 把 token id 映射成向量，attention 在序列位置之间交换信息，lm head 再把每个位置的向量映射为 $V$ 个候选分数。代码断言只检查这些接口是否对齐，不会替你判断模型是否学到了有用规律。

token embedding 矩阵 $E\in\mathbb{R}^{V\times D}$ 通过索引取得 $E_{x_{b,t},:}$。如果使用 learned position embedding，位置表 $P\in\mathbb{R}^{T_{\max}\times D}$ 提供位置向量，初始 hidden 为：

```math
H^{(0)}_{b,t,:}=E_{x_{b,t},:}+P_{t,:}
```

当 $T>T_{\max}$ 时，位置表不能直接索引；字符级教学模型通常把 block_size 同时作为最大位置长度。生产模型可能使用 RoPE 或其他位置机制，但“允许更长位置索引”和“长上下文质量不下降”仍是两个不同命题。

### 3.2.2 因果 attention 的数学对象

对一个 head，输入 $X\in\mathbb{R}^{B\times T\times D}$ 先投影为 $Q,K,V$：

```math
Q=XW_{Q},\qquad K=XW_{K},\qquad V=XW_{V}
```

若 head dimension 为 $d_{h}$，注意力分数是：

```math
S_{b,i,j}=\frac{Q_{b,i,:}K_{b,j,:}^{\mathsf T}}{\sqrt{d_{h}}}
```

causal mask 令第 $i$ 个 query 只能读取 $j\le i$ 的 key：

```math
M_{i,j}=\begin{cases}
1,&j\le i\\
0,&j>i
\end{cases}
```

softmax 前对 $M_{i,j}=0$ 的位置填入当前 dtype 的最小有限值，得到权重：

```math
A_{b,i,:}=\mathrm{softmax}\left(S_{b,i,:}+\mathrm{mask}_{i,:}\right)
```

然后：

```math
O_{b,i,:}=\sum_{j=0}^{T-1}A_{b,i,j}V_{b,j,:}
```

在教学实现中，mask 采用下三角布尔矩阵。对于每一行，至少保留当前位置，因此不会因为 causal mask 单独造成全 mask 行。加入 padding、局部检索或外部过滤后，仍需要单独检查空候选情况。

### 3.2.3 Pre-LN block 与参数量估算

一个常见的 Pre-LN decoder block 可以写成：

```math
H'=H+\mathrm{Attn}(\mathrm{LN}_{1}(H))
```

```math
H_{\mathrm{out}}=H'+\mathrm{FFN}(\mathrm{LN}_{2}(H'))
```

残差让输入保留一条不经过子层变换的路径，LayerNorm 则控制子层接收的数值范围。普通 FFN 的中间维度为 $D_{\mathrm{ff}}$ 时，忽略 bias 的主要参数量约为 $2DD_{\mathrm{ff}}$；四个 $D\times D$ 的 attention 投影约为 $4D^2$。教学代码采用普通 GELU FFN，便于单独观察注意力和训练目标；换成 SwiGLU 会改变参数量，但不会改变 x 和 y 错位一位的约定。

### 3.2.4 一个完整的最小模型实现

下面的代码把 attention、FFN、block、loss 和生成组合在一起。它使用独立的 max_seq_len，而不是把全局变量藏在类内部；读者可以先运行 shape 检查，再接入 3.1 的 get_batch。

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import math

import torch
from torch import nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len, dropout=0.0):
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or max_seq_len <= 0:
            raise ValueError("dimensions and max_seq_len must be positive")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        mask = torch.tril(
            torch.ones(max_seq_len, max_seq_len, dtype=torch.bool)
        )
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, sequence, hidden]")
        if not x.is_floating_point():
            raise TypeError("attention input must use a floating-point dtype")
        batch_size, seq_len, hidden_size = x.shape
        if seq_len <= 0:
            raise ValueError("sequence length must be positive")
        if hidden_size != self.d_model:
            raise ValueError("hidden size does not match the module")
        if seq_len > self.causal_mask.size(0):
            raise ValueError("sequence length exceeds max_seq_len")

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)
        mask = self.causal_mask[:seq_len, :seq_len]
        scores = scores.masked_fill(
            ~mask,
            torch.finfo(scores.dtype).min,
        )
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        output = weights @ v
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_len, self.d_model)
        return self.out_proj(output)

class FeedForward(nn.Module):
    def __init__(self, d_model, expansion=4, dropout=0.0):
        super().__init__()
        if d_model <= 0 or expansion <= 0:
            raise ValueError("d_model and expansion must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        hidden_dim = expansion * d_model
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(
            d_model,
            num_heads,
            max_seq_len,
            dropout,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, dropout=dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class TinyGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model,
        num_heads,
        num_layers,
        max_seq_len,
        dropout=0.0,
    ):
        super().__init__()
        if vocab_size <= 0 or d_model <= 0 or num_heads <= 0:
            raise ValueError("vocab_size, d_model and num_heads must be positive")
        if num_layers <= 0 or max_seq_len <= 0:
            raise ValueError("num_layers and max_seq_len must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, num_heads, max_seq_len, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids, targets=None, ignore_index=-100):
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError(
                "input_ids must be a torch.long tensor with shape [batch, sequence]"
            )
        if not isinstance(ignore_index, int) or isinstance(ignore_index, bool):
            raise TypeError("ignore_index must be an integer")
        batch_size, seq_len = input_ids.shape
        if seq_len <= 0:
            raise ValueError("sequence length must be positive")
        if seq_len > self.max_seq_len:
            raise ValueError("sequence length exceeds max_seq_len")
        if input_ids.numel() and (
            int(input_ids.min()) < 0 or int(input_ids.max()) >= self.vocab_size
        ):
            raise ValueError("input_ids contain an id outside the vocabulary")

        positions = torch.arange(
            seq_len,
            device=input_ids.device,
        )
        hidden = self.token_embedding(input_ids)
        hidden = hidden + self.position_embedding(positions)
        for block in self.blocks:
            hidden = block(hidden)
        logits = self.lm_head(self.final_norm(hidden))

        loss = None
        if targets is not None:
            if (
                targets.shape != input_ids.shape
                or targets.dtype != torch.long
            ):
                raise ValueError("targets must have the same shape as input_ids")
            invalid_targets = (targets != ignore_index) & (
                (targets < 0) | (targets >= self.vocab_size)
            )
            if invalid_targets.any():
                raise ValueError("targets contain an id outside the vocabulary")
            if not (targets != ignore_index).any():
                raise ValueError("targets contain no valid prediction positions")
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, temperature=1.0):
        if input_ids.ndim != 2 or input_ids.dtype != torch.long:
            raise ValueError(
                "input_ids must be a torch.long tensor with shape [batch, sequence]"
            )
        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or max_new_tokens < 0
        ):
            raise ValueError("max_new_tokens must be a non-negative integer")
        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not math.isfinite(float(temperature))
            or temperature <= 0
        ):
            raise ValueError("temperature must be a finite positive number")
        if input_ids.shape[1] == 0:
            raise ValueError("input_ids must contain at least one token")
        if input_ids.numel() and (
            int(input_ids.min()) < 0 or int(input_ids.max()) >= self.vocab_size
        ):
            raise ValueError("input_ids contain an id outside the vocabulary")
        was_training = self.training
        self.eval()
        try:
            for _ in range(max_new_tokens):
                context = input_ids[:, -self.max_seq_len:]
                logits, _ = self(context)
                next_logits = logits[:, -1, :] / temperature
                probabilities = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, 1)
                input_ids = torch.cat([input_ids, next_token], dim=1)
            return input_ids
        finally:
            if was_training:
                self.train()

torch.manual_seed(42)
model = TinyGPT(
    vocab_size=32,
    d_model=32,
    num_heads=4,
    num_layers=2,
    max_seq_len=16,
)
input_ids = torch.randint(0, 32, (2, 16), dtype=torch.long)
targets = torch.randint(0, 32, (2, 16), dtype=torch.long)
logits, loss = model(input_ids, targets)

assert logits.shape == (2, 16, 32)
assert loss.ndim == 0
print("logits_shape=", tuple(logits.shape))
print("loss_is_finite=", bool(torch.isfinite(loss)))
```
这段代码只实现了一个教学模型：没有 KV Cache、混合精度、分布式并行、权重共享或高效 attention kernel。它的价值是把每个 shape 和每个残差路径暴露出来；在后续换成 fused kernel 后，应保留同样的局部 shape 和数值回归测试。

### 3.2.5 交叉熵与 token 数量

若 logits 为 $Z\in\mathbb{R}^{B\times T\times V}$，标签为 $Y\in\{0,\ldots,V-1\}^{B\times T}$，且 $B>0,T>0$，平均 token loss 为：

```math
L(\theta)=-\frac{1}{BT}\sum_{b=1}^{B}\sum_{t=1}^{T}\log p_\theta(Y_{b,t}\mid X_{b,\le t})
```

等价地，用未归一化 logits 表示：

```math
L(\theta)=\frac{1}{BT}\sum_{b,t}\left(\log\sum_{c=0}^{V-1}\exp Z_{b,t,c}-Z_{b,t,Y_{b,t}}\right)
```

PyTorch 2.12 的 `F.cross_entropy` 接收未归一化 logits，类别索引标签使用 `torch.long`，默认 reduction 为对有效损失取均值；不需要先手动 softmax：[官方接口文档](https://docs.pytorch.org/docs/2.12/generated/torch.nn.functional.cross_entropy.html)。展平只是把每个位置变成一个分类样本：

```text
[B, T, V] -> [B*T, V]
[B, T]   -> [B*T]
```

对于没有 padding 的固定长度 block，分母是 $BT$。如果以后将多个长度不同的序列 padding 到同一长度，padding 位置必须从目标 `targets` 中排除，例如把对应位置设为 `ignore_index=-100` 并传给 `F.cross_entropy`；输入 `input_ids` 仍然必须全部是合法词表 id。本章模型前向会跳过目标中的 `ignore_index` 范围检查，但会拒绝所有目标都被忽略的 batch，因为这时平均 loss 没有定义，不能把它当作有效训练信号。

初始 logits 如果近似均匀，单 token loss 约为：

```math
L_{0}\approx\log V
```

这是一个数量级检查，不是所有初始化都必然满足的定律。若 $V=32$， $\log 32\approx3.466$。初始 loss 是几十、NaN 或立刻发散时，应先查 labels 范围、logits shape、学习率、mask 和数据 dtype。

### 3.2.6 训练循环：每一步究竟更新了什么

最小训练循环的顺序是：

```text
取 batch -> forward -> 计算 loss -> 清理旧梯度
-> backward -> 可选梯度裁剪 -> optimizer.step
```

下面的示例把数据适配器、评估函数和训练循环放在一起。它会用到 3.1.5 的 `get_batch_from_source`，以及 3.2.4 中定义并初始化的 `TinyGPT`；请在运行过前面相应代码段后接着执行。这里的 `get_batch(split)` 负责选择数据，返回 `(input_ids, targets)`；两个张量必须在同一设备上，或能转到同一设备上。`split` 只能是 `train` 或 `val`。示例用两条合成整数序列演示如何选择数据，不能用于判断泛化能力；真实项目应换成按文档或其他独立对象切分的数据。

> 代码状态：静态审阅，未运行（2026-10-29）

```python
train_tokens = torch.arange(64, dtype=torch.long) % 32
val_tokens = torch.arange(32, dtype=torch.long).flip(0)
split_sources = {"train": train_tokens, "val": val_tokens}

def get_batch(split):
    if split not in split_sources:
        raise ValueError("split must be train or val")
    return get_batch_from_source(
        split_sources[split],
        batch_size=2,
        block_size=16,
        device="cpu",
    )

def estimate_loss(model, get_batch, eval_iters, device):
    if not isinstance(eval_iters, int) or eval_iters <= 0:
        raise ValueError("eval_iters must be a positive integer")
    result = {}
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for split in ("train", "val"):
                values = []
                for _ in range(eval_iters):
                    input_ids, targets = get_batch(split)
                    input_ids = input_ids.to(device)
                    targets = targets.to(device)
                    _, loss = model(input_ids, targets)
                    values.append(loss.item())
                result[split] = sum(values) / len(values)
    finally:
        if was_training:
            model.train()
    return result

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
max_steps = 200
eval_interval = 50

for step in range(max_steps):
    if step % eval_interval == 0:
        metrics = estimate_loss(model, get_batch, eval_iters=10, device=device)
        print(
            f"step={step} "
            f"train_loss={metrics['train']:.4f} "
            f"val_loss={metrics['val']:.4f}"
        )

    input_ids, targets = get_batch("train")
    input_ids = input_ids.to(device)
    targets = targets.to(device)
    _, loss = model(input_ids, targets)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
```
`zero_grad` 必须发生在下一次反向传播前，否则梯度会默认累加。梯度裁剪应放在 backward 之后、step 之前；若使用 AMP，则先 `scaler.unscale_(optimizer)` 再裁剪。`model.eval()` 只改变 Dropout、BatchNorm 等特定模块的训练/评估行为，不会关闭自动求导；验证循环仍需 `torch.no_grad()`：[PyTorch 2.12 Module](https://docs.pytorch.org/docs/2.12/generated/torch.nn.Module.html) 与 [no_grad](https://docs.pytorch.org/docs/2.12/generated/torch.no_grad.html)。

训练步数、看到的 token 数和更新次数不是同一个量。若每一步使用 $B$ 条长度为 $T$ 的样本，忽略丢弃和重复采样，单步 token 数约为：

```math
N_{\mathrm{token/step}}=B T
```

实际报告中应同时记录 optimizer steps 和 `tokens_seen`。这里它表示累计处理过的 token 位置数；随机窗口可重复抽到同一语料位置，因此不等于唯一 token 数。两个实验都训练 1000 步，但一个使用 $B=8,T=32$，另一个使用 $B=64,T=128$，名义处理量分别是 25.6 万和 819.2 万 token；步数相同并不代表预算相同。

### 3.2.7 生成是另一个计算协议

训练时一次前向会为所有位置计算 logits；生成时只需要最后一个位置的 logits。对当前序列 $x_{0:t}$，生成下一个 token 的步骤是：

```math
p_{t+1}=\mathrm{softmax}\left(\frac{z_{t}}{\tau}\right),\qquad
x_{t+1}\sim p_{t+1}
```

其中 $\tau>0$ 是 temperature。生成后把新 token 拼回序列，重复直到达到预算或遇到停止条件。教学模型使用 learned position embedding 时，超过最大位置只能截取最近上下文；这会丢失更早信息，但可以避免位置索引越界。

生成函数应保存并恢复模型的训练状态。若调用前模型在训练模式，生成结束后应回到训练模式；如果中途抛出异常，也不能把模型永久留在 eval 模式。前面 TinyGPT.generate 已经展示了这种 try/finally 写法。

另一个容易混淆的事实是：生成文本的随机性来自采样器和随机状态，不是来自训练 loss 本身。要比较两个 checkpoint 的生成质量，应固定 prompt、生成长度、temperature、top-k/top-p、随机种子和 decode 规则；否则看到的差异可能只是随机采样差异。

用极小 shape 核对一次前向：令 $B=2,T=4,V=8,D=4$，输入是 $[2,4]$，embedding 和 attention 的输出都是 $[2,4,4]$，lm head 输出 $[2,4,8]$。这包含 64 个 logits 标量，却只有 8 个分类位置；每个位置的一组 8 个分数对应一个右移标签，标签必须落在 $0$ 到 $7$。例如，两个位置给正确 token 的概率分别是 0.5 和 0.25，它们的平均交叉熵为 $(-\ln0.5-\ln0.25)/2\approx1.040$ nat。打印输入、对应标签和输出形状，通常比只看最后一个 loss 更容易发现错位。

固定一小批样本重复训练，是检查前向、loss、梯度和优化器能否连通的办法。训练 loss 若不下降，先查标签错位、梯度是否为空、优化器是否拿到了模型参数，以及学习率是否合理。即使这 8 个目标位置被完全记住，也只证明模型能拟合这批样本；泛化要在独立窗口上评估。

因果 mask 则决定训练和生成时模型看到的上下文是否一致。长度为 3 时，三个 query 位置允许读取的 key 分别是 $[0]$、 $[0,1]$、 $[0,1,2]$。局部检查后还可做反事实测试：固定前缀，只修改未来 token，比较较早位置的 logits；若它们变化，说明未来信息仍进入了计算图。这个检查比“loss 看起来正常”更直接地验证了因果约束。

到这里，模型已经能把上下文变成下一个 token 的概率分布。接下来暂时固定模型参数，专门看 temperature、top-k 和 top-p 如何决定从这个分布中生成什么。

训练目标给每个位置一个概率分布，但真正生成时还要规定怎样从中选 token。贪心、随机采样、temperature、top-k 和 top-p 改变的是解码过程；为了比较它们，prompt、checkpoint、随机种子和停止条件都要固定。

## 3.3 解码控制：Temperature、Top-k 与 Top-p

### 3.3.1 logits、概率和选择规则

语言模型最后输出的是 $V$ 个 logits。softmax 把它们变成概率：

```math
p_{i}=\frac{\exp(z_{i})}{\sum_{j=0}^{V-1}\exp(z_{j})}
```

贪心解码选择 $\arg\max_{i} z_{i}$，完全采样则按照整个 $p$ 分布抽样。两种方法各有问题：贪心容易重复，按完整分布采样又可能选中概率很低的 token。temperature、top-k 和 top-p 可以调整或筛选候选分布，但不能补上模型没有学到的事实关系或文本结构。

### 3.3.2 Temperature 改变分布尖锐程度

给定温度 $\tau>0$：

```math
p_{i}(\tau)=\frac{\exp(z_{i}/\tau)}{\sum_{j=0}^{V-1}\exp(z_{j}/\tau)}
```

$\tau<1$ 放大 logits 差异，分布更尖； $\tau>1$ 压低 logits 差异，分布更平； $\tau\to0^+$ 在数值上接近贪心，但不应真的把代码写成除以 0。需要确定性输出时，直接使用 argmax 更清楚。

分布熵可以帮助量化这种变化：

```math
H(p)=-\sum_{i=0}^{V-1}p_{i}\log p_{i}
```

熵降低表示概率集中，不等于事实性提高；熵升高表示选择更多，不等于创造性或质量提高。不同任务需要用任务指标、格式通过率、重复率或人工评价验证。

Temperature 只改变推理时的概率分布，不会更新模型参数，也不会改变训练目标。可以用它比较不同的生成行为，但不能把它当成修复训练质量的手段。

### 3.3.3 Top-k 保留固定数量的候选

令 $S_{k}$ 为 logits 最大的 $k$ 个 token 的集合。过滤后的 logits 是：

```math
\tilde z_{i}=\begin{cases}
z_{i},&i\in S_{k}\\
m_{\min},&i\notin S_{k}
\end{cases}
```

其中 $m_{\min}$ 是当前 dtype 的最小有限值。过滤后必须重新 softmax；不能把已经归一化的概率简单截断后忘记重新归一化。

### 3.3.4 Top-p 保留概率质量

先按概率从大到小排序：

```math
p_{(1)}\ge p_{(2)}\ge\cdots\ge p_{(V)}
```

再定义最小的候选数量：

```math
m=\min\left\{r:\sum_{i=1}^{r}p_{(i)}\ge p\right\}
```

top-p 保留排序后的前 $m$ 个 token。分布很尖时，候选集合可能只有一个或几个；分布平坦时，候选集合会扩大。因此它不是固定的多样性保证，而是依据当前分布的概率质量动态改变候选数量。Nucleus sampling 的原始研究也把候选集合定义为随上下文分布变化的概率质量“核”；论文报告的是其 GPT-2/WebText 开放式生成设置，不代表所有任务的质量排序：[Holtzman 等，The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751v2)。

实现时要保留第一个使累计概率达到阈值的 token。过滤函数支持 `[..., vocab_size]`；抽样前把所有前导维展平成行，调用只接收向量或矩阵的 `torch.multinomial`，再恢复原 batch 维：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import math

import torch
import torch.nn.functional as F

def filter_top_k(logits, top_k=None):
    if logits.ndim < 1 or logits.size(-1) <= 0:
        raise ValueError("logits must have a non-empty vocabulary dimension")
    if not logits.is_floating_point():
        raise TypeError("logits must use a floating-point dtype")
    if top_k is None:
        return logits
    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer")
    top_k = min(top_k, logits.size(-1))
    values, indices = torch.topk(logits, top_k, dim=-1)
    mask_value = torch.finfo(logits.dtype).min
    filtered = torch.full_like(logits, mask_value)
    filtered.scatter_(-1, indices, values)
    return filtered

def filter_top_p(logits, top_p=None):
    if logits.ndim < 1 or logits.size(-1) <= 0:
        raise ValueError("logits must have a non-empty vocabulary dimension")
    if not logits.is_floating_point():
        raise TypeError("logits must use a floating-point dtype")
    if top_p is None:
        return logits
    if (
        not isinstance(top_p, (int, float))
        or isinstance(top_p, bool)
        or not math.isfinite(float(top_p))
        or not 0.0 < top_p <= 1.0
    ):
        raise ValueError("top_p must be in (0, 1]")

    sorted_logits, sorted_indices = torch.sort(
        logits,
        descending=True,
        dim=-1,
    )
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumulative = torch.cumsum(sorted_probs, dim=-1)
    sorted_mask = cumulative >= top_p

    shifted_mask = sorted_mask.clone()
    shifted_mask[..., 1:] = sorted_mask[..., :-1]
    shifted_mask[..., 0] = False
    mask_value = torch.finfo(logits.dtype).min
    sorted_logits = sorted_logits.masked_fill(shifted_mask, mask_value)

    filtered = torch.full_like(logits, mask_value)
    filtered.scatter_(-1, sorted_indices, sorted_logits)
    return filtered

def sample_next_token(
    logits,
    temperature=1.0,
    top_k=None,
    top_p=None,
    generator=None,
):
    if (
        not isinstance(temperature, (int, float))
        or isinstance(temperature, bool)
        or not math.isfinite(float(temperature))
        or temperature <= 0
    ):
        raise ValueError("temperature must be a finite positive number")
    if not logits.is_floating_point():
        raise TypeError("logits must use a floating-point dtype")
    logits = logits / temperature
    logits = filter_top_k(logits, top_k)
    logits = filter_top_p(logits, top_p)
    probabilities = F.softmax(logits, dim=-1)
    if not torch.isfinite(probabilities).all():
        raise ValueError("probabilities contain NaN or infinity")
    if (probabilities.sum(dim=-1) <= 0).any():
        raise ValueError("probability mass is empty")
    flat_probabilities = probabilities.reshape(-1, probabilities.size(-1))
    sampled = torch.multinomial(
        flat_probabilities,
        num_samples=1,
        generator=generator,
    )
    return sampled.reshape(*probabilities.shape[:-1], 1)

def greedy_next_token(logits):
    return logits.argmax(dim=-1, keepdim=True)
```
这里先做 temperature，再做 top-k/top-p，是一种常见的教学顺序。top-p 的候选集合依赖 softmax 后的相对概率，因此如果先 top-k 再 top-p，top-p 看到的是截断后的分布，结果会和先 top-p 再 top-k 不同。解码器必须固定顺序并在实验记录中写清楚。`sample_next_token` 可接收与 logits 所在设备匹配的随机数生成器，便于把采样随机性与其他随机操作分开；PyTorch 的 `torch.multinomial` 按非负权重抽样：[2.12 接口文档](https://docs.pytorch.org/docs/2.12/generated/torch.multinomial.html)。第 3.3.5 的代码依赖本节已经定义的 helper；若要单独复制运行，应把本节完整代码一并复制。

### 3.3.5 一个可验证的采样实验

下面的实验使用固定 logits，观察熵和保留集合。它依赖上一节的 helper；将两段代码放在同一脚本中运行。

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch
import torch.nn.functional as F

generator = torch.Generator().manual_seed(7)
tokens = ["A", "B", "C", "D", "E", "F"]
logits = torch.tensor([[3.0, 2.0, 1.0, 0.5, -0.5, -1.0]])

def entropy(probabilities):
    probabilities = probabilities.clamp_min(1e-12)
    return float(
        -(probabilities * probabilities.log()).sum(dim=-1).item()
    )

def kept_tokens(filtered_logits):
    minimum = torch.finfo(filtered_logits.dtype).min
    return [
        tokens[index]
        for index, value in enumerate(filtered_logits[0])
        if value.item() != minimum
    ]

base = F.softmax(logits, dim=-1)
cold = F.softmax(logits / 0.5, dim=-1)
hot = F.softmax(logits / 2.0, dim=-1)
top_k_logits = filter_top_k(logits, top_k=3)
top_p_logits = filter_top_p(logits, top_p=0.8)
threshold_top_p_logits = filter_top_p(
    torch.log(torch.tensor([[0.5, 0.3, 0.2]])),
    top_p=0.79,
)
batched_logits = logits.unsqueeze(0).expand(2, -1, -1)
sampled = sample_next_token(
    batched_logits,
    temperature=0.8,
    top_k=4,
    top_p=0.9,
    generator=generator,
)

print("base_probs=", [round(x, 4) for x in base[0].tolist()])
print("cold_entropy=", round(entropy(cold), 4))
print("hot_entropy=", round(entropy(hot), 4))
print("top_k_kept=", kept_tokens(top_k_logits))
print("top_p_kept=", kept_tokens(top_p_logits))
assert torch.isfinite(threshold_top_p_logits[0, :2]).all()
assert threshold_top_p_logits[0, 2].item() == torch.finfo(threshold_top_p_logits.dtype).min
assert sampled.shape == (2, 1, 1)
print("sample_shape=", tuple(sampled.shape))
```
固定 logits 的实验只能证明过滤函数的局部行为。真实生成还需要观察任务成功率、格式通过率、重复率、长度分布和事实性；“看起来更像训练语料”不是单独可靠的质量指标。

### 3.3.6 找出解码问题出在哪一步

| 现象 | 首先检查的量 | 不能直接推出的结论 |
| --- | --- | --- |
| 输出高度重复 | temperature、top-k、top-p、训练数据重复度 | 模型一定过拟合 |
| 输出乱码 | prompt 是否在词表、decode 是否一致、checkpoint/tokenizer 是否匹配 | 训练一定失败 |
| 输出过于随机 | 温度、候选过滤、logits 是否有限 | 模型一定缺乏知识 |
| 采样报 NaN | logits、mask、dtype、过滤后候选数量 | 只调 temperature 就能修复 |
| greedy 和 sampling 差异很大 | 固定 seed、分布熵、候选集合 | 某种策略普遍更好 |

比较解码配置时，应使用同一 checkpoint 和 prompt，并固定生成预算、温度、过滤顺序、停止规则与随机种子。最好对多条 prompt、多个 seed 重复比较；单个 seed 的结果受随机数调用顺序、设备和采样实现影响，增加一次随机调用就可能改变后续整段生成。报告多次结果的分布，比挑一条最满意的输出更能说明策略差异。

看一个分布如何同时受 temperature 与过滤影响。logits 为 $[2,1,0]$ 时，temperature=1 的概率约为 $[0.665,0.245,0.090]$；top-p=0.7 会保留前两个，截断后归一化为 $[0.731,0.269,0]$。temperature=2 后概率约为 $[0.506,0.307,0.186]$，此时 top-k=2 和 top-p=0.8 都保留前两个，归一化后约为 $[0.622,0.378,0]$。温度越低，最高项越容易独自达到 top-p 阈值；温度越高，达到同一概率质量可能要保留更多候选。top-k 控制候选数量，top-p 控制概率质量，二者不能互相替代；先后顺序也会改变结果，因为 top-p 看到的是过滤前还是过滤后的分布。

过滤后至少要留下一个有限分数的候选。当前 helper 的 top-k/top-p 会保留至少一个位置，但若 logits 全是负无穷或 NaN，softmax 仍无法产生有效概率；外加 EOS 屏蔽、词表白名单等约束时，也要重新检查候选集合。top-k 的边界遇到并列分数时，保留哪个 token 可能取决于排序实现；若可复现性重要，应固定 tie-breaking 或记录实现。确定性贪心应单独走 `argmax`，不要把 temperature=0 当成通用定义：对 $[2,2,0]$，最高分并列，而 argmax 通常只返回其中一个索引。

停止规则同样属于解码配置。EOS 可结束生成；若它也被用作 padding，必须区分真实结束和填充值。最大新 token 数是硬上限，停止词的识别依赖 tokenizer 的编码规则。如果 top-p 的候选集合只剩概率为 0.95 的 EOS，模型可能立即停止；最小生成长度或屏蔽 EOS 会改变采样分布，因此要记录下来。评估还应规定空输出或只输出 EOS 时如何计算长度、重复率和格式分，不能为了好看临时丢弃这类样本。

固定了解码协议后，生成样例才具有可比较性。接下来的部分把这些样例和验证 loss 放回训练状态中，处理 checkpoint、恢复和模型选择。

训练曲线和生成文本反映的是不同现象。Checkpoint 保存模型和优化器当前的状态，帮助恢复训练；评估则要说明 loss 和生成行为在什么数据、什么设置下发生了变化。本节依次讲状态保存、best/last 的分工、loss/PPL、故障定位和实验报告，说明它们怎样共同支持一次训练结论。

## 3.4 Checkpoint、日志与可恢复评估

### 3.4.1 checkpoint 不是只有模型权重

一个训练状态快照可以写成：

```math
C_{t}=(\theta_{t},s_{t},t,L^*_{\mathrm{val}},h,\rho_{t},\tau)
```

其中 $\theta_{t}$ 是模型参数， $s_{t}$ 是优化器状态， $t$ 是更新计数， $L^*_{\mathrm{val}}$ 是截至当前最优验证 loss， $h$ 是配置， $\rho_{t}$ 是随机数或数据迭代状态， $\tau$ 是 tokenizer 与特殊 token 元数据。

如果只保存 $\theta_{t}$，可以做某种形式的推理，却不能严格恢复训练轨迹。AdamW 至少维护一阶和二阶统计量：

```math
m_{t}=\beta_{1}m_{t-1}+(1-\beta_{1})g_{t}
```

```math
v_{t}=\beta_{2}v_{t-1}+(1-\beta_{2})g_{t}^2
```

不恢复 $m_{t},v_{t}$，下一次更新的方向和尺度都会变化。若使用学习率 scheduler、AMP scaler、梯度累积、分布式 sampler 或随机数据增强，还要把对应状态加入恢复协议。

教学级字符模型至少保存：

```text
model_state_dict
optimizer_state_dict
step
best_val_loss
config
tokenizer 或 stoi/itos
```

生产训练还应考虑：scheduler state、scaler state、随机数状态、数据 shard 与 offset、分布式 rank 信息、代码版本、数据版本、设备和 dtype。

### 3.4.2 best 与 last 是两个不同对象

last.pt 表示最近一次保存的训练状态，适合中断恢复；best.pt 表示验证集指标最好的状态，适合最终评估。若评估 step 集合为 $\mathcal{T}$：

```math
t^*=\arg\min_{t\in\mathcal{T}}L_{\mathrm{val}}(t)
```

```math
L^*_{\mathrm{val}}=\min_{t\in\mathcal{T}}L_{\mathrm{val}}(t)
```

把最近模型误称为最佳模型，会把“可恢复性”和“泛化选择”混成一个概念。对于多指标任务，best 还需要固定选择规则，例如验证 loss、格式通过率和安全违规率的组合，而不能训练结束后挑一个看起来最好的样例。

### 3.4.3 保存与加载的实现

下面的实现使用临时文件再替换目标文件，减少进程在写入中途退出时留下半个 checkpoint 的概率。它假设 `model`、`optimizer`、`config` 和 tokenizer 元数据只包含张量、基本类型及普通容器，并以 PyTorch 2.12 的加载接口为目标版本。

> 代码状态：静态审阅，未运行（2026-10-29）

```python
from pathlib import Path

import torch

def save_checkpoint(
    path,
    model,
    optimizer,
    step,
    best_val_loss,
    config,
    tokenizer_meta,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": int(step),
        "best_val_loss": float(best_val_loss),
        "config": config,
        "tokenizer_meta": tokenizer_meta,
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)

def load_checkpoint(path, model, optimizer=None, map_location="cpu"):
    checkpoint = torch.load(
        path,
        map_location=map_location,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint
```

本例显式指定 `weights_only=True`，与 [PyTorch 2.12 `torch.load` 文档](https://docs.pytorch.org/docs/2.12/generated/torch.load.html)一致；该模式限制可反序列化对象范围，但不构成“任何来源都安全”的证明。PyTorch 文档仍提醒不要加载不可信来源。旧版本若不支持该参数，不应靠捕获任意 `TypeError` 自动退回普通 pickle 加载；应按目标版本单独审查兼容路径，并只加载可信文件。
### 3.4.4 step 的定义必须写进代码

本章把 step 定义为“已经完成的 optimizer update 数量”。因此初始模型是 step 0，先评估，再完成一次更新；完成后状态变成 step 1。恢复时从记录的 step 继续，下一轮会重新评估当前状态，然后执行下一次更新。另一种系统可以把 step 定义为“下一次待执行的更新编号”，但保存端和加载端必须使用同一种定义。

下面的循环依赖前文 3.2.4/3.2.6 定义的 `model`、`estimate_loss`、`get_batch`、`optimizer` 和 `device`，以及 3.4.3 定义的 `save_checkpoint`；把它接在这些代码之后即可运行。它显式记录评估/保存 step 和已完成的 optimizer update 数，checkpoint 写入当前工作目录下的 `runs/mini-gpt/step-semantics/`：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
from pathlib import Path

run_dir = Path("runs/mini-gpt/step-semantics")
run_dir.mkdir(parents=True, exist_ok=True)
best_path = run_dir / "best.pt"
last_path = run_dir / "last.pt"
config = {"batch_size": 2, "block_size": 16}
tokenizer_meta = {"type": "character"}
eval_iters = 5
eval_interval = 1
max_steps = 2
best_val_loss = float("inf")
start_step = 0
saved_steps = []
optimizer_updates = 0
log_rows = []

for step in range(start_step, max_steps + 1):
    if step % eval_interval == 0 or step == max_steps:
        metrics = estimate_loss(model, get_batch, eval_iters, device)
        train_loss = metrics["train"]
        val_loss = metrics["val"]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                best_path,
                model,
                optimizer,
                step,
                best_val_loss,
                config,
                tokenizer_meta,
            )
        save_checkpoint(
            last_path,
            model,
            optimizer,
            step,
            best_val_loss,
            config,
            tokenizer_meta,
        )
        tokens_seen = step * config["batch_size"] * config["block_size"]
        saved_steps.append(step)
        log_rows.append((step, train_loss, val_loss, best_val_loss, tokens_seen))

    if step == max_steps:
        break

    input_ids, targets = get_batch("train")
    _, loss = model(input_ids.to(device), targets.to(device))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    optimizer_updates += 1

print("saved_steps=", saved_steps)
print("optimizer_updates=", optimizer_updates)
```
这个循环会在 step 0 和最后一个 step 做评估。恢复训练时，如果 last.pt 中 step 已经是 max_steps，应直接结束，而不是再做一次更新。重复恢复时还要处理日志去重，否则同一个 step 会在 CSV 中出现两次。

### 3.4.5 日志和生成样例

最小 CSV 行可以是：

```text
step,train_loss,val_loss,best_val_loss,tokens_seen,elapsed_seconds
0,3.46,3.47,3.47,0,0.8
100,2.41,2.58,2.58,51200,18.2
```

日志至少要能回答三个问题：训练进行了多少更新、模型在训练和验证上的变化是什么、某一行指标对应哪一个 checkpoint。生成样例还应记录 prompt、采样配置、随机种子和 checkpoint step；只保存一段没有元数据的文本，无法进行可靠对比。

下面是标准库版本的日志函数：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import csv
from pathlib import Path

def init_log(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow([
            "step",
            "train_loss",
            "val_loss",
            "best_val_loss",
            "tokens_seen",
            "elapsed_seconds",
        ])

def append_log(
    path,
    step,
    train_loss,
    val_loss,
    best_val_loss,
    tokens_seen,
    elapsed_seconds,
):
    with Path(path).open("a", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow([
            step,
            f"{train_loss:.6f}",
            f"{val_loss:.6f}",
            f"{best_val_loss:.6f}",
            tokens_seen,
            f"{elapsed_seconds:.3f}",
        ])

log_path = Path("runs/mini-gpt/mini_char_gpt_log.csv")
init_log(log_path)
append_log(log_path, 0, 3.46, 3.47, 3.47, 0, 0.8)
print(log_path.read_text(encoding="utf-8").strip())
```
示例把日志写到当前工作目录的 `runs/mini-gpt/`；真实实验应为不同 run 使用独立目录和明确的保留策略，日志和 checkpoint 不能靠文件名猜测相互对应。

### 3.4.6 保存策略与恢复验收

Checkpoint 保存的是“下一步如何继续”。两个运行即使模型参数相同，只要 Adam 的一阶/二阶矩不同，下一次更新也可能不同；scheduler、AMP scaler、随机数状态和数据采样位置同样会影响续训。因此，断点恢复要加载完整训练状态；只加载权重后重启优化器，是一次新的微调起点。前面的教学代码展示了模型、优化器和 step 的基本保存方式，尚未保存 scheduler、随机状态或数据迭代位置，不能据此声称可以逐步精确复现。

保存频率是在 I/O 开销与可接受的重算量之间取舍。若每步耗时 2 秒、每 100 步保存一次，均匀发生的中断平均会丢失约 100 秒，最大接近 200 秒，不含保存耗时。通常让 `last` 服务于恢复、`best` 由预先指定的验证指标选择，周期性归档保留训练阶段；最终 checkpoint 只表示预算结束，不一定是最佳状态。若覆盖旧文件，先确认新文件可读，并在日志中记下保留或清理的 step。

临时文件写完后再替换目标路径，可以减少进程中断时留下半个 checkpoint 的风险，但不能替代空间、权限、文件校验和来源检查。metadata 可包含格式版本、模型配置、数据/tokenizer hash 和关键张量 shape；加载时先核对元数据，再检查状态字典。对不可信文件，应使用目标 PyTorch 版本的安全加载接口，不要把 checkpoint 当作普通文本数据。

恢复验收可做一个小对照：保存 step 10 的状态，继续用同一批数据更新一次得到 A；重新加载 step 10，再用相同数据和随机状态更新得到 B。相同环境且确定性设置完整时比较 A/B 的参数；若算子存在非确定性，预先说明比较容差。只加载权重得到的 C 可能不同，因为它没有 Adam 历史。恢复后的首条日志还要核对模型 step、optimizer/scheduler 计数、tokens_seen 和数据位置之间的对应关系；这些数可以不同，但关系必须有定义。

日志与 checkpoint 应通过唯一 `run_id` 关联。恢复时若重写同一个 step，要么去重，要么记录 resume event，避免曲线出现伪重复。首次恢复评估应复用固定验证 batch、相同 `model.eval()` 状态和相同生成配置；如果指标不一致，先查模型权重、数据位置和评估协议，再继续训练。

## 3.5 训练曲线与生成行为：从 loss 到证据

### 3.5.1 loss 的定义、估计与 perplexity

设训练评估集合中有 $N_{\mathrm{train}}>0$ 个有效预测位置，验证集合中有 $N_{\mathrm{val}}>0$ 个有效预测位置，则：

```math
L_{\mathrm{train}}(t)=\frac{1}{N_{\mathrm{train}}}\sum_{i=1}^{N_{\mathrm{train}}}\ell_{i}(\theta_{t})
```

```math
L_{\mathrm{val}}(t)=\frac{1}{N_{\mathrm{val}}}\sum_{i=1}^{N_{\mathrm{val}}}\ell_{i}(\theta_{t})
```

token-level perplexity 是：

```math
\mathrm{PPL}=\exp(L)
```

只有在 tokenizer、loss mask、平均方式和评估分布一致时，两个 perplexity 才适合直接比较。字符级和 BPE 级的 token 单位不同，不能只看 PPL 数字大小就判断哪一个模型更好。

PPL 可以粗略理解为模型在每个 token 位置上的“等效候选数”：loss 为 $L$ 时，PPL 是 $e^L$。这个数仍依赖 token 如何切分、哪些位置进入平均以及评估文本的分布；字符级与 BPE 级的 PPL 不能脱离这些条件直接比较。

前文的 `estimate_loss` 通常只抽取若干个 batch，因此得到的是集合平均的抽样估计；当 `eval_iters=0` 时没有定义，代码会拒绝这个输入。抽样数量少时，验证 loss 可能因为起点不同而波动。比较很小的改进时，应固定评估窗口、报告有效 token 数，或完整遍历验证集。

当前实现每个 batch 都有相同的 $B\times T$ 个有效目标，所以平均 batch loss 等于按 token 汇总后的均值。若变长 batch 含 padding，不能直接等权平均各批的标量 loss。例如一批只有 1 个有效 token、loss 为 3，另一批有 9 个有效 token、平均 loss 为 1；等权平均是 2，按 token 汇总则是 $(1\times3+9\times1)/10=1.2$。这时应累计 loss 总和与有效 token 数，再做一次除法。

训练—验证差距可以写为：

```math
G(t)=L_{\mathrm{val}}(t)-L_{\mathrm{train}}(t)
```

差距变大常见于过拟合，但也可能来自 train/val 分布不同、验证集过小或两个 split 的 tokenization 方式不同，不能只凭 gap 一个数字下结论。

### 3.5.2 四种曲线形态与不同原因

| train loss | val loss | 可能解释 | 下一步证据 |
| --- | --- | --- | --- |
| 下降 | 下降 | 模型正在学习且验证分布同步改善 | 固定 prompt 的生成和更多评估窗口 |
| 下降 | 先降后升 | 过拟合、重复数据或训练过久 | best checkpoint、数据去重、按文档切分 |
| 高且下降慢 | 高且下降慢 | 容量不足、步数不足、学习率太低或数据难度高 | 小规模学习率/模型消融 |
| 剧烈振荡或 NaN | 剧烈振荡或 NaN | 学习率、梯度、mask、label 或 dtype 异常 | 第一处非有限值、梯度范数、label 范围 |

初始 loss 接近 $\log V$ 只是均匀 logits 下的 sanity check。loss 高于这个量不一定是 bug，可能是随机初始化产生了偏置；loss 低于它也不自动说明模型学会了语言，尤其在数据泄漏或重复样本场景下。

### 3.5.3 生成样例和 loss 观察不同对象

loss 是平均的局部概率指标；生成样例是一次采样路径。一个模型可能降低常见 token 的 loss，却在较长生成中反复、提前结束或破坏格式。反过来，一次看起来漂亮的样例也可能只是随机得到的高概率路径。

生成评估至少应固定：

1. prompt 集合及其来源；
2. checkpoint step；
3. 最大新 token 数和停止规则；
4. temperature、top-k、top-p；
5. 随机种子或明确使用 greedy；
6. tokenizer 与 decode 版本。

可以记录以下行为指标：

```math
\mathrm{repeat\_rate}=
\frac{\#\{i:w_{i}=w_{i-1}\}}{n-1},\qquad n\ge2
```

其中 $w_{i}$ 是按空格切出的词或按 token 切出的单位，且要求 $n\ge2$。当样本少于两个单位时，这个指标没有定义，代码返回 `None`，不能把“没有足够观测”伪装成零重复；还可以加入 distinct-n、训练集 n-gram 重叠、格式通过率、停止条件命中率和任务特定指标。

### 3.5.4 一个零依赖的曲线诊断实验

下面的 toy 数据有意包含“训练 loss 继续下降、验证 loss 反弹、生成重复率上升”的阶段。它用于演示如何把多个证据放在一起，不是对真实模型质量的评估器。

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import csv
import math
from io import StringIO

LOG = """
step,train_loss,val_loss
0,3.47,3.46
100,2.80,2.90
300,1.95,2.35
600,1.10,2.60
1000,0.55,3.10
"""

SAMPLES = {
    0: "qzae lmx trrpp oo",
    300: "hello model the text",
    1000: "hello hello hello hello language model",
}

def read_log(text):
    return [
        {
            "step": int(row["step"]),
            "train_loss": float(row["train_loss"]),
            "val_loss": float(row["val_loss"]),
        }
        for row in csv.DictReader(StringIO(text.strip()))
    ]

def adjacent_repeat_rate(text):
    words = text.split()
    if len(words) < 2:
        return None
    repeated = sum(left == right for left, right in zip(words, words[1:]))
    return repeated / (len(words) - 1)

rows = read_log(LOG)
best = min(rows, key=lambda row: row["val_loss"])
last = rows[-1]
best_seen = rows[0]["val_loss"]
overfit_step = None
for previous, row in zip(rows, rows[1:]):
    if row["val_loss"] < best_seen:
        best_seen = row["val_loss"]
    elif (
        row["train_loss"] < previous["train_loss"]
        and row["val_loss"] > best_seen
    ):
        overfit_step = row["step"]
        break

print("uniform_loss_for_vocab_32=", round(math.log(32), 4))
print("best_step=", best["step"])
print("last_gap=", round(last["val_loss"] - last["train_loss"], 2))
print("first_overfit_signal=", overfit_step)
for step, sample in SAMPLES.items():
    rate = adjacent_repeat_rate(sample)
    print(
        f"sample_{step}_repeat_rate=",
        None if rate is None else round(rate, 2),
    )
```
这个实验应得到 best step 300、第一处过拟合信号 600，以及末期样例较高的相邻重复率。它没有证明 600 一定是生产意义上的过拟合起点，因为阈值、样本和评估量都由教学代码构造；它展示的是证据组合方式。

在这组记录里，step 300 的 validation loss 为 2.35，低于 step 600 的 2.60，因此按预先选定的 loss 规则保存 step 300。因为同一 validation 集被反复用于挑 checkpoint，2.35 不能再被解释成独立测试估计；最终比较应在未参与调参和选择的测试集上进行，或把结论限定为“在这套 validation 协议中的最优点”。

### 3.5.5 从异常现象找到最早出问题的位置

当 loss 不下降时，可以沿数据路径回退，而不是立即扩大模型：

1. 打印一个 x/y 样本，确认右移关系；
2. 检查 input_ids 为 long，label 范围为 $[0,V)$；
3. 对一个 batch 检查 logits 为 $[B,T,V]$，loss 是有限标量；
4. 检查 causal mask 的未来权重是否为零；
5. 检查梯度是否存在、是否在第一步就溢出；
6. 把学习率降低一个数量级做对照；
7. 在极小数据上尝试过拟合几个 batch，验证模型是否有学习能力；
8. 再检查 train/val 切分、tokenizer 和生成 decode。

如果极小数据也无法过拟合，问题更可能出在实现或数据约定；如果极小数据可以过拟合、真实数据却不行，再检查数据规模、模型容量、优化预算和数据分布。这样能分清“模型能力不足”和“代码训练目标写错”。

### 3.5.6 报告一次训练而不是只报告一个数字

一份可复现实验记录至少应包含：

```text
数据：原始文本版本、hash、切分规则、训练/验证 token 数
tokenizer：类型、词表大小、版本、特殊 token
模型：D、层数、head 数、最大长度、参数量
优化：batch、token budget、学习率、优化器、梯度裁剪
环境：PyTorch、CUDA、设备、dtype、随机种子
结果：train/val loss、PPL、best step、生成配置和样例
原因判断：最强证据、剩余不确定性、下一项消融
```

“loss 降了”是结果的一部分，不是完整结论。读者需要知道它在哪个 token 单位、哪套数据、哪种评估协议下下降。

总体平均会掩盖样本差异。比如验证集里的常见短句 loss 较低、罕见长句 loss 较高，最终 token 平均值会按有效 token 数加权，并不等于先算每句 loss 再做平均。若部署流量以长指令为主，总平均可能不代表目标场景；应按输入长度、来源和任务类型分组，并报告每组有效 token 数。把平均 loss 从 2 降到 1.8，PPL 会从约 7.39 降到 6.05，比例变化并不相同；更不能把不同 tokenizer 的 2.0 与 1.8 直接排成胜负，因为 token 单位和分母可能不同。

验证 loss 本身也有抽样波动。若两 checkpoint 相差 0.01，而抽样窗口会让结果波动 0.03，就只能说当前测量分辨不出稳定差异。可以固定窗口、完整遍历验证集或做分层重复抽样；若用 bootstrap 区间，要说明抽样单位是 token、文档还是样本。完整遍历能减少抽样噪声，却不能修复数据分布偏差或标签泄漏。图表应标出 checkpoint step、有效 token 数和数据版本。

生成样例是另一类证据，应与 loss 一起解释而不是互相替代。loss 下降但固定 prompt 的重复率上升，可能来自过拟合、采样配置改变或重复文本；loss 暂时升高而格式通过率提高，则可能说明 token 平均目标和任务目标不一致。每条样例都要保留 checkpoint、prompt、解码参数和判定规则，失败样例也要留下。

排查异常时，先找“最早出问题的位置”：若 loss 首次变成 NaN，记录对应 batch、logit 极值、梯度范数和学习率；若 train loss 下降而 val loss 上升，先查数据切分、重复文本和样本长度；若两个 loss 都下降但生成开始重复，再固定解码设置检查高频模式。每个诊断都应有一个能验证或推翻当前猜测的最小对照，不要只凭曲线形状下结论。

训练和评估流程已经建立后，字符级 tokenizer 的局限就能用同一组预算来比较。最后一篇会说明 BPE 改变了哪些数量、哪些模型接口必须一起迁移，以及怎样避免不公平的结论。

字符级模型适合作为容易观察的教学基线，但它的 token 数、词表规模和上下文覆盖都与子词 tokenizer 不同。本节先说明 BPE 怎样合并 token，再比较序列长度和词表参数带来的取舍，最后对齐训练预算、重复实验和证据要求，说明要凭什么判断一种 tokenizer 是否更合适。

## 3.6 从字符级迁移到 BPE：tokenizer 与 checkpoint 的兼容性

### 3.6.1 BPE 改变的是 token 化，不是自回归目标

字符级 tokenizer 把 transformer 拆成许多字符；子词 tokenizer 可能把它表示为一个或多个片段。BPE 的核心操作是从初始符号开始，反复把高频相邻 pair 合并成新符号；这是 Sennrich 等人在机器翻译子词方案中采用的基本过程，具体 tokenizer 还会增加预切分和规范化等步骤：[原论文](https://arxiv.org/abs/1508.07909v5)。设当前 pair 集合为 $P$，pair 频次为 $c(a,b)$，一个简化的合并规则是：

```math
(a^*,b^*)=\arg\max_{(a,b)\in P}c(a,b)
```

把所有相邻的 $a^*,b^*$ 替换成 $a^*b^*$，直到达到词表目标或没有继续合并的收益。真实 byte-level BPE 还涉及字节映射、pre-tokenization、normalization、merge rank 和特殊 token；SentencePiece 是 tokenizer 工具，可以承载 BPE 或 Unigram，因此“使用 SentencePiece”本身并不唯一确定内部模型：[原论文](https://arxiv.org/abs/1808.06226)。

换 tokenizer 后，next-token 目标仍是：

```math
x_{j}=d_{s+j},\qquad y_{j}=d_{s+j+1}
```

变化的是 $d_{j}$ 的单位、序列长度、词表大小和 decode 规则。

### 3.6.2 序列节省与词表开销需要同时计算

若同一段文本在字符级和 BPE 级的长度分别为 $T_{c}$ 和 $T_{b}$，标准 full attention 的 score 矩阵规模比约为：

```math
R_{\mathrm{score}}=\frac{T_{b}^2}{T_{c}^2}
```

当 $T_{b}\lt T_{c}$ 时，序列相关的 attention 计算和中间显存会下降。但词表从 $V_{c}$ 变成 $V_{b}$ 后，embedding 参数量从 $V_{c}D$ 变成 $V_{b}D$，未绑权重的 lm head 还大约增加 $DV_{b}+V_{b}$。因此应分开记录序列计算量和词表参数量，而不是把单位不同的 FLOPs 与参数个数直接相加：

```math
(\Delta\mathrm{FLOPs}_{\mathrm{attention}},
\Delta N_{\mathrm{embedding+head}})
```

这里两个 $\Delta$ 都表示 BPE 相对字符级的差值。attention FLOPs 还要结合序列长度、kernel、dtype 和硬件才能换算成运行成本；embedding/head 的参数量则影响权重与优化器状态内存。小语料、小模型和超大词表组合在一起时，embedding 与 lm head 可能吞掉相当比例的参数预算。

### 3.6.3 使用现成 tokenizer 的接口

下面是 Hugging Face Transformers v5.17.0 tokenizer API 的接口示例。它需要安装 `transformers`、网络或本地缓存，不能在没有依赖和模型文件的环境中当作零依赖 demo 执行；代码只展示 tokenizer 接口，不加载模型：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
import torch
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
text = "hello transformer, hello language model"
ids = tokenizer.encode(text, add_special_tokens=False)
recovered = tokenizer.decode(ids)

vocab_size = len(tokenizer)
input_ids = torch.tensor([ids], dtype=torch.long)

print("token_count=", len(ids))
print("vocab_size=", vocab_size)
print("roundtrip=", recovered)
print("input_shape=", tuple(input_ids.shape))
```
整数 id 的具体值由 tokenizer artifact 决定，不应把某一次运行的 id 列表写成跨版本固定答案。`len(tokenizer)` 通常比 `tokenizer.vocab_size` 更适合表示当前可用的完整词表，尤其是在添加 special token 之后；Transformers 文档也要求扩容模型时传入完整 tokenizer 长度：[v5.17.0 Tokenizer API](https://huggingface.co/docs/transformers/v5.17.0/main_classes/tokenizer)。本段只演示接口，未固定 Hub 仓库的 `revision`；要复现实验，应锁定 commit hash 并保存 tokenizer artifact。

### 3.6.4 special token、padding 与 loss mask

连续 token 流切成固定长度 block 时不需要 padding。不同长度序列组成 batch 时才需要 pad token。下面的两段代码属于同一个 tokenizer 上下文，必须先完成 3.6.3 的加载。若把 EOS 复用为 PAD：

> 代码状态：静态审阅，未运行（2026-10-29）

```python
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
```
这只解决了“使用哪个 id 填充”的接口问题，不会自动告诉 attention 和 loss 哪些位置有效。带 padding 的 batch 还需要：

```math
\mathrm{attention\_mask}_{b,t}=0
\quad (t\in\mathcal{P}_{b})
```

为了避免在数学围栏里依赖文本命令，也可以把它写成集合约束：

```math
t\in\mathcal{P}_{b}\Longrightarrow
\mathrm{attention\_mask}_{b,t}=0,
\qquad
\mathrm{label}_{b,t}=-100
```

其中 $\mathcal{P}_{b}$ 是第 $b$ 条样本的 padding 位置集合，-100 是常见的 `ignore_index`；此处采用“1 表示可见、0 表示 padding”的 attention mask 约定，其他 API 的布尔语义要按目标版本核对。若 PAD id 与 EOS id 相同，不能只按 token id 把所有同 id 的 label 设为 -100，否则真实 EOS 目标也可能被屏蔽。应从样本长度或 tokenizer 生成的有效位置 mask 标出真正的 padding；Transformers v5.17.0 的 `DataCollatorForLanguageModeling(mlm=False)` 会按 `pad_token_id` 屏蔽标签，因此复用 EOS 时应检查它与所用数据整理器的组合行为：[固定版本源码](https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/data/data_collator.py#L3414-L3422)。EOS 兼作 PAD 时还要确认生成终止逻辑不会把批处理填充误当成真实结束信号。

### 3.6.5 模型和 checkpoint 的迁移点

从字符级模型迁移到 BPE，Transformer block 的 hidden shape 可以保持不变，但下面几项必须一起变化：

| 对象 | 字符级版本 | BPE 版本 |
| --- | --- | --- |
| 编码 | stoi 或字符 codec | tokenizer artifact |
| 词表大小 | len(chars) | len(tokenizer) |
| 输入 id | 字符 id | 子词/字节片段 id |
| 输出头 | Linear(D, V_char) | Linear(D, V_bpe) |
| 解码 | itos 拼接 | tokenizer.decode |
| checkpoint 元数据 | stoi/itos | tokenizer 文件、版本、配置、special ids |

如果加载一个已有模型后添加 special token，需要同步调整 embedding 和输出头；在 Hugging Face 模型中通常使用 `model.resize_token_embeddings(len(tokenizer))`，其接口要求给出完整词表长度：[Transformers v5.17.0 文档](https://huggingface.co/docs/transformers/v5.17.0/main_classes/tokenizer)。从零训练时直接以新词表大小初始化，不能把旧字符级权重的行号当作新 BPE 权重的语义。

checkpoint 应至少保存以下 tokenizer 信息：

```text
tokenizer.json 或等价完整 artifact
词表和 merge 规则
normalization / pre-tokenization 配置
special token 到 id 的映射
tokenizer 库和版本
词表大小
训练数据切分与编码配置
```

只保存一个本地路径不够，因为路径可能在另一台机器不存在，文件内容也可能被替换。tokenizer 是模型输入输出协议的一部分，不是训练脚本的可选装饰。

### 3.6.6 一个零依赖的 BPE 合并演示

下面手动给出 merge 规则，不是完整 BPE trainer；它只用来观察 token 数、右移标签和词表相关参数量。真实 BPE 的 merge 规则应由训练语料统计得到。

> 代码状态：静态审阅，未运行（2026-11-16）

```python
TEXT = "low lower lowest low lower transformer transformer low"
MERGES = [
    ("l", "o"),
    ("lo", "w"),
    ("low", "e"),
    ("lowe", "r"),
    ("lowe", "s"),
    ("lowes", "t"),
    ("t", "r"),
    ("tr", "a"),
    ("tra", "n"),
    ("tran", "s"),
    ("trans", "f"),
    ("transf", "o"),
    ("transfo", "r"),
    ("transfor", "m"),
    ("transform", "e"),
    ("transforme", "r"),
]
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]

def initial_symbols(text):
    return [character for character in text]

def apply_merges(tokens, merges):
    tokens = list(tokens)
    for left, right in merges:
        merged_tokens = []
        index = 0
        while index < len(tokens):
            pair = tokens[index:index + 2]
            if pair == [left, right]:
                merged_tokens.append(left + right)
                index += 2
            else:
                merged_tokens.append(tokens[index])
                index += 1
        tokens = merged_tokens
    return tokens

def make_vocab(tokens):
    vocab = {token: index for index, token in enumerate(SPECIAL)}
    for token in tokens:
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab

def encode(tokens, vocab):
    unknown = vocab["<unk>"]
    return [vocab.get(token, unknown) for token in tokens]

def decode(ids, inverse_vocab):
    return "".join(
        inverse_vocab[index]
        for index in ids
        if inverse_vocab[index] not in {"<pad>", "<bos>", "<eos>"}
    )

def vocab_dependent_params(vocab_size, d_model, tied=False, bias=True):
    embedding = vocab_size * d_model
    head = 0 if tied else vocab_size * d_model
    if bias:
        head += vocab_size
    return embedding + head

characters = initial_symbols(TEXT)
tokens = ["<bos>"] + apply_merges(characters, MERGES) + ["<eos>"]
vocab = make_vocab(tokens)
inverse_vocab = {index: token for token, index in vocab.items()}
ids = encode(tokens, vocab)
decoded = decode(ids, inverse_vocab)

block_size = 8
starts = [0, len(ids) - block_size - 1]
x = [ids[start:start + block_size] for start in starts]
y = [ids[start + 1:start + block_size + 1] for start in starts]

char_vocab_size = len(set(characters)) + len(SPECIAL)
bpe_content_tokens = apply_merges(characters, MERGES)
bpe_vocab_size = len(vocab)
d_model = 32

assert decoded == TEXT
assert all(row_x[1:] == row_y[:-1] for row_x, row_y in zip(x, y))
print("char_token_count=", len(characters))
print("bpe_content_token_count=", len(bpe_content_tokens))
print("compression_ratio=", round(len(bpe_content_tokens) / len(characters), 3))
print("roundtrip_ok=", decoded == TEXT)
print("x_shape=", (len(x), block_size))
print("shift_ok=", all(row_x[1:] == row_y[:-1] for row_x, row_y in zip(x, y)))
print("char_vocab_params=", vocab_dependent_params(char_vocab_size, d_model))
print("toy_bpe_vocab_params=", vocab_dependent_params(bpe_vocab_size, d_model))
```
这个 toy 实验没有证明手动 merge 规则优于字符级 tokenizer。它只把三个数量关系显式化：合并可以缩短序列，词表大小会改变 embedding/head 参数，next-token 的右移关系并不会因为 tokenizer 类型改变。

### 3.6.7 BPE 迁移时的验证顺序

迁移不应只替换 encode 函数然后立即训练。更稳妥的顺序是：

1. 对一小段固定文本执行 encode/decode，记录 normalization 之后的结果；
2. 检查所有 id 小于 len(tokenizer)；
3. 检查 x/y 的 shift 和最后一个窗口边界；
4. 检查 vocab_size、embedding 行数和 lm head 输出类别一致；
5. 检查 special token、padding side、attention mask 和 loss mask；
6. 用相同 token 预算，而不是相同字符数，比较训练曲线；
7. 从 checkpoint 恢复并验证 tokenizer 复原；
8. 用固定 prompt 和固定解码配置比较输出。

如果第 3 步失败，问题在数据窗口；如果第 4 步失败，问题在模型接口；如果第 8 步出现差异，才有资格讨论 tokenizer 对生成质量的影响。

做个简单估算，看看两方面的代价：若字符序列长 8、BPE 序列长 3，full attention 的 score 元素数会从 $8^2=64$ 降到 $3^2=9$；但若词表从 4 项扩大到 20 项、 $D=16$，embedding 参数会从 64 增至 320，未共享的输出头还要再算一份投影。序列变短不一定让总成本下降，实际还要测吞吐、推理延迟和内存。

旧 checkpoint 的 embedding 行绑定旧 token id 的含义。新 BPE 的 id 0 不一定代表旧字符级的 id 0；只换 tokenizer 文件、让张量 shape 对齐，并不能让旧行获得新语义。迁移通常要重新初始化 embedding 和输出头，或设计并评估显式映射。保存模型时，应把 tokenizer artifact 与权重作为一个版本对，记录 revision/hash、special token、padding side、normalization、pre-tokenization 和 merge 配置；只记模型名称或本地路径不足以复原输入输出协议。

最后用代表性数据验证切分收益，而不是只看平均 token/字符比。按语言、代码、空白、标点和稀有字符串分桶，记录压缩比、未知/特殊 token 行为、原文覆盖量、最大长度截断率，以及 embedding/head 参数。roundtrip 样例还应覆盖大小写、空格、换行和 Unicode 组合字符；若 normalization 会合并文本形式，去重和评估也应采用同一约定。这样才能判断较短序列是否换来了真实吞吐收益，同时没有让某类样本更容易被截断。

## 3.7 公平比较与可复现实验：把“小 GPT”变成可复查的实验

### 3.7.1 训练步数不是完整预算

若每个 optimizer update 使用 $B$ 个样本、每个样本包含 $T$ 个 token，训练 $S$ 步，名义处理 token 位置数为：

```math
N_{\mathrm{seen}}=BTS
```

梯度累积 $G$ 个 micro-batch、数据并行设备数为 $R$ 时，可近似写为：

```math
N_{\mathrm{seen}}=B_{\mathrm{micro}}TGRS
```

比较字符级和 BPE 级时，如果都训练 1000 个 step，但每 step 的 token 数不同，loss 差异同时包含 tokenizer 和预算差异。至少要准备两种比较：

| 比较方式 | 固定什么 | 能回答什么 | 局限 |
| --- | --- | --- | --- |
| 固定 optimizer steps | 更新次数 | 相同更新次数下的优化轨迹 | token 预算可能不同 |
| 固定 token budget | 看到的 token 数 | 相同数据暴露量下的效率 | step 数、评估频率不同 |
| 固定 wall-clock | 时间和硬件 | 实际吞吐与成本 | 受系统噪声影响 |
| 固定参数量 | 模型容量 | tokenizer 对预算的取舍 | 词表和 hidden size 需联动 |

报告中应说明使用哪一种公平性定义，而不是把“同样训练 40 步”直接称为公平比较。比如 A 使用 $B=8,T=32,S=100$，处理 $25{,}600$ 个 token 位置；B 使用 $B=16,T=64,S=100$，处理 $102{,}400$ 个，是 A 的 4 倍。随机窗口可能重复，因此这是处理量，不是唯一 token 数。若 B 的验证 loss 更低，它看到的训练位置也更多，不能把差异简单说成 tokenizer 带来的。

### 3.7.2 一个最小消融矩阵

不同对照回答不同问题，最好分开看：

```text
A：字符级，D=32，T=64，固定 optimizer steps
B：BPE，D=32，T=64，和 A 使用相同 steps
C：字符级，D=32，token budget 与 B 相同
D：BPE，调小 D，使 embedding + head 参数接近 A，并使用相同 token budget
```

每个条件至少记录：参数量、词表大小、平均 token 长度、每秒 token 数、训练/验证 loss、PPL、固定 prompt 输出、重复率和 checkpoint 恢复结果。这样才能区分“序列更短带来的 attention 收益”“词表参数增加带来的代价”和“训练预算不同造成的差异”。

### 3.7.3 证据等级

本章实验的结论可以分成三层：

1. **接口事实**：embedding 接收整数 id，交叉熵接收 logits 与类别标签，checkpoint 可以保存 state dict；这些应以目标版本官方文档为准。
2. **局部实现事实**：本章代码的 shift、shape、mask、top-p 候选和 checkpoint roundtrip 断言通过；这只说明教学实现符合这些局部要求。
3. **模型能力事实**：loss、PPL、生成质量和 tokenizer 选择在目标数据上的效果；这需要固定实验、重复运行、分桶评估和适当基线。

把第一层或第二层证据写成第三层结论，是小模型教学中最常见的逻辑跳跃。一个 assert logits.shape == ... 不能证明模型理解语言；一段生成文本像训练语料，也不能证明它具有可迁移的知识。

### 3.7.4 读者可以复现所需的实验材料

一个完整的 mini-GPT 实验目录可以包含：

```text
data_manifest.json       原始数据、hash、切分和 token 统计
tokenizer/               tokenizer artifact 与版本
config.json              模型、优化器、预算和设备配置
train.py                 训练入口
evaluate.py              固定评估集和生成配置
checkpoints/last.pt      最近训练状态
checkpoints/best.pt      验证指标最优状态
logs/train.csv           loss、token budget、耗时
samples/                 带 step 和解码配置的生成样例
report.md                结果、消融、失败原因和剩余不确定性
```

目录本身不是工程质量的证明；它的价值在于让一次训练可以被别人重新定位。尤其是 tokenizer、数据切分和 checkpoint 元数据缺失时，单独保留模型权重往往无法解释输出。

### 3.7.5 一次完整的复盘问题

完成一次训练后，可以围绕以下因果问题复盘：

- 如果 y=x，loss 是否仍然下降？下降说明了什么，不能说明什么？
- 如果关闭 causal mask，训练 loss 会如何变化？这是否构成信息泄漏？
- 如果只加载模型权重而不加载 AdamW 状态，恢复后的曲线是否相同？
- 如果把 tokenizer 换掉但保留旧 checkpoint，哪一个接口首先失配？
- 如果验证 loss 最低的 checkpoint 生成更差，是否可能是 token loss 与任务指标不一致？
- 如果 top-p 输出更丰富，是否同时检查了格式、事实性和重复率？

这些问题把代码操作变成可以检查的判断。小 GPT 的价值不是提供一个缩小版的生产模型，而是让读者能在可控规模上观察数据、目标、优化和解码之间的关系。

### 3.7.6 把观察写成有边界的结论

固定 token budget 与固定时间回答不同问题。假设 A 每秒处理 1,000 个 token，B 每秒处理 700 个，处理 100 万 token 的纯训练时间分别约为 16.7 分钟和 23.8 分钟，还没有计入评估与 checkpoint I/O。若关心固定数据暴露，比较相同 token 数后的质量；若关心成本，比较相同时间或费用内达到的效果，并记录实际处理量。

复现清单应固定代码 revision、数据与切分 hash、tokenizer artifact、模型配置、token budget、batch/梯度累积、优化器与 scheduler、评估窗口、采样参数、软件和硬件。记录 seed 不等于保证逐位相同：非确定算子和并行归约仍可能造成差异。对小差异要重复运行；例如 A 三个 seed 的验证 loss 为 1.02、0.98、1.00，B 为 0.97、1.03、0.99，不能只挑 B 的最低值宣称胜出。三次运行也不一定足够，只能让随机波动更可见。复现研究同样指出 prompt、实现细节和报告方式会影响结果复核：[Biderman 等](https://arxiv.org/abs/2405.14782v3)。

结论可按“条件—观察—解释—边界”组织：在固定 tokenizer revision、相同 100 万训练 token 和同一小模型下，BPE 每步耗时更低；验证 loss 差异仍落在三个 seed 的波动范围内，因此目前只能报告效率观察，不能断言任务质量提高。随后按任务类别列出质量、吞吐、内存和失败样例；若要推广结论，还需要更多数据或独立复跑。这样读者能看出这项实验支持什么，也能看出它还没有证明什么。

交付时保存可定位条件的命令、依赖版本、下载数据/模型的 revision 或 hash、启动参数、工作目录和预期产物。若语料不能公开，应给出获取条件、切分脚本和脱敏统计；失败运行与超预算记录也应保留。第三方在独立环境复跑，才构成独立复核；在同一个进程里重复调用不能替代它。

---

## 本章面试题

**Q1：训练语言模型时输入和标签怎样错开？为什么要按文档切分再编码？**
回答要点：输入序列取 x_0..x_{T-1}，标签取 x_1..x_T（同序列右移一位），位置 t 预测下一个 token；特殊 token/EOS 和 padding 要按约定处理。按文档切分再编码可避免把不同文档拼成无边界长串、让模型学到虚假的跨文档续写；切分、词表拟合和评估集隔离也要在 tokenizer 前明确。

**Q2：如何从随机起点构造 next-token batch？一个样本的 shape 是什么？**
回答要点：在大 token 流/分文档语料中随机或按 epoch 取连续窗口 [start, start+T]，inputs=ids[start:start+T]，labels=ids[start+1:start+T+1]；形状通常 input_ids/labels 都是 [B,T]，logits 为 [B,T,V]，逐 token 交叉熵后按有效 token 平均。要检查窗口不跨文档/EOS 边界或按约定处理，并避免与验证集重复。

**Q3：最小 GPT 的前向经过哪些 shape？因果 attention 的数学对象是什么？**
回答要点：ids [B,T]→embedding [B,T,D]（+位置）→每层 Pre-LN/attention/FFN，Q/K/V [B,H,T,d_h]，attention 分数 [B,H,T,T] 经 causal mask+softmax→拼接回 [B,T,D]→输出 head [B,T,V]；因果 attention 是下三角可见的加权聚合，位置 t 只依赖 ≤t，因此训练可并行、推理要逐 token 并缓存 K/V。

**Q4：Pre-LN block 的参数量怎么估算？训练循环每一步更新了什么？**
回答要点：常见 block：attention Q/K/V/O 约 4D²，FFN 两矩阵约 8D²（或 SwiGLU 约 8/3D 中间宽的三矩阵同量级），加 norm/bias；每步训练顺序是取 batch→forward→loss（按有效 token 平均）→backward 累积梯度→clip（可选）→optimizer.step→zero_grad→更新日志/step/scheduler。要记录 step 定义（optimizer 更新 vs micro-batch）和有效 token 数。

**Q5：交叉熵的 token 平均口径为什么会影响训练和比较？**
回答要点：若先每条序列平均再平均 batch，长/短序列权重相同；若对 batch 内所有有效 token 求平均，长序列权重更高；mask 掉 pad、prompt 或无效位置也会改变分母。训练 loss、验证 loss、perplexity 必须用同一 tokenizer/口径，否则比较无意义；要记录有效 token 数和每桶样本权重。

**Q6：为什么训练好的小 GPT 生成还需要单独的解码协议？**
回答要点：训练是 teacher forcing 并行算每个位置的条件概率；生成时没有未来 token，需要从最后一步分布采样/贪心选择、把新 token 接到上下文、更新 KV 并决定停止（EOS/最大长度）。训练/生成的上下文分布不同、解码参数（温度/top-k）会改变输出，所以 loss 好不代表生成稳定或质量好，需单独看生成样例/失败。

**Q7：Temperature、top-k 和 top-p 分别在改什么？会改变模型的训练目标吗？**
回答要点：Temperature 用 logits/T 改变分布尖锐程度；top-k 只保留概率最高的 k 个候选再归一化；top-p 按累计概率阈值保留最小集合。它们都是解码策略，不改变模型参数/训练目标；温度/采样会改变输出的多样性、重复与错误率，因此评估要固定解码配置并报告方差。

**Q8：贪心解码、随机采样和 beam search 的取舍是什么？怎样定位解码 bug？**
回答要点：贪心每步取最大概率，确定但易重复/局部最优；随机采样增加多样性但可能不稳定/错误多；beam 保留多条候选追求更优序列，但成本高且可能倾向通用/短序列。定位 bug：检查 logits 是否被 mask 错、温度是否导致除零、top-k/top-p 边界、EOS 是否处理、生成是否与 KV cache 一致，用固定种子/小词表手算对照。

**Q9：checkpoint 为什么不能只保存模型权重？“best”和“last”分别是什么？**
回答要点：完整训练状态还含 optimizer 状态、scheduler step、随机数、数据进度/epoch、grad scaler、训练 step/配置；只存权重续训后优化器和学习率会从初始状态开始，曲线跳变/不可复现。“best”是按验证指标选择的快照，“last”是最近一步状态，可能用于恢复训练或继续探索；两者用途不同，且 best 选择本身会过拟合验证集。

**Q10：step 的定义为什么必须写进代码？恢复训练要核对哪些状态？**
回答要点：一个 optimizer.step 更新参数算一个训练 step，但 gradient accumulation 时一个 step 可能包含多个 micro-batch；若日志/scheduler/checkpoint 对 step 口径不一致，学习率与恢复会错位。恢复要核对模型参数、optimizer/scheduler 状态、step/epoch、RNG、dataloader 位置、grad scaler、并行/精度/配置版本，并做短步对比验证。

**Q11：训练 loss 曲线的四种典型形态分别可能是什么原因？**
回答要点：①不降/平台：LR 太小、标签/mask 错、梯度断/参数未加入优化、数据问题；②慢降或抖动：LR/优化器/batch 噪声、归一化/初始化；③spike/发散：LR 太大、脏 batch、精度溢出/NaN、数值不稳；④训练降验证升：过拟合或分布差异/污染。要结合梯度范数、有效 token、数据和模型检查，不凭曲线单点判断。

**Q12：从字符级迁移到 BPE 时，模型和 checkpoint 的兼容性要注意什么？**
回答要点：BPE 改变 tokenizer 词表/序列长度/特殊 token/编码边界，旧模型的 embedding、LM head 尺寸和位置语义都不再对应；需要新词表下重新初始化或映射权重、继续训练，并重新验证 tokenization/截断/特殊 token/loss mask。比较 perplexity 不可跨 tokenizer 直接做，应用相同文本/任务的成功率、token/字符成本和生成质量比较，保存 tokenizer 与模型版本绑定。 ## 延伸阅读：原始论文与官方接口 本章的实现与结论应结合目标版本文档复核。论文描述的是方法或实验条件，官方文档描述的是接口语义，本文的 toy 数字和生成样例只属于教学构造。 1. Vaswani 等，Attention Is All You Need：<https://arxiv.org/abs/1706.03762>。Transformer、scaled dot-product attention、multi-head attention 和位置表示。 2. PyTorch 2.12 `nn.Embedding`：<https://docs.pytorch.org/docs/2.12/generated/torch.nn.Embedding.html>。整数索引、padding 行和 embedding 查表。 3. PyTorch 2.12 `F.cross_entropy`：<https://docs.pytorch.org/docs/2.12/generated/torch.nn.functional.cross_entropy.html>。未归一化 logits、类别索引、形状和 ignore_index。 4. PyTorch 2.12 AdamW：<https://docs.pytorch.org/docs/2.12/generated/torch.optim.AdamW.html>。优化器状态与解耦 weight decay。 5. PyTorch 2.12 `Module.train`/`Module.eval` 与 `torch.no_grad`：<https://docs.pytorch.org/docs/2.12/generated/torch.nn.Module.html>、<https://docs.pytorch.org/docs/2.12/generated/torch.no_grad.html>。训练/评估模式与自动求导是两个独立控制。 6. PyTorch 2.12 `torch.save` 与 `torch.load`：<https://docs.pytorch.org/docs/2.12/generated/torch.save.html>、<https://docs.pytorch.org/docs/2.12/generated/torch.load.html>。状态保存、加载及 `weights_only` 接口。 7. PyTorch 2.12 数据加载：<https://docs.pytorch.org/docs/2.12/data.html>。Dataset、DataLoader 和批处理接口。 8. PyTorch 2.12 `multinomial`：<https://docs.pytorch.org/docs/2.12/generated/torch.multinomial.html>。按权重抽样。 9. Hugging Face Transformers v5.17.0 tokenizer API：<https://huggingface.co/docs/transformers/v5.17.0/main_classes/tokenizer>。预训练 tokenizer 的编码、解码、词表长度和 special token。 10. Hugging Face Transformers v5.17.0 tokenization algorithms：<https://huggingface.co/docs/transformers/v5.17.0/tokenizer_summary>。BPE、Unigram 和 WordPiece 的区别与机制概述。 11. Sennrich 等，Neural Machine Translation of Rare Words with Subword Units：<https://arxiv.org/abs/1508.07909v5>。特定机器翻译设置中的 BPE 子词切分方法。 12. Holtzman 等，The Curious Case of Neural Text Degeneration：<https://arxiv.org/abs/1904.09751v2>。nucleus sampling 与开放式生成退化。 13. Kudo 与 Richardson，SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing：<https://arxiv.org/abs/1808.06226>。SentencePiece 工具支持的子词建模方式及原始文本处理。

---

## 延伸阅读与证据边界

本章的实现与结论应结合目标版本文档复核。论文描述的是方法或实验条件，官方文档描述的是接口语义，本文的 toy 数字和生成样例只属于教学构造。

1. Vaswani 等，Attention Is All You Need：<https://arxiv.org/abs/1706.03762>。Transformer、scaled dot-product attention、multi-head attention 和位置表示。
2. PyTorch 2.12 `nn.Embedding`：<https://docs.pytorch.org/docs/2.12/generated/torch.nn.Embedding.html>。整数索引、padding 行和 embedding 查表。
3. PyTorch 2.12 `F.cross_entropy`：<https://docs.pytorch.org/docs/2.12/generated/torch.nn.functional.cross_entropy.html>。未归一化 logits、类别索引、形状和 ignore_index。
4. PyTorch 2.12 AdamW：<https://docs.pytorch.org/docs/2.12/generated/torch.optim.AdamW.html>。优化器状态与解耦 weight decay。
5. PyTorch 2.12 `Module.train`/`Module.eval` 与 `torch.no_grad`：<https://docs.pytorch.org/docs/2.12/generated/torch.nn.Module.html>、<https://docs.pytorch.org/docs/2.12/generated/torch.no_grad.html>。训练/评估模式与自动求导是两个独立控制。
6. PyTorch 2.12 `torch.save` 与 `torch.load`：<https://docs.pytorch.org/docs/2.12/generated/torch.save.html>、<https://docs.pytorch.org/docs/2.12/generated/torch.load.html>。状态保存、加载及 `weights_only` 接口。
7. PyTorch 2.12 数据加载：<https://docs.pytorch.org/docs/2.12/data.html>。Dataset、DataLoader 和批处理接口。
8. PyTorch 2.12 `multinomial`：<https://docs.pytorch.org/docs/2.12/generated/torch.multinomial.html>。按权重抽样。
9. Hugging Face Transformers v5.17.0 tokenizer API：<https://huggingface.co/docs/transformers/v5.17.0/main_classes/tokenizer>。预训练 tokenizer 的编码、解码、词表长度和 special token。
10. Hugging Face Transformers v5.17.0 tokenization algorithms：<https://huggingface.co/docs/transformers/v5.17.0/tokenizer_summary>。BPE、Unigram 和 WordPiece 的区别与机制概述。
11. Sennrich 等，Neural Machine Translation of Rare Words with Subword Units：<https://arxiv.org/abs/1508.07909v5>。特定机器翻译设置中的 BPE 子词切分方法。
12. Holtzman 等，The Curious Case of Neural Text Degeneration：<https://arxiv.org/abs/1904.09751v2>。nucleus sampling 与开放式生成退化。
13. Kudo 与 Richardson，SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing：<https://arxiv.org/abs/1808.06226>。SentencePiece 工具支持的子词建模方式及原始文本处理。
