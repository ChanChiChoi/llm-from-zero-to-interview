# 第 10 章：O(n²) Attention 的计算与显存瓶颈

上一章说明了 Transformer 为什么能并行处理一段输入。本章从一个工程问题开始：给模型 32K 长度的输入，attention 会产生多少交互？这些交互要占多少计算和显存？答案取决于模型形状，也取决于实现是否把中间矩阵真的写到显存里。

读完本章，你应能拿到一组张量形状，估算 attention 的主要计算量和中间存储，解释 FlashAttention 改善了什么，并区分训练、prefill 和逐 token decode 的成本。本章的公式是估算工具，不是 GPU 实测时间预测器。

## 10.1 先算一个 32K 输入：显存账为什么会吓人

先设一个用于估算的例子：batch size 是 1，query head 有 32 个，输入有 32768 个 token。暂时只看一种最直接的 dense attention 实现：每个 query 都和每个 key 算一次匹配分数。

一个 head 要处理 32768 × 32768 个 query-key 位置对；32 个 head 合起来是：

~~~math
32768^2\times 32
=34{,}359{,}738{,}368
\approx 343.6\text{ 亿个位置对}
~~~

若实现把每个 BF16 匹配分数都写成一张完整矩阵，每个元素占 2 bytes，这张矩阵的 payload 约为 64 GiB。softmax 后的概率矩阵如果也同时保留，再加约 64 GiB。此处还没算模型权重、Q/K/V、输出、其他层的激活和运行时开销。这个实现自然很难放进常见 GPU 的显存。

这笔账有一个重要前提：实现显式保存了完整的匹配分数或概率矩阵。它不能直接证明 attention 算子一定要额外占 64 GiB。先看清这些数字对应的张量，再推广成一般公式。

设 batch size 为 $B$，query head 数为 $H_q$，query 长度为 $T_q$，key/value 长度为 $T_k$，每个 head 的维度为 $d_h$。常见张量形状是：

~~~math
Q\in\mathbb{R}^{B\times H_q\times T_q\times d_h},\qquad
K,V\in\mathbb{R}^{B\times H_{kv}\times T_k\times d_h}
~~~

每个 query-key 位置对会产生一个匹配分数，所以分数矩阵的形状是：

~~~math
S\in\mathbb{R}^{B\times H_q\times T_q\times T_k}
~~~

每个位置对都需要沿 head 维度做点积。普通多头注意力中 $H_{kv}=H_q$；GQA/MQA 中 K/V head 更少，但多个 query head 会映射到共享的 K/V head。因而匹配分数仍按 query head 数计，而 KV cache 的大小则按 K/V head 数计。结构差异见[第四章](04-mha-mqa-gqa-mla的演进与trade-off.md)，推理缓存见[第十一章](11-kv-cache长上下文推理和显存增长问题.md)。

一般情况下，dense attention 的位置对数量为：

~~~math
N_{\mathrm{pair}}=B H_q T_q T_k
~~~

在 self-attention 中，$T_q=T_k=T$，于是位置对数量随 $T^2$ 增长。交互数量告诉我们要计算多少次匹配，却还不能回答中间结果会不会被保存；这是两本不同的账。

## 10.2 把位置对换算成计算量，再看它和整层的关系

每个 query-key 位置对要做一次 $d_h$ 维点积，之后还要用得到的权重加权汇总 value。若把一次乘加记为 2 FLOPs，这两次主要矩阵乘的估算是：

~~~math
F_{QK}\approx 2B H_qT_qT_kd_h,\qquad
F_{PV}\approx 2B H_qT_qT_kd_h
~~~

~~~math
F_{\mathrm{attn}}\approx 4B H_qT_qT_kd_h
~~~

回到上一节的例子，再假设每个 head 的维度 $d_h=128$，只计算 $QK^\top$ 和 $PV$，一次前向约为 17.6 TFLOPs。这里没有包括 Q/K/V/O projection、softmax、mask、归一化、前馈网络、反向传播和其他层。它回答的是“主要 attention 矩阵乘要做多少运算”，不是“这一层要跑多少毫秒”。

为什么要特意划清边界？同一组 FLOPs 在不同 GPU、不同数据类型、不同 kernel 和不同 batch 形状上，实际运行时间可能不同。计算还可能受到显存带宽、kernel 启动、并行效率和算子融合影响。要估算墙钟时间，必须在目标设备和目标形状上 benchmark 或 profile；不能从 $O(T^2)$ 单独推算。

还可以用它判断哪一部分值得优化。标准 FFN 的两个矩阵乘，粗略需要 $4T d_{\mathrm{model}}d_{\mathrm{ff}}$ FLOPs；标准多头 attention 的 $QK^\top$ 和 $PV$ 粗略需要 $4T^2d_{\mathrm{model}}$ FLOPs。只比较这两项，交点在 $T\approx d_{\mathrm{ff}}$ 附近；实际整层还包括 projection、归一化和其他运算，因此要按目标模型测量。这个比较可以帮助提出 profiling 问题，不能替代 profiling。

存储账则要问实现实际保留了哪些张量。若一张 score 或 probability 矩阵有 $N_{\mathrm{pair}}$ 个元素，每个元素占 $s$ bytes，它的大小为：

~~~math
M=N_{\mathrm{pair}}s
~~~

32K 例子用 $s=2$ 得到的 64 GiB，是完整矩阵的大小，不是 attention 所有输入输出的总和，也不是任何优化 kernel 必然需要的显存。读到“attention 显存是平方级”时，应该追问：说的是位置对数量、显式分数/概率矩阵，还是整次训练的峰值显存？[Rabe 与 Staats](https://arxiv.org/abs/2112.05682)分析了不必以二次额外内存计算精确 attention 的方法；FlashAttention 则通过分块降低显存读写和中间存储。[原论文](https://arxiv.org/abs/2205.14135)

## 10.3 FlashAttention：先看加权平均，再看分块公式

假设要根据相关性分数，把三个 value 合成一个输出。softmax 把分数转换成权重，再按权重求加权平均。若权重分别是 1、1、6，value 分别是 0、2、4，正确输出是：

~~~math
\frac{1\times0+1\times2+6\times4}{1+1+6}=3.25
~~~

如果把前两个 value 先求一个局部平均，得到 1；第三个 value 自己的局部平均是 4；再把 1 和 4 不加区分地平均，会得到 2.5。错误的原因是丢掉了每一块占了多少权重。分块 attention 必须同时保留“权重总量”和“加权 value 总量”，最后才能合并正确。

这也是 FlashAttention 分块计算时要解决的问题。对一个 query 行，把 key 分成若干块。每读入一块，就更新三个状态：当前已见分数的最大值 $m$、稳定 softmax 的权重总量 $\ell$、以及加权 value 总和 $u$。减去最大值是为了避免直接计算过大的指数。若新块里经过 mask 的分数为 $s_j$，更新规则是：

~~~math
m'=\max\left(m,\max_j s_j\right),\qquad
a=\exp(m-m'),\qquad
p_j=\exp(s_j-m')
~~~

~~~math
\ell'=a\ell+\sum_j p_j,\qquad
u'=au+\sum_jp_jv_j
~~~

完成更新后，用 $m',\ell',u'$ 取代旧状态；所有 key 块都处理完，输出为 $u/\ell$。初始化时 $m=-\infty$、$\ell=0$、$u=0$。如果一个 tile 对当前 query 全部不可见，就跳过这个 tile；每个有效 query 仍需至少有一个可见 key。

在公式中，$a$ 是旧结果的修正系数：如果新块的最大分数更大，旧的权重和与加权和都要按同一个新基准缩放。上面的三个权重例子是为理解合并而设的简单正权重；在线更新则用最大值平移保证数值稳定。在线 softmax 的来源可见 [Milakov 与 Gimelshein](https://arxiv.org/abs/1805.02867)，FlashAttention 将这种在线归一化与 GPU 分块结合，避免把完整的分数/概率矩阵反复写入 GPU 高带宽显存。[FlashAttention 原论文](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html)

它改变的是数据怎么分块、搬运和保存，不是 dense attention 要考虑哪些 query-key 交互。对同一组 Q/K/V，FlashAttention 仍计算同一个 full softmax attention；浮点累加顺序不同可能带来舍入差异，因此“数学上精确”不等于逐位相同。反向传播可以保存较少的行级统计，再重算局部 tile 来求梯度；这用额外计算换取较少的 attention 中间存储。训练峰值仍需把权重、梯度、optimizer state、其他层激活和工作区一起算上。

工程上可把这几件事分开说：

- dense attention 的 query-key 交互仍然是平方级；FlashAttention 主要减少中间矩阵物化和显存数据搬运。
- causal kernel 可能跳过完全被 mask 的 tile；是否少算、少搬运多少，取决于具体实现和输入形状。
- 稀疏 attention 改变可见连接图；近似 attention 改变计算方法或结果近似。
- 框架接口可能根据设备和输入条件选择不同后端。以 PyTorch 的 [scaled dot-product attention 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)为例，API 会在可用实现中调度；需要确认目标环境实际采用了哪个后端，而不是只看 API 名称。

## 10.4 Causal mask 少算了哪些位置，又没有保证什么

causal self-attention 让第 $i$ 个位置读取当前位置和之前的位置。用长度为 4 的序列做一个小例子：

~~~math
\begin{bmatrix}
1&0&0&0\\
1&1&0&0\\
1&1&1&0\\
1&1&1&1
\end{bmatrix}
~~~

可见位置共有 $1+2+3+4=10$ 个；没有 causal 限制时，矩阵有 $4^2=16$ 个位置。一般长度为 $T$ 时，可见 pair 数为：

~~~math
N_{\mathrm{causal}}=\frac{T(T+1)}{2}
~~~

这大约是 full attention 的一半，但仍按 $T^2$ 增长。若实现仍分配完整 $T\times T$ 分数矩阵，矩阵形状并没有变小；能跳过哪些 tile、实际节省多少时间，还取决于 kernel 如何处理 mask、tile 大小和硬件。没有目标设备的 profile 时，只报告理论可见位置数，不把它说成运行时间或峰值显存减半。

## 10.5 训练、prefill 和 decode 的 query 长度不同

做成本估算时，先问模型处于哪一个阶段。训练、读入 prompt 的 prefill、逐 token 生成的 decode，形状和数据流不同。

| 阶段 | query 与 key 长度 | attention 的主要工作 | 额外要看的工程成本 |
| --- | --- | --- | --- |
| 训练 | 通常 $T_q=T_k=T$ | 一次并行计算整段序列的 attention | backward、各层激活、梯度和 optimizer state |
| Prefill | prompt 长度 $n$，通常 $T_q=T_k=n$ | 一次读入 prompt，构建后续生成需要的 K/V | prompt 变长时 pair 增长；首 token 延迟还受排队、批处理和调度影响 |
| Decode 单步 | $T_q=1$，历史 key 长度约为 $t$ | 当前 query 读取已有历史 K/V | 每个新 token 都要读历史状态；KV cache 的容量和带宽见[第十一章](11-kv-cache长上下文推理和显存增长问题.md) |

训练和 prefill 都会一次处理许多 query；decode 每步只有一行 query，但这行会读取越来越长的历史。若 prompt 有 $n$ 个 token，decode 阶段再处理 $m$ 个新增 token 位置（每一步先把当前 token 的 K/V 加入 cache，再用它的 query 读取历史），第 $j$ 行的 key 长度为 $n+j$。这些 decode 行的交互总数约为：

~~~math
N_{\mathrm{decode}}\approx B H_q
\left(mn+\frac{m(m+1)}{2}\right)
~~~

例如在 32K prompt 后处理 1000 个新增 token 位置，每层仍要为每个新位置读取数万历史位置；不能因为单步 $T_q=1$，就认为整个生成过程只有很少工作。首个采样 token 通常由 prefill 末位置的 logits 给出；上式从后续 decode query 行开始计数，只估算 attention 位置对，不包括 KV 实际字节数、请求长度不齐、批调度和其他层计算。

训练侧优化要关注每步算力和峰值显存；prefill 侧要关注长输入处理与首 token 延迟；decode 侧常要进一步检查 KV cache 的容量和读取带宽。相同的“attention 慢”描述，可能指三种不同瓶颈，排查前先把阶段和指标说清楚。

## 10.6 不同的长序列方案分别改了什么

几类方案都可能被称为“高效 attention”，但它们动的地方不同。可以先分清：保留原有交互、减少数据搬运；限制可见位置；还是用近似计算代替原算子。

| 路线 | 它改变什么 | 其他维度固定时的序列长度项 | 评估时要确认 |
| --- | --- | --- | --- |
| Dense full attention | 保留所有允许的 query-key pair | 计算约为 $O(T^2d_h)$ | 中间分数/概率矩阵是否被物化 |
| FlashAttention | 分块计算同一 dense attention，减少中间写入和 HBM/SRAM 搬运 | 位置交互计算仍约为 $O(T^2d_h)$ | 目标后端是否支持当前 dtype、mask、head dimension 和形状 |
| Local/sparse attention | 只连接窗口、块或指定的全局位置 | 固定窗口 $w$ 时约为 $O(Twd_h)$，全局连接还会增加对应成本 | 连接图已改变；稀疏布局是否被 kernel 高效利用 |
| Low-rank sequence projection | 把 K/V 的序列维投影到较短表示 | 固定投影长度时可随 $T$ 线性增长 | 低秩假设、投影长度、任务和误差 |
| Kernel feature map | 用有限维特征近似 softmax kernel，并重排聚合 | 固定特征维度时可随 $T$ 线性增长 | 近似误差、数值稳定、因果实现及任务结果 |

[Longformer](https://arxiv.org/abs/2004.05150)组合局部窗口和任务相关的全局连接；[Linformer](https://arxiv.org/abs/2006.04768)研究低秩序列投影；[Performer](https://arxiv.org/abs/2009.14794)以随机特征近似 softmax kernel。它们的论文展示的是特定方法、数据和实验设置，不构成“对所有任务都更快或效果更好”的保证。局部/稀疏模式由[第十九章](19-Sliding-Window与稀疏注意力.md)展开；线性 attention 的核技巧由[第二十四章](24-Linear-Attention基本思想与核技巧.md)展开。

Big-O 用来比较增长趋势，不包含 GPU kernel 效率、启动开销和数据搬运。评估时要固定模型、任务、mask、序列长度分布、dtype、硬件、框架后端和 benchmark 口径；质量评估则要补上长距离检索、复制、汇总等目标任务。复杂度更低，不自动意味着目标环境更快，也不能保证近似方法保留了当前任务需要的信息。

## 10.7 把估算变成一次可复核的工程判断

遇到 attention 显存或时延问题，可以按下面的顺序建立成本账：

1. **确定阶段与形状。** 记录 $B,H_q,H_{kv},T_q,T_k,d_h$，说明是训练、prefill、decode、self-attention 还是 cross-attention。
2. **先数交互，再估计算力。** 用 $BH_qT_qT_k$ 数位置对；再用两个矩阵乘的估算式计算 FLOPs，并写清楚哪些运算没有算进去。
3. **按实际张量估显存。** 确认实现是否物化 score/probability、使用的 dtype、是否保留反向传播状态；不要把一个中间矩阵的字节数说成整模型峰值。
4. **在目标环境量时延。** 记录硬件、batch、序列分布、mask、dtype、kernel/backend 和计时范围。理论 pair 数帮助解释结果，profile 才能指出时间落在哪里。
5. **选择与瓶颈对应的改动。** 若问题是中间矩阵和显存搬运，检查 FlashAttention 类后端；若问题是 KV cache 容量或读取，转到[第十一章](11-kv-cache长上下文推理和显存增长问题.md)；若任务允许改变可见连接或使用近似，再评估稀疏或线性 attention，并单独验证效果。

面试时可以用一个可核对的结论收尾：“32K、32 个 query heads 的 dense attention 有约 343.6 亿个位置对；按 BF16 显式保存完整分数矩阵约需 64 GiB，所以朴素物化不可行。FlashAttention 通过分块和在线 softmax 避免保存整张矩阵并减少显存读写，但 dense pair 计算仍是平方级。实际耗时和峰值要用目标硬件、后端、mask 与序列形状 profile；decode 还要单独算历史 KV 的容量和带宽。”

这段回答同时交代了形状、假设、优化边界和验证方法。下一章将沿着最后一项，专门计算自回归推理中的 KV cache。

## 本章面试题

**Q1：O(n²) Attention 的 n² 来自哪里？**
回答要点：序列长度 n 时，每个查询位置都要与所有可见 key 计算分数，形成 n×n 的注意力矩阵（训练）或每步与 n 个 key 交互（推理）。QK 点积和加权求和的计算量随 n² 增长。

**Q2：32K 输入的显存账为什么会吓人？**
回答要点：完整注意力中间分数/概率矩阵在 batch、head、层和精度下可达数 GB 并随 n² 增长；训练还要保存反向所需中间量。实际实现可能用分块避免物化完整矩阵，不能只看理论单矩阵。

**Q3：FlashAttention 的核心思想是什么？**
回答要点：把 attention 分成小块在片上高速存储中计算 softmax 和加权和，避免把完整 n×n 中间矩阵写回显存；重算/在线归一化降低显存访问。它精确等价于标准注意力，主要优化 IO 与 kernel 效率。

**Q4：Causal mask 能减少多少计算，为什么不能自动带来质量？**
回答要点：因果 mask 约减少上三角的无效计算（约一半），但实现是否能利用稀疏/块跳过取决于 kernel；它只限制可见性，不提升表达力，也不保证长距离信息会被正确使用。

**Q5：训练、prefill 和 decode 的 query 长度有什么不同？**
回答要点：训练一次处理整段序列，query 长度 n；prefill 处理输入 prompt 也是并行 n 段；decode 每次只有 1 个新 query 对历史 KV 做注意力，计算量主要随上下文长度线性增长但受内存带宽限制。

**Q6：FlashAttention 在 decode 阶段为何不一定够？**
回答要点：decode 的 query 很少，GPU 并行度不足且要读大量 KV，容易成为内存带宽瓶颈；Flash-Decoding 等方法通过沿 KV 维度切分并合并来增加并行度，需针对阶段选择 kernel。

**Q7：长序列方案分别改变了什么？**
回答要点：稀疏/局部 attention 改变可见连接数；线性 attention/SSM 改变状态表示与计算复杂度；kernel 优化改变数据路径；KV cache 管理改变显存分配。它们在不同成本轴上取舍，不能混为一谈。

**Q8：为什么不能只看 attention FLOPs 评估长上下文方案？**
回答要点：真实性能还取决于显存带宽、中间矩阵是否落盘、并行度、通信、KV cache 以及模型是否学会利用稀疏路径；FLOPs 降低也可能因 kernel 不成熟而更慢。

**Q9：怎样把估算变成可复核的工程判断？**
回答要点：固定模型配置、序列长度、batch、精度和硬件，先算理论 FLOPs/显存，再测 prefill/decode 延迟、峰值显存、吞吐和质量；记录输入长度分布和实现版本，解释理论值与实测的差距。

**Q10：长上下文方案应怎样和 PagedAttention/连续批处理一起评估？**
回答要点：固定请求长度分布、并发和输出长度，比较不同 kernel/注意力模式/缓存管理下的 TTFT、ITL、P95/P99、吞吐、显存和质量；PagedAttention 管缓存分配，连续批处理管调度，FlashAttention 管单次计算，三者作用不同，需组合测量而非只看某一项加速。
