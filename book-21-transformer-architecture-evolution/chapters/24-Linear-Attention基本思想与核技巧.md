# 第二十四章：Linear Attention 的基本思想和核技巧

## 24.1 注意力权重依赖什么

想象一个助手正在读一串维修记录，当前需要回答“这个故障码上次对应什么处理步骤”。在 Transformer 里，当前 token 会形成一个 query，历史 token 各自保留 key 和 value。query 与每个可见的 key 比较相似度，再按相似度给各个 value 分配权重，最后合成一个上下文表示。

因果 attention 只能看当前位置及以前，不能看未来 token。对长度为 $T$ 的序列，位置 1 看 1 个 key，位置 2 看 2 个，后面位置依次看更长的前缀。也就是说，标准 attention 为每个位置都重新检查一遍当前可见的历史；全序列要处理的 query-key 配对数大约随 $T^2$ 增长。这是长序列里需要处理的成对计算问题，[第十章](10-o-n2-attention的计算与显存瓶颈.md)已从 dense attention 和 FlashAttention 角度解释过它。

这里的“相似度”不是直接比较维修记录的文字，而是比较网络学到的向量。标准 scaled dot-product attention 会对 query-key 点积做指数变换，再归一化成总和为 1 的权重。对当前位置 $t$，这个加权结果可以写成：

~~~math
y_t=\frac{\sum_{j=1}^{t}\exp(q_t^{\mathsf T}k_j/\sqrt{d_k})v_j}
{\sum_{j=1}^{t}\exp(q_t^{\mathsf T}k_j/\sqrt{d_k})}.
~~~

线性 attention 想回答的是：如果每个 query 不必重新逐个检查历史 key，而可以读取一个预先累计的历史摘要，能不能减少随上下文长度增长的工作？

## 24.2 核特征分解如何改变求和顺序

先用普通话描述关键条件：query 和 key 之间的相似度，必须能写成两段固定宽度向量的内积。把 query 和 key 分别映射成特征向量后，它们的内积就是这次注意力使用的权重函数。点积中乘法和求和的顺序可以交换，于是同一段历史可以先被汇总，再供当前 query 读取。标准 attention 的 $1/\sqrt{d_k}$ 缩放需要包含在相似度定义或特征映射的输入中，不能在重排时遗漏。

设特征映射为 $\phi$，宽度为 $r$，定义本路线使用的 kernel 为：

~~~math
K(q,k)=\phi(q)^{\mathsf T}\phi(k).
~~~

用它替代 query 与 key 的相似度后，对某个 query 而言，原先分子需要逐个把每个 key 的权重乘到 value 上。把求和顺序调整后：

~~~math
\sum_{j=1}^{t}K(q_t,k_j)v_j
=\left(\sum_{j=1}^{t}v_j\phi(k_j)^{\mathsf T}\right)\phi(q_t).
~~~

分母也能做同样的调整：

~~~math
\sum_{j=1}^{t}K(q_t,k_j)
=\phi(q_t)^{\mathsf T}\left(\sum_{j=1}^{t}\phi(k_j)\right).
~~~

这两步是代数重排：对已经选定的 $K$，换求和顺序本身不会引入近似误差。它并不说明 $K$ 就是标准 softmax 使用的指数点积 kernel。Katharopoulos 等人的论文与 Notre Dame 课程讲义都从这个结合律出发，把成对 attention 写成可累计的状态。[论文](https://proceedings.mlr.press/v119/katharopoulos20a.html) [课程讲义第 9 章](https://academicweb.nd.edu/~dchiang/teaching/tonn/2024/chapter9.pdf)

## 24.3 因果 attention 如何成为前缀状态

回到维修记录的例子：如果模型在读每一条新记录时就把历史摘要更新好，回答新问题时就不必从头翻一遍所有 key。线性 attention 为此保留两类累计量：

- **内容状态**：把各个历史 value 按 key 特征方向累加，回答“每种特征方向上积累了什么内容”。
- **归一化状态**：累加 key 特征本身，回答“每种方向对应的权重总量是多少”。

分子状态和归一化状态必须一起保存。只有内容而没有权重总量，就不能还原归一化后的加权平均。

用两个位置做一个合成算例。假定第一个 key 的特征是 $(1,0)$，它的 value 是 $(2,1)$；第二个 key 特征是 $(0,1)$，value 是 $(0,3)$。当前 query 的特征是 $(1,1)$，因此它对两个特征方向给出相同权重。两条记录汇总后，内容状态和归一化状态分别是：

~~~math
S_2=\begin{bmatrix}2&0\\1&3\end{bmatrix},\qquad
z_2=\begin{bmatrix}1\\1\end{bmatrix}.
~~~

query 乘上内容状态得到 $(2,4)$，乘上归一化状态得到 $2$，所以输出是两个 value 的平均 $(1,2)$。

这里的特征值和 value 都是为了说明流程而编造的数字，不是模型测量。它展示的运算可以写成下面的状态更新。若 $v_t$ 的宽度为 $d_v$，那么内容状态 $S_t$ 是 $d_v\times r$ 矩阵，归一化状态 $z_t$ 是 $r$ 维向量：

~~~math
S_t=S_{t-1}+v_t\phi(k_t)^{\mathsf T},\qquad
z_t=z_{t-1}+\phi(k_t),
~~~

当前位置用 query 读出并归一化：

~~~math
y_t=\frac{S_t\phi(q_t)}{\phi(q_t)^{\mathsf T}z_t}.
~~~

因为因果 mask 只让当前位置访问有效前缀，所以新 token 到来时只需把自己的 key/value 贡献加到状态里。这个递推正是线性 attention 与“带有限记忆的递归计算”之间的连接；对归一化 attention 而言，不能漏掉分母状态。[Katharopoulos 等人的推导](https://arxiv.org/html/2006.16236) [课程讲义的两项部分和](https://academicweb.nd.edu/~dchiang/teaching/tonn/2024/chapter9.pdf)

## 24.4 线性长度从哪些维度得来

标准 attention 在每个位置都要处理越来越长的历史配对；线性形式则让每个新 token 更新一个固定形状的状态，再用当前 query 读状态。若特征宽度 $r$、value 宽度 $d_v$ 等维度不随序列长度 $T$ 增长，这些状态更新和读出的总工作随 $T$ 线性增长，而不是为所有位置建立完整的两两配对。

这个结论有明确前提：它只计算 attention 汇总部分，且要求特征宽度固定。生成 $\phi(q)$、$\phi(k)$ 的投影、Q/K/V 投影、输出投影和 Transformer 其他层仍要计算；如果特征映射很宽，或者目标设备上的矩阵形状不合适，实际延迟不一定更低。

在逐 token decode 时，每个 attention head 只需保留形状固定的 $S_t$ 和 $z_t$。它们的大小约为 $r d_v+r$，不随已生成 token 数逐项增加。实际内存还要乘层数、head 数和并发请求，并加上模型权重、激活值和其他运行状态。这个结果不能单独推导出“整模型内存恒定”。

训练和生成的执行方式也不同。训练时整段 token 已知，可以对前缀更新使用并行 scan；生成时下一个 token 依赖上一个 token，通常按步递推。原论文为其累计量的前向和反向计算给出线性时间算法，并讨论了相应内存复杂度；普通训练仍需处理 token 级输入、输出和其他层的激活，具体内存取决于实现是否保存或重算中间量。因此，“递推状态固定”不等于“所有训练都只用固定内存”。[原论文 §3.3](https://arxiv.org/html/2006.16236)

最后要区分算法复杂度与设备速度。固定特征宽度时，序列长度方向的配对计算减少了；但状态读写、特征投影、并行 scan 和 kernel 实现仍会影响实际表现。FlashAttention 采用另一条路线：保留标准 softmax attention 的结果，优化数据搬运；线性 attention 则改变了相似度函数或其表示方式。[第十章](10-o-n2-attention的计算与显存瓶颈.md)

## 24.5 有限特征与 softmax 的边界

这里有两个不同选择。第一种是直接挑一个可以用有限特征表示的相似度函数，于是重排后的计算对这个新 kernel 是精确的。Katharopoulos 等人在实验中使用 $\phi(x)=\mathrm{ELU}(x)+1$，使特征为正；但这个 kernel 不等于标准 softmax 的指数点积 kernel。[原论文 §3.2.1](https://arxiv.org/html/2006.16236)

第二种是希望尽量保留 softmax kernel。指数点积的幂级数包含没有固定上限的项；对一般输入，用有限数量特征完整表示全部项做不到。因此，有限特征方法需要用抽样或截断近似它。Performer 的 FAVOR+ 使用正值随机特征近似 softmax kernel，并分析近似误差；如何选随机特征及其误差评估由[第二十五章](25-Performer与Linear-Transformer.md)展开。[Performer](https://arxiv.org/html/2009.14794)

归一化还需要分母大于零。若特征映射产生正值、历史前缀中至少有一项，分母就能保持正值；若特征带正负号，累加后可能抵消，归一化就要另外处理。工程实现加一个 $\epsilon$ 可以避免除以零，但它改变了原来的计算函数，不能被说成严格等价推导的一部分。

所以读到“线性 attention 精确”时，先确认精确的是哪一步：求和重排可以对选定 kernel 精确成立；这个 kernel 是否等于 softmax，是另一个问题；有限特征近似 softmax 的误差，又是第三个问题。

## 24.6 定长状态保留什么，又不能直接取回什么

内容状态和归一化状态可以对当前 query 给出前缀中的 kernel 加权汇总；它们没有逐项保存每个历史 key/value。一个 query 可以读取汇总出的相关内容，但如果后续问题要单独找回某一条任意历史记录，有限状态不像逐项 KV cache 那样保留每个条目的地址和值。不同历史若压成同一状态，后续 query 就无法从状态中区分它们。

这并不意味着线性 attention 一定“记不住长文本”，也不意味着 KV cache 一定“理解得更好”。它们保存信息的方式不同：第十一章的 KV cache 保存逐 token 的 key/value，以序列长度换取逐项访问；本章的线性状态保存固定数量的特征累计，以汇总方式回答 query。具体任务的回忆质量仍需用相应数据测量，不能只按状态大小下结论。

线性 attention 的状态更新有明确的 key 特征累加和 query 读取结构；RNN 或 SSM 使用各自的状态动力学，不能因为都保存状态就统称为线性 attention，分别见[第二十九章](29-SSM数学直觉.md)和[第三十章](30-SSM-RNN-CNN-Attention信息流对比.md)。

面试中可以这样概括：“标准 causal attention 对每个位置都要和历史 key 配对。若相似度可写成有限特征内积，可以交换求和顺序，把历史累计成内容和归一化两种状态，再由 query 读取；固定特征宽度下，attention 汇总对序列长度是线性的，decode 状态也不逐 token 增长。但这只是对选定 kernel 的等价重排，未必等于 softmax；训练内存和真实设备速度还要看具体算法与实现。”
