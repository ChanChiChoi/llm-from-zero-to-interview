# 第 9 章 实现 Transformer 组件

前面几章分别讨论了张量、自动求导、nn.Module、数据加载、训练循环、混合精度、分布式训练和调试。

## 9.0 阅读范围、资料与证据边界
本章实现的是一个教学版的 decoder-only Transformer，包含：token embedding、绑定权重的 LM head、RMSNorm、scaled dot-product attention、多头 self-attention、causal mask、SwiGLU MLP、P

## 9.1 先看完整的数据流
设输入 token id 为 inputids，形状是 [B, T]：B 表示 batch size，T 表示序列长度。

### 9.1.1 给初学者的直觉：模型究竟在做什么
可以把一行 token 看成一列带编号的词或子词。embedding 先为每个编号取出一个向量。

### 9.1.2 从实现者角度看：shape 是第一份接口契约
主线公式是：

## 9.2 配置对象与 shape contract
把维度集中放在配置对象里，既能避免散落的数字，也能在模型构造时尽早拒绝不一致的配置。

### 9.2.1 用一个具体尺寸检查数量级
假设 B=2,T=5,d=16,H=4,V=32，则 Dh=4。

### 9.2.2 参数量也属于接口的一部分
不考虑 bias 时，一层普通多头 attention 的四个投影大约有 4d^2 个参数；

## 9.3 Token embedding、LM head 与权重绑定

### 9.3.1 离散编号如何进入连续空间
nn.Embedding(V,d) 可以理解为一个查表操作：输入的每个整数 i 选择参数矩阵第 i 行。

### 9.3.2 LM head 的方向
若隐藏状态为 x∈R^d，词表矩阵为 W∈R^{V×d}，则一个位置的 logits 是：

### 9.3.3 为什么可以共享权重
语言模型常把输入 embedding 和输出投影绑定：

## 9.4 归一化：LayerNorm 与 RMSNorm

### 9.4.1 LayerNorm 做了什么
每个 token 经过模型时都有一个 hidden 向量。

### 9.4.2 RMSNorm 的不同
RMSNorm 不把向量中心移到零，只调整整体尺度。

### 9.4.3 一个数值稳定的实现
对 [B,T,d] 输入，均方根的归一化维度是最后一维 d，不是 batch 维或时间维。

## 9.5 从 Q/K/V 到 scaled dot-product attention

### 9.5.1 先理解一次注意力
当前 token 用 query 去和每个可见位置的 key 比较，分数越高，说明越应该从那个位置读取信息；

### 9.5.2 为什么要除以 `sqrt(D_h)`
如果 query 和 key 的分量近似独立、均值为零、方差为一，那么点积的方差会随 Dh 增长。

### 9.5.3 causal mask 的数学含义
自回归语言模型在位置 t 预测下一个 token 时，不能读取未来位置。

### 9.5.4 教学版 attention
mask 的形状是 [1,1,Tq,Tk]，会广播到 [B,H,Tq,Tk]。

### 9.5.5 PyTorch 的融合实现与教学实现的关系
PyTorch 提供 torch.nn.functional.scaleddotproductattention。

## 9.6 多头 self-attention：把一条表示拆成多个子空间
单头 attention 只有一套相似度函数。多头 attention 先用不同的线性投影得到多个子空间，在每个子空间中独立计算，再把结果拼接回来：

## 9.7 RoPE：把位置放进 Q/K 的几何关系

### 9.7.1 为什么需要位置机制
没有位置机制时，self-attention 看到的是一组向量和它们之间的相似度，单凭内容无法区分“甲追上乙”和“乙追上甲”这样的顺序变化。

### 9.7.2 二维旋转
RoPE 把 head 维度两两分组。位置 m、第 i 个二维子空间的角度为 theta{m,i}，然后使用旋转矩阵：

### 9.7.3 生成 cos/sin cache
把 cos、sin 作为缓存保存下来，可以避免每次 forward 重新计算频率。

### 9.7.4 RoPE 与 KV Cache 的位置偏移
prefill 的第一个 token 位置通常是 0，长度为 P 的历史 cache 之后，新 token 的绝对位置从 P 开始。

## 9.8 MLP 与 SwiGLU
attention 负责位置之间的信息交换；MLP 对每个位置独立应用相同的参数。

## 9.9 Pre-Norm Decoder Block
把 attention 和 MLP 放进残差结构，常见的 Pre-Norm 写法是：

## 9.10 Causal LM 的输出与损失对齐
给定 token 序列 y0,y1,...,y{T-1}，语言模型在位置 t 使用 y0...yt 预测 y{t+1}。

## 9.11 KV Cache：从完整序列到增量生成

### 9.11.1 没有 cache 会重复什么
生成到第 t 个 token 时，朴素做法把长度为 t 的完整前缀重新送入每一层。

### 9.11.2 形状与内存公式
单层、普通 MHA、每个元素 b 字节时，cache 的粗略内存为：

### 9.11.3 cache mask 为什么不是普通下三角矩阵
设历史长度为 p，本次有 q 个新 token，那么 key 长度为 p+q。

### 9.11.4 生成中的 batch 约束
教学实现假定同一个 batch 中所有样本的 cache 长度相同。

## 9.12 一份连贯的最小实现
前面的片段分别展示了局部组件。下面把它们合成一份可运行实现，并特别处理两个容易被局部代码掩盖的条件：RoPE 的位置偏移，以及 querylen != keylen 时的 causal mask。

## 9.13 审计 demo：不只检查能不能跑
一个 forward 成功只能证明 Python 路径没有抛异常，不能证明模型语义正确。

## 9.14 常见失败模式与定位顺序

### 9.14.1 `hidden_size` 不能被 head 数整除
如果 d % H != 0，没有整数的 Dh，reshape 就没有定义。

### 9.14.2 mask 方向反了
正确的长度为 4 的允许矩阵是：

### 9.14.3 `query_len=1` 时仍使用普通下三角矩阵
decode 时 key 长度大于 query 长度。

### 9.14.4 cache 中的 K/V 被重复旋转
如果每次把完整 pastk 和 knew 拼起来再对整个序列应用 RoPE，历史 key 会第二次旋转。

### 9.14.5 decode 的位置从零重新开始
当 cache 长度为 p 时，新 token 的位置是 p 而不是 0。

### 9.14.6 transpose 后直接 `view`
[B,H,T,D] 合并回 [B,T,d] 前通常经历 transpose(1,2)。

### 9.14.7 loss 没有右移或忽略标签值不一致
logits[:, :-1] 与 labels[:, 1:] 必须对应。

### 9.14.8 在低精度中用不合适的 mask 常数
-1e30 对 fp16 不一定可表示。使用 torch.finfo(dtype).min 或官方 attention API。

### 9.14.9 为了观察 attention 把完整矩阵留在生产路径
attention 权重的内存是 O(BHTqTk)。

## 9.15 计算、内存与生产实现的边界
对长度为 T 的完整序列，attention 的 score 计算和权重存储都带有 T^2 因子；

## 9.16 练习：从局部正确走向系统正确
1. 将 RMSNorm 与 nn.LayerNorm 放在同一批输入上，比较均值、均方值和参数数量，并说明两者不能仅凭均方值相同就判定等价。

## 9.17 本章小结
一个 decoder-only Transformer 可以沿着一条清晰的计算链理解：embedding 把整数 token id 变成 [B,T,d] 的表示；

## 9.18 资料入口
1. Vaswani et al., Attention Is All You Need（arXiv:1706.03762v7）。

## 本章面试题
8 道题，每题含问题与回答要点；覆盖 shape/状态/手算、代码与故障定位、实验设计与工程边界。
