# 第 38 章：RetNet：Retention 机制与并行/递推统一 章节大纲

## 本章中心思想

本章围绕该章中心问题展开，具体小节与知识范围见下。

## 小节中心思想与知识范围

## 38.1 RetNet 要处理的训练与生成约束

中心思想：Transformer 训练时能同时处理一段序列中的多个位置，但自回归生成仍要逐 token 读取不断变长的 KV cache。普通 RNN 每步只带一个状态，生成开销不随历史长度增长，却难以直接用整段并行计算来训练。

## 38.2 因果衰减交互如何写成递归状态

中心思想：先看单个 head。设序列长度为 $T$，每个位置的 query 和 key 宽度为 $d_k$，value 宽度为 $d_v$。RetNet 为历史交互使用一个下三角衰减矩阵：当前位置 $t$ 只能接收位置 $j\leq t$ 的信息，距离越远，贡献乘上的衰减因子越小。

## 38.3 Multi-Scale Retention block 的组成与数值尺度

中心思想：单一衰减率只给出一种时间尺度。RetNet 将不同固定衰减率分配给不同 retention head，论文给出的默认序列为：

## 38.4 Parallel、recurrent 与 chunkwise recurrent 三种执行形态

中心思想：三种形式改变的是计算顺序和中间结果的组织方式。Parallel retention 同时构造多个位置之间的因果交互，适合训练时利用矩阵并行；若按全部 token 两两交互来算，score 规模随 $T^2$ 增长。

## 38.5 Retention 状态的表达边界与相邻路线

中心思想：Retention 与 softmax attention 都用 query、key 和 value 建立内容交互。Full attention 在每个位置对可见历史的 key/value 逐条计算分数；RetNet 则先把带距离衰减的 key-value 外积累加进矩阵状态，再由 query 读取。

## 38.6 原论文的结果与效率主张边界

中心思想：RetNet 原论文在 The Pile、C4 和 The Stack 的整理语料上训练了 $1.3\mathrm{B}$、$2.7\mathrm{B}$ 和 $6.7\mathrm{B}$ 模型，训练预算为 $100\mathrm{B}$ tokens。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
