# 第 25 章：Performer、Linear Transformer 与注意力近似 章节大纲

## 本章中心思想

本章围绕该章中心问题展开，具体小节与知识范围见下。

## 小节中心思想与知识范围

## 25.1 从精确重排到随机近似

中心思想：第二十四章已经说明：如果相似度 kernel 能写成有限特征内积，attention 的分子和分母都可以改变求和顺序。这个代数步骤对选定的 kernel 是精确的。

## 25.2 正值随机特征如何估计 softmax kernel

中心思想：令随机方向 $\omega\sim\mathcal{N}(0,I_{d_k})$，定义一个正值特征：

## 25.3 FAVOR+ 中正值与正交各自解决什么

中心思想：FAVOR+ 的名称是 Fast Attention Via positive Orthogonal Random features。它把两项设计放在同一个随机特征估计器里，但二者作用不同。

## 25.4 无偏 kernel 估计不等于无偏 attention 输出

中心思想：softmax attention 先对同一 query 与历史各 key 的相似度求和，再用这些权重归一化 value。对因果位置 $t$，令 $x_t=q_t/d_k^{1/4}$、$y_j=k_j/d_k^{1/4}$，把特征 map 用于缩放后的 query 与 key，就得到近似 kernel 加权和。

## 25.5 理论保证和实验结果各自覆盖什么

中心思想：“Performer 有误差界”不是一个不带条件的统一结论。论文的 Theorem 2 比较特定正值 ORF kernel estimator 与 IID 正值 estimator 的 MSE，并给出改进项；比较对象是 kernel 估计器，且基础 ORF 设定包含 $m\le d_k$ 条件。

## 25.6 固定特征数下的计算成本与精确 attention 边界

中心思想：特征数记为 $m$，query/key 宽度为 $d_k$，value 宽度为 $d_v$。按一般稠密随机投影计算特征映射，并计入特征与 value 的聚合，固定 $m$ 时单头的主要 attention 计算量关于序列长度 $T$ 为：

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
