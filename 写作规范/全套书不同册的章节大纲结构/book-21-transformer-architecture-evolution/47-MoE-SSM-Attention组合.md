# 第 47 章：MoE、SSM 与 Attention 的组合设计：架构位置与证据 章节大纲

## 本章中心思想

本章围绕该章中心问题展开，具体小节与知识范围见下。

## 小节中心思想与知识范围

## 47.1 Attention/SSM 与 MoE 改变的是不同结构位置

中心思想：一个 Transformer block 通常由序列混合部分和逐 token 的 FFN 组成。序列混合部分决定当前位置怎样使用序列中的其他信息：Attention 根据当前 query 读取可见的 key/value，SSM 则沿序列更新并读取递归状态。

## 47.2 Jamba：在 Attention–Mamba 主干的 MLP 位置加入 MoE

中心思想：Jamba 展示了一个清楚的三者组合：层间交错 Attention 和 Mamba；每层的序列混合模块之后接 MLP；部分 MLP 被 MoE 替换。token 先经过所在层的 Attention 或 Mamba，再由普通 MLP 或被选中的 experts 变换。

## 47.3 BlackMamba：Mamba 序列路径与 routed MLP 的组合

中心思想：BlackMamba 去掉显式 Attention 路径：序列经过 Mamba 状态更新后，再进入 routed MLP；router 据当前位置的表示选择 FFN experts。

## 47.4 Routing Mamba：把专家化移入 SSM 投影，并扩展到混合主干

中心思想：Mamba block 内有多个功能不同的投影。把每个投影都独立改成 MoE，不保证得到一组彼此协调的 expert 路径。Routing Mamba 的做法是在选定投影上建立专家，并共享相关投影之间的路由决定；对原始 Mamba 的一组实验还让部分较小的投影与卷积参数由 experts 共享。

## 47.5 比较专家化位置与序列混合路径

中心思想：这三种位置不能被压成一个“统一 MoE 层”。在 Jamba 和 BlackMamba 中，MoE 替换 FFN；在 Routing Mamba 中，expert 参与生成 SSM 状态路径所需的投影。

## 47.6 组合收益需要能隔离主效应与交互的消融

中心思想：若要判断三类结构选择各自贡献了什么，实验应包含能拆开它们的控制模型：固定序列主干后比较 dense FFN 与 FFN-MoE；固定参数化后比较 Attention、SSM 和混合序列路径；如果研究 MoE 进入 SSM 投影，再把它与只改 FFN 的版本比较。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
