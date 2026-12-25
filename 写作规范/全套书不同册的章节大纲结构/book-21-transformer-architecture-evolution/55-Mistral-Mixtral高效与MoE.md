# 第 55 章：Mistral/Mixtral：GQA、Sliding Window Attention 与稀疏 MoE 章节大纲

## 本章中心思想

本章围绕该章中心问题展开，具体小节与知识范围见下。

## 小节中心思想与知识范围

## 55.1 两个固定版本提出的架构问题

中心思想：Mistral 与 Mixtral 常被连在一起讲，但它们展示的是两种不同的资源取舍。本章以 2023 年发表论文的 Mistral 7B v0.1，以及 2023 年 12 月发布权重、2024 年 1 月发表论文的 Mixtral 8x7B 为对象：前者把 grouped-query attention（GQA）与 sliding-window attention（SWA）…

## 55.2 GQA 与滑窗分别改变什么

中心思想：GQA 改变注意力头之间的 K/V 共享方式：多个 query heads 使用较少的 key/value heads，从而减少每个历史 token 需要保存和读取的 K/V 状态。

## 55.3 Mixtral 8x7B：在前馈层使用稀疏专家

中心思想：Mixtral 论文将其描述为与 Mistral 7B 同一主干的 sparse mixture-of-experts 模型，差异在于每层前馈模块由八个专家组成。

## 55.4 论文结果如何与结构证据对应

中心思想：Mistral 7B 论文把 GQA 与 SWA 作为模型设计的一部分，并用论文自己的评估流程重新运行若干 LLaMA 基准；Mixtral 论文则研究在 Mistral 主干上把稠密 FFN 换成 top-2 的八专家层。

## 55.5 把“效率”落回具体成本路径

中心思想：Mistral 7B 与 Mixtral 8x7B 展示了不同的架构杠杆：GQA 减少 K/V 状态规模，SWA 限制单层直接读取的历史范围，MoE 将总专家容量与每 token 激活计算部分分开。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
