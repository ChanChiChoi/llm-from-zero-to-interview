# 第 52 章：Chinchilla、PaLM 与 Compute-Optimal Training 章节大纲

## 本章中心思想

第九章介绍了 loss 如何随模型、数据和计算规模变化。本章把 scaling 问题落到一个事前决策：如果预训练计算预算已经给定，应把预算分给更大的模型，还是更多训练 token？

## 小节中心思想与知识范围

## 52.1 Compute-optimal：先固定目标和预算

中心思想：设 $N$ 表示模型参数量，$D$ 表示训练过程中处理的 token 数，$C_{\mathrm{budget}}$ 表示预训练计算预算。Compute-optimal 研究问的是：在这个预算内，怎样选择模型和训练长度，使目标预训练损失最低？

## 52.2 模型参数和训练 token 的预算关系

中心思想：对 dense Transformer，常用的训练计算粗估是

## 52.3 Chinchilla：把同一算力从参数转向 token

中心思想：Hoffmann 等人不是只比较两个已经训练好的大模型。他们先训练超过 400 个不同规模和训练长度的模型，覆盖约 $70\,\mathrm{M}$ 至 $16\,\mathrm{B}$ 参数、约 $5\,\mathrm{B}$ 至 $500\,\mathrm{B}$ 训练 token，再据此估计固定 FLOPs 下的 loss 前沿。

## 52.4 PaLM：系统规模与预算配置是两类扩展

中心思想：PaLM 展示了另一种“大规模”的含义：模型、数据和多设备训练系统如何一起扩展。论文报告 PaLM 是约 $540\,\mathrm{B}$ 参数的 dense 自回归 Transformer，在约 $780\,\mathrm{B}$ token 上训练，并使用 Pathways 跨两个 TPU v4 Pod 部署 $6{,}144$ 个芯片训练。

## 52.5 结论何时迁移：实验边界与目标变化

中心思想：Compute-optimal 前沿是由实验估计出来的，成本和训练协议都会影响它。NeurIPS 2024 的复现研究在 OpenWebText2 与 RefinedWeb 上分析了 Kaplan 与 Chinchilla 估计差异，指出末层 FLOPs 是否计入、学习率 warmup 长度和按模型规模调节优化器都会改变前沿；在其设置中，修正这些因素后两条 scaling 趋势…

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
