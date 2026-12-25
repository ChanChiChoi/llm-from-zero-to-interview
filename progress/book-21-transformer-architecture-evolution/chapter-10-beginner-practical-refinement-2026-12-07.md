# 第 21 册第 10 章精修记录

日期：2026-12-07

## 范围

- 直接修订原章节：book-21-transformer-architecture-evolution/chapters/10-o-n2-attention的计算与显存瓶颈.md
- 保留原有 10.1–10.7 章节边界。
- 按本轮方向调整讲解路径：先用 32K 输入核算 query-key 位置对和 BF16 矩阵容量，再解释张量形状、FLOPs、FlashAttention、causal mask、prefill/decode 与替代方案。
- 增加面向工程评审的成本排查顺序和面试回答示例；公式用于解释已建立的直觉，避免以渐近式开篇。

## 内容调整

- 区分位置对数量、矩阵乘 FLOPs、中间矩阵 payload、整模型峰值显存和实测时间。
- 用权重为 1、1、6 的加权平均示例说明在线 softmax 分块为何需要保留总权重与加权和。
- 说明 FlashAttention 减少中间矩阵物化和内存搬运，但 dense attention 的 pair 计算仍为平方级。
- 用长度 4 的 causal mask 展示可见位置数与物理矩阵形状之间的区别。
- 对齐第 11 章 decode query 行的长度口径，写清楚首个采样 token 通常来自 prefill logits。
- 用原始论文和 PyTorch 官方 API 文档补足机制证据；证据、口径与未验证边界记录在 research/book-21-transformer-architecture-evolution/attention-complexity-memory-online-softmax-practical-evidence-2026-12-07.md。

## 验收状态

- 静态 Markdown 检查：通过。保留 10.1–10.7 共 7 节；14 个 Markdown 链接（6 个本地链接）均有目标；13 组 math fence 与 13 个闭合 fence 配对；行内数学分隔符配对；`git diff --check` 通过。32K 数值按 2^30 bytes/GiB 复核，并与第 11 章 decode 位置计数口径一致。
- 公式 GitHub/PDF 渲染：未验证，需在目标渲染器中检查。
- 未运行测试或 PDF 构建。
