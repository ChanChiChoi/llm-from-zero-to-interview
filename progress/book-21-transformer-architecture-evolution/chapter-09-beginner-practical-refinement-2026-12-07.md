# 第 21 册第 9 章精修记录

## 本轮范围

- 直接精修 `book-21-transformer-architecture-evolution/chapters/09-transformer的并行性表达力和scaling优势.md`。
- 按用户要求不读取旧 `progress/` 记录，也不使用其决定跳过章节；依据现有章节主题、书册总纲、本轮规范和本轮研究独立处理。
- 保留 9.1–9.10 主体职责：并行计算、表达力、Scaling law、compute-optimal、数据处理与下游能力评估。

## 教学改动

- 用“项目是否值得从头训练/扩模型”的架构评审贯穿并行性、表达力和 scaling 三类证据。
- 先解释训练中 token 位置并行与自回归生成逐 token 的差别，再给复杂度表；用 4,096 到 8,192 的长度变化解释 attention pair 项四倍增长，并明确这不是总延迟的倍数预测。
- 把理论表达力解释成“存在某组参数”与“训练能否找到”两问，再以表格对齐 Yun、Hahn、Chiang/Cholak 的任务与边界。
- 先说明 held-out cross-entropy 的评估对象，再引出 scaling 拟合；将 Chinchilla 固定预算结论、2026 数据处理实验和下游能力评估分别落到项目核对项。
- 并列保留 PaLM 的任务级不连续提升证据与指标选择研究，避免把“涌现”简单归为普遍事实或测量假象。

## 研究与来源

本轮来源与教学边界写入 `research/book-21-transformer-architecture-evolution/transformer-parallelism-expressivity-scaling-practical-evidence-2026-12-07.md`。在线核对 Transformer 复杂度表、NVIDIA GEMM 和 Google TPU 官方架构资料、三类表达力研究、Kaplan scaling、Chinchilla、ICLR 2026 数据质量干预、PaLM 与 NeurIPS 2023 指标研究。

## 验收状态

- 保留并检查 9.1–9.10 标题序列；19 个 Markdown 链接中本地目标均存在。
- math/代码围栏成对，研究与进度记录无尾随空白，`git diff --check` 通过。
- 本章未新增或运行代码。
- 公式实际 GitHub/PDF 渲染仍需目标平台目视确认，源码检查不能代替渲染验收。
- 本记录只覆盖第 9 章；按用户目标继续第 10 章及后续内容。
