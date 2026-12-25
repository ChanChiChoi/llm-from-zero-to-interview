# 第 23 册第 23 章精修记录（2026-12-08）

## 本轮目标

直接替换原章节，让初学者能够沿一个训练 batch 追踪数据版本、读取、分片、缓存、shuffle、组 batch、H2D 与恢复状态，并能通过证据解释慢 step、重复读取和断点偏移。

## 原稿理解断点

原稿覆盖面完整，但开篇先给抽象流水线和等待比例公式，随后分散介绍 manifest、缓存、shuffle、分片、指标和恢复。读者还需要自行把某个慢 rank、数据 worker 和训练同步点连成一条具体因果链；worker 分片示意虽有变量关系，但未展示四个 rank 如何落到实际 shard。此次保留章节中心思想及 23.0–23.18 结构，改用带有明确假设的 `pretrain-v42` 作业，先建立数据路径，再依次追踪版本、样本分配、缓存与慢 step，未以公式起讲。

## 正文决定与研究

- 用“两台节点、四个训练 rank、每 rank 两个 DataLoader worker、16 个 shard”的教学场景串联全章；step 821 rank 2 晚到先作为未定原因的现象。
- 用数据阶段表建立全局流水线，再以 manifest 状态表、map-style 尾部样本示例、iterable shard 分配表和慢 step 排查路径补足可追踪的具体执行。
- 解释离线/在线预处理、格式和 shard 的访问取舍；把流式预取、缓存层次、有限 buffer shuffle、rank/worker 分片与 H2D 的关系讲回同一条 batch 路径。
- 明确 PyTorch DistributedSampler 与 DataLoader 的 `drop_last` 处理不同边界；说明 HF Datasets 4.5.0 reader state 与 shuffle buffer 的恢复限制，不承诺所有 reader 精确恢复。
- 纳入 Meta 2026 工程文章中的区域数据准备、多层缓存、hedged reads 与并发控制作为有边界的工程经验；未把其拓扑、命中率或延迟外推为本书通用配置。
- 本轮联网查证 PyTorch 2.15 DataLoader、Hugging Face Datasets 4.5.0 Stream、NVIDIA DALI Pipeline 和 Meta 工程资料。新事实及来源证据已写入 `research/book-23-ai-infra/book23-training-data-supply-2026-12-02.md`。

## 验收状态

- 正文直接替换 `book-23-ai-infra/chapters/23-训练数据供给-流式读取-缓存-shuffle和数据局部性.md`；未创建精修稿目录。
- 静态验收已完成：正文标题及层级与 23.0–23.18 契约一致；无代码/公式围栏；行内反引号成对；13 个 Markdown 链接；行尾空白检查及 `git diff --check` 通过。
- 未运行训练、数据读取器、缓存、DALI、对象存储或恢复演练；未运行测试或 PDF 构建。

## 后续

本记录只覆盖第 23 章，不表示第 23 册或第六册起的书系目标结束。继续按当前章节契约审阅后续章节，不依据旧 progress 状态跳过正文。
