# 第十九册第四章精修记录：训练不稳定的定位与恢复（2026-12-04）

## 章节目标

保留本章原定中心：从第一次异常 step、坏 batch、梯度和优化器状态还原 loss spike、停滞或非有限值，并验证恢复是否有效。按当前写作目标，把讲解起点改成可读的训练日志，帮助初学者建立“现象—证据—原因—修复—验证”路径，同时保留与资深工程师讨论有效目标、归一化、AMP、rank 和 checkpoint 的深度。

## 本轮改动

- 4.1 移除状态向量公式，以标明为教学数据的 step 日志引入训练事故，并把取 batch、前向/loss、反向、更新、保存/恢复按阶段列出。
- 4.3 把 loss spike 评分公式改为近期中位数和绝对离差的数值演算；保留研究机制但限制为假设来源。
- 4.4–4.6 改为更新链检查表、非有限值首次出现位置表和 gradient clipping 的用途/边界说明；移除参数差异、非有限率和梯度范数显示公式。
- 4.7 保留 causal shift 的六位置教学轨迹，区分原始非忽略 label、shift 后实际目标和真实 loss denominator。
- 4.8 用恢复前后 learning-rate 曲线比较替代误差公式；4.9 用 overflow 事件计数和恢复状态替代显示比率。
- 4.13 将 rank 差异公式改为两个 rank 的手算例子，同时保留默认 DDP reducer 下全局 token mean 的缩放推理与假设。
- 4.16 将重复的公式指标定义改成日志字段、分母口径和 unknown 处理方法。
- 缩短 4.17 审计代码，保留硬失败、运行策略、未知状态和 per-rank 分母对照；代码明确未运行。4.18 补充资深工程师面试时可复述的排障顺序。
- 重新核对 PyTorch 2.15、Transformers Trainer 公开接口以及 Adam/有限精度 spike 论文；事实边界见 [`research/book-19-practitioner-playbook/book19-ch04-training-stability-evidence-2026-12-04.md`](../../research/book-19-practitioner-playbook/book19-ch04-training-stability-evidence-2026-12-04.md)。

## 静态验收

- 章节 21 个二级小节保持原编号和中心范围。
- Markdown 外链 22 个；相对本地链接 0 个。
- 代码围栏标记 8 个，成对；删除显示公式，保留必要的因果标签对齐说明和构造数据。
- `git diff --check` 针对本章、第三章和第三章的研究/进度记录通过。
- 未运行 4.17 代码、测试或 PDF 构建；代码状态继续标记为静态审阅、未运行。

## 后续

继续审阅第五章分布式训练事故。先独立检查正文和章节范围，再按最新规范确定要不要调整；不从旧 progress 状态推断可跳过内容。
