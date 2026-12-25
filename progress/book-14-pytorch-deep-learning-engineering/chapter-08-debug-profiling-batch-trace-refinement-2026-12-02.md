# 第八章 Debug 与 Profiling：单 batch 追踪式精修

## 本次完成

- 直接修改原章节 `book-14-pytorch-deep-learning-engineering/chapters/08-debug与profiling.md`，没有另建精修稿目录。
- 将开篇的公式速查改为一个 causal LM 单 batch 追踪：明确 collate、logits、shift、有效监督目标、loss、梯度、optimizer step、计时与显存各阶段的观察点及下一步排查方向。
- OOM 章节改为先固定输入并比较 allocated、reserved、peak，再按证据逐项试 micro-batch、序列长度、输出项、AMP 或 checkpointing。
- DataLoader 章节改为先测纯 loader 等待，再根据 CPU 预处理、copy 或 IO 证据选择单项调优。
- 合并梯度 `None` / 全零的重复说明及 loss 不下降的小样本验证重复段，保留原章节主体的 profiling、分布式、compile 和 CPU 审计 demo。
- 将可复算的显存、吞吐和验证均值示例改为 MathJax；为 step 时间分解式补充各项含义和统计窗口约定。
- 创建 `research/book-14-pytorch-deep-learning-engineering/book14-debug-profiling-practical-anchors-2026-12-02.md`，记录 PyTorch 2.15 官方资料及工具边界。

## 修改取舍

章节中心仍是训练中的 debug 与 profiling。主讲路径改成具体样本沿训练过程移动，先让读者能读日志、定位第一处异常，再介绍相应工具；保留已具备输入、限制条件和验证边界的案例、代码示例与审计 demo，不重写成 API 清单。

## 验收记录

- 代码示例未运行；未新增自动化测试。
- `git diff --check` 通过；正文与两份新记录无尾随空格。正文相对链接均可解析，标题层级和编号保持不变，仅将原 8.1.1 小节名改为具体追踪路径。
- 正文 4 个 MathJax 显示公式围栏均闭合，前后留有空行；行内公式分隔符平衡，没有与中文标点直接相邻的公式界定符。
- 执行 `python3 scripts/build_pdfs.py --dry-run --book book-14-pytorch-deep-learning-engineering` 时因环境缺少 `pandoc` 失败。公式实际 PDF / GitHub 渲染尚未验收；不能据源码检查宣称视觉渲染已通过。
