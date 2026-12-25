# 第九章 Transformer 组件：归一化与注意力开篇锚点精修

## 本次评估与修改

- 完整阅读第九章正文。章节已建立 decoder-only Transformer 全局数据流，并持续使用 shape contract、数值走查、错误模式、审计 demo 和 prefill/decode 对照；这些结构与当前写作方向匹配，保留主线和已确定范围。
- 在 LayerNorm / RMSNorm 处将 `[3,4]` 小向量的计算提前到通用公式之前，让读者先看到中心化和尺度变化，再归纳公式。删除原本延后到代码之后的重复数值例子，并保留 epsilon、方差口径、checkpoint 兼容与实现边界。
- 在 scaled dot-product attention 公式之前补充 query 查找、key 匹配、value 取值的操作说明，再给出对应 shape 和公式；已有因果 mask 数值走查继续承担逐步演算。
- 创建 `research/book-14-pytorch-deep-learning-engineering/book14-normalization-practical-explanation-2026-12-02.md`，记录 PyTorch 2.15 LayerNorm / RMSNorm API 语义与例子边界。

## 验收记录

- 本次未运行任何代码片段或测试；已有代码块未改动。
- `git diff --check` 通过；正文无尾随空格。76 个 Markdown 代码/公式围栏标记闭合；21 个 MathJax 显示公式围栏前后空行完整，行内数学分隔符平衡，无与中文标点直接相邻的公式界定符；14 个链接中所有相对链接均可解析。标题和编号保持不变。
- 公式实际 PDF / GitHub 渲染尚未验收。前一章 PDF dry-run 因环境缺少 `pandoc` 失败；不能据源码检查宣称视觉渲染通过。
