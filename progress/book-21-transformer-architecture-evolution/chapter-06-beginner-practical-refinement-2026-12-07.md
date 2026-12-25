# 第 21 册第 6 章精修记录

## 本轮范围

- 按本轮精修目标改写现有正文文件：`book-21-transformer-architecture-evolution/chapters/06-residual-layernorm-rmsnorm-prenorm与训练稳定性.md`。
- 依照用户要求未读取既有 `progress/` 记录，也未用其决定章节是否需要修改；按当前章节正文、现行规范和本轮研究独立处理。
- 保留原 6.1–6.11 标题和章节主题，不改整册定位或目录结构。

## 教学改动

- 以一个 token 的 hidden 向量在注意力、残差加法、FFN 和下一层之间流动为主锚点；说明向量坐标不是人类可直接命名的语义标签。
- 把残差更新和梯度直通、LayerNorm/RMSNorm 的二元素算例、Pre-LN/Post-LN 的数据顺序放在公式之前解释。
- 将稳定性论文放到结构理解之后，分别说明 Xiong、Admin、NormFormer、DeepNorm、Peri-LN 的问题和实验边界。
- 增加从 loss/step 定位、学习率与梯度、分层状态、实际参数更新、数值溢出与数据核对的训练排查顺序；未臆造统一通过阈值。
- 将自测改为面试口述与故障定位任务，要求说明结构、证据和对照实验。

## 研究与来源

本轮新来源和教学边界记录在 `research/book-21-transformer-architecture-evolution/residual-norm-stability-beginner-practical-evidence-2026-12-07.md`。联网核对 LayerNorm、RMSNorm、Pre-LN/Post-LN 初始化梯度与 warmup、Admin、NormFormer、DeepNet、Peri-LN、2026 预印本及 Megatron Core 0.20.1 指标接口。研究和实验结论均按来源的任务、模型和训练条件限定。

## 验收状态

- 已保留并检查原 6.1–6.11 标题序列。
- 已检查正文中的本地链接目标、公式定界符和 Markdown 代码围栏。
- `git diff --check`：通过。
- 训练代码：本章没有新增或执行代码。
- GitHub 与项目 PDF 对公式的实际渲染：未验收；源码定界符检查不等于目标平台渲染通过。
- 全章精修：本记录只覆盖第 6 章；按用户目标继续第 7 章及后续章节，不以此章作为整体任务终点。
