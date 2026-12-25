# 第七册第七章交接：多模态与长上下文评估

## 核心写作目标

以零基础读者为起点，用直接、实战的讲解帮助读者理解任务定义、机制、验证证据、故障边界和成本取舍，使其能围绕企业真实项目与资深工程师讨论。按写作规范 02 的原有知识锚点组织，可以组合场景、步骤、表格和必要公式；指标先说明它解决的工程问题，再给定义。此次正文精修直接修改原章节，不新建精修稿目录。

## 本章改动

- 直接重写 book-07-evaluation-experiments/chapters/07-多模态与长上下文评估.md。
- 保留原文件完整标题序列：93 个标题层级逐项与重写前基线一致，其中 20 个二级标题主题全部保留。
- 用事故复盘助手贯穿任务契约、单模态能力、证据 grounding、长上下文任务、错误分析与发布回归。
- 把 CER/WER、ANLS、相对误差、tIoU、IoU、联合成功率放到具体工程场景后解释；保留其边界和协议依赖。
- 将原先的大段多模态/长上下文诊断脚本改为一份明确标注为演示数据的版本对比记录，并示范如何拆片、找原始失败和结合延迟/成本作决定。
- 更新代表性 benchmark 的任务范围和适用边界，加入 LVOmniBench，并把 2026 年 DocVQA 答案格式发现限定在对应模型与 harness 实验。

## 研究证据

本轮来源、方法细节和外推边界记录在 research/book-07-evaluation-experiments/book07-multimodal-longcontext-evaluation-evidence-2026-11-26.md。核对了 VQA 官方评分代码、DocVQA ANLS 实现、DocInsights 2026 答案格式论文、NIST WER 评测协议，以及 LongShOTBench v2、LVOmniBench、Video-MME、MMLongBench-Doc、RULER、NoLiMa、LongBench v2 和 LongBench Pro 的原始来源。

## 校验和待处理项

- git diff --check：通过，无空白错误。
- 标题序列：重写前后精确一致；本次主体共 786 行。
- 公式源码：5 对展示公式分隔符均闭合；无代码围栏；唯一 Markdown 章节链接存在。
- python3 scripts/build_pdfs.py --dry-run --book book-07-evaluation-experiments：未能继续，环境中找不到 Pandoc。公式的 PDF/实际目标渲染仍待 Pandoc 可用后检查。
- 未运行测试或代码 demo；本章没有保留需要执行的示例脚本。

## 后续推进

当前书籍目标仍在继续，不能因本章完成而停止。接下来完整阅读第八章及其当前章节契约，按相同的初学者、工程实战和锚点保留原则决定是否重写；完成后继续本册后续章节，再逐册推进到第二十四册。
