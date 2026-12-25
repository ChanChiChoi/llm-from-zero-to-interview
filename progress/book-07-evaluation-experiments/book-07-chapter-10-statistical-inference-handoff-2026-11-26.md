# 第七册第十章精修交接（2026-11-26）

## 本章结果

- 直接修改原文件：`book-07-evaluation-experiments/chapters/10-统计显著性与实验设计.md`。
- 保留与 HEAD 完全一致的 96 个 Markdown 标题及其顺序，未改目录结构。
- 按正文规范 02 的锚点组合讲解：企业租户 A/B 场景、分析单位表、配对结果表、逐项计算、公式和执行记录。主要公式前先说明任务、数据和决策问题。
- 重写 estimand、分析单位、配对差、均值/比例/分位数、假设检验、区间、bootstrap、MDE/功效、多重比较、CUPED、消融和统计审计案例；保留方法适用条件、失败边界、成本与行动解释。
- 将原本长篇统计演示代码改为简短的配对计数与 McNemar 精确检验示例，明确标为“静态审阅，未运行”；输出值逐项手算并注明范围，不声称代码已执行，也不提供未经核对的 bootstrap 区间端点。
- 按模块 04 将数学变量、向量、比例和计算改用行内/块公式格式。
- Noisy but Valid 段落已按 ICLR 2026 论文全文收紧：限定于二元失败率认证；说明第一类错误界包含依赖 judge 与校准样本规模的近似误差项；补充很小校准集、罕见失败、主观标签分歧和 judge 选择复用数据的限制。

## 研究与证据

- 新增研究记录：[第七册第十章统计推断证据](../../research/book-07-evaluation-experiments/book07-statistical-inference-evidence-2026-11-26.md)。记录 ACL 2018 检验选择指南、ICLR 2026 Noisy but Valid 全文边界和在线实验置信序列的原始资料及适用条件。
- 本文新增的关键来源链接指向 ACL Anthology 与 ICLR/OpenReview 原始材料；既有的 Bootstrap、CUPED、Holm、BY、NLP 评估和 LLM 复现资料仍保留。

## 静态验收

- `git diff --check -- book-07-evaluation-experiments/chapters/10-统计显著性与实验设计.md`：通过。
- 标题比对 HEAD：96 个标题的文本、层级和顺序完全一致。
- Markdown 链接：26 条；1 条本地链接存在；无失效本地链接。
- 数学/代码围栏：41 个 `math` 围栏和 1 个 Python 围栏闭合；未发现单行未配对 `$`。
- `python3 scripts/build_pdfs.py --dry-run --book book-07-evaluation-experiments` 未能完成：环境缺少 Pandoc。PDF 与 GitHub 页面公式的实际渲染仍未验收。
- 未运行本章示例代码或测试。

## 后续

继续精修第七册第十一章，再按同一读者目标持续推进第七册后续章节及第八至第二十四册；不依据既有 progress 条目跳过正文。
