# 第九册第四章精修记录（2026-11-30）

## 目标

按当前写作规范精修《去重与污染检测》，面向初学者讲清训练内部重复与训练/评估暴露的区别、候选检索的边界、处置依据和验证成本。正文直接改原文件；未用旧 progress 记录决定章节范围。

## 修改

- 将重复数据的训练预算取舍改为先看“约 100B 独立 token 重复使用”与“扩大到约 1T token 一轮”的实战对照，再介绍 NeurIPS 2025 的受控发现与边界。
- 在近重复、MinHash、LSH、SimHash 和 embedding 部分补足新手术语，保留先举例/手算、后给公式的教学顺序。
- 重写 4.9 的保留策略说明，先说检测与保留是两种决定，再解释高频/长片段与低频/短片段的不同处置；研究结果改成便于比较的表格并标注数据与评测边界。
- 按可用访问条件重组污染探针：训练语料直接检索、黑盒模型问答探针、读取模型内部表示；解释 DCQ、MIA、Self-Critique、LaRA 及其证据局限。
- 补充 benchmark、holdout、GRPO、RAG、AST、hash、provenance 等首次解释；为版本回放和审计代码增加面向初学者的阅读路径与注释。
- 将本章算例中的比例、百分比、集合和代入计算调整为数学格式；代码示例仍未执行。

## 研究依据

新增来源笔记：[data-engineering-dedup-contamination-evidence-2026-11-30.md](../../research/book-09-data-engineering/data-engineering-dedup-contamination-evidence-2026-11-30.md)。核对了 NeurIPS 2025 重复数据研究、2026 子文段去重预印本、DCQ 与 MIA 研究、ICLR 2026 Self-Critique 和检测脆弱性研究、EMNLP 2026 LaRA，以及 ICML 2025 benchmark 刷新策略评估。研究数字限定于原文数据、模型、训练预算和评测条件。

## 静态验收

- `git diff --check -- book-09-data-engineering/chapters/04-去重与污染检测.md`：通过。
- Markdown 代码/数学围栏：40 个开闭配对，无错配。
- 章节本地 Markdown 链接：37 个目标，未发现缺失。
- 手工复核 Jaccard、MinHash 方差、LSH 候选概率、exact 去重率、canary exposure、重复误差率和污染案例分母。
- 阈值审计示例：静态阅读并按输入逐项手算，未执行；未运行测试。
- `python3 scripts/build_pdfs.py --dry-run --book book-09-data-engineering`：失败，环境中缺少 Pandoc。由于本次调整了公式正文格式，PDF 公式渲染门禁尚未完成；未能检查目标 PDF 的实际呈现。

## 后续

继续按目录顺序精修第九册第五章《Data Mixture 与配比》，不因本章或旧进度记录停步。
