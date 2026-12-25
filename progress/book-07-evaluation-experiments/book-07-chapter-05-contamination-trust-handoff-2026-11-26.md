# 第七册第五章精修交接

日期：2026-11-26

## 本轮完成

- 原位重写 `book-07-evaluation-experiments/chapters/05-污染检测与可信评估.md`，保留原有 14 个主节及所有四级以内标题和顺序。
- 以公开 benchmark 成绩审计为贯穿场景，组织为信息路径、数据血缘、exact/near duplicate、时间切分、canary、行为证据、方法选择、holdout 与报告。
- 将污染检测论文收束为“需要什么接口、检测什么信号、结论边界是什么”，加强面向初学者的工程决策表达。
- 将诊断代码缩为标准库 exact-match 小例子，说明其检测范围并标记静态审阅、未运行。
- 新增 `research/book-07-evaluation-experiments/book07-contamination-trust-evidence-2026-11-26.md` 记录本轮来源和适用边界。

## 静态验收

- 章节标题层级与源文件逐项比对，74 个标题完全一致。
- 本章 Markdown 围栏 30 个，成对；本地 Markdown 链接目标存在；`git diff --check` 通过。
- 代码未运行，未运行测试套件。

## 后续

继续第六章 `book-07-evaluation-experiments/chapters/06-reasoning-code-math-eval.md`。先独立通读本章和有效目录/简介，重点看任务可验证性、推理过程、代码执行与数学变体怎样讲给初学者，再对方法事实和评估实践做本轮来源核验。
