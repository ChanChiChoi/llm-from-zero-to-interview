# 第九册第十章精修记录

日期：2026-12-01

## 范围与目标

- 正文：book-09-data-engineering/chapters/10-data-attribution与valuation.md
- 依据第九册目录交付物：目标依赖的归因线索、消融与价值决策记录。
- 讲解目标：以固定训练预算下数学、代码、中文、安全和旧论坛数据的取舍为例，带读者从目标和治理门禁走到匹配实验、收益/副作用、成本和决策回放。

## 修改内容

- 在原章节文件内整体重写，没有创建单独的精修稿。
- 先讲 attribution 和 valuation 分别解决什么项目问题，再按候选线索、proxy、受控干预、切片复验解释证据强弱。
- 用等量替换对照讲清数据内容变化与训练量变化的区别；增加目标指标、护栏、成本与决策分支。
- 保留 influence functions、Data Shapley、小模型 proxy、主动学习和源级/样本级分析，但说明各自是线索、近似或任务依赖的分摊方法。
- 先做授权、隐私、污染和来源追踪硬门；负价值、低价值和不能使用的数据分开处理。
- 将原来的公式推导和长代码示例改为一条决策流程、记录字段、常见错误修复表和面试回答路径。

## 研究证据

- 新增：research/book-09-data-engineering/data-attribution-valuation-practical-evidence-2026-12-01.md
- 核对 DataDecide、DoReMi、Influence Functions、Data Shapley 和 A Pretrainer’s Guide 的正式论文页面；报告实验数字时限定到原论文设置。

## 静态验收

- 正文 279 行；Mermaid 围栏成对；无公式和代码围栏。
- 本章外链指向相应论文正式页面；相对 Markdown 链接目标检查通过。
- `git diff --check` 通过。
- `python3 scripts/build_pdfs.py --dry-run --book book-09-data-engineering` 未能完成：环境找不到 Pandoc；公式渲染验收不适用。
- 没有运行自动化测试或示例代码。
