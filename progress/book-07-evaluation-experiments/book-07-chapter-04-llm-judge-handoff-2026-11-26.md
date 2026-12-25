# 第七册第四章精修交接

日期：2026-11-26

## 本轮完成

- 原位重写 `book-07-evaluation-experiments/chapters/04-llm-as-a-judge.md`，没有新建精修稿目录。
- 保留原有 19 个主节及小节顺序，将讲解改为工程评测路径：评测对象与证据边界、judge 形式、prompt/rubric/schema、偏差与人工校准、稳定性、分歧路由、RAG 案例和生产 pipeline。
- 主例贯穿企业 RAG 政策回答；把公式放在概念与样例之后；保留一个静态诊断 demo，明确未运行。
- 新增研究证据记录 `research/book-07-evaluation-experiments/book07-llm-judge-evidence-2026-11-26.md`。

## 静态验收

- 标题层级与源文件核对，19 个主节和原有小节标题、顺序保留。
- Markdown 本地链接目标核对；代码围栏成对；`git diff --check` 通过。
- Demo 仅手工检查，未运行；没有运行测试套件。

## 后续

继续第五章 `book-07-evaluation-experiments/chapters/05-污染检测与可信评估.md`。本轮开始通读原文，尚未改写。按小白与工程实战的核心读者目标处理，保留其章节契约和必需知识；需对污染类型、相似度检测、时间切分、canary、行为证据及代表性研究重新核验来源和边界。
