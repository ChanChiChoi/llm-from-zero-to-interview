# 第十册第一章精修记录

日期：2026-12-01

## 范围与目标

- 正文：book-10-paper-reproduction-research/chapters/01-研究方法总览.md
- 依据目录交付物：研究流程图与证据检查清单。
- 以企业知识助手是否增加 reranker 为贯穿案例，让初学者会把论文主张拆成任务、假设、对照、指标、成本和边界；面试时能解释证据强度和下一步实验。

## 修改内容

- 在原章节文件内整体重写，未创建精修稿目录。
- 将原 20 节重复讲解收束为从问题定义到项目决策的连续步骤。
- 用一个完整的假设数据案例解释共同分母、百分点变化、逐题改善/退化和 P95 延迟；明确数字仅为教学输入。
- 用对照表讲 baseline 公平性、消融、证据分层、复现范围、负结果和资源判断；删去三组数学公式和重复的长篇 RAG Worked Case。
- 增加可直接填写的研究证据卡和面试回答结构，保留论文原始来源及结论边界。

## 研究证据

- 新增：research/book-10-paper-reproduction-research/research-methods-practical-evidence-2026-12-01.md
- 核对复现术语综述、AAAI 复现研究、NeurIPS 2026 checklist/code/data 指南，以及 LoRA、DPO 原论文页面。
- 会议政策注明按年份和 track 核对；复现研究数字绑定其样本和 40 小时时间上限。

## 静态验收

- 正文 216 行；Mermaid 围栏成对；本地 Markdown 链接通过；无公式或代码围栏，公式渲染验收不适用。
- `git diff --check` 通过。
- `python3 scripts/build_pdfs.py --dry-run --book book-10-paper-reproduction-research` 未能完成：环境找不到 Pandoc。
- 没有运行自动化测试或示例代码。
