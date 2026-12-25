# 第十册第四章：小白实战讲解精修（2026-11-27）

## 本轮目标

保留“实验复现方法”的章节主题、标题层级和原文件位置。让初学者从团队复核论文结果的实际场景进入，按可执行的工作顺序理解如何固定 claim、运行对象、数据、资源、环境和评估，再逐步排查差异并按证据范围汇报结论。

## 主要修改

- 将开篇改为长文档问答团队复核 reranker 结果的场景，先交代工程师会追问的数据、评测和端到端延迟问题，再说明运行工件为何需要绑定多项输入。
- 对容差、RunID、资源账本、有效 batch/token、seed 统计、pass@k 和差异向量等七处数学块，先给读者具体输入和可跟算结果，再抽象成公式或记号；构造数字明确标识为教学例子。
- 为 Run manifest 增加实际启动命令、数据许可或访问限制、确定性设置和 kernel/backend 字段，强化结果可追查与复跑条件。
- 限定 PyTorch 随机性和 SDPA backend 行为到 2.15 文档；补充 NeurIPS 2026 MLRC 征稿范围、Checklist 和代码数据指南的会期与用途边界。
- 保留原章节结构、主题职责和代码示例；代码状态标为本轮静态审阅、未运行。更新 `PAPERS.md` 的 MLRC 来源入口。

## 研究依据与边界

本轮定向核对 NeurIPS 2026 Paper Checklist、Code and Data Submission Guidelines 与 Call for Reproducibility，PyTorch 2.15 随机性文档、Codex pass@k 原论文，以及 DVC、Hugging Face Trainer 和 Pineau 等人的复现报告。各来源的适用范围、版本边界和不可外推点见[研究证据记录](../../research/book-10-paper-reproduction-research/reproduction-methods-evidence-anchors-2026-11-27.md)。例子中的准确率、token、资源、seed、候选数和差异值是构造输入，不是本地实验结果。

## 静态验收

- 章节原有标题层级未改变；7 个数学块均在对应的具体例子之后。
- 代码围栏标记共 26 个，成对完整；数学块共 7 个；本章 7 个本地链接目标均存在。
- `git diff --check` 对章节和 `PAPERS.md` 通过；正文未运行 Python 示例、测试、模型或 PDF 构建。
- 目标平台的 MathJax、Mermaid 页面渲染未确认；本轮只做源码静态检查。

## 后续

继续精修第五章《Ablation 与 Controlled Experiment》。逐章工作仍服从本次核心目标：面向小白平铺直叙地解释机制，用实战锚点帮助读者理解实验决策、排错、证据与成本，并达到能和资深项目工程师讨论的深度。
