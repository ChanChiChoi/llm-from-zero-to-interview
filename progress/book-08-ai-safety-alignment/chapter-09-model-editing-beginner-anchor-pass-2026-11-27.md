# 第八册第九章 Model Editing 与 Unlearning 入门锚点复核

## 本轮范围

- 完整阅读 `book-08-ai-safety-alignment/chapters/09-model-editing与unlearning.md`，共 1,700 行。
- 保持章节主题、标题与方法分工不变，重写 §1.1、§4.1 和 §6.2 的公式入口；不表示整章已完成整册验收。

## 诊断与改动

本章已有事实更新与数据删除的业务区分、ROME/MEMIT/MEND/SERAC 方法比较、可复算的矩阵例子、企业 RAG 案例和完整 unlearning 审计闭环。主要断点在几处核心定义仍先给抽象符号：新读者还未看到 token 如何逐步生成，就先读整段概率；MLP 公式先于状态流；MEMIT 批量约束先于为什么要把多条更新放在一起。

- §1.1 先从“产品 A 的负责人”问答逐 token 生成讲起，再引出整段概率公式；补充 token 是模型处理的文本单位，变量 $x$、$y$ 在公式前交代。
- §4.1 先沿一个位置的状态说明 MLP 投影、非线性、投影回残差流的过程，再给出简化公式，并说明省略的实现项。
- §6.2 先设定两条已授权的产品负责人更新，用输入表示/目标输出表说明批量约束的任务；明确 MLP 的 key/value 是解释模型计算的抽象称呼，与自注意力 K/V cache 不同。原有矩阵式和后续手算保留为机制抽象与推导，不冒充完整 MEMIT 实现。

## 研究依据

2026-11-27 复核 OpenAI GPT-4 技术报告、EMNLP 2021 前馈层 key-value 论文、ROME 原论文、MEMIT 原论文和作者项目页。来源、支持主张及边界写入 `research/book-08-ai-safety-alignment/model-editing-unlearning-evidence-2026-11-03.md`。MEMIT 成千上万条编辑的结果只限定于论文所测 GPT-J 6B、GPT-NeoX 20B 与其任务设置。

## 校验与遗留项

- `git diff --check` 通过；本章 Markdown fence markers 共 74 个，为偶数。
- 本轮新增数学表达式与公式入口按源码和含义复核；GitHub/PDF 页面渲染未查看，公式渲染验收未完成。
- toy demo 只做静态阅读，未运行；代码状态日期更新为 2026-11-27。
- 后续继续审阅第十章及本册其余章节；本记录不是第九章整体验收。
