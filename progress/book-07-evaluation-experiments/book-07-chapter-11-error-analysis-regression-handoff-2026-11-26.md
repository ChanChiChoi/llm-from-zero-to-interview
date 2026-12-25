# 第七册第十一章精修记录（2026-11-26）

## 正文结果

直接重写原章节文件：book-07-evaluation-experiments/chapters/11-error-analysis与回归测试.md。采用中心不变重写，保留原稿的 97 个 Markdown 标题、层级和顺序。

原稿方法覆盖完整，但读者常先遇到符号、分类表和长代码，再靠经验推断失败怎样一路传到系统输出。新版以“问 2023 年营收却引用 2022 年财报”的合成 RAG 案例串联章节：总体分数与切片 → 可复查 trace → 症状/能力/根因假设/动作分栏 → 可区分干预 → 未见变体 → 回归集 → 样本级版本 diff。教学形式按知识选择场景、表格、执行链路、公式和一个短函数；公式在具体记录和样本之后引入。

重写重点：

- 先用带具体样本量的分层结果演示总分提高如何掩盖局部退化，继而解释错误严重度、误差记录和分母。
- 用一条 RAG trace 讲清症状、能力、假设和动作之间的区别；以数据流表格定位 query、权限、召回、重排、context packing、生成与引用。
- 用完整的财报案例展示固定条件和注入正确证据的干预；明确失败样本中的条件结果不能外推为线上效果，也不能单独分辨检索各阶段。
- 重新讲解标签单位、标注指南、LLM judge 协作、聚类、抽样、严重度优先级、训练污染和回归集生命周期。
- 将原先较长的多段合成审计程序换成 10 条可手工追踪的版本状态表，并保留一个逐条对齐的短 Python 函数。代码标注“静态审阅，未运行”，没有声称执行。
- 在 Cohen's kappa 前先给出两名标注者的样本一致情况与数值代入；其他公式也在其对应的样本、字段或版本状态之后出现。
- 把 CheckList、The ML Test Score、HELM、EvalPlus、trace grading 和近期 harness 研究分层介绍，并说明来源类型与不能推出的结论。

本章作为内容精修，没有更改目录或章节结构。当前指定的设计目录中没有第七册第十一章的独立 02a 文件；正文标题、中心职责以第七册简介/目录和当前章节结构为范围依据。此记录不宣称完成第十一章大纲的独立审视。

## 研究证据

新增来源记录：[第七册第十一章：错误分析与回归测试证据](../../research/book-07-evaluation-experiments/book07-error-analysis-regression-evidence-2026-11-26.md)。本轮查阅 Andrew Ng 的应用型错误分析讲解、Microsoft 的数据切片教学、Hamel 与 Shreya Shankar 的实践 FAQ、ACL CheckList 原论文、Google Research 的 ML Test Score、OpenAI 官方评估/trace 文档，以及 HELM、EvalPlus 和 pytest 官方入口。方法建议、研究结果、产品文档和产品内观测已分开标注适用边界。

## 验收与遗留项

- git diff --check -- book-07-evaluation-experiments/chapters/11-error-analysis与回归测试.md research/book-07-evaluation-experiments/book07-error-analysis-regression-evidence-2026-11-26.md：通过。
- 标题与 HEAD 比对：97 个标题文本、层级和顺序完全一致。
- Markdown 静态扫描：21 条外部链接，无本地链接；34 个围栏成对闭合，其中 6 个 math、4 个 Mermaid、1 个 Python 围栏；未发现未配对的行内美元符号。
- Python 版本对比函数仅静态审阅，未运行；未运行测试。
- python3 scripts/build_pdfs.py --dry-run --book book-07-evaluation-experiments：未完成，环境缺少 Pandoc。PDF 和 GitHub 页面上的公式/Mermaid 实际渲染均未验收；不得标记为渲染通过。
- 继续精修第七册第十二章，再持续推进第七册其余章节与第八至第二十四册；不按历史进度记录跳章。
