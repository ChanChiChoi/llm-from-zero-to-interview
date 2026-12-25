# 第七册第十一章：错误分析与回归测试继续精修记录

日期：2026-11-30

## 审阅范围与结论

- 本轮完整阅读 `book-07-evaluation-experiments/chapters/11-error-analysis与回归测试.md`，对照第七册简介、目录中的章节职责、当前 02 正文规范，并复读 11 月 27 日交接和既有章节审计；没有因为旧记录写着已完成而略过。
- 本章已经非常贴合本次精修的核心：从“财报年份答错”这个企业知识库案例出发，沿用户可见症状、trace、阶段分类、竞争根因、干预、未见变体和回归集一路讲下去；流程图、时间线/状态表、分层表格和合成审计案例组合得当。关键公式均在问题和算例之后出现，且用于明确口径，没有用符号释义代替工程判断。
- 没有为追求改动数量重写已清楚的教学主线。复核后唯一需要更新的是官方评测文档的工具生命周期提示；新增一个当前状态说明，保留其方法性建议，但避免读者把已退役的 Evals API 当作可执行步骤。

## 正文修改

- 更新 10.1 节及资料清单：明确 OpenAI Evaluation Best Practices 仅用于说明评测工作流；截至 2026-11-30，官方退役清单已将 Evals dashboard、API 和 graders 标为只读，因此该链接不是当前 API 操作指南。
- 本轮没有改变本章的章节职责、案例口径、算法含义或回归测试设计。

## 研究依据

- 本轮重新核对 OpenAI 官方 Evaluation Best Practices、API 退役清单和 Trace Grading 文档；同时核对 Harness-Bench v2、Trial by Trace v1 的固定预印本，以及近期 *When Agents Fail: Model or Harness—Who’s to Blame?* 预印本。
- 新版本状态、论文主张和证据边界见 [`research/book-07-evaluation-experiments/book07-error-analysis-trace-and-eval-docs-2026-11-30.md`](../../research/book-07-evaluation-experiments/book07-error-analysis-trace-and-eval-docs-2026-11-30.md)。新增的多指标 harness 论文没有塞进正文：当前主线已有两个 trace/harness 研究锚点，再添加指标框架会增加术语负担，但不改善新手完成本章诊断闭环的能力。

## 静态验收与遗留项

- `git diff --check` 通过。
- Markdown 静态检查：997 行；16 组成对围栏（4 个 Mermaid、5 个 `math`、5 个 `text`、1 个 JSON、1 个 Python 块）；未闭合围栏 0；行内美元定界符 66 个且为偶数；数学大括号平衡；23 个链接无缺失本地目标；无旧式行内公式定界符、禁用的运算符命令或尾随空格。
- 手工复核多标签支持率分母、Cohen's kappa 合成例、版本回归率/修复率分母和正文中的主要合成汇总；未运行 Python 代码、测试或 benchmark。
- 公式、Mermaid 和其他围栏源码静态检查通过；尚未在 GitHub 页面或 PDF 实际查看渲染，视觉渲染门禁仍待完成。
- 接续任务：继续独立审阅第十二章评估体系综合设计与工程落地，仍按当前 02 锚点审读，不按旧进度跳章。
