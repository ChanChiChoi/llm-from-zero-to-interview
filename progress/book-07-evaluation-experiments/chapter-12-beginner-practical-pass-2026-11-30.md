# 第七册第十二章：小白实战讲解复核

日期：2026-11-30

## 本轮目标与范围

核心目标保持不变：让具备本册声明前置的初学者读懂实际评估对象和运行过程，并能向企业资深项目工程师解释任务定义、版本与证据链、失败边界、验证方式和发布取舍。

本轮按主题思想不变重写的方式复核原章节。重新完整阅读 1,171 行正文；结合第七册《简介》和《目录》确认章节职责仍是把第 1—11 章的方法接成数据、执行、评分、分析与发布门禁。本册没有单独的第十二章 02a 大纲文件，章节契约以现行《简介》和《目录》为准。既有 2026-11-27 交接及审计只用于恢复线索，没有据其跳过正文复读。

## 教学判断与修改

原稿已经用企业知识助手 A→B 迁移贯穿任务契约、样本、评分、线上实验、失败分析与发布决定；知识锚点组合包括业务问题、任务契约卡、加权和风险切片算例、样本记录表、框架比较表、运行对象链、Mermaid 数据流、状态表、manifest 和完整性诊断 demo。主线符合本轮方向，无需为了形式大范围重写。

本轮把第 11 节对象关系改成同一条“2023 年营收引用到 2022 年年报”的逐步执行轨迹：从样本和任务契约，经过固定运行配置、独立 attempt、trace、引用 rubric 的评分，到按切片汇总和 `hold` 决定；逐步说明能观察到什么、何时还不能断定根因。它与表格、流程图和状态轴共同构成小白可复走的系统级锚点。

具体改动：

1. 首次出现 P95 时解释其含义和它观察慢请求的用途；首次出现 trace 时解释调用轨迹里要记录的主要步骤与输入输出。
2. 将“Eval Platform”标题改为“评估平台”，并把 Mermaid 中的 Run manifest 改为“运行清单（manifest）”。
3. 更新 §11.9 和 §15.6 的 OpenAI 托管 Evals 状态：2026-11-30 核验时官方弃用页仍列为 `Read-only`，shutdown date 是当天；`Working with evals` 指南仍用 scheduled wording。明确这只是公开时间表，未登录账户或调用接口核验实际可用性。
4. 在 §15.1 区分 `openai/evals` GitHub 开源仓库与托管 Evals dashboard/API，避免把服务生命周期错误套到代码仓库。
5. 将相同生命周期状态同步到 `PAPERS.md`。`GLOSSARY_EN_ZH.md` 已有 P95、trace、manifest 和评估状态向量词条；面试题、练习和知识图谱已有评估平台及 attempt/trace 链路，本轮不重复添加。

## 研究依据

本轮在 2026-11-30 定向复查 OpenAI API deprecations、Working with evals、`openai/evals` README、Anthropic《Demystifying evals for AI agents》、MLflow Regression Testing/Evaluation Datasets 及 OpenTelemetry `gen_ai.evaluation.result`。公开页面的支持范围、实际阅读内容和边界已追加到 `research/book-07-evaluation-experiments/book07-evaluation-system-engineering-evidence-2026-11-26.md`。

关键边界：OpenAI 的页面说明官方计划，不能代表具体账号当天已完成关闭或完全不可用；Promptfoo 只是弃用页列出的迁移路径，不是本章对所有团队的工具选型结论。Anthropic 的 Agent eval 定义用于讲清 task、attempt、trace、outcome 之间的关联，不据此要求记录未公开的内部思维过程。MLflow 与 OpenTelemetry 资料用于说明工作流和字段，不证明样本代表性、grader 有效或评估结论正确。

## 静态检查与未完成项

- 正文 1,171 行，围栏 6 对（math、Mermaid、YAML、Python 各 1 对，text 2 对），无未闭合围栏；行内 `$` 定界数为 14，成对；本章本轮未修改数学公式。
- 手工复核加权例子：`(7+2×1)/(8+2×2)=9/12=75%`；风险切片为总体 `99%`、权限敏感切片 `1/2=50%`。静态链接扫描未发现缺失的本地目标；`git diff --check` 通过。
- 代码未改、未运行；本轮没有运行测试、benchmark 或 PDF 构建。既有合成完整性 demo 的状态仍是“静态审阅，未运行”。
- 本轮没有实际查看 GitHub/PDF 的 MathJax 渲染；公式源码与当前数值口径已复核，但视觉渲染状态仍为待验，不能标记公式渲染门禁通过。
- 第七册其余专题章节及整册连续复读、最终门禁仍未完成；继续按序审阅第十三章，不结束全册或跨册 goal。
