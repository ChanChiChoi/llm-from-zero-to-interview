# 第20册第19章 Agent Harness 评测：当前资料与证据边界

核验日期：2026-12-07  
证据状态：source-backed。资料支持对应论文、课程讲义所报告的设计或结果；不代表所有模型、harness、线上流量或本仓库实现。

## 研究问题

第19章回答：如何判断一次 Agent 成绩变化来自哪套完整运行配置；如何比较模型与 harness；如何区分最终交付、操作约束和评测运行器问题；怎样使用 Trace 定位候选原因而不把相关性说成因果；怎样分别报告质量、成本与新任务迁移。

本轮以同一项“修复登录重定向，同时保留用户已有文件修改”的教学任务组织讲解。核查了近年的 Agent/harness benchmark、公开 leaderboard 分解、轨迹归因论文和一份面向 Agent 评测的课程讲义。未运行任何本仓库测试或评测程序。

## 直接来源支持的内容

| 来源 | 支持的内容 | 边界 |
|---|---|---|
| Han 与 Sun, *How good is your harness? Statistical evaluation of coding harnesses* | 在 Terminal-Bench 2.0 公开 leaderboard 上，作者用 harness–LLM 配对分解分数差异；其分析报告 harness 效应量级可与 LLM 效应相近，并观察到配对差异。 | CTB@ICML 2026 workshop 论文对已有公开 leaderboard 作观察性分析，不是随机受控因果实验。总体配对设计稀疏、不平衡；交互只在完整的 3 harness × 9 LLM 子矩阵估计。不能据此建立普遍模型或 harness 排名。来源：[OpenReview PDF](https://openreview.net/pdf/99eabc2ce65fd2871a253a0a57954c934ea9e6b0.pdf)，访问日期 2026-12-07。 |
| Yao et al., *Harness-Bench: Evaluating Agent Harnesses across Models and Realistic Workflows*, arXiv v2 | 作者比较多种原生 model–harness 配置，在共同任务和外部预算下保存任务 artifact、轨迹、用量及 verifier 结果；报告不同模型上的 harness 选择、全额完成率、平均质量和成本次序可能不同。 | 固定 v2 的 arXiv HTML 正文摘要报告 300 个任务；同版 arXiv 摘要页报告 106 个任务。本文不引用任务总数，仅采用其“任务结果+交付物+过程+资源”的评测设计样本。研究任务、配置与价格均有边界。来源：[arXiv v2 HTML](https://arxiv.org/html/2605.27922v2)，访问日期 2026-12-07。 |
| Cao et al., *Trial by Trace: Benchmarking AI Agent Harnesses for Reliability and Failure Attribution*, arXiv v1 | 论文定义 95 个机制任务，比较 4 个 harness 与 9 个模型，报告 3,420 次运行；分开评分任务结果和 harness criteria。摘要称 31.1% 的运行完成任务但至少违反一项 harness criterion。 | 该组合数恰为 95×4×9；每个 task–model–harness cell 是一次被选中的执行，不是重复试验，不能估计每个配置的运行方差。作者的失败传播链是候选归因证据，不等于未经复核的根因。31.1% 仅适用于该论文的任务和判定条件。来源：[arXiv v1](https://arxiv.org/abs/2610.32285v1)，访问日期 2026-12-07。 |
| Ding et al., *Harness-Delta Attribution: Dissecting Gains From Harness Evolution*, arXiv v1 | 固定模型权重、调整 prompt/tools/orchestration 后，可以把 search-set 提升与题目适配、额外推理资源及留出表现一起分析。摘要报告作者在 21 个显著 search-set 改进设置中，把平均 54% 与 14% 分别归于其定义的 overfitting 和 test-time scaling。 | 这些百分数是特定方法和研究设置的分解，不是其它项目的固定比例；剩余项是作者方法定义下的上界，不能直接当作已证实的因果泛化收益。来源：[arXiv v1](https://arxiv.org/abs/2610.22466)，访问日期 2026-12-07。 |
| Harvard CS2680, *Agent evaluation and benchmarks* 课程讲义 | 用具体任务、一次 episode 和 grader 讲解 task、trial、trajectory、outcome；明确说明每项任务的多次 trial 用于观察运行变异，不会创造新任务；并通过退款/API 例子区分最终状态与过程约束。 | 这是课程讲义与知识组织样本，不是其教学顺序在不同读者中更有效的实证研究。来源：[课程讲义](https://cs2680.seas.harvard.edu/notes/agent-evaluation)，访问日期 2026-12-07。 |

## 教学组织和工程边界

- 正文沿单一登录重定向任务讲清评测对象、比较方案、配对测试、验收分层、Trace 诊断、资源取舍和留出任务；方法从可见工作流与验收证据逐步推进到公开研究的结果边界。
- 登录重定向任务、c17、settings.py 的保护要求、模型 A/B 与表格中的小样本数字均为教学构造，不能误读成研究测量。
- 本地没有执行 harness 对照、Agent、verifier 或 benchmark；正文方法是评估设计建议，不是本仓库评测能力声明。
- arXiv 摘要页、固定版本正文、leaderboard 与产品配置可能有版本差异。引用研究数字前必须锁定版本、实验单位、任务范围和指标分母。
- 本轮正文未保留公式；未生成或检查 PDF 排版。
