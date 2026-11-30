# 第七册第十一章：Agent trace 与评测工具文档补充证据

研究日期：2026-11-30。复核 trace grading、评估工作流文档的生命周期，并查看近期模型—harness 失败分析研究的版本化范围。

## OpenAI Evaluation Best Practices 与平台退役

- **来源与版本：** OpenAI, [Evaluation Best Practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)，及官方 [API deprecations](https://developers.openai.com/api/docs/deprecations)，访问日期 2026-11-30。
- **支持事实：** Best Practices 页面建议围绕具体应用定义目标、选择相关数据和指标、比较变更并持续评估；同一页面提示 Evals 平台退役。官方 deprecations 页面将 Evals dashboard、API 和 graders 列为 2026-11-30 只读，并给出其产品生命周期状态。
- **证据等级：** source-backed（官方产品文档）。
- **边界：** 可支持通用评估流程建议，不证明某个样本、judge 或上线门槛有效。产品 API 入口随生命周期变化；不应把该页面当作当前 Evals API 操作指南。

## OpenAI Trace Grading 文档

- **来源与版本：** OpenAI, [Trace grading](https://developers.openai.com/api/docs/guides/trace-grading)，访问日期 2026-11-30。
- **支持事实：** 文档把 trace grading 描述为对 Agent 端到端 trace 赋予结构化分数或标签，并把 trace evals 用于跨样本比较变更、发现回归和验证改进。
- **证据等级：** source-backed（官方产品文档）。
- **边界：** 产品文档描述工作流，不能证明 grader 对某个任务有效，也不能证明 trace 中某个可疑动作就是失败根因；仍需人工校准和中间证据。

## Harness-Bench v2 版本复核

- **来源与版本：** Yao 等，[Harness-Bench: Evaluating Agent Harnesses across Models and Realistic Workflows](https://arxiv.org/html/2605.27922v2)，arXiv v2，2026-10-15；访问日期 2026-11-30。
- **支持事实：** 固定 v2 页面说明其包含 300 个沙箱任务，比较七种 harness；一般任务使用十个模型后端，多模态任务使用七个支持后端，设置组合共 20,454 个。论文将总任务结果、完全交付、成本和执行 trace 分开报告。
- **证据等级：** source-backed（版本化预印本）。
- **边界：** 结论绑定论文的任务、模型/harness 版本、执行预算和评估协议；当前项目页或后续版本不能替代 v2 的固定快照。具体排名和分数不应外推到生产部署。

## Trial by Trace v1 版本复核

- **来源与版本：** [Trial by Trace: Benchmarking AI Agent Harnesses for Reliability and Failure Attribution](https://arxiv.org/html/2610.32285v1)，arXiv v1，2026-10-23；访问日期 2026-11-30。
- **支持事实：** v1 论文称其 TraceTrial-Bench 包含 95 个机制导向任务；使用 4 种 harness、9 个模型评估 3,420 次运行，并提出分开评估任务结果与 harness 可靠性、用轨迹和多来源证据支持运行级失败归因。作者报告有 31.1% 的运行任务成功，但至少未通过一项 harness criterion。
- **证据等级：** source-backed（版本化预印本）。
- **边界：** 样本、系统和比例只属于论文实验设置；候选归因仍受任务 oracle、证据包、标注与其验证流程约束，不能直接认定为任意生产 trace 的根因。

## When Agents Fail: Model or Harness—Who’s to Blame?

- **来源与版本：** Zhang 等，[When Agents Fail: Model or Harness—Who’s to Blame?](https://arxiv.org/html/2610.32483v1)，arXiv v1，2026-10-23；访问日期 2026-11-30。
- **支持事实：** 预印本提出五种互补测量：任务正确性之外的有效完成率、特定模型与 harness 的匹配度、跨模型适配度、模型—harness 交互残差和 token 负载。论文在 6 个 benchmark、111 个设置和 52,168 条轨迹中报告 harness 排名随模型与任务变化，任务完成和有效完成也可能给出不同判断。
- **证据等级：** source-backed（arXiv 预印本）。
- **边界：** 这是一种新的测量框架和有限模型/harness 面板下的实证结果；指标定义与名次不能直接当作通用生产标准或因果根因证明。
