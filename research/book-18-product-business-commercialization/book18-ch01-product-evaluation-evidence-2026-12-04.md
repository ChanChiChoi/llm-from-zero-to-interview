# 第十八册第一章：产品评估资料状态核对（2026-12-04）

## 本轮问题

复核第一章总览中的 OpenAI Evals 说明。原文以 2026-11-16 的“计划于 2026-11-30 关闭”为时间快照；截至本记录日期，该截止日已经过去，需要改成已发生的状态，并区分评估方法与具体托管平台。

## 已核实事实

| 事实 | 来源 | 证据范围 |
| --- | --- | --- |
| OpenAI Evals API 和 dashboard 于 2026-11-30 关闭。 | [OpenAI：Migrate from OpenAI Evals](https://developers.openai.com/api/docs/guides/evals) | 官方迁移文档；只证明该托管平台的状态，不证明其他评估产品的状态。 |
| OpenAI 官方评估指南仍讲应用团队如何定义任务目标、收集数据、设定指标、比较结果并持续评估。 | [OpenAI：Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) | 供应商的工程实践建议，不是行业标准，也不构成某种工具必须采用的结论。 |
| 官方迁移指南给出了恢复输入样本、转换评分条件和迁移到 Promptfoo 的步骤。 | [OpenAI：Migrate from OpenAI Evals](https://developers.openai.com/api/docs/guides/evals) | 供应商迁移说明；本轮没有执行迁移，也未运行 Promptfoo。 |

## 边界

- 本轮只更正产品平台的时间状态及其与一般评估方法的区别。
- 未对 Promptfoo、其他评估平台或商业产品作选型推荐。
- 未运行 API、评估、demo 或任何产品部署。
