# 第十八册第二章：需求发现与评估资料复核（2026-12-04）

## 本轮问题

核对章节关于发现真实用户任务、通过访谈/观察/业务记录交叉取证，以及 OpenAI Evals 当前状态的引用。复核用于检查讲解边界，不把指南或供应商文档当成某一产品方案有效的实验证据。

## 资料与证据范围

| 来源 | 本轮核对内容 | 可支持什么 | 不能支持什么 |
| --- | --- | --- | --- |
| [GOV.UK：User research in discovery](https://www.gov.uk/service-manual/user-research/user-research-in-discovery) | 发现阶段要了解用户、目标、当前做法和问题；可观察、访谈并检查既有数据；研究范围应纳入不同用户。 | 本章“先还原用户任务，并结合多种研究材料”的方法解释。 | 不能证明客服助手需求、模型效果或商业价值。 |
| [GOV.UK：Contextual research and observation](https://www.gov.uk/service-manual/user-research/contextual-research-and-observation) | 在实际工作环境观察用户，可帮助理解其工作方式、障碍和补救行为；观察方式会影响自然程度与理解深度。 | 说明现场观察能补充访谈，但研究者需要记录情境并理解观察边界。 | 不能把少量观察直接外推成总体发生率。 |
| [OpenAI：Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) | 官方指南涉及应用任务目标、数据集、指标、比较和持续评估。 | 支持对模型应用定义可重复的任务评估。 | 不构成行业标准、独立审计或用户研究的替代。 |
| [OpenAI：Migrate from OpenAI Evals](https://developers.openai.com/api/docs/guides/evals) | 官方当前页面说明 Evals API 和 dashboard 于 2026-11-30 关闭，并提供迁移步骤。 | 支持本章标注具体平台状态及其迁移信息。 | 不支持对 Promptfoo 或其他平台作选型结论；本轮没有执行迁移。 |

## 结果边界

- 本章的访谈、观察、离线集和试点数字都是明确的教学假设，不是实测数据。
- 面试回答段落只是把章内案例压缩成任务、基线、证据范围和下一步的口头说明，不增加案例之外的实测结论。
- 本轮未运行用户研究、评估平台、模型/API、demo 或 benchmark。
