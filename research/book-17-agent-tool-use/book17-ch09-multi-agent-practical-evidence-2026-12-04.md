# 第十七册第九章 Multi-Agent：正文研究证据

研究日期：2026-12-04

## 编排模式与可观测性

- [OpenAI Agents SDK：Agent orchestration](https://openai.github.io/openai-agents-python/multi_agent/)区分由 LLM 决定后续步骤与由代码固定流程，并介绍 coordinator 调用专门 Agent（Agents as tools）和把当前对话交给专门 Agent（handoffs）的差别。正文据此解释保留最终汇总权与交接会话控制权两种选择；该文档描述的是 SDK 提供的模式，不证明其中一种对所有任务更优。
- [OpenAI Agents SDK：Tracing](https://openai.github.io/openai-agents-python/tracing/)说明其 trace 可记录模型生成、工具调用、handoff、guardrail 及自定义事件。正文只将其作为 SDK 的可观测事件示例；日志是否记录敏感字段、保留多久及如何脱敏仍由实现决定。

## 并行研究系统的公开证据

- [Anthropic：How we built our multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system)，发布日期 2025-06-13。文章报告由 Opus 4 做 lead、Sonnet 4 做 subagents 的系统，在其内部 research eval 上比单独 Opus 4 高 90.2%；优势特别出现在同时调查多个方向的 breadth-first 查询。文章也把 token 使用、工具调用数量和模型选择列为 BrowseComp 表现的重要解释因素。
- 该结果属于发布方内部评测的单一配置。摘要没有把 90.2% 解释为百分点，也不足以单独还原全部预算、成本和延迟比较。因此正文不将其改写为普遍准确率或线上收益保证，并提醒读者继续核对任务、预算、总 token、工具调用和计分口径。

## 多用户共享资源下的协调失败

- [Anthropic Alignment Science：Worse Together](https://alignment.anthropic.com/2026/worse-together/)及[论文](https://arxiv.org/abs/2610.00583)研究多个用户各自委托 Agent、Agent 又共享预算、日历、订单或发布队列等资源的场景。论文摘要报告 5 个模型、77 个场景、4 类环境；其协调者与逐用户团队比较只支持这些实验条件下的观察。
- 研究记录了团队成员过早提交共享订单、未把待处理消息读入决策等行为，并测试了与环境相关的缓解措施。正文用它说明“消息已送达”不等于“执行者已读取”，同时明确该结论不能推广成所有 Multi-Agent 系统都不如单 Agent。
- [MAMUBench 官方仓库](https://github.com/safety-research/MAMUBench)说明发布版覆盖 3 类环境、74 个场景；其中包含可运行的 merge-queue 环境代码，但这 3 个 merge-queue 场景不计入 74。论文的实验范围是 4 类环境、77 个场景，两者不能混为一个数字。正文未将 benchmark 场景数用于比较系统性能。

## 教学锚点与事实边界

- 发布后搜索接口延迟升高、v1.8.4、300/620 毫秒 p95、错误率和回滚阈值均是合成设定，用于走查任务拆分、统计口径核验、权限隔离和人工责任，不是公开事故或本地实测。
- 结论只说发布时间与指标变化相邻；没有证据证明因果。回滚阈值只触发值班人员评估，Agent 在锚点中没有生产写权限。
- 成功率差值、消息有效率、证据支持和成本拆分是工程评估定义；实际阈值需按任务合同、配对基线和风险标准另行确定。
