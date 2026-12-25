# 第二十册第十章：Evaluation Harness 资料核验

核验日期：2026-12-07。以下记录用于核对本章引用的框架行为和研究结果；框架实现不视为跨平台标准，论文结果不外推为所有生产项目的普遍比例。

## OpenAI Agents SDK：确定性测试工具的覆盖范围

- 来源：[Testing — OpenAI Agents SDK](https://openai.github.io/openai-agents-python/testing/)，官方文档，页面于核验日可访问。
- 页面说明，其测试工具在内存中运行，不发起模型、沙箱 provider 或 Realtime API 请求；适合检查应用/SDK 自己拥有的工具编排、handoff、guardrail、retry、session 等行为。
- 文档建议将外部模型、网络协议、沙箱 provider、音频系统等行为交给真实 provider adapter 或集成环境验证；脚本测试不证明真实模型会选择某个工具，也不覆盖 provider wire payload 和网络生命周期。
- 边界：这是 OpenAI Agents SDK 的当前测试边界示例，不能作为所有 Agent Harness 的统一测试分层。

## Inspect：评分结果与分母的处理

- 来源：[Scoring Policy — Inspect](https://inspect.aisi.org.uk/scoring-policy.html)，官方文档，页面于核验日可访问。
- 文档区分三种评分结果：有效 verdict（正确或错误）进入对应指标分母；评分过程抛错会记录在 sample error 中且不产生该 scorer 的 score；`Score.unscored()` 保留原因但不进入指标计算。`None` 也可能表示该 scorer 对样本不适用，且不增加 unscored 计数。
- 文档示例中，一个正确、一个错误、一个 scoring error 和一个无法解析的 grader verdict，在运行继续的前提下，accuracy 是 1/2；评分错误与 unscored 分别记录。
- 边界：分母语义来自 Inspect 自身 scoring policy；其他 Harness 应分别定义并报告自己的错误、未评分和有效 verdict 口径。

## SWE-Gate：功能通过与评审约束遵循

- 来源：[SWE-Gate: Passing Functional Tests Is Not Enough for Software Engineering Agents, arXiv:2609.04167v1](https://arxiv.org/abs/2609.04167v1)，预印本 v1，提交于 2026-09-03。
- 摘要报告：303 个仓库级修复实例，覆盖 75 个开源 Python 仓库；四个 LLM 后端在共同 coding-agent scaffold 下评估；644 个功能测试通过的修复中，221 个未满足给定 review constraints。
- 边界：上述数字只适用于该数据集、约束构造和实验配置，不能当作所有工程项目的违规概率。

## ANCHOR：同时检查 diff 与执行轨迹

- 来源：[ANCHOR: Assessing Naturalistic Constraint Hierarchies and Ordering in Repository-Grounded Agentic Coding, arXiv:2610.16859v3](https://arxiv.org/abs/2610.16859v3)，核验日最新版本 v3，最后修订于 2026-11-17。
- 摘要说明其轨迹评估框架使用规则判定与 LLM judge 检查代码 diff 和执行轨迹；工程约束覆盖修改范围、工作流顺序、验证、工具使用和报告等方面。
- 边界：论文测量的是其 358 项任务、模型和 scaffold 组合下的约束遵循，不等价于对所有 coding-agent 场景的代表性测量。
