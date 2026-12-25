# 第十七册第十章 Agent 评估：正文研究证据

研究日期：2026-12-04

## 评测工作流与测试边界

- [OpenAI API：Evaluate agent workflows](https://developers.openai.com/api/docs/guides/agent-evals)建议从失败 trace 定位偏差，把观察到的失败变成可重复评估；评估应同时检查最终回答和重要中间动作，并在改动前后运行相同用例。正文据此说明 trace 是失败定位材料，回归集则用来确认修复没有带来新的偏差。该文档给出的是评估工作流建议，不代表照做就能覆盖所有生产风险。
- [OpenAI Agents SDK：Testing](https://openai.github.io/openai-agents-python/testing/)说明 SDK 提供的确定性、provider-neutral 内存测试可以检查 SDK/应用负责的编排边界，例如工具执行、handoff、guardrail、重试和 session；真实模型行为、provider、网络、沙箱及音频能力仍要在对应集成环境验证。正文用它区分“应用控制流正确”与“外部模型或服务真实表现”两种问题，不将 mock 测试说成端到端生产验证。
- [OpenAI API：Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)强调先定义目标、数据集和指标，再比较并持续评测；评测集应贴近生产输入，并用人工复核检查自动评分边界。正文采用可复核任务契约、失败切片和 verifier 校准的讲解路线，不把某个指标清单视为通用上线标准。

## Judge 可靠性证据

- [AgentJudgeBench（EMNLP 2026）](https://aclanthology.org/2026.emnlp-main.659/)包含 3,808 个实例、六种 workflow DAG 拓扑和三个难度层级。论文报告 judge 与参考答案的对齐度随难度增加而下降；结构化 rubric 在部分设置中有最多 6.5 个百分点的改善，但并不跨所有 judge-generator 组合稳定泛化。正文只据此支持“按难度校准，不能把 rubric 改善外推为普遍准确率”。
- [RuVerBench（EMNLP 2026）](https://aclanthology.org/2026.emnlp-main.2192/)覆盖 deep research 与 agentic coding 两类任务、2,458 个实例。论文报告 judge 对 prompt 变化的敏感性、批处理准确率与效率之间的权衡，以及多数投票收益递减。正文将这些发现限定在论文所测任务和配置，作为需要分别检查准确性、稳定性和成本的理由。
- [All Verdicts are Not Equal（AACL/IJCNLP 2026）](https://aclanthology.org/2026.aacl-long.207/)在多组模型、benchmark、提示、候选顺序、温度和重复条件下审计 judge；论文报告温度为零仍会出现复测变化，候选顺序能翻转部分困难样本的多数裁决，而且稳定不代表正确。正文据此分开讨论准确性、复测一致性、顺序偏差和弃权覆盖率，不把论文中的错误率作为通用 judge 数字。

## Harness 与重复评测的解释范围

- [When Agents Fail: Model or Harness—Who’s to Blame?](https://arxiv.org/abs/2610.32483)是 2026-10-23 提交的预印本。摘要描述了 4 个通用 harness、4 个核心模型、6 个 benchmark、111 个设置和 52,168 条轨迹，并报告 harness 排名会随模型和 benchmark 改变。正文据此主张评测结果同时绑定模型、harness、环境、预算和数据集；此研究是预印本，其结论仍限于所测组合。
- [Towards Reproducible LLM Evaluation v2](https://arxiv.org/abs/2410.03492v2)于 2025-06-27 修订，研究使用方位推理 benchmark 探索重复实验对分数和预测区间的影响，并指出固定 seed、temperature 为零也不保证所有 API 条件完全确定。正文只将其用于提醒读者区分题目抽样与重复运行，不外推其具体波动数值到 Agent benchmark。

## 本章教学锚点与事实边界

- “促销例外资格判断并创建待审核申请”是合成教学任务：P-EX-3 的 Gold 与 EU 条件、U-13/t-017、Acme 属性、REQ-204、pending_review 状态、其他租户 t-018 及各工具结果均为虚构。该场景用于沿着任务契约、事件账本、验收器、claim、权限和超时恢复逐步讲解，不描述真实企业案例。
- 合成评测集中的 20 个样本、rubric 分数、verifier 混淆矩阵以及 demo 的五条 trace/手工输出都是教学计算，不是外部测量。本章明确说 demo 没有运行评估，也不宣称成功率、成本或安全性结果。
- 成功率、恢复率、claim 支持率、未授权提案率和成本拆分都是需要先定义统计对象、分母与验收边界的工程指标；具体阈值取决于任务风险、预算、环境和人工处置规则。
