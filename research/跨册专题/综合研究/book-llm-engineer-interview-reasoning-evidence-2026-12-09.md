# 补充篇第 61 章面试推理研究记录

检索日期：2026-12-09。来源用于支撑应用级评测、检索测量、成本/时延排查和 Agent 边界；产品 API 可用性不作为本章通用建议。

## 主要发现

1. OpenAI 当前 evaluation best practices 将应用 eval 组织为目标、代表性数据集、指标、对照运行和持续评测；建议把历史/生产失败变成回归样例，结合自动评分和人工判断，并避免只凭通用分数或主观观感判断。
2. Sentence Transformers 的信息检索 evaluator 以 query、corpus 和相关文档标注为输入，计算 MRR、Recall@k、NDCG 等检索指标。指标分别观察相关结果是否进入候选集、是否靠前；需要按业务请求集解读，不能代替最终回答评测。
3. OpenAI latency optimization 文档建议先按真实流量测 TTFT/end-to-end、p50/p95、token 和各阶段耗时，再优化慢段；建议减少无用输入/输出、少做串行调用、并行独立工作、适用时使用缓存，并在相同请求上同时看质量。
4. OpenAI Agent evals 指南建议查看 run trace 定位工具选择、参数、审批或 handoff 的偏差，再把失败改成固定回归用例。OpenTelemetry spans 可用于表示一次操作并关联跨服务执行；schema/字段应按项目治理选定。
5. OWASP 2026 Excessive Agency 指出 Agent 风险可由工具功能过多、权限过大和自治过强产生；建议限制工具能力与权限、用 schema 校验参数，并对高影响动作做独立授权和人工审批。
6. OpenAI 官方 fine-tuning 资料当前有服务可用性时间边界，本记录只引用其通用数据/评测方法；正文不建议依赖任何一家供应商的 fine-tuning endpoint。

## 来源与边界

| 来源 | 检索内容 | 可支持的结论 | 边界 |
| --- | --- | --- | --- |
| [OpenAI Evaluation Best Practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) | 评测流程、代表性数据、失败回流、人工校准 | 应用级 eval 实操步骤 | 厂商指南，不是唯一框架 |
| [Sentence Transformers Retrieval Evaluation](https://www.sbert.net/docs/package_reference/sentence_transformer/evaluation.html) | query/corpus/relevant docs 与 MRR、Recall@k、NDCG | embedding/retrieval 的离线排序测量 | 检索指标不等于端到端回答质量 |
| [OpenAI Latency Optimization](https://developers.openai.com/api/docs/guides/latency-optimization) | TTFT、端到端测量、分位数和优化方向 | 先测瓶颈、再针对性优化 | API 机制及推荐可能随模型/provider 变化 |
| [OpenAI Evaluate Agent Workflows](https://developers.openai.com/api/docs/guides/agent-evals) | traces、工具选择/参数检查、故障回归 | Agent 中间行为的诊断方式 | 示范使用 OpenAI Agents SDK |
| [OWASP LLM03:2026 Excessive Agency](https://genai.owasp.org/llm2026/llm032026-excessive-agency/) | 最小工具、最小权限、schema、审批 | Agent 安全设计建议 | 风险指南，不替代项目威胁建模 |
| [OpenTelemetry Trace semantic conventions](https://opentelemetry.io/docs/specs/semconv/general/trace/) | span 和跨服务追踪概念 | trace 能关联系统操作 | 当前规范有 Mixed 状态，按具体版本选字段 |

## 未验证边界

- 未对具体 embedding、RAG 或 Agent 系统执行评测；指标和样本量需由实际业务定义。
- 未声明 RAG、fine-tuning、prompt 或长上下文存在统一优选顺序。
- 所有候选人故事和指标示例都必须由读者的真实经历和可复现数据替换。
