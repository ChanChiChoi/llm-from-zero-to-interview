# 第23册第30章研究记录：模型路由

核对日期：2026-12-02
范围：支撑候选选择、质量/成本/时延评估、endpoint 路由、失败恢复和遥测边界；不记录具体当期模型价格或能力排名。

## 证据与可支持主张

| 来源 | 证据类型 | 本章采用内容 | 适用边界 |
| --- | --- | --- | --- |
| [OpenAI Model Selection](https://developers.openai.com/api/docs/guides/model-selection) | 官方模型选择指南 | 用任务目标选择候选并通过相同工作负载实验比较 | 供应商自身建议，不构成跨模型/跨提供方的独立排名 |
| [OpenAI Latency Optimization](https://developers.openai.com/api/docs/guides/latency-optimization) | 官方性能指南 | 区分首 token 与端到端等待，并按代表性流量测量请求/输出 token、时延和模型影响 | 指标边界与 Responses API 相关；其他 runtime/provider 需核实 |
| [FrugalGPT (TMLR)](https://openreview.net/pdf/3bc37598b9fc1a12afe49c84e43e6beb9d8e2c6a.pdf) | 同行评审研究论文 | 提出并评估按查询使用 LLM cascade 的 cost/quality 策略 | 论文任务、模型、价格和数据条件限定结论，不把论文降本比例外推到生产 |
| [LiteLLM Router Concepts](https://docs.litellm.ai/docs/router/learn/concepts) | 官方项目实现文档 | 区分部署分流、retry、fallback 和 cooldown 的可实现结构 | 具体参数和错误行为只适用于相应版本的 LiteLLM |
| [LiteLLM Reliability](https://docs.litellm.ai/docs/router/learn/reliability) | 官方项目可靠性文档 | 错误分类、有限重试、fallback walk 与 cooldown 需要共同定义 | 用于实现示例，不等于唯一可靠性设计 |
| [Google SRE Service Best Practices](https://sre.google/sre-book/service-best-practices/) | SRE 运维方法 | 重试可能放大错误流量；过载时使用退避、队列、动态超时和 load shedding | 通用可靠性原则；具体阈值需由本服务负载确定 |
| [OpenTelemetry GenAI Semantic Conventions](https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/) | 遥测规范 | 提供 GenAI model/provider/usage 等属性概念，指出输入消息可能包含敏感信息 | 规范仍演进，需核对稳定级别和所用 SDK 版本 |

## 研究结论与实现边界

1. 模型选择应先按授权、数据区域、能力和输出契约做硬过滤，再按任务级质量、时延和成本策略选择。
2. 不同任务的质量函数不相同。模型或查询难度分类需验证误路由率，并在困难样本上拆分结果。
3. 模型级联可能改变 cost/quality Pareto tradeoff，但需计入 classifier/verifier 成本、累计延迟、重复 token 和升级失败。
4. endpoint 健康、速率限制和过载保护与模型能力选择是不同层次。冷却、负载均衡和重试需设计为整体。
5. 调用开始流式输出后，透明重试可能重复可见内容或重复副作用；续传需要协议和工具幂等性支持。
6. route trace 应能记录实际模型、策略版本、过滤原因、fallback/degrade、usage、延迟和成本，同时保护请求内容。
7. 不把当前供应商价格、固定模型推荐、论文结果或 Router 默认配置写成稳定书系事实。

## 明确不支持的主张

没有证据支持一个跨任务通用的线性效用函数、固定质量阈值、统一路由价格、所有失败都可 fallback，或“成本路由必然不损质量/延迟”的结论。正文以分层决策流程和可验证指标表达。
