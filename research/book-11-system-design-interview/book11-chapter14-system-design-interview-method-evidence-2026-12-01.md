# 第 11 册第 14 章：系统设计面试方法与证据

检索日期：2026-12-01

## 本章用途

本章把前面章节的设计主题汇总为可练习的系统设计面试流程。证据用于校准容量估算、检索评估、流式传输、可观测性和风险治理的讲法；它们不代表“远岑企业助手”的线上测量，也不能替代目标组织的服务契约、压测和威胁建模。

## 主要来源与可以支持的判断

| 来源 | 可支持的内容 | 适用边界 |
| --- | --- | --- |
| Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023, [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | KV Cache 会随序列动态增长；碎片与重复存储会限制批处理容量；分页式管理是针对该问题的一种实现。 | 论文报告的吞吐结果依赖其模型、硬件、基线和负载，不能直接当作当前平台的 SLA 或提速承诺。 |
| Zhong et al., *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*, OSDI 2024, [arXiv:2401.09670](https://arxiv.org/abs/2401.09670) | Prefill 与 decode 争用资源；TTFT 和每 token 延迟是不同目标；分离执行可以独立配置资源，但要承担跨阶段通信代价。 | 论文给出的收益来自特定实验环境；是否拆分要在自己的网络、利用率、请求长度和SLO下验证。 |
| Gao et al., *Retrieval-Augmented Generation for Large Language Models: A Survey*, [arXiv:2312.10997](https://arxiv.org/abs/2312.10997) | RAG 可从检索、上下文增强和生成环节分析，并存在多种系统形态。 | 综述用于组织技术地图，不证明某种 RAG 结构在具体语料或业务上更优。 |
| Thakur et al., *BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models*, NeurIPS 2021, [arXiv:2104.08663](https://arxiv.org/abs/2104.08663) | 跨领域检索评估很重要；词法基线有价值；重排效果与计算成本需要一起考虑。 | 基准集合不能覆盖某企业文档格式、权限、时效和查询分布；需要本地切片评测。 |
| WHATWG, [Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html) | SSE 是基于 HTTP 的服务器到客户端事件流，支持事件类型、客户端重连和 Last-Event-ID 机制。 | 传输规范不定义业务级事件序号、任务状态、计费、工具取消或重放保留策略；这些要由应用协议确定。 |
| IETF, [RFC 6455: The WebSocket Protocol](https://www.rfc-editor.org/rfc/rfc6455) | WebSocket 提供在握手后的双向消息通信机制。 | 规范本身不解决应用层幂等、恢复、授权或音视频会话状态；框架和网络设备也会影响运维成本。 |
| OpenTelemetry, [Generative AI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/) | 提供生成式 AI 调用的 span 和属性约定入口，可支持跨服务追踪模型调用。 | 语义约定不自动完成敏感数据脱敏、租户隔离、采样决策和日志保留治理；需根据部署版本核对字段成熟度。 |
| NIST, [AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework) | 可用作组织 AI 风险工作的框架入口，帮助把治理、映射、测量和管理纳入设计讨论。 | 框架是风险管理参考，不是产品威胁模型、认证结果或具体访问控制策略。 |
| OWASP GenAI Security Project, [LLM Top 10 2026](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/) and [Agentic Applications Top 10 2026](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/) | 提供提示注入、敏感信息泄露、越权代理、工具误用、记忆污染等风险分类和防护讨论入口。 | 风险清单适合建立检查项，不等于完整威胁建模，也不证明系统控制已经有效。 |

## 本章中的工程近似

- Little 定律用稳定状态下的平均到达率与平均停留时间估算平均在途量；它不能代替突发、长尾、过载和 p99 压测。
- KV Cache 估算用层数、KV 头数、头维度、序列长度和元素字节数给出单序列数量级；未包含权重、runtime workspace、分配开销、并行和具体实现影响。
- 成功任务成本将失败尝试、重试、工具、检索与人工处理成本纳入分子，并以验收通过任务数作为分母；若没有成功任务或没有样本，应报告未定义/无样本，而不能写成零。
- 远岑及其流量、价格、质量、延迟和事故均为教学假设。必须明确标注为手算练习或合成事故，不能对外描述为真实线上结果。

## 核对边界

本轮打开并核对了以上来源的摘要、规范入口和版本信息。对论文，只采用其公开摘要支持的高层机制判断，没有把实验数字外推为生产承诺；对规范，只采用规范所界定的传输/约定范围；对 NIST 与 OWASP，只采用风险组织框架意义。对任何实际方案，仍需用目标业务数据、当前实现版本、端到端 trace、权限负例和故障注入结果进行验证。
