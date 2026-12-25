# 第 23 册第 35 章研究记录：推理平台系统设计面试

研究日期：2026-12-02。本文只记录新核验的工程事实及其边界，不记录审阅进度或修改历史。

## 核心发现

1. **大模型服务的负载要同时观察请求与 token。** vLLM 公开指标包括运行/等待请求、KV cache 使用率、输入与生成 token、队列时间、TTFT、ITL、TPOT 和端到端延迟；其文档指出 ITL 与 request-level TPOT 的定义不同，不能只凭指标名称比较不同工具结果。[vLLM Metrics](https://docs.vllm.ai/en/latest/design/metrics/)
2. **请求数、推理样本数和执行批次数不是同一计数。** Triton 指标按 request、inference 和 execution 区分；动态 batching 会让请求数与执行次数不同。系统设计答案应说明容量/吞吐数字的单位和测量边界。[Triton Metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html)
3. **运行时队列需要明确边界。** vLLM 提供可配置的最大在途/排队请求选项，队列达到上限时可拒绝新请求。这是特定 runtime 的实现例子；设计原则是为排队和拒绝定义有界语义，而不是依赖任意 runtime 的默认值。[vLLM serve CLI](https://docs.vllm.ai/en/latest/cli/serve/)
4. **SLO 应表达用户可感知的成功与长尾。** Google SRE 的 SLO 材料举例说明可为延迟定义多个分位/阈值，并把 request success、latency 和服务降级质量分别作为候选 SLI。具体目标应由业务请求类型和用户影响确定。[Google SRE: Implementing SLOs](https://sre.google/workbook/implementing-slos/)
5. **端到端 trace 依赖上下文传播。** OpenTelemetry 将 span 作为单次操作，利用 context propagation 将跨进程 span 关联到 trace；baggage 会跨服务传播，不能随意放入凭证或个人数据。[OpenTelemetry Traces](https://opentelemetry.io/docs/concepts/signals/traces/)、[Baggage](https://opentelemetry.io/docs/concepts/signals/baggage/)
6. **Kubernetes namespace 不自动构成完整安全边界。** Kubernetes 多租户文档区分 control-plane 与 data-plane isolation；GKE 文档进一步指出 GPU/TPU 共享风险取决于硬件、驱动和 runtime 配置。隔离等级要根据租户信任和威胁模型选择。[Kubernetes Multi-tenancy](https://kubernetes.io/docs/concepts/security/multi-tenancy/)、[GKE Multi-tenancy](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/multitenancy-overview)

## 适用边界

- vLLM、Triton 的指标名、算法和队列选项属于其各自版本；面试中应先问目标 runtime，再映射等价信号，不能把字段名当作通用标准。
- 以 QPS、平均输入/输出 token、并发作初步工作量估算，不足以直接推出 GPU 数量。每实例能力必须使用目标模型、硬件、量化、上下文/输出分布、调度配置和延迟目标测量。
- Little's Law 只能在说明平均到达率、平均系统时间和稳定边界时用于稳态并发估算；突发、长尾和排队上限需单独评估。
- 具体可用性/延迟目标、隔离方式和冗余容量属于产品 SLO 与威胁模型决策，不存在通用单值。
- 本章是第 26–34 章的面试整合，不替代第 53 章的完整高并发推理平台设计，也不在这里重复各 runtime 的配置细节。
