# 第23册第53章：高并发大模型推理平台设计研究记录

日期：2026-12-02

## 范围

核对 vLLM 与 Triton 当前服务指标语义、Google SRE 的 SLI/SLO 原则和 OpenTelemetry 上下文传播，用于修订高并发推理平台的容量、尾延迟、观测、缓存与多租户治理论述。

## 来源与证据

| 来源 | 证据等级 | 可用于正文的事实 | 边界 |
|---|---|---|---|
| [vLLM Metrics Design](https://docs.vllm.ai/en/latest/design/metrics/)；[vLLM Production Metrics](https://docs.vllm.ai/en/latest/usage/metrics/) | 官方产品文档 | 文档列出 running/waiting 请求、队列时间、prompt/generation tokens、prefill/decode、KV cache usage、TTFT、ITL、请求级 TPOT、端到端时延、拒绝和 preemption 等指标。当前文档将 ITL 定义为连续 streamed outputs 间隔；请求级 TPOT 采用 (E2E latency - TTFT)/(output tokens - 1)。 | 指标名、直方图、状态和计算细节随版本/后端变化；生成不超过一个 token 的请求和 speculative decoding 会影响 ITL/TPOT 汇总，benchmark 与 Prometheus 统计也可能不同。 |
| [NVIDIA Triton Metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html) | 官方产品文档 | Triton 请求、排队、backend compute input/infer/output 和 response cache 指标有不同计量范围；cache hit 不记录 backend compute 时间；部分 histogram/summary 需要启用且处于实验状态。 | Triton 通用 request 指标不等同于生成式 LLM 的 TTFT/TPOT；LLM backend 可另暴露自定义 KV/批处理指标；按版本与配置确认。 |
| [Google SRE: Implementing SLOs](https://sre.google/workbook/implementing-slos/)；[Monitoring Systems](https://sre.google/workbook/monitoring/) | 官方 SRE 实践资料 | SLI 应描述对用户有意义的好事件/总事件；可用多个延迟阈值同时覆盖一般体验和长尾；分位统计比均值更能显出慢请求。 | 具体事件分母、阈值、服务类别和窗口由服务目标决定，不能照搬书中示例阈值。 |
| [OpenTelemetry Context Propagation](https://opentelemetry.io/docs/concepts/context-propagation/) | 官方规范/文档 | trace/span context 可跨服务关联请求；baggage 可将自定义键值跨边界传播，官方安全建议要求避免传播凭据、API key 和个人信息，并谨慎处理不可信的外部 trace headers。 | trace correlation 不等同身份认证/授权，也不能保证所有 runtime 内部事件都被记录。 |

## 修订结论

- 用请求率与输入/输出 token 分布描述 offered load；副本数应使用目标模型、硬件、runtime、并行和 SLO 的基准实测，不能把 QPS/token/KV 三个理想上限简单合成上线硬门槛。
- TTFT/ITL/TPOT 必须注明客户端或服务端测量点、输出事件定义、分位权重和版本；特别说明 vLLM 的 ITL 与 per-request TPOT 区别。
- Triton request/queue/backend compute/cache 指标边界不同；不将不同指标机械相加为端到端请求时间。
- 将 KV 使用作为排队/容量信号之一，并留出权重、workspace、碎片、长度差异和实现行为的验证空间；不设通用 KV 比例。
- 保留缓存键绑定租户/权限域、模型/prompt/参数/数据版本的隔离原则；response、prefix/KV、semantic cache 需分别设计命中和清理策略。
- 删除覆盖率公式、统一 capacity gate 和大型 toy Python 容量审计器；改用流量画像、分阶段观测、压测、故障/发布演练及具体案例。
- SLO 按用户结果、请求类别、分母和时间窗定义；错误预算及目标由服务责任人决定，不给出普遍固定 p95/p99 数字。

## 未验证边界

- 未在仓库集群运行 vLLM、Triton 或模型服务；文档指标说明不等于目标硬件的吞吐/容量基准。
- 产品指标、runtime 行为、缓存策略和可选 exporter 随版本、编译选项和配置变化；部署时要核对实际版本。
- 模型数、GPU 数、KV 余量、队列上限、warm pool 和 SLO 必须由具体流量分布、租户目标和压测决定。
