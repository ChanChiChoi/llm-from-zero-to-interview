# 第23册研究记录：推理平台总览

- 日期：2026-12-02
- 范围：第26章修订中的 serving 指标定义、runtime/平台分工、batching、KV cache 指标和运行时维护状态。
- 方法：核对 vLLM、NVIDIA Triton、Hugging Face TGI 与 OpenTelemetry 官方文档；不记录本册审阅进度。

## 来源与发现

### vLLM 架构与指标

来源：[vLLM stable architecture overview](https://docs.vllm.ai/en/stable/design/arch_overview/)、[production metrics](https://docs.vllm.ai/en/stable/usage/metrics/)和[benchmark CLI metrics](https://docs.vllm.ai/en/latest/benchmarking/cli/)，于 2026-12-02 核对。

- vLLM 文档把 API server、Engine Core、scheduler 与 KV cache 管理等职责分开描述。
- 运行时指标包括 waiting/running/swapped 请求数、KV cache 使用等状态。
- benchmark 文档区分客户端 TTFT、ITL 与 per-request TPOT；其 TPOT 用 end-to-end latency、TTFT 和生成 token 数计算，ITL 则是流式输出事件之间的间隔。
- per-request engine TTFT 与 client-observed TTFT 可能测量不同起点。正文要求用测量边界比较，不将不同工具同名指标视为可直接比较。

### NVIDIA Triton

来源：[Triton Model Configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html)和[Metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html)，于 2026-12-02 核对。

- Triton model repository/config 描述模型加载与执行设置。
- dynamic batching 可以按模型配置，且有 request/inference/execution 等不同计数。
- 正文将 Triton 的批处理能力作为通用 model server 的例子，不与 LLM continuous batching 合并为一个术语。

### Hugging Face TGI 维护状态

来源：[Text Generation Inference documentation](https://huggingface.co/docs/text-generation-inference/index)，于 2026-12-02 核对。

- 官方首页明确标注 TGI 当前处于 maintenance mode。
- 因为项目维护状态可能变化，正文记录核对日期，并把维护状态列入推理 runtime 选型检查，而不把历史流行度当作持续推荐。

### OpenTelemetry Context Propagation

来源：[Context Propagation](https://opentelemetry.io/docs/concepts/context-propagation/)，于 2026-12-02 核对。

- 上下文传播可以跨服务关联 trace，并与日志等信号建立关联。
- 正文仍要求平台使用 request/model/tenant 标识进行业务关联；trace context 不替代身份、审计与账单记录。

## 采用的写作结论

- 将平台拆为 gateway/policy/router/admission/runtime/deployment control plane 和共享治理服务。
- 对 endpoint-level 与 engine-level latency 分别定义边界；区分 TTFT、TPOT、ITL、端到端和队列等待。
- 解释 Prefill/Decode 只是帮助理解的资源画像，必须用具体模型与硬件 profile 验证。
- 区分传统动态 batching 与 LLM 生成式请求调度。
- 将扩缩容设计为队列、待处理 token、TTFT/TPOT、KV pressure、GPU 和 cold-start 的组合信号，不设固定门槛。
- 把流式部分响应后的重试、成本、幂等性与安全考虑放进请求生命周期。
- 移除旧稿的任意 SLO/成本/KV 阈值、统一 gate 公式和大型 toy 审计代码。

## 未验证边界

- 未对本仓库的 serving 工作负载运行任何 runtime benchmark。
- vLLM、Triton、TGI 版本与支持的模型/硬件持续变化；本文不构成产品选型推荐。
- 各业务 TTFT、TPOT、可用性、质量和成本目标需要由 workload 与需求定义，本文不提供通用数字。
- 缓存安全和多租户隔离依赖具体 cache key、runtime 和策略实现，需单独验证。
