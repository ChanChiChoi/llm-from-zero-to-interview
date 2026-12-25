# 第十九册第八章：推理服务性能与指标边界证据

核查日期：2026-12-04。以下资料用于解释推理服务的测量边界、调度、缓存与容量，不代表任何目标集群的实际表现。

## vLLM v0.34.0：benchmark 指标和生产观测

- [Benchmark CLI](https://docs.vllm.ai/en/v0.34.0/benchmarking/cli/) 将客户端 TTFT 定义为请求发出到收到第一个流式输出；ITL 统计相邻流式输出之间的间隔；TPOT 按每个请求的 `(end-to-end latency - TTFT) / (output_tokens - 1)` 计算。标准逐 token 输出下 ITL 与 TPOT 通常接近；投机解码一次输出多个 token 时，ITL 只统计相邻输出块间隔，而 TPOT 将解码时间摊到该请求的后续 token 上。
- 同一 benchmark 文档说明服务端队列时间与服务端 TTFT 的边界不同于客户端 TTFT；前端处理和网络也会产生差值。启用逐请求指标会增加服务端 CPU 开销，因此可用于诊断，需避免把诊断运行当作无观测开销的性能基准。
- vLLM Responses API benchmark 把 reasoning delta 纳入 TTFT/ITL，并把 E2E 截止在最后 token 事件；因此它与只统计第一个可见文本事件、或把最后 token 后收尾时间纳入 E2E 的口径并不必然一致。
- [逐请求指标](https://docs.vllm.ai/en/v0.34.0/features/per_request_metrics/)区分调度队列时间、首 token 时间、decode 时间、平均 ITL 和整体输出吞吐；例如单 token 输出没有后续 ITL 样本。
- [生产 Metrics](https://docs.vllm.ai/en/v0.34.0/usage/metrics/)提供队列、prefill、decode、TTFT、请求端到端延迟、KV 使用率、抢占和 token 相关指标。指标名称和阶段归属属于该版本实现，不应直接推广为其他引擎的共同定义。

## vLLM v0.34.0：调度与前缀缓存

- [Chunked Prefill 调优](https://docs.vllm.ai/en/v0.34.0/configuration/optimization/)说明 V1 在可用时默认启用 chunked prefill；调度优先处理 decode，再将剩余 `max_num_batched_tokens` 预算用于 prefill。较小预算减少 prefill 对 ITL 的干扰，较大预算通常有利于 TTFT。它是版本和配置相关行为，具体吞吐和延迟收益仍需按模型、硬件和请求分布测量。
- [Automatic Prefix Caching](https://docs.vllm.ai/en/v0.34.0/features/automatic_prefix_caching/)复用相同输入前缀对应的 KV 状态，跳过已缓存前缀的重复 prefill；它不会减少生成新 token 的 decode 时间，且没有可复用前缀时不会带来该项收益。
- [安全说明](https://docs.vllm.ai/en/v0.34.0/usage/security/)指出多租户前缀缓存可形成基于 TTFT 的时序侧信道；`cache_salt` 将盐混入首个 KV block 的哈希，使不同盐的请求不共享该前缀缓存。盐值需要不可预测并由可信服务端按隔离边界管理；这项措施不替代认证或租户隔离。

## OpenAI API：用户侧测量和 prompt 缓存

- [Latency Optimization](https://developers.openai.com/api/docs/guides/latency-optimization)将 Responses API 的文本 TTFT 测为请求发送到第一个非空 `response.output_text.delta`；其任务级端到端范围可包括检索、模型和工具调用、重试及渲染。这与其他服务对首流式事件的定义可能不同。
- [Prompt Caching](https://developers.openai.com/api/docs/guides/prompt-caching)说明稳定且完全相同的输入前缀有助于缓存复用，并提供 cached token 等观测方式。缓存字段、保留策略和计费行为随模型/API 能力而异，供应商文档不能作为本地推理引擎的容量数据。

## 系统目标研究

- [JITServe, NSDI 2026](https://www.usenix.org/conference/nsdi26/presentation/zhang-wei)区分逐 token 延迟敏感、完整响应 deadline 敏感和多调用复合请求，并以满足任务目标的有效服务产能为目标。其评测数字绑定论文中的硬件、模型、负载和基线，只支持目标分类与设计思路，不能直接外推为生产提升承诺。

## 使用边界

vLLM 来源固定到 v0.34.0，结论只覆盖该版本公开文档描述的接口与配置。OpenAI 文档是动态供应商 API 指南。正文中的时间线、token 数、吞吐、KV 预算、碎片、成本和质量数字均为教学构造数据，没有本地压测或生产数据支撑。
