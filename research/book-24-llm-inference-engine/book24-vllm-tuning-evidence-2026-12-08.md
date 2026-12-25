# Book 24 Chapter 25: vLLM 性能调优证据

记录日期：2026-12-08

## 范围

本章把 vLLM v0.32.0 的 V1 文档作为参数和指标的版本边界。不同版本、模型、GPU、拓扑和 workload 的默认值及收益可能不同；本记录只支持所列版本的行为说明，不构成性能承诺。

## 核实后的事实

- vLLM V1 在 KV cache 空间不足时可以抢占请求并在空间恢复后重新计算；频繁抢占会拉长端到端延迟。官方列出的处置方向包括增加 KV cache 预算、降低并发或每轮 token 预算、增加 TP/PP，但后两者带来同步或延迟代价。[Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)
- vLLM V1 在可用时启用 chunked prefill；scheduler 先处理待 decode 请求，再使用 max_num_batched_tokens 的剩余预算安排 prefill。官方文档描述小预算倾向改善 ITL，较大预算倾向改善 TTFT；对大 GPU 上的小模型给出大于 8192 的吞吐建议，但这不是跨 workload 的普适最优值。[Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)
- vLLM V1 GPU serving 包含 API server、engine core 和 GPU worker 等进程；CPU 资源不足会影响输入处理、调度延迟和流式输出。NUMA 绑定只作用于文档所述的 GPU execution processes，不覆盖 API server。[Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)
- vLLM v0.32 的生产指标包括请求队列、prefill、decode、KV cache 使用率、抢占次数、前缀缓存命中 token 数等。prefix_cache_hits 与 prefix_cache_queries 按 token 计数，不是按请求计数；Prometheus endpoint 的 histogram 是服务端聚合数据。[Production Metrics](https://docs.vllm.ai/en/v0.32.0/usage/metrics/)
- v0.32 per-request metrics 将 queue_time_ms 与 time_to_first_token_ms 分开；其中 TTFT 的起点是 request 被 scheduler 调度之后。用户侧从发起请求到收到首 token 的测量通常还包含网关和排队时间，二者必须标清口径。[Per-Request Metrics](https://docs.vllm.ai/en/v0.32.0/features/per_request_metrics/)
- per-request metrics 在高并发下可能增加 CPU 开销，因此应对目标 workload 测量其开销再决定是否在生产环境启用。[Per-Request Metrics](https://docs.vllm.ai/en/v0.32.0/features/per_request_metrics/)
- v0.32 Engine Arguments 将 max_num_batched_tokens 定义为单个 iteration 可处理 token 上限，将 max_num_seqs 定义为单个 iteration 处理的 sequence 上限；同一版本还提供 max_num_active_seqs 和 max_num_queued_reqs 作为不同层次的 admission 控制。max_model_len 是 prompt 与输出的上下文长度上限。[Engine Arguments](https://docs.vllm.ai/en/v0.32.0/configuration/engine_args/)
- v0.32 文档中 gpu_memory_utilization 默认值为 0.92，且是当前 vLLM 实例的 limit；若显式指定 kv_cache_memory_bytes，则它忽略 gpu_memory_utilization。生产复述应说明版本和配置，不应把默认值当跨版本结论。[Engine Arguments](https://docs.vllm.ai/en/v0.32.0/configuration/engine_args/)
- vLLM 的前缀缓存按 KV block 内容和此前缀 token 构造 hash，只有实际 token 前缀可匹配时才复用相应 KV。缓存减少重复 prefill，但不能据单一命中率推断吞吐收益。[Automatic Prefix Caching](https://docs.vllm.ai/en/v0.32.0/design/prefix_caching/)
- v0.32 多模态 processor cache 用于避免重复处理媒体输入；容量按 API server 和 data-parallel engine core 的进程布局复制，过大的单个 processed item 可不缓存而继续处理。该缓存与 GPU KV cache 是不同资源。[Multi-Modal Configuration](https://docs.vllm.ai/en/v0.32.0/api/vllm/config/multimodal/)
- vLLM 的 memory guidance 支持通过 max_model_len、max_num_seqs、CUDA graph capture 和多模态输入限制控制内存需求；CUDA graph 的显存成本应与 steady-state 性能收益一并评估。[Conserving Memory](https://docs.vllm.ai/en/v0.32.0/configuration/conserving_memory/)
- vLLM v0.32 的 bench serve 支持控制请求速率、输入输出长度、burstiness、预热请求和详细结果记录。request_rate 为无穷时会把请求同时发出；它可用于突发压力测试，但不能代替按生产到达时间回放。[Benchmark CLI](https://docs.vllm.ai/en/v0.32.0/cli/bench/serve/)
- 量化支持随硬件与实现变化；官方兼容性表明确提醒兼容矩阵会更新。权重内存减少不能直接推导端到端速度提升，因此章节将速度、显存和输出质量列为独立验收维度。[Quantization](https://docs.vllm.ai/en/v0.32.0/features/quantization/)；[Conserving Memory](https://docs.vllm.ai/en/v0.32.0/configuration/conserving_memory/)
- 并行策略按模型装载需求和拓扑选择：官方建议模型能放在单卡时优先单卡；单节点多卡可用 TP；跨节点可结合 TP 与 PP。性能仍要用目标拓扑实测。[Parallelism and Scaling](https://docs.vllm.ai/en/v0.32.0/serving/parallelism_scaling/)

## 用途边界

本章中的事件数值是教学示例，不是文档基准或真实生产测量。面试回答应说明观察口径、版本、负载和验证办法；参数建议只表示可验证的第一步。
