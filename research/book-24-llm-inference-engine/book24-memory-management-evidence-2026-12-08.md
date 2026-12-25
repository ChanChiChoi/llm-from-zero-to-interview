# Book 24：vLLM memory management 研究记录

研究日期：2026-12-08

## PagedAttention 与 block allocation

- 来源：Kwon 等，*Efficient Memory Management for Large Language Model Serving with PagedAttention*，SOSP 2023，https://arxiv.org/abs/2309.06180。
- 证据等级：一手系统论文。
- 可支持的事实：请求 KV Cache 会动态增长；PagedAttention 让逻辑 KV blocks 映射到不连续的物理位置；按需追加 blocks 可缓解最大长度连续预留带来的内部浪费；论文讨论 block size 对硬件利用和内部碎片的取舍。
- 适用边界：论文的实验结果属于其模型、实现和硬件条件。正文不复用具体加速倍数或“零浪费”承诺。

## vLLM v0.32.0 prefix cache 管理

- 来源：[Automatic Prefix Caching](https://docs.vllm.ai/en/v0.32.0/design/prefix_caching/)，版本 v0.32.0。
- 证据等级：一手框架设计文档。
- 可支持的事实：文档描述 KVCacheBlock、block pool、free block queue、cache map、request block 映射和引用计数；缓存 full blocks；hash 考虑 parent hash、当前 block tokens 与额外 key；free queue 头部 cached block 可按 LRU eviction；文档还说明 cache salt 可用于隔离前缀缓存。
- 适用边界：这些是 vLLM V1 v0.32.0 的实现设计。正文把它作为实现例子，不暗示其他引擎或版本使用相同结构。

## 显存预算、preemption 与 offload

- 来源：[vLLM v0.32.0 Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)、[GPU memory profiling API](https://docs.vllm.ai/en/v0.32.0/api/vllm/utils/mem_utils/)、[Configuration API](https://docs.vllm.ai/en/v0.32.0/api/vllm/config/)及[CLI 参数](https://docs.vllm.ai/en/v0.32.0/cli/serve/)。
- 证据等级：一手框架文档。
- 可支持的事实：v0.32.0 文档把权重、激活峰值、通信与 attention backend buffer 作为 KV 之外的显存考虑；`gpu_memory_utilization` 是实例级的 model executor 显存预算；调优文档讨论减少 `max_num_seqs`/`max_num_batched_tokens`、增加显存预算或并行度来缓解 preemption；该版本 V1 默认 preemption mode 为 `RECOMPUTE`；该版本提供可配置的 CPU KV offloading。
- 适用边界：参数解释、默认策略和可用 offload backend 均有版本及硬件限制。正文不把 recompute 说成所有系统的默认，也不把 offload 视作默认开启。

## Hybrid KV Cache Manager

- 来源：[vLLM v0.32.0 Hybrid KV Cache Manager](https://docs.vllm.ai/en/v0.32.0/design/hybrid_kv_cache_manager/)，版本 v0.32.0。
- 证据等级：一手框架设计文档。
- 可支持的事实：full attention 与 sliding-window/其他高效 attention 类型可能需要不同数量或类型的 cache slots；文档按 attention type 组织 KV cache groups，并说明物理 page size 对齐。文档明确提示其基于特定提交、仍处于早期阶段，且某些组合和 prefix-caching 场景有限制。
- 适用边界：不要推广为任意混合架构均可用同一个成熟 manager 处理。

## GQA 对 KV 存储的影响

- 来源：Ainslie 等，*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*，EMNLP 2023，https://arxiv.org/abs/2305.13245。
- 证据等级：一手模型架构论文。
- 可支持的事实：GQA 使用多于一个、少于 query head 数量的 KV heads；它改变模型结构中的 key/value 共享方式。
- 适用边界：正文只用此事实解释 cache 存储量会受模型架构影响，不推导具体模型的显存数值或精度收益。

## 指标与教学边界

- 来源：[vLLM v0.32.0 Metrics](https://docs.vllm.ai/en/v0.32.0/design/metrics/)，版本 v0.32.0。
- 证据等级：一手框架文档。
- 可支持的事实：文档列出 KV usage、request 状态计数、prefix cache 查询/命中、队列、prefill/decode、TTFT 等指标。
- 教学边界：正文容量例子和 21.19 blocks 练习只解释管理关系，不估算 GPU 字节容量；未运行代码、测试、推理、benchmark 或构建。
