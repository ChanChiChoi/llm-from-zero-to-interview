# 第二十四册第五十一章：Preemption、recompute 与 swap 证据记录

检索日期：2026-12-09

## 研究问题与范围

核对 serving engine 在 KV cache blocks 不足时如何暂停活动请求，重算和 CPU swap 的状态差异，当前 vLLM V1 的公开 preemption 口径，以及适合初学者追踪请求状态的教学材料。

范围是请求级 GPU KV 资源不足和恢复路径。没有把 model-weight offload、远端 KV cache、KV connector、CPU cache tiering 与旧式 swap-space request preemption 合并成一个机制。

## 主要发现与边界

1. **Preemption 与 block 申请失败相关。** 当前 vLLM 调优文档描述 KV cache 不足时可以 preempt request，为其他请求释放 KV；被 preempt 请求在容量重新可用后 recompute。文档同时指出这会影响端到端延迟，并建议检查 GPU memory budget、并发上限、token budget 或并行配置。它支持 vLLM 当前公开实现口径，不是所有 runtime 的固定规则。
2. **当前 vLLM V1 选择 recompute。** 当前 vLLM Optimization and Tuning 文档称 V1 默认 preemption mode 为 RECOMPUTE；vLLM main 的 metrics 设计说明旧 swap-space preemption 指标和 --swap-space 已不再用于 V1。历史 V0 的 SWAP 模式不能因此当成当前 V1 能力；KV cache offloading 也应作为相关但不同的路径区分。
3. **Recompute 需要完整逻辑 token 历史。** vLLM 教学/实现材料展示将 prompt 和已生成 tokens 一起重放，以恢复请求的 KV。若前缀仍留在 prefix cache 中，恢复路径可以重新命中并减少重算；该命中取决于缓存是否仍保留，不能保证。
4. **Swap 的复杂点是状态提交和资源所有权。** 它要管理 CPU 与 GPU 两侧 block 映射、CPU 空间、copy 完成事件、失败路径、取消及共享 block。仅把 Tensor 移到 CPU 不能覆盖这些生命周期。是否比重算更快取决于上下文、KV 体积、block 粒度、传输带宽、调度与缓存命中，未做本地测量。
5. **Victim 选择和释放量不能只看 block table 长度。** Prefix-sharing blocks 可以有多个 active owners 或 cache ownership；暂停一个 request 后，只有归还引用后变成可分配的 blocks 才能算作实际释放量。
6. **压力控制应联合观测用户体验。** 当前 vLLM 文档将 preemption/recompute 与延迟风险、KV capacity 和调优选项联系起来；教学材料用调度轨迹串起申请失败、选 victim、重算恢复与 prefix-cache 命中。本章不采用其特定模型、硬件和带宽假设数字作为通用结论。

## 来源及实际支持范围

| 来源 | 版本/类型与阅读日期 | 支持内容 | 不支持的推断 |
| --- | --- | --- | --- |
| [Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization/) | vLLM 滚动官方文档；2026-12-09 | KV 不足时 preemption/recompute 的公开行为、延迟风险、常见容量调优方向、V1 默认 RECOMPUTE | 其他 runtime 都使用 RECOMPUTE，或调大某参数必然改善整体性能 |
| [vLLM V1 metrics 设计说明](https://github.com/vllm-project/vllm/blob/main/docs/design/metrics.md) | vLLM main 滚动设计文档；2026-12-09 | V1 中旧 swap-space preemption 路径和相关 legacy metrics 已移除/不再适用；与后来的 prefix-cache/recompute 机制的项目说明 | 所有 CPU KV offload 均不存在，或其他 engine 没有 swap |
| [vLLM internals](https://mseyfi.github.io/llm-vlm/inference/vllm-internals.html) | LLM and VLM course；页面说明源码路线为 vLLM v0.32.0；2026-12-09 | 用 scheduler 轨迹解释申请失败、victim、重算恢复、prefix hit 与 block pool；适合作为讲解结构与教学状态例子 | 课程中的策略/成本模型适用于所有版本和硬件；课程假设数字是本书实测 |
| [PagedAttention: Efficient Memory Management for LLM Serving](https://arxiv.org/abs/2309.06180) | Kwon 等，SOSP 2023；作为历史方法来源 | Paged KV 管理与 serving 资源问题的原始系统背景；与更晚的 vLLM V1 实现区分 | 论文实验性能数字可以外推到当前引擎部署 |
| [vLLM KV cache manager v0.32.0](https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/core/kv_cache_manager/) | 固定 release API 文档；相关历史证据在既有 KV block manager 研究记录中 | 该 release 的 KV manager 职责、request block 生命周期和 preemption 版本背景 | 当前 main 的签名或内部实现与 v0.32.0 完全一致 |

## 检索与未验证项

本轮检索词包括：vLLM latest preemption recompute swap KV cache；vLLM V1 swap-space removed；vLLM scheduler preemption victim request recompute; vLLM internals preemption state trace。

查阅了当前 vLLM 官方调优文档、main metrics 设计说明和以 v0.32.0 源码为样本的公开 course notes；既有证据还包含 vLLM v0.32.0 KV manager 与 PagedAttention 的版本资料。

本轮没有运行本书代码或 vLLM，没有执行 GPU/CPU copy，没有测试 swap failure、异步同步、preemption frequency、TTFT/ITL/E2E latency，也没有比较 recompute 与 swap 的本地成本。相关策略、参数和能力应按目标 runtime release、模型、硬件和 workload 重新确认。

