# 第二十四册：Prefill/Decode 分离与 KV 传输证据

## 研究范围

- 检索日期：2026-12-02。
- 覆盖章节：第 35–43 章；研究 P/D 资源差异、PD 分离架构、KV transfer、chunked prefill、多级缓存、网络瓶颈、适用场景和升级路径。
- 论文数据与当前运行时文档分开记录；本轮没有搭建多机拓扑或执行 KV 传输 benchmark。

## 可支持的正文判断

1. Prefill 与 decode 的工作形状不同：prefill 对输入上下文做批量处理，decode 在依赖前一 token 的循环中推进；两者的计算、显存带宽和延迟目标可能不同，但具体瓶颈依模型、硬件和 batching 而变。
2. PD 分离把阶段放到不同 worker/资源池，可独立配置并隔离部分干扰；代价包括 KV 状态传输、router/worker 协调、资源预留、故障恢复、网络使用和额外排队。因此它不是普遍提升吞吐的开关。
3. vLLM 把 disaggregated prefill 标注为实验性能力，并明确其本身不提升吞吐；潜在目标是 TTFT 与 ITL 的独立调优和尾延迟控制。章节应保留该证据边界，不将论文中另一套系统的收益套用到所有实现。
4. KV 迁移正确性不仅是传输速度，还包括模型/版本、并行 rank、layout、dtype、block mapping、序列长度和失败清理的一致性。
5. 多级 KV cache 的收益依复用率、传输成本、驻留策略和访问局部性而定；不能仅凭容量层级推断端到端加速。

## 来源与用途

| 来源 | 机构/版本 | 支持范围 | 边界 |
| --- | --- | --- | --- |
| [vLLM disaggregated prefill](https://docs.vllm.ai/en/latest/features/disagg_prefill/) | vLLM latest 文档 | 当前实验性功能、TTFT/ITL 调优目标及“不提升吞吐”边界 | 仅说明 vLLM 此实现，不代表其他系统 |
| [NIXL connector compatibility](https://docs.vllm.ai/en/stable/features/nixl_connector_compatibility/) | vLLM stable 文档 | KV connector 的具体兼容性路径 | 兼容性随版本、硬件和 connector 变化 |
| [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) | OSDI 2024 | 论文提出的 prefill/decode 分离设计与实验 | 论文收益仅限论文配置和 workload |
| [Splitwise](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf) | ISCA 2024 | 资源异构与阶段拆分的研究动机 | 不构成当前框架的性能保证 |
| [Mooncake](https://www.usenix.org/conference/fast25/presentation/qin) | FAST 2025 | KV cache-centric disaggregated serving 设计与实验 | 系统/负载特定结果，不可直接泛化 |
| [Mooncake repository](https://github.com/kvcache-ai/Mooncake) | 官方仓库 | 当前公开实现和文档入口 | main 随时变化，需 pinned commit |

## 未验证事项

- 没有运行 P/D 分离、NIXL、Mooncake 或 RDMA 基准。
- 不推导特定网络、GPU、并行拓扑下的带宽或最优 chunk size。
- 章节中的容量算式只能做符号化分解；需要目标工作负载的实测服务曲线才能做容量决策。
