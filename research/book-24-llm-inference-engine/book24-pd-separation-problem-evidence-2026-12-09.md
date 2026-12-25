# PD 分离系统问题、实现与代价证据（2026-12-09）

## 检索范围与边界

本轮核对统一引擎中的 Prefill/Decode 竞争、PD 分离的目标、SGLang 当前公开问题描述、vLLM 分离式 prefill 的版本边界、KV 交接和相关系统设计。来源包括当前官方文档、原始论文以及框架文档。未在本地部署 PD 系统或运行传输测试。以下内容为 source-backed，不能当作 local-demo 或目标部署的性能验证。

## SGLang 当前公开 PD 文档

来源：[SGLang PD Disaggregation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx)，main 分支，2026-12-09 查询。

- 文档把 unified scheduling 的问题列为 prefill interruption（incoming prefill batches 可能影响 ongoing decode batches）和 DP attention imbalance（一个 DP worker 执行 prefill、另一个同时处理 decode 时可能增加 decode latency）。
- 该 DP 失衡是 SGLang 当前文档明确说明的特定场景，不应外推为所有 DP attention 实现都同样受影响。
- 当前文档列举的 transfer backend 包括 mooncake、mooncake_tcp、nixl、mori、ascend；列表和默认值属于可变的 SGLang main 文档，正文避免把它写成稳定的行业通用清单。
- 文档说明 PD 运行通过 prefill/decode 两类 serving instances 和 router 完成，并包含 KV 传输、请求状态、timeout、取消和失败处理。当前版本还列举具体约束和不支持组合；这些 CLI、layout 与支持边界需要按所使用的 SGLang revision 复查。
- 文档指出 decode 可能在 prefill 完成前预留目标 KV 空间，长 prefill 可能占住 decode 目标 slot；调节预留时点会带来不同的容量与传输重叠权衡。正文未把该实现细节扩展成所有系统共性。

## 原始研究

### DistServe

来源：[DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)，USENIX OSDI 2024。

- 论文提出将 Prefill 与 Decode 分配到不同 GPU，并结合应用的 TTFT/TPOT 约束共同优化两阶段资源与并行策略；阶段放置还会考虑集群带宽和通信。
- 论文目标包含在 TTFT/TPOT SLO 下增加可服务请求能力。论文结果仅适用于其系统、硬件、模型、trace 和 SLO 条件；本轮正文不引用其提升百分比作为部署保证。

### Splitwise

来源：[Splitwise: Efficient Generative LLM Inference Using Phase Splitting](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf)，ISCA 2024。

- 论文分析 prompt computation 与 token generation 的阶段特征，并提出按阶段拆分资源的设计。
- 可支持异构资源策略作为候选设计方向；不能推出某类 GPU 必然适合 P 或 D，也不能代替对目标模型、KV layout 和 transfer 路径的实测。

### Mooncake

来源：[Mooncake: Trading More Storage for Less Computation](https://www.usenix.org/conference/fast25/presentation/qin)，USENIX FAST 2025。

- 论文将 Mooncake 描述为面向 Kimi 的 KVCache-centric disaggregated serving architecture，分离 Prefill/Decode，并利用 CPU、DRAM、SSD 和 NIC 资源构建分布式 KV cache。
- 论文包含真实 trace 及 SLO 条件下的 request capacity 评估。正文只用它说明 PD 分离可以与 KV cache-centric 架构结合，不复述或外推论文中的容量数字。

## vLLM 的版本化边界

来源：[vLLM Disaggregated Prefilling](https://docs.vllm.ai/en/v0.23.0/features/disagg_prefill/)，vLLM 0.23.0 文档，2026-12-09 查阅。

- 文档将该功能标为 experimental。
- 文档说明该实现用于分别调节 TTFT 与 ITL、控制 tail ITL，并明确该实现本身不提升 throughput。
- 文档所述结论只属于 vLLM 0.23.0 这项功能，不能推导“全部 PD 分离都不提升吞吐”，也不能反向推导其他实现一定提吞吐。

## 可支持的正文结论

- PD 分离把请求的 Prefill 与 Decode 放到有不同调度边界的 worker/resource pool，通常还要把 P 侧产生的 KV 与请求状态交给 D 侧。它拆的是请求阶段的执行和资源边界，不是 Transformer 的层。
- 统一引擎里，长 Prefill 可能影响已有 Decode 的进度；Decode 优先策略在持续竞争且缺少足够公平机制时可能增加 Prefill queue。具体结论必须绑定调度器、budget 和负载。
- PD 分离可能隔离一类阶段竞争，并允许资源按 P/D 需求分别配置；它不能自动修复 tokenizer、RAG 检索、模型计算、客户端网络或容量不足。
- 交接引入 KV 带宽/延迟、layout 兼容、目标位置预留、router、队列、请求状态、取消、失败恢复和模型副本等成本；长上下文和跨节点传输需要特别测量。
- P/D 分离不保证 TTFT、TPOT/ITL、吞吐、利用率和成本同时改善。端到端客户端结果、SLO goodput、传输指标和资源成本应在固定 trace 下比较。

## 来源索引

| 来源 | 版本/机构 | 支持范围 | 边界 |
| --- | --- | --- | --- |
| [SGLang PD Disaggregation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx) | SGLang main 文档，检索于 2026-12-09 | unified scheduling 问题、DP attention imbalance、router/transfer 架构与当前 backend 入口 | main 可变，具体支持及参数按 commit 核对 |
| [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) | USENIX OSDI 2024 原始论文 | 双 SLO、阶段独立资源与通信放置设计 | 论文设置专属 |
| [Splitwise](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf) | ISCA 2024 原始论文 | 阶段资源差异、phase splitting 与异构资源研究 | 论文 workload/设备专属 |
| [Mooncake](https://www.usenix.org/conference/fast25/presentation/qin) | USENIX FAST 2025 原始论文 | KVCache-centric 分离式系统与 SLO trace 评估 | Kimi 系统和论文工作负载专属 |
| [vLLM Disaggregated Prefilling](https://docs.vllm.ai/en/v0.23.0/features/disagg_prefill/) | vLLM 0.23.0 官方文档 | experimental 标识、TTFT/ITL 目标及“不提升吞吐”的具体实现口径 | 不能推广到所有 PD 方法 |

## 未验证事项

- 未部署 SGLang、vLLM、Mooncake 或多 worker PD 资源池。
- 未测 KV handoff 带宽、尾延迟、layout 转换开销、SLO goodput 或总 GPU 成本。
- 未验证任一目标业务的 P/D 请求比例、长尾、cache hit 或 DP imbalance。
- main/stable 文档随版本变化。后续进入系统架构和传输章节时，应对具体 release/commit 重新核对所有实现细节。
