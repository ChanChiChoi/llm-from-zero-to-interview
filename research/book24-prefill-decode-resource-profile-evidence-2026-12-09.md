# Prefill/Decode 资源画像与调度证据（2026-12-09）

## 研究范围与证据边界

本轮核对 Prefill/Decode 的工作形状、计算/访存倾向、TTFT/TPOT/ITL 测量、长 prefill 对并发 decode 的影响、chunked prefill、PD 分离的目标与成本。资料包含原始论文、框架官方文档和一线工程团队公开测量记录。网页文档版本、main/stable 分支会变化，正文已经对框架实现和测试条件加以限定。本轮没有运行模型、框架或 benchmark；下述发现是 source-backed，不是 local-demo。

## 原始研究

### Splitwise

来源：[Splitwise: Efficient Generative LLM Inference Using Phase Splitting](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf)，ISCA 2024。

- 论文将其测试中的 prompt computation 描述为 compute-intensive，将后续 token generation 描述为 memory-intensive，并研究把两个阶段放到不同机器上、按阶段配置资源。
- 论文指出 token generation 涉及串行依赖、上下文状态和内存带宽约束；其硬件及性能结论受论文模型、硬件与负载限制。
- 正文仅采用其阶段差异作为待验证的工程画像，不复述论文加速数字，也不把“compute-bound/memory-bound”写成所有批量和硬件的固定规律。

### SARATHI

来源：[SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills](https://www.microsoft.com/en-us/research/publication/sarathi-efficient-llm-inference-by-piggybacking-decodes-with-chunked-prefills/)，Microsoft Research，2023。

- 论文提出将长 prefill 切成 chunk，并以一个 prefill chunk 和若干 decode 请求构造 decode-maximal batch。
- 其目的是调整批次计算形状、让 decode 请求搭配 prefill chunk 执行，并缓解 pipeline parallelism 的 microbatch 不平衡。
- 具体吞吐收益仅适用于论文报告的模型、硬件和设置；本章只讲策略及其权衡，不引用论文的速度数字。

## PD 分离与资源配置

来源：[DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)，USENIX OSDI 2024。

- 论文从 TTFT、TPOT 约束出发，把 prefill 和 decoding 分配到不同 GPU，并协同选择两阶段的资源及并行策略；同时按集群带宽放置阶段以降低分离通信成本。
- 该工作以两项延迟约束下可服务请求量为优化目标之一。论文展示的结果依赖其模型、应用、硬件与工作负载，不代表任意服务部署的普遍收益。
- 正文将 PD 分离的价值写为隔离部分阶段干扰、允许阶段化配置；同时纳入 KV/状态传递、带宽、路由、队列、模型副本和故障处理成本。

## 当前 vLLM 文档口径

### Chunked prefill

来源：[vLLM Optimization and Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/)，于 2026-12-09 查阅 stable 文档。

- 文档描述 V1 中尽可能启用 chunked prefill；调度先处理 pending decode，再按剩余 token budget 安排 pending prefill。
- 文档指出调整 max_num_batched_tokens 会影响 ITL 和 TTFT。此为当前 vLLM 调度实现/文档的调参口径，不能外推为其他 serving 引擎的固定规则。
- 正文未提供通用 chunk size 或 token budget 推荐值。

### Disaggregated prefill

来源：[vLLM Disaggregated Prefilling](https://docs.vllm.ai/en/v0.23.0/features/disagg_prefill/)，于 2026-12-09 查阅。

- 文档明确该功能为 experimental。
- 所列动机包括分别调节 TTFT 与 ITL、控制 tail ITL；也说明合适 chunked prefill 可能达到部分相同目标。
- 文档明确该 vLLM 实现不会提升 throughput。该主张仅用于限定 vLLM 这个具体功能，不推广为全部 P/D disaggregation 方法的结论。

### 指标测量

来源：[vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/)及[Metrics](https://docs.vllm.ai/en/latest/design/metrics/)，于 2026-12-09 查阅。

- benchmark client 侧 TTFT 从发送请求到收到首个流式输出。
- ITL 统计相邻 streamed output 事件间隔；TPOT 按单请求生成时延扣掉 TTFT 后平均到首 token 后的输出 token。
- Standard decoding 且每个事件只输出一个 token 时 ITL 与 TPOT 常相近；speculative decoding 或单次事件打包多个 token 时二者不同。
- server queue time、server-side scheduling-to-first-token、client TTFT 含义不同；分阶段诊断时应报告测点。启用逐请求指标可能带来额外 CPU 开销，适合诊断而非无条件作为 headline benchmark。
- 正文用文字解释测量边界，不在机制讲解开头堆指标公式。

## 工程实践证据

来源：[Prefill and Decode for Concurrent Requests](https://huggingface.co/blog/tngtech/llm-performance-prefill-decode-concurrent-requests)，TNG Technology Consulting，2025-04-16；[How Long Prompts Block Other Requests](https://huggingface.co/blog/tngtech/llm-performance-blocked-by-long-prompts)，2025-06-12。

- TNG 报告其自托管服务与测试条件，包括 24 H100 GPU 集群、50 多个应用及其模型/请求工作负载，用于分析并发请求的 prefill/decode 竞争。
- 团队展示长 prompt 与并发 Decode 在同卡运行时可能影响输出节奏；并讨论 partial prefill、路由及分离式 prefill 等对照思路。
- 后一篇分离实验明确使用 vLLM 0.7.3，记录了当时的实现成熟度、资源成本和利用率问题。文章是特定团队的工程经验快照，不是当前 vLLM 状态或所有集群的普遍结论。
- 正文仅使用该案例支持“该问题在真实服务中观察到”，不复用其性能数字或将具体版本策略推广到当前。

## 可支持的正文结论

- 单请求 Prefill 处理已知输入上下文；普通自回归 Decode 依赖先前生成结果逐步推进。服务端可跨请求组成 batch，故“每请求每轮一个 token”不等同于“每批只有一个 token”。
- Prefill 通常有较多可并行输入位置、可形成较大计算，且写 prompt KV；Decode 则反复访问模型权重与历史 KV，并追加新 KV。随着并发、batch、context、模型和 GPU 改变，瓶颈可变化。
- TTFT 不只是 prefill 时间，还受排队、前端/tokenize、采样及输出传输影响；TPOT/ITL 是不同但相关的用户侧观察。
- 同池调度中，prefill-first 或较大 prefill 工作可能改善新请求的首 token，却拉长已运行 Decode 的间隔；decode-first 或过低的 prefill 预算可能积累 prefill 队列、伤害 TTFT。必须限定调度器和工作负载条件，不把任一策略说成普遍必然。
- Chunked prefill 缩小同池内的 prefill 调度工作单位，但不等于 P/D 资源隔离；实际 trade-off 由 chunk、batch token budget、queue 和 GPU 决定。
- PD 分离可针对阶段干扰和不同 SLO 调节资源，但需传递可兼容 KV/请求状态，承担带宽、网络、调度、模型副本、空闲资源和故障处理成本。
- 决策应基于固定负载的服务目标：分长度/并发桶的 TTFT、TPOT/ITL、queue、stage duration、KV/caching、设备/网络和 SLO goodput，并计入总资源成本。

## 来源索引

| 来源 | 类型与日期 | 主要用途 | 边界 |
| --- | --- | --- | --- |
| [Splitwise](https://www.microsoft.com/en-us/research/wp-content/uploads/2023/12/Splitwise_ISCA24.pdf) | ISCA 2024 原始论文 | 两阶段画像与 phase splitting | 论文工作负载和硬件专属 |
| [SARATHI](https://www.microsoft.com/en-us/research/publication/sarathi-efficient-llm-inference-by-piggybacking-decodes-with-chunked-prefills/) | Microsoft Research 原始论文，2023 | chunked prefill 与 decode-maximal batching | 论文所述配置专属 |
| [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) | USENIX OSDI 2024 原始论文 | TTFT/TPOT 下资源与阶段分离设计 | 论文所述系统、网络与工作负载专属 |
| [vLLM Optimization and Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/) | vLLM stable 文档，检索于 2026-12-09 | V1 chunked prefill 调度与预算取舍 | vLLM 文档口径、随版本变化 |
| [vLLM Disaggregated Prefilling](https://docs.vllm.ai/en/v0.23.0/features/disagg_prefill/) | vLLM 0.23.0 文档，检索于 2026-12-09 | experimental 标识、TTFT/ITL 调节目标、不提升吞吐的实现边界 | 只代表该功能版本 |
| [vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/) | vLLM latest 文档，检索于 2026-12-09 | client-side TTFT/ITL/TPOT 测点与定义 | 不代表所有工具采用同口径 |
| [vLLM Metrics](https://docs.vllm.ai/en/latest/design/metrics/) | vLLM latest 文档，检索于 2026-12-09 | 可观测 queue/stage/KV/latency 指标 | server 指标语义与开销依版本 |
| [TNG Concurrent Requests](https://huggingface.co/blog/tngtech/llm-performance-prefill-decode-concurrent-requests) | 一线工程团队博客，2025-04-16 | 并发资源画像和 chunked prefill 实践观察 | 自托管集群与配置特定 |
| [TNG Long Prompts](https://huggingface.co/blog/tngtech/llm-performance-blocked-by-long-prompts) | 一线工程团队博客，2025-06-12 | 长 prompt 干扰、partial prefill、分离式 prefill | 分离实验使用 vLLM 0.7.3，不代表当前版本 |

## 未验证事项

- 未在本机部署任何模型，也未运行 prefill/decode 干扰、chunked prefill、PD 分离或 KV 传输测试。
- 未对任一目标模型与硬件建立 compute/bandwidth roofline 或确定瓶颈。
- 未引用论文中的收益数值作为本册正文的服务容量保证。
- stable/latest 在线文档会改变；若后续章节写入固定参数、connector 行为或 API，需按具体 release/commit 重新核对。
