# Book24 第 41 章研究证据：跨节点 Serving 和网络瓶颈

检索日期：2026-12-09。研究关注并行方式各自的通信路径、网络对延迟的作用、KV transfer、DP 路由、拓扑诊断和观测指标。

## 来源与证据等级

| 来源 | 类型与版本 | 支持的内容 | 边界 |
|---|---|---|---|
| [vLLM Parallelism and Scaling](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/) | vLLM stable 滚动文档，检索于 2026-12-09 | 多节点部署中节点内 TP、节点间 PP 是常见实践；跨节点 TP 需要高速互联；GPUDirect RDMA 配置受硬件和拓扑约束 | stable 会更新；文档中的命令和建议不构成所有集群的最优解 |
| [vLLM Data Parallel Deployment](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/) | vLLM latest 滚动文档，检索于 2026-12-09 | DP rank/routing、独立 KV state、队列与 KV state 负载均衡；MoE/EP 组合可能在 rank 间同步 | Dense/MoE 架构和 DP/EP 模式差异明显，结论需按模型及版本核对 |
| [NCCL Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) | NCCL 2.32.3 文档 | AllReduce 参与 rank 的数据合并并向 rank 提供结果；collective 对参与 rank 和调用约定有要求 | 具体 collective 数量和算法由模型、kernel、并行实现及 NCCL 决定 |
| [NCCL Overview](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html) | NCCL 2.32.3 文档 | NCCL 提供 topology-aware 的 collective 和 point-to-point primitive | 不推导任何目标服务器的实际 latency/bandwidth |
| [NCCL Troubleshooting and Diagnostics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html) | NCCL 2.32.3 文档 | GPU、NIC、PCIe/拓扑和多节点路径的诊断方向 | 应按运行环境操作；本任务未运行 NCCL tests |
| [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) | USENIX OSDI 2024 论文 | Prefill/Decode 资源分离、按 TTFT/TPOT 目标优化两阶段、放置时考虑集群带宽 | 结果来自论文模型和实验配置，不能当作跨集群性能保证 |
| [Mooncake](https://madsys.cs.tsinghua.edu.cn/publication/mooncake-a-kvcache-centric-disaggregated-architecture-for-llm-serving/ToS2025-Qin.pdf) | FAST 2025/ACM TOStorage 系统论文 | 特定系统的 KV 分层、流式传输和缓存感知调度机制 | 仅证明该设计及其评测，不代表所有 KV connector 都相同 |
| [vLLM Metrics](https://docs.vllm.ai/en/latest/design/metrics/) | vLLM latest 滚动文档 | 请求级 TTFT/TPOT、队列与 admission 指标的观测入口 | 指标名和含义随版本变化 |
| [SGLang PD Disaggregation](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx) | SGLang main 文档，检索于 2026-12-09 | Prefill/Decode 角色、传输后端和跨服务协调责任 | 主分支持续变化；配置和限制属于具体版本 |

## 证据判断

1. **DP 的“副本独立”有模型边界。** vLLM 文档将常见 Data Parallel rank 描述为独立 engine/KV 状态，但 MoE/EP 组合可能需要跨 rank 同步。因此正文使用“常见 Dense serving”限定，并增加混合并行例外。
2. **TP 的高通信频率解释来自算法位置，而非一条固定通信计数。** NCCL 说明 collective 的参与语义；具体 TP implementation 可使用不同 collective、通信融合和 kernel。因此正文写为“很多实现需要层执行中的 collective/同步”，不声称每层都恰好发生一次指定操作。
3. **TP 节点内、PP 节点间是官方框架的常见实践，不是唯一最优布局。** vLLM stable 文档给出该模式及高速互联要求；正文保留为起始方案，要求用实际网络测量确认。
4. **PD 分离的 KV 传输与收益必须联合判断。** DistServe 明确按集群带宽放置 P/D；Mooncake 说明一种异步/流水传输实现。正文把传输队列、目标 KV 空间和 p99 放入部署评估。
5. **DP 路由要考虑缓存局部性。** vLLM DP 文档记录每 rank 独立 KV cache，并建议 load balancing 参考队列和 KV state。正文把 locality 与 worker load 一起评估，同时提示热点风险。
6. **网络是否在关键路径取决于依赖与重叠。** 将“network activity”与“用户等待”分开，是对请求依赖图、异步传输和阶段指标的工程推断；正文要求用请求级阶段时间验证。
7. **同一网络路径可能发生队列竞争，但是否影响 streaming 要看部署。** 正文使用条件表达，并要求检查实际 NIC、队列和 gateway 的共享关系，不把所有大对象 transfer 与 token stream 描述成必然争用。
8. **性能判断看尾延迟和请求阶段，而非标称带宽。** NCCL diagnostics 和 vLLM metrics 提供诊断/指标依据；正文没有新增任何测得的带宽或 benchmark 数据。

## 未验证边界

- 未运行本地/跨节点 benchmark、NCCL tests、RDMA tests 或 GPU/NIC 拓扑检查；正文所列排查步骤是建议，不是本仓库实测结果。
- 未验证任何特定模型的 TP collective 数量、PP stage 延迟、DP/EP 执行布局或 KV transfer byte ratio。
- 未测量本文任何示例拓扑的带宽、延迟、p95/p99、吞吐或故障恢复行为。
- vLLM stable/latest、SGLang main、NCCL 文档会持续更新；上线前须根据实际版本、机型、网络与请求负载复核配置和支持矩阵。
