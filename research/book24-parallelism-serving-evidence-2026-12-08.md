# 第二十四册第二十四章：Serving 并行证据

## 研究问题与范围

- 检索日期：2026-12-08。
- 核验对象：vLLM v0.32.0 的 TP、PP、DP、EP、DP 路由、KV cache 和显存取舍；模型并行和 pipeline 的基本机制；LLM serving 的 pipeline bubble 研究。
- 版本边界：vLLM 事实以 v0.32.0 官方文档为准。其他版本、模型架构和硬件拓扑需重新核验。
- 本轮没有 checkout vLLM tag、审阅指定 release 源码、运行模型或 benchmark。

## 主要发现

1. vLLM v0.32.0 并行选型文档建议：若模型单卡可容纳，先使用单卡；若单卡放不下但单节点可容纳，可使用 TP；跨节点时常见建议为每节点 TP 等于该节点 GPU 数、PP 等于节点数。文档还说明可使用整个集群的 TP；高效跨节点 TP 需要高速网络（如 InfiniBand），并给出特定无 NVLink/切分不均条件下考虑 PP 的边界案例。这些是实现建议，不代表所有模型/拓扑下的性能结论。
2. vLLM v0.32.0 DP 文档把 DP 描述为复制模型权重、处理不同请求批次。各 DP rank 有独立 KV cache；路由可以结合 running/waiting 队列和 KV 状态，prefix cache locality 与负载均衡之间存在取舍。文档区分 internal、hybrid 和 external online load balancing；它也指出大 DP 部署下 API server 可能成为瓶颈。
3. vLLM v0.32.0 EP 文档说明 MoE experts 可分布到多个 EP ranks；启用 EP 后 expert 与 attention layers 可使用不同并行组，且 vLLM 提供 Expert Parallel Load Balancer。文档指出实际 expert token 分布可能偏斜；EP 收益需与 token dispatch/combine、通信后端、负载均衡和内存开销一起评估。
4. vLLM v0.32.0 Optimization and Tuning 文档说明 KV 空间不足时可抢占请求并在后续重算；增加 TP 或 PP 可能通过减少每卡权重占用为 KV cache 腾出空间，但可能增加同步开销或延迟。此处是实现文档的调优方向，不是通用的性能保证。
5. Megatron-LM 论文描述 Transformer 的 intra-layer tensor model parallelism，并结合矩阵分片与通信操作。该论文的性能实验属于训练配置，不能直接作为 serving TPOT/吞吐结论。
6. GPipe 论文介绍把层序列分配到不同设备并通过 microbatch pipelining 重叠工作；它主要是训练系统材料，不能独立证明在线 decode serving 的 bubble 或延迟。
7. 2026 年的《Mind the Gap: Minimizing Bubbles in Pipeline-Parallel LLM Serving》把 serving 的 pipeline bubble 分为 stage、microbatch、memory 与 prefill/decode handoff 等来源，并报告多个调度杠杆会相互影响。本文仅用其提醒 serving PP 需要按完整调度和真实 workload 测量，没有复述论文性能数字或推广其系统结果。

## 来源与支持边界

| 来源 | 版本与类型 | 支持范围 | 不支持的推断 |
| --- | --- | --- | --- |
| [Parallelism and Scaling](https://docs.vllm.ai/en/v0.32.0/serving/parallelism_scaling/) | vLLM v0.32.0 官方文档 | 单卡、单节点 TP、跨节点 TP+PP、PP 边界案例、分布式运行和高速网络需求 | 每个模型或拓扑都应遵循相同布局，或特定硬件上的性能必然提升 |
| [Data Parallel Deployment](https://docs.vllm.ai/en/v0.32.0/serving/data_parallel_deployment/) | vLLM v0.32.0 官方文档 | DP rank、独立 KV cache、负载均衡、internal/hybrid/external 部署形态 | 所有 engine 的 DP rank 或进程结构一致 |
| [Expert Parallel Deployment](https://docs.vllm.ai/en/v0.32.0/serving/expert_parallel_deployment/) | vLLM v0.32.0 官方文档 | EP 组、attention 与 experts 的分布、EPLB、通信和内存选项 | 所有 MoE 模型均受支持，或 EP 默认更快 |
| [Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/) | vLLM v0.32.0 官方文档 | KV 空间不足导致抢占；调整 TP/PP 的显存与延迟取舍 | 改变任一参数后可保证改善端到端性能 |
| [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053) | Shoeybi et al., 2019 原始论文 | intra-layer tensor model parallelism 的机制与通信 | 训练数据或 scaling 数字可直接外推到 LLM serving |
| [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965) | Huang et al., 2019 原始论文 | 按层切分、设备流水和 microbatch 基本思想 | 在线生成中的 PP latency、bubble 或吞吐数值 |
| [Mind the Gap: Minimizing Bubbles in Pipeline-Parallel LLM Serving](https://arxiv.org/abs/2611.36722) | 2026-11-26 arXiv 原始研究 | 当前 LLM serving 的多类 bubble 与调度杠杆交互 | 论文 benchmark 的相对收益可推广到其他模型、engine 或硬件 |

## 检索记录

- 搜索词：vLLM v0.32 parallelism scaling TP PP topology；vLLM v0.32 data parallel independent KV cache load balancing；vLLM v0.32 expert parallel all-to-all EPLB；Megatron-LM tensor model parallelism column row split；pipeline parallel bubble LLM serving。
- 实际阅读：vLLM v0.32.0 并行、DP、EP 和优化文档；Megatron-LM 论文；GPipe 论文；2026 年 LLM serving PP 论文。
- 未做：部署实验、拓扑带宽测量、源码差异审计、模型支持矩阵核验和跨配置 benchmark。
- 待按目标部署核对：模型/attention head 切分约束、TP/PP 支持情况、NCCL 实际通信路径、EP backend 与 model support、各 rank 的实际 KV 容量和服务指标。
