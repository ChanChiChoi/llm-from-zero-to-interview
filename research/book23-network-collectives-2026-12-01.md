# 第 23 册第 8 章：网络与集合通信研究记录

- 检索日期：2026-12-01
- 研究问题：分布式大模型任务的网络与 GPU 数据路径如何影响 collective 关键路径；InfiniBand、RoCE 与 Ethernet 的职责和配置边界是什么；如何据官方文档解释 collective 语义和诊断层次。
- 范围：InfiniBand fabric 基础、RoCEv1/v2 与当前产品配置模式、RDMA/GPUDirect RDMA 数据路径、NCCL collective 语义/算法选项与网络诊断。未研究具体机型的实际带宽、全行业部署占比或通用成本模型。

## 主要发现

1. InfiniBand Trade Association 将 InfiniBand 定义为服务器、通信基础设施、存储和嵌入式系统互连用的行业标准 I/O 架构。NCCL 2.32.3 网络诊断文档指出 InfiniBand fabric 需要 Subnet Manager，并提供链路状态、链路速率、端口错误、SM 和低层带宽/时延检查方式。
2. NVIDIA Cumulus Linux 文档同时说明 RoCE lossless（配合 PFC/ECN）和 lossy（ECN）部署选项；其行为和建议与 RoCE 版本、网络设备、端系统和软件配置相关。因此不能把“RoCE 必须采用唯一无损网络配置”写成普遍结论，也不能据单一供应商配置推定其他设备的最佳实践。
3. Cumulus 文档将 RoCEv1 描述为链路层协议，将 RoCEv2 描述为在 UDP/IP 上承载的可路由协议，并描述 ECN 标记及 CNP 回报的拥塞管理。实际拥塞控制、PFC 策略、队列阈值需依具体产品/版本的网络设计。
4. NVIDIA CUDA GPUDirect RDMA 13.5 文档说明第三方设备可通过 GPU BAR 映射访问受支持的 GPU 内存；正确行为受内存注册和同步/内存顺序约束。文档强调需要 CUDA API 提供相关可见性和顺序保证。该技术不能概括为 CPU 不参与、零拷贝自动生效或无需验证。
5. NCCL 2.32.3 collective 文档定义 AllReduce、Broadcast、AllGather、ReduceScatter 等 rank 间语义，并要求各 rank 以兼容 count、datatype 和调用顺序参与 collective。ReduceScatter 后接 AllGather 在语义上等价于 AllReduce；具体实现性能不是该语义定义的一部分。
6. NCCL 2.32.3 环境变量文档列出当前实现可用的 Ring、Tree、CollNet、NVLS、PAT 等 collective 算法项，并指出未显式设置时会根据拓扑和架构自动选择可用算法。算法名/支持范围随 NCCL 版本变化，不能将教材中的 Ring/Tree 经验作为固定性能规律。
7. NCCL 2.32.3 networking troubleshooting 建议先确认接口和链路健康、端口速率和协议，再按 fabric 检查。IB 可查看 SM、ibstat/ibstatus、perfquery、低层测试和 RDMA 统计；RoCE 可查 ethtool、NIC/交换机的 PFC、ECN、CNP、丢包和队列计数器。文档指出 RoCE 性能问题可能来自拥塞控制或 lossless fabric 设置。
8. 低层链路/collective 微基准回答的是特定拓扑、消息形状、软件和进程布局下的通信表现，不等于模型端到端吞吐、训练步时长或推理 SLO。需要结合 rank 关键路径与应用 profiler 解释。
9. NVIDIA Megatron Core 和 PyTorch FSDP 文档展示了数据并行优化器分片、张量并行及序列并行中使用 ReduceScatter、AllGather、AllReduce 等通信操作的具体例子，并讨论通信与计算重叠。具体通信模式依训练框架、并行配置和版本而异，教材应使用“常见映射”而非“一个并行策略固定只用一种 collective”。
10. 当前 Megatron Core MoE 文档将 expert-parallel token dispatch/combine 描述为 All-to-All 的一个实现，并列出其他 dispatcher backend；因此 AllToAll 可作为常见 EP 例子，但不应写成唯一 MoE token-exchange 实现。

## 来源与证据边界

### InfiniBand Trade Association — About InfiniBand

- URL：<https://infinibandta.org/about-infiniband/>
- 支持：InfiniBand 是用于连接服务器、通信设备、存储和嵌入式系统的行业标准 I/O 架构。
- 边界：协会的技术概览，不是本章所需的完整协议标准文本，也不提供具体集群性能承诺。

### NVIDIA NCCL 2.32.3 — Collective Operations

- URL：<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html>
- 支持：AllReduce、Broadcast、Reduce、AllGather、ReduceScatter 的语义；所有参与 rank 的 count/datatype 与 collective 配合要求。
- 边界：NCCL API 语义，不代表所有 MPI/collective 库的具体实现或性能。

### NVIDIA NCCL 2.32.3 — Environment Variables

- URL：<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
- 支持：当前 NCCL 支持的算法名及版本信息；未设 NCCL_ALGO 时按拓扑、架构自动选择可用算法。
- 边界：算法选项随版本演变，用户设置可能改变自动选择；算法名称不构成通用性能排名。

### NVIDIA NCCL 2.32.3 — Networking Troubleshooting

- URL：<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/networking_troubleshooting.html>
- 支持：IB 端口/SM/RDMA 检查和 RoCE NIC、拥塞、PFC、ECN、CNP/队列计数器排查方向。
- 边界：针对 NCCL 用户的排障建议；具体计数器名和工具依硬件、驱动、交换机版本不同。

### NVIDIA CUDA GPUDirect RDMA 13.5

- URL：<https://docs.nvidia.com/cuda/gpudirect-rdma/>
- 支持：GPU BAR 映射、注册缓存和 CUDA API 同步/内存顺序要求。
- 边界：NVIDIA GPU、驱动和平台能力特定；可用性、性能和机制需按部署验证。

### NVIDIA Megatron Core and PyTorch FSDP

- Megatron Core parallelism/communication: <https://docs.nvidia.com/megatron/moe>
- Megatron Core tensor parallel layers: <https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.tensor_parallel.layers.html>
- Megatron Core MoE dispatch: <https://docs.nvidia.com/megatron/moe>
- PyTorch FSDP: <https://docs.pytorch.org/docs/stable/fsdp.html>
- 支持：实际训练实现中可见的 all-reduce、reduce-scatter、all-gather、All-to-All token dispatch 与通信重叠例子。
- 边界：具体 framework/version/config 行为；不代表所有 DP/TP/FSDP/ZeRO 实现有相同通信序列。

### NVIDIA Cumulus Linux — RoCE (5.19)

- URL：<https://docs.nvidia.com/networking-ethernet-software/cumulus-linux/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/>
- 支持：此产品版本的 RoCE lossless（PFC/ECN）与 lossy（ECN）配置模式、RoCEv2 congestion management 描述。
- 边界：Cumulus 交换软件文档，不是所有 RoCE NIC/交换网络的共同配置规范；不应照搬阈值或 QoS 值。

## 对章节修订的影响

- 章节按 fabric、主机/GPU 数据路径、collective 语义和应用关键路径组织，不将“网络”简化为单一带宽数字。
- 对 Ethernet、RoCE 和 InfiniBand 采取条件化比较，删去“以太网天然不适合大规模训练”和一刀切的优劣排序。
- 将 RDMA 与 GPUDirect RDMA 分开说明，保留 CPU 控制和 GPU 内存同步约束。
- 以当前 NCCL 语义与版本文档解释集合操作和算法选择；删去固定 Ring/Tree 性能判词和任意算法切换阈值。
- 用应用关键路径、rank 偏斜、collective 基准、NIC/fabric 计数器组成诊断流程；不生成伪造阈值和虚构性能数据。
