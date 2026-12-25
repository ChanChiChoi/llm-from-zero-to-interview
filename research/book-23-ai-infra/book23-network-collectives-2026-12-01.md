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

## 2026-12-08 正文精修补充核验

- 核验日期：2026-12-08
- 核验目标：补充当前 NCCL collective/诊断行为、RoCE 配置与版本边界、云上 EFA 部署实践及训练框架中的通信映射。厂商和云服务资料只支持对应版本与产品主张。

### NCCL 2.32.3 当前 collective、算法与诊断

- Collective Operations：<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html>
  - 支持：AllReduce、Broadcast、AllGather、ReduceScatter 和 AlltoAll 的输入输出语义；rank 需使用兼容的 collective 调用、count 和 datatype，否则可能产生挂起、崩溃或数据错误；rank 顺序会影响 AllGather 数据布局及 root 的映射。
  - 边界：NCCL API 语义，不代表所有通信库都以同样方式实现或具有相同性能。
- Environment Variables：<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
  - 支持：当前文档列出 Ring、Tree、CollNet、NVLS、PAT 等算法与其引入版本；默认未指定 NCCL_ALGO 时，会按节点拓扑和架构自动选择可用算法。
  - 边界：算法集合和行为依 NCCL 版本变化；手动设置会限制自动选择，算法名不提供通用性能排序。
- Networking Troubleshooting：<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/networking_troubleshooting.html>
  - 支持：InfiniBand 需要运行的 Subnet Manager；文档建议核对 ibstatus/ibstat、sminfo、perfquery、ibping/ib_write_bw 等。RoCE 可使用 ethtool 与 RDMA statistics 检查端口/传输信号，并对照 PFC、ECN、CNP、队列丢弃和时延尾部。
  - 边界：工具依机器驱动、权限和 fabric 选择；计数器需要与目标应用异常时段对照，不能单独确定根因。

### RoCE 协议和产品配置

- NVIDIA MLNX_EN documentation：<https://networking-docs.nvidia.com/mlnxenswum/581121lts/rdma-over-converged-ethernet-roce>
  - 支持：RoCEv1 使用 Ethernet EtherType，属于二层通信；RoCEv2 使用 UDP/IP，可穿越支持的 IP 路由。
  - 边界：NVIDIA 适配器和该驱动版本文档，实际协议支持取决于 NIC、端系统和网络配置。
- NVIDIA Cumulus Linux 5.19：<https://docs.nvidia.com/networking-ethernet-software/cumulus-linux/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/>
  - 支持：该版本显示 lossless（PFC/ECN）和 lossy（ECN）配置路径，也说明交换机 ASIC/配置间有适用边界。
  - 边界：Cumulus 5.19 产品实现，不构成所有 RoCE fabric 的标准配置或安全的参数复制来源。
- NVIDIA WinOF-2 v26.1：<https://docs.nvidia.com/networking/display/nvidia-winof-2-documentation-v26-1-50000-february-2026-ga-release.pdf>
  - 支持：RoCEv2 的拥塞反馈可由交换路径的 ECN 标记、接收端生成 CNP、发送端据此降低发送速率构成。
  - 边界：对应 Windows 驱动实现的概念说明，不代替其他 NIC/交换机的参数和运行行为。

### 云服务中的 EFA 与 NCCL 测试实践

- Amazon EKS AI/ML Networking：<https://docs.aws.amazon.com/eks/latest/best-practices/aiml-networking.html>
  - 支持：AWS EFA 多节点通信要求位于同一 Availability Zone；cluster placement group 是缩短物理距离的推荐项，但不是 EFA 工作的硬性前提；同区共置会增加 AZ 故障影响范围，长训练需要考虑 checkpoint。
  - 边界：Amazon EKS/EFA/EC2 约束，不能套用到其他云网络或自建集群。
- Amazon EC2 EFA + NCCL setup：<https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa-start-nccl.html>
  - 支持：AWS 流程先配置 EFA、Libfabric、NCCL 和 nccl-tests，再运行多机测试并从 NCCL_DEBUG 日志确认 `NET/OFI` 选择 EFA provider。
  - 边界：该测试步骤和 provider 名称仅适用于 AWS EFA 及其软件栈；微基准不能代替应用性能。

### 并行策略与通信操作映射

- Megatron Core Parallelism Guide：<https://docs.nvidia.com/megatron/parallelism-guide>
  - 支持：Megatron Core 对 DP、TP、PP、CP、EP 的分工说明以及多种策略组合。
  - 边界：当前 Megatron Core 文档及其实现，不证明其他框架采用完全相同 rank group/通信频率。
- Megatron Core MoE：<https://docs.nvidia.com/megatron/moe>
  - 支持：当前文档列出 alltoall、allgather 和 flex dispatcher 后端，并说明 token dispatch 与 combine 的职责。
  - 边界：后端和支持条件依 Megatron Core 版本、模型配置、容器与硬件。
- PyTorch FSDP 2.14：<https://docs.pytorch.org/docs/stable/fsdp>
  - 支持：FSDP 使用 AllGather/ReduceScatter 管理分片参数和梯度，预取可与计算重叠但会改变峰值内存需求。
  - 边界：PyTorch FSDP 实现及配置行为，不可直接外推为所有 ZeRO/FSDP 版本的精确执行顺序。

### 行业定义来源

- InfiniBand Trade Association：<https://infinibandta.org/about-infiniband/>
  - 支持：InfiniBand 是服务器、通信基础设施、存储和嵌入式系统使用的互连架构。
  - 边界：协会概览，非完整标准文本或具体设备性能承诺。
