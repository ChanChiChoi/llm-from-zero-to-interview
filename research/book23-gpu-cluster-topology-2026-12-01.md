# 第 23 册第 7 章：GPU 集群拓扑研究记录

- 检索日期：2026-12-01
- 研究问题：如何描述 GPU 到 GPU、CPU/NUMA、NIC、存储、节点、机柜和调度资源之间的通信路径；如何把可见拓扑转成放置和容量规划条件；怎样区分拓扑关系、链路可用性和真实应用性能。
- 范围：硬件层次、NVIDIA 当前诊断工具、NCCL 拓扑感知和通信验证、GPUDirect RDMA 条件、机柜级 scale-up 示例、节点 NUMA 放置、隔离域与调度边界。不复述具体 IB/RoCE 网络配置或设备带宽，不推导通用拓扑阈值。

## 主要发现

1. 当前 NVIDIA SMI 文档提供 GPU、NIC、CPU/NUMA、PCIe、NVLink 和 NVMe 拓扑视图；不同路径标签表示经过的互联结构。拓扑矩阵说明路径关系，不直接证明应用可达吞吐或当前链路健康。当前文档还提供聚焦的 GPU-GPU、GPU-NIC、CPU affinity 和全设备拓扑查询，排查时应注明驱动版本与命令输出。
2. NVIDIA DCGM 的 topo 查询可报告 CPU 核心亲和性、GPU 间 PCIe 路径及直接 NVLink 关系；其文档明确指出报告不会替用户绑定 CPU、保留硬件或测试带宽。拓扑发现、资源分配和性能基准是不同步骤。
3. 当前 NCCL 文档将 NCCL 描述为拓扑感知的多 GPU collective 库，并提供拓扑 dump/injection 与 GPU、GPU-NIC、IOMMU/ACS、multi-node NVLink、网络诊断流程。库的拓扑探测不等于平台调度器选择了最佳节点，也不说明某个具体模型并行配置一定线性扩展。
4. NVIDIA GPUDirect RDMA 文档说明该能力依赖 GPU 暴露的 BAR/设备内存映射和相应平台路径；可用性和行为受 GPU、驱动、PCIe/系统配置及同步语义影响。应验证目标系统，而不是仅凭有 RDMA NIC 或驱动安装成功就认定数据走了预期路径。
5. NVIDIA 当前参考架构以 Vera Rubin NVL72 为例，将 72 个 GPU 连接成 rack-scale NVLink 系统。该例说明某些当前架构的 scale-up domain 可以跨多个 compute trays；它是产品版本实例，不是“机柜一定包含72卡”或普遍拓扑边界。
6. NVIDIA Mission Control 文档说明 rack-scale NVLink 域可以被划分成硬件隔离域，并且 partition 不可跨越 NVLink domain。这说明 rack 与租户/调度隔离域未必是一一对应关系；该能力属于具体 NVLink 管理栈。
7. NVIDIA DSX 当前数据中心参考架构将 tenant access、secure management、GPU cluster interconnect 与 NVLink scale-up 域区分开。这提供了区分数据路径与管理路径的架构例子，但并不要求其他数据中心使用相同网络拆分或协议。
8. Kubernetes Topology Manager 在 kubelet 侧对 CPU 与设备资源做 NUMA alignment；官方文档同时指出默认 scheduler 并不保证跨节点拓扑放置，节点内资源对齐失败也会与调度阶段发生在不同层。集群调度、节点内亲和性和应用进程绑定需要分层处理。
9. NVIDIA nccl-tests 用于检查 NCCL 操作的正确性与性能，可按 GPU 子组分别测量机内或跨节点通信。它给出链路/collective 的诊断证据，但不是模型端到端训练或推理性能的替代测量。
10. 集群容量不能从 GPU 总数、总 HBM 或一个 oversubscription 比例单独判断。真正可用的容量还受设备之间的可达路径、并行组形状、GPU-NIC 亲和性、节点/机柜资源、故障域、队列状态和应用所需的性能边界影响。

## 来源与证据边界

### NVIDIA SMI Documentation — Topology Commands

- URL：<https://docs.nvidia.com/deploy/nvidia-smi/index.html>
- 支持：当前 topo 命令可查看 GPU/PCIe/NVLink、GPU-NIC、CPU/NUMA 和 NVMe 路径及 P2P 能力；路径代号表示经过的硬件互联层次。
- 边界：命令输出的拓扑关系和 affinity 不等于实测带宽、负载期间拥塞状态或应用放置策略；输出字段随版本/平台变化。

### NVIDIA DCGM Documentation — Topology and Links

- CLI：<https://docs.nvidia.com/datacenter/dcgm/latest/reference/command-line-reference/dcgmi/dcgmi-topo.html>
- Core services：<https://docs.nvidia.com/datacenter/dcgm/latest/learn/core-services/topology-and-links.html>
- 支持：CPU affinity、GPU 间 PCIe/NVLink 关系、GPU group 的 NUMA affinity 与最慢路径查询；文档明示 topology view 不是带宽测试或资源绑定。
- 边界：支持信息、DCGM 管理权限和拓扑类别依平台/版本变化；应用进程绑定仍由部署系统负责。

### NVIDIA NCCL Documentation (current, accessed 2026-12-01)

- Main docs：<https://docs.nvidia.com/deeplearning/nccl/>
- Troubleshooting：<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html>
- Topology environment settings：<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html>
- 支持：collective 库具备拓扑感知能力；可查询/导出 topology，并分别排查 GPU-GPU、GPU-NIC、网络和 multi-node NVLink 问题。
- 边界：这是 NVIDIA NCCL 实现与文档，实际算法、环境支持和配置行为依 NCCL/CUDA/driver 版本与机器拓扑；不代表调度器完成了拓扑优化。

### NVIDIA nccl-tests

- URL：<https://github.com/NVIDIA/nccl-tests>
- 支持：对单机/多机 NCCL collective 的正确性与性能做检查，并可按 GPU 组拆分通信路径。
- 边界：微基准结果不能代替目标模型的端到端训练/推理数据；进程放置、热态、并发任务和测试消息形状都会影响结果。

### NVIDIA GPUDirect RDMA 13.5 Documentation

- URL：<https://docs.nvidia.com/cuda/gpudirect-rdma/>
- 支持：GPUDirect RDMA 的设备内存映射、PCIe 路径和 GPU/CPU 同步可见性条件。
- 边界：技术说明随硬件、驱动、内核、BAR、IOMMU/ACS、内存类型和网络实现而变；不要据此给出未经验证的带宽承诺。

### NVIDIA Reference Architectures — Vera Rubin NVL72 System Hardware

- URL：<https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware>
- 支持：当前官方参考架构的 72-GPU rack-scale NVLink 例子。
- 边界：特定产品设计与发布日期下的架构；只用于说明 scale-up 可跨计算托盘并形成 rack-scale domain，不是行业通用机柜规格。

### NVIDIA Mission Control — NVLink Partition Management

- URL：<https://docs.nvidia.com/mission-control/docs/systems-administration-guide/latest/nvlink-partition-management.html>
- 支持：特定 NVLink rack-scale 域可以划分硬件 isolation domains，partition 受 NVLink domain 边界限制。
- 边界：产品管理栈特定功能；不代表任意机柜/互联系统都支持同类 partitioning。

### NVIDIA DSX Documentation — Data Center Architecture

- URL：<https://docs.nvidia.com/dsx/ncp/software-reference-guide/data-center-architecture>
- 支持：当前 NVIDIA 参考架构区分 tenant access、secure management、GPU cluster interconnect 和 rack 内 NVLink scale-up 域。
- 边界：厂商架构样例，不是所有数据中心必须采用的网络平面划分。

### Kubernetes — Control Topology Management Policies on a Node

- URL：<https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/>
- 支持：Topology Manager 通过 CPU/device hint 对单节点 NUMA 拓扑做资源对齐；官方限制中明确集群 scheduler 本身不一定 topology-aware。
- 边界：Kubernetes kubelet 实现与版本语义；多节点/机柜放置仍需上层 scheduler 或自定义资源模型。

## 对章节修订的影响

- 将章节核心改为“拓扑可见性、任务并行组放置、隔离域和实测验证”，不再按 PCIe-only/NVSwitch 列固定任务适配清单。
- 明确区分 scale-up domain、scale-out fabric、节点内 NUMA/PCIe 路径和 rack/故障域；产品级 rack-scale 域作为带版本边界的当前例子。
- 把 topology inventory、资源选择、链接健康、通信微基准和应用 trace 写成依次验证的不同层次。
- 保留存储、管理网络、电力与冷却为机架规划的相邻约束，避免重复展开存储系统、NCCL 网络配置和 Kubernetes GPU 资源管理章节。
- 删除总 HBM 视作可统一池化、固定 AllReduce 带宽公式、任意 oversubscription/故障阈值、16 项 hard gate、单一合格架构和虚构“1好+16坏”demo。
- 调度建议使用条件句，围绕通信频率、路径类别、资源可行性、故障容忍与实测关键路径做选择，不声称 Tensor Parallel 永远必须同机或推理资源池必须物理隔离。


## 2026-12-08 正文精修补充核验

- 核验日期：2026-12-08
- 核验目标：补充面向工程排查的现行命令语义、节点/机柜级调度边界与公开生产案例。以下资料支持相应厂商或系统的具体行为，不构成通用硬件规格。

### NVIDIA SMI 与 DCGM 当前拓扑和链路视图

- NVIDIA SMI：<https://docs.nvidia.com/deploy/nvidia-smi/index.html>
  - 支持：当前文档列出 `topo -m`、`topo -nic`、`topo -nvme`、`topo -p2p`、CPU/NUMA 查询及路径标签；例如 NV#、PIX、PXB、PHB、NODE、SYS 表达已知路径类别。
  - 边界：标签不表示实测吞吐或应用采用的路径；文档提醒 bonded NIC 并不必然支持 RDMA，输出字段受硬件、驱动、系统和权限影响。
- DCGM Topology and NVLink：<https://docs.nvidia.com/datacenter/dcgm/latest/learn/core-services/topology-and-links.html>
  - 支持：`dcgmi topo` 查看已知 CPU affinity、GPU 间 PCIe/NVLink 关系；`dcgmi nvlink --link-status --show-entity-ids` 检查已支持端口的当前状态；DCGM 另有诊断工具做活动路径测试。
  - 边界：拓扑不预测应用性能、不证明每条 link 当前启用，也不测带宽；DCGM 不替应用绑定 CPU、不保留设备或配置 NVSwitch fabric。端口标记为 unsupported 不是故障；Down/Disabled 是否异常要结合平台设计与对端状态判断。
- DCGM CLI：<https://docs.nvidia.com/datacenter/dcgm/latest/reference/command-line-reference/dcgmi/dcgmi-topo.html>
  - 支持：单 GPU 查询报告 CPU affinity 和对其他 GPU 的 PCIe/NVLink 关系；group 查询报告 NUMA affinity 与最慢 PCIe relationship。
  - 边界：group 摘要不包含所有 pairwise NVLink 细节，且查询不会绑定进程或分配资源。

### NCCL 与微基准

- NCCL 2.32.3 troubleshooting：<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html>
  - 支持：将 GPU-GPU、GPU-NIC、IOMMU/ACS、拓扑、网络、MPI/runtime、性能与日志诊断分开；文档建议先逐层诊断，再调整调优参数。
  - 边界：属于该 NCCL 版本的软件行为和排查指引，不能证明集群 scheduler 的节点放置正确。
- NVIDIA nccl-tests：<https://github.com/NVIDIA/nccl-tests>
  - 支持：示例覆盖单节点和多节点 collective correctness/performance；运行需正确对应进程数、rank、本地 rank、GPU 数和 MPI/launcher 配置。
  - 边界：微基准只说明指定设备布局、消息范围、软件版本及测试时段下 collective 的表现，不能替代模型端到端任务或并发生产负载。

### GPUDirect RDMA 条件

- CUDA GPUDirect RDMA 13.5：<https://docs.nvidia.com/cuda/gpudirect-rdma/>
  - 支持：GPU memory BAR 映射、PCIe/root-complex 拓扑、IOMMU 地址映射限制、平台差异及 CUDA 同步语义会影响第三方 DMA 访问 GPU 内存。
  - 边界：文档指出理论拓扑条件不保证所有 chipset/平台运行良好；GPUDirect 需按目标 GPU、NIC、驱动、固件、内核与应用验证。不能只据网卡或驱动存在推断该路径已被使用。

### 节点内 NUMA 与集群放置

- Kubernetes Topology Manager：<https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/>
  - 支持：kubelet 内部 Topology Manager 使用资源提供者的 hint 协调本节点 CPU/设备 NUMA affinity；当前文档列出 scheduler 不具备该 Manager 的同层本地拓扑信息时可能出现 Pod 已被 scheduler 选中、随后节点准入失败的情况。
  - 边界：此功能不负责跨节点 GPU rank、机柜或网络拓扑选择；其他 scheduler 插件或平台调度器可提供额外能力，不能将默认边界推广成所有 K8s 集群的能力上限。

### Rack-scale 与隔离实例

- NVIDIA Vera Rubin NVL72 System Hardware：<https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware>
  - 支持：该参考架构描述 72 个 GPU、18 个 compute trays 与 rack-scale NVLink 域，并将 rack 内 scale-up、rack 间 scale-out 和 scale-in/管理路径分别说明。
  - 边界：NVIDIA Vera Rubin 当前参考架构的产品实例，不是通用机柜规模或所有软件栈都可使用的统一设备池。
- NVIDIA Mission Control NVLink Partition Management：<https://docs.nvidia.com/mission-control/docs/systems-administration-guide/latest/nvlink-partition-management.html>
  - 支持：特定 NVLink rack-scale 域可划分 hardware isolation domains，partition 不跨 NVLink domain。
  - 边界：官方说明该 partition 只处理 NVLink 隔离，不自动隔离其他网络或存储；属于特定 NVLink/NVSwitch 管理栈。
- NVIDIA DSX Data Center Architecture：<https://docs.nvidia.com/dsx/ncp/software-reference-guide/data-center-architecture>
  - 支持：该参考设计将 tenant access、secure management、GPU cluster interconnect 和 NVLink scale-up 列为不同网络域，并明确其数据中心假设。
  - 边界：NVIDIA Cloud Partner 硬件/软件参考架构，展示一种分域方法，不规定其他平台必须采用同样的网络平面。

### 生产调度与拓扑实践

- Meta Engineering, RoCE networks for distributed AI training at scale, 2024-08-05：<https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/>
- A. Gangidi et al., RDMA over Ethernet for Distributed AI Training at Meta Scale, ACM SIGCOMM 2024：<https://engineering.fb.com/wp-content/uploads/2024/08/sigcomm24-final246.pdf>
  - 支持：Meta 描述跨 AI Zone 链路按其系统设计过订阅，并用训练服务器的逻辑拓扑辅助 scheduler 推荐 rank assignment、减少跨区流量；论文记录其特定的旧路径固定方案在部分作业资源碎片化时，特定 RTSW 上联出现不均衡和拥塞，训练性能下降超过 30%。
  - 边界：这些拓扑、流量工程、旧方案与性能数字都属于 Meta 的集群和测试条件；不能外推为所有碎片放置都造成同等退化，也不能将其调度算法/网络设计当作通用最优方案。


### Megatron Core 并行策略术语

- 当前 Parallelism Strategies Guide：<https://docs.nvidia.com/megatron/parallelism-guide>
  - 支持：Megatron Core 将 TP 说明为切分模型层、标准 DP/DDP 说明为复制模型并切分 batch、EP 说明为把 MoE 专家分布到 GPU；这些并行维度可以组合。
  - 边界：这是 Megatron Core 当前文档及框架术语，不意味着所有框架采用完全相同的 rank group 或通信实现；DP/FSDP 等状态分片变体必须按具体配置辨认，也不能仅凭并行标签推断通信量和放置最优解。
