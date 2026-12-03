# 第 7 章 GPU 集群架构：单机多卡、多机多卡和机柜级互联

GPU 集群不是一组可以任意互换的加速卡。GPU 与 GPU、CPU、网卡、存储、交换网络和物理机柜之间有不同的连接路径。任务能否顺利扩展，取决于任务所需的通信组、数据路径和隔离边界是否能映射到实际拓扑。

本章从拓扑层次和资源放置角度分析集群：如何读取设备连接关系，怎样为通信密集的工作负载选择 GPU 组，如何区分节点内 NUMA 对齐与跨节点调度，以及如何逐层验证预期路径。网络协议、集合通信和存储实现将在后续章节展开。

## 7.0 范围与资料依据

当前 [NVIDIA SMI 文档](https://docs.nvidia.com/deploy/nvidia-smi/index.html)与 [DCGM 拓扑文档](https://docs.nvidia.com/datacenter/dcgm/latest/learn/core-services/topology-and-links.html)提供 GPU、CPU/NUMA、NIC、PCIe、NVLink 和 NVMe 的拓扑视图。[NCCL 文档](https://docs.nvidia.com/deeplearning/nccl/)说明 collective 通信库会依据拓扑选择通信路径；[GPUDirect RDMA 文档](https://docs.nvidia.com/cuda/gpudirect-rdma/)说明 GPU 内存与第三方设备之间的直接访问依赖具体硬件和同步条件。

当前 NVIDIA 参考架构包含跨多个计算托盘构建的 rack-scale NVLink 域；[Vera Rubin NVL72 示例](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware)只用于展示一种当前产品形态，不代表通用机柜规格。Kubernetes [Topology Manager 文档](https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/)则展示了节点内 CPU/设备 NUMA 对齐与集群 scheduler 的职责边界。对应来源、适用范围和验证边界见[研究记录](../../research/book23-gpu-cluster-topology-2026-12-01.md)。

## 7.1 集群架构不等于 GPU 数量

假设两个作业都申请相同数量的 GPU：一个作业拿到同一高速互联域中的设备，另一个作业拿到分散在不同 PCIe 路径和网络位置的设备。它们的卡数相同，但对通信密集工作负载而言，通信路径并不相同。

总 GPU 数和总 HBM 容量不能说明一组设备是否能组成某个并行任务所需的资源形状。平台还要知道：

- 哪些 GPU 能直接进行 peer-to-peer 访问，路径经过哪些桥接器、CPU 或互联。
- GPU、CPU 核心和主机内存之间的 NUMA 亲和性。
- GPU 到 NIC、NVMe 和存储网络的相对位置。
- 节点间、机柜内和机柜间使用什么互联域，设备间路径是否共享链路。
- 一个作业要求的 GPU 数量、并行组形状、故障容忍和期限。

因此，资源调度的目标不是只“找够卡”，而是满足任务对资源数量和路径的共同要求。拓扑亲和性越严格，候选资源越少，队列等待和碎片风险也可能增加。

## 7.2 从设备到机柜的拓扑层次

| 层次 | 要描述的路径或边界 | 对作业放置的影响 |
| --- | --- | --- |
| GPU 到 GPU | PCIe switch/root complex、P2P 可达性、NVLink/NVSwitch 等 | 决定设备间数据经过什么路径，不直接代表测得的吞吐 |
| GPU 到 CPU/NUMA | CPU 核心与主机内存亲和性、NUMA 距离 | 影响数据加载、CPU launch 和主机内存访问 |
| GPU 到 NIC | PCIe/NUMA 路径、网卡与端口映射、RDMA 能力 | 影响设备数据进入网络的路径和可用通信方式 |
| GPU 到本地存储 | NVMe 与 PCIe 路径、主机内存与缓存关系 | 影响数据或 checkpoint 的设备距离与 I/O 路径 |
| 节点到节点 | NIC、网络端口、交换机和多 rail 连接 | 决定 scale-out 路径、汇聚和潜在竞争 |
| 机柜或系统互联域 | rack-scale scale-up、scale-out fabric 和硬件隔离域 | 影响大规模设备组的可见范围、共享和故障边界 |
| 管理与物理设施 | 管理网络、存储入口、供电、冷却、维护区域 | 影响运维可达性、容量和共同故障风险 |

这些层次不能互相替代。硬件拓扑描述设备之间的物理或逻辑连接；资源亲和性描述分配偏好；调度器决定工作负载的位置；测量结果才说明某条路径在特定负载下实际表现如何。

## 7.3 单机多卡：PCIe、NUMA 与直接互联

单机多卡系统可能通过 PCIe switch、CPU host bridge、NUMA interconnect、GPU peer-to-peer、NVLink 或 NVSwitch 建立设备间路径。不同系统的路径组合不一样；即使 GPU 数量和型号相同，主板、CPU socket、PCIe 布局和固件配置也会改变拓扑。

读取拓扑时先看每一对 GPU 的连接类别，再看 CPU/NUMA affinity 和 P2P 能力。路径穿过多个桥、跨 CPU socket，或无法直接 P2P 时，设备通信可能使用不同路径或软件策略。是否产生明显性能差异，要结合任务通信量和实测判断。

PCIe 与 NVLink 是互联路径的类型，不是应用性能数字。支持 NVLink 的机器也可能有链路未启用、路径不均匀或任务未使用预期 P2P 的情况。应检查实际设备与软件配置，而不是根据服务器标签推断所有 GPU 对具有相同特性。

## 7.4 GPU、CPU、NIC 和本地存储的亲和性

数据准备、CPU launch、网络通信和本地 I/O 都会经过主机系统。若进程绑定的 CPU 与 GPU 分属不同 NUMA 区域，或 GPU 到 NIC 的路径经过较远的 host bridge，性能敏感任务需要验证这种额外路径是否进入关键时间。

GPUDirect RDMA 可让支持的平台在 GPU 与 peer device 之间建立直接数据路径，但其可用性与 PCIe 拓扑、设备内存映射、驱动和系统配置有关；还需要遵守 CUDA 与第三方 DMA 操作之间的同步语义。[GPUDirect RDMA 文档](https://docs.nvidia.com/cuda/gpudirect-rdma/) 仅看到 RDMA 网卡或成功加载驱动，不能证明目标工作负载已通过预期 GPU-NIC 路径传输。

本地 NVMe、共享文件系统和对象存储有不同访问方式，具体存储性能与生命周期管理放在存储章节讨论。本章只关心设备拓扑能否说明 GPU、主机、NIC 和本地 NVMe 的关系，以及运行测量能否识别数据或 checkpoint 路径是否成为瓶颈。

## 7.5 多机多卡：scale-out 路径与通信组

多机多卡通常在每台服务器内连接多个 GPU，再通过 NIC 和交换网络把多个节点组成更大的计算域。节点内 scale-up 和节点间 scale-out 是两种不同边界；任务扩展时可能同时使用两者。

并行组的通信频率和数据量会影响放置优先级。例如，某些 tensor-parallel 实现需要在模型层之间频繁交换数据，因此往往从节点内或更紧密的高速域开始评估；数据并行同步则可能跨节点扩展。这个经验不能当作硬规则：实际通信模式取决于框架、模型、并行配置和硬件路径，必须用目标应用的 trace 和通信测试验证。[Megatron-LM](https://arxiv.org/abs/2104.04473)展示了并行方式、microbatch、节点配置与通信对训练性能的共同影响。

部署侧要记录每个通信组包含哪些 rank、组内 GPU 属于哪些节点、使用哪些 NIC/rail，以及跨机柜路径是否与其他作业共享。只要总卡数足够但通信组被随机拆散，通信量较大的任务可能出现更长等待；相反，强制所有设备都局部放置也可能造成队列拥堵和资源碎片。

InfiniBand、RoCE、以太网队列、拥塞控制与集合通信算法属于下一章网络与通信主题。本章只追踪路径层次和放置条件。

## 7.6 Rack-scale scale-up 域

机柜既是物理和运维单位，也可能成为一部分系统的 scale-up 互联范围。当前 NVIDIA Vera Rubin 参考架构描述了由 NVLink 6 连接的 72-GPU rack-scale 加速器，GPU 跨越多个计算托盘；这说明单个高速互联域不一定止于一台服务器。[NVIDIA Vera Rubin NVL72 System Hardware](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware)

这类系统仍有 scale-out fabric、管理网络和存储网络等不同路径。NVLink scale-up 解决特定 GPU 域内的通信连接，不等于机柜外网络具有同样的带宽、时延或隔离语义。更换产品代际、节点形式、机柜互联和软件栈时，scale-up 域的边界也可能改变。

机柜不一定等于故障域或租户隔离域。NVIDIA Mission Control 文档说明，特定 rack-scale NVLink 系统可划分硬件隔离域，并受 NVLink domain 边界约束；这是产品管理栈的能力示例，不能推广到所有 GPU 机柜。[NVLink Partition Management](https://docs.nvidia.com/mission-control/docs/systems-administration-guide/latest/nvlink-partition-management.html)

## 7.7 数据、存储、管理和物理设施路径

GPU 数据通信、存储访问和设备管理不一定经过同一网络或同一组 NIC。NVIDIA 的当前数据中心参考架构把租户访问、管理网络、GPU cluster interconnect 和机柜内 NVLink scale-up 分开描述；这说明一个集群中可以同时存在不同职责的网络域，但不是所有平台都必须照用该划分。[NVIDIA DSX Data Center Architecture](https://docs.nvidia.com/dsx/ncp/software-reference-guide/data-center-architecture)

设计机柜和集群容量时，还要确认供电、冷却、线缆路径、交换机维护空间和故障隔离区域是否能支撑计划中的设备密度。它们不属于 GPU 拓扑矩阵，却会限制实际可用的节点数量和故障恢复方式。具体数据中心电力、散热方案和存储设计应由相应基础设施章节继续展开。

## 7.8 故障域、租户隔离与架构取舍

故障可能发生在 GPU/互联链路、主机、NIC、交换机、机柜、共享存储、供电或冷却区域。每个作业都应说明哪些故障可以通过重试、检查点或副本恢复，哪些设备必须同时可用，以及一次故障影响多少 rank。

放置会在通信局部性和故障分散之间取舍：

- 把强通信组放在较近的高速域中，可能减少通信路径距离，但也会让更多 rank 共享同一节点、交换域或机柜的故障风险。
- 把作业分散到多个故障域中，可能降低部分单点故障影响，却会增加路径长度、跨域通信和调度复杂度。
- 租户隔离可通过资源独占、网络策略、硬件 partition 或软件调度实现；隔离粒度、可抢占性和互联共享方式要单独描述。

调度器应把故障域和隔离域当作任务约束，而不是假设 rack 天然就是一个完整故障边界。故障域模型需要与实际交换机、电源、冷却、NVLink domain、存储和管理平面一致。

## 7.9 拓扑感知调度：节点内与集群级分工

拓扑感知放置至少有两层：

1. **集群级选择：**为一个分布式作业选择满足节点数、GPU 组、NIC/网络、机柜位置、隔离与故障条件的机器。
2. **节点内对齐：**在一台多 socket 机器上协调 CPU、内存和设备的 NUMA 亲和性，并决定设备组如何绑定到进程。

Kubernetes Topology Manager 在 kubelet 侧协调 CPU 和设备管理器提供的 NUMA hints，用于节点内资源对齐。Kubernetes 文档也指出，集群 scheduler 默认不一定 topology-aware：Pod 可能先被调度到节点，再因本地拓扑无法满足而失败。[Kubernetes Topology Manager](https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/)

集群级 scheduler 还需知道任务并行组形状、节点/机柜拓扑、可用 NIC、资源占用与故障策略。对必须同时启动多个 worker 的任务，gang 或预留机制可减少部分 rank 已启动而其他 rank 长期等待的问题；其代价可能是队列等待增长、可调度碎片增加和资源利用变化。应按任务的启动和恢复需求选择。

拓扑策略可区分硬约束和偏好：例如“同一高速域内”可能是硬约束，“优先同一机柜但可跨机柜”可能是偏好。硬约束提高路径确定性，也会减少可调度候选；偏好允许平台在局部性、等待时间、故障域和整体吞吐之间权衡。

## 7.10 拓扑库存、容量和资源池

GPU 容量规划应按资源形状统计，而不只记录可用 GPU 总数。一个可调度资源视图可以记录：

- 各节点的 GPU 数量、GPU-GPU 路径类别、P2P 可达性和 NUMA affinity。
- GPU 到 NIC/rail、NVMe 和网络域的映射，以及设备/链路健康状态。
- 节点、机柜、交换域和硬件隔离域内可组成的 GPU 组。
- 不同并行组规模的排队时间、放置失败、拓扑碎片和任务恢复需求。
- 维护和故障时的容量余量、供电/冷却限制及存储访问边界。

两个集群即使 GPU 总数相同，可供某个通信组使用的资源也可能不同。总显存相加不意味着显存变成单一共享空间；模型要跨 GPU 分片时仍需框架支持和通信。

资源池可以按拓扑类别、工作负载期限、通信形状或隔离要求划分；不必默认训练与推理都要拥有完全分离的物理机柜。是否分池要结合干扰、SLO、资源碎片、故障策略和成本测量。

## 7.11 从拓扑盘点到应用性能的分层验证

验证拓扑主张时，要把“路径是什么”“链路是否可用”“路径有多快”“应用是否受益”分开确认。

| 验证层 | 方法与证据 | 不能单独证明什么 |
| --- | --- | --- |
| 硬件关系 | NVIDIA SMI 或 DCGM 查看 GPU-GPU、GPU-NIC、CPU/NUMA 和 NVMe 关系 | 当前负载下的有效带宽或应用是否使用该路径 |
| affinity 与功能 | 检查 CPU 绑定、P2P 能力、GPUDirect 支持路径和相关系统配置 | 训练框架已把进程放在理想资源上 |
| collective 微基准 | 用 NCCL Tests 分别测量机内与跨机通信，并保留 rank/节点分组 | 目标模型可以获得相同比例的端到端加速 |
| 实际应用 | 查看训练/推理的 rank 映射、通信 span、关键路径、数据与 checkpoint 事件 | 仅凭一次配置结果得出所有 workload 的通用结论 |

当前 NVIDIA SMI 可展示 GPU、NIC、CPU/NUMA 和 NVMe 拓扑矩阵；DCGM 的 topo 查询可报告路径和亲和性，但不会替代带宽测量或自动绑定进程。[NVIDIA SMI Topology](https://docs.nvidia.com/deploy/nvidia-smi/index.html) [DCGM Topology](https://docs.nvidia.com/datacenter/dcgm/latest/reference/command-line-reference/dcgmi/dcgmi-topo.html)

例如，先盘点一台服务器可用的 GPU、NIC 与 CPU 路径，再选择相同 rank 布局做 P2P/NCCL 测试；随后运行真实模型，检查通信 span 是否在关键路径上。若拓扑工具显示有直连，但应用仍走到其他 NIC 或发生 CPU staging，应继续检查容器设备可见性、进程 affinity、框架配置和运行期日志。

NCCL 有拓扑感知 collective，也提供 topology dump 和相关故障诊断；NVIDIA 的 [nccl-tests](https://github.com/NVIDIA/nccl-tests) 用于检查 collective 正确性与性能。二者的证据仍属于库和微基准层；平台需要再结合目标应用 trace 评估整体性能。[NCCL Troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html)

## 7.12 架构案例：通信组与故障边界的放置

设想一个多机训练任务：每台机器内有多个 GPU，模型配置包含机内高频通信组、跨节点同步和 checkpoint 写入。调度器若只看到 GPU 数量，会无法判断候选资源是否满足该作业的通信布局。

设计与验证可以按以下步骤进行：

1. 从训练配置和框架 trace 中标出每类并行组的 rank、消息频率和同步关系。
2. 读取节点内 GPU、CPU/NUMA、NIC 和 NVLink/PCIe 拓扑，确认哪些设备能组成任务需要的组。
3. 将更频繁的通信组优先映射到实测路径合适的域，再为跨节点组选择网络路径；如果需要跨机柜，比较其排队和通信暴露时间。
4. 检查 checkpoint 和数据流是否与训练通信共享 NIC、存储或节点资源，并标明它们是同步还是异步阶段。
5. 运行分层通信测试和训练任务，比较端到端 step wall time、rank skew、关键路径通信与恢复表现。
6. 记录在局部放置、跨节点放置和故障域分散之间所做的取舍，以及什么观测结果会触发重新分配。

如果当前资源无法同时满足局部通信和故障分散要求，应把这个限制呈现给调度或容量规划，而不是用一个未验证的集群总带宽数掩盖它。

## 7.13 面试回答、常见误区与练习

被问到“如何设计大模型 GPU 集群”时，可以先说明任务并行形状和可靠性要求，然后描述单机、节点间、rack-scale 的路径层次；接着解释资源如何分配到通信组、怎样处理 NUMA/NIC 与故障域；最后列出从拓扑 inventory 到 collective benchmark、再到真实任务 trace 的验证链路。

### 常见误区

1. **GPU 数量够就能启动并获得预期性能。** 资源总量不能证明并行组具有所需的连接路径。
2. **所有同型号的多卡服务器拓扑相同。** PCIe、NUMA、P2P、NVLink 和 NIC 布局需要按机器读取和验证。
3. **Tensor Parallel 永远必须同机。** 高频通信通常值得优先局部放置，但系统可以存在跨节点或 rack-scale 的高速互联域；应按实际路径和工作负载测量。
4. **一台机柜必然是一个故障域和隔离域。** 机柜内可能有不同电源、交换机、互联域和硬件 partition，必须按实际架构建模。
5. **NCCL 会自动替平台选择全部最佳资源。** NCCL 可探测通信拓扑并选择实现路径；它不能替代上层 scheduler 的节点、机柜和租户放置。
6. **拓扑矩阵上的路径类别就是应用实测带宽。** 矩阵显示关系，性能仍需微基准和真实应用验证。

### 面试题

**问题一：总 GPU 数相同，为什么两个集群对一个作业的可用容量可能不同？**

因为 GPU 之间的连接关系、可组成的并行组、NIC/NUMA 亲和性、故障域与当前占用可能不同。容量应按满足任务资源形状的可放置 GPU 组统计，并用目标任务验证。

**问题二：怎样决定是否把通信组放在同一台机器或同一机柜？**

先看实际通信模式和请求/训练的关键路径，再检查对应 scale-up 或 scale-out 路径及竞争情况。用同一 rank 方案做微基准和应用测量，同时衡量等待、碎片与故障域代价。

**问题三：GPU-NIC 拓扑图能证明 GPUDirect RDMA 已生效吗？**

不能。拓扑图显示设备路径与亲和性；还需确认硬件、驱动、系统配置和应用支持条件，再用 GPU 内存传输测试与运行期通信 trace 验证。

**问题四：Kubernetes 的 Topology Manager 解决了什么，没解决什么？**

它帮助节点内 CPU、内存与设备资源做 NUMA alignment；多节点或机柜级 GPU 组选择仍需要集群级调度能力。Pod 被选到节点与节点内亲和性不匹配时，两层会表现出不同故障。

### 练习

1. 查看一个多 GPU 节点的 GPU-GPU、GPU-NIC、NUMA 和 NVMe 拓扑视图，标出两条不同路径，并写出这些信息不能直接证明的性能事实。
2. 为一个包含机内通信组和跨节点同步的训练任务设计 rank 放置方案；说明需要的拓扑输入、验证测试和故障域取舍。
3. 假设 NCCL 微基准正常但应用扩展效率下降，设计排查顺序，至少覆盖进程放置、数据/checkpoint、rank skew、通信关键路径和共享链路。
4. 比较硬约束的拓扑调度与软偏好调度，说明它们对路径确定性、队列等待、资源碎片和恢复能力的影响。

## 7.14 本章小结

1. 集群容量不只是 GPU 和 HBM 总数，还包括可组成的通信组、设备路径和故障边界。
2. PCIe、NUMA、GPU-NIC、NVLink/NVSwitch、节点网络和 rack-scale domain 属于不同拓扑层次。
3. 拓扑工具给出连接关系和亲和性，不直接给出有效带宽或应用性能。
4. 通信组放置要权衡路径局部性、资源可用性、队列碎片和故障隔离。
5. 集群级 scheduler、节点内 Topology Manager、NCCL 和应用各自负责不同层次。
6. 验证应从设备 inventory 开始，经链路检查和 collective 测试，再到实际训练/推理 trace。

下一章深入网络基础：InfiniBand、RoCE、以太网和集合通信。
