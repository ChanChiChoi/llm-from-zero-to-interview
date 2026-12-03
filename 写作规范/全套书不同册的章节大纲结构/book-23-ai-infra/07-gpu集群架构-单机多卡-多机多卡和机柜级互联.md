# 第 7 章 GPU 集群架构：单机多卡、多机多卡和机柜级互联

## 章节契约

本章回答：GPU、CPU/NUMA、NIC、NVMe、节点、交换网络、机柜和管理域之间有哪些路径与边界？平台如何把这些信息映射为分布式作业的设备放置、隔离和容量选择，并验证任务实际走了预期路径？核心是区分拓扑图、资源亲和性、链路健康、通信基准与应用端到端性能，不将其中任一层当作其他层的替代。

读完后，读者应能：

1. 解释 GPU-GPU scale-up、节点间 scale-out、GPU-CPU/NUMA/NIC/存储路径之间的差别。
2. 阅读 nvidia-smi/DCGM 等工具的拓扑与亲和性输出，并说明这些输出能证明和不能证明什么。
3. 根据训练通信组、推理并行方式、数据/存储路径和故障边界提出条件化放置方案。
4. 区分调度器跨节点/机柜选择与 kubelet/设备插件在节点内的 NUMA 对齐职责。
5. 用拓扑盘点、链路诊断、NCCL 微基准和实际任务 trace 分层验证架构假设。
6. 将有效拓扑资源量与卡数区分开，讨论通信局部性、可调度容量、故障域、功耗/冷却和资源碎片的取舍。

不在本章详细展开：InfiniBand/RoCE/以太网协议与集合通信算法（第8章），HBM/PCIe/NVLink带宽细节（第4章），存储实现与 checkpoint 生命周期（后续章节），Kubernetes GPU 插件与具体调度器配置。rack-scale 产品数字只作为带版本的例子，不作为通用标准。

## 7.0 范围与资料依据

说明 topology 与 placement 的研究边界。引用当前 NVIDIA SMI、DCGM、NCCL、GPUDirect RDMA、Kubernetes Topology Manager、NCCL Tests 和一项当前 rack-scale 参考架构，并逐一限定它们属于何种工具/实现。研究证据见 [book23-gpu-cluster-topology-2026-12-01.md](../../../research/book23-gpu-cluster-topology-2026-12-01.md)。

## 7.1 集群架构不等于 GPU 数量

用 GPU 数量够但路径/NUMA/NIC/交换域不合适的案例引入问题。解释总 GPU、总显存不能保证一个作业可用；任务还需要特定并行组可达路径、内存与故障边界。

## 7.2 从设备到机柜的拓扑层次

以层次表说明 GPU-GPU、GPU-CPU/NUMA、GPU-NIC、GPU-NVMe、节点网络、机柜级 scale-up/scale-out、管理与存储网络、供电/冷却/故障域各自包含什么信息。区分物理连线、逻辑 fabric、资源 affinity 与隔离域。

## 7.3 单机多卡：PCIe、NUMA 与直接互联

说明单机 GPU 数量之外需要知道 PCIe switch/root complex、CPU socket/NUMA、P2P 可达性、NVLink/NVSwitch 链路。PCIe 和 NVLink 是路径类型，不直接等同实测吞吐；设备特性由机器实际拓扑决定。

## 7.4 GPU、CPU、NIC 和本地存储的亲和性

描述 host thread/data loader 与 GPU 的 NUMA 距离、GPU-NIC 路径、NVMe 位置。说明 GPUDirect RDMA 是有平台支持和同步前提的直接访问路径，并非只要安装 RDMA 就必然使用。使用 nvidia-smi/DCGM 拓扑工具做盘点，但再以链路/应用测试验证。

## 7.5 多机多卡：scale-out 路径与通信组

用高层视角介绍节点 NIC/rail、交换机与 uplink 汇聚如何构成 scale-out 路径。说明 TP、DP、PP、EP 等通信组的频率/数据量差异会影响节点放置；强通信局部性是优化目标之一，但跨节点、跨机柜部署需和总带宽、资源可用性、故障容忍一起权衡。协议/拥塞控制细节留给第8章。

## 7.6 Rack-scale scale-up 域

说明 rack 不只是机箱的集合：当前系统可能通过额外交换托盘/互联将多个 compute tray 纳入一个 rack-scale scale-up domain，同时仍有独立 scale-out 与管理网络。引用 NVIDIA Vera Rubin 72-GPU rack-scale 参考架构仅作当年产品例子，并明确规格快速变化、其他厂商边界不同。

## 7.7 数据、存储、管理和物理设施路径

简述训练数据、checkpoint、管理面和 GPU interconnect 对应不同数据路径；使用 NVIDIA DSX 网络平面拆分作为产品架构实例而非规范。将容量规划中的电力、冷却、布线、维护和存储连通性纳入约束，不重复讲存储层或网络协议。

## 7.8 故障域、租户隔离与架构取舍

区分 GPU/链路、主机、机柜交换、NVLink domain、网络交换域、存储服务与供电/冷却故障。局部放置可减少通信开销，跨域放置可降低部分共同故障风险，二者需要依据工作负载和恢复策略权衡。用 NVLink partitioning 举例说明硬件 isolation domain 可能细于 rack，但注明是产品特定能力。

## 7.9 拓扑感知调度：节点内与集群级分工

说明上层 scheduler 要找到符合并行组通信形状的多个节点/设备；节点内 kubelet/device manager 可再做 CPU/device NUMA alignment。以 Kubernetes Topology Manager 说明 node-local alignment 的边界，以及其文档指出默认集群 scheduler 可能不做同等级的全局拓扑放置。补充 gang/resource reservation 的可行性与队列/碎片代价。

## 7.10 拓扑库存、容量和资源池

定义可用于容量判断的描述：每种互联域内可分配的 GPU 组、节点/rack/rail 可用状态、并行组需求、故障预留、内存、NIC affinity、存储和电力冷却。区别卡数、可连通资源和实际能按约束放置的容量。资源池按 topology class/作业目标区分，避免把“训练/推理必须物理隔离”写成硬规则。

## 7.11 从拓扑盘点到应用性能的分层验证

给出可操作流程：读取硬件拓扑与 affinity；检查链路/P2P/GPUDirect 状态；运行按机内或跨机分组的 NCCL Tests；在目标应用中查看通信 trace、rank 放置和关键路径；保存 driver/CUDA/NCCL、节点位置和 workload 条件。说明拓扑映射不等于带宽测试，微基准不等于应用性能，NCCL 探测不等于 scheduler 放置。

## 7.12 架构案例：通信组与故障边界的放置

提供一个不含虚构生产带宽的案例：分布式训练 job 有机内高频通信组、跨节点同步和 checkpoint 流量。要求读者先描述每组路径，再提出候选 placement，验证每 rank 通信与数据路径，并说明故障域/资源碎片的代价。结论依实测和任务期限而定。

## 7.13 面试回答、常见误区与练习

回答框架包括：负载并行形状、拓扑 inventory、scale-up/out 边界、放置与隔离策略、分层测试和容量/故障余量。纠正“卡数够即可”“所有 8 卡机器相同”“TP 一律同机”“一台 rack 就是一个故障域”“NCCL 自动调优会替代 scheduler”等说法。练习包括读拓扑输出、配置多节点放置、分层定位低扩展效率和比较 locality/故障风险。

## 7.14 本章小结

收束：拓扑描述路径，不等于性能；总 GPU/HBM 不等于作业可用容量；放置要匹配通信组、NUMA/NIC、故障边界和任务目标；验证依次从 inventory、链路测试到 NCCL 与应用 trace。衔接第8章网络与集合通信。

## 证据与教学边界

硬件拓扑查询语义以当前 NVIDIA SMI/DCGM 文档为据；NCCL 与 GPUDirect 仅描述其实现和诊断方法；Kubernetes 只用于说明节点内 NUMA alignment 与上层 scheduler 的职责边界；Vera Rubin rack-scale 和 NVLink partitions 是当前 NVIDIA 产品例子。详细来源与不可泛化范围见研究记录。
