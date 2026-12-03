# 第 8 章 网络基础：InfiniBand、RoCE、以太网和集合通信

## 章节契约

本章回答：分布式大模型任务的数据怎样经过主机、NIC 和集群网络；InfiniBand、RoCE 与 Ethernet 的差别应如何按工作负载和运维条件判断；集合通信怎样形成训练作业的通信关键路径；如何分层定位慢通信。核心是分清链路、RDMA、GPU Direct 路径、fabric 与 collective library 的职责，并用应用实测验证假设。

读完后，读者应能：

1. 区分带宽、时延、时延尾部、拥塞和有效 collective 时间，解释它们如何影响同步并行作业。
2. 说明 RDMA 和 GPUDirect RDMA 的数据路径与同步前提，不把它们解释为“CPU 完全不参与”或“自动零拷贝”。
3. 对比 InfiniBand fabric、RoCE 和 Ethernet 的部署特征，按通信需求、可用设备、网络配置和运维能力做条件化选择。
4. 描述 AllReduce、AllGather、ReduceScatter、Broadcast 的输入输出语义及其在数据并行、分片训练和张量并行中的作用。
5. 解释 Ring、Tree、分层或其他 collective 算法的基本差别，同时认识到 NCCL 会按拓扑、消息、设备和版本选择实现。
6. 从应用关键路径开始，结合 NCCL 测试、NIC/fabric 计数器、GPU-NIC 路径和训练 trace 定位通信瓶颈。

不在本章详细展开：GPU 内部互联和单机拓扑（第4、7章），集群拓扑感知放置（第7章），训练任务容错（第22章），存储和 checkpoint 流程（第9、10章），NCCL 所有环境变量与厂商交换机配置细节。具体参数和值应查对应 NIC、交换机、驱动和 NCCL 版本文档。

## 8.0 范围、证据与层次

用一条训练通信路径导入：collective 调用由运行时和通信库编排，经 GPU/主机内路径、NIC 和 fabric，到达其他 rank；同步点把最慢 rank 的延迟暴露给全组。定义本章四个层次：网络链路/fabric、主机与 GPU 的数据路径、集合通信语义、应用关键路径。引用 NCCL 当前 collective 与诊断文档、GPUDirect RDMA、RoCE 配置示例和 IBTA 概览；研究边界见 [book23-network-collectives-2026-12-01.md](../../../research/book23-network-collectives-2026-12-01.md)。

## 8.1 为什么网络会成为关键路径

通过一个有多 rank 同步的训练步说明：通信时间只有在与计算重叠时才可能部分隐藏；同步边界仍受最慢 rank、队列和通信进度影响。区分网络链路忙、collective 慢和整个训练步慢。避免把一项网络计数器直接等同于模型吞吐提升。

## 8.2 带宽、时延和拥塞

解释链路速率与实际 payload 吞吐量的区别、Gb/s 与 GB/s 单位差异、消息大小和通信模式对表现的影响。说明平均时延不足以描述尾部阻塞；拥塞、重传/重试、队列积压、链路降速、NIC/PCIe/GPU 侧瓶颈都会影响 collective。只用概念关系解释“消息与启动开销”和“数据传输时间”，不将某个简化公式包装为真实 NCCL 预测器。

## 8.3 RDMA 和 GPU Direct RDMA

说明 RDMA NIC 如何在注册内存和队列语义下执行数据移动，CPU 仍承担初始化、提交、进度管理或同步等工作。把 GPUDirect RDMA 单独解释为 NIC 与受支持 GPU 内存之间的路径能力；它依赖平台/驱动/PCIe 映射和正确的同步可见性，不代表任何程序都会自动采用该路径，也不消除通信库和 CPU 控制职责。

## 8.4 InfiniBand fabric

说明 InfiniBand 是完整 fabric 体系，端口、交换网络和 Subnet Manager 初始化/维护子网；从当前 NCCL 诊断角度介绍链路状态、速率、SM、端口错误计数器与低层测试。用带宽、时延、规模、兼容性、成本和团队运维经验描述评估维度，不写“必然最好”。

## 8.5 RoCE：在 Ethernet 上承载 RDMA

区分 RoCEv1 链路层范围与 RoCEv2 基于 UDP/IP 的可路由特性。用当前 NVIDIA Cumulus 文档说明特定产品部署同时有 lossless PFC/ECN 和 lossy/ECN 配置模式；据此提醒 PFC、ECN、CNP、队列策略、流控和拥塞控制必须匹配网络与端系统实现。禁止写成所有 RoCE 部署均必须采用同一套“无损”配置。给出用 NIC/交换机计数器和应用 tail latency 联合排查的方向。

## 8.6 Ethernet、RoCE 与 InfiniBand 如何比较

先区分普通 Ethernet IP 通信、Ethernet 上的 RoCE RDMA、InfiniBand fabric。以带宽/时延目标、collective 形状、网络规模、设备和软件兼容性、共享流量、可观测性、运维能力、成本与供应为决策维度。说明以太网并不因名字而自动不适用于大规模任务；是否足够取决于实现、fabric、应用和 SLO。用表格列出方案特征与需验证项，不给绝对等级。

## 8.7 集合通信的语义

用小型 rank 示意数据流而非绝对性能数字解释：

- AllReduce：跨 rank 归约，所有 rank 得到相同结果。
- AllGather：收集各 rank 的分片并让每 rank 得到按 rank 排列的完整结果。
- ReduceScatter：先按元素归约，再将结果分片交给各 rank。
- Broadcast：root rank 的数据分发给所有 rank。

注明 rank 不是物理 GPU 编号；所有参与 rank 必须以兼容的顺序和参数调用 collective，否则可挂起或产生错误。指出 ReduceScatter + AllGather 在数学语义上可组成 AllReduce，实际实现与性能仍由库和拓扑决定。

## 8.8 Ring、Tree 与拓扑感知实现

通过概念解释 Ring 的流水和多步转发特征、Tree 的分支与阶段特征，以及分层/硬件卸载等实现可怎样利用拓扑。避免将算法简化成恒定优缺点或固定胜负；当前 NCCL 文档公开 Ring、Tree、CollNet、NVLS、PAT 等版本相关算法选项，默认会按可用拓扑和架构选择。强调消息尺寸、rank 数、网络拓扑、库版本和配置影响选择，调参须结合基线与实测。

## 8.9 并行策略怎样产生不同通信

将数据并行梯度同步与 AllReduce 联系；将 FSDP/ZeRO 一类参数分片的梯度/参数通信与 ReduceScatter、AllGather 联系；将 Tensor Parallel 的层内高频 collective 联系；说明 Pipeline Parallel 也有阶段间点对点传输，Expert Parallel 常涉及 token dispatch/combine。强调不同通信组频率和流量形状不同，不用一种带宽指标概括所有任务。

## 8.10 通信优化的顺序

采用“确认目标和版本—找应用关键路径—检查 rank 放置和 GPU-NIC/PCIe 路径—跑针对性 collective 基准—核对 NIC/fabric 计数器—一次只改可验证项—复测任务质量与端到端性能”的流程。提及计算/通信重叠、消息分组、通信域和并行策略调整，但每项都要由 profiler/trace 和目标工作负载支持。避免推荐脱离环境的 NCCL 环境变量硬编码。

## 8.11 从慢 rank 向下排查

给出分层定位步骤：确认训练步/请求端到端变慢及受影响 rank；用 profiler/NCCL 日志定位 collective 和等待时间；检查 GPU-NIC 亲和、PCIe/GDR 和 rank 映射；以 nccl-tests 或低层 RDMA/IB 工具隔离通信路径；按网络类型检查 IB SM/端口错误，或 Ethernet 的丢包、PFC、ECN、CNP、队列和拥塞；结合链路速率、重试计数和 latency tail 收敛根因。说明微基准正常不能证明应用正常，微基准异常也不自动指向交换网络。

## 8.12 案例：AllReduce 延迟抖动

构造不带虚构数值的流程案例：多节点训练步时长波动，同时观察 rank wait、collective 分位表现、网卡计数器和机内 GPU-NIC 路径；通过分层测试判断瓶颈属于任务负载、放置、GPU/PCIe、fabric 拥塞还是 collective 配置。输出证据、可证伪的假设与下一步测试，不预设唯一根因。

## 8.13 面试回答、常见误区与练习

用“任务通信形状—候选网络—关键性能维度—放置与验证—运维/成本权衡”组织回答。纠正“RDMA 绕过一切 CPU/内核”“GPUDirect RDMA 自动零拷贝”“RoCE 一律需要全网无损”“普通 Ethernet 天生不能扩展”“Ring 总比 Tree 快”“NCCL 测试等于训练吞吐”等说法。练习包括说明集合操作数据布局、为网络选型列验证项、设计慢 rank 排查树和判断哪些数据可以支持瓶颈结论。

## 8.14 本章小结

收束：网络性能由端到端数据路径与通信语义共同决定；RoCE/Ethernet/InfiniBand 的选择要落在具体 fabric、应用和运维条件；collective 算法由库按实现与拓扑选择；诊断从应用关键路径向下分层并以真实工作负载复核。衔接第9章存储路径。

## 证据与教学边界

NCCL 文档用于描述 NCCL 的 collective 语义、当前算法选项和诊断方法；GPUDirect RDMA 文档用于说明 NVIDIA GPU 内存路径与同步边界；IBTA 用于 InfiniBand 行业标准概述；Cumulus RoCE 文档展示具体版本/设备配置模式。不得把这些实现特例提升为所有供应商、版本和集群的普遍承诺。章节不指定通用网络阈值或未经测量的性能收益。
