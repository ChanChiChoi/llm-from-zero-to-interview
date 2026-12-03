# 第 8 章 网络基础：InfiniBand、RoCE、以太网和集合通信

## 8.0 范围、证据与层次

分布式训练不是把 GPU 连接起来就能自动扩展。每个 rank 运行计算并交换数据；当程序到达同步点时，快 rank 可能要等慢 rank，网络路径、设备放置、通信库和任务本身都会影响训练步时间。

因此，排查“通信慢”要先拆开几个层次：

1. **网络与 fabric**：链路、交换网络、拥塞管理和路由。
2. **主机与 GPU 数据路径**：GPU、PCIe、CPU/NUMA、NIC 之间的实际路径。
3. **通信语义与实现**：AllReduce 等操作由什么 rank 参与，通信库选择怎样的算法和传输。
4. **应用关键路径**：通信是否与计算重叠，是否有 rank 落后，最终是否限制训练步或服务 SLO。

本章按这些层次说明 RDMA、InfiniBand、RoCE、Ethernet 和集合通信。具体带宽与配置要以目标机器、驱动、通信库和工作负载的实测为准。

研究证据与版本边界见 [book23-network-collectives-2026-12-01.md](../../research/book23-network-collectives-2026-12-01.md)。

## 8.1 为什么网络会成为关键路径

数据并行训练中，各 rank 往往需要同步梯度或其分片。张量并行会在模型层内部交换激活或部分结果；流水线并行在阶段之间传递张量；专家并行会分发 token 并收集专家输出。不同策略产生的通信频率、消息大小和 rank 组各不相同。

计算与通信可以部分重叠时，通信时间不一定全部加到训练步上。但在同步边界，某个 rank 尚未完成所需通信，其他 rank 就可能等待。此时可见的“通信时间”可能同时受到网络传输、collective 调度、GPU/NIC 路径、rank 放置和其他 rank 进度影响。

要区分三种观察：

- **链路吞吐较高**，说明链路正在传送数据，不足以证明训练效率高。
- **collective 基准较快**，说明特定进程布局、消息形状和当前环境下测试路径表现良好，不足以证明真实训练没有其他瓶颈。
- **训练步变慢**，是应用层结果；需要结合 rank 时间线和通信轨迹，才能判断网络是不是原因。

## 8.2 带宽、时延和拥塞

链路标称速率是物理连接能力的描述；应用实际看到的 payload 吞吐还受协议开销、并发流量、消息大小、通信模式、NIC 和 GPU 路径等因素影响。注意单位：Gb/s 是每秒十亿比特，GB/s 是每秒十亿字节，二者不能直接按同一个数字比较。

时延关注一次通信或操作完成所需时间。小消息通常更容易受到启动、同步和排队开销影响；大消息更容易暴露持续传输能力。平均时延也可能掩盖尾部停顿：少数很慢的通信就可能在同步作业中拖住一整步。

排查时要结合观察：

- **吞吐**：应用有效数据量与时间的关系，或网卡/链路的传输统计。
- **时延分布**：平均值之外，也看高分位和抖动。
- **rank 偏斜**：不同 rank 的计算、通信和等待时间是否明显不同。
- **拥塞与错误**：队列、丢包、重传、PFC、ECN/CNP、链路错误或降速计数器是否随问题增长。
- **应用结果**：训练步时间、样本吞吐或推理 SLO 是否随通信变化。

这些信号需要在同一时间段、相同工作负载和相同设备布局下对照。单独看到高带宽、非零 PFC 计数或一次时延尖峰，都不能直接定位根因。

## 8.3 RDMA 和 GPU Direct RDMA

RDMA 允许网络设备在受控的内存注册和队列语义下，直接在远端或本地注册内存之间移动数据，减少某些数据路径中的 CPU 拷贝和内核参与。应用仍需要创建通信上下文、注册内存、提交工作并处理完成与同步；因此“有 RDMA”不等于“CPU 完全不参与”。

GPUDirect RDMA 是 NVIDIA GPU 与第三方设备之间的一种直接数据路径能力。受支持的平台可通过 GPU BAR 映射让 NIC 访问 GPU 内存，但内存注册、PCIe/系统配置和 CUDA 同步语义都需要满足条件。并非每个程序、缓冲区或部署都会自动采用这条路径；实现也可能使用其他缓冲或传输路径。[NVIDIA GPUDirect RDMA 文档](https://docs.nvidia.com/cuda/gpudirect-rdma/) 专门说明映射、注册和内存顺序要求。

实际验证可以回答三个不同问题：

1. 当前 NIC 与 GPU 是否具备所需的硬件和驱动支持？
2. 目标通信库是否探测到并使用预期的 GPU-NIC 路径？
3. 在真实任务的消息大小、并发和放置条件下，这条路径是否改善关键路径？

不能把“驱动安装成功”或“集群支持 RDMA”当作这三个问题的共同答案。

## 8.4 InfiniBand fabric

InfiniBand 是一套互连架构与 fabric 体系，应用可借助 RDMA 传输和集合通信库在节点间交换数据。它不是集合通信算法本身：AllReduce、AllGather 等仍由通信库和应用定义。

InfiniBand fabric 需要 Subnet Manager 初始化并维护子网。NVIDIA NCCL 的当前网络排障文档建议检查端口是否 Active、链路层和速率是否符合预期，并检查 SM 状态、端口错误计数器及低层链路测试。[InfiniBand Trade Association 概览](https://infinibandta.org/about-infiniband/) 描述了其作为服务器、通信设备和存储等互连的行业标准 I/O 架构；具体能力仍应以所部署设备和软件为准。

选用 InfiniBand 时应核实：

- GPU、NIC、交换机、驱动和通信库是否互相兼容；
- 端口速率、布线、交换层次、Subnet Manager 和故障恢复是否满足目标规模；
- 低层链路基准和目标 collective 基准能否达到任务要求；
- 团队是否有能力运营、监控和排查这套 fabric。

“使用 InfiniBand”本身不是应用性能承诺，链路是否健康、rank 如何放置、通信库是否走预期路径仍然重要。

## 8.5 RoCE：在 Ethernet 上承载 RDMA

RoCE 将 RDMA 通信放到 Ethernet 网络上。RoCEv1 运行在链路层，不能像 IP 流量那样跨三层路由；RoCEv2 使用 UDP/IP 封装，可在支持的 IP 网络中路由。不同 NIC、交换机和软件版本对配置、拥塞反馈和诊断的支持范围会不同。

RoCE 常见部署讨论 PFC、ECN、CNP、队列和流控，因为拥塞会影响 RDMA 流量表现。但“RoCE 所有部署都必须使用完全无损 Ethernet”不是可靠的通用规则。以 NVIDIA Cumulus Linux 文档为例，其特定版本描述了配置 lossless（PFC 与 ECN）以及 lossy（ECN）的模式；这只说明该产品有这些配置路径，不能直接推广为所有厂商的最佳实践。[Cumulus Linux RoCE 文档](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/)

RoCE 问题可能出现在链路，也可能来自拥塞管理或配置不匹配。排查时应将训练/collective 的时延和吞吐，与 NIC 和交换机可见的 PFC、ECN、CNP、队列、丢包和端口错误计数器对齐。[NCCL 网络排障文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/networking_troubleshooting.html) 提供了按 RoCE fabric 检查这些信号的建议。不要只为消除一个计数器而盲目修改网络参数；先确认信号是否与应用异常同时出现。

## 8.6 Ethernet、RoCE 与 InfiniBand 如何比较

“Ethernet”可以指许多不同的链路、网络设计和传输方式。普通 IP 通信、Ethernet 上的 RoCE RDMA、InfiniBand fabric 是不同方案；不应把它们混成“以太网对 InfiniBand”的单一性能比较。

| 方案 | 可确认的特点 | 需要按部署核实的事项 |
|---|---|---|
| InfiniBand | 专用 fabric 架构；RDMA 集成在该体系中 | 设备兼容性、Subnet Manager、端口与交换层次、运维工具、目标任务的实测表现 |
| RoCE | 在 Ethernet 上承载 RDMA；RoCEv1 与 RoCEv2 的网络范围不同 | NIC/交换机支持、PFC/ECN/CNP 策略、路由和 QoS、共享流量影响、端到端计数器 |
| 普通 IP/Ethernet | 可以使用广泛的 Ethernet/IP 设备和运维能力 | 通信栈、CPU 与内存路径、消息模式、规模、拥塞、collective 实测和目标 SLO |

选型时把问题写成可验证条件：任务需要的有效吞吐和时延是多少？通信组如何跨节点？目标网络和通信库能否实现？共享流量和拥塞如何管理？团队能否监控和恢复？设备、软件、供应、成本和迁移约束是什么？

普通 Ethernet 并不会只因名称而天然不适合大规模任务。是否足够，取决于网络实现、工作负载、规模、并发流量、软件栈和运维能力；这些条件必须在目标环境验证。也不要因为方案支持 RDMA，就假设它一定比其他路径更快或更易运营。

## 8.7 集合通信的语义

集合通信是在一组 rank 之间共同执行的数据操作。NCCL 文档要求参与 rank 以兼容的调用、数据类型和元素数量组成同一个 collective；不匹配可能导致挂起、崩溃或数据错误。rank 是通信组中的逻辑编号，不必等于物理 GPU 编号。[NCCL 集合操作文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)

| 操作 | 结果语义 | 常见使用场景 |
|---|---|---|
| AllReduce | 各 rank 的对应元素先按指定操作归约，每个 rank 都得到相同结果 | 数据并行梯度同步的一种常见形式 |
| AllGather | 每个 rank 提供一段数据，所有 rank 都得到按 rank 次序拼接的完整结果 | 参数或激活分片后的重建 |
| ReduceScatter | 各 rank 数据先归约，再把结果分块分发，每个 rank 获得其中一块 | 分片梯度或分布式优化器的一种通信形式 |
| Broadcast | root rank 的数据复制到组内所有 rank | 参数、缓冲区或状态初始化 |

例如，三个 rank 分别输入向量 [1, 10]、[2, 20]、[3, 30]，求和 AllReduce 后每个 rank 都得到 [6, 60]。AllGather 与 ReduceScatter 的数据布局不同：前者每个 rank 得到全量拼接，后者每个 rank 只得到归约结果的一块。

NCCL 文档指出 ReduceScatter 后接 AllGather 在语义上可组成 AllReduce；这并不意味着两个单独调用与库内某个 AllReduce 实现具有相同性能或调度行为。具体性能由消息布局、拓扑、通信库和配置决定。

## 8.8 Ring、Tree 与拓扑感知实现

Ring 和 Tree 是理解 collective 的两种直观算法模型：

- **Ring** 把 rank 组织成环，数据分块并在相邻 rank 间逐步传递。它可以形成流水传输，但步骤数、链路利用和耗时会随 rank 数、拓扑和消息大小变化。
- **Tree** 把 rank 组织成树状阶段，数据沿树汇聚或分发。树形深度可随组大小变化，但实际收益取决于链路、分支、负载与具体实现。
- **分层或硬件协助实现** 可以利用节点内互联、跨节点网络或交换设备能力，将操作拆成多个阶段。

不能据此总结“Ring 总比 Tree 快”或“消息超过某固定大小就一定切 Tree”。NCCL 当前文档列有 Ring、Tree、CollNet、NVLS、PAT 等版本相关算法选项；未手动指定时，NCCL 会依据可用拓扑和架构选择算法。[NCCL 环境变量文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) 说明具体支持项随版本演进。

如果怀疑算法选择影响性能，应记录 NCCL/CUDA/驱动版本、拓扑、rank 映射、消息大小和并发负载，先取得应用和 collective 基线，再做单变量对照。不要把手工固定算法当作通用优化。

## 8.9 并行策略怎样产生不同通信

通信模式要从训练策略和框架配置看，不能仅根据“数据并行”或“张量并行”名称推断唯一操作。

- **数据并行（DP）**：常见做法是在副本之间同步梯度；实现可以使用 AllReduce，也可以使用 ReduceScatter 等分片形式。
- **FSDP/ZeRO 与分布式优化器**：参数或优化器状态分片后，框架可能按层进行参数 AllGather 和梯度 ReduceScatter，并与计算重叠。实际序列取决于分片策略、框架版本和配置。
- **张量并行（TP）**：层内分块运算需要交换部分结果或激活，可能使用 AllReduce、AllGather、ReduceScatter 等操作。通信组通常较局部且频繁，但规模、模型结构和实现会改变流量。
- **流水线并行（PP）**：主要在相邻阶段间传递激活和梯度，常涉及点对点通信与流水调度；它不等于每一步都执行相同的全局 AllReduce。
- **专家并行（EP）**：路由 token 到专家并收集输出，常见流量包括 AllToAll 或等价的数据交换；热点专家和路由分布也会影响负载。

NVIDIA Megatron Core 文档展示了张量并行中的 AllReduce、ReduceScatter 及其与计算重叠的实现；Megatron Core 的 MoE 文档也展示了分布式优化器和并行策略中的通信重叠例子。[Megatron Core 张量并行文档](https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.tensor_parallel.layers.html) [Megatron Core 并行与通信优化文档](https://docs.nvidia.com/megatron/moe) PyTorch FSDP 文档进一步展示了参数 AllGather、梯度 ReduceScatter 和预取/重叠配置。[PyTorch FSDP 文档](https://docs.pytorch.org/docs/stable/fsdp.html)

提高并行度可能增加通信组规模或改变消息布局，缩小单卡计算量后也可能减少可供重叠的计算时间。因此应同时观察模型吞吐、内存占用、通信等待、rank 偏斜和收敛质量，而不是只优化网络带宽。

## 8.10 通信优化的顺序

一次优化应能回答“哪个证据说明当前问题属于这一层”。可按以下顺序推进：

1. **定义目标**：确定要改善的是训练步时间、样本吞吐、每轮时间、推理时延还是单位任务成本，并记录任务规模和并行策略。
2. **定位关键路径**：用框架 profiler、训练 trace 或 NCCL 日志确认哪些 collective 在关键路径上，以及哪些 rank 在等待。
3. **检查布局与设备路径**：核对 rank 到 GPU/NIC 的映射、GPU-NIC/PCIe 路径、NUMA 绑定和通信库实际选择。
4. **隔离通信路径**：在相同机器、rank 组和消息形状下运行 NCCL 或低层 RDMA/IB 基准，与目标应用对照。
5. **对照 fabric 信号**：检查链路速率、错误、队列、丢包、重传和拥塞反馈是否与问题同时发生。
6. **提出单一可证伪的改动**：例如改变 rank 放置、并行组或某个通信策略；记录版本和配置，避免一次修改多个变量。
7. **回到完整工作负载**：重新测训练步、吞吐和任务质量，确认收益在目标负载中存在，并评估故障恢复和资源成本。

可以尝试通信与计算重叠、调整 bucket、改变并行策略或改善 placement，但这些措施都有内存、调度或资源代价。基准若与应用的消息大小、并发程度或 rank 位置不同，结果就不能直接迁移。

## 8.11 从慢 rank 向下排查

遇到“通信慢”时，先确定异常发生在哪个层次。NCCL 当前网络排障文档建议对 InfiniBand 和 RoCE 分别使用相应的端口、SM、链路、RDMA 与网卡计数器检查方式；这些工具和计数器名称需按安装的软件栈核实。[NCCL 网络排障文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/networking_troubleshooting.html)

| 观察到的现象 | 优先检查 | 不能直接得出的结论 |
|---|---|---|
| 所有 rank 的 collective 都变慢 | 共享链路/队列、全局拥塞、通信库版本和共同配置 | 不能仅凭同步变慢就断定交换机故障 |
| 少数 rank 明显落后 | 节点负载、数据加载、CPU/NUMA、GPU/NIC 路径、局部链路和异常作业 | 不能把 rank 等待都归因于网络 |
| 低层带宽或时延基准也异常 | 端口状态、链路速率、线缆/交换端口、PCIe 和 RDMA 统计 | 不能只靠提高 NCCL 日志级别修复物理或配置问题 |
| 微基准正常而训练仍慢 | profiler 中的通信与计算重叠、消息形状、同步边界、rank 负载和 CPU 调度 | 不能认为微基准已证明训练通信健康 |
| RoCE 下延迟尾部增大且吞吐波动 | 结合 NIC/交换机的 PFC、ECN、CNP、队列和丢包计数器 | 单独看到 PFC 或 ECN 计数不等于配置错误 |

建议将排查切成几层：

- **应用层**：训练步或请求的变化何时开始？受影响的是所有 rank，还是少数 rank？数据供给、CPU、GPU 计算是否同时改变？
- **通信库层**：collective 类型、消息大小、组大小、rank 调用顺序和 NCCL 版本是什么？使用匹配版本的 NCCL Tests 检查所需通信。
- **主机和 NIC 层**：确认端口/设备状态、速率和 PCIe/GPU Direct 路径；必要时用低层 RDMA 工具测端到端连接。
- **fabric 层**：InfiniBand 检查 SM 与端口错误；RoCE 检查与该网络设计对应的拥塞和流控计数器。
- **复测层**：在与异常相同的机群、并行组、消息大小和并发条件下复测，再回到完整应用验证。

## 8.12 案例：AllReduce 延迟抖动

假设多节点训练的 step 时间时快时慢，日志显示部分 AllReduce 等待时间波动。此时不要先改网络或固定某个算法，而应整理同一时段的证据。

| 证据 | 可检验的假设 | 下一步 |
|---|---|---|
| 少数 rank 在进入 AllReduce 前已落后 | 计算、数据加载或节点负载不均 | 对照 GPU 利用时间线、数据等待和 CPU/NUMA 负载 |
| 所有 rank 同时进入通信，但通信时延一起变差 | 共享网络排队或共同资源争用 | 对照 NIC、交换机队列/错误统计与其他作业流量 |
| 只有经过特定节点或 NIC 的 rank 变慢 | 路径、链路或设备健康差异 | 检查 rank-NIC 映射、端口速率、PCIe 和低层测试 |
| NCCL Tests 正常，应用仍然抖动 | 消息形状、并发、overlap 或应用负载与测试不同 | 用应用 profiler 标出实际 collective、等待与计算依赖 |

每一步都记录当时的拓扑、软件版本、并行策略和作业负载。若证据不支持假设，就回退并换一个可区分的测试。这个案例没有预设唯一根因；最终判断应能由重复测量支持。

## 8.13 面试回答、常见误区与练习

面试回答可以按五步组织：

1. 先说明模型任务的通信形状和关键路径；
2. 列出候选网络及设备、兼容性与运维条件；
3. 解释集体操作和 rank 放置；
4. 说明怎样从应用 trace、collective 基准、NIC 与 fabric 计数器分层验证；
5. 比较达到目标性能所需的成本、可维护性和故障恢复能力。

常见误区：

- **“RDMA 把 CPU 和内核完全绕开。”** RDMA 可减少数据路径中的某些参与和拷贝，但 CPU 仍负责控制、提交和同步等职责。
- **“有 GPUDirect RDMA，任何 GPU 数据都自动零拷贝。”** 路径受硬件、注册、驱动、通信库和同步条件约束。
- **“RoCE 一定要求全网使用同一种无损配置。”** 配置要依据 RoCE 版本、NIC/交换设备和厂商网络设计；需以官方部署文档和实测确认。
- **“普通 Ethernet 天生不适合大规模训练。”** 这把多种网络实现混为一谈；需用目标应用、规模与 SLO 验证。
- **“Ring 永远比 Tree 快。”** 算法收益随消息、rank、拓扑、库版本和资源争用改变。
- **“NCCL 基准就是训练吞吐。”** 它隔离 collective 路径，训练结果还受计算、数据、调度、放置与重叠影响。

练习：

1. 用三个 rank 的输入举例，分别写出 AllReduce、AllGather 和 ReduceScatter 的结果形状。
2. 为一个多节点训练集群比较 InfiniBand 与 RoCE，列出必须查证的 NIC、交换机、版本、链路和诊断条件，不写未验证的带宽数字。
3. 设计一个“少数 rank 等待 AllReduce”的排查流程，至少区分应用负载、GPU-NIC 路径、collective 和 fabric 四层。
4. 说明为什么一次正常的低层带宽测试不能证明目标训练步没有通信瓶颈。

## 8.14 本章小结

网络性能取决于端到端数据路径和通信语义，不能只看链路标称速率。RDMA 与 GPUDirect RDMA 有具体的注册、硬件和同步条件；InfiniBand、RoCE 和 Ethernet 应按部署、工作负载与运维能力比较。集合通信的算法和表现随消息形状、拓扑及版本变化。排障从应用关键路径出发，逐层检查 rank、设备、通信库和 fabric，再用完整任务验证结论。下一章转向训练数据、checkpoint 和模型文件所依赖的存储体系。
