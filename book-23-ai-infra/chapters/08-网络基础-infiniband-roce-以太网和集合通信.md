# 第 8 章：网络基础：InfiniBand、RoCE、以太网和集合通信

训练任务的 GPU 能互相通信，不代表通信就不会拖慢训练。每个 GPU 上的进程都要按模型配置计算和交换数据；到了需要同步的地方，作业会等相关进程把这一步做完。

本章用一次多卡训练步串起网络知识：先确认哪些进程在等，再看它们执行了什么集合通信，接着查 GPU、主机、网卡和网络 fabric 的路径，最后用真实模型复核。这样遇到“通信慢”时，你能判断该找训练工程师、主机管理员，还是网络工程师一起排查。

## 8.0 范围、证据与层次

**rank** 是分布式任务中一个工作的逻辑编号；它常对应一个 GPU 进程，但编号不等于机器上的 GPU 编号。**集合通信（collective）** 是一组 rank 必须共同参与的数据操作，例如把各 rank 的梯度合并后发回所有 rank。

一次通信经过四层：

1. **应用和并行配置**决定哪些 rank 互相通信、交换什么数据。
2. **通信库**（例如 NCCL）组织集合操作，并按可用条件选择实现路径。
3. **主机与 GPU 数据路径**连接 GPU 内存、CPU/NUMA、PCIe 和 NIC。
4. **网络 fabric**通过网卡、链路和交换设备把数据送到其他节点。

本章的命令和机制以 [NCCL 当前文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html)、[CUDA GPUDirect RDMA 文档](https://docs.nvidia.com/cuda/gpudirect-rdma/)、[NVIDIA Cumulus Linux 5.19 RoCE 文档](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/) 和 [InfiniBand Trade Association 概览](https://infinibandta.org/about-infiniband/)为据。公开云服务示例会注明厂商和边界；完整来源见[本章研究记录](../../research/book-23-ai-infra/book23-network-collectives-2026-12-01.md)。

## 8.1 为什么网络会成为关键路径

想象一次四个 rank 参加的训练步：每个 rank 先处理自己拿到的数据，随后需要执行一次同步操作，完成后才能继续下一步。若 rank 2 的数据加载或计算比其他 rank 慢，其他 rank 即使网络正常，也可能在同步点等它。若所有 rank 几乎同时到达，但通信很久才结束，才更值得检查通信路径和 fabric。

| 看到的现象 | 先理解成什么 | 下一步查什么 |
| --- | --- | --- |
| 少数 rank 到同步点明显更晚 | 它们在通信开始前已经落后 | 数据加载、CPU/NUMA、GPU 计算、主机负载 |
| 各 rank 到达时间接近，但 collective 结束慢 | 通信本身或共同资源可能变慢 | rank/GPU/NIC 映射、NCCL、链路和拥塞计数器 |
| collective 看起来正常，但训练步仍变慢 | 瓶颈可能在计算、数据或通信与计算的衔接 | profiler 时间线、数据等待、计算重叠和检查点 |

通信只有在能和计算重叠时，才可能部分隐藏在训练步里。到达同步边界时，如果某个 rank 还没完成，其他 rank 就不能越过需要全组结果的那一步。因此，全组推进速度常由关键路径上的慢 rank 决定；“链路很忙”或“通信库有输出”都不能单独证明训练有效吞吐高。

## 8.2 带宽、时延和拥塞

先把两个常被混淆的指标分开：**带宽**关注一段时间能搬多少数据；**时延**关注一条消息或一个操作多久完成。小消息更容易被启动和排队时间影响，大消息更容易暴露持续传输能力。平均时延可能掩盖少数很慢的请求，而同步训练常会被这样的慢消息拖住。

单位也要分清。链路标称的 400 Gb/s 是每秒 400 千兆比特；换成字节是 50 GB/s 的原始上限。协议头、控制信息、共享流量和设备开销都会让应用可用的 payload 吞吐更低。这个换算只帮助识别单位，不是 NCCL 或训练吞吐预测。

**拥塞**是多个发送方同时争用有限链路或队列时发生的排队。排查时将以下信息放在同一时间线上：训练步时间、rank 到达同步点的先后、collective 时间、网卡/交换机队列和错误计数器、链路速率与丢包/重试。只看一个高速率数字、一个 PFC 计数或一次时延尖峰，通常不能确定根因。

## 8.3 RDMA 和 GPU Direct RDMA

普通网络程序有时会把数据在 GPU 内存、主机内存和网卡之间搬运多次；具体路径取决于框架、驱动和通信库。RDMA（Remote Direct Memory Access）让网卡在应用预先登记并授权的内存区域上执行数据传输，减少数据移动过程中的部分 CPU 和内核开销。CPU 仍要参与初始化通信、提交工作、处理完成状态和同步。

GPUDirect RDMA 再把受支持 GPU 内存纳入这条路径。下面是便于理解的两种示意，真实系统不一定采用图中的每个中转步骤：

```text
可能经过主机暂存的路径：GPU 内存 → 主机内存 → NIC 网卡 → 网络
满足平台条件的 GPU Direct 路径：GPU 内存 ↔ NIC 网卡 → 网络
控制工作：CPU/驱动/通信库仍需建立连接、提交传输并协调同步
```

GPU Direct 路径依赖 GPU/NIC 支持、PCIe 和系统配置、内存映射、驱动以及正确的同步可见性。NVIDIA 文档还提醒，理论上满足某个拓扑条件，并不保证所有芯片组和平台运行良好。[GPUDirect RDMA 条件](https://docs.nvidia.com/cuda/gpudirect-rdma/) 因此，不能从“有 RDMA 网卡”推断“GPU 数据自动零拷贝”，也不能假设 CPU 完全不参与。

## 8.4 InfiniBand fabric

InfiniBand 是一整套互连 fabric，不只是插在服务器上的一张网卡。主机上的 HCA（Host Channel Adapter，可理解为 InfiniBand 网卡）接入交换网络；子网管理器（Subnet Manager，SM）负责发现和初始化 fabric，并为网络运行提供管理信息。NCCL 当前文档指出，InfiniBand fabric 需要有运行中的 SM。

第一次排查先确认基础状态，不急着调 NCCL 参数：

```bash
ibstatus
sminfo
perfquery -x <lid>
```

`ibstatus`/`ibstat` 可查看端口状态、链路层和速率；`sminfo` 用于确认子网管理器；`perfquery` 查看端口错误计数器。若这些基础信息看起来正常但节点仍不通，再按目标环境运行低层连通或带宽测试，例如 NCCL 文档列出的 `ibping`、`ib_write_bw`。命令权限和参数按集群工具版本确认。[NCCL InfiniBand 排查步骤](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/networking_troubleshooting.html)

InfiniBand 集成了自己的 fabric 管理和 RDMA 语义，但它不替应用决定 AllReduce 的输入输出，也不保证模型训练一定达到预期吞吐。设备兼容、布线、交换层次、SM、端口健康和团队运维能力都要一起评估。

## 8.5 RoCE：在 Ethernet 上承载 RDMA

RoCE 是在 Ethernet 链路上承载 RDMA 的方式。RoCEv1 在 Ethernet 链路层工作，通常只能在同一二层网络范围内通信；RoCEv2 把 RDMA 流量封装在 UDP/IP 中，允许支持它的网络按 IP 路由。设备和软件版本会决定具体可用能力，不能只凭名称判断部署条件。[NVIDIA RoCE 协议说明](https://networking-docs.nvidia.com/mlnxenswum/581121lts/rdma-over-converged-ethernet-roce)

RoCE 网络常会出现三个名字：

- **PFC（Priority Flow Control）**：网络队列承压时，按流量优先级暂停一类流量。
- **ECN（Explicit Congestion Notification）**：链路标记拥塞，而不一定先丢弃数据包。
- **CNP（Congestion Notification Packet）**：RoCEv2 中接收端看到拥塞标记后，可向发送端回传的拥塞通知包，帮助发送端降低发送速率。

不同厂商和版本可以采用不同配置。NVIDIA Cumulus Linux 5.19 文档同时描述了使用 PFC/ECN 的 lossless 配置和使用 ECN 的 lossy 配置；这是该交换系统支持的配置模式，不是所有 RoCE 网络必须采用的一套参数。[Cumulus Linux 5.19 RoCE 配置](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/) 端系统、交换机、队列和拥塞反馈必须按完整部署验证。

看到 PFC、ECN 或 CNP 计数器增长时，先检查它是否与训练时延尾部、吞吐波动、队列丢弃或作业异常同时出现。非零计数不自动表示网络配置错误；为消除单个计数器而改动 PFC/ECN，也可能让系统的拥塞行为更差。

## 8.6 Ethernet、RoCE 与 InfiniBand 如何比较

“Ethernet”是链路和网络生态的总称；普通 IP/Ethernet、在 Ethernet 上跑 RDMA 的 RoCE、InfiniBand fabric 是不同选择。比较时不要问“哪一种绝对最好”，而要问当前任务、设备和团队能否把所需通信稳定地跑出来。

| 方案 | 读者可以先这样理解 | 需要实地核对 |
| --- | --- | --- |
| InfiniBand | 采用 InfiniBand 自己的 fabric、端口和管理机制，支持相应 RDMA 通信 | HCA/交换机兼容、SM、端口健康、低层测试、NCCL 版本和团队运营能力 |
| RoCE | 复用 Ethernet 网络承载 RDMA，RoCEv1/v2 的路由范围不同 | NIC/交换机版本、PFC/ECN/CNP 策略、QoS、共享流量、队列和端到端诊断 |
| 普通 IP/Ethernet | 通过常见 IP 协议栈通信；适不适合取决于消息量、并发和应用目标 | CPU/内存路径、通信库后端、集群规模、拥塞、目标任务实测 |

选型时至少把五件事写在一起：通信形状和目标 SLO、现有 NIC/交换机和软件兼容、真实消息模式下的 collective 测试、团队的告警与故障处理能力，以及成本和故障恢复要求。Ethernet 不因名字就天然不能跑大规模训练；RDMA 也不意味着配置更简单或总会更快。

## 8.7 集合通信的语义

看懂集合通信，先把它当作 rank 之间的数据搬运规则。下面用三个 rank 做一组很小的演算；这些数字只用于说明输入怎样变成输出。

| 操作 | 各 rank 输入 | 操作结束后得到什么 |
| --- | --- | --- |
| AllReduce 求和 | rank 0 `[1, 10]`；rank 1 `[2, 20]`；rank 2 `[3, 30]` | 三个 rank 都得到 `[6, 60]` |
| AllGather | rank 0 `[A]`；rank 1 `[B]`；rank 2 `[C]` | 三个 rank 都得到按 rank 排列的 `[A, B, C]` |
| ReduceScatter 求和 | rank 0 `[1, 10, 100]`；rank 1 `[2, 20, 200]`；rank 2 `[3, 30, 300]` | 先按位置求和为 `[6, 60, 600]`，再分块给各 rank：`[6]`、`[60]`、`[600]` |
| Broadcast | root rank 0 输入 `[7, 8]` | rank 0、1、2 都得到 `[7, 8]` |

AllReduce 常用于把各 rank 的梯度合并并让每个 rank 继续使用同一结果；AllGather 把各 rank 的分片拼到每个 rank；ReduceScatter 把归约结果拆开分给各 rank；Broadcast 把 root rank 的内容发给全组。NCCL 文档要求各 rank 以兼容的操作、数据类型和元素数量共同调用；不匹配可能导致挂起、崩溃或数据错误。[NCCL Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)

ReduceScatter 后接 AllGather 可以在语义上组成 AllReduce，但这不代表两次调用和 NCCL 内部某个 AllReduce 算法速度相同。语义说明“结果是什么”，通信库实现说明“数据怎样移动”。

## 8.8 Ring、Tree 与拓扑感知实现

以刚才的 AllReduce 为例，一种 Ring 实现会把数据切成小块，让 rank 沿环逐轮传递和归约。常见的环形 AllReduce 可先完成归约并把结果分散到各 rank，再把各分片继续传一圈，让每个 rank 得到完整结果。

```text
Ring 示意：rank 0 ↔ rank 1 ↔ rank 2 ↔ rank 3 ↔ rank 0

Tree 示意：          rank 0
                    /       \
                 rank 1     rank 2
                              /
                           rank 3
```

在 Tree 的概念模型里，部分结果先沿分支汇总到根节点，最终结果再沿树分发回来。真实库会根据链路和设备把通信映射到硬件路径；上面的环与树只讲数据组织，不表示某个集群实际的 rank 排列。

两种组织方式都可能有用处，也都有与 rank 数、消息大小、拓扑和竞争相关的代价。当前 NCCL 文档还列有 CollNet、NVLS、PAT 等版本相关实现；默认情况下 NCCL 会根据可用拓扑和架构选择算法。不要只因为某个消息或 rank 数就写死 Ring 或 Tree，先保留基线并用目标任务复测。[NCCL 算法选项](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

## 8.9 并行策略怎样产生不同通信

并行策略决定模型和数据怎样分到 GPU，也由此产生不同通信形状。以 Megatron Core 和 PyTorch FSDP 为例，常见关系如下；具体调用序列仍以当前框架、模型和配置为准。

| 训练做法 | 可以这样理解 | 常见通信形状 |
| --- | --- | --- |
| 数据并行（DP） | 多份模型处理不同批次，再让更新保持一致 | 梯度 AllReduce，或分片方案里的 ReduceScatter/AllGather |
| FSDP/ZeRO 一类状态分片 | GPU 只保存部分参数、梯度或优化器状态，需要时取回当前层参数 | AllGather 参数、ReduceScatter 梯度；有些实现会和计算重叠 |
| 张量并行（TP） | 把单层的计算或矩阵切到多张 GPU | 交换中间结果，常见操作包括 AllReduce、AllGather 或 ReduceScatter |
| 流水线并行（PP） | 不同 GPU 负责模型的不同层段 | 相邻阶段之间传递激活和梯度 |
| 专家并行（EP） | MoE 模型把不同专家放到不同 GPU | 把 token 发给对应专家，再收集结果；AllToAll 是一种常见实现 |

Megatron Core 展示了数据、张量、流水线和专家并行可组合；其 MoE 文档也提供 AllToAll、AllGather 和其他 dispatcher 后端。PyTorch FSDP 文档说明分片参数会在需要时进行 AllGather、梯度会进行 ReduceScatter，并可用预取实现通信与计算重叠。[Megatron Core 并行策略](https://docs.nvidia.com/megatron/parallelism-guide) [Megatron Core MoE dispatch](https://docs.nvidia.com/megatron/moe) [PyTorch FSDP](https://docs.pytorch.org/docs/stable/fsdp.html)

这张表是理解入口，不是“某种并行永远只用某个 collective”的对照表。要判断目标任务的通信量和频率，应读训练配置、通信库日志和 profiler trace。

## 8.10 通信优化的顺序

发现通信慢时，按“先找到慢在哪里，再改变配置”的顺序做：

1. **写清目标。** 是训练 step 变慢、样本吞吐下降，还是服务时延变高？保存模型、并行配置、规模和软件版本。
2. **读应用时间线。** 找出慢在哪个 rank、哪一个 collective；判断 rank 是进得晚，还是进入后通信时间长。
3. **核对路径。** 对照 rank 到 GPU/NIC 的映射、GPU-NIC/PCIe 拓扑、主机绑定和网络路径。
4. **隔离测试。** 用 nccl-tests 或低层 RDMA/InfiniBand 工具测相同节点、rank 数、消息大小和通信操作。
5. **对照设备计数器。** 在相同测量时段查看端口速率、错误、重试、队列和 RoCE 拥塞反馈。
6. **一次改一个变量。** 例如改 rank 放置、消息分组或并行策略；记录改前改后配置，不要同时改算法、网络和模型。
7. **回到完整任务。** 重新测 step、吞吐、等待和内存，并确认训练质量或服务目标没有受损。

计算与通信重叠、改变 bucket 大小、改并行策略都可能改变内存和调度代价。NCCL 环境变量按版本变化；没有 profiler 证据时，不要先复制别人的参数。

## 8.11 从慢 rank 向下排查

先问“谁先慢”：如果有的 rank 还没到 collective，优先查它前面的数据和计算；如果各 rank 一起到达、都在 collective 内耗时，再检查通信设备和 fabric。

| 证据 | 排查方向 | 可用的下一步 |
| --- | --- | --- |
| 少数 rank 比其他 rank 晚到 | rank 本地工作或设备路径不均 | 看数据加载、CPU/NUMA、GPU 时间线和主机负载 |
| rank 同时进入 collective，但用时都变长 | 共享通信路径或库配置 | 用相同 rank 布局跑 NCCL Tests，并查看 NCCL 日志 |
| InfiniBand 端口不是 Active 或速率不对 | HCA、链路、线缆、交换端口或子网管理 | 用 `ibstatus`、`sminfo`、`perfquery` 和相应低层测试 |
| RoCE 延迟尾部变高且吞吐波动 | 队列拥塞或流控配置需核对 | 对照 `ethtool -S <nic>` 以及交换机/NIC 的 PFC、ECN、CNP、队列丢弃计数器 |
| NCCL Tests 正常但模型仍慢 | 基准与应用的消息、并发、放置或计算重叠不同 | 回到模型 profiler、rank 等待和数据供给；不要把微基准当端到端结论 |

NCCL 网络诊断建议对不同 fabric 使用不同工具：InfiniBand 可查端口、SM、错误计数器和 `ib_write_bw`；RoCE 可查 `ethtool`、RDMA 统计以及交换机/NIC 的 PFC、ECN、CNP 和队列计数器。计数器要与异常时段对齐；单个非零值不等于根因。[NCCL 网络排查文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/networking_troubleshooting.html)

## 8.12 案例：AllReduce 延迟抖动

假设训练日志显示 AllReduce 有时很快、有时很慢。不要先改算法，先按以下顺序分清现象：

1. 从训练 trace 记录每个 rank 到达 AllReduce 的时间。若某个 rank 一直最后到，先看它的数据加载、CPU/GPU 工作和节点状态。
2. 若各 rank 到达时间接近，比较它们在 collective 里的耗时，并确认异常是否只出现在特定节点、网卡或 rail。
3. 用相同 rank 数、节点、消息大小和时段运行 NCCL Tests。若微基准也异常，继续看对应 NIC/fabric 证据；若基准正常，回到应用消息形状、并发和计算重叠。
4. 复测时只改变一个候选原因。记录环境和证据，确认训练 step 是否稳定改善，而不是只让单个通信测试变快。

云上部署也会把网络局部性和故障范围绑在一起。以 Amazon EKS 的 EFA 多节点训练说明为例，参与通信的节点必须在同一个 Availability Zone；AWS 建议用 cluster placement group 尽量缩短物理距离，但该 placement group 不是 EFA 可用的硬性前提。AWS 同时提醒，同区放置提高局部性也会扩大 AZ 级故障的影响，长时间训练要考虑 checkpoint 和恢复。[Amazon EKS EFA 网络建议](https://docs.aws.amazon.com/eks/latest/best-practices/aiml-networking.html)

这个例子是 AWS EFA 的部署约束，不适用于所有云或自建集群。它提醒我们：选网络和放置时，除了 AllReduce 用时，也要一起讨论可用容量、故障恢复、数据损失窗口和运维能力。

## 8.13 面试回答、常见误区与练习

面试官问“多节点训练变慢，你怎么查”时，可以这样组织回答：

> 我先看应用 trace，确认是少数 rank 到 collective 晚，还是大家同时进入后通信变慢。然后核对 rank 到 GPU/NIC 的映射和通信库版本，用相同布局与消息大小的 NCCL Tests 隔离 collective。最后把 InfiniBand 的 SM/端口错误，或 RoCE 的 PFC/ECN/CNP/队列计数器，与异常时段对齐；根因确认后一次改一个配置，再用完整训练 step 验证性能、稳定性和恢复代价。

常见误区：

- **“RDMA 绕过 CPU，所以 CPU 不重要。”** CPU 仍负责控制、提交、内存注册和同步等工作。
- **“GPU 支持 GPUDirect，就自动零拷贝。”** 还需硬件、拓扑、驱动、库和同步条件满足，且应用真的使用该路径。
- **“RoCE 一定要全网统一配置成无损。”** 配置取决于 RoCE 版本、交换系统和完整网络设计；要查对应版本文档并验证。
- **“Ethernet 一定比 InfiniBand 慢。”** 名称不能替代具体 fabric、消息模式和应用测试。
- **“Ring 总比 Tree 快。”** 具体选择依 rank、消息、拓扑、硬件和库版本。
- **“NCCL Tests 的结果就是训练吞吐。”** 它能隔离 collective 路径，不能替代真实模型与并发条件下的端到端测量。

练习：

1. 用三个 rank 的向量手算一次 AllReduce 和 ReduceScatter，再说清为什么两者每个 rank 得到的数据不同。
2. 给一项多节点训练任务做网络选择清单：列出需要确认的 NIC、交换机、版本、fabric 管理、拥塞计数器和实际验证。
3. 对“少数 rank 等待 AllReduce”画一条排查路径，区分到达晚、通信中慢、基准与真实训练不一致三种情况。
4. 参考 EFA 案例，比较把长任务放在同一故障域内追求局部性，与跨故障域部署的恢复和通信代价。

## 8.14 本章小结

先用 rank 时间线判断通信是否真的位于关键路径，再分开理解 RDMA、GPUDirect RDMA、网络 fabric 和 collective。InfiniBand、RoCE 和普通 Ethernet 要按工作负载、设备、运维与恢复条件比较。AllReduce 等操作规定数据结果，Ring、Tree 等实现决定数据怎样移动，通信库会按版本和拓扑选择路径。排查时从慢 rank 开始，结合微基准、设备计数器和真实任务复核。下一章转向训练数据、checkpoint 和模型文件所依赖的存储体系。

## 8.15 证据与教学边界

AllReduce、AllGather、ReduceScatter、Broadcast 的定义以 [NCCL 2.32.3 Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)为准；Ring、Tree、CollNet、NVLS 和 PAT 的名称及选择行为以相应 [NCCL 版本文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)为准。RoCE 的配置示例仅适用于 [Cumulus Linux 5.19](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux/Layer-1-and-Switch-Ports/Quality-of-Service/RDMA-over-Converged-Ethernet-RoCE/) 等明确标出的产品版本；AWS EFA 的同区和 placement group 约束仅适用于其云服务。正文中的数字轨迹是教学演算，未声称真实网络性能。完整证据和边界见[本章研究记录补充](../../research/book-23-ai-infra/book23-network-collectives-2026-12-01.md)。

## 本章面试题

**Q1：InfiniBand、RoCE 和以太网分别是什么？**
回答要点：InfiniBand 是专用高性能网络（RDMA/低延迟/拥塞管理/verbs）；RoCE 是运行在以太网上的 RDMA（关心 PFC/ECN/无损/网络配置）；普通以太网 TCP/IP 通用但延迟/CPU/拥塞控制不同。实际比较看版本/硬件/配置/负载，不只看协议名。

**Q2：为什么大模型训练需要 RDMA/集合通信？**
回答要点：多卡梯度/参数/激活/专家路由频繁交换，传统 TCP/IP 复制/CPU 中断/协议栈会增加延迟/CPU；RDMA 允许网卡直读远端内存、减少 CPU 拷贝/协议开销，配合 NCCL/集合通信做 AllReduce/AllGather/ReduceScatter。

**Q3：集合通信有哪些基本操作和通信量？**
回答要点：AllReduce（梯度聚合，常用 ring/tree）、AllGather、ReduceScatter、Broadcast、All-to-All（MoE 专家路由）等；通信量/步数依算法/拓扑/消息/并行而变，如 ring AllReduce 约 2(N-1)/N×消息量。需和计算重叠/带宽匹配。

**Q4：Roofline/带宽估算怎样用于通信？**
回答要点：通信时间近似 消息字节/有效带宽 + 延迟项 + 竞争/同步；消息小受延迟/启动、消息大受带宽；集合算法/拓扑影响路径和并行流。把它放进 step 时间/通信比例估算，再用实测/时间线验证，不能只套峰值带宽。

**Q5：InfiniBand 与 RoCE 的选型要看什么？**
回答要点：延迟/带宽/端口/交换机/网卡/驱动/固件、拥塞/PFC/ECN 配置、无损网络运维能力、与 GPU 的 PCIe/NVLink 路径、RDMA 支持、扩展/成本/供应商/故障诊断；RoCE 更依赖以太网调优，IB 生态/运维不同。

**Q6：网络拥塞和慢节点会怎样表现？**
回答要点：训练 collective 出现长尾等待/某些 rank 慢、重传/丢包/PFC pause/ECN 触发、GPU 等待网络、扩展效率下降；推理/存储也可能受影响。需看 per-rank/端口/交换机计数、时间线和拥塞/队列，而不是只看平均吞吐。

**Q7：网络设计如何避免 oversubscription 陷阱？**
回答要点：计算上下行带宽比、交换机层级/端口/收敛比与 workload 类型（AllReduce/All-to-All/存储/推理），评估峰值/并发；高 oversubscription 在突发/All-to-All 时排队，低收敛成本高。需按实际流量/拓扑验证，不能只看名义带宽。

**Q8：多机网络故障怎样定位？**
回答要点：先按 rank/节点/交换机/网卡/链路/端口定位（哪些节点慢/错误/拥塞），查 NCCL/集合日志、交换机计数器、丢包/重传/PFC/ECN、驱动/固件、时钟/MTU/路由；隔离压力/环回/跨机测试，区分网络 vs 计算/数据/checkpoint。

**Q9：集合通信与计算重叠为什么是优化关键？**
回答要点：若通信单独串行，step 时间≈计算+通信；分桶/流水/异步/多流/梯度累积/通信压缩(如 fp16/fp8/稀疏?)可与反向重叠，但会受同步/依赖/拓扑/带宽/算法限制。需保持数值/收敛，验证端到端收益。

**Q10：面试中怎样回答“网络是不是训练瓶颈”？**
回答要点：先给拓扑/并行/消息量/通信比例估算，再说明证据（step 分解、per-rank 等待、collective/带宽/拥塞/慢节点、单/多机对照、profile）；给出可能瓶颈与需要测的项，不凭协议名或带宽峰值下结论。
