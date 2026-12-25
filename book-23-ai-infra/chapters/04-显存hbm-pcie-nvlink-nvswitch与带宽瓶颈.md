# 第 4 章：显存、HBM、PCIe、NVLink、NVSwitch 与带宽瓶颈

团队把训练任务从一台机器扩到多张 GPU，吞吐却没有按预期增长。问题是 GPU 间链路太慢吗？现在还不知道。训练数据可能读得慢，某些 GPU 可能在等 host-device 复制，设备间通信也可能暴露在关键路径上；甚至问题根本不在互联，而在工作负载或同步方式。

本章跟着一次多卡训练任务追踪数据：数据怎样到 GPU、权重和激活在哪里读写、梯度如何跨卡移动、checkpoint 怎样保存。再用同一张路径图对照推理请求，学习怎样把“跑得慢”转成可验证的假设。

## 4.0 本章范围与资料

本章聚焦 GPU 本地内存和设备之间的数据移动：HBM、PCIe、GPU P2P、NVLink、NVSwitch，以及检查这些路径的基本工具。先把一个边界说清：接口名称、拓扑图和厂商给出的链路规格都不是应用性能承诺。实际路径会随设备代际、主板、驱动、虚拟化和软件配置变化。

下文以 NVIDIA 工具和产品举例，因为相关命令、指标和链路名称来自 NVIDIA 文档；概念上的容量、数据量、延迟和实测吞吐也适用于通用的性能分析。机间网络细节在第 8 章展开，存储系统在第 9 章展开。

## 4.1 先追踪数据对象，再看互联名称

先不背 HBM 或 NVLink 的参数。看一次训练 step 里具体发生什么：数据集中的一批样本从存储被读出来，经主机侧处理后送到 GPU；模型计算从 GPU 本地内存读取权重和激活；反向传播产生的梯度可能要和其他 GPU 交换；任务按策略把 checkpoint 写回存储。训练状态的大小会随模型和策略变化，本章先关注它们移动的方向。

```mermaid
flowchart LR
    S["数据集与 checkpoint 存储"] -->|"读取：路径依存储和系统而定"| H["CPU host memory"]
    H -->|"host-device 复制：常见路径之一"| G0["GPU 0 device memory<br/>HBM、GDDR 等，依平台"]
    G0 <-->|"kernel 读写本地数据"| C0["GPU 0 计算与片上缓存"]
    G0 <-->|"P2P：需拓扑与软件支持"| G1["GPU 1 device memory"]
    G0 <-->|"RDMA：平台支持时"| N["NIC / 机间网络"]
    N --> R["另一节点"]
    G0 -->|"checkpoint 写回"| H
    H --> S
    S -.->|"支持时可走 GDS 路径"| G0
```

图中虚线表示特定条件下可能存在的 GPUDirect Storage 路径，不代表普通文件读取默认直接进入 GPU。GPU P2P 也可能经 PCIe 或 NVLink；能否直接访问、选了哪条路，要看设备拓扑和驱动。CUDA 文档用 host 与 device 描述 CPU/GPU 及其内存，并把复制、启动 kernel 作为 host 侧可执行的操作；这是 CUDA 编程模型，具体平台的物理路径仍要单独核对。[CUDA 编程模型](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)

因此先给数据对象贴上“从哪来、在哪用、会不会跨设备”的标签：训练数据通常需要输入路径；权重、激活和优化器状态在训练 step 中被计算反复读写；多卡训练可能交换梯度或其他模型状态；推理请求还可能维护 KV cache；checkpoint 会在保存时走向主机或存储。它们不是同一种流量，也未必发生在同一时间。

设备内存容量可以先用一个预算式整理对象：

```math
M_{\mathrm{device}} \approx M_{\mathrm{weights}} + M_{\mathrm{activations}} + M_{\mathrm{gradients}} + M_{\mathrm{optimizer}} + M_{\mathrm{KV}} + M_{\mathrm{workspace}} + M_{\mathrm{communication}}
```

这只是列出可能占用的类别，不表示所有部分同时达到峰值，也没有完整描述框架保留和内存碎片。它回答“工作集大致由什么构成”，不回答“数据是否搬得够快”。第 3 章已介绍训练和推理常见状态，本册第 28 章会具体分析 KV cache 容量变化。

## 4.2 区分容量、带宽、延迟和有效吞吐

这四个词回答不同的问题：

| 概念 | 直白解释 | 常见单位 |
| --- | --- | --- |
| 容量 | 同一时刻能放下多少数据 | $\mathrm{byte}$、$\mathrm{GB}$、$\mathrm{GiB}$ |
| 带宽 | 理想或指定条件下，每秒能传多少数据 | $\mathrm{byte/s}$ |
| 延迟 | 发起一次操作到它完成要等多久 | $\mathrm{s}$、$\mathrm{ms}$、$\mu\mathrm{s}$ |
| 有效吞吐 | 在一段实际测量时间里完成了多少数据 | $\mathrm{byte/s}$，或任务指标如 $\mathrm{token/s}$ |

测一段传输时，可以先按下面的关系计算有效带宽：

```math
B_{\mathrm{eff}} = \frac{D_{\mathrm{payload}}}{T_{\mathrm{elapsed}}}
```

$D_{\mathrm{payload}}$ 是测量边界内实际完成的有效数据量，单位是 $\mathrm{byte}$；$T_{\mathrm{elapsed}}$ 是同一边界内的耗时，单位是 $\mathrm{s}$。两者相除得到 $\mathrm{byte/s}$。记录时还要说明传输方向、数据块大小、是否计算启动与同步时间、测量期间有无其他任务争用链路，以及计算是否与复制重叠。

例如，规格表里的峰值和一次小数据块传输的实测带宽不能直接比较：前者通常描述理想条件下的链路能力，后者可能把启动延迟也算进来。要比较设备，必须先统一数据量、方向、并发和计时口径。

## 4.3 HBM：GPU 本地高带宽内存

HBM 是一种高带宽内存实现，可用于某些加速器。它靠近计算设备，GPU kernel 可以从设备内存中读取权重和激活、写入中间结果。厂商资料展示的是具体实现，例如 [Micron HBM3E 产品资料](https://www.micron.com/products/memory/hbm/hbm3e)；不是每张 GPU 都使用 HBM，也不能从一个产品推断其他代际的容量和带宽。

对前面的训练任务，HBM 容量和带宽要分开看。容量回答权重、训练状态、工作区等能否放进设备；带宽描述内存侧每秒可提供数据的能力。容量不够时，任务可能 OOM、减小 batch，或把状态分片/卸载；带宽成为限制时，计算单元可能因为等待读写而未充分工作。带宽瓶颈取决于访问量、数据复用、访问模式和并发，不能只看标称数字。

区分这两种情况时，先看工作集大小和峰值内存占用，再看 profiler 中目标 kernel 的数据访问与运行时间。某个 kernel 接近内存侧上限，也不能说明整段训练都受 HBM 限制；整机判断还要考虑其他计算、通信和输入阶段。第 3 章介绍的 Roofline 只分析特定 kernel 的上限。

## 4.4 PCIe：主机、设备与其他端点之间的通路

在常见的离散 GPU 机器里，CPU 的 host memory 和 GPU 的 device memory 是不同的内存区域。数据从主机内存复制到设备，或把结果取回，可能要经过 PCIe。小块数据频繁来回会反复付出传输开销；若数据复用不足，GPU 可能等输入。先减少不必要的往返、合并许多小块，是 CUDA 编程指南列出的优化方向。[CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

Pinned memory（页锁定内存）可以支持更高效的 host-device 传输和异步复制；在适用的设备上，配合不同 stream 可以尝试让复制和计算重叠。但 pin 住的主机内存不能随意换出，是有限的系统资源；重叠是否发生还取决于设备能力、stream、数据依赖和复制形状，不能只看到 `cudaMemcpyAsync` 就认定已实现重叠。[CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

PCIe 也可能是 GPU 与 GPU 之间的 P2P 路径。NCCL 文档说明，在拓扑和驱动允许时，GPU 对可以经 PCIe 或 NVLink 直接访问对方内存；拓扑图和 P2P 能力矩阵应作为排查入口。[NCCL GPU troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)

还有两类“绕开主机中转”的能力要谨慎理解：GPUDirect RDMA 面向支持的 GPU 与网络接口等第三方设备；GPUDirect Storage（GDS）面向支持的存储到 GPU 数据路径。二者都要求相应硬件、驱动、软件栈和拓扑条件。即使 API 可用，也可能因文件系统或对齐等条件回退到经过主机内存的兼容路径；“支持 direct path”不表示每次 I/O 都走直达路径，更不表示一定更快。[GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/)、[GPUDirect Storage](https://docs.nvidia.com/gpudirect-storage/)

## 4.5 NVLink 与 NVSwitch：GPU 间互联和交换结构

NVLink 是 NVIDIA 平台中的 GPU 间互联技术。NVSwitch 把多条 NVLink 连接组织成交换结构，让系统中的 GPU 可以按平台拓扑进行通信。可以把 NVLink 想成 GPU 之间的链路，把 NVSwitch 想成连接多条这类链路的交换设备；真实可达路径和带宽要看具体系统。[NVIDIA Fabric Manager 文档](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/)

多卡训练使用的通信库和并行策略决定数据何时、在什么 GPU 组之间交换。NCCL 可在硬件支持和配置允许时选择 P2P 通信路径；有 NVLink 或 NVSwitch 并不自动代表框架正在使用预期路径，也不自动消除同步等待。GPU/NVSwitch 组合、链路代际、P2P 状态、虚拟化和分区都会改变可用能力。

因此看一张机器拓扑图时，先确认 GPU 对之间的实际路径，再确认驱动报告的能力和链路状态。机间以太网、InfiniBand 和集合通信转入第 7、8 章；本章只追踪单机设备互联。

## 4.6 同一条链路为何在不同任务中表现不同

链路忙不忙，取决于阶段、数据量、访问频率和计算是否能与传输重叠。同一台机器跑不同任务，最先检查的路径也可能不同。

| 阶段/任务 | 可能发生的数据移动 | 要问的问题 |
| --- | --- | --- |
| 训练数据加载 | 存储到主机、主机到 GPU | GPU 是否在等下一批数据？CPU 预处理、存储读取或 host-device 复制哪一段占了时间？ |
| 单 GPU 训练 step | 权重和激活在 HBM 中读写；反向传播产生梯度 | 工作集是否放得下？重点 kernel 更像算力受限还是数据访问受限？ |
| 多 GPU 训练 | 在参与并行的 GPU 间交换梯度、activation 或模型状态 | 通信是否处在关键路径上？各 rank 是否因同步而等待？通信组是否匹配拓扑？ |
| Prefill | 批量处理输入上下文 | 计算、内存访问和并行通信中，哪一项限制当前请求形状？ |
| Decode | 逐步生成 token，读取权重并访问请求 KV cache | 在目标 batch、上下文和并发下，显存访问或多卡通信是否成为限制？ |
| Checkpoint | GPU/主机状态写向存储，恢复时反向加载 | 保存或读取是否阻塞训练？等待发生在设备、主机、网络还是存储？ |

“小 batch decode 可能更受数据访问影响”或“张量并行可能增加设备通信”都只是待验证的假设。模型形状、并行切分、runtime 和并发变化，都可能改变瓶颈位置；不能把某种任务的倾向写成所有配置都成立的规则。

## 4.7 从症状到证据：带宽瓶颈的诊断顺序

把“多卡扩容后没有变快”拆成下面几步，先找证据，再决定是否改链路配置：

1. **固定对照条件。** 记录模型、数据或请求、精度、batch/序列长度、并行方式、设备和软件版本。说明要解释的是训练 step、token 吞吐、某段复制，还是 checkpoint 耗时。
2. **在时间线上找等待。** 用 Nsight Systems 等工具查看 CPU 准备、kernel、复制、通信和同步先后关系。只有通信或复制暴露在关键路径上，才说明它可能限制端到端时间；若能与计算重叠，链路活动本身不等于瓶颈。
3. **确认拓扑、P2P 能力和进程位置。** NVIDIA 系统可用 `nvidia-smi topo -m` 查看 GPU/NIC 与 CPU/NUMA 的连接关系，用 `nvidia-smi topo -p2p p` 和 `nvidia-smi topo -p2p n` 查看 PCIe 与 NVLink P2P 能力。[nvidia-smi topology](https://docs.nvidia.com/deploy/nvidia-smi/index.html#topology) 拓扑和能力矩阵不是带宽实测；还要核对 rank 实际绑定的 CPU 与 host memory 是否靠近其 GPU/NIC。进程放在不匹配的 NUMA 节点，可能增加主机侧访问和等待成本。[NCCL CPU and memory affinity](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/performance_and_tuning.html)
4. **查看链路状态与设备指标。** DCGM 可展示已知拓扑、NVLink 端口状态及相关遥测；Nsight Systems 在支持的设备和配置上可采集 PCIe、NVLink 等 GPU 指标。不同版本和硬件支持项不同，拓扑不证明链路当前活跃，也不能预测应用速度。[DCGM topology and NVLink](https://docs.nvidia.com/datacenter/dcgm/latest/learn/core-services/topology-and-links.html)、[Nsight Systems GPU Metrics](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics)
5. **对可疑路径做微基准。** `nvbandwidth` 可测 GPU 内存带宽、GPU 对之间经 NVLink/PCIe 的带宽；NCCL-tests 可测集合通信。微基准能核对路径是否异常，不代表真实 workload 在争用和调度下的表现。[NCCL performance and tuning](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/performance_and_tuning.html)
6. **在原任务上复测。** 一次只改一个关键因素，使用相同 workload、测量区间和软件配置比较端到端指标与关键阶段。如果结果不支持原假设，就返回前面的时间线重新定位。

## 4.8 按瓶颈位置选干预，并看清代价

先把证据指向的资源层级写下来，再讨论改法：

| 证据显示的现象 | 可以尝试的干预 | 一起评估的代价 |
| --- | --- | --- |
| 工作集放不下 | 分片、减少 batch/context、activation checkpointing 或卸载 | 会增加通信、重算、CPU/网络/存储压力，量化还可能改变精度 |
| 重点 kernel 的 HBM 访问限制其速度 | 改善数据复用、减少无用搬运，或换更合适的算子实现 | 可能增加计算量、临时空间和代码复杂度；要在目标形状下验证 |
| host-device 复制等待暴露 | 合并小传输、减少往返；满足条件时尝试 pinned/异步复制和重叠 | pinned memory 稀缺；重叠还需满足设备与依赖条件 |
| GPU P2P 未启用或链路状态异常 | 检查驱动、拓扑、P2P 能力和平台配置 | 需符合隔离、虚拟化和安全要求，配置改变要经过平台验证 |
| 多卡通信占据关键路径 | 调整通信组映射、并行切分或计算通信重叠 | 可能改变显存、负载平衡、通信量和单卡计算效率 |
| 数据加载或 checkpoint 占时 | 检查缓存、读取并发、数据局部性及保存策略 | 占用额外内存/存储，影响其他任务，或增加恢复复杂度 |

这是候选干预表，不是照抄的配置清单。改变存储、卸载或直连路径之前，要先证明确实是那一段在等待，并确认目标软硬件支持；之后仍要用原任务复测。

## 4.9 案例：多卡任务吞吐没有随 GPU 数量增长

假设训练团队增加 GPU 后，单位时间完成的训练工作只略有改善。先固定模型、数据、batch、精度、并行策略和软件版本，比较两次运行的 step time 与每一步的阶段分布。

如果时间线显示 GPU 计算之外还有一段通信等待，才继续检查 GPU 之间的路径：用拓扑图看参与通信的 GPU 对如何连接，用 P2P 能力矩阵确认驱动是否报告可达，再用 `nvbandwidth` 测这些 GPU 对的路径。若路径测试也低于该系统应有的表现，优先排查链路状态、P2P 配置和拓扑映射；如果路径测试符合预期，但训练仍慢，则转查 collective 配置、rank 的 CPU/NUMA 绑定、负载差异、通信量和计算通信是否重叠。

尝试一种有证据支持的改动，例如按拓扑重新安排通信组，然后用原来的训练 workload 复测 step time、吞吐和通信等待。这个案例没有虚构性能数字；它示范的是如何排除 HBM、输入供给和 GPU 间路径等假设。只有结果与预先提出的假设一致，才把原因和收益写进结论。

## 4.10 面试问题与练习

### 4.10.1 问题一：显存容量、带宽、延迟和有效吞吐分别代表什么？

回答可以从“放得下”与“搬得快”开始：容量是可驻留的数据量，带宽是数据通路的能力，延迟是一次操作要等待的时间，有效吞吐是给定测量区间的实际传输量除以时间。比较结果时要补上方向、数据大小、并发、同步和测量边界。

### 4.10.2 问题二：怎样判断多卡训练是否被 GPU 互联限制？

先用时间线确认通信是否在关键路径上，再看 topology 与 P2P 能力，随后用设备状态、链路指标和针对性基准检查实际路径，最后在原 workload 上复测。单看 GPU 利用率、拓扑图或一次链路数字都不足以定因。

### 4.10.3 问题三：NVLink 和 NVSwitch 是否必然让所有多卡任务更快？

不能这样推断。它们提供特定系统中的 GPU 互联能力，但收益还取决于设备代际和拓扑、并行方案、通信量、软件配置及计算与通信是否重叠。先确认通信路径处在关键位置，再谈调整。

### 4.10.4 练习：做一次多卡训练链路诊断计划

画出数据集、CPU host memory、GPU device memory、GPU 间路径和 checkpoint 的数据流；为每一段标出要观察的时间、数据量和工具。再写出三种可解释吞吐增长有限的假设，为每种假设列出支持它和排除它所需的证据。

## 4.11 本章小结

遇到多卡任务变慢，先问清楚要搬的是什么数据、它现在在哪里、何时跨设备移动；再分辨问题是容量、延迟、带宽还是有效吞吐；最后把时间线、拓扑、链路状态、微基准和原 workload 复测连起来。

HBM、PCIe、NVLink、NVSwitch 和 GPUDirect 是路径或能力的线索，不是应用性能结论。先定位哪个阶段在等，再选择对应干预，并留意它是否把压力转移到其他层。下一章会讨论 GPU 利用率、MFU、HFU 与训练效率指标。

## 4.12 证据与教学边界

CUDA、NCCL、DCGM、Nsight Systems 和 nvidia-smi 资料用于说明 NVIDIA 平台的编程抽象、路径查询与观测能力，不外推为所有加速器的实现或指标支持。Micron HBM3E 资料只作 HBM 产品实例；NVLink/NVSwitch 资料受具体代际与拓扑限制；GPUDirect RDMA/GDS 只在支持的硬件、驱动、软件和存储/网络配置下讨论。本章案例是教学设定，没有在目标 GPU 集群上实测吞吐或链路数值。来源、版本和未验证边界见[本章研究记录](../../research/book-23-ai-infra/book23-bandwidth-paths-2026-12-01.md)。

## 本章面试题

**Q1：显存、HBM、PCIe、NVLink/NVSwitch 分别解决哪段数据通路？**
回答要点：HBM 是 GPU 本地高带宽显存（容量/带宽）；PCIe 连接 CPU/GPU/外设/网卡等；NVLink 是 GPU 间高速互联，NVSwitch 构成多卡交换/全互联结构；跨节点还需 InfiniBand/RoCE/以太网。不同通路的带宽/延迟/拓扑不同。

**Q2：容量、带宽、延迟和有效吞吐分别代表什么？**
回答要点：容量是可存数据量；带宽是理想单位时间传输字节；延迟是单次操作响应时间；有效吞吐是考虑协议开销、分片、并发、排队/冲突后的实际完成量。容量/理论带宽不能直接换算端到端速度。

**Q3：HBM 对训练和推理分别意味着什么？**
回答要点：训练要存权重/梯度/优化器/激活/通信缓冲/workspace，容量和带宽都关键；推理要存权重+KV/状态/批，decode 常受显存带宽和容量限制。模型越大/序列越长/批越大，容量与带宽压力不同。

**Q4：PCIe 与 NVLink 的差距如何影响任务？**
回答要点：跨 PCIe 的 GPU-GPU/GPU-CPU 传输带宽/延迟低、可能经过 CPU/NIC，通信/数据加载会成为瓶颈；NVLink/NVSwitch 提供更高 GPU 间带宽/更短路径。但任务需有足够的通信/数据量与合适拓扑才受益。

**Q5：同一条链路为什么在不同任务中表现不同？**
回答要点：受消息大小/小包延迟、并发、协议/驱动、拓扑路径、CPU/存储端、计算重叠和同步/依赖影响；大块传输接近带宽上限，小消息/同步/冲突可能吃延迟；需要按实际负载测 profile。

**Q6：怎样从症状判断是否带宽瓶颈？**
回答要点：看算子是 memory-bound（每 FLOP 访存高）、HBM/互联带宽接近上限、计算单元等待、batch/序列变化对延迟影响、profiler 的 memory/communication stall；测独立带宽/传输与计算重叠时间，排除数据/调度/同步问题。

**Q7：按瓶颈位置选择干预时有哪些取舍？**
回答要点：HBM 带宽→融合算子/减少中间张量/量化/重算/批调整；卡间→并行策略/拓扑/通信重叠；主机/PCIe→数据预取/CPU 拷贝/固定内存；存储/网络→预取/分片/本地缓存。每种有精度/实现/成本/延迟取舍。

**Q8：案例：多卡任务吞吐没有随 GPU 数量增长，如何排查？**
回答要点：先看每卡/全局有效吞吐、step 时间、通信时间/字节、collective 算法/拓扑、并行切分大小、数据加载/checkpoint 是否重复/同步、批/微批、GPU 频率/内存；再对比 1/2/多卡和 profile，逐段定位扩展损失。

**Q9：显存带宽与互联带宽的测量要注意什么？**
回答要点：固定消息/张量大小、并发、精度、设备/拓扑、时钟/功耗和测量工具；区分 HBM 读写、PCIe/NVLink 单向/双向、协议/拷贝开销和 kernel；不要用理论峰值或单次 microbenchmark 代替目标 workload。

**Q10：怎样给一个带宽诊断练习设计步骤？**
回答要点：选任务/硬件→列数据对象/大小/精度/读写次数→算理论搬运/通信字节与时间下界→选测量项（HBM/PCIe/NVLink/计算/同步/storage）→profile/timeline 验证→改一个瓶颈/复测→记录假设/边界；教学估算与实测分开。
