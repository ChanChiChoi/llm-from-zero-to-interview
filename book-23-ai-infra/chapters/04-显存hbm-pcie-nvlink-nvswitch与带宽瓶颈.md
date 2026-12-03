# 第 4 章 显存、HBM、PCIe、NVLink、NVSwitch 与带宽瓶颈

GPU 有很高的计算能力，并不表示数据总能及时到达计算单元。模型权重、激活、梯度、KV cache、checkpoint 和训练数据会驻留在不同层级，也可能在 CPU、GPU、网卡和存储之间移动。理解这些路径，才能区分“装不下”和“搬得不够快”，也才能判断多卡任务是否真的受互联限制。

## 4.0 本章范围与资料

本章讨论 GPU 设备内存和设备之间的数据移动：HBM、PCIe、NVLink、NVSwitch，以及观察这些路径的基本方法。GPU 型号、链路代际、主板拓扑和驱动配置会改变实际能力；本章不列通用的带宽排名，也不从接口名称直接推断模型性能。

[CUDA 编程模型](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)把 CPU 及其内存称为 host，把 GPU 及其内存称为 device，并说明两者可通过 PCIe 或 NVLink 等互联连接。这是 NVIDIA CUDA 的概念模型，不代表所有平台采用相同的物理实现。下文的工具命令和指标也以 NVIDIA 文档为例，使用时须核对本机硬件和软件版本。

## 4.1 先追踪数据对象，再看互联名称

先问数据是什么、目前在哪里、下一步要被谁使用。训练任务可能反复访问权重和激活，在反向传播时产生梯度，并维护优化器状态；推理任务要读取模型权重，还可能为每条请求保留 KV cache；checkpoint 则会从设备侧写向主机内存或存储。具体对象的大小会随精度、模型、批量、序列长度和实现变化。

```mermaid
flowchart LR
    S["数据集 / checkpoint 存储"] --> H["CPU host memory"]
    H -->|"host-device 复制：常见路径之一"| G["GPU device memory<br/>HBM、GDDR 等，依平台而定"]
    G --> C["GPU 计算单元与片上缓存"]
    G <-->|"GPU P2P：路径依拓扑和支持情况"| G2["另一 GPU 的 device memory"]
    G2 --> N["网卡 / 机间网络"]
    N --> R["另一节点的 GPU 或存储"]
```

图中只表示常见的数据移动关系，并非所有平台都严格按这一条路径运行。例如，GPU 之间的 P2P 可能通过 PCIe，也可能通过 NVLink；GPU 与网卡或存储之间的直接数据路径还需要相应硬件、驱动和软件支持。跨机网络和存储体系分别在第 8、9 章展开。

一份粗略的单 GPU 显存预算可以写成：

```math
M_{\mathrm{device}} \approx
M_{\mathrm{weights}} + M_{\mathrm{activations}} +
M_{\mathrm{gradients}} + M_{\mathrm{optimizer}} +
M_{\mathrm{KV}} + M_{\mathrm{workspace}} + M_{\mathrm{communication}}
```

这是用于整理对象的预算式，不保证这些对象同时达到峰值，也没有自动计入框架保留、碎片、临时分配策略等实现细节。容量不足可能导致 OOM、限制 batch 或上下文，或迫使系统分片、卸载；它本身不能说明算子是否受带宽限制。训练状态的细项见本书前文，KV cache 的资源变化在第 28 章细讲。

## 4.2 区分容量、带宽、延迟和有效吞吐

这四个词回答的问题不同：

| 概念 | 要回答的问题 | 常用单位或观察方式 |
| --- | --- | --- |
| 容量 | 同一时刻能驻留多少数据？ | byte、GB、GiB |
| 带宽 | 某段时间内理论上或实际能搬运多少数据？ | byte/s；要注明链路、方向和测量口径 |
| 延迟 | 一次操作或传输要等多久？ | 秒、毫秒、微秒 |
| 有效吞吐 | 给定时间窗口里实际完成了多少传输？ | byte/s 或 token/s 等任务指标 |

对某段传输，可用下面的关系估算有效带宽：

```math
B_{\mathrm{eff}} = \frac{D_{\mathrm{payload}}}{T_{\mathrm{elapsed}}}
```

`D_payload` 是本次测量中实际传输的有效数据量，`T_elapsed` 是同一测量边界内的耗时。记录时还要说明是单向还是双向、是否包含同步和启动开销、传输是否与计算重叠、当时有多少任务争用链路。规格页上的峰值带宽与这个实测值口径不同，不能只比两个数字就断言某个应用“达到”或“没达到”硬件上限。

## 4.3 HBM：GPU 本地高带宽内存

HBM 是高带宽内存的一类实现，常用于需要在加速器附近提供较大容量和数据带宽的产品。厂商资料可以用来说明具体一代 HBM 的堆叠、封装和接口设计，例如 [Micron HBM3E 产品资料](https://www.micron.com/products/memory/hbm/hbm3e)；它展示的是一种 HBM 产品实现，不能据此推断所有 GPU 都采用 HBM，或不同代产品有相同容量和带宽。

对使用 HBM 的 GPU 来说，HBM 通常承载模型运行时需要的权重、激活、梯度、优化器状态、KV cache 和临时张量。容量决定这些对象能否同时驻留；带宽影响设备持续读取和写入数据的能力。两者有关联，但不能互相替代：加大显存容量不必然提高单个 kernel 的数据供给速度，较高的规格带宽也不保证任意访问模式都能达到该数值。

实际是否受 HBM 带宽限制，取决于算子要搬运的数据量、数据复用、访问合并、计算量、并发和运行时调度。低算术强度的操作可能更敏感于数据搬运；具体判断应结合对应 kernel 的 profiler 结果。第 3 章已经用 Roofline 介绍计算上界与带宽上界的关系，本章不再把该简化模型当成整机性能预测。

## 4.4 PCIe：主机、设备与其他端点之间的通路

在许多离散 GPU 系统中，CPU host memory 和 GPU device memory 是不同的物理内存，应用通过传输把数据送到设备，或者把结果取回主机。[CUDA Best Practices Guide 13.5](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)建议减少不必要的主机与设备往返、把许多小传输合并；pinned memory 能支持较高带宽和异步传输，但它会占用不可换出的主机页，不应无节制使用。传输和计算能否重叠，还取决于设备的复制能力、内存类型、stream 及依赖关系。

PCIe 也可能承载 GPU 间的 P2P 通信，但路径是否可用、会经过哪些桥接或 CPU/NUMA 互联、实际性能如何，都要看平台拓扑和驱动配置。因而，“使用 PCIe”不是“GPU 必须经 CPU 内存中转”的同义词；反过来，拓扑图里显示 PCIe 连接也不证明应用已经使用了预期的 P2P 路径。

GPUDirect RDMA 等机制可让受支持的网卡等第三方 PCIe 设备直接访问 GPU 内存，减少某些路径中的主机内存中转。[NVIDIA GPUDirect RDMA 文档](https://docs.nvidia.com/cuda/gpudirect-rdma/)同时列出设备兼容、PCIe 路径、平台和 IOMMU 等条件。因此不能把“开了 GPUDirect”直接当作吞吐提升的证据；需要确认环境支持，并在实际 workload 下验证。

## 4.5 NVLink 与 NVSwitch：GPU 间互联和交换结构

NVLink 是 NVIDIA 平台上的高速互联技术，可用于 GPU 之间的 P2P 通信；NVSwitch 将多条 NVLink 连接组织为交换 fabric，使较多 GPU 能通过 NVLink 路径通信。[NVIDIA Fabric Manager 文档](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/)展示了不同 HGX/DGX 代际的 GPU 数量、NVSwitch 数量和链路拓扑并不相同。单凭“机器里有 NVSwitch”无法推断某两张卡之间的有效带宽、当前链路状态或应用实际选用的路径。

NVLink/NVSwitch 也不是自动的分布式调度器。应用框架或通信库仍需决定如何切分模型、安排通信和使用设备内存。[NCCL Developer Guide](https://docs.nvidia.com/deeplearning/nccl/)将 NCCL 描述为拓扑感知的集合通信库；其 [GPU troubleshooting 指南](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)说明，GPU 间通信可在硬件拓扑和驱动允许时经 NVLink 或 PCIe。配置、驱动、虚拟化与 P2P 能力可能影响结果；出现异常时，应检查 P2P 状态和路径，而不是只看服务器名称。

## 4.6 同一条链路为何在不同任务中表现不同

链路上搬运的是什么、多久搬一次、能否与计算并行，会改变它对总耗时的影响：

| 场景 | 可能涉及的数据移动 | 需要验证的问题 |
| --- | --- | --- |
| 训练数据供给 | 数据从存储进入主机内存，再传到 GPU；具体路径由数据管线实现决定 | GPU 是否在等待下一批数据？CPU 预处理、存储读取或 host-device 复制占了多少时间？ |
| 单 GPU 训练 | 权重、激活、梯度、优化器状态和工作区在 GPU device memory 中读写 | 显存能否容纳工作集？重点 kernel 是否受计算、HBM 或其他资源限制？ |
| 多 GPU 训练 | 依并行策略在 GPU 间传递梯度、参数分片或 activation | 通信是否暴露在关键路径上？通信组是否匹配实际拓扑？ |
| 模型推理 | 读取权重、保存请求状态；自回归 decode 还会持续读写 KV cache | 哪个阶段限制吞吐或延迟？是否出现 cache 卸载、复制或多卡通信？ |
| checkpoint | 状态从 GPU 写入主机或存储，或从存储加载回设备 | checkpoint 是否阻塞任务？主机、设备、网络和存储各段耗时怎样？ |

这些只是建立假设的入口。比如，多卡训练中 NCCL 时间增加可能与通信量、rank 不平衡、链路异常或计算和通信未能重叠有关；decode 对显存访问较敏感也不代表所有模型、batch 和 serving runtime 都是 HBM-bound。每一种结论都要绑定实际工作负载和测量区间。

## 4.7 从症状到证据：带宽瓶颈的诊断顺序

可以按下面的顺序逐步缩小问题：

1. **固定任务和时间窗口。** 记录模型、精度、batch/序列长度、并行方式、软硬件版本，以及要解释的是 step time、token 吞吐还是某次数据传输耗时。先排除 workload 变化造成的假比较。
2. **在时间线上找等待位置。** 将设备计算、host-device 复制、GPU 间通信、CPU 数据准备和 checkpoint 等阶段放在同一时间轴上。确认 GPU 是否真的在等待搬运；“GPU 利用率低”单独不能指出是 HBM、PCIe、网络还是数据加载。
3. **核对拓扑与能力。** NVIDIA 系统可用 `nvidia-smi topo -m` 查看 GPU、CPU、NIC 与 NUMA 的连接关系，用 `nvidia-smi topo -p2p p` 或 `-p2p n` 查询 PCIe 或 NVLink P2P 能力。[nvidia-smi 文档](https://docs.nvidia.com/deploy/nvidia-smi/index.html#topology)定义了这些视图的含义。它们告诉你系统报告了什么连接和能力，不是带宽测试。
4. **观察链路活动，但确认工具边界。** [Nsight Systems GPU Metrics](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics)可采集 PCIe、NVLink 和 GPU memory bandwidth 等设备级指标；支持的平台、权限和指标集依版本而异，而且设备级数据不一定说明哪个进程造成了流量。DCGM 的[拓扑与 NVLink 视图](https://docs.nvidia.com/datacenter/dcgm/latest/learn/core-services/topology-and-links.html)可区分拓扑、端口状态、遥测和主动诊断，拓扑本身不会预测应用性能。
5. **对可疑路径做有边界的微基准。** NCCL 文档建议用 [nvbandwidth](https://github.com/NVIDIA/nvbandwidth)测量 GPU 对之间的可用带宽。微基准有助于确认某个路径是否异常，但它不会自动代表真实任务在并发争用和调度下的表现。
6. **改动后用原 workload 复测。** 保持输入形状、设备、软件版本和计时范围一致，比较变更前后的端到端指标和关键阶段。如果性能未按假设变化，就回到证据继续排查。

## 4.8 按瓶颈位置选干预，并看清代价

| 观测证据 | 可验证的方向 | 可能的干预 | 需要一并评估的代价 |
| --- | --- | --- | --- |
| 工作集无法放入设备内存 | 统计各类状态的峰值及其生命周期 | 分片、activation checkpointing、减小 batch/context、卸载或量化 | 额外重算、通信、精度变化，或向 CPU/网络/存储转移压力 |
| 数据在 GPU 上反复读写，目标 kernel 显示内存侧受限 | 结合访问模式、bytes moved、kernel 时间和 profiler 指标 | 提高数据复用、减少不必要的搬运、使用适合算子的实现 | 可能增加计算、临时存储或实现复杂度；必须针对该 kernel 复测 |
| host-device 复制或等待暴露在关键路径 | 对照时间线、复制量、尺寸和频率 | 合并小传输、减少往返、在适用条件下使用 pinned/异步复制 | pinned memory 资源有限；异步传输还需检查依赖和并发能力 |
| GPU P2P 不可用或某些路径异常 | 检查 P2P 能力、拓扑、link 状态、系统配置，并做路径基准 | 修复兼容的驱动/平台配置，或调整通信组的映射 | 改配置可能影响隔离、虚拟化或其他任务；需按平台支持要求操作 |
| 多卡任务的通信阶段占用关键路径 | 检查通信量、rank 耗时差异、通信库记录和 GPU 拓扑 | 调整并行切分或通信组、尝试计算通信重叠 | 可能改变显存占用、负载平衡、容错和单卡计算效率 |
| 数据加载或 checkpoint 慢 | 分别测量本地盘、共享存储、主机预处理和网络阶段 | 改善缓存、局部性、并发读取或保存策略 | 会消耗额外内存/存储空间，影响其他租户，或增加恢复复杂度 |

干预是候选项，不是处方。尤其是 offload、GPUDirect 或更换互联方式，只有在对应路径确实处于瓶颈位置、目标平台支持且复测有效时，才能说明它解决了当前问题。机间网络和存储问题分别进入第 8、9 章的诊断范围。

## 4.9 案例：多卡任务吞吐没有随 GPU 数量增长

假设一项张量并行训练任务从少量 GPU 扩展到更多 GPU 后，端到端吞吐增长有限。这个现象还不能说明“带宽不够”，因为新增 GPU 也会改变并行切分、通信量、rank 同步和负载平衡。

先对齐两次运行的模型、batch、精度、软件版本和计时区间，再看代表性训练 step 的时间线。如果通信阶段出现在关键路径上，下一步检查通信组内 GPU 之间的拓扑和 P2P 能力，并观察各 rank 的等待是否一致。若拓扑报告某些通信对走较长 PCIe 路径，可针对这些 GPU 对做带宽测量；若拓扑正常，则继续看 collective 的数据量、同步频率及计算通信重叠，而不是直接归因于链路规格。

只有当证据指向通信路径或映射时，才尝试按拓扑重新安排通信组、调整并行策略或改进重叠。随后使用同一个训练 workload 复测吞吐、step time 和通信暴露情况。如果修正没有改善关键路径，就撤回这个假设并检查其他阶段。此案例展示的是排查顺序，不代表某种拓扑或调整在所有集群上都有效。

## 4.10 面试问题与练习

### 问题一：显存容量和显存带宽有什么区别？

回答应说明容量描述可驻留工作集大小，带宽描述一段时间内的数据移动能力；容量不足可能限制模型、batch 或上下文，带宽不足则可能影响数据供给速度。两者需要分别测量和解释。

### 问题二：PCIe 一定比 NVLink 慢，NVSwitch 一定能让所有通信变快吗？

回答应先指出接口/设备名称不足以确定实际路径。要确认具体系统拓扑、GPU 对的 P2P 状态、软件和驱动支持，再观察通信在 workload 时间线中的位置并测量。NVSwitch 属于某些系统配置，不是所有 GPU 都具备的功能。

### 问题三：GPU 利用率低时，如何判断是否为带宽瓶颈？

先固定任务阶段和时间窗口，再检查计算、host-device 复制、GPU 间通信、数据加载和同步是否重叠或串行；利用拓扑视图和链路指标提出假设，必要时用微基准核对路径，最后在原任务上复测。不能从利用率单值直接推断根因。

### 练习一：画出一次训练 step 的数据路径

标出训练数据、host memory、GPU device memory、GPU 间通信和 checkpoint 路径。对每条边写出要测的数据量、方向、耗时和工具，并指出哪些环节可能并行。

### 练习二：为一次 PCIe 传输设计测量记录

说明设备型号、主机拓扑、复制方向、数据大小、传输次数、同步方式、计时范围和并发条件；解释为什么不能把一次微基准直接当成训练任务的端到端吞吐。

### 练习三：分析多卡扩展效率下降

列出至少三种不同假设，例如通信暴露、GPU 对拓扑差异、rank 负载不平衡或数据供给不足。为每个假设分别写出所需证据，以及如果证据不支持该假设，下一步查什么。

## 4.11 本章小结

1. 显存容量说明工作集能否驻留；带宽、延迟和有效吞吐描述不同的性能因素。
2. HBM 是一些加速器使用的本地高带宽内存实现，具体容量与带宽随产品和代际变化。
3. PCIe、NVLink、NVSwitch 和 GPUDirect 描述不同层次的连接或数据路径能力；平台拓扑、驱动、配置和负载共同决定实际表现。
4. 诊断瓶颈要对齐 workload 与测量口径，组合使用时间线、拓扑、链路状态和针对性基准。
5. 优化要从证据指向的路径出发，评估它是否把压力转移到其他资源，并用相同 workload 复测。

下一章讨论 GPU 利用率、MFU、HFU 与训练效率指标，进一步说明怎样衡量算力是否转化为有效训练进展。
