# 第 23 册第 4 章：显存与互联路径研究记录

- 检索日期：2026-12-01
- 研究问题：如何向 AI Infra 读者解释设备内存容量与带宽、HBM、PCIe、NVLink/NVSwitch 和数据传输瓶颈；哪些观察工具能验证拓扑和实测表现；旧稿中的绝对化接口比较、统一审计分数和玩具演示应如何校正。
- 研究范围：章节正文相关机制、术语、工具能力边界和教学组织。未读取仓库 PDF，未构建 PDF。

## 主要发现

1. 不能从互联名称直接推出应用性能。NVIDIA NCCL 文档说明 GPU P2P 可在拓扑与驱动允许时经 NVLink 或 PCIe，且系统配置、虚拟化、IOMMU/ACS 等会影响通信能力；拓扑图与 P2P 能力矩阵是排查入口，不等于带宽测量。
2. HBM 容量和 HBM 带宽是不同约束。HBM 属于具体加速器平台使用的设备内存实现；容量关系到工作集能否驻留，带宽和访问模式关系到数据供给。容量、带宽、延迟和应用吞吐不能混用。
3. 主机与设备内存分离时，复制和往返有成本。CUDA Best Practices 建议减少不必要的 host-device 传输、合并小传输；pinned memory 可提高传输能力并支持异步/重叠路径，但它是稀缺资源，过量使用会降低系统性能，是否重叠取决于设备能力与 stream/内存条件。
4. NVLink/NVSwitch 拓扑具有产品代际和配置边界。NVSwitch 可将多条 NVLink 组织为 GPU 交换 fabric；不同 HGX/DGX 代际的 GPU 与 NVSwitch 数量、链路映射不同。应解释结构与拓扑概念，而不把旧系统拓扑或标称链路数字当成通用值。
5. 拓扑与计数器不能代替 workload 测量。`nvidia-smi topo` 能展示 GPU、NIC、CPU/NUMA、PCIe/NVLink 关系与 P2P 能力；DCGM 可报告已知拓扑、链路状态或遥测字段，但其拓扑视图不能预测应用性能，也不自动证明链路在负载下有效。Nsight Systems 可采集 PCIe、NVLink 和 GPU memory bandwidth 等设备指标；其设备级数据可能不包含进程归属。NCCL 文档建议用 nvbandwidth 测量 GPU 对之间的可用带宽。
6. 性能诊断应闭环进行：先固定 workload 与口径，确定时间区间和路径假设，观察时间线/拓扑/链路状态，必要时用针对性微基准验证，再改动并以同口径复测。课程材料也把 performance 分析组织为计算、内存与通信的组件级成本分析；具体产品行为仍以目标系统文档与实测为准。

## 来源与证据边界

### NVIDIA CUDA Programming Guide — Programming Model

- URL：<https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html>
- 支持：CPU host 与 GPU device 及其内存概念；host 可调用 CUDA API 复制数据、启动设备代码；CPU-GPU 互联可依系统为 PCIe 或 NVLink；GPU 物理布局会随架构变化。
- 边界：CUDA/NVIDIA 编程模型文档，不能外推为所有厂商设备统一的硬件实现。

### NVIDIA CUDA C++ Best Practices Guide 13.5

- URL：<https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/>
- 支持：host/device 分离内存时传输成本重要；减少不必要的来回复制、合并小传输；pinned memory 的收益、异步/重叠使用条件与资源代价。
- 边界：示例数值来自特定旧代 PCIe/GPU，仅使用机制建议，不引用这些数值作为当前链路性能；实际收益由设备、传输形状和程序条件决定。

### Micron HBM3E Product Brief

- URL：<https://www.micron.com/products/memory/hbm/hbm3e>
- 支持：作为供应商实例说明 HBM 使用宽 I/O、堆叠 DRAM/TSV 与先进封装来提供较高带宽和较小封装占用。
- 边界：Micron 产品材料用于 HBM3E 实例，不用于作跨厂商排名，也不据此声称每个 GPU 都有 HBM。

### NVIDIA NCCL User Guide 2.32 — GPU Troubleshooting

- URL：<https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html>
- 支持：NCCL 使用 GPU Direct/P2P；GPU 之间可在硬件拓扑和驱动允许时经 NVLink 或 PCIe；`nvidia-smi topo -p2p` 用于查看 P2P 状态；`nvbandwidth` 用于测量 GPU 间可用带宽；配置和 IOMMU/ACS 可能导致能力缺失或性能异常。
- 边界：NVIDIA GPU/NCCL 与特定部署方式的诊断文档；IOMMU/ACS 操作依系统、虚拟化和安全要求处理，章节只用于证据识别，不给全局配置指令。

### NVIDIA nvidia-smi Documentation — Topology

- URL：<https://docs.nvidia.com/deploy/nvidia-smi/index.html#topology>
- 支持：`nvidia-smi topo -m`、`-gpu`、`-nic`、`-p2p` 等拓扑/能力视图，可检查 PCIe/NVLink、NUMA、GPU/NIC 关系。
- 边界：描述系统暴露的连接与 affinity，不是链路带宽基准，也不保证显示连接等于应用正使用的路径。

### NVIDIA DCGM Documentation — Topology and NVLink

- URL：<https://docs.nvidia.com/datacenter/dcgm/latest/learn/core-services/topology-and-links.html>
- 支持：区分已知 GPU 拓扑关系、当前 NVLink 端口状态、错误计数、流量/错误遥测与主动诊断；明确拓扑信息不能预测应用性能或测量带宽。
- 边界：DCGM 的实体、字段、支持设备与遥测节奏依版本和硬件而变。

### NVIDIA DCGM Documentation — NVSwitch and ConnectX

- URL：<https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/nvswitch.html>
- 支持：NVSwitch 用于超过直接 GPU-GPU NVLink 拓扑的交换连接；可用于检查预期 switch/link 是否被发现、链路状态和错误/流量。
- 边界：仅讨论支持的 NVIDIA 系统与 DCGM 能力，不代表其他 vendor 的互联架构。

### NVIDIA Fabric Manager User Guide

- URL：<https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/>
- 支持：不同 HGX/DGX 代际具有不同 GPU 与 NVSwitch 数量和 NVLink 拓扑；说明不能将某代拓扑外推到全部产品。
- 边界：产品和代际特定资料；正文不照搬固定链路数/带宽作为通用规格。

### NVIDIA Nsight Systems User Guide

- URL：<https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics>
- 支持：GPU Metrics 可观测 PCIe、NVLink 和 GPU memory bandwidth 等设备 IO throughput，也支持查看 GPU 计算活动。
- 边界：功能受平台与硬件支持影响，部分设备指标要求权限，设备级信息不能自动说明具体进程/上下文的因果责任。

### NVIDIA GPUDirect RDMA Documentation 13.5

- URL：<https://docs.nvidia.com/cuda/gpudirect-rdma/>
- 支持：第三方设备到 GPU 的 P2P 表现受共享 root complex、PCIe 路径、平台兼容性、IOMMU 与实现影响；“少一次 CPU bounce”不等于无条件适用或一定更快。
- 边界：GPUDirect RDMA 的平台与驱动条件细节随 CUDA/硬件/系统版本变化；本章只概述能力与验证边界。

### UC Berkeley Scalable AI, Spring 2026, Lecture 2

- URL：<https://scalable-ai.eecs.berkeley.edu/S2026/>
- 课程讲义：<https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture2.pdf>
- 支持：将模型性能分析拆为计算、内存与通信成本，使用指定工作负载和 roofline/测量来形成可检验假设。
- 边界：课程材料是教学组织和概念解释来源，不是厂商互联规格，也不直接支持某一系统的性能结论。

## 对章节修订的影响

- 将“带宽瓶颈审计评分”及 16 个虚构 bad case 移除，换成带单位的有效吞吐口径、诊断顺序和证据边界。
- 将“PCIe 不适合高频 GPU 张量通信”“NVSwitch 一定更均匀/更快”等绝对结论改成拓扑、代际、软件栈与负载条件下的可验证假设。
- 删除将 HBM、PCIe、NVLink 和网络标称带宽直接拼成时间估算、但未说明单向/双向口径与争用的 toy 数字演示。
- 区分容量不足与带宽受限；保留训练/推理对象的简要对照，不重复详细 KV cache 模型和第 5 章效率指标。
- 将观察工具写成各自回答的问题与边界，禁止把拓扑图或利用率单指标当作瓶颈根因。

## 2026-12-08 正文精修补充核验

本轮围绕“多卡训练扩容后为什么没有按预期提速”重新核对数据路径、GPU P2P、拓扑工具和直连 I/O 能力，并加入可追踪的教学路径。案例未在集群上运行，不报告真实吞吐。

1. **拓扑视图和 P2P 能力矩阵不是带宽测试。** [当前 nvidia-smi topology 文档](https://docs.nvidia.com/deploy/nvidia-smi/index.html#topology)说明 `nvidia-smi topo -m` 可以展示 GPU/NIC 连接与 CPU/memory affinity；`nvidia-smi topo -p2p <capability>` 报告 PCIe (`p`) 或 NVLink (`n`) 等 P2P 能力。[NCCL 2.32.3 GPU troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html)确认 GPU 间可在拓扑和驱动允许时走 PCIe 或 NVLink，并说明 VM/container 配置等可能导致 P2P 失败或性能问题。
2. **DCGM 需要区分拓扑、端口状态和实测。** [DCGM Topology and NVLink 文档](https://docs.nvidia.com/datacenter/dcgm/latest/learn/core-services/topology-and-links.html)明确指出拓扑只反映 DCGM 已知关系，不能预测应用性能、证明所有链路当前 active 或测量带宽；端口状态和主动诊断是单独的证据。
3. **Nsight Systems GPU Metrics 依硬件而异。** 当前 [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics)列出 PCIe 与 NVLink 相关计数和带宽字段，并在指标表中注明支持的 GPU 型号。采集能力、权限和范围须按目标设备/工具版本核对；设备指标要关联到 workload 的时间线，不能直接归因具体进程。
4. **host-device 优化有条件及资源代价。** 当前 [CUDA C++ Best Practices Guide 13.5](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)支持减少来回复制和合并小传输；pinned memory 有助于较高 host-device 传输带宽，但属于稀缺主机资源；异步传输要求 pinned memory，重叠还依赖设备能力、stream 和依赖设置。
5. **GPUDirect RDMA/GDS 依赖具体平台。** [GPUDirect RDMA overview](https://docs.nvidia.com/cuda/gpudirect-rdma/)说明它提供 GPU 与第三方 peer device 间的 PCIe DMA 路径，并受共享 PCIe root complex 等条件限制。[GPUDirect Storage overview](https://docs.nvidia.com/gpudirect-storage/)支持 storage-to-GPU DMA 路径说明；[O_DIRECT requirements](https://docs.nvidia.com/gpudirect-storage/o-direct-guide/gpudirect-storage-requirements.html)与[功能概览](https://docs.nvidia.com/gpudirect-storage/overview-guide/functional-overview.html)说明文件系统、驱动、对齐和配置会影响直达路径，条件不足时可使用经过 CPU bounce buffer 的兼容回退。不能据 API 可用推断每次 I/O 都 direct 或有收益。
6. **微基准是定位路径的局部证据。** 当前 [NCCL 2.32 performance/tuning 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/performance_and_tuning.html)建议组合拓扑、P2P 检查和 `nvbandwidth` 测试 GPU 设备间通信；[NVIDIA GB200 NVL Multi-Node Tuning Guide: Benchmarking](https://docs.nvidia.com/multi-node-nvlink-systems/multi-node-tuning-guide/measuring-performance.html)说明 NVBandwidth 测量 host/GPU 与 GPU/GPU 传输，而 NCCL-tests 检查集合通信。它们都不能代表完整模型训练 workload。
7. **NVLink/NVSwitch 的描述仍限定在 NVIDIA 产品。** [NVIDIA Fabric Manager User Guide](https://docs.nvidia.com/datacenter/tesla/fabric-manager-user-guide/)将 NVLink 描述为 GPU 间互联，并说明 NVSwitch 将多条 NVLink 连接组织为交换结构；具体系统 topology 和版本边界不作行业通用推论。
8. **CPU/NUMA affinity 可能影响通信测量与任务时间。** 同一份 [NCCL performance and tuning 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/performance_and_tuning.html)指出错误的进程 CPU 与 memory placement 会严重影响性能，建议结合 `nvidia-smi topo -m` 和 `lscpu --extended=CPU,NODE,SOCKET,CORE` 检查 GPU、NIC、CPU 和 NUMA locality。rank 绑定需按部署和启动器配置核验，不据此推断某种 affinity 在所有平台上最优。

### 正文结论边界

- 按容量、带宽、延迟和有效吞吐分别作定义；有效吞吐以同一测量边界的实际 payload 与耗时计算，说明方向、数据大小、并发、同步和重叠条件。
- 使用训练 step 的输入数据、主机/设备内存、GPU P2P、checkpoint 路径作为主支架，并以 prefill/decode 做负载对照。
- 诊断流程结合 workload 时间线、topology/P2P、链路状态和指标、路径 microbenchmark，再在原 workload 上复测。
- 本轮未使用任何真实 GPU 集群，没有运行 benchmark，没有提供链路或任务速度数据，也没有给通用的 direct I/O 配置建议。
