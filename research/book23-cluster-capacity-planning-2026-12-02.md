
# Book 23 集群容量规划研究记录

- 日期：2026-12-02
- 范围：第 15 章 GPU 数量、训练/推理服务容量、网络、存储、有效利用率和规划反馈
- 检索口径：官方 benchmark/tool documentation 与 framework docs；benchmark 结果只在其明示的 workload/system/metric 条件内使用。

## GPU 与训练能力测量

[NVIDIA DCGM Profiling](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html) 将 SM/计算、显存、PCIe 与 NVLink profiling 指标用于持续设备级观察。它们是区间平均计数器，不是 kernel trace；SM activity 的“active”也不保证正在产生有效训练工作。应将 DCGM 与训练框架吞吐、step time、通信/数据阶段和有效工作单位关联。

[MLPerf Training](https://mlcommons.org/benchmarks/training/) 按模型/数据集及目标质量测量训练墙钟时间，并按规则多次测量；其页面提醒结果有运行间变异，且 Closed/Open division 的可比性不同。它是标准化参考，不等于目标工作负载在自有集群上的容量保证。

GPU-hours 估算适合作为规划窗口的平均需求：单任务 GPU 数 × 运行小时 × 任务数得到 GPU-hour。将该需求除以每张 GPU 的规划可服务小时，可估算平均卡数；这需要注明 GPU 型号/性能口径、时间窗与可服务时间比例，并且不能代替并发峰值、任务 deadline、gang 和资源形状模拟。

## 集合通信网络测量

[NVIDIA NCCL Tests README](https://github.com/NVIDIA/nccl-tests/blob/master/README.md) 支持在单机或多进程、多节点、多 GPU rank 上运行 collective 性能测试。测试结果受 rank 数、消息尺寸、进程映射、GPU/NIC/交换机拓扑和软件栈影响。

[NCCL Tests Performance Notes](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md) 区分 `algbw = S/t` 与 `busbw`，后者按 collective 类型和 rank 数作修正，不能把算法带宽、总线带宽和网卡线速当成同一个量。可使用同一 rank 数、消息大小、collective 与放置方式做基准对比，再结合目标训练作业的 trace/step time 判断。

## 存储与 Checkpoint 测量

[MLPerf Storage](https://mlcommons.org/benchmarks/storage/) 将存储 workload 按训练数据供给、checkpoint、KV cache 和向量工作负载区分；页面明确不同 workload 结果并非彼此可直接比较。最新 v3.0 支持不同 I/O 路径和代表性 workload。其 accelerator-feeding 指标是 benchmark 定义，不应被简化成所有自有任务的统一存储门槛。

[PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) 支持多个 rank 并行保存/加载并允许 load-time reshard；checkpoint 可由每个 rank 产生多个文件。其异步保存先进行 staging，再后台写出；当前文档对若干异步能力标注 experimental。容量估算应观察总 payload、实际文件/元数据行为、staging CPU/内存和写入窗口。

## 推理容量与资源供给

[Google SRE Production Services Best Practices](https://sre.google/sre-book/service-best-practices/) 用持续负载测试建立资源与服务能力的关系，并要求对服务过载行为进行验证。本文据此把推理单副本能力定义为目标输入/输出分布、并发和延迟 SLO 下的实测服务率，而非理论 token/s 或平均 QPS。

推理请求含 prompt、生成和并发状态，单一平均 QPS 不能覆盖长上下文、长输出或峰值组合。文中示例只在明确假设的测量分布与服务目标内计算副本估计，并另列失效/维护余量。

## 尚需按目标环境验证

- SKU、驱动、CUDA/NCCL、网络拓扑、通信库和 rank placement 会改变 GPU/网络基准结果。
- 训练 GPU-hours 不编码任务并发、deadline、异构 GPU、gang、队列策略和碎片。
- 网络字节量/时间是平均下界；collective burst、拥塞、overlap、rank skew 和外部流量需要端到端测量。
- 存储字节/时间不覆盖元数据、缓存命中、解码、随机访问、并发和 tail latency。
- 推理副本数依赖同一模型版本、serving runtime、量化/并行方案、请求分布、KV 状态和 SLO 的压力测试。
- DCGM 设备 activity、框架吞吐和业务成功工作量是不同口径，不能互相代替。

## 2026-12-08 补充核验：工作负载、实测容量与集群反馈

- 检索日期：2026-12-08。
- 范围：复核 GPU 训练/在线服务的需求估算边界、网络/存储基准口径、设备 activity 解释和生产容量反馈。检索主题包括 GPU cluster capacity planning workload shape、NCCL Tests bandwidth metrics、MLPerf Training/Storage、DCGM profiling、PyTorch Distributed Checkpoint、SRE demand forecasting，以及异构 GPU 集群的生产工作负载研究。
- 证据口径：官方文档用于接口/指标/benchmark 规则；系统论文只支持其公开 trace 和作者观察；SRE 指南用于一般容量运营原则，不把特定服务的冗余规则直接外推为 GPU 集群固定余量。

### 网络与训练基线

- NVIDIA, [nccl-tests: Performance reported by NCCL tests](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)，GitHub 主分支页面，检索日期 2026-12-08。文档说明操作耗时适合看小消息的固定开销；算法带宽按测试数据量除以耗时；bus bandwidth 按 collective 类型和 rank 数对算法带宽作修正。支持解释测试输出的口径及不可混用性，不支持把某个 NCCL Tests 结果直接当成所有训练作业或物理链路的容量保证。链接指向可变主分支，复现实验应同时记录构建与软件版本。
- MLCommons, [MLPerf Training](https://mlcommons.org/benchmarks/training/)，页面检索日期 2026-12-08，页面显示 benchmark v6.1 为当前可用版本。基准任务由 dataset 与 quality target 定义，以达到目标质量的墙钟时间衡量，并提示重复测量仍存在变异。支持用来说明比较性能必须固定任务和目标，不支持替代自有集群压测或预测生产结果。

### 存储与 checkpoint 工作负载

- MLCommons, [MLPerf Storage v3.0 Results](https://mlcommons.org/benchmarks/storage/)，页面检索日期 2026-12-08。训练存储工作负载涵盖大文件顺序读取与带宽压力，也涵盖小文件随机读取、文件打开率与元数据压力；checkpoint 测试包含大规模并发写入及恢复读取。支持“存储 workload 不只由峰值顺序带宽决定”这一判断；具体数字只属于页面声明的模型、客户端、并发和 benchmark 规则，不能移作目标集群阈值。
- PyTorch, [torch.distributed.checkpoint 2.15](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html)，文档检索日期 2026-12-08。DCP 支持多 rank 并行保存/加载和加载时 reshard，checkpoint 可产生多文件；这些能力不意味着所有模型状态、并行变化和存储 backend 组合都无需验证。容量规划仍须实测目标状态结构、分片、文件数、staging、写入确认和恢复路径。

### 指标与容量反馈

- NVIDIA, [DCGM Feature Overview](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html)，latest 文档页面检索日期 2026-12-08。Profiling 指标按采样窗口汇总；SM activity 的定义可能把等待内存请求的 warp 也计为 active，默认采样为 1Hz，文档描述的最小可配置间隔为 100ms。支持把指标视为区间硬件观察，并与框架吞吐、等待阶段和工作产出配合分析；不支持将 activity 直接解释为有效工作比例或容量利用率。latest 页面会更新，生产诊断需以集群安装版本文档和实际配置为准。
- Google, [Site Reliability Engineering: Production Services Best Practices — Capacity Planning](https://sre.google/sre-book/service-best-practices/)，在线书章节，检索日期 2026-12-08。建议对照预测与实际、用负载测试建立资源和服务能力关系、覆盖计划维护与非计划故障，并定义过载时的降级策略。其 N+2 示例服务的是特定生产服务可靠性目标，不能转写为所有 GPU 集群都需预留两台或固定百分比。
- Weng et al., [MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters](https://www.usenix.org/system/files/nsdi22-paper-weng.pdf), NSDI 2022。研究分析 Alibaba PAI 2020 年 7–8 月、6,742 张 GPU 的公开 trace，报告训练/推理混合、异构设备、locality/gang 要求、等待和利用率等现象。支持在容量模型中保留工作负载形状、异构匹配和队列数据；研究时间、平台和 workload 有边界，不能将其具体比例或结论直接外推为当前其他公司的需求预测。

### 尚待环境验证

- GPU 型号、网络 fabric、rank placement、软件版本及实际请求分布仍需目标环境测量。
- 教学示例中的 GPU-hours、服务率、样本字节数与 checkpoint 窗口均为假设输入，不是生产基线。
- 公开 benchmark 的 workload 设计有助于选择测试维度，但目标集群仍需使用自己的数据访问、作业形状、维护窗口和故障路径复核。
