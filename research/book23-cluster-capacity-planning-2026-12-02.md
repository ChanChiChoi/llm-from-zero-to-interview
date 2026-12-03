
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
