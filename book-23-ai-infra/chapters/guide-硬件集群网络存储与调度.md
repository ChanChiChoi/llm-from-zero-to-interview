# 第二章：硬件、集群、网络、存储与调度

训练和推理系统的有效性能来自计算、显存、网络、存储、拓扑和调度之间的共同约束。排障时先画资源路径，再分解时间和用量，最后用目标硬件的 profile、trace 与故障演练验证。本章提供跨资源的判断方法；具体平台与设备细节由后续章节展开。

## 2.1 从一项任务画出资源路径

一项训练任务的典型路径是：

~~~text
数据源 -> 存储/缓存 -> 数据加载 -> GPU 计算
       -> 卡间通信 -> checkpoint -> 调度与恢复
~~~

推理还会经过 tokenizer/template、排队、prefill/decode、请求状态、工具和输出传输。每一段都可能排队、限速或失败。不要把所有慢请求归因于 GPU，也不要把加速器利用率单独当作服务质量。

## 2.2 分解训练 step 与推理请求的时间

训练 step 可先按下式观察：

$$
T_{\mathrm{step}}
=T_{\mathrm{compute}}+T_{\mathrm{communication}}
+T_{\mathrm{input}}+T_{\mathrm{checkpoint}}+T_{\mathrm{stall}}.
$$

这是一种排查分组，不是严格可加的性能模型；计算和通信可能重叠。用 profiler 时间线检查每个阶段和同步点，而不是将重叠区间重复相加。

推理则拆队列、prefill、decode、工具等待与后处理，并分别报告 TTFT、TPOT/ITL、端到端延迟和取消。指标要按请求长度、任务类别、模型版本和并发分桶。

## 2.3 GPU、显存与设备互联分别解决什么

训练显存不仅有权重，也可能包含梯度、优化器状态、激活、通信缓冲和 workspace。数据并行、张量并行和流水线并行改变这些项目的放置和通信模式；具体预算需以模型、并行策略、框架和设备测量校准。

区分 GPU 内 HBM、主机到设备 PCIe、同机 GPU 互联和跨机 NIC/交换网络。设备计数相同不代表拓扑相同。NVIDIA DCGM 的连续 profiling 指标可以观察设备活动、显存和链路流量，但它们是区间聚合指标，不能单独指出某个 kernel 或代码行是瓶颈。[DCGM profiling](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)

## 2.4 集合通信：把算法假设写进估算

对 ring all-reduce，若每个 rank 上待同步数据大小为 $S$、参与 rank 数为 $N$，每个 rank 的发送与接收量可近似估为：

$$
V_{\mathrm{rank}}\approx
2\frac{N-1}{N}S.
$$

这是 ring 算法的教学估算，不是 NCCL 在任意拓扑、消息大小和版本下实际选择算法的保证。通信时间还受启动延迟、链路带宽、分块、拥塞、并发和计算重叠影响。NCCL 要求同一 collective 的各 rank 按一致的 count 和 datatype 参与；不匹配可能导致 hang、崩溃或数据错误。[NCCL Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)

排查通信瓶颈时关联 rank-to-device 映射、collective 时间、每 rank step、NIC/交换机错误与有效吞吐。平均带宽不能掩盖一个 straggler。

## 2.5 数据供给与存储吞吐

若有 $W$ 个 worker，每个 worker 每秒读取 $r$ 个样本，每样本解码后平均 $s$ 字节，平均读带宽下界可先估为：

$$
B_{\mathrm{read}}\ge Wrs.
$$

例如 $128$ 个 worker 各以每秒 $4$ 个样本读取、每样本解码后 $1$ MiB，则平均读取需求约为 $512$ MiB/s。这个教学例子未计 shuffle、预取、缓存、压缩、metadata 请求、并发竞争与尾延迟；真实需求要基于目标数据和存储压测。

NVMe 适合高速本地暂存，分布式文件系统支持共享访问，对象存储适合大规模持久 artifact；每种都要核对吞吐、请求速率、一致性、权限和恢复行为。训练数据、checkpoint、trace 和容器镜像应分别设计生命周期与清理策略。

## 2.6 拓扑是调度器必须理解的资源

训练通信组需要满足设备数量之外的拓扑条件：同机高速互联、NUMA、跨机网络域、交换机故障域和数据位置。任务请求八张卡，但若这八张卡分散在不兼容的拓扑，实际表现可能差于等待合适资源。

排查扩容回归时比较单卡、单机和多机的计算、通信、输入等待和 rank 偏差。同步训练的迭代进度会受到慢 rank 限制；定位时看分位数和时间线，不能只看集群平均值。

## 2.7 Worked example：扩容提升了吞吐还是效率

假设一个教学任务在8卡下每 step 处理16K token、耗时1.2秒；32卡下每 step 处理48K token、耗时2.4秒。总吞吐由约13.3K token/s升至20K token/s，但归一化的 token/GPU-s 从约1.67K降至0.625K。32卡方案吞吐更高，却使用了更多 GPU 时间；是否值得取决于墙钟目标、排队机会成本和每个有效结果的成本。

这些数字只是可复算的假设，不能描述实际集群。正式比较还要固定模型、数据、并行配置和有效训练 token，并记录失败重跑与资源分配时间。

## 2.8 Checkpoint：保存对象、提交和恢复

checkpoint 可能包含模型、优化器、scheduler、scaler、随机数、数据位置和并行状态；恢复要求目标代码和状态 schema 支持该组合。分布式 checkpoint 常由多个 rank 写入多个分片，不能把“文件存在”当成提交完成。

可把写入过程表达为：

~~~text
写临时分片 -> 校验 manifest/checksum -> 提交完成标记 -> 供恢复读取
~~~

设 checkpoint 总量为 $S$、目标存储的有效写带宽为 $B_w$，理想写入时间至少受 $S/B_w$ 约束；真实时长还包括 staging、元数据、并发竞争和校验。PyTorch Distributed Checkpoint 支持多 rank 并行读写，并提供加载时 resharding；其具体格式、状态转换和异步接口受 PyTorch 版本限制。[PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)

异步保存可减少训练线程的等待，但要定义 staging 状态、完成事件、失败处理和最近完整恢复点。抢占时读取已提交 checkpoint 的 step，而不是只看 worker 当前报告的 step。

## 2.9 调度准入、公平与抢占

调度器除 GPU 数量外，还要考虑显存、拓扑、CPU/内存、数据亲和性、quota、优先级、可恢复性和租户隔离。准入失败应保留请求资源、可用资源快照、策略版本与具体拒绝原因，让用户能区分卡数不足、拓扑不符、配额限制和碎片。

抢占能提高紧急任务的响应，但会造成 checkpoint I/O、重算、缓存冷启动和低优先级饥饿。可以用 aging、公平份额、恢复点新旧与任务剩余时间做决策，并在演练中验证队列尾部不会长期失去资源。

## 2.10 端到端排障与故障演练

当扩容后 step time 变慢，先对齐任务版本和时间窗口，再检查计算时间、collective、rank 最大值、输入等待、checkpoint、队列和设备健康。NVIDIA DCGM 诊断能测试特定硬件/链路健康，但诊断结果不等于负载性能证明，也不覆盖完整应用行为。[DCGM Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/dcgm-diagnostics.html)

故障演练覆盖 GPU 降速、rank hang、跨机链路异常、数据读取失败、checkpoint 半写入、抢占和对象存储不可用。每次记录检测、隔离、资源释放、最近完整恢复点、重复计算、恢复结果和人工介入。

## 2.11 验收指标和来源边界

至少联合看有效 tokens/s 或 samples/s、step time、通信/数据等待、GPU 与显存活动、checkpoint 完整性、恢复时间、队列等待、公平性及任务成功率。设备利用率只能描述设备活动，不能替代训练效率、模型质量或任务价值。

- [NVIDIA NCCL Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)：collective 参与约束和操作语义；通信性能依赖目标配置。
- [NVIDIA DCGM Profiling](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/profiling.html)与[Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/learn/modules/dcgm-diagnostics.html)：解释连续 profiling 和指定诊断能力的边界。
- [Kubernetes Device Plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)：设备插件的 Kubernetes 集成入口，不等同于整套多租户 GPU 调度器。
- [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)：PyTorch 当前分布式 checkpoint API 的版本化能力。

公式与数值均为待验证的教学估算，不代表任意集群的吞吐、成本或容错能力。性能结论必须绑定设备、拓扑、驱动、框架、数据和 workload；细节见本册[第3–15章](../目录.md)。
