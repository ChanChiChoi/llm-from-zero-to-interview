# 第十四册第七章：分布式训练实践锚点研究

## 检索范围

- 日期：2026-12-02。
- 平台：PyTorch 官方文档与教程、PyTorch 官方博客；通过网页搜索发现资料，再打开固定版本文档和原始页面核对。
- 问题：用小白可追踪的实际更新解释 DDP 的副本、数据分片、梯度同步和更新；核对 `DistributedSampler`、梯度累积、有效 token 分母、每 rank 显存账本及挂起诊断的实现边界。
- 检索词包括：`DistributedDataParallel backward hooks gradient averaging input partitioning`、`DistributedSampler drop_last set_epoch padding repeated indices`、`DDP tutorial one process model replicas`、`monitored_barrier TORCH_DISTRIBUTED_DEBUG`、`DDP bucket communication overlap throughput`、`distributed training DDP debugging`。
- 来源选择：PyTorch 2.15 固定版本文档用于 API 与实现事实；官方入门教程和工程博客用于教学顺序与排障入口。没有找到与本章具体训练配置相匹配的性能实验，因此不引入加速百分比或显存实测数字。

## 核对结果与证据边界

### DDP 的每 rank 副本、数据责任与梯度更新

- [PyTorch 2.15 `DistributedDataParallel` API](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)说明 DDP 围绕各模型副本同步梯度；它不会切分输入，数据分片由用户或 sampler 负责。每个进程通常独占一张 GPU。API 说明参数不在每一步广播，标准同步依靠相同初始状态、归约梯度和各 rank 相同的 optimizer 更新；buffer 的同步行为另有定义。API 还指出 `ZeroRedundancyOptimizer` 可以减少每 rank optimizer state，因此“普通 DDP 每 rank 保留完整 optimizer state”须限定为未分片 optimizer。
- [PyTorch 2.15 DDP design note](https://docs.pytorch.org/docs/2.15/notes/ddp.html)说明 reducer 在参数梯度上注册 autograd hook；梯度 ready 后按 bucket 发起异步 all-reduce，默认求 rank 平均，并尝试与 backward 计算重叠。参与进程的 collective 顺序必须匹配，否则可能得到错误或挂起。
- [DDP 入门教程系列（PyTorch Tutorials 2.15）](https://docs.pytorch.org/tutorials/beginner/ddp_series_intro.html)从单机脚本逐步到单机多卡、容错、多机以及 minGPT 示例，适合作为本文正文之后的实践学习入口。它支持“逐步扩展训练任务”的教学路线，不证明某种教材编排对所有读者都有普遍学习效果。
- 两卡标量更新是明确标记的教学简化：令初始参数为 $2$、输入为 $1$、单样本损失为半平方误差、学习率为 $0.1$；rank 0 的标签为 $[0,2]$，rank 1 为 $[1,3]$。四个样本梯度为 $[2,0]$ 和 $[1,-1]$，本地均值为 $1$ 和 $0$，DDP rank 平均为 $0.5$，更新后参数为 $1.95$。该算例假设标准 DDP 平均、两 rank 样本数相同且 optimizer 更新一致；它用来手算梯度路径，不是 PyTorch 实测或性能结果。

### `DistributedSampler` 与 `no_sync()`

- [PyTorch 2.15 `DistributedSampler` 文档](https://docs.pytorch.org/docs/2.15/data.html#torch.utils.data.distributed.DistributedSampler)说明所有 rank 使用相同 seed 来生成对齐的 shuffle；`drop_last=True` 截尾以便等分，`False` 补索引以补齐各 rank 长度，因而可能重复尾部索引；每轮开始应调用 `set_epoch()` 以改变 shuffle 顺序。
- [PyTorch 2.15 DDP API 的 `no_sync()` 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel.no_sync)说明上下文内累积梯度、退出后的第一个 backward 再同步；forward 也必须包含在上下文内。它减少中间累积步的梯度通信，不自动修正 loss 分母或尾窗口权重。
- 若各 rank 有效 token 数不等，对各自 token mean loss 做 rank 等权平均一般不等于全局 token mean。对标准 DDP 平均，可在本地对 `loss_sum` 乘 $W/T_{\mathrm{global}}$ 后 backward，使归约结果等于总 loss sum 除以全局有效 token 数。该式依赖默认 rank 平均；通信 hook、自定义 trainer 缩放和其他并行组应按实际 reduction 重新推导。算例 $4$ 个 token、mean loss $2$ 与 $16$ 个 token、mean loss $1$ 得到 rank 等权值 $1.5$、token 等权值 $1.2$；这些是设定值的手算结果。

### 每 rank 显存与故障定位

- 标准 DDP 加普通未分片 optimizer 时，各 rank 有完整参数、梯度和 optimizer state；DDP 本身没有对这些状态分片。激活、通信 bucket、临时张量和本地输入应另入账。这个张量账本只用于建立峰值组成，不等于 allocator 保留值、`nvidia-smi` 数字或实际峰值测量；ZeRO optimizer、FSDP 和其他状态分片会改变组成。
- [PyTorch 2.15 `torch.distributed` debugging 文档](https://docs.pytorch.org/docs/2.15/distributed.html#debugging-torch-distributed-applications)说明 `monitored_barrier()` 可通过 timeout 报告未确认的 rank，host-side 实现需要 Gloo process group；`TORCH_DISTRIBUTED_DEBUG=INFO/DETAIL` 可增加日志和同步检查，而 `DETAIL` 可能影响性能，适合排障期间使用。
- [PyTorch 官方 Trace Analysis 实践文章](https://pytorch.org/blog/trace-analysis-for-masses/)以 GPU 训练性能调试为主题，提供把计算、通信活动映射到 trace 的入口。本文仅把它作为 profiler 延伸阅读，不从该文推广任何加速数字或特定集群结论。
- [PyTorch 官方 DDP straggler 文章](https://pytorch.org/blog/straggler-mitigation/)指出同步 DDP 会等待慢 rank，最慢 worker 可成为吞吐瓶颈。这支持章节按 rank 比较 batch/序列长度和 step 时间的排查方向；文章提出的层级 SGD 不是本章入门范围，也不能据此推断所有任务的 straggler 来源。

## 未纳入本章的范围

- bucket 大小、collective 算法、网络拓扑和多机吞吐没有脱离具体模型、硬件、网络、版本与负载的通用最佳配置；本章只说明机制并要求目标环境实测。
- 更高阶的 tensor/pipeline/expert parallel、生产级网络优化、PyTorch 新版 flight recorder 和生产集群调度不属于本章入门目标；只在后续书册或当前版本文档中继续。
- 官方教程和工程博客可支持其报告的课程路径、实现说明或经验观察；它们不构成独立学习效果实验，也不能支持未测量的跨硬件性能比较。
