# 第十九册第五章：分布式训练事故诊断证据

- 检索日期：2026-12-04
- 范围：rank 失步、collective hang、负载倾斜、checkpoint 重分片/恢复、FSDP 显存阶段与 GPipe bubble 的正文核验。
- 证据等级：PyTorch 及 NVIDIA 官方版本文档为实现/API 一手材料；GPipe NeurIPS 原论文为方法一手材料。
- 边界：文档说明公开接口与机制，不证明某目标集群的根因、性能或恢复正确性。章节里的 rank、token、耗时与 checkpoint 快照均是教学构造。

## 证据记录

| 事实/结论 | 一手来源与版本 | 可支持的范围 | 未验证边界 |
| --- | --- | --- | --- |
| PyTorch DDP reducer 要求各进程按相同顺序调用 all-reduce；顺序不匹配可能造成错误结果或 backward hang。 | [PyTorch 2.15 DDP 设计说明](https://docs.pytorch.org/docs/2.15/notes/ddp.html) | 说明 DDP 的 collective 顺序约束，以及顺序分歧的已知风险。 | 自定义 reducer、混合并行的 process group 组合需按具体训练循环检查。 |
| PyTorch 2.15 ProcessGroupNCCL 中 `TORCH_NCCL_TRACE_BUFFER_SIZE` 控制 flight recorder 环形缓存事件容量；`TORCH_NCCL_DESYNC_DEBUG` 用于辅助定位 collective desync 的 culprit rank；timeout dump 要求 trace buffer 大于 0。 | [PyTorch 2.15 ProcessGroupNCCL 环境变量](https://docs.pytorch.org/docs/2.15/torch_nccl_environment_variables.html) | 支持本章描述的调试变量及其配置前提。 | 调试轨迹和 culprit 辅助定位，不自动证明网络根因或修复进程。 |
| `monitored_barrier` 可以报告未进入 barrier 的进程；官方示例将未到达 rank 显示为异常信息。 | [PyTorch 2.15 distributed debugging](https://docs.pytorch.org/docs/2.15/distributed.html#debugging-torch-distributed-applications) | 支持在诊断阶段利用 barrier 定位未到达 rank。 | 不是恢复机制；应用版本、backend 和调试开销仍需结合环境验证。 |
| DCP 从多个 rank 并行存取 checkpoint，并支持 load-time resharding，从一种 cluster topology 加载到另一种；checkpoint 通常由多个文件组成。 | [PyTorch 2.15 Distributed Checkpoint](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html) | 支持“拓扑可重分片”及“不能用目录存在/文件数目推断单文件状态”的说明。 | DCP 只存取应用传入的 state；数据 cursor、任务进度等是否保存取决于应用状态定义。此点是从 API 输入/输出范围得出的工程推论。 |
| PyTorch FSDP2 `fully_shard` 会跨 data-parallel workers 分片参数、梯度和 optimizer state，并以 all-gather/reduce-scatter 等通信为代价。FSDP1 官方文档也描述 all-gather/reshard 的显存控制。 | [PyTorch 2.15 FSDP2](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)；[PyTorch 2.15 FSDP1](https://docs.pytorch.org/docs/2.15/fsdp.html) | 支持将显存问题分到参数重建、梯度同步、激活和保存等阶段进一步 profile。 | 真实峰值取决于 wrapping/sharding 策略、输入形状、预取、offload、checkpoint 和目标 GPU。 |
| torchrun 弹性作业中的 WORLD_SIZE 可能随节点加入/退出改变，文档要求不要硬编码 world size 假设。 | [PyTorch 2.15 torchrun Elastic Launch](https://docs.pytorch.org/docs/2.15/elastic/run.html) | 支持恢复时重新核对 rank/world size 和并行组，不能把 rank 当稳定数据身份。 | 实际 sampler、optimizer state 与数据游标迁移由训练应用负责定义和验证。 |
| GPipe 把输入 mini-batch 拆成 micro-batch；论文以 `O((K−1)/(M+K−1))` 描述理想 bubble overhead，并报告均匀分区/特定调度的实验结果。 | [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism, NeurIPS 2019](https://papers.neurips.cc/paper_files/paper/2019/file/093f65e080a295f8076b1c5722a46aa2-Paper.pdf) | 支持本章把 4 stage、2 micro-batch 的填充/排空估算写为约 60%，4 micro-batch 约 43%。 | 不可外推为任意 schedule 的实测利用率；不含 stage 不均、通信、重计算和显存限制。 |
| NCCL Troubleshooting 页面建议先缩小问题类别，再更改 NCCL 设置；其诊断路径分 GPU、网络、runtime、性能与日志等类别。 | [NVIDIA NCCL 2.32 Troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html) | 支持先收集证据、再做受控配置对照。 | 当前官网页面随 NCCL 版本更新；集群安装版本及具体配置需单独匹配。 |

## 计算复核

- 输入 token 的最大/最小比：16,384 / 4,096 = 4。
- 完整窗口 step 耗时为 880、910、940、1,760 ms；中位数为 (910 + 940) / 2 = 925 ms；rank 3 / 中位数约为 1.90。
- rank 3 通信时长占 step 时长：690 / 1,760 ≈ 0.392；在计算/通信 overlap 时，不等于关键路径上的纯通信比例。
- checkpoint expected {rank0, rank1, rank2, rank3}，saved {rank0, rank1, rank3, rank4}：缺 rank2、多 rank4，expected coverage = 3/4。
- GPipe 理想填充/排空估算：K=4、M=2 时 3/(2+4−1)=60%；M=4 时 3/(4+4−1)≈42.9%。

本记录保存外部技术事实和其边界；逐章改动过程、范围和静态验收只写入 `progress/`。
