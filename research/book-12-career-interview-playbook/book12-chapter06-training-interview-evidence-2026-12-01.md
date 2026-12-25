# Book 12 Chapter 6：训练面试的研究证据

本记录只保存本轮正文修订使用的外部知识与证据边界；章节修改范围和验收状态另记入 `progress/`。

## 数据混合与序列组成

- **Data Mixing Laws** 研究用样本混合预测语言模型表现，并在特定模型规模、token 预算和语料条件下验证方法。可支持“应在项目目标内做 mixture 实验”，不能支持跨模型、数据集和目标复用一个固定最佳比例。[ICLR 2025 论文页面](https://proceedings.iclr.cc/paper_files/paper/2025/hash/cc84bfabe6389d8883fc2071c848f62a-Abstract-Conference.html)
- ACL 2024 论文正式标题为 **Analysing The Impact of Sequence Composition on Language Model Pre-Training**。论文比较了预训练序列组成与文档内因果 mask；其关于跨文档上下文可能提供信号或造成干扰的观察限于论文实验的模型、数据和训练设置，不能外推为所有 packing 策略的普遍排序。[ACL Anthology PDF](https://aclanthology.org/2024.acl-long.427.pdf)

## 分布式训练、数值与恢复

- **PyTorch 2.15 DDP** 文档描述梯度 bucket 的 all-reduce 和与反向计算重叠的实现机会，并说明梯度同步语义。章节据此解释全局 token mean 的 rank 缩放；缩放结论是从 DDP 梯度平均与目标分母推导而来，具体实现仍须匹配 accumulation 与通信组。[DDP 设计说明](https://docs.pytorch.org/docs/2.15/notes/ddp.html)；[DDP API](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)
- **PyTorch 2.15 FSDP2** 文档说明 `fully_shard` 在前向前 all-gather 参数，并在反向后 reduce-scatter 梯度；模块粒度会影响通信组织和重叠机会。它描述的是该 API 的实现语义，不保证任意拓扑下的性能收益。[FSDP2 官方文档](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)
- **PyTorch 2.15 Distributed Checkpoint** 支持多 rank 保存/加载，并在支持范围内于加载时 reshard。文档对实验选项 `use_collectives=False` 提示格式可能变化且不保证向后兼容；不能据此扩大成所有 DCP 格式一概不兼容，也不能把 reshard 支持解释成任意版本或 world size 变化后训练轨迹等价。[DCP 官方文档](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html)
- **PyTorch 2.15 AMP** 将 `torch.cuda.amp` 和 `torch.cpu.amp` 的相关接口标为弃用并推荐 `torch.amp`；loss scaling 用于缓解 FP16 梯度下溢，不修复数学或数据语义错误。API 结论固定在 2.15 文档版本。[AMP 官方文档](https://docs.pytorch.org/docs/2.15/amp.html)
- **DeepSpeed 在线文档**在 2026-12-01 页面显示版本 0.20.3。此版本信息用于带日期的引用，不代表本地环境已安装或本章已对该版本做性能验证。[DeepSpeed 官方文档](https://deepspeed.readthedocs.io/en/latest/)

## 评估与区间

- **NIST Engineering Statistics Handbook** 给出二项比例的 Wilson score interval，并将其与精确二项区间分开说明。章节中的区间公式、数字例子用于解释样本量如何影响估计精度；其独立同分布假设不适用于未经处理的聚类或配对数据。[NIST：比例的置信区间](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)

## 工程讲法的边界

- DDP、FSDP、AMP、DCP、数据混合论文和区间公式分别支持实现机制、局部实验结论和统计计算；它们不能代替目标集群 profiling、目标版本恢复演练或业务能力评估。
- 章节中的 batch、FLOPs、MFU、显存、checkpoint 和单位成功成本数值是显式教学假设，用来让读者复算变量关系；不作为行业基准、生产配置或效果承诺。
