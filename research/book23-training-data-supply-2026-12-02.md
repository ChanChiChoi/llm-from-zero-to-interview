# 第23册研究记录：训练数据供给

- 日期：2026-12-02
- 范围：第23章正文修订所需的框架语义、流式读取、shuffle、分片、预取和恢复行为。
- 方法：检索并阅读官方文档页面；不记录本册整体审阅进度。

## 来源与发现

### PyTorch torch.utils.data

来源：[PyTorch 2.15 torch.utils.data](https://docs.pytorch.org/docs/stable/data.html)，于 2026-12-02 核对。

- DataLoader 支持 map-style 和 iterable-style 数据集、多进程加载、自动 batch 和 memory pinning。
- 多进程 IterableDataset 会在 worker 中有各自的数据集副本；文档明确演示未分片时会产生重复样本，并提供通过 worker 信息分配工作的思路。
- DistributedSampler 假定数据集大小固定、元素次序稳定；drop_last 决定丢弃尾部还是补齐到可被 replica 数整除；分布式 shuffle 要在各 epoch 创建 iterator 前调用 set_epoch()。
- 文档列出 num_workers、prefetch_factor、persistent_workers、pin_memory 等配置，但具体效果依赖工作负载。正文不将示例参数转换成通用调优值。

### Hugging Face Datasets 4.5.0 Stream

来源：[Hugging Face Datasets 4.5.0 Stream](https://huggingface.co/docs/datasets/v4.5.0/en/stream)，于 2026-12-02 检索核对。

- iterable 数据集不能像 map-style 一样通过全局索引列表实现精确随机重排；文档介绍基于 shuffle buffer 的近似随机化，并可打乱文件 shard 顺序。
- 可通过 epoch 和 seed 改变 epoch 间顺序；分片能力与具体 IterableDataset 构造方式相关。
- 文档提供 state_dict() / load_state_dict() 的恢复示例，状态涉及当前 shard 与样本位置；恢复时可能重新读取当前 shard 并跳过前面的样本。
- 该版本文档说明使用 shuffle 时，buffer 内容会丢失并重新填充。因此正文将数据恢复描述为 reader/版本特定语义，而不是通用精确恢复保证。

### NVIDIA DALI Pipeline

来源：[NVIDIA DALI Pipeline](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/pipeline.html)，于 2026-12-02 检索核对。

- Pipeline 支持异步/流水线执行以及预取队列深度配置；更深的队列增加缓冲内存。
- reader 元数据包含 shard_id、number_of_shards 等分片信息。
- 因此正文将预取视作吞吐与内存之间的配置取舍，并提醒避免应用层和 reader 重复切分。

### PyTorch H2D 与 pin_memory

来源：[PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html) 和 [pin_memory/non_blocking 指南](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)，于 2026-12-02 核对。

- pinned memory 与 non_blocking 传输可影响主机到设备拷贝的异步行为；异步 CUDA 调用的入队时间不等于操作完成时间。
- 是否重叠以及最终吞吐取决于数据路径、设备和执行方式。正文未将 pin_memory 或 non_blocking 描述为无条件加速开关。

## 采用的写作结论

- 用训练循环实际被下一 batch 阻塞的时间描述数据等待，不把后台预取耗时当作阻塞。
- 用数据版本与预处理版本构建可追踪 manifest；manifest 示例是平台设计样例，不宣称为统一标准。
- 按访问模式比较离线/在线预处理、格式和 shard；不保留固定 shard 大小。
- 将缓存命中率、坏样本率、worker 数和预取深度都视为负载相关指标，不设伪通用阈值。
- 解释 map-style sampler 与 iterable rank/worker 分片的差异，明确重复、尾部 padding/drop 和动态 world size 风险。
- 恢复状态包含数据版本、采样/epoch、rank/shard cursor 和 reader 语义；不声称所有 worker 预取队列都能被序列化。
- 诊断按训练时间线分解存储、CPU 预处理、rank lag 与 H2D，并将修改结果与数据版本关联。

## 未验证边界

- 没有基准测试本仓库训练负载、对象存储或任何具体缓存实现；正文不提供吞吐、命中率或 shard 尺寸建议值。
- 不同 PyTorch、Datasets、DALI 版本及自定义 reader 的 checkpoint/worker 生命周期语义可能不同，落地时应核对实际版本文档和代码。
- rank 弹性、样本混合、坏样本处置和访问授权由具体训练平台与任务策略决定；正文给出设计检查点，不代替具体平台规格。
