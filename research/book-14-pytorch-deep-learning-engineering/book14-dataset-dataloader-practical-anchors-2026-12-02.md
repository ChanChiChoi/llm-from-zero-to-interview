# 第十四册第四章 Dataset 与 DataLoader 的 API 与工程核验（2026-12-02）

本条仅记录本轮联网发现的数据管线机制、来源与适用边界，不记录章节修改历史或审阅状态。

## 核验问题

- 单样本、batch 与 causal LM 有效预测目标如何对齐？
- map-style / iterable-style Dataset、DataLoader、collate 与 sampler 各自负责什么？
- worker、分布式补样、padding、预取和 pinning 如何影响覆盖、顺序、内存及吞吐？

## 官方 API 与机制证据

- **PyTorch 2.15 数据加载 API**：[官方 `torch.utils.data` 文档](https://docs.pytorch.org/docs/2.15/data.html)。map-style Dataset 通过 key 读取样本，`__len__` 与 `__getitems__` 按任务可选；`DataLoader` 将 sampler、自动 batching、worker 与 `collate_fn` 组合起来。默认 batching 会调用 default collate；关闭自动 batching 时使用 default convert。IterableDataset 的多 worker 副本要由用户显式分片，不能直接套用 map-style sampler。
- **PyTorch 2.15 worker 与 iterable 边界**：[多进程加载、随机性与 worker 文档](https://docs.pytorch.org/docs/2.15/data.html#single-and-multi-process-data-loading)。`get_worker_info()` 可读取 worker id、总 worker 数、seed 与 Dataset 副本。IterableDataset 多 worker 的 `drop_last` 对各 worker 副本分别生效；框架无法从任意数据流推导确切覆盖，因此 `len(dataloader)` 只能是估计。map-style 随机采样器和 DataLoader generator 参与的随机源，与 Python/NumPy 等库的 worker 随机状态需要分别处理。
- **PyTorch 2.15 `DistributedSampler`**：[官方 API](https://docs.pytorch.org/docs/2.15/data.html#torch.utils.data.distributed.DistributedSampler)。为各 rank 生成等长索引序列时，`drop_last=False` 可补充重复索引，`drop_last=True` 可截去尾部；每个 epoch 在创建 loader iterator 前调用 `set_epoch(epoch)`，否则跨 epoch 的 shuffle 顺序不会按预期变化。DataLoader 自身的 `drop_last` 则在每个 rank 已拿到索引后按 batch 丢弃尾批，两者是不同阶段。
- **PyTorch 2.15 CrossEntropyLoss**：[官方 API](https://docs.pytorch.org/docs/2.15/generated/torch.nn.modules.loss.CrossEntropyLoss.html)。class-index target 等于 `ignore_index` 的位置不贡献输入梯度，默认 `mean` 忽略这些 target；未提供 class weight 时可按非忽略目标数解释平均分母。提供 class weight 后，官方定义的 mean 分母为非忽略目标的类别权重之和，不能仍用普通 token count 代替。
- **模型内部 shift 的具体例子**：[Transformers GPT-2 文档](https://huggingface.co/docs/transformers/main/model_doc/gpt2)说明 GPT2LMHeadModel 在模型内移动 labels，可传 `labels=input_ids`。这只是该模型接口的行为，不能推成所有 PyTorch causal LM 都会内部 shift；实践中应核对具体模型和安装版本。
- **DataLoader 性能调优教程**：[PyTorch 2.15 官方教程](https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html)。教程展示从单进程基线逐步比较 worker、prefetch、pinning、persistent worker 和 `__getitems__` 等方法。教程中的速度数字来自其 benchmark 数据、硬件和版本，不可直接用于预测其他任务；`num_workers`、`in_order` 和预取都需要在目标输入/平台上测量。

## 工程结论与证据边界

- “输入有效 token 数”和“loss 有效预测目标数”不是同一计数。对每条独立的非空 causal LM 序列，若在外部手动 shift 且没有跨样本上下文，最后一个输入 token 不对应本条序列内的下一个目标；内置 shift 模型的字段口径则需以接口为准。
- padding mask 决定模型如何处理 padding 位置；loss ignore index 决定哪些 target 参与 loss。二者即使在一个简单例子中数字相近，也不互相替代。
- `pin_memory`、`non_blocking`、多 worker 与 `prefetch_factor` 可能改变搬运和等待时间，也会带来内存、启动、IPC 和随机顺序成本。API 文档不保证特定收益；应同时测量 batch 等待、CPU collate、H2D 拷贝、GPU 计算、有效 token/s 与内存。
- length bucket 的 padding 率估算只计算张量槽位占用，不直接等于实际 FLOPs 或 wall-clock 加速。分桶还会改变样本顺序；packing 则需模型侧文档边界 mask/位置策略，`eos_id` 本身不实现隔离。
- 本章接口事实限定在 PyTorch 2.15 版本化文档；GPT-2 文档链接指向 Transformers 的可变 `main` 文档。平台、数据源、模型封装和训练目标变化时需重新核验。
