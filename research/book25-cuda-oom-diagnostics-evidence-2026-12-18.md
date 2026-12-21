# 第25册 CUDA OOM 诊断 API 证据

## 研究范围

- 日期：2026-12-18
- 问题：为单卡/多进程后训练 runner 设计 OOM 失败旁路记录时，PyTorch 2.10 官方 API 能证明哪些指标的含义；哪些诊断限制需要在正文说明。
- 范围：`torch.cuda.OutOfMemoryError`、`torch.cuda.memory.mem_get_info`、`torch.cuda.memory.memory_stats`、allocated-memory peak。此记录只支持 runner 报告字段的解释，不证明本项目各脚本已经在目标机器成功捕获异常。

## 来源与支持范围

### PyTorch 2.10：`torch.cuda.OutOfMemoryError`

- 来源：[API 文档](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.OutOfMemoryError.html)，PyTorch 官方文档，2.10 版本，2026-12-18 查阅。
- 支持：该异常表示设备内存不足。
- 不支持：文档没有保证异常抛出后，其他 CUDA 查询仍一定成功。因此 side report 将异常后的 CUDA 指标作为 best-effort；无法读取时保留字段级错误，并让原异常继续向外传播。

### PyTorch 2.10：全局显存快照

- 来源：[ `torch.cuda.memory.mem_get_info` 文档](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.memory.mem_get_info.html)，PyTorch 官方文档，2.10 版本，2026-12-18 查阅。
- 支持：函数调用 CUDA `cudaMemGetInfo` 并返回所选设备的全局 free/total bytes。
- 不支持：该数字不能解释成调用进程自己的 PyTorch tensor 占用；它只描述采样瞬间的设备全局值，也不预留后续训练资源。

### PyTorch 2.10：分配器计数

- 来源：[ `torch.cuda.memory.memory_stats` 文档](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.memory.memory_stats.html)，PyTorch 官方文档，2.10 版本，2026-12-18 查阅。
- 支持：返回指定设备的 CUDA caching allocator 统计，包括 inactive split bytes、`num_alloc_retries`、`num_ooms` 和 requested bytes 等项目。官方文档也提醒，`cudaMallocAsync` backend 下部分统计可能没有意义并报告为零。
- 不支持：某个 allocator 数值单独不能证明训练必然因碎片化失败；其可解释性要结合当前 backend、完整异常、全局空闲显存、当前 allocated/reserved 及峰值等信息判断。

### PyTorch 2.10：峰值 allocated memory

- 来源：[ `torch.cuda.memory.max_memory_allocated` 文档](https://docs.pytorch.org/docs/2.10/generated/torch.cuda.memory.max_memory_allocated.html)，PyTorch 官方文档，2.10 版本，2026-12-18 查阅。
- 支持：返回该设备上 tensor memory 的峰值；默认从程序开始累计，调用 `reset_peak_memory_stats()` 可重设统计起点。
- 不支持：若失败发生在训练阶段重置计数前，该峰值不能解释为“本阶段峰值”。项目报告因此记录重置发生阶段；OOM 发生在重置前时，计数器按进程此前历史解释。

## 对项目实现的约束

- 分别记录设备全局 free/total、PyTorch 当前 allocated/reserved、allocator 报告峰值与选定 `memory_stats`，不将它们混成一个“GPU 显存使用量”。
- OOM side report 只为 PyTorch 识别到的 CUDA OOM 写入；驱动故障、任意 `RuntimeError` 或进程被外部杀死不自动归类。
- 报告写入、`torch.cuda.is_available()`、逐设备显存读取和 allocator 查询均可能失败；诊断失败不能覆盖训练异常。
- Python/torch 版本 API 证据不等于目标容器兼容性或真实 OOM 捕获结果。目标环境仍须实跑，并保留 stdout/stderr、容器环境、失败前后的 `nvidia-smi` 与产生的 side report。

