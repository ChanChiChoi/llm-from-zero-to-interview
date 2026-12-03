# PyTorch 调试与 Profiling 的实战证据边界

**检索日期：** 2026-12-02
**检索范围：** PyTorch 2.15 官方文档与教程；关注 anomaly detection、CUDA 计时和内存口径、Profiler 采样、DataLoader 调优及 `torch.compile` 重编译诊断。
**用途：** 支持 PyTorch 调试章节中的操作顺序与工具边界。教程中的吞吐数字只适用于教程自己的数据和硬件，不作为通用性能承诺。

## 官方资料与可支持的结论

| 来源 | 可支持的结论 | 适用边界 |
| --- | --- | --- |
| [PyTorch 2.15 Profiler API](https://docs.pytorch.org/docs/2.15/profiler.html) | Profiler 可采集 CPU、CUDA 等 activity；`record_shapes` 记录算子输入形状，`profile_memory` 跟踪 tensor 分配与释放；schedule 可分阶段采样。启用形状或调用栈记录会增加开销，形状记录还会暂时持有 tensor 引用。 | trace 反映采集窗口里的事件。形状和内存事件不是独立的真实训练基准，也不替代目标设备上的端到端复测。 |
| [PyTorch 2.15 Profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) | 长训练应通过 `wait`、`warmup`、`active` 控制采样窗口；预热阶段的数据会丢弃；每次训练迭代调用 `prof.step()`，让 schedule 前进。 | trace 文件范围、调度参数和实际执行的 step 数必须匹配；短 trace 不能代表完整训练任务。 |
| [PyTorch 2.15 CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html#asynchronous-execution) | GPU 操作默认异步提交；精确计时可在测量边界同步，或使用 CUDA events。 | 在每个小算子后同步会改变并行与重叠行为；基准应在目标 GPU、代表性输入和稳态窗口内测量。 |
| [PyTorch 2.15 CUDA memory management](https://docs.pytorch.org/docs/2.15/notes/cuda.html#memory-management) | `memory_allocated` / `max_memory_allocated` 表示 tensor 占用；`memory_reserved` / `max_memory_reserved` 表示 caching allocator 管理的内存。未使用的缓存仍可能出现在 `nvidia-smi`；`empty_cache()` 不会释放仍被 tensor 占用的内存。 | PyTorch allocator 指标不覆盖所有外部 CUDA 分配；单次 reserved 较高不足以证明泄漏。要比较应固定采样点和输入 shape。 |
| [PyTorch 2.15 Autograd anomaly detection](https://docs.pytorch.org/docs/2.15/autograd.html#anomaly-detection) | 在 anomaly detection 开启时执行 forward，可在 backward 函数失败时打印创建该函数的前向 traceback；默认 `check_nan=True` 会在 backward 计算产生 NaN 时抛错。官方说明该模式会减慢程序，应仅用于调试。 | 它不是性能 profiler，也不扫描或修复前向阶段已出现的全部非有限值。要找前向首个 NaN/Inf，仍需沿张量边界检查。 |
| [PyTorch 2.15 `torch.compile` troubleshooting](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_troubleshooting.html) | `TORCH_LOGS=recompiles` 等日志可显示重编译及触发原因；遇到无法区分普通代码错误与编译问题时，建议先在 eager 路径运行相同逻辑。 | 重编译或 graph break 是诊断线索；数量本身不能说明整体性能好坏。需以代表性 shape 的数值核验和稳态基准作结论。 |
| [PyTorch 2.15 Data Loading Optimization tutorial](https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html) 与 [Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide) | worker 可并行执行数据读取或转换；worker 数应随数据处理、CPU、设备和存储条件调优。便宜变换或已驻留内存的数据可能不适合增加 worker。pinned memory 配合非阻塞传输可支持更快/异步的 host-to-device copy。 | 教程中的加速倍数来自特定 workload。任何参数改动都需要固定数据与训练窗口，在目标系统测量端到端结果。 |

## 面向排障的证据组织

把单个固定 batch 当作可重复的观察对象，沿数据入口、模型输出、label shift、loss、gradient、optimizer update 逐层记录。对 OOM，统一 batch shape 和采样时点，分别观察当前分配量、reserved 和窗口峰值；对性能，先把纯 loader 等待与模型 step 分开，再用 profiler 解释稳定窗口里的热点。

以上流程是依据工具语义推导出的实战建议，不是 PyTorch 官方对所有任务的唯一排障顺序。其价值在于让一个假设对应一项可复现观测；具体根因仍需在目标模型、数据、硬件和运行配置上验证。
