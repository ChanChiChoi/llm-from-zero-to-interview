# 第23册第45章研究记录：训练故障定位（2026-12-02）

## 范围与方法

- 范围：数值异常、autograd 调试、CUDA OOM 诊断、分布式 hang/collective mismatch、NCCL 与网络/拓扑排查、profiler、数据加载瓶颈和 distributed checkpoint 恢复。
- 来源：PyTorch 当前 stable 文档、PyTorch tutorials、NVIDIA NCCL 当前 user guide。只用官方文档支撑具体工具行为；故障树是通用工程综合。
- 版本观察：本次检索时 PyTorch stable 文档包含 2.14/2.15 系列页面；PyTorch profiler 页面最后更新为 2026-09。NCCL 用户指南页面显示 2.32.3，发布说明同时已有更新 patch 版本；正文不依赖未固定的环境变量组合，部署时需按实际 PyTorch/NCCL/CUDA 版本复核。
- 未运行任何训练、GPU、通信或 profiler 实验。

## 研究发现与正文决定

| 主题 | 核验发现 | 正文处理与边界 |
| --- | --- | --- |
| Anomaly detection | PyTorch autograd detect_anomaly 可让 backward 的异常与对应 forward traceback 关联，并可对 backward 中 NaN 报错；官方注明该模式会显著减慢执行，应只用于调试。 | 45.3 将其作为定位手段，不建议长期启用，不保证发现所有非有限值来源。 |
| CUDA 内存观测范围 | PyTorch 可记录 allocator memory snapshot 和 allocation history；默认覆盖 PyTorch allocator 管理的 CUDA 内存。直接 CUDA API、第三方库和 NCCL 等分配可能不可见；allocated/reserved 与 nvidia-smi 显示含义不同。 | 45.6 先分内存域和阶段，提示 snapshot 可见性边界，不把 allocator snapshot 当作全卡账本。 |
| Profiler | PyTorch Profiler 可组合 CPU 与 CUDA activity，观察算子、shape、stack 和 device kernel；记录 shapes/stacks 有额外开销。 | 45.8 建议限定诊断窗口并关联系统/网络/存储证据，不把 profiler 单独视为生产环境真值。 |
| DataLoader | PyTorch 官方指南指出 worker 数量需按工作负载、CPU/GPU 和存储位置调优；多个 worker 会让读取/转换与训练重叠，但过多也可能增加内存、IPC 或共享内存压力。 | 45.9 不给统一 num_workers/预取参数，先测等待位置，再按本机配置实验。 |
| Distributed debug | PyTorch TORCH_DISTRIBUTED_DEBUG=DETAIL 可增加 collective 一致性/同步检查，并在特定不匹配时报告 rank/shape；较详细检查会影响性能。近期文档还展示 debug server/flight recorder，但部分功能标记为实验性。 | 45.5、45.7 只给版本特定例子；排查顺序先找各 rank 的进度与最早异常，debug 模式用于复现窗口。 |
| NCCL troubleshooting | NCCL 2.32.3 文档按 diagnostics、GPU/topology、network、runtime/MPI、performance tuning、logging 和 RAS 分类。当前 Diagnostics 包含静态 RAS readiness 检查和执行数据路径的 active diagnostics；两者能回答不同问题，具体功能随版本变化。 | 45.7 优先逐层验证系统，再考虑调优；不复制未经验证的参数组合。 |
| Mixed precision | PyTorch GradScaler 在发现 inf/NaN 梯度时可跳过 optimizer step 并更新 scale；因此训练 step 数与真实参数更新步数可能不同。 | 45.3–45.4 要求观测 scaler 状态/optimizer step，避免只看 loss/全局 step 推断模型更新。 |
| Distributed checkpoint | PyTorch DCP 支持多 rank 保存/加载及跨拓扑 resharding；官方页面明确不同 PyTorch 版本之间不保证 state_dict 向后兼容。 | 45.10 记录 checkpoint format、软件版本、并行布局及恢复验证；不把某一 DCP API 契约外推到其他框架。 |
| 官方排查指南的边界 | 官方诊断工具和建议均依赖具体 framework、CUDA、驱动、网卡和集群环境；Profiler、debug 检查及部分导出有额外开销。 | 正文区分观察事实、候选原因和验证实验，不提供统一阈值、生产开关表或固定根因权重。 |

## 来源

1. PyTorch, Automatic differentiation: anomaly detection: https://docs.pytorch.org/docs/stable/autograd.html
2. PyTorch, Understanding CUDA Memory Usage: https://docs.pytorch.org/docs/stable/torch_cuda_memory
3. PyTorch, CUDA semantics and memory management: https://docs.pytorch.org/docs/stable/notes/cuda.html
4. PyTorch, torch.profiler: https://docs.pytorch.org/docs/stable/profiler.html
5. PyTorch, Distributed communication package: https://docs.pytorch.org/docs/stable/distributed.html
6. PyTorch, ProcessGroupNCCL environment variables: https://docs.pytorch.org/docs/stable/torch_nccl_environment_variables.html
7. PyTorch, Automatic Mixed Precision examples: https://docs.pytorch.org/docs/stable/notes/amp_examples.html
8. PyTorch, Performance Tuning Guide: https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html
9. PyTorch, Data Loading Optimization: https://docs.pytorch.org/tutorials/intermediate/intermediate_data_loading_tutorial.html
10. PyTorch, Distributed Checkpoint: https://docs.pytorch.org/docs/stable/distributed.checkpoint.html
11. NVIDIA, NCCL 2.32 Troubleshooting: https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html
12. NVIDIA, NCCL 2.32 Diagnostics: https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/diagnostics.html
13. NVIDIA, NCCL RAS: https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2326/user-guide/docs/troubleshooting/ras.html

## 未验证范围

- 未判断任一实际训练 run 的根因；章节示例是诊断方法，不是特定事故复盘。
- 未运行 PyTorch anomaly detection、CUDA snapshot、Distributed debug、NCCL diagnostics 或数据加载 benchmark。
- 未建立通用 loss spike 比例、hang 秒数、OOM 预留显存、通信占比、I/O 等待占比或 checkpoint 正确性门槛。
- PyTorch/NCCL API、环境变量和状态格式随版本变化，实际使用前应查与已部署版本匹配的官方文档。

