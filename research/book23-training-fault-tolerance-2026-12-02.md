
# 第 22 章研究记录：训练容错与重试（2026-12-02）

## 研究问题
核验 torchrun worker-group restart、Kubernetes Job/container retry、NCCL 系统诊断、PyTorch allocator snapshot 和 Kubernetes OOMKilled 行为，避免把多层重试当成 checkpoint 恢复或将单类错误一律标为可重试。

## 主要发现
1. **torchrun** 在 worker failure 时会停止并重启整个 worker group，次数由 `max_restarts` 控制；重新启动后 rank 可能变化，应用仍须从 checkpoint 恢复进度。[PyTorch Elastic Launch](https://docs.pytorch.org/docs/stable/elastic/run.html)
2. **Kubernetes Job** 中 `restartPolicy` 决定容器本地 restart 行为；Pod failure 可由 Job controller 按 `backoffLimit` 重建 Pod，也可用 `podFailurePolicy` 按退出码和 Pod condition 指定 FailJob/Ignore/Count。Job retry 不理解训练 optimizer/data state，且各层 restart/retry 叠加时需明确整体预算。[Kubernetes Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/)
3. **NCCL** 建议先使用 diagnostics 和系统网络/互联检查，再考虑调整 tuning knobs。Active diagnostics 能验证通信路径，但只覆盖其测试检查范围；通过诊断不排除应用层或后续故障。[NCCL Troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html)、[NCCL Diagnostics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/diagnostics.html)
4. **PyTorch CUDA memory** 的 `memory_allocated`/`max_memory_allocated` 表示 PyTorch 张量占用，`memory_reserved`/`max_memory_reserved` 表示 caching allocator 管理的内存；`nvidia-smi` 可能显示缓存内存仍被进程占用。PyTorch memory snapshot 默认看不到直接由 CUDA C++ 或第三方绑定分配的内存。[CUDA Semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)、[Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)
5. **Kubernetes memory limit** 可导致容器被终止，状态/lastState 可见 `OOMKilled`；这与 Python 捕获到的 CUDA OOM exception 不是同一种证据。[Assign Memory Resources to Containers and Pods](https://kubernetes.io/docs/tasks/configure-pod-container/assign-memory-resource/)
6. OOM 的“自动减少 batch”会改变训练配置与样本/优化语义；若提供此功能，应创建新的、被明确记录的配置/attempt 决策，不应把它伪装成同配置重试。
7. 节点故障、通信 hang 和 rank 失败常为级联症状。根因应使用最早失败 worker/event、节点健康、allocator/runtime、NCCL 日志和 checkpoint 状态共同判断；最后出现的 timeout 往往不等于首因。

## 对正文的修订决定
- 删除通用 retryable/non-retryable 固定列表和 `max_attempts <= 5` 等任意约束。
- 明确容器 restart、Pod retry、worker-group restart 和平台 attempt 的层次，协调预算避免乘法叠加。
- 将 node/GPU quarantine 改为基于硬件/系统证据和跨任务关联的受控决策；不因单次 OOM blacklist。
- OOM 诊断拆分 CUDA、主机/cgroup/container、共享内存和 allocator 证据；不使用 `1 - peak/limit` 充当重试阈值。
- 删除固定 loss continuity epsilon 和 GPU-hours “准入”公式；恢复校验用状态/数据/框架协议及任务特定指标判断。
- 将 NCCL tuning 改为先定位/诊断，临时参数只在有证据的场景使用。
- 故障报告区分已确认事实与根因假设，不将建议伪装成自动修复。

## 来源与未验证边界
来源为 PyTorch、Kubernetes 和 NVIDIA NCCL 官方文档，截至 2026-12-02 检索。controller/launcher retry 具体语义取决于安装版本和配置。未运行故障注入、OOM 测试、NCCL diagnostics 或 Kubernetes cluster；正文是容错设计与排查流程。
