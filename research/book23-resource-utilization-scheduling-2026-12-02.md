# AI Infra 资源利用与抢占调度依据

检索日期：2026-12-02

## 发现

### Kubernetes Priority 与 Pod preemption

Kubernetes 当前官方文档将 Pod priority 用于调度队列排序；普通 preemption 会尝试通过移除低优 Pod 让 pending Pod 可调度。被驱逐 Pod 获得 graceful termination 时间，随后仍可能被强制终止；释放资源与 preemptor 真正启动之间存在时间差。`preemptionPolicy: Never` 允许任务在队列中优先排序但不主动抢占。该机制属于 Kubernetes Pod/node 级调度语义，不能替代 batch job 的 checkpoint、队列策略或团队配额。

来源：[Kubernetes Pod Priority and Preemption](https://kubernetes.io/docs/concepts/scheduling-eviction/pod-priority-preemption/)

### Kueue 队列抢占和 fair sharing

Kueue 当前文档区分 ClusterQueue 配额、cohort 借用、reclaim/within-queue preemption 与 Fair Sharing。Fair Sharing 可按相等或加权 share 管理可借用资源；preemption candidate 和规则取决于 ClusterQueue 配置与版本。Kueue 当前文档截至 2026-11-30 还有 configurable preemption 的 Alpha 功能记录，说明应检查已部署版本及 feature gate，不能把一种队列策略视作通用调度行为。

来源：[Kueue Preemption](https://kueue.sigs.k8s.io/docs/concepts/preemption/)，[Kueue ClusterQueue](https://kueue.sigs.k8s.io/docs/concepts/cluster_queue/)，[Kueue Fair Sharing](https://kueue.sigs.k8s.io/docs/concepts/fair_sharing/)

### PyTorch TorchElastic 的 worker restart 语义

PyTorch 2.15 stable 文档指出 Elastic Agent 监控 worker group；worker 故障或成员变化会停止并重启 worker group。`torchrun` 的成员变更会形成新 WorkerGroup，rank/world size 可能变化且 rank 不稳定。训练脚本需要保存/恢复状态，checkpoint 频率应与允许丢失的进度相匹配；弹性不是对任意训练脚本的无中断 resize 保证。

来源：[PyTorch Elastic Agent](https://docs.pytorch.org/docs/stable/elastic/agent.html)，[torchrun Elastic Launch](https://docs.pytorch.org/docs/stable/elastic/run.html)，[PyTorch Elastic Quickstart](https://docs.pytorch.org/docs/stable/elastic/quickstart.html)

### NVIDIA Kubernetes GPU sharing

NVIDIA device plugin 官方仓库区分 GPU time-slicing 与 MPS。time-slicing 通过 CUDA 调度让多个 workload 共享设备访问，但不提供按客户端的 GPU 显存隔离，并共享底层故障域；设备插件的 MPS 文档说明 memory/compute partition 的实现不同且有硬件/版本支持约束。插件版本说明和发布文档可能变化，生产配置必须核对当前版本、GPU 型号及官方支持状态，不能把“多份可分配资源”解释成保证的算力比例或安全隔离。

来源：[NVIDIA Kubernetes Device Plugin: Shared Access to GPUs](https://github.com/NVIDIA/k8s-device-plugin)

## 证据边界

- 以上文档定义的是相应 Kubernetes、Kueue、PyTorch、NVIDIA 实现与版本语境，不证明所有调度器或集群采用相同逻辑。
- Kubernetes Pod 驱逐/抢占不等同于训练应用保存 checkpoint；恢复行为由工作负载、job controller 和存储设计提供。
- Kueue quota/fair sharing 策略依配置、队列状态、优先级与 feature gate 而定。
- TorchElastic 可重启 worker group，但训练状态语义、global batch、数据分片、optimizer 和收敛需训练代码另行处理与验证。
- GPU 利用率、分配率、tokens/GPU-hour 等不能单独代表业务价值；混部、共享、预留和 headroom 需与 SLO、质量、恢复、成本和公平性共同验证。
