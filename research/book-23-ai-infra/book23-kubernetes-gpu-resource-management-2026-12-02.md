# 第 23 册第 12 章研究记录：Kubernetes 与 GPU 资源管理

- 研究日期：2026-12-02
- 主题：Kubernetes GPU 资源表达、设备插件、Dynamic Resource Allocation、分布式工作负载组、GPU 共享、拓扑、配额和观测。
- 证据状态：Kubernetes 官方文档支持上游 API/组件语义；NVIDIA 和 Kueue 文档只支持对应实现路径。平台版本与 feature gates 需单独核验。

## 核心发现

1. Kubernetes Device Plugin API 是稳定机制。插件向 kubelet 注册设备资源，节点状态发布资源数量；设备分配时，插件可返回设备节点、环境变量、挂载或 CDI device names。传统 extended resources 为整数、不能 overcommit；同一资源默认不会被多个容器共享。如果 requests 和 limits 同时写扩展资源，应相等。
2. Kubernetes Dynamic Resource Allocation（DRA）核心 API 自 v1.34 起稳定并默认启用。工作负载通过 DeviceClass 与 ResourceClaim/Template 选择设备，驱动和 scheduler 共同完成分配与节点放置。DRA 的核心成熟度不代表每个 GPU 驱动的功能都稳定；NVIDIA GPU Operator 的 DRA 路径与传统 Device Plugin 路径采用不同 Operator 对象和组件组合，需使用目标版本的支持矩阵。Kubernetes 当前文档指出 scheduler 尚不支持抢占 DRA 资源。
3. Kubernetes Scheduling Group/PodGroup 可按组调度 Pod，支持 gang 的 all-or-nothing/minCount 语义；当前文档标记 Scheduling Group 自 v1.37 起为 beta 且默认关闭，需在相关控制面组件启用 GenericWorkload feature gate。CompositePodGroup 是另外的 alpha 能力并默认关闭。不能再笼统写成“上游完全没有 gang”，也不能假定生产集群已启用。
4. Kueue 将 Workload 作为准入单位，按 pod sets 预留 quota；all-or-nothing 行为由 quota admission、waitForPodsReady、拓扑放置等互补机制实现。Kueue 和 K8s Workload-Aware Scheduling 同时启用时有配置边界，尤其不能不加核验地组合 gang 与 partial admission。
5. GPU Operator 的组件和管理边界取决于安装路径。常见组件包括 GPU 驱动、NVIDIA Container Toolkit、device plugin、GPU Feature Discovery、DCGM/DCGM Exporter 和 MIG Manager；预装驱动、DRA 路径和不同集群发行版会改变具体管理对象。NVIDIA 当前 Operator 文档用 ClusterPolicy 管理传统 Device Plugin 路径、用 GPUCluster 管理 DRA 路径，并规定一个集群不能同时使用两者。
6. MIG 需要 GPU 型号支持与节点上兼容的 profile/strategy；MIG Manager 应在设备可重新配置且 GPU 工作负载已退出的维护窗口执行，某些环境可能需要重启节点。单个 GPU 的 MIG profile 和资源名由对应 device plugin/strategy 决定，不应写成跨型号固定表。
7. NVIDIA device plugin/GPU Operator 的 time-slicing 把同一物理 GPU 的访问作为多个可调度 replica 暴露；它不提供 MIG 式内存和故障隔离，也不保证请求数量对应比例算力。NVIDIA 文档还指出，启用插件 time-slicing 时 DCGM Exporter 不支持容器级指标关联。当前 device plugin README 将 MPS 标为实验性且不支持在 MIG 已启用设备上使用；DRA 路径另有 alpha MPSSupport gate。
8. Kubernetes Topology Manager 是 kubelet 侧 NUMA 对齐组件，协调 CPU、设备等 hint providers；它不代替 cluster scheduler 根据跨节点 GPU/NIC/机柜通信拓扑放置训练 workers。
9. ResourceQuota 可限制 namespace 对扩展资源的 aggregate request；DRA claims 有自己的 quota 表达。Quota 是 API 资源申请上限，不等同物理可用容量、实时利用率、队列公平或成本核算。
10. node affinity、taints/tolerations 和 topology spread constraints 是不同的 scheduler 约束；topology spread 依赖节点标签，且强约束可能让 Pod 保持 Pending。自定义拓扑标签需要保持一致并纳入集群标签治理。

## 证据边界与写作限制

- 章节按资源生命周期讲清 API、scheduler、kubelet/device manager、设备插件/DRA 驱动、runtime 和应用验证的分工。
- GPU 插件资源路径和 DRA claims 不混为同一个 Pod API；明确现有集群升级/支持情况依赖 Kubernetes、NVIDIA Operator/driver 和 CDI runtime 版本。
- Scheduling Group 的 beta 状态和 feature gate 是有日期的上游状态；正文链接到当前官方文档，不声称所有集群默认开启。
- 不把 total free GPU 当成可放置工作负载的容量，也不使用未测量的碎片阈值、拓扑权重或审计覆盖率公式。
- 不把 MIG、time-slicing 和 MPS 描述成等价的 GPU 小卡；time-slicing 不提供比例算力/内存隔离保证。
- 监控需区分 GPU allocated、utilized 和 workload 可用性；共享模式下的 container attribution 受具体 exporter/插件能力限制。
- Kueue all-or-nothing 和 Kubernetes Workload-Aware Scheduling 不是同一个阶段或对象；两者联动需要按文档验证 partial admission、gang 和 topology 配置。
- NVIDIA GPU Operator 的 ClusterPolicy 与 GPUCluster 路径按其当前文档不能在同一集群同时使用；迁移路径需按具体 Operator release 检查。
- MPS 的实现成熟度、MIG 兼容性和资源语义按 device-plugin 或 DRA 驱动实现区分，不作为通用 Kubernetes 保证。

## 主要来源

1. Kubernetes, Device Plugins: <https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/>
2. Kubernetes, Resource Management for Pods and Containers: <https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/>
3. Kubernetes, Dynamic Resource Allocation: <https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/>
4. Kubernetes, Scheduling Group: <https://kubernetes.io/docs/concepts/workloads/pods/scheduling-group/>
5. Kubernetes, Resource Quotas: <https://kubernetes.io/docs/concepts/policy/resource-quotas/>
6. Kubernetes, Topology Manager: <https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/>
7. NVIDIA, Kubernetes Device Plugin: <https://github.com/NVIDIA/k8s-device-plugin>
8. NVIDIA GPU Operator, About the GPU Operator: <https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html>
9. NVIDIA GPU Operator, DRA Driver for NVIDIA GPUs: <https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/dra-intro-install.html>
10. NVIDIA GPU Operator, GPU Operator with MIG: <https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html>
11. NVIDIA GPU Operator, Time-Slicing GPUs in Kubernetes: <https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html>
12. Kueue, All-or-nothing Scheduling: <https://kueue.sigs.k8s.io/docs/concepts/all_or_nothing/>
13. Kueue, Workload-Aware Scheduling: <https://kueue.sigs.k8s.io/docs/concepts/workload_aware_scheduling/>
14. Kubernetes, Assigning Pods to Nodes: <https://kubernetes.io/docs/concepts/scheduling-eviction/assign-pod-node/>
15. Kubernetes, Taints and Tolerations: <https://kubernetes.io/docs/concepts/scheduling-eviction/taint-and-toleration/>
16. Kubernetes, Pod Topology Spread Constraints: <https://kubernetes.io/docs/concepts/scheduling-eviction/topology-spread-constraints/>

## 2026-12-08 官方资料复核补充

本次重新核对了 Kubernetes、NVIDIA 和 Kueue 的官方资料。下述成熟度结论与版本有关；部署应查目标集群和驱动版本，不将 `latest` 文档直接当作已部署配置。

### Kubernetes API 与工作负载调度

- Kubernetes DRA GA 公告：<https://kubernetes.io/blog/2025/09/01/kubernetes-v1-34-dra-updates/>；当前 DRA 指南：<https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/>。DRA 核心 API 于 Kubernetes v1.34 晋升 GA 并默认启用。DRA 调度器当前不支持对占用 DRA 资源的 Pod 进行资源抢占。稳定的核心 API 不代表某个 GPU 驱动的所有功能同样稳定。
- Device Plugins：<https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/>。扩展资源为整数且不允许 overcommit；设备不健康时 kubelet 可降低 allocatable，而 capacity 保持不变；已分配到不健康设备的 Pod 不会因该状态自动迁移。
- Workload API / PodGroup：<https://kubernetes.io/docs/concepts/workloads/workload-api/>；PodGroup scheduling policies：<https://kubernetes.io/docs/concepts/workloads/workload-api/policies/>；Kubernetes v1.37 workload-aware scheduling 发布说明：<https://kubernetes.io/blog/2026/09/08/kubernetes-v1-37-advancing-workload-aware-scheduling/>。当前 v1.37 文档将 GenericWorkload / gang scheduling 标为 beta 且默认关闭，需要在相关控制面组件启用 gate；gang 的 `minCount` 描述达到可同时调度的最低 Pod 数，不等于任意集群上的完整训练应用 readiness。CompositePodGroup 为另一个 alpha 能力。
- DRA 与 Workload API 同时使用时，ResourceClaim、调度组、准入和抢占是不同层次；不可仅凭 API 对象存在就推断完整资源路径工作。
- Resource Quotas：<https://kubernetes.io/docs/concepts/policy/resource-quotas/>。传统 extended resources 使用 `requests.<resource>` 配额；DRA claim 可按 DeviceClass 的 device quota 记账。Quota 约束的是 API 资源申请，不代表节点当前有可满足 GPU 型号和拓扑的设备。
- Topology Manager：<https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/>。该组件在 kubelet 节点侧汇集 CPU/设备 NUMA hints，并按节点策略接受或拒绝 Pod；不能替代集群 scheduler 做多节点 GPU/NIC/机柜网络拓扑放置。

### NVIDIA GPU Operator、共享和监控

- NVIDIA GPU Operator DRA Driver：<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/dra-intro-install.html>，本次页面介绍 DRA Driver v0.5.1。当前文档要求 CDI-compatible runtime；由 GPU Operator 管理时，`GPUCluster` 管理 DRA 相关组件，`ClusterPolicy` 管理 Device Plugin 路径，单个集群不能同时有两者。DRA full GPU/现有 MIG allocation 已支持；`ConsumableShares`、`DynamicMIG`、`MPSSupport`、设备健康检查等列为 alpha 且默认关闭。该路径的具体支持矩阵随 Operator/driver 版本变化。
- NVIDIA GPU Operator release notes：<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/release-notes.html>。当前 DRA Operator 说明要求 Kubernetes v1.34.2 或更新版本、NVIDIA 驱动 580 或更新版本和已配置 CDI 的运行时；这是该发行工作流的条件，不是所有 GPU Operator 部署通用的 Kubernetes 最低要求。
- NVIDIA time-slicing：<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html>。Device Plugin time-slicing 以可调度 replica 暴露共享访问；它不提供 MIG 式显存/故障隔离，申请副本数不保证获得相同比例算力，DCGM Exporter 在该路径下不能按容器关联指标。
- NVIDIA Kubernetes Device Plugin：<https://github.com/NVIDIA/k8s-device-plugin>。当前仓库把 MPS support 标为 experimental，并说明 Device Plugin MPS 不支持在启用 MIG 的设备上使用。MPS 在 NVIDIA DRA 路径另有 alpha `MPSSupport` gate。两者不能写成一个跨路径的稳定 Kubernetes 语义。
- NVIDIA MIG Manager：<https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html>。MIG profile 与资源暴露由具体 GPU、MIG strategy 和 Operator 设置决定；重新配置通常需要先停止 GPU workload，部分平台/模式可能还要重启节点。

### Kueue 与整组训练启动

- Kueue all-or-nothing scheduling：<https://kueue.sigs.k8s.io/docs/concepts/all_or_nothing/>；wait-for-pods-ready：<https://kueue.sigs.k8s.io/docs/tasks/manage/setup_wait_for_pods_ready/>；Workload-Aware Scheduling 兼容限制：<https://kueue.sigs.k8s.io/docs/concepts/workload_aware_scheduling/>。Kueue Workload 准入、`waitForPodsReady`、Topology-Aware Scheduling 和 Kubernetes PodGroup/gang 在不同阶段处理状态；在 Kueue partial admission、gang、topology key 和 Job parallelism 之间存在组合约束。须按 Kueue 和 Kubernetes 具体版本核对，不能把“Kueue 已准入”或“PodGroup 已创建”单独当作全部 worker 可运行。

本次只核对官方资料，没有在实际 GPU 集群执行 DRA claim、gang 调度、MIG/共享重配置、多租户配额或 metrics attribution 演练；本章示例不伪造集群事件和性能数据。
