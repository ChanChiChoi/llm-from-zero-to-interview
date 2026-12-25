# 第 12 章：Kubernetes 与 GPU 资源管理

假设训练平台要启动一个分布式任务：两个 worker，每个 worker 需要四张 GPU。提交后，用户看到任务一直等着；或者 Pod 已经启动，容器里却看不到 GPU；又或者两边的 Pod 都在运行，训练仍没有开始。

这些现象发生在不同阶段。Kubernetes 收到资源申请后，要先决定任务什么时候可以进入集群、Pod 放在哪些节点；节点再分配实际设备；容器运行时把设备交给应用；最后框架初始化 GPU，worker 互相连接。每一步都可能有不同负责人和故障信号。

先记住这条路径：

```text
任务申请 → 队列/配额准入 → Pod 放置 → 节点分配 GPU
        → 容器获得设备 → 框架初始化 → worker 全部 ready
```

本章沿着这两个 worker 的任务，把 Kubernetes 的 GPU 资源 API、设备插件、DRA、整组调度、拓扑、共享、配额和排障串起来。Kubernetes 提供底座，不会自动成为完整的大模型调度平台。

## 12.0 本章范围与版本边界

GPU 资源 API 和 NVIDIA 插件都在演进。阅读本章时，要把“上游 Kubernetes API 的状态”和“某个 GPU 驱动实际支持什么”分开。本章会标注版本和功能开关；部署前仍要对照目标集群、GPU Operator、驱动与容器运行时的版本。

本章讲 GPU 资源如何申请、分配、共享和观察。硬件互联与网络放置见第 7、8 章；容器内 CUDA 和驱动边界见第 11 章；队列、公平性与优先级策略见第 13 章。本章的来源和本次版本复核见[研究记录](../../research/book-23-ai-infra/book23-kubernetes-gpu-resource-management-2026-12-02.md)。

## 12.1 Kubernetes 在 AI Infra 中的位置

Kubernetes 负责管理容器工作负载和集群资源：接收对象、维护期望状态、选择节点并启动容器。训练平台通常还要做一层工作：把用户说的“两个 worker、每个四张卡、最好同时启动”翻译成 Kubernetes 能处理的对象和约束。

容器编排底座并不自动知道训练程序有几个 rank、哪个 worker 是主节点、何时可以开始梯度同步、该从哪个 checkpoint 恢复。平台可能通过 Operator、调度扩展、队列系统或自己的控制面补上这些任务语义。

遇到调度问题时先问：这是任务尚未准入，Pod 找不到节点，节点没有完成设备分配，还是程序启动后 worker 没连起来？弄清所在阶段，才知道应该看哪个组件。

## 12.2 对象与控制面角色

刚接触 Kubernetes 时，先认识几个对象：

- **Pod** 是 Kubernetes 放到节点上运行一个或多个容器的基本单位。
- **Node** 是运行 Pod 的工作节点，也会报告节点资源总量和可供新 Pod 使用的数量。
- **Job** 管理需要完成后退出的任务；**Deployment** 常用于持续运行、可替换的服务副本。
- **Namespace** 把对象放进逻辑作用域，常用于权限和配额管理。
- **CRD** 给 Kubernetes 增加一种自定义 API；**Operator** 通过控制器持续协调这类对象。`PyTorchJob`、`MPIJob`、`RayJob` 等训练对象需要安装对应 Operator 或平台控制器，不是 Kubernetes 核心自带的资源类型。

一个 GPU Pod 从提交到运行，组件大致这样分工：API server 保存对象；控制器创建 Pod；平台或队列规则判断何时准入；scheduler 选择 Node；kubelet 在节点上创建容器；Device Plugin 或 DRA 驱动准备设备；容器运行时暴露设备；训练程序再初始化 CUDA 和 worker 通信。

所以，`kubectl get pod` 显示 `Running` 只说明容器已启动到某个阶段，不代表训练已经完成 GPU 初始化或 worker 握手。

## 12.3 GPU 资源如何表达

传统 NVIDIA Device Plugin 路径会把 GPU 报告成 Kubernetes extended resource，常见名字是 `nvidia.com/gpu`。Pod 在容器资源限制中可以申请两张卡：

```yaml
resources:
  limits:
    nvidia.com/gpu: 2
```

这里的 `2` 表示两个可分配的 GPU 资源单位。传统 extended resource 必须是整数，不能像 CPU 那样超额分配；如果同一资源同时写 request 和 limit，两者要相等。它也不表示“给我两份显存”或“承诺一半算力”。设备共享需要插件或其他资源机制明确提供。[Kubernetes Device Plugin 文档](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)

看 Node 状态时，还要分清两个数字：

- **capacity** 是节点报告的资源总量。
- **allocatable** 是当前可分配给新 Pod 的资源量。

如果插件报告某张卡不健康，kubelet 可以降低 allocatable，但 capacity 数字仍可能不变。已经拿到故障设备的 Pod 也不会因为资源数字变化就自动搬到另一张 GPU 上。因此“节点有八张卡”不等于“现在能新放八张健康的卡”。

## 12.4 传统路径：Device Plugin

Device Plugin 是厂商把专用硬件交给 kubelet 管理的一种接口。NVIDIA 插件通常运行在每个 GPU 节点上：发现设备后向 kubelet 注册，并持续报告设备健康状态。

从 Pod 申请到容器拿到设备，大致经过这些步骤：

1. 插件发现节点上的 GPU，并向 kubelet 注册资源名和设备状态。
2. kubelet 把资源数量更新到 Node 状态。
3. scheduler 根据 Pod 的 GPU 数量和其他约束选择节点。
4. kubelet 的设备管理器向插件申请具体设备。
5. 插件把设备节点、挂载、环境变量或 CDI device name 等信息交给节点运行时。
6. 运行时据此创建容器，让进程可以访问分配到的 GPU。

插件负责设备发现、健康和分配细节；scheduler 负责选节点；kubelet 和运行时负责节点上的设备与容器配置。Device Plugin 不负责决定两个训练 worker 是否要作为一个整体同时启动。[Kubernetes Device Plugin 文档](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)

## 12.5 新路径：Dynamic Resource Allocation

Dynamic Resource Allocation（DRA）是另一种申请专用设备的 Kubernetes API。可以先这样理解：管理员和驱动把设备类型登记为 **DeviceClass**；任务通过 **ResourceClaim** 或模板声明需要什么设备；scheduler 和驱动根据设备类别、属性与节点条件完成匹配和分配。

DRA 核心 API 自 Kubernetes v1.34 起稳定并默认启用。但“DRA API 稳定”不表示每个 GPU 厂商驱动、共享模式和设备健康功能都稳定。Kubernetes 当前也不支持抢占已经占用 DRA 设备的 Pod；这会影响高优先级 GPU 任务等待资源时的行为。[Kubernetes DRA GA 说明](https://kubernetes.io/blog/2025/09/01/kubernetes-v1-34-dra-updates/) [DRA 文档](https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/)

以 NVIDIA GPU Operator 当前 DRA 工作流为例，设备分配需要支持 CDI 的容器运行时；GPU Operator 的该工作流还列有 Kubernetes 版本和驱动要求。完整 GPU 与已有 MIG 设备的分配支持情况，也不同于额外开启的 GPU sharing 或动态 MIG 等 alpha 能力。先查目标版本的支持矩阵，再选择 ResourceClaim 方案，不要因为 API 已稳定就推断所有硬件能力都可用。[NVIDIA DRA Driver 文档](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/dra-intro-install.html)

传统 `nvidia.com/gpu` 和 DRA ResourceClaim 是不同的申请路径。DRA 也可以通过特定配置暴露兼容的 extended resource 名称，但那是驱动和集群配置选择，不是两种 API 天生相同。

## 12.6 GPU Operator 管什么

GPU Operator 是一个负责协调 GPU 软件组件的 Kubernetes Operator。它能减少人工逐节点部署和升级组件的工作，但具体管哪些组件，取决于安装和设备分配路径。

以 NVIDIA 当前文档为例：传统 Device Plugin 路径通过 `ClusterPolicy` 协调容器工具链、设备插件、GPU 特征发现、MIG 管理和监控等组件；DRA 路径通过 `GPUCluster` 协调 DRA 驱动、ComputeDomain 和监控等组件。宿主机驱动可以预先安装，也可以由单独的 `NVIDIADriver` 资源管理；`GPUCluster` 本身不等于自动安装所有驱动。当前 NVIDIA 文档要求同一集群不能同时使用这两套 Operator 对象。[GPU Operator DRA 工作流](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/dra-intro-install.html)

因此，排障时“GPU Operator 已安装”不是充分信息。还要确认集群用了哪条分配路径，相关 DaemonSet、驱动、运行时和 DeviceClass 是否按该路径配置并健康。

## 12.7 从申请到任务 ready：完整调度链

提交 GPU 任务后，按这条链检查状态：

1. **写清任务画像**：几个 worker、每个 worker 几张 GPU、是否要求同时启动、是否限定 GPU 型号或拓扑。
2. **检查准入**：平台或队列判断 namespace quota 和当前资源计划是否允许任务开始。
3. **创建工作负载**：Job 或 Operator 创建 Pod；若要求成组启动，还要建立对应 PodGroup 或 workload 关联。
4. **选择节点**：scheduler 根据 GPU allocatable、CPU/内存、node labels、affinity、taints 和拓扑约束选择节点。
5. **分配设备**：kubelet 经 Device Plugin 或 DRA 驱动准备具体 GPU。
6. **启动应用**：运行时创建容器，框架初始化 CUDA，worker 建立 rank、通信和数据路径。
7. **确认 ready**：平台检查所有必需 worker 是否到位，并且应用达到自己定义的可训练或可服务状态。

这几种状态不要混成一个：Pod 已绑定节点，表示 scheduler 找到了节点；容器 `Running` 表示进程已启动；训练 `Ready` 还要求 GPU 初始化、worker 通信和必要数据可用。每种状态都应找对应事件和日志。

## 12.8 默认调度、Scheduling Group 与 gang

默认 scheduler 主要按单个 Pod 的资源申请和约束找节点。它不会自然推断“这四个 Pod 是同一个训练任务，要么一起拿到资源，要么都先别占卡”。

训练任务如果先启动部分 worker，其余 worker 一直 Pending，已启动的 worker 可能就占着 GPU 空等。**Gang scheduling** 的作用是把一组 Pod 放在一起评估，达到最小可调度数量后再绑定或启动。`minCount` 表示这组 Pod 至少要有多少个能同时安排，不代表模型已加载、通信已连通或整个应用已经 ready。

截至本次资料复核，Kubernetes v1.37 的 Workload/PodGroup 与 gang scheduling 已到 beta，但 `GenericWorkload` 默认关闭，需要在相关控制面组件启用；更复杂的 CompositePodGroup 仍是单独的 alpha 能力。[Kubernetes Workload API](https://kubernetes.io/docs/concepts/workloads/workload-api/) [Kubernetes v1.37 调度说明](https://kubernetes.io/blog/2026/09/08/kubernetes-v1-37-advancing-workload-aware-scheduling/)

队列和 gang 也不是同一个动作。以 Kueue 为例，Workload 准入决定任务何时获得队列额度；PodGroup/gang 决定一组 Pod 怎样一起放置；`waitForPodsReady` 在任务获准后继续观察所有 Pod 是否按时就绪，未达到条件时可撤销并重新排队。Kueue 与 Kubernetes Workload-Aware Scheduling 的 partial admission、gang 和 topology 配置存在组合边界，必须按实际版本核对。[Kueue all-or-nothing scheduling](https://kueue.sigs.k8s.io/docs/concepts/all_or_nothing/) [Kueue 与 Workload-Aware Scheduling 限制](https://kueue.sigs.k8s.io/docs/concepts/workload_aware_scheduling/)

## 12.9 GPU 碎片与可调度容量

集群空闲卡数够，不代表一个任务能找到合适的摆放位置。假设有四台节点，每台目前空闲两张卡，总共八张。一个 worker 必须单机使用四张 GPU，另一个 worker 也需要四张；这个任务现在就放不进去，因为没有任何一台节点有四张空闲卡。

这就是为什么要看**资源形状**：每个 Pod 的 GPU 数、节点内卡的组合、worker 数量和拓扑要求。按卡简单相加会丢掉这些条件。

平台可以把小任务尽量集中在部分节点，为大任务保留完整节点，按 GPU 型号分资源池，或让可恢复的低优先级任务在高峰期让位。每种方式都会改变利用率、等待时间和故障影响范围。先根据主要工作负载设计资源池，再用真实排队和放置记录调整，别套用没有数据支持的碎片阈值。

## 12.10 拓扑：节点内与集群级分别处理

GPU 拓扑可以从近到远看：CPU/NUMA 到 GPU、GPU 之间的 NVLink、GPU 到 NIC、节点间网络、机柜和交换机。训练任务通信频繁时，这些距离可能影响吞吐；具体硬件路径见第 7、8 章。

Kubernetes **Topology Manager** 运行在 kubelet 侧，收集 CPU 和设备管理器提供的 NUMA 提示，尽量让同一个节点内的资源分配相互协调。某些策略在条件不满足时还可能拒绝 Pod。[Kubernetes Topology Manager 文档](https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/)

它解决的是节点内 NUMA 对齐，不会自动替集群 scheduler 决定多个 worker 应该放在同一机柜或靠近同一组网络路径。跨节点拓扑要靠上层标签、调度扩展、DRA 属性或 workload-aware topology 能力，并用目标任务实际通信指标验证。约束加得越多，适合放置任务的节点也可能越少。

## 12.11 Labels、Affinity、Taints 与 Tolerations

节点标签和资源数量不是一回事：GPU 卡数由 Node 资源状态报告；标签描述节点类型，例如 GPU 型号、网络或资源池。调度规则再用这些信息决定哪些 Pod 能去哪些节点。

- **Node selector / affinity** 用来选择或偏好带有某些标签的节点。`required` 是硬条件，可能直接缩小候选节点；`preferred` 只是偏好。
- **Taint** 给节点加限制；**toleration** 让 Pod 可以接受匹配限制。Toleration 不是“必须调度到这台节点”的命令。
- **Topology spread** 按拓扑标签分散副本或限制分布，同样依赖标签准确且持续更新。

如果平台自己维护机柜或高速网络标签，要明确标签从哪来、谁负责更新、设备变更后怎样清理。旧标签可能让 Pod 永远 Pending，也可能把任务送到不合适的节点。[Node affinity](https://kubernetes.io/docs/concepts/scheduling-eviction/assign-pod-node/) [Taints and tolerations](https://kubernetes.io/docs/concepts/scheduling-eviction/taint-and-toleration/) [Topology spread](https://kubernetes.io/docs/concepts/scheduling-eviction/topology-spread-constraints/)

## 12.12 GPU 独占、MIG、时间片与 MPS

“申请一张 GPU”可能意味着独占一整张设备，也可能意味着和其他任务共享。选择前先说清要的是显存隔离、故障隔离、算力约束，还是提高小任务的资源利用率。

| 方式 | 可以怎样理解 | 主要限制 |
|---|---|---|
| 整卡独占 | 一个任务独占一个完整 GPU 资源单位 | 小任务可能用不满设备，但资源语义最清楚 |
| MIG | 在支持的 GPU 上划出硬件 GPU 实例 | 可用 profile 由型号和配置决定，重配可能需要停止 GPU 工作负载，某些环境还要重启节点 |
| Device Plugin time-slicing | 多个 Pod 轮流使用同一 GPU 的计算时间 | 不是硬件分区；没有 MIG 式显存和故障隔离，申请多个 replica 不保证获得成比例算力 |
| MPS | 由 CUDA 多进程服务协调多个 GPU 客户端 | 是否支持取决于插件/驱动路径和版本；NVIDIA Device Plugin 路径标记为 experimental，DRA 的 `MPSSupport` 另为 alpha gate |

MIG 的 profile 和 Kubernetes 资源名取决于 GPU 型号、MIG strategy 和插件配置。更改 MIG geometry 不是普通的 Pod 资源编辑；MIG Manager 通常要先停止 GPU 工作负载，部分场景还需要重启。[NVIDIA GPU Operator MIG 文档](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html)

NVIDIA Device Plugin 的 time-slicing 把共享访问作为多个可调度副本发布，但多个副本不是多个完整 GPU，也不承诺比例算力。该路径下 DCGM Exporter 不能把指标准确关联到每个容器。MPS 和 time-slicing 也不是同一种隔离方式；部署前查所选 Operator、Device Plugin 或 DRA 驱动的实际支持状态。[NVIDIA time-slicing 文档](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html) [NVIDIA Device Plugin 文档](https://github.com/NVIDIA/k8s-device-plugin)

## 12.13 训练与推理的资源画像

同样申请 GPU，训练和在线推理关心的形状不同。

| 任务 | 先确认什么 | 运行成功看什么 |
|---|---|---|
| 分布式训练 | worker 数、每个 worker 的 GPU 数、是否需要同时启动、通信拓扑、checkpoint 路径 | 所有 worker ready、通信建立、训练步推进 |
| 在线推理 | 副本数、模型分片、GPU 显存和型号、启动时间、服务扩缩策略 | readiness、延迟、错误率和可服务容量 |

训练可以由 Job 或训练 Operator 管理；推理可以用 Deployment、StatefulSet 或 serving Operator。具体对象不会自动提供 gang、队列、公平性或 SLO。平台要把用户的任务需求转换成对象、资源申请和可观测状态。

## 12.14 Namespace、Quota 与租户治理

Namespace 用于组织对象和应用权限；RBAC 控制谁可以操作对象；ResourceQuota 限制 namespace 聚合申请多少资源。传统 GPU extended resource 常用 `requests.nvidia.com/gpu` 作为配额维度。DRA claim 可以按 DeviceClass 的设备额度统计；如果驱动还发布了兼容 extended resource，也要按对应资源名核对配额规则。[Kubernetes ResourceQuota 文档](https://kubernetes.io/docs/concepts/policy/resource-quotas/)

Quota 只表示“这个 namespace 最多可以申请多少”，不表示集群现在有足够的卡，也不表示任务一定公平地拿到资源。GPU 型号、节点空闲形状、队列准入、拓扑和设备健康仍会影响任务能否启动。成本核算、数据隔离、密钥权限也要分别设计。

## 12.15 监控与资源归因

查资源时把这些问题分开：节点总共报告多少 GPU？有多少可供新 Pod 申请？设备分给了哪个 Pod？设备有没有在工作？训练任务有没有取得进展？一个指标通常只能回答其中一部分。

建议把 node、GPU 或 MIG 实例标识、Pod、namespace、Job/Deployment 和团队的映射保留下来。再结合 scheduler events、队列状态、设备健康、GPU 利用率/显存、训练吞吐或服务延迟来定位问题。

DCGM Exporter、Prometheus 和 Grafana 是常见实现，但标签和 Pod 归因受具体部署影响。尤其在 NVIDIA Device Plugin time-slicing 下，不能假设 DCGM Exporter 能把设备指标精确分给每个容器。还要区分“GPU 已分配”“GPU 正在忙”和“模型训练或服务正在有效推进”。

## 12.16 常见故障与排查顺序

先确定任务卡在资源路径的哪一步，再去看对应日志。`Pending`、`Running` 和应用 `Ready` 不是同一个结果。

### 12.16.1 Pod 一直 Pending

先看 Pod events 和 Workload/队列状态，再依次查：

1. 任务有没有通过队列准入？namespace quota 是否允许申请？
2. 每个 Pod 需要的 GPU 数量，是否能在同一个候选节点上满足？
3. GPU 型号、node affinity、taint/toleration 和拓扑标签是否把候选范围限制得过窄？
4. 如果有多个 worker，集群是否启用了所需的 gang 或 all-or-nothing 机制？
5. 如果走 DRA，DeviceClass、ResourceClaim 和驱动是否能完成分配？

镜像拉取失败通常发生在节点已被选中、容器准备阶段；这和 scheduler 找不到 GPU 节点不是同一类问题。

### 12.16.2 Pod 已启动，但容器看不到 GPU

确认节点驱动与插件/DRA 驱动是否健康；确认任务实际走 Device Plugin 还是 DRA 路径；再看 kubelet 分配结果、容器运行时是否暴露设备，以及容器里的 `nvidia-smi` 和框架 CUDA 初始化。第 11 章介绍容器和驱动检查。

### 12.16.3 节点明明有空闲卡，任务仍排队

查空闲 GPU 是否满足每 Pod 的资源形状、型号、健康、标签和拓扑条件；再查 quota、队列准入、gang 状态和资源碎片。节点 GPU 利用率低不代表 scheduler 能把这些卡组合成当前任务所需的形状。

### 12.16.4 只有部分 worker ready

逐个查看 Pod events 和容器日志，确认 rank/world size、服务发现、设备、数据和 checkpoint 路径。若使用 Kueue 的 `waitForPodsReady`，核对超时、eviction 和重新入队状态。不要让部分 worker 无期限占卡等待其余 worker。

### 12.16.5 MIG 或共享配置变化后资源异常

核对节点当前 MIG strategy 和实际发布的资源名；确认重配是否按维护流程停止工作负载，device plugin 是否重新注册资源。若使用 time-slicing，监控归因能力要按对应 exporter 支持确认。

## 12.17 贯穿示例：两个 worker 的训练作业

回到开头的任务：两个 worker，每个需要四张 GPU。平台不预设哪种插件或调度扩展已安装，而是逐步确认集群实际能力。

1. **描述任务**：记录 worker 数、每个 worker 的 GPU 数、镜像、代码和数据版本；说明是否要求同时启动、GPU 型号或网络拓扑。
2. **选资源申请路径**：若节点用传统 NVIDIA Device Plugin，Pod 申请相应 extended resource；若集群用 DRA，就通过 DeviceClass/ResourceClaim 指定设备，并按 NVIDIA 驱动和 CDI 版本确认支持。
3. **等准入**：队列和 namespace quota 检查任务是否可以开始。若集群没有足够额度，先停在这里，不应创建一组已经部分占卡的 worker。
4. **整体放置**：scheduler 找到能满足两个 worker 资源形状和节点约束的放置方案。若任务要求成组启动，要确认 PodGroup/gang 或 Kueue 组合功能在目标集群已启用且配置兼容。
5. **节点分配设备**：kubelet 与 Device Plugin 或 DRA 驱动为两个容器准备 GPU，容器运行时再暴露设备。
6. **验证应用**：每个 worker 初始化 CUDA、确认设备数量，建立 rank 和通信；确认数据与 checkpoint 路径可访问。
7. **报告任务 ready**：只有当所有必需 worker 已满足应用启动条件，平台才把训练作业标记为真正运行。

如果任务停在第 3 步，看队列与 quota；停在第 4 步，看 Pod events、资源形状和节点约束；停在第 5 步，看 kubelet、插件/DRA 驱动和 runtime；停在第 6 步，看容器日志、worker 握手、通信和数据路径。这个顺序能把“GPU 任务没跑起来”拆成可验证的问题。

## 12.18 面试回答与常见追问

面试官问“你会怎样用 Kubernetes 管理大模型 GPU 任务”，可以沿这项两 worker 训练任务回答：

> 我先把需求写成资源画像：worker 数、每个 worker 的卡数、是否必须同时启动、型号和拓扑要求。传统路径由 Device Plugin 把 GPU 注册成整数型 extended resource；另一条路径是 DRA，用 DeviceClass 和 ResourceClaim 描述设备。准入系统决定任务什么时候进入集群，scheduler 负责找节点，kubelet 和设备驱动负责分配，runtime 负责把 GPU 暴露给容器。最后还要看框架和 worker 是否 ready。资源放置时考虑每个 Pod 的卡数、节点约束、碎片和通信拓扑；多 worker 训练要区分队列准入和 gang。共享模式按整卡、MIG、time-slicing 或具体版本支持的 MPS 能力选择。监控同时看申请、分配、设备利用率和训练进展，不能用一个 GPU utilization 数字代替任务状态。

可以继续准备这些追问：

- **DRA 稳定了，是不是所有 GPU share 功能都稳定？** 不是。核心 API 和厂商驱动功能成熟度不同，按实际驱动版本与 feature gate 核对。
- **队列准入和 gang scheduling 有什么区别？** 队列决定任务何时获得额度；gang 处理多个 Pod 如何作为组放置；应用 readiness 还要继续检查 worker 和通信。
- **集群空闲 GPU 数够，任务为什么 Pending？** 卡必须满足每个 Pod 的卡数、型号、节点约束、拓扑、健康和组调度条件。
- **time-slicing 申请四份就有四倍算力吗？** 没有这种保证；它发布共享访问副本，也没有 MIG 式显存和故障隔离。
- **GPU Operator 安装好了是否代表可用？** 不代表。还要确认传统插件或 DRA 路径、驱动、运行时、设备状态和任务实际验证。

## 12.19 练习与本章小结

### 12.19.1 练习

1. 写一个传统 Device Plugin GPU Pod 申请，解释为什么 extended resource 不能像 CPU 一样 overcommit。
2. 为一个两个 worker 的训练任务画出从队列准入到应用 ready 的状态路径，给每一步写一个可检查的证据。
3. 面对长期 Pending，分别列出资源不足、quota、节点约束、gang 和 DRA claim 失败的排查项。
4. 为小型推理服务比较整卡、MIG 与 time-slicing 的隔离、资源语义和监控边界。
5. 为训练任务选择一个拓扑约束，并说明它对通信和候选节点数量的影响。

### 12.19.2 本章小结

GPU 申请只是开始：任务还要通过准入和配额，找到合适的节点，完成设备分配和容器启动，再由框架与 worker 验证应用 ready。传统 Device Plugin 和 DRA 是不同的资源路径；DRA 核心稳定不代表厂商功能都稳定。整卡、MIG、time-slicing 和 MPS 的语义也不同。排障时按任务状态逐层查看证据，比只看空闲卡数或 GPU 利用率更可靠。

下一章进入队列、优先级、抢占、公平性和配额策略。

## 本章面试题

**Q1：Kubernetes 中 Pod、容器、节点与 GPU 资源怎样关联？**
回答要点：Pod 是调度最小单元（一个或多个容器共享网络/卷/资源）/节点承载 Pod；GPU 作为扩展资源（device plugin 上报 nvidia.com/gpu 等）被调度器计数分配，容器 requests/limits 声明；应用通过设备插件/运行时看到设备，调度不等于 GPU 健康/隔离。

**Q2：GPU 资源为什么需要 device plugin/设备管理？**
回答要点：Kubernetes 默认不认识 GPU；device plugin 发现/上报设备健康/分配/挂载到 Pod，配合容器 runtime/驱动暴露；还需 MIG/共享/拓扑/NUMA/显存信息。插件版本/驱动/节点标签不一致会出现可调度但不可用或分配错。

**Q3：Pod 一直 Pending 的常见原因如何排查？**
回答要点：资源不足/requests 超节点、GPU 类型/标签/亲和/污点不符、配额/命名空间限制、PVC/存储未绑定、调度器/插件异常、优先级/抢占/Pod 开销、镜像/配置；看 Pod 事件/调度器日志/节点 allocatable/taints/配额，不只看“有空闲 GPU”。

**Q4：Pod 已启动但容器看不到 GPU 怎么查？**
回答要点：检查 Pod 是否真的请求/分配 GPU（limits/资源名）、节点 device plugin/驱动、runtime/容器 capabilities/设备节点、CUDA/镜像兼容、nvidia-container-runtime/挂载、MIG/共享配置；对照宿主机 nvidia-smi 与容器内，区分调度成功 vs 设备暴露失败。

**Q5：节点有空闲 GPU 任务却排队，可能是什么原因？**
回答要点：requests 粒度为整卡/显存/MIG 不匹配、CPU/内存/临时存储/PVC/主机端口不足、拓扑/亲和/污点/配额/优先级/命名空间限制、fragmentation、device plugin/缓存/节点 NotReady，或调度器未感知拓扑；需看全资源账本与调度约束。

**Q6：只有部分 worker ready 时训练为什么会 hang？**
回答要点：分布式作业可能要求所有 rank/worker 或 gang；未 ready 的 Pod/节点导致其他 rank 等待初始化/集体通信超时。需检查 gang/启动顺序/网络/PVC/镜像拉取/配额/节点失败，设置等待/失败/重试/缩容和诊断。

**Q7：MIG 或共享 GPU 配置变化后资源异常如何诊断？**
回答要点：MIG profile/实例切分/显存/算力/设备 ID 与 device plugin/调度器资源名/容器映射可能不一致；共享/时间片影响隔离/性能。检查节点 MIG 配置、插件上报、Pod 请求/分配、驱动/运行时和实际设备，按静态配置+运行时核对。

**Q8：Kubernetes 调度为什么不足以完成 AI 训练调度？**
回答要点：K8s 默认调度多为基础 requests/affinity/taints，不完整理解 GPU 拓扑/带宽/NVLink/NUMA、gang/队列/配额/抢占/公平/弹性/checkpoint/多租户和作业状态；需调度器扩展/operator/作业系统。K8s 管生命周期但 AI 工作负载语义需上层。

**Q9：节点/GPU 拓扑与多租户在 K8s 中如何表达？**
回答要点：节点标签/资源、NUMA/设备拓扑插件、节点亲和/拓扑管理器、taints/容忍、namespace/quota/NetworkPolicy/RBAC；GPU 独占/MIG/共享需 device plugin/CRD/策略。租户隔离要覆盖网络/存储/Secrets/调度，不只 namespace。

**Q10：K8s 中 GPU 故障/驱逐/重启怎样影响训练任务？**
回答要点：节点 NotReady/设备故障/驱逐会让 Pod 终止，普通 Deployment/Job 可能重建但分布式训练需处理 rank/拓扑/checkpoint/重复/作业状态；需 operator/作业控制器、故障检测/容忍、checkpoint/恢复和避免同时重建/重复写。
