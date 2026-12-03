# 第 12 章 Kubernetes 与 GPU 资源管理

上一章讲了容器镜像和 GPU 运行时。本章继续追踪 GPU 任务进入集群后的路径：平台把任务需求交给 Kubernetes，Kubernetes 如何选节点，节点怎样挑出具体 GPU，容器又如何获得设备？

先看一个常见误解：“Pod 写了 `nvidia.com/gpu: 4`，Kubernetes 就帮我把训练的四张卡准备好了。”这只是资源申请。节点上还要有健康且可分配的设备，插件或 DRA 驱动要能完成分配，容器运行时要能暴露设备，框架要能初始化 GPU。多 worker 训练还要协调整组 Pod 的启动和拓扑。

> Kubernetes 管理工作负载和资源 API。GPU 插件或 DRA 驱动负责设备分配；运行时负责设备暴露；队列、拓扑和分布式训练控制器提供更高层的工作负载语义。

## 12.0 本章范围与版本边界

本章讨论 Kubernetes 上的 GPU 资源表达、设备分配、工作负载组、共享、拓扑、多租户和排障。GPU/网卡/交换机的物理拓扑在第 7、8 章展开；CUDA 用户态、驱动与容器环境在第 11 章展开；队列、优先级、抢占和公平性在第 13 章展开。

Kubernetes 的 API 和 GPU 厂商插件都在更新。本章用 Kubernetes 官方文档说明上游语义，用 NVIDIA 文档说明 NVIDIA 实现；资源 API 成熟度不代表每个集群都启用了相同功能。部署前要核对集群版本、API、feature gate、Operator 和设备驱动支持矩阵。本章的研究来源和适用边界见[研究记录](../../research/book23-kubernetes-gpu-resource-management-2026-12-02.md)。

## 12.1 Kubernetes 在 AI Infra 中的位置

Kubernetes 是容器编排和资源管理底座。它提供声明式对象、控制器、服务发现、资源申请、节点选择、健康检查和滚动发布等机制。训练平台、评估平台和推理平台可以把自己的任务对象翻译成 Pod、Job、Deployment 或自定义资源。

Kubernetes 本身不等同于 AI 任务平台。一个训练任务除了 Pod 之外，还可能需要：

- 工作负载级排队和配额准入；
- 多 worker 同时启动；
- rank、master 地址和 rendezvous 配置；
- GPU、网卡和存储的拓扑约束；
- 任务失败后的 checkpoint 恢复；
- 按团队或项目归属的资源和成本记录。

这些语义可能由 operator、调度扩展或平台控制面提供。需要分清是谁创建对象、谁决定何时准入、谁把 Pod 放到节点、谁分配节点设备，以及谁判断训练任务真正 ready。

## 12.2 对象与控制面角色

先认识本章会反复出现的对象：

- **Pod**：Kubernetes 调度和运行容器的基本对象。多个容器可以在同一个 Pod 中共享网络和卷。
- **Node**：集群工作节点。节点状态会报告资源容量和当前可调度量。
- **Job / Deployment / StatefulSet**：不同类型的控制器。Job 用于完成型任务，Deployment 常用于无状态服务，StatefulSet 为稳定身份和存储等有状态需求提供控制语义。
- **Namespace**：对象和资源配额的逻辑作用域。
- **CRD 与 Operator**：用于扩展 Kubernetes API 和协调自定义对象的机制。PyTorchJob、MPIJob、RayJob、InferenceService 等依赖相应安装的 operator 或控制器，不是 Kubernetes 核心 API 自动提供的对象。

Kubernetes 控制面和节点上的组件也各司其职：

1. API server 校验和保存对象。
2. 控制器按期望状态创建或更新 Pod。
3. 准入、队列或平台规则决定任务是否可以开始。
4. scheduler 选择满足约束的 Node 并绑定 Pod。
5. kubelet 在已选节点上创建容器，并协调节点资源管理器。
6. Device Plugin 或 DRA 驱动准备具体设备，容器运行时按接口暴露设备。
7. 应用初始化 CUDA、通信和模型后，才达到任务自身的 ready 状态。

## 12.3 GPU 资源如何表达

传统 NVIDIA Kubernetes Device Plugin 会把 GPU 作为 extended resource 发布，常见资源名是 `nvidia.com/gpu`。Pod 可以在容器资源限制中申请数量：

```yaml
resources:
  limits:
    nvidia.com/gpu: 2
```

这表示容器请求两个该资源单位。对于传统 extended resources，数量是整数，不允许像 CPU 一样 overcommit；如果同时填写 request 和 limit，两者必须相等。[Kubernetes 资源管理文档](https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/)说明了这项约束。整卡资源名也不会自动切分成显存或算力份额；共享需要设备插件或其他资源机制明确支持。

看节点资源时还要区分 `capacity` 和 `allocatable`：

- **capacity** 表示节点报告的资源总量。
- **allocatable** 表示可用于调度新 Pod 的资源量，可能因为设备不健康或节点策略而少于 capacity。
- 已经绑定到节点的 Pod 即使后来遇到设备故障，也不一定能被自动迁移到健康 GPU。

Device Plugin 报告设备不健康时，kubelet 会降低对应资源的 allocatable 数量，但节点 capacity 不变；已有 Pod 仍可能因为设备故障而失败。[Device Plugin 文档](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)说明了该状态变化。

## 12.4 传统路径：Device Plugin

Kubernetes 的 Device Plugin 框架允许厂商或平台把需要专门初始化的硬件资源注册给 kubelet。NVIDIA 插件通常以 DaemonSet 等形式运行在 GPU 节点上，发现 GPU 后向 kubelet 注册资源类型和健康状态。

一次设备分配大致经过：

```text
NVIDIA Device Plugin 发现设备
        ↓ 注册资源、报告健康状态
kubelet 更新 Node capacity / allocatable
        ↓
scheduler 按 Pod 的 extended resource 申请选择 Node
        ↓
kubelet Device Manager 调用插件 Allocate
        ↓
插件返回设备节点、挂载、环境变量或 CDI device name
        ↓
容器运行时创建可访问 GPU 的容器
```

插件负责提供设备专属的发现、健康和分配实现；scheduler 负责按已发布的资源和 Pod 约束选节点；kubelet 与容器运行时负责节点上的分配和容器配置。[Kubernetes Device Plugin 文档](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)描述了注册与 Allocate 流程。

Device Plugin 不是 scheduler，也不决定一个多 worker 训练任务是否应该整体启动。它把单个节点的设备变成 Kubernetes 可分配的资源，工作负载整体性和队列策略需要上层能力。

## 12.5 新路径：Dynamic Resource Allocation

Dynamic Resource Allocation（DRA）是 Kubernetes 的另一种设备申请方式。集群管理员和设备驱动提供 **DeviceClass**；工作负载通过 **ResourceClaim** 或 **ResourceClaimTemplate** 声明设备需求；调度器将符合要求的设备 claim 与可访问该设备的节点匹配。它能表达比单个整数资源名更丰富的设备类别和属性。

DRA 核心 API 自 Kubernetes v1.35 起稳定，但具体 GPU 驱动的能力需要单独核对。以 NVIDIA GPU Operator 当前 DRA 文档为例，完整 GPU 和已有 MIG 设备分配与 GPU sharing 等功能的成熟度不同，部分 sharing 和设备健康能力仍标为 alpha 并默认关闭；该路径还要求兼容 CDI 的容器运行时。NVIDIA 当前文档将传统路径与 DRA 路径配置为不同的 Operator 资源（ClusterPolicy 与 GPUCluster），并不支持在同一集群里同时使用这两套对象。[Kubernetes DRA 文档](https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/)与[NVIDIA DRA 驱动文档](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/dra-intro-install.html)分别说明了核心 API 和当前 NVIDIA 实现条件。

所以，不能把 DRA 的“稳定”直接翻译成“所有 GPU 功能都已稳定”。也不能把 ResourceClaim 当作传统 `nvidia.com/gpu` request 的换名：两种方式的资源对象、驱动和配置路径不同。Kubernetes 当前文档还说明 scheduler 暂不支持抢占 DRA 资源；队列和抢占策略需要按实际 API 路径核验。

## 12.6 GPU Operator 管什么

GPU Operator 用 Kubernetes Operator 模式协调 GPU 节点的软件组件。常见组件包括 NVIDIA 驱动、Container Toolkit、Device Plugin、GPU Feature Discovery、MIG Manager 和 DCGM / DCGM Exporter。[GPU Operator 文档](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/overview.html)将其定位为 GPU 软件栈的自动化管理层。

这不表示每个部署都必然由 Operator 安装和管理整套组件。平台可以预装驱动或使用发行版提供的容器运行时；GPU Operator 的具体配置也取决于传统 Device Plugin 或 DRA 路径。NVIDIA 当前文档将传统设备插件路径和 DRA 路径分开配置，分别使用 `ClusterPolicy` 和 `GPUCluster` 对象，不能只看“Operator 已安装”就假定 GPU 资源路径已经就绪。

Operator 减少的是重复配置和升级工作，不会替平台决定适合的 GPU 资源语义、更新窗口、租户权限、拓扑约束或应用级验收条件。还需读懂它管理的组件状态、版本和变更影响。

## 12.7 从申请到任务 ready：完整调度链

把 GPU 任务放进集群时，可以按下面顺序检查：

1. **工作负载画像**：任务需要多少 worker、每个 worker 几张 GPU、是否必须同时启动、有哪些 GPU 型号或拓扑条件。
2. **准入与队列**：平台或 Kueue 等系统检查 namespace quota、队列资源和优先级，决定任务何时允许开始。
3. **Pod 生成与组语义**：Job/operator 为训练任务创建 Pod，并按配置关联 PodGroup 或其他协调对象。
4. **节点放置**：scheduler 根据 GPU allocatable、CPU/内存、标签、亲和性、taint 和拓扑插件选择节点。
5. **节点设备分配**：kubelet 调用 Device Plugin 或处理 DRA claim，把 GPU 设备准备给容器。
6. **容器和应用初始化**：运行时暴露设备；框架初始化 CUDA；worker 建立 rank 和通信；模型、数据与 checkpoint 可访问。
7. **工作负载 readiness**：平台根据所有 worker、服务探针或任务状态判定是否真正开始执行。

“Pod 已绑定节点”“容器已 Running”和“分布式任务 ready”是三个不同的状态。它们需要不同证据：Pod events、设备插件状态、容器日志、框架错误、worker readiness 和通信状态。

## 12.8 默认调度、Scheduling Group 与 gang

默认 scheduler 按单个 Pod 的资源请求和调度约束寻找节点，不会凭空推断多个 Pod 必须作为一个训练任务整体启动。若 worker Pod 分批启动，先启动的 Pod 可能占着 GPU 等待其他 worker，任务无法进入训练。

Gang scheduling 要求一组 Pod 达到规定的最小数量后才绑定或开始；失败处理还要考虑资源释放和重试。上游 Kubernetes 已提供 **Scheduling Group / PodGroup** 能力：当前官方文档标记 Scheduling Group 自 v1.37 起为 beta，但默认关闭，需要在相关组件启用 `GenericWorkload` feature gate；它支持按 PodGroup 的策略进行 group scheduling。层级化 `CompositePodGroup` 则是单独的 alpha 能力，同样默认关闭。[Scheduling Group 文档](https://kubernetes.io/docs/concepts/workloads/pods/scheduling-group/)会随 Kubernetes 版本更新，因此要按集群版本核实可用 API 与 gate。

Kueue 等队列系统解决的是另一层问题：把 Workload 作为准入和配额单位，决定何时向集群释放任务；等待 Pods ready 超时后可以撤销准入并重排。Kubernetes PodGroup 的 gang 绑定、Kueue 的 workload 准入与 ready 检查并不是同一个阶段。两者结合时还需核实 topology 和 partial admission 配置，不能把任意组合都视为安全。[Kueue 的 all-or-nothing 机制说明](https://kueue.sigs.k8s.io/docs/concepts/all_or_nothing/)和[与 Kubernetes Workload-Aware Scheduling 的组合限制](https://kueue.sigs.k8s.io/docs/concepts/workload_aware_scheduling/)给出了当前实现边界。

## 12.9 GPU 碎片与可调度容量

集群的“空闲 GPU 总数”不等于“当前任务能使用的 GPU 数”。关键是空闲设备是否能按任务要求组合起来。

假设四台节点各有两张可分配 GPU：

- 一个需要单节点八卡的任务无法放置，尽管集群总计有八张空闲卡。
- 一个由四个 worker 组成、每个 worker 需要同节点两张卡的任务，在节点间网络、gang 能力和其他约束都满足时，可能分别放到四台节点。
- 如果任务还要求同一机柜或特定 GPU-NIC 路径，候选节点集合会进一步收缩。

这就是资源碎片与放置形状之间的关系。缓解方法可能包括把小任务集中到部分节点、为大任务保留完整节点、按 GPU 类型组织资源池、允许可恢复的低优先级任务让位，或减少不必要的硬拓扑约束。每种办法都会改变等待时间、利用率或故障域，不能只追求一项数字。

## 12.10 拓扑：节点内与集群级分别处理

GPU 的拓扑不止是节点标签，还包括 GPU-GPU 互联、GPU 与 CPU/NUMA 的距离、GPU-NIC 路径、节点间网络和机柜结构。任务的通信模式决定这些路径是否重要：高频张量并行组、跨节点同步和在线推理副本需要的放置条件不同。具体硬件路径见第 7、8 章。

Kubernetes **Topology Manager** 位于 kubelet 侧，协调 CPU、设备等本地资源管理器提交的 NUMA hints，减少同一个 Pod 的 CPU 和设备落在不理想 NUMA 域的情况。[Topology Manager 文档](https://kubernetes.io/docs/tasks/administer-cluster/topology-manager/)描述的是节点内的资源对齐职责。

这不等于默认 scheduler 已知道如何把一个多节点训练作业的所有 rank 放进最佳 NVLink/NIC/机柜组合。跨节点拓扑通常还要用节点标签、affinity、调度扩展、DRA 设备属性或 workload-aware topology 能力，并通过目标任务的通信和端到端指标验证。约束越严格，潜在通信局部性越好，但可放置容量也可能越小。

## 12.11 Labels、Affinity、Taints 与 Tolerations

Kubernetes 的基础调度约束各自解决不同问题：

| 机制 | 用途 | 需要注意 |
| --- | --- | --- |
| Node label | 描述节点属性，如 GPU 型号、网络类型或资源池 | 标签不是 GPU 数量；容量由 Node 资源状态表达 |
| Node selector / affinity | 要求或偏好 Pod 选择带有特定标签的节点 | required 约束会缩小候选节点；preferred 是偏好而非保证 |
| Taint | 按 `NoSchedule`、`NoExecute` 等 effect 限制新 Pod 或驱逐已有 Pod | 可用于专用 GPU 或维护节点 |
| Toleration | 允许 Pod 接受匹配的 taint | 有 toleration 不等于一定会被调度到该节点 |
| Topology spread | 按指定拓扑键分散或约束副本 | 需要准确的拓扑标签和适合的约束策略 |

[Node affinity](https://kubernetes.io/docs/concepts/scheduling-eviction/assign-pod-node/)、[taints/tolerations](https://kubernetes.io/docs/concepts/scheduling-eviction/taint-and-toleration/) 和 [topology spread constraints](https://kubernetes.io/docs/concepts/scheduling-eviction/topology-spread-constraints/) 的具体调度行为由各自的规则决定；组合硬约束前应检查候选节点集合。

GPU Feature Discovery 等组件可以生成设备属性标签；平台自定义的网络、机柜和资源池标签则需要定义来源、更新责任和失效策略。标签过期或格式不一致会造成 Pod 长期 Pending，或被放到不符合任务意图的节点。

## 12.12 GPU 独占、MIG、时间片与 MPS

“Pod 申请一张 GPU”可能对应不同设备语义。选择前要先明确显存隔离、故障隔离、算力保证、应用兼容和利用率目标。

| 方式 | 资源语义 | 主要边界 |
| --- | --- | --- |
| 整卡独占 | 一个工作负载独占一个 GPU 资源单位 | 容易理解，但小负载可能浪费显存或算力 |
| MIG | 在支持的 GPU 上划分硬件 GPU 实例 | profile 和资源名依 GPU、插件策略及 Operator 配置；改动配置可能影响正在运行的工作负载 |
| Time-slicing | 插件将同一 GPU 暴露为多个可调度访问副本 | 不提供 MIG 式显存与故障隔离，也不保证申请多个副本就获得成比例算力 |
| MPS | 通过 CUDA 多进程服务协调多个客户端共享 | 支持状态、资源控制和与 MIG 的兼容性依具体实现和版本而定 |

MIG 的 profile 和资源名不是跨型号固定的。NVIDIA GPU Operator 会按选择的策略决定如何向 Kubernetes 呈现 MIG 设备；更改 MIG 配置时，MIG Manager 可能需要先停止 GPU 相关工作负载，部分环境还需重启节点。[GPU Operator MIG 文档](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-operator-mig.html)说明了这种重配置流程。

Time-slicing 把同一物理 GPU 的访问以多个 replica 发布，便于某些小负载共享设备，但 replica 不是硬件隔离分区。NVIDIA 文档明确指出它没有 MIG 的内存和故障隔离，也没有按请求数量比例提供算力保证；启用 NVIDIA Device Plugin time-slicing 时，DCGM Exporter 还不能把指标关联到具体容器。[Time-slicing 文档](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html)

MPS 也不能笼统视为 MIG 的替代品。NVIDIA 当前 [Device Plugin 文档](https://github.com/NVIDIA/k8s-device-plugin)将 MPS 支持标为实验性，并说明设备启用 MIG 时不支持这条 MPS 路径；NVIDIA DRA 路径则有独立的 alpha `MPSSupport` gate。部署前按所用 GPU、Operator、驱动和插件版本确认支持状态；再根据模型显存、负载隔离和性能波动做真实验证。

## 12.13 训练与推理的资源画像

训练和推理都申请 GPU，但调度关心的形状不同：

| 维度 | 分布式训练 | 在线推理 |
| --- | --- | --- |
| 主要单位 | 需要协同的 worker/rank 组 | 可独立扩缩的服务副本或模型分片 |
| 资源约束 | 每 worker GPU 数、worker 总数、同时启动和通信拓扑 | GPU 型号/显存、模型分片、并发和服务容量 |
| 运行状态 | 训练进度、worker 全组 ready、checkpoint 恢复 | readiness、请求延迟、错误率、扩缩容和模型加载 |
| 常见控制对象 | Job 或由 operator 提供的 TrainingJob CRD | Deployment、StatefulSet 或 serving operator 的 CRD |
| 失败影响 | 一个 worker 失败可能让整组训练停滞 | 单副本失败可能由服务控制器替换，但容量暂时下降 |

这些对象只表达不同运行模式，并不会自动提供 gang、资源队列或 SLO。平台需要把用户的任务画像转换成标准资源申请、拓扑约束、控制器对象和可观测状态。

## 12.14 Namespace、Quota 与租户治理

Namespace 提供对象作用域，RBAC 控制谁能创建、读取或修改对象；ResourceQuota 限制某个 namespace 聚合申请的资源量。对于传统 GPU extended resource，可用 `requests.<resource-name>` 形式约束 namespace 的 GPU 申请：

```yaml
apiVersion: v1
kind: ResourceQuota
metadata:
  name: gpu-request-quota
spec:
  hard:
    requests.nvidia.com/gpu: "16"
```

[Kubernetes ResourceQuota 文档](https://kubernetes.io/docs/concepts/policy/resource-quotas/)说明扩展资源与 DRA claims 的配额表达方式。DRA 资源申请使用 DeviceClass / ResourceClaim 相关的 quota 维度，不应与传统资源名混为一谈。

Quota 是申请额度，不是实时使用率、调度公平、成本账单或可用 GPU 的保证。即使 namespace quota 允许申请十六张 GPU，集群也可能暂时没有符合任务 GPU 型号、节点数或拓扑约束的资源。队列准入、公平策略、数据访问、镜像权限、密钥和网络隔离还需要各自的机制。

## 12.15 监控与资源归因

GPU 监控需要把节点指标和工作负载关联起来。建议保留从 node、GPU/MIG 实例标识、Pod、namespace 到 Job 或 serving deployment 的映射，并把资源申请与实际利用率分开看。

| 观测对象 | 能回答的问题 | 不能单独回答的问题 |
| --- | --- | --- |
| Node capacity / allocatable | 节点总共报告多少资源、还有多少可供新 Pod 申请 | GPU 当前是否有有效计算 |
| Pod resource request / assignment | 哪个工作负载申请或被分配了资源 | 实际算力利用率和显存压力 |
| DCGM 等 GPU 指标 | 利用率、显存、温度、功耗、错误等设备状态 | 未关联 Pod 时无法直接归属团队或任务 |
| Scheduler events / queue status | 为什么还未准入或没有选中节点 | 容器内 CUDA 或模型是否能正常运行 |
| 训练/服务指标 | worker 状态、吞吐、延迟、错误率 | 节点资源分配全貌，除非加入资源映射 |

DCGM Exporter、Prometheus 和 Grafana 是常见组件组合，但指标名称、标签和 Pod 归因依部署而异。尤其启用 NVIDIA Device Plugin time-slicing 时，不能假设 DCGM Exporter 能提供准确的逐容器归因。还需区分设备被分配、设备正在忙碌与任务有效进展这三件事。

## 12.16 常见故障与排查顺序

先看具体对象状态和事件，再确定故障在哪一层。不要把所有 `Pending` 都归结为 GPU 数不足，也不要把 Pod `Running` 当成 CUDA 已经可用。

### Pod 长期 Pending

用 Pod events 和队列/准入状态查看实际原因：

1. GPU 不足：检查节点 `allocatable`，并核对每个 Pod 的 GPU 请求形状。
2. Namespace quota 或队列容量不足：区分 API 准入拒绝、Workload 未准入和 Pod 调度失败。
3. Node selector、required affinity 或 taint/toleration 不匹配：检查候选节点和标签治理。
4. Gang/PodGroup 尚未满足 `minCount`：查看组状态和 feature gate。
5. DRA claim 未分配或驱动不兼容：检查 DeviceClass、ResourceClaim、驱动和 CDI 配置。
6. 拓扑或 MIG profile 约束过窄：检查资源名与 GPU 节点实际发布的标签、设备类型。

镜像拉取失败通常发生在 Pod 已绑定节点、容器创建或启动阶段，应与 scheduler 找不到节点分开排查。

### Pod 已启动但看不到 GPU

先看节点驱动和插件/DRA driver 是否健康，再确认 Pod 走的是 device-plugin 还是 DRA 路径、实际分配了哪些设备，以及 runtime 是否成功暴露设备。然后进入容器检查 `nvidia-smi`、框架 CUDA 初始化和简单设备运算。容器运行时与 CUDA 版本边界见第 11 章。

### 节点有空闲 GPU，任务仍排队

看空闲卡是否在符合 GPU 类型、节点、机柜和 NUMA 条件的候选资源里；检查资源碎片、配额、优先级和队列准入。GPU 利用率低不等于 scheduler 可分配，因为 GPU 可能已分配给等待数据或通信受阻的任务。

### 多 worker 只有部分 Pod ready

确认任务是否使用 gang 或 all-or-nothing 机制；分别检查每个 worker 的事件、容器日志、rank/world size、服务发现和 checkpoint/数据挂载。若使用 Kueue 的 wait-for-ready 机制，查看超时、eviction 和重新入队状态，不要让部分 worker 长期占卡等待。

### MIG 节点资源异常或监控无法归因

核对节点 MIG strategy、已发布资源名、profile 和 Operator 状态。MIG 重配置应按维护流程执行。若使用 time-slicing，要考虑 exporter 的容器关联限制，并选择可支持的监控归因方案。

## 12.17 贯穿示例：两个 worker 的训练作业

设一个分布式训练任务由两个 worker 组成，每个 worker 申请四张 GPU。这个例子只说明状态如何流动，不假设任何具体集群的调度输出。

1. **平台形成画像**：记录两个 worker、每个 worker 的 GPU 数、镜像、代码与数据版本；说明是否必须同时 ready、GPU 型号和拓扑要求。
2. **选择资源 API 路径**：传统 NVIDIA 插件路径使用对应的 extended resource；若集群采用 DRA，则创建或引用设备 claim，并核对驱动与运行时前提。
3. **准入并保留资源**：队列系统检查 workload quota 和当前资源计划。若要求两个 worker 一起启动，配置并验证 cluster 实际启用的 group scheduling 或 all-or-nothing 机制。
4. **放置 worker**：scheduler 选择两个满足每 worker GPU 数、标签、taint 和拓扑约束的节点。总空闲卡数足够仍不代表这两个 Pod 都能找到合适节点。
5. **分配设备并启动**：kubelet 根据设备 API 把 GPU 交给容器；容器通过 CUDA 初始化，worker 发布自己的 rank 和 rendezvous 状态。
6. **判定训练 ready**：平台确认所有 worker 满足启动条件，通信初始化成功，数据和 checkpoint 路径可用后才把任务标记为运行中。

若停在第 3 步，先查 queue/quota；停在第 4 步，查看 scheduler events 和节点约束；停在第 5 步，查看 kubelet、Device Plugin/DRA、runtime 和容器日志；停在第 6 步，查看 worker rendezvous、通信与数据路径。每种状态对应不同责任组件。

## 12.18 面试回答与常见追问

回答“如何用 Kubernetes 管理大模型 GPU 资源”，可以按资源路径组织：

> 平台先把训练或推理任务转换成工作负载画像。传统 GPU 路径由 Device Plugin 把设备注册成 extended resource，Pod 申请整数 GPU；新的集群也可能使用 DRA，通过 DeviceClass 和 ResourceClaim 表达设备需求。scheduler 按资源与约束选节点，kubelet 和插件或 DRA 驱动完成设备分配，容器运行时暴露设备，最后由框架和任务级 readiness 确认可运行。
>
> 对分布式训练，我会区分队列准入和 Pod gang 调度，并根据集群版本核对 Scheduling Group、Kueue 或平台调度扩展是否启用。放置时考虑每 worker 资源形状、节点内 NUMA、跨节点通信拓扑和碎片；拓扑约束需要权衡可调度性。MIG、时间片和 MPS 适用条件不同，不能只为了提升利用率就假设它们可互换。
>
> 多租户方面用 Namespace/RBAC 和资源 quota 控制对象与申请额度，同时单独管理队列公平、数据、密钥和镜像访问。观测上关联 Pod 与 GPU/MIG device，区分节点 capacity、allocatable、资源分配、GPU 利用率和任务有效进展。排障从事件和准入状态开始，再逐层检查 scheduler、节点设备分配、runtime、框架和 worker 通信。

常见追问：

1. **Device Plugin 与 DRA 有什么区别？**
   Device Plugin 通过 kubelet 发布整数型设备资源并在容器创建时分配；DRA 用 DeviceClass 与 ResourceClaim 表达设备属性和 claim 生命周期。DRA 核心 API 稳定，不代表每个 GPU 驱动功能成熟度相同。

2. **Gang scheduling 和队列是同一件事吗？**
   不是。队列系统决定 workload 何时取得准入与额度；PodGroup/gang 机制控制相关 Pods 是否成组调度或达到最小数量。两层可以协作，但要验证组合行为。

3. **总 GPU 空闲数够，为什么任务还是 Pending？**
   任务需要的 GPU 必须满足每 Pod 资源形状、节点或拓扑限制、quota、设备健康和组调度条件。把卡数简单相加会忽略这些约束。

4. **Time-slicing 能否保证请求两份就获得两倍算力？**
   不能。它提供共享访问副本，不等于硬件分区或比例算力承诺；同时没有 MIG 式内存和故障隔离。

5. **GPU Operator 是否已经替平台解决 GPU 管理？**
   Operator 可协调驱动、容器工具链、设备分配和监控等组件；平台仍要设计资源语义、升级窗口、队列、隔离、拓扑、成本和应用级验证。

## 12.19 练习与本章小结

### 练习

1. 写一个 GPU Pod 资源申请，并说明 request/limit 与 extended resource 的约束。
2. 面对一个一直 Pending 的多 worker 任务，分别列出 queue admission、quota、scheduler、group scheduling、device plugin/DRA 和 runtime 的检查证据。
3. 比较整卡独占、MIG 和 time-slicing 对小型推理服务的隔离、性能波动和监控归因影响。
4. 为一个训练 workload 定义节点标签和拓扑约束，并说明这些硬约束会怎样改变可调度节点集合。

### 本章小结

1. GPU 申请只是任务资源路径的开始；队列准入、Pod 放置、设备分配、容器启动和应用 ready 是不同阶段。
2. 传统 Device Plugin/extended resource 与 DRA 是不同资源 API 路径；DRA 核心稳定不代表厂商驱动的每项 GPU 功能都稳定。
3. Kubernetes 已有 Scheduling Group 能力，但可用状态取决于集群版本和 feature gate；队列与 gang 调度仍需区分。
4. GPU 独占、MIG、time-slicing 和 MPS 的资源与隔离语义不同；时间片共享不提供比例算力保证。
5. 可调度性取决于资源形状、节点约束、拓扑、配额、健康状态和 workload group，而不只是集群空闲 GPU 总数。
6. 监控要把 GPU 设备映射回 Pod 与任务，并区分分配、利用率和有效进展。

下一章继续讨论队列、优先级、抢占、公平性与资源配额策略。
