# 第 12 章：Kubernetes 与 GPU 资源管理 章节大纲

## 本章中心思想

假设训练平台要启动一个分布式任务：两个 worker，每个 worker 需要四张 GPU。提交后，用户看到任务一直等着；或者 Pod 已经启动，容器里却看不到 GPU；又或者两边的 Pod 都在运行，训练仍没有开始。

## 小节中心思想与知识范围

## 12.0 本章范围与版本边界

中心思想：GPU 资源 API 和 NVIDIA 插件都在演进。阅读本章时，要把“上游 Kubernetes API 的状态”和“某个 GPU 驱动实际支持什么”分开。本章会标注版本和功能开关；部署前仍要对照目标集群、GPU Operator、驱动与容器运行时的版本。

## 12.1 Kubernetes 在 AI Infra 中的位置

中心思想：Kubernetes 负责管理容器工作负载和集群资源：接收对象、维护期望状态、选择节点并启动容器。训练平台通常还要做一层工作：把用户说的“两个 worker、每个四张卡、最好同时启动”翻译成 Kubernetes 能处理的对象和约束。

## 12.2 对象与控制面角色

中心思想：刚接触 Kubernetes 时，先认识几个对象：

## 12.3 GPU 资源如何表达

中心思想：传统 NVIDIA Device Plugin 路径会把 GPU 报告成 Kubernetes extended resource，常见名字是 `nvidia.com/gpu`。

## 12.4 传统路径：Device Plugin

中心思想：Device Plugin 是厂商把专用硬件交给 kubelet 管理的一种接口。NVIDIA 插件通常运行在每个 GPU 节点上：发现设备后向 kubelet 注册，并持续报告设备健康状态。

## 12.5 新路径：Dynamic Resource Allocation

中心思想：Dynamic Resource Allocation（DRA）是另一种申请专用设备的 Kubernetes API。可以先这样理解：管理员和驱动把设备类型登记为 **DeviceClass**；任务通过 **ResourceClaim** 或模板声明需要什么设备；scheduler 和驱动根据设备类别、属性与节点条件完成匹配和分配。

## 12.6 GPU Operator 管什么

中心思想：GPU Operator 是一个负责协调 GPU 软件组件的 Kubernetes Operator。它能减少人工逐节点部署和升级组件的工作，但具体管哪些组件，取决于安装和设备分配路径。

## 12.7 从申请到任务 ready：完整调度链

中心思想：提交 GPU 任务后，按这条链检查状态：

## 12.8 默认调度、Scheduling Group 与 gang

中心思想：默认 scheduler 主要按单个 Pod 的资源申请和约束找节点。它不会自然推断“这四个 Pod 是同一个训练任务，要么一起拿到资源，要么都先别占卡”。

## 12.9 GPU 碎片与可调度容量

中心思想：集群空闲卡数够，不代表一个任务能找到合适的摆放位置。假设有四台节点，每台目前空闲两张卡，总共八张。一个 worker 必须单机使用四张 GPU，另一个 worker 也需要四张；这个任务现在就放不进去，因为没有任何一台节点有四张空闲卡。

## 12.10 拓扑：节点内与集群级分别处理

中心思想：GPU 拓扑可以从近到远看：CPU/NUMA 到 GPU、GPU 之间的 NVLink、GPU 到 NIC、节点间网络、机柜和交换机。训练任务通信频繁时，这些距离可能影响吞吐；具体硬件路径见第 7、8 章。

## 12.11 Labels、Affinity、Taints 与 Tolerations

中心思想：节点标签和资源数量不是一回事：GPU 卡数由 Node 资源状态报告；标签描述节点类型，例如 GPU 型号、网络或资源池。调度规则再用这些信息决定哪些 Pod 能去哪些节点。

## 12.12 GPU 独占、MIG、时间片与 MPS

中心思想：“申请一张 GPU”可能意味着独占一整张设备，也可能意味着和其他任务共享。选择前先说清要的是显存隔离、故障隔离、算力约束，还是提高小任务的资源利用率。

## 12.13 训练与推理的资源画像

中心思想：同样申请 GPU，训练和在线推理关心的形状不同。

## 12.14 Namespace、Quota 与租户治理

中心思想：Namespace 用于组织对象和应用权限；RBAC 控制谁可以操作对象；ResourceQuota 限制 namespace 聚合申请多少资源。传统 GPU extended resource 常用 `requests.nvidia.com/gpu` 作为配额维度。

## 12.15 监控与资源归因

中心思想：查资源时把这些问题分开：节点总共报告多少 GPU？有多少可供新 Pod 申请？设备分给了哪个 Pod？设备有没有在工作？训练任务有没有取得进展？一个指标通常只能回答其中一部分。

## 12.16 常见故障与排查顺序

中心思想：先确定任务卡在资源路径的哪一步，再去看对应日志。`Pending`、`Running` 和应用 `Ready` 不是同一个结果。

### 12.16.1 Pod 一直 Pending

中心思想：先看 Pod events 和 Workload/队列状态，再依次查：

### 12.16.2 Pod 已启动，但容器看不到 GPU

中心思想：确认节点驱动与插件/DRA 驱动是否健康；确认任务实际走 Device Plugin 还是 DRA 路径；再看 kubelet 分配结果、容器运行时是否暴露设备，以及容器里的 `nvidia-smi` 和框架 CUDA 初始化。

### 12.16.3 节点明明有空闲卡，任务仍排队

中心思想：查空闲 GPU 是否满足每 Pod 的资源形状、型号、健康、标签和拓扑条件；再查 quota、队列准入、gang 状态和资源碎片。节点 GPU 利用率低不代表 scheduler 能把这些卡组合成当前任务所需的形状。

### 12.16.4 只有部分 worker ready

中心思想：逐个查看 Pod events 和容器日志，确认 rank/world size、服务发现、设备、数据和 checkpoint 路径。若使用 Kueue 的 `waitForPodsReady`，核对超时、eviction 和重新入队状态。

### 12.16.5 MIG 或共享配置变化后资源异常

中心思想：核对节点当前 MIG strategy 和实际发布的资源名；确认重配是否按维护流程停止工作负载，device plugin 是否重新注册资源。若使用 time-slicing，监控归因能力要按对应 exporter 支持确认。

## 12.17 贯穿示例：两个 worker 的训练作业

中心思想：回到开头的任务：两个 worker，每个需要四张 GPU。平台不预设哪种插件或调度扩展已安装，而是逐步确认集群实际能力。

## 12.18 面试回答与常见追问

中心思想：面试官问“你会怎样用 Kubernetes 管理大模型 GPU 任务”，可以沿这项两 worker 训练任务回答：

## 12.19 练习与本章小结

中心思想：GPU 申请只是开始：任务还要通过准入和配额，找到合适的节点，完成设备分配和容器启动，再由框架与 worker 验证应用 ready。传统 Device Plugin 和 DRA 是不同的资源路径；DRA 核心稳定不代表厂商功能都稳定。

### 12.19.1 练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

### 12.19.2 本章小结

中心思想：GPU 申请只是开始：任务还要通过准入和配额，找到合适的节点，完成设备分配和容器启动，再由框架与 worker 验证应用 ready。传统 Device Plugin 和 DRA 是不同的资源路径；DRA 核心稳定不代表厂商功能都稳定。

## 本章面试题

中心思想：本节提供机制、估算、配置/协议、故障/安全、容量/成本、系统设计和证据边界题目，并给回答要点。
