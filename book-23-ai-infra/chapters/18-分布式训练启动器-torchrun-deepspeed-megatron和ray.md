
# 第 18 章 分布式训练启动器：torchrun、DeepSpeed、Megatron 和 Ray

训练任务提交后，平台还要把已分配的资源组织成训练进程，并让这些进程找到彼此、建立通信。这个过程涉及调度器、launcher、分布式训练框架和训练代码，不能简单概括成“多开几个 Python 进程”。

本章讲清这些组件的边界，以及平台如何把任务契约转换成可诊断的 worker group。工具参数可能随版本变化，部署时应以锁定版本的官方文档为准。

## 18.0 启动器在训练平台中的位置

一个典型的启动链路是：

```text
提交服务验证任务
  → 调度器分配节点和设备
  → launcher/agent 创建 worker
  → rendezvous 建立成员与进程身份
  → 训练程序初始化进程组
  → 模型并行框架创建通信组并开始训练
```

调度器决定资源和放置位置；launcher 根据分配结果创建进程并传递启动信息；训练程序初始化通信和模型；Megatron、DeepSpeed 等训练框架再按具体策略建立并行组。具体系统可以合并其中几个组件，但接口和故障阶段仍应分清。

## 18.1 进程拓扑的基本概念

分布式训练常用以下标识：

- **rank**：进程在当前分布式 worker group 中的全局编号。
- **local rank**：进程在本节点 worker 集合中的编号。
- **world size**：当前 worker group 中的进程总数。
- **node rank / group rank**：节点或 worker group 在作业中的位置，语义由 launcher 和配置决定。
- **rendezvous**：成员进程发现彼此并获得初始化信息的过程。

world size 表示进程数量，不天然等于 GPU 数量。常见的“一进程使用一张 GPU”只是某类任务 profile。平台也可能为一个 worker 分配多张 GPU，或者运行 CPU worker、参数服务器和不同角色的进程。因此应分别记录节点、进程、设备分配与训练并行配置，再由具体 profile 校验它们是否一致。

例如，一个明确定义为“每张可见 GPU 启动一个训练进程”的任务，若分配两台各有 4 张设备的节点，则可得到 8 个 worker。若设备由容器运行时重新编号，`LOCAL_RANK=0` 通常表示当前进程可见设备列表中的第一个 ordinal，并不保证等于宿主机物理 GPU 编号。

rank 适合表示一次 worker group 内的进程位置，不适合作为跨重启不变的身份。应用需要持久标识时，应使用 job、attempt、数据分片和 checkpoint 等信息，不要把业务语义硬编码到某个 rank。

## 18.2 Rendezvous 与进程初始化

进程组初始化要让所有 worker 使用一致的作业身份、成员信息和通信入口。配置错误可能表现为等待超时、部分 rank 缺席、重复加入或连接失败。

以两节点、每节点 4 个 PyTorch worker 为例，平台可以让每个节点上的 `torchrun` 使用相同的 rendezvous 作业 ID 和 endpoint：

```bash
torchrun \
  --nnodes=2 \
  --nproc-per-node=4 \
  --rdzv-id="${JOB_ID}" \
  --rdzv-backend=c10d \
  --rdzv-endpoint="${RDZV_HOST}:${RDZV_PORT}" \
  train.py --config configs/train.yaml
```

这里展示启动参数的关系，不是可直接复制到任意集群的作业模板。平台必须确保所有节点拿到同一份作业配置、正确的 endpoint 和可达网络，并避免无关作业意外复用 rendezvous 身份。PyTorch launcher 会向训练进程提供用于初始化分布式环境的变量，通常无需平台再为每个 worker 手工拼接 `RANK` 和 `WORLD_SIZE`；环境变量、worker group 和重启语义见 [PyTorch Elastic Launch 文档](https://docs.pytorch.org/docs/stable/elastic/run.html)。

## 18.3 torchrun

`torchrun` 是 PyTorch 分布式 worker launcher。它启动 worker group，并把 `RANK`、`LOCAL_RANK`、`WORLD_SIZE`、`MASTER_ADDR`、`MASTER_PORT` 等环境信息交给训练脚本。训练脚本仍要初始化 process group、绑定设备、实现数据并行或其他训练逻辑。

在普通故障恢复模式下，worker 失败后 launcher 可以按 `max_restarts` 重启整个 worker group。重新启动不会自动找回训练进度；应用需要在合适的检查点保存和加载状态。重启后 rank 分配也不应视为稳定。

当允许节点加入或离开时，worker group 会重新形成，rank 和 world size 可能变化。训练代码必须明确处理 checkpoint、数据切分、有效 batch size 和学习率策略，否则“launcher 支持弹性”并不等于训练结果不受影响。

日志也应包含 node、rank、local rank 和 attempt 信息。`torchrun` 提供日志重定向、转发和 rank 过滤选项，但平台还要确保原始 worker 输出可检索，避免只展示 rank 0 而漏掉失败 worker 的错误。

## 18.4 DeepSpeed

DeepSpeed 的 `deepspeed` 命令可以启动多节点、多 GPU 训练。官方 launcher 支持使用 hostfile 描述节点和 slot，也提供 no-SSH 等运行方式；具体命令应依据实际部署模式和 DeepSpeed 版本选择，资源发现及 launcher 模式见 [DeepSpeed Getting Started](https://www.deepspeed.ai/getting-started/)。

DeepSpeed 同时包含训练运行时能力，例如 ZeRO、优化器或参数 offload 以及混合精度配置。这些能力和“由什么组件创建节点上的 worker”是不同问题。平台可能调用 DeepSpeed launcher，也可能由调度器在每个节点启动进程，再把 DeepSpeed 所需的分布式状态传给训练代码。不能假设所有 Kubernetes 环境都应由 DeepSpeed launcher 通过 SSH 管理节点。

采用 hostfile 时，要核对它描述的主机和 slot 与调度器实际分配一致；采用 no-SSH 时，要核对各节点的 node rank、master 地址和端口。环境变量传播也应显式管理，尤其是包含凭据或租户私有信息的变量。

## 18.5 Megatron Core 与模型并行策略

Megatron Core 是大模型训练体系，支持组合不同的并行策略，包括 DP、TP、PP、CP、EP 和分片数据并行；具体策略与组合见 [Megatron Core Parallelism Guide](https://docs.nvidia.com/megatron/parallelism-guide)。它不是与 `torchrun` 同层的单一 launcher：训练进程仍可由 `torchrun` 等工具启动，Megatron 训练配置负责模型切分和通信组等框架语义。

常见维度包括：

- **DP（data parallel）**：不同数据并行组处理不同样本。
- **TP（tensor parallel）**：在多个设备间切分层内张量运算。
- **PP（pipeline parallel）**：按模型深度划分阶段。
- **CP（context parallel）**：分担长上下文相关计算。
- **EP（expert parallel）**：分布 MoE 专家。

在一个简单、稠密模型并行布局中，设备规模可写成：

\[
N_{\text{GPU}} = TP \times PP \times CP \times EP \times DP
\]

这个乘积只表达所选并行维度组合的基本布局。重复维度、分层并行、框架版本能力以及具体模型配置都可能改变拓扑关系，平台应调用对应框架配置校验，而不是只凭通用公式放行。

在常见定义下，若 micro batch 是每个 data-parallel rank 每个迭代处理的样本数，可用下式理解全局 batch：

\[
B_{\text{global}} = B_{\text{micro}} \times A_{\text{grad}} \times DP
\]

其中 \(A_{\text{grad}}\) 是梯度累积步数。使用序列打包、token batch、变长样本或不同的 batch 口径时，不能把样本数公式直接当作有效 token batch 或训练代码的完整语义。

## 18.6 Ray Train

Ray Train 把训练函数安排到一组 Ray worker 上。`ScalingConfig` 描述 worker 数、每个 worker 的 CPU/GPU 等资源和放置策略；常见的 `use_gpu=True` 配置为每个训练 worker 预留一个逻辑 GPU，需要其他资源比例时可显式设置 `resources_per_worker`；具体资源字段见 [Ray Train ScalingConfig 文档](https://docs.ray.io/en/latest/train/api/doc/ray.train.ScalingConfig.html)。

Ray Train 可以为训练任务创建 worker，并设置所使用框架所需的分布式环境。它不会替训练代码决定模型并行策略、数据切分方式、checkpoint 格式或收敛逻辑。选择 Ray 时，还要设计 Ray 集群与底层集群调度、资源配额和故障恢复的关系，防止两层调度各自认为资源已满足。

## 18.7 平台如何设计 launcher adapter

平台可以提供一致的用户任务契约，但不必把所有框架参数塞进一份“通用 launcher YAML”。一个 adapter 至少应处理：

1. 输入：已准入任务、框架和版本、调度器给出的节点/设备分配、并行配置。
2. 校验：资源与该框架的启动模式是否兼容；配置是否能推导出预期 worker group。
3. 输出：具体的 worker/容器声明、启动参数、受控环境变量和日志标签。
4. 运行事实：保存最终命令、解析后的资源映射、worker group 身份和框架版本。
5. 错误映射：将 adapter 生成失败、进程创建失败、rendezvous 失败与训练运行错误分别报告。

资源映射必须带有 profile 语义。例如，“每个 Pod 一个进程，每个进程一个 GPU”可以约束进程数和设备数；多 GPU worker 或多角色作业则需要不同 profile。不能把某个 profile 的等式推广成所有任务的规则。

## 18.8 网络变量与实际通信路径

平台可管理 rendezvous 的连通性、容器网络策略和 NCCL 环境配置。`NCCL_SOCKET_IFNAME` 用于筛选 NCCL 使用的 IP 接口；`NCCL_IB_DISABLE=1` 会禁用 IB Verbs/NetworkDirect，并使用其他可用传输方式，详见 [NCCL 环境变量文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。变量写入环境只代表设置了配置意图，不能证明实际走了 RDMA、指定网卡或预期的网络拓扑。

排查时应结合 NCCL runtime 日志、设备与驱动状态、实际接口、网络指标和集群拓扑。不要长期保留只为调试临时设置的 NCCL 环境变量；它们可能改变路径或性能。

## 18.9 日志、失败和恢复

按启动阶段分类错误，有助于把信息交给正确的组件：

| 阶段 | 常见问题 | 主要检查内容 |
| --- | --- | --- |
| 资源准入 | 资源规格无法满足或队列未准入 | 请求、配额、节点/设备分配 |
| 容器启动 | 镜像、挂载、权限或入口命令失败 | Pod/worker 状态、容器事件、退出码 |
| rendezvous | endpoint 不通、作业 ID 冲突、成员数量不匹配 | 地址、端口、成员日志、网络策略 |
| 进程组初始化 | rank 或 backend 参数不一致 | 各 rank 环境、框架版本和初始化日志 |
| 通信运行 | NCCL collective 超时或链路降级 | NCCL 日志、网卡/RDMA、拓扑与带宽 |
| 训练运行 | OOM、数据错误、应用异常 | 出错 rank、训练日志、数据和 checkpoint |

一次失败后可能发生 launcher 重启、调度器重新创建 worker 或人工重新提交；这些动作的语义不同。保存尝试编号和 worker 事件，区分“进程被重新启动”“训练状态从 checkpoint 恢复”和“节点成员发生变化”。自动重试策略应考虑错误类型、可恢复性、checkpoint 状态和队列策略，避免对配置错误无限重试。

## 18.10 一个两节点任务的交接流程

以两节点、每节点一个 Pod、每 Pod 暴露 4 张 GPU 的训练任务为例，平台可按下面顺序工作：

1. 提交阶段将用户选择的 PyTorch launcher profile、代码版本、镜像和训练参数定版。
2. 调度器按集群资源及 gang 语义分配两个节点，并形成稳定的 attempt 标识。
3. adapter 按所选 profile 决定每个节点启动的进程数。若 profile 声明每张可见 GPU 一个进程，则本例得到总计 8 个 worker；这个结论来自 profile，不是 GPU 数的普遍定义。
4. 控制面确定 rendezvous endpoint，并把相同的作业身份和必要参数交给两边 launcher。
5. launcher 建立 worker group，训练进程读取自己的环境身份并初始化通信。
6. 平台记录每个 worker 的节点、rank、local rank、可见设备、启动时间和退出原因。
7. 若失败，按策略决定是否重启 worker group；任务代码从 checkpoint 恢复进度。

这个链路让平台能回答：分配了什么资源、启动了什么进程、训练程序看到了什么拓扑，以及失败后进度恢复到了哪里。

## 18.11 常见误区

1. **GPU 数就是 world size。** 只有在任务 profile 明确规定一 GPU 一进程时才能这样推导。
2. **torchrun 会替训练脚本实现分布式训练。** 它负责启动 worker 和传递环境，模型、数据与通信初始化仍要由训练程序完成。
3. **DeepSpeed 只是另一个启动器。** 它既有启动入口，也有训练运行时和内存/优化能力，分析问题时要区分这两层。
4. **Megatron 只是一条 torchrun 命令。** launcher 创建进程，Megatron 并行配置定义训练拓扑。
5. **Ray Train 自动解决模型训练的所有并行问题。** 它提供 worker 编排与资源声明，训练代码仍需按所用框架实现。
6. **设定 NCCL 网卡变量就能证明 RDMA 正常。** 必须检查实际 runtime 和链路证据。
7. **worker 重启等于从上次训练状态继续。** 没有应用 checkpoint 时，只会重新运行进程，未保存的训练进度仍会丢失。

## 18.12 面试回答结构

回答“训练平台如何支持多种分布式训练启动方式”时，可以按这条线组织：

1. 先区分提交契约、集群资源分配、worker 启动和训练框架并行配置。
2. 说明 rank、local rank、world size 与 rendezvous 的来源和生命周期。
3. 说明各 adapter 针对 torchrun、DeepSpeed、Megatron 或 Ray 的具体语义，不把它们视为同层工具。
4. 说明资源 profile、设备可见性、网络配置和日志如何从调度器传给 worker。
5. 说明失败分类、worker group 重启、checkpoint 恢复和 membership 弹性的差别。
6. 最后说明平台保存哪些运行事实，如何排查某个 rank 或节点上的问题。

## 18.13 练习

1. 为一个“两节点、每节点 8 张可见 GPU”的任务定义两个不同 profile：每 GPU 一个进程，以及每节点一个多 GPU worker。列出每个 profile 需要验证的字段。
2. 画出 torchrun worker 失败、launcher 重启和应用 checkpoint 恢复之间的时序。
3. 为 DeepSpeed hostfile 模式与调度器逐节点启动模式列出资源映射与身份信息的交接点。
4. 给一个同时启用 TP、PP、DP 的 Megatron 配置，解释哪些维度影响 GPU 拓扑，哪些字段还需要框架版本和模型代码校验。
5. 某作业设置了 `NCCL_SOCKET_IFNAME` 后仍然 collective timeout。列出区分接口、RDMA、路由、rank 配置和应用错误的证据。

## 18.14 本章小结

分布式启动要把调度器给出的资源和训练框架需要的进程拓扑衔接起来。rank、local rank、world size 和 rendezvous 描述 worker group；它们不替代 GPU 映射、训练并行策略或 checkpoint。

`torchrun`、DeepSpeed、Megatron Core 和 Ray Train 的职责不同。平台应以明确的任务 profile 和 adapter 管理各自的启动参数与运行事实，并通过日志、通信证据和失败阶段诊断实际行为。下一章将继续讨论如何版本化训练配置、环境和复现信息。
