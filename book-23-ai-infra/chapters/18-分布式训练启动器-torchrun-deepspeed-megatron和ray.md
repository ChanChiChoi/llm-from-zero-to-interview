# 第 18 章：分布式训练启动器：torchrun、DeepSpeed、Megatron 和 Ray

假设你负责一个训练平台。用户提交了一项任务：使用两台机器，每台分到 4 张 GPU。调度器已经找到机器，但训练还没有真正开始。平台接下来要回答几个实际问题：每台机器启动几个进程？进程怎样找到彼此？哪个进程使用哪张卡？训练框架又怎样把模型和数据分到这些进程上？如果其中一个进程退出，任务会从哪里继续？

这些问题由不同组件负责。本章沿着这项两节点任务，依次看资源怎样变成进程、进程怎样组成 worker group、训练框架怎样安排并行，以及出错后应检查什么。命令和配置会随框架版本变化，落地时要对照集群正在使用的锁定版本。

## 18.0 启动器在训练平台中的位置

可以先把训练启动拆成四件事：

| 组件 | 它要回答的问题 | 两节点任务中的例子 |
| --- | --- | --- |
| 调度器 | 哪些机器和设备分给这项任务？ | 分到 node-a、node-b，各提供 4 张可见 GPU |
| launcher | 每台机器启动哪些训练进程？ | 根据任务 profile 在每个节点启动 4 个 worker |
| 分布式运行时 | worker 怎样发现成员并建立通信？ | 形成一个 8 个进程的 worker group，再初始化通信组 |
| 训练框架和训练代码 | 模型、数据、梯度怎样分工？ | 选择数据并行、张量并行等策略，加载数据并执行训练 |

实际系统可能把几项职责放在同一个程序里。例如，`torchrun` 会启动并监控本机的 worker group；DeepSpeed 既有 launcher，也有训练 engine。但排查问题时仍要问清楚“这一步是谁做的”。调度器分到了机器，不表示训练进程已经起来；进程拿到了 rank，也不表示模型并行配置正确。

## 18.1 进程拓扑的基本概念

先把几个名字和实际对象对应起来：

- **进程**是操作系统中运行的训练程序实例。
- **worker**是训练任务中的一个工作进程；不同框架对 worker 的包装方式可能不同。
- **GPU**是计算设备。一个进程可能使用一张或多张 GPU，也可能暂时不使用 GPU。
- **rank**是一个进程在当前 worker group 中的编号。
- **local rank**是进程在本机 worker 集合中的编号。
- **world size**是当前 worker group 中的进程总数。
- **node rank**标识节点在这次分布式任务中的位置。它不是 GPU 编号，也不等于进程的全局 rank。

本章的例子明确采用一个 profile：每台机器启动 4 个 worker，每个 worker 使用一张分配给本容器的 GPU。于是两台机器合计启动 8 个 worker。这里的 8 来自 profile 规定的进程布局；换成“每节点一个进程、每进程使用 4 张 GPU”的 profile，进程总数就会不同。

容器看到的设备编号也要单独核对。容器运行时可能只把分配到的设备暴露给容器，并重新编号。因此，日志里的 `LOCAL_RANK=0` 或设备 ordinal `0` 通常表示“本进程可见设备列表中的位置”，不能直接当成宿主机上的物理 GPU 编号。平台应把节点、进程、容器可见设备和宿主机设备的映射留在运行记录里。

rank 只描述当前 worker group 内的位置。任务重启或成员变化后，rank 可能重新分配。需要跨重启追踪一个任务时，应使用稳定的 job ID、attempt ID 和 checkpoint 版本；不要把“rank 3”当成永久的机器或数据分片身份。

## 18.2 Rendezvous 与进程初始化

两台机器上的 worker 不能只靠“同时启动”就知道彼此。它们需要加入同一个任务，得到一致的成员信息，再初始化训练通信。这个相互发现和登记的步骤叫 **rendezvous**。

可以把它想成一个有任务编号的集合点：

1. 平台为这次尝试生成唯一的 rendezvous ID，并选择一个所有相关节点都能访问的地址和端口。
2. 每台机器上的 launcher 带着相同的任务身份和 rendezvous 地址加入。
3. launcher 组织 worker group，并向 worker 提供 rank、world size 和通信初始化需要的信息。
4. 训练程序使用这些信息初始化分布式进程组，随后训练框架才创建数据并行、张量并行等具体通信组。

集合点负责的是“哪些进程属于这次任务、如何得到初始化信息”。它不等于训练期间所有 GPU 通信都经过的网络路径。训练初始化成功后，collective 通信还受 backend、NCCL、网络接口、设备拓扑和集群配置影响。

以 PyTorch 为例，`torchrun` 会提供 `RANK`、`LOCAL_RANK`、`WORLD_SIZE`、`MASTER_ADDR` 和 `MASTER_PORT` 等环境信息；其中 master 地址和端口用于分布式初始化。各节点必须使用兼容的任务身份和成员配置，端口也必须从所有相关节点可达。[PyTorch Elastic Launch 文档](https://docs.pytorch.org/docs/stable/elastic/run.html)

如果任务卡在这一阶段，先看所有节点是否拿到了相同的 rendezvous ID、地址、端口和预期成员数，再看网络策略、DNS、进程启动日志和超时设置。只看到某个节点的容器处于 Running，不能证明其他 worker 已加入。

## 18.3 torchrun

`torchrun` 是 PyTorch 的 worker launcher。平台通常在每个分配到的节点上启动一个 `torchrun` agent；agent 按本节点的进程数配置创建 worker，并监控本地 worker group。worker 读取 launcher 提供的环境信息，训练代码再初始化 PyTorch 分布式进程组。[PyTorch Elastic Launch 文档](https://docs.pytorch.org/docs/stable/elastic/run.html)

用前面的任务来说，平台要把“两节点、每节点 4 个 worker”的 profile、统一的 rendezvous 设置和训练入口传给两个节点。启动成功后，平台和训练日志应能回答：总共有多少个 worker、当前进程的 rank 是多少、它在哪个节点、它看见了哪些设备。

`torchrun` 不会替训练代码决定数据怎样切分、模型怎样并行，也不会自动保存训练进度。训练程序仍要初始化通信、设置设备、准备数据并执行训练。日志可以同时带上 `rank`、节点名和 attempt ID；只按 rank 过滤终端输出时，还要保留所有 worker 的独立日志，否则失败 worker 的 traceback 可能被隐藏。

普通固定成员任务中，如果 worker 失败，launcher 可以按 `max_restarts` 重启整个 worker group。重启的是进程，不是已经保存好的训练状态；应用必须定期保存并在启动时加载 checkpoint，才能恢复参数、优化器、训练步数等需要延续的状态。PyTorch 文档还说明，弹性任务在成员加入或离开后会重新形成 worker group，rank 和 world size 可能改变。因此，训练代码不能假设 rank 永远对应固定数据分片。[PyTorch Elastic Launch 文档](https://docs.pytorch.org/docs/stable/elastic/run.html)

## 18.4 DeepSpeed

遇到 DeepSpeed 时，先问清楚讨论的是 **谁启动进程**，还是 **worker 启动后怎样训练**。

`deepspeed` 命令可以作为 launcher。多节点模式可以用 hostfile 描述主机和可用 slot；在不使用 passwordless SSH 的模式下，各节点分别启动，并提供唯一的 node rank 以及共同的 master 地址和端口。DeepSpeed 文档也说明，no-SSH 模式仍会使用 hostfile 中的节点和 GPU 信息，因此平台要检查这份描述是否与调度器实际分配一致。[DeepSpeed Getting Started](https://www.deepspeed.ai/getting-started/)

DeepSpeed 也提供训练 engine。训练代码可以通过 `deepspeed.initialize` 初始化 engine，由它管理相应的模型、优化器和训练操作；如果分布式环境已由其他组件建立，则初始化方式要与现有进程组配合，不能在代码里重复初始化出冲突状态。[DeepSpeed Getting Started](https://www.deepspeed.ai/getting-started/)

在 Kubernetes 等由平台控制每个 Pod 的环境里，不要默认 launcher 必须通过 SSH 远程登录节点。平台可以按实际部署方式逐节点启动 worker，再把 DeepSpeed engine 所需的分布式环境交给训练程序。验收时检查 hostfile/slot、Pod 和设备分配是否一致，所有节点的 node rank 是否唯一，master 地址和端口是否一致，以及日志中实际启动的命令和版本。

## 18.5 Megatron Core 与模型并行策略

launcher 解决“进程怎样起来”。Megatron Core 的并行配置解决“模型和训练工作怎样分到这些进程上”。这两个问题相互影响，但不是同一层。

常见并行方式可以用它们切分的对象来理解：

| 方式 | 它把什么分开 | 什么时候会考虑 |
| --- | --- | --- |
| 数据并行（DP） | 不同 worker 处理不同批次的数据，模型副本参与同步 | 先扩大数据处理规模时 |
| 张量并行（TP） | 把单层中的张量运算分到多个 GPU | 单层或激活占用过大，单卡难以承载时 |
| 流水线并行（PP） | 把模型的不同层放在不同阶段 | 模型较深，需要分摊模型层时 |
| 上下文并行（CP） | 把长序列相关工作分到多个 GPU | 长上下文使激活或计算成为瓶颈时 |
| 专家并行（EP） | 把 MoE 模型中的专家分到不同 GPU | 模型包含需要分布的专家层时 |
| 分片数据并行 | 将模型状态的一部分分散保存 | 参数、梯度或优化器状态占用过大时 |

假设手上有 8 张 GPU，模型和代码支持一个简单布局：两份数据并行副本，每份由 2 张卡共同计算每层，再把模型层拆成 2 个流水线阶段。这样 8 个训练进程仍可以对应 8 张 GPU，但每个进程不都在做同一种并行工作。具体能否这样组合，要看模型实现、Megatron Core 版本、硬件布局以及框架的并行组校验。

Megatron Core 当前指南分别介绍 DP、TP、PP、CP、EP 和状态分片，也给出组合策略和 GPU 数量关系。平台不能只读取一个并行度字段就断言拓扑正确；应由与运行版本匹配的训练配置和框架初始化结果确认并行组。[Megatron Core 并行策略指南](https://docs.nvidia.com/megatron/parallelism-guide)

工程上先从最简单、能跑通的布局开始，再用证据判断是否需要增加并行维度。排查性能时也要指出具体瓶颈：显存放不下、层内通信过多、流水线空等、长序列激活过大，还是数据并行同步占时。笼统地说“把 TP 调大就会更快”不够，因为扩大一个并行维度也会改变通信量、设备拓扑和可用 batch 形状。

## 18.6 Ray Train

Ray Train 将训练函数交给一组 Ray worker 执行。`ScalingConfig` 描述要启动多少个 worker、每个 worker 预留什么资源，以及 worker 怎样放置。以 Ray Train 2.59 文档为例，`use_gpu=True` 通常为每个 worker 预留一个逻辑 GPU；需要每个 worker 使用不同数量的 GPU 时，可在 `resources_per_worker` 中明确配置，并同时遵循该版本文档对 `use_gpu` 的要求。[Ray Train 资源配置](https://docs.ray.io/en/latest/train/user-guides/using-accelerators.html) [Ray Train ScalingConfig](https://docs.ray.io/en/latest/train/api/doc/ray.train.ScalingConfig.html)

“预留了逻辑 GPU”是 Ray 调度层的资源承诺。运行时仍要检查 worker 实际获得的可见设备、框架看到的分布式成员信息，以及底层节点是否按预期提供设备。Ray Train 可以编排 worker，但模型如何采用 TP、PP、DP，checkpoint 保存什么状态，训练怎样处理数据，都还需要所用训练框架和应用代码来定义。

如果集群本身由 Kubernetes 或其他调度器管理，还要说清 Ray 的 worker 资源声明怎样映射到底层资源。两层调度都“认为有空闲 GPU”时，不代表同一张 GPU 可以被安全地重复分配；应核对资源账本、Pod/actor 实际位置和设备可见性。

## 18.7 平台如何设计 launcher adapter

平台通常希望用户提交一份较稳定的任务描述，但不同框架的启动语义并不相同。adapter 的作用是把平台任务转换成某个框架能够理解的启动输入，并留下足够证据还原运行现场。

一个可检查的 adapter 至少应记录这些输入和结果：

| 阶段 | 应保存或核对的内容 |
| --- | --- |
| 输入 | job/attempt ID、代码和镜像版本、框架及版本、资源分配、并行配置、checkpoint 引用 |
| 资源校验 | 节点数、每节点设备、profile 规定的进程数、每进程设备映射、框架支持的布局 |
| 生成结果 | 实际启动命令、环境变量、rendezvous 参数、worker 声明和启动目录 |
| 运行事实 | 节点名、rank/local rank、可见设备、进程退出码、重启次数和日志位置 |
| 错误归类 | 准入失败、Pod/容器启动失败、rendezvous 失败、进程组初始化失败、训练代码失败 |

平台可以提供“每张可见 GPU 一个 worker”的默认 profile，但必须把它当作有名称、有版本、有校验规则的约定。多 GPU worker、多角色进程或 Ray actor 等场景要有自己的映射逻辑。仅把同一组 `RANK`、`WORLD_SIZE` 环境变量塞给所有框架，不能保证它们按预期启动。

## 18.8 网络变量与实际通信路径

分布式启动至少涉及两类连接：worker 加入任务时用的 rendezvous/初始化连接，以及训练期间设备之间的 collective 通信。前一类连通，不代表后一类的带宽、网卡选择或 RDMA 路径正确。

例如，NCCL 的 `NCCL_SOCKET_IFNAME` 用来筛选它可使用的 IP 接口。`NCCL_IB_DISABLE=1` 则会阻止 NCCL 使用 IB/RoCE transport，并退回其他可用传输方式，例如 IP sockets。这类设置描述配置选择，不能单独证明作业实际使用了期望的 RDMA 网卡或网络拓扑。[NCCL 环境变量文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

排查 collective timeout 时，把证据分层收集：

1. 每个 rank 是否加入同一个 worker group，初始化日志停在哪一步。
2. NCCL runtime 日志实际选择了什么 network transport 和接口。
3. 容器看到的网卡、RDMA 设备和驱动是否与节点配置一致。
4. 网卡计数器、链路状态、拓扑和通信带宽是否符合预期。
5. 错误是否只发生在某些 rank、某些节点组合，或某个具体 collective 上。

调试环境变量有版本和环境依赖。NCCL 文档提醒，强行固定调试参数可能让后续版本失去自动选择，也可能造成性能下降、崩溃或挂起；定位完成后应重新确认哪些设置需要保留在生产配置中。[NCCL 环境变量文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

## 18.9 日志、失败和恢复

用户说“训练启动失败”时，这句话还不能直接指导排查。先确认失败发生在哪一段，再找负责该阶段的证据：

| 阶段 | 典型现象 | 优先检查 |
| --- | --- | --- |
| 调度与准入 | 一直排队、资源不满足 | 队列状态、请求量、配额、节点和设备分配 |
| 容器创建 | Pod 未就绪、入口命令失败 | 镜像拉取、挂载、权限、实际 command/args、退出码 |
| rendezvous | 有 worker 启动但成员不齐、等待超时 | 所有节点的作业 ID、endpoint、端口、成员数和网络策略 |
| 进程组初始化 | 个别 rank 报错或集体等待 | rank 环境、backend、地址配置、版本和各 rank 的首个错误 |
| 集合通信 | NCCL timeout、性能突然下降 | NCCL runtime 日志、实际接口/transport、设备拓扑和链路指标 |
| 训练应用 | OOM、数据异常、模型代码报错 | 出错 rank、数据位置、模型栈、checkpoint 和应用 traceback |

日志至少应带 job ID、attempt ID、节点名、rank、local rank、进程退出码和发生时间。定位时找“最早出现的错误”，不要只看最后一个 rank 的 timeout：一个 worker 先崩溃，其他 worker 随后等不到它，也会出现通信超时。

还要区分三种经常被混为一谈的动作：

- **worker group 重启**：launcher 重新创建进程。内存中的训练进度会丢失。
- **checkpoint 恢复**：应用加载此前保存的模型、优化器、步数、随机数或数据位置等状态。实际保存哪些内容取决于训练实现。
- **成员弹性变化**：加入或移除节点后重新组成 worker group，rank 和 world size 可能变化。应用需要处理新的数据切分和训练语义。

一次重启只有在应用确实从兼容的 checkpoint 加载状态时，才能称为从检查点恢复。面试中如果只说“launcher 会自动恢复”，要继续追问：恢复的是进程还是训练状态？保存点在哪里？数据游标和优化器状态是否一起保存？

## 18.10 一个两节点任务的交接流程

回到两台机器、每台 4 张可见 GPU 的任务。平台使用 PyTorch profile，明确约定每张可见 GPU 启动一个 worker。一次可审计的交接可以沿着下面的顺序进行：

| 步骤 | 谁负责 | 交给下一步的事实 |
| --- | --- | --- |
| 1. 定版任务 | 提交服务 | job ID、attempt ID、代码/镜像版本、启动器 profile 和配置快照 |
| 2. 分配资源 | 调度器 | 两个节点的名称、设备分配结果和资源隔离信息 |
| 3. 生成启动输入 | launcher adapter | 每节点 worker 数、设备映射、统一的 rendezvous ID/地址和受控环境变量 |
| 4. 创建 worker | 两台机器上的 launcher/agent | 每个进程的节点、rank、local rank、可见设备和启动结果 |
| 5. 初始化训练 | 训练代码和分布式运行时 | 进程组是否完成初始化，训练框架创建了哪些并行组 |
| 6. 记录运行 | 平台和训练程序 | 每个 rank 的日志、错误、checkpoint 版本和训练步数 |

假设 rank 4 在初始化 collective 时退出。排查者先用 attempt ID 找到这次任务的全部 worker，再确认 rank 4 所在节点、它是否成功加入 rendezvous、首条错误是什么；然后将它和其他 rank 的 NCCL 日志、设备映射及网络指标对照。若 launcher 重启了整个 group，还要继续确认应用是否从最近一次有效 checkpoint 恢复。

这份交接记录让平台回答三个问题：调度器到底分了什么，worker 实际看见了什么，失败后训练进度恢复到了哪里。只保存用户原始配置，不保存解析结果和运行事实，通常不足以复现一次多节点故障。

## 18.11 常见误区

1. **“8 张 GPU 就是 world size 8。”** 先看 profile 启动了几个进程；某些配置是一进程一 GPU，另一些配置不是。
2. **“rank 0 永远在第一台机器的第一张物理卡上。”** rank 属于当前 worker group，设备编号还受容器可见设备影响；成员重建后 rank 也可能改变。
3. **“rendezvous 通了，训练网络就没问题。”** rendezvous 和训练 collective 有不同阶段、配置和证据。
4. **“torchrun 会把训练程序自动改成分布式训练。”** 它启动 worker 并传递环境，训练代码仍要初始化通信、处理数据和执行模型计算。
5. **“DeepSpeed、Megatron、Ray、torchrun 是四个等价 launcher。”** 它们包含的职责不同；要分别确认进程启动、训练运行时、模型并行和 worker 编排由谁负责。
6. **“环境变量写了 RDMA 网卡名就证明 RDMA 在工作。”** 还要看 NCCL 运行时选择、设备/链路状态和通信指标。
7. **“worker 自动重启就是训练恢复。”** 进程重启不会替应用找回未保存的模型、优化器和数据进度。

## 18.12 面试回答结构

如果面试官问“训练平台怎样支持 torchrun、DeepSpeed、Megatron 和 Ray”，可以这样回答：

> 我会先把流程拆成资源分配、worker 启动、分布式初始化和训练框架并行配置。比如一个两节点、每节点 4 张 GPU 的任务，平台先按明确的 profile 把节点和设备分给任务，再由相应 adapter 生成每节点的启动方式和 rendezvous 信息。进程加入后，launcher 提供 rank、local rank 和 world size，训练代码初始化进程组；Megatron 这类框架再根据训练配置建立 TP、PP、DP 等并行组。
>
> 各工具的职责不完全相同。torchrun 主要启动和监控 PyTorch worker group；DeepSpeed 既有 launcher，也有 engine；Megatron Core 重点在训练并行能力；Ray Train 负责训练 worker 编排和资源声明。平台会记录配置解析后的命令、节点/设备映射、worker 身份和每个 rank 的错误，避免只留用户提交的原始 YAML。
>
> 故障恢复时，我会分清 worker 重启、应用从 checkpoint 恢复、以及成员变化后重建 worker group。重启不保证训练状态恢复；弹性变化也可能改变 rank 和数据切分。最后用每个 rank 的首条错误、NCCL runtime 日志和链路指标判断故障是在准入、启动、初始化、通信还是训练应用阶段。

回答后可以补充一个具体例子：说明 rank 4 出错时，怎样从 attempt ID 找到其节点、设备映射和首条错误，怎样确认其他 rank 是否只是被连带阻塞。这能把“我知道这些名词”变成“我知道怎么查现场”。

## 18.13 练习

1. 一项任务分到两台各有 8 张可见 GPU 的机器。分别设计“一进程一 GPU”和“每节点一个多 GPU worker”两种 profile。每种列出进程数、设备映射、rank 记录和需要的框架校验；不要仅从 GPU 数推导 world size。
2. 某 PyTorch worker 在训练 30 分钟后退出。画出 launcher 重建 worker group、应用加载 checkpoint、训练继续推进三个动作的先后关系，并指出若 checkpoint 中没有数据位置会有什么风险。
3. 两台机器上的 worker 一直停在 rendezvous。列出你会先比对的四项信息，再说明为什么不能一上来就归因于 NCCL 带宽。
4. 用同一组 8 张 GPU，口头说明一个“DP、TP、PP 组合”的布局。再解释哪部分属于 launcher、哪部分属于 Megatron Core，并说清配置需要由什么实际运行证据验证。
5. Ray Train 报告资源已准入，但 worker 看不到预期 GPU。列出需要对照的 Ray 资源声明、底层 Pod/actor 位置、设备可见性和训练进程环境信息。
6. 给每个 worker 设计一条可检索的日志身份字段，至少能区分不同任务尝试、节点、rank、设备和退出原因。

## 18.14 本章小结

分布式启动不是“把 Python 多开几次”。调度器分配节点和设备，launcher 创建 worker，rendezvous 让成员取得初始化信息，分布式运行时建立通信，训练框架再安排模型和数据的并行方式。进程数、GPU 数和并行度之间的关系必须由明确的任务 profile 和框架配置说明。

torchrun、DeepSpeed、Megatron Core 和 Ray Train 处在不同职责层。平台要保存从提交配置到节点/设备映射、rank、日志和 checkpoint 的运行事实。worker 重启、checkpoint 恢复和成员弹性变化是三种不同操作，故障排查要从首个错误和实际网络证据开始。下一章将继续讲训练配置、环境与复现信息如何定版。

## 本章面试题

**Q1：torchrun、DeepSpeed、Megatron、Ray 等启动器各在什么层次？**
回答要点：torchrun 主要启动/协调 PyTorch 多进程/rank（弹性/重试/rendezvous）；DeepSpeed 训练引擎/优化器/并行/offload/checkpoint；Megatron 大模型并行（张量/流水/数据/序列）与高效训练；Ray 是分布式任务/actor/调度框架（可承载训练/推理/超参）。它们可组合，不是同类替代。

**Q2：分布式训练启动器至少要做哪些事？**
回答要点：生成/分配 rank/world size/master/地址、环境变量/进程、启动/监控各 worker、rendezvous/初始化、失败/重启/弹性、日志/退出码/信号、资源/拓扑/加速器绑定、checkpoint/恢复与任务状态；不同框架实现/默认不同。

**Q3：为什么启动成功不等于训练通信正常？**
回答要点：进程启动/端口可达只说明入口；NCCL/collective/后端/设备/网络/驱动/防火墙/超时/拓扑/rank 一致性问题可能在首次通信暴露。需做初始化/首步验证、rank/collective 日志、超时/心跳、通信字节/带宽/多机测试。

**Q4：torchrun 的弹性/重试与故障语义如何理解？**
回答要点：torchrun 负责 worker 启动/rendezvous/失败处理/部分弹性，但进程重启需训练代码恢复状态/数据/optimizer/随机性；重试次数/信号/退出码/成员变更/新 rank 分配需处理，不能把重启当断点自动恢复。

**Q5：DeepSpeed/Megatron 的训练并行与优化哪些资源？**
回答要点：张量/流水/数据/序列/专家并行切分参数/激活/通信；ZeRO/FSDP/offload 减少显存；混合精度/融合/重计算；micro-batch/梯度累积与流水线。各有通信/拓扑/实现复杂度/配置要求，需按模型/硬件/扩展验证。

**Q6：启动器怎样处理多机通信与环境？**
回答要点：确定 master 地址/端口/各节点 rank/网卡/接口/IBRoCE、同步启动/超时/重试、节点可达/防火墙/DNS/hosts、驱动/NCCL 版本/环境变量、拓扑/亲和；跨节点失败/慢节点需检测/隔离/重建，避免只按单机经验。

**Q7：Ray 在训练平台中能承担和不能承担什么？**
回答要点：可做分布式任务/actor 调度/资源声明/超参/数据处理/推理，适合灵活框架集成；但不自动等于完整训练平台：checkpoint/分布式一致性/GPU 拓扑/gang/多租户/成本/权限/可观测需在其上构建，也不能替代所有集合通信/模型并行。

**Q8：启动器的故障重试与防重复执行怎样设计？**
回答要点：记录 job/attempt/rank/启动时间/退出原因/重试计数/成员/checkpoint；用幂等启动/锁/去重/租约，失败清理残留进程/端口/设备，状态恢复后按 attempt 继续；区分可重试节点/通信故障与代码/配置/数据错误。

**Q9：启动器与资源调度/容器的边界是什么？**
回答要点：调度器决定给哪些节点/GPU/拓扑/配额/抢占；启动器在已分配资源上组织进程/rank/rendezvous/训练执行/失败重试；容器/运行时提供环境/挂载。互相依赖：调度变化/抢占/弹性需要启动器与训练代码协作恢复。

**Q10：怎样排查“多机训练一直卡在初始化/首步”？**
回答要点：按 rank/节点/网卡/端口/防火墙/路由/DNS/master 地址、NCCL/后端/超时/环境变量、驱动/版本/设备可见性、rank 数与 world size、拓扑/IB/RoCE、共享存储/代码/数据；用单机→两节点→多节点和 NCCL 测试逐层隔离，查日志/trace 超时/慢节点。
