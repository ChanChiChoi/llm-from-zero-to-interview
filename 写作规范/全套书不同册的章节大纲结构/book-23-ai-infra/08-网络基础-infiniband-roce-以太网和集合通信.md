# 第 8 章：网络基础：InfiniBand、RoCE、以太网和集合通信 章节大纲

## 本章中心思想

训练任务的 GPU 能互相通信，不代表通信就不会拖慢训练。每个 GPU 上的进程都要按模型配置计算和交换数据；到了需要同步的地方，作业会等相关进程把这一步做完。

## 小节中心思想与知识范围

## 8.0 范围、证据与层次

中心思想：**rank** 是分布式任务中一个工作的逻辑编号；它常对应一个 GPU 进程，但编号不等于机器上的 GPU 编号。**集合通信（collective）** 是一组 rank 必须共同参与的数据操作，例如把各 rank 的梯度合并后发回所有 rank。

## 8.1 为什么网络会成为关键路径

中心思想：想象一次四个 rank 参加的训练步：每个 rank 先处理自己拿到的数据，随后需要执行一次同步操作，完成后才能继续下一步。若 rank 2 的数据加载或计算比其他 rank 慢，其他 rank 即使网络正常，也可能在同步点等它。

## 8.2 带宽、时延和拥塞

中心思想：先把两个常被混淆的指标分开：**带宽**关注一段时间能搬多少数据；**时延**关注一条消息或一个操作多久完成。小消息更容易被启动和排队时间影响，大消息更容易暴露持续传输能力。

## 8.3 RDMA 和 GPU Direct RDMA

中心思想：普通网络程序有时会把数据在 GPU 内存、主机内存和网卡之间搬运多次；具体路径取决于框架、驱动和通信库。RDMA（Remote Direct Memory Access）让网卡在应用预先登记并授权的内存区域上执行数据传输，减少数据移动过程中的部分 CPU 和内核开销。

## 8.4 InfiniBand fabric

中心思想：InfiniBand 是一整套互连 fabric，不只是插在服务器上的一张网卡。主机上的 HCA（Host Channel Adapter，可理解为 InfiniBand 网卡）接入交换网络；子网管理器（Subnet Manager，SM）负责发现和初始化 fabric，并为网络运行提供管理信息。

## 8.5 RoCE：在 Ethernet 上承载 RDMA

中心思想：RoCE 是在 Ethernet 链路上承载 RDMA 的方式。RoCEv1 在 Ethernet 链路层工作，通常只能在同一二层网络范围内通信；RoCEv2 把 RDMA 流量封装在 UDP/IP 中，允许支持它的网络按 IP 路由。

## 8.6 Ethernet、RoCE 与 InfiniBand 如何比较

中心思想：“Ethernet”是链路和网络生态的总称；普通 IP/Ethernet、在 Ethernet 上跑 RDMA 的 RoCE、InfiniBand fabric 是不同选择。

## 8.7 集合通信的语义

中心思想：看懂集合通信，先把它当作 rank 之间的数据搬运规则。下面用三个 rank 做一组很小的演算；这些数字只用于说明输入怎样变成输出。

## 8.8 Ring、Tree 与拓扑感知实现

中心思想：以刚才的 AllReduce 为例，一种 Ring 实现会把数据切成小块，让 rank 沿环逐轮传递和归约。常见的环形 AllReduce 可先完成归约并把结果分散到各 rank，再把各分片继续传一圈，让每个 rank 得到完整结果。

## 8.9 并行策略怎样产生不同通信

中心思想：并行策略决定模型和数据怎样分到 GPU，也由此产生不同通信形状。以 Megatron Core 和 PyTorch FSDP 为例，常见关系如下；具体调用序列仍以当前框架、模型和配置为准。

## 8.10 通信优化的顺序

中心思想：发现通信慢时，按“先找到慢在哪里，再改变配置”的顺序做：

## 8.11 从慢 rank 向下排查

中心思想：先问“谁先慢”：如果有的 rank 还没到 collective，优先查它前面的数据和计算；如果各 rank 一起到达、都在 collective 内耗时，再检查通信设备和 fabric。

## 8.12 案例：AllReduce 延迟抖动

中心思想：假设训练日志显示 AllReduce 有时很快、有时很慢。不要先改算法，先按以下顺序分清现象：

## 8.13 面试回答、常见误区与练习

中心思想：面试官问“多节点训练变慢，你怎么查”时，可以这样组织回答：

## 8.14 本章小结

中心思想：先用 rank 时间线判断通信是否真的位于关键路径，再分开理解 RDMA、GPUDirect RDMA、网络 fabric 和 collective。InfiniBand、RoCE 和普通 Ethernet 要按工作负载、设备、运维与恢复条件比较。

## 8.15 证据与教学边界

中心思想：AllReduce、AllGather、ReduceScatter、Broadcast 的定义以 NCCL 2.32.3 Collective Operations为准；Ring、Tree、CollNet、NVLS 和 PAT 的名称及选择行为以相应 NCCL 版本文档为准。

## 本章面试题

中心思想：本节提供机制、估算、配置/协议、故障/安全、容量/成本、系统设计和证据边界题目，并给回答要点。
