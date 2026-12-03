
# 第 18 章 分布式训练启动器：torchrun、DeepSpeed、Megatron 和 Ray

## 章节契约
- 目标：解释资源分配之后，训练平台如何启动 worker、建立分布式身份与通信，并区分启动器、训练框架、并行策略和集群调度的职责。
- 前置：第 7–8 章的 GPU 集群与网络；第 12–13 章的 Kubernetes 和调度；第 16–17 章的训练平台及提交契约。
- 后续：第 19 章配置与复现，第 20 章状态观测，第 21–23 章 checkpoint、故障和数据供给。
- 读者应能：解释 rank/rendezvous；判断 torchrun、DeepSpeed、Megatron Core、Ray Train 的层次差异；设计平台 adapter 的输入输出；定位启动失败并说明重启和弹性的边界。
- 组织原则：按“角色与拓扑 → 工具边界 → 平台集成 → 故障恢复”展开。只保留能帮助理解和设计的公式与示例，不做虚构审计分数或无依赖演示代码。

## 结构与知识范围

### 18.0 启动器在训练平台中的位置

训练任务提交后，平台还要把已分配的资源组织成训练进程，并让这些进程找到彼此、建立通信。这个过程涉及调度器、launcher、分布式训练框架和训练代码，不能简单概括成“多开几个 Python 进程”。

### 18.1 进程拓扑的基本概念

world size 表示进程数量，不天然等于 GPU 数量。常见的“一进程使用一张 GPU”只是某类任务 profile。

### 18.2 Rendezvous 与进程初始化

进程组初始化要让所有 worker 使用一致的作业身份、成员信息和通信入口。配置错误可能表现为等待超时、部分 rank 缺席、重复加入或连接失败。

### 18.3 torchrun

`torchrun` 是 PyTorch 分布式 worker launcher。它启动 worker group，并把 `RANK`、`LOCAL_RANK`、`WORLD_SIZE`、`MASTER_ADDR`、`MASTER_PORT` 等环境信息交给训练脚本。

### 18.4 DeepSpeed

DeepSpeed 的 `deepspeed` 命令可以启动多节点、多 GPU 训练。官方 launcher 支持使用 hostfile 描述节点和 slot，也提供 no-SSH 等运行方式；具体命令应依据实际部署模式和 DeepSpeed 版本选择，资源发现及 launcher 模式见 [DeepSpeed Getting Started](https://www.deepspeed.ai/getting-started/)。

### 18.5 Megatron Core 与模型并行策略

Megatron Core 是大模型训练体系，支持组合不同的并行策略，包括 DP、TP、PP、CP、EP 和分片数据并行；具体策略与组合见 [Megatron Core Parallelism Guide](https://docs.nvidia.com/megatron/parallelism-guide)。它不是与 `torchrun` 同层的单一 launcher：训练进程仍可由 `torchrun` 等工具启动，Megatron 训练配置负责模型切分和通信组等框架语义。

### 18.6 Ray Train

Ray Train 把训练函数安排到一组 Ray worker 上。`ScalingConfig` 描述 worker 数、每个 worker 的 CPU/GPU 等资源和放置策略；常见的 `use_gpu=True` 配置为每个训练 worker 预留一个逻辑 GPU，需要其他资源比例时可显式设置 `resources_per_worker`；具体资源字段见 [Ray Train ScalingConfig 文档](https://docs.ray.io/en/latest/train/api/doc/ray.train.ScalingConfig.html)。

### 18.7 平台如何设计 launcher adapter

资源映射必须带有 profile 语义。例如，“每个 Pod 一个进程，每个进程一个 GPU”可以约束进程数和设备数；多 GPU worker 或多角色作业则需要不同 profile。

### 18.8 网络变量与实际通信路径

平台可管理 rendezvous 的连通性、容器网络策略和 NCCL 环境配置。`NCCL_SOCKET_IFNAME` 用于筛选 NCCL 使用的 IP 接口；`NCCL_IB_DISABLE=1` 会禁用 IB Verbs/NetworkDirect，并使用其他可用传输方式，详见 [NCCL 环境变量文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)。

### 18.9 日志、失败和恢复

一次失败后可能发生 launcher 重启、调度器重新创建 worker 或人工重新提交；这些动作的语义不同。保存尝试编号和 worker 事件，区分“进程被重新启动”“训练状态从 checkpoint 恢复”和“节点成员发生变化”。

### 18.10 一个两节点任务的交接流程

这个链路让平台能回答：分配了什么资源、启动了什么进程、训练程序看到了什么拓扑，以及失败后进度恢复到了哪里。

### 18.11 常见误区

本节集中辨析容易混淆的概念与职责，结合本章机制说明其成立条件和常见误判来源。

### 18.12 面试回答结构

本节围绕本章核心机制组织回答要点，要求把问题目标、系统职责、证据和工程取舍联系起来。

### 18.13 练习

本节用具体工作负载检查读者能否应用本章机制，并说明前提、证据和适用边界。

### 18.14 本章小结

分布式启动要把调度器给出的资源和训练框架需要的进程拓扑衔接起来。rank、local rank、world size 和 rendezvous 描述 worker group；它们不替代 GPU 映射、训练并行策略或 checkpoint。

## 验收边界
- 不把 GPU 数等同于 worker/world size；仅在显式声明的 profile 下验证 GPU 映射。
- 不把 DeepSpeed、Megatron、Ray 与 torchrun 描述为同层或可直接互换。
- 不承诺网络环境变量等价于 RDMA 或目标拓扑验证。
- 区分 worker group 重启、checkpoint 恢复和 membership 弹性。
- 例子用于解释流程，不声明为任一平台的生产配置。

## 研究证据记录

本章的来源版本、证据边界和未验证项见[研究记录](../../../research/book23-distributed-training-launchers-2026-12-02.md)。
