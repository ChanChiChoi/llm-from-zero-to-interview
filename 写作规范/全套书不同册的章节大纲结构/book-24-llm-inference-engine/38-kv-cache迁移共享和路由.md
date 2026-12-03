# 第 38 章 KV Cache 迁移、共享和路由

## 中心思想与范围

本章把 KV cache 视为带模型、层、位置和布局约束的运行状态，解释在 P/D worker 间传输、共享和路由的协议、数据量、握手、完成确认与失败回滚，并分析 locality 与迁移成本。

## 结构与知识范围

### 38.0 本讲范围与资料

本节界定本章的学习范围与责任边界：把 KV cache 视为带模型、层、位置和布局约束的运行状态，解释在 P/D worker 间传输、共享和路由的协议、数据量、握手、完成确认与失败回滚，并分析 locality 与迁移成本。

### 38.1 本章目标

本节列出本章的可检验目标，涵盖：为什么 KV Cache 是 PD 分离里的核心数据；KV Cache 的大小、layout 和 metadata 为什么重要；KV Cache 迁移有哪些基本模式；push、pull、共享内存、远端 KV cache 的区别；Decode worker 为什么通常要先预留 KV blocks。

### 38.2 先回忆 KV Cache 是什么

在 unified engine 中，KV cache 通常留在同一个 worker 的 GPU memory 里。

### 38.3 为什么 KV Cache 不是普通数据

KV Cache 和普通 RPC payload 不一样。

### 38.4 KV Cache 大小估算

实际模型可能使用 GQA/MQA，`num_kv_heads` 会小一些，KV cache 也会小一些。

### 38.5 KV Cache 迁移的基本问题

它需要 router、prefill worker、decode worker 和 transfer backend 共同协作。

### 38.6 一个最小 KV Transfer 流程

Decode worker 通常要先预留目标 KV blocks。

### 38.7 Push 模式

Push 模式是指：Prefill worker 主动把 KV 推给 Decode worker。

### 38.8 Pull 模式

Pull 模式是指：Decode worker 主动从 Prefill worker 拉取 KV。

### 38.9 Push 和 Pull 的本质区别

生产系统中也可能混合使用：控制面看起来是 push，底层传输实现却是由目标侧 RDMA read 完成。

### 38.10 共享模式

共享模式下，Prefill 产生的 KV 不一定复制到 Decode worker 的本地 KV cache，而是让 Decode worker 以某种方式直接访问同一份 KV。

### 38.11 迁移模式和共享模式的区别

Decode 后续可能读远端 KV，或者部分读本地、部分读远端。

### 38.12 Paged KV Cache 对迁移的影响

现代 serving engine 通常不会为每个请求分配连续大块 KV memory。

### 38.13 Layout 兼容性

KV layout 描述的是 K/V 在内存中的排列方式。

### 38.14 Tensor Parallel 下的 KV 迁移

Tensor Parallel 会把模型参数和计算切到多个 GPU rank 上。

### 38.15 Decode 为什么要先预留 KV Blocks

如果 decode worker 没有足够 KV capacity，传输到一半才发现放不下，会浪费 prefill 计算和网络带宽。

### 38.16 KV Transfer Backend 做什么

它不一定是一个独立服务，也可能是 worker 内部的一组库和通信线程。

### 38.17 Router 在 KV 迁移中的职责

Router 不直接搬 KV，但它必须理解 KV 需要关注：request id；tenant id；model id；model version。

### 38.18 KV-aware Routing

普通路由可能只看 worker 负载 需要关注：剩余 KV capacity；running request 数；decode batch size；当前 TPOT。

### 38.19 Prefix-aware Routing

如果某个 worker 已经缓存了这段 prefix 的 KV，新请求路由到它，可能可以复用 KV，减少 prefill。

### 38.20 Prefix Cache 和 PD 分离的关系

Prefix cache 在 unified engine 中已经有价值。

### 38.21 Recompute、Migrate、Remote Read 的取舍

当 KV 不在目标 decode worker 上时，系统有三种选择。

### 38.22 KV Cache 的生命周期

KV cache 生命周期必须清楚，否则系统很容易泄漏 GPU memory。

### 38.23 Reference Count

如果 KV cache 支持共享，就需要引用计数或类似机制。

### 38.24 KV Eviction 策略

当 GPU memory 不够时，系统要决定驱逐哪些 KV。

### 38.25 多级 KV Cache

本节通过对照表梳理“多级 KV Cache”，围绕层级、延迟、容量、适合存什么等维度分析机制差异和适用条件。

### 38.26 KV Transfer 的性能指标

观测 KV transfer，不能只看总 QPS 需要关注：kv_transfer_bytes_total；kv_transfer_latency_ms；kv_transfer_bandwidth_gbps；kv_transfer_pending_count。

### 38.27 KV Transfer 的常见瓶颈

本节围绕“KV Transfer 的常见瓶颈”梳理：网络带宽不足；RDMA 连接数过多；GPU memory copy 和 compute 争抢；KV layout conversion 太慢。

### 38.28 故障一：Prefill 成功但 Transfer 失败

如果 source KV 还在，可以选择新的 decode worker 再传一次。

### 38.29 故障二：Decode Reserved 后 Worker 崩溃

本节围绕“故障二：Decode Reserved 后 Worker 崩溃”梳理：Router 标记 decode worker unhealthy；放弃该 worker 上的 reservation；如果 source KV 仍在，选择新的 decode worker；重新 reserve blocks。

### 38.30 故障三：Decode 中途失败

Decode 已经开始输出 token 后再失败，最麻烦。

### 38.31 KV Metadata 不一致

更糟糕的是，它们可能导致 silent correctness bug。

### 38.32 安全和多租户隔离

KV cache 不是普通缓存 需要关注：租户 A 复用租户 B 的 prefix KV；Prefix hash 碰撞导致错误共享；Debug dump 泄露 KV metadata；Remote KV cache 权限控制不严。

### 38.33 KV 路由策略示例

本节把模型版本、可用 KV blocks、传输队列、prefix 命中和 decode worker 当前负载纳入候选打分，权衡 KV 复用、迁移成本与排队延迟。

### 38.34 什么时候不应该迁移 KV

不是所有请求都适合 KV 迁移 需要关注：Prompt 很短，重新计算比传输更便宜；网络拥塞严重，迁移会拖慢 TTFT；Decode worker 本地 KV capacity 紧张；P/D layout 不兼容，需要昂贵转换。

### 38.35 和 Chunked Prefill 的关系

Chunked Prefill 是把长 prompt prefill 切成多个 chunk 执行。

### 38.36 面试官会怎么问

回答要点：Prefill worker 生成 prompt KV 和 metadata；router 选择 decode worker；decode worker 先检查 capacity 并预留目标 KV blocks；然后通过 transfer backend 以 push 或 pull 的方式把 KV 从 source blocks 迁移到 destination blocks；完成后 decode worker 标记 KV ready，进入 decode loop。

### 38.37 标准回答模板

本节梳理“PD 分离里的 KV Cache 迁移怎么设计”的回答范围，聚焦把 KV cache 视为带模型、层、位置和布局约束的运行状态，解释在 P/D worker 间传输、共享和路由的协议、数据量、握手、完成确认与失败回滚，并分析 locality 与迁移成本。

### 38.38 小练习

本节围绕“KV Cache 迁移、共享和路由”安排状态机建模、机制解释、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 38.39 本章总结

PD 分离真正困难的地方，是让 Decode worker 正确、高效地使用 Prefill worker 生成的 KV Cache。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-pd-disaggregation-evidence-2026-12-02.md)。
