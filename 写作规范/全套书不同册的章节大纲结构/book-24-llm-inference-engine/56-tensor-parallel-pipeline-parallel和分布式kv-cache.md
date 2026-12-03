# 第 56 章 Tensor Parallel、Pipeline Parallel 和分布式 KV Cache

## 中心思想与范围

本章讨论单个 serving engine 内的 tensor/pipeline parallel 与跨节点 KV cache，说明模型切分、collective 通信、请求/KV 状态布局和拓扑约束，并与多副本 request routing 区分。

## 结构与知识范围

### 56.0 本讲范围与资料

本章聚焦教学版 serving engine 在单个 worker 内部如何理解 tensor parallel、pipeline parallel 和分布式 KV cache。

### 56.1 本章目标

本节列出本章的可检验目标，涵盖：replica parallel、tensor parallel、pipeline parallel 的区别；tensor parallel 为什么需要 all-reduce 或 all-gather；pipeline parallel 为什么在线 decode 容易有 bubble；为什么模型并行会改变单请求延迟；KV cache 在 tensor parallel 下如何切分。

### 56.2 先区分三个概念

本节区分 replica、tensor 和 pipeline parallel 的切分对象与扩展目的，为后续比较集合通信、流水线空泡和请求级扩展建立共同口径。

#### 56.2.1 Replica parallel

如果模型单卡放不下，replica parallel 不解决问题。

#### 56.2.2 Tensor parallel

一个请求会同时使用这个 TP group 里的所有 GPU。

#### 56.2.3 Pipeline parallel

缺点是流水线 bubble 和 stage imbalance 很难处理。

### 56.3 Router 看到的并行组

第 55 章说过：router 不应该把一个 tensor parallel group 里的 GPU 当成独立 worker。

### 56.4 Tensor parallel 的基本直觉

本节对照 column parallel 与 row parallel 的权重/输入切分及部分结果合并方式，突出 all-gather、all-reduce 等通信在一次前向中的位置。

#### 56.4.1 Column parallel

如果下一层也能接受分片输入，就可以暂时不 all-gather。

#### 56.4.2 Row parallel

本节说明 row parallel 如何切分输入维度与权重、聚合各 GPU 的部分结果，并由 all-reduce 等集合通信影响延迟。

### 56.5 为什么 tensor parallel 有通信开销

TP size 变大时，每张 GPU 的计算减少，但通信次数和同步成本可能增加。

### 56.6 Prefill 和 decode 对 TP 的压力不同

prefill 阶段一次处理 prompt 的多个 token。

### 56.7 Tensor parallel 下的 KV cache

KV cache 存的是每层 attention 的 key/value。

### 56.8 TP 下 block allocation 的一致性

如果 rank 0 认为 request A 使用 blocks `[1, 2, 3]`，rank 1 却认为它使用 `[1, 2, 4]`，attention 会直接错乱。

### 56.9 Pipeline parallel 的基本直觉

为了提高利用率，可以把 batch 切成 micro-batches，让不同 stage 同时处理不同 micro-batch。

### 56.10 Pipeline bubble

每个时刻只有一个 stage 在工作，其他 stage 空闲。

### 56.11 Pipeline parallel 下的 KV cache

一个 request 的完整 KV cache 分布在多个 stage 上。

### 56.12 TP + PP 组合

大模型常常同时使用 tensor parallel 和 pipeline parallel。

### 56.13 分布式 KV cache 为什么难迁移

第 55 章说过，worker crash 后，已经输出 token 的请求通常不能透明重试。

### 56.14 KV cache 的 locality

因为 KV cache 难迁移，所以 request 一旦进入某个 worker，通常会在这个 worker 上完成。

### 56.15 分布式 prefix cache

prefix cache 在单 worker 内已经不简单。

#### 56.15.1 worker-local prefix cache

本节比较 worker 本地 prefix cache、全局目录和跨 worker KV 共享，分析 sticky routing、重复 prefill、热点分布与迁移成本。

#### 56.15.2 centralized prefix directory

维护一个全局目录，记录哪个 worker 有某个 prefix。

#### 56.15.3 remote KV reuse

理论上，可以从远端 worker 拉取 KV cache。

### 56.16 Scheduler 和 parallel group 的关系

在模型并行 worker 里，scheduler 仍然做 request-level 和 token-level 调度。

### 56.17 rank-local 数据

例如 logits 可能只有最后一个 pipeline stage 才有。

### 56.18 分布式执行的指标

除了前面章节的指标，模型并行 worker 还需要 需要关注：是计算慢，还是通信慢；哪个 rank 或 stage 是 straggler；pipeline bubble 是否严重；KV cache 是否在某个 rank 上不均衡。

### 56.19 TP size 怎么选

最终还是要用第 53 章的 benchmark 方法验证。

### 56.20 PP size 怎么选

PP size 太大，pipeline bubble 和通信开销变大。

### 56.21 常见错误

错误一：把 TP group 里的每张 GPU 当独立 worker 路由。

### 56.22 面试高频问题

回答要点：replica parallel 是多个完整模型副本，每个请求只进入一个 worker，router 做请求级负载均衡。tensor parallel 是一个模型的权重和计算切到多张 GPU，一个请求需要整个 TP group 协同完成。

### 56.23 标准回答模板

本节梳理“多 GPU LLM inference 里 tensor parallel、pipeline parallel 和 KV cache 有什么工程难点”的回答范围，聚焦讨论单个 serving engine 内的 tensor/pipeline parallel 与跨节点 KV cache，说明模型切分、collective 通信、请求/KV 状态布局和拓扑约束，并与多副本 request routing 区分。

### 56.24 小练习

本节围绕“Tensor Parallel、Pipeline Parallel 和分布式 KV Cache”安排架构或状态图、机制解释、负载与指标实验、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 56.25 本章总结

replica parallel、tensor parallel 和 pipeline parallel 的边界不同。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-distributed-engine-upgrade-evidence-2026-12-02.md)。
