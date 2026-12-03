# 第 24 章 Tensor Parallel、Pipeline Parallel 与 serving 并行

## 中心思想与范围

本章比较 Tensor Parallel、Pipeline Parallel、Data Parallel 与副本扩展在 serving 中的切分对象、通信模式和收益成本，连接模型规模、请求/KV 放置与尾延迟，形成带条件的并行选型判断。

## 结构与知识范围

### 24.0 本讲范围与资料

本节界定本章的学习范围与责任边界：比较 Tensor Parallel、Pipeline Parallel、Data Parallel 与副本扩展在 serving 中的切分对象、通信模式和收益成本，连接模型规模、请求/KV 放置与尾延迟，形成带条件的并行选型判断。

### 24.1 本章目标

本节列出本章的可检验目标，涵盖：Tensor Parallel、Pipeline Parallel、Data Parallel、Expert Parallel 分别解决什么问题；为什么 vLLM 单机多卡常用 TP，跨节点常用 TP+PP；TP 如何影响显存、KV Cache、通信和 TPOT；PP 如何影响显存、延迟、pipeline bubble 和跨节点部署；DP 如何提高吞吐，以及为什么每个 DP rank 有独立 KV Cache。

### 24.2 先把四种并行放在一张表里

本节用切分对象、扩展目的、典型收益和主要代价对照 tensor、pipeline、data 与 replica 并行，为后续分析模型规模、通信和 serving 延迟建立共同维度。

### 24.3 Serving 并行和训练并行有什么不同

训练并行要处理 forward、backward、gradient、optimizer states、checkpoint 和参数同步。

### 24.4 Tensor Parallel 的直觉

Tensor Parallel，简称 TP，是把模型单层内部的大矩阵切到多张 GPU 上。

### 24.5 TP 在 serving 中解决什么问题

例如一个模型权重需要 140GB，单张 80GB GPU 放不下。TP=2 后，每张 GPU 可能只放约一半权重，再加上 KV Cache 和 runtime buffer，模型就可能跑起来。

### 24.6 TP 为什么偏好同机高速互联

如果 TP group 跨节点，通信会走网络，延迟和带宽都比同机 NVLink/NVSwitch 差很多。

### 24.7 TP 和 KV Cache 的关系

在 attention 中，KV Cache 通常按层、KV heads、head dim、token 位置存储。

### 24.8 Pipeline Parallel 的直觉

Pipeline Parallel，简称 PP，是把模型层切到不同 GPU 或节点上。

### 24.9 PP 适合什么场景

vLLM 文档提到一个边界情况：如果模型能放在单节点内，但 GPU 数不能均匀切分模型，或者节点没有 NVLink，比如某些 L40S 机器，使用 pipeline parallel 可能比 tensor parallel 有更低通信开销和更好吞吐。

### 24.10 Pipeline bubble 是什么

Serving 中 continuous batching 可以提供多个请求，但 decode 阶段每个 step 粒度小、请求长度不同、streaming 对延迟敏感，所以 pipeline 调度仍然复杂。

### 24.11 Data Parallel 的直觉

Data Parallel，简称 DP，在 serving 中通常不是训练里的梯度同步，而是复制模型副本处理不同请求。

### 24.12 DP rank 的 KV Cache 是独立的

同一个 prompt 如果第一次打到 rank 0，第二次打到 rank 1，rank 1 不一定有 prefix cache 命中。

### 24.13 Internal、Hybrid 和 External DP load balancing

vLLM data parallel 文档中提到几种在线 DP 部署形态。

### 24.14 Expert Parallel 的直觉

如果 experts 很多，单张 GPU 放不下所有 expert 权重，就可以把 experts 分到多张 GPU。

### 24.15 如何选择并行策略

如果能放下，先单卡或多副本 DP，不要急着 TP。单卡通常延迟最低、实现最简单。

### 24.16 并行度对进程数的影响

结合第 22 章，worker 数量通常和 GPU 数一致。

### 24.17 并行度对显存的影响

TP 对 KV Cache：通常每个 rank 保存自己分片相关的 KV，单卡 KV 压力也可能下降，但 metadata 和通信 buffer 增加。

### 24.18 并行度对延迟和吞吐的影响

所以不能简单说“加 GPU 提升性能” 需要关注：可能降低单卡计算压力；但每层通信会增加 decode 延迟；TP 太大时，通信占比上升，TPOT 可能变差；能让更大模型运行。

### 24.19 拓扑：PCIe、NVLink、NVSwitch、IB/RDMA

适合跨节点 PP、DP，或在网络足够强时跨节点 TP，但需要非常注意 NCCL、GDRDMA、拓扑和容器配置。

### 24.20 常见配置例子

例子二：70B 模型，单卡放不下，但 8 卡 NVSwitch 节点能放下。

### 24.21 常见工程坑

DP/TP 增加 worker 和 engine 数后，CPU 调度、tokenization、detokenization、IPC 都可能成为瓶颈。

### 24.22 面试官会怎么问

回答要点：TP 切单层张量，PP 切模型层，DP 复制模型副本处理不同请求。TP/PP 解决单副本放不下或计算分布，DP 解决吞吐扩展。

### 24.23 标准回答模板

本节梳理“如何为 vLLM serving 选择 TP/PP/DP”的回答范围，聚焦比较 Tensor Parallel、Pipeline Parallel、Data Parallel 与副本扩展在 serving 中的切分对象、通信模式和收益成本，连接模型规模、请求/KV 放置与尾延迟，形成带条件的并行选型判断。

### 24.24 小练习

本节围绕“Tensor Parallel、Pipeline Parallel 与 serving 并行”安排架构或状态图、机制解释、场景推演、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 24.25 本章总结

TP 把单层张量切到多 GPU，适合单机高速互联内的大模型推理；PP 把模型层切到不同 GPU 或节点，适合单节点放不下或 TP 跨节点太贵的场景；DP 复制模型副本处理不同请求，适合横向扩吞吐；EP 把 MoE experts 分布出去，适合 expert 权重和计算成为瓶颈的 MoE 模型。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-vllm-scheduler-kv-evidence-2026-12-02.md)。
