# 第 21 章：vLLM memory management 章节大纲

## 本章中心思想

本章围绕该章中心问题展开，具体小节与知识范围见下。

## 小节中心思想与知识范围

## 21.0 本讲范围与资料

中心思想：本章从线上容量问题出发：GPU 显存都被什么占用？为什么请求一多、上下文一长，KV Cache 会先成为并发瓶颈？请求结束后，缓存块怎样释放、保留或淘汰？空间不足时，服务怎样在等待、抢占、重算和 offload 之间取舍？

## 21.1 本章目标

中心思想：读完后，你应该能用一张显存清单解释为什么“GPU 还没算满”不一定代表 KV 空间充足；能讲清 block pool、request block table、free queue、ref count 和 prefix cache 各自解决什么问题；还能分清缓存淘汰与请求抢占，判断参数调整是在改变本轮计算量、活跃请求数，还是每个实例可用的显存预算。

## 21.2 LLM serving 的显存都花在哪里

中心思想：推理 worker 的 GPU 显存可以先分成四类：模型权重、KV Cache、执行时的临时工作空间，以及当前进程之外的显存占用。vLLM v0.32.0 的内存分析文档也分别统计模型权重、执行期间的激活峰值、NCCL 和 attention backend buffer，以及其他进程使用的显存。

## 21.3 KV Cache 为什么是核心难点

中心思想：模型处理 prompt 时，会为后续 attention 保存历史 token 的 key 和 value；生成时，这份历史状态要继续留着，后面的 token 才能接着使用。

## 21.4 从连续 cache 到 block pool

中心思想：想象给每个请求提前划一块很长、连续的显存。请求最后可能远没用到预留长度，留下大片空位；如果一开始预留得很短，后面增长时又要搬移或重排。请求到达和结束的时间不同，还会让空闲空间被切成许多难复用的小段。

## 21.5 Block pool 的基本数据结构

中心思想：把管理器想成显存区里的仓库和一份借还账本。主要部件可以这样理解：

## 21.6 Page size 和 block size

中心思想：`block_size` 表示一个 block 容纳多少 token 的 KV。物理存储一个 block 需要多少字节，还取决于模型层数、KV heads、head dimension、KV 数据类型以及 cache layout。

## 21.7 Prefix cache 如何嵌入 memory management

中心思想：假设企业助手的很多请求都以同一段公司说明和安全规则开头，后面才接不同的用户问题。若前缀对应的 KV blocks 还在 cache 中，新请求可以尝试复用它们，少做一部分重复 prefill。

## 21.8 Free queue 和 LRU eviction

中心思想：请求 A 结束后，它使用的前缀 blocks 可能仍有复用价值。此时 block 可以没有活跃请求引用，同时仍留在 prefix cache 中，等待后续请求命中；它也可以排在 free queue 里，表示空间紧张时允许被回收。

## 21.9 Ref count 和共享 blocks

中心思想：如果请求 A 和请求 B 复用了同一段系统前缀，那么它们可能同时引用相同 physical blocks。假设共享部分有两个 blocks，A 与 B 都在使用时，每个 block 的引用数就不能按单个请求的释放动作直接归零。

## 21.10 Preemption 和 recompute

中心思想：假设 block pool 没有可回收空间，新请求也无法拿到它所需的 blocks。系统可以先让它等待，或根据入口容量拒绝；也可以抢占正在运行的请求，释放那些请求占用的 KV Cache。

## 21.11 Swap、offload 和多级 KV Cache

中心思想：Preemption、recompute 和 offload 不是同一操作。Recompute 释放 GPU 上的 KV，后续需要时重新跑模型；offload 把暂时不用的 KV 数据移到另一种存储层，后面可能再搬回来；Swap 是某些系统用来描述暂停请求和换出状态的路径，具体含义要看实现。

## 21.12 Chunked prefill 和 memory budget

中心思想：长 prompt 会带来两种压力：本轮要做较多输入计算；请求进入生成阶段后，prompt 对应的 KV 还需要占用缓存。Chunked prefill 把 prompt 的计算分到多轮，能限制单轮安排的工作量，也给 decode 留出调度机会。

## 21.13 参数如何影响 memory management

中心思想：这些参数会影响不同层面的容量，不能把它们都当成“显存旋钮”。

## 21.14 Hybrid KV Cache Manager：为什么混合模型更复杂

中心思想：不同层可能保存不同类型、不同长度的状态。Full attention 通常要保留完整历史；sliding-window attention 只依赖最近窗口；某些 state-space 层保存的也不完全是传统 K/V 张量。

## 21.15 Memory metrics 应该看什么

中心思想：观察整卡显存之外，还要看引擎内部的 cache 和请求状态。vLLM v0.32.0 的 metrics 文档列出 KV cache usage、waiting/running 请求数、prompt/output token 数、prefix cache 查询与命中、队列时间、prefill/decode 时间和 TTFT 等指标。

## 21.16 常见 OOM 和性能问题

中心思想：**启动阶段就 OOM。** 先看模型权重、临时激活峰值、attention/通信 buffer 和同卡进程。此时问题未必是请求太多，也未必能靠减小生成并发解决。

## 21.17 面试官会怎么问

中心思想：**问：vLLM 为什么把 KV Cache 做成 blocks？**

## 21.18 标准回答模板

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 21.19 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 21.20 本章总结

中心思想：GPU 显存里有权重、KV Cache 和运行时工作空间等多类占用。KV Cache 会随着请求上下文和并发增长，是 serving 容量管理的重点，但它不是整张显卡显存的全部。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
