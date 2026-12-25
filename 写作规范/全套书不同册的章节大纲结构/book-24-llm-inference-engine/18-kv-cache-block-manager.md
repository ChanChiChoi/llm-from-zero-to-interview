# 第 18 章：KV Cache Block Manager 章节大纲

## 本章中心思想

上一章已经把 A 请求的逻辑 block 映射到物理显存。本章继续追踪这些物理块的生命周期：谁把空闲块交给请求，何时确认 K/V 已经写好，请求失败或结束后怎样归还？

## 小节中心思想与知识范围

## 18.0 本讲范围与资料

中心思想：本章用单进程、单个物理 block 池的教学版 allocator，说明分配、扩展、共享和释放时需要维护哪些状态。代码只管理元数据，不存放真实 GPU 张量；它用来理解边界和不变量，不等于生产级 vLLM 实现。

## 18.1 为什么需要 Block Manager

中心思想：PagedAttention 让一条请求的 KV 可以分散在多个物理 block 中。接下来必须有人回答：

## 18.2 最小 Block Manager 的数据结构

中心思想：先设一个教学 block 池：物理块编号从 0 到 5，每块放 4 个 token 位置。manager 需要记录四类状态：

## 18.3 Sequence 的 block table

中心思想：假设请求 A 已有 10 个有效 cache token，每个 block 可放 4 个位置。它需要三个物理块，例如 `[5, 1, 4]`：

## 18.4 分配 blocks

中心思想：每次分配前先算目标 cache 长度需要覆盖多少块，再和当前 table 的块数比较。代码里的 `required_blocks` 用整数向上取整；它只回答容量问题，不代表实际 K/V 已写入。

## 18.5 Prefill 时如何分配

中心思想：prefill 开始前，engine 已经知道 tokenizer 产生的 prompt token 数。最小流程是：

## 18.6 Decode 时如何扩展

中心思想：decode 阶段每次要为新写入的 K/V 留出位置。如果当前尾 block 还有空位，继续用它；写满之后，manager 才需要再分配一个物理块。

## 18.7 释放 blocks

中心思想：终态清理至少要覆盖正常完成、客户端取消、模型异常和 engine 失败。manager 释放的是请求对 block 的引用；真实 K/V tensor 是否清零、是否保留供 prefix cache 复用、何时能安全重用，取决于 runtime 的 cache policy 和执行同步边界。

## 18.8 block table 和 scheduler 的关系

中心思想：manager 和 scheduler 通过资源结果协作：

## 18.9 block 资源视角下的请求状态

中心思想：manager 的状态应跟请求生命周期一起收敛：

## 18.10 block 内部偏移

中心思想：attention kernel 最终需要把 token 位置变成物理块和块内位置。沿用 A 的 table `[5, 1, 4]`，block size 为 4：

## 18.11 Copy-on-write 和 prefix sharing

中心思想：完整前缀 block 可以被多条请求引用。比如 A 和 B 的前 8 个 token 完全相同、block size 为 4，它们可以各自 table 的前两项都指向相同的物理块；这两个块的引用计数各增加一次。

## 18.12 Eviction 和 swapping 的直觉

中心思想：“请求释放”“缓存逐出”“swap”和“抢占后重算”是不同动作：

## 18.13 常见 block manager 指标

中心思想：先把 block 池本身的数字和整张 GPU 的显存数字分开。建议观察：

## 18.14 和 MiniEngine 的差距

中心思想：第九章教学路径用 Transformers `DynamicCache` 展示一条请求如何携带历史状态；MiniEngine 随后扩展到 batch、队列和简单 scheduler。

## 18.15 常见误区

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 18.16 面试追问

中心思想：**问：Block Manager 负责什么？**

## 18.17 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 18.18 本章小结

中心思想：Block Manager 把 KV Cache 的物理 block 变成可分配、可追踪和可回收的资源。一个最小实现需要空闲池、request block table、有效 cache 长度和引用计数；容量不足时不应留下半分配状态，模型写入成功后才提交新长度，完成/失败/取消都要释放引用。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
