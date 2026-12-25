# 第 51 章：实现 preemption、recompute 和 swap 章节大纲

## 本章中心思想

KV cache block 是有限资源。一个请求的 prompt 越长、生成越久，它占用的 KV blocks 通常也越多。在线服务中，scheduler 可能正在处理一批请求，又遇到新的长 prompt 或已有请求需要扩展 block；这时池里没有足够的空闲块。

## 小节中心思想与知识范围

## 51.0 本讲范围与资料

中心思想：本章在教学版 paged KV cache 与 prefix cache 之上，处理 KV block 不足时的请求暂停和恢复。核心流程是：

## 51.1 本章目标

中心思想：读完后，你应该可以：

## 51.2 preemption 解决的不是算力问题

中心思想：先看一个 block pool 只有 8 个物理块的教学场景。block size 取 4 个 token。服务里已经有两个请求 A、B，共用一个手册前缀块：

## 51.3 四个概念不要混

中心思想：在上一章的教学模型里，cache 自己也持有 block 引用。因而 eviction 要先释放 cache 引用；若还有活动请求引用，block 不能回到 free pool。

## 51.4 preemption 的两种策略

中心思想：请求 A 被暂停后，后面怎样继续？

## 51.5 为什么通常优先讲 recompute

中心思想：Recompute 保存的是较容易理解的请求逻辑状态：prompt token IDs、已经确认的 output token IDs、采样设置、停止条件和调度元数据。

## 51.6 swap 为什么更复杂

中心思想：Swap 看起来只是在 GPU 和 CPU 之间搬 tensor，真正需要管理的却是一组状态：

## 51.7 request 状态机

中心思想：在普通的 WAITING、RUNNING、FINISHED 之外，至少要能表示“逻辑请求还活着，但 GPU KV 已经释放”：

## 51.8 recompute preemption 的最小实现

中心思想：最小实现先说清楚触发时的三个不变量：

## 51.9 recompute 恢复流程

中心思想：恢复不是把旧 request object 直接设回 RUNNING 就结束。Scheduler 再次选择它时，要确认 GPU 容量足够，然后重新建 block table 和已计算进度。

## 51.10 为什么 output tokens 也要重算

中心思想：假设请求 A 的 prompt 是 P0、P1、P2，已经向用户输出 Y0、Y1、Y2。它下一步准备生成 Y3 时被暂停。

## 51.11 scheduler 什么时候触发 preemption

中心思想：常见的触发点有两个：

## 51.12 victim 选择策略

中心思想：教学版可以用“最后加入 running 集合的请求先被选中”作为简单基线。它容易实现，也与 vLLM 某些默认调度路径的 LIFO victim 选择说明相呼应；priority policy 或其他 runtime 可以使用不同策略。

## 51.13 preempt 多少个请求

中心思想：缺口有多大，就要释放多少实际可分配 blocks；不应固定“每次只暂停一个”或“每次暂停两个”。

## 51.14 preemption 和 prefix cache 的关系

中心思想：Prefix cache 与 preemption 会同时碰到同一批 blocks：

## 51.15 preemption 和 chunked prefill 的关系

中心思想：一个长 prompt 一次性进入 prefill，会在某一轮请求较多的计算和 KV 空间。Chunked prefill 把输入分成若干段，scheduler 能在段与段之间重新检查等待队列、decode 工作和 block 容量。

## 51.16 swap 的最小数据结构

中心思想：若实现 swap，除了 request 自己的逻辑状态，还要能找到两边的物理数据：

## 51.17 swap out 流程

中心思想：Swap-out 的状态次序可以这样实现：

## 51.18 swap in 流程

中心思想：Swap-in 必须先确认 GPU 有位置接收 KV：

## 51.19 swap 的一致性问题

中心思想：Swap 正确性的核心是“逻辑顺序不变，物理地址可以换”。下面展示同一条请求的 block table 变化：

## 51.20 recompute 和 swap 如何选择

中心思想：先问四个实际问题：context 有多长？暂停频率有多高？prefix cache 能复用多少？GPU/CPU 间可用带宽和 CPU block 容量是多少？

## 51.21 对延迟指标的影响

中心思想：Preemption 的影响取决于它发生在请求生命周期的哪个位置。

## 51.22 需要记录哪些日志

中心思想：每次 preemption 记录足以复盘决策和所有权变化的信息：

## 51.23 需要暴露哪些指标

中心思想：以下是建议观察的指标语义，名称仅为示意，不保证任一框架提供完全相同字段：

## 51.24 压测场景一：突发长 prompt

中心思想：在持续的普通短请求流量中，间隔注入一批长 prompt。固定模型和并发参数，分别比较不启用与启用 chunked prefill 的配置，再记录是否发生 cache eviction 或 preemption。

## 51.25 压测场景二：长输出 decode 压力

中心思想：这次使用长度适中的 prompt，但让请求持续生成较长输出并提高并发。Prompt prefill 完成时可能还有可用 blocks；decode 随着新 token 进入 KV，会逐渐申请新 blocks。

## 51.26 压测场景三：prefix cache 占满 blocks

中心思想：先让大量请求生成并保留可复用的共享前缀，再注入带不同长 prompt 的请求。确保场景中既有无活动引用的 cache-only blocks，也有被活动请求共享的 blocks。

## 51.27 常见 bug

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 51.28 面试高频问题

中心思想：**KV blocks 不够时，engine 可以怎么处理？**

## 51.29 标准回答模板

中心思想：面试官问“KV cache 不够时 serving engine 怎么办”，可以按下面的顺序回答：

## 51.30 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 51.31 本章总结

中心思想：Preemption 在 KV block 不足时暂停一个仍然要继续服务的请求，给其他工作腾出资源。它不等同于 cache eviction、abort 或 backpressure；共享 block 也意味着暂停请求的 block table 长度不等于实际释放量。

## 51.32 研究证据记录

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
