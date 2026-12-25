# 第 49 章：从 list KV cache 升级到 paged KV cache 章节大纲

## 本章中心思想

想象推理服务同时处理三个请求：一个很长，一个很短，还有一个刚刚完成。每个请求都在显存里保存模型已经处理过的上下文状态，也就是 KV Cache。

## 小节中心思想与知识范围

## 49.0 本讲范围与资料

中心思想：本章讨论单机、单模型教学项目中的 paged KV 管理：全局 block pool、每个请求的 block table、按需分配、BatchBuilder 元数据，以及完成和异常时的释放。

## 49.1 本章目标

中心思想：读完本章，你应该能：

## 49.2 教学版 list KV cache 长什么样

中心思想：最直观的教学实现会让请求对象保存自己的 KV 序列。每处理一个 token，就把对应的 Key 和 Value 放到这个请求的缓存后面。

## 49.3 list KV cache 的核心问题

中心思想：真正的问题不是 Python list 这个容器，而是缺少统一资源管理。

## 49.4 paged KV cache 的升级目标

中心思想：把请求私有的线性存储改成：

## 49.5 最小数据结构

中心思想：第一版先实现四样东西：

## 49.6 block size 怎么选

中心思想：每个 block 能保存固定数量 token 的 KV。教学例子常用 16 个 token 一个 block，便于手算；这个数字只为举例，不是所有模型和 serving runtime 的通用默认值。

## 49.7 计算需要多少 blocks

中心思想：如果每个 block 能保存 16 个 token，33 个 token 需要 3 个 blocks：前两个装满，第三个装剩下的 token。

## 49.8 can_allocate 不是简单看 prompt length

中心思想：请求到达时，只检查完整 prompt 长度可能不够。第 48 章已经引入 Prefill 分段：一个请求本轮可能只处理输入的一小段，之后还要继续。

## 49.9 分配 blocks

中心思想：BlockManager 提供一个“确保 block table 足以容纳到目标 token 位置”的操作。例如，当前表能覆盖 16 个 token，本轮要处理到 20 个，系统只需要再分配一个 block。

## 49.10 prefill 阶段如何使用 paged KV

中心思想：假设 prompt 有 40 个 token，每个 block 可放 16 个 token。为了让例子清楚，先把这个 prompt 分成两段，每段 20 个 token。

## 49.11 decode 阶段如何追加 token

中心思想：Decode 会不断增长请求的上下文。多数普通自回归路径中，每轮会为请求继续生成一个 token；这个新 token 也需要对应的 KV 空间。

## 49.12 token position 到 physical slot

中心思想：一个请求用 token position 表示逻辑顺序。要找到具体 KV 存储位置，系统通常要完成这几步：

## 49.13 slot mapping 是什么

中心思想：不少 serving 实现会把本轮输入 token 对应的 KV 写入位置整理成 slot mapping 一类的 metadata。它告诉模型执行路径：本轮计算出的 KV 应该写到哪些物理位置。

## 49.14 block table 传给谁

中心思想：block table 主要帮助 attention 路径找到请求已经积累的历史 KV。Slot mapping 一类的 metadata 主要说明本轮输入的 KV 要写到哪里。

## 49.15 BatchBuilder 的改造

中心思想：第 48 章的 Scheduler 输出的是逻辑执行计划，例如“请求 A 处理 prompt 的下一段”“请求 B Decode 一个 token”。切成分页 KV 后，BatchBuilder 还要把计划转换为模型执行所需的 token、位置和 KV 映射。

## 49.16 Scheduler 和 BlockManager 的边界

中心思想：Scheduler 决定本轮想处理哪些请求、每个请求推进多少 token。BlockManager 负责 block pool 的查询、分配、映射和释放。

## 49.17 admission control 的变化

中心思想：有了全局 pool，Scheduler 不再只看“最多同时运行多少请求”。它还要检查：

## 49.18 decode 前也要检查 block

中心思想：只在 Prefill admission 时检查一次是不够的。输出继续增长，到达 block 边界时还需要新空间。

## 49.19 free request 的时机

中心思想：请求结束时，BlockManager 应归还它持有的 blocks。结束原因不止正常生成完成，还包括：

## 49.20 free 函数要幂等

中心思想：请求可能通过多个异常路径到达清理流程。例如客户端断开时请求已取消，稍后执行结果返回，又触发一次完成处理。

## 49.21 防止 double free

中心思想：如果同一个物理 block 被重复放回 free pool，它可能被两个请求同时分配。模型随后写入其中一个请求的 KV，就可能覆盖另一个请求的数据，表现为难以复现的输出异常。

## 49.22 block table 的生命周期

中心思想：一个普通请求的 block table 会随着输入和输出增长：

## 49.23 和 continuous batching 的结合

中心思想：每轮 continuous batching 可以按以下顺序处理 KV：

## 49.24 OOM 应该在哪里被拦住

中心思想：KV block 不足可以在调度阶段检查，所以应尽量在把请求送进 ModelRunner 前发现。但这只能防止可预见的 KV 容量不足，不能保证整个 GPU 一定不会 OOM。

## 49.25 debug log 设计

中心思想：调试时至少记录 pool 变化和请求变化。

## 49.26 需要观测哪些指标

中心思想：除 TTFT、TPOT 和吞吐外，还应观察 KV pool：

## 49.27 压测场景一：短请求高并发

中心思想：准备很多短输入、短输出请求，让它们持续进入并完成。重点观察：

## 49.28 压测场景二：长 prompt 短输出

中心思想：准备长输入、短输出的请求，观察输入处理阶段的 block 需求和排队：

## 49.29 压测场景三：长输出 decode

中心思想：准备较短输入、较长输出，让请求多次跨过 block 边界。观察：

## 49.30 和 prefix caching 的关系

中心思想：本章的 block pool 只管理每个请求自己的 KV，不做跨请求共享。下一章才加入 prefix cache。

## 49.31 和 preemption 的关系

中心思想：全局 block pool 让系统能够看见每个请求占用了哪些 KV block。第 51 章会利用这些信息，讨论空间不足时暂停某个请求、重新计算它的上下文，或把 KV 状态搬到其他存储。

## 49.32 常见 bug

中心思想：分配失败时需要保持状态不变，或完整回滚。

## 49.33 面试高频问题

中心思想：**为什么要把 KV cache 改成 paged 管理？** 请求长度和生命周期不同，逐请求连续预留会造成空间利用和扩展困难。分页管理通过全局 block pool 分配固定大小的空间，让每个请求的逻辑 token 顺序映射到可能不连续的物理 block。

## 49.34 标准回答模板

中心思想：如果面试官问“你会如何把简单 KV cache 升级为 paged KV cache”，可以这样回答：

## 49.35 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 49.36 本章总结

中心思想：Paged KV Cache 把 KV 空间切成固定大小的 blocks，由全局 pool 管理。每个请求通过 block table 记录逻辑 token 顺序对应哪些物理 block。

## 49.37 研究证据记录

中心思想：本章使用的论文和 vLLM 文档、版本边界及未验证项见paged KV cache 研究记录。正文中的 block 和地址例子用于解释机制，没有运行真实 kernel 或 benchmark。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
