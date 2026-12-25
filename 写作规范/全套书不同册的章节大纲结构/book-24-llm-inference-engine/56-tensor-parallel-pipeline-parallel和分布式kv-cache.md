# 第 56 章：Tensor Parallel、Pipeline Parallel 和分布式 KV Cache 章节大纲

## 本章中心思想

先跟着一条请求走一遍：用户把提示词发给服务，router 选中一组 GPU；这组 GPU 一起处理提示词，算出第一个 token，再继续生成后续 token。请求结束后，系统释放这次请求占用的 KV cache。

## 小节中心思想与知识范围

## 56.0 本讲范围与资料

中心思想：本章讨论单个 serving 副本里的 TP、PP，以及模型并行和跨 worker KV cache 的关系。读者不需要先学并行计算公式；先记住一个边界：router 需要把请求交给一组能够共同完成模型计算的 rank，而不是随便挑组内的一张 GPU。

## 56.1 本章目标

中心思想：读完后，你应该能围绕一个实际请求回答这些问题：

## 56.2 先区分三个概念

中心思想：假设模型副本部署在一台多卡机器上。多张卡参与服务，并不意味着它们做同一件事。先看“模型被切在哪里”和“请求要发给谁”。

### 56.2.1 Replica parallel

中心思想：Replica parallel 的每个副本都能从输入提示词开始完成一次推理。router 选中一个副本后，这个请求通常由该副本持有，其他副本可以处理别的请求。

### 56.2.2 Tensor parallel

中心思想：TP 把一层的一部分权重和计算分到多个 rank。一个请求进入 TP group 后，相关 rank 要共同完成每一轮前向计算。

### 56.2.3 Pipeline parallel

中心思想：PP 把模型的不同层分给不同 stage。一个请求先经过前面的 stage，再把中间结果交给后面的 stage。

## 56.3 Router 看到的并行组

中心思想：第 55 章讲过 router 如何挑 worker。现在把 worker 的边界再说准确些：对于 TP/PP 副本，router 面向的是能完成请求的 serving group。

## 56.4 Tensor parallel 的基本直觉

中心思想：可以把一层的计算想成“把很多输出通道算出来”。TP 将其中一部分工作放到每个 rank 上。关键不在于记住一个固定公式，而在于问：每个 rank 算完以后，下一步需要的是分片结果，还是合并后的完整结果？

### 56.4.1 Column parallel

中心思想：一种常见做法是按输出通道切分权重。每个 rank 计算一部分输出，因此先得到的是几段输出片段。

### 56.4.2 Row parallel

中心思想：另一种常见做法是按输入通道切分。每个 rank 用自己负责的输入部分计算一份贡献，最后需要把这些贡献合并，才能得到完整结果。

## 56.5 为什么 tensor parallel 有通信开销

中心思想：切分计算可以减少单张 GPU 要做的工作，但 rank 之间需要交换或合并结果。一个请求要等必须参加的 rank 都完成相应步骤，才能继续往下走。

## 56.6 Prefill 和 decode 对 TP 的压力不同

中心思想：Prefill 一次处理一段提示词，通常有较多 token 可以一起计算；decode 则在已有上下文上逐步生成，每一轮为请求生成一个或少数 token。两者对计算、内存和同步的压力不同。

## 56.7 Tensor parallel 下的 KV cache

中心思想：KV cache 保存请求已经处理过的 token 在 attention 层要继续使用的状态。为了节省显存，一些实现会让不同 TP rank 分别保存不同的 KV head；这样每个 rank 保存的内容更少。

## 56.8 TP 下 block allocation 的一致性

中心思想：Paged KV cache 用 block 管理请求的历史状态。TP ranks 必须对“这条请求有哪些逻辑 token、每个 rank 如何找到相应 KV 内容”达成一致，否则 attention 可能读错位置。

## 56.9 Pipeline parallel 的基本直觉

中心思想：PP 把模型层分给多个 stage。stage 0 处理输入和前面几层，把中间激活交给 stage 1；stage 1 再交给下一个 stage。最后一个 stage 产出用于生成 token 的结果。

## 56.10 Pipeline bubble

中心思想：当一个 stage 没有可处理的 micro-batch，只能等待前后 stage 时，流水线中就出现空闲间隔，常称为 bubble。举个简化的三 stage 例子：

## 56.11 Pipeline parallel 下的 KV cache

中心思想：一个请求经过多个 PP stage 后，其完整 KV 状态分布在各 stage 所负责的层上。每个 stage 需要知道请求是否仍在运行、当前处理到哪个 token，以及本地 KV block 何时分配和释放。

## 56.12 TP + PP 组合

中心思想：大模型部署可能在每个 stage 内使用 TP，再用 PP 把不同层放到不同 stage。可以用下面的例子理解组织方式：

## 56.13 分布式 KV cache 为什么难迁移

中心思想：先区分两件事：

## 56.14 KV cache 的 locality

中心思想：KV cache 留在本地，复用时通常不必跨节点搬运；因此，缓存位置会影响请求路由。实践中可以让“本地已有可复用 prefix”作为路由偏好，同时保留容量、健康状态和负载判断。

## 56.15 分布式 prefix cache

中心思想：多个 worker 都有本地 prefix cache 时，系统需要决定如何发现缓存、如何用缓存，以及发现后是否值得跨 worker 取回。下面三种做法成本不同。

### 56.15.1 worker-local prefix cache

中心思想：每个 worker 只查询自己的 cache。请求路由到已有匹配 prefix 的 worker 时，可以少做一部分 prefill；路由到别的 worker 时则可能需要重新计算。

### 56.15.2 centralized prefix directory

中心思想：集中式目录记录“某个 prefix 可能在哪些 worker”。目录通常提供的是位置线索，不应被当作缓存本体；查询到目录后，仍要确认 entry 没过期、对应 worker 可用、prefix 确实匹配，并检查目标是否还有容量。

### 56.15.3 remote KV reuse

中心思想：如果要从远端 worker 复用 KV，系统必须找到缓存，还要把数据安全、完整地送到接收端，并确认 layout、版本和 token 位置兼容。传输完成前不能把“目录命中”当成“目标请求已经拥有可读 KV”。

## 56.16 Scheduler 和 parallel group 的关系

中心思想：请求级 scheduler 决定哪些请求进入本轮计算、分配多少 token 或 KV block，以及何时暂停、继续或结束请求。TP/PP group 则保证模型计算所需的 ranks 一起执行。

## 56.17 rank-local 数据

中心思想：“一个请求的状态”不等于“每个 rank 都有完全相同的数据”。权重分片和本地 KV 是 rank-local 的；中间激活只在执行期间按实现流动；PP 下不同 stage 还拥有不同层的状态。

## 56.18 分布式执行的指标

中心思想：排查模型并行问题，要把用户看到的等待和 group 内部的等待对上。至少按相同请求 ID、attempt ID 和时间窗口关联以下数据：

## 56.19 TP size 怎么选

中心思想：TP size 没有脱离模型、拓扑和负载的通用答案。按这个次序试：

## 56.20 PP size 怎么选

中心思想：当单个节点的 GPU 不够放置模型，或者需要把层分布到更多设备上时，可以评估 PP。要检查的重点包括：

## 56.21 常见错误

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 56.22 面试高频问题

中心思想：可以按切分对象回答：replica 是多份完整模型处理不同请求；TP 把层内张量和计算分给多个 rank，一个请求需要整个 TP group 协作；PP 把不同层分给不同 stage，一个请求依次经过这些 stage。

### 56.22.1 问：Replica、TP 和 PP 的区别是什么？

中心思想：可以按切分对象回答：replica 是多份完整模型处理不同请求；TP 把层内张量和计算分给多个 rank，一个请求需要整个 TP group 协作；PP 把不同层分给不同 stage，一个请求依次经过这些 stage。

### 56.22.2 问：TP 为什么不一定能降低延迟？

中心思想：因为它减少了每个 rank 的部分计算，却增加了 collective 和同步。若计算原本不是瓶颈，或者 rank 间通信跨越较慢链路，端到端延迟可能不降反升。

### 56.22.3 问：KV cache 在 TP/PP 下怎么放？

中心思想：TP 下具体布局依模型和 engine，可能按 KV head 分片，也可能在某些 rank 上重复；PP 下，不同 stage 通常保存自己负责层的 KV。跨 rank 的逻辑 token 映射必须正确。

### 56.22.4 问：能否把请求路由到缓存命中的另一个 worker？

中心思想：本地命中可以作为路由偏好，但远端命中不代表目标 worker 已经拥有可读 KV。需要检查版本、layout、dtype、层/head 映射、token 位置和接收端容量，再权衡传输、排队与重新 prefill 的成本。

## 56.23 标准回答模板

中心思想：回答后可以补充具体项目里的数据和故障案例。没有实测数据时，明确说出验证方法比编造一个“最佳 TP 数”更可信。

## 56.24 小练习

中心思想：假设一个副本使用 2 个 PP stage，每个 stage 内有 4 个 TP ranks。画出请求从 router 到生成 token 再返回用户的路径，并标出 router、stage、rank 和输出边界。

### 56.24.1 练习一：画请求路径

中心思想：假设一个副本使用 2 个 PP stage，每个 stage 内有 4 个 TP ranks。画出请求从 router 到生成 token 再返回用户的路径，并标出 router、stage、rank 和输出边界。

### 56.24.2 练习二：定位延迟变化

中心思想：改配置后 TTFT 下降，但 ITL 变高，整体 goodput 没变化。列出你会先检查的三类数据：prefill 与 decode 分项、每 rank collective 与计算时间、并发和 KV 使用情况。

### 56.24.3 练习三：判断远程 prefix 是否值得复用

中心思想：worker A 有匹配 prefix，worker B 当前接收请求。列出在复用之前必须确认的兼容项，并比较远程传输与在 B 重做 prefill 的成本。写出目录过期、传输失败和目标容量不足时的回退路径。

### 56.24.4 练习四：准备面试追问

中心思想：用自己的话回答：“如果模型必须使用多卡，我会怎样选择 TP 和 PP？”回答至少要包含：装载约束、硬件拓扑、流量特征、KV cache、性能指标和对照实验。不要只给参数值。

## 56.25 本章总结

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 56.26 研究证据记录

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
