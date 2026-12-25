# 第 39 章：Chunked Prefill 与 Disaggregated Prefill 章节大纲

## 本章中心思想

上一章讨论了 Prefill 和 Decode 分到不同实例后，KV Cache 怎样从一边交给另一边。本章接着解决两个容易混为一谈的问题：长输入能不能分段处理？

## 小节中心思想与知识范围

## 39.0 本讲范围与资料

中心思想：本章从一个长请求和几个短请求同时到来的场景出发，说明 Chunked Prefill 的执行过程、它与连续批处理的关系、分块大小的取舍，以及它和 Prefill/Decode 分离、KV 传输、Prefix Cache、Speculative Decoding、Pipeline Parallel 的边界。

## 39.1 本章目标

中心思想：读完本章，你应该可以做到：

## 39.2 长 Prompt Prefill 的问题

中心思想：假设服务里有三个请求：

## 39.3 为什么不能总是一次性 Prefill

中心思想：一次性处理输入的流程容易理解：

## 39.4 什么是 Chunked Prefill

中心思想：Chunked Prefill 把输入 token 序列切成几段，在多次执行中逐步完成 Prefill。假设输入有 32,000 个 token，某次调度决定每轮最多处理 4,000 个输入 token，那么请求会被依次推进：

## 39.5 Chunked Prefill 的直觉

中心思想：看一个只有一条长请求和一条 Decode 请求的简化过程。

## 39.6 Chunked Prefill 解决什么问题

中心思想：它最直接解决的是**长 Prefill 一次占用太久时，调度器缺少中途调整机会**。在长短请求混合的工作负载中，合理安排 chunk 可以让短请求或已有 Decode 更早得到资源。

## 39.7 Chunked Prefill 不解决什么问题

中心思想：Chunked Prefill 自己不会把 Prefill 和 Decode 放到不同机器，也不会替你选 Prefill 节点、分配 KV Cache、传输 KV、恢复失败请求或隔离租户。

## 39.8 Chunked Prefill 和 Continuous Batching

中心思想：Continuous Batching（连续批处理）说的是请求怎样动态加入或离开批次：请求完成后释放位置，新请求可以进入后续批次，不必等一组固定请求全部结束。

## 39.9 Chunk Size 的影响

中心思想：chunk 大小控制单个 Prefill 工作单元有多大。调小它，通常会增加长输入被拆分的次数，也让调度器有更多机会插入其他工作；调大它，分块次数会减少，但一次工作更重，其他请求等待它结束的时间也可能变长。

## 39.10 Chunked Prefill 对 TTFT 的影响

中心思想：TTFT 是从请求进入服务到客户端收到首 token 的时间。长请求的首 token 需要等到模型处理了足够的输入上下文；chunking 不会跳过这段计算。

## 39.11 Chunked Prefill 对 TPOT 的影响

中心思想：TPOT 用来描述生成 token 的平均间隔表现；服务监控中也经常看 ITL 或 token 间隔的分位数。Prefill 如果在 Decode 工作之间以很大的、不可打断的批次运行，可能让活跃请求等待更久。

## 39.12 Chunked Prefill 对吞吐的影响

中心思想：吞吐取决于单位时间完成了多少有用工作，以及系统是否满足服务延迟要求。分块可能让调度器把不同类型的工作更好地混合，也可能增加调度和 KV 读取成本；它既可能提高吞吐，也可能降低吞吐。

## 39.13 Chunked Prefill 的状态机

中心思想：没分块时，初学者通常把请求看作：

## 39.14 Position 和 Attention Mask

中心思想：分块不能让模型把每一段都当作一条从位置 0 开始的新输入。第二段仍是原 prompt 的后续位置；后面的 token 也必须能看到它按因果顺序应当看到的前文状态。

## 39.15 KV Block 写入

中心思想：每段输入处理后，会产生这段输入对应的 KV 状态。运行时需要把状态写入请求可引用的 KV Cache 区域，并让后续段知道哪些前文 KV 已经有效。

## 39.16 Chunk 边界和 Block 边界

中心思想：Chunk 边界是一次执行结束的位置；KV block 边界是缓存管理单位的边界。两者不要求天然相同。

## 39.17 Disaggregated Prefill 是什么

中心思想：Disaggregated Prefill 把 Prefill 和 Decode 分配到不同的实例或资源池。典型请求路径是：

## 39.18 Chunked Prefill vs Disaggregated Prefill

中心思想：最容易记的方法是问两个问题：**一个长输入一次算多少？**这是 chunking；**输入和生成分别在哪运行？**这是 disaggregation。不要把“Prefill 分离”说成“Prefill 一定分块”，也不要把“分块 Prefill”说成“已经做了 P/D 分离”。

## 39.19 三种架构对比

中心思想：先看三种可落地的形态：

## 39.20 Chunked Prefill 和 KV Transfer

中心思想：在同一引擎里，chunk 处理后生成的 KV 通常留在本地 KV Cache 中，供下一段或后续 Decode 使用。若 Prefill 与 Decode 分离，KV 最终还要让 Decode 侧可用。

## 39.21 流水化 Prefill 和 Transfer

中心思想：下面是帮助理解的时间线。它假设系统允许 Prefill 按段产生可传输的 KV，并且 Decode 侧可以提前接收：

## 39.22 Decode 能不能提前开始

中心思想：先把“开始”拆成两件事：

## 39.23 Prefill Chunk 的调度优先级

中心思想：分块让 scheduler 能在 chunk 边界重新选择工作，但 scheduler 需要决定谁先运行。常见策略可以按目标理解：

## 39.24 Fairness：短请求和长请求

中心思想：如果 scheduler 永远优先新短请求，长请求可能被一批又一批新请求挤到后面；如果一旦开始就让长请求跑完整个输入，短请求和活跃 Decode 又可能等得太久。

## 39.25 Backpressure

中心思想：当 Prefill 的速度高于 KV 传输或 Decode 消费速度时，已经算好的 KV 会排队等待。队列持续增长意味着系统正在积累未完成工作，显存或主存空间也可能被这些状态占用。

## 39.26 Chunked Prefill 的 Metadata

中心思想：要在多个调度轮次中继续同一个 Prefill，运行时需要能找回请求的进度和上下文。概念上要管理：

## 39.27 Chunked Prefill 的失败处理

中心思想：分块会带来中途失败的可能：一个 chunk 失败、worker 重启、KV 写入失败、传输失败、请求被取消，或目标 Decode 实例失联。

## 39.28 Chunked Prefill 和 Prefix Cache

中心思想：Prefix Cache 命中后，系统可以复用此前算出的前缀状态，只对未命中的后缀继续 Prefill。若请求的输入很长，后缀仍然可能需要分块。

## 39.29 Chunked Prefill 和 Speculative Decoding

中心思想：这两个名字都有“把工作拆小或提前做”的直觉，但作用阶段不同：

## 39.30 Chunked Prefill 和 Pipeline Parallel

中心思想：Pipeline Parallel 把模型层分布到多个 stage；Chunked Prefill 把输入 token 序列拆成多次工作。这是两个不同维度的切分，可以单独使用，也可以组合。

## 39.31 实现 Chunked Prefill 的简化伪代码

中心思想：下面用伪代码说明 scheduler 需要做的判断。它不是 vLLM、SGLang 或其他框架的真实实现，也没有规定线程、内核或 KV 分配 API：

## 39.32 常见实现坑

中心思想：排查时先用请求轨迹把一条请求串起来：到达、排队、每个 chunk 开始和结束、KV 写入、传输、Decode 就绪、首 token、取消或完成。时间线上通常比单看某个总耗时更容易发现卡点。

## 39.33 什么时候应该使用 Chunked Prefill

中心思想：值得评估分块的典型信号是：真实流量中长输入和短请求并存；Decode token 间隔在长 Prefill 到达时出现尖峰；或者 batch 的单轮工作量过大，导致排队和尾延迟不稳定。

## 39.34 如何调参

中心思想：把调参做成可复现的小实验：

## 39.35 面试官会怎么问

中心思想：**问：Chunked Prefill 解决什么问题？**

## 39.36 标准回答模板

中心思想：面试中可以这样回答：

## 39.37 小练习

中心思想：**练习一：画执行轨迹**

## 39.38 本章总结

中心思想：Chunked Prefill 把长输入处理拆成多个调度工作单元。它让调度器有机会在段与段之间重新安排任务，但不保证每种延迟或吞吐指标自动改善。

## 39.39 研究证据记录

中心思想：本章来源版本、证据边界和未验证项见研究记录。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
