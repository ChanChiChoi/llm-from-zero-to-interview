# 第 15 章：压测 TTFT、TPOT、吞吐和显存 章节大纲

## 本章中心思想

前面几章已经把 MiniEngine 接到了请求队列、token streaming 和 HTTP API。本章不再增加一个模型算法，而是回答上线前绕不开的问题：用户等首段文字要多久？

## 小节中心思想与知识范围

## 15.0 本讲范围与资料

中心思想：本章沿用第十二章 `RequestState` 的 engine 时间点和第十三、十四章的 streaming / HTTP 路径。我们会区分服务内部的 engine TTFT 与压测客户端实测 TTFT，分开统计 request throughput、output token throughput、TPOT 和客户端事件间隔，并通过 PyTorch allocator 指标与…

## 15.1 压测要回答什么问题

中心思想：假设一个同事说：“接口可以用了，平均每秒 20 个请求。”这还不足以判断服务能否满足业务。你还要问：这些请求的 prompt 多长？平均生成多少 token？客户端是否开 stream？

## 15.2 指标定义回顾

中心思想：先用一个请求的时间线说清楚测量点：

## 15.3 在 RequestState 中记录时间

中心思想：第十二章已经给 `RequestState` 加了 `arrival_at`、`prefill_started_at`、`first_token_at` 和 `finished_at`。

## 15.4 在 engine 中埋点

中心思想：同一个请求在 engine 侧按下面的时机记录：

## 15.5 统计分位数

中心思想：平均值会把一组不同体验的请求压在一起。比如大多数请求很快，少数超长 prompt 在队列里等很久，平均值可能看起来尚可，但用户仍会遇到明显卡顿。

## 15.6 统计 tokens/s

中心思想：QPS 回答“每秒结束多少个请求”；output tokens/s 回答“这段时间总共生成多少 token”。二者不能互相代替。若一个系统每秒完成 10 个短回复，另一个每秒完成 5 个长回复，QPS 高低不能单独说明哪个生成能力更强。

## 15.7 统计 queue 和 active requests

中心思想：请求在队列里等也会拉高 TTFT。第十二章的 MiniEngine 可以观察 `waiting_queue`、`inflight` 和 `decode_groups`，并按 RequestState 的状态统计 WAITING 与 RUNNING 请求。

## 15.8 显存观测

中心思想：PyTorch 的 CUDA allocator 提供几种不同角度的数字：

## 15.9 KV Cache 显存的直觉压测

中心思想：先从一个 token 的 cache 看起。标准 attention 每层会为每个 KV head 保存一份 key 向量和一份 value 向量；序列里每多一个需要保留的位置，就会多保存这些向量。

## 15.10 Workload 设计

中心思想：Benchmark workload 是性能结论的一部分。只给请求数和并发数，没说明 prompt/output 长度和 stream 行为，别人无法复现，也无法判断负载是否像目标业务。

## 15.11 到达模式

中心思想：两种常见压测方式会给系统带来不同压力。

## 15.12 一个最小压测脚本思路

中心思想：下面用流式客户端说明三个容易混淆的时间点。`client.stream_generate()` 是适配器接口，假设它把第十四章 SSE 解析成 `delta`、`finish` 等事件；本段是静态示意，不是绑定某个 HTTP SDK 的可运行脚本。

## 15.13 如何分析压测结果

中心思想：先对照同一请求的细分时间和同一时间段的系统状态，再提出下一项验证。下面是常用的排查起点：

## 15.14 最小框架的预期瓶颈

中心思想：这几章实现的是用来学习状态流转的 MiniEngine，不具备完整生产 benchmark 的能力。对照代码结构，可以预期有这些限制：

## 15.15 报告模板

中心思想：一次可以复查的报告至少包含：

## 15.16 常见误区

中心思想：**误区一：只看 QPS。** LLM 请求长度差异大，QPS 不反映 token 工作量。还要报告输入/输出 token 分布和 output tokens/s。

## 15.17 面试追问

中心思想：**问：为什么 LLM serving 不能只报 QPS？**

## 15.18 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 15.19 本章小结

中心思想：压测要把请求生命周期拆开看：engine 内部的队列和首 token 时间帮助定位服务阶段，客户端 TTFT 和 E2E latency 表示用户实际等待，TPOT 和 ITL 需要按各自样本粒度解释，output tokens/s 则要和 workload 与 benchmark duration 一起报告。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
