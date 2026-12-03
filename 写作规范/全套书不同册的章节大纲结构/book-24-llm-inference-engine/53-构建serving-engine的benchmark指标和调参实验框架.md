# 第 53 章 构建 serving engine 的 benchmark、指标和调参实验框架

## 中心思想与范围

本章构建 serving engine 的 benchmark 与调参实验闭环，从固定 workload、请求级/engine 级指标、分位数与 trace 到报告模板组织测量，要求性能主张绑定模型、硬件、版本、负载和统计口径。

## 结构与知识范围

### 53.0 本讲范围与资料

本节界定本章的学习范围与责任边界：构建 serving engine 的 benchmark 与调参实验闭环，从固定 workload、请求级/engine 级指标、分位数与 trace 到报告模板组织测量，要求性能主张绑定模型、硬件、版本、负载和统计口径。

### 53.1 本章目标

本节列出本章的可检验目标，涵盖：serving engine benchmark 要测哪些指标；TTFT、TPOT、E2E latency、throughput 分别代表什么；为什么平均值经常误导 serving 系统优化；如何设计短请求、长请求、共享 prefix、长短混合和 KV 压力场景；如何给 scheduler、KV cache、prefix cache 和 preemption 增加指标。

### 53.2 为什么 benchmark 是 serving engine 的核心模块

很多人写推理框架时，会先关注 kernel、attention、KV cache 和 scheduler。

### 53.3 四个最基础的用户侧指标

本节分别定义 TTFT、TPOT、E2E latency 和 throughput 的测量边界，说明它们描述的用户体验不同，性能报告需要连同分位数一起呈现。

#### 53.3.1 TTFT

用户通常可以接受模型慢慢输出，但很难接受很久没有任何响应。

#### 53.3.2 TPOT

TPOT 是 time per output token。

#### 53.3.3 E2E latency

E2E latency 是 end-to-end latency。

#### 53.3.4 Throughput

serving engine 里最常见的是 output tokens/s 和 total tokens/s。

### 53.4 平均值为什么危险

但那个 60s 的请求可能已经超时、取消或导致用户流失。

### 53.5 engine 内部指标

一个教学版 mini engine 至少应该记录以下内部指标。

#### 53.5.1 scheduler 指标

本节用调度耗时、等待与运行队列、每轮准入请求和 token 数观察调度压力，并将队列积压与具体请求 trace 对照。

#### 53.5.2 KV cache 指标

本节用总量、空闲量、占用量、分配失败、eviction 和碎片估算定位 KV pool 压力，并区分 active blocks 与 cached blocks 对容量的影响。

#### 53.5.3 prefix cache 指标

本节同时观察 prefix 查找命中、复用 token 和 block、缓存淘汰与活动引用，判断命中是否真正减少 prefill 工作。

#### 53.5.4 preemption 指标

本节统计 recompute、swap、重复抢占和受影响请求，衡量 KV 压力引发的额外计算、搬运及尾延迟风险。

### 53.6 请求级 trace

如果没有 trace，只看最终 latency 很难定位根因。

### 53.7 engine step 级 trace

除了请求级 trace，还应该记录每轮 engine step 的调度结果。

### 53.8 最小指标收集器

可以先写一个内存版 metrics collector。

### 53.9 benchmark workload 设计

benchmark 最大的坑是 workload 不真实。

#### 53.9.1 短请求 baseline

如果短请求 baseline 都不稳定，先不要急着测复杂场景。

#### 53.9.2 长 prompt 场景

长 prompt 用于测试 prefill、chunked prefill 和 KV block 分配。

#### 53.9.3 共享 prefix 场景

共享 prefix 用于测试 prefix cache。

#### 53.9.4 长短混合场景

本节用短请求和长上下文请求混合压测 scheduler 公平性，观察短请求 TTFT、长请求饥饿、chunked prefill 效果及尾延迟。

#### 53.9.5 KV 压力场景

KV 压力场景用于测试 eviction 和 preemption。

### 53.10 workload 生成器

这里用 `expovariate(qps)` 模拟泊松到达。

### 53.11 open-loop 和 closed-loop 压测

本节对比 closed-loop 按完成情况发起后续请求与 open-loop 按预设到达率持续施压，说明两种负载模型暴露的吞吐和排队问题。

#### 53.11.1 closed-loop

closed-loop 简单，适合测系统在固定并发下的稳定吞吐。

#### 53.11.2 open-loop

如果系统处理不过来，waiting queue 会堆积，TTFT 和 E2E 会上升。

### 53.12 参数扫描

本节要求参数扫描固定代码 revision、模型、GPU、workload 和测量口径，使不同参数组合的结果可复现、可比较。
### 53.13 如何比较两次实验

本节比较 baseline 与 candidate 的实验条件、分位数和失败请求，定位性能变化来自实现、负载还是统计波动。
### 53.14 常见调参方向

本节把 TTFT 偏高、TPOT 抖动、吞吐不足和 preemption 过多映射到 trace 诊断与候选调参项，要求先识别瓶颈再改参数。

#### 53.14.1 TTFT 太高

本节把 TTFT 高定位到排队、tokenization、prefill chunk、准入上限和 prefix cache 等路径，并结合 trace 选择调参方向。

#### 53.14.2 TPOT 抖动大

本节从 decode 调度、prefill 抢占、batch 波动、KV 访问和 swap/preemption 解释 TPOT 抖动，并检查每轮 engine step trace。

#### 53.14.3 吞吐低

本节沿 batch 与 token budget、CPU 调度/tokenization、GPU 等待和 prefix cache 实际复用量排查吞吐瓶颈。

#### 53.14.4 preemption 过多

本节从 KV blocks 不足、过高并发、长上下文和缓存占用定位反复抢占，再评估 admission control、序列上限和 eviction 策略。

### 53.15 benchmark 报告模板

本节规定 benchmark 报告应记录 workload、模型与硬件版本、请求级和 engine 级指标、统计分位数、trace 以及调参结论。
### 53.16 最容易犯的 benchmark 错误

错误九：没有区分输入 tokens/s 和输出 tokens/s。

### 53.17 面试高频问题

回答要点：用户侧看 TTFT、TPOT、E2E latency、request success rate、output tokens/s 和 total tokens/s，并且要看 p50/p90/p99。系统侧看 waiting/running queue、scheduled tokens、KV free/used/cached blocks、prefix cache hit tokens、evictions、preemptions 和 allocation failures。

### 53.18 标准回答模板

本节梳理“你会怎么做 LLM serving benchmark 和调优”的回答范围，聚焦构建 serving engine 的 benchmark 与调参实验闭环，从固定 workload、请求级/engine 级指标、分位数与 trace 到报告模板组织测量，要求性能主张绑定模型、硬件、版本、负载和统计口径。

### 53.19 小练习

本节围绕“构建 serving engine 的 benchmark、指标和调参实验框架”安排教学实现、负载与指标实验等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 53.20 本章总结

一个可靠的 benchmark 框架至少要包含用户侧指标、系统侧指标、请求级 trace、engine step trace、可重复 workload、参数扫描和实验报告。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-distributed-engine-upgrade-evidence-2026-12-02.md)。
