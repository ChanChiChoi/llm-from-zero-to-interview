# 第 52 章 把调度、KV cache、prefix cache 和 preemption 串起来

## 中心思想与范围

本章把 continuous batching、paged KV、prefix cache、chunked prefill 与 preemption 连接成统一 engine step，追踪调度前预算、请求状态变化和 block 生命周期，检验各模块接口与提交/清理边界。

## 结构与知识范围

### 52.0 本讲范围与资料

本章聚焦教学版 vLLM-like engine step 如何把 continuous batching、paged KV cache、prefix cache、chunked prefill 和 preemption 串成一个统一调度循环。

### 52.1 本章目标

本节列出本章的可检验目标，涵盖：一个 vLLM-like engine step 里 scheduler 大致做哪些事；waiting、running、preempted、finished 请求如何流转；prefix cache lookup 应该发生在什么时候；KV block 预算应该在调度前还是调度后计算；decode、prefill、chunked prefill 的优先级如何取舍。

### 52.2 先看完整循环

但复杂度都藏在 `scheduler.schedule()` 和 `output_processor.process()` 里。

### 52.3 request 队列

`running` 是当前持有 GPU KV、可以继续 prefill 或 decode 的请求。

### 52.4 request 的最小状态

只要 `num_computed_tokens` 维护错，后面 positions、slot mapping、attention metadata 都会错。

### 52.5 scheduler 每轮要做的事

工程上最容易 debug 的方式是让 `schedule()` 返回一个明确的 plan。

### 52.6 decode 优先还是 prefill 优先

如果已经在 streaming 的请求长时间拿不到 decode step，用户会看到输出卡顿。

### 52.7 token budget 和 block budget

例如 decode 一轮只处理 1 个 token，但如果这个 token 正好跨过 block 边界，就需要新分配一个 block。

### 52.8 prefix cache lookup 的时机

如果 request 被 recompute preempt，释放了 active refs 后，可以把 `prefix_lookup_done` 重置，让它恢复时重新查一次 prefix cache。

### 52.9 prefill chunk 怎么选

对 waiting 请求，scheduler 不一定一次 prefill 完。

### 52.10 running 请求何时 decode

decode step 的输入是上一 token 或最后一个 prompt token，但执行后生成的是新 token 的 logits。

### 52.11 KV block 分配的统一入口

不要让 BatchBuilder、ModelRunner、OutputProcessor 到处直接分配 block。

### 52.12 memory pressure 处理顺序

当 block budget 不够时，推荐顺序是 需要关注：缩小本轮 prefill chunk；暂缓接纳部分 waiting 请求；淘汰无 active refs 的 prefix cache blocks；preempt 低优先级 running 请求。

### 52.13 schedule plan 的数据结构

BatchBuilder 必须从 `start` 开始构造 input ids、positions 和 slot mapping。

### 52.14 BatchBuilder 做什么

BatchBuilder 把 plan 转成模型执行需要的 batch。

### 52.15 OutputProcessor 做什么

模型执行后，OutputProcessor 要更新系统状态。

### 52.16 一个完整 schedule 伪代码

把前面拼起来，可以得到一个教学版 scheduler。

### 52.17 commit plan 为什么重要

commit 成功后，BatchBuilder 才能安全读取 block table。

### 52.18 失败要能回滚

比如 cached blocks 的 ref count、并发修改、异步 abort 都可能改变实际 free blocks。

### 52.19 状态不变量

复杂 scheduler 必须有 invariants。

### 52.20 可观测性：每轮调度日志

建议每轮 scheduler 输出一条 debug 级别结构化日志。

### 52.21 指标分层

本节围绕“指标分层”梳理：QPS；TTFT p50/p99；TPOT p50/p99；E2E latency p50/p99。

### 52.22 压测场景一：稳定短请求

这个场景是 baseline 需要关注：waiting queue 稳定；preemption 为 0；prefix cache hit ratio 接近 0；free blocks 在稳定区间波动。

### 52.23 压测场景二：共享 system prompt

如果 TTFT 没下降，检查 prefix cache lookup、ref count、suffix prefill start position。

### 52.24 压测场景三：长上下文混合短请求

这个场景最能验证完整 scheduler 的工程质量 需要关注：chunked prefill 生效；短请求 TTFT 不被长请求完全拖垮；prefill tokens 和 decode tokens 在每轮都有合理比例；free blocks 下降但不频繁归零。

### 52.25 压测场景四：故意打爆 KV

预期不是“永远不 preempt” 需要关注：allocation failures 不导致 engine crash；先出现 chunk 缩小或 waiting 增长；然后出现 cache eviction；最后才出现 preemption。

### 52.26 常见 bug

bug 一：prefix cache lookup 每轮重复执行。

### 52.27 面试高频问题

回答要点：每轮在 iteration boundary 上重新选择 batch。它会处理 waiting/running 请求，做 prefix cache lookup，优先安排 running decode，再用剩余 token budget 安排 prefill chunk，同时检查 KV block budget。

### 52.28 标准回答模板

本节梳理“你怎么设计一个 vLLM-like scheduler 主循环”的回答范围，聚焦把 continuous batching、paged KV、prefix cache、chunked prefill 与 preemption 连接成统一 engine step，追踪调度前预算、请求状态变化和 block 生命周期，检验各模块接口与提交/清理边界。

### 52.29 小练习

本节围绕“把调度、KV cache、prefix cache 和 preemption 串起来”安排教学实现、负载与指标实验等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 52.30 本章总结

真正的难点不是某个单点算法，而是状态一致性：队列状态、`num_computed_tokens`、block table、ref count、positions、slot mapping、cache entry 和 metrics 必须一起正确。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-distributed-engine-upgrade-evidence-2026-12-02.md)。
