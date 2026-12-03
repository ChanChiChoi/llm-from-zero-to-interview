# 第 59 章 线上容量规划、成本估算、SLO 设计和故障演练

## 中心思想与范围

本章把线上 serving 容量规划连接到 token workload、prefill/decode 资源画像、benchmark、KV 显存、安全余量、N+1、成本和 SLO，通过故障场景检验估算，并明确假设与不确定性。

## 结构与知识范围

### 59.0 本讲范围与资料

本节界定本章的学习范围与责任边界：把线上 serving 容量规划连接到 token workload、prefill/decode 资源画像、benchmark、KV 显存、安全余量、N+1、成本和 SLO，通过故障场景检验估算，并明确假设与不确定性。

### 59.1 本章目标

本节列出本章的可检验目标，涵盖：LLM serving 容量为什么不能只看 QPS；request QPS、input token/s、output token/s 的区别；TTFT、TPOT、E2E latency 和吞吐之间的关系；如何用 benchmark 结果估算线上 GPU 数量；为什么上下文长度分布会显著影响容量。

### 59.2 为什么不能只看 QPS

但对 GPU、KV cache、scheduler、网络和队列的压力完全不同。

### 59.3 容量规划的核心单位

因此容量规划的基本单位不是 request，而是 token。

### 59.4 Prefill 和 Decode 的容量不同

prefill 和 decode 的资源画像不同 需要关注：并行度高；对算力敏感；输入越长，单次计算越重；影响 TTFT。

### 59.5 从 Benchmark 到容量估算

容量估算必须建立在 benchmark 上 需要关注：模型；GPU 型号；tensor parallel size；dtype。

### 59.6 安全余量

常见做法是只把单 worker 稳定容量的 60% 到 80% 作为规划容量。

### 59.7 N+1 和故障容量

如果集群有 8 个 worker，每个 worker 承载 12.5% 流量。

### 59.8 上下文长度分布

如果业务同时有短问答和长文档总结，不要把它们混在一个平均数里。

### 59.9 Workload 分层

如果都进入同一个 worker pool，长文档总结可能拖慢客服短问答。

### 59.10 KV Cache 容量估算

这只是示意，真实模型还要考虑 tensor parallel、GQA/MQA、block size、对齐、碎片和实现细节。

### 59.11 并发上限不是 QPS 上限

decode 阶段请求会持续停留在系统里 需要关注：waiting requests；running requests；active sequences；active tokens。

### 59.12 Admission Control

容量规划不只是买更多 GPU 需要关注：所有请求延迟变差；KV cache 被打满；preemption 频繁发生；worker OOM。

### 59.13 成本估算的基本模型

线上系统必须为峰值、故障和发布留空间，这些都会转化为空闲成本。

### 59.14 Token 成本

业务通常更关心每 1000 token 或每 100 万 token 的成本。

### 59.15 成本归因

面试中要强调：token 计费简单，但不一定等于资源成本。

### 59.16 SLO、SLA 和 SLI

工程上通常先建立 SLI，再设 SLO，最后才谨慎承诺 SLA。

### 59.17 LLM Serving 的关键 SLI

对 streaming 接口来说，TTFT 和 TPOT 比单纯 E2E latency 更重要。

### 59.18 SLO 示例

本节用不同 token 范围的 workload 展示如何把可用性、TTFT、TPOT 和超时率写成可测 SLO，并把承诺限定在对应流量条件和统计窗口。

### 59.19 Error Budget

如果一个月内已经消耗了 30 分钟，发布策略就应该变保守。

### 59.20 告警设计

LLM serving 退化经常先表现为延迟和容量压力。

### 59.21 Dashboard 应该展示什么

本节围绕“Dashboard 应该展示什么”梳理：RPS；input tokens/s；output tokens/s；TTFT P50/P95/P99。

### 59.22 压测策略

上线前压测不能只发固定 prompt 需要关注：短输入短输出；短输入长输出；长输入短输出；长输入长输出。

### 59.23 线上容量预测流程

本节围绕“线上容量预测流程”梳理：收集历史流量；按模型、租户和 workload 切分；统计 RPS、input tokens/s、output tokens/s；统计输入和输出长度分布。

### 59.24 自动扩缩容的难点

普通服务可以根据 CPU 或 QPS 自动扩缩容 需要关注：GPU 资源稀缺；worker cold start 很慢；模型权重下载慢；warmup 需要时间。

### 59.25 降级策略

当容量不足时，可以考虑降级 需要关注：降低低优先级租户配额；拒绝超长上下文请求；降低 max_tokens 上限；关闭部分非关键模型。

### 59.26 故障演练为什么重要

LLM serving 的故障演练尤其重要，因为很多问题只在 GPU 和长连接场景下暴露。

### 59.27 常见故障演练场景

本节围绕“常见故障演练场景”梳理：单 worker 进程退出；单 GPU OOM；多卡 worker 某个 rank hang；NCCL 初始化失败。

### 59.28 Runbook

runbook 是故障处理手册 需要关注：故障现象；可能原因；影响判断；查询 dashboard 链接。

### 59.29 发布和容量的关系

第 58 章讲滚动升级时提到，新 worker 要先 ready，老 worker 要 drain。

### 59.30 常见错误

错误二：用 benchmark 极限吞吐直接算 GPU 数。

### 59.31 面试高频问题

回答要点：因为不同请求的输入长度、输出长度和上下文长度差异很大，同样是 1 个请求，prefill、decode 和 KV cache 成本可能差几个数量级。应该同时看 request QPS、input token/s、output token/s、输入输出长度分布、并发数、KV cache 占用、TTFT 和 TPOT。

### 59.32 标准回答模板

本节梳理“你会如何做一个 LLM serving 集群的容量规划和稳定性设计”的回答范围，聚焦把线上 serving 容量规划连接到 token workload、prefill/decode 资源画像、benchmark、KV 显存、安全余量、N+1、成本和 SLO，通过故障场景检验估算，并明确假设与不确定性。

### 59.33 小练习

本节围绕“线上容量规划、成本估算、SLO 设计和故障演练”安排负载与指标实验、对比分析、教学实现等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 59.34 本章总结

真正重要的是 request QPS、input token/s、output token/s、输入输出长度分布、并发请求数和 KV cache 占用。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-distributed-engine-upgrade-evidence-2026-12-02.md)。
