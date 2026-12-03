# 第 25 章 vLLM 性能瓶颈、参数调优和工程坑

## 中心思想与范围

本章以请求生命周期和用户侧指标组织 vLLM-like 引擎调优，从 TTFT、TPOT、吞吐、显存、batch/token budget、并行和量化逐项定位瓶颈，要求先建立测量基线和 workload 条件再取舍参数。

## 结构与知识范围

### 25.0 本讲范围与资料

本节界定本章的学习范围与责任边界：以请求生命周期和用户侧指标组织 vLLM-like 引擎调优，从 TTFT、TPOT、吞吐、显存、batch/token budget、并行和量化逐项定位瓶颈，要求先建立测量基线和 workload 条件再取舍参数。

### 25.1 本章目标

本节列出本章的可检验目标，涵盖：vLLM-like 服务性能问题应该按哪些指标拆解；TTFT 高、TPOT 高、吞吐低、显存 OOM 分别怎么排查；max_num_batched_tokens、max_num_seqs、gpu_memory_utilization、max_model_len 分别影响什么；chunked prefill、prefix cache、preemption、TP/PP/DP 分别如何参与调优；为什么 GPU 利用率低不一定是模型 kernel 慢。

### 25.2 调优前先拒绝一个误区

这不是工程调优，而是碰运气 需要关注：当前瓶颈在哪里？；调这个参数会改善哪个指标？；会牺牲哪个指标？；对 p95/p99 是否有副作用？。

### 25.3 指标总览：不要只看 QPS

如果只有平均 QPS 和平均 latency，你几乎无法判断真正瓶颈。

### 25.4 把请求生命周期拆开

TTFT 主要由这些部分组成

### 25.5 TTFT 高怎么排查

注意：提高 `max_num_batched_tokens` 可能改善 TTFT，但也可能让 decode TPOT 抖动，所以必须同时看 streaming 体验。

### 25.6 TPOT 高怎么排查

TPOT 高表示后续 token 输出慢，用户看到“打字很慢”。

### 25.7 吞吐低怎么排查

本节围绕“吞吐低怎么排查”梳理：GPU utilization 低；output tokens/s 低；QPS 上不去；waiting queue 很短但 GPU 不满。

### 25.8 显存 OOM 怎么排查

不要只看 `nvidia-smi`。vLLM 可能预分配 KV cache pool，显存不回落不一定是泄漏；要看 free blocks、used blocks、allocation failures 和 active requests。

### 25.9 preemption 频繁意味着什么

vLLM 优化文档中提到，当 KV cache 空间不足以处理所有 batched requests 时，系统可能 preempt 某些请求，后续 recompute。

### 25.10 `max_num_batched_tokens` 怎么调

`max_num_batched_tokens` 控制每个 engine step 最多处理多少 tokens。

### 25.11 `max_num_seqs` 怎么调

`max_num_seqs` 控制同时参与调度的最大 sequence 数。

### 25.12 `gpu_memory_utilization` 怎么调

`gpu_memory_utilization` 控制 vLLM 可使用 GPU 显存的比例，通常影响 KV cache 预留空间。

### 25.13 `max_model_len` 和上下文预算

`max_model_len` 决定模型允许的最大上下文长度，也会影响 memory profiling 和容量估算。

### 25.14 Chunked prefill 怎么看

Chunked prefill 把长 prompt prefill 拆成多个小块，和 decode 混合调度。

### 25.15 Prefix cache 怎么调

Prefix cache 的目标是减少重复前缀 prefill。

### 25.16 并行策略怎么参与调优

本节围绕“并行策略怎么参与调优”梳理解决单卡放不下和权重显存压力、可给 KV cache 腾空间、但增加通信，可能伤害 TPOT等关键内容，说明其在请求执行或资源管理中的作用。

### 25.17 CPU 瓶颈和 NUMA 问题

vLLM V1 多进程架构下，至少有 API server、engine core 和每个 GPU worker 需要 CPU。

### 25.18 Streaming 和输出链路坑

如果 model token time 正常但 client receive time 抖动，继续优化 model runner 没意义。

### 25.19 多模态 serving 的特殊调优

本节围绕“多模态 serving 的特殊调优”梳理：media loading CPU；processor cache；encoder cache；vision/audio encoder activation。

### 25.20 量化不是只看显存

量化可以降低权重显存，但不一定提升速度 需要关注：kernel 不一定更快；dequant 开销可能抵消收益；小 batch 下通信或调度仍是瓶颈；KV Cache 没有同步变小。

### 25.21 调优实验应该怎么做

压测流量必须覆盖真实长度分布：短 prompt、长 prompt、短输出、长输出、RAG、多轮对话、峰值并发。

### 25.22 常见线上事故和处理

处理：先看 queue、route、API server CPU、input length、prefix cache hit、RAG 前置耗时。不要先换 kernel。

### 25.23 上线调优的安全策略

调优可能改善平均吞吐，但伤害尾延迟或质量。生产系统要以 SLA 和成本综合判断。

### 25.24 面试官会怎么问

回答要点：拆 queue、tokenizer、prefill、prefix cache、KV block admission、前置 RAG/tool 链路。看 input length、prefill tokens/s、waiting queue 和 cache hit length。

### 25.25 标准回答模板

本节梳理“你会如何调优 vLLM serving”的回答范围，聚焦以请求生命周期和用户侧指标组织 vLLM-like 引擎调优，从 TTFT、TPOT、吞吐、显存、batch/token budget、并行和量化逐项定位瓶颈，要求先建立测量基线和 workload 条件再取舍参数。

### 25.26 小练习

本节围绕“vLLM 性能瓶颈、参数调优和工程坑”安排调度或系统设计、对比分析、机制解释等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 25.27 本章总结

TTFT 主要受 queue、tokenizer、prefill、prefix cache 和前置链路影响；TPOT 主要受 decode step、KV cache 读取、通信、调度和 streaming 链路影响；吞吐受 batch 填充、token budget、GPU/CPU 协同和并行策略影响；显存则由权重、KV cache、CUDA graph、workspace、prefix cache 和多模态缓存共同决定。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-vllm-scheduler-kv-evidence-2026-12-02.md)。
