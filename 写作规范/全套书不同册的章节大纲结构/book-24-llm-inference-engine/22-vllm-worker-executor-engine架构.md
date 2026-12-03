# 第 22 章 vLLM worker、executor 和 engine 架构

## 中心思想与范围

本章解释 vLLM-like engine 中 API/server、engine core、executor、worker 与 model runner 的职责衔接，追踪请求、调度命令和模型结果如何跨进程/组件流动，并把教学抽象与版本实现区分开。

## 结构与知识范围

### 22.0 本讲范围与资料

本章讨论 vLLM-like worker / executor / engine 架构的教学抽象，不绑定某个 vLLM 版本的真实源码类名、RPC / ZMQ / Ray / multiprocessing 实现、CUDA graph 内部格式、真实 attention backend、分布式通信库细节、NCCL 参数、OpenAI server 参数全集或具体 GPU 型号。

### 22.1 本章目标

本节列出本章的可检验目标，涵盖：API server、LLMEngine、engine core、executor、worker、model runner、model 的职责边界；为什么 vLLM-like 系统通常采用多进程架构；scheduler output 如何变成 GPU worker 上的模型执行；worker 为什么通常是一进程控制一张 GPU；model runner 在输入准备、KV cache、CUDA graph、attention backend 中扮演什么角色。

### 22.2 先看整体进程图

如果是多 GPU，executor 和 worker 层就变得非常重要，因为 engine core 不能自己直接在每张 GPU 上做所有事情，它需要一个执行抽象来协调多个 worker。

### 22.3 各模块职责一句话版

API server：接收 HTTP/OpenAI-compatible 请求，做输入处理、tokenization、多模态数据加载和 streaming 返回。

### 22.4 为什么要拆成这些层

输入处理、HTTP、tokenization、scheduler、output processor 很多是 CPU 工作；模型 forward 是 GPU 工作。

### 22.5 Engine Core：调度中枢

真实系统还会加入 metrics、profiling、sleep/wakeup、multi-modal cache、structured output、speculative decoding、distributed execution 等能力。

### 22.6 Executor：执行派发层

在 tensor parallel 场景中，所有 TP workers 可能必须共同执行同一个 forward，每个 worker 持有一部分权重，过程中需要 collective communication。

### 22.7 Worker：一张 GPU 的控制者

vLLM 架构文档中，worker 通常是运行模型推理的进程，并且常见实践是一进程控制一个 accelerator device。

### 22.8 Model Runner：worker 内部的执行大脑

worker 控制设备，但真正把 request batch 变成模型 forward 的，通常是 model runner。

### 22.9 Model Runner 为什么复杂

Prefill 一次处理多个 prompt tokens，decode 通常每个 sequence 处理一个 token。二者 attention metadata、KV 写入位置和 kernel 选择可能不同。

### 22.10 从 Scheduler Output 到 Worker Input

多 worker dispatch 还需单独确认三件事：worker rank、local rank 与 device 映射符合本次并行配置；同一执行组中的 worker 收到一致的 step 和输入版本；各 rank 输出按当前并行策略完成同步或聚合。发生缺失 rank 或输出不能合并时，应将执行组标记为失败或不可用，不能把局部结果当作完整响应。

### 22.11 多 GPU 下的执行方式

同一层的权重被切到多张 GPU 上，每张 GPU 算一部分矩阵乘，之后通过 all-reduce 或 all-gather 合并。

### 22.12 Engine Core 与 Worker 的通信内容

最终 detokenize、stop string、streaming response 仍然通常在 output processor 或前端路径完成。

### 22.13 为什么 API Server 不直接控制 GPU

原因是 API server 处理的是外部协议，而 GPU worker 处理的是模型执行，两者中间必须有 scheduler 和 engine core。

### 22.14 CPU 资源为什么也重要

vLLM 优化文档强调，V1 多进程架构会让 API server、engine core 和每个 GPU worker 都需要 CPU 资源。

### 22.15 CUDA context、初始化和 warmup

模型越大，权重加载越慢；并行度越高，分布式初始化越复杂；CUDA graph 或 compile 优化越 aggressive，启动时间也可能越长。

### 22.16 故障路径：worker 挂了怎么办

多 worker 并行时，一个 worker 挂掉通常会影响整个 parallel group。比如 TP=4 的一个 rank 挂了，这个模型 replica 基本不能继续正常执行。

### 22.17 和前几章的关系

第 21 章：Memory management 说明显存、prefix cache、preemption、offload 如何影响调度。

### 22.18 常见工程坑

Executor 负责执行派发，不应该决定业务调度策略。调度策略应该在 scheduler/engine core 中。

### 22.19 面试官会怎么问

回答要点：engine core 负责调度、请求状态和 KV cache 管理；executor 负责把执行计划派发给 worker 并收集结果；worker 绑定 GPU，持有 model runner 和模型，执行 forward。

### 22.20 标准回答模板

本节梳理“请讲一下 vLLM 的 worker、executor 和 engine 架构”的回答范围，聚焦解释 vLLM-like engine 中 API/server、engine core、executor、worker 与 model runner 的职责衔接，追踪请求、调度命令和模型结果如何跨进程/组件流动，并把教学抽象与版本实现区分开。

### 22.21 小练习

本节围绕“vLLM worker、executor 和 engine 架构”安排核心逻辑伪代码、机制解释等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 22.22 本章总结

Engine core 负责调度和状态，executor 负责执行派发，worker 负责设备和模型执行，model runner 负责把调度结果转换成模型 forward 所需的 tensors 和 metadata。API server 和 output processor 则处理外部协议、输入输出和 streaming。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-vllm-scheduler-kv-evidence-2026-12-02.md)。
