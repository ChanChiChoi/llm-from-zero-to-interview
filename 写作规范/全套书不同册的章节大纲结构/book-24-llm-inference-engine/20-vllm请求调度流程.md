# 第 20 章 vLLM 请求调度流程

## 中心思想与范围

本章沿请求从进入 vLLM-like engine 到完成的路径，拆解 admission、waiting/running 状态、prefill/decode 选择、KV block 分配、输出与释放，说明调度步骤及其与具体版本源码的边界。

## 结构与知识范围

### 20.0 本讲范围与资料

本章讨论 vLLM-like 请求调度流程的教学抽象，不绑定某个 vLLM 版本的真实类名、进程拓扑、ZMQ 通信细节、CUDA graph、scheduler 源码、model runner 内部张量格式、OpenAI server 参数全集、LoRA、多模态、speculative decoding、structured output 或分布式 data parallel / tensor parallel 实现。

### 20.1 本章目标

本节列出本章的可检验目标，涵盖：vLLM-like 系统中 API server、LLMEngine、engine core、scheduler、worker、model runner、output processor 各自负责什么；一个请求从 HTTP 请求到 first token 再到 finished 的完整路径；waiting、running、scheduled、finished、aborted 等状态如何变化；scheduler 每一轮如何结合 token budget、KV block budget 和请求状态做选择；为什么输出处理和请求终止也会影响调度。

### 20.2 先建立模块图

API server 负责接入请求、校验参数、组织 OpenAI-compatible API、处理 streaming 连接。

### 20.3 请求进入系统：从原始输入到 Engine Request

Chat messages 需要根据 chat template 转成模型实际看到的文本或 token 序列。

### 20.4 请求进入 waiting queue

GPU 执行是 engine step 驱动的，需要按 token budget、KV block budget、优先级和并发限制来选择。

### 20.5 Engine Core 的主循环

vLLM 架构文档中，engine core 是运行 scheduler、管理 KV cache、协调 GPU workers 的核心进程或核心组件。

### 20.6 Scheduler 的输入

这里的 `max_num_batched_tokens` 控制计算规模，`max_num_seqs` 控制本轮 sequence 数，block manager 控制 KV Cache 安全。

### 20.7 Scheduler 的输出

如果只输出“请求列表”，model runner 不知道每个 token 对应哪些 block，也不知道哪些请求是 prefill、哪些是 decode。

### 20.8 请求状态机

请求进入 FINISHED、ABORTED 或 FAILED 等终态后，不应继续拥有可供执行的 KV blocks。若 blocks 仍被其他请求通过前缀复用，应在最后一个引用释放后再回收；同时要防止重复释放。

### 20.9 从 WAITING 到 PREFILL

如果当前系统 decode 压力很大，scheduler 可能暂时不接纳新的长 prompt，避免 TPOT 抖动。

### 20.10 从 PREFILL 到 RUNNING

如果这是普通生成请求，prefill 之后通常会产生第一个可采样位置的 logits，然后 sampler 采样出 first token。

### 20.11 RUNNING 阶段：每轮 decode

这里要注意：decode 阶段不是重新处理整个上下文，而是依赖 KV Cache 读取历史 K/V，只处理新 token。

### 20.12 Model Runner 看到的不是请求，而是执行 batch

这说明一件事：scheduler 选中请求后，还要把 request-level state 转换成 model-level batch。

### 20.13 Output Processor 为什么也影响调度

如果 output processor 发现某个请求已经匹配 stop string，它需要告诉 engine core：这个请求后续不要再调度了。

### 20.14 Streaming 输出路径

在线 serving 中，用户通常不想等完整回答生成完，而是希望 token-by-token 或 chunk-by-chunk 返回。

### 20.15 Abort 和 cleanup 流程

这会造成 silent KV leak：请求看起来结束了，但 block 还被占着。

### 20.16 一个完整请求生命周期例子

本节用一条带 prompt 长度、输出上限和 block size 的请求轨迹，串起 vLLM-like 调度中的准入、prefill、decode、KV block 扩展与结束释放。

### 20.17 和第 19 章的关系

只有状态机，没有 continuous batching，系统又会退化成低效的固定 batch 或单请求生成。

### 20.18 常见工程坑

例如 chat template 在 API 层和离线测试层不一致，导致同一个 prompt 在不同入口下 token ids 不同。

### 20.19 面试官会怎么问

回答要点：API server 接收请求，input processor 渲染和 tokenization，engine core 维护请求状态，scheduler 选择 prefill/decode，KV cache manager 分配 blocks，worker/model runner 执行 forward，sampler 采样 token，output processor detokenize、streaming 和判断结束。

### 20.20 标准回答模板

本节梳理“请讲一下 vLLM 的请求调度流程”的回答范围，聚焦沿请求从进入 vLLM-like engine 到完成的路径，拆解 admission、waiting/running 状态、prefill/decode 选择、KV block 分配、输出与释放，说明调度步骤及其与具体版本源码的边界。

### 20.21 小练习

本节围绕“vLLM 请求调度流程”安排架构或状态图、核心逻辑伪代码、机制解释等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 20.22 本章总结

vLLM 请求调度流程的核心不是某一个类名，而是一条稳定的系统链路：入口层接收和预处理请求，engine core 维护请求状态和调度循环，scheduler 决定每轮执行计划，KV cache manager 保障显存资源，worker/model runner 执行模型，output processor 处理输出和终止条件。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-vllm-scheduler-kv-evidence-2026-12-02.md)。
