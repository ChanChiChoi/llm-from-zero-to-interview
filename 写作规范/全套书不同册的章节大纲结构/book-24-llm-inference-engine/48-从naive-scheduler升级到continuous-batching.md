# 第 48 章 从 naive scheduler 升级到 continuous batching

## 中心思想与范围

本章把教学版 naive scheduler 升级为单机 continuous batching，围绕 waiting/running 请求集合、每轮接纳与退出、token budget 和结束清理设计调度循环，并标明同步、单模型和单机假设。

## 结构与知识范围

### 48.0 本讲范围与资料

本章聚焦把教学版 `naive scheduler` 升级成单机、单模型、同步 engine loop 内的 continuous batching scheduler。

### 48.1 本章目标

本节列出本章的可检验目标，涵盖：naive batching 和 continuous batching 的区别；为什么 request-level batch 不适合在线 LLM serving；iteration-level batching 的核心思想；prefill 和 decode 如何混排；token budget、max running requests、KV capacity 如何共同约束调度。

### 48.2 naive scheduler 长什么样

如果 req A 已经进入 decode，naive scheduler 可能会让 B/C/D 等到 A 完成后才能进来。

### 48.3 一个直观例子

如果 batch slot 不能动态补新请求，那么第 31 到第 200 步，原本属于 B/C 的位置就浪费了。

### 48.4 continuous batching 的核心思想

continuous batching 的核心不是“把 batch 做大”。

### 48.5 continuous batching 不等于无限插队

GPU forward 一旦开始，当前 batch 就固定了。

### 48.6 第一步：定义调度输入和输出

因为 `input_ids`、`positions`、`block_tables`、`slot_mapping` 应该由 `BatchBuilder` 构造。

### 48.7 Request 需要增加哪些字段

为了支持 continuous batching，`Request` 需要记录更多执行进度。

### 48.8 最小 continuous batching 状态机

如果支持 chunked prefill，`RUNNING_PREFILL` 会持续多轮。

### 48.9 token budget 的作用

continuous batching 的关键约束是 token budget。

### 48.10 decode-first 策略

所以 decode-first 不能单独使用，还要配合 max running requests、prefill quota 或 fairness 策略。

### 48.11 prefill-first 策略的问题

如果本轮全部拿去做 prefill，128 个 decode 请求会等完整个长 prompt forward。

### 48.12 bounded prefill

那么每轮最多只处理 1024 个 prefill token，剩余 budget 留给 decode 或其他请求。

### 48.13 admission control：不是所有 waiting 都能进来

所以 scheduler 需要 admission control。

### 48.14 一个更完整的调度伪代码

下面是一个教学版 continuous batching scheduler。

### 48.15 调度顺序的权衡

本节通过对照表梳理“调度顺序的权衡”，围绕顺序、优点、风险等维度分析机制差异和适用条件。

### 48.16 BatchBuilder 需要怎么变

只有当 prompt prefill 完成后，才需要取最后一个 prompt token 的 logits 采样首 token。

### 48.17 OutputProcessor 需要怎么变

continuous batching 后，OutputProcessor 不能再假设每个请求每轮都有输出 token。

### 48.18 KV capacity 如何影响调度

continuous batching 会让多个请求长期同时处于 running 状态。

### 48.19 抢占和暂停：第一版可以先不做

生产级 scheduler 可能会支持 preemption。

### 48.20 scheduler debug log

continuous batching 一定要加 debug log。

### 48.21 压测场景设计

验证 continuous batching，不能只跑几个 prompt。

### 48.22 对比指标

升级前后要对比 naive scheduler 和 continuous batching。

### 48.23 常见 bug

bug 一：prefill 中间 chunk 也采样 token。

### 48.24 面试高频问题

回答要点：naive batching 在 request 级别形成固定 batch，一批请求通常要一起 decode 到完成，新请求要等下一批；continuous batching 在 iteration 级别动态重组 batch，每轮 forward 结束后可以加入新请求、移除完成请求，让 batch slot 持续被利用。

### 48.25 标准回答模板

本节梳理“你如何把 naive scheduler 升级成 continuous batching”的回答范围，聚焦把教学版 naive scheduler 升级为单机 continuous batching，围绕 waiting/running 请求集合、每轮接纳与退出、token budget 和结束清理设计调度循环，并标明同步、单模型和单机假设。

### 48.26 小练习

本节围绕“从 naive scheduler 升级到 continuous batching”安排教学实现、调度或系统设计等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 48.27 本章总结

naive batching 在 request 级别形成固定 batch，batch 生命周期被最长请求绑定，不适合持续请求到达的在线服务。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-distributed-engine-upgrade-evidence-2026-12-02.md)。
