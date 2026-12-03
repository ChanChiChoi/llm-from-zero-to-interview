# 第 13 章 实现 token streaming

## 中心思想与范围

本章实现最小 token streaming，沿生成 token、增量解码、事件队列到 HTTP/SSE 输出追踪数据路径，说明文本边界、首 token 与 token 间隔的测量、取消传播和背压如何影响请求状态与资源清理。

## 结构与知识范围

### 13.0 本讲范围与资料

本节界定本章的学习范围与责任边界：实现最小 token streaming，沿生成 token、增量解码、事件队列到 HTTP/SSE 输出追踪数据路径，说明文本边界、首 token 与 token 间隔的测量、取消传播和背压如何影响请求状态与资源清理。

### 13.1 为什么需要 streaming

所以 streaming 不只是接口形式，而是直接影响产品体验。

### 13.2 Streaming 事件间隔与队列积压

只有每个 event 恰好承载一个输出 token 时，event 间隔才可直接解释为 token 间隔。若一次 event 包含多个 token，应同时记录 event-level ITL 与 token-level TPOT，不能用 chunk 数当 token 数。

### 13.3 streaming 在 engine 中的位置

否则用户会错过第一个输出片段，TTFT 也无法真实反映到客户端。

### 13.4 最小 Streamer 接口

但它体现了 streaming 的最小动作：token 生成后，马上解码并输出。

### 13.5 为什么不能简单 decode 单个 token

所以生产 streaming 通常不是简单 `decode([token_id])`，而是维护一个增量解码状态。

### 13.6 基于完整输出的增量差分

一个简单且常用的教学方法是：每次 decode 当前完整输出，然后和上一次输出做差分。

### 13.7 StreamingEvent

这样 HTTP API、WebSocket、SSE、测试代码都可以消费同一种事件。

### 13.8 每个请求一个输出队列

为了把模型执行和网络输出解耦，可以给每个请求一个 queue。

### 13.9 在 prefill 中推送首 token

首 token 推送出去，TTFT 才真正体现在用户侧。

### 13.10 在 decode 中推送增量

本节说明 decode step 产生 token 后如何经 streamer 和输出队列形成增量事件，连接模型执行、文本解码、客户端消费和队列积压。

### 13.11 finish event

没有 finish event 的 streaming 是不完整的。

### 13.12 stop sequence 和 streaming

stop sequence 会让 streaming 变复杂。

### 13.13 客户端取消

如果只关闭网络连接，但 engine 还在 decode，这个请求就会继续消耗 GPU。

### 13.14 backpressure

如果客户端读取很慢，stream queue 可能积压。

### 13.15 SSE 的直觉

API 层从 request 的 stream queue 里不断取事件，然后写给 HTTP response。

### 13.16 Streaming 和指标

本节区分首事件时间、token 时间戳、token 间隔和 stream queue 长度等观测量，说明它们分别用于定位首包延迟、输出抖动和消费者积压。

### 13.17 最小代码骨架

engine 只需要在 prefill 和 decode 生成 token 后调用 `push_tokens`，在请求结束、取消、超时或错误时调用 `finish`。

### 13.18 常见误区

真实 streaming 要处理 detokenization、事件格式、结束事件、取消、backpressure 和错误。

### 13.19 面试追问

本节集中追问“Token streaming 在 decode loop 的哪个位置发生”、“为什么 streaming 能改善用户体验，即使总耗时不变”、“为什么不能简单地 decode([token_id]) 就输出”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 13.20 小练习

本节围绕“实现 token streaming”安排机制分析等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 13.21 本章小结

Streaming 把 decode loop 的每一步输出变成增量事件。它需要处理增量 detokenization、事件队列、finish event、客户端取消、backpressure、stop sequence 和指标。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md)。
