# 第 5 章 TTFT、TPOT、吞吐、并发、显存和成本

## 中心思想与范围

本章建立 LLM serving 的性能、容量与成本衡量框架，解释 TTFT、TPOT、吞吐、并发、KV 显存和单位成本的测量口径及其相互制约，并把指标用于容量与调度判断。

## 结构与知识范围

### 5.0 本讲范围与资料

本节界定本章的学习范围与责任边界：建立 LLM serving 的性能、容量与成本衡量框架，解释 TTFT、TPOT、吞吐、并发、KV 显存和单位成本的测量口径及其相互制约，并把指标用于容量与调度判断。

### 5.1 为什么传统 QPS 不够用

在传统 Web 服务里，我们经常看 QPS、平均延迟、p95 延迟、错误率。这些指标仍然重要，但不足以描述 LLM serving。

### 5.2 TTFT：Time To First Token

TTFT 是 time to first token，表示从客户端发起请求，到收到第一个输出 token 的时间。

### 5.3 如何优化 TTFT

如果过度优先新请求 prefill，正在 decode 的请求可能输出变慢，TPOT 变差。用户会看到首 token 很快，但后续一卡一卡。

### 5.4 TPOT：Time Per Output Token

如果一个请求首 token 后又生成了 100 个 token，decode 阶段耗时 5 秒，那么平均 TPOT 是 50ms/token。

### 5.5 如何优化 TPOT

如果为了提高 decode 吞吐，让 batch 尽量大，可能会让新请求等待更久，TTFT 变差。如果为了减少每轮调度开销，把调度粒度做粗，也可能降低响应灵活性。

### 5.6 吞吐：tokens/s 比 QPS 更重要

面试里如果候选人只说“系统支持 100 QPS”，但不说明输入输出 token 分布、上下文长度和延迟目标，这个数字基本没有意义。

### 5.7 并发：不是连接数那么简单

真正影响 engine 的，主要是 active sequences，也就是正在被调度或占用 KV Cache 的序列数。

### 5.8 显存：权重、KV Cache 和临时 buffer

这个判断不完整。剩余显存还要容纳 KV Cache、临时 buffer 和运行时开销。

### 5.9 成本：每 token 成本才是核心

如果一张 GPU 每小时成本固定，那么 tokens/s 越高，每 token 成本越低。但这不意味着只追求最大吞吐。

### 5.10 指标之间的冲突

本节分析 batch size、prefill/decode 优先级对吞吐、TTFT、TPOT 和排队等待的冲突影响，说明单项指标变好可能让另一阶段或另一类请求变差。

### 5.11 p50、p95、p99 为什么重要

例如平均 TTFT 是 800ms，但 p99 TTFT 是 15s，说明有少量用户体验非常差。

### 5.12 如何做压测

LLM serving 压测不能只发固定短 prompt。

### 5.13 面试中如何讲性能指标

面试官问“如何评估一个大模型推理服务性能”，不要只答 QPS。

### 5.14 常见误区

如果请求 token 很短，QPS 高不代表能处理长 prompt；如果 p99 延迟很差，QPS 高也没有意义。

### 5.15 面试追问

本节集中追问“TTFT 和 TPOT 分别是什么”、“为什么 LLM serving 不能只看 QPS”、“input tokens/s 和 output tokens/s 有什么区别”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 5.16 小练习

本节围绕“TTFT、TPOT、吞吐、并发、显存和成本”安排调度或系统设计、负载与指标实验、场景推演、机制解释等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 5.17 本章小结

TTFT 衡量首 token 等待，主要受排队和 prefill 影响；TPOT 衡量持续生成速度，主要受 decode、KV Cache 和调度影响；tokens/s 比 QPS 更能反映真实吞吐；并发会放大 KV Cache 和调度压力；显存不只由模型权重决定，还受 KV Cache 和临时 buffer 影响；成本优化要在满足 SLO 的前提下提高有效 token 吞吐。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md)。
