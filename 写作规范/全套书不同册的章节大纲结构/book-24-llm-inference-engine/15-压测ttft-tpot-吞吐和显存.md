# 第 15 章 压测 TTFT、TPOT、吞吐和显存

## 中心思想与范围

本章搭建 serving engine 的基准测量闭环，从请求级时间戳和 TTFT/TPOT/吞吐/KV 观测定义负载、记录样本、统计分位数与排队/并发，说明报告如何绑定实验条件并避免错误归因。

## 结构与知识范围

### 15.0 本讲范围与资料

本节界定本章的学习范围与责任边界：搭建 serving engine 的基准测量闭环，从请求级时间戳和 TTFT/TPOT/吞吐/KV 观测定义负载、记录样本、统计分位数与排队/并发，说明报告如何绑定实验条件并避免错误归因。

### 15.1 压测要回答什么问题

如果压测只输出一个 QPS，就没有抓住 LLM serving 的重点。

### 15.2 指标定义回顾

先明确几个核心指标。设请求 `i` 的到达时间为 `a_i`，进入 prefill 的时间为 `p_i`，第一个对客户端可见的 token 时间为 `f_i`，第 `j` 个输出 token 的时间为 `s_{i,j}`，请求结束时间为 `e_i`。

### 15.3 在 RequestState 中记录时间

注意，TPOT 的定义在不同系统里可能略有差异。有的从首 token 后开始算，有的按所有 output token 间隔算。

### 15.4 在 engine 中埋点

例如，如果 first_token_time 记录在 token 生成后但 streaming flush 前，那么它是 engine 首 token 时间，不是用户实际收到首 token 的时间。生产系统最好区分 engine TTFT 和 client-observed TTFT。

### 15.5 统计分位数

本节说明为什么 serving benchmark 不能只报告均值，并用 p50、p95、p99 等分位数描述不同请求的尾部体验和样本分布。

### 15.6 统计 tokens/s

LLM serving 报告里，output tokens/s 往往比 QPS 更有解释力。因为输出长度决定 decode 轮数，也直接影响成本。

### 15.7 统计 queue 和 active requests

如果 TTFT p99 高，同时 queue length p99 也高，问题可能在 admission、扩容或 scheduler。

### 15.8 显存观测

如果请求结束后 allocated 不下降，可能是 cache 没释放、引用没清理，或 PyTorch caching allocator 保留了 reserved memory。要区分 allocated 和 reserved。

### 15.9 KV Cache 显存的直觉压测

这个实验能帮助理解：为什么模型能加载，不代表能高并发 serving。

### 15.10 Workload 设计

本节把请求数、并发、到达模式、输入/输出长度和 streaming 状态纳入 workload 定义，使不同压测结果可以在明确负载条件下比较。

### 15.11 到达模式

固定并发适合测系统稳定吞吐。突发流量适合看 queue 和 TTFT 长尾。

### 15.12 一个最小压测脚本思路

如果是 streaming client，要在收到第一个 delta 时记录 TTFT，在收到 finish event 时记录总延迟。

### 15.13 如何分析压测结果

排查 request cleanup、cache 引用、finished group 是否释放、stream queue 是否持有 request。

### 15.14 最小框架的预期瓶颈

这些瓶颈不是失败，而是学习路线。后面讲 vLLM 和 SGLang 时，就是看真实系统如何解决这些问题。

### 15.15 报告模板

报告要同时包含 workload、硬件、模型、指标和结论。没有 workload 描述的性能数字不可比较。

### 15.16 常见误区

PyTorch caching allocator 会保留 reserved memory，要结合 allocated 和请求生命周期判断。

### 15.17 面试追问

本节集中追问“LLM serving 压测为什么不能只看 QPS”、“TTFT 和 TPOT 分别应该在什么时候记录”、“如何统计 output tokens/s”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 15.18 小练习

本节围绕“压测 TTFT、TPOT、吞吐和显存”安排负载与指标实验等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 15.19 本章小结

我们给 MiniEngine 加入了指标视角：TTFT、TPOT、tokens/s、queue length、active requests 和显存。压测不是为了得到单一 QPS，而是为了把请求生命周期拆开，定位瓶颈在排队、prefill、decode、KV Cache、scheduler 还是 streaming。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md)。
