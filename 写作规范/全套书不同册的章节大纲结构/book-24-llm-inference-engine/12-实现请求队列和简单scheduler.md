# 第 12 章 实现请求队列和简单 scheduler

## 中心思想与范围

本章实现教学版请求队列和简单 scheduler，围绕 waiting/running/finished 状态、prefill 准入、decode 延续、token budget 与资源释放说明每轮如何选择工作，并界定它与生产级 KV 管理和多 worker 调度的差异。

## 结构与知识范围

### 12.0 本讲范围与资料

本讲只实现教学版请求队列和简单 scheduler。它要把 waiting queue、running set、finished set、prefill admission、decode continuation、token budget 和队列指标讲清楚，但不实现真正的 PagedAttention block manager、prefix cache、KV offload、抢占恢复、多 worker 调度、租户配额、streaming backpressure 或分布式执行。

### 12.1 为什么需要 scheduler

如果每次都等当前 batch 全部完成再处理下一批，新请求的 TTFT 会很差，GPU 也可能出现空洞。

### 12.2 最小状态集合

教学版先不处理失败、取消、超时。真实系统至少还会有 `ABORTED`、`TIMEOUT`、`FAILED`、`PREEMPTED` 等异常状态。

### 12.3 调度指标公式

假设请求 `i` 的到达时间是 `a_i`，开始 prefill 的时间是 `p_i`，首 token 可返回的时间是 `f_i`，完成时间是 `e_i`。

### 12.4 RequestState 扩展

最小 scheduler 不一定马上使用所有字段，但设计时应该预留。

### 12.5 RequestQueue

真实系统可能会加入优先级、租户配额、deadline、prompt 长度分桶、aging、防饥饿和长短请求隔离。

### 12.6 Scheduler 的输入和输出

这个策略仍然简单：running 中未完成请求继续 decode；只要 running 还有空位，并且 token budget 放得下，就从 waiting 中取请求做 prefill。

### 12.7 为什么要同时限制 max running 和 token budget

教学版用 `max_running_requests` 和 `max_batched_tokens` 同时近似资源预算。

### 12.8 Decode 优先和 Prefill 优先

两者没有绝对正确。长 prompt 的 prefill 会占用大量计算，如果每轮都让长 prefill 插队，正在 streaming 的用户会感觉输出卡顿；如果永远优先 decode，新请求可能排队很久，TTFT 变差。

### 12.9 Engine 主循环

`step()` 表示 engine 的一次调度迭代。真实 serving engine 基本也是类似结构，只是每个函数内部复杂得多。

### 12.10 run_prefill

这里隐藏了一个大问题：每批 prefill 都会返回自己的 `past_key_values`。如果要和已有 running requests 合并 decode，就需要统一管理 cache。

### 12.11 decode group 的概念

一个 decode group 是一组一起 prefill、一起 decode 的请求，以及对应的 batched KV Cache。

### 12.12 run_prefill with decode group

后续 decode 时，对每个 group 分别做 batched decode step。

### 12.13 run_decode 和 cache 对齐

这段代码表达了调度循环，但严格来说还缺少 active requests 对 `past_key_values` 的选择和回写。如果 group 里有请求 finished 后被跳过，cache batch 维度就可能对不上。

### 12.14 固定 group 的 decode

固定 group 意味着：group 中的所有请求一直参与 decode forward，但 finished 请求的输出不再更新。

### 12.15 cleanup_finished

这里仍然没有释放 KV Cache block，因为我们还没有实现真正 cache manager。

### 12.16 最小调度循环示例

本节沿一轮调度循环追踪请求入队、waiting/running 状态切换、prefill/decode 选择、token budget 消耗与结束清理，说明调度器如何推进请求。

### 12.17 简单 scheduler 的局限

但它已经让系统从固定 batch 变成请求流调度，这是 serving engine 的关键一步。

### 12.18 从简单 scheduler 到 continuous batching

本章的 waiting queue、running set 和 scheduler，就是 continuous batching 的骨架。

### 12.19 调度策略的 trade-off

所以 scheduler 是 serving engine 的核心，而不是简单 FIFO 队列。

### 12.20 常见误区

队列只是输入，scheduler 还要考虑 running 请求、资源预算、prefill/decode 权衡和完成清理。

### 12.21 面试追问

本节集中追问“为什么 LLM serving 需要 scheduler”、“waiting queue、running set、finished set 分别是什么”、“scheduler 每轮要做哪些决策”等问题，检查读者能否沿本章机制解释执行过程，并补充适用条件和工程取舍。

### 12.22 小练习

本节围绕“实现请求队列和简单 scheduler”安排教学实现、机制推理等练习，检验读者能否把主题机制用于状态分析、实现或工程判断。

### 12.23 本章小结

我们引入了 waiting queue、running requests、finished requests、RequestQueue、SimpleScheduler、token budget、queue wait、TTFT 和 MiniEngine 主循环。这个版本还很简化，但已经体现了 serving engine 的核心：请求不是手动组成固定 batch，而是不断进入队列，由 scheduler 每轮决定谁 prefill、谁 decode、谁结束。

## 研究证据记录

- 来源版本、证据边界和未验证项见[研究记录](../../../research/book24-minimal-engine-and-benchmark-evidence-2026-12-02.md)。
