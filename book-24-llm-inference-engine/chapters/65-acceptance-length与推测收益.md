# 第 65 章 Acceptance Length：推测解码到底省了多少成本

## 65.0 本章范围与证据

本章定义 acceptance length 的统计口径，说明它如何关联 target 调用和端到端服务成本。不同 runtime 可能把 bonus token、拒绝位置或候选分支计入不同字段；比较前必须固定定义。

vLLM 的 [speculative decoding 文档](https://docs.vllm.ai/en/latest/features/speculative_decoding/)和 [benchmark 指标说明](https://docs.vllm.ai/en/latest/benchmarking/cli/)提供当前实现与测量实例，但不构成跨引擎统一指标标准。

## 65.1 先定义候选与接受长度

令一次验证前提出的候选数为 $K$，$A$ 表示 target 连续接受的 draft token 数，满足 $0\le A\le K$。本章将 $A$ 明确为 draft token 数，不把拒绝后的 target token 或 bonus token 算入其中；日志和表格必须写明实际采用的口径。

接受率可定义为总 accepted draft token 数除以总 drafted token 数；平均接受长度则是每次 verify 事件的 $A$ 均值。两者分母不同，不能混用。

## 65.2 期望推进量与条件

在常见线性 speculative sampling 中，一轮接受 $A$ 个 draft token 后，还可能由 target 再产生一个 token，因此推进量近似 $A+1$。树候选、提前停止和不同 verifier 可能有不同记账方式，需以实现为准。

若候选窗口为 $K$，则非负整数接受长度的期望可写为：

```math
\mathbb{E}[A]=\sum_{j=1}^{K}\Pr(A\ge j).
```

这个式子显示接受长度取决于每个位置的条件接受概率；单一的 token acceptance ratio 不能完整描述长前缀概率。

## 65.3 成本模型

令 target-only 每推进一个 token 的平均成本为 $C_t$，候选生成、target 验证、状态管理与调度的每轮成本分别为 $C_d$、$C_v$、$C_s$。对上述常见 $A+1$ 推进口径，粗略的 speculative 单 token 成本为：

```math
C_{\mathrm{spec/token}}\approx\frac{C_d+C_v+C_s}{\mathbb{E}[A]+1}.
```

这个近似没有捕捉 batch、固定启动成本、网络、preemption、队列和 fallback。真实判断应比较相同 workload 下的请求级指标，而不是由公式直接报 speedup。

## 65.4 分布比均值更能解释服务行为

两个系统可能有相同平均 $A$，但一个请求稳定接受两枚 token，另一个则一半为零、一半为四。后者的临时资源、p99 和按请求公平性可能完全不同。

报告至少给出 $A=0$ 比例、每个候选位置的接受概率、p50/p90/p99、拒绝位置和按请求类别的 histogram。平均值用于概括，不代替分布。

## 65.5 Workload 如何影响接受长度

Acceptance 受 target/draft revision、tokenizer、chat template、上下文位置、语言、输出类型、sampling、grammar 和 batch 影响。代码、数字、JSON、工具参数与开放写作的候选连续性不同；温度或 grammar 变化也会改变拒绝位置。

因此 acceptance 是给定条件下的统计量，不是跨模型的质量或能力分数。版本升级或请求结构变化后要重新做 workload replay。

## 65.6 接受长度不是质量指标

较高 acceptance 表示更多候选被 verifier 接受，不代表输出质量更高，也不独立证明随机 sampling 分布保持。需要同时说明算法的 correctness 条件，并验证普通路径与 speculative 路径在定义要求下的输出分布/协议行为。

对于结构化输出，检查完整 schema、事件顺序、stop reason 和工具参数；工具任务还要确认候选未验证时没有任何外部动作。

## 65.7 端到端服务指标

对比 target-only 与 speculative 时至少报告 TTFT、TPOT 或 ITL（写清客户端事件与 token 的分母）、请求完成时间、吞吐、p50/p95/p99、峰值显存、错误和 fallback。流事件一次包含多个 token 时，ITL 与按 token 计算的 TPOT 可能不同，口径参见 [vLLM benchmark 文档](https://docs.vllm.ai/en/latest/benchmarking/cli/)的当前定义。

若平均 TPOT 下降而 p99 变差，应检查候选临时显存、验证批次等待、低收益请求、抢占和回退，而不是只看平均 acceptance。

## 65.8 动态窗口调整

可以根据近期接受分布、验证耗时、内存余量和队列压力调整候选窗口。控制器应使用足够样本、上下限、迟滞和冷却时间，避免短期波动导致每轮开关。

协议/正确性错误不由性能控制器抵消。rejected token 泄漏、cache 回滚错误、grammar 状态错乱或工具状态未知时，应按服务策略禁用候选路径。

## 65.9 实验设计

固定 target、draft、模板、sampling、硬件、并发、输入输出长度分布和客户端测量方式，比较 target-only、固定窗口、动态窗口与关闭回退。先跑 token replay 和正确性回归，再做负载实验。

逐请求保存接受长度、候选/验证时间、target calls、排队、临时显存、TTFT、TPOT、p99、最终质量、错误、取消恢复和单位成功成本。将代码、JSON、工具、长上下文和开放文本分别统计。

## 65.10 什么时候收益可能为负

低接受率、短输出、额外候选成本高、临时状态挤占并发、验证导致队列增加或回退频繁时，推测路径可能更慢或更贵。某个 request bucket 的平均速度变好，也可能伴随其他 bucket 的尾延迟恶化。

是否启用应看每个成功任务的端到端成本和 SLO。关闭低收益 bucket 需要记录路由/窗口选择和原因，便于容量规划。

## 65.11 面试回答与练习

回答“如何判断 speculative 是否有收益”时，先定义 acceptance 的分母，再说明 $A$ 与 target 推进量的关系；随后列出候选、验证、状态、排队和显存成本；最后给出固定 workload 的分桶评测计划。

练习：构造两个均值相同但接受分布不同的 workload；给公式标注成本单位；解释 target call reduction 提升而 p99 变差的三种可能原因。

## 65.12 本章小结

Acceptance length 是解释 speculative decode 的中间指标。只有和接受分布、目标验证成本、端到端延迟、尾延迟、显存、质量、协议和单位成功成本一起看，才能判断系统是否真正受益。
