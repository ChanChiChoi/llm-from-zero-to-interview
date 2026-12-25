# 第 48 章：从 naive scheduler 升级到 continuous batching 章节大纲

## 本章中心思想

上一章画出了最小推理框架的模块边界。本章开始动手升级其中的 Scheduler。

## 小节中心思想与知识范围

## 48.0 本讲范围与资料

中心思想：本章把一个单机、单模型、同步 EngineLoop 中的简单 Scheduler，升级为 iteration-level 的 continuous batching。

## 48.1 本章目标

中心思想：读完本章，你应该能：

## 48.2 naive scheduler 长什么样

中心思想：教学项目中的 naive scheduler 常把一组请求固定成一个 batch，然后让这一组请求持续生成，直到所有请求都结束：

## 48.3 一个直观例子

中心思想：看一组不同输出长度的请求：

## 48.4 continuous batching 的核心思想

中心思想：核心是把调度机会放到每次模型迭代的边界：

## 48.5 continuous batching 不等于无限插队

中心思想：有新请求到达，不代表它可以立刻打断正在执行的 GPU 计算。对于本章的同步 EngineLoop，新请求要等到当前 forward 完成后，才会参加下一轮调度。

## 48.6 第一步：定义调度输入和输出

中心思想：先规定 Scheduler 的输入和输出，避免 Scheduler 同时负责队列、GPU tensor 和模型调用。

## 48.7 Request 需要增加哪些字段

中心思想：要在不同轮次继续同一个请求，Scheduler 必须知道请求进度。教学版可以使用这些字段：

## 48.8 最小 continuous batching 状态机

中心思想：先用几个容易观察的状态表示一次请求：

## 48.9 token budget 的作用

中心思想：token budget 给一轮工作设置上限。例如这一轮预算是 2048 个 token，Scheduler 可以安排若干 Decode token，再把剩余预算留给 Prefill。

## 48.10 decode-first 策略

中心思想：Decode-first 是一种可选策略：先安排已经进入生成阶段的请求，再用剩余预算处理 Prefill。

## 48.11 prefill-first 策略的问题

中心思想：Prefill-first 先让新请求处理输入，可能更快产生首 token。但长输入也可能拖慢已经在 Decode 的请求。

## 48.12 bounded prefill

中心思想：Bounded Prefill 是限制每轮能处理多少输入 token。长 prompt 因此可以分成多段，不必一次占满整个 batch。

## 48.13 admission control：不是所有 waiting 都能进来

中心思想：如果每轮都把 waiting 请求接纳进 running，活动请求和 KV 占用可能不断增加。Admission control 决定哪些请求可以进入执行集合。

## 48.14 一个更完整的调度伪代码

中心思想：下面是一个教学版的每轮调度顺序。它选用 decode-first，并把已有 Prefill 放在新请求之前，避免已经接纳的长输入一直拿不到执行机会。

## 48.15 调度顺序的权衡

中心思想：不同顺序会把等待成本分配给不同请求。

## 48.16 BatchBuilder 需要怎么变

中心思想：固定 batch 可能所有请求都在做 Prefill，或所有请求都在做 Decode。Continuous batching 的 BatchPlan 可能混合不同工作：

## 48.17 OutputProcessor 需要怎么变

中心思想：OutputProcessor 不能假设 batch 里的每个请求在每轮都会产生一个用户可见 token。

## 48.18 KV capacity 如何影响调度

中心思想：Running 请求会持续持有 KV，因此 Scheduler 不能只按运行请求数量决定能否接纳。一个长 prompt、一个长输出上限和一个短输出请求的 KV 需求并不一样。

## 48.19 抢占和暂停：第一版可以先不做

中心思想：KV 空间不足时，生产服务可能选择让某些请求暂停、释放 KV，之后再恢复；也可能拒绝新请求、等待空间或重新计算状态。每种方式都影响延迟和资源使用。

## 48.20 scheduler debug log

中心思想：每轮记录一行可读的调度日志，能快速定位等待来自哪里。建议至少包括：

## 48.21 压测场景设计

中心思想：用少量手工请求检查功能，再用可重复的请求集观察调度行为。至少覆盖：

## 48.22 对比指标

中心思想：至少记录这些指标：

## 48.23 常见 bug

中心思想：结果可能提前采样首 token，或让 position 和 KV 进度错位。

## 48.24 面试高频问题

中心思想：**Continuous batching 和固定 request batch 有什么区别？** 固定 batch 常把一组请求绑定到整组生命周期；continuous batching 在一次模型迭代结束后重新选择下一轮请求，完成的可以退出，新请求在资源和策略允许时可以加入。

## 48.25 标准回答模板

中心思想：如果面试官问“你如何把简单 Scheduler 升级为 continuous batching”，可以这样回答：

## 48.26 小练习

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 48.27 本章总结

中心思想：Continuous batching 把重新组织 batch 的时机放到每轮模型执行之间。它允许完成的请求退出，也允许新请求在条件满足时加入，避免所有请求都被同一组里最长的输出绑住。

## 48.28 研究证据记录

中心思想：本章的来源版本、支持范围和未验证边界见continuous batching 研究记录。其中引用 Orca 用于说明 iteration-level scheduling 的系统动机，vLLM 文档用于展示一个随版本变化的实际策略示例；本章未运行本地 benchmark。

## 本章面试题

中心思想：本节提供推理引擎原理、实现、KV/调度/缓存/并行/PD/协议/部署/评估等题目，并给回答要点。
