# 第 29 章 Continuous Batching、PagedAttention 和队列调度

## 章节定位

本章位于第二十三册第四部分“推理平台工程”，承接第28章资源画像，说明平台与 runtime 如何在有限执行预算和 KV Cache 容量下管理并发请求。重点是请求生命周期、调度契约、准入/队列、公平性、资源观测和策略验证；不写成某个引擎 scheduler 源码讲解。

## 核心问题

- 请求级 batching 与迭代级/连续 batching 有何差异？
- scheduler、KV Cache manager 和准入控制分别负责什么？
- 分块 KV block 的容量和尾部浪费如何估算，前缀共享如何影响统计？
- token budget、活跃序列、缓存容量、队列期限和租户预算如何共同约束调度？
- FIFO、优先级、长度分级、deadline 和 cache-aware 策略各有什么代价？
- 如何观测等待、抢占、取消和公平性，并比较策略？

## 学习结果

读者能够描绘请求的等待、运行、完成/取消和释放路径；解释动态维护 running set 的作用；估算简单 KV block 尾部空位；为过载和缓存不足设计 runtime-specific 的排队、抢占、重算、卸载或拒绝观测；用代表性请求分布、阶段延迟和租户指标评估调度策略。

## 结构与知识范围

### 29.0 学习目标与资料边界

上一章建立了 Prefill、Decode 与 KV Cache 的资源画像。本章继续看运行时如何组织并发请求：在每轮执行中选择哪些请求、怎样处理输入 token 和生成 token、KV Cache 不足时怎么办，以及如何在吞吐、延迟和公平性之间做取舍。

### 29.1 为什么生成式服务需要动态组织批次

在分类或 embedding 服务中，一次前向通常就能完成一个请求。生成式模型会反复执行：每一步为仍在运行的请求生成新 token，直到请求完成、被取消或触发限制。

### 29.2 Continuous Batching 的请求生命周期

真实 runtime 的顺序可能不同，例如 scheduler 与 GPU 执行异步重叠，或 cache connector 需要先加载状态。图用于说明平台需要看见的请求状态和资源转移，不是某一引擎的代码流程。

### 29.3 Continuous Batching 与 KV Cache 管理

动态维护运行集合需要请求可以加入和退出，也要求 KV Cache 能随序列增长而分配、共享和释放。Scheduler 决定何时安排请求；KV Cache manager 管理请求生成所需的状态；执行引擎消费被选中的工作。

### 29.4 PagedAttention 和 block 数量估算

最后一个 block 可能没有填满；单个请求的尾部空位数小于 s。比如 block 容纳 16 个 token，长度 100 的请求占 7 个 block（112 个 token 槽位），其中最后一页有 12 个空位。

### 29.5 每轮 token 预算与活跃请求限制

vLLM 当前文档把每轮 token 数、活跃序列数和 KV Cache 分配放入 scheduler 设计中；TensorRT-LLM 暴露自己的 batch scheduler policy；SGLang 文档也列出运行时特定的调度与缓存感知选项。它们的预算含义和执行顺序不同，平台适配层要暴露目标 runtime 的实际能力，而不是只暴露一个含糊的“batch size”。

### 29.6 Prefill 与 Decode 怎样互相影响

Prefill 要处理输入；Decode 要为活跃请求继续生成。若很长的 Prefill 工作连续占据执行轮次，已有请求的输出间隔可能变长；若运行集合被 Decode 请求占满，新输入可能等待更久才取得首个 token。

### 29.7 队列策略及其取舍

目标不是让每种服务都使用同一个策略，而是把排序规则、老化机制、最大等待时间、队列上限和用户可见行为定义清楚。SGLang 与 vLLM 的公开文档展示了各自的 FCFS、优先级或缓存感知选择；这些是实现示例，不是统一标准。

### 29.8 公平性不是只看请求数

多租户服务若只限制请求数，提交长上下文或长输出的租户可能占用更多缓存和执行时间。可以按输入/输出 token、活跃序列、KV 容量、GPU 时间、SLO 或成本估算服务份额，再结合业务优先级和保底需求设计限额。

### 29.9 Admission Control 和过载处理

准入控制决定请求能否进入系统、排队多久、何时失败或转发。没有边界的队列会把过载转化成更长等待、更多超时和资源浪费。

### 29.10 Streaming、取消和资源释放

流式服务让客户端更早看到输出，但请求和连接可能长期保持。客户端取消、网络断开、超时和模型完成都需要进入明确的生命周期路径。

### 29.11 调度观测与故障定位

指标的名称和计算边界随 runtime 而异。vLLM、TensorRT-LLM 与 SGLang 的指标不能只靠同名字段比较。

### 29.12 如何比较调度策略

记录运行时版本、scheduler 配置、队列排序规则、KV 状态和指标定义。若一个策略在某一负载下降低平均延迟，却让长请求超时或低优先级饥饿，应在结果中体现，不要只比较单一 tokens/s。

### 29.13 面试回答框架

本节围绕本章核心机制组织回答要点，要求把问题目标、系统职责、证据和工程取舍联系起来。

### 29.14 常见误区

**误区一：Continuous Batching 就是任意时刻把请求塞入正在执行的 GPU kernel。**

### 29.15 面试题与练习

本节将面试题一：Continuous Batching 和请求级静态 batching 有什么区别？、面试题二：PagedAttention 与 Continuous Batching 为什么常一起出现？、面试题三：怎样避免长请求压住短请求，同时不让长请求饥饿？、面试题四：KV Cache 不足时平台应该关注什么？放在“面试题与练习”这一共同问题下组织，说明各方面的作用和相互影响，并界定它们与相邻主题的分工。

#### 面试题一：Continuous Batching 和请求级静态 batching 有什么区别？

前者在迭代边界重新选择运行请求，已完成请求可以退出，新请求有机会加入；后者常以整批请求作为调度单位。目标是减少输出长度差异造成的空等，但收益取决于 KV 管理、调度和负载。

#### 面试题二：PagedAttention 与 Continuous Batching 为什么常一起出现？

动态加入、退出和增长需要灵活分配 KV 状态。分页 block 管理能更好地支持这种生命周期和共享，但它不决定请求顺序，也不替代 scheduler。

#### 面试题三：怎样避免长请求压住短请求，同时不让长请求饥饿？

按服务目标选择队列分级、chunked prefill、优先级、aging、deadline 或保底份额；用短请求与长请求各自的 p95/p99 和队列年龄验证取舍。

#### 面试题四：KV Cache 不足时平台应该关注什么？

目标 runtime 的排队、驱逐、抢占/重算、卸载、拒绝和 OOM 语义；记录对应计数、请求阶段延迟和用户侧错误，并通过代表性负载确定准入与容量策略。

#### 练习

本节用具体工作负载检查读者能否应用本章机制，并说明前提、证据和适用边界。

### 29.16 本章小结

Continuous Batching 在可调度边界动态维护运行请求集合，适合输出长度不一的生成工作负载。PagedAttention 一类方法管理 KV 状态的 block 分配和共享，scheduler 决定每轮工作，准入策略决定哪些请求可以等待或进入执行。

## 关键结论边界

- Continuous batching 是迭代/调度边界上的动态运行集合，不意味着任意时刻修改正在执行的 GPU kernel。
- PagedAttention 管理 KV blocks，不等同于队列排序或准入算法。
- block 数量示例忽略共享前缀、缓存保留和 runtime 元数据；尾部浪费只在简单独立分配假设下计算。
- token 数是资源代理量，不是精确 GPU 成本；Prefill/Decode 阶段、上下文和模型结构影响成本。
- FIFO、短工作优先、优先级、deadline 和 cache-aware 策略存在不同公平与尾延迟取舍。
- KV Cache 不足可能触发排队、抢占重算、卸载、拒绝或 OOM；具体行为必须按 runtime 版本确认。
- 不提供通用 block size、队列长度、token budget、资源份额或性能阈值。
- 论文和项目文档说明机制/实现，不提供可跨工作负载沿用的 benchmark 排名。

## 资料依据

- ORCA OSDI 2022 原始论文：iteration-level scheduling。
- PagedAttention 原始论文。
- vLLM 当前 scheduler architecture/configuration 与 preemption 文档。
- NVIDIA Triton/TensorRT-LLM backend 与 model configuration。
- SGLang 官方调度/缓存调优说明。

## 验收条件

- 准确区分动态批处理、PagedAttention、scheduler 和准入控制。
- 容量公式限定适用假设，未把不同请求页数简单等同于唯一物理块数。
- 对长短请求、租户、公平、过载、取消和缓存不足给出可观察的取舍。
- 删除固定 SLO/水位、统一审计覆盖率门槛和大型虚构调度器演示。
- 保持本册平台与运营视角，避免替代第二十四册引擎内部实现专题。

## 研究证据记录

本章的来源版本、证据边界和未验证项见[研究记录](../../../research/book23-continuous-batching-scheduler-2026-12-02.md)。
