# 第二十四册第五十二章：Scheduler、KV、Prefix Cache 与 Preemption 证据记录

检索日期：2026-12-09

## 研究问题与范围

本次研究针对一轮 serving engine execution：请求怎样进入本轮 plan，prefix hit 如何影响已计算位置，token 与 KV block capacity 如何分别约束调度，forward 成功后怎样提交请求进度，资源不足和执行失败怎样影响状态。

目标是建立初学者可复走的教学机制，并把 current runtime 的公开行为与教学接口、论文时点和课程解释分开。没有复刻某个版本源码，也没有验证项目里的执行代码。

## 主要发现与证据边界

1. **Iteration-level scheduling 是按模型执行迭代重新考虑请求集合。** Orca 论文解释自回归请求需要多轮模型执行；按 iteration 而非 request 级调整 batch，可以减少新请求等待整批旧请求完成的时间。该论文支持调度粒度及其动机，不证明所有当前系统采用相同调度器或相同性能。
2. **当前 vLLM V1 描述为一个跨请求 token-budget 调度循环。** 官方架构文档说明每一步在 running 与 waiting 请求间分配 max_num_batched_tokens，并依照每个 request 已计算 token 进度安排工作；它明确说没有独立 prefill/decode phases，单一循环处理 chunked prefill、prefix caching 等。课程讲解可以将输入工作分类为 prefill 与 decode，但不应把这套说明等同于所有框架的源码结构。
3. **Scheduler policy 是可选设计，不是统一规则。** 当前 vLLM 架构文档列出 FCFS 与 Priority policy，且两者的 preemption victim 与 waiting queue reinsert 行为不同。当前 vLLM Optimization 文档对 chunked prefill 下的 decode 优先进行了说明；TTFT、后续 token latency、吞吐和公平性之间存在负载相关的取舍，不存在由这些资料支持的全局最优顺序。
4. **计算进度与 block capacity 是不同状态。** Prefix hit 可降低新请求本轮需计算的 token 数，但被引用 blocks 仍占用 KV pool。一个 decode input 可能只含一个 token，却在逻辑 block 边界需要申请新物理块。正文用两种预算分别追踪它们。
5. **计划、执行成功、输出采样应使用不同边界。** Chapter-level 教学契约将 num_computed_tokens 定义为 KV 已真实存在的连续 token 前缀长度；计划中的 token 不能提前算成已完成，采样出的 output token 也不能仅因已发送就视为 KV 已写入。这是本章对小型 engine 的状态抽象，不声称它是所有 runtime 字段的统一语义。
6. **失败路径需要按执行阶段回滚。** 预留失败、BatchBuilder 失败、GPU forward 执行失败与 OutputProcessor 失败可能拥有不同的设备写入状态。不能假定 host 异常返回就表示设备不再写入；具体同步或 deferred-free 行为须查目标框架和执行后端。
7. **性能结果需要目标 workload 验证。** prefix hits、token budget、block occupancy、preemption、TTFT、inter-token latency 和 queue wait 共同影响结果。单项 hit rate 或 throughput 不足以描述请求体验；本次没有本地测量或比较。

## 来源及实际支持范围

| 来源 | 版本/类型与阅读日期 | 支持内容 | 不支持的推断 |
| --- | --- | --- | --- |
| [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/) | vLLM rolling official documentation；2026-12-09 | V1 process responsibilities；single token-budget scheduling across running/waiting；no separate prefill/decode phases；FCFS/Priority and preemption outlines | 所有 runtime 或所有 vLLM release 的恒定实现、策略与默认值 |
| [Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization/) | vLLM rolling official documentation；2026-12-09 | KV shortage preemption/recompute；chunked prefill；decode-prioritizing policy and tuning tradeoffs | 某参数值对任意模型、硬件或 workload 都最优 |
| [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu) | Yu et al., OSDI 2022 paper；2026-12-09 阅读 | autoregressive iteration execution and iteration-level scheduling motivation | 当前 vLLM/SGLang 的内部代码组织或普遍性能结果 |
| [Inside vLLM: Anatomy of a High-Throughput LLM Inference System](https://vllm-project.github.io/2025/09/05/anatomy-of-vllm.html) | vLLM engineering blog, 2025-09-05；2026-12-09 阅读 | 用 token/block 轨迹讲 continuous batching、chunked prefill 和 prefix reuse | 其他 framework 的实现契约与通用收益 |
| [vLLM internals](https://mseyfi.github.io/llm-vlm/inference/vllm-internals.html) | LLM and VLM course；页面对齐 vLLM v0.32.0；2026-12-09 阅读 | 交互式 scheduler 轨迹、token budget、prefix hit、preemption 与 block pool 的教学讲法 | 特定课程示例的数值和策略可外推到生产环境 |
| [vLLM Prefix caching design](https://docs.vllm.ai/en/stable/design/prefix_caching/) | vLLM rolling design documentation；2026-12-09 | cache block/ref/free-queue 生命周期与 request mapping | 章节采用的显式 cache-reference 约定就是 vLLM 唯一 ref-count 语义 |

## 检索和未验证事项

检索词包括：vLLM V1 scheduler token budget running waiting prefix caching preemption；Orca iteration-level scheduling serving paper；chunked prefill decode priority TTFT inter-token latency；vLLM scheduler execution trace course notes。

本次复读了当前 vLLM architecture 与 optimization 文档、Orca 论文页面、vLLM 工程团队讲解文章和 v0.32.0 教学轨迹；结合既有 request scheduling flow、continuous batching、prefix cache 和 preemption 证据记录。

没有运行 teaching engine、真实 vLLM 或 GPU forward；未测试异步 scheduler overlap、block reservation rollback、forward partial failure、KV ref leaks、TTFT、TPOT、queue time 或吞吐。正文的 SchedulePlan 和提交顺序是教学接口，不表示目标框架已有相同公开 API。

