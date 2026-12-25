# SGLang Scheduler 设计：研究证据与版本边界

检索日期：2026-12-09  
目标章节：`book-24-llm-inference-engine/chapters/29-sglang-scheduler设计.md`  
范围：SGLang 当前 scheduler 的公开参数、调度策略、队列/显存调优、指标和相关系统能力。本文记录技术事实与来源，不记录章节修改进度。

## 核心结论

1. Scheduler 的教学模型可以描述为：维护请求队列和状态，根据本轮可用资源安排 prefill/decode 工作，再把计划交给模型执行。当前 SGLang 主分支的实现比这一模型复杂得多，包含额外组件、模型/硬件分支与不同运行模式；章节只讲稳定职责，不把伪流程说成精确源码执行顺序。
2. 当前 Server Arguments 文档列出 `--max-running-requests`、`--max-queued-requests`、`--max-prefill-tokens`、`--chunked-prefill-size`、`--schedule-policy` 和 `--schedule-conservativeness` 等参数。它们控制不同边界，不能合并成一个通用的“sequence/token/KV budget”配置项。
3. 当前官方文档的 `--schedule-policy` 表包括 FCFS、LPM、DFS-weight、HRRN、shortest-prefill-first、UniBoost 等选择；调度策略可为 cache-aware 或 cache-agnostic，且默认值和可选项可能改变。LPM 只是其中一种策略，不应把 cache hit 优先写成所有版本的固定行为。
4. 当前调优文档建议结合队列数、KV token usage 和 request retraction 观察接纳/显存压力；`schedule-conservativeness` 的具体建议值与内部估算会随版本变化。文中采用“检查症状—查相邻指标—按工作负载小步验证”，不照搬文档示例数值作为通用阈值。
5. Prefill 和 decode 对延迟的影响可以用 TTFT 与后续 token 延迟分开观察；chunked prefill 可改变长 prompt 的处理粒度，适用性、性能和默认值依赖模型、backend 和负载。
6. Grammar-constrained decoding、streaming、abort 和 frontend program 分支都会影响请求执行成本或生命周期。当前公开资料说明了受约束输出与 frontend 的用途，但并不意味着所有版本的 scheduler 都把每种约束以同一种字段纳入调度成本模型。

## 来源与证据

| 来源 | 证据等级 | 支持内容 | 限制 |
|---|---|---|---|
| [SGLang Server Arguments](https://docs.sglang.io/docs/advanced_features/server_arguments.md) | A：项目官方滚动文档 | 当前列出运行/排队请求上限、最大 prefill tokens、chunked prefill、调度策略与保守度等参数；当前策略列表包含 FCFS、LPM、DFS-weight、LOF、HRRN、shortest-prefill-first、UniBoost 等 | 默认值、字段和运行限制会变；不能把一个策略样本概括为所有部署默认行为 |
| [SGLang Hyperparameter Tuning](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning.md) | A：项目官方滚动文档 | Offline batch tuning 章节用 queue length、token usage 和 KV retraction 诊断接纳过保守或显存压力；解释 conservativeness 与 KV 保留估算的关系 | 页面中的队列范围、示例值和估算算法不宜直接用作其他负载的 SLA 阈值 |
| [SGLang Production Metrics](https://docs.sglang.io/docs/references/production_metrics.md) | A：项目官方滚动文档 | 当前列出运行/等待请求数、token usage、TTFT、端到端延迟和请求级 TPOT 等 Prometheus 指标 | 指标名、标签、口径与采集方式按部署版本核对；客户端端到端计时可能覆盖更多链路 |
| [SGLang `schedule_policy.py` 当前主分支](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_policy.py) | A：项目官方主分支源码 | 当前源码把 LPM、DFS-weight、HRRN、shortest-prefill-first、UniBoost 列为 cache-aware policy；另有 FCFS、LOF、random、routing-key 等 cache-agnostic policy；部分策略会计算前缀匹配并以 uncached work 排序 | 主分支是不断变化的实现样本，不是跨版本接口合同 |
| [SGLang `scheduler.py` 当前主分支](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler.py) | A：项目官方主分支源码 | 当前 scheduler 结合请求队列、Radix/Unified cache、chunked prefill、组件、调度指标和不同模型执行路径 | 文件规模、组件划分和调用顺序变化快；章节不将其简化图冒充逐行源码解释 |
| [SGLang Structured Outputs 文档](https://docs.sglang.io/docs/advanced_features/structured_outputs.md) | A：项目官方滚动文档 | 当前支持 JSON Schema、regex、EBNF 等约束与多种 grammar backend | 约束能力和性能依赖 backend/版本；不能据此断定每种 grammar 有统一调度成本 |
| [NeurIPS 2024 SGLang 论文记录](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html) | A：同行评审会议论文 | 系统由 frontend language 和 runtime 组成，frontend 提供 generation/parallelism primitives；runtime 使用 RadixAttention 等优化执行复杂 LLM programs | 论文主要说明设计动机与其报告实验；不直接证明当前版本的具体策略与性能 |
| [SGLang Attention Backend 文档](https://docs.sglang.io/docs/advanced_features/attention_backend.md) | A：项目官方滚动文档 | backend 支持与 page size、模型、硬件有关；KV prefix cache 的复用粒度受完整 cache page 等条件影响 | 当前支持矩阵需按目标硬件/backend 复核 |

## 章节修订约束

- 把“budget”解释成容量检查思路，不把 token、请求数、KV 容量混成一个实际配置参数。
- 对 Decode-first、prefill 配额、cache-aware admission 和 aging，区分调度设计选项与当前固定默认行为。
- 用一个请求队列案例讲清 prompt 长度、可复用前缀、未命中输入和 KV 余量的区别；数字仅用于演示。
- 调优建议先观察等待队列、TTFT、后续 token 延迟、KV usage 和 retraction，再小步改参数；不照搬某一硬件/文档的队列阈值。
- 将 structured output 的额外工作、abort 清理和 streaming 平滑作为生命周期/成本考虑，不声称它们在每一版调度器内部都用同一种 cost model。
- 伪代码章节改为可用于排障的每轮检查清单，不呈现会被误认为真实 SGLang 实现的可执行伪实现。
