# 第二十四册第五十五章：多 worker 与 request router 证据记录

检索日期：2026-12-09

## 研究问题与范围

本轮核对多副本与单副本多 GPU 的区别、外部/内部/混合负载均衡、router 的候选 worker 过滤与负载信号、prefix locality 与 load balancing 的取舍、worker admission 和重试边界。

本记录用于修订教学解释，不复刻任一 router 的源码或权重打分；没有部署多 GPU、多 worker 集群或测量路由性能。

## 主要发现与证据边界

1. **外部 router 看到的 worker 不一定等于一张 GPU。** vLLM 并行指南按单模型副本说明 TP/PP 多 GPU 部署；一个可路由目标可以是完整模型 replica，也可以是内部由多个 GPU 协作的 serving deployment。vLLM 数据并行文档还区分 internal、hybrid、external load balancing，说明负载均衡可能在 API server、节点入口或外部 router。
2. **Router 需要候选过滤、负载决策和准入三步。** SGLang sgl-router 文档列出 worker 能力、运行负载、KV 使用和 admission caps 等信号；worker 的队列遥测可能滞后一份 load report，因此文档使用 router 自己计数的 in-flight cap 补充 burst 保护。章节将估算值作为路由参考，最终 admission 仍由 worker 决定。
3. **Round-robin 是基线，不是成本感知策略。** 当前官方 router 方案提供 power-of-two（取样若干候选后比较负载）和 cache-aware 等方式。不同请求的 prompt、生成长度、KV 占用、worker 活动负载并不相同，按请求数轮转并不能确保工作量均匀。
4. **Sticky routing 与 cache-aware routing 不是无条件粘性。** SGLang 的 cache-aware 方案优先考虑 prefix owner，在其负载或 admission 不合适时回退到 load-aware worker；NVIDIA Dynamo 将可复用 KV overlap 与活动 prefill/decode load 合并评估，明确 cache-rich worker 也可能因负载高而落选。正文因此将 locality 和负载作为 trade-off。
5. **Cache 和 KV 容量是 worker 本地资源。** 单个 worker 当前 free blocks 不能只由整个集群的总 free blocks 推导；若请求被转到另一个 worker，它不自动拥有原 worker 的 KV blocks。路由指标和 capacity check 要按候选 worker 或可互通的资源池计算。
6. **重试边界与客户端已见输出有关。** SGLang sgl-router 当前 examples 将失败后、任何 response bytes 发出前的 retry 作为可选策略。生成已部分 streaming 后，透明重试可能产生重复或不连续输出；正文限定 retry 到无已发响应内容、原 attempt 已停止/隔离且请求语义可重试的边界，并要求显式失败后才结束 stream。
7. **Worker 健康与可承载请求是不同概念。** 心跳证明 worker 有响应，不证明队列、KV、目标模型或 adapter 仍可用。应分别检查健康、能力、负载快照时效和 per-worker admission，避免将过时遥测当作当前空闲状态。

## 来源及实际支持范围

| 来源 | 版本/类型与阅读日期 | 支持内容 | 不支持的推断 |
| --- | --- | --- | --- |
| [vLLM Parallelism and Scaling](https://docs.vllm.ai/en/v0.34.0/serving/parallelism_scaling/) | vLLM v0.34.0 官方文档；2026-12-09 | 单副本 TP/PP 选择和多 GPU serving 入口 | 任意硬件上 TP/PP 的性能优劣 |
| [vLLM Data Parallel Deployment](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment/) | 官方 stable documentation；2026-12-09 | internal/hybrid/external DP LB；内部 API server 调度信号及扩展边界 | 所有多 worker 部署必须采用某一种路由拓扑 |
| [SGLang sgl-router README](https://github.com/sgl-project/sglang/blob/main/sgl-router/README.md) | SGLang main branch；2026-12-09 | worker admission cap、in-flight 计数、load telemetry、policy 和 service discovery | 未固定 commit 的 flag/default 长期不变 |
| [SGLang sgl-router Architecture](https://github.com/sgl-project/sglang/blob/main/sgl-router/ARCHITECTURE.md) | SGLang main branch；2026-12-09 | cache/session-aware 与 power-of-two fallback、worker group 和 admission 关系 | 示例阈值适用于所有 workload |
| [SGLang sgl-router Examples](https://github.com/sgl-project/sglang/blob/main/sgl-router/EXAMPLES.md) | SGLang main branch；2026-12-09 | prefix affinity 与 load balancing 的取舍、response bytes 前的 retry 示例 | 所有请求在无 response bytes 时都可安全重试 |
| [NVIDIA Dynamo KV-aware Routing](https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/kv-aware-routing) | NVIDIA 官方 rolling documentation；2026-12-09 | 将缓存复用和活动 prefill/decode load 综合评分；路由与 KV 传输职责分离 | 某一个成本模型或路由产品的普遍最优性 |

## 检索与未验证事项

检索词包括：vLLM tensor parallel data parallel external load balancing；SGLang sgl-router cache-aware power-of-two admission retry；NVIDIA Dynamo KV-aware routing cache overlap active load。

未测量 round-robin、least-loaded、power-of-two 或 cache-aware routing 的性能；未部署 TP/PP/DP worker；未验证 worker load report 滞后、cache locality、router failure、worker restart、请求 retry、模型/adapter capability filtering 或 stream failure。教学策略只展示需要考虑的信号，不声称可直接复制为生产打分函数或通用阈值。
