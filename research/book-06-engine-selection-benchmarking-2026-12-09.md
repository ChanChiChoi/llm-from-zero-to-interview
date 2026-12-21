# 推理引擎选型基准口径（2026-12-09）

## 研究问题

第五章的选型演示需要说明：比较推理引擎时，如何把工作负载、延迟分位数、吞吐和证据状态放在同一套审计表中；未知测量值不能被误当作通过。

## 来源与证据

- [vLLM Benchmark CLI](https://docs.vllm.ai/en/stable/benchmarking/cli/)（官方动态文档，2026-12-09 查阅）：serving benchmark 报告输出 token 吞吐、TTFT、TPOT、ITL 等指标；文档说明重复压测可能因为 prefix cache 已被预热而抬高吞吐。
- [vLLM bench serve 参数](https://docs.vllm.ai/en/stable/cli/bench/serve/)（官方动态文档，2026-12-09 查阅）：支持用 trace 时间回放请求；goodput 可按 TTFT、TPOT、端到端延迟的 SLO 门槛筛选请求。
- [NVIDIA AIPerf Metrics](https://docs.nvidia.com/nim/benchmarking/llm/metrics)（官方 2.0.0 指标文档，2026-12-09 查阅）：给出 TTFT、端到端延迟、ITL/TPOT 和系统 TPS 的测量定义，并指出不同工具的指标口径可能不同。

## 适用边界

这些资料支持“锁定 workload 和测量定义，再比较延迟、吞吐与 SLO”的方法，不提供任一引擎在本项目上的性能结论。章节中的候选数据是合成教学值；实际比较还需固定模型、硬件、到达模式、缓存状态、质量集合和工具版本。
