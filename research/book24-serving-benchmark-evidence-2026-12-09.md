# 第二十四册第五十三章：Serving Benchmark、指标与调参证据记录

检索日期：2026-12-09

## 研究问题与范围

本轮核对 serving benchmark 的测量层次、用户侧指标定义、到达负载模式、缓存与 warmup 对复现实验的影响、分位数可信度、SLO goodput 和参数扫描做法。目标是为初学者建立能复现、能解释结果、能定位偏差的实验闭环。

本记录只归纳公开工具文档、基准规范和指标定义；没有运行任何服务、压测工具或 GPU 实验，也不对工具之间的性能作比较。

## 主要发现与证据边界

1. **Benchmark 的测量边界要与问题相匹配。** 当前 vLLM 文档区分模型 forward、feature/regression 和在线 serving benchmark；SGLang 文档区分在线 serving、单 batch server、离线 engine throughput 和 model-runner profiling。它们把不同的客户端、HTTP、scheduler、engine 和 kernel 开销放进计时范围，不能把结果当作同一类数据直接对比。
2. **指标名称相同不代表统计口径相同。** vLLM 文档分别定义请求级 TPOT 和相邻 streaming 输出间的 ITL；当一个输出 chunk 携带多个 token 时，两者差别尤其明显。NVIDIA GenAI-Perf 按 response chunk 记录 ITL，并按 benchmark window 汇总 output-token 和 request throughput。报告应写测量起止点、计算口径和分母，不能只写缩写。
3. **测量负载要描述到达速率和并发限制。** 当前 vLLM serving benchmark 支持 request rate、burstiness 和 max concurrency，并可单列 client queue time；MLPerf Server 场景按 Poisson 到达发请求，Single Stream 则等待前一个请求完成后再发下一个。这些标准说明不同负载模式回答不同问题，不证明某一个模式永远最接近生产流量。
4. **负载生成器自身可能改变结果。** 若负载客户端来不及按计划发请求，真实 offered load 会偏离配置。正文建议记录计划到达与实际发送的时间，并把客户端排队、网络和服务器排队分开，避免把客户端积压算成引擎性能。
5. **重复实验需控制缓存和启动状态。** vLLM v0.34.0 文档指出，在同一服务上重复运行可能复用 prefix cache 并提高测得吞吐；可显式区分 cold/warm 场景、重置缓存或设计共享前缀工作负载。vLLM sweep 文档支持 warmup 并默认每个参数组合重复三次；这些是该工具的行为，不构成所有实验的固定样本数要求。
6. **只报告完成吞吐会隐藏不满足服务目标的请求。** SGLang serving benchmark 将 raw throughput 与按 TTFT、TPOT、E2E SLO 筛选出的 request goodput 分开，并将失败请求算作 SLO 未达成。选择哪种 SLO 必须来自目标服务契约，不能把示例阈值当成通用标准。
7. **尾分位数需要足够样本并给出边界。** MLPerf 规则按场景定义 tail latency 和测试条件，并说明少量 query 会提高估计方差。工程报告至少要提供请求数、错误/取消/超时数、观测窗口和重复结果；没有充足样本时不要把单次 p99 当作稳定结论。

## 来源及实际支持范围

| 来源 | 版本/类型与阅读日期 | 支持内容 | 不支持的推断 |
| --- | --- | --- | --- |
| [vLLM Benchmark CLI](https://docs.vllm.ai/en/v0.34.0/benchmarking/cli/) | vLLM v0.34.0 官方文档；2026-12-09 | 在线 serving 指标定义、不同 benchmark 边界、request-rate/burstiness/concurrency、client queue、prefix cache 对重复试跑的影响 | 其他工具版本的完全相同 CLI、命名或指标语义；任意业务的合适负载参数 |
| [vLLM Parameter Sweeps](https://docs.vllm.ai/en/v0.34.0/benchmarking/sweeps/) | vLLM v0.34.0 官方文档；2026-12-09 | 多参数组合、warmup、重复运行及结果保存的工具行为 | 三次重复对所有系统都足以证明统计显著性 |
| [SGLang Bench Serving Guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/developer_guide/bench_serving.mdx) | SGLang main branch 官方文档；2026-12-09 | 在线指标、数据集/合成输入、request goodput 和 SLO 统计 | 未固定 commit 的字段将长期不变；示例 SLO 可通用于所有产品 |
| [NVIDIA GenAI-Perf](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html) | NVIDIA 官方工具文档；2026-12-09 | TTFT、response-based ITL、request latency、按 benchmark duration 计算的 throughput 等定义 | 与 vLLM/SGLang 指标统计方法必然相同 |
| [MLPerf Inference Rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) | MLCommons 官方 benchmark 规则主分支；2026-12-09 | Single Stream、Server/Interactive、Offline 等场景到达模式与尾延迟门槛，样本数与 percentile 估计注意事项 | 通用 serving 服务必须采用 MLPerf 的时长、阈值或 workload |

## 检索与未验证事项

检索词包括：vLLM serving benchmark TTFT TPOT ITL throughput；SGLang benchmark serving goodput；MLPerf Server Poisson query generation tail latency；NVIDIA GenAI-Perf metric definitions。

未测量网络、tokenizer、客户端限流、服务端 queue、scheduler、模型执行和输出协议各自的延迟贡献；未验证不同框架对多 token stream chunk、失败请求、空响应或取消请求的精确处理；未测试数据集代表性、置信区间、缓存 reset、生成确定性、吞吐饱和点或任何调参收益。章节中的实验方案是可操作的检查框架，不是对特定服务的 benchmark 结论。
