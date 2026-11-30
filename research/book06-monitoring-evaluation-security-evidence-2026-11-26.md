# 第六册第十一章动态资料复核（2026-11-26）

本记录只保存本轮对动态可观测性定义和指标口径的核对结果。页面内容会继续变化，实际接入时仍须按部署的 instrumentation 与 runtime 版本复核。

## 核对结果

1. OpenTelemetry GenAI span 约定仍标记为 `Development`。当前约定建议默认不采集系统指令、用户输入和模型输出；需要内容时须显式开启采集。内容若外置存储，约定本身不规定 URI 方案、数据布局、留存期限或访问机制，因此应用仍须单独实现权限和生命周期管理。
2. OpenTelemetry GenAI metrics 约定仍标记为 `Development`。`gen_ai.server.time_to_first_token` 是按请求记录的 histogram，针对成功响应；`gen_ai.server.time_per_output_token` 也针对成功响应，语义为首 token 之后的请求耗时除以其余输出 token 数。两者的约定口径属于 server 侧，不能直接当作客户端完整等待时间。
3. vLLM 当前 metrics 文档将 server-level 状态指标与 request-level 指标分开。当前记录的 request-level 指标包括 TTFT、ITL、TPOT、E2E、prefill 与 decode 等。TPOT 对输出 token 数不超过 1 的请求记为 0；`vllm bench serve` 的 TPOT 汇总则排除这些请求，所以两者可以不同。ITL 按相邻流式输出事件计时；多 token 合并在一个输出事件时，它和 request-level TPOT 也会不同。
4. vLLM benchmark CLI 文档说明 `vllm bench serve` 的 TTFT 是客户端测量；启用 per-request metrics 后可额外保留服务端排队时间和 server TTFT。客户端 TTFT 还包含 tokenizer、模板处理、多模态预处理、detokenization 和传输等前后端开销。启用 per-request metrics 会增加服务端 CPU 开销，尤其在高并发时，适合诊断运行，不宜未经评估就当作性能基准。

## 一手来源

- [OpenTelemetry GenAI span conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)
- [OpenTelemetry GenAI metrics conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md)
- [vLLM Metrics](https://docs.vllm.ai/en/latest/design/metrics/)
- [vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/)
