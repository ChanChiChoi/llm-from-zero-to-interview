# 推理服务故障诊断的指标边界与证据

检索日期：2026-12-02

## 发现

### vLLM 指标与服务器侧观测

当前 vLLM V1 指标设计文档分别列出服务器状态和请求分布：运行/等待请求数、KV cache 使用、准入拒绝、输入/输出 token 分布、TTFT、inter-token latency、per-request TPOT、端到端延迟、prefill/decode、队列时间等。文档提出服务器级信号帮助解释请求级信号。指标名称和支持情况属于 vLLM 当前实现，不能推断其他 runtime 有同名同义字段。

来源：[vLLM Metrics](https://docs.vllm.ai/en/latest/design/metrics/)

### vLLM 基准客户端口径

当前 `vllm bench serve` 文档指出，基准工具间指标术语未标准化，应比较测量点和公式。其客户端 TTFT 从发送请求到收到首个流式输出；ITL 是相邻流式输出之间的时间，并将所有请求的间隔样本聚合；TPOT 对每个请求计算 `(end-to-end latency - TTFT) / (output tokens - 1)`，再跨请求聚合。标准逐 token 输出时 ITL 与 TPOT 通常相近；speculative decoding 一次输出多 token 时，两者明显不同。客户端 TTFT 可近似拆成服务端队列、调度后到首 token 与前端/网络开销，后者还可能包括 tokenizer、模板、多模态预处理、detokenizer 和传输。启用 per-request 指标会带来服务端 CPU 开销，适合作为诊断数据而非无条件的性能基准。

文档同时提示重复运行基准可能复用 prefix cache 并抬高吞吐，故需控制或说明缓存状态。

来源：[vLLM Benchmark CLI：延迟指标与逐请求指标](https://docs.vllm.ai/en/latest/benchmarking/cli/)

### Triton 请求、队列和延迟指标

Triton 当前指标文档区分 request count、inference count 与 execution count；启用 batching 时它们不相等。pending request count 的范围从 Triton core 收到请求直到 backend model instance 开始执行，可能来自不同 scheduler/batcher 阶段，不能简单解释成全链路单一物理队列。失败原因包括 scheduler REJECTED、core CANCELED、backend 和 OTHER。request/queue latency counter 是累计时间；输入、推理和输出计算时间具有后端语境，且 cache 对是否计入计算阶段有影响。first-response histogram 需要显式启用，文档将其标为 experimental。

来源：[NVIDIA Triton Inference Server Metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html)

## 证据边界

- 上述资料验证的是当前官方文档公开的指标定义和配置语境，不证明任一具体部署已开启这些指标，也不保证不同版本间字段完全稳定。
- TTFT、first response、首 token、首 chunk、TPOT、ITL 等名称不能脱离采集点和公式直接横向比较。
- 文档没有给出可作为通用生产根因判据的 TTFT、KV 使用率、队列长度或 GPU 利用率阈值；本章不补造固定阈值。
- 延迟归因需与同一请求/负载切片中的阶段数据、版本事件和受控验证结合。单项相关指标不能独自证明根因。
- OpenTelemetry GenAI 语义约定入口已迁移至独立仓库；本章不把其视为所有服务均实现的统一推理性能指标方案。
