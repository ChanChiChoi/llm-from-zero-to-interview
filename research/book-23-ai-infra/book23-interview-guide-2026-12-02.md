# 第23册第59章研究记录：AI Infra 面试问答边界与当前实现口径

研究日期：2026-12-02。本文记录本次为面试问答中易变化或易混淆的实现事实核验，不记录章节修改日志或进度。

## 核心发现

1. **Kubernetes gang scheduling 的状态应写到版本/功能层级。** Kubernetes v1.37 的 Gang Scheduling 页面标记核心 PodGroup/gang 功能为 Beta、默认关闭，需要在相关组件启用 `GenericWorkload`。Kubernetes Job 文档把 `WorkloadWithJob` 集成标为自 v1.36 起 Alpha、默认关闭。面试回答不能把“原生 Job 自动保证分布式 gang”当成无条件事实。[Gang Scheduling](https://kubernetes.io/docs/concepts/scheduling-eviction/gang-scheduling/)、[Jobs: Integrate with Workload APIs](https://kubernetes.io/docs/concepts/workloads/controllers/job/)
2. **通用 Job 控制器可能创建重复 Pod。** Kubernetes Job 文档说明在节点故障、kubelet 重启或 Pod eviction 等情况下，同一 index 可能启动多个 Pod，最终由 Job controller 处理完成计数和清理。这说明训练应用、模型注册、账单/实验记录等外部副作用仍需幂等与平台级 attempt 身份。[Kubernetes Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/)
3. **分布式训练诊断有具体工具，但诊断设置也有边界。** 当前 PyTorch `torch.distributed` 文档说明 `TORCH_DISTRIBUTED_DEBUG=DETAIL` 可提供集体通信同步/形状检查和更详细错误上下文；PyTorch distributed debug HTTP server 标为实验性且仅适合可信网络。问答应从 rank/collective 的最早异常定位，而不是只等全局 timeout。[PyTorch Distributed](https://docs.pytorch.org/docs/stable/distributed.html)
4. **vLLM 将 request-level TPOT 和 inter-token latency 分开。** 当前 vLLM metrics 文档列出 `time_to_first_token_seconds`、`request_time_per_output_token_seconds` 和 `inter_token_latency_seconds`。请求级 TPOT 的文档计算式为 `(end-to-end latency - TTFT) / (number of output tokens - 1)`，不超过一个输出 token 时记录为 0；inter-token latency 测量相邻流式输出之间的间隔，只有输出 chunk 与 token 情况满足特定条件时才近似 TPOT。[vLLM metrics design](https://docs.vllm.ai/en/latest/design/metrics/)、[vLLM production metrics](https://docs.vllm.ai/en/stable/usage/metrics/)
5. **vLLM 提供请求队列、KV cache、prefill/decode 等运行指标。** 如 `request_queue_time_seconds`、`request_prefill_time_seconds`、`request_decode_time_seconds`、`kv_cache_usage_perc` 等可用于回答运维面试题；它们是 vLLM 某版本的产品指标，不是不同 runtime 的统一命名标准。[vLLM production metrics](https://docs.vllm.ai/en/stable/usage/metrics/)
6. **vLLM Automatic Prefix Caching 的收益只对应复用的前缀计算。** 它要求请求有相同 tokenized prefix；当前文档指出它减少 prefill 计算，不直接减少生成阶段的 decode 工作。命中收益取决于重复前缀比例和负载组成。[vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
7. **GenAI telemetry convention 和敏感内容仍需核对版本。** 当前 OTel GenAI conventions README 标为 Development；span 指南建议默认不采集 instructions/input/output，可显式 opt in，或通过引用将内容放到单独受控存储。正文不应声称其已是稳定、所有 SDK 默认支持的统一格式。[GenAI conventions status](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/README.md)、[GenAI spans](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)
8. **SLO burn rate 由 SLO 和预算窗口推导。** Google SRE 的例子展示 burn rate 相对目标消耗错误预算，告警阈值取决于服务窗口、可接受预算消耗和响应能力；文中示例不能照抄成普遍目标。[Google SRE: Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/)

## 正文边界

- 面试答案是结构示例，不说明读者曾在生产中实现或验证过系统；实践经验需明确标注。
- QPS、tokens/s、TTFT、request-level TPOT、inter-token latency、GPU 利用率、质量分数和成本属于不同测量对象，应按来源、分母、窗口和请求分布解释。
- KV cache 近似公式需限定为未考虑块分配、共享前缀、压缩、特殊注意力和设备切分的估算；不能代替目标 runtime 的显存测量。
- SLO 和错误预算要声明 good event、合格请求分母与窗口；不能给训练批作业直接套用在线服务公式。
- Gang scheduling 和集成成熟度会随 Kubernetes 版本演进，部署或面试前要核对目标版本、feature gate 与控制器路径。

## 公式来源补充

- Hoffmann et al. 的 Chinchilla 工作使用 `6ND` 近似讨论 dense Transformer 训练 FLOPs；该近似不替代具体 attention/MoE/实现配置下的运行测量。[arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
- PagedAttention 论文分析每层 Key/Value 的缓存以及按 block 管理的内存分配/共享；面试中的 `2 × layers × sequences × tokens × KV heads × head dimension × bytes` 是未计入压缩、共享、特殊注意力和设备切分的容量粗估。[arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
