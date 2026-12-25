# 第六册第十三章动态资料复核（2026-11-26）

本记录用于保存本轮核对的系统实现与研究证据。文档状态和研究结果受版本、硬件、工作负载和论文评估方法限制。

## 核对结果

1. **Gateway API Inference Extension `InferencePool`**：当前 API 文档标示从扩展 v1.0.0 起 GA。InferencePool 配合 Endpoint Picker（EPP）按推理服务指标选择副本；文档举例包括 KV cache 利用率、待处理队列长度和活跃 LoRA adapter。此路由依赖该扩展的组件和模型服务协议，不是普通 Kubernetes Service 自带的 KV 感知行为。
2. **KServe 0.20 WVA**：当前版本文档说明 WVA 可使用 KV 利用率、队列深度和请求饱和度形成扩缩容建议，HPA 或 KEDA 作为 actuator 应用副本数；prefill/decode 分离时可独立配置 prefill scaling。行为绑定 LLMInferenceService、版本和相应指标接入。
3. **OpenTelemetry GenAI metrics**：当前 GenAI semantic conventions 仍标为 `Development`。文档区分 server request duration、server TTFT 和 server TPOT；约定中的测量语义不能替代客户端完整延迟，也不保证具体 exporter/runtime 已按相同边界实现。
4. **JITServe（NSDI 2026）**：论文研究交互流式、完整响应截止时间和多步骤复合请求等不同 SLO；其评估报告使用 16 张 NVIDIA A100、若干公开应用/模型、扩缩后的服务 trace 和特定截止时间。论文展示的 goodput 与资源收益不能外推到不同集群或通用生产系统。
5. **QoServe（ASPLOS 2026）**：论文提出共享池上的动态 chunking、混合优先级和过载时选择性降级；报告的 23% 容量提升与最多 2.4 倍 per-replica goodput 绑定论文的 workload、QoS 目标、基线和 A100/H100 配置。它支持“可研究共享资源池和服务等级一起调度”，不构成所有混合工作负载的性能保证。

## 一手来源

- [Gateway API Inference Extension: InferencePool](https://gateway-api-inference-extension.sigs.k8s.io/api-types/inferencepool/)
- [KServe 0.20 WVA Autoscaling](https://kserve.github.io/website/docs/0.20/model-serving/generative-inference/llmisvc/autoscaling/llmisvc-autoscaling)
- [OpenTelemetry GenAI metrics conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md)
- [JITServe, NSDI 2026](https://www.usenix.org/conference/nsdi26/presentation/zhang-wei)
- [QoServe, ASPLOS 2026](https://doi.org/10.1145/3779212.3790206)；[Microsoft Research 论文全文](https://www.microsoft.com/en-us/research/wp-content/uploads/2025/10/QoServe_CC_final_v2.pdf)
