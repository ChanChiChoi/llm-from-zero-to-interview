# 第六册第十二章动态资料复核（2026-11-26）

本记录只保存本轮复核的动态产品口径及一项近期路由研究。官方文档用于确认接口或实现定义；成本与性能是否成立仍需在目标任务、版本和硬件上测量。

## 核对结果

1. **OpenAI Prompt Caching**：当前指南将缓存解释为对可复用渲染前缀 KV 状态的复用，减少重复前缀处理；不会替后续新 token 生成答案。usage 中应分别读普通输入、`cached_tokens` 和缓存写入 token 类别。缓存写入是适用的计费类别，不应再作为附加费重复加算；读写倍率、TTL、缓存断点和可缓存长度会随模型/接口变化。缓存 token 仍受 token rate limit 约束。该口径只适用于对应 OpenAI API 合同。
2. **vLLM Prefix Caching**：当前 APC 文档说明共享前缀可复用 KV 状态、跳过重复 prefill；它不减少新回答的 decode。没有共享前缀，或请求耗时主要花在生成时，收益会小。
3. **vLLM Speculative Decoding**：当前文档把主要适用场景表述为中低 QPS、memory-bound 负载，并列出 draft model、MTP、EAGLE、n-gram、suffix 等实现路径。方法支持和参数依赖具体 vLLM 版本；接受率不能单独代替目标模型、硬件、并发下的 GPU 时间、延迟与质量测量。
4. **Kubernetes HPA**：配置多项指标时，控制器分别计算副本建议并选择最大建议值；缩容稳定窗口、指标缺失和未就绪 Pod 会影响实际行为。因此使用队列或 KV 指标扩容时，还须部署相应的指标 API/adapter 并检查冷启动。
5. **KServe 0.20 WVA**：官方 `LLMInferenceService` 文档说明 WVA 可依据 KV 利用率、队列深度和请求饱和度做推理负载扩缩容，并由 HPA 或 KEDA 执行副本建议；prefill/decode 解耦部署可以有独立 prefill scaling。这个能力绑定 KServe 的 `LLMInferenceService` 和配置，不能泛化为任意 Kubernetes 服务的默认行为。
6. **Dynamic LLM Routers are Often Misguided（arXiv v1，2026-10-02）**：作者在 17 个 benchmark、8 个类别、6 个商业路由器和 14 个设置中，报告没有一个路由器超过“在相同成本下从两个选定模型中随机选择”的对照。论文明确限制为单轮、英文 benchmark，且每个模型对每题只生成一次；其结果不能直接推出多轮 Agent 或生产路由器普遍无效。本章引用时保留了这些外推边界。
7. **OpenAI reasoning/output usage**：官方 API 指南说明不可见 reasoning token 仍计入输出用量；reported output token 也可能包括用户看不到的格式/结构 token。这是 provider-specific usage 定义，不能套到其他 provider 的 usage 字段。

## 一手来源

- [OpenAI Prompt Caching](https://developers.openai.com/api/docs/guides/prompt-caching)
- [OpenAI Reasoning Models](https://developers.openai.com/api/docs/guides/reasoning)
- [OpenAI Token Counting](https://developers.openai.com/api/docs/guides/token-counting)
- [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)
- [vLLM Speculative Decoding](https://docs.vllm.ai/en/latest/features/spec_decode/)
- [Kubernetes Horizontal Pod Autoscaling](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)
- [KServe 0.20 WVA Autoscaling](https://kserve.github.io/website/docs/0.20/model-serving/generative-inference/llmisvc/autoscaling/llmisvc-autoscaling)
- [Dynamic LLM Routers are Often Misguided (arXiv v1)](https://arxiv.org/abs/2610.02762v1)
