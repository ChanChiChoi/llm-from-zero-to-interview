# 第六册监控、评估与安全研究（2026-12-09）

## 当前规范与接口边界

- OpenTelemetry GenAI span 约定建议默认不采集完整 system instructions、输入消息和输出消息；内容采集需要显式 opt-in。若通过外部存储引用内容，访问权限与留存规则仍由应用负责。
- OpenTelemetry GenAI metrics 页面当前仍标为 Development，建议提供 request-level duration、server-side TTFT/TPOT 等指标语义。约定尚在演进，应用需核实 instrumentation 记录的端点，并区分 server 与 client 的计时。
- vLLM 当前文档把 TPOT 定义为请求级、首 token 后的每输出 token 时间；ITL 则记录相邻流式输出事件的时间间隔。多 token 一次发出或聚合权重不同会使两者不同；生成不超过一个 token 的请求在 Prometheus TPOT 指标和 `vllm bench serve` 统计中的处理也不同。
- OWASP LLM01:2026 将 prompt injection 扩展到用户文本、检索内容、工具输出以及图像、音频、视频等输入；其术语将以绕过模型安全协议为目标的 jailbreak 归入 direct prompt injection。具体安全测试仍应记录数据来源、信任边界、危险目标和服务端动作结果。

## 评估方法的使用边界

- HELM 以共享场景和多指标提高模型结果的可比性，但作者明确记录了场景覆盖与可行性的取舍；公开 benchmark 不能代表目标业务流量。
- MT-Bench / Chatbot Arena 用于开放式回答偏好与 judge 研究，论文也指出位置、冗长、自我增强等 judge 偏差；偏好评分不能替代事实和权限校验。
- RAGAS 将检索上下文相关性、回答忠实度和生成质量拆分为多个评估维度；reference-free 不等于没有评估器误差。
- ARES 用合成训练样本构造轻量 judge，并用少量人工标注与 prediction-powered inference 校准估计。目标域人工样本需要具备代表性，不能把少量复核结果当作所有任务切片的通用修正。

## 来源

1. [OpenTelemetry GenAI span conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-spans.md)：官方动态约定，访问于 2026-12-09。
2. [OpenTelemetry GenAI metrics conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-metrics.md)：官方动态约定，访问于 2026-12-09；页面状态为 Development。
3. [vLLM Metrics](https://docs.vllm.ai/en/latest/design/metrics/) 与 [Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/)：官方动态 serving 文档，访问于 2026-12-09。
4. [OWASP LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/) 与 [Jailbreak Prompt Glossary](https://genai.owasp.org/glossary/jailbreak-prompt/)：官方动态安全术语资料，访问于 2026-12-09。
5. [HELM](https://arxiv.org/abs/2211.09110)、[MT-Bench / Chatbot Arena](https://arxiv.org/abs/2306.05685)、[RAGAS](https://arxiv.org/abs/2309.15217) 与 [ARES](https://aclanthology.org/2024.naacl-long.20/)：原始论文，分别支持评估覆盖、偏好 judge、RAG 维度拆分和人工辅助校准方法的讨论。

官方动态文档用于核对访问日的字段语义和风险分类；论文报告的是其指定任务、数据与评估协议下的方法及结果。目标服务仍需用自己的请求分布、权限边界和人工复核集形成发布证据。
