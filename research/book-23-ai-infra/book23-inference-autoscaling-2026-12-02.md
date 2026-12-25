# 第 23 册第 32 章：推理平台自动扩缩容研究

## 检索范围

- 日期：2026-12-02。
- 主题：Kubernetes/HPA 与事件驱动扩缩容、LLM serving 负载和 SLO 指标、容量校准、冷启动、scale-to-zero、多模型/多阶段编排。
- 资料类型：Kubernetes、KEDA、Knative、vLLM、NVIDIA Triton 和 Google SRE 官方文档；NVIDIA 工程团队技术文章；2026 年 LLM serving autoscaling 论文。
- 检索方式：英文检索词围绕 Kubernetes HPA algorithm stabilization metrics、KEDA ScaledObject queue cooldown、vLLM serving metrics queue KV cache TTFT TPOT、LLM inference autoscaling token throughput cold start、disaggregated LLM inference per-role autoscaling；阅读官方文档相关章节、原论文摘要/实验设置和工程文章正文。
- 本记录用于支持机制和边界，不构成生产容量基准；没有本地硬件压测或线上流量数据。

## 发现与证据边界

### HPA 比例控制及约束

- Kubernetes HPA 的基本建议按当前副本数乘以“当前指标/目标指标”的比例得到，并受容差、指标来源、Pod readiness、缺失指标、副本边界和 scale behavior 影响。多指标分别计算副本建议，再由控制器按其规则选择；指标不可用时并非总能安全地缩容。公开算法只支持比例建议机制，不证明任何 LLM 指标与副本数线性相关。来源：[Horizontal Pod Autoscaling](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)。
- Kubernetes v1.37 官方发布文章说明 HPA 的 scale-to-zero 能力为 Beta，可依赖合适的 object/external metric 唤醒；Kubernetes Service 不在零个 ready Pod 时为同步 HTTP 请求保存缓冲，适合可等待的 durable queue 的场景与在线请求路径不同。版本和发布阶段需在正文明确限定。来源：[Kubernetes v1.37: Scale Workloads to Zero with HorizontalPodAutoscaler](https://kubernetes.io/blog/2026/09/02/kubernetes-v1-37-hpa-scale-to-zero-beta/)。

### 触发器、队列与服务并发

- KEDA ScaledObject 提供触发器、polling interval、min/max replica 和 cooldown 等配置；当前文档说明 cooldownPeriod 只控制向零副本缩容，1 到 N 的伸缩由 HPA 负责。不能把该参数误称所有规模变化的统一冷却时间。来源：[KEDA ScaledObject specification](https://keda.sh/docs/2.21/reference/scaledobject-spec/)。
- Knative 区分软目标并发和硬上限并发。软目标可在突发时被超过；达到硬上限后额外请求缓冲等待，低硬上限可能降低吞吐并引起更多冷启动。此材料支持“并发 target 与 hard cap 不同”的实现边界，不等于 LLM 最佳并发数。来源：[Configuring concurrency](https://knative.dev/docs/serving/autoscaling/concurrency/)。
- Kubernetes Pod 终止时会进入宽限期并更新 EndpointSlice 的 terminating/ready/serving 状态；应用若要排空连接或完成长请求，还需结合运行时行为实现。来源：[Termination of Pods](https://kubernetes.io/docs/concepts/workloads/pods/pod-termination/)、[EndpointSlices](https://kubernetes.io/docs/concepts/services-networking/endpoint-slices/)。

### LLM 服务观测口径

- 当前 vLLM 指标文档列出运行中/等待中/交换状态请求、KV block 使用率、prompt/generation token、队列时间、拒绝、TTFT、ITL、request-level TPOT 和端到端延迟。ITL 是相邻流式输出事件间隔；TPOT 是按请求记录的平均输出 token 时间，两者的观测事件与聚合权重不同。字段是版本化运行时示例，不是通用平台指标标准。来源：[Metrics - vLLM](https://docs.vllm.ai/en/latest/design/metrics/)。
- NVIDIA Triton 23.50 指标文档说明 request/queue duration 等延迟计数器是累计时长；可选 summary 提供滑动窗口分位统计且当时标为实验特性。原始 counter 不能直接当作延迟分位数或瞬时队列水位。来源：[Metrics - Triton Inference Server 23.50](https://docs.nvidia.com/deeplearning/triton-inference-server/archives/triton-inference-server-2350/user-guide/docs/user_guide/metrics.html)。
- Google SRE 将 latency、traffic、errors、saturation 作为服务监控信号，并建议按最受限资源观察饱和；容量比率应通过负载测试校准，过载场景需要排队、动态超时、降级或 load shedding。来源：[Monitoring Distributed Systems](https://sre.google/sre-book/monitoring-distributed-systems/)、[Production Services Best Practices](https://sre.google/sre-book/service-best-practices/)、[Handling Overload](https://sre.google/sre-book/handling-overload/)。

### 规模单元和预测控制的工程/研究例子

- NVIDIA 工程文章介绍分离 prefill、decode 和 router 后，各角色具有不同资源画像，可独立伸缩；但需协调跨角色比例、拓扑和依赖。文章还列举 llm-d 与 Dynamo 的应用级 autoscaler 设计。它是特定生态与实现的工程说明，不能外推为所有平台的必备组件或性能收益。来源：[Deploying Disaggregated LLM Inference Workloads on Kubernetes](https://developer.nvidia.com/blog/deploying-disaggregated-llm-inference-workloads-on-kubernetes/)。
- 2026 年 arXiv 论文《An Approximate Queueing Model of LLM Inference Serving for SLO-Driven Autoscaling》提出在给定假设下用近似排队模型直接考察 TTFT/ITL 目标，并在特定 H100/vLLM、两种模型和实验负载上验证。结果受其模型、负载、版本和实验环境限制，适合作为研究方向，不是通用公式或生产 SLA 保证。来源：[arXiv:2609.20957](https://arxiv.org/abs/2609.20957)。
- 2026 年 arXiv 论文《Decomposing Predictive Kubernetes Autoscaling for Large Language Model Serving Under Long Startup Delays》研究启动时延下的预测扩缩容，并在指定 Qwen2.5-7B/A100/vLLM 集群环境测试。它支持“反应式控制可能受启动延迟限制”和“需针对负载/冷启动验证前瞻信号”的研究问题，不支持把论文中的具体时延或百分比当作平台普遍数值。来源：[arXiv:2609.20874](https://arxiv.org/abs/2609.20874)。

## 可支撑的正文结论

- 副本数量本身不是容量；需把 demand、每副本在目标 SLO 下的实测容量、启动后可路由时间和集群可供给容量结合起来。
- QPS 不能表达请求长度差异；输入/输出 token、活跃请求、上下文与队列信号可补充工作负载画像，但应依据具体 runtime 和采集口径解释。
- GPU utilization、KV/cache pressure、queue、latency、errors 分别反映不同状态，不存在跨模型/硬件/版本通用的单一触发阈值。
- 扩缩容是带观测与执行延迟的反馈控制；按负载测试校准容量，验证预测误差、稳定性、冷启动、SLO、资源和成本。
- Scale-to-zero、KEDA cooldown、Knative concurrency、运行时 metric 字段和分阶段 autoscaler 均属版本/实现特定行为，应标出适用范围。

## 未验证边界

- 未用本地集群、GPU 或模型运行任何 capacity test；本章教学数字只用于演算。
- 没有同等条件下的跨模型、runtime、GPU、云厂商或调度器基准，不能导出通用 tokens/s、冷启动时间、阈值、扩容收益或成本节省。
- 论文和厂商文章的实验/实现结论只适用于各自报告的环境；本文不据此推荐某个预测算法或控制器。
- Kubernetes 及 runtime 文档随版本更新；涉及具体参数或指标名时需按部署版本复查。
