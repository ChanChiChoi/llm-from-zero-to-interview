# 第十一册第四章推理平台：结构审视证据

审阅日期：2026-12-01

## 研究问题与检索范围

研究问题：推理平台系统设计需要哪些互相制约的负载、服务目标、GPU/显存状态、请求生命周期与运行控制决策；章节如何区分平台层决策、推理引擎实现、上层聊天/RAG 行为及模型路由/缓存策略。

本轮网页搜索词：`LLM inference platform system design interview serving system design TTFT TPOT KV cache scheduling architecture`、`MLSysBook LLM inference serving chapter scheduling KV cache system architecture`、`Meta engineering generative AI inference serving architecture model serving request scheduling`。随后打开系统设计教学样例、KV cache 系统综述，以及 vLLM 和 Kubernetes 当前文档。范围用于发现章级知识关系、教学组织样例和当前实现边界；搜索结果未提供可复核的公司面试题出处，未把“哪些公司会问”作为事实。

## 外部知识与组织发现

- **结构启发（综合推断）：** 两个系统设计教学样例都从交互式与离线负载、服务目标、容量假设开始，把 input/output token 工作量映射到 prefill/decode、KV 空间、调度、流式返回、扩缩容、故障和成本；一个样例还明确将训练流水线、RAG 及 CUDA kernel 开发排除在系统题范围之外。它们适合作为“系统级问题如何串起来”的样例，不证明唯一面试流程或普遍课程效果。
- 一篇 2026 年 KV 系统综述按 execution/scheduling（时间）、placement/migration（空间）、representation/retention（结构）整理服务期 KV 优化。**结构启发（综合推断）：** 该分类可用于检查 KV 相关内容是否覆盖执行时机、内存位置/迁移、表达与保留策略；它是综述作者的组织框架，不是公认标准，也不意味着每个维度都应在本章独立成节。
- vLLM 当前 `stable` 文档说明 Automatic Prefix Caching 可跳过重复前缀的 prefill，但不减少 decode token 生成时间；它的收益取决于重复前缀和负载阶段。量化支持表按实现与硬件列兼容性，并提醒支持表会变化。两者支持本文区分 prefill/decode、缓存对象和具体配置边界，不支持无条件性能或质量承诺。
- Kubernetes 官方文档定义 Device Plugin 对设备资源和拓扑信息的暴露方式；HPA 可根据 custom metrics 扩缩工作负载副本。**边界推断：** 这些通用编排原语本身没有定义模型 token 工作量、KV 水位、TTFT/TPOT 目标或模型质量门禁，需要推理平台提供相应指标与策略。

## 来源与支持边界

1. [LLM Inference System Design Interview: Continuous Batching, the KV Cache, GPU Memory, and Why Prefill and Decode Are Two Different Systems](https://www.systemdesign.academy/interview/design-llm-inference)，Roni Das，系统设计/课程材料，2026-09-22，阅读第 74–82、105–127、389、543、573–593 行。支持该作者的教学组织、负载指标关系和面试范围示例；页面中性能/硬件数字应按作者标注的 measured/illustrative 条件理解，不支持跨模型、硬件或引擎外推，也不证明其面试出现频率。
2. [Design GPU model inference serving](https://interviewsam.com/prepare/system-design/designs/gpu-inference-serving)，InterviewSam 系统设计练习页，访问日期 2026-12-01；页面未见具名作者或面试题原始出处。阅读第 9–47、110–131 行。支持一个练习样例如何声明功能/非功能需求、容量假设、范围外内容和 deep dives；公司名称、问法、GPU 数字及延迟/价格目标均不能作为独立验证事实。
3. [Towards Efficient Large Language Model Serving: A Survey on System-Aware KV Cache Optimization](https://arxiv.org/abs/2607.08057)，Jiantong Jiang、Peiyu Yang、Rui Zhang、Feng Liu，arXiv 预印本，2026-07-09，阅读摘要与引言第 0–4、15–23 行。支持作者对 KV serving 优化提出的 temporal/spatial/structural 综述分类；其分类是主题地图，不是标准，也不单独支持具体方法的性能收益。
4. [Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)，vLLM 官方 `stable` 文档，访问日期 2026-12-01，阅读第 547 行附近的收益说明。支持 APC 仅减少共享前缀的 prefill、不会减少 decode 工作及命中条件；`stable` 页面随发布变化，功能细节需要绑定部署版本。
5. [Quantization](https://docs.vllm.ai/en/stable/features/quantization/)，vLLM 官方 `stable` 文档，访问日期 2026-12-01，阅读第 532–558 行。支持当前兼容表按量化实现和硬件区分，并明确表格会变化；不能据表格推断目标模型的质量、延迟或容量已达标。
6. [Device Plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)，Kubernetes 官方文档，访问日期 2026-12-01，页面版本导航列出 v1.37；阅读设备插件、拓扑和监控说明（约第 963–1060、1186–1188 行）。支持设备插件向 kubelet 注册设备与拓扑信息；不定义模型推理资源账本或具体 GPU 调度策略。
7. [Horizontal Pod Autoscaling](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)，Kubernetes 官方文档，访问日期 2026-12-01，阅读 custom metrics 与 scale behavior（约第 971–980、1073–1114 行）。支持 HPA 可以读取 resource/custom/external metrics，并允许配置尺度变化行为；不说明哪些推理指标、目标窗口和副本就绪门槛适合某一模型服务。

## 待核边界

- 教学页面不能验证公司面试流程、性能数字或一般行业实践；方案中的 QPS、模型规格、SLO、GPU 容量和价格均需作为假设或按实际系统研究。
- `stable` 文档与 Kubernetes 网站会更新；记录只支持访问日期可见的功能和边界，不替代目标版本的部署校验。
- 本轮没有本地运行 vLLM、量化模型、Kubernetes 工作负载或基准测试。

## 正文精修补充核对（2026-12-01）

### 检索范围和词项

面向正文精修，目标读者为从零理解推理平台、但需要讨论工程取舍的读者。查询词包括：`site:docs.vllm.ai/en/stable automatic prefix caching chunked prefill scheduler quantization docs`、`site:kubernetes.io/docs device plugins horizontal pod autoscaling custom metrics`、`LLM inference serving production engineering blog queue TTFT TPOT prefill decode capacity serving`、`site:cloud.google.com architecture large language model serving autoscaling latency token throughput`。另直接打开了 Orca、PagedAttention、FlashAttention、Sarathi-Serve、DistServe、Mooncake、Speculative Decoding、SLOWeave 和 Kairos 的论文/出版页面以核对机制、版本和摘要边界。

### 本轮事实核对

- Red Hat Developer 2026-06-22 的分布式推理工程文章把工作负载与 TTFT、TPOT、请求/Token 吞吐、GPU 使用和 KV 命中一起讨论，并以 prefill/decode 的差异解释架构选择。它是工程讲解和作者经验，可帮助形成从业务目标进入系统方案的教学路线；不证明单一配置对所有集群最优。
- Orca OSDI 2022 原文解释生成服务中请求长度不同带来的静态 batch 等待问题，并提出 iteration-level scheduling 和 selective batching。其摘要所列模型与吞吐数字仅适用于论文实验，不用于本章容量承诺。
- Sarathi-Serve 原文讨论 fixed token budget、chunked prefill 和 decode 的调度取舍；本章只用来支持切分长 prefill、避免忽略 decode 干扰的机制说明，未外推其性能数字。
- PagedAttention 原文以页式映射管理动态增长的 KV，讨论减少碎片和共享状态；正文说明它仍需要 scheduler、block allocator 和生命周期配合，未把论文结果换算为通用请求容量。
- FlashAttention 原论文支持其 IO-aware exact attention 和减少 HBM 与片上 SRAM 之间访问的机制描述；它不是完整推理平台的排队或容量保证。
- DistServe 与 Mooncake 的论文用于说明 Prefill/Decode 解耦及 KV 中心化是特定系统设计选择。正文明确把网络传输、缓存局部性、流量和运维复杂度列入决定条件，没有把论文收益泛化为默认收益。
- vLLM 当前 stable 文档中 Automatic Prefix Caching 说明相同前缀可复用 KV、跳过共享前缀的 prefill；引擎参数文档公开了 chunked prefill、token 预算及 KV admission 相关配置。stable 页面是滚动版本；生产结论需绑定引擎版本和目标负载，正文未把开关存在当作收益证据。
- vLLM 当前 stable Quantization 文档列出实现和兼容范围，但目标模型的质量、延迟和容量仍须在目标硬件上验证。正文将质量回归放到分任务评估和灰度门槛中，不以格式名推断服务效果。
- Kubernetes 当前 Device Plugins 文档说明设备资源注册给 kubelet 的机制；Horizontal Pod Autoscaling 文档支持按配置的 resource/custom/external metrics 调整工作负载副本。它们不定义 token 预算、KV 水位、模型加载完成或 TTFT 服务目标，所以正文把模型级就绪门禁留在推理平台层。
- WHATWG HTML Living Standard（页面标注 2026-11-27 更新）描述 Server-Sent Events、EventSource 重连和 Last-Event-ID。正文将服务端的事件存储、重放、执行状态和计费列为应用责任，不把浏览器重连等同于推理续跑。
- SLOWeave 与 Kairos 的 2026 年 arXiv 页面用于进阶研究入口：前者讨论按 decode deadline 预测选择 prefill chunk，后者讨论解耦服务中的 prefill 转派。正文仅标为预印本选读；预测假设、运行时和论文负载限制不代表生产通用保证。

### 来源与支持范围

1. [Designing distributed AI inference: Core concepts and scaling dimensions](https://developers.redhat.com/articles/2026/06/22/designing-distributed-ai-inference-core-concepts-and-scaling-dimensions)，Fatih E. Nar、Yuchen Fama、Greg Pereira、Yuan Tang，Red Hat Developer，2026-06-22。阅读开篇及 Prefill/Decode 部分（页面约第 0–40 行）。支持文章自身对工作负载、服务目标与阶段取舍的工程组织方式；产品与模型数字不跨场景外推。
2. [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)，Gyeong-In Yu 等，USENIX OSDI 2022。阅读摘要。支持迭代级调度、选择性 batching 的论文说明；论文性能数据受实验条件限制。
3. [PagedAttention](https://arxiv.org/abs/2309.06180)，arXiv:2309.06180，2023-09-12 提交。阅读摘要。支持分页 KV 管理的提出动机和作者系统目标；不支持目标部署的请求容量预测。
4. [FlashAttention](https://arxiv.org/abs/2205.14135)，arXiv:2205.14135v2，2022-06-23 修订。阅读摘要。支持 IO-aware exact attention 和 HBM/SRAM 读写减少的机制；不支持在线服务整体 SLO。
5. [Sarathi-Serve](https://arxiv.org/abs/2403.02310)，arXiv:2403.02310v3，2024-06-17 修订。阅读摘要和方法概览。支持 chunked prefill 与 throughput/latency 取舍的研究方向；数值不跨模型/硬件使用。
6. [DistServe](https://arxiv.org/abs/2401.09670)，arXiv:2401.09670v3，2024-06-06 修订；[Mooncake](https://arxiv.org/abs/2407.00079)，arXiv:2407.00079v5，2026-10-08 修订。阅读摘要。支持论文所述的解耦架构和 KV 中心化系统边界；论文效果只对应作者报告的服务与负载。
7. [Speculative Decoding](https://arxiv.org/abs/2211.17192)，arXiv:2211.17192v2，2023-05-18 修订。阅读摘要。支持 draft 候选、目标模型验证以及作者所述分布保持机制；线上收益依赖接受率与运行配置。
8. [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) 与 [Engine Arguments](https://docs.vllm.ai/en/stable/configuration/engine_args/)，官方 stable 文档，访问日期 2026-12-01。核对 APC、chunked prefill、token 预算和 KV admission 参数说明；滚动文档不替代锁定目标版本和本地测试。
9. [vLLM Quantization](https://docs.vllm.ai/en/stable/features/quantization/)，官方 stable 文档，访问日期 2026-12-01。核对当前公开支持矩阵；不支持目标模型的质量或性能外推。
10. [Kubernetes Device Plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/) 与 [Horizontal Pod Autoscaling](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)，Kubernetes 官方文档，访问日期 2026-12-01。核对设备注册与按配置指标调整副本的职责边界。
11. [HTML Standard: Server-sent events](https://html.spec.whatwg.org/multipage/server-sent-events.html)，WHATWG Living Standard，页面标注 2026-11-27 更新，访问日期 2026-12-01。核对事件流、重连和 Last-Event-ID 的协议含义；不支持应用端执行状态或模型状态持久化。
12. [SLOWeave](https://arxiv.org/abs/2609.07883) 和 [Kairos](https://arxiv.org/abs/2607.02043)，2026 年 arXiv 预印本。核对摘要和公开假设；只作为研究线索，未将报告性能提升写成本章通用效果。

本轮没有运行 vLLM/Kubernetes 服务、压测 GPU、评估量化模型或复现实验论文。澜沧的流量、SLO、单实例容量、质量结果和故障情境均为教学设定；上线时需用目标模型、引擎版本、硬件、流量 trace 和质量集重新验证。
