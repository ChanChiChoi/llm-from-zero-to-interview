# 第二十四册 Serving Engine 边界与请求生命周期证据

## 研究问题与范围

- 研究日期：2026-12-01。
- 问题：推理引擎总览应如何区分模型生成、engine、API/server、路由/平台；请求生命周期与延迟指标应怎样描述；vLLM、SGLang 的引用如何保留版本边界。
- 范围：请求处理、排队与调度、prefill/decode、KV cache、流式输出、引擎组件和生产指标。此记录服务于第24册定位及第1章，不代替具体实现章、代码章或 benchmark 章的逐章研究。
- 检索入口：vLLM architecture/metrics/benchmark docs、SGLang current docs and original paper、PagedAttention paper、Berkeley Spring 2026 inference lecture、Hugging Face TNG engineering blog、LLM/VLM course notes。

## 主要发现与边界

1. **引擎是持续调度模型执行的系统，不是模型文件或 HTTP 接口本身。** 当前 [vLLM architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/) 描述 API server、engine core、GPU workers、scheduler、KV cache 与 model execution 的多进程边界；其 scheduler 按 token budget 组织迭代，也支持异步调度。此文档反映当前 vLLM V1 设计，不能当作所有引擎的固定结构。
2. **SGLang 的论文谱系和当前项目状态要分开。** [SGLang documentation](https://docs.sglang.io/) 当前把 SGLang 定位为面向语言与多模态模型的高性能 serving framework；[2023 原论文](https://arxiv.org/abs/2312.07104) 讨论结构化语言程序、frontend/runtime、RadixAttention 与压缩有限状态机。原论文的设计与实验是历史版本证据，不能直接当成当前所有版本的完整架构或性能结论。
3. **PagedAttention 的收益有明确实验条件。** [SOSP 2023 paper](https://doi.org/10.1145/3600006.3613165) 报告在论文所列模型、基线和工作负载中，vLLM 的吞吐提升约为 2–4 倍，并讨论 KV cache 分块、共享及内存浪费。该数字不得写成任意模型/硬件/负载下的保证；总览章无需引用此性能数字。
4. **延迟术语和测量边界并不统一。** [vLLM benchmark docs](https://docs.vllm.ai/en/latest/benchmarking/cli/) 将 TTFT 定义为客户端发送请求到收到首个流式输出的时间；ITL 是相邻流事件的间隔；TPOT 按单请求的端到端延迟减 TTFT，再除以首 token 之外的输出 token 数。流事件若一次携带多个 token（例如 speculative decoding），ITL 与 TPOT 会不同。比较 benchmark 时必须核对测量点和聚合方式，而不能只看指标名称。
5. **讲解请求路径有成熟的课程与实践组织样本。** [Berkeley Scalable AI, Spring 2026 lecture 18](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_18.pdf) 从 API、router、scheduler、runtime、kernels、memory manager/cache 拆 serving stack，并连接 prefill/decode、连续批处理、指标与诊断；[LLM and VLM course: serving stack and request life](https://mseyfi.github.io/llm-vlm/inference/the-serving-stack-and-life-of.html) 沿请求追踪 tokenize、queue、schedule、prefill、decode、stream；[Hugging Face TNG blog on concurrent prefill/decode](https://huggingface.co/blog/tngtech/llm-performance-prefill-decode-concurrent-requests) 讨论并发请求中 prefill 与 decode 的竞争。它们适合作为讲法和实际问题的发现入口，不作为跨系统性能结论。

## 可支持的正文判断

- 单次 `generate()` 隐藏了请求并发、队列、token 级迭代、KV cache 资源、取消/完成状态和流式网络传输；engine 的核心任务是协调这些状态与模型计算。
- prefill 处理 prompt，decode 逐步产生后续 token；引擎常需在两者之间调度资源。具体批处理策略和是否可在一个 step 混合两类 token 取决于系统版本。
- TTFT、TPOT、ITL 与端到端延迟关注不同观察点；指标名并不足以保证实现定义相同。
- vLLM 与 SGLang 是持续演进的系统。总览只说明可核实的定位和设计差异；源码细节、CLI 参数与性能数字须固定到版本、硬件、模型、负载和测量方法。

## 未验证或不可外推

- 本轮没有在目标 GPU 环境运行 vLLM/SGLang benchmark，不声称本地复现任何论文性能。
- 当前官方文档可能随主分支更新；若正文要写具体进程数、参数默认值或内部类名，必须注明文档版本/检索日期，并在专题章重新核验。
- 原 SGLang 论文对特定 benchmark 的结果不能代表今天的 serving 工作负载；PagedAttention 论文结果也不能直接比较不同代际的框架版本。
- 本轮未逐章审查第24册其余 65 章；本记录仅支撑册级定位与第1章首轮修订。

## 来源索引

| 来源 | 作者/机构与版本 | 阅读位置 | 用途与边界 |
| --- | --- | --- | --- |
| [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/) | vLLM project; latest docs, accessed 2026-12-01 | V1 process architecture / scheduler | 当前 V1 多进程、KV 管理与调度说明；版本随文档更新 |
| [SGLang documentation](https://docs.sglang.io/) | SGLang project; current documentation, accessed 2026-12-01 | Welcome / project description | 当前项目的公开定位；不足以证明某个实现细节 |
| [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) | Lianmin Zheng et al.; arXiv 2023 / conference paper | Abstract, §§1–4 | 论文时点的 frontend/runtime、RadixAttention 和 constrained decoding 研究；不能代表所有当前版本 |
| [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://doi.org/10.1145/3600006.3613165) | Woosuk Kwon et al.; SOSP 2023 | Abstract / system design and evaluation | 方法和论文实验结果；性能主张仅限论文设置 |
| [Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/) | vLLM project; latest docs, accessed 2026-12-01 | Understanding the latency metrics | TTFT/ITL/TPOT 的 vLLM 测量口径及 speculative output 说明 |
| [Architecture of high-performance inference frameworks, Lecture 18](https://scalable-ai.eecs.berkeley.edu/S2026/assets/lecture_slides/lecture_18.pdf) | UC Berkeley Scalable AI course staff; Spring 2026 | Learning goals / serving stack | 课程组织样本：从 API、router、scheduler、runtime 到 cache 和 benchmark；不证明普遍学习效果 |
| [The serving stack and the life of a request](https://mseyfi.github.io/llm-vlm/inference/the-serving-stack-and-life-of.html) | LLM and VLM course; current online notes, accessed 2026-12-01 | Learning goals / request lifecycle | 按单请求讲解的课程 notes；其中系统性能判断仍需原始证据核验 |
| [Prefill and Decode for Concurrent Requests](https://huggingface.co/blog/tngtech/llm-performance-prefill-decode-concurrent-requests) | Hugging Face / TNG Technology Consulting; engineering blog, accessed 2026-12-01 | Concurrent prefill/decode discussion | 并发调度与阶段干扰的实践解释；不外推为所有引擎的固定策略 |

## 2026-12-08 补充核对

### vLLM V1 架构与调度口径

来源：[vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)、[vLLM V1 Guide](https://docs.vllm.ai/en/stable/usage/v1_guide/)，于 2026-12-08 核对当前文档。

- 当前 V1 架构文档将在线 API server、engine core 与 GPU worker 作为不同进程职责：API server 处理 HTTP、输入预处理和结果流；engine core 运行 scheduler、管理 KV cache 并协调 GPU worker；GPU worker 执行模型 forward 和 GPU 内存管理。
- 当前 V1 scheduler 文档描述了跨 waiting/running 请求共享 token budget 的统一调度循环；它并未在调度实现中维护两个完全独立的 prefill/decode 队列。正文因此把 prefill/decode 说明为生成过程中的计算阶段，把如何切块与分配 token budget 留给具体 engine 版本。
- 该进程结构和调度语义只代表当前文档所述 vLLM V1 设计，不当成所有 serving engine 的固定拓扑或所有 release 的行为。

### vLLM Benchmark 指标和排障边界

来源：[Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/)、[Metrics](https://docs.vllm.ai/en/latest/design/metrics/)，于 2026-12-08 核对当前文档。

- vLLM benchmark 的 TTFT 是客户端发送请求到收到首个流式输出的时间；ITL 是连续流式输出事件之间的间隔；TPOT 按单个请求的总时延扣除 TTFT 后，平均到首 token 之外的输出 token。
- 流式事件可能一次带多个 token，例如 speculative decoding；因此 ITL 的事件间隔与每 token TPOT 不必相同。不同工具的指标名也不保证测量点和聚合方法一致。
- 当前 CLI 文档说明客户端 TTFT 近似由服务端调度等待、被调度后的首 token 时间及前端/网络开销构成；per-request server metrics 会增加 CPU 开销，适合诊断，不能不加说明地当作 headline benchmark。
- 重复相同提示词可能命中 prefix cache，造成测量偏高。压测要固定或说明提示词、并发、缓存状态、硬件和请求长度分布。

### prefill/decode 的实战调度观察

来源：[Prefill and Decode for Concurrent Requests](https://huggingface.co/blog/tngtech/llm-performance-prefill-decode-concurrent-requests)、[How Long Prompts Block Other Requests](https://huggingface.co/blog/tngtech/llm-performance-blocked-by-long-prompts)，于 2026-12-08 核对。

- TNG 的工程文章用其自托管 serving 工作负载讨论长 prompt prefill、并发 decode、连续批处理和 chunked prefill 之间的交互；其具体吞吐数字和服务目标有明确模型、GPU、prompt 长度及并发条件，正文不外推这些数字。
- 该实践案例可支撑“长 prompt 会影响其他请求的首 token 或流式节奏”这一问题动机，但不意味着每种调度器或 vLLM 当前版本都以相同方式执行。正文用作单个请求间干扰的真实问题示例，并强调策略依赖实现。

### SGLang 当前定位与论文时间边界

来源：[SGLang Documentation](https://docs.sglang.io/)、[SGLang paper](https://arxiv.org/abs/2312.07104)，于 2026-12-08 核对。

- 当前项目文档将 SGLang 描述为服务语言与多模态模型的 serving framework，并介绍 RadixAttention、prefix caching 和多 GPU 并行等方向。
- 论文于 2023-12-12 提交，arXiv 页面记录的 v2 修订日期为 2024-06-06；论文介绍 structured language model programs 的 frontend 与 runtime。正文因此把论文设计时点与当前项目文档分开，不用旧论文证明当前完整架构或性能排名。

### PagedAttention 论文证据边界

来源：[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)，SOSP 2023，论文及检索日期 2026-12-08。

- 论文研究将 KV cache 分成固定大小逻辑块、映射到非连续物理内存，以及跨请求共享等机制，并在论文给定设置中评估 vLLM。
- 正文只用它作为 KV 内存管理研究来源，不引用论文中的吞吐加速数字，也不将其当成所有框架必须采用的唯一实现。

## 补充未验证边界

- 本轮没有在目标 GPU、当前 vLLM 或 SGLang 版本上重现实测、模型服务或流式延迟。
- latest/stable 文档和项目主分支持续变化。具体进程数量、scheduler 默认值、API 行为和 benchmark 参数应在专题章注明 release/commit 并重新核对。
- TNG 工程博客的观察属于其模型、H100 硬件和服务工作负载；正文只用来说明可能出现的请求竞争，不把其 SLO 或吞吐数字外推。

## 2026-12-08 补充核对：推理框架、服务平台与基础设施边界

### 当前实现实例

1. vLLM 当前 Architecture Overview 将 API server、engine core 和 GPU workers 分开描述：API server 接收 HTTP 请求、做输入处理并流式返回；engine core 运行 scheduler、管理 KV cache 并协调 GPU workers；worker 加载权重、执行 forward 并管理 GPU 内存。这是 vLLM V1 当前公开设计，不能推广成所有产品或所有 serving engine 的固定进程图。
2. Kubernetes kube-scheduler 文档将其调度任务描述为把待运行的 Pod 放到适合的 Node，按资源需求、硬件/软件限制、策略和拓扑等筛选并排序节点。正文用它说明集群基础设施的 Pod placement 与 LLM 引擎按执行步调度请求不是同一个决策对象。
3. KServe 0.21 Architecture 文档把 control plane 描述为管理推理服务生命周期、资源编排、Kubernetes 集成和 autoscaling，把 data plane 描述为实际处理推理请求。它是具体模型服务平台的架构例子，不是所有企业都必须采用的产品或层次划分。
4. NVIDIA Triton 当前 scheduler 文档说明推理服务器有面向不同模型和场景的调度、批处理算法，并可把请求分派到模型实例。正文用它提醒读者产品可能同时封装服务/API、model runtime 与 request batching，不能仅靠产品名称把一个组件归入唯一层。

### 正文判断及教学边界

- “engine / platform / infra”在本章是按决策对象和责任划分的工程讨论工具，不是普遍统一的标准组织结构。具体产品可能跨层；应追问其请求执行、服务治理和资源供给分别由哪些组件承担。
- 可用接口按责任举例：平台到 engine 的请求/流响应与限流/取消契约，engine 到平台的队列/阶段/容量/错误指标，平台到资源编排层的副本/资源/发布控制，以及 readiness、liveness 和 model-ready 状态。具体 API 名称和语义须查目标产品版本。
- Kubernetes scheduler 的节点放置不直接替代 engine 的 token/request scheduling；KServe control plane 负责部署和伸缩不代表它自动承担企业鉴权、计费或全局业务路由。正文不把例子外推为产品完整功能清单。
- 以 TTFT p99 上升和单位成本上升为案例时，建议先确认指标边界与请求/模型分组，再分别查平台路由/配额与发布，engine 队列/Prefill/缓存，以及节点/GPU/网络/Pod 调度数据。此路径是排障组织方法，不声称所有原因只可能落在单层。

### 来源索引

| 来源 | 版本/机构 | 用途和边界 |
| --- | --- | --- |
| [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/) | vLLM latest 文档，检索于 2026-12-08 | V1 API server、engine core、GPU worker 和 scheduler 的职责实例；版本与架构持续演进 |
| [Kubernetes Scheduler](https://kubernetes.io/docs/concepts/scheduling-eviction/kube-scheduler/) | Kubernetes 当前文档，检索于 2026-12-08 | Pod 到 Node 的过滤/打分/放置职责；不描述 LLM engine 内部 request/token scheduling |
| [KServe System Architecture Overview](https://kserve.github.io/website/docs/concepts/architecture) | KServe 0.21 文档，检索于 2026-12-08 | control plane / data plane 和部署模式的具体平台实例；不构成跨平台标准 |
| [KServe Control Plane](https://kserve.github.io/website/docs/concepts/architecture/control-plane) | KServe 0.21 文档，检索于 2026-12-08 | 生命周期、Kubernetes 资源协调和 autoscaling 例子；不用于推断企业平台必须采用 KServe |
| [Triton Inference Server Schedulers](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/scheduler.html) | NVIDIA Triton 当前文档，检索于 2026-12-08 | 推理服务器的 request scheduling/batching 与 model instance；产品边界示例而非通用层定义 |

### 未验证边界

- 未部署 KServe、Triton、vLLM 或 Kubernetes；没有验证任何控制 API、探针或 autoscaler 的实际行为。
- latest/current 文档会变化；正文保留 vLLM 与 Triton 为当前文档实例、KServe 为 0.21 文档实例，并建议在特定部署讨论中固定 release。
- 责任划分取决于团队组织、产品组合和控制面设计。案例里的职责与接口是便于设计讨论的约定，不是所有公司的固定 ownership。
