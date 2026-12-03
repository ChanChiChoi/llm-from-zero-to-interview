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
