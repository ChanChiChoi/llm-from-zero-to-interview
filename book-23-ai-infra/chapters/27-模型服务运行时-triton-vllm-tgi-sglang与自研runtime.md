# 第 27 章：模型服务运行时：Triton、vLLM、TGI、SGLang 与自研 runtime

上一章从平台视角介绍推理请求生命周期。本章聚焦运行时：它如何加载模型、调度请求、使用加速器并返回结果。

运行时选择不是框架人气排名。候选运行时必须同时满足模型和硬件兼容、服务接口、性能目标、运维能力、安全要求与维护预期。

## 27.0 学习目标与资料边界

完成本章后，你应该能够：

1. 说明推理平台和运行时的职责边界。
2. 从模型结构、权重、tokenizer、硬件和调用模式检查兼容性。
3. 区分通用 inference server、LLM generation runtime 和模型优化工具链。
4. 设计公平的运行时基准测试，区分 TTFT、TPOT、ITL、吞吐、质量和资源成本。
5. 说明运行时的维护状态、部署风险、平台集成和自研成本如何影响选择。

本章核对官方资料的日期为 2026-12-02。产品能力、接口和维护状态会变动；落地选型时应查看与待部署版本匹配的文档、release notes 和兼容矩阵。

- [NVIDIA Triton：Model Configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html)
- [NVIDIA Triton：Batchers](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html)
- [NVIDIA Triton：Metrics](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html)
- [vLLM Architecture Overview](https://docs.vllm.ai/en/stable/design/arch_overview/)
- [vLLM Production Metrics](https://docs.vllm.ai/en/stable/usage/metrics/)
- [Hugging Face TGI](https://huggingface.co/docs/text-generation-inference/index)
- [SGLang 官方文档](https://sgl-project.github.io/)
- [TensorRT-LLM with Triton](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/getting_started/trtllm_user_guide.html)

截至核对日期，TGI 官方文档将项目标注为 maintenance mode。因此，已在运行的 TGI 服务与新项目选型需要分别评估：现有服务要确认安全更新和维护责任，新项目要比较持续维护和兼容路线。

## 27.1 什么是推理运行时

runtime 是执行模型推理的系统组件。它通常会接收请求并完成部分或全部这些工作：

- 解析生成参数与模型输入。
- 加载模型权重和 tokenizer/processor。
- 安排批处理与设备执行。
- 管理模型状态、KV cache 或其他推理中间状态。
- 采样、停止条件和流式响应。
- 暴露健康状态、请求指标与错误信息。

不同产品的切分方式不同：有的 runtime 自带 API server、模型调度和 worker 管理；有的负责底层模型执行，由外层服务提供 API、路由和发布。比较时要确认讨论的是整套服务还是单独的执行引擎。

## 27.2 运行时与平台层的边界

| 责任 | 平台常见职责 | Runtime 常见职责 |
|---|---|---|
| 模型与版本 | 注册资产、授权版本、创建 deployment | 加载被授权的具体模型产物 |
| 请求治理 | 身份、租户配额、路由、超时策略 | 接收已路由请求并执行引擎策略 |
| 资源与生命周期 | 副本、GPU 节点、扩缩容、发布回滚 | 进程内调度和设备计算 |
| 性能观测 | 端到端 SLO、请求归因、跨服务 trace | 队列、batch、KV 和执行阶段指标 |
| 故障处理 | 副本替换、流量切换、用户可见错误 | 请求/worker 失败状态与引擎级错误 |
| 安全 | 凭据、租户策略、审计和数据保留 | 执行时遵守调用和模型输入约束 |

边界不是要求每个产品都严格按表分层。关键是平台不能假设每个 runtime 都有相同的管理接口；也不能把鉴权、租户隔离和产物授权仅交给模型执行进程。

## 27.3 运行时内部路径与能力

一条生成请求通常经过 API 解析、tokenize/processor、队列、scheduler、cache 分配、模型执行、采样和流式返回。运行时可能将这些步骤放在不同进程或 GPU/CPU worker 中。内部模块名称可以相同，数据流和语义却可能不同。

选型时应明确下列能力是否由 runtime 提供，还是要由平台补上：

- API 协议与 streaming 取消。
- scheduler、并发控制和请求公平性。
- cache 管理、前缀复用和内存回收。
- 模型并行与多机通信。
- 量化或特定 kernel 后端。
- 模型动态加载与版本隔离。
- health/readiness、指标和请求错误分类。

不要从一个 OpenAI-compatible endpoint 推断以上能力都相同。API 兼容只覆盖接口子集，不保证 batching、输出语义、错误处理、性能、质量或运行时状态一致。

## 27.4 几类 runtime 的定位

| 运行时/工具 | 常见定位 | 选型时重点核对 |
|---|---|---|
| NVIDIA Triton Inference Server | 多模型、多后端的通用 inference server；model repository 和 scheduler 可按模型配置 | 目标 backend 是否支持所需 batch/模型语义；部署和指标是否满足平台要求 |
| vLLM | 面向生成式 LLM serving 的 runtime，包含 scheduler、KV cache 管理与请求指标 | 目标模型、硬件、cache、并行和 API 特性在指定版本是否支持 |
| SGLang | LLM serving runtime，并提供结构化生成程序接口；官方文档介绍 RadixAttention、prefix caching 和多 GPU serving | 应用是否能使用其程序模型、目标模型/硬件支持和版本成熟度 |
| TensorRT-LLM | NVIDIA GPU 上的 LLM 推理优化库/运行路径，可与 Triton 集成 | 模型转换、构建产物、硬件与版本锁定、运维复杂度和质量验证 |
| Hugging Face TGI | Hugging Face 文本生成服务历史工具 | 截至 2026-12-02 官方标注 maintenance mode；评估现有部署维护责任和新项目替代路线 |
| 自研 runtime | 为组织自己的硬件、模型或调用模式构建执行系统 | 维护团队、GPU/kernel 能力、长期兼容成本和开源 runtime fallback |

这张表是建立候选清单的起点，不是性能结论。Triton 的动态 batching 面向可批处理模型请求并由模型配置控制；LLM generation runtime 还需管理逐请求生成进度和 cache 状态。vLLM 官方文档展示 scheduler 对请求 token budget 与 KV block 的管理；SGLang 官方文档强调 serving 与结构化生成的组合；TensorRT-LLM 文档介绍与 Triton 的集成路径。各自能力仍需按部署版本验证。

## 27.5 模型与运行时兼容性

“模型能启动”不代表完整兼容。启动前后要核对：

- 模型架构与 runtime backend 是否支持。
- 权重格式、分片布局和加载器是否兼容。
- tokenizer、processor、chat template、special tokens 与 stop 规则是否一致。
- 上下文长度、位置编码、多模态输入和 structured output 是否可用。
- 目标 GPU、CUDA/驱动、通信库和量化格式是否在支持范围内。
- 并行配置与权重切分能否在当前拓扑部署。
- 运行时升级是否改变 API、采样、默认值或 cache 行为。

模型产物需要绑定不可变版本或 digest。配置应记录 runtime 版本、镜像 digest、权重版本、tokenizer/processor 和相关配置摘要，避免同一个 endpoint 名称在运行中悄然指向不同内容。

## 27.6 Scheduler、batching 与 KV cache

不同 runtime 的 scheduler 策略会影响排队、吞吐、公平性和请求恢复。静态批处理、Triton 的 dynamic batching、生成模型中的 continuous/iteration-level batching 面向不同执行语义，不能用“支持 batching”概括所有差异。

生成 runtime 还要决定请求何时获得 KV cache、cache 不足时是否排队或抢占、已完成请求何时释放块、前缀能否复用。vLLM 文档说明其 scheduler 会在 KV cache block 资源不足时按策略暂停/重排请求；这属于实现语义，不应假设所有 runtime 都采用相同策略。

选型要问的不只是“KV 使用率是多少”，还要问：
- cache 容量耗尽时请求是等待、拒绝、抢占还是换出？
- 被抢占请求需要重算多少工作？
- 长 prompt 与长 decode 请求怎样影响其他请求？
- cache reuse 是否受租户、模型版本或安全域隔离？
- 对这些状态是否有运行时指标和请求级诊断？

## 27.7 API、流式输出和客户端语义

统一平台接口可降低接入成本，但应明确 runtime 差异：

- 每个 API 参数是透传、转换还是拒绝。
- streaming chunk 是 token、文本片段还是结构化事件。
- 取消请求后 runtime 是否停止解码并释放资源。
- finish reason、错误码和 usage 如何归一化。
- 工具调用、结构化输出、多模态输入和 logprobs 等功能是否原生支持。
- 连接中断后能否恢复，还是只能重新发送请求。

平台适配器不应静默丢弃不支持的参数。对不兼容功能应返回明确错误或走显式 fallback，并记录实际调用的 runtime 与模型版本。

## 27.8 分布式推理与硬件

模型规模、延迟目标和设备显存可能要求多 GPU 或多节点推理。候选 runtime 对 tensor/pipeline/expert parallel、数据并行副本、prefill/decode 分离和多模态路径的支持各不相同。

需要共同评估：

- 节点内 NVLink/NVSwitch 与节点间网络拓扑。
- 并行配置与权重分片。
- 跨卡通信开销和失败影响范围。
- worker group 启动和模型加载时间。
- 多副本的隔离、容量和成本。
- 某个 rank 或节点故障后，是重建整组还是恢复服务副本。

runtime 宣称支持分布式不代表目标模型、硬件、拓扑与版本组合都通过验证。兼容矩阵和故障恢复要在发布前确认。

## 27.9 Runtime 与平台集成

平台可以为不同 runtime 定义一致的资源与管理契约，例如：

- model/version、runtime image/digest 和 endpoint ID。
- GPU 类型、节点/进程数、并行策略和端口。
- 健康检查、readiness、滚动升级和关闭排空。
- 运行时 capability 声明和不支持特性的拒绝行为。
- request ID、模型版本、runtime version 和指标标签。
- 日志路径、指标端点、trace context 与审计身份。
- artifact、缓存和凭据挂载的安全边界。

统一契约不应该抹掉模型特定能力。平台可以发现 runtime capability，再决定哪些路由和功能可用。不同 runtime 的错误分类也需要适配成用户能理解的平台错误，同时保留原始错误供排查。

## 27.10 指标、健康状态与稳定性

生产集成至少要区分：

- 进程存活、模型加载完成和 endpoint 可接收流量。
- 活跃、等待和失败请求数。
- 请求队列、batch/token budget 与 cache 压力。
- 服务端和客户端 TTFT、TPOT/ITL 与端到端延迟。
- 输入/输出 token、GPU/显存、OOM 和 worker 故障。
- 模型版本、runtime 版本、精度/量化和并行配置。

指标名称、统计单位和起止点要与 runtime 文档一致。例如 vLLM 同时报告请求 TTFT、TPOT、ITL、waiting/running 状态与 KV cache usage；不同版本或不同引擎的同名指标仍需核对定义。OpenTelemetry trace 可关联平台与 runtime 阶段，但不替代 job/endpoint/model version 等业务标识。

稳定性检查应按模型与硬件版本执行冷启动、长输入/长输出、并发、取消、过载、请求超时、OOM 和滚动升级验证。探针要区分“进程活着”和“模型可用”，避免在加载中的模型上接收真实流量。具体探针和恢复策略取决于 runtime 与平台集成方式。

## 27.11 量化和质量验证

运行时的量化能力会影响显存、吞吐、精度和兼容性，但收益取决于模型、硬件、kernel 和负载。不能只根据权重位宽推断实际服务效果。

对每个候选精度/量化配置，应同时验证：

- 加载是否成功，是否使用预期 kernel。
- 目标输入长度和并发下的延迟、吞吐与显存。
- 关键评估集、业务 slice 和安全指标是否出现回退。
- 是否能灰度、回滚并追溯构建/量化配置。
- 对输出分布变化是否有产品容忍度。

若质量不满足目标，不能以单纯更快或更省显存作为上线理由。

## 27.12 如何公平地比较 runtime

Benchmark 应固定模型和系统输入，而不是只固定请求数：

1. 使用相同模型 revision、权重、tokenizer/processor、chat template 和采样语义。
2. 使用同型号/拓扑的硬件，并记录驱动、CUDA、通信库和 runtime 版本。
3. 对比相同精度或量化配置，并同步做质量评估。
4. 使用真实或代表性的 prompt/output 长度分布和到达模式。
5. 固定并发/请求速率、streaming、超时、取消和请求类别。
6. 分开报告冷启动与热态稳态，不把模型加载时间混进一个含糊的 latency 数。
7. 同时报 client-observed 指标、server-side 阶段、错误率、吞吐、资源和成本。
8. 重复测试并记录抖动与失败，不只保留最好一次。

主要比较项可以这样整理：

| 维度 | 需要报告的证据 |
|---|---|
| 延迟 | TTFT、TPOT/ITL、端到端以及测量起止点 |
| 吞吐 | 成功请求数、输入/输出 tokens/s、达到目标 SLO 时的负载 |
| 资源 | GPU/显存、KV 状态、CPU、网络和 worker 数 |
| 质量 | 模型输出、量化影响、任务 slice 和安全检查 |
| 稳定 | 超时、OOM、崩溃、重试和滚动升级结果 |
| 成本 | 资源分配、有效输出、热副本和存储/加载开销 |
| 运维 | 版本升级、模型兼容、维护状态、回滚和责任团队 |

Benchmark 的目的不是挑一个赢家数字，而是判断候选 runtime 在目标 SLO 和运维约束下是否合适。

## 27.13 什么时候自研 Runtime

自研会把大量责任带进团队：模型适配、scheduler、KV 管理、kernel/编译、分布式通信、指标、安全、升级兼容和 on-call。即使核心代码能运行，长期维护多个模型与硬件版本的兼容矩阵也会持续消耗人力。

只有当现有 runtime 的已确认缺口带来显著业务收益，且团队拥有相应系统/GPU 工程经验、基准评测、故障值班、升级预算和 fallback 方案时，才把自研作为方案。先验证缺口能否通过 backend、插件、配置或平台层补足，再决定承担运行时维护责任。

## 27.14 面试回答框架

被问到“如何选择大模型 serving runtime”时，可以这样回答：

~~~text
我先定义 workload：模型结构、输入和输出长度、并发/到达模式、硬件拓扑、延迟 SLO、量化和 API 特性。然后筛掉不支持模型/硬件/接口的版本。

接着按定位比较：Triton 侧重通用多后端 serving；vLLM 是 LLM generation runtime，需看 scheduler、KV cache 和模型支持；SGLang 还强调结构化生成程序；TensorRT-LLM 面向 NVIDIA GPU 优化并可走 Triton 集成；TGI 截至 2026-12-02 官方标为 maintenance mode，所以会核对现有维护责任和新项目路线。所有选择都按精确版本和支持矩阵验证。

Benchmark 固定模型/权重/tokenizer、硬件、精度、输入输出分布、并发、streaming 和 SLO，分开报告 cold start 与热态的 client TTFT、TPOT/ITL、端到端、吞吐、质量、显存、错误和成本。

最后检查平台集成、指标、升级、灰度回滚和安全边界。只有当开源 runtime 的具体缺口有足够收益且团队可以长期维护时，我才考虑自研。
~~~

## 27.15 常见误区

**误区一：某个 runtime 在一篇 benchmark 中最快，所以它适合所有模型。**

结果取决于模型、硬件、提示长度、并发、精度和指标边界。

**误区二：Triton、vLLM 和 SGLang 是同一类可互换服务器。**

它们的产品定位和内部调度能力不同，某些场景会组合使用，而不是相互替代。

**误区三：OpenAI-compatible 就意味着行为一致。**

接口兼容不能证明采样参数、streaming、错误、cache 和质量相同。

**误区四：runtime 有 GPU 利用率指标就足以做容量规划。**

还要观察请求状态、队列、cache 压力、阶段延迟、失败和有效 token 吞吐。

**误区五：自研一定比开源 runtime 性能更好。**

自研的性能收益尚需测量；稳定性、兼容、升级、值班和安全责任也会随之进入团队。

**误区六：工具选型只看项目过去是否活跃。**

要核对当前维护状态、漏洞响应、兼容矩阵和团队支持承诺；TGI 当前官方维护状态就是一项需要纳入评估的信息。

## 27.16 面试题

### 27.16.1 题 1：Triton 和 vLLM 的定位有什么不同？

Triton 是通用 inference server，可管理多模型和后端并配置模型调度；vLLM 聚焦生成式 LLM runtime，包含面向请求的 scheduler 与 KV cache 管理。具体功能应按版本和 backend 验证。

### 27.16.2 题 2：为什么 OpenAI-compatible API 不能证明 runtime 可替换？

兼容接口不保证模型支持、生成参数语义、streaming 事件、错误分类、batching/cache 行为、性能和质量相同。平台需要对 capability 和差异做显式适配。

### 27.16.3 题 3：为什么做 runtime benchmark 要固定输入分布？

prompt 长度、输出长度和到达并发会改变 prefill、decode、排队和 KV 状态；如果分布不同，性能结果就不说明 runtime 本身优劣。

### 27.16.4 题 4：怎样把 TGI 维护状态纳入新部署决策？

先区分现有部署的风险维护与新项目的候选评估，核对安全补丁、模型/硬件兼容和内部维护责任，再根据收益与迁移成本制定路线。

### 27.16.5 题 5：什么条件下值得自研 runtime？

有量化的现有能力缺口与足够收益；团队具备 GPU/分布式系统工程、质量基准、版本适配和 on-call 能力；同时有明确 fallback 和长期维护预算。

## 27.17 练习

1. 为同一模型写出 runtime 兼容清单：模型 revision、权重、tokenizer、硬件、并行方式、API 功能和安全策略。
2. 设计一份公平 benchmark 方案，分别定义 client/server TTFT、TPOT/ITL、吞吐和冷启动边界。
3. 比较 Triton dynamic batching 与生成式 LLM runtime 的请求状态和调度目标。
4. 说明 runtime capability manifest 应如何暴露版本支持、量化、分布式、streaming 和取消能力。
5. 为“自研 runtime”写一页投资判断：已验证缺口、预期收益、团队能力、值班成本、兼容责任和 fallback。
6. 核验 TGI 当前维护状态后，分别为一个存量部署和一个新服务给出不同的维护计划。

## 27.18 本章小结

Runtime 选择要先确定模型、硬件、输入分布、服务目标和运维责任，再比较功能和实测结果。Triton、vLLM、SGLang 与 TensorRT-LLM 的定位并不相同；TGI 的维护状态会影响新项目路线；自研则会把模型兼容、scheduler、KV、kernel 和 on-call 责任交给团队。

公平 benchmark 要固定模型、tokenizer、硬件、精度、负载和测量边界，同时报告延迟、吞吐、质量、资源、稳定性与成本。API 兼容或单点 tokens/s 都不足以证明运行时可替换。平台适配层应暴露能力和差异，而不是隐藏 unsupported behavior。

下一章进入 Prefill、Decode、KV Cache 与推理资源画像。

## 本章面试题

**Q1：Triton、vLLM、TGI、SGLang 与自研 runtime 的定位有什么不同？**
回答要点：Triton 是通用推理服务/模型编排（多框架/多后端/动态批/模型仓库）；vLLM 强 LLM 高吞吐 serving（PagedAttention/continuous batching/并行/量化/多模型）；TGI 是 Hugging Face 的 LLM 推理服务（部署/流式/量化/监控）；SGLang 提供结构化/前缀复用/调度等 runtime；自研针对特定模型/硬件/性能/控制。定位/版本/功能需按实际文档。

**Q2：为什么 OpenAI-compatible API 不能证明 runtime 可替换？**
回答要点：兼容层多只覆盖请求/流式/字段子集；实际 tokenizer/模板/工具/并行/批/量化/上下文/推理控制/错误/停止/用量/性能/状态/缓存/权限可能不同；替换要跑真实任务/协议/故障回归，不只看 client 能发请求。

**Q3：做 runtime benchmark 为什么要固定输入分布/硬件/配置？**
回答要点：TTFT/TPOT/吞吐随输入/输出长度、并发/到达分布、model/template/精度/量化/并行/批/缓存/kernel/硬件/版本变化；不同条件不可横比。应固定模型/权重/模板/参数/硬件/软件/负载并用同 SLO/指标，报告 p50/p95/成本/错误/质量。

**Q4：模型服务部署时权重布局/并行/量化/引擎版本怎样联动？**
回答要点：权重格式/精度（FP16/BF16/FP8/INT4/GGUF/AWQ/GPTQ）、张量并行/专家并行/流水、GPU 显存/互联/通信、kernel/引擎支持、上下文/KV、批/调度、量化校准/质量；选型需一起验证，不能只载入模型或追最新格式。

**Q5：Prefix/Prompt 与 KV/语义缓存分别改什么成本？**
回答要点：Prefix/Prompt 缓存复用相同前缀预填充计算/KV，需 token/模型/模板/位置/权限/失效；KV cache 是请求内状态、容量/带宽型；语义缓存用相似查询复用答案/推理，需正确性/时效/污染/租户隔离；结果缓存需键覆盖输入/版本/权限。分别测命中/省时/质量/失效。

**Q6：怎样做多副本/多模型/多租户的服务治理？**
回答要点：副本/模型/端点健康/容量、路由/权重/灰度/回滚、租户配额/限流/优先级/隔离、模型目录/版本/兼容、缓存/结果/日志隔离、审计/计费；避免 noisy neighbor/跨租户缓存/越权/单租户拖垮集群。

**Q7：推理服务的健康检查与故障转移怎样设计？**
回答要点：区分进程/模型加载/GPU/网络/推理请求健康；探针/超时/错误率/延迟/队列/KV/吞吐；熔断/降级/重试/切换副本/模型/区域；重试限于幂等/风险、避免放大；故障副本隔离/摘除/自愈/恢复。

**Q8：为什么 TGI/推理服务“维护状态”会影响部署决策？**
回答要点：项目维护模式/版本更新/依赖/安全补丁/社区/功能（量化/并行/协议）影响长期风险；不再维护或更新慢的 runtime 即使当前性能好也可能缺安全/硬件/模型支持。需评估维护活跃度/许可/升级/回退/替代成本。

**Q9：什么情况下值得自研 runtime 或服务层？**
回答要点：现成 runtime 无法满足核心模型/硬件/延迟/吞吐/成本/定制算子/调度/集成/合规，且有持续团队/kernel/测试/维护/生态能力；否则自研成本高、风险大。应先 profile/压测/扩展/等待上游，明确可量化收益与退出/维护计划。

**Q10：怎样评估模型服务 runtime 的选型？**
回答要点：模型/精度/量化/并行/上下文/多模态/工具/结构化/流式/批/缓存/多租户/协议兼容/显存/延迟/吞吐/成本/可靠性/故障恢复/可观测/安全/维护/许可；用真实请求分布/突发/长度/错误/取消压测和回归，记录版本/硬件/配置/未验证。
