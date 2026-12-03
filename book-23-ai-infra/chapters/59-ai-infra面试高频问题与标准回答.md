# 第 59 章 AI Infra 面试高频问题与标准回答

前面 58 章分别讨论了 AI Infra 的系统、组件和运维场景。本章把这些知识压缩成面试回答框架：如何先确认问题边界，如何按数据路径和状态组织答案，如何说明风险、证据与取舍。

下面的回答是组织思路，不是需要逐字背诵的台词。面试时要替换成自己做过的项目、测量或故障案例；没有生产经验时，应明确说是设计推演或学习实践，不把示例说成个人经历。

## 59.0 本章范围与使用方法

本章覆盖训练、调度、推理、RAG/Agent、模型发布、评估、可观测性、成本、安全和 SLO 等常见面试主题。每题给出回答主线和容易被追问的边界，详细实现分别参见前文对应章节。

产品能力和指标名称可能随版本变化。本章会在需要时注明文档状态或版本，例如 Kubernetes 的 gang scheduling、vLLM 的 TTFT/TPOT 指标。真实设计时，应查目标版本的文档，并说明自己讨论的是平台抽象还是某个具体产品接口。

## 59.1 开放题的回答结构

遇到“设计一个平台”或“怎么排查”这类题，可以按以下顺序组织：

1. **确认目标和负载**：用户是谁、工作量是什么、成功标准是什么？
2. **划定边界**：哪些由平台负责，哪些属于 runtime、训练代码或业务系统？
3. **讲清对象和状态**：用户提交的是什么，系统保存什么版本，状态怎样变化？
4. **讲主链路**：从请求/任务入口开始，说明关键组件之间怎样传递数据和控制。
5. **验证故障路径**：讨论部分失败、重试、资源不足、数据异常或回滚。
6. **说治理和取舍**：权限、安全、观测、成本，以及设计改变时会怎样。

回答先给直接结论，再用一个具体例子展开。不要在未澄清目标前列出十个产品名，也不要把“规模很大”当成容量设计。

## 59.2 什么是 AI Infra？

**问题：** AI Infra 和 MLOps、LLMOps 有什么关系？

**回答主线：** AI Infra 是支撑模型训练、推理和 AI 应用运行的平台工程体系，涵盖算力、网络、存储、调度、训练/推理平台、模型与数据资产、评估、观测、安全和成本治理。MLOps 通常围绕机器学习生命周期组织数据、训练、部署与监控；LLMOps 常聚焦大模型应用的 prompt、RAG、Agent、评估、发布和运行管理。三者在企业实践中会重叠，边界取决于团队和产品，不宜说成严格互斥的层级。

**追问方向：** 选一个具体系统说明它依赖哪些基础能力，以及故障时哪些团队负责处理。

## 59.3 大模型训练平台怎么设计？

**问题：** 设计一个大模型训练平台。

**回答主线：** 用户提交带有代码、镜像、数据版本、模型配置、资源请求和恢复策略的 TrainingJob。平台完成身份、权限、配额和配置校验后进入队列；调度器选择资源和拓扑，launcher 创建分布式 worker。运行期间记录 job/attempt/rank 状态、数据读取、step、通信、checkpoint 和失败原因。完成后校验 checkpoint 与元数据，再关联实验记录、评估任务和模型注册。

**补充边界：** 平台可负责生命周期、调度和可观测性；训练框架负责模型计算；用户代码仍需处理数据语义、优化器和模型本身的错误。Checkpoint 可恢复不等于训练任务的所有副作用都自动幂等。

## 59.4 TrainingJob 和 Kubernetes Job 有什么不同？为什么需要 gang scheduling？

Kubernetes Job 是通用批任务控制器；训练平台还需要表达训练数据/代码版本、launcher、分布式 rank、checkpoint、实验和模型产物等语义。Job 控制器也可能在节点故障、重启或 eviction 后为同一索引启动多个 Pod，因此外部注册、指标计数和成本副作用需要幂等处理。[Kubernetes Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/)

多机训练需要一定数量的 worker 同时获得资源，才有机会组成可运行的分布式任务。Gang/minCount 调度可避免长期只启动部分 worker，但不意味着所有训练都必须固定人数 all-or-nothing：弹性训练、可变规模任务或单机作业需要不同策略。

**当前 Kubernetes 状态：**截至 2026-12-02，核心 Gang Scheduling/PodGroup 功能在 Kubernetes v1.37 为 Beta，默认关闭，需要启用 `GenericWorkload` feature gate；Job controller 对 Workload API 的集成文档仍标为 Alpha、默认关闭。回答时应区分调度器功能、Job 集成和训练平台自身的状态管理。[Gang Scheduling](https://kubernetes.io/docs/concepts/scheduling-eviction/gang-scheduling/) [Job Workload API integration](https://kubernetes.io/docs/concepts/workloads/controllers/job/)

## 59.5 多租户 GPU 调度怎么设计？

**回答主线：** 把资源配额/准入和节点放置分开。准入侧按租户、队列、优先级与资源类型管理可消费额度；放置侧看 GPU 型号、节点健康、拓扑、网络、CPU/内存、本地存储和任务所需的 gang 条件。等待时间、公平性、碎片、利用率和可恢复性共同影响调度策略。

抢占只在任务可恢复、优先级规则明确且被抢占成本可接受时启用。空闲资源可以交给低优先级任务，但需要明确何时回收。没有一个公平算法能同时优化所有目标；回答要先说清公平单位是 GPU 数、归一化资源份额、等待时间还是业务权重。

**追问方向：** quota、准入队列、placement、preemption 和 checkpoint 各自由哪个组件负责？如何避免 GPU 利用率上升但任务完成时间变差？详见第55章。

## 59.6 GPU 利用率低、训练 Hang 或 Loss NaN 怎么排查？

先确定任务、step 和 rank 的范围，找最早异常，再按阶段排除：

- GPU 利用率低：区分数据读取/CPU 预处理等待、计算、通信、checkpoint 和评估开销；将有效 token 吞吐与阶段耗时一起看。
- 多机 Hang：比较各 rank 的最后状态和 collective 序列，检查异常 rank、数据不均、shape/order 不一致、网络/NCCL 和 barrier；最后出现 timeout 的 rank 未必是最初故障点。
- Loss NaN：从首次出现的 step 和 batch 开始检查输入/标签/mask、前向输出、loss、梯度、精度与 loss scaling、学习率和恢复状态，再构造最小复现。

PyTorch `torch.distributed` 提供 `TORCH_DISTRIBUTED_DEBUG=DETAIL` 等诊断能力，可协助发现 collective 同步或 shape 不匹配；更详细的检查可能增加运行开销。其 distributed debug HTTP server 被标注为实验性工具，仅用于可信网络环境，不应直接暴露给不可信网络。[PyTorch Distributed](https://docs.pytorch.org/docs/stable/distributed.html)

## 59.7 高并发推理平台怎么设计？

**回答主线：** 请求先经过认证、租户配额和接入限流，再由路由选择模型版本/endpoint；准入与队列按容量和目标 SLO 控制排队。Runtime 处理 prefill、decode、KV cache 和流式输出；平台负责模型生命周期、扩缩、观测、灰度和回滚。

服务目标需要同时考虑成功率、排队、TTFT、生成速度、token 吞吐、资源占用和成本。平台控制面与 runtime 执行层应分开，避免每个请求都查模型注册表或依赖发布服务在线。

## 59.8 为什么只看 QPS 不够？

同样的 QPS 可能对应很不同的输入长度、输出长度、并发序列和缓存命中情况，导致 prefill、decode、显存与网络负载不同。应结合输入/输出 token 分布、活动序列、队列时间、模型和 endpoint、缓存命中、错误率及延迟分位观察。

Token 吞吐也是部分视角：一个短响应多的服务和一个长输出服务，即使总 tokens/s 接近，用户等待和 GPU 资源需求也可能不同。指标需要结合请求分布和服务目标解释。

## 59.9 TTFT、TPOT 和 inter-token latency 有什么区别？

- **TTFT** 通常表示一次请求从某个明确起点到首个输出 token 的时延；起点可能是服务端接收或客户端发出请求，必须注明测量边界。
- **请求级 TPOT** 用一次请求的输出阶段耗时和输出 token 数定义；具体约定依 runtime 实现。
- **Inter-token latency** 表示相邻流式输出之间的间隔，若一个 chunk 包含多个 token，它不等于请求级 TPOT。

当前 vLLM 文档把 `time_to_first_token_seconds`、`request_time_per_output_token_seconds` 和 `inter_token_latency_seconds` 分开；其请求级 TPOT 口径按 `(end-to-end latency - TTFT) / (output_tokens - 1)` 计算，输出不超过一个 token 时该指标记录为 0。不要把这个具体产品的分母边界直接当作所有 runtime 的共同定义。[vLLM metrics](https://docs.vllm.ai/en/latest/design/metrics/)

优化时先用实际请求 trace 或阶段指标拆解网关、排队、tokenization、prefill、decode 和网络传输。不要机械地把所有阶段相加成一个“精确 TTFT”，因为流水、并行和计时边界可能重叠。

## 59.10 KV Cache、Continuous Batching 和前缀缓存分别解决什么？

KV cache 保存历史 token 的 Key/Value，避免自回归生成每一步都从头重算上下文，但会占用随序列长度和并发变化的显存。Continuous batching 在请求完成、新请求到达时动态调整运行批次，提高可变长度生成的资源利用；它也增加调度和显存管理复杂度，并不保证每个请求延迟都下降。

Prefix caching 复用完全相同的 token 前缀所对应的 KV 计算。vLLM 文档说明 Automatic Prefix Caching 可减少重复 prefill，但不直接缩短新 token 的 decode；请求前缀不一致或服务主要耗时在长输出时，收益可能有限。[vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)

缓存设计还要考虑租户隔离、模型修订、模板与权限域，不能仅凭文本相同就跨权限复用。显存估算公式见 59.21，实际运行还受块分配、共享前缀、压缩和并行切分影响。

## 59.11 模型路由和自动扩缩容怎么设计？

普通负载均衡在相近实例之间分配请求；模型路由要先选能力、版本、区域、价格、安全等级和上下文适配的候选模型，再选具体 endpoint。决策需遵守租户权限和实验规则，并考虑队列、健康状态、成本预算和降级链路。

推理扩缩容不要只用 CPU 或 GPU 利用率。可观察活动/等待请求、token 吞吐、队列等待、TTFT/TPOT、KV cache、超时及请求长度分布。扩容时要考虑权重下载、加载、显存分配和预热；缩容前要停止接新流量并 drain streaming 请求。具体策略要根据模型启动时间、缓存和流量波动验证。

## 59.12 企业 RAG 平台怎么设计？

**回答主线：** 文档经过解析、清洗、切分、embedding 和索引构建，形成可版本化的知识集合。查询时先基于调用者身份确定可访问文档，再检索、过滤、重排并组装上下文；响应关联引用、索引/embedding 版本和 retrieval trace。

企业 RAG 的核心问题不只是向量相似度，还包括权限过滤、数据更新、删除传播、引用可追溯、评估和成本。应在检索路径强制执行 ACL，不能只在最终回答做权限检查。细节见第43章。

## 59.13 Agent 平台怎么设计？

管理 Agent 定义、模型/Prompt 版本、工具 schema 与权限、运行状态、预算/超时、记忆、执行 trace 和评估。Runtime 每步检查剩余预算和动作权限，区分“模型提出工具调用”和“平台执行外部副作用”；高风险动作可要求用户确认或人工审批。

重试、并行工具和恢复需要区分幂等读操作与有副作用操作。审计记录调用者、工具、参数摘要、授权结果、执行结果和状态变化；原始参数是否保存取决于敏感等级。见第43、50章。

## 59.14 模型仓库和发布系统怎么设计？

管理逻辑 Model、固定 ModelVersion、ArtifactSet、评估/安全 Evidence、Release Manifest、Deployment 和可变 alias。注册候选后校验清单、来源和 runtime；评估与审批绑定具体版本/digest；发布系统固定模型、runtime 和服务策略，渐进放量并可恢复已知 Release。

checksum 能核对内容，签名或 provenance 能帮助验证来源声明；它们不等于模型行为质量或业务许可审核。Alias 可以移动，部署记录应保存实际解析的 ModelVersion 和 digest。详见第57章。

## 59.15 大模型评估平台怎么设计？

评估对象不只是一个分数。需要固定目标、数据集和切片、被测模型/应用、推理参数、metric/judge 版本和执行环境；保存样本级结果、失败原因、切片、不确定性、人工复核与报告。评估报告应可回溯到产生它的具体输入和配置。

LLM judge 可帮助扩大评估，但受提示、位置、长度和模型偏好影响，需通过人工对照、盲评或任务规则校准。离线质量 gate 与线上 canary/A/B 的目的和证据不同。详见第56章。

## 59.16 AI Infra 可观测性怎么设计？

收集和治理 metrics、logs、traces、领域事件，以及独立的成本和质量记录。用 trace/span、job/attempt、model/release、tenant 等不同 ID 建立关联；高基数或敏感明细不随意放入指标标签。Collector、队列、后端和采样策略本身也要可观测。

OpenTelemetry GenAI conventions 当前仍在演进，prompt、输出和工具内容可能敏感；平台应按版本接入并明确选择性采集。运行成功、模型质量和账单成本是不同维度，不能只靠一个 dashboard 或 sampled trace 表达全部结论。详见第58章。[GenAI conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/README.md)

## 59.17 AI Infra 成本治理怎么做？

先确定来源与归因口径，再按租户、项目、训练 job、模型、endpoint、评估 run 等维度聚合 GPU/加速器用量、存储、网络、provider usage 和遥测成本。训练可看每步/每 token 成本和失败重算；推理可区分输入/输出 token、请求分布、缓存与常驻容量；账单应能与权威账单或资源计量对账。

优化包括缓存、量化、模型路由、batching、扩缩、低优先级填充和制品保留。每项优化都要检查质量、尾延迟、恢复风险和公平性，不能只把账面 GPU 利用率提高当成降本成功。详见第48章。

## 59.18 安全与多租户隔离包括什么？

从工作负载身份和最小权限开始，覆盖训练数据、模型下载/发布、推理 endpoint、RAG 文档、Agent 工具、网络出口、secret、缓存、日志/trace、审计与成本归因。缓存键或向量检索如果忽略租户/权限域，可能造成跨租户信息泄漏。

Safetensors 可避开 pickle 权重反序列化中的特定任意代码执行风险，但不保证配置、远程自定义代码、依赖或来源可信。Model card、digest、签名和安全扫描也分别提供有限证据，不能替代代码审核、权限和运行隔离。高风险动作需可撤销授权、确认和审计。详见第50章。

## 59.19 SLO 和错误预算怎么回答？

先选用户或作业可感知的 SLI，写清 good event、分母、统计窗口和排除条件，再设置符合业务影响的目标。错误预算表示在目标窗口内可容忍的不合格事件；预算消耗速度可用来调整告警和发布风险。

在线请求的成功率/延迟 SLO 与训练任务的排队、完成、恢复或产物可用性目标不是同一个公式。Google SRE 的 burn-rate 例子依赖特定 SLO 与预算窗口，不能把示例数字当成所有服务的默认值。[Google SRE: Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/)

## 59.20 推理 p99 突然升高怎么排查？

**推荐走读：**

1. 确认影响时间、请求分母、区域、endpoint、模型/release 和用户/负载切片；确认观测数据没有缺失。
2. 对照部署、路由、runtime、prompt 或容量变化的时间线。
3. 将端到端尾延迟按入口、排队、prefill、decode、工具调用和响应阶段拆分。
4. 比较 token 长度、并发、KV cache、缓存命中和实例/租户分布。
5. 查看代表性 trace 和日志，找最早异常；把推测根因与已验证证据分开。
6. 若服务风险达到预设条件，暂停放量或回滚到已知 Release；确认真实流量与 SLO 恢复后再结束事故。

**避免：** 一开始就说“GPU 满了”；平均值无法说明 p99；关联时间不等于因果；回滚命令成功不等于服务已经恢复。

## 59.21 常用公式与适用条件

公式只用于快速估算，先说清变量和假设，不用公式替代 profile、runtime metrics 或实测。

**全局 batch。** 在每个数据并行副本使用相同 micro batch，梯度累积固定且无不完整 batch 时：

```math
B_{mathrm{global}} = B_{mathrm{micro}} \times A_{mathrm{grad}} \times N_{mathrm{DP}}
```

`N_DP` 是数据并行副本数，不一定等于 GPU 总数；tensor/pipeline parallel 不直接增加独立样本副本数。

**训练 FLOPs 粗估。** 对 dense Transformer 的常见面试量级估算，可写作：

```math
C_{\mathrm{train}} \approx 6ND
```

`N` 是参数量，`D` 是训练 token 数。它是简化的计算量估计，具体模型的 attention、激活重算、embedding、MoE、padding、优化器和训练实现都会影响实际 FLOPs；不要直接用它推导作业耗时。Chinchilla 论文使用此类近似讨论固定计算预算下的训练规模。[Hoffmann et al., Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)

**KV Cache 近似容量。** 对标准注意力、未压缩、无共享前缀的一组序列，可粗估：

```math
M_{\mathrm{KV}} \approx 2 L H_{\mathrm{KV}} d_h b \sum_{i=1}^{B}T_i
```

`L` 为层数，`B` 为同时缓存的序列数，`T_i` 为第 `i` 条序列缓存的 token 数，`H_KV` 为 Key/Value head 数，`d_h` 为 head dimension，`b` 为每个缓存元素字节数，系数 2 对应 K 和 V。该式先估算模型的逻辑缓存总量，单设备占用还要按实际切分。GQA/MQA、tensor parallel、滑窗/混合注意力、Paged KV blocks、量化和前缀共享都会改变单设备的实际占用。PagedAttention 论文讨论 KV blocks 和共享缓存的内存管理边界。[PagedAttention](https://arxiv.org/abs/2309.06180)

**请求级 TPOT。** 一个常见的请求级定义是：

```math
\mathrm{TPOT}=\frac{T_{\mathrm{end-to-end}}-\mathrm{TTFT}}{N_{\mathrm{output}}-1},\quad N_{\mathrm{output}}>1
```

具体 runtime 对测量起止点和单 token 请求的处理可能不同，inter-token latency 也不等同于请求级 TPOT。面试应先核对指标契约。[vLLM metrics](https://docs.vllm.ai/en/latest/design/metrics/)

**请求型错误预算。** 若一个窗口有 `N` 个合格请求，目标成功率为 `SLO`，`N_bad` 为不合格请求数，则：

```math
B_{\mathrm{remaining}}=(1-\mathrm{SLO})N-N_{\mathrm{bad}}
```

这个简单式只适用于明确的请求分母和 bad-event 判定；实际预算还要按窗口、排除条件和 burn-rate 规则解释。批作业目标需要定义自己的合格作业单位。

**单位 token 成本。** 可用作一个内部比较口径：

```math
K_{1k}=1000\frac{K_{\mathrm{attributed}}}{N_{\mathrm{input\ tokens}}+N_{\mathrm{output\ tokens}}}
```

要说明成本范围、资源摊销周期、缓存/失败请求处理和 input/output 价差。它不等于 provider 账单中的统一价格。

## 59.22 跨题取舍与追问

面试官常通过改变条件检验设计是否真的理解：

- 如果 GPU 预算减半，如何改变模型路由、并发和质量目标？
- 如果不能丢失审计事件，采样和缓冲策略要如何调整？
- 如果单个 rank 经常故障，gang 调度与弹性训练如何取舍？
- 如果模型加载时间很长，扩容与缩容需要哪些状态？
- 如果 RAG 数据有强权限边界，缓存和评估样本如何隔离？
- 如果 canary 指标不确定，系统何时暂停并由谁决定？

好的回答会明确一种取舍、适用条件和验证方式，而不是说“都要兼顾”。

## 59.23 回答自检

提交答案前检查：

- 是否回应了题目中的用户目标和约束？
- 是否说明核心对象、版本和状态？
- 是否从入口到结果讲清主数据/控制链路？
- 是否解释至少一个失败路径和恢复动作？
- 是否区分事实、假设、推断和测量结果？
- 是否明确指标分母、单位、版本或统计窗口？
- 是否说明一个有实际影响的取舍？
- 是否真实描述自己的经验范围？

这是一份复盘清单，不是打分门槛。缺少的内容应转成下一轮练习主题，而不是计算一个准备度百分比。

## 59.24 模拟练习

每道题用两分钟回答，再用一分钟补故障与取舍：

1. 设计一个多机训练平台，并解释 checkpoint 如何帮助恢复。
2. 设计一个多租户 GPU 调度系统，说明 quota 和 gang admission。
3. 训练 tokens/s 降低但 GPU 利用率变高，如何定位？
4. 设计一个支持流式输出的推理网关和模型路由器。
5. 解释 TTFT、TPOT 与 inter-token latency，指出比较两个 runtime 前要核对什么。
6. 企业 RAG 如何保证检索权限过滤和引用可追溯？
7. Agent 工具重复调用会产生副作用，平台如何防护？
8. 新模型离线评估更好，但 canary p99 变差，如何判断和处置？
9. Collector 后端中断且队列即将满，如何保护重要数据并报告数据缺口？
10. GPU 成本下降但用户长尾延迟上升，如何说明是否接受该变化？

练习后记录自己实际用过的项目证据、遗漏的假设、没解释清楚的指标口径和下一次要验证的资料。

## 59.25 常见弱回答及修复

- **只报工具名。** 补对象、链路和选择依据。
- **只讲 happy path。** 补资源不足、部分失败、重复执行和恢复。
- **只看 QPS 或 GPU 利用率。** 补 token/长度分布、队列、服务目标和有效产出。
- **把示例指标当标准。** 说明 runtime、单位、起止边界和统计窗口。
- **把 canary 当 A/B。** 说明风险控制与随机实验的目的区别。
- **认为 checksum/签名能证明模型安全。** 说明来源、内容完整、代码安全和行为质量是不同证据。
- **堆公式但不解释变量。** 说出估算边界，并给出真实验证方式。
- **把设计推演说成生产经验。** 如实说明经历、假设和未验证部分。

## 59.26 本章小结

AI Infra 面试考察的是把目标、对象、链路、故障、安全、成本、验证和取舍组织成清晰推理。高质量回答不需要覆盖所有组件；先说明场景和边界，再沿着系统真实状态走一遍，并用具体证据区分事实、假设和推断。

产品功能、指标名称和 feature gate 会变化。回答涉及某个具体 runtime 或 Kubernetes 版本时，要给出适用范围；涉及自己的项目时，要准确说明自己做过什么、测到了什么、还有哪些限制。

下一章是第二十三册最后一章，讨论 AI Infra 未来发展方向及其成立条件。
