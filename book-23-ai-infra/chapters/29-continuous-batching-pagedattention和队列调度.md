# 第 29 章 Continuous Batching、PagedAttention 和队列调度

上一章建立了 Prefill、Decode 与 KV Cache 的资源画像。本章继续看运行时如何组织并发请求：在每轮执行中选择哪些请求、怎样处理输入 token 和生成 token、KV Cache 不足时怎么办，以及如何在吞吐、延迟和公平性之间做取舍。

本章从平台工程角度说明调度接口、状态和验收证据。连续批处理和 KV 分配器的实现细节会因 runtime 而异，不能把某个项目的参数或策略直接当作统一标准。

## 29.0 学习目标与资料边界

读完本章，你应该能够：

1. 说明请求级静态批处理与迭代级调度的差异。
2. 解释 Continuous Batching、KV block 分配和 scheduler 的职责关系。
3. 估算简单 KV 分块中的尾部空间，并说明共享缓存对统计的影响。
4. 识别队列、Prefill、Decode、KV 容量和取消路径之间的调度冲突。
5. 设计有界队列、准入、租户公平和过载处理的验收方案。

本章核对资料的日期为 2026-12-02。论文用于理解机制；配置文档用于说明具体 runtime 当前公开的行为。默认值、选项名称、调度顺序和抢占方式需要按部署版本复核。

- [ORCA 论文（OSDI 2022）](https://www.usenix.org/system/files/osdi22-yu.pdf)：提出生成模型的 iteration-level scheduling。
- [PagedAttention 论文](https://arxiv.org/abs/2309.06180)：解释 KV blocks、动态内存管理与请求间共享的设计。
- [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)：当前 vLLM scheduler 的 token budget、策略和 KV 不足时的处理。
- [vLLM Scheduler 配置](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/)：每轮 token 上限、活跃请求限制和 chunked prefill 等配置概念。
- [vLLM Optimization and Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/)：KV Cache 不足时抢占和重算的具体实现说明。
- [TensorRT-LLM Backend](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/tensorrtllm_backend/README.html)：in-flight batching 与后端调度策略。
- [TensorRT-LLM model configuration](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/tensorrtllm_backend/docs/model_config.html)：KV block 容量及 batch scheduler 配置。
- [SGLang Hyperparameter Tuning](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hyperparameter_tuning.mdx)：运行时特定的队列、Prefix Cache 感知和调度调优选项。

这些资料不能证明某种策略在所有模型、硬件和负载下更快。本章不提供通用 block size、最大队列长度或吞吐排名。

## 29.1 为什么生成式服务需要动态组织批次

在分类或 embedding 服务中，一次前向通常就能完成一个请求。生成式模型会反复执行：每一步为仍在运行的请求生成新 token，直到请求完成、被取消或触发限制。

如果系统只按整条请求组成静态 batch，短请求结束后可能仍占着 batch 的位置，或者等同批次里的长请求结束；新到请求也可能等到下一批才开始。请求输出长度不一时，这会增加空转和排队。

ORCA 论文将调度单位从整条请求推进到模型迭代：scheduler 为下一轮选择可执行请求，执行一轮后检查完成状态，再构造下一轮。后续系统常用 Continuous Batching、iteration-level scheduling 或类似名称描述动态维护运行集合的做法。名称不是严格统一的 API，关键是批次成员能在安全的执行边界更新。

## 29.2 Continuous Batching 的请求生命周期

可以把一次调度循环理解成：

~~~mermaid
flowchart TD
    A[新请求到达] --> B[校验上下文、配额与期限]
    B --> C[等待队列]
    C --> D[Scheduler 选择本轮工作]
    D --> E[分配或扩展 KV blocks]
    E --> F[执行 Prefill chunk 与 Decode 工作]
    F --> G[更新请求状态并发送输出]
    G --> H{完成、取消或失败？}
    H -->|是| I[释放请求状态与资源]
    H -->|否| D
    I --> D
~~~

真实 runtime 的顺序可能不同，例如 scheduler 与 GPU 执行异步重叠，或 cache connector 需要先加载状态。图用于说明平台需要看见的请求状态和资源转移，不是某一引擎的代码流程。

对外应区分 waiting、running、完成、取消、超时、失败、抢占后重排等状态。请求已经进入队列，不代表它已占用 GPU；请求进入 running，也不代表它每一轮都拿到相同执行预算。

## 29.3 Continuous Batching 与 KV Cache 管理

动态维护运行集合需要请求可以加入和退出，也要求 KV Cache 能随序列增长而分配、共享和释放。Scheduler 决定何时安排请求；KV Cache manager 管理请求生成所需的状态；执行引擎消费被选中的工作。三者相互配合，但职责并不相同。

Continuous Batching 解决“下一轮安排哪些请求”；PagedAttention 一类机制解决“请求的 KV 状态如何映射和分配”；队列策略与准入策略解决“哪些等待请求先进入、何时排队或拒绝”。

这些机制常常组合出现，但不应把它们写成同义词。迭代级调度可以与不同 KV 内存管理方式结合；分页式 KV 管理本身也不决定租户优先级或 deadline。

## 29.4 PagedAttention 和 block 数量估算

PagedAttention 将逻辑序列的 KV 状态映射到固定大小的 KV blocks。假设某个请求当前有 T 个需缓存 token，block 每页容纳 s 个 token，则不考虑前缀共享时，该请求需要的 block 数为：

~~~math
N_{\mathrm{block}}=\left\lceil\frac{T}{s}\right\rceil
~~~

最后一个 block 可能没有填满；单个请求的尾部空位数小于 s。比如 block 容纳 16 个 token，长度 100 的请求占 7 个 block（112 个 token 槽位），其中最后一页有 12 个空位。

对多个请求，若假设它们不共享任何物理块，尾部空位可按各请求最后一页相加。但有 Prefix Cache、beam/shared-prefix 或保留缓存块时，物理 block 数不能简单地把每个请求的页数相加；需要看实际唯一物理块、引用与缓存占用。

block 较小通常能减少最后一页的空位，但会增加映射和管理工作；block 较大则可能减少管理粒度，却增加尾部空位。内核性能、对齐、共享和分配策略也会影响结果，所以不存在跨模型与 runtime 通用的最优 block size。[PagedAttention 论文](https://arxiv.org/abs/2309.06180)。

分页改善的是 KV 状态的分配与映射，不会让状态本身不占显存，也不会消除注意力读取和调度成本。

## 29.5 每轮 token 预算与活跃请求限制

Scheduler 通常同时受到多种预算约束。例如：

| 约束 | 控制内容 | 超限时可能的处理 |
| --- | --- | --- |
| 每轮计算预算 | 本轮可处理的 Prefill token 或模型工作量 | 缩小 Prefill chunk、延后请求 |
| 活跃请求上限 | 正在运行或占用 runner 状态的序列数 | 保留在 waiting 队列 |
| KV Cache 容量 | 请求可分配或可扩展的状态块 | 延后、抢占、重算、卸载或拒绝 |
| 队列容量/等待期限 | 系统承诺保留多少未执行请求 | 限流、快速失败或转发 |
| 租户预算 | 某租户可占用的并发、token 或服务份额 | 排队、降级或限流 |

vLLM 当前文档把每轮 token 数、活跃序列数和 KV Cache 分配放入 scheduler 设计中；TensorRT-LLM 暴露自己的 batch scheduler policy；SGLang 文档也列出运行时特定的调度与缓存感知选项。它们的预算含义和执行顺序不同，平台适配层要暴露目标 runtime 的实际能力，而不是只暴露一个含糊的“batch size”。

按 token 计量比按请求数更能反映部分计算和缓存压力，但 token 不是精确 GPU 成本：输入与输出阶段、上下文长度、模型结构和并行方式都会改变每个 token 的资源消耗。准入时应把 token 预算和 KV/活跃序列等约束结合使用。

## 29.6 Prefill 与 Decode 怎样互相影响

Prefill 要处理输入；Decode 要为活跃请求继续生成。若很长的 Prefill 工作连续占据执行轮次，已有请求的输出间隔可能变长；若运行集合被 Decode 请求占满，新输入可能等待更久才取得首个 token。

Chunked Prefill 将长输入拆成多轮可调度工作，使系统有机会在 Prefill chunk 与 Decode 工作之间交替。但 chunk 大小和混合方式会影响输入完成时间、输出间隔、吞吐与调度开销。vLLM 和 TensorRT-LLM 都公开了相关能力，具体行为与参数依版本而变。

平台不必替 runtime 规定每轮内部顺序，但要观测：

- waiting 请求是否因已有 Decode 集合而长期不能开始 Prefill。
- 活跃请求的 ITL/TPOT 是否在长 Prefill 负载下恶化。
- 长 prompt 被分成多少轮、总 Prefill 时间是否增加。
- KV Cache 分配和 chunk 调度是否导致重算或反复排队。

## 29.7 队列策略及其取舍

常见策略提供不同的服务承诺，策略名称本身不能说明效果：

- **FIFO/FCFS**：容易解释到达顺序，但长工作可能挡住后续短工作。
- **短工作优先**：可能降低短请求等待或平均延迟，但长请求可能饥饿，需要老化或期限约束。
- **优先级队列**：可表达服务等级，但高优先级流量持续到达时，低优先级服务会退化。
- **Deadline-aware**：适合存在明确 deadline 的工作，但需考虑预测误差与超时请求的清理。
- **Cache-aware**：可能优先使用已缓存前缀的请求，减少重算；重排会改变等待顺序，也可能增加公平性争议。
- **长度分级队列**：隔离长短请求的互相影响，但需要容量、路由和队列之间的协调。

目标不是让每种服务都使用同一个策略，而是把排序规则、老化机制、最大等待时间、队列上限和用户可见行为定义清楚。SGLang 与 vLLM 的公开文档展示了各自的 FCFS、优先级或缓存感知选择；这些是实现示例，不是统一标准。

## 29.8 公平性不是只看请求数

多租户服务若只限制请求数，提交长上下文或长输出的租户可能占用更多缓存和执行时间。可以按输入/输出 token、活跃序列、KV 容量、GPU 时间、SLO 或成本估算服务份额，再结合业务优先级和保底需求设计限额。

Token 数通常是容易获得的近似量，但相同 token 数也不代表完全相同成本。输入 token 会进入 Prefill，输出 token 会逐步消耗 Decode；上下文长度、模型结构、缓存命中、量化和并行都会影响资源。预算或配额要用代表性负载校准，并标明计量口径。

公平性策略还应覆盖：

- 同一租户多请求之间的并发上限。
- 请求超时或客户端取消后的计费与资源回收。
- 高优先级突发下的低优先级最低服务保障。
- 缓存复用是否允许跨租户，以及按什么信任边界隔离。
- 资源份额统计是累计 token、活跃时间还是 GPU 时间。

避免把资源公平写成一个单一 token 比例公式；那会掩盖阶段成本与服务等级差异。

## 29.9 Admission Control 和过载处理

准入控制决定请求能否进入系统、排队多久、何时失败或转发。没有边界的队列会把过载转化成更长等待、更多超时和资源浪费。

平台通常需要联合检查：

1. 请求上下文与输出上限是否符合模型/服务限制。
2. 租户并发、速率和成本预算是否允许接收。
3. 队列容量与预计等待时间是否仍满足服务承诺。
4. runtime 是否有活跃序列、KV blocks 和执行预算。
5. 请求是否有期限、优先级或取消信号。

结果可以是立即调度、排队、按策略降级、转发到具备能力的实例，或返回可重试/不可重试错误。过载时快速拒绝有时比无限排队更能保护系统，但是否拒绝必须依据业务契约和客户端重试行为设计，避免造成重试风暴。

KV Cache 不足时的具体做法由 runtime 决定。vLLM 文档描述了因缓存不足而抢占并在重新准入后重算的行为；其他 runtime 可采用不同策略。平台应监测抢占、重算、卸载、等待和拒绝，而不是假定“KV 满了就 OOM”或“引擎一定自动排队”。

## 29.10 Streaming、取消和资源释放

流式服务让客户端更早看到输出，但请求和连接可能长期保持。客户端取消、网络断开、超时和模型完成都需要进入明确的生命周期路径。

平台与 runtime 集成时应确认：

- 取消信号是否传到执行引擎，何时停止后续计算。
- 正在执行的一轮能否完成后再释放状态。
- KV blocks、队列槽位和租户预算何时释放。
- 慢客户端导致的发送积压是否会占用过多内存。
- 已发送的 token 如何计入用量与审计。
- 超时或取消后，Prefix Cache 中可复用的块是否继续保留，以及保留多久。

“HTTP 连接关闭”不一定等于 GPU 工作立刻结束。应在目标版本测试取消路径，并用活动请求数、取消到释放的时间和残余资源观察它。

## 29.11 调度观测与故障定位

调度指标应能解释请求为什么等待、被选中、被拒绝或被抢占。建议覆盖：

| 维度 | 指标示例 |
| --- | --- |
| 队列 | 深度、等待时间、队列年龄、超时和拒绝数 |
| 执行集合 | waiting/running 请求数、活跃序列、每轮处理 token |
| 阶段 | Prefill/Decode 轮次与耗时、TTFT、ITL/TPOT、端到端 |
| KV 状态 | 已用/可用 blocks、前缀命中 token、抢占、重算、卸载 |
| 生命周期 | 完成、取消、失败、取消到资源释放时间 |
| 服务目标 | 按模型/等级聚合的 SLO 达成率、错误率和有效吞吐 |

指标的名称和计算边界随 runtime 而异。vLLM、TensorRT-LLM 与 SGLang 的指标不能只靠同名字段比较。多租户归因还要控制标签基数；原始 prompt 和无限增长的请求 ID 不应直接进入指标标签。

排查高 p99 时，可以按顺序比较流量长度分布、队列年龄、Prefill/Decode 阶段、KV 预留与抢占、取消释放、租户份额和模型版本。若只有平均吞吐或 GPU 利用率，通常无法区分调度等待、缓存压力和客户端流式背压。

## 29.12 如何比较调度策略

比较策略时固定模型与系统环境，并用目标服务的代表性到达分布和 token 长度组合。至少分别测试：

1. 短输入/短输出、长输入/短输出、短输入/长输出和混合负载。
2. 冷缓存、热 Prefix Cache 和缓存污染/驱逐。
3. 低负载、接近容量和过载时的队列行为。
4. 长短租户混跑与优先级突发。
5. 取消、慢客户端、deadline、OOM/worker 故障和 runtime 重启。
6. 不同优先级或队列策略下的 TTFT、ITL/TPOT、端到端、SLO 达成、拒绝和有效 token 吞吐。

记录运行时版本、scheduler 配置、队列排序规则、KV 状态和指标定义。若一个策略在某一负载下降低平均延迟，却让长请求超时或低优先级饥饿，应在结果中体现，不要只比较单一 tokens/s。

## 29.13 面试回答框架

被问到“如何设计大模型推理调度”时，可以这样组织回答：

~~~text
我先定义服务目标和请求画像：输入/输出长度、到达模式、上下文、缓存命中、租户优先级、TTFT/ITL/TPOT 和 deadline。入口做长度、配额、队列容量和可路由性检查，再将允许的请求交给 runtime。

Runtime 在迭代边界维护 running set 和 waiting queue，为 Prefill 与 Decode 选择本轮工作；每轮受 token、活跃序列和 KV Cache 等预算约束。KV Cache manager负责分配、复用、驱逐和释放，缓存不足时可能排队、抢占重算、卸载或拒绝，具体语义按 runtime 版本确认。

队列策略在 FIFO、优先级、长度分级和缓存感知之间取舍，并配置老化、等待期限和租户配额。最后用代表性长度分布和并发压测 TTFT、ITL/TPOT、端到端、SLO 达成率、队列、缓存、抢占、取消和公平性，再决定是否上线。
~~~

## 29.14 常见误区

**误区一：Continuous Batching 就是任意时刻把请求塞入正在执行的 GPU kernel。**

通常调度在引擎可处理的迭代或批次边界更新；异步流水线会改变细节，但不意味着执行中的 kernel 可随时改写。

**误区二：PagedAttention 本身就是队列调度算法。**

它处理 KV 状态的分页映射与内存管理；谁先执行、谁排队或被限流由 scheduler 和准入策略决定。

**误区三：Token Budget 等于真实 GPU 成本。**

Token 数是有用的代理指标，但输入/输出阶段、上下文、模型结构和硬件都会改变资源消耗。

**误区四：短请求优先能同时降低所有人的延迟。**

它可能改善短请求平均值，却让长请求等待更久。要用最大等待、队列老化或服务等级策略保护长请求。

**误区五：KV Cache 满时只有 OOM 一种结果。**

Runtime 可能等待、驱逐、抢占重算、交换/卸载或拒绝；平台必须观察和测试真实行为。

**误区六：GPU 利用率越高，调度就越好。**

高利用率可能伴随排队过长、尾延迟恶化或低优先级饥饿。评价要同时看服务目标、有效吞吐、公平性和失败。

## 29.15 面试题与练习

### 面试题一：Continuous Batching 和请求级静态 batching 有什么区别？

前者在迭代边界重新选择运行请求，已完成请求可以退出，新请求有机会加入；后者常以整批请求作为调度单位。目标是减少输出长度差异造成的空等，但收益取决于 KV 管理、调度和负载。

### 面试题二：PagedAttention 与 Continuous Batching 为什么常一起出现？

动态加入、退出和增长需要灵活分配 KV 状态。分页 block 管理能更好地支持这种生命周期和共享，但它不决定请求顺序，也不替代 scheduler。

### 面试题三：怎样避免长请求压住短请求，同时不让长请求饥饿？

按服务目标选择队列分级、chunked prefill、优先级、aging、deadline 或保底份额；用短请求与长请求各自的 p95/p99 和队列年龄验证取舍。

### 面试题四：KV Cache 不足时平台应该关注什么？

目标 runtime 的排队、驱逐、抢占/重算、卸载、拒绝和 OOM 语义；记录对应计数、请求阶段延迟和用户侧错误，并通过代表性负载确定准入与容量策略。

### 练习

1. 对 block size 为 16 的两个独立请求，分别以 100 和 33 个 token 估算所需 block 和尾部空位；再说明前缀共享怎样改变物理 block 计数。
2. 为长输入/短输出和短输入/长输出两类请求设计调度指标，说明如何观察它们对彼此 TTFT 与 ITL 的影响。
3. 设计一个多租户排队策略，写明优先级、老化、配额、最大等待和低优先级保底规则。
4. 为 runtime 的 KV Cache 不足路径列出需要验证的状态、指标、错误和恢复行为。
5. 设计策略对比负载，覆盖冷/热缓存、过载、取消、慢客户端和长短请求混跑；明确测量边界。
6. 解释为何只看平均吞吐或 GPU 利用率不足以判定调度策略好坏。

## 29.16 本章小结

Continuous Batching 在可调度边界动态维护运行请求集合，适合输出长度不一的生成工作负载。PagedAttention 一类方法管理 KV 状态的 block 分配和共享，scheduler 决定每轮工作，准入策略决定哪些请求可以等待或进入执行。

调度同时受 token 工作量、活跃序列、KV 容量、队列期限、租户策略和服务目标约束。FIFO、短工作优先、优先级、deadline 和 cache-aware 等策略各有代价，没有适用于所有负载的单一最佳配置。Token 数只是资源代理量；KV 不足、取消与慢客户端也需要明确的状态和资源释放路径。

上线前应以目标 runtime 版本和代表性负载测试队列行为、阶段延迟、SLO、抢占/重算、缓存复用、公平性与过载处理。下一章进入模型路由：模型选择、能力路由、成本路由和降级路由。
