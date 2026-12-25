# 第 21 章：vLLM memory management

## 21.0 本讲范围与资料

本章从线上容量问题出发：GPU 显存都被什么占用？为什么请求一多、上下文一长，KV Cache 会先成为并发瓶颈？请求结束后，缓存块怎样释放、保留或淘汰？空间不足时，服务怎样在等待、抢占、重算和 offload 之间取舍？

我们沿用 block pool、block size、prefix cache、eviction、admission 和 preemption 这些概念讲 vLLM-like memory management。底层类名、默认参数和某种 cache layout 都会随版本变化。本章引用 PagedAttention 原论文说明分页管理的出发点，并用 vLLM v0.32.0 官方文档核对 prefix cache、参数、指标和混合 cache 的版本边界。

本章不计算任意模型的完整显存账单，也不展开具体 GPU kernel、量化 cache 格式、远端 KV connector 或多机 cache 协议。遇到实际容量问题时，应在目标模型、硬件、推理版本和请求分布上测量。

资料入口：[PagedAttention 论文](https://arxiv.org/abs/2309.06180)、[vLLM v0.32.0 Prefix Caching](https://docs.vllm.ai/en/v0.32.0/design/prefix_caching/)、[vLLM v0.32.0 Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)、[Hybrid KV Cache Manager](https://docs.vllm.ai/en/v0.32.0/design/hybrid_kv_cache_manager/)。

## 21.1 本章目标

读完后，你应该能用一张显存清单解释为什么“GPU 还没算满”不一定代表 KV 空间充足；能讲清 block pool、request block table、free queue、ref count 和 prefix cache 各自解决什么问题；还能分清缓存淘汰与请求抢占，判断参数调整是在改变本轮计算量、活跃请求数，还是每个实例可用的显存预算。

遇到 OOM 或等待变长时，你也应该能提出一套排查顺序：先确认显存被谁使用，再看 KV blocks、等待队列和抢占情况，最后根据瓶颈调整容量、并发或缓存策略。

## 21.2 LLM serving 的显存都花在哪里

推理 worker 的 GPU 显存可以先分成四类：模型权重、KV Cache、执行时的临时工作空间，以及当前进程之外的显存占用。vLLM v0.32.0 的内存分析文档也分别统计模型权重、执行期间的激活峰值、NCCL 和 attention backend buffer，以及其他进程使用的显存。[vLLM v0.32.0 GPU memory profiling](https://docs.vllm.ai/en/v0.32.0/api/vllm/utils/mem_utils/)

| 显存部分 | 什么时候变化 | 排查时的意义 |
| --- | --- | --- |
| 模型权重 | 加载模型时占用，通常相对固定 | 决定留给 cache 和运行时 buffer 的基础空间 |
| KV Cache | 活跃请求处理 prompt 和生成 token 时增长，结束后释放或缓存 | 直接影响可以同时承载多少上下文和请求 |
| 激活与工作空间 | 执行模型、attention、采样或捕获运行图时变化 | 可能产生峰值；不能把全部剩余显存都算给 KV |
| 通信、驱动及其他进程 | 随并行方式、系统和同卡任务变化 | 会影响启动时 profile 与实际运行时可用空间 |

因此，`nvidia-smi` 显示的整卡用量不能单独回答“KV Cache 还剩多少”。同样，服务日志中 KV 利用率很高也不等同于 GPU 上每个字节都被 KV 占用。

## 21.3 KV Cache 为什么是核心难点

模型处理 prompt 时，会为后续 attention 保存历史 token 的 key 和 value；生成时，这份历史状态要继续留着，后面的 token 才能接着使用。对常见的 full attention 模型，请求上下文越长、同时活跃的请求越多，KV Cache 通常就越大。它和权重不同，会随着每个请求的处理进度动态增长。

模型结构也会影响每个 token 的 cache 开销。比如 GQA 让一组 query heads 共享较少的 key/value heads，通常能减少需要保存的 KV 数据；这是模型结构的选择，不是 serving 时临时调低 `max_num_seqs` 那类运行参数。[GQA 论文](https://arxiv.org/abs/2305.13245)

KV Cache 难管理还因为请求长度和生命周期不同：短请求很快结束，长请求可能持续几十秒；有的被取消，有的共享相同前缀；生成长度也未必能在请求到达时准确预知。内存管理要同时处理增长、回收、复用和容量不足。

## 21.4 从连续 cache 到 block pool

想象给每个请求提前划一块很长、连续的显存。请求最后可能远没用到预留长度，留下大片空位；如果一开始预留得很短，后面增长时又要搬移或重排。请求到达和结束的时间不同，还会让空闲空间被切成许多难复用的小段。

PagedAttention 把 KV Cache 切成固定大小的 blocks。每个请求按逻辑顺序使用自己的 blocks，但它们在物理显存中可以分散在不同位置。新 token 需要更多缓存时，系统再追加 block；不需要提前为最大输出长度预留一整段连续区域。[PagedAttention 论文](https://arxiv.org/abs/2309.06180)

| 请求的逻辑顺序 | block 1 | block 2 | block 3 |
| --- | --- | --- | --- |
| 物理显存中的位置 | GPU block 17 | GPU block 5 | GPU block 88 |

请求仍然按 token 顺序访问；block table 负责把逻辑位置映射到这些物理位置。分页管理能缓解连续分配造成的浪费和碎片，但不会创造额外显存，也不会让 KV Cache 无限增长。

## 21.5 Block pool 的基本数据结构

把管理器想成显存区里的仓库和一份借还账本。主要部件可以这样理解：

| 部件 | 记录什么 | 解决什么问题 |
| --- | --- | --- |
| Block pool | 推理启动后可管理的 physical blocks | 统一追踪哪些 block 正在使用或可回收 |
| Request block table | 一个请求按逻辑顺序使用哪些 physical blocks | 让 attention 找到该请求正确的历史 KV |
| Free queue | 当前没有活跃请求引用、可以回收的 blocks | 新工作要空间时，从哪里拿 block |
| Prefix cache map | 哪个前缀 hash 对应哪些已计算 blocks | 相同前缀到达时能否跳过重复 prefill |
| Reference count | 每个 block 目前被多少请求引用 | 防止一个请求结束时误释放另一个请求仍在使用的 block |

vLLM v0.32.0 的 prefix caching 设计文档展示了这些数据结构，并说明其 block pool 和 free queue 的一种具体实现。其他系统不一定使用相同类名或链表实现，但“谁在用这块内存、何时可以复用”必须有明确账本。[vLLM v0.32.0 Prefix Caching 数据结构](https://docs.vllm.ai/en/v0.32.0/design/prefix_caching/)

## 21.6 Page size 和 block size

`block_size` 表示一个 block 容纳多少 token 的 KV。物理存储一个 block 需要多少字节，还取决于模型层数、KV heads、head dimension、KV 数据类型以及 cache layout。vLLM 混合 cache 文档把 block size 定义为 block 内的 token 数，把 page size 用作物理内存大小的概念；hybrid 模型还需要处理不同 layer group 的 page size 对齐。

block size 是取舍：块较大时，同样长度可能需要管理的 block 数更少，但尾部没填满的部分可能浪费更多；块较小时，尾部空位更少，代价是管理和映射的 block 更多。PagedAttention 论文也讨论了较大 block 对硬件利用和内部浪费的不同影响。

对读者最实用的结论是：block size 不表示请求的最大上下文长度；它是分配粒度。调它可能影响内存碎片、管理成本和执行性能，需要针对版本、模型和负载测量。GQA/MQA 等结构会改变每个 token 需要保存多少 KV 数据，但不会改变“逻辑 token 通过 block table 找物理缓存”的管理思路。

## 21.7 Prefix cache 如何嵌入 memory management

假设企业助手的很多请求都以同一段公司说明和安全规则开头，后面才接不同的用户问题。若前缀对应的 KV blocks 还在 cache 中，新请求可以尝试复用它们，少做一部分重复 prefill。

在 vLLM v0.32.0 的 prefix cache 设计中，hash 会考虑前面的 prefix、当前 block 的 token，以及可能影响结果的额外信息；文档说明只缓存 full blocks。额外信息可以包括 LoRA ID、多模态输入 hash，或用于隔离不同租户的 cache salt。[vLLM v0.32.0 hash 与 cache isolation](https://docs.vllm.ai/en/v0.32.0/design/prefix_caching/)

这样做有两个工程含义。第一，文本里看起来相同的片段不一定处在相同上下文，不能只比较当前 block 的字面 token；第二，多租户场景还要考虑缓存隔离，不能为了命中率忽略不同模型、adapter、图片内容或租户边界。

Cache 命中只是复用机会，不代表一定有空闲容量。正在运行的请求可能仍引用这些 block；没人引用的 cached block 也可能因为显存压力而被淘汰。Prefix cache 的价值要结合 hit、prefill 时间和 KV 使用情况判断。

## 21.8 Free queue 和 LRU eviction

请求 A 结束后，它使用的前缀 blocks 可能仍有复用价值。此时 block 可以没有活跃请求引用，同时仍留在 prefix cache 中，等待后续请求命中；它也可以排在 free queue 里，表示空间紧张时允许被回收。

当新请求需要 block，而 free queue 中最早、最久未触碰的 block 仍挂在 cache map 上时，管理器可以先移除该 block 的缓存映射，再把物理空间给新请求。这一步叫 eviction。vLLM v0.32.0 文档描述的是从 free queue 头部选择 LRU cached block 并移除其 hash。

把几个词分开记：

- **Free**：没有运行中请求继续引用，可以重新分配。
- **Cached**：已有计算结果保留着，未来可能被相同前缀命中。
- **Evict**：丢掉 cache map 中的可复用资格，以便回收或覆盖这块空间。

Eviction 的对象应是可安全回收的缓存块；它本身不打断仍在使用该 block 的请求。这和下一节的 preemption 不同。

## 21.9 Ref count 和共享 blocks

如果请求 A 和请求 B 复用了同一段系统前缀，那么它们可能同时引用相同 physical blocks。假设共享部分有两个 blocks，A 与 B 都在使用时，每个 block 的引用数就不能按单个请求的释放动作直接归零。

A 结束时，管理器减少这些共享 blocks 的引用计数。只要 B 仍在使用，block 就必须继续保持有效；等最后一个请求也结束后，引用数才归零，block 才能进入可回收队列。

这就是 reference count 的用途：它保证一个请求的结束不会破坏另一个请求正在读取的 KV。实现时还要考虑重复结束通知、取消与正常完成同时到达等情况，避免重复减引用或过早复用。

## 21.10 Preemption 和 recompute

假设 block pool 没有可回收空间，新请求也无法拿到它所需的 blocks。系统可以先让它等待，或根据入口容量拒绝；也可以抢占正在运行的请求，释放那些请求占用的 KV Cache。

Preemption 会打断活跃请求的正常推进。之后系统可能重新计算该请求之前的状态，也可能通过某种 offload/恢复路径取回状态。重新计算的代价是额外 GPU 工作和更长的请求延迟；频繁抢占通常说明并发、上下文长度或 KV Cache 预算需要重新检查。

策略必须写清版本边界：vLLM v0.32.0 的 optimization 文档说明 V1 默认使用 `RECOMPUTE`，而不是 `SWAP`，理由是该架构下重算开销较低。[vLLM v0.32.0 Preemption](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/) 这不是所有 serving engine 或未来版本的统一默认值。

## 21.11 Swap、offload 和多级 KV Cache

Preemption、recompute 和 offload 不是同一操作。Recompute 释放 GPU 上的 KV，后续需要时重新跑模型；offload 把暂时不用的 KV 数据移到另一种存储层，后面可能再搬回来；Swap 是某些系统用来描述暂停请求和换出状态的路径，具体含义要看实现。

慢一层的存储能增加可容纳的状态，却要付出数据搬运成本。若 decode 很频繁地从 CPU 内存取 KV，PCIe 带宽和传输延迟可能直接影响 token 间隔；如果请求长时间不活跃，offload 才可能值得考虑。

vLLM v0.32.0 配置文档提供了可配置的 KV offloading buffer 和 backend，包含 native 与 LMCache 选项；未配置 offloading 时，不应假设服务自动使用 CPU KV Cache。[vLLM v0.32.0 KV offloading 配置](https://docs.vllm.ai/en/v0.32.0/api/vllm/config/)

因此做容量设计时，先问请求是否真的需要在 GPU 外保留 KV，再测量搬运耗时和恢复频率。多层存储不是单纯“显存不够就把数据移走”，它会改变请求恢复路径和延迟分布。

## 21.12 Chunked prefill 和 memory budget

长 prompt 会带来两种压力：本轮要做较多输入计算；请求进入生成阶段后，prompt 对应的 KV 还需要占用缓存。Chunked prefill 把 prompt 的计算分到多轮，能限制单轮安排的工作量，也给 decode 留出调度机会。

但分块本身不会减少 full attention 请求最终需要保留的 prompt KV。它改变的是“哪一轮处理多少输入”，不是“这个请求的所有历史 KV 从此不需要存”。在具体实现中，KV 也可能在开始时按更长范围预留。vLLM v0.32.0 文档提供 `scheduler-reserve-full-isl` 选项，用于检查完整输入长度是否能放进 KV Cache；这提醒我们不能从“prefill 分块”直接推断“只按当前 chunk 预留显存”。[vLLM v0.32.0 scheduler 参数](https://docs.vllm.ai/en/v0.32.0/cli/serve/)

因此，调优 chunk 大小或 token budget 主要是在控制每轮执行和调度权衡；评估可容纳多少长上下文时，还要看 KV 的预留策略和 prompt 最终长度。

## 21.13 参数如何影响 memory management

这些参数会影响不同层面的容量，不能把它们都当成“显存旋钮”。

| 参数 | 主要影响 | 调整时要检查 |
| --- | --- | --- |
| `gpu_memory_utilization` | vLLM 实例可使用的设备内存预算，间接影响可给 KV Cache 的空间 | 权重、临时工作区、其他进程和安全余量；它是实例级设置，不是替同卡其他任务做全局协调 |
| `max_num_seqs` | 一轮可处理的序列数量上限 | 提高并发后，活跃请求及其 KV 需求是否增长到容量边界 |
| `max_num_batched_tokens` | 单轮最多安排多少 token 工作 | 影响 prefill/decode 单轮工作量；调低它不等于自动减少已有请求持有的全部 KV |
| `block_size` | KV Cache 的分配粒度 | 内部空位、block 数量、管理与 kernel 访问成本 |
| `tensor_parallel_size` | 模型权重在多 GPU 间如何切分 | 每卡可能留出更多 KV 空间，但通信和同步成本也会增加 |

vLLM v0.32.0 文档把 `gpu_memory_utilization` 描述为 model executor 的实例级显存比例，并建议遇到 preemption 时可以增加该预算、减少 `max_num_seqs` 或 `max_num_batched_tokens`，或调整并行度；并行度也可能带来同步或延迟代价。[vLLM v0.32.0 Optimization and Tuning](https://docs.vllm.ai/en/v0.32.0/configuration/optimization/)

如果只盯参数，不看实际请求长度和等待队列，很容易出现“显存参数调高了，但模型启动失败”或“token budget 调小了，长请求仍占着同样的已分配 KV”的误判。

## 21.14 Hybrid KV Cache Manager：为什么混合模型更复杂

不同层可能保存不同类型、不同长度的状态。Full attention 通常要保留完整历史；sliding-window attention 只依赖最近窗口；某些 state-space 层保存的也不完全是传统 K/V 张量。若管理器假设所有层都按同一种长度和布局分配，可能浪费空间，也可能无法表达模型真实需要。

Hybrid KV manager 的基本工作是识别层的 cache 类型，把需要相同分配规则的层分组，再协调各组需要的 block。vLLM v0.32.0 的设计文档说明其目标之一是支持 full attention 与高效 attention 的组合，并要求管理统一 page size；该文档同时明确标注设计处于早期阶段，部分混合组合和 prefix cache 场景有限制。[vLLM v0.32.0 Hybrid KV Cache Manager](https://docs.vllm.ai/en/v0.32.0/design/hybrid_kv_cache_manager/)

面试中讲清“为什么要分组”就够了：不同层需要的历史长度或状态类型不一样，管理器要让它们共享可控的物理内存池，同时避免给不需要完整历史的层浪费空间。具体支持哪些模型组合，必须查目标版本的文档。

## 21.15 Memory metrics 应该看什么

观察整卡显存之外，还要看引擎内部的 cache 和请求状态。vLLM v0.32.0 的 metrics 文档列出 KV cache usage、waiting/running 请求数、prompt/output token 数、prefix cache 查询与命中、队列时间、prefill/decode 时间和 TTFT 等指标。[vLLM v0.32.0 Metrics](https://docs.vllm.ai/en/v0.32.0/design/metrics/)

按问题组合观察：

| 现象 | 优先核对 |
| --- | --- |
| KV usage 长期接近满，waiting 数增加 | free blocks、请求上下文长度、并发限制、preemption 计数 |
| prefix cache 命中很多，但 TTFT 改善不明显 | 请求是否主要卡在 queue 或其他阶段；命中是否覆盖了主要 prompt 工作 |
| GPU 显存接近上限，但 KV usage 不高 | 权重、激活峰值、attention/通信 buffer、同卡其他进程 |
| 请求完成后 KV usage 不下降 | finished/aborted/failed 清理路径、共享 block 的引用计数、指标更新时间 |
| TPOT 变差且 preemption 增多 | 本轮 decode 是否受长 prefill 或抢占影响；容量与并发是否过紧 |

某些统计可能是比例、累计计数或分位数，不能只看一次采样。要沿同一个压测时间段对照请求长度、等待、cache 使用和 preemption，判断变化是否同步。

## 21.16 常见 OOM 和性能问题

**启动阶段就 OOM。** 先看模型权重、临时激活峰值、attention/通信 buffer 和同卡进程。此时问题未必是请求太多，也未必能靠减小生成并发解决。

**高并发或长上下文时 waiting 增长。** 看 KV Cache 是否到容量上限、free blocks 是否耗尽、preemption 是否增加，再检查请求的 prompt 和输出长度分布。若用户允许，降低活跃请求数或上下文上限通常比只改单轮 token budget 更直接。

**频繁 preemption。** vLLM v0.32.0 的文档把它与 KV Cache 空间不足关联。检查实例显存预算、并发配置、模型权重在单卡的占用和请求长度；调整并行度时要一并评估同步成本。

**Prefix cache 看起来占用很多。** 判断其中哪些 block 仍有活跃引用，哪些只是可淘汰的缓存；比较 cache 命中、prefill 时间和等待变化。命中率高不代表无需配置容量，也不代表请求的生成阶段 KV 已经消失。

**分块后 TPOT 好了，但并发没上去。** 分块主要控制 prefill 每轮做多少工作；请求进入后仍可能需要保留完整 prompt 的 KV。继续检查 cache 预留策略与总 block 容量。

**offload 后响应变慢。** 区分搬运路径和模型计算路径；若每轮 decode 都要等待 KV 回传，额外容量可能换来了更差的 TPOT。用迁移耗时和恢复频率决定是否值得保留 offload。

## 21.17 面试官会怎么问

**问：vLLM 为什么把 KV Cache 做成 blocks？**

回答请求长度动态变化、连续预留会造成碎片或浪费；block pool 允许逐步追加和回收，block table 再把逻辑 token 位置映射到物理 block。补充这缓解分配问题，但不增加 GPU 的物理容量。

**问：Prefix cache 里的 block 能不能直接回收？**

先看引用计数。没有活跃请求引用时，block 可以是可回收的缓存块；有新请求需要空间时，可以淘汰其 cache 映射。仍被请求引用的 block 不能因为 LRU 就覆盖。

**问：Eviction 和 preemption 有什么区别？**

Eviction 清掉不再被活跃请求使用的 cached block，目的是回收可复用空间；preemption 会暂停活跃请求释放它的 KV，之后可能重算或恢复，代价是影响该请求延迟。

**问：Chunked prefill 能解决显存不足吗？**

它主要控制单轮处理多少 prompt token，改善调度粒度；请求最终仍要保存其需要的 prompt KV。还要查实现是否预留完整输入、模型是否使用窗口 attention，以及实际 block 预算。

## 21.18 标准回答模板

> 推理服务的 GPU 显存不只放 KV Cache，还要放模型权重、执行期间的临时工作空间和通信 buffer。KV Cache 会随活跃请求和上下文增长，所以它经常限制并发。PagedAttention 把缓存分成固定大小的 blocks；请求通过 block table 映射到物理块，manager 用 free queue、引用计数和 prefix cache 记录谁在使用、哪些结果可以复用。
>
> 没有活跃引用的 cached block 可以在新请求需要空间时被 eviction；如果连可回收 block 都不够，系统可能等待、拒绝或 preempt 活跃请求。Preemption 会带来重算或数据迁移成本，和单纯淘汰缓存不同。调优时要一起看实例显存预算、活跃序列、单轮 token 工作量、请求长度、KV usage、等待和 preemption 指标；分块 prefill 改变单轮调度量，本身不减少 full attention 请求最终需要的 KV。

> 如果涉及 vLLM 的参数或默认策略，我会先说明版本。例如 v0.32.0 的 V1 文档说明默认 preemption 使用 recompute。之后再结合目标负载测量 TTFT、TPOT、队列和 KV 使用，判断该策略是否适合当前服务。

## 21.19 小练习

1. **做容量判断。** 三个请求分别有 12、20、30 个已处理 token，block size 为 4。若没有 prefix sharing，画出它们各自需要的逻辑 blocks；再说明为什么这不能直接推出整张 GPU 需要多少字节。
2. **走一次 prefix hit。** A 和 B 共享两个完整前缀 blocks，A 先结束、B 仍在运行。写出两块的引用数如何变化，以及什么时候能进入可回收队列。
3. **区分三种动作。** 显存紧张时，分别说明 eviction、preemption-recompute 和 CPU offload 改变了什么、影响了哪个请求、可能增加什么成本。
4. **排查 OOM。** 线上启动正常，但长 prompt 高峰时 waiting 和 preemption 同时增加。列出你会先看的五项指标，以及两种有代价的缓解方案。
5. **解释分块边界。** 一条长 prompt 被分成多轮 prefill 后，为什么单轮执行压力下降，但总 KV 容量仍可能不足？

## 21.20 本章总结

GPU 显存里有权重、KV Cache 和运行时工作空间等多类占用。KV Cache 会随着请求上下文和并发增长，是 serving 容量管理的重点，但它不是整张显卡显存的全部。

Block pool、request block table、free queue、ref count 和 prefix cache 分别处理物理分配、请求映射、空闲复用、共享所有权和前缀命中。Eviction 回收不再被活跃请求引用的缓存；preemption 打断活跃请求，恢复时可能要重算；offload 则把数据移到更慢的存储层，各有代价。

线上调优要把显存来源、请求长度、KV usage、waiting、preemption 和延迟放在一起判断。参数改变的是不同容量边界，chunked prefill 改变单轮工作量；没有任何一个参数能替代对目标负载的测量。

## 本章面试题

**Q1：vLLM memory management 管哪些内存对象？**
回答要点：GPU 权重/激活/临时/工作区、KV Cache 块池/块表/引用/共享/COW、CPU/pinned/swap/offload、运行时 buffer/cuda graph、碎片/预留/统计/水位/OOM 处理；不同版本细节不同，关键区分静态权重与动态 KV 及释放/回收。

**Q2：GPU memory utilization 参数控制什么、为什么不能设太高？**
回答要点：通常设 vLLM 可占 GPU 显存比例/目标，剩余给激活/kernel/临时/系统/其他进程/碎片；太高会 OOM/崩溃、与同卡其他任务冲突，太低 KV 少/并发低/拒绝；需按模型/硬件/负载/激活/峰值/碎片实测留安全余量/动态调整。

**Q3：KV Cache 内存池/块/预分配怎样工作？**
回答要点：启动/模型加载后按预算预先分配 KV 块池（GPU tensor/块数/block size/头维/层/精度），运行时按块分配/回收/共享/COW/块表；预分配避免运行期碎片/OOM 但容量固定；块数×块大小×每 token 字节=可容纳 KV；并发/上下文/输出受其限制。

**Q4：为什么显存碎片/OOM 会在长运行/多请求后出现？**
回答要点：块/临时/激活/输出/缓存/第三方/内存分配器碎片、长上下文/输出突发、批/峰值、KV 满/驱逐/共享/引用、解码/工具/多模态/评估、内存泄漏/幽灵请求、CUDA graph/workspace、CPU offload/传输；需监控/水位/预留/块/请求释放/取消/隔离/限流/容量。

**Q5：vLLM 的 swap/recompute/preemption 怎样与显存管理结合？**
回答要点：KV 不足/抢占→换出到 CPU（swap/复制/带宽/延迟）或丢弃重算（recompute/块/重复前向）或取消；恢复需块/状态/一致/延迟/吞吐/公平/SLO；哪种优先/阈值/成本/抖动/版本；调度器/块/worker 配合。

**Q6：KV Cache 与激活/临时显存怎样相互影响？**
回答要点：两者共享 GPU 显存；大 batch/长 prefill/大模型/attention/中间/重算会占激活/临时，压缩可用 KV/并发；memory utilization 需留空间；chunked prefill/小批/offload/融合/重算/并行/kernel 影响峰值；调度需同时考虑。

**Q7：Prefix/Prompt Cache 在显存管理中的成本与收益？**
回答要点：共享/复用前缀 KV 节省重复 prefill/显存但需块/引用/COW/hash/索引/失效/隔离/权限/版本/淘汰；缓存占用 KV 池，可能挤掉其他请求/并发/公平；命中可减轻显存压力/提速，未命中占资源；需容量/策略/监控。

**Q8：多 GPU/TP/PP/Offload 的内存管理边界是什么？**
回答要点：每卡权重/激活/KV 分片/复制/流水/通信 buffer/主存/CPU/NVMe/Remote；TP 需分片/一致/层/头；PP 层/微批/中间；EP 专家分布/路由/副本；offload 传输/预取/延迟/一致性/故障；资源账按每卡/每层/每状态。

**Q9：怎样观测/调优 vLLM 显存与容量？**
回答要点：看总显存/已用/权重/KV 池/块空闲/使用/碎片/共享/请求 KV/激活/临时/峰值/OOM/抢占/swap/缓存命中/并发/上下文/输出/batch；调 memory utilization/block size/gpu memory/窗口/量化/长度/并发/offload；必须压测+真实负载+长跑/故障/泄漏，不只调参数。

**Q10：显存相关的常见工程坑有哪些？**
回答要点：按峰值或标称显存配置不留余量/同卡共驻冲突；长上下文/长输出/大 batch 突发 OOM；块/引用/COW 泄漏/重复释放/取消未清；版本/CUDA graph/编译/临时/工作区/CPU offload；OOM 恢复/请求错误/队列/重试；安全/隔离/多租户/监控/测试不足。
