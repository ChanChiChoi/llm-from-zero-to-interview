# 第 16 章：vLLM 解决什么问题

第二部分我们从 0 搭了 MiniEngine。现在让它接收三个请求：A 已经开始 decode，B 刚做完 prefill，C 在 waiting queue 里等着。A 很快到达 EOS，B 还要生成很久，C 的 prompt 又比较长。

这个场景会暴露两类系统问题：

1. **请求怎么一起运行？** 固定 batch 或固定 decode group 很难让刚完成的请求及时退出、让新请求及时加入。
2. **每条请求的 KV Cache 放在哪里？** 请求长度不断变化，如果存储结构要求连续空间或一次预留很多位置，显存会浪费，也不容易回收和复用。

vLLM 是研究这些问题的一个重要 serving engine 样本。本章从请求的去向和缓存的分配讲起，再说明 PagedAttention、iteration-level scheduling 与当前 vLLM V1 scheduler 的关系。重点是理解它要解决的系统问题，不把单一论文的算法或旧版类名当成所有版本的实现说明。

## 16.0 本讲范围与资料

本章聚焦四件事：

- MiniEngine 的固定 DecodeGroup 和简化 KV 管理为什么难以支持动态请求流。
- PagedAttention 如何通过逻辑 block 到物理 block 的映射，支持 KV Cache 按需增长和回收。
- iteration-level scheduling / continuous batching 如何在生成步骤之间重新选择请求。
- KV manager、scheduler、model worker、API 和输出路径如何配合，以及这套结构的适用边界。

研究依据分成三类：

1. PagedAttention 机制参考 Kwon 等人在 SOSP 2023 的论文；论文中的性能数字只适用于论文的模型、硬件、基线和 workload。
2. 请求可在迭代边界进出 batch 的思想参考 Orca 在 OSDI 2022 提出的 iteration-level scheduling；Orca 与 vLLM 是不同系统。
3. 当前 vLLM 组件分工和 V1 调度行为参考 vLLM `latest` 架构文档与 prefix caching 设计文档。它们会随 release 演进；具体部署要查对应版本。

资料入口：

- [PagedAttention 论文（SOSP 2023）](https://doi.org/10.1145/3600006.3613165) / [arXiv 版本](https://arxiv.org/abs/2309.06180)
- [Orca 论文（OSDI 2022）](https://www.usenix.org/conference/osdi22/presentation/yu)
- [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)
- [vLLM PagedAttention 页面](https://docs.vllm.ai/en/v0.12.0/design/paged_attention/)
- [vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
- [vLLM V1 Prefix Caching Design](https://docs.vllm.ai/en/stable/design/prefix_caching/)

来源版本、可支持事实和未验证边界见[研究记录](../../research/book-24-llm-inference-engine/book24-vllm-scheduler-kv-evidence-2026-12-02.md)。本章没有运行 vLLM、模型或 benchmark，也没有比较不同 runtime 的性能。

## 16.1 为什么要从 MiniEngine 过渡到 vLLM

MiniEngine 已经会把请求放进 waiting queue、选择请求做 prefill、让 DecodeGroup 继续生成，并在结束后清理请求。它适合教学，因为你能逐行追踪状态。但它的 cache 和 batch 结构是刻意简化的：DecodeGroup 形成后有固定行顺序，新请求通常要等后续调度并另建 group；结束的行可能保留为 mask 占位；没有完整的 KV block allocator 和生产级抢占恢复。

现在回到 A、B、C：

- A 结束时，MiniEngine 的固定 group 可能还要保留它的占位，因为 cache 行与其他请求的 mask/位置绑定。
- C 已经在等，但简化 scheduler 不能把它随意插入 A、B 共用的 cache group。
- A、B、C 的 prompt 和输出长度不同；没有统一 cache 账本时，很难准确知道还能安全接收多少请求。

这些是教学实现的边界，不代表所有早期 serving 系统都以同样方式工作。vLLM 的价值在于把动态请求调度和 KV Cache 分配当成 engine 的核心工作，提供更完整的请求、内存和执行协作机制。

## 16.2 vLLM 的核心定位

从工程分层看，vLLM 是模型推理与 serving engine。当前文档展示了 Python 离线入口、在线 API server、Engine Core、scheduler、KV cache 管理和 GPU worker 等组件；在线部署也可以提供 HTTP API。

| 层 | 主要负责什么 | vLLM 与这一层的关系 |
| --- | --- | --- |
| API/协议 | 接收 HTTP 请求、解析字段、流式返回 | vLLM 提供服务入口和 API 适配能力 |
| Inference engine | 请求调度、模型执行、KV cache、采样和输出 | vLLM 的核心职责 |
| 企业平台 | 鉴权、租户配额、路由、灰度、审计、计费和服务治理 | 通常还需由外围平台或部署系统提供，不能因为启动了 vLLM 就默认具备 |

因此，“vLLM 有 HTTP server”不等于“它自动包含企业推理平台的所有功能”。同样，vLLM 也不只是一个更快的 `model.generate()`：多请求同时运行时，调度和 cache 生命周期是它的重要工作。

## 16.3 vLLM 之前的痛点

沿一次请求的生命周期看问题，比先背几个术语容易。

**请求刚进入时：系统怎么判断能不能接？** 已有请求正在占用 KV Cache，新的长 prompt 可能需要大量 cache。只按“队列里有几条”做准入，不一定能看出剩余 token/cache 容量。

**请求正在生成时：KV Cache 怎么增长？** 输出长度事先不确定。若存储方案要为最大输出预留很多位置，短回复会留下未用空间；若要求每条序列占用连续区域，请求增长和释放也更难安排。

**请求结束时：空间怎么回收？** A 结束后，A 的 cache 应及时变成可复用资源；如果它与其他请求共享前缀，还不能把仍被引用的 block 错误释放。

**请求持续变化时：谁进入下一轮？** B 还在 decode，C 已排队，A 已完成。scheduler 需要在模型迭代结束后重新判断运行集合，同时遵守 token 和 cache 容量限制。

**性能变差时：如何定位？** 只看模型 forward 不够；还要知道 waiting 数、运行数、KV cache 使用、抢占和 prefill/decode 的工作情况。

这些问题相互牵连：cache 空间决定请求能否进入下一轮，调度决定哪些请求占用 cache，完成和失败路径决定 block 何时可以复用。

## 16.4 PagedAttention 解决什么

先看操作系统分页的直觉：程序使用逻辑地址，不要求对应内容在物理内存里一整段连续。PagedAttention 借用这种“逻辑位置和物理位置分开映射”的思路管理 KV Cache。

一个请求的逻辑 token 顺序仍然是连续的：

```text
逻辑 block：  A-0 -> A-1 -> A-2
```

它们实际放在 GPU 物理 block 时可以分散：

```text
物理 block：  17、5、23
block table： A-0 -> 17，A-1 -> 5，A-2 -> 23
```

可以按一个请求的增长过程理解：

1. Prompt 的 KV 位置进入一个或多个逻辑 block。
2. KV manager 从物理 block pool 分配空闲 block，并记录映射关系。
3. 新 token 产生时，当前 block 还有位置就继续写；满了才申请下一个物理 block。
4. 请求完成后，engine 根据引用关系释放或保留 block；其他请求可以再使用可回收的物理 block。

这样做不需要把每条请求的 cache 放在一个不断扩大的连续区域，也不必一开始按最大输出长度为每条请求预留完整空间。基础 block 管理仍会留下最后一个 block 中未用的位置；block table 查找和非连续访问也有实现成本，并不是“显存零浪费、访问零开销”。

PagedAttention 既指按 block 访问 KV 的 attention 算法，也出现在 vLLM 的 KV 管理设计里。KV manager 负责 block 的分配、映射、引用和回收；attention kernel 按映射读取相应 K/V 数据。不要把它简化成“只有一个显存分配器”，也不要理解成 GPU 在发生传统操作系统那种磁盘 page fault。

分页类比帮助记住映射关系，不代表 GPU cache 真的是操作系统虚拟内存，也不代表每个 runtime 都采用相同 block 表或 kernel 实现。vLLM 当前实现细节要按目标版本的文档和代码核对。

## 16.5 Continuous Batching 解决什么

静态批处理常见的问题是：一批请求被当作一个整体执行，快请求结束后仍受慢请求牵制，新请求要等这一批结束才能开始。Orca 论文提出在模型每次迭代之间重新调度：engine 返回本轮输出后，scheduler 可以移除完成请求，再选择下一轮请求。

用 A、B、C 看差别：

```text
静态 batch：A、B 同时开始 -> A 完成但等 B -> 整批结束 -> C 才开始

逐轮调度：第 1 轮 A、B -> A 完成
          第 2 轮 B，以及“若预算允许”可开始的 C
          后续轮次继续按运行状态重新选择
```

“可考虑 C”不等于 scheduler 必须立刻接收 C。它还要看 prefill token 预算、KV block 是否够、优先级和具体调度策略。Continuous batching 描述的是批次成员能够在迭代边界动态变化，不是让所有请求永远留在同一张固定 batch 张量里。

iteration-level scheduling 的核心思想来自 Orca，但 Orca 的 selective batching、vLLM 各版本的 scheduler 和其他 runtime 的实现不能互相画等号。

## 16.6 vLLM 和 MiniEngine 的对比

以下比较的是本书的教学版 MiniEngine 与 vLLM 当前 V1 文档所描述的系统方向。MiniEngine 是为了讲清机制而简化的，不是与 vLLM 同规格的竞品。

| 问题 | 本书 MiniEngine | vLLM 当前 V1 文档示例 |
| --- | --- | --- |
| 请求 batch | 固定 DecodeGroup，多个 group 分别执行 | scheduler 在每一步重新为 running 与 waiting 请求安排工作 |
| 每步预算 | 教学用请求数/token 代理 | token budget，如 `max_num_batched_tokens` |
| KV 空间 | 没有完整 KV block manager | Engine Core 管理 KV cache，按 block 分配与回收 |
| 长 prompt | 本章不实现 chunked prefill | 当前 scheduler 把 chunked prefill 纳入同一 token-budget loop |
| cache 不够 | 教学代码没有完整抢占恢复 | 当前文档描述抢占后释放 blocks、重新排队并在重入时重算；具体行为随策略和版本 |
| 前缀复用 | 未实现 | Automatic Prefix Caching 可在命中时复用匹配前缀的 KV blocks |

表格说明工程责任如何扩展，不表示所有 vLLM release 都有完全相同的类名、默认策略或时序。

## 16.7 vLLM 不只是 PagedAttention

PagedAttention 很重要，但一个请求能完成还需要许多组件一起工作。当前 vLLM V1 架构文档把在线路径大致分成：

```text
客户端
  -> API Server：HTTP 请求和输入处理
  -> Engine Core：接收输出请求、scheduler 与 KV cache 管理
  -> GPU Worker / Model Runner：准备输入并执行模型 forward
  -> Engine Core：处理本轮输出、更新请求和 cache 状态
  -> API Server：将输出或流式增量返回客户端
```

因此要理解一次服务请求，至少要能问出这些问题：

1. API 如何把请求交给 engine？
2. scheduler 这一轮为每条请求安排了多少 token？
3. KV manager 为它找到了哪些已有 block，又申请了哪些新 block？
4. worker 怎样执行模型并返回 token？
5. 请求结束、取消、抢占或失败后，状态和 cache 怎样收敛？

如果只记住 PagedAttention 名称，却讲不出请求如何入队、分配 cache、执行和完成，面试官仍无法判断你是否理解了 serving system。

## 16.8 vLLM 的请求视角

把一次共享前缀请求从头跟到尾：

```text
请求进入 API
  -> API 做协议解析和输入处理
  -> engine 建立内部请求状态
  -> scheduler 检查可复用的 prefix blocks 和本轮 token 预算
  -> KV manager 增加已复用 block 的引用，或分配新 block
  -> worker 执行本轮模型计算
  -> engine 处理输出 token，更新 cache 和请求状态
  -> 输出处理器交付 delta
  -> 请求完成后释放可回收 blocks
```

如果输入 prompt 的完整 token 前缀匹配到了可复用的 cache blocks，APC 可以跳过这段前缀对应的重复计算；没命中的部分仍要处理。实际命中还受 block 粒度、模型路径、cache 驻留和配置影响，不能只看到两段文本“看起来相同”就断定会命中。

排查问题时也沿着这条路径问：如果排队久，查 scheduler 和 waiting 状态；如果 prefill 慢，查 prompt 长度与 prefix 命中；如果 KV 空间紧，查 active requests、block 分配和抢占；若模型已经产出但用户没看到，继续检查输出和 HTTP 链路。

## 16.9 为什么 KV Cache 是 vLLM 的核心

模型权重通常是在服务启动时加载的一块固定成本。KV Cache 则随活动请求和已处理上下文变化：请求越多、上下文越长、输出越长，需要保留的状态通常越多。

所以要先区分两件事：

- “显存能放下模型权重”表示模型可启动。
- “显存还容得下目标并发的 KV Cache 和运行时工作区”才关系到能否稳定服务这些请求。

KV blocks 不只是字节块，它们还关联 request ID、逻辑位置、引用计数、前缀 hash 和回收策略。一个请求结束，如果 block 仍被其他请求共享，就不能无条件归还；如果已经没有引用，才可以进入可复用池。

PagedAttention 论文把 KV Cache 管理与可服务 batch size 联系起来；当前 vLLM 也提供 KV usage 观测。具体容量仍取决于模型、并行方式、cache dtype、block 配置、上下文长度和运行时版本，不能从论文结论直接推算部署并发。

## 16.10 为什么调度是 vLLM 的核心

有空闲 KV blocks 不代表请求就会自动高效运行。scheduler 还要决定每一步把计算预算给谁：继续推进正在生成的请求，还是处理等待请求的 prompt，是否分块处理长 prompt，cache 不够时要不要抢占某个运行请求。

当前 vLLM V1 架构文档将 scheduler 描述为 token-budget loop：每一步在 running 和 waiting 请求之间安排要处理的 token；这套循环处理 chunked prefill、prefix caching 和 speculative decoding。文档称它没有分离的 prefill/decode 两个 scheduler phase。这个说明绑定当前 V1 文档，不应反推所有历史版本或其他 runtime。

当 KV Cache 不够时，当前文档还描述了 preemption 路径：scheduler 按策略选择运行请求，释放它的 KV blocks，将请求放回 waiting；重入时通常要重算已完成进度，prefix cache 或 KV connector 可能恢复部分进度。抢占能腾出空间，但重算会花时间，因此监控抢占次数和被重算 token 很重要。

调度总是在多种目标间做取舍：提高系统 tokens/s 可能让某些请求等待更久；优先推进 decode 有助于正在输出的用户，却可能增加新请求的 TTFT；接入长 prompt 可能占用本轮 token 预算；限制 active requests 又会降低并发。需要用第十五章的 workload 与 TTFT/TPOT/queue 指标选工作点，而不是只说“动态 batch 一定更快”。

## 16.11 vLLM 适合什么场景

当你有多条在线生成请求、输入输出长度不一，需要服务端维护 KV Cache 并希望 scheduler 动态管理请求时，vLLM 是一个值得评估的候选。它还提供 API server、模型执行和多种调度/缓存功能，适合用来学习现代 serving engine 的组成。

但是否适合具体业务，要先验证：

1. 目标模型、dtype、量化方式和架构是否被该版本支持。
2. 目标 GPU、CUDA、driver 和并行配置能否按计划运行。
3. streaming、结构化输出、多模态、工具调用或租户隔离等功能是否满足需要。
4. 同一真实 workload 下，TTFT、TPOT、throughput、显存和运维成本是否达标。

单请求极低延迟、专用硬件 kernel、边缘部署、特殊模型路径或需要其他 runtime 独有能力时，也可能选择不同引擎或组合。这里不预设赢家；用目标 workload 实测并对齐维护、部署和服务边界。

## 16.12 vLLM 与其他 runtime 的关系

实际项目可能评估 vLLM、SGLang、TensorRT-LLM、TGI、Triton backend 或 llama.cpp 等系统。它们的目标硬件、模型覆盖、API、调度、KV 管理和部署方式不完全相同；不能只看一个榜单或一张吞吐表就下结论。

面试或选型时，先把比较条件列齐：

| 比较项 | 需要问什么 |
| --- | --- |
| 模型与硬件 | 目标模型、量化格式和 GPU 是否受支持？是否需要额外转换？ |
| 请求路径 | HTTP/gRPC、streaming、取消和错误返回是否符合客户端契约？ |
| cache 与调度 | 是否支持所需的 block 管理、prefix reuse、chunked prefill、抢占或多轮会话？ |
| 性能目标 | 同一输入输出长度、并发、到达模式和缓存状态下，TTFT/TPOT/throughput 如何？ |
| 运营约束 | 如何升级、监控、隔离租户、恢复故障、控制资源和管理版本？ |

把这些条件写成同一份 benchmark workload，再比较结果。即使某个系统在一种模型和负载下领先，也不表示它在你的模型、硬件或服务目标下仍领先。

## 16.13 如何阅读 vLLM 源码

读源码先固定版本。文档里的类名、文件路径、配置项和 process topology 会变化；当前 `latest` 文档只能说明检索时版本的架构，不能自动代表你线上部署的 tag。

然后沿一条 request ID 追踪，不要先从所有目录开始背：

1. 从 API/engine 入口看请求如何被规范化并提交。
2. 找到 scheduler 当前一步的 token 选择和容量判断。
3. 跟进 KV manager 如何查缓存、增加引用、分配新 block、释放或驱逐 block。
4. 找 worker/model runner 看输入怎样传进模型并返回输出 token。
5. 回到请求完成、取消、抢占和失败路径，确认状态与 cache 都有收尾。
6. 最后查看 metrics 怎样暴露 waiting/running、TTFT、TPOT、KV usage 和 preemption。

读到 `block table`，先画一行逻辑 block 到物理 block 的映射；读到 scheduler，列出本轮每个 request 处理的 token；读到 cache release，检查是否有共享引用。用小图和请求状态表，比记类名更容易在面试中说明白。

## 16.14 常见误区

**误区一：vLLM 只是把单次 `generate()` 跑得更快。** 它提供的是 serving engine 和相关入口，核心还包括多请求调度、KV Cache 和生命周期管理。

**误区二：PagedAttention 就是 vLLM 的全部。** 它解决 KV Cache 分块寻址的重要问题，但请求准入、scheduler、worker、采样、输出和清理同样影响服务行为。

**误区三：PagedAttention 就是显存中没有任何浪费。** 最后一个 block 可能未填满，block size、内存池和运行时配置也有成本；论文的结果不应写成所有 workload 的保证。

**误区四：操作系统分页类比表示 KV 会自动换到磁盘。** 这里的重点是逻辑 block 到物理 GPU block 的映射；是否 offload、交换或连接其他 KV 存储是不同功能。

**误区五：continuous batching 就是普通固定 batch。** 它强调在迭代边界重选请求成员；具体是如何安排 prefill、decode 和预算，要看 runtime 版本。

**误区六：用了 vLLM 就不会 OOM 或抢占。** KV 空间仍然有限；新请求和生成 token 仍会竞争 block。抢占可以释放空间，但可能引入重算和额外延迟。

**误区七：vLLM 是完整企业推理平台。** 它有 serving API 和 engine 能力，但鉴权、全局路由、配额、灰度、成本治理和企业监控可能仍由外围平台负责。

**误区八：vLLM 对所有模型和负载都最快。** 论文和 benchmark 数字绑定具体版本、硬件、模型、基线与 workload；选型要按自己的目标做等条件比较。

## 16.15 面试追问

**问：vLLM 主要解决什么问题？**

答题顺序：先讲 autoregressive 请求会持续多轮占用资源；多个请求的长度和结束时间不同；engine 要动态调度请求并高效管理增长中的 KV Cache。再分别说明 block-based KV 管理和 iteration-level scheduling，最后补充 API/平台边界。

**问：PagedAttention 的直觉是什么？**

答题顺序：一个请求的逻辑 token 顺序不变，但 K/V 可以分散存放在物理 block；block table 负责映射；新 block 按需分配，结束后依引用关系回收。再说明它有尾部空位和查表成本，并不是操作系统 page fault。

**问：Continuous batching 怎样处理新请求和已完成请求？**

答题顺序：模型跑完一轮后，engine 更新 token 和终态；scheduler 下一轮可以移除已完成请求、考虑 waiting 请求。是否立即接入取决于 token/cache 预算、策略和版本实现。

**问：为什么 block manager 和 scheduler 要一起理解？**

答题顺序：scheduler 决定谁获得本轮计算；所选请求需要 KV blocks；cache 不足时 scheduler 可能要拒绝、延后或抢占；抢占又会改变等待顺序和重算成本。两者共同影响 TTFT、TPOT、吞吐与显存。

**问：paged KV cache 是否等于没有显存碎片？**

答题顺序：它减少连续分配和最大长度预留造成的浪费，但 block 尾部仍可能未填满，block size 和 kernel 也有成本；具体效果要按版本、模型和 workload 测。

**问：用了 vLLM 后，生产系统还需要哪些组件？**

答题顺序：区分 engine/API 能力和外围平台职责。按业务需要检查鉴权、路由、限流、租户隔离、部署、灰度、可观测性、故障恢复和成本治理，并说明它们可以集成在平台或外围服务。

## 16.16 小练习

1. 画出 A 已在 decode、B 刚完成 prefill、C 正在排队时，静态 batch 与 iteration-level scheduling 各自怎样变化。标明“下一轮可考虑 C”与“C 必然立刻进入”的区别。
2. 用 3 个逻辑 block 和 3 个非连续物理 block 画一张 block table；再说明请求增长、最后一个 block 未满、请求结束后分别发生什么。
3. 假设两个 prompt 共享前缀，后半段不同。说明 prefix caching 可能复用什么、仍需计算什么，以及缓存未命中时从哪里重新处理。
4. 阅读目标 vLLM 版本的 architecture overview，沿一条请求写出 API Server、scheduler、KV manager、worker/model runner 和 output processor 各自做的一件事。
5. 设计一个 workload 比较 prefix cache 开/关、不同 prompt 长度和不同并发。列出 TTFT、TPOT、queue、KV usage 和重算/抢占指标；不要预先编造结果。
6. 用自己的话回答：PagedAttention、KV manager、continuous batching 各自解决哪个层面的问题？哪两者需要交换状态？

## 16.17 本章小结

MiniEngine 帮我们看清基础请求流程，也让固定 DecodeGroup、简化 cache 管理和请求生命周期边界显现出来。vLLM 把 KV Cache 和调度作为 serving engine 的核心资源来管理。

PagedAttention 通过 block table 将逻辑 token block 映射到物理 KV block，让 cache 能按需增长和回收；iteration-level scheduling 让 scheduler 在每轮之后重新考虑运行请求。当前 vLLM V1 还用 token budget 统筹 running 与 waiting 请求，并把 scheduler、KV cache manager 和 GPU workers 放在更大的执行体系里协作。

这些机制不是无成本的性能承诺。block 查找、cache 容量、抢占重算、模型支持、API 和部署方式都要按具体版本核对，并通过第十五章定义的同条件 workload 测量。下一章继续深入 PagedAttention，跟踪一个 KV block 怎样从逻辑位置映射到物理显存。

## 本章面试题

**Q1：vLLM 当年要解决的核心问题是什么？**
回答要点：naive/HF generate 的 KV 连续预分配浪费、碎片/预留、批大小/请求到达/长短不齐导致 GPU 利用率低/吞吐/显存差；vLLM 通过 PagedAttention/分块 KV、continuous batching、调度/worker/engine 等系统化提升吞吐/并发/服务。

**Q2：vLLM 的 PagedAttention 与 continuous batching 各解决什么？**
回答要点：PagedAttention 管 KV 分页/块/共享/按需分配，减少碎片/浪费/支持变长/并发/prefix；continuous batching 按 iteration 动态批/完成移除/新请求加入，提升 GPU 利用率/吞吐/减少等待；两者共同但问题不同（存储/调度）。

**Q3：为什么 KV Cache 管理是 LLM serving 的核心难点？**
回答要点：KV 随上下文/输出/并发/层/头/精度增长，显存容量/带宽/碎片/共享/释放/调度决定最大并发/长度/吞吐/延迟/成本；权重固定但 KV 动态/不可预知/请求结束/取消/抢占/prefix/并行使管理复杂。

**Q4：vLLM 的请求调度流程/组件怎样串联？**
回答要点：API/engine 接收请求→Scheduler 选 running/waiting/preempt/prefix/预算→KV Block Manager 分块→Worker/Model Runner 执行 prefill/decode/kernel→Sampler/输出/stream→释放/统计/调度下一步；具体版本组件不同，但责任/状态需对应。

**Q5：vLLM 为什么强调 GPU 利用率/吞吐而非单请求延迟？**
回答要点：生产 serving 要大量并发请求摊薄权重/GPU、提高 tokens/s/成本；PagedAttention/continuous batching/大 batch 提升吞吐/显存利用，但可能增加排队/尾延迟/KV/批；不同 SLO 需调批/调度/预留，不是利用率越高越好。

**Q6：vLLM 的并行（TP/PP/EP）和部署边界是什么？**
回答要点：张量并行切权重/计算/每GPU 显存/通信，TP 对延迟/吞吐影响依模型/网络；流水并行切层/微批/气泡；专家并行 MoE；多副本/路由/多机/网络/KV 管理；并行不是免费/越大越好，需硬件/拓扑/模型/负载。

**Q7：vLLM 的 Prefix Caching/Prompt Cache 与 KV 共享怎样工作？**
回答要点：以 token 前缀/块 hash 识别相同前缀复用已算 KV/块；需模型/版本/位置/注意力/权限/块/失效/引用计数/隔离；节省 prefill/显存/延迟但跨请求/租户/版本安全与一致性；命中率/公平/管理成本。

**Q8：vLLM 的性能瓶颈和参数调优有哪些常见方面？**
回答要点：KV 容量/分页/碎片/前缀命中、调度/批/连续批/抢占、prefill/decode 混合/分块、GPU memory utilization/max seqs/batch、量化/精度/kernel/并行/CPU offload、编译器/cuda graph、输入输出长度/上下文/缓存；版本/模型/硬件依赖，需测量不能抄参数。

**Q9：vLLM 的工程坑和架构边界有哪些？**
回答要点：版本/API/模型/量化/硬件兼容、KV 分页/块/调度/抢占/前缀/并行/worker hang/OOM、吞吐-延迟/SLO/公平、多租户/安全/鉴权/协议/流式/取消、观测指标口径、自定义模型/扩展/维护；不是所有模型/硬件/负载都适用/最优。

**Q10：面试中怎样评价 vLLM 的机制而不是背名词？**
回答要点：从请求/KV/批/调度的资源路径讲：KV 浪费→分页/块/共享；静态批→continuous/调度/抢占；显存/吞吐/延迟/成本 trade-off；再讲组件/参数/瓶颈/版本/调优/失败/证据；与 SGLang 的差异化（Radix/调度/结构化/PD）对照。
