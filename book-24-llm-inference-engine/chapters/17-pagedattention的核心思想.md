# 第 17 章：PagedAttention 的核心思想

上一章讲了 vLLM 为什么要同时管理请求调度和 KV Cache。本章只盯住 cache 的存放方式：一条请求越生成越长，它的 K/V 状态怎样在 GPU 显存里增长，结束后又怎样留出空间给下一条请求？

先记住一句话：**请求看到的 token 顺序保持连续，GPU 上的 KV block 不必挨在一起；block table 负责把两者对应起来。**下面用两条请求和一组小 block，把“为什么要分页、表怎样查、cache 怎样增长”走一遍。

## 17.0 本讲范围与资料

本章聚焦逻辑 block、物理 block、block table、按需分配、attention kernel 的读取方式，以及这些机制和 continuous batching、prefix sharing 的关系。重点是理解一条请求的 KV 怎样落到物理显存，并说明它解决什么问题、仍有哪些成本。

资料入口：

- [PagedAttention 论文（SOSP 2023）](https://arxiv.org/abs/2309.06180)：KV block、block table、请求增长和论文实验条件。
- [vLLM 项目的 PagedAttention 说明](https://vllm-project.github.io/2023/06/20/vllm.html)：以请求生成过程说明 block 映射和共享。
- [vLLM Automatic Prefix Caching 文档](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)：前缀 cache 能复用什么，以及完整 block 的匹配边界。
- [vAttention 论文（ASPLOS 2025）](https://doi.org/10.1145/3669940.3707256)和 [CUDA Virtual Memory Management 文档](https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/04-special-topics/virtual-memory-management.html)：理解另一种按需绑定物理显存的设计。
- [Cornell 的 KV Cache 与 PagedAttention 课程讲义](https://www.csl.cornell.edu/courses/ece4950fa26/pdf/lecture19.pdf)：用小型 block table 图示请求与物理块的对应。

论文机制、课程讲解和某个 runtime 的版本实现不是同一类证据。下文讲稳定概念时不绑定某个 vLLM 类名或默认 block size；涉及具体接口和配置时，应再查部署所用版本。

## 17.1 问题从 KV Cache 开始

第九章已经沿一条请求看过 KV Cache：prefill 把 prompt 送进模型并留下各层的 K/V；decode 每轮处理新 token，同时读取历史 K/V。这里关注 cache 的存储位置，不重新推导 attention。

一条请求的输出长度事先不确定。它可能很快结束，也可能继续生成很长；用户也可能中途取消。多条请求同时服务时，它们的 cache 会以不同速度增长和释放。服务端因此要回答三个很实际的问题：

1. 新请求到来时，从哪里给它的 cache 腾位置？
2. 请求多生成了一个 token 后，cache 放在哪里？
3. 请求结束后，哪些显存可以安全交给其他请求？

单请求代码只需维护模型返回的 cache 状态。多请求 serving engine 还要管理这些状态对应的物理显存；PagedAttention 是 vLLM 对这类问题的一种重要设计。

## 17.2 连续 KV Cache 的浪费

先看一种容易理解的做法：按每条请求允许的最大长度，提前给它留一整段连续空间。假设教学系统最多允许每条请求保留 16 个 token 的 KV：A 最后只用了 10 个位置，B 只用了 6 个位置，但两条请求的 32 个位置都已经被各自圈住。A 剩下的 6 个、B 剩下的 10 个位置，其他请求不能借用。

这是**预留过量**。另一种做法是随着请求变长，再为它扩一段连续空间；如果邻近位置已被其他请求占用，可能要搬动数据或寻找更大的连续空闲区域。这是**连续扩容难题**。两种情况不是所有 runtime 都采用的同一实现，但都说明：请求长度会变化，而“每条请求必须占一整段连续显存”会限制复用。

因此问题不是 KV 总字节数突然变多，而是分配规则可能让未使用的位置被占住，或让零散空位难以满足一条请求的连续扩容。PagedAttention 放松了“同一请求的所有 KV 必须连续存放”这个约束。

## 17.3 操作系统分页的直觉

操作系统分页提供了一个好用的类比：程序使用连续的逻辑地址，操作系统可以把它们映射到不连续的物理页。程序按逻辑顺序读取内容，不必知道每一页在物理内存的哪个位置。

PagedAttention 用相似思路管理 KV：请求的 token 顺序仍是逻辑连续的；实际 KV 可以分散在 GPU 上的一组固定大小 block 中。系统保存一张映射表，attention 执行时按表找到对应位置。

类比到这里就够了。这里的 block table 是 serving engine 与 attention kernel 协作使用的映射，不等于操作系统页表；PagedAttention 本身也不表示 GPU 会把 KV 自动换到磁盘，或发生传统 CPU 虚拟内存中的 page fault。

## 17.4 逻辑块和物理块

把 KV 按 token 位置切分后，会有两种 block 编号：

- **逻辑 block**：一条请求按 token 顺序看到的第几个块。逻辑 block 0 先于逻辑 block 1。
- **物理 block**：显存池中实际存放 K/V 数据的位置，通常用一个物理编号标记。

为了便于手算，下面假设每个 block 可装 4 个 token 位置。这只是教学设定，不是 vLLM 的通用配置。

```text
请求 A 的逻辑顺序：逻辑块 0 -> 逻辑块 1 -> 逻辑块 2
GPU 上实际位置：   物理块 5 -> 物理块 1 -> 物理块 7
```

物理块 5、1、7 不挨着，但 A 的逻辑顺序没有变化。请求只要保存“逻辑块 0 对应物理块 5”这样的映射，就能按原来的 token 顺序找回历史 K/V。

一个 KV block 中存的不是一段可读文本。它代表若干 token 位置在模型各层产生的 K/V；实际张量还涉及层、KV head、head dimension、dtype 和模型布局。不同框架的物理 tensor 布局可以不同，但逻辑到物理的映射关系仍可用上面的图理解。

## 17.5 Block Table

每条请求都有自己的 block table。它记录这条请求的逻辑块分别落在哪些物理块，有些实现还会同时记录块内已填充的位置数。

例如 A 的表是 `[5, 1, 7]`，表示 A 的逻辑块 0、1、2 分别在物理块 5、1、7。现在要读取 A 的 token 位置 6：它在 A 的逻辑块 1 中，该块的块内位置是 2；查表后，attention 去物理块 1 的对应位置读取 K/V。

这次查找可以拆成三个动作：

1. 根据 token 在请求中的顺序，找到逻辑 block 和 block 内位置。
2. 用该请求的 block table，把逻辑 block 换成物理 block 编号。
3. attention kernel 按具体 cache layout，从对应物理位置读取这一层需要的 K/V。

这不是 PagedAttention 的新 attention 数学定义。它解决的是 attention 如何访问分页存放的 KV；block manager 负责分配和追踪物理块，kernel 负责沿 block table 读取。二者要对 block layout 和映射格式达成一致。[PagedAttention 论文](https://arxiv.org/abs/2309.06180)用请求生成图展示了表项更新和新物理块分配的过程。

## 17.6 一个具体例子

继续使用每块 4 个位置的教学设定。假设 A 已经有 10 个 cache token，B 有 6 个；没有共享前缀。显存池里有编号 0 到 9 的物理块。

| 请求 | 已有 token 位置 | 逻辑块内容 | Block table | 最后一个块已用位置 |
| --- | ---: | --- | --- | ---: |
| A | 10 | `A0–A3`、`A4–A7`、`A8–A9` | `[5, 1, 7]` | 2 个位置 |
| B | 6 | `B0–B3`、`B4–B5` | `[3, 6]` | 2 个位置 |

A 的第三个逻辑块虽然只有两个位置写入 K/V，但它已经占用了一个完整的物理块 7。B 的第二个逻辑块也一样。当前空闲物理块是 0、2、4、8、9。空位不会因为 A 的逻辑块 2 映射到物理块 7，就要求它物理上也紧挨物理块 1。

现在让 A 继续生成：

1. 后续 decode 中，模型继续处理 A 的两个新 token，并把各自算出的 K/V 写入 cache。它们填入物理块 7 的剩余位置，block table 不变。
2. 当前最后一块已满后，A 的下一个待写入 cache 的 token 需要新逻辑块。KV manager 从空闲池取出物理块 4，把 A 的逻辑块 3 映射到物理块 4。A 的 table 变为 `[5, 1, 7, 4]`。
3. B 结束后，如果它的物理块没有被其他请求共享，物理块 3 和 6 可回到空闲池。若有共享引用，则要等引用清零后才能回收。
4. 等待中的 C 只有在 scheduler 决定接入且 token、KV 容量等条件允许时，才会取得可用物理块。分页管理使分配更灵活，但不替 scheduler 决定谁能进入。

这个例子走完了 PagedAttention 最重要的生命周期：已有块继续写满；需要新空间时再分配；请求结束后归还可安全复用的块；新的请求沿自己的 block table 管理 cache。

## 17.7 PagedAttention 如何减少浪费

和“每个请求按最大长度预留一整段”相比，block 管理按需给请求分配空间，不要求每条请求的所有块物理连续。这样能减少最大长度预留带来的空置，也降低因连续扩容造成的外部碎片问题。

它没有让显存浪费归零。每条请求的最后一个 block 可能没有填满；block table 和 manager 也需要元数据与管理工作。若请求最后一个块只写了两个位置，其余位置暂时不能分给另一条请求。

另一项能力是物理块共享：当多个请求满足 runtime 的前缀匹配规则时，它们可共同引用一部分 KV block，避免重复保存相同前缀的 cache。共享块不能在仍被引用时回收。共享和前缀命中规则在后续章节继续展开。

PagedAttention 的直接目标是更灵活地管理 KV 显存。它可能让系统在同一显存预算下容纳更多活动请求；是否因此提高吞吐，还取决于模型、kernel、请求长度、调度策略和其他瓶颈，不能只从分页机制推出固定加速倍数。

## 17.8 Block Size 的 trade-off

block size 是每个物理块可以容纳多少 token 位置。它会同时影响末尾空位、映射表长度、前缀共享粒度和 kernel 访问方式。

| 选择 | 可能的好处 | 可能的代价 |
| --- | --- | --- |
| block 较小 | 最后一个块的空位通常较少；请求增长和可共享前缀的粒度更细 | block table 项更多；管理与映射工作可能增加；kernel 的访问组织需相应适配 |
| block 较大 | 同样长度的请求需要的 table 项较少；一次处理较多连续 token 位置可能利于 kernel 利用硬件 | 最后一个块可能空出更多位置；短请求更容易浪费块内空间；前缀共享粒度较粗 |

因此，不能脱离模型、请求长度分布、cache sharing 和 kernel 直接说某个 block size 最好。[PagedAttention 论文的 block size 实验](https://arxiv.org/abs/2309.06180)也报告了它对 kernel 和内存碎片的不同影响；其中的默认值属于论文对应实现与实验条件，不是所有版本和 workload 的常数。

工程上要先确认目标版本允许怎样配置，再用真实 prompt/输出长度和并发做同条件比较。若变更 block size 后只看显存占用、不看吞吐、延迟和 cache 命中，可能会把一种收益误当成整体最优。

## 17.9 Attention 如何读取分页 KV

在 decode 中，新 token 的 query 仍要读取此前 token 对应的 K/V。分页以后，这些 K/V 可能跨越多个不相邻的物理 block；kernel 需要沿着请求的逻辑顺序，通过 block table 找到它们，再完成 attention 所需的读取和计算。

可以把职责分成两边：

| 部分 | 它需要知道什么 | 它负责什么 |
| --- | --- | --- |
| KV block manager | 空闲块、请求的 block table、块的引用与生命周期 | 分配、映射、释放或共享物理块 |
| PagedAttention kernel | block table、block 内布局、当前 query | 从不连续的 KV block 读取 K/V 并执行 attention 计算 |

若 kernel 仍假设 K/V 在一段连续张量里，manager 单独把数据切块并不能完成这件事；kernel 必须能理解分页布局。真实实现会用 GPU kernel、并行读和适合硬件的数据布局，不会为每个 token 在 Python 中逐个查表。

这也解释了名称的关系：PagedAttention 不只是一个分配器，也不只是一个 attention 加速公式；它把分页 KV 的存储方式和能读取该布局的 attention 执行结合起来。普通 attention 计算目标没有因此改变，改变的是 KV 如何放置和访问。

## 17.10 与 `past_key_values` 的区别

第九章的教学代码调用 Transformers v4.57.1 的 `DynamicCache`，通过模型接口传入和取回一条请求的历史状态。这个 API 说明模型怎样延续生成，不表示所有 `past_key_values` 都必须使用一种连续物理布局；不同 Transformers 版本和 cache 实现可以有不同内部表示。

本书第九章和本章关注的层次不同：

| 比较项 | 第九章最小 cache 路径 | PagedAttention serving 路径 |
| --- | --- | --- |
| 重点 | 单请求 forward 如何读写历史 K/V | 多请求怎样把 KV 放进 block 池并按映射访问 |
| 状态组织 | 模型 cache API 返回的历史状态 | 每条请求的逻辑 block 映射和共享/分配状态 |
| 执行配合 | 教学循环调用 prefill、decode | scheduler、KV manager 和能读取分页 cache 的 kernel 协作 |
| 本章范围之外 | 批次准入、物理块管理和分页 kernel | 具体框架版本、API 以及每种 cache 实现细节 |

所以不要把 `past_key_values` 和 PagedAttention 当成互斥的两种 attention 算法。前者是模型 cache 接口/状态的一种常见称呼；后者说明 serving 系统如何管理和访问 KV 的分页布局。判断具体框架时，要看它的真实 cache 类型、物理布局和 kernel 路径。

## 17.11 与 continuous batching 的关系

第十六章讲过：scheduler 会在生成迭代之间重新考虑运行中的请求。这里的关键配合是，请求的 cache 不必固定绑定到某个 batch 行。

例如 A、B 正在生成时，B 完成后退出。B 的物理块在生命周期允许时回到池中；scheduler 可以在后续迭代考虑让 C 进入。A 的 block table 仍然描述 A 的 cache；C 会得到自己的逻辑映射。当前这轮模型输入如何排列成 batch，是一次执行安排，不要求 cache 长期按同一个 batch 行连续摆放。

这不表示 PagedAttention 自己会接纳 C、决定优先级或保障 C 立即运行。scheduler 决定每轮处理谁；block manager 为被选中的请求管理 cache；kernel 读取对应映射。三者共同工作，不能把调度收益全部归因于 block table。

## 17.12 Prefix Sharing 的基础

假设 A、B 都从完全相同的 system prompt 开始，随后各自继续对话。如果它们的一段前缀按 runtime 的匹配规则形成了相同的完整 KV blocks，系统可以让两条请求引用相同的物理块，而不重复保存这段 KV。后面的 token 不同后，两条请求会拥有各自不同的 block。

共享时，系统要知道一个物理块还被几条请求引用。A 结束不一定意味着共享块可以马上回收；仍有 B 在用时，块必须保留。需要写入分叉内容时，运行时可能采用复制后写入（copy-on-write）等方式避免改坏其他请求的共享状态。

block 管理提供了共享的物理基础，但不会自动让所有“看起来相似”的 prompt 命中。vLLM 当前文档中的普通 KV block 路径按 prompt 起始处连续命中的完整 blocks 复用；混合 cache 模型还可能有自己的对齐规则。具体命中条件、hash 和回收行为要看目标 release。它通常省去可复用前缀的重复计算，并不意味着后续生成阶段不再读取该请求的历史 K/V。[vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)说明了该功能的命中范围和适用边界。

## 17.13 PagedAttention 不是免费午餐

分页方式换来更灵活的显存分配，也增加了需要一起维护的状态和执行要求。

| 工程代价 | 为什么会出现 | 排查时看什么 |
| --- | --- | --- |
| block table 与引用状态 | 每条请求可能跨多个物理块，块也可能被共享 | 请求映射、块引用、释放时序是否一致 |
| attention kernel 适配 | K/V 不再只是一段连续地址 | 目标模型与 kernel backend 是否支持该 cache layout，访问是否成为瓶颈 |
| block 内尾部空位 | 只分配完整 block，最后一块不一定填满 | block size 与请求长度分布、KV block 使用率 |
| 有限 block 池 | 分块不能增加物理显存总量 | 活跃请求、缓存占用、等待、拒绝或抢占/重算情况 |
| 更多实现路径 | 分配、共享、取消、失败和完成都要收敛 | 请求结束后 block 是否释放；故障后引用状态是否恢复 |

如果 block table 指错，kernel 可能读到错误请求或错误位置的 cache；如果共享块过早释放，仍在运行的请求就失去有效状态；如果引用没有归零，块可能无法复用。这些都不是“分页”自动解决的问题，而是 block manager、scheduler 和 kernel 的正确性责任。

如果实际服务吞吐没有提升，不能只检查 PagedAttention 是否开启。还要看模型是否受计算限制、请求的 prompt/输出长度、batch 形成情况、KV block 是否不足，以及目标 kernel 的访问开销。需要按同一 workload 测量，不能把论文中某个模型和硬件上的结果当作部署承诺。

## 17.14 一个面试级类比

可以把连续 KV 分配想成给每位顾客预留一整排货架：按最长可能停留时间准备，短暂离开的顾客也占着空货架。PagedAttention 则像仓库把货架切成相同大小的格子：顾客需要多少格就先领多少，领满后再加；一张清单记录他的货在哪些格子。顾客离开后，没被其他人引用的格子可以还给公共货架。

把类比翻译回系统术语：

| 类比 | 系统对象 |
| --- | --- |
| 顾客的先后需求 | 请求的逻辑 token 顺序 |
| 仓库格子 | GPU 物理 KV block |
| 顾客的货物清单 | 请求的 block table |
| 发放与回收格子 | KV manager 分配、引用和释放 |
| 按清单取货 | attention kernel 沿映射读取 K/V |

面试回答不要停在“像操作系统分页”。还要补上具体路径：请求的 token 位置先确定逻辑块，block table 找到物理块，kernel 从那里读取 K/V；请求增长时按需加块，结束后按引用情况回收。最后说明尾块空位、查表/kernel 成本和有限显存仍然存在。

## 17.15 vAttention：PagedAttention 不是唯一的 KV 管理路线

PagedAttention 将分页映射显式放在 serving runtime 和 attention kernel 的协作中。vAttention 研究的是另一种做法：先保留一段连续的 GPU 虚拟地址范围，需要时再通过 CUDA Virtual Memory Management 把物理显存映射到其中。这样上层仍能看到连续的虚拟 cache 区域，而物理显存可以按需绑定。[vAttention 论文](https://doi.org/10.1145/3669940.3707256)在 ASPLOS 2025 发表并评估了这一路径。

| 维度 | PagedAttention | vAttention 论文中的路线 |
| --- | --- | --- |
| 请求视角的存储 | 逻辑 block 通过 block table 对应物理 block | 连续虚拟 cache 地址按需绑定物理显存 |
| attention 访问 | kernel 需要支持分页 KV 的映射访问 | 目标是沿连续虚拟地址复用已有 attention kernel |
| 主要工程工作 | block manager、映射表和分页 kernel 协作 | CUDA VMM 的申请、映射粒度、分配时延及回收策略 |

两者都针对请求长度动态变化造成的物理显存分配问题，但把复杂度放在不同层。vAttention 论文也讨论了 CUDA VMM 调用时延和映射粒度等实际限制，并通过论文实现中的优化处理；不能因此推断任意 CUDA 环境都能直接使用，或它在所有模型上都优于 PagedAttention。选型时要确认目标 runtime 和硬件是否支持，再按真实 workload 验证。

## 17.16 常见误区

1. **PagedAttention 只是更快的 attention 公式。** attention 计算目标没有因此变成另一套数学规则；关键变化是 KV 的分页存放以及 kernel 如何按映射读取。
2. **逻辑块连续就表示物理块连续。** 逻辑顺序连续即可，物理编号可以不连续；block table 负责连接二者。
3. **有了 block table 就没有显存浪费。** 最后的 block 可能未填满，元数据和 kernel 也有代价；GPU 总显存仍有限。
4. **PagedAttention 会自动做请求调度。** 谁能进入本轮 batch 由 scheduler 决定，block manager 和 kernel 提供配套能力。
5. **`past_key_values` 一定是连续张量，所以和分页 cache 冲突。** cache API 名称不能决定底层物理布局；要看具体版本和实现。
6. **相似 prompt 一定能共享前缀。** 命中要满足具体 token/block 匹配和缓存生命周期条件，语义相似不够。
7. **vAttention 是 PagedAttention 的通用升级版。** 它是论文研究的另一种虚拟内存映射方案，支持范围和效果需按 runtime、CUDA、硬件与 workload 核验。

## 17.17 面试追问

**问：PagedAttention 解决什么问题？**

答题顺序：自回归请求的 KV 会增长，多个请求的长度不同；如果每条请求预留最大连续区域或扩容必须连续，会空置显存或受碎片影响。PagedAttention 把逻辑 token block 映射到物理 KV block，让请求按需增长、释放和潜在共享。再补尾块空位、table/kernel 成本和有限容量。

**问：block table 怎样参与一次读取？**

答题顺序：先用 token 在请求中的位置确定逻辑 block 和块内位置；查这条请求的 block table 得到物理 block；kernel 根据物理布局读取对应层的 K/V。它把逻辑顺序和物理位置分开。

**问：请求增长时什么时候分配新块？**

答题顺序：如果最后一个 block 仍有可写位置，继续写；它写满后，block manager 从空闲池申请物理块、追加逻辑映射，再由模型执行路径写入新 K/V。请求结束时，还要检查是否有其他请求共享这些块。

**问：PagedAttention 和 continuous batching 是什么关系？**

答题顺序：PagedAttention 让每条请求的 cache 独立映射，减少 cache 与固定 batch 行绑定；scheduler 才决定每轮运行哪些请求。两者配合支持动态加入和退出，但分页本身不等于调度。

**问：PagedAttention 有什么成本？**

答题顺序：block table 和生命周期管理增加状态；attention kernel 必须支持分页访问；block size 会影响尾部浪费、映射成本和访问效率；cache 总容量仍有限。然后说明要按目标模型和 workload 测量。

**问：vAttention 和 PagedAttention 怎么区分？**

答题顺序：PagedAttention 用逻辑到物理 block 表并让 kernel 读取分页 KV；vAttention 论文路线保留连续虚拟地址视图，通过 CUDA VMM 按需绑定物理显存。两者复杂度所在层不同，不能只凭名称判断部署收益或支持能力。

## 17.18 小练习

1. 使用每块 4 个位置的教学设定，给 10 个 token 的请求画出逻辑块和物理映射，并指出最后一个 block 有几个位置还未写入。
2. 沿本章 A 请求继续增加 token：哪些 token 可以写进当前物理块？从哪一刻起必须申请新物理块？请同时更新 block table。
3. 假设 A 和 B 的前 8 个 token 完全相同、后续不同。画出可能的共享映射，并说明 A 结束时为什么不能总是立即释放共享块。
4. 比较小 block 和大 block 对短输出、长输出、prefix sharing 和 table 管理的影响。不要只根据一个维度判断哪种配置更好。
5. 解释 scheduler、KV block manager 和 PagedAttention kernel 各自回答什么问题，并给出一次请求增长时它们交换的信息。
6. 阅读目标 vLLM release 的 cache 或 kernel 文档，记录当前 block layout、block size 配置入口和一项与本章概念不同的版本细节；注明 release，避免把旧文档当作当前实现。

## 17.19 本章小结

PagedAttention 把一条请求的 KV 按逻辑顺序分成 block，再通过 block table 映射到 GPU 上的物理 block。请求开始时取得所需空间；cache 增长到当前块写满后再申请新块；请求完成后，未被其他请求引用的块可以回收。

这减少了按最大长度预留连续空间带来的浪费，也让请求的 cache 不必挨在一段物理显存里。它没有消除尾块空位、管理成本、kernel 访问成本或显存上限；prefix sharing 还需要匹配和引用管理，continuous batching 仍由 scheduler 决定。

vAttention 论文展示了另一种可能：保留连续虚拟地址，通过 CUDA VMM 按需映射物理显存。它与 PagedAttention 把复杂度放在不同层，具体适用性要看实现、平台和 workload。下一章继续进入 KV Cache Block Manager，追踪 free list、block table、分配、扩展和回收如何落成一个可维护的组件。

## 本章面试题

**Q1：PagedAttention 的核心思想是什么？**
回答要点：借鉴操作系统分页：把每请求逻辑连续 KV 映射到非连续固定大小物理块，按需分配/释放/共享，块表记录映射；减少预留/碎片/复制，支持变长/并发/prefix 共享/COW；注意力 kernel 按块表读取/收集 KV。

**Q2：连续 KV Cache 有哪些浪费，分页怎么缓解？**
回答要点：连续预分配最大长度导致内部/外部碎片、未用空间/预留/重分配/复制/共享难/并发低；分页按块/需求分配，尾块少量浪费、多请求交错、共享/引用计数/COW/回收，提升可用显存/并发/吞吐但增加块表/间接访问/管理。

**Q3：逻辑块、物理块和 Block Table 的关系是什么？**
回答要点：逻辑块是请求看到的连续 token 块索引；物理块是 GPU 显存池中的 KV 块；Block Table 把请求的每个逻辑块映射到物理块 ID，并记录占用/引用/共享；token 位置→块号/偏移→物理块+槽位，attention 按映射读。

**Q4：PagedAttention 的注意力读取流程是什么？**
回答要点：根据 query 位置/块表找到可见历史逻辑块→映射物理块→收集/读取 K/V（可能 gather/间接索引）→按位置/mask 计算 attention→输出；支持 prefix 共享/COW/非连续；kernel 要处理块表/块大小/长度/多请求/batch/性能。

**Q5：Block Size 的 trade-off 是什么？**
回答要点：块小→内部浪费少/共享细/块表大/管理/间接访问/kernel 开销高；块大→表小/kernel 友好/共享粒度粗/尾块浪费/内存浪费；需硬件/模型/序列/并发/prefix/内核/吞吐综合，论文/实现有不同默认。

**Q6：PagedAttention 与 prefix sharing/COW 怎样结合？**
回答要点：相同前缀的逻辑块可复用物理块/引用计数；新写入/分支时 copy-on-write 复制块，避免覆盖共享；需识别 prefix/块 hash/权限/隔离/失效/引用/回收/模型版本/位置一致；节省显存/prefill 但管理/安全/一致性复杂。

**Q7：PagedAttention 不是免费午餐：有哪些代价/限制？**
回答要点：块表/间接地址/非连续内存访问/kernel gather/较小块/碎片/元数据/调度/释放/COW/共享/版本/安全；KV 总量/带宽/容量仍受限制；低并发/长连续/无前缀时收益小；实现/硬件/kernel/模型支持挑战。

**Q8：vAttention 等替代路线与 PagedAttention 有什么差异？**
回答要点：vAttention 等尝试虚拟内存/动态分配/不同内核/预留策略，可能保留连续/减少间接/优化地址转换/kernel；比较需看实现/模型/硬件/负载/并发/长度/前缀/碎片/性能/复杂度；PagedAttention 不是唯一 KV 管理方案。

**Q9：PagedAttention 怎样支持 continuous batching/调度？**
回答要点：按需块/回收/共享让新请求加入/完成释放/抢占/批变动/变长 KV 不依赖大连续预留；scheduler 根据可用块/逻辑/物理分配/释放/swap/recompute；块管理/调度紧密，但块表/kernel/碎片/公平/延迟需验证。

**Q10：怎样验证一个 PagedAttention 实现的正确性/性能？**
回答要点：小指例块表映射/共享/COW/边界/不同块大小/多请求/长度/位置/mask/释放，对比连续 KV/参考输出/logits；测显存/碎片/吞吐/TTFT/TPOT/尾延迟/并发/prefix/取消/泄漏/版本；核对 kernel/硬件/精度，记录配置。
