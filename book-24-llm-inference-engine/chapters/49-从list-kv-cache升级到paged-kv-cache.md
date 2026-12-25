# 第 49 章：从 list KV cache 升级到 paged KV cache

想象推理服务同时处理三个请求：一个很长，一个很短，还有一个刚刚完成。每个请求都在显存里保存模型已经处理过的上下文状态，也就是 KV Cache。

如果每个请求都单独拥有一段不断增长的 KV 空间，服务很难把不同长度和不同生命周期的请求放在一起管理。短请求完成后，它的空间要怎样快速还给其他请求？长请求增长时，后面还放不下怎么办？

Paged KV Cache 的做法是把可用 KV 空间切成大小固定的 block。每个请求保留一张表，说明自己的 token 顺序对应哪些物理 block。请求看到的 token 仍然是按顺序排列的，实际存放位置可以分散在显存里。

本章要把这个想法转成可实现的工程流程：申请空间、记录映射、构造模型输入、处理 block 边界、释放空间并检查错误。

## 49.0 本讲范围与资料

本章讨论单机、单模型教学项目中的 paged KV 管理：全局 block pool、每个请求的 block table、按需分配、BatchBuilder 元数据，以及完成和异常时的释放。

PagedAttention 论文说明了固定大小 KV block、逻辑 block 到物理 block 的映射和非连续存储的设计。vLLM 当前文档展示了 block pool、KV cache manager 和不同 cache group 等实现例子。它们帮助理解机制，不代表所有 serving engine 都使用相同的类名、block size 或内存布局。

本章先不实现 prefix cache、block sharing、LRU eviction、CPU offload、preemption 和多 GPU KV 管理。实际修改时要先固定代码版本。本章的例子用于解释数据流，没有在本机运行。

## 49.1 本章目标

读完本章，你应该能：

1. 说明每个请求各自保存一份增长中 KV 的教学实现有什么管理困难。
2. 区分逻辑 token 顺序和物理 KV block 位置。
3. 解释全局 block pool 和每请求 block table 的用途。
4. 说明 Prefill 和 Decode 什么时候需要新 block。
5. 说清 block table 与 slot mapping 分别服务于什么。
6. 设计 BlockManager 的申请、检查和释放边界。
7. 让 Scheduler 在接纳前检查 KV 空间，并考虑请求继续生成时的容量。
8. 设计日志和场景来发现泄漏、重复释放及 block 边界错误。

## 49.2 教学版 list KV cache 长什么样

最直观的教学实现会让请求对象保存自己的 KV 序列。每处理一个 token，就把对应的 Key 和 Value 放到这个请求的缓存后面。

这样很好理解：请求处理了多少 token，就能沿着自己的缓存顺序访问这些状态。对于单请求的 generate 示例，这种表示能让代码更容易读。

问题在于，online serving 里同时有很多请求。它们输入长度不同、输出长度不同，完成时间也不同。此时系统需要回答的不只是“这个请求的 KV 在哪”，还要回答“全局显存还剩多少可用位置、哪些空间能马上交给下一个请求”。

## 49.3 list KV cache 的核心问题

真正的问题不是 Python list 这个容器，而是缺少统一资源管理。

请求各自增长自己的 KV 时，Scheduler 不容易判断还能接纳几个请求；请求完成后，谁负责归还显存也不清楚；新请求想复用已释放空间时，系统还需要处理不同长度造成的空洞。

可以把它比作给每个住户单独留一块越来越长的停车位。有人开走后，空出来的一截不一定适合新车；有人需要扩展时，也未必旁边刚好有连续空间。

Paged KV 的思路是维护一个公共停车场，把空间切成固定大小的小车位。每个请求只记录自己占用了哪些车位。

## 49.4 paged KV cache 的升级目标

把请求私有的线性存储改成：

- 一个由 BlockManager 管理的全局 block pool。
- 每个请求一张 block table，记录逻辑 block 到物理 block 的对应关系。
- BatchBuilder 根据映射生成模型需要的输入位置。
- 请求完成、取消或失败时，把它持有的 blocks 归还到 pool。

例如，请求 A 的逻辑 block 0、1、2 可以分别映射到物理 block 7、2、11。对模型来说，token 的先后顺序没有变；对显存管理来说，这些空间不需要连续摆放。

## 49.5 最小数据结构

第一版先实现四样东西：

| 数据 | 保存什么 | 谁负责 |
|---|---|---|
| KV block pool | 预先切出的可用 KV 存储单元 | BlockManager |
| free block 集合 | 当前可以分配的物理 block ID | BlockManager |
| request block table | 某请求的逻辑 block 对应哪些物理 block | BlockManager 维护，请求通过 ID 查询 |
| 本轮模型输入 metadata | 本轮 token 的位置、写入映射和读取映射 | BatchBuilder |

此时还不需要 prefix cache 的 block hash、共享引用计数或淘汰队列。先把“分配给一个请求、增长、释放、再分配给另一个请求”这条闭环做好。

实际系统里，KV tensor 和管理这些 tensor 的 metadata 也可能分开放在不同对象中。这里用 block pool 表示整套资源，不要求 Python 里真的为每个 block 创建一个独立 tensor。

## 49.6 block size 怎么选

每个 block 能保存固定数量 token 的 KV。教学例子常用 16 个 token 一个 block，便于手算；这个数字只为举例，不是所有模型和 serving runtime 的通用默认值。

假设一个 block 装 16 个 token：

| token 数 | 需要的 block 数 | 最后一个 block 的情况 |
|---:|---:|---|
| 1 | 1 | 只用一格 |
| 16 | 1 | 刚好装满 |
| 17 | 2 | 第二个 block 用一格 |
| 33 | 3 | 第三个 block 用一格 |

block 越大，映射表和管理操作通常更少，但短请求最后一个 block 留下的空位可能更多。block 越小，末尾空位通常较少，但映射和调度 metadata 会更多。具体取值要结合 attention backend 和硬件配置。

## 49.7 计算需要多少 blocks

如果每个 block 能保存 16 个 token，33 个 token 需要 3 个 blocks：前两个装满，第三个装剩下的 token。

程序中通常会根据 token 数向上取整。要把这个计算放在 BlockManager 的公共接口里，避免 Scheduler、BatchBuilder 和 KV 释放逻辑各自实现一套。

这项检查常用于：

- 判断一个请求当前能否继续处理。
- 计算某个 Prefill 片段开始前还缺多少 block。
- 生成下一个 token 前确认它的 KV 有空间可写。

## 49.8 can_allocate 不是简单看 prompt length

请求到达时，只检查完整 prompt 长度可能不够。第 48 章已经引入 Prefill 分段：一个请求本轮可能只处理输入的一小段，之后还要继续。

因此要区分两个数字：

- **已分配到的位置**：当前 block table 能容纳到哪个 token。
- **已计算完成的位置**：模型已经真正写入 KV 的 token 数。

有空间可写不代表 KV 已经算好；反过来，已经计算好的 token 也必须对应仍然有效的物理 block。

教学版可以先按本轮要处理到的位置做容量检查。是否一次为整条请求保留空间，还是每轮逐步增长，要和 admission、Decode 容量不足时的处理一起设计。

## 49.9 分配 blocks

BlockManager 提供一个“确保 block table 足以容纳到目标 token 位置”的操作。例如，当前表能覆盖 16 个 token，本轮要处理到 20 个，系统只需要再分配一个 block。

接口可以表达为：

    ensure_capacity(request_id, target_token_count)

它应该做到：

1. 根据目标 token 数计算需要多少逻辑 block。
2. 对照该请求已有的 block table，算出缺少多少物理 block。
3. 检查全局 pool 是否够用。
4. 够用时完成分配并更新映射；不够用时保持请求和 pool 状态不变。

最后一点很重要。容量不足不能出现“free list 已经少了两个 block，但请求的 block table 没更新”这种半完成状态。多 block 分配要么全部成功，要么回滚。

还要区分 **allocated** 和 **computed**。分配只表示有位置可写；模型 forward 成功后，进度才可以标记为已计算。

## 49.10 prefill 阶段如何使用 paged KV

假设 prompt 有 40 个 token，每个 block 可放 16 个 token。为了让例子清楚，先把这个 prompt 分成两段，每段 20 个 token。

第一段开始前，block table 要能容纳前 20 个 token，因此需要两个 block。模型成功处理这段输入后，computed 进度更新到 20。

第二段开始前，block table 要能容纳到 40 个 token，因此再需要一个 block。模型成功处理后，输入 KV 才算全部准备完成。

这两步有两个不同的状态：

- BlockManager 记录空间够不够、逻辑 block 对应哪个物理 block。
- Request 记录模型已经算完 prompt 的哪个位置。

如果 forward 失败，不能只按计划把 computed 进度推进。进度必须反映实际完成的工作。

## 49.11 decode 阶段如何追加 token

Decode 会不断增长请求的上下文。多数普通自回归路径中，每轮会为请求继续生成一个 token；这个新 token 也需要对应的 KV 空间。

如果下一个位置仍在当前最后一个 block 中，不需要增加新 block。若它跨过 block 边界，BlockManager 就要从全局 pool 取一个新 block，并把它追加到该请求的映射里。

例如 block size 为 16 时，位置 15 还在第一个 block；位置 16 已经进入下一个 block。边界检查若漏掉，可能越界写入或覆盖其他请求的 KV。

## 49.12 token position 到 physical slot

一个请求用 token position 表示逻辑顺序。要找到具体 KV 存储位置，系统通常要完成这几步：

    token position
      -> request 的逻辑 block 编号
      -> block table 查到物理 block
      -> 找到这个 block 内的 offset

这个映射关系是教学模型。真实 GPU 地址还会受 layer、head、dtype、tensor layout、并行 rank 和 backend 影响。不要把“物理 block 编号乘 block size”写成所有 runtime 的完整寻址公式。

对初学者先记住：**请求按逻辑顺序访问；BlockManager 负责查它对应的物理存储。**

## 49.13 slot mapping 是什么

不少 serving 实现会把本轮输入 token 对应的 KV 写入位置整理成 slot mapping 一类的 metadata。它告诉模型执行路径：本轮计算出的 KV 应该写到哪些物理位置。

例如，A 和 B 的 token 逻辑位置都可能是 0，但 A 的第一个物理 block 是 7，B 的第一个物理 block 是 3。它们不能因为逻辑位置相同就写到同一块显存。

教学版可以用一维 slot 编号帮助理解；实际后端可能使用不同结构或直接使用 block 和 offset。关键是 BatchBuilder 生成的写入映射必须和 block table、请求顺序、attention backend 一致。

## 49.14 block table 传给谁

block table 主要帮助 attention 路径找到请求已经积累的历史 KV。Slot mapping 一类的 metadata 主要说明本轮输入的 KV 要写到哪里。

可以这样记：

| 信息 | 主要用途 |
|---|---|
| block table | 读取这个请求之前已经准备好的 KV |
| slot mapping / 写入映射 | 保存本轮新计算的 KV |
| positions | 告诉模型这些 token 在逻辑序列中的位置 |
| sequence length | 告诉 attention 当前可见的上下文范围 |

不同 runtime 的字段名和组织方式可能不同。阅读源码时，沿着 BatchBuilder 的输出继续追到 ModelRunner 和 attention backend，确认 metadata 的生产者和消费者是一致的。

## 49.15 BatchBuilder 的改造

第 48 章的 Scheduler 输出的是逻辑执行计划，例如“请求 A 处理 prompt 的下一段”“请求 B Decode 一个 token”。切成分页 KV 后，BatchBuilder 还要把计划转换为模型执行所需的 token、位置和 KV 映射。

重点是把三种信息对应起来：

1. 这轮处理的是哪个请求。
2. 处理的是请求中的哪些 token 位置。
3. 这些位置对应哪些 KV block 和写入槽位。

如果这三种信息顺序错位，可能出现 A 的 token 写进 B 的 block，或者 attention 读取了错误请求的历史 KV。真实 backend 可能还有额外 metadata；教学版要把本轮计划和执行输入打印出来做一致性检查。

## 49.16 Scheduler 和 BlockManager 的边界

Scheduler 决定本轮想处理哪些请求、每个请求推进多少 token。BlockManager 负责 block pool 的查询、分配、映射和释放。

Scheduler 可以向 BlockManager 询问：

- 目标位置需要多少 block？
- 现在是否有足够空间？
- 分配后请求的映射是什么？
- 完成时如何归还？

Scheduler 不应直接从 free block 列表里取 ID，再自己更新 request block table。否则资源管理规则会散落在多个模块，下一章加入前缀共享和引用计数时更容易出错。

## 49.17 admission control 的变化

有了全局 pool，Scheduler 不再只看“最多同时运行多少请求”。它还要检查：

- 当前 token budget 是否允许本轮工作。
- block pool 是否能容纳本轮所需 KV。
- 这个请求继续生成时是否可能遇到空间不足。
- 失败时能否让请求留在 waiting，而不是半进入 running。

安全的顺序是：

    检查资源
      -> 成功分配
      -> 更新请求状态
      -> 加入本轮计划

若分配失败，请求保持在等待状态，block pool 也不能出现部分更新。若采取逐块增长策略，还要定义 Decode 中途无可用 block 时的处理办法。

## 49.18 decode 前也要检查 block

只在 Prefill admission 时检查一次是不够的。输出继续增长，到达 block 边界时还需要新空间。

第一版有两种清楚的设计选择：

| 选择 | 行为 | 取舍 |
|---|---|---|
| 接纳时保守预留上限 | 按 prompt 加最大输出长度预留足够空间 | 逻辑简单、容易避免中途无空间，但可能压低并发 |
| 按需增长 | Prefill 和 Decode 逐步申请新 block | 更灵活，但必须处理申请失败、等待、抢占或终止 |

不能只说“没 block 时跳过这一轮”，然后不定义何时恢复。若运行请求因为空间不足而暂停，而其他请求又不会释放空间，系统可能一直卡住。

本章的教学版先选较简单的容量策略，并把申请失败作为显式状态处理；后续第 51 章再学习 preemption 和恢复。

## 49.19 free request 的时机

请求结束时，BlockManager 应归还它持有的 blocks。结束原因不止正常生成完成，还包括：

- 达到最大输出长度或停止条件。
- 客户端取消。
- 请求超时。
- ModelRunner 报错。
- 输出处理失败。

清理逻辑应从这些终止路径统一调用。否则正常请求都能释放，但取消请求悄悄占用显存，运行一段时间后新请求会因为 block 不足而排队。

请求结束、取消、失败、超时或被抢占时必须确认引用计数/块表/前缀缓存/批槽与流连接全部释放；正常完成也不能等 GC。释放时机要晚于最后一次 KV 读取/输出，早于块被复用，且要处理重复释放/并发与在途异步回调，用长跑/取消/断连/故障注入检查泄漏与悬空。

## 49.20 free 函数要幂等

请求可能通过多个异常路径到达清理流程。例如客户端断开时请求已取消，稍后执行结果返回，又触发一次完成处理。

第一版同步实现可以让 free 操作在 block table 已清空时直接返回。关键是归还 blocks 后立刻清空该请求的映射，避免重复把同一个 block 放回 free pool。

如果系统改成异步多线程，单靠“空表就返回”还不够；要由一个明确的 owner 串行化释放，或通过锁、消息队列等机制保证状态安全。本章先限定在单进程同步 loop。

## 49.21 防止 double free

如果同一个物理 block 被重复放回 free pool，它可能被两个请求同时分配。模型随后写入其中一个请求的 KV，就可能覆盖另一个请求的数据，表现为难以复现的输出异常。

开发阶段可以维护一份已分配 block ID 集合：

- 分配时确认这个 ID 不在集合中。
- 释放时确认它确实由当前请求持有。
- 释放后从集合删除，并清空请求映射。

这些检查不一定要留在高性能路径，但对学习和调试很有价值。prefix cache 加入后，block 还可能被缓存引用，释放语义会改变；那时不能简单把所有 request block table 里的 ID 都直接归还到 free pool。

## 49.22 block table 的生命周期

一个普通请求的 block table 会随着输入和输出增长：

| 阶段 | block table |
|---|---|
| waiting | 通常还没有已分配 block |
| prefill | 随已分配的输入空间逐步扩展 |
| decode | 跨过 block 边界时继续扩展 |
| finished / aborted / failed | 由 BlockManager 释放，映射清空 |

注意 block table 覆盖范围和模型实际算完的范围不是一回事。前者说明可写到哪里，后者说明 KV 已经准备到哪里。BatchBuilder 和 attention backend 应使用与当前阶段一致的进度。

## 49.23 和 continuous batching 的结合

每轮 continuous batching 可以按以下顺序处理 KV：

1. 先收尾上一轮已完成、取消或失败的请求。
2. 把它们持有且无其他引用的 blocks 归还。
3. 检查 running 请求本轮是否需要新空间。
4. 为能够执行的 Prefill/Decode 生成计划。
5. 在资源和预算允许时接纳 waiting 请求。
6. BatchBuilder 生成本轮模型输入及 KV 映射。
7. 模型执行后推进实际计算进度。

若先判断新请求能否进入、之后才清理已完成请求，就可能把已可释放的 block 当成不可用，造成不必要等待。资源状态的更新时间要和 engine loop 的轮次边界一致。

## 49.24 OOM 应该在哪里被拦住

KV block 不足可以在调度阶段检查，所以应尽量在把请求送进 ModelRunner 前发现。但这只能防止可预见的 KV 容量不足，不能保证整个 GPU 一定不会 OOM。

GPU 还要容纳模型权重、activation、临时 workspace、通信 buffer、CUDA Graph 等资源。不同运行时也会用不同方式估算可用 KV 容量。

因此本章的准确表述是：**BlockManager 可以拦住已知的 KV block 分配失败；其他 GPU 内存错误仍需单独监控和处理。**

## 49.25 debug log 设计

调试时至少记录 pool 变化和请求变化。

每轮日志可以包括：

    step=128
    free_blocks_before=1024
    allocated_blocks=16
    freed_blocks=4
    free_blocks_after=1012
    waiting=37
    running=64
    allocation_failed=2

请求日志可以记录：

    request=req-12 event=allocate target_tokens=256 blocks_added=16
    request=req-12 event=free reason=finished blocks_returned=21
    request=req-8 event=allocation_wait reason=no_free_block

日志不需要写 prompt 内容。request ID、事件、block 数和原因通常足以帮助定位资源问题，也能减少把用户输入写进普通日志的风险。

## 49.26 需要观测哪些指标

除 TTFT、TPOT 和吞吐外，还应观察 KV pool：

| 指标 | 用途 |
|---|---|
| free / allocated blocks | 观察资源是否持续被占用 |
| 分配失败次数 | 判断 KV 是否限制接纳 |
| 取消或失败后的归还量 | 检查异常路径是否释放 |
| 每请求已分配容量 | 识别长请求占用和过度预留 |
| block 内空闲位置 | 估计末尾未填满造成的浪费 |
| 使用量随时间变化 | 发现请求完成后资源没有恢复 |

block 使用率只说明空间使用情况，不单独代表性能。要判断分页 KV 是否改善了服务能力，还需要结合吞吐、TTFT、TPOT 和排队时间看。

## 49.27 压测场景一：短请求高并发

准备很多短输入、短输出请求，让它们持续进入并完成。重点观察：

- 请求结束后 free block 数是否回升。
- 新请求是否能复用刚释放的 block。
- 短请求高周转时是否出现重复分配或 double free。
- 资源使用量是否随时间稳定，而不是不断上涨。

这个场景主要检查释放与复用，不足以单独证明长上下文的容量表现。

短请求高并发场景强调调度/块分配/释放/批切换与尾延迟，而不是单请求长上下文；应测不同并发/批/KV 压力下的吞吐、TTFT/TPOT、块回收、失败与公平。观察是否因块表/分配/取消/调度开销或小批导致 GPU 空等，并用分位数而非平均值判断。

## 49.28 压测场景二：长 prompt 短输出

准备长输入、短输出的请求，观察输入处理阶段的 block 需求和排队：

- Prefill 的每一段是否都有足够空间。
- block 分配是否与实际处理进度一致。
- 新请求在容量不足时是否仍留在 waiting。
- KV 占用是否达到上限后保持稳定。

如果启用了 chunked prefill，要把 chunk 大小和 request 长度记录下来；不同设置下的结果不能直接混在一起比较。

## 49.29 压测场景三：长输出 decode

准备较短输入、较长输出，让请求多次跨过 block 边界。观察：

- 是否在进入新逻辑 block 前分配了物理 block。
- block table 是否按请求增长。
- 空间不足时请求是否有明确状态，而不是永久挂起。
- 请求完成或取消后，所有持有的 block 是否归还。

这个场景能发现只测短输出时容易遗漏的 Decode 扩展问题。

长输出 decode 场景主要看上下文/块持续增长、KV 读取带宽、decode 步延迟/TPOT、显存水位和长尾；应固定输入/输出长度/并发，测块增长/回收、批下降、抢占/OOM/拒绝、流式稳定性与成本。对比分页前后时不能只报短请求吞吐，需单独报告长输出曲线。

## 49.30 和 prefix caching 的关系

本章的 block pool 只管理每个请求自己的 KV，不做跨请求共享。下一章才加入 prefix cache。

加入共享后，block 不一定能在一个请求结束时马上归还，因为别的请求可能仍在使用它，或者缓存希望暂时保留它。因此需要引用计数、缓存身份和淘汰规则。

现在先把边界做清楚：本章只验证独占 block 的申请、映射和释放。不要提前把一个“free block”概念写成能同时处理共享缓存和活跃请求的完整机制。

## 49.31 和 preemption 的关系

全局 block pool 让系统能够看见每个请求占用了哪些 KV block。第 51 章会利用这些信息，讨论空间不足时暂停某个请求、重新计算它的上下文，或把 KV 状态搬到其他存储。

本章不实现这些策略。它只需提供清楚的 request-to-block 映射和可验证的释放流程。要支持抢占，还要额外记录请求从哪里恢复、哪些 KV 已失效，以及恢复期间如何避免请求被错误地再次调度。

分页 KV 与抢占结合时，抢占可能释放/换出/重算块、恢复块表与引用，前缀缓存/共享块又增加引用计数与 COW；必须定义谁可回收、恢复时块位置/长度/状态/前缀是否一致、取消/失败如何清理。压力下检查重复释放、悬空引用、陈旧缓存和恢复后的输出正确性。

## 49.32 常见 bug

1. **Block 已从 pool 取出，请求映射却没更新。**
   分配失败时需要保持状态不变，或完整回滚。

2. **释放后没有清空 request block table。**
   重复清理时可能 double free。

3. **Decode 跨 block 边界时没有申请新 block。**
   可能越界写入或破坏其他请求的 KV。

4. **逻辑位置被当成物理位置。**
   不同请求可能写到相同位置，输出会出现难以解释的污染。

5. **BatchBuilder 的请求顺序和 block table 顺序不同。**
   attention 可能读取错请求的历史 KV。

6. **把分配成功误当成计算完成。**
   forward 失败后仍推进 computed 进度，会让后续 attention 读取未写入的 KV。

7. **只清理正常完成请求。**
   取消、超时和异常也要归还资源。

8. **KV 不足时只跳过 Decode，不定义恢复办法。**
   运行请求可能占着现有 blocks，却永远等不到新空间。

## 49.33 面试高频问题

**为什么要把 KV cache 改成 paged 管理？**
请求长度和生命周期不同，逐请求连续预留会造成空间利用和扩展困难。分页管理通过全局 block pool 分配固定大小的空间，让每个请求的逻辑 token 顺序映射到可能不连续的物理 block。

**block table 做什么？**
记录请求的逻辑 block 到物理 block 的映射。模型读取某段历史时，后端沿着映射找到对应 KV。

**slot mapping 和 block table 有什么差别？**
block table 表示一个请求现有 KV 的整体映射；slot mapping 一类 metadata 通常用于说明本轮新 KV 写到哪里。具体字段依赖 runtime 和 backend。

**什么时候需要新 block？**
Prefill 需要容纳新的输入 token 时，或 Decode 生成的位置跨过当前 block 边界时。分配应在模型写入前完成。

**分页 KV 能防止所有 OOM 吗？**
不能。它能帮助管理 KV block 容量，但 activation、workspace、权重和其他 GPU buffer 也会占内存，需要独立监控和处理。

**完成请求时为什么不能直接把 block ID 丢回 free list？**
独占缓存阶段可以在 request 结束时归还；加入 prefix sharing 后，别的请求或缓存可能仍然引用它，必须按引用和缓存状态处理。

## 49.34 标准回答模板

如果面试官问“你会如何把简单 KV cache 升级为 paged KV cache”，可以这样回答：

> 我会把每个请求私有的增长列表改成一个全局 block pool，并由 BlockManager 维护每个请求的 block table。请求仍按 token 顺序工作，但逻辑 block 可以映射到不连续的物理 block。
>
> Scheduler 在接纳或推进请求前查询所需容量，BatchBuilder 根据 block table 准备当前 token 的写入位置和历史 KV 映射。这里要区分已分配空间和模型已经计算完成的位置。请求完成、取消或失败时统一释放，清理后清空映射，并检查是否重复归还。
>
> 第一版我会把 prefix sharing 和 preemption 留到后续实现，同时明确 Decode 无空间时的处理规则，不能让请求无限期挂起。验证时检查长短请求、block 边界、取消和失败路径，记录分配失败、free block、KV 使用量、TTFT 和 TPOT。KV 容量检查能拦住一部分 OOM，但不能替代其他 GPU 内存监控。

## 49.35 小练习

1. 画出全局 block pool 和两个请求各自 block table 的关系。
2. 用 block size 为 16 的例子，说明 17 个 token 为什么需要两个 block。
3. 为 BlockManager 写出检查、分配、查询映射和释放四个操作的接口说明。
4. 区分 request 已分配位置和模型已计算位置。
5. 画出 Prefill chunk 扩展 block table 的过程。
6. 画出 Decode 跨过 block 边界前后的映射变化。
7. 解释 block table 与 slot mapping 的职责差别。
8. 设计一个重复释放检查，确保同一物理 block 不会被分配给两个请求。
9. 设计一个 KV 空间不足时的行为，说明请求是等待、失败还是被抢占。
10. 设计长输入、长输出和取消请求三类检查场景。
11. 写一段面试回答，说明分页管理能解决什么、不能解决什么。

## 49.36 本章总结

Paged KV Cache 把 KV 空间切成固定大小的 blocks，由全局 pool 管理。每个请求通过 block table 记录逻辑 token 顺序对应哪些物理 block。

BlockManager 负责检查、分配、映射和释放；Scheduler 决定请求何时进入执行；BatchBuilder 准备模型需要的 KV 访问 metadata。要区分“空间已经分配”和“模型已经算完”，并让正常结束、取消和异常路径都清理一致。

分页管理能改善动态请求下 KV 空间的使用方式，但不能自动防止所有 GPU OOM，也不能自动解决 Prefix Cache 和抢占。先把分配、跨 block 边界和释放做对，再继续下一章的前缀缓存。

## 49.37 研究证据记录

本章使用的论文和 vLLM 文档、版本边界及未验证项见[paged KV cache 研究记录](../../research/book-24-llm-inference-engine/book24-paged-kv-cache-evidence-2026-12-09.md)。正文中的 block 和地址例子用于解释机制，没有运行真实 kernel 或 benchmark。

## 本章面试题

**Q1：List KV Cache 为什么要升级到 Paged KV Cache？**
回答要点：List/连续/按请求预分配大 KV 导致内部/外部碎片/预留浪费/复制/重分配/共享难/变长/并发/显存利用率/扩容/OOM；Paged 把 KV 分块/块表/物理块池/按需分配/回收/共享/COW，提高显存利用/并发/长/前缀/调度；代价块表/间接/内核/碎片/管理。

**Q2：升级到 Paged KV Cache 需要改哪些数据结构/接口？**
回答要点：KV 存储从 list/连续 tensor 到块池/逻辑-物理块/块表/块大小/分配器/引用/引用计数/COW/共享/回收/迁移/统计；请求保存逻辑块/位置/块表/长度/槽/生命周期；模型 attention/index/写 KV/读取/位置/mask/批/调度/释放/序列化/测试。

**Q3：块大小/块表/页/槽位怎样设计和映射？**
回答要点：token 序列→逻辑块号/块内偏移→块表→物理块 ID/地址→K/V 槽位/头/层/偏移；块大小权衡内部碎片/共享粒度/块表大小/查找/内核/尾部块/小请求/长度/前缀/批；块表每请求/层/并发内存/更新/回收/缓存/一致/隔离/性能。

**Q4：Paged KV 的分配/释放/引用/COW 怎样保证正确性？**
回答要点：allocator/空闲池/块表/refcount/写时复制/共享前缀/回收；请求结束/取消/失败/抢占/超时释放块/减引用/回收；引用/COW/共享/前缀权限/模型版本/位置/失效；避免重复释放/悬空引用/块覆盖/泄漏/跨请求串/越权；并发锁/原子/测试。

**Q5：Paged KV 对 attention/kernel/模型执行的影响？**
回答要点：attention 读 KV 不再连续，需要块表/间接寻址/gather/分块 kernel/传入块表/长度/位置/多请求/批/变长/前缀/共享；kernel 支持/性能/块大小/对齐/内存访问/写 KV/新 token 位置/尾部/边界；可能需专门 kernel/编译/Flash/PagedAttention/vAttention；基准/正确性/硬件。

**Q6：Paged KV 对调度/连续批/前缀/抢占的影响？**
回答要点：调度可按块/可用/分配/释放/预算/并发/长度；continuous batching 动态请求块/完成释放/新入；prefix 块共享/COW/引用/失效；抢占 swap/recompute/释放/恢复/重算；KV 不足触发准入/拒绝/排队；块/页面/回收/公平/尾延迟/观测。

**Q7：升级过程中怎样校验输出/KV/性能正确？**
回答要点：小输入/不同长度/块边界/位置/多请求/批/前缀/共享/COW/取消/释放/失败，对照 list/连续实现 logits/KV/输出；测显存/碎片/块表/吞吐/TTFT/TPOT/并发/前缀/失败/泄漏；固定模型/硬件/版本/参数/种子；压力/长跑/回归/回滚。

**Q8：Paged KV 的性能/显存收益边界与代价？**
回答要点：收益：碎片少/共享/ COW/并发/长/前缀/块利用；代价：块表/间接/非连续/gather/小块/内核/管理/锁/碎片尾/序列化/调试/复杂度；低并发/短/长连续/无共享/不支持内核时收益小或变慢；按负载/模型/硬件/版本测，不只看显存/理论。

**Q9：迁移/回滚/多版本/前缀缓存/持久化怎么处理？**
回答要点：旧 list/连续/checkpoint/KV 格式/块布局/版本/模型/层/头/精度兼容；升级/回滚/迁移/转换/校验/缓存失效/序列化；多节点/并行/PD/KV 传输；安全/隔离/引用/删除；记录版本/测试/灰度/停止/回滚；不对旧块乱读/覆盖。

**Q10：面试中怎样讲从 list KV 到 Paged KV？**
回答要点：从问题/碎片/预留/共享/并发→块池/逻辑块/块表/物理块/COW/引用/回收→attention/kernel/调度/前缀/抢占/失败/测试/指标→收益/代价/内核/版本/负载边界；给一个小例子块映射/释放/共享；说明与 vLLM PagedAttention/其他实现差异。
