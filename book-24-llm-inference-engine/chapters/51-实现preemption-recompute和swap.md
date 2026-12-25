# 第 51 章：实现 preemption、recompute 和 swap

KV cache block 是有限资源。一个请求的 prompt 越长、生成越久，它占用的 KV blocks 通常也越多。在线服务中，scheduler 可能正在处理一批请求，又遇到新的长 prompt 或已有请求需要扩展 block；这时池里没有足够的空闲块。

系统可以排队或拒绝新请求，也可以暂时让出一个正在运行请求的 KV 空间，稍后再恢复它。第三种做法叫 preemption。本章用一组具体请求把“谁被暂停、哪些 block 真正腾出来、请求如何接着生成”走一遍，再比较两种恢复方式：recompute 和 swap。

最小实现重点是状态和所有权。若状态不清楚，最常见的结果不是“慢一点”，而是请求丢 token、attention 读错 block、同一物理 block 被重复释放，或 swap 失败后再也无法恢复。

## 51.0 本讲范围与资料

本章在教学版 paged KV cache 与 prefix cache 之上，处理 KV block 不足时的请求暂停和恢复。核心流程是：

KV 不足 → 先看能否调整本轮调度或淘汰无活动引用的 cache block → 仍不足时选择请求 preempt → 保存逻辑生成状态并释放 GPU KV，或把 KV 搬到 CPU → 资源允许时恢复请求 → 观测延迟与资源变化。

这里的 recompute 与 swap 是两种不同的恢复策略，不是两个可以随手互换的函数。本章给出 recompute 的最小实现步骤和 swap 的状态、映射及失败边界；不实现高性能异步拷贝、pinned memory 管理、多 GPU rank 同步、远端 KV、生产优先级队列或完整容量控制系统。

实现差异要按版本核对。当前 vLLM 文档将 V1 的默认 preemption mode 说明为 RECOMPUTE，并指出频繁 preemption 会损害端到端延迟；vLLM 当前设计记录也说明旧的 CPU swap-space preemption 已不属于 V1 的常规路径。本章仍保留 swap 的教学状态机，用于理解显存与主机内存搬移这类设计，不把它写成当前 vLLM V1 的默认能力。[vLLM Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization/)；[vLLM V1 metrics 设计说明](https://github.com/vllm-project/vllm/blob/main/docs/design/metrics.md)

## 51.1 本章目标

读完后，你应该可以：

- 用一次调度里的 block 申请失败说明为什么会发生 preemption。
- 区分淘汰 prefix-cache-only block、暂停活动请求、终止请求和入口限流。
- 解释 recompute 恢复为什么要带上 prompt 和已生成 output tokens。
- 解释 swap 为什么需要 CPU block pool、映射表、异步拷贝完成信号和失败回滚。
- 写出一个不会丢 token、不会重复释放 block 的最小 recompute 状态转换。
- 选择 victim 时考虑实际释放量、重算代价、优先级和重复暂停风险。
- 用请求延迟、队列、free blocks、重算 token 数和 swap bytes 判断该机制是否成了常态瓶颈。

## 51.2 preemption 解决的不是算力问题

先看一个 block pool 只有 8 个物理块的教学场景。block size 取 4 个 token。服务里已经有两个请求 A、B，共用一个手册前缀块：

| 物理 block | 当前用途 |
| --- | --- |
| P0 | 共同手册前缀；A、B 和 prefix cache 都持有引用 |
| A0、A1 | 只属于请求 A |
| B0 | 只属于请求 B |
| F0、F1、F2、F3 | 空闲 |

现在请求 C 到达，需要 5 个新 blocks 来装它的长 prompt。pool 只有 4 个空闲块；如果只尝试分配，申请会失败。问题是当前 KV block 不够，不是 GPU 算力不够。

假设我们暂停 A：

- A0、A1 没有其他请求引用，释放后变成可分配块。
- P0 仍被 B 使用，也仍由 prefix cache 保留，不能回收。
- 空闲数从 4 增加到 6，C 可以拿走 5 个。
- A 的请求本身并没有结束。它的 prompt、已生成 token 和采样状态仍要保存，之后才能继续。

这个例子也说明：暂停一个请求，并不保证它 block table 上每一个 block 都能释放。prefix cache 的共享块可能仍在被其他请求使用；实际腾出多少块要看引用归属和释放后的 pool 状态。

## 51.3 四个概念不要混

| 机制 | 处理对象 | 发生什么 | 原请求还会继续吗 |
| --- | --- | --- | --- |
| cache eviction | 没有活动请求需要的缓存条目 | 取消未来复用资格，释放 cache 持有的引用；block 真正空闲取决于其他引用 | 活动请求不受影响 |
| preemption | 正在运行的请求 | 暂停它，释放或迁出部分 GPU KV，稍后恢复 | 会继续，除非恢复失败或被取消 |
| abort | 单条请求 | 结束请求并走终止清理 | 不会继续 |
| backpressure | 等待中的请求或上游入口 | 排队、限流或拒绝接收新请求 | 取决于入口策略 |

在上一章的教学模型里，cache 自己也持有 block 引用。因而 eviction 要先释放 cache 引用；若还有活动请求引用，block 不能回到 free pool。preemption 则释放被暂停请求的活动引用。当前引擎可以采用不同的数据结构，但这四个动作的含义仍要分清。

实际 scheduler 还可以先把本轮 prefill chunk 调小、暂缓接纳 waiting 请求或做 admission control。它们可能让本轮不需要 preempt；是否使用哪种策略取决于服务目标，不是四个术语的同义写法。

## 51.4 preemption 的两种策略

请求 A 被暂停后，后面怎样继续？

**Recompute：丢掉 GPU 上这条请求占用的 KV，保留 token 历史。** 资源够时再把 prompt 和已生成输出当作输入处理，重建 KV，然后继续生成。

**Swap：先把这条请求需要的 KV 搬到 CPU 内存，释放 GPU block。** 资源够时申请新的 GPU blocks，把 KV 搬回来，再接着生成。

| 项目 | Recompute | Swap |
| --- | --- | --- |
| 暂停时保留什么 | prompt、已生成 token、采样与请求状态 | GPU KV 的 CPU 副本、映射和请求状态 |
| 暂停时 GPU block | 释放 | 拷贝完成后释放 |
| 恢复时主要花费 | 重新计算部分或全部上下文 | 主机与 GPU 间搬运 KV |
| 额外依赖 | 可用 GPU 计算和 token 历史 | CPU KV 空间、传输带宽、拷贝完成同步与第二套 block 管理 |
| 主要失败面 | 重算很长、反复重算、上下文状态不全 | 内存不足、拷贝失败、映射错乱、请求提前恢复 |

两种策略都不能改变请求的逻辑 token 顺序。差别在于恢复时通过模型计算重建 KV，还是把之前的 KV 从另一个存储位置搬回来。

## 51.5 为什么通常优先讲 recompute

Recompute 保存的是较容易理解的请求逻辑状态：prompt token IDs、已经确认的 output token IDs、采样设置、停止条件和调度元数据。被暂停时，释放请求持有的 GPU block；恢复时重新计算需要的上下文。

这会浪费模型计算，但不需要另建 CPU KV allocator，也不需要同步一整套拷贝状态。若 prefix cache 还保留着这条请求的部分完整前缀，恢复时可以先查 cache，只重算未命中的后缀；因此实际重算量可能小于整个 prompt 加 output 的长度，但不能保证命中。[vLLM internals course（v0.32.0 教学路线）](https://mseyfi.github.io/llm-vlm/inference/vllm-internals.html) 展示了请求被暂停后重新命中 prefix cache 的状态轨迹。

当前 vLLM V1 的官方调优文档将 RECOMPUTE 作为默认 preemption mode，并说明在该架构中重算的开销低于 SWAP。这个结论属于该版本的实现说明，不代表所有模型、硬件、上下文长度和传输链路都必然更适合重算。对一个教学 engine，先做 recompute 更容易得到正确的生命周期，再决定是否值得加 swap。[vLLM Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization/)

## 51.6 swap 为什么更复杂

Swap 看起来只是在 GPU 和 CPU 之间搬 tensor，真正需要管理的却是一组状态：

- CPU 是否有足够空间容纳这条请求所有待保留 KV。
- 每个逻辑 block 对应哪个 GPU block、哪个 CPU block。
- copy 仍在进行时，scheduler 是否会误把请求选回来。
- GPU block 什么时候才可以安全重用。
- swap-in 申请 GPU block 失败时，CPU 副本和 request state 怎样保留。
- 多层 K/V 中途只完成一部分传输时，怎样确认整条请求的副本有效。
- prefix cache 或其他请求也引用了同一物理 block 时，能否直接移动它。

所以不能先释放 GPU blocks，再盼着 CPU copy 成功。也不能在 swap-in 失败后先清空 CPU block table。状态顺序和失败回滚是机制的一部分，不是性能优化完成后再补的细节。

本章的教学 swap 路径假设请求拥有待迁移的私有 blocks。若 block 被 prefix cache 或别的请求共享，要先决定是保留共享块、复制引用、解除共享还是让恢复路径重新 lookup/recompute；不能按 request table 长度盲目搬迁和释放。

## 51.7 request 状态机

在普通的 WAITING、RUNNING、FINISHED 之外，至少要能表示“逻辑请求还活着，但 GPU KV 已经释放”：

| 当前状态 | 触发动作 | 下一状态 | block 与 token 状态 |
| --- | --- | --- | --- |
| RUNNING | 选择 recompute preemption | PREEMPTED_RECOMPUTE | GPU block 引用已释放；token 历史保留 |
| PREEMPTED_RECOMPUTE | 重新进入等待队列 | WAITING | 尚未重新分配 GPU blocks |
| WAITING | scheduler 再次选中 | RUNNING_PREFILL | 可 lookup cache 并为 miss 部分分配 blocks |
| RUNNING | 开始 swap-out | SWAPPING_OUT | GPU KV 仍不可回收；CPU copy 未确认 |
| SWAPPING_OUT | copy 全部成功、提交映射 | SWAPPED | CPU table 有效，GPU 请求引用已释放 |
| SWAPPED | 资源允许，开始搬回 | SWAPPING_IN | CPU 副本仍保留，GPU 目标块已预留 |
| SWAPPING_IN | copy 完成并提交 GPU table | RUNNING | GPU table 有效，CPU 副本可释放 |
| 任一非终态 | 用户取消或不可恢复错误 | ABORTED | 依状态清理 CPU/GPU block 引用与拷贝任务 |

任何异步状态都不能让同一请求同时被普通 prefill/decode scheduler 选中。状态转移要在一个明确的调度边界提交；异步拷贝期间要由状态和完成事件保护资源。

## 51.8 recompute preemption 的最小实现

最小实现先说清楚触发时的三个不变量：

1. 先停止给 victim 安排新的模型工作；如果 GPU step 仍可能写它的 KV，要等 step 完成或使用 runtime 的安全延迟释放机制。
2. 只释放 victim 自己持有的活动引用；不能直接把它引用的共享 prefix block 从 pool 擦掉。
3. 清空 GPU block table 和已计算进度，但保留恢复所需的 token 历史与请求配置。

用下面这段教学代码表达状态更新。它假设 scheduler 已经确认当前设备 step 不再写这些 blocks，且 BlockManager 的 release 操作会正确处理共享引用和 cache 引用。

~~~python
def preempt_by_recompute(req, block_manager):
    req.status = "PREEMPTING"
    block_manager.release_request_refs(req.block_table)

    req.block_table = []
    req.num_computed_tokens = 0
    req.status = "PREEMPTED_RECOMPUTE"
    req.preempted_count += 1
~~~

请求对象还要保留：

- prompt_token_ids 与已确认的 output_token_ids。
- sampling params、停止条件和随机数状态；若服务承诺可复现，随机状态也要随请求恢复。
- request_id、到达时间、优先级、deadline、已暂停次数。
- 取消状态与流式输出的累计进度。

清理异常和用户取消也要进入同一套幂等释放逻辑。若同一个终止回调可能执行两次，第二次不能把 ref count 再减一遍。

## 51.9 recompute 恢复流程

恢复不是把旧 request object 直接设回 RUNNING 就结束。Scheduler 再次选择它时，要确认 GPU 容量足够，然后重新建 block table 和已计算进度。

恢复可以按以下顺序做：

1. 取出完整的逻辑 token 历史：prompt token IDs 加上已经生成并确认的 output token IDs。
2. 用这份完整历史查询 prefix cache；若 cache 中还保留匹配的完整前缀，就引用这些 blocks。
3. 为未命中的部分分配 blocks，并从第一个未命中 position 开始 prefill。
4. prefill 未完成前，保持请求在运行中的 prefill 状态，不采样下一个 token。
5. 处理完已有历史后，才回到 decode 并生成新的 output token。

恢复队列如何排序是 scheduler 策略：可以靠近原等待顺序、保留优先级，也可以限制连续被暂停的请求再次被选中。不能默认永远排队尾，也不能让它无条件插队。需要结合等待时间、业务优先级和饥饿风险设计。

## 51.10 为什么 output tokens 也要重算

假设请求 A 的 prompt 是 P0、P1、P2，已经向用户输出 Y0、Y1、Y2。它下一步准备生成 Y3 时被暂停。

暂停前的完整模型上下文是：

prompt: P0 P1 P2

已生成输出: Y0 Y1 Y2

这些输出 token 会继续成为模型后续生成的上下文。若恢复时只计算 P0、P1、P2，然后直接让模型继续生成，模型的 KV 里就没有 Y0、Y1、Y2。即便客户端已经看到了这几个 token，引擎也不能假设它们会自动存在于模型状态中。

因此 recompute 的逻辑输入是 prompt 加已生成输出。若 prefix cache 恰好保留其中一段，可以从 cache 接上；否则就重新计算这段历史。这里重放的是已经确定的 token IDs，不是让模型重新采样之前的答案。

## 51.11 scheduler 什么时候触发 preemption

常见的触发点有两个：

- **接纳 waiting 请求时**：scheduler 计算新请求或本轮 prefill chunk 需要多少 KV blocks，当前可用容量不够。
- **运行中请求增长时**：decode 要追加一个新 block，但没有足够的可分配 blocks。

Scheduler 不应假设“一个请求的 block table 有几个块，释放它就能得到几个块”。共享 block、cache hold、正在执行的 GPU step 都会影响实际可释放量。安全流程是：申请失败后重新看资源状态，执行适当的 cache eviction 或 preemption，再按真实 free-block 数重试。

此外，可能先调小本轮 prefill chunk、暂缓接纳新请求或让入口 backpressure。是否这样做取决于调度器的 token budget、SLO 和当前队列。对具体引擎讨论触发顺序时，应固定版本；vLLM 文档里的行为是某个 engine 实现，不是所有 serving engine 的规定。

## 51.12 victim 选择策略

教学版可以用“最后加入 running 集合的请求先被选中”作为简单基线。它容易实现，也与 vLLM 某些默认调度路径的 LIFO victim 选择说明相呼应；priority policy 或其他 runtime 可以使用不同策略。[vLLM internals course（v0.32.0）](https://mseyfi.github.io/llm-vlm/inference/vllm-internals.html)不要把基线写成总是公平、总是最省时间的选择。

选择 victim 时至少检查这些因素：

| 因素 | 要回答的问题 |
| --- | --- |
| 可释放 blocks | 暂停后真正能回到 pool 的块有多少？ |
| 重算成本 | prompt 加已生成输出有多长？prefix cache 可能命中多少？ |
| 服务优先级 | 是否有高优先级、deadline 或低延迟请求不能轻易暂停？ |
| 暂停历史 | 是否已经反复牺牲同一请求？ |
| 剩余工作量 | 请求是否即将结束，暂停后能否释放足够资源？ |
| 等待公平性 | 老请求是否因为新请求持续到达而饥饿？ |

一个短请求可能很快重算，但释放的 block 太少；一个长请求能腾出更多空间，却会造成更多重算。Victim policy 应按 workload、业务优先级和 SLO 选择，不能只按上下文长度或到达顺序下结论。

## 51.13 preempt 多少个请求

缺口有多大，就要释放多少实际可分配 blocks；不应固定“每次只暂停一个”或“每次暂停两个”。

在前面的 8-block pool 例子里，C 需要 5 块，原来只有 4 块空闲。暂停 A 后，A0 和 A1 归还，P0 仍由 B 和 cache 引用，实际空闲变成 6，够 C 使用。若 A 的 block table 有 3 个块，释放量仍然只有 2，不是 3。

实现可以逐个选择 victim、释放引用并重新检查 pool。每次释放后都读实际 free-block 数，直到满足需求、达到允许的暂停上限或没有可暂停请求。若仍然不够，应继续等待、缩小本轮工作量、做 backpressure 或结束请求；不能靠无限循环、负数 block 计数或强行覆盖活动 KV 来“解决”。

## 51.14 preemption 和 prefix cache 的关系

Prefix cache 与 preemption 会同时碰到同一批 blocks：

- Cache 可能长期保留无活动请求引用的 blocks，减少以后重复 prefill。
- 被暂停请求释放活动引用后，一些完整 blocks 可能仍能由 cache 查到。
- 其他活动请求仍引用的共享 blocks 不能被 eviction 或 preemption 单方面回收。
- 内存压力高时，缓存块被新请求复用，原请求恢复时能命中的部分可能减少。

因此，一个可解释的教学策略是：先减小本轮新增工作或延后 admission；再淘汰没有活动引用的 cache-only blocks；仍不足时再暂停活动请求。这个顺序是实现选择，不是所有调度器的固定规则。重要的是每一步按引用状态检查可释放量，并记录资源变化。

在本章 8-block 例子中，P0 被 A、B 和 cache 共用。淘汰 P0 的 cache 引用也不会释放它，因为 A 或 B 仍在使用；暂停 A 只释放 A 的活动引用，B 仍能读 P0。只有没有活动请求、没有 cache 保留时，物理 block 才真正可以重用。

## 51.15 preemption 和 chunked prefill 的关系

一个长 prompt 一次性进入 prefill，会在某一轮请求较多的计算和 KV 空间。Chunked prefill 把输入分成若干段，scheduler 能在段与段之间重新检查等待队列、decode 工作和 block 容量。

这通常有助于控制每轮工作量，但不能凭 chunked prefill 消除 KV 总需求：请求完成 prefill 后，生成阶段还会继续追加 KV。它也不保证绝不发生 preemption。它改变的是调度单位和峰值节奏，不是模型需要保留的完整上下文。

如果生产中长 prompt 让其他流式请求的 token 间隔变长，可以联合观察 chunk 大小、batch token budget、队列和 preemption，而不是只调一个开关。当前 vLLM 文档还把 chunked prefill 的 token budget 与 TTFT、inter-token latency 的取舍放在同一节讨论；具体默认和参数名要按目标版本查。[vLLM chunked prefill 与调优说明](https://docs.vllm.ai/en/latest/configuration/optimization/)

## 51.16 swap 的最小数据结构

若实现 swap，除了 request 自己的逻辑状态，还要能找到两边的物理数据：

| 状态字段 | 用途 |
| --- | --- |
| GPU block table | 当前 GPU KV blocks 的逻辑顺序映射 |
| CPU block table | 迁移后 KV 的 CPU 物理 block 顺序 |
| copy operation ID / completion event | 判断某次异步传输何时完成 |
| migration generation | 防止旧 copy 回调更新已经重试或取消的请求 |
| swap status | 区分 SWAPPING_OUT、SWAPPED、SWAPPING_IN 和 RUNNING |
| ownership/reference metadata | 防止共享 block 被错误地整体搬走或释放 |
| allocated bytes / block count | 计算 CPU 容量是否满足请求 |

GPU 和 CPU 的 block ID 是两个不同的地址空间。逻辑 block 0、1、2 的顺序不变，但 GPU block 7 可以对应 CPU block 20，恢复后又变成 GPU block 5。不能把 CPU block ID 直接放进 GPU attention 的 table。

最小教学版本可先关闭 prefix sharing，只 swap 请求私有 blocks；若要和 prefix cache 一起支持，就必须先设计共享 block 的 ownership 与迁移策略。

## 51.17 swap out 流程

Swap-out 的状态次序可以这样实现：

1. Scheduler 将请求标记为 SWAPPING_OUT，并从本轮可执行列表移除。
2. CPU block manager 先为完整的迁移集合预留空间；容量不足则不启动 copy。
3. 根据逻辑顺序建立 GPU block 到 CPU block 的映射，提交 K、V 数据传输。
4. 在所有必要的 copy 完成前，GPU blocks 仍然由请求持有，不能回到 free pool。
5. 所有层、所有需要的 blocks 都确认成功后，提交 CPU block table 并释放请求的 GPU 活动引用。
6. 更新状态为 SWAPPED，保留 token 历史、采样状态与 CPU 副本。

如果一次迁移只成功了一部分，不能把“部分 CPU 副本”标成完整 SWAPPED。可以等待剩余 copy、撤销 CPU 临时分配并让请求仍使用 GPU KV，或转入明确的错误恢复流程。

真实系统可能用 pinned memory、copy streams 和 event 异步传输。教学实现可以同步等待，但也要保留“copy 成功才提交，提交前不释放源”的边界。

## 51.18 swap in 流程

Swap-in 必须先确认 GPU 有位置接收 KV：

1. 请求保持 SWAPPED，不放进普通 decode batch。
2. GPU block manager 为需要恢复的逻辑块预留目的 blocks。
3. 根据 CPU block table 和逻辑 block 顺序提交 copy。
4. 等所有 copy 成功后，原子切换到新的 GPU block table。
5. 再释放 CPU block 并将请求状态切回 RUNNING。
6. 若 GPU 暂时无容量，保留 CPU table，继续等待，不要把请求状态改成 RUNNING。

目的 blocks 分配失败时，CPU 副本仍是请求唯一可用 KV，不能先清空 CPU table。Copy 中途失败时，释放尚未提交的 GPU 目的 blocks，保留或重新确认 CPU 源数据，再决定重试或终止。

## 51.19 swap 的一致性问题

Swap 正确性的核心是“逻辑顺序不变，物理地址可以换”。下面展示同一条请求的 block table 变化：

| 逻辑位置 | swap 前 GPU | swap 后 CPU | 恢复后 GPU |
| --- | --- | --- | --- |
| 第 0 块 | G7 | C20 | G5 |
| 第 1 块 | G3 | C21 | G8 |
| 第 2 块 | G12 | C22 | G2 |

恢复后，BatchBuilder 和 attention metadata 必须读取最新 GPU block table。不能沿用旧的 G7、G3、G12，也不能把 CPU IDs 当 GPU IDs 使用。

还要守住几条提交边界：

- Copy 完成事件属于这一轮 migration；旧轮次的回调不能覆盖新状态。
- 请求取消时，先停止或等待正在进行的 copy，再按实际归属释放源与目的 blocks。
- 共享的 prefix block 需要按共享引用做处理；不能由一个请求释放其他请求仍在读的物理块。
- CPU table 与 GPU table 不能同时被 scheduler 当成可执行状态。
- 任一失败路径都要明确谁持有有效 KV，不能只根据 status 字符串猜测。

## 51.20 recompute 和 swap 如何选择

先问四个实际问题：context 有多长？暂停频率有多高？prefix cache 能复用多少？GPU/CPU 间可用带宽和 CPU block 容量是多少？

Recompute 的成本主要是重新跑模型处理上下文；若 prefix cache 还留着已算好的完整前缀，可以少重算一部分。Swap 的成本主要是 CPU/GPU 数据迁移、CPU 空间、同步以及第二套 allocator。模型、block 大小、并发、传输拓扑和已有缓存都会改变结论。

| 更倾向的情况 | 需要验证的原因 |
| --- | --- |
| 低频兜底，系统希望减少状态复杂度 | recompute 实现路径较短，便于先保证恢复正确 |
| 恢复时前缀 cache 常仍可命中 | 部分重算工作可能由已有 KV 复用抵消 |
| 上下文长、重算代价显著，且 CPU 内存和传输能力充足 | swap 可能减少模型计算，但拷贝及同步必须实测 |
| 共享 block 很多或 CPU/GPU 布局复杂 | swap 需先解决 block ownership 与迁移一致性 |

当前 vLLM V1 文档选择 RECOMPUTE，并明确指出 V1 不再使用旧的 swap-space preemption 路径；这不能推出所有引擎都不需要 CPU offload。KV cache offloading、分层 cache 和因 KV 不足而对请求做 swap preemption 是相关但不同的功能，应按具体实现区分。[vLLM 当前 metrics 设计说明](https://github.com/vllm-project/vllm/blob/main/docs/design/metrics.md)

## 51.21 对延迟指标的影响

Preemption 的影响取决于它发生在请求生命周期的哪个位置。

- 若请求还没产生第一个 token，恢复重算或 swap-in 会推迟首 token，影响 TTFT。
- 若请求已经开始 streaming，暂停期间不会有新 token；恢复所需时间会表现为更大的 inter-token gap。
- 每次暂停都会增加请求端到端耗时；反复暂停会把队列等待和恢复耗时叠加起来。
- 其他请求可能因腾出了 KV blocks 而得到服务，但重算会消耗 GPU compute，swap 会占用传输带宽，因此整体吞吐不一定随 preemption 增加。

评估时同时看被暂停请求的 E2E latency、暂停次数、暂停时长、流式 token gap、queue time、GPU free blocks、重算 token 数或 swap bytes。只看吞吐可能漏掉少数请求被反复暂停导致的长尾问题。

## 51.22 需要记录哪些日志

每次 preemption 记录足以复盘决策和所有权变化的信息：

| 字段 | 能回答的问题 |
| --- | --- |
| request_id、request 状态前后 | 哪个请求从什么状态转到了哪里 |
| reason 与 strategy | 是 admission 失败还是 decode 扩展失败；采用 recompute 还是 swap |
| needed blocks、实际释放 blocks | 原始缺口多大，暂停后真正腾出了多少 |
| prompt/output token 数 | 重算的逻辑上下文规模是多少 |
| preempted_count 与 queue wait | 是否在反复暂停、是否长时间等待 |
| prefix hit tokens on resume | 恢复时是否找回了保留的完整前缀 |
| swap bytes、copy duration、错误阶段 | 搬迁花费和失败发生在哪里 |
| free KV blocks before/after | 这次处理是否解决了 block 压力 |

Block ID 和内部错误信息只在受控排障日志中记录。不要记录完整用户 prompt、媒体内容、用户 token 或真实生产请求文本；普通指标使用聚合值，不暴露请求内容。

## 51.23 需要暴露哪些指标

以下是建议观察的指标语义，名称仅为示意，不保证任一框架提供完全相同字段：

| 指标 | 用途 |
| --- | --- |
| preemption count / rate | 资源压力下暂停是否变得频繁 |
| requests preempted more than once | 是否有请求反复被牺牲 |
| blocks released per preemption | victim 选择是否实际腾出容量 |
| recompute tokens / recompute duration | 重算增加了多少 GPU 工作 |
| prefix hit tokens after resume | cache 是否减少了恢复时的重建工作 |
| swap bytes / swap duration / swap failures | CPU-GPU 搬迁代价及失败 |
| free KV blocks 与 cache-resident blocks | 活动请求、缓存和空闲池如何争用空间 |
| queue time、TTFT、E2E latency、token gap | 资源操作转化成了怎样的用户体验 |
| aborts and admission backpressure | 系统是否改用拒绝或限流维持边界 |

把这些值与并发、prompt/output 长度、模型版本和策略一起分组。单独看 preemption count 不知道它是否造成用户损害；单独看平均延迟也可能看不出少数请求遭受多次暂停。

## 51.24 压测场景一：突发长 prompt

在持续的普通短请求流量中，间隔注入一批长 prompt。固定模型和并发参数，分别比较不启用与启用 chunked prefill 的配置，再记录是否发生 cache eviction 或 preemption。

重点观察：长 prompt 的首 token 等待、短请求的 token gap、free blocks 曲线、每轮实际 prefill tokens、被暂停请求数和等待恢复时间。若长请求触发大量暂停，不要只把长请求拒绝掉后宣布修复；先判断问题是 prompt chunk 太大、并发 admission 过多，还是 KV 总容量不够。

## 51.25 压测场景二：长输出 decode 压力

这次使用长度适中的 prompt，但让请求持续生成较长输出并提高并发。Prompt prefill 完成时可能还有可用 blocks；decode 随着新 token 进入 KV，会逐渐申请新 blocks。

观察 block table 是否随输出增长、free blocks 何时跌到阈值、victim 是否总是相同请求，以及反复暂停与 token gap 是否同步上升。这个场景能区分“启动时一次分配不足”和“长时间 decode 后逐步耗尽”的两类压力。

## 51.26 压测场景三：prefix cache 占满 blocks

先让大量请求生成并保留可复用的共享前缀，再注入带不同长 prompt 的请求。确保场景中既有无活动引用的 cache-only blocks，也有被活动请求共享的 blocks。

检查系统能否先淘汰 cache-only 条目；确认被活动请求引用的共享 block 不会被强行释放；记录 eviction 是否腾出 blocks、是否减少了 preemption，以及 cache 命中下降后 recompute 量是否增加。若全部缓存 blocks 都被活动请求引用，单纯清空 cache index 并不会立即释放足够空间，scheduler 还需要等待、减小本轮工作、backpressure 或选择 victim。

## 51.27 常见 bug

| Bug | 结果 | 检查方式 |
| --- | --- | --- |
| recompute 时只保留 prompt，丢掉已生成 output token IDs | 恢复后模型看不到已经输出的上下文，后续生成状态错误 | 对照 preempt 前的完整逻辑 token 序列和恢复 prefill 输入 |
| preempt 直接把 victim 的所有物理 blocks 归零 | 共享前缀仍被其他请求使用时，attention 读到被覆盖数据 | 按 request block table 逐个释放活动引用，检查共享 owners |
| 在 GPU 仍写 KV 时立即把 block 放回 pool | 新请求可能覆盖正在写入的 KV | 确认设备 step 完成、event/fence 或 runtime 的 deferred-free 边界 |
| 重复终止回调重复减 ref count | block 被提前复用或计数变成负值 | 让 release 幂等，并记录引用状态转换 |
| swap-out copy 未完成就回收 GPU source | CPU 副本不完整，恢复后输出异常 | 记录每个迁移批次的完成事件，成功后才提交释放 |
| swap-in 失败后清掉 CPU table | 唯一有效 KV 丢失，request 永远无法继续 | 失败时保留 CPU source 和 SWAPPED 状态 |
| swap 完成后 BatchBuilder 仍使用旧 GPU IDs | attention 访问错误物理块 | 在提交点替换 request block table 并复查 metadata |
| 总暂停次数低，但个别请求被反复暂停 | 少数请求饥饿、尾延迟很高 | 统计 request 级 preempted_count 和等待时间 |
| 把 cache eviction 等同于 preemption | 活动请求可能被错误终止，或预期 block 没有释放 | 记录 cache 引用与活动请求引用的变化 |
| 把所有 CPU KV offload 都叫作 swap preemption | 版本能力、触发条件和指标解释错误 | 先看目标 runtime 对两种功能的定义 |

## 51.28 面试高频问题

**KV blocks 不够时，engine 可以怎么处理？**

先看能否减少本轮新增 prefill、延后接纳或淘汰没有活动引用的 cache-only blocks；仍不足时可以 preempt 活动请求、做 backpressure 或拒绝请求。选择取决于调度策略和服务目标。

**Recompute 为什么要带上 output tokens？**

已生成输出已经成为模型上下文。丢掉对应 token 历史，恢复后的 KV 就只表示 prompt，模型会在不完整状态下继续生成。

**Recompute 和 swap 谁更快？**

不能脱离条件回答。Recompute 花模型计算；swap 花 CPU 内存、拷贝和同步。要比较上下文长度、KV 字节数、block 大小、传输带宽、GPU 利用率、prefix cache 命中和失败恢复成本，再用目标 workload 测。

**为什么当前 vLLM V1 选择 recompute？**

当前官方调优文档说明 V1 默认使用 RECOMPUTE，认为它在 V1 架构下开销更低；V1 metrics 设计也记录旧 swap-space preemption 不再使用。面试时应说清版本，不把这一点说成所有 runtime 的固定规则。

**Preemption 是性能优化吗？**

它更准确地说是资源不足时的鲁棒性措施。它可能让 engine 继续接收和调度请求，但对被暂停请求增加恢复成本。若频繁出现，应重新检查 KV 容量、并发 admission、请求长度、调度和前缀复用。

## 51.29 标准回答模板

面试官问“KV cache 不够时 serving engine 怎么办”，可以按下面的顺序回答：

> 我会先查是新请求 prefill 还是已有请求 decode 扩展导致 block 申请失败。若可以推迟本轮工作或限制 admission，就先避免制造更大的瞬时缺口；prefix cache 中没有活动请求引用的条目可按策略淘汰。仍不足时，scheduler 选择 victim 并记录实际可释放 blocks。Recompute 会释放 GPU KV，但保留 prompt、已生成 token 和请求状态；恢复时先找仍可复用的 prefix，再 prefill 未命中部分。Swap 则要先分配 CPU blocks，完成 GPU-to-CPU copy 后才能释放源 blocks；恢复时反过来，只有 copy 成功并提交新 GPU table 后才恢复执行。选择策略需要比较重算工作与迁移成本，并监控被暂停请求的等待、token gap、重算量、copy latency 和重复暂停。当前 vLLM V1 文档采用 recompute，但具体版本和其他引擎可能不同。

如果面试官继续追问 victim 规则，就讲释放容量与重算代价的取舍，再补优先级和防饥饿；如果追问性能，就先确认模型、上下文、block size、硬件和 cache 命中条件。不要用一个没有测量条件的“swap 一定更快”或“recompute 一定更快”结束回答。

## 51.30 小练习

1. 按 51.2 的 8-block pool，分别算出淘汰 P0 的 cache 引用、暂停 A、暂停 B 后实际能分配多少 blocks；解释哪些动作仍无法回收 P0。
2. 给 RequestState 设计 recompute 所需字段，区分逻辑 token 历史、GPU block table、已计算 token 数和采样状态。
3. 手工走一次 recompute：记录 preempt 前状态、释放后的状态、恢复时 prefix-cache hit、suffix prefill 和重新进入 decode 的条件。
4. 为 victim policy 写一个选择规则，说明如何避免一直暂停同一请求；比较优先级、可释放 blocks、重算代价和剩余工作量。
5. 设计 swap-out 和 swap-in 的状态转换表，把 CPU capacity 不足、copy 部分失败、GPU 目标 blocks 不足、请求取消都加入失败路径。
6. 写一组结构化日志字段，使你能解释一次 preemption 腾出了多少空间、恢复花了多久以及请求为什么延迟上升。
7. 设计三组压力测试，分别覆盖突发长 prompt、长输出 decode 和 cache-heavy pool；报告 p95/p99、queue time、token gap、recompute tokens、swap bytes、free blocks 与 eviction。
8. 用 60 秒向面试官说明当前 vLLM V1 的 preemption 事实，并主动区分其版本行为与通用的 recompute/swap 机制。

## 51.31 本章总结

Preemption 在 KV block 不足时暂停一个仍然要继续服务的请求，给其他工作腾出资源。它不等同于 cache eviction、abort 或 backpressure；共享 block 也意味着暂停请求的 block table 长度不等于实际释放量。

Recompute 保留 prompt 和已生成 output token 的逻辑历史，释放 GPU KV，恢复时先尝试复用仍在的 prefix，再计算未命中部分。Swap 保留 KV 内容但把它从 GPU 搬到 CPU，必须管理双侧 block table、copy 完成、所有权、失败回滚和状态提交。

两种方案的代价与实现随 runtime 和硬件变化。当前 vLLM V1 文档采用 recompute，不再使用旧 swap-space preemption；其他引擎或专门 offload 路径需要按目标版本核对。若 preemption 频繁，应检查真实 workload、KV 容量、并发 admission、prompt/output 长度、cache eviction 和调度参数，而不是把反复重算或拷贝当成正常性能优化。

## 51.32 研究证据记录

- 本轮资料、版本边界和未验证事项见[研究记录](../../research/book-24-llm-inference-engine/book24-preemption-recompute-swap-evidence-2026-12-09.md)。

## 本章面试题

**Q1：Preemption 在推理引擎中解决什么问题？**
回答要点：GPU/KV 显存或批额度不足而新/高优请求或多个长请求需要资源时，回收部分请求占用（KV/块/槽/批）以保持运行/满足优先级/防 OOM；代价是状态保存/丢弃/恢复/重复计算/延迟/公平/调度复杂，不是越用越好。

**Q2：Recompute 与 Swap 两种抢占处理方式有什么区别？**
回答要点：Recompute 丢弃 KV，恢复时重算 prefill/历史（省 CPU/存储/传输但费 GPU/延迟/重复）；Swap 把 KV/块/状态换出到 CPU/pinned/存储，恢复再取回（省重算 GPU 但占 CPU/内存/带宽/传输/管理）；按显存/CPU/网络/长度/重算成本/负载/SLO 选。

**Q3：为什么抢占不能简单取消/删除请求？**
回答要点：长/高价值/多轮/流式已有输出/位置/前缀/KV/工具/任务状态/预算/租户；恢复需连续/已输出不重复/位置/模型/版本/前缀缓存/取消/流式结束；直接取消会造成用户失败/重复/成本/体验；应定义可恢复状态/策略/超时/通知/降级。

**Q4：Preemption 怎样选择牺牲请求？**
回答要点：按优先级/租户/权重/已运行/已输出/剩余/可重算成本/KV 大小/长度/到达/公平/截止/缓存/前缀/是否流式/是否工具；避免饥饿/大客户/反复抢占/抖动；策略可配置/可解释/审计/指标/测试；高优/关键/不可中断不抢占或人工。

**Q5：Recompute 抢占的状态/流程/性能代价是什么？**
回答要点：记录请求 ID/已生成 token/位置/KV 丢弃/前缀/块/停止/采样/预算/流状态；恢复重新 prefill/历史+已生成？/或后段重算/块分配；计算/延迟/重复/前缀缓存/输出连续性/状态一致；CPU/GPU/显存/批/调度；流式/取消/超时/幂等。

**Q6：Swap 抢占的状态/存储/传输/性能代价是什么？**
回答要点：KV 块/层/头/位置/序列/精度/元数据复制/pinned/CPU/内存/磁盘/远端；传输时间/带宽/容量/锁/异步/预取/恢复映射/块表/一致/版本/安全；CPU 内存不足/拷贝阻塞/PCIe/并发/故障；换回延迟/重算/取消/清理；测试/指标。

**Q7：抢占与 continuous batching/prefix/PD 怎样交互？**
回答要点：批/KV 动态/块/prefix 共享/引用/COW/失效/驱逐/抢占回收/释放/恢复；PD P/D/KV transfer/P 抢占重建/D 恢复；共享块被引用不能释放/COW/refcount；前缀缓存/重算/迁移；调度公平/延迟/成本/状态/监控；避免死锁/重复/悬空。

**Q8：抢占对延迟/吞吐/公平/SLO 的影响？**
回答要点：被抢占请求延迟/重算/重复输出/失败/体验；腾出资源提高准入/吞吐/高优 SLO 但总计算/预填充/尾/CPU/网络/成本/公平可能下降；重复抢占/抖动/饥饿；按负载/租户/优先级/SLO/指标验证，告警/回滚/策略。

**Q9：怎样实现/测试抢占的正确性？**
回答要点：请求/状态/输出/KV/位置/块/前缀/取消/超时/恢复/流式/工具/计费；场景：KV 不足/新优/多长/并发/取消/故障；对照无抢占/不同策略/阈值；检查输出不重复/不漏/位置/上下文/KV 映射/显存释放/无泄漏/无越权/性能/SLO；日志/trace/版本/回滚。

**Q10：面试中怎样回答 preemption/recompute/swap？**
回答要点：先问题（资源不足/优先级/防 OOM）→方式对比（丢 KV 重算 vs 换出/恢复）→状态/选择策略/成本/延迟/公平/前缀/PD 交互→工程/指标/测试/边界→何时不用；给具体场景/指标/假设/回滚，不把抢占当免费优化/不盲目用。
