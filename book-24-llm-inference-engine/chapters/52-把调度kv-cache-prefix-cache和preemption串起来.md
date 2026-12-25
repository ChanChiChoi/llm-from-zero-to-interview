# 第 52 章：把调度、KV cache、prefix cache 和 preemption 串起来

前几章分别介绍了请求如何进入 batch、KV cache 如何分块、相同前缀如何复用，以及显存紧张时如何暂停请求。本章把它们放进一轮模型执行里看。

先想一个常见场景：两条请求正在生成，第三条带着相同的 system prompt 到达；GPU 上的 KV blocks 已经快用完了。Engine 这一轮既要安排已有请求继续生成，也要确认新请求能复用多少前缀、处理多少 prompt，还要决定是否需要延后或暂停请求。

读这章时抓住一条主线：**计划中的 token、已经由模型写入 KV 的 token、刚采样出来的输出 token，是三件不同的事。** 把它们分清，调度、缓存和抢占才有共同的状态口径。

## 52.0 本讲范围与资料

本章用一个教学版 serving engine 把 continuous batching、paged KV cache、prefix cache、chunked prefill 和 recompute preemption 串起来。重点是理解一次调度循环的职责交接，不是复刻某个框架的函数调用顺序。

当前 vLLM V1 架构文档描述的是一个跨 running 与 waiting 请求分配 token budget 的调度循环，并明确说明 prefill 和 decode 不是两个彼此独立的调度阶段。正文仍会用 prefill、decode 来说明本轮处理的输入是什么，但不会把这些词当成所有 runtime 的内部模块划分。[vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)

按 iteration 调整 batch 成员的动机可以追溯到 Orca：自回归生成需要多轮模型执行，逐轮重新选择请求能让已完成请求离开，也让新请求不必等旧 batch 整体结束。[Orca: A Distributed Serving System](https://www.usenix.org/conference/osdi22/presentation/yu) 论文能说明这种调度粒度的价值，不能证明今天所有 serving engine 都采用同一套策略。

本章出现的循环、SchedulePlan 和 BlockManager 都是教学接口。生产系统可能合并步骤、并行准备下一轮、让 scheduler 与 GPU 执行重叠，也可能使用不同的队列、抢占策略和字段定义。要判断某个具体系统，需固定它的版本，再查对应文档和实现。

## 52.1 本章目标

读完后，你应该能做到：

- 从请求进入队列开始，讲清它怎样经过计划、KV 分配、batch 构造、模型执行和结果提交。
- 区分 token budget 和 KV block budget：前者限制本轮处理多少输入，后者限制 KV 能否放得下。
- 解释 prefix lookup 何时发生，以及为什么不能在每一轮都重复增加缓存引用。
- 追踪 prompt、已计算 KV、已采样输出和待处理 decode token 的位置关系。
- 说明 preemption 后哪些状态保留、哪些资源释放，以及请求恢复时如何重新接入。
- 从 TTFT、后续 token 延迟、队列等待、block 占用和抢占次数判断系统表现。

## 52.2 先看完整循环

先用五步看一轮执行：

| 步骤 | 发生什么 | 此时要对齐的状态 |
| --- | --- | --- |
| 接收与准备 | 收到请求、取得 token IDs、进入 waiting；第一次参与时查 prefix cache | 输入内容、缓存命中和活动 block 引用 |
| 选择本轮工作 | 根据请求进度与两个预算，选择 decode 输入或一段 prefill | 计划处理的 token 位置和数量 |
| 准备 batch | BatchBuilder 准备输入、位置、block table 和 slot mapping | 每个逻辑位置映射到正确的物理 KV |
| 执行模型 | ModelRunner 处理输入、写入 KV 并返回 logits | 实际成功执行到的位置 |
| 提交结果 | 采样输出、更新状态、发给客户端或清理结束请求 | 记录中的进度与实际执行结果一致 |

教学循环可以画成：

接收请求 → 查可复用前缀 → 选择本轮计划 → 预留 KV blocks → 构造 batch → 执行模型 → 提交结果 → 清理或进入下一轮

注意，计划选中了某个 token，不代表模型已经处理了它；模型处理成功，才代表对应 KV 已经存在。采样出一个新输出，也不代表这个输出 token 的 KV 已经写好。这条界线会贯穿本章。

## 52.3 request 队列

队列回答“请求现在等待什么”，状态回答“请求生命周期走到哪里”。两者有关联，但不必是同一个字段。

| 状态 | 常见位置 | 含义 |
| --- | --- | --- |
| WAITING | waiting queue | 尚未开始 prompt 计算，或资源暂时不足 |
| PREFILLING | running 集合或本轮计划 | prompt 尚有未处理部分 |
| DECODING | running 集合 | 上下文已可用于生成，等待处理最新的待处理 token |
| PREEMPTED_RECOMPUTE | waiting queue | 活动 KV 引用已释放，恢复时需要重新计算缺失部分 |
| SWAPPED | swap queue，仅支持 swap 的实现需要 | KV 数据迁到其他存储，恢复时需要搬回 |
| FINISHED / ABORTED | 活动队列之外 | 请求完成或取消，等待统一清理资源 |

一个只实现 recompute 的 engine 不需要维护 SWAPPED 状态。如果实现 KV swap，还应区分正在搬出和正在搬入，避免普通调度误选尚未准备好的请求。

收到取消、超时或模型错误时，不要只把请求从队列中删除。若 GPU 仍在写它的 KV，要等到安全边界，再释放 block 和缓存引用。否则新请求可能拿到仍被旧执行访问的物理内存。

## 52.4 request 的最小状态

做一个能正确调度的最小模型，至少要把四类信息分开：输入历史、已经写入 KV 的进度、已经采样的输出、当前持有的物理 blocks。

| 字段 | 教学含义 |
| --- | --- |
| prompt_token_ids | 模板处理和 tokenizer 转换后的输入 token |
| output_token_ids | 已采样并确认的输出历史 |
| num_computed_tokens | prompt 与输出序列中，KV 已实际存在的连续前缀长度 |
| pending_decode_token | 已采样但尚未由下一次模型执行写入 KV 的输出 token |
| block_table | 请求的逻辑 token blocks 到物理 KV blocks 的映射 |
| prefix_lookup_done | 当前等待或恢复周期是否已经查过 prefix cache |
| streamed_output_count | 已发给客户端的输出数量，防止恢复时重复发送 |
| status、preempted_count | 生命周期状态和抢占历史 |

在这套教学口径下，num_computed_tokens 只因两类事件增长：查到并持有了有效的缓存前缀，或模型执行成功写入了相应位置。计划、预留 block、构造输入，都不会单独增加这个数。

一个新采样出来的输出 token 可以马上发给用户，但通常要等它作为下一轮模型输入时，才会写入自己的 KV。因此 output_token_ids 可能比 num_computed_tokens 所覆盖的输出历史多一个 pending_decode_token。不同框架的字段名和统计口径可能不同，读源码时要确认它代表“已计划”“已执行”还是“KV 可用”。

## 52.5 scheduler 每轮要做的事

把 scheduler 当成每轮的交通调度员：它查看当前路况，挑选这一轮能走的请求和 token 范围，再把明确的计划交给执行侧。

教学版可以按下面的顺序理解：

1. 接入新请求，并把已完成、已取消且能安全清理的请求移出活动集合。
2. 对新接入或刚恢复的请求做一次 prefix lookup，并取得命中 blocks 的活动引用。
3. 汇总本轮可用 token budget 与实际可分配的 KV blocks。
4. 从 running 请求和 waiting 请求中选择本轮工作，决定处理哪些位置。
5. 空间不足时调整计划、清理可回收资源，或按策略推迟和抢占请求。
6. 预留计划所需的 KV blocks，形成 BatchBuilder 能直接使用的 SchedulePlan。
7. 模型执行成功后，更新真实计算进度、采样结果、请求状态和客户端输出。

生产系统不一定有一个函数按这七步逐行执行。拆开这些职责的好处，是出现错位时能问清楚：是请求没有入队、选错了位置、资源没预留、batch 映射错误，还是执行成功后状态提交错了。

## 52.6 decode 优先还是 prefill 优先

正在生成的请求如果连续几轮拿不到模型执行，用户会感觉输出停顿；刚到达的请求如果一直等不到 prompt 计算，用户就会感觉首字延迟很长。两类延迟会争用同一轮的执行预算。

可以先把它看作两种待办工作：

- **decode 工作**：处理已有请求最新的待处理 token，推进输出。
- **prefill 工作**：处理新请求或恢复请求尚未进入模型的上下文 token。

偏向 decode，通常有利于已有请求的 token 间隔，但可能推迟新请求；偏向 prefill，有利于尽快开始新请求，却可能让已在 streaming 的请求停顿。等待时间、公平性、业务优先级和吞吐也会改变选择。

当前 vLLM 的 chunked prefill 文档给出一种偏向 pending decode、再用剩余 token budget 处理 prefill 的策略。它是特定 runtime 的设计和配置说明，不是所有引擎必须遵守的全局顺序。[vLLM Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization/)

工程上不要只问“哪种优先级更快”，还要先说清楚要保护哪项体验：新请求 TTFT、已有请求的 TPOT、队列公平性，还是单位时间完成请求数。最后用目标负载测量，而不是只凭策略名称下结论。

## 52.7 token budget 和 block budget

一次计划至少要过两道不同的检查：

| 预算 | 回答的问题 | 常见误判 |
| --- | --- | --- |
| token budget | 本轮最多处理多少输入 token positions？ | 认为算得少就一定能执行 |
| KV block budget | 对应的位置是否有足够的物理 blocks 存放 KV？ | 认为命中缓存就不占显存 |

例如，一个 decode 请求本轮只输入一个 token，但这个 token 位于新的逻辑 block 起点，仍可能需要申请一个物理 block。另一个请求命中了共享前缀，本轮少算了很多 token，但命中的 blocks 仍然占用 KV pool，并且要保持有效引用。

所以“本轮 token 数符合上限”和“KV 能分配成功”要分别判断。共享缓存减少的是重复计算，不会自动让已经驻留的 KV 从显存消失。

## 52.8 prefix cache lookup 的时机

新请求已完成模板处理、取得 token IDs 后，第一次进入调度准备时就可以查找兼容的前缀：

接收请求 → 取得 token IDs → 查找最长可复用前缀 → 将命中 blocks 关联到请求 → 从第一个未命中位置继续安排计算

把缓存块关联给请求时，必须同步取得活动引用。只拿到 block ID、却没有保护它不被回收，会出现“查找时有效，构造 batch 时已被复用”的竞态。

同一个仍在等待、block table 未释放的请求，不应每轮重新 lookup 并重复增加引用。若请求被 recompute 抢占，活动 KV 引用已经释放，恢复时可重新查找，因为这段时间缓存可能有变化。若请求采用 swap，则按 swap 状态恢复，不能当作没有 KV 的全新请求处理。

全 prompt cache hit 还要检查模型所需的 logits 路径：后端可能需要重新执行最后一个输入位置，或按 block 对齐规则留下部分 token。这一边界与具体实现有关，详见上一章的 cache 处理说明和目标 runtime 文档。

## 52.9 prefill chunk 怎么选

长 prompt 不一定要在一轮内全部处理。Scheduler 可以从第一个尚未计算的位置开始，只取一段放进本轮计划。

假设请求 A 的 prompt 有 10 个 token，前 8 个已由 prefix cache 提供，本轮只给它安排 1 个新 token。它的输入位置是 8；下一轮从 9 开始。不能因为本轮的 chunk 长度是 1，就把请求标记为 prompt 已全部完成。

chunk 的大小会影响多项体验：chunk 过大，可能让短请求和 decode 等待；chunk 过小，则同一个 prompt 会经过更多轮调度，并增加管理开销。具体大小要和 token budget、模型执行效率及负载一起测。

被 recompute 的请求还要把已生成输出纳入逻辑上下文。恢复时从有效缓存前缀或位置 0 继续补算，而不是只重算原始 prompt、漏掉之前采样的输出。

## 52.10 running 请求何时 decode

用一条请求追踪“输入”和“输出”就能看清 decode 边界：

1. 模型成功处理 prompt 的 10 个 token 后，KV 覆盖位置 0 到 9，已计算长度为 10。
2. 采样器根据最后位置的 logits 选出第一个输出 Y0。它可以马上发送给客户端，但已计算长度仍是 10。
3. Y0 成为待处理 decode token。下一轮模型把它作为位置 10 的输入。
4. 这次 forward 成功后，KV 才覆盖位置 10，已计算长度变成 11；新的 logits 再用于采样 Y1。
5. 若 Y0 已触发停止条件，请求可以直接完成和释放资源，不必为了让计数对齐再多跑一次模型。

这条规则帮助排除常见的 off-by-one 错误：**采样输出时更新输出历史，模型成功处理输入时更新已计算 KV 进度。** 某些后端采用不同计数方式，但状态记录必须表达出这两件事的区别。

## 52.11 KV block 分配的统一入口

让一个明确的 KV 管理组件负责“逻辑位置需要哪些物理 blocks、哪些能复用、哪些要新分配、哪些可以释放”。Scheduler 提交本轮的 token 范围，BlockManager 返回资源是否准备成功以及更新后的映射。

分配时会遇到三种位置：

- 请求已有的私有 block，可以继续按该请求的逻辑位置读写。
- prefix cache 命中的共享 block，引用关系要保护好，写入行为要符合共享约定。
- 尚未映射的逻辑位置，需要从 pool 申请新的物理 block。

reserve 接口应该能清楚表达“整个计划成功”或“没有成功”，或者返回足够精确的部分结果供 scheduler 重排。如果只分配了一半，却让 BatchBuilder 以为全部准备好了，错误就会在更后面表现为位置映射、attention 或显存访问问题。

因此 BatchBuilder 和 OutputProcessor 不应各自私下申请 blocks。所有组件使用一致的分配和释放入口，才能从日志中还原引用计数与物理块的生命周期。

## 52.12 memory pressure 处理顺序

当显存紧张时，可以把下面顺序作为教学排查路径：

1. 看本轮 prefill chunk 是否过大，是否能缩小或延后部分 waiting 请求。
2. 清理已完成请求的活动引用，并确认设备执行已到安全边界。
3. 回收没有活动请求引用、且允许淘汰的 prefix-cache blocks。
4. 仍不足时，按本系统策略选择 running 请求进行 preemption。
5. 如果没有合适 victim 或仍无法满足请求，就继续排队、施加 backpressure，或按服务契约拒绝。

这是一种帮助理解的顺序，不代表所有 runtime 的固定实现。当前 vLLM 文档讲述的是其调度器在 KV 分配不足时的抢占行为，内部回收和调度步骤会随版本变化。[vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/)

每一步之后都要重新看实际可用 blocks。缓存 entry 被删除，不一定马上释放物理块；如果还有活动请求引用，block 仍然在用。GPU 异步执行还没结束时，已从主机侧移除请求也不等于设备侧可以立即复用它的内存。

## 52.13 schedule plan 的数据结构

SchedulePlan 是 scheduler 与执行准备阶段之间的清单。它至少要回答：本轮选中了哪些请求、各自处理什么位置、要消耗多少 token、依赖哪些 block，以及计划依据哪个状态版本生成。

| 计划字段 | 用途 |
| --- | --- |
| request_id、request_epoch | 确认请求身份，避免旧计划作用到已变化的请求 |
| work_type | 标记教学上的 prefill chunk 或 decode input |
| start_position、token_ids | 指定本轮输入内容及其逻辑起点 |
| token_count | 统计本轮实际安排的输入量 |
| block_reservation | 记录需要的 block 和预留结果 |
| priority_or_reason | 说明选择原因，便于复盘调度决策 |
| plan_id | 将调度日志、模型执行和结果提交关联起来 |

这里的 epoch 和 plan_id 是教学上建议携带的防错信息，不要求某个具体框架使用相同字段。关键是 BatchBuilder 能拿到一个完整、稳定、可追踪的计划，而不是重新猜 scheduler 的意图。

## 52.14 BatchBuilder 做什么

BatchBuilder 把计划翻译成模型执行需要的输入。它根据 request 的 token IDs 和逻辑位置，整理 batch input、position IDs、attention metadata、block table 与 slot mapping。

比如计划说“请求 A 处理位置 8 和 9”，Builder 就要确认这两个逻辑位置各自对应哪个物理 block 和 block 内槽位。请求在 batch 中排第几个，不应该改变它在上下文中的绝对位置。

Builder 不应该重新进行 prefix lookup、临时抢占请求或修改已计算进度。若发现计划引用的 block 已失效，应该让本轮构造失败并反馈给上游处理，而不是带着不完整映射继续执行。

## 52.15 OutputProcessor 做什么

OutputProcessor 接收模型执行结果，并把它变成请求状态更新。模型 forward 成功后，它可以提交本轮真实处理的位置、取得 logits、按请求采样、检查停止条件、发送新输出并安排资源清理。

更新顺序要保留清楚的事实：

- forward 成功处理的输入位置，才推进 KV 已计算长度。
- sampler 选出的 token，加入输出历史并成为新的 pending token。
- 停止条件满足时，不再把待处理 token 当成必须执行的工作。
- 抢占、取消和异常路径按各自状态清理，不重复发送已发出的输出。

如果 forward 失败，OutputProcessor 不能假装整批请求都成功；如果采样成功但网络发送失败，也要区分模型状态已推进和客户端确认状态。真实系统通常有更完整的流式协议，本章只强调各状态不能混成一个计数。

## 52.16 一个完整 schedule 伪代码

下面的伪代码强调提交边界，不规定线程、协程或设备调用方式。注释里的“成功”指执行结果已确认可用，而不是只收到异步提交的返回值。

~~~python
def engine_iteration():
    cleanup_requests_at_safe_boundary()
    admit_new_requests()

    for request in requests_needing_initial_lookup_or_restore:
        lookup_prefix_and_acquire_refs(request)

    plan = scheduler.choose_work(
        running_requests=running,
        waiting_requests=waiting,
        token_budget=current_token_budget,
        block_budget=block_manager.available_capacity(),
    )

    reservation = block_manager.reserve(plan)
    if not reservation.success:
        plan = scheduler.reduce_or_delay_work(plan)
        reservation = block_manager.reserve(plan)
        if not reservation.success:
            scheduler.apply_backpressure_or_preemption()
            return

    batch = batch_builder.build(plan, reservation)

    try:
        result = model_runner.forward(batch)
        wait_until_result_and_kv_writes_are_safe_to_commit(result)
    except ExecutionError:
        wait_until_device_access_is_safe_to_release()
        block_manager.rollback_unwritten_reservations(reservation)
        reconcile_requests_after_failed_iteration(plan)
        return

    for item in plan.items:
        commit_computed_positions(item.request, item.token_count)
        sampled = output_processor.sample_if_ready(item, result)
        if sampled is not None:
            append_and_stream_output(item.request, sampled)
            item.request.pending_decode_token = sampled

    finish_requests_and_release_refs_at_safe_boundary()
~~~

实际实现需要更精细地处理部分 batch 成功、异步错误、取消、并发请求变化和 sampling 状态。伪代码的核心约束是：资源预留、计划、模型执行和进度提交各有边界；不能把计划中的工作提前记为完成。

## 52.17 commit plan 为什么重要

Scheduler 选出计划后，执行侧需要知道这个计划是否仍有效。若 BatchBuilder 已按计划读取 block table，scheduler 又把对应 block 释放或改派给另一个请求，就会出现两个组件对同一物理资源认知不同。

教学流程中可以把“计划提交”理解为：为计划绑定请求状态版本，预留所需 blocks，并保证后续构造和执行期间不会被不相关的调度动作随意改写。计划提交不等于 token 已计算完成。

真正的计算进度要等 forward 成功并确认 KV 写入后再提交。如果本轮只成功了一部分，按可确认的实际范围更新，或者将受影响请求恢复到安全状态；不要为了简单而把整轮 token_count 一次性加到所有请求上。

## 52.18 失败要能回滚

回滚首先要知道失败发生在哪个阶段：

| 失败位置 | 通常可以确认什么 | 处理重点 |
| --- | --- | --- |
| block reservation 之前 | 没有本轮新增预留 | 调整计划或等待 |
| reservation 过程中 | 可能只有部分资源已预留 | 释放本轮未使用的 reservation，并核对引用 |
| BatchBuilder 构造期间 | 模型还未必执行 | 丢弃不完整 batch，恢复未提交的计划状态 |
| GPU forward 期间 | 设备可能仍在访问 KV | 等安全边界后再释放，检查部分写入 |
| OutputProcessor 期间 | 模型可能已完成，输出状态可能只提交一部分 | 区分 KV 进度、采样结果、客户端发送记录 |

不能假定主机端收到异常就代表 GPU 已停止读写。具体同步方式、事件依赖和 deferred-free 行为要查目标执行后端。若请求在一轮中途取消，也要防止迟到的异步结果把它重新标记成 running。

排障时给 plan、request epoch 和执行轮次加关联 ID，才能回答“这次失败的写入属于哪个计划、是否被提交、关联的 blocks 后来是否又被复用”。

## 52.19 状态不变量

下面这些不变量适合做代码审查和调试检查：

1. num_computed_tokens 不超过 prompt 与已采样输出序列的有效长度。
2. 该计数覆盖的位置必须有有效 KV，或由仍有效的 prefix-cache block 提供。
3. pending_decode_token 已进入输出历史，但在它被模型处理前，不计入已计算 KV 长度。
4. 一个请求的 block table 不能指向已释放并被其他请求复用的物理 block。
5. 计划预留的 blocks、batch slot mapping 和模型实际写入位置必须对应同一批逻辑 token positions。
6. 已完成或已取消请求不得在异步执行安全边界之前释放仍被设备访问的资源。
7. 恢复后不能重复发送已对外确认的输出，也不能跳过尚未写入 KV 的输入。

这些检查不只适用于单测。线上结构化日志和低频断言也能帮助区分队列问题、位置问题和 block 生命周期问题。

## 52.20 可观测性：每轮调度日志

每个 plan 关联一条可检索的调度记录，至少包括：

- plan_id、iteration_id、请求 ID 与请求状态版本。
- 各请求本轮工作类型、逻辑起点、token 数和选择原因。
- token budget 的上限与使用量。
- 新申请、缓存命中、回收、释放和保留的 KV block 数。
- prefix 命中位置、preemption 原因、victim 和恢复方式。
- batch 构造结果、forward 结果、提交位置和失败阶段。
- 本轮前后的 waiting/running 数量及关键队列等待时间。

生产日志要控制采样率、字段脱敏和日志体量。通常记录 token 数量、哈希或阶段信息就够了，不应为了定位调度问题把用户 prompt 明文写入普通日志。

## 52.21 指标分层

把指标按“用户感受、请求队列、调度决策、KV 资源、模型执行”分层看，才能从结果找到原因：

| 层次 | 可观察指标例子 | 能帮助回答的问题 |
| --- | --- | --- |
| 用户体验 | TTFT、TPOT、端到端延迟的 p50/p95/p99 | 用户何时看到首 token，后续输出是否停顿 |
| 请求队列 | waiting 数、排队时间、完成数、拒绝数 | 请求是否进得来、是否长期饥饿 |
| 调度 | 每轮输入 token、decode/prefill 构成、chunk 大小、抢占数 | 预算和策略实际怎样分配 |
| KV 资源 | 活动 blocks、缓存保留 blocks、可用 blocks、分配失败 | 空间花在哪里，容量何时不足 |
| 执行 | batch 形状、forward 时间、失败和重试 | 算力执行是否跟得上计划 |

字段名和直方图定义依 runtime 而异。TTFT 或 TPOT 单独变差时，先关联队列等待、调度日志、block 压力和执行时间，再判断是请求 admission、prefill、decode 还是模型本身的问题。QPS 和 cache hit ratio 都不能单独说明用户体验变好。

## 52.22 压测场景一：稳定短请求

先用长度和到达速率较稳定的短请求建立 baseline。观察请求能否持续进入和完成，队列是否逐渐堆积，输出延迟是否随并发增加而变化。

这时重点关注队列等待、TTFT/TPOT、每轮 token 使用量、活动 blocks 和抢占次数。prefix hit 接近零可能是合理的，因为测试没有设计共享前缀；不要为了追求高 hit ratio 改变 baseline 的意义。

如果请求量稳定但 waiting 持续增加，先核对接入速率、完成速率、调度饥饿和模型执行时间。不要仅凭“GPU 利用率高”断言系统已达到合理吞吐。

## 52.23 压测场景二：共享 system prompt

让多条请求拥有完全一致的 system prompt，后面接不同的问题。对比缓存开启前后的重复计算量和延迟，同时观察 cache block 引用是否随并发正确增加、请求结束后是否正确释放。

若 cache hit 上升但 TTFT 没有改善，按链路逐项查：

1. 经过模板和 tokenizer 后，前缀是否真的相同。
2. 本轮是否命中了可复用的 block，而不是只匹配到不可复用的尾部。
3. 命中 blocks 是否被加入该请求的有效 block table。
4. scheduler 是否从正确的未命中位置继续 prefill。
5. 模型执行时间或排队时间是否已成为更大的部分。

命中率是中间信号，不是最终收益。并发、前缀长度、缓存保留策略和后缀长度都可能改变实际效果。

## 52.24 压测场景三：长上下文混合短请求

把长 prompt 与短请求混合到同一负载，观察长请求是否长期占据 token budget，短请求是否还能及时启动，以及已在生成的请求是否出现明显 token 间隔。

用调度日志确认 chunked prefill 是否按计划工作、等待请求是否获得服务、每轮计划是否符合 token 和 block 两种容量。再对照 TTFT、TPOT 与队列时间，判断当前偏向策略保护了哪类请求。

如果短请求延迟升高，可能是长 prompt chunk 太大、请求优先级或队列策略造成；如果已有请求输出变慢，可能是 prefill 占用过多、batch 变大或执行时间变长。需要按目标服务的延迟目标调参并重测。

## 52.25 压测场景四：故意打爆 KV

逐步增加并发、上下文长度或生成长度，让 KV pool 接近容量上限。目的不是追求一次成功，而是观察系统是否按设计退让，并保持状态一致。

检查 allocation failure、cache eviction、preemption、waiting 增长、拒绝数和恢复耗时。出现抢占时，确认请求恢复后没有漏算 prompt/output、重复发 token 或重复占用 blocks。发生执行异常时，确认 GPU 安全边界和 reservation 回滚都留下可追踪记录。

不同 runtime 可能采取不同的回收和抢占顺序。压测结果应说明测试配置、runtime 版本、硬件和 workload，不能只报告一个抢占次数或 cache hit ratio。

## 52.26 常见 bug

| Bug | 表现 | 检查方法 |
| --- | --- | --- |
| 每轮对同一请求重复 prefix lookup | block 引用持续增加或 cache 被错误钉住 | 记录 lookup 周期及引用增减 |
| 采样后立即增加已计算 KV 长度 | 恢复时跳过待处理 token，positions 错一位 | 分开记录 sampled 与 forward-computed |
| chunk 结束位置计算错误 | 重复计算或漏掉 prompt token | 打印每轮逻辑 start、end 和 token IDs 数量 |
| 只看 token budget、不看 block 容量 | batch 选中后分配失败 | 计划前后分别记录两种预算 |
| 抢占后只保留 prompt，不保留输出历史 | 恢复后的回答不连续 | 用生成到一半的请求触发抢占并检查输出序列 |
| 异步执行尚未安全结束就复用 block | 偶发错误、KV 内容串扰 | 关联 GPU 完成事件与物理 block 生命周期 |
| 前缀 hit 数增加但请求没少算 | 延迟无改善或位置错位 | 对比 lookup 位置、block table 和实际输入范围 |
| 失败路径仍提交整轮进度 | 计数超过实际有效 KV | 在构造、forward、提交阶段分别注入故障验证 |

## 52.27 面试高频问题

**问：你会怎样解释一个把调度、KV cache、prefix cache 和 preemption 串起来的 serving loop？**

回答时沿着同一条请求路径说，不要只报组件名：

1. 请求取得 token IDs 后进入队列，在合适的生命周期边界查一次 prefix cache，并保留命中 blocks 的有效引用。
2. Scheduler 根据请求实际计算进度和策略选择本轮输入，同时检查 token budget 与 KV block 容量。
3. BatchBuilder 把逻辑 token 位置映射到模型输入、位置编码和物理 KV slots。
4. ModelRunner 成功执行后，才推进已写入 KV 的位置；采样得到的输出另记为待处理 token。
5. 资源不足时先按目标 runtime 的规则调整计划、回收可用资源或抢占请求；恢复时补算缺失上下文，并避免重复发送输出。
6. 用 TTFT、TPOT、队列等待、KV blocks、cache 命中和抢占日志验证策略结果。

面试官继续追问时，主动说明状态口径、失败回滚和目标 runtime 版本。这样能证明你理解了数据怎样流过系统，而不是只记住几个模块名称。

## 52.28 标准回答模板

可以用下面这段作为一分钟回答的骨架，再按面试官关注点展开：

> 我会先把一次调度迭代里的状态口径定清楚：请求输入有哪些 token，哪些位置已经成功写入 KV，哪些输出已经采样，以及是否有尚未写入 KV 的 pending token。新请求在进入计算时查一次兼容的 prefix cache，命中块要取得有效引用。随后 scheduler 同时考虑本轮 token budget 和可用 KV blocks，选出一组输入范围；BatchBuilder 再把这些逻辑位置映射成模型输入和 KV slots。模型执行成功后才提交计算进度，采样 token 则单独进入输出历史和下一轮待处理状态。容量不足时依据目标 runtime 调整 chunk、等待或抢占，并在恢复时重建缺失 KV。最后我会结合首 token 延迟、后续 token 延迟、队列等待、block 占用和抢占日志做负载测试。具体策略要看框架和版本，不能把某一个 scheduler 的顺序说成通用标准。

## 52.29 小练习

1. **手工走一轮计划**：block size 取 4。请求 A 的 10-token prompt 命中前 8 个 token；请求 B 已计算到位置 11，正等待处理位置 12 的 pending token；请求 C 有 7-token prompt 且没有缓存命中。本轮 token budget 为 4。安排 B 一个 token、A 两个 token、C 一个 token。写出三条请求本轮的输入位置、各自还需要的物理 blocks，以及 forward 成功后哪些计数改变。
2. **故障定位**：把练习 1 中 B 新 block 的 reservation 改成失败。说明哪些请求可以保留在原状态，哪些计划需要重选，什么情况下可以回收已申请的 blocks。
3. **抢占恢复**：让 A 在生成两个输出后被 recompute 抢占。列出保留的 prompt/output 历史、释放的活动资源、恢复时可能复用的前缀，以及哪些输出不能再次发送。
4. **策略讨论**：设计一个“长 prompt 与短请求混合”的负载。说明你要优先保护哪项延迟、会观测哪些指标，并写出什么结果会让你调整 prefill chunk 或队列策略。
5. **实现检查**：为 token 计划、forward 成功、采样输出、客户端发送各加一条结构化事件。设计一个能发现 off-by-one 的日志查询或断言。

## 52.30 本章总结

把这些模块串起来，关键是让所有组件共享同一套状态事实：

- Scheduler 决定“本轮准备处理什么”。
- BlockManager 保证“这些位置有可用且受保护的 KV blocks”。
- BatchBuilder 保证“逻辑位置映射到正确的模型输入和物理槽位”。
- ModelRunner 确认“哪些输入真正执行并写入 KV”。
- OutputProcessor 区分“已经计算的 KV”和“新采样、等待下一轮处理的输出”。
- Preemption 和恢复保证“请求暂停后能从正确位置继续，资源可安全复用”。

读到生产系统时，先查版本和字段口径，再沿一条请求检查队列、位置、block table、引用关系、执行结果和客户端输出。这样你就能从“调度器大概做什么”走到“为什么这个请求重复计算、延迟变高或恢复错位”的工程排查。

## 52.31 研究证据记录

- 本章的来源版本、证据边界和未验证事项见[研究记录](../../research/book-24-llm-inference-engine/book24-scheduler-kv-prefix-preemption-evidence-2026-12-09.md)。

## 本章面试题

**Q1：调度、KV cache、prefix cache 和 preemption 为什么必须串起来设计？**
回答要点：它们共享请求/KV/块/显存/队列/状态：调度决定批/KV 需求/优先级/抢占；KV 管理块/分配/释放/共享；prefix 共享/引用/COW/失效/容量；抢占丢/换出/恢复 KV/前缀/状态；接口/一致/生命周期/失败/指标/安全相互影响，单点改会冲突。

**Q2：一个请求在这些模块间的完整生命周期是什么？**
回答要点：入口/排队→调度/准入→prefix 查找/共享/块分配→prefill/KV 写入/缓存→decode/批/追加 KV/可能 prefix 分支→KV 不足/抢占/换出/重算/恢复→完成/取消/失败→释放块/引用/前缀缓存状态/会话/指标；每步状态/资源/所有者/一致/失败/观测。

**Q3：各模块之间的状态/所有权/接口怎样定义？**
回答要点：请求 ID/状态/阶段/位置/长度/prefix/块表/块引用/剩余/预算/采样/停止/优先级/租户；调度器/块管理器/前缀树/执行器/worker 的决策/申请/分配/释放/通知/回滚/错误/事件；同步/异步/锁/版本/一致/幂等；不要共享可变状态无边界/锁/泄漏。

**Q4：Prefix cache 与 block manager 的块共享/引用/释放怎样一致？**
回答要点：前缀树/块 hash/引用计数/COW/共享只读/写复制/块表映射/请求引用；释放请求减引用不立即回收被共享块；抢占/取消/驱逐/淘汰不能删在用/有引用块；版本/模型/位置/精度/权限/租户/失效；竞态/双释/泄漏/悬空/安全测试。

**Q5：调度器如何根据 KV/prefix/抢占状态做决策？**
回答要点：可用块/空闲/共享/水位/前缀命中/可释放/可重算/可换出/抢占成本/长/优先级/租户/预算/截止/SLO；调度准入/批/顺序/抢占/换出/预取/降级；不同策略/阈值/权重/回滚/监控/压测/公平/饥饿；不能只看 GPU 利用率。

**Q6：怎样避免模块耦合导致的死锁/竞态/泄漏？**
回答要点：锁顺序/async/队列/租约/超时/重试/幂等/事务/所有权/GC/引用/回滚/取消；共享块/KV/树/调度/worker 状态机；压力/并发/取消/异常/故障注入/内存/内存泄漏检测；日志/trace/审计/版本/配置/回滚；避免全局大锁/嵌入回调/阻塞等待。

**Q7：Chunked Prefill/continuous batching/prefix/KV/抢占组合有哪些坑？**
回答要点：chunk 与 prefix/位置/块/部分 KV/取消/恢复；continuous 批变化/完成/新入/KV 释放；前缀共享/COW/驱逐/抢占；抢占重算/swap 前缀/块恢复；优先级/公平/尾延迟/吞吐/显存/内核/版本；交互测试/消融/指标/边界。

**Q8：这些组合在 PD/多机/多模型下怎样扩展？**
回答要点：P/D 侧块/KV/prefix/调度/抢占/传输/路由/共享/一致/故障；多副本/路由/缓存/会话/前缀跨图；模型/版本/租户/权限/隔离；本地/远程/分层 KV；事件/状态/指标/trace 跨服务；不能假设单机模块直接拆开/无网络/无版本。

**Q9：怎样评估/调参这个组合系统？**
回答要点：固定模型/负载/长度/前缀/并发/SLO/硬件，测吞吐/TTFT/TPOT/尾/显存/KV/命中/共享/抢占/重算/swap/失败/取消/公平/成本；消融各模块/开关/块/阈值/策略/批；压力/长跑/故障/安全/回滚；记录版本/指标/脚本/可复现/边界。

**Q10：面试中怎样讲清四模块协同？**
回答要点：画请求/状态/资源/决策流；沿一个长请求+前缀共享+KV 不足+抢占+恢复+完成示例走查，标模块/接口/数据/资源/失败/指标；讲 trade-off/组合坑/测试/扩容；不孤立讲某个模块/不背类名，体现系统边界/所有权/一致性。
