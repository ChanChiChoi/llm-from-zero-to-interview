# 第 48 章：从 naive scheduler 升级到 continuous batching

上一章画出了最小推理框架的模块边界。本章开始动手升级其中的 Scheduler。

先看一个线上常见的画面：请求 A 正在生成长回答，B 和 C 刚完成短回答，D 又排进来了。固定批处理会让 B、C 的位置空着，D 还要等 A 完成。Continuous batching 让 Scheduler 在一次模型计算结束后重新检查队列，移除已完成请求，并决定哪些新请求可以加入下一轮。

它解决的是“什么时候重新组成 batch”，不是一个保证吞吐提升的开关。每轮优先照顾谁、Prefill 和 Decode 能不能混在一起、多少请求同时运行，都还要按目标和资源作选择。

## 48.0 本讲范围与资料

本章把一个单机、单模型、同步 EngineLoop 中的简单 Scheduler，升级为 iteration-level 的 continuous batching。重点是 waiting/running 状态、每轮执行计划、token budget、KV 可用空间、请求加入和退出，以及如何用日志和压测观察结果。

Iteration-level scheduling 的公开系统动机可以追溯到 Orca：engine 每执行一轮后，调度器就能重新观察请求，而不是等整批请求全部结束。当前 serving runtime 的具体策略并不统一。以 vLLM 当前文档为例，Chunked Prefill 的启用条件会影响调度顺序和可调参数；默认值也随版本变化。因此，本章的 decode-first 是一个教学策略，不是所有系统的固定默认值。

本章不实现多 worker、异步 HTTP、生产级公平性、抢占恢复或多模态调度。示例里的 token 预算和队列结构用于帮助理解，不构成可直接部署的生产配置。

## 48.1 本章目标

读完本章，你应该能：

1. 说清固定 request batch 和 iteration-level 调度的区别。
2. 用具体请求解释短请求完成后怎样释放位置，新请求怎样加入。
3. 说明为什么调度只能在模型执行的边界重新组成 batch。
4. 说明 Prefill 和 Decode 混合调度需要哪些状态和输入准备。
5. 解释 token budget、最大运行请求数和 KV 容量分别限制什么。
6. 比较 decode-first、prefill-first 和有界 Prefill 的取舍。
7. 写出教学版 Scheduler 的执行顺序和异常处理规则。
8. 设计能区分 TTFT、TPOT、吞吐和排队时间的对照实验。

## 48.2 naive scheduler 长什么样

教学项目中的 naive scheduler 常把一组请求固定成一个 batch，然后让这一组请求持续生成，直到所有请求都结束：

    收集一组请求
      -> 一起做 Prefill
      -> 反复一起做 Decode
      -> 整组结束
      -> 再处理下一组

这适合帮助理解模型怎样批量计算，也常用于离线任务。它的问题出现在请求持续到达、输出长度不同的在线场景。

假设 A、B、C 被放进同一组。B 生成 20 个 token 后已经完成，C 生成 30 个 token 后完成，A 还要生成很久。如果实现要求整批一起结束才返回，那么 B 和 C 的计算位置不能马上给新请求使用，后到的 D 也可能继续等待。

要准确描述问题，应该说“固定整组生命周期的简单实现会这样”，不要把所有批处理都说成固定不变。各个 serving runtime 的队列和完成语义需要按版本核对。

## 48.3 一个直观例子

看一组不同输出长度的请求：

| 请求 | 输入长度 | 输出长度 |
|---|---:|---:|
| A | 128 token | 200 token |
| B | 128 token | 20 token |
| C | 128 token | 30 token |

如果 A、B、C 的 batch 在整组完成前不能变化，B 和 C 完成后，它们原来的位置就空着。若 D 在这时到达，固定批实现可能还要等 A 完成才能接收 D。

Continuous batching 的差别是，B 完成后不必等 A 一起结束。下一次模型执行前，Scheduler 可以移除 B，再从 waiting 队列选择 D 或其他合适的请求。

    第 1 轮：A、B、C 处理输入
    第 2 轮：A、B、C 继续生成
    ...
    第 20 轮：B 完成
    第 21 轮：A、C 继续，D 可能加入
    第 30 轮：C 完成
    后续轮次：A 与新接纳的请求继续执行

这个例子说明了位置可以复用，但不保证 D 一定马上加入。Scheduler 还要检查 token 预算、运行请求上限、KV 容量和当前策略。

## 48.4 continuous batching 的核心思想

核心是把调度机会放到每次模型迭代的边界：

    本轮 forward 完成
      -> 收集本轮输出
      -> 更新完成请求和资源状态
      -> 重新查看 waiting/running
      -> 组成下一轮 batch

因此，batch 是“这一轮模型计算所需的请求集合”，不必是一直不变的一组请求。请求可以在合适的轮次加入，完成后也可以离开。

注意，连续调度不表示 GPU 正在执行 forward 时随时改变 batch。同步教学版要等本轮执行结束，才能安全地更新输入。异步调度和多个 worker 会增加额外的同步问题，本章暂不展开。

## 48.5 continuous batching 不等于无限插队

有新请求到达，不代表它可以立刻打断正在执行的 GPU 计算。对于本章的同步 EngineLoop，新请求要等到当前 forward 完成后，才会参加下一轮调度。

即使到了轮次边界，也不一定接纳它。Scheduler 要检查：

- 当前运行请求数是否已达到上限。
- 本轮 token budget 是否还够。
- KVCacheManager 是否能为所需 token 提供空间。
- 当前策略是否允许该请求先进入。
- 是否有请求已经取消、失败或完成，尚待清理。

Continuous batching 提供的是重新选择的机会；公平性、优先级、接纳策略和资源容量仍然需要单独设计。

## 48.6 第一步：定义调度输入和输出

先规定 Scheduler 的输入和输出，避免 Scheduler 同时负责队列、GPU tensor 和模型调用。

Scheduler 需要查看：

| 输入 | 用途 |
|---|---|
| waiting 请求 | 还没有进入执行阶段的请求 |
| running 请求 | 已经接纳、等待继续 Prefill 或 Decode 的请求 |
| 请求进度 | Prefill 到哪里、已经生成多少 token |
| token budget | 本轮可安排的 token 数上限 |
| 运行请求上限 | 防止同时运行的请求无限增加 |
| KV 可用量 | 判断本轮请求能否安全执行 |
| 调度策略 | 决定不同阶段的请求先后顺序 |

Scheduler 输出一个逻辑执行计划，例如：

    A：Decode 一个 token
    B：Prefill 输入的下一段
    C：本轮不调度，继续等待

这个计划描述“谁做什么”，不应该直接包含所有模型 tensor。BatchBuilder 再根据计划准备 token、位置、KV 映射和 attention metadata。

## 48.7 Request 需要增加哪些字段

要在不同轮次继续同一个请求，Scheduler 必须知道请求进度。教学版可以使用这些字段：

| 字段 | 解决的问题 |
|---|---|
| prompt_tokens | 原始输入包含哪些 token |
| output_tokens | 到现在为止已经生成什么 |
| computed_prompt_tokens | Prefill 已处理到哪里 |
| max_new_tokens | 请求最多生成多少 token |
| status | 等待、Prefill、Decode、完成、取消或失败 |
| arrival_time | 请求什么时候到达 |
| first_token_time | 第一个 token 什么时候产生 |
| last_step_time | 最近一次执行发生在什么时候 |

如果支持分页 KV，还会记录请求的 KV block 映射；如果支持 prefix cache，还要知道已有多少 token 的 KV 可以复用。这些字段可随章节演进增加，不必第一天把所有优化都塞进 Request。

## 48.8 最小 continuous batching 状态机

先用几个容易观察的状态表示一次请求：

    WAITING
      -> RUNNING_PREFILL
      -> RUNNING_DECODE
      -> FINISHED

此外还要处理：

    WAITING / RUNNING_PREFILL / RUNNING_DECODE
      -> ABORTED
      -> ERROR

状态转移要配合队列和资源变化：

| 事件 | 请求状态变化 | 资源变化 |
|---|---|---|
| 请求被接纳 | WAITING -> RUNNING_PREFILL | 按策略分配 KV |
| 输入处理完 | RUNNING_PREFILL -> RUNNING_DECODE | 保留 prompt KV |
| 生成结束 | RUNNING_DECODE -> FINISHED | 释放运行名额和 KV |
| 客户端取消 | 运行状态 -> ABORTED | 停止后续调度并清理 |
| 推理异常 | 运行状态 -> ERROR | 记录错误并释放资源 |

如果开启 Chunked Prefill，RUNNING_PREFILL 可能持续多轮。每轮只处理一段输入；只有最后一段处理完成后，才从 prompt logits 采样首个输出 token。

## 48.9 token budget 的作用

token budget 给一轮工作设置上限。例如这一轮预算是 2048 个 token，Scheduler 可以安排若干 Decode token，再把剩余预算留给 Prefill。

它帮助限制本轮工作量，但不是 FLOPs 的精确计量。一个 Prefill token 和一个 Decode token 的计算形态并不完全相同，不同模型和硬件上的耗时也不同。Serving runtime 通常还会有运行序列数、KV 空间等其他限制。

可以先把它理解为一个调度“额度”：

- 太多 Prefill 可能让长输入占用一轮太久。
- 太多 Decode 请求可能让 batch 变大，单轮延迟变长。
- 额度太小可能让长输入被拆成更多轮。
- 额度太大也不代表吞吐一定更高，具体要测。

参数名和预算计算方式随框架而异，不要把某个项目的数值复制成普遍建议。

## 48.10 decode-first 策略

Decode-first 是一种可选策略：先安排已经进入生成阶段的请求，再用剩余预算处理 Prefill。

它的直观目标是避免已开始输出的请求长时间拿不到下一个 token。由于流式用户能直接感受到 token 间隔，Decode 的等待时间需要认真观察。

一个简化流程是：

    先为可运行的 Decode 请求各安排一个 token
    再为已经接纳但尚未完成的 Prefill 请求安排一段输入
    最后在空间和预算允许时接纳 waiting 请求

这种顺序可能使 TPOT 更稳定，但也可能让新请求的 TTFT 变差。若 Decode 队列一直很大，waiting 请求可能等待过久，所以还要设置 Prefill 额度、最大运行请求数或公平性规则。

不要把 decode-first 说成 continuous batching 的定义。它只是一个调度政策。

## 48.11 prefill-first 策略的问题

Prefill-first 先让新请求处理输入，可能更快产生首 token。但长输入也可能拖慢已经在 Decode 的请求。

假设有很多请求正在流式生成，同时来了一个很长的输入。如果 Scheduler 把本轮的大部分预算都给长 Prefill，已有请求就可能出现明显的 token 间隔。

这不代表 Prefill-first 永远不好。没有 chunked prefill、工作负载偏短、服务更关注首 token 或离线批处理时，策略选择可能不同。真正要做的是确定业务指标和请求分布，再做对照实验。

## 48.12 bounded prefill

Bounded Prefill 是限制每轮能处理多少输入 token。长 prompt 因此可以分成多段，不必一次占满整个 batch。

假设一条输入有 3000 个 token，每轮最多给它安排 500 个，那么它需要多轮才能完成 Prefill。每一轮结束后，Scheduler 有机会重新安排 Decode 或其他请求。

这个方法可能让 Decode 等待更可控，但也可能增加长输入的首 token 延迟。它还要求 Request 保存 Prefill 进度，BatchBuilder 能构造片段位置，OutputProcessor 知道中间片段暂时不产生输出 token。

当前 vLLM 文档展示了 chunked prefill 和 token budget 的组合方式，但其默认策略和建议值都属于具体版本。初学者可以从概念和同一 workload 的对照实验入手，不必先背参数值。

## 48.13 admission control：不是所有 waiting 都能进来

如果每轮都把 waiting 请求接纳进 running，活动请求和 KV 占用可能不断增加。Admission control 决定哪些请求可以进入执行集合。

教学版可以先检查：

1. 运行请求数是否低于配置上限。
2. 请求当前阶段需要的 KV 空间是否可用。
3. 本轮还剩多少 token budget。
4. 等待队列是否超过系统设定的容量。

这里要分清两个问题：token budget 限制“一轮做多少工作”；运行请求上限限制“同时维持多少活动请求”；KV 容量限制“模型状态能否放得下”。满足其中一个，不代表另外两个也满足。

如果请求无法接纳，第一版可以让它留在 waiting 队列。生产系统还需要队列上限、超时、拒绝和优先级策略，这些不在本章实现范围内。

## 48.14 一个更完整的调度伪代码

下面是一个教学版的每轮调度顺序。它选用 decode-first，并把已有 Prefill 放在新请求之前，避免已经接纳的长输入一直拿不到执行机会。

    每一轮开始时：
      1. 处理已完成、取消或失败的请求，并归还资源。
      2. 从 running 集合选择可继续 Decode 的请求。
      3. 给这些请求安排本轮所需的 Decode token。
      4. 用剩余预算继续 running 中尚未完成的 Prefill。
      5. 如果预算和 KV 都允许，再从 waiting 接纳新请求。
      6. 输出 BatchPlan，交给 BatchBuilder。
      7. 本轮 forward 和输出处理完成后，进入下一轮。

每次接纳新请求时，先确认 KV 分配成功，再把它从 waiting 移到 running。这样可以避免“状态已经改为运行，但资源分配失败”的悬挂状态。

如果队首请求暂时不满足 KV 条件，教学版可以先保持 FIFO，让它继续等；若选择跳过它处理后面的请求，就要考虑公平性，避免大请求一直被小请求插队。两种行为都需要在日志里看得见。

这不是生产算法，也没有涵盖抢占、优先级、多 GPU 同步和异步执行。它的作用是让每一步的责任清楚、可以逐项验证。

## 48.15 调度顺序的权衡

不同顺序会把等待成本分配给不同请求。

| 策略 | 可能的好处 | 需要观察的风险 |
|---|---|---|
| Prefill-first | 新请求可能较早得到首 token | 长输入会拖慢正在 Decode 的请求 |
| Decode-first | 已开始输出的请求可能更平滑 | 新请求 TTFT 可能上升 |
| Decode 加固定 Prefill 额度 | 两阶段都能获得执行机会 | 额度不适合所有负载，需要调参 |
| 按优先级或 SLA 调度 | 能区别业务等级 | 公平性和实现复杂度上升 |

没有一行能在所有业务上胜出。在线聊天、离线批任务和延迟敏感的交互请求，目标可能不同。面试中应先说清服务目标，再说明选择的顺序和验证方式。

## 48.16 BatchBuilder 需要怎么变

固定 batch 可能所有请求都在做 Prefill，或所有请求都在做 Decode。Continuous batching 的 BatchPlan 可能混合不同工作：

    A：Decode 一个 token
    B：继续处理一段 prompt
    C：暂时不执行

BatchBuilder 需要按每个 ScheduleItem 准备输入 token、位置和 KV 写入信息，并标出本轮哪些请求会产生可采样的 logits。

有两个重要情况：

- Prefill 还没完成：只更新已经处理的输入进度，不把中间位置当作首个输出。
- Prefill 刚完成：从 prompt 最后位置取得 logits，采样第一个输出 token。
- Decode：根据请求当前输出继续算下一 token。

模型实际能否把不同阶段放进同一批执行，取决于 BatchBuilder、attention backend 和模型实现。不要仅凭 Scheduler 生成了混合计划，就推断 GPU 一定用同一个 kernel 完成所有工作。

## 48.17 OutputProcessor 需要怎么变

OutputProcessor 不能假设 batch 里的每个请求在每轮都会产生一个用户可见 token。

- Prefill 中间片段通常只推进输入处理进度。
- Prefill 完成后才采样首个输出 token。
- Decode 请求本轮可能产生新 token，也可能因为资源或策略没有进入本轮。
- Finished、Aborted 和 Error 请求都要有明确结束事件。

处理新 token 时，要更新该请求的输出和生成计数，再检查结束 token、最大输出长度和停止条件。请求结束后，Scheduler 不应再选中它，KVCacheManager 也应按自己的所有权规则释放资源。

日志中可以把“本轮被调度的请求”和“本轮实际产出 token 的请求”分开统计，否则很难定位 Prefill 中间片段或异常请求。

## 48.18 KV capacity 如何影响调度

Running 请求会持续持有 KV，因此 Scheduler 不能只按运行请求数量决定能否接纳。一个长 prompt、一个长输出上限和一个短输出请求的 KV 需求并不一样。

教学版常见两种选择：

| 方式 | 好处 | 代价 |
|---|---|---|
| 按最大上下文保守预留 | Decode 时更容易保证空间 | 可能为未实际生成的 token 占着显存 |
| Prefill 和 Decode 按需分配 | 通常更灵活地使用 KV | Decode 过程中可能遇到空间不足，需要暂停、拒绝或抢占 |

本章先采用简单边界：KV 空间不足时不接纳新请求，继续让它等待；不在这里实现抢占。真实系统如何分配和回收要看具体 KV manager 和 scheduler。第 49 至 52 章会进一步讨论分页 KV、前缀缓存和抢占的组合。

## 48.19 抢占和暂停：第一版可以先不做

KV 空间不足时，生产服务可能选择让某些请求暂停、释放 KV，之后再恢复；也可能拒绝新请求、等待空间或重新计算状态。每种方式都影响延迟和资源使用。

第一版先不做抢占，能减少状态复杂度。要提前说明它的限制：

- 新请求可能在 waiting 队列等待。
- 已运行请求如果不能继续追加 KV，需要有明确的失败或等待处理。
- 不能把“KV 不够”当成永远不会发生的异常。

后续第 51 章会单独比较 recompute 和 swap。现在只要保证 Scheduler 在接纳前检查容量，错误路径不会悄悄遗留运行请求和 KV。

## 48.20 scheduler debug log

每轮记录一行可读的调度日志，能快速定位等待来自哪里。建议至少包括：

| 字段 | 说明 |
|---|---|
| step_id | engine 正在执行第几轮 |
| waiting_count / running_count | 两组队列各有多少请求 |
| scheduled_prefill / scheduled_decode | 本轮分别选了哪些阶段 |
| prefill_tokens / decode_tokens | 本轮安排的工作量 |
| budget_remaining | 本轮预算剩多少 |
| kv_free | 当前可用 KV 空间 |
| finished / aborted / error | 本轮各类结束请求数量 |

一个教学示例：

    step=128 waiting=42 running=96 prefill=4 decode=92
    prefill_tokens=1024 decode_tokens=92 budget_left=932 kv_free_blocks=381 finished=3

这条日志不证明调度一定好，但能回答：是不是没有接纳新请求、是不是 Prefill 长期拿不到预算、KV 是否限制接纳、完成请求有没有及时离开。

不要把每条请求的完整 prompt 写进普通运行日志。调度日志只保留排查所需的 request ID、阶段和计数，并按项目的数据保护要求处理。

## 48.21 压测场景设计

用少量手工请求检查功能，再用可重复的请求集观察调度行为。至少覆盖：

| 请求组合 | 主要观察 |
|---|---|
| 短输入、短输出 | 基本接纳和完成是否正确 |
| 短输入、长输出 | Decode 请求多时，TPOT 和活动请求数怎样变化 |
| 长输入、短输出 | Prefill 是否拖慢其他 Decode，TTFT 如何变化 |
| 长短混合 | 短请求是否被长输入阻塞 |
| 突发到达 | waiting 队列和 KV 峰值如何变化 |
| 客户端取消 | 请求是否退出调度、KV 是否释放 |

对照 naive 与 continuous batching 时，保持模型、硬件、请求输入、输出上限和到达模式一致。先预热，再重复运行。每次记录 runtime commit、参数、输入输出 token 长度和并发度，不用不同配置的历史数字直接比较。

## 48.22 对比指标

至少记录这些指标：

| 指标 | 帮你判断什么 |
|---|---|
| 吞吐或 output tokens/s | 系统每秒完成多少生成工作 |
| QPS | 系统每秒完成多少请求 |
| TTFT | 请求进入后多久看到第一个 token |
| TPOT / ITL | 生成开始后，token 之间的等待情况 |
| p50、p95、p99 | 是否有一部分请求明显变慢 |
| waiting 数量和等待时间 | 是否有请求长期进不了运行集合 |
| KV 使用量和 OOM/拒绝数 | 是否由显存限制接纳 |
| 每轮 Prefill/Decode 组成 | 调度预算实际给了哪些工作 |

预期不应该写成“continuous batching 必然让所有指标都变好”。它允许更灵活地复用 batch 位置，但策略可能改善吞吐同时增加某类请求的等待时间。结论需要按目标请求分布解释。

## 48.23 常见 bug

1. **Prefill 中间片段被当成完整输入。**
   结果可能提前采样首 token，或让 position 和 KV 进度错位。

2. **已经完成或取消的请求仍被继续调度。**
   检查队列清理、状态判断和客户端断开路径。

3. **请求进了 running，但 KV 分配失败。**
   先确认资源再变更队列状态，或提供明确回滚。

4. **预算只算 Prefill，没算 Decode。**
   本轮实际工作可能超出限制，导致延迟和显存表现异常。

5. **认为被调度就一定产生输出 token。**
   Prefill 中间片段会推进输入进度，但不会返回生成内容。

6. **队首大请求导致其他请求一直等。**
   如果为了利用率选择跳过队首，要增加公平性和等待时长的检查。

7. **请求结束但 KV 没释放。**
   观察空闲空间是否恢复，并检查正常、取消和失败路径。

8. **只测平均吞吐。**
   p99 TTFT、p99 TPOT 和长时间等待更容易暴露用户体验问题。

## 48.24 面试高频问题

**Continuous batching 和固定 request batch 有什么区别？**
固定 batch 常把一组请求绑定到整组生命周期；continuous batching 在一次模型迭代结束后重新选择下一轮请求，完成的可以退出，新请求在资源和策略允许时可以加入。

**它为什么可能提升吞吐？**
短请求完成后，空出的执行位置可以由其他请求使用；持续到达的请求也不必等待上一整组都结束。但收益取决于模型、硬件、负载和实现，不能只靠名称推断。

**Decode-first 有什么代价？**
已经开始生成的请求可能更平滑，但新请求可能更晚开始 Prefill，TTFT 变差。因此需要结合 Prefill 额度、运行上限、等待时长和业务目标调节。

**token budget 和运行请求上限有什么区别？**
token budget 限制一轮处理多少 token；运行请求上限限制同时保持多少活动请求。两者都不能替代 KV 容量检查。

**为什么 Prefill 和 Decode 不一定能随意混在一起？**
它们这轮处理的 token 数和 attention 输入形态不同。Scheduler 需要生成合适计划，BatchBuilder 和模型后端也要支持这种组合；长 Prefill 常需要 chunked prefill。

**你怎样证明 continuous batching 有效果？**
固定模型、硬件和请求到达模式，比较 naive 和 continuous 两种调度的吞吐、TTFT、TPOT、p99、队列等待和 KV 使用，并检查取消和结束后的资源清理。

## 48.25 标准回答模板

如果面试官问“你如何把简单 Scheduler 升级为 continuous batching”，可以这样回答：

> 我会先把每一轮的 Scheduler 输出设计成逻辑执行计划。每个计划项说明哪个请求做 Prefill 或 Decode、处理到哪里。BatchBuilder 再把计划转换为模型输入和 KV 位置信息。
>
> 固定 request batch 会让一组请求受最长输出影响。Iteration-level 调度在一次模型执行结束后重新检查状态，移除已完成请求，并在 token 预算、运行请求上限和 KV 空间允许时接纳新请求。第一版我会做一个明确的策略，比如优先保证 Decode，再给 Prefill 留出上限；这只是策略选择，可能改善 TPOT，也可能拉长新请求的 TTFT。
>
> 我会用短输入长输出、长输入短输出、混合长度和突发到达做对照，记录 TTFT、TPOT、吞吐、p99、等待队列和 KV 使用。最后还会检查取消、失败和结束请求有没有退出调度、释放资源。结论会绑定实际的模型、硬件、版本和工作负载。

## 48.26 小练习

1. 画出固定 request batch 和 iteration-level 调度的时序图。
2. 用 A、B、C 三个不同输出长度的请求，说明完成请求如何释放位置。
3. 为 Request 增加 Prefill 进度、运行状态和首 token 时间。
4. 写出一轮 Scheduler 的输入、输出和状态变化。
5. 比较 Prefill-first 和 Decode-first 对 TTFT、TPOT 的影响。
6. 为教学版增加 token budget 和最大运行请求数检查。
7. 设计一组长短混合请求，比较 naive 与 continuous batching。
8. 加一行调度日志，能看到 waiting、running、阶段、token 数和 KV 空间。
9. 检查请求取消后它是否还会被下一轮调度。
10. 写一份实验记录，包含版本、硬件、模型、负载和 p99 指标。

## 48.27 本章总结

Continuous batching 把重新组织 batch 的时机放到每轮模型执行之间。它允许完成的请求退出，也允许新请求在条件满足时加入，避免所有请求都被同一组里最长的输出绑住。

要让它工作，Scheduler 需要跟踪请求阶段，检查 token budget、运行请求数和 KV 容量；BatchBuilder 与 OutputProcessor 也要知道一轮里哪些请求正在 Prefill、哪些正在 Decode、哪些真正产生了 token。

Prefill-first、Decode-first 和有界 Prefill 各有取舍。使用哪个策略、预算设多少，都要由服务目标和实测请求分布决定。下一章会升级另一项关键状态：把简单 KV 列表改为分页管理的 KV block。

## 48.28 研究证据记录

本章的来源版本、支持范围和未验证边界见[continuous batching 研究记录](../../research/book-24-llm-inference-engine/book24-continuous-batching-evidence-2026-12-09.md)。其中引用 Orca 用于说明 iteration-level scheduling 的系统动机，vLLM 文档用于展示一个随版本变化的实际策略示例；本章未运行本地 benchmark。

## 本章面试题

**Q1：naive scheduler 的主要问题是什么？**
回答要点：静态/固定批/等请求全部完成/不动态接收/先到先服务/无资源/KV/显存/优先级/公平/抢占/取消/长请求阻塞/短请求等待/新请求插入难/批形状利用率低/OOM/尾/吞吐/服务差；需 continuous/动态批/预算/KV/准入/优先级/抢占/释放。

**Q2：从 naive 升级到 continuous batching 需要改哪些模块？**
回答要点：请求状态机/队列/调度器/活跃批/完成移除/新请求准入/KV 分配/释放/块/位置/mask/模型执行形状/输出/stream/取消/错误/超时/抢占/指标；不是只改批次循环，状态/资源/生命周期/并发/测试都变。

**Q3：Continuous batching 调度循环/数据结构怎样设计？**
回答要点：waiting/running/待完成/取消集合；每 iteration 看资源/KV/块/预算→running decode→新请求准入/prefill→组 batch/阶段/token/位置/mask/采样→执行→更新/停止/移除/释放→下一步；调度决策/顺序/公平/优先级/饥饿/尾/取消/异常/回滚/日志。

**Q4：升级中怎样保证 KV/显存/批的正确性与效率？**
回答要点：每请求 KV 槽位/块/长度/位置/停止/批索引；完成/移除后释放/不覆盖其他请求；动态批 shape/变长/padding/位置 mask；新请求 prefill 与 decode 混批/Chunked/KV 预算；显存/OOM/碎片/泄漏；对比静态输出/资源/性能/压力测试。

**Q5：Preemption/recompute/swap 何时加入、与 continuous batching 怎么配合？**
回答要点：KV/显存不足/新请求高优/长请求/资源竞争时；选择牺牲/释放/换出 CPU/重算/恢复/重新调度；成本/延迟/重复/公平；与连续批/块/前缀/取消/优先级/状态/恢复；先 capacity/准入/限流能缓解时不一定上抢占。

**Q6：升级后指标/回归/基准怎样比较？**
回答要点：固定模型/硬件/负载/长度/到达/并发/SLO，测吞吐/TTFT/TPOT/p95/p99/显存/KV/队列/批/失败/取消/成本/公平；对照 naive/不同 batch/准入/优先级/前缀/抢占；压力/突发/长请求/短请求/取消/泄漏；记录版本/配置/日志/复现。

**Q7：Continuous batching 的边界/反模式有哪些？**
回答要点：只动态加 batch 不释放/不 KV 管理→OOM；无限准入→队列/KV/尾；无公平/优先级→饥饿；批太大/长请求→尾；忽略 prefill/decode 干扰→TTFT/TPOT；无取消/超时→幽灵；忽略前缀/块/释放；只报峰值吞吐/SLO/失败/成本；测试/回滚不足。

**Q8：怎样从 naive 平滑迁移/灰度？**
回答要点：保留旧 scheduler/可回滚；新调度器开关/配置/租户/请求比例灰度；对照输出/指标/失败/资源；监控/告警/停止条件；小负载→大/长请求→取消/故障；数据/版本/配置/日志/回滚演练；不要一步替换/无基线。

**Q9：Continuous batching 与 prefix/Chunked/PD 等后续升级如何衔接？**
回答要点：调度器/内存/KV 接口可扩展：prefix 块共享/radix、chunked prefill 预算、抢占/恢复、PD 阶段/路由、并行/多模型；先实现接口/状态/测试，再逐项替换/组合；每步对照/压测/回滚，避免一次堆功能。

**Q10：面试中怎样讲从 naive scheduler 到 continuous batching？**
回答要点：先画 naive 问题/时序→新状态/队列/调度/批/KV/释放/准入→执行/stream/取消/异常→指标/压测/对照/取舍/反模式/迁移；给一个请求到达/长短混合/显存不足场景走查；说明版本/实现/边界/未验证。
