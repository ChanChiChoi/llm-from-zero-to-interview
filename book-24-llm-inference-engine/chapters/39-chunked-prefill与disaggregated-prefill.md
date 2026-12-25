# 第 39 章：Chunked Prefill 与 Disaggregated Prefill

上一章讨论了 Prefill 和 Decode 分到不同实例后，KV Cache 怎样从一边交给另一边。本章接着解决两个容易混为一谈的问题：长输入能不能分段处理？Prefill 和 Decode 一定要运行在同一组 GPU 上吗？

先用两句话把它们分开：

- **Chunked Prefill**：把一个长输入拆成几段计算，让调度器有机会在段与段之间安排其他工作。
- **Disaggregated Prefill**：把处理输入的 Prefill 阶段和生成后续 token 的 Decode 阶段放到不同的实例或资源池。

前者改变一次处理多少输入，后者改变阶段在哪里运行。两者可以组合，也可以单独使用。是否能交错执行、KV 是否能边算边传、最终延迟是否变好，都要看具体引擎、调度策略、连接器、硬件和请求负载。

## 39.0 本讲范围与资料

本章从一个长请求和几个短请求同时到来的场景出发，说明 Chunked Prefill 的执行过程、它与连续批处理的关系、分块大小的取舍，以及它和 Prefill/Decode 分离、KV 传输、Prefix Cache、Speculative Decoding、Pipeline Parallel 的边界。

通用机制主要参考 [SARATHI 论文](https://arxiv.org/abs/2308.16369) 和 [SARATHI-Serve 的 OSDI 2024 论文](https://www.usenix.org/conference/osdi24/presentation/agrawal)。这两项工作不是“所有引擎都按同一算法运行”的规范；它们展示的是分块如何和特定的批处理策略结合。架构分离参考 [DistServe 的 OSDI 2024 论文](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)；分块 Prefill 与异步 KV 传输如何配合，参考 [Mooncake 论文](https://madsys.cs.tsinghua.edu.cn/publication/mooncake-a-kvcache-centric-disaggregated-architecture-for-llm-serving/ToS2025-Qin.pdf)。

实现差异以框架文档为准：[vLLM 稳定版调优文档](https://docs.vllm.ai/en/stable/configuration/optimization/) 描述了它的分块和 token budget 调度策略；[vLLM 的分离 Prefill 文档](https://docs.vllm.ai/en/stable/features/disagg_prefill/) 标明该能力及其连接器实现边界；[SGLang 的 PD 分离文档](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx) 展示了另一种实现及其特定配置约束。框架文档会随版本变化，文中的参数名只用于识别思路，不构成跨版本配置建议。

本文不把某个框架版本的默认分块大小、吞吐提升数字或调度优先级当成通用结论。调优要拿自己的模型、硬件、提示长度分布和服务目标测量。

## 39.1 本章目标

读完本章，你应该可以做到：

1. 用一个请求过程解释长 Prefill 为什么会影响同一引擎里的 Decode 和排队请求。
2. 说明 Chunked Prefill 改变的是什么，以及它不能自动解决什么。
3. 把分块大小、调度顺序和 TTFT、TPOT、吞吐之间的取舍讲清楚。
4. 画出统一引擎、统一引擎加分块、Prefill/Decode 分离三种架构。
5. 解释什么情况下 KV 可以边生成边传，什么情况下 Decode 仍须等待。
6. 面对延迟抖动或长请求饥饿时，提出能验证的调度和监控办法。
7. 在面试中区分执行粒度优化和部署架构拆分。

## 39.2 长 Prompt Prefill 的问题

假设服务里有三个请求：

- 请求 A 正在逐 token 生成回答；
- 请求 B 刚到达，输入约有 300 个 token；
- 请求 C 刚到达，输入是一份长文档，输入长度约 32,000 个 token。

Prefill 要把输入变成模型后续生成所需的状态。长输入通常需要较多计算，也会产生较多 KV Cache。若调度器把 C 的全部输入当成一次不可拆分的工作，C 可能长时间占用本轮计算资源。

在同一张卡上，其他请求会不会停下来，取决于引擎怎样组批和安排执行；不能简单说“只要有长 Prefill，Decode 一定暂停”。但当一个大 Prefill 工作进入正在服务 Decode 的系统时，调度粒度太粗确实会造成等待或延迟抖动。新请求也可能排在 C 后面，短输入同样受影响。

可以把要观察的现象写成：

~~~text
长输入进入队列
    -> scheduler 给它分配计算资源
    -> 已在生成的请求可能等待更久
    -> 新请求也可能继续排队
    -> 首 token 或后续 token 的延迟分布变差
~~~

工程排查时要分清是哪类延迟变差：长输入自己的首 token 慢、其他请求的 token 间隔变大，还是队列等待变长。三者可能同时出现，也可能只有其中一种。

## 39.3 为什么不能总是一次性 Prefill

一次性处理输入的流程容易理解：

~~~text
取出整个 prompt
    -> 一次提交完整的 Prefill 工作
    -> 为输入生成 KV Cache
    -> 按请求协议交付首 token 或进入后续生成
~~~

短输入通常不需要额外的切分状态；一次提交也减少了调度次数和分块边界管理。但长输入会变成很大的单次工作。只要调度器不能在这项工作内部重新安排其他请求，其他工作就可能等它跑完。

因此问题不是“一次性 Prefill 一定不好”，而是：当请求长度差异很大、短请求和长请求同时到来时，当前系统能否承受这个不可中断的工作粒度？如果答案是否定的，才有理由考虑分块。

分块也不是免费的：它会增加调度边界和状态管理。某些注意力实现还需要反复读取已经生成的 KV；太小的 chunk 可能让硬件利用率下降。因此不能因为长输入存在，就直接断定所有服务都应该启用分块。

## 39.4 什么是 Chunked Prefill

Chunked Prefill 把输入 token 序列切成几段，在多次执行中逐步完成 Prefill。假设输入有 32,000 个 token，某次调度决定每轮最多处理 4,000 个输入 token，那么请求会被依次推进：

~~~text
第 1 段：输入位置 0 到 3,999
第 2 段：输入位置 4,000 到 7,999
第 3 段：输入位置 8,000 到 11,999
……
最后一段：剩余输入位置
~~~

这里的 4,000 只是为了说明“按段推进”，不是推荐配置。实际系统里的 chunk 大小可能由命令行参数、每轮 token budget、请求剩余长度或内核约束共同决定。

切的是**输入序列的工作单元**，不是把模型层切开。每段都要经过模型需要的层，并且后续段要能读取前面段留下的上下文状态。调度器通常把未完成的 Prefill 作为仍在运行的请求，保存它已经处理到哪里、下次从哪里继续。

## 39.5 Chunked Prefill 的直觉

看一个只有一条长请求和一条 Decode 请求的简化过程。

一次性 Prefill 可以想成：

~~~text
时间  ───────────────────────────────────────>

长请求 C： [============== 整段 Prefill ==============]
请求 A：   [Decode 等待.................][下一 token]
~~~

分块后，调度器有机会在段与段之间安排别的工作：

~~~text
时间  ───────────────────────────────────────────────>

长请求 C： [Prefill 段 1]   [Prefill 段 2]   [Prefill 段 3]
请求 A：   [Decode]         [Decode]         [Decode]
短请求 B：                  [短 Prefill]
~~~

图表示“调度器可以重新选择下一项工作”，不表示每个实现都保证以这个顺序交错。引擎可能偏向 Decode、偏向新 Prefill、按优先级排队，也可能根据 token budget 混合多个请求。

把长工作拆开后，调度器才有机会在段边界重新决定“下一轮让谁运行”。这就是本章反复强调的价值：它提供了更细的调度机会，不替调度器做决定。

## 39.6 Chunked Prefill 解决什么问题

它最直接解决的是**长 Prefill 一次占用太久时，调度器缺少中途调整机会**。在长短请求混合的工作负载中，合理安排 chunk 可以让短请求或已有 Decode 更早得到资源。

它也为控制单轮处理量提供了手段。实现可以用每轮 token budget 限制进入一轮计算的输入 token 数，从而约束单轮工作规模。这个上限会影响分块，但不等于“每个请求每轮都恰好处理同样多 token”。

在某些系统中，分块还可以配合持续批处理或流水线：一边计算后续输入段，一边让已有请求继续 Decode；在支持相应 KV 传输的 PD 架构里，也可能让部分传输与 Prefill 重叠。每一种收益都依赖额外条件，不能由“启用了分块”自动推出。

## 39.7 Chunked Prefill 不解决什么问题

Chunked Prefill 自己不会把 Prefill 和 Decode 放到不同机器，也不会替你选 Prefill 节点、分配 KV Cache、传输 KV、恢复失败请求或隔离租户。

它也不能减少模型处理输入所需的总工作量。分块通常改变工作在时间上的安排；缓存命中、输入裁剪或其他机制才可能减少需要重新计算的输入量。分块带来的额外调度和状态管理甚至可能增加开销。

如果长请求自身的首 token 延迟主要由输入计算量决定，切成多段并不代表输入计算消失。分块可能减少别的请求被长任务影响，也可能在高负载时改变队列等待，但它不保证这条长请求更早完成。

所以遇到问题时先确定目标：是要降低长输入自己的 TTFT、控制活跃 Decode 的 token 间隔、改善短请求排队，还是提高单位 GPU 的 SLO 内服务量？不同目标可能需要不同调度策略，甚至需要 PD 分离或增加资源。

## 39.8 Chunked Prefill 和 Continuous Batching

Continuous Batching（连续批处理）说的是请求怎样动态加入或离开批次：请求完成后释放位置，新请求可以进入后续批次，不必等一组固定请求全部结束。

Chunked Prefill 说的是一个长 Prefill 能否拆成多个较小工作单元。一个是批次成员管理方式，一个是 Prefill 的执行粒度，概念层次不同。

两者组合时，调度器可以在每轮从活跃 Decode、等待中的短 Prefill 和未完成的长 Prefill 中挑选工作。挑选顺序由策略决定。SARATHI-Serve 论文中的方案会先放入正在 Decode 的请求，再在预算允许时安排 Prefill chunk；vLLM 文档也描述了它当前的 decode 优先和 token budget 策略。它们说明的是具体策略，而不是所有 continuous batching 实现都如此。[SARATHI-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal)；[vLLM 当前调优文档](https://docs.vllm.ai/en/stable/configuration/optimization/)。

## 39.9 Chunk Size 的影响

chunk 大小控制单个 Prefill 工作单元有多大。调小它，通常会增加长输入被拆分的次数，也让调度器有更多机会插入其他工作；调大它，分块次数会减少，但一次工作更重，其他请求等待它结束的时间也可能变长。

太小会增加调度、元数据处理和边界管理频率；具体注意力内核也可能不能高效处理这种工作形状。太大则可能失去分块原本希望获得的调度机会。若启用了 Pipeline Parallel，还要考虑各阶段工作时间是否均匀，否则可能出现流水线空转。

还要区分“每个 Prefill chunk 的大小”和“整个 batch 的 token budget”。一些实现会用 batch budget 决定本轮能放多少工作，再据此切开无法一次放入的 Prefill；另一些实现会直接配置分块上限。参数名字和语义都以部署版本为准。

## 39.10 Chunked Prefill 对 TTFT 的影响

TTFT 是从请求进入服务到客户端收到首 token 的时间。长请求的首 token 需要等到模型处理了足够的输入上下文；chunking 不会跳过这段计算。

分块和调度策略会影响这段时间怎样分布。例如，调度器给新 Prefill 较高优先级，可能让新请求较早完成输入处理，但这可能挤占活跃 Decode 的资源；如果优先保护 Decode，已有用户的 token 间隔可能更稳定，新请求的 Prefill 则可能多等几轮。队列等待、并发量、batch budget 和缓存命中也会改变 TTFT。

因此，“Chunked Prefill 会降低 TTFT”或“Chunked Prefill 会提高 TTFT”都不够完整。应说明是谁的 TTFT、什么负载、采用什么调度顺序，以及是否把排队时间计入。

## 39.11 Chunked Prefill 对 TPOT 的影响

TPOT 用来描述生成 token 的平均间隔表现；服务监控中也经常看 ITL 或 token 间隔的分位数。Prefill 如果在 Decode 工作之间以很大的、不可打断的批次运行，可能让活跃请求等待更久。把 Prefill 切小，能给调度器更多机会限制一次插入的输入工作量。

但“有更多机会”不等于“TPOT 自动变好”。调度器仍可能持续选择 Prefill；chunk 太大时，单轮仍然可能造成明显等待；chunk 太小则可能增加额外开销。系统负载和 batch 组成也会影响结果。

需要用同一组请求负载比较启用前后的 p50、p95、p99 token 间隔，并同时看新请求的 TTFT 与吞吐。若只看平均 TPOT，少数用户遇到的长停顿可能被掩盖。

## 39.12 Chunked Prefill 对吞吐的影响

吞吐取决于单位时间完成了多少有用工作，以及系统是否满足服务延迟要求。分块可能让调度器把不同类型的工作更好地混合，也可能增加调度和 KV 读取成本；它既可能提高吞吐，也可能降低吞吐。

SARATHI-Serve 的实验将 chunked prefill 与 stall-free batching 组合，在论文指定的模型、GPU、并行配置和延迟约束下报告了服务能力提升。这些结果证明了特定方案有价值，不代表“任何引擎只要切块就能得到同样倍数”。[论文摘要和实验背景](https://www.usenix.org/conference/osdi24/presentation/agrawal)。

比较吞吐时，先固定延迟目标和请求分布，再看满足目标时的请求数或输出 token 数。只看 GPU 利用率、最大 token/s 或脱离 SLO 的离线吞吐，无法说明线上服务质量是否变好。

## 39.13 Chunked Prefill 的状态机

没分块时，初学者通常把请求看作：

~~~text
等待 -> Prefill -> Decode -> 完成
~~~

分块后，Prefill 可能跨多个调度轮次推进：

~~~text
等待
  -> Prefill 进行中（已处理一部分输入）
  -> 继续 Prefill
  -> 输入处理完成
  -> 进入后续生成或交付首 token
  -> 完成、取消或失败
~~~

调度器至少要知道请求还剩多少输入、上一次处理到哪里、已有 KV 状态是否可继续使用，以及请求是否取消。若系统采用 PD 分离，还要跟踪对应 Prefill/Decode 实例、KV 传输进度和超时状态。

这只是理解问题的状态图，不是所有框架必须照搬的状态枚举。实际实现会把这些信息分散在 scheduler、KV manager、worker 和 transfer connector 中。

## 39.14 Position 和 Attention Mask

分块不能让模型把每一段都当作一条从位置 0 开始的新输入。第二段仍是原 prompt 的后续位置；后面的 token 也必须能看到它按因果顺序应当看到的前文状态。

通俗地说，32,000 个 token 被分成几次提交，不会因此变成八条互不相关的 4,000-token 请求。引擎必须按照模型和并行实现要求，传入正确的位置、有效长度和前文 KV 状态。

具体的 position ID 生成方式、mask 表示和 kernel 参数会因模型及实现而异。因此代码审查不能只看“每段 token 数是否正确”，还要用完整输入与分块输入做语义一致性检查，并覆盖最后一段长度不足、缓存前缀和请求取消等情况。

## 39.15 KV Block 写入

每段输入处理后，会产生这段输入对应的 KV 状态。运行时需要把状态写入请求可引用的 KV Cache 区域，并让后续段知道哪些前文 KV 已经有效。

可以把一个请求想成持有一张“已完成输入的 KV 区块清单”。新一段成功执行后，清单扩展；后续段通过这份映射继续处理上下文。使用分页 KV Cache 的系统通常由 block table 或类似结构记录逻辑 token 区间对应的实际存储位置。

失败处理要明确“已写入但未确认”的部分如何处理。若 scheduler 只推进了 token 偏移，却没有成功保留对应 KV；或者 KV 已生成但映射尚未发布，后续请求都可能读错状态。分配和提交的具体时机以引擎实现为准。

## 39.16 Chunk 边界和 Block 边界

Chunk 边界是一次执行结束的位置；KV block 边界是缓存管理单位的边界。两者不要求天然相同。

若 chunk 结束在一个 KV block 中间，运行时可以保留部分有效数据，等后续 token 填满该 block，也可以按自身实现调整分配。是否需要对齐取决于内核和 KV 管理器。某些硬件路径为了高效执行会对 token 数或存储块有约束，但不能把某种约束推广成通用规则。

排查边界 bug 时，至少测这几类输入：长度恰好落在 block 边界、差一个 token 才到边界、最后一个 chunk 很短、前缀缓存结束在边界附近。检查读取到的历史 KV、位置和最终输出是否符合预期。

## 39.17 Disaggregated Prefill 是什么

Disaggregated Prefill 把 Prefill 和 Decode 分配到不同的实例或资源池。典型请求路径是：

~~~text
请求到达
    -> Prefill 侧处理输入
    -> KV Cache 交给 Decode 侧
    -> Decode 侧继续生成
    -> 响应返回客户端
~~~

这使系统能够分别配置两类资源和并行策略，也减少两阶段在同一资源上争抢的机会。DistServe 论文研究了这种资源拆分方式；vLLM 和 SGLang 的文档也展示了各自的 Prefill/Decode 实例和 KV 传输连接机制。[DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)；[vLLM 分离 Prefill 文档](https://docs.vllm.ai/en/stable/features/disagg_prefill/)；[SGLang PD 分离文档](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx)。

代价也很直接：Prefill 侧和 Decode 侧需要协调，请求状态要跨实例传递，KV 需要迁移或远程读取。拆开后若网络、排队、缓存或调度配置不合适，总延迟不一定下降。分离是架构选择，不是免费的性能开关。

## 39.18 Chunked Prefill vs Disaggregated Prefill

| 比较点 | Chunked Prefill | Disaggregated Prefill |
|---|---|---|
| 改变什么 | 把一次长 Prefill 拆成较小工作段 | 把 Prefill 与 Decode 放到不同实例或资源池 |
| 主要解决 | 调度粒度太粗、长 Prefill 工作难以插队的问题 | 两阶段争用相同设备，以及资源配置难以分别调整的问题 |
| 是否需要网络传 KV | 不一定；同一引擎内可继续使用本地 KV | 通常需要阶段间传递或共享 KV 状态 |
| 是否可以独立使用 | 可以 | 可以不分块，按实现方式处理输入 |
| 常见成本 | 多次调度、状态维护、分块执行开销 | KV 传输、网络和控制面开销、资源拆分和容量规划 |
| 是否保证延迟改善 | 不保证，要看调度与负载 | 不保证，要看资源比例、网络和排队 |

最容易记的方法是问两个问题：**一个长输入一次算多少？**这是 chunking；**输入和生成分别在哪运行？**这是 disaggregation。不要把“Prefill 分离”说成“Prefill 一定分块”，也不要把“分块 Prefill”说成“已经做了 P/D 分离”。

## 39.19 三种架构对比

先看三种可落地的形态：

~~~text
A. 统一引擎，一次处理完整 Prefill

请求 -> [同一组 GPU：完整 Prefill + Decode]
                 |
                 +-- Prefill 与 Decode 共用调度和资源


B. 统一引擎，分块 Prefill

请求 -> [同一组 GPU：Prefill chunk + Decode 交错调度]
                 |
                 +-- 调度更细，但两阶段仍共用资源


C. Prefill/Decode 分离，可组合分块

请求 -> [Prefill 资源池：分块或完整 Prefill]
                 |
                 +-- KV 传输和请求状态协调
                 v
          [Decode 资源池：生成后续 token]
~~~

A 的组件较少，但长 Prefill 和 Decode 共用设备。B 保留统一引擎，只增加分块执行与调度能力。C 将资源池拆开，资源可分别配置，同时引入 KV 传输和跨实例状态。

选型时要看瓶颈在哪。若只有混合负载下 Decode 尾延迟高，先测分块调度是否能达到目标；若 Prefill 与 Decode 的资源需求差异长期明显，且有足够的网络带宽和容量余量，再评估分离架构。实际生产系统也可能存在不同组合，不必拘泥于三张图的名字。

## 39.20 Chunked Prefill 和 KV Transfer

在同一引擎里，chunk 处理后生成的 KV 通常留在本地 KV Cache 中，供下一段或后续 Decode 使用。若 Prefill 与 Decode 分离，KV 最终还要让 Decode 侧可用。

简单实现可以等整个输入处理完成后再传；支持增量传输的系统也可以按 chunk、block 或层逐步传。哪种方式可行取决于连接器的数据格式、KV 布局、资源申请时机和对端能否识别已完成部分。

Mooncake 论文描述了在其架构中逐层异步传输 KV，并让传输与增量 Prefill 重叠；这是该系统设计的一种实现，不表示所有连接器都支持同样行为。[Mooncake 论文中的请求流程](https://madsys.cs.tsinghua.edu.cn/publication/mooncake-a-kvcache-centric-disaggregated-architecture-for-llm-serving/ToS2025-Qin.pdf)。vLLM 的分离 Prefill 文档也把传输抽象交给 connector，说明连接器是架构中的关键组件。[vLLM connector 文档](https://docs.vllm.ai/en/stable/features/disagg_prefill/)。

工程上要核对的不只是“是否有 KV Transfer”，还包括：块何时变成可读、两端是否同意请求和布局、目标侧空间何时预留、传输失败如何重试、取消后怎样清理。实现细节变化很快，必须对照部署版本验证。

## 39.21 流水化 Prefill 和 Transfer

下面是帮助理解的时间线。它假设系统允许 Prefill 按段产生可传输的 KV，并且 Decode 侧可以提前接收：

~~~text
Prefill 侧：  计算段 1      计算段 2      计算段 3
KV 传输：              传段 1        传段 2        传段 3
Decode 侧：                                      检查完整状态 -> 开始生成
~~~

计算段 2 的同时传段 1，可以减少“全部算完后再开始传”的串行等待。但这条流水线需要缓冲区、传输队列和正确的完成标记。若传输端比计算端慢，未发送的 KV 可能积压；若 Decode 侧分配资源太早，未完成请求可能占住 KV 空间。

这里不使用一个固定公式来估算所有系统的延迟。实际耗时还包括队列、初始化、最后一段确认、同步和资源竞争；当流水线无法稳定重叠时，理想化时间线不成立。应在部署系统里测量各段的排队、计算、传输和等待时间。

## 39.22 Decode 能不能提前开始

先把“开始”拆成两件事：

1. Decode 实例可以提前接收并保存已经生成的 KV。
2. Decode 实例可以基于完整输入状态开始常规的后续生成。

第一件事在支持增量传输的实现里可能发生；第二件事通常需要完整 prompt 的上下文状态已经就绪，才能保证生成遵循原请求的完整上下文。

还要注意，首 token 由谁产生是服务协议和实现选择。常见流程是在完整 Prefill 后计算首 token；某些 PD 流程会在 Prefill 侧采样或直接回答只要求一个 token 的请求。不能笼统说“所有系统都必须由 Decode 侧生成第一个 token”。[SGLang PD 文档的单 token 请求说明](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/pd_disaggregation.mdx) 展示了一种实现选择；[vLLM 的分离 Prefill 说明](https://docs.vllm.ai/en/stable/features/disagg_prefill/)则描述 Prefill 与 Decode 实例之间如何传递 KV 和结果。

若把“Decode 侧已收到部分 KV”误当成“请求已可正常生成”，就可能在缺少后续上下文时启动生成。除非使用了另有定义的近似或推测机制，否则这不等价于对完整 prompt 做常规因果生成。

## 39.23 Prefill Chunk 的调度优先级

分块让 scheduler 能在 chunk 边界重新选择工作，但 scheduler 需要决定谁先运行。常见策略可以按目标理解：

- **优先已有 Decode**：保护正在生成请求的 token 间隔；新 Prefill 可能等得更久。
- **优先新 Prefill**：让新请求尽快完成输入处理；已有 Decode 可能被拖慢。
- **按预算混合**：先满足部分 Decode，再把剩余 token budget 分给 Prefill。
- **按优先级或租户配额调度**：满足业务等级，但要防止低优先级请求长期饿死。
- **按请求年龄或公平份额调度**：减少一直被插队的情况，但可能影响短期吞吐。

实际策略可能是组合，并可能动态调整。vLLM 当前文档描述了 decode-first 和 batch token budget 的一种方案；SARATHI-Serve 使用特定 token budget 构造 stall-free batches。使用这些资料时，要把它们说成框架策略或论文方案，而不是普遍定律。[vLLM 调优文档](https://docs.vllm.ai/en/stable/configuration/optimization/)；[SARATHI-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal)。

## 39.24 Fairness：短请求和长请求

如果 scheduler 永远优先新短请求，长请求可能被一批又一批新请求挤到后面；如果一旦开始就让长请求跑完整个输入，短请求和活跃 Decode 又可能等得太久。

分块提供了重新安排的机会，公平性仍由策略实现。一个常见工程做法是定义可观察的服务规则：例如长请求每轮至少获得一定推进机会、请求等待时间增长后提高优先级、按租户设置权重，或限制同时推进的长 Prefill 数量。具体规则取决于产品对首 token 延迟和生成平滑度的要求。

要看公平性，除了平均值还应监控按输入长度、租户或优先级分组的排队时间和 TTFT 分位数。若短请求总体变快，但最长输入长期没有进展，这不是公平性已经解决，而是策略偏向了短请求。

## 39.25 Backpressure

当 Prefill 的速度高于 KV 传输或 Decode 消费速度时，已经算好的 KV 会排队等待。队列持续增长意味着系统正在积累未完成工作，显存或主存空间也可能被这些状态占用。

Backpressure 就是当下游跟不上时，向上游发出“放慢或暂停”的信号。落到工程实现，可以检查：

- Prefill 等待发送的 KV 字节数或 block 数；
- 传输队列长度、传输速率和重试数；
- Decode 可用 KV 容量与等待接收数；
- 每个请求已完成 Prefill、已传输和已消费的进度；
- 由于资源不足而排队、拒绝或暂停的请求数。

如果只限制单轮 chunk 大小，却不限制未完成 KV 的总量，系统仍可能不断堆积缓存。应为队列和内存设置容量上限，并制定超限时的调度、拒绝、重试或降级策略。具体上限需用部署负载测定。

## 39.26 Chunked Prefill 的 Metadata

要在多个调度轮次中继续同一个 Prefill，运行时需要能找回请求的进度和上下文。概念上要管理：

- 请求身份、取消状态和调度优先级；
- prompt token 总数、已处理位置和剩余长度；
- 已完成的 KV 区块及其映射；
- position、有效 token 数等模型输入信息；
- 若采用 PD 分离，目标 Decode 实例与 transfer 状态；
- 超时、错误、重试次数和清理状态。

这是一份“理解责任范围”的清单，不是标准字段格式。不同引擎可能把进度放在 request object，KV 映射交给 block manager，传输状态放在 connector，或采用别的组织方式。

设计时要明确状态由谁拥有、何时提交、失败时谁清理。如果重试会重用同一个请求 ID，还要避免旧传输结果被误认成新一轮结果。版本和请求代次等保护方式取决于通信协议。

## 39.27 Chunked Prefill 的失败处理

分块会带来中途失败的可能：一个 chunk 失败、worker 重启、KV 写入失败、传输失败、请求被取消，或目标 Decode 实例失联。

每类失败都要回答三个实际问题：

1. 已经处理的输入段能否安全复用？
2. 哪些 KV block 或传输任务需要释放？
3. 请求是重试、迁移、重新计算还是返回错误？

若某一段计算失败，不应把未确认的部分误记为已完成；如果传输结果晚到，也不应重新挂到已经取消或重试的新请求上。分布式传输还要为超时和重复消息定义幂等行为。无需所有系统都实现相同恢复策略，但必须有明确的资源回收和请求终态。

验收失败处理时，至少覆盖：中途取消、Prefill worker 重启、传输超时、目标容量不足、重复完成通知。检查日志和指标能否区分“算失败”“传失败”“等资源”和“已取消”。

## 39.28 Chunked Prefill 和 Prefix Cache

Prefix Cache 命中后，系统可以复用此前算出的前缀状态，只对未命中的后缀继续 Prefill。若请求的输入很长，后缀仍然可能需要分块。

组合时要关注几个边界：可复用前缀是否与请求 token 序列一致；缓存块是否仍在；Prefill 侧和 Decode 侧是否都能引用或传输相应状态；请求取消后是否释放引用。缓存块边界、chunk 边界和网络传输单位可以不同。

Prefix Cache 减少的是命中部分需要重新计算的工作；Chunked Prefill 控制的是剩余 Prefill 工作的执行粒度。不能把二者都概括为“减少输入长度”，也不能假设前缀命中就意味着 Decode 实例已经拥有这份 KV。

## 39.29 Chunked Prefill 和 Speculative Decoding

这两个名字都有“把工作拆小或提前做”的直觉，但作用阶段不同：

- Chunked Prefill 将输入 token 分段处理，调节 Prefill 的调度粒度。
- Speculative Decoding 在输出阶段用草稿模型或其他提议机制提出候选 token，再由目标模型验证。

两者可以部署在同一服务中，但一方主要改变输入侧工作，另一方主要改变生成侧工作。组合后需检查临时 KV、验证批次、调度预算和拒绝重算是否争抢同一资源。

若 PD 系统采用推测式生成，还要按连接器和引擎文档确认支持范围；不能因为普通 Decode 支持 Speculative Decoding，就推断某个 PD 拓扑也支持。SGLang PD 文档对特定版本和配置列出了支持限制，正说明这类组合需要按版本验证。

## 39.30 Chunked Prefill 和 Pipeline Parallel

Pipeline Parallel 把模型层分布到多个 stage；Chunked Prefill 把输入 token 序列拆成多次工作。这是两个不同维度的切分，可以单独使用，也可以组合。

一个 chunk 仍然可能依次经过多个模型 stage。若不同 chunk 的计算时间差异很大，流水线可能出现某些 stage 等待；若 chunk 太小，调度和通信成本可能占比上升。调度器还要处理已运行的请求、KV 状态和阶段间的批次同步。

SARATHI-Serve 讨论了较均匀的工作批次如何减少其评估场景中的 Pipeline Parallel 空泡；具体结果来自该论文的调度方式和硬件实验，不能直接当成所有 pipeline 配置的保证。[SARATHI-Serve 论文](https://www.usenix.org/conference/osdi24/presentation/agrawal)。实践中需要同时观察每个 stage 的忙闲时间、跨 stage 等待、端到端延迟和吞吐。

## 39.31 实现 Chunked Prefill 的简化伪代码

下面用伪代码说明 scheduler 需要做的判断。它不是 vLLM、SGLang 或其他框架的真实实现，也没有规定线程、内核或 KV 分配 API：

~~~text
收到一个新请求：
    保存完整 prompt 和请求策略
    将请求放入等待队列

每一轮调度：
    计算本轮可用的工作预算
    按当前策略选择已在 Decode 的请求
    为这些请求安排本轮 Decode 工作

    如果预算还有剩余：
        从 Prefill 队列选择一个或多个请求
        对每个请求：
            读取它已处理到的位置
            选择本轮允许处理的输入范围
            确认后续段能读取此前有效的 KV
            提交这一段 Prefill 工作

执行本轮工作：
    对每个成功完成的 Prefill 段：
        确认本段 KV 可由后续段引用
        更新请求的已处理位置

    如果 prompt 已完成：
        标记输入状态就绪
        按部署协议交付首 token 或安排 KV 传输

    如果请求失败或取消：
        停止后续调度
        按状态机清理 KV、传输和队列引用
~~~

实现代码要进一步明确：预算算的是 token、序列数还是其他资源；本轮能否同时有 Prefill 和 Decode；位置及 KV 状态何时提交；传输是否按增量开始；请求失败时如何回滚。生产配置和 API 必须查对应版本文档，不能从这段教学伪代码直接拼出来。

## 39.32 常见实现坑

- 每段输入都从位置 0 重新编号，导致位置语义不连续。
- 后续段读取不到前面段 KV，或者错误使用了其他请求的映射。
- 只检查满长度 chunk，漏掉最后一个短 chunk。
- 假设 chunk 边界必然与 KV block 边界对齐。
- 更新了请求进度，却没有确认本段 KV 已可读。
- 取消请求后，仍有排队的 Prefill 或 KV 传输继续占用资源。
- 重试后把旧请求的迟到消息应用到新一代状态。
- 只调 chunk 大小，不看 scheduler 的优先级和 token budget。
- 只看平均 TTFT 或吞吐，没有看 TPOT/ITL 的尾部和按长度分组的公平性。
- PD 模式下直接假设 Prefill 与传输一定重叠，或 Decode 一定会立即接收。
- 把实验论文的收益数字当成自己的预期 SLO。

排查时先用请求轨迹把一条请求串起来：到达、排队、每个 chunk 开始和结束、KV 写入、传输、Decode 就绪、首 token、取消或完成。时间线上通常比单看某个总耗时更容易发现卡点。

## 39.33 什么时候应该使用 Chunked Prefill

值得评估分块的典型信号是：真实流量中长输入和短请求并存；Decode token 间隔在长 Prefill 到达时出现尖峰；或者 batch 的单轮工作量过大，导致排队和尾延迟不稳定。

不应只因为模型支持长上下文就启用分块。若请求很少、输入长度接近、吞吐优先且没有 Decode 延迟目标，一次性 Prefill 可能更简单。若瓶颈在网络、KV 空间或模型计算本身，分块也未必能改善核心瓶颈。

若要解决 Prefill 与 Decode 的资源争抢，可以先比较同一资源池内的 chunk 调度；若长期需要分别配置两阶段、分别扩缩容，并且能承担 KV 传输和协调成本，再评估 PD 分离。选择依据应是测得的瓶颈和服务目标，不是术语的新旧。

## 39.34 如何调参

把调参做成可复现的小实验：

1. **写清服务目标。** 例如先确定 TTFT、TPOT/ITL 的分位数目标和吞吐目标；不要只写“越快越好”。
2. **准备固定流量。** 保持模型、硬件、并行方式、输入长度分布、输出长度分布、并发和缓存冷热状态一致。
3. **记录基线。** 记录请求排队时间、TTFT、TPOT/ITL、完成吞吐、GPU 利用率、KV 使用量、排队长度和失败数。
4. **一次改一个变量。** 从部署框架对应版本的 token budget 或 chunk 参数开始，不照搬别的版本示例值。
5. **覆盖不同负载。** 分别测低并发、长短请求混合、高并发和长请求占比升高的情况。
6. **检查尾部和公平性。** 看 p95/p99 以及按输入长度、租户或优先级分组的数据，确认没有把慢请求永久推迟。
7. **确认瓶颈位置。** 若计算已经结束但 KV 传输队列仍增长，继续调小 Prefill chunk 未必有效；若短输入排队时间长，要检查 scheduler 选择顺序。
8. **复测回归。** 验证吞吐改善没有突破 TPOT、TTFT、内存或错误率约束。

每次记录引擎版本、参数、硬件、模型和流量数据。不同框架对 chunk size、batch token budget 和优先级的含义可能不同；这些值不能只按名称横向比较。[vLLM 文档](https://docs.vllm.ai/en/stable/configuration/optimization/)和[SGLang 参数文档](https://github.com/sgl-project/sglang/blob/main/docs/advanced_features/server_arguments.md)可用于查各自版本的定义。

## 39.35 面试官会怎么问

**问：Chunked Prefill 解决什么问题？**

答题要点：它把长输入处理拆成可单独调度的段，避免 scheduler 只能把整段 Prefill 当作一个大工作单元。短请求或活跃 Decode 能否因此更早运行，取决于调度策略。

**问：chunk 越小越好吗？**

答题要点：不是。小 chunk 提供更多调度边界，但也增加调度和状态开销，可能降低内核效率；大 chunk 减少边界开销，但会加重单轮工作。要基于目标延迟和真实负载测量。

**问：它能降低长请求的 TTFT 吗？**

答题要点：不能保证。长请求仍需处理其输入。分块可能影响排队及计算如何穿插；调度器偏向新 Prefill 还是活跃 Decode，也会改变不同请求的延迟。

**问：Chunked Prefill 和 PD 分离的区别是什么？**

答题要点：前者切执行粒度，后者把两阶段放到不同资源池。可以组合，但分离会引入 KV 传输、容量规划和跨实例协调。

**问：Prefill 算一段时，Decode 能不能先开始？**

答题要点：Decode 侧可以在支持的系统中提前接收部分 KV，但正常基于完整 prompt 继续生成通常要等待所需上下文状态就绪。首 token 由哪一侧采样则取决于具体服务流程。

**问：如何判断调参有效？**

答题要点：先固定模型、硬件、负载和 SLO，对比基线；同时看 TTFT、TPOT/ITL 分位数、吞吐、排队、KV 使用和失败率，并按请求长度分组。只看平均 token/s 不够。

## 39.36 标准回答模板

面试中可以这样回答：

> Chunked Prefill 是把一个长 prompt 的输入处理拆成多段执行，让 scheduler 在段与段之间有机会安排其他请求。它关注的是 Prefill 的执行粒度；continuous batching 关注请求怎样动态加入和离开批次；Prefill/Decode 分离则是把两阶段放到不同资源池。分块可能缓解长 Prefill 对活跃 Decode 或短请求的干扰，但效果取决于 chunk 大小、调度优先级、请求混合和硬件效率，不能保证每条请求的 TTFT 或系统吞吐都会提高。若与 PD 分离组合，还要设计 KV 传输、完成确认、背压和失败清理。我会先固定模型、硬件和请求分布，再比较 TTFT、TPOT/ITL 尾延迟、吞吐、公平性和 KV 队列，最后按线上 SLO 选配置。

回答后可以补一句自己的排查方法：把请求到达、每段 Prefill、KV 写入和传输、Decode 就绪、首 token 和完成时间画在同一条时间线上。这样能说明你会定位瓶颈，而不是只背名词。

## 39.37 小练习

**练习一：画执行轨迹**

系统里有一个长 Prefill、两个活跃 Decode 和一个短请求。分别画出一次性 Prefill 与分块 Prefill 的时间线，标明你采用的调度顺序。然后说明这种顺序会把代价转移给哪类请求。

**自检：** 你是否说明了调度策略？是否把“可能交错”误写成“必然交错”？是否区分了长请求自己的 TTFT 和其他请求的 token 间隔？

**练习二：选监控指标**

线上报告称“长请求到来时 streaming 卡顿”。列出你要查看的五类指标，并说明各自能排除什么原因。

**自检：** 至少包括 token 间隔分位数、Prefill 队列或排队时间、每段 Prefill 耗时、KV 使用量或传输队列、请求长度分组。

**练习三：判断是否做 PD 分离**

某服务长 Prefill 会影响 Decode，但网络带宽有限。给出先验证的方案，并说明何时才值得引入独立 Prefill 池。

**自检：** 不能只说“拆开就更快”；要把减少的资源争抢与新增的 KV 传输、协调成本都列出来。

## 39.38 本章总结

Chunked Prefill 把长输入处理拆成多个调度工作单元。它让调度器有机会在段与段之间重新安排任务，但不保证每种延迟或吞吐指标自动改善。

分块大小、token budget 和调度顺序要一起看；小 chunk 和大 chunk 各有成本。公平性、排队、KV 状态、取消和失败处理也不能靠切块本身解决。

Chunked Prefill 和 Disaggregated Prefill 是两个不同维度：一个改变一次处理多少输入，一个改变 Prefill 与 Decode 在哪里运行。两者可以组合；组合后需要确认 KV 传输、背压、完成条件和恢复流程。

工程上先定义 SLO，复现长短请求混合负载，再沿着请求时间线观察排队、计算、KV 写入、传输和生成。最后用尾延迟、吞吐、公平性和资源成本做判断。

## 39.39 研究证据记录

本章来源版本、证据边界和未验证项见[研究记录](../../research/book-24-llm-inference-engine/book24-chunked-prefill-disaggregated-prefill-evidence-2026-12-09.md)。

## 本章面试题

**Q1：Chunked Prefill 与 Disaggregated Prefill 的区别是什么？**
回答要点：Chunked Prefill 在单引擎/调度内把长 prompt 分块与 decode/其他请求交错执行，控制 TTFT/显存/阻塞；Disaggregated Prefill 把 prefill 阶段拆到独立资源/池/服务（与 decode 分离/或 prefill 池），涉及 KV 传输/路由/架构；两者可组合但不是同层。

**Q2：Chunked Prefill 解决什么问题？**
回答要点：长输入 prefill 一次占大计算/显存/激活/延迟，阻塞 decode/新请求/尾/显存峰值；分块按预算/块大小与 decode/其他 prefill 交错，降峰值/改善 TTFT 公平/混合吞吐；但增加调度/位置/KV/中间/状态/跨块/前缀/取消/复杂度和可能延迟/吞吐。

**Q3：Chunked Prefill 怎样影响 TTFT/TPOT/吞吐？**
回答要点：分块减少长请求一次阻塞/显存峰值，但长请求 TTFT 可能增（分多次）或降（不与 decode 竞争/调度）；decode 步可与 chunk 混合改善利用率但可能增 TPOT/尾；batch/块大小/预算/优先级/模型/长度/内核/调度/负载；需压测 SLO/公平/成本。

**Q4：Chunked Prefill 的实现/正确性难点有哪些？**
回答要点：把 prompt 按 token/块拆，分块位置/因果 mask/已处理长度/KV 写/块表/前缀缓存/剩余 token/状态；下一次 chunk 读取历史/位置/注意力/缓存；与 decode 混合批/mask/位置/块/内核/显存；取消/错误/抢占/恢复/重试/完成/流式一致；不能把一块当完整输入/漏/重/错位。

**Q5：Disaggregated Prefill 是什么，和 PD 分离有什么关系？**
回答要点：把 prefill 工作从 decode 或主引擎拆成独立 prefill 服务/池/实例/硬件/调度，可在 PD 分离中作为 P 侧、也可多 P/多 D/独立扩容/批；需路由/KV 传输/请求状态/传输/一致/调度/故障；PD 分离更宽（P+D 分离），Disaggregated Prefill 强调 prefill 分离/资源池。

**Q6：Disaggregated Prefill 的收益/代价是什么？**
回答要点：收益独立扩缩/硬件/批/调度/TTFT/隔离/吞吐/多模型/复用/公平；代价 KV/状态传输/网络/路由/队列/失败/一致/取消/观测/发布/容量/运维/成本/复杂度；需要流量/长度/比例/网络条件/规模；不是所有场景。

**Q7：Chunked Prefill 与 PD/Disaggregated 怎样选择/组合？**
回答要点：先判断瓶颈是单引擎长 prefill 混跑/显存峰值还是跨池资源/SLO/独立扩容/网络；单机/小规模先 chunked/调度；大规模/长上下文/波动/隔离/独立硬件考虑 PD/Disagg；可组合（P 内 chunk? /传输 chunk?）；需评估 KV 传输/网络/调度的净收益/失败/回滚。

**Q8：Chunked Prefill 的调度/优先级/公平怎样处理？**
回答要点：chunk 预算/时长/批/优先级/租户/长短请求/新请求准入/decode 优先/抢占/取消；大请求可能多轮/饥饿/尾/公平；监控用户 TTFT/TPOT/等待/完成/公平/资源/失败；参数/自适应/负载/租户/模型/硬件；试验/回滚。

**Q9：Chunked/Disaggregated Prefill 的指标/验证怎么做？**
回答要点：测 TTFT/TPOT/尾/吞吐/显存/KV/块/chunk 数/等待/公平/失败/取消/中断/传输/网络/成本；负载长短混合/突发/长上下文/多轮/租户/故障；对照不 chunk/不拆分/不同块/批/比例；用 trace/profile/重复/边界/回滚/未验证。

**Q10：面试中怎样回答 chunked vs disaggregated prefill？**
回答要点：先澄清问题层/瓶颈/资源/SLO/规模/网络；分别讲 chunked 单引擎分块交错与 disagg 跨池/资源/传输；对比收益/代价/实现/验证；给选择条件和组合/反模式（为架构而拆/无网络评估/忽略 TTFT/TPOT/公平）；不确定/版本/实测边界。
