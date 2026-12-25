# 第 31 章：Speculative Decoding 在 SGLang 中的角色

## 31.0 本讲范围与资料

本章回答一个服务端问题：用户正在等模型继续输出时，能不能少做几轮昂贵的大模型 decode，同时仍按约定生成结果？Speculative decoding（推测解码）给出的办法是：先由一个较快的候选来源提出后续 token，再让目标模型检查；通过检查的部分一起提交，没通过的部分按目标模型的规则处理。

先把前置词说清：

- **token** 是模型生成的最小文本单位，可能是一个字、词片段或标点。
- **decode** 是模型根据已有上下文继续逐步生成 token 的阶段。
- **Draft** 是提出候选的一方或一条候选路径；**target** 是真正要服务的目标模型，负责验证候选并决定最终输出。
- **接受**表示候选可以成为正式输出；在接受前，候选仍是临时内容。

本章用“把几条订单记录整理成进度摘要”的请求追踪候选、验证、提交和回滚。它不要求读者推公式，但会要求能解释为什么可能变快、什么会抵消收益、如何做上线前压测和问题排查。

SGLang 的算法名称、启动参数和硬件限制会随版本变化。这里的接口示例以 SGLang v1.0.0 官方文档为核对基线；具体部署还应对照正在使用的 release、目标模型说明和启动时参数。v1.0.0 的 [speculative decoding 文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/speculative_decoding.mdx) 和 [server arguments 文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/server_arguments.mdx) 所列选项并不完全相同，这也是不能背一份算法清单就认定当前环境支持的原因。

核心资料：

- 原始方法：[Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) 与 [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) 说明候选验证和保持目标分布的采样方法。论文中的加速数字只适用于各自的模型、硬件、负载和实现。
- SGLang 官方资料：[speculative decoding](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/speculative_decoding.mdx)、[adaptive speculative decoding](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/adaptive_speculative_decoding.mdx)、[server arguments](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/server_arguments.mdx) 说明该版本公开的算法路径、参数和限制。
- SGLang v1.0.0 的 [metrics collector](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/observability/metrics_collector.py) 给出接受长度和接受率的指标口径。
- [Harvard MaDSys 课程讲义](https://cs2680.seas.harvard.edu/slides/12_llm_serving_spec_decoding.pdf)把 decode 瓶颈、Draft/Verify/Accept 和拒绝后的补样本分开讲；这里借用的是讲解顺序，不把课程中的硬件示例当成通用性能结论。
- SGLang 团队的 [DSpark 工程记录](https://www.lmsys.org/blog/2026-07-06-dspark-sglang/)展示了候选生成、按置信度分配验证窗口及不同并发下的测量方式。它支持的是该团队所报实现与实验条件，不是所有模型都能获得同样收益。

## 31.1 本章目标

读完本章，应能做四件事：

1. 用一个请求走查候选如何产生、target 如何验证、哪些 token 被正式提交。
2. 区分输出正确性保证和性能收益。前者取决于验证与采样规则，后者取决于候选质量、额外开销和负载。
3. 给定模型、SGLang 版本、GPU 和流量画像，判断要不要试某条推测解码路径，并设计公平的 A/B 压测。
4. 面对接受率下降、TPOT 变差、p99 抖动或 OOM，先根据指标定位原因，再选择调参、限流灰度或回滚。

## 31.2 为什么 decode 阶段慢

假设用户要求模型把三条订单记录整理成一句摘要。Prompt 已经处理完，模型开始往外写。第一段可能是“订单 381”，接下来模型才知道它已经写了什么，并据此决定后续 token。模型每输出一个 token，都需要再运行一次生成步骤。

在低并发或小批次服务中，单个请求的 decode 常常受模型权重读取和内存带宽影响；具体瓶颈会随模型、batch、硬件和并行方式变化。关键是：同一个请求里的后续 token 不能全部提前确定后独立生成，因为每一步都依赖已经确定的前文。

如果一次 target 调用只新增一个 token，那么一段长回答会反复经过 target。推测解码尝试把“连续多轮逐 token 的 target 工作”改成“较便宜地提出多份候选，再让 target 集中检查”。它主要瞄准生成阶段的等待时间和输出吞吐，并不能直接让 prompt 更短，也不保证改善排队、tokenizer 或 prefill 导致的延迟。

## 31.3 核心思想：先猜，再验

一轮的主线可以先记成：

`已确认的前文 → 候选来源生成一小段 → target 并行检查 → 接受一段并修正边界 → 提交正式状态`

这里的“并行检查”指 target 在一次前向过程中同时计算候选位置的结果；它不是说候选之间没有因果关系。候选通常是按 draft 顺序提出的，target 仍需按位置判断能接受到哪里。

“并行检查”可能省下 target 的多次调用，但不是免费计算。target 要处理多个候选位置，draft 也要花时间，临时状态还会占显存。候选通过得多、检查相对便宜时才有机会获益。

可以把它看作一条带验证闸门的流水线：闸门之前的候选是临时的；只有经过 target 判定的 token 才成为请求的新前缀。这个区分会贯穿 KV cache、RadixAttention 和 streaming 部分。

## 31.4 Draft 和 target

- **Target 模型**就是线上真正承担回答质量和采样约定的模型。它给出最终认可的输出。
- **Draft 来源**负责较快地提出候选。它可能是小模型、EAGLE 类 draft 模块、目标模型自带的多 token prediction 能力、重复片段检索，也可能是专门训练的候选模块。
- **Scheduler/runtime**负责把同一轮中不同请求的候选组织起来，安排 target 验证，处理接受长度不一的请求，并更新缓存与流式输出。

Draft 并不是另一个“负责质量、target 只做兜底”的模型。即使候选完全不可靠，target 也必须按它的验证规则继续生成；这种情况下性能通常不划算，但不能因此把未验证的候选直接当成 target 输出。

另一点容易忽略：draft 和 target 需要在 token、词表、模型输入以及采样设置上满足具体算法的兼容条件。两个模型都能用同一套 API 调用，不等于它们就能互相验证。要按模型卡和 SGLang 对应版本的 recipe 检查。

## 31.5 Verify 和 accept length

用同一条订单摘要走一轮。已确认的前文是“订单 381：退款”。Draft 提出三个候选：

| 位置 | Draft 候选 | Target 的验证结果 | 本轮处理 |
| --- | --- | --- | --- |
| 1 | “已” | 接受 | 追加到已确认前缀 |
| 2 | “到账” | 接受 | 继续追加 |
| 3 | “，请” | 不接受 | 停止接受后续候选，并按目标验证规则确定下一个 token |

这时，正式输出包含两个被接受的候选，以及 target 在拒绝位置给出的替代 token。第三个候选及其后依赖它的候选不能留在请求正文中，因为它们建立在未接受的前缀上。

**接受长度**描述一轮里实际前进了多少 token，但要先看实现的指标定义。SGLang v1.0.0 的 `sglang:spec_accept_length` 统计每次前向的接受长度，包含被接受的 draft token 和全接受时的 bonus token；它不等于“通过的 draft token 数”。同一版的 `sglang:spec_accept_rate` 则是批次中已接受 draft 数除以提出的 draft 数。使用面板时先核对版本和定义，避免把两个指标当成同一个比率。

如果一轮候选全都通过，target 已经算出了候选末尾之后的下一个位置，某些算法可以直接用它作为 bonus token。若中间发生拒绝，后面候选不再有效。不同算法可能采用树状候选、整块验证或不同的纠错策略，但“只有确定的输出才能推进请求状态”是读者应抓住的通用原则。

## 31.6 为什么它不改变输出分布

“推测解码保持目标模型的输出”需要说清楚条件。

对于经典的随机 speculative sampling，target 和 draft 都要按对应的采样设置给出分布，验证过程根据两者的概率关系决定接受或拒绝。发生拒绝时，还要从校正后的目标分布补出 token。这个接受与纠错过程设计正确时，最终序列的**概率分布**与直接从 target 采样一致。可以查看两篇原始论文对 modified rejection sampling 的证明与算法描述：[Leviathan 等](https://arxiv.org/abs/2211.17192)；[Chen 等](https://arxiv.org/abs/2302.01318)。

用一个教学用的三种 token 例子看拒绝校正。假设 target 想要“猫”的概率是 0.6、“狗”是 0.3、“鼠”是 0.1；draft 给出的概率分别是 0.3、0.6、0.1。draft 对“狗”给得太多，因此一部分“狗”候选会被拒绝；剩下的拒绝概率在这个例子里全部补到“猫”。

| Token | Target 概率 | Draft 概率 | 被接受的候选贡献 | 拒绝后校正贡献 | 最终输出概率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 猫 | 0.6 | 0.3 | 0.3 | 0.3 | 0.6 |
| 狗 | 0.3 | 0.6 | 0.3 | 0 | 0.3 |
| 鼠 | 0.1 | 0.1 | 0.1 | 0 | 0.1 |

表中的“贡献”是多次采样后的总概率，不是某一次请求必然走过的固定路径。把接受的候选和拒绝后的校正合起来，每个 token 的总概率都回到 target 原本给出的值。这个例子展示的是经典拒绝采样的理由；不同推测算法要以自己的验证和采样规则为准。

这句话不表示每次运行都逐字得到同一段文本，也不表示“随便生成候选、只要 target 看一眼”就不会改变结果。随机数、接受规则、采样变换或实现里的近似阈值不同，都可能影响逐次输出；若实现采用放宽接受条件等近似，还要检查它承诺的精度边界。

在 greedy decoding 中，target 的选择是确定的。只要验证过程保留 target 本来会选的 token，拒绝位置由 target 的选择接着生成，就可以复现普通 greedy 的 token 序列。对于随机采样、greedy、放宽接受策略及不同候选算法，需分别核对当前版本的实现，不能用一句“不影响质量”概括。

## 31.7 最小伪代码

下面是展示请求状态如何前进的教学伪代码，不是 SGLang 的 API 或可运行程序。不同算法的候选格式和采样细节有差异，实际服务按对应实现处理。

```python
while not request.finished:
    candidates, draft_state = drafter.propose(request.committed_prefix)

    target_scores = target.verify(
        request.committed_prefix,
        candidates,
    )

    accepted, corrected_or_bonus = verifier.resolve(
        candidates,
        draft_state,
        target_scores,
        request.sampling_config,
    )

    new_tokens = accepted + corrected_or_bonus
    request.committed_prefix.extend(new_tokens)

    kv_cache.commit_confirmed(new_tokens)
    kv_cache.discard_unaccepted(draft_state)
    stream.emit(new_tokens)
```

看这段时，重点看 `committed_prefix`：draft 只读取它并提出临时候选；验证后才追加新 token；cache 和 stream 也只接收已确定的输出。拒绝时的采样校正并未展开成公式，但不能从算法里省略。树状方法还要选择候选路径；有些运行时会复用临时缓冲区，而不是逐条释放。

## 31.8 主要优化什么指标

推测解码主要减少 target 为生成输出而逐轮执行的次数，因此优先观察 decode 相关指标：

- **TPOT/ITL**：每个输出 token 的平均时间，或相邻输出 token 之间的延迟。不同 benchmark 可能采用不同定义，要统一计算口径。
- **单请求输出速度**：适合观察低并发用户是否更快拿到连续输出。
- **聚合输出吞吐**：适合观察服务在目标并发下每秒处理多少输出 token。
- **端到端延迟和 p95/p99**：确认平均值改善是否以尾延迟变差为代价。

TTFT 包含队列、输入处理和 prefill 等阶段。推测解码通常不是主要的 TTFT 优化手段；但它增加的计算与显存可能影响 prefill 和排队，因此端到端 TTFT 仍应监控。还要检查用户实际看到的 token 到达间隔，服务端内部 accepted tokens/round 变大，不一定直接等于浏览器每个 token 到达得更快。

## 31.9 收益取决于什么

上线判断可以用一笔账来理解：每轮省下多少 target decode 工作，是否超过 draft、验证、状态管理和资源挤占带来的成本。

主要变量有：

1. **候选被接受多少**：大量候选被拒绝时，draft 做了工作，target 仍要补生成，省下的轮数就少。
2. **Draft 有多便宜**：单独的小模型会占用权重、KV 和计算；若它本身较慢，候选的成本可能抵消省下的 target 调用。
3. **Target 一次能高效验证多少位置**：小 batch 时，target 可能有可用计算空间；高并发或大型候选树可能让验证本身变重。不能假设“多算几个位置和算一个位置一样快”。
4. **负载是否值得优化**：短输出可能在收益兑现前就结束；如果主要耗时在排队或 prefill，缩短 decode 不能解决首要问题。
5. **请求并发和长度分布**：同一参数对单用户长回答、批量短问答和混合 agent 流量的影响可能不同。

因此不能把某篇论文或官方 benchmark 的加速倍数直接当成容量承诺。SGLang 官方文档中的 EAGLE 测试和团队 DSpark 测试，都对应特定模型、硬件、并发与设置；要为自己的请求画像重新压测。

## 31.10 接受率为什么会变化

同一个 draft 在两个流量池里也可能表现不同。比如，客服订单摘要主要复用固定格式，开放式产品建议则表达变化更大；但仅凭任务名不能断言谁的接受率一定更高。需要对真实 prompt、采样参数、输出阶段和并发分别测量。

常见影响因素包括：

- Draft checkpoint 是否与 target 的模型、tokenizer 和输入模板匹配。
- 当前前文和领域词汇是否在 draft 擅长范围内。
- 采样 temperature、top-p、top-k 等设置如何改变候选和 target 的选择。
- 输出是否经过 grammar、工具协议或其他受限生成逻辑。
- 候选长度和 batch 大小是否让后续位置更容易被拒绝，或使验证成本增加。
- 某些请求阶段的文本更可预测，另一些阶段更开放；平均值会掩盖这类差异。

较低 temperature 有时会让 target 更确定，但它不是接受率保证，也不是通用调参结论。按业务任务分桶看分布，比只看全服务平均接受率更容易发现问题。

## 31.11 SGLang 支持的 speculative decoding 类型

SGLang 不是只有一个固定的“推测解码开关”。在 v1.0.0 官方指南中能看到 EAGLE/EAGLE3、MTP、UNO、DFLASH、STANDALONE、NGRAM 等路径；文档的算法选项表、硬件平台指南与 release 说明并非处处列出相同名称或能力。DSPARK 也出现在 SGLang 团队的 release 和工程材料中。每种路径都可能只适用于特定模型、checkpoint、设备、attention backend 或并行组合。[官方指南](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/speculative_decoding.mdx)应与[参数说明](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/server_arguments.mdx)及对应模型 recipe 一起读。

| 路线 | 候选从哪里来 | 实际判断时先查什么 |
| --- | --- | --- |
| EAGLE / EAGLE3 | 使用 target 特征/辅助特征并配套 draft 权重的候选路径 | 模型和 draft 权重是否匹配、验证路径及 top-k/steps 设置 |
| MTP / NEXTN | 某些 target checkpoint 自带的多 token 预测能力 | 模型是否带对应 head，当前 SGLang 如何命名和接入 |
| STANDALONE | 独立的小 draft LLM | 两个模型的 tokenizer/词表兼容、额外显存和 draft 延迟 |
| NGRAM | 请求前文或缓存中重复出现的 token 片段 | 当前 workload 是否有可复用重复片段、设备和调度限制 |
| DFLASH / DSPARK | 与特定候选 checkpoint 或模型结构配套的块候选路线 | 必须匹配的模型/模块、verify 模式、backend 和 release 支持 |
| UNO | target 模型配套的训练型 adapter 路线 | adapter、并行方式和该版本文档列出的适用范围 |
| SpecV2 / overlap scheduler | 候选之外的执行和调度组织方式 | 它不是 Draft 模型类别；核对该 release 的 top-k 与组合限制 |

初学者不需要一开始掌握每个算法的内部细节。先按“候选来自哪里、是否多加载模型、target 怎么验证、状态如何提交、目前限制是什么”分类，再看具体部署 recipe。不要把类名、算法名、CLI 名称和论文方法名当作同一层级。

## 31.12 EAGLE / EAGLE3 的定位

要分清几个版本的做法：原始 EAGLE 在 target 的特征层上自回归地产生 draft；EAGLE2 在此基础上使用随当前上下文变化的 draft tree；EAGLE3 则转向直接预测 token，并融合 target 的多层特征。名字相似，不代表候选结构相同。[EAGLE](https://arxiv.org/abs/2401.15077)、[EAGLE2](https://arxiv.org/abs/2406.16858)、[EAGLE3](https://arxiv.org/abs/2503.01840) 论文分别描述这些设计。

SGLang 通常仍需要与 target/checkpoint 配套的 draft 权重及对应 worker；模型结构、draft 工件和 SGLang 版本要一起核对。

面试时可以这样解释：选 EAGLE 不能只看“它通常快不快”，还要确认目标权重和 draft 权重是一组能配合的工件，参数是否落在该模型支持的组合内，目标 GPU 上的 draft 和 verify kernel 是否可用。开启后要比较每轮接受长度、TPOT 和显存，不仅是启动成功或一个短样例能返回。

SGLang v1.0.0 文档的一个 EAGLE3 benchmark 显示特定 Llama 3.1 8B、H100、MT-Bench 设置下吞吐高于它的非推测基线。这个结果说明该配置下有效，不代表其他模型或高并发也有同样排序。比较时回到[原始文档与 EAGLE3 引用](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/speculative_decoding.mdx)。

## 31.13 Standalone draft model

Standalone 路线最容易画出组件图：线上有 target 和一个更小的 draft 模型。Draft 根据已确认前缀连续提出候选，target 进行验证。

这条路线的直接成本也最清楚：

- 需要额外加载 draft 权重，通常占用 GPU 显存；也可按支持方式量化或放置到其他设备，但跨设备通信可能增加延迟。
- Draft 需要自己的执行资源和缓存状态。
- 模型版本、tokenizer、特殊 token、停止条件与输入模板需要兼容。
- 两套模型的加载和监控会增加部署复杂度。

SGLang 文档提供了 7B target 配 1.5B draft 的示例，但它只证明特定模型组合的配置形式，不表示可以任取相近尺寸的模型配对。正式流量上线前先跑兼容性检查和基线压测，并记录 draft 与 target 的固定 revision。

## 31.14 NGRAM speculative decoding

NGRAM 不加载独立 draft LLM，而是从已出现的 token 片段中寻找可复用的后续文本。例如，输出已经出现过固定的 JSON 字段序列或重复的模板片段，系统可尝试把相同前缀后面曾出现的 token 作为候选，再交给 target 验证。

它更像“从当前请求的历史里找可复用片段”，不是让模型理解语义后自由续写。没有重复片段时，就没有可用候选；target 验证仍是必要步骤。

这条路线减少了 draft 权重，但仍需要缓存和候选搜索，也有运行设备、attention backend、并发功能等约束。v1.0.0 文档对 NGRAM 列出 CUDA、DP attention 和 overlap/chunked prefill 限制；其他 release 可能扩大或调整支持范围，部署前要对照当前版本。对于跨请求相似 prompt，不要把 RadixAttention 的前缀 KV 复用和 NGRAM 候选缓存混成一回事：前者复用模型计算状态，后者寻找候选 token，目的和状态不同。

## 31.15 MTP：Multi-Token Prediction

Multi-Token Prediction（MTP，多 token 预测）指模型训练或结构里包含预测多个未来 token 的能力。若目标 checkpoint 和推理框架都支持，就可以用这些 head 或关联模块给推测解码提供候选；这时不一定需要额外加载一个完整小模型。

读者可以按运行流程理解：target 的普通路径生成当前结果，MTP 路径基于已有隐藏状态提出后续位置的预测，验证环节决定哪些预测进入正式序列。具体有几个 head、如何加载、CLI 用 `EAGLE`、`NEXTN` 还是其他名称，要以目标模型和 SGLang release 为准。v1.0.0 官方示例里，MTP 可以通过 EAGLE 风格的参数组合接入；所以“模型有 MTP”不等于“把 algorithm 名改成 MTP 就能启动”。

和独立 draft 模型相比，MTP 可能少一份完整模型权重，但不代表没有临时显存、verify 计算或兼容性成本。不要只根据模型介绍宣称服务已经启用 MTP，启动日志、请求路径和指标都要确认。

## 31.16 Adaptive speculative decoding

固定候选步数对所有请求和并发不一定合适。步数太少时，可能很快接受完却没提出更多候选；步数太多时，后面可能多次被拒绝，浪费 draft 和 verify 资源。Adaptive speculative decoding 根据近期运行结果调整后续轮次使用的步数或候选宽度。

在 SGLang v1.0.0 中，自适应方案有明确范围：官方文档列的是 EAGLE 或 EAGLE3，并要求 `speculative_eagle_topk=1`；不满足时会回到静态设置。它会按 batch 区间跟踪近期接受情况，因此小 batch 的观察不会简单覆盖大 batch 的策略。完整条件和配置应查[对应版本的 adaptive 文档](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/adaptive_speculative_decoding.mdx)。

采用 adaptive 也仍需验证两个问题：调节是否能跟上流量变化，以及变化是否减少了总成本而不是只提高接受长度。压测应覆盖不同 batch 和任务阶段，并观察接受指标、p95/p99、draft 时间与显存；不能把“打开 adaptive”当成自动优化完成。

## 31.17 Speculative decoding 和 scheduler

没有推测解码时，scheduler 为一批请求安排本轮 decode。启用后，每个请求可以有不同数量的候选、不同接受长度和不同临时状态。验证之后，有些请求一次前进多 token，有些只前进一两个；下一轮的有效长度和资源需求也随之改变。

Runtime/scheduler 要协调：

- 哪些请求进入本轮 draft 和 verify。
- 每个请求可以提出多少候选、target 为它们分配多少验证工作。
- 请求接受后如何把输出和 KV/模型状态一并推进。
- 拒绝后的尾部候选如何丢弃、覆盖或从 scratch 空间回收。
- 多个请求接受长度不同后，下一轮如何重新组成 batch。
- streaming、停止条件、请求取消和调度重叠如何对齐。

因此，推测解码不是在 sampler 前加一行“小模型推理”。它改变了 runtime 每轮处理多少 token、每个请求暂存什么、如何确认状态。Scheduler 要在“候选多可能减少 target 轮次”和“候选多增加单轮成本”之间协调。具体是否支持 overlap scheduler 或某个 top-k 组合，按版本和算法查文档；v1.0.0 的 [SpecV2 说明](https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/speculative_decoding.mdx)就列有特定限制。

## 31.18 和 KV cache 的关系

KV cache 保存模型处理过的上下文状态，避免每一步都把全部前文重新计算。推测解码会临时处理还没有正式确认的候选，因此运行时必须区分两类状态：

- **已确认状态**：属于请求正式前缀，可供后续 decode 使用。
- **候选工作区**：为 draft/verify 临时准备；候选被接受后按实现提交相关部分，被拒绝的尾部则要丢弃、回滚或复用缓冲区。

如果用了独立 draft model，它自己的缓存状态也要与 target 的状态区别管理。不同算法、模型架构和 cache 后端可能采用不同的内存布局，不能把这个概念图误读成每个 SGLang 版本都有同名的三套物理 cache。

排查 cache 问题时可沿请求状态走查：候选未确认前是否已被写入正式上下文？拒绝后下一轮是否从 target 确认的前缀继续？请求结束、取消或发生抢占时，临时状态是否被回收？这些比只看 GPU 总显存更接近问题本身。

## 31.19 和 RadixAttention 的关系

RadixAttention / prefix cache 关注相同前缀的 KV 状态能否复用，常用于减少重复 prefill 工作；推测解码关注生成阶段怎样少做 target decode 轮次。一个偏“复用以前算过的上下文”，一个偏“验证本轮候选并多提交几个 token”，目标不同，可能在同一服务中共存。

二者都要遵守请求正式前缀的边界：没被 target 接受的候选不能当成之后请求可以复用的前缀。只让已确认的 token 进入稳定的共享前缀，避免一个请求的临时候选污染其他请求。

组合后的容量也要实测。Prefix cache 可能占用可回收显存，推测路径还需要草稿和验证工作区。开启其中一个之后可用显存和调度余量会变化，不宜只分别看单项 benchmark 后假定组合收益等于两项收益相加。

## 31.20 和 structured output 的关系

Structured output（结构化输出）要求生成符合 JSON Schema、grammar 或工具调用协议。Target 的验证必须遵守当前请求的约束状态；若 draft 提出的 token 不符合约束，候选通常会更难通过，具体接受路径由算法和 runtime 集成决定。

一次接受多个 token 时，grammar 状态也要同步推进；发生拒绝时，状态应回到已接受前缀再处理 target 的纠正 token。并不是所有 speculative 算法、grammar backend 和输出模式都天然兼容，不能看到两个功能分别可用就默认可以同时开启。

上线前至少用真实 Schema 和工具调用轨迹覆盖：结构合法性、状态回滚、停止条件、流式分块，以及拒绝发生在字段名、字符串值、转义字符或结束标记附近的情况。结构合法也不代表内容事实正确或工具权限安全；这些仍由上层验证和授权控制。

## 31.21 和 streaming 的关系

用户通过 streaming 接收输出时，服务端只应发送已经确定的 token。推测轮次可能一次接受多个 token，所以服务端内部每轮前进数量和客户端看到的事件数量不是同一个概念。

用户实际看到的分块还受 server 的发送策略、flush、网络缓冲和客户端读取方式影响。不要仅凭 “accepted tokens/round 增加” 就声称首 token 或每个可见 chunk 更快。

比较开关前后时，测三组量：服务端 TPOT/ITL、客户端收到 token 或 chunk 的时间、首 token 延迟与端到端 p95/p99。如果 token 在服务端较早生成，却在网络层被合并才发送，瓶颈就不在 draft 接受率。

## 31.22 参数调优直觉

先弄清参数控制的是什么，再动参数。SGLang 常见参数名称包括 `speculative-algorithm`、`speculative-draft-model-path`、`speculative-num-steps`、`speculative-eagle-topk` 和 `speculative-num-draft-tokens`；不同算法对这些参数的解释和可用范围可能不同。

- `speculative-num-steps` 常描述 draft 逐步提出候选的深度。
- `speculative-eagle-topk` 常描述每一步保留多少分支。
- `speculative-num-draft-tokens` 常限制一轮验证的候选容量；某些算法把它当作 block size。
- `speculative-draft-model-path` 指向匹配的 draft 权重；不要只改路径不核对 target 与 checkpoint。
- 接受阈值、attention backend、draft 量化等参数会受算法支持范围和正确性语义影响，需按当前文档核对。

这几个量不是同一个“候选数量”旋钮。在树状方法中，深度、分支与验证容量会共同影响计算和显存；在 DFLASH 等块验证路线中，参数语义也可能不同。调试时先记录基线，再一次只改一个因素；首先试模型文档给出的默认/推荐组合，不要把所有值拉到最大。

实用调参顺序：

1. 固定 target/draft revision、硬件、采样参数和请求集。
2. 在无推测模式下记录 TTFT、TPOT/ITL、吞吐、显存与 p95/p99。
3. 按模型 recipe 开一个兼容的推测方案，确认服务实际走到推测路径。
4. 分别测试候选深度/宽度，观察接受长度、接受率、draft 与 verify 耗时。
5. 在代表性并发及长短输出混合下重复测量，检查吞吐收益是否损害尾延迟或其他请求。
6. 只在收益稳定且约束测试通过后灰度，不稳定时保留回滚配置。

## 31.23 关键监控指标

SGLang v1.0.0 源码定义了几个推测相关指标。部署时先确认实际版本确实暴露这些名称，并查看 label、采样窗口和采集方式：

| 指标 | v1.0.0 定义 | 排查时怎么用 |
| --- | --- | --- |
| `sglang:spec_accept_length` | 每次前向的平均接受长度，含 accepted drafts 和 bonus token | 看每轮实际提交的 token 是否变多；它不是接受率 |
| `sglang:spec_accept_rate` | 批次中已接受 draft 数 / 提出的 draft 数 | 看 draft 候选通过比例；高比例不保证净性能提升 |
| TPOT / ITL | 生成阶段 token 延迟指标，依具体 benchmark 口径 | 确认用户等待时间是否改善 |
| Output tokens/s | 请求或整个服务的输出吞吐 | 区分单请求体验和聚合容量 |
| p95/p99 latency | 尾部请求延迟 | 找到平均收益掩盖的慢请求 |
| GPU memory / OOM | 权重、cache、workspace 和并发使用情况 | 判断额外成本是否挤压正常批处理容量 |
| Queue / running requests | 等待和运行中的请求规模 | 区分 decode 收益和排队变化 |

前两个指标的口径来自 [SGLang v1.0.0 metrics collector](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/observability/metrics_collector.py)。其他指标可能由 benchmark、serving dashboard 或业务侧定义，要先确认测量起止点。建议按算法、模型 revision、batch 区间、任务类型和输出长度分桶；总平均值容易把收益与退化互相抵消。

## 31.24 常见性能现象

| 现象 | 先看什么 | 可能的机制 | 下一步 |
| --- | --- | --- | --- |
| 打开后吞吐没有提高 | draft 耗时、verify 耗时、接受指标、batch | 候选通过少、draft 太慢或 target 的多位置验证变重 | 用同一请求集比较成本分项；降低候选宽度或换候选来源 |
| 接受率提高，TPOT 却变差 | target verify latency、并发和显存 | 接受更多，但每轮验证和临时状态也更贵 | 检查高并发下验证成本，减少宽度或改用更合适路径 |
| 平均延迟变好，p99 变差 | 分任务/分 batch 的接受分布、排队和显存 | 一部分请求收益很好，另一部分反复拒绝或拖慢 batch | 分桶，做小流量灰度；必要时调整 adaptive 配置或隔离流量 |
| 单用户快了，服务总吞吐降低 | 聚合 output tokens/s、并发、GPU 利用率 | 单请求少等了，但额外 draft/verify 资源降低了可并发服务量 | 按产品目标决定优化单请求延迟还是集群容量 |
| TTFT 基本没变 | 队列、tokenization、prefill 时间 | 推测方案主要发生在 decode 侧 | 若首 token 是目标，先定位 prefill/queue；同时确认额外开销没拖慢它 |
| 某个任务接受率突然下降 | 模型/template revision、温度、Schema、任务分桶 | 请求分布或采样契约变了，也可能有 draft/target 不匹配 | 对比变更前后的输入与配置；小流量回滚或关闭特定路由 |

看到这些现象先定位阶段，再改参数。不要同时升级模型、切换 draft、换 attention backend 并调 steps；一次改多个变量后很难判断哪个因素造成回归。

## 31.25 OOM 和显存问题

推测解码可能增加显存占用，具体取决于算法和架构。额外用量可能来自独立 draft 权重、draft 的 KV、target 验证用的临时状态、分支候选、CUDA Graph 和 workspace。某些方法复用或压缩这些状态，不能把上面每项都当作固定比例相加。

先判断 OOM 发生在哪里：

- **服务启动即 OOM**：优先检查 target 和 draft 权重、并行布局、graph capture 及静态显存预算。
- **高并发才 OOM**：检查同时运行请求、上下文长度、verify 候选宽度和每轮临时状态峰值。
- **长请求或高拒绝时 OOM**：追踪候选 buffer 是否按预期释放或复用，以及请求取消/抢占后的状态清理。

处理顺序可以是：确认是否选错了不兼容配置；按支持的方式减小 draft/verify 宽度或步数；选择更合适的 draft 路线；限制最大并发或输出上下文，并重新测容量。不要第一反应就随意降低 KV cache 预算，因为这也会减少服务可接纳的请求量，可能把 OOM 转成排队和吞吐回退。

若 OOM 只在 speculative 模式出现，把 speculative 关掉作为对照，确认实际增加的资源和错误时机，再做小幅调整。需要灰度回滚时，同时保留上一个稳定的 server 参数和请求流量分配方案。

## 31.26 什么时候适合开启

适合进入试验的条件：

- 主要问题确实发生在长输出的 decode 等待，而不是队列或 prefill。
- 有与 target 匹配、且当前 SGLang 版本支持的候选来源。
- GPU 显存有余量，服务的并发与 p99 目标允许增加候选验证成本。
- 能用实际任务、采样设置和并发构造基线与对照。

谨慎或不适合的情况：

- 输出通常很短，或请求很快被停止。
- 用户主要抱怨首 token 慢，而瓶颈在排队、tokenization 或 prefill。
- 没有匹配的 draft/checkpoint，或候选在代表性流量里常被拒绝。
- 高并发下 verify 成本挤占正常 batch，导致总吞吐或尾延迟回退。
- 目前没有可靠指标、回滚手段或足够显存验证安全边界。

这些是压测入口，不是自动决策规则。低 temperature、代码、固定格式或重复文本可能让候选更容易被接受，但接受率和净收益都要在目标配置上实测。

## 31.27 和 PD 分离的关系

PD 分离把 prefill 和 decode 放到不同资源池，目的是分别配置和扩展两类工作。推测解码主要改 decode 阶段的执行，因此通常先从 decode worker 的候选来源、显存余量和吞吐来评估。

但 PD 拆分后必须看端到端链路。Decode pool 生成更快，可能把压力传给 prefill 侧、KV 传输、网络或下游 streaming；draft 还可能要从 target 的 prefill 状态取得所需信息。具体状态如何传递、在哪个 worker 生成候选取决于算法和 serving 实现。

所以评估报告要同时列出 prefill 和 decode 两侧：各自的排队、利用率、TPOT/TTFT、KV 传输耗时和端到端 p95/p99。不能只凭 decode 单机速度断言 PD 集群整体容量增加。需要适用矩阵时，查该版本对 speculative algorithm 与 PD 模式的兼容性。

### 31.27.1 MTP、EAGLE、NEXTN 与 DSpark：draft 来源要分层

这些名字回答的问题并不完全相同：

- **EAGLE/EAGLE3**是不同候选路线：原始 EAGLE/EAGLE2 在 target 特征上做 draft，EAGLE3 直接预测 token 并融合 target 多层特征；实际服务仍要匹配 checkpoint 和 runtime。
- **MTP**描述模型本身的多 token 预测能力。它可能作为推测流程里的候选来源，但不是每个 MTP 模型都使用相同服务参数。
- **NEXTN**常是模型或 runtime 对某类下一 token/多 token候选模块的命名。SGLang 参数文档曾把 NEXTN 作为 EAGLE 的别名列出；部署时要以目标 release 的命令和模型 recipe 为准。
- **DSpark**是 SGLang 支持的一条置信度驱动、可调整 verify 窗口的推测路线。SGLang 团队的[工程文章](https://www.lmsys.org/blog/2026-07-06-dspark-sglang/)说明它将块候选与按置信度安排验证结合；其 checkpoint、目标模型和设置需要配套，不是给任意模型加一个参数就能通用启用。

面试官问“它们是不是几种不同大小的 draft model”，可以回答：不是。名字有的指候选来源，有的指模型训练/结构能力，有的指一套候选生成与验证策略，还有的可能是 CLI 别名。比较它们应统一看候选如何产生、target 如何验证、需要哪些额外权重或状态、哪些请求和并行配置受支持，以及在同一基线下的净收益。

## 31.28 常见误解

**误解一：小模型负责最终回答，target 只在出错时兜底。**

不是。候选只有按 target 的验证规则通过后才提交。Draft 不是最终答案的质量裁判。

**误解二：输出完全一样，所以任何实现都不改变采样行为。**

不对。精确分布保证依赖对应的验证和纠错规则；它不是所有近似接受策略的自动属性。随机输出也不保证相同随机种子下逐字相同。

**误解三：接受率高，就肯定更快。**

不一定。draft、verify、调度、显存和通信都有成本；需要看 TPOT、吞吐和尾延迟。

**误解四：temperature 越低，收益一定越大。**

这是可能的相关因素，不是服务保证。target/draft 的匹配、任务和采样方法都可能改变接受结果。

**误解五：开启后应该主要看到 TTFT 下降。**

通常它优先影响 decode。若 TTFT 是目标，要先定位排队和 prefill。

**误解六：算法名和启动参数长期稳定。**

不对。模型支持、硬件限制和 CLI 随版本变化；上线记录必须包含 SGLang 版本和模型 revision。

## 31.29 面试官会怎么问

**问：推测解码为什么可能减少用户等输出的时间？**

答：普通 decode 每个请求要多次顺序运行 target。推测解码先以较低成本提出多个候选，再让 target 集中验证；候选通过时，一轮 target 工作能提交多个 token。收益来自少做 target 轮次，前提是候选来源和验证成本合算。

**问：怎么保证最终输出符合 target？**

答：target 验证候选。Greedy 路径要保留 target 的确定选择；随机采样要用匹配的接受与拒绝纠错规则，才保持 target 的采样分布。还要核对当前实现是否用了近似接受策略。

**问：线上发现开启后 p99 变差，你先做什么？**

答：先用相同请求集确认 TPOT、p99 和聚合吞吐的基线及变化，再按任务和 batch 分桶看接受长度/率、draft 和 verify 耗时、显存和排队。若问题只在某类请求或高并发发生，缩小灰度、调小候选预算或关闭该流量的 speculative 路径，再单变量复测。

**问：为什么不能只看接受率？**

答：接受率只说明候选通过的比例，不包括 draft 本身有多慢、target 每轮验证多贵，以及额外显存是否减少了可并发请求。最终判断要看用户延迟和服务吞吐。

**问：你会怎样做 A/B？**

答：固定模型、prompt、输出上限、采样参数、硬件、SGLang revision 和并发，只改变推测配置；先暖机，再跑足够请求，报告同一统计口径的 TTFT、TPOT/ITL、p95/p99、output tokens/s、显存和接受指标，并保留关闭推测的回滚配置。

## 31.30 标准回答模板

如果面试官问“你怎么评价 serving 系统里的 speculative decoding”，可以这样回答：

> 推测解码主要针对长输出阶段的 target decode 成本。它让一个较便宜的候选来源先提出多个 token，再由 target 检查。Target 接受的部分才成为正式输出，发生拒绝时按当前算法的规则纠正或继续生成。经典的精确 speculative sampling 可以在正确的接受和补样本规则下保持 target 的采样分布；不能把这个保证外推到所有近似接受策略。
>
> 是否值得开要看候选来源是否匹配、接受长度和 draft/verify 开销、显存以及流量并发。我的压测会固定模型、硬件、请求集和采样设置，对比无推测基线和候选配置，观察 TPOT/ITL、单请求速度、聚合吞吐、p95/p99、GPU memory、接受长度与接受率。若指标变差，会按任务和 batch 分桶，区分 draft 太慢、接受率低、verify 过重、显存挤占或非 decode 瓶颈，再小范围调参或回滚。具体算法和参数要以部署的 SGLang release 和模型 recipe 为准。

这段回答不需要假装已经在某个生产环境部署过。若没有真实项目经历，可以明确说“我会按这套方法验证”，并解释为什么这些指标和对照能区分问题原因。

## 31.31 小练习

1. 沿“订单 381：退款”这个已确认前缀，手工走一轮三个候选：前两个接受、第三个拒绝。写出哪些 token 能提交、拒绝后哪些候选必须丢弃。
2. 解释 `sglang:spec_accept_length` 与 `sglang:spec_accept_rate` 的区别。为什么一个可能包含 bonus token，而另一个以提出的 draft token 为分母？
3. 为一条目标 API 设计 speculative A/B：列出固定项、对照项、请求集、并发区间和必须报告的指标。
4. 有一项长输出服务显示接受率上升，但 p99 和 OOM 也上升。请提出排查顺序，并说明每一步要区分哪种机制。
5. 假设目标业务是低延迟、短输出的 FAQ。讨论先优化 prefill、排队还是 speculative decode，并指出还需要哪些观测数据。
6. 看当前部署的 SGLang 参数帮助和模型 recipe，确认某个 draft 路线是否与 target、GPU 和并行配置兼容。把验证到的版本与限制记录下来。
7. 说明 grammar constrained output 与 speculative decoding 同时开启时，除了 JSON 合法性还要验证哪些状态和流式边界。

## 31.32 本章总结

推测解码的完整路径是：候选来源读取已确认前缀并提出 token，target 检查候选，运行时接受一段、处理拒绝位置，再把确定结果提交给请求、cache 和 streaming。它试图用额外 draft/verify 工作减少昂贵的 target decode 轮次。

候选来源可以是 EAGLE/EAGLE3、MTP、独立 draft、NGRAM 或与 checkpoint 配套的块候选方法；各方案的内存、兼容性、调度和验证方式不同，名称和支持矩阵也随版本变化。面试时要讲机制与验证方法，不能只背算法名单。

生产判断要回到业务目标：先确认瓶颈是否在 decode，再用同一模型、硬件、采样设置和请求流量与无推测基线比较。接受指标用来解释候选表现；TPOT/ITL、聚合吞吐、尾延迟、显存与 queue 才能说明服务是否整体受益。部署后保留灰度和回滚方案。

下一章转向 multi-turn、tool use 和 agent serving：当一次请求不再是单轮文本生成，推理服务还要维护哪些状态、工具交互和执行边界？

## 本章面试题

**Q1：Speculative Decoding 的核心流程是什么？**
回答要点：draft/小模型/草稿头/候选 token 快速生成多个候选→目标模型并行验证/接受匹配前缀→拒绝则回退/修正/采样→输出接受 token 并继续；依赖目标验证保证分布近似/精确（按算法），提升 decode 吞吐需接受长度/成本/批/KV/实现支持。

**Q2：为什么 speculative decoding 能加速 decode？**
回答要点：目标模型 decode 受显存带宽/延迟限制，单步算力未充分利用；draft 提供多候选后目标一次前向并行验证多个位置，提高有效 token/step，但需 draft 成本/接受率/验证开销/批/KV/额外显存；不是所有模型/负载/设置都加速。

**Q3：草稿生成有哪些方式：小模型、EAGLE/特征、MTP/多 token 头？**
回答要点：独立 draft 模型 token 级；EAGLE/特征级草稿/草稿头；模型自带 MTP/NEXTN/多 token 预测头；不同输入/状态/训练/成本/接受率；需要与目标模型/权重/采样/模板/词表/兼容/验证；不保证同分布/质量/加速。

**Q4：SGLang 中 speculative decoding 的典型角色/接入点？**
回答要点：作为 runtime/scheduler/worker/模型执行里的候选生成-验证流程，可能集成 EAGLE/草稿模型/MTP/多 token 头、批/调度/采样/流式/约束；具体支持/接口/版本不同；需目标/draft 权重、采样参数、KV/状态、batch/资源、统计/兼容/回滚。

**Q5：Draft 模型/头为什么可能降低质量或无法接受？**
回答要点：Draft 与目标分布不一致/训练不足/采样温度不匹配/语言/格式/上下文；目标拒绝多/接受少，加速无效甚至拖慢；draft 误差/质量/安全/资源/权重/版本/兼容；需目标验证/采样策略/接受阈值/回退/质量回归，不盲信草稿。

**Q6：Acceptance Length 由哪些因素决定？**
回答要点：Draft 质量/任务/温度/采样/top-k/p/长度/候选数/目标模型一致性/训练/领域/上下文/提示/多轮/工具/格式/词表/模型规模；目标验证/拒绝/回退/批/调度/资源也影响；需按分布/领域/温度/模型版本测，不能只报峰值。

**Q7：推测解码的额外开销/显存/批处理影响是什么？**
回答要点：Draft 模型/头权重/激活/KV/候选/验证/重复前向/采样/调度/批/KV/状态/通信/CPU；小 batch/长输出/高接受率/目标瓶颈有利，批大/目标计算饱和/接受低/约束/工具/显存不足可能负收益；需目标硬件/负载/参数测。

**Q8：Speculative decoding 与投机采样质量保证有什么关系？**
回答要点：按算法设计，接受-拒绝/修正分布可保持目标分布/近似（需正确实现/采样/温度/概率）；近似/训练头/草稿/截断/约束/批量/KV/数值/版本可能引入偏差；质量/安全/确定性/随机性需测试，不能假设“验证过=完全等价”。

**Q9：怎样在 SGLang/runtime 中测 speculative 收益？**
回答要点：固定目标/草稿/模板/权重/硬件/解码/SLO/输入输出，比较无/有 speculation 的接受长度/每步 token/吞吐/TTFT/TPOT/p95/显存/KV/成本/质量/失败；覆盖任务/温度/长度/批/约束/多轮/取消；负载/实现/版本/回滚。

**Q10：面试中怎样回答推测解码的适用条件？**
回答要点：先讲 draft→目标验证/接受/回退/分布保证；给收益条件（decode 受限、draft 接受率高、额外开销小、显存/批可容纳）与风险（质量/兼容/约束/工具/显存/版本）；说明测量/回滚/不保证通用加速。
