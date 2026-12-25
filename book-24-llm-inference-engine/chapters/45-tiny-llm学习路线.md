# 第 45 章：tiny-llm 学习路线

上一章用 nano-vLLM 学了一个小型 serving engine 的内部结构。本章换一种学法：从一段最简单的模型生成代码开始，逐步看它怎样增加 KV Cache、批量调度和分页管理，最后成为一个小型 serving engine。

先把路线说清楚：tiny-llm 是一个面向系统工程师的动手课程，基于 MLX 和 Apple Silicon 环境，从矩阵与模型组件一路做到推理 serving。它的课程顺序已经更新为四周：第一周从矩阵到文本；第二周优化单请求；第三周搭建 mini-vLLM；第四周扩展到 coding agent。[tiny-llm 官方 README](https://github.com/skyzh/tiny-llm/blob/main/README.md)

读这套课程时，先追一条真实的请求路径：用户输入如何变成 token，模型怎样处理 prompt，后续生成怎样复用已经算过的 KV，多个请求怎样共享执行机会，KV 空间又怎样被管理。这样每个新技术都有明确的工程问题作为背景。

## 45.0 本讲范围与资料

本章按照检索日的官方课程路线讲解，从模型组件和单请求生成，逐渐走到多请求调度、chunked prefill 和 paged KV Cache。课程中的 Week 3 页面目前带有持续审核标记，章节顺序和实现细节可能继续调整；动手前请查看你固定版本的仓库和课程页面。[课程前言](https://skyzh.github.io/tiny-llm/preface.html)；[Week 3 概览](https://skyzh.github.io/tiny-llm/week3-overview.html)

本章帮助读者理解机制与项目边界，不要求照抄某个 commit 的函数名。tiny-llm 使用 MLX 和 Apple Silicon；如果你的学习设备不同，应先核对课程的环境要求、可用模型和替代路径。课程代码与发布状态、模型配置和 benchmark 都以当前仓库版本为准。

## 45.1 本章目标

读完本章后，你应该能够：

1. 解释 tiny-llm 和 nano-vLLM 各自适合学习什么。
2. 按当前课程顺序从模型算子走到 serving，而不是从目录里随意跳读。
3. 用普通语言说明 Attention、RoPE、GQA、RMSNorm 和 MLP 在推理中分别做什么。
4. 追踪一轮 generate，说明 KV Cache 为什么能省掉重复计算。
5. 区分权重量化、FlashAttention、Continuous Batching、Chunked Prefill 和 Paged KV Cache 各自解决的问题。
6. 设计一组可复现的小实验，用 TTFT、TPOT、资源占用和错误行为解释改动结果。
7. 在面试中用项目证据说明自己读懂了哪些路径、验证了哪些效果。

## 45.2 tiny-llm 和 nano-vLLM 的区别

这两个项目都能帮助你学推理系统，但进入问题的方向不同。

| 项目 | 学习起点 | 最适合追的问题 |
| --- | --- | --- |
| tiny-llm | 模型组件和单请求生成 | 算子、KV、内核和调度优化是怎样逐步加入的？ |
| nano-vLLM | 小型 engine 的整体骨架 | 一个请求怎样在 API、Sequence、Scheduler、Block Manager 和 Model Runner 之间流动？ |

tiny-llm 的课程会先让你实现模型组件，再补单请求缓存和优化，之后搭建 mini-vLLM。nano-vLLM 则更适合快速看到一个轻量 engine 如何把入口、请求状态、调度和模型执行组合起来。

两者可以配合学习：先用 tiny-llm 理解“某项 serving 优化为什么出现”，再用 nano-vLLM 看“类似能力在 engine 里由哪些模块协作”。不要把它们理解为生产框架的完整替代品。

## 45.3 tiny-llm 的课程式结构

当前课程有四个阶段，结构比旧版路线更完整：

| 周次 | 主题 | 读完要能解释什么 |
| --- | --- | --- |
| Week 1：From Matmul to Text | 从矩阵和模型组件生成文本 | Attention、RoPE、GQA、归一化、MLP 如何组成一次生成 |
| Week 2：A Faster Single Request | 优化一个请求的推理 | KV Cache、权重表示、Decode matvec、Prefill kernel 怎样影响成本 |
| Week 3：Build a Mini vLLM | 支持并发请求和分页 KV | Continuous Batching、Chunked Prefill、Paged KV、分页 Attention 如何协作 |
| Week 4：Build a Coding Agent | 将模型接入受限的工具流程 | 请求之外的会话状态、工具执行、证据和上下文管理如何工作 |

Week 1 到 Week 3 是从模型到 serving 的主要路径；Week 4 是在模型能力之上做应用编排。课程 README 当前仍提示部分内容处于审核或逐步发布中，因此按自己正在学习的 commit 和页面状态安排时间。[官方 README](https://github.com/skyzh/tiny-llm/blob/main/README.md)

## 45.4 推荐阅读顺序

先把 Week 1 的一次生成跑通并看懂，再进入 Week 2 的单请求优化，之后读 Week 3 的多请求和 KV 分页。Week 4 可以放在主线之后，当作应用层扩展。

1. 看环境说明、README 和课程路线，固定仓库 commit。
2. Week 1：读 Attention、RoPE、GQA、RMSNorm、MLP、模型组装、Generate 和 Sampling。
3. Week 2：先读 KV Cache，再看权重打包、量化矩阵向量计算、Prefill 矩阵优化和融合算子。
4. Week 3：按课程顺序读 Continuous Batching、Chunked Prefill、Paged KV、Direct Paged Attention 和 Paged FlashAttention。
5. 每学一阶段就画状态变化、记录指标，并对照前一阶段做差异比较。
6. 最后再学 Week 4 coding agent，区分模型生成和模型驱动的工具执行。

当前课程把 Week 2 的一些优化放在单请求路径里，Week 3 才进入 mini-vLLM。不要再按旧版的“第三周同时学 paged attention、MoE、RAG、Agent”等顺序安排学习。官方课程序言会说明哪些是当前主线、哪些只是历史路线。[课程序言](https://skyzh.github.io/tiny-llm/preface.html)

## 45.5 第一阶段：从 Attention 开始

先用一个直观问题理解 Attention：**模型生成当前 token 时，需要从之前的 token 中找哪些信息？**

每一层会把输入变成几类向量：Q 用来表达当前 token 正在找什么，K 用来标记历史 token 的信息，V 则提供被取回的内容。Attention 根据当前 Q 和历史 K 的相关程度，组合对应的 V，再把结果交给后续层。

第一次读代码时，先看数据形状和流程：

- prompt 里的多个 token 如何一起进入模型；
- 每个 token 如何产生 Q、K 和 V；
- causal mask 如何阻止 token 查看未来位置；
- Attention 的结果如何回到后续网络层；
- Prefill 和单 token Decode 的输入长度有什么不同。

不必一上来推公式。先拿两个或三个 token 画出“当前 token 可以查看哪些历史 token”，再沿代码找输入、mask 和输出。这样你会看到 KV Cache 为什么可以保存历史 K/V。

## 45.6 第二阶段：RoPE 和位置

模型除了要知道前面有哪些 token，还要知道它们的先后位置。RoPE 是把位置信息融入 Attention 使用的 Q/K 表示的一种方式。

对 Serving 工程师来说，最实用的问题是：**接着已有上下文生成时，新 token 的 position 怎样保证连续？**

如果 prompt 已经处理了 1,000 个 token，后续 Decode 不能把新 token 当成位置 0。Chunked Prefill 把 prompt 拆段时，每一段的起始位置也必须接在前一段后面。Prefix/KV 复用时，恢复出的缓存长度也要和模型收到的位置一致。

读代码时找 position 的来源、传递路径和 cache offset 检查。遇到输出异常时，位置错位是值得检查的原因之一，但还要结合输入 token、KV 内容和模型配置一起定位。

## 45.7 第三阶段：Grouped Query Attention

GQA 让多个 Q head 共用较少的 K/V head。可以用一个简单例子理解：如果有 32 个 Q head、8 个 KV head，那么每 4 个 Q head 可以共享一组 K/V。这样历史 K/V 所需的存储量会少于“每个 Q head 都有独立 K/V”的设计。

对服务系统而言，这会影响两个地方：一是更长上下文或更多并发请求时 KV Cache 的容量；二是 Decode 每轮要从内存读多少历史 K/V。更少的 KV head 往往意味着更小的缓存和更少的数据读取，但最终效果仍取决于模型结构、硬件和实现。

读课程实现时看 Q head 数、KV head 数、映射关系和 Attention 如何复用 K/V。不要把“GQA 省 KV”说成“整个模型推理成本按同一比例下降”：权重、MLP、调度和通信也会影响端到端成本。

## 45.8 第四阶段：RMSNorm 和 MLP

RMSNorm 和 MLP 是每层模型计算的一部分。它们不像 Scheduler 一样管理请求，但会影响一次模型执行用了多少计算和内存带宽。

可以按这几个问题读：

- 模型层在 Attention 前后怎样做归一化？
- MLP 是否由多个投影和激活组成？
- 中间维度比输入宽多少？
- 权重从模型文件怎样加载到这些层？
- Prefill 和 Decode 是否都要执行这些计算？

这会帮助你把“服务慢”拆成不同根因。长 prompt 可能让 Attention 工作变重；Decode 每步还要走各层投影和 MLP；量化某些权重可能减少权重内存或数据读取，但不会自动解决 Scheduler 排队或远程检索延迟。

## 45.9 第五阶段：组装 Qwen-like 模型

单个算子能运行，还需要按模型配置把它们串成完整网络。把一次 forward 想成这条路径：

```text
token IDs
  -> embedding
  -> 多层 decoder block
       -> Attention 与位置处理
       -> 残差和归一化
       -> MLP
       -> 残差和归一化
  -> 输出层产生 logits
```

阅读模型组装代码时，跟踪模型配置、权重加载、每层的输入输出和 Attention 收到的 position/KV 信息。再确认模型给出的 logits 对应哪个位置，后面由谁采样出下一个 token。

这一步的工程价值是把小算子放回真实请求路径。之后优化 Attention、权重或 KV 时，你要知道它影响了完整 forward 的哪一段。

## 45.10 第六阶段：Generate Response

Generate 是最简单的自回归循环。模型先处理 prompt，产生一个 token；程序把这个 token 接到当前序列，再运行下一步，直到达到结束条件。

```text
接收 prompt
  -> tokenize
  -> 处理 prompt
  -> 产生下一个 token
  -> 更新当前序列
  -> 继续生成，直到结束
```

第一版可以让模型每一步都重新处理完整上下文。这样容易理解，却会反复做已经完成的工作。读代码时要找：第一次 forward 输入什么、生成 token 后更新了哪些状态、EOS 和最大输出长度在哪里检查。

注意模型 forward 不等于 Serving。这个最小循环还没有解决多个请求如何共享 GPU、长输入如何公平调度、缓存如何回收和客户端怎样持续收 token。

## 45.11 第七阶段：Sampling

模型输出 logits，也就是每个候选 token 的分数。Sampling 决定怎样从这些分数选出实际输出的 token。

先理解两种常见选择：贪心方式每次选分数最高的 token；随机采样会按调整后的概率选择候选。Temperature、top-k、top-p 等参数会改变候选分布或范围。

在服务里，每个请求可能有不同配置。因此要看 sampling 参数怎样随请求传递，是否正确处理不同请求的参数、随机种子、停止 token 和最大生成长度。若同一批里参数不同，不能让一个请求的配置意外影响另一个请求。

## 45.12 第八阶段：KV Cache

KV Cache 用来保存已经处理过 token 的 K/V。没有缓存时，生成下一 token 要再次处理此前的上下文；有缓存后，prefill 阶段先处理 prompt 并保存每层 K/V，之后 Decode 主要处理新 token，把新 K/V 接到已有缓存。

当前课程的 Week 2 从每个请求拥有自己的 dense KV Cache 开始。这种布局容易理解：每层维护一段按序增长的 K/V。你可以先检查同一 prompt 在有缓存和无缓存情况下，输出是否满足预期，再记录生成各 token 所需的时间。

特别注意 offset：模型认为新 token 的 position、调用方记录的已缓存长度、KV Cache 实际长度必须一致。课程的 [KV Cache 章节](https://skyzh.github.io/tiny-llm/week2-01-kv-cache.html)也把这条一致性作为实现要求。

## 45.13 第九阶段：量化 Matmul

当前 Week 2 的量化路径主要围绕模型权重和投影计算展开。量化是用更紧凑的数值表示权重，再在模型执行时完成对应的矩阵计算；具体精度、打包格式和 kernel 以课程当前 checkpoint 为准。

课程把单请求 Decode 的量化矩阵向量计算，与 Prefill 的矩阵计算优化分开讲。原因很直观：Decode 每次通常只推进少量 token，权重读取方式与处理长 prompt 时的大批计算不同。同一个模型算子，输入形状不同，合适的 kernel 也可能不同。

读这部分要分清三件事：权重怎样存、何时解码或参与计算、结果质量怎样检查。权重量化和 KV Cache 量化不是同一件事；做了权重量化也不代表 KV 占用自动下降。

## 45.14 第十阶段：FlashAttention

FlashAttention 关注 Attention 的内存读写。朴素实现可能先把大量 token 两两比较的中间分数存到显存，再继续做后续计算；长 prompt 下，这些中间数据会很大。

分块 Attention 按小块读取 Q/K/V，边处理边累积结果，避免长期保存完整的中间分数矩阵。这样减少内存流量，但实现必须保持与原始 Attention 一致的 mask、位置和精度语义。

当前 tiny-llm 路线里有 Week 2 的 tiled prefill attention，也有 Week 3 直接读取 paged KV 的 Paged FlashAttention。它们的接口和适用形状不同。读时先看哪种输入能走快速路径、其他形状怎样回退，再看课程的匹配 workload 如何比较；不要因为名称里有 FlashAttention 就假设所有请求都走同一个 kernel。[Week 3 官方概览](https://skyzh.github.io/tiny-llm/week3-overview.html)

## 45.15 第十一阶段：Continuous Batching

一次只服务一个请求时，GPU 可能在请求之间空等；把很多请求一次性绑成固定 batch，又会让短请求等长请求。Continuous Batching 的思路是每轮执行时重新看等待队列和正在生成的请求，按可用资源组成下一批工作。

当一个请求完成，它占用的执行位置可以让等待中的请求进入后续轮次。不同请求可以在不同时间到达，也可以在不同 token 数时结束。

看实现时追这些事件：新请求何时进入等待队列、何时能参加 Prefill、Decode 每轮如何选序列、完成请求何时退出、KV block 什么时候释放。再测不同长度请求混合时的 TTFT、TPOT 和资源使用，才能解释调度策略造成了什么变化。

## 45.16 第十二阶段：Chunked Prefill

长 prompt 需要较多计算。如果把它作为一个不可打断的大任务执行，其他正在生成的请求可能等待较久。Chunked Prefill 把 prompt 分成若干段，让 scheduler 可以在合适的边界安排其他 Decode 工作。

拆分后要保持三件事：每个 chunk 的位置连续；前面 chunk 写入的 KV 可供后续 chunk 和 Decode 使用；请求尚未完成 Prefill 时不能误当成完整上下文进入最终生成阶段。

chunk 越小，调度器更容易插入其他请求，但也会增加分段和调度开销；chunk 越大，单次任务更长。实验时对比几种设置下的 TTFT、TPOT 高分位、吞吐和长短请求间的公平性。具体最佳设置取决于硬件、请求分布和调度规则。

## 45.17 第十三阶段：Paged Attention

KV Cache 会随着请求变长而增长。若每个请求都预留一整段连续大空间，容易浪费显存，也难以让不同长度、不同生命周期的请求灵活共享容量。Paged KV 把缓存拆成固定大小的页，由页表记录一个请求的 token 位置对应哪些物理页。

这里有两个相关但不同的学习目标：

1. **Paged KV 管理**：怎样分配页、维护页表、追加新 token、释放或复用页面。
2. **Paged Attention**：Attention kernel 怎样按页表直接读取散布的 KV 数据。

当前 Week 3 先建立共享 paged KV pool，并用简单方式把页收集起来验证映射；之后学习直接在 Attention 中读取这些页，再学习长 prompt 的 paged FlashAttention。这个顺序很实用：先证明页表和数据位置正确，再优化读取路径。[Week 3 官方概览](https://skyzh.github.io/tiny-llm/week3-overview.html)

## 45.18 tiny-llm 和本书章节映射

| tiny-llm 主题 | 对应本书主题 | 看代码时关注 |
| --- | --- | --- |
| Attention、RoPE、GQA | Transformer 与推理执行 | shape、mask、位置和 KV heads |
| Generate、Sampling | 最小推理循环与采样 | token 如何产生、更新和结束 |
| KV Cache | KV 生命周期 | prompt 如何缓存、Decode 如何续写 |
| Quantized Matmul | 推理性能优化 | 权重表示、kernel 路径和质量检查 |
| Tiled/Paged Attention | Attention 内存优化 | tile、页表和回退路径 |
| Continuous Batching | 请求调度 | waiting/running 和每轮 batch |
| Chunked Prefill | 长 prompt 调度 | chunk 位置与 P/D 交错 |
| Week 4 Coding Agent | 应用编排 | 工具调用、状态和证据如何围绕模型生成组织 |

这张表帮助你把课程主题映射到书中已学机制。实际课程页面的周次和实现顺序可能变化，先看当前课程概览再对照。

## 45.19 适合做的改造练习

做实验前先固定模型、设备、prompt 和输出长度、并发量及版本。先记录基线，再一次只改一个变量。

1. **画一次生成的时间线。** 记录请求进入、prefill 开始/结束、首 token、后续 token 和完成时间，区分等待与执行。
2. **对照有无 KV Cache。** 使用同一个 prompt 和模型，确认输出路径、offset 和缓存长度一致，再测上下文变长后的时间变化。
3. **比较权重与执行路径。** 记录量化权重大小、Decode matvec 和 Prefill 路径的输入形状、输出质量和延迟。
4. **检查 GQA 缓存布局。** 根据模型配置计算 Q/KV head 的对应关系，确认每层 cache 实际保存哪些 K/V。
5. **分析 Continuous Batching。** 混合短长请求，记录每轮有哪些序列参加、等待时间和完成后的资源回收。
6. **比较 Chunked Prefill。** 在固定流量下对比不同 chunk 策略的 TTFT、TPOT 高分位和吞吐。
7. **追踪 Paged KV。** 观察申请、页表更新、追加、释放和复用，覆盖正常完成、取消和空间不足路径。
8. **检查 Paged Attention 回退。** 找出哪些形状能走直接分页 kernel，哪些仍走其他路径。
9. **把 Week 4 单独作为应用练习。** 观察工具调用怎样改变会话状态，区分模型生成、工具副作用和结果验证。

结果要写明设备、模型、版本、prompt 分布和对照方案。一次小样本跑得更快，不足以证明生产吞吐或服务质量普遍提升。

## 45.20 适合写进简历的项目描述

简历应写你实际实现和验证的内容，可以按下面格式组织：

```text
基于 tiny-llm 固定版本实现/改造了 [具体机制]，覆盖 [对应请求路径或模块]；在 [设备、模型、输入输出分布和并发] 条件下对照 [基线]，测量 [TTFT、TPOT、吞吐、内存或质量指标]，发现 [实际结果和适用边界]。
```

例如，只有确实完成测量时，才能写：

```text
在 tiny-llm 中实现 chunked prefill 实验，记录 chunk 位置、KV 长度与 scheduler 决策；使用固定模型和混合长短 prompt，对比统一 Prefill 与分块策略的 TTFT、TPOT p95/p99 和完成请求数，并分析长请求等待与短请求响应之间的取舍。
```

面试官可能会继续问：你如何保证对照公平、是否重复运行、输出质量怎样验证、不同请求长度下结果是否一致。把这些细节准备好，简历项目才经得起追问。

## 45.21 常见误区

**沿用旧版周次安排。** 当前课程已调整为四周，Week 2 和 Week 3 的内容也有变化；先看当前 README、课程前言和页面状态。

**把 MLX 当成可在所有 GPU 上直接运行的通用后端。** 课程针对 Apple Silicon/MLX 环境。其他平台要核对可用运行时和课程替代路径。

**把权重量化、KV Cache 和 KV 量化混成一件事。** 权重量化改变模型权重表示；KV Cache 复用已算出的中间状态；KV 量化改变缓存数据精度。一个功能不会自动带来另一个功能的效果。

**看到 FlashAttention 就假设所有输入都走快速 kernel。** 不同形状可能使用不同实现或回退；读实际路由和支持范围。

**只看能否生成文本。** 还要看延迟拆分、KV 内存、队列、并发和完成条件。

**把 Week 4 Agent 课程当作 serving runtime。** Agent 是模型之上的应用流程，不替代前面学的推理执行和服务调度。

**把课程 benchmark 当成生产保证。** 课程结果只说明指定版本和条件下的观察，应自己固定模型、设备和请求做对照。

## 45.22 面试官会怎么问

### 45.22.1 问：tiny-llm 适合学什么？

说明它能让你从模型组件、单请求生成一路追到缓存、内核、批处理和 KV 分页；再补充它的运行环境和课程状态，避免把教学路径说成生产能力。

### 45.22.2 问：tiny-llm 和 nano-vLLM 怎么配合学习？

tiny-llm 帮你理解各项机制为什么出现、计算和内存路径怎么变；nano-vLLM 帮你看这些机制怎样放进 engine、scheduler 和 block manager 的模块结构。

### 45.22.3 问：KV Cache 和权重量化分别解决什么问题？

KV Cache 避免生成后续 token 时重算整个 prompt 的历史状态；权重量化用更紧凑的表示保存/读取模型参数。它们作用在不同数据上，改善的瓶颈也不同。

### 45.22.4 问：Chunked Prefill 为什么有用？

它将长 prompt 拆段，让 scheduler 有机会在段与段之间安排其他请求，从而减少长 Prefill 持续占用执行资源的影响；代价是位置、KV 和调度需要处理得更仔细。

### 45.22.5 问：怎样证明一个 serving 优化有效？

固定模型、设备、请求分布和资源预算，说明指标定义，比较 TTFT、TPOT 高分位、吞吐、错误和内存使用，再按请求长度检查谁得益、谁受损。

## 45.23 标准回答模板

如果面试官问“你怎么通过 tiny-llm 学推理系统”，可以这样回答：

```text
我会先固定课程版本和环境，再沿四周主线学习。Week 1 从 Attention、RoPE、GQA、归一化和 MLP 走到模型加载、generate 和 sampling，重点看一次请求里的 token、position 和 KV 信息怎样流动。

Week 2 在单请求路径上加入 KV Cache，并观察权重表示、Decode 矩阵向量计算和 Prefill kernel 的变化。这里我会分清缓存复用和权重量化：一个减少重复历史计算，一个改变权重存储和读取方式。

Week 3 再把系统扩展到 Continuous Batching、Chunked Prefill 和 Paged KV。先验证每轮请求状态和页表正确，再看 Attention 如何直接读分页缓存。Week 4 的 coding agent 是应用层扩展，我会和 serving runtime 的学习目标分开。

项目实验会固定模型、设备和请求分布，记录 TTFT、TPOT、吞吐、KV 占用和错误，再按长短请求分析取舍。tiny-llm 帮我从底层理解优化动机，nano-vLLM 帮我理解这些能力怎样组织成 engine 模块。
```

## 45.24 小练习

1. 用一段普通语言解释 Attention 如何让当前 token 利用历史信息。
2. 说明 Prefill 拆 chunk 时为什么必须保持 position 连续。
3. 用一个小的 Q head/KV head 数量例子说明 GQA 如何减少 KV 保存量。
4. 画出有 KV Cache 和无 KV Cache 时的 generate 路径。
5. 解释权重量化与 KV Cache 分别影响哪类数据和瓶颈。
6. 画出一个短请求与长请求共享 Continuous Batching 的状态变化。
7. 设计一份 chunked prefill 对照实验，写明输入分布、TTFT/TPOT 指标和停止条件。
8. 解释为什么 paged KV 正确不代表 paged Attention kernel 已经实现。
9. 写出 tiny-llm 和 nano-vLLM 的互补学习路线。
10. 选一个自己实现过的改动，按面试回答说明代码路径、测量方法和结果边界。

## 45.25 本章总结

tiny-llm 当前课程从模型组件和单请求生成开始，接着优化 KV 与单请求执行，再引入连续批处理、分块 Prefill 和分页 KV，最后扩展到 coding agent 应用流程。

每一阶段都对应一个工程问题：模型怎样处理位置和历史信息；Decode 怎样避免重复计算；模型权重和 Attention 怎样减少数据搬运；多个请求怎样共享 GPU；KV Cache 怎样避免连续大块分配带来的浪费。

读者掌握这条路线后，应能从实际代码解释每种优化改了哪段请求路径、依赖哪些状态、如何验证收益和边界。tiny-llm 让你看清机制怎样逐步长出来，nano-vLLM 让你看清 engine 模块怎样组合起来。

下一章将继续看 `mini-sglang`，重点转向 runtime 调度、Prefix Sharing 和结构化生成等系统能力。

## 45.26 研究证据记录

课程版本、官方来源和未验证边界见[研究记录](../../research/book-24-llm-inference-engine/book24-tinyllm-learning-route-evidence-2026-12-09.md)。

## 本章面试题

**Q1：tiny-llm 适合学什么？**
回答要点：小型/教学 LLM 推理实现，强调从基础 CUDA/kernel/模型/KV/批/请求到服务或优化的核心机制；适合理解张量/attention/KV/调度/批/显存/性能路径；具体语言/支持/功能看仓库/版本/README，不能假设与 vLLM/SGLang 同。

**Q2：tiny-llm 与 nano-vLLM 怎么配合学习？**
回答要点：nano-vLLM 偏 vLLM 风格调度/KV/块/连续批/请求/engine；tiny-llm 可能偏 kernel/算子/最小模型/KV/生成/测量与服务基础；按目标补短板/对照机制/相同请求走两条路径；不要重复读同构部分/只看代码不动手；以版本/实际代码为准。

**Q3：读 tiny-llm 需要哪些底层基础？**
回答要点：CUDA/GPU 编程/tensor/内存/线程/共享内存/同步/kernel 启动；attention/矩阵/softmax/量化/精度；KV cache/prefill/decode/批/采样/模型结构/tokenizer；C++/Python/构建/驱动/测试/profiler；先用小 problem/实验理解再读 kernel。

**Q4：tiny-llm 的 KV Cache/注意力/采样实现怎样读？**
回答要点：看 tensor shape/布局/dtype/设备/层/头/位置/块/缓存读写/mask/softmax/缩放/归约/同步/边界；采样/greedy/top-k/top-p/temperature/停止；逐行核公式/维度/索引/性能/数值精度/错误；用小输入/参考/对比/打印，别只看名字。

**Q5：tiny-llm 中 Chunked Prefill/KV/权重量化分别解决什么？**
回答要点：Chunked Prefill：长输入分段与 decode/预算交错降峰值/阻塞；KV cache/量化：存/读历史 K/V/状态减显存/带宽但需精度/结构/精度兼容；权重量化：权重存储/带宽/算力降低但精度/内核/校准/格式；三者不同层的资源/质量/实现。

**Q6：读 tiny-llm 的批/调度/请求/服务部分看什么？**
回答要点：请求/输入输出/队列/批/内存/KV/调度/worker/流式/API/错误/取消/释放；与 prefill/decode/模型/kernel 接口/状态/数据流；是否支持 batch/continuous/并发/多模型/观测；对照生产缺什么；具体仓库可能子集，按 README/代码。

**Q7：tiny-llm 的性能/正确性测试怎么做？**
回答要点：固定模型/输入/硬件/精度/配置/seed，小输入/长/批/边界/位置/mask/KV/采样/停止；对比参考/PyTorch/未优化输出/logits/误差；测显存/带宽/时间/吞吐/内核/编译/同步/占用；记录版本/驱动/命令/结果/失败，不用单次最快值。

**Q8：tiny-llm 和 CUDA/profiler 工具有什么关系？**
回答要点：可用来学 kernel 启动/内存层次/同步/occupancy/带宽/计算/融合/CUDA graph/编译/profiler（Nsight/torch profiler/nsys 等）；通过实验/profile 找瓶颈/改 kernel/测正确性/精度/性能；不要只看理论/峰值，注意版本/硬件/工具。

**Q9：把 tiny-llm 学到的用于生产要补什么？**
回答要点：模型/权重/量化/精度/内核覆盖/并行/多机/调度/连续批/前缀/抢占/PD/多租户/鉴权/限流/协议/流式/错误/重试/观测/部署/安全/测试/生态/维护/合规；教学实现缺少生产组件，需读框架/平台/压测/灰度/回滚，不直接上线。

**Q10：面试中怎样讲 tiny-llm 项目？**
回答要点：清晰说明仓库/版本/你读/改/验证的部分；讲机制/数据流/kernel/KV/调度/性能/测试/失败/边界；区分教学/生产/自己动手/未运行；被追问给源码/实验/版本/取舍/风险，不把小型项目包装成大规模生产经验。
