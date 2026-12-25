# 第 20 章：FlashAttention、PagedAttention 与 Attention Kernel 优化

一家支持助手服务同时处理很多请求：有的用户提交 30K token 的长文档，有的只问一句短问题；请求会逐 token 生成，许多请求还共用同一段系统提示词。显存里既要保存模型计算过程，也要保存每条会话逐渐变长的 KV。这里的挑战不是一个“attention 太慢”能概括的：prompt 阶段要处理很多 query，decode 阶段只有少量新 query 却要读取长历史，KV 状态还要随请求变化动态分配。

本章沿一条请求从接入到生成的过程，分别说明 FlashAttention、Flash-Decoding、PagedAttention 和 prefix sharing 改变了什么。先记住它们处理不同问题：一个减少中间数据搬运，一个给 decode 增加并行工作，一个管理 KV block 的位置和共享。

## 20.1 先按请求所处阶段判断瓶颈

大模型服务可以先分成两个阶段：

- **Prefill**：处理用户已经提交的整段 prompt，在各层建立 KV。此时有许多 prompt 位置要算 query。
- **Decode**：每次生成一个新 token，并将它的 KV 追加到会话状态。单个新 token 是少量 query，却要访问此前留下的许多 KV。

沿着同一请求看三种优化：

| 请求阶段或问题 | 正在发生什么 | 常用方法改变的对象 | 它没有自动做到什么 |
| --- | --- | --- | --- |
| Prefill 的 attention 计算 | Q/K/V 分块处理；每个位置仍按 dense attention 读取全部允许位置 | FlashAttention 调度 tile，减少中间 score/probability 的显存读写 | 不删除 query-key 连接，也不把 dense 计算变成稀疏计算 |
| 长历史下的 Decode | 新 query 很少、KV 历史很长，单靠 query 行可能无法提供足够 GPU 并行 | Flash-Decoding 沿 K/V 历史拆分并行，再合并分块结果 | 不删除被允许的历史位置；需要额外归并 |
| 多请求的 KV 管理 | 每条会话长度不同，生成中不断增长，显存块需要分配和回收 | PagedAttention 用 block table 映射逻辑 KV block 到物理 block | 不压缩每个活跃 token 的 KV，也不保证 kernel 单次访问更快 |
| 重复 prompt 或多分支生成 | 多个请求有相同的 prompt 前缀，或一个请求分成多个候选 | prefix sharing 复用兼容的只读 KV block，分叉写入时隔离状态 | 不允许不同模型状态或不同 token 前缀仅凭文本相似就共享 |

Attention pattern 决定哪些位置可以互相读取，属于[第十九章](19-Sliding-Window与稀疏注意力.md)；kernel 是在既定连接规则下执行计算的 GPU 程序。本章假设读者知道 attention 与 KV 的基本过程，分别补上计算和内存布局这一层。

## 20.2 FlashAttention：让中间结果少走一趟显存

GPU 的高带宽显存（HBM）容量大，适合放模型和大量 token 状态；寄存器、shared memory 等片上空间更靠近计算单元、速度更快，但容量小。attention 的中间 score 矩阵和 softmax 后的权重矩阵可能很大。直接实现会先把这些矩阵写到 HBM，再由后续步骤读回。

FlashAttention 改变的是数据走的路线。它把 Q、K、V 分成 tile：先装入一小块 query，再分批读入 K/V tile，边计算局部 score 边更新少量行状态。一个 tile 用完就丢弃，不把完整 score 矩阵和 probability 矩阵写回 HBM；所有允许的 key 都处理完，才写出最终 attention 结果。

为什么不能简单地算每个 tile 的局部答案，再把答案取平均？看一个只有一维 value 的教学例子：

| K/V 分块 | 未归一化权重 | value | 分块内局部结果 | 权重总量 |
| --- | --- | --- | --- | --- |
| A | 1、1 | 0、2 | 1 | 2 |
| B | 6 | 4 | 4 | 6 |

两个分块合成的答案是 3.25，因为 B 的总权重是 A 的三倍；直接平均两个局部结果会得到 2.5，答案就错了。这些数字只是为了展示“分块结果要按权重质量合并”，不是某个模型的测量值。

实际 softmax 还需要数值稳定性。FlashAttention 对每行保留三个小状态：目前见过的最大 score、相对这个最大值计算的权重总量，以及这些权重乘上 V 后的加权和。读入下一 tile 时，如果最大 score 变了，先把旧的权重总量和加权和换算到新基准，再与新 tile 合并。处理完所有 tile 后，用加权和除以总量得到输出。第十章推导这些在线 softmax 统计；这里要记住的是，状态很小、随 key tile 逐块更新，但仍保留完整 attention 结果。

所以 FlashAttention 减少的是中间矩阵在 HBM 与片上空间间的往返，以及保存中间矩阵的额外内存；它没有跳过 dense attention 的位置对。浮点运算顺序变化会造成舍入差异，因此“exact attention”指同一 attention 语义，不表示每个浮点结果逐位相同。[FlashAttention 原论文](https://arxiv.org/html/2205.14135)给出了算法和 IO 分析；[Berkeley Scalable AI 课程讲义](https://scalable-ai.eecs.berkeley.edu/F2026/assets/lecture_slides/lecture6.pdf)用 HBM 中间矩阵和 tile 流程图展示了这条数据路径。

训练时还可以不保存每个 tile 的完整 score/probability，而在 backward 需要时重新计算。这样用少量额外运算换更少的中间 activation 存储；它不会免掉模型权重、optimizer state 等其他训练显存。推理时没有这段 backward 重算，主要收益仍是减少中间数据搬运。

## 20.3 从 FlashAttention 到 Flash-Decoding：让 GPU 有足够的工作可做

FlashAttention 最初解决 HBM 中间结果的搬运问题。后来研究者继续看 GPU 的工作分配：如果一组 query 行太少，很多计算单元可能空着；warp 之间传数据也会占用资源。不同版本围绕不同 GPU 的实际瓶颈重新安排 tile 和并行工作。

| 版本路线 | 当时突出的瓶颈 | 改动的直觉 |
| --- | --- | --- |
| FlashAttention（2022） | score、probability 中间矩阵写回 HBM | 让 tile 在片上处理，保留紧凑行状态 |
| FlashAttention-2（2023） | 工作分给的 thread block 少，warp 之间共享数据开销较大 | 增加沿序列的并行工作，重新安排 warp 分工 |
| FlashAttention-3（2024） | Hopper GPU 上数据搬运、矩阵计算和 softmax 不能充分重叠 | 用异步流水让数据搬运与计算交错，并研究 FP8 低精度路径 |
| FlashAttention-4（2026 研究报告） | Blackwell 上矩阵运算、共享内存和指数计算的吞吐增长不对称 | 按 B200 的硬件特点重新安排流水、tile 和 softmax 工作 |

FA2、FA3 和 FA4 的论文分别描述了各自的 work partition、Hopper 异步执行和 Blackwell 流水设计。[FA2 原论文](https://arxiv.org/html/2307.08691)、[FA3 原论文](https://arxiv.org/html/2407.08608)、[FA4 研究报告](https://arxiv.org/abs/2603.05451)。FA4 报告在 B200、BF16 设置下，相对 cuDNN 9.13 最高报告 1.3 倍、相对 Triton 最高 2.7 倍；这些数字绑定论文的输入 shape、dtype 和基线，不是所有设备或实际请求的固定加速比。后续库也可能吸收新方法，改变基线排名。

接下来回到最初的长请求：用户已经提交了 32K token 的 prompt，模型每次只生成一个新 token。此时 query 行数可能很少，GPU 的并行工作不足；但历史 K/V 很长。Flash-Decoding 把历史 K/V 切成多个块，让多个计算单元同时处理不同块：

1. 每个分块计算 query 对本块 key 的 score，并得到本块的最大 score、归一化统计和加权 value 总和。
2. 各分块完成后，再统一最大 score 基准，重新缩放各块的统计并合并。
3. 合并后得到与一次性处理全部允许历史相同语义的 attention 输出。

不能把分块输出直接取平均；必须按各自的 softmax 权重总量合并。它增加一次归并 kernel，但在长历史、小 batch 时可以补上并行度。历史短或并行块太多时，拆分和归并也可能抵消收益。[PyTorch 团队的 Flash-Decoding 说明](https://pytorch.org/blog/flash-decoding/)展示了分块、并行计算和最终归并的执行顺序。

## 20.4 PagedAttention：block table 把逻辑位置接到物理显存

一条请求的 KV 会随着生成逐渐变长。若服务一开始就给请求预留它可能达到的最大长度，大量显存会长时间空着；不同请求长度不一，还会形成难以利用的碎片。

PagedAttention 把每条请求的 KV 切成固定容量的逻辑 block，再由 block table 记录每个逻辑 block 对应哪个物理显存 block。逻辑顺序保持连续，物理位置可以分散。attention kernel 按 block table 逐块取 K/V，按 token 顺序完成同一条逻辑序列的 attention。

用一个块容量为 4 的示例：请求的 prompt 有 7 个 token。

| 请求中的逻辑块 | 包含的 token 位置 | 物理块编号 | 块内已用位置 |
| --- | --- | --- | --- |
| 逻辑块 0 | 0–3 | 7 | 4 / 4 |
| 逻辑块 1 | 4–6 | 1 | 3 / 4 |

虽然 token 0–6 的逻辑顺序连续，物理 block 7 和 1 并不相邻。生成位置 7 时，请求先填满逻辑块 1 的空位；再生成 token 才需要新申请物理块。物理块号只是示例，真实编号由内存管理器分配。[PagedAttention 原论文](https://arxiv.org/html/2309.06180)描述了逻辑 KV block、物理 block、block table 和 kernel 如何共同访问非连续缓存。

分页让服务按需申请 block，把每条请求的未用空间限制在最后一个未填满的 block 中；因此最后一个 block 最多会有 B−1 个空位。它没有减少活跃 token 本身的 KV 数据量。块太小会增加 block table 项目和管理工作；块太大则可能让更多末尾位置空着。读取多个物理块时，每块的局部 score 不能各自独立 softmax 后再拼接；同一 query 的归一化范围仍须覆盖所有有效逻辑位置，kernel 要逐块合并稳定的 softmax 统计，这与 20.2 节的合并思路一致。非连续读取和 block table 也有额外成本。PagedAttention 原论文报告，在其测试中，带 block table 的 attention kernel 比经过优化的 FasterTransformer 基线慢约 20%–26%；这是论文特定实现的 kernel 级比较，不代表当前 vLLM 或其他系统的固定开销。若更灵活的内存分配让系统可以同时放入更多请求，端到端吞吐仍可能获益，所以必须把 kernel 时间与系统并发、吞吐分开测量。[论文的 kernel microbenchmark](https://arxiv.org/html/2309.06180)

## 20.5 Prefix sharing：共享只读前缀，分支写入时复制

许多请求会使用同一段 system prompt，或者一个用户请求会生成多个候选答案。若这些请求确实得到相同的前缀 token 和 KV 状态，就可以让它们的 block table 暂时指向同一批只读物理 block，而不是为每个分支复制整段前缀。

接着跟踪一个分叉：A、B 两个候选都引用物理块 7 和 1。它们先共享 prompt；开始生成后，若 A 写入的 token 要落到仍被 B 引用的最后一个共享 block，内存管理器先分配新物理块、复制该 block 的现有内容，再让 A 指向副本。B 继续使用原块。等所有引用都释放后，原物理块才能回收到空闲池。PagedAttention 原论文把这一机制称为 block 粒度的 copy-on-write，并用 parallel sampling 展示共享前缀与分支写入。[PagedAttention 原论文 §4.4](https://arxiv.org/html/2309.06180)

自动 prefix cache 会额外决定怎样识别相同前缀、怎样命中和淘汰，这些都是推理引擎的版本行为。例如 [vLLM Automatic Prefix Caching 文档](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)说明了其当前前缀复用功能。能否复用要看实际生成 KV 的条件是否相同，包括模型状态、token 序列、位置规则及会影响计算的配置；“两段文字看起来一样”不等于它们的 KV 可以共用。

## 20.6 组合与验证：kernel 快不等于服务整体更好

这几种方法可以作用在同一服务的不同阶段：prefill 可能用 FlashAttention 减少中间张量往返；长历史、小 batch 的 decode 可以用 Flash-Decoding 增加 K/V 维并行；会话 KV 用 PagedAttention 按 block 分配，重复 prompt 再尝试安全共享。某个后端是否支持这些方法的组合，要看具体模型、shape、dtype、mask、硬件和实现版本。

阅读性能结果时，至少分开记录三类指标：

| 测量层次 | 要看什么 | 能回答什么 |
| --- | --- | --- |
| Attention kernel | 固定 Q/K/V shape、dtype、mask 与设备的单次耗时 | 该 kernel 对这组输入执行得怎样 |
| KV 管理 | 显存利用率、尾块浪费、活跃缓存和可接纳请求数 | 动态内存分配能否承载更多并发请求 |
| 完整服务 | prefill 时间、首 token 延迟、生成中每 token 延迟、吞吐和失败率 | 用户负载下服务是否达到质量与 SLO |

比较前要固定 checkpoint、硬件、软件与 backend 版本、输入/输出长度、batch 和请求分布。短文本与长文本、prefill 与 decode、重复与不重复前缀要分别测。只拿 kernel latency 判断整个 serving 系统，会漏掉可接纳请求数和调度效果；只拿论文中的速度数字，也不能代表自己的工作负载。

高层 attention API 也不等于特定 kernel。例如 PyTorch 2.15 的 SDPA 文档说明，函数会根据输入条件选择可用实现，融合 kernel 有各自的支持范围；调用 SDPA 本身不能证明一次请求一定运行了某个 FlashAttention 版本。[PyTorch 2.15 SDPA 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) 排查时要核对后端选择与 profiler/kernel trace，并记录 fallback 路径。

面试时可以这样概括：**“我会先判断瓶颈在哪个阶段。Prefill 主要看 attention tile 和 HBM 流量；长历史、小 batch 的 decode 看 K/V 维并行和归并；多请求生成看 KV 分配、block table 和前缀共享。然后分别测 kernel、KV 利用率和端到端服务指标，并固定设备、shape、dtype、版本和请求分布。这样才能说明收益来自计算、显存管理还是并发提升。”**

完整 serving 调度与压测方法见[第六册第六章《批处理与调度》](../../book-06-llm-deployment/chapters/06-批处理与调度.md)和[第二十四册第五十三章《构建 serving engine 的 benchmark 指标和调参实验框架》](../../book-24-llm-inference-engine/chapters/53-构建serving-engine的benchmark指标和调参实验框架.md)。本章关注的是 attention 计算路径与 KV block 寻址，block-sparse 和动态稀疏 kernel 则见[第二十六章](26-稀疏与块稀疏Attention.md)。

## 本章面试题

**Q1：FlashAttention 主要优化哪一层？**
回答要点：优化 attention 的 GPU kernel 与内存访问：分块计算、在线 softmax、减少显存读写和中间矩阵物化，数学上仍是精确注意力。它不改变模型结构或 KV cache 的增长规律。

**Q2：FlashAttention 为什么能省显存和时间？**
回答要点：通过 tiling 在 SRAM 中完成 QK、softmax 和 PV 的部分和，避免把 n×n 矩阵写入 HBM 再读回，并减少重复 IO；具体加速受序列长度、head 维、硬件和实现影响。

**Q3：FlashAttention 与 PagedAttention 的区别是什么？**
回答要点：FlashAttention 优化单次 attention 计算的 kernel/内存路径；PagedAttention 优化 serving 时 KV cache 的物理内存分块与共享，解决碎片和动态分配。二者作用阶段不同，可组合。

**Q4：PagedAttention 的 block table 做什么？**
回答要点：把逻辑 KV block 映射到非连续物理块，按需分配 token 的缓存，减少预留/碎片并支持 prefix sharing；它不压缩 KV 内容，容量仍按 token×状态大小计算。

**Q5：Prefix sharing 如何实现，什么时候会失效？**
回答要点：多个请求共享相同只读前缀时复用其 KV block，写入时 copy-on-write；前缀 token、位置、模型/精度和注意力可见性不一致时不能共享。还要隔离权限和版本。

**Q6：Flash-Decoding 解决什么问题？**
回答要点：decode 阶段 query 很少，并行度低且要读长 KV，容易受带宽限制；沿 KV 长度切分并归约可增加 SM 利用率、降低长上下文 decode 延迟，但增加同步/归约开销。

**Q7：为什么 kernel 快不代表服务整体更快？**
回答要点：端到端受 prefill/decode 比例、batch 调度、KV 分配、内存带宽、网络和排队影响；kernel 只在某形状/长度加速可能被其它阶段抵消。需要服务级基准。

**Q8：KV cache 的 block 管理和连续批处理如何配合？**
回答要点：block table 允许动态增长和共享，continuous batching 让请求按 token 步混合执行；调度器要处理碎片、换入换出、抢占和配额，避免尾延迟恶化。

**Q9：怎样评估 PagedAttention/prefix cache 的收益？**
回答要点：固定模型、请求长度分布和并发，测吞吐、TTFT/ITL/P95、显存占用、缓存命中率和错误率；区分真实复用的前缀比例与实现开销，并测缓存失效/隔离场景。

**Q10：什么时候需要组合多种 attention 优化？**
回答要点：长上下文 prefill 需要高效注意力 kernel，decode 需要 KV 管理与并行 kernel，多请求需要分页与缓存复用；应逐层定位瓶颈，采用可测量、可回退的组合并记录版本。
