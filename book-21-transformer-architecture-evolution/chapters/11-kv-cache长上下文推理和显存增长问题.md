# 第 11 章：KV Cache、长上下文推理和显存增长问题

先看一个服务容量问题：32 层模型同时接待 16 个请求，每个请求要保留 8192 个 token 的历史；如果每层有 32 个 K/V heads、每个 head 维度为 128，缓存用 BF16 保存，仅 K 和 V 两份数据就约占 64 GiB。若把 K/V heads 减到 8，其余条件不变，这部分约为 16 GiB。这里还没算模型权重和其他运行时显存。

这只是按张量形状估算的 cache payload，不是某台机器的实测占用；但它先回答了工程师最关心的问题：并发请求和历史长度会直接吃掉显存。本章会从一次对话的生成过程出发，解释这些数据为什么要留、如何算每个请求的成本、哪些架构能减少它，以及服务框架如何管理它们。

## 11.1 跟着一次对话看 KV Cache 在保存什么

假设用户输入 4 个 token。Prefill 阶段一次处理整个输入，在每层算出这 4 个位置的 K 和 V 并保存下来。模型用输入最后位置的 logits 采样出第一个新 token。要继续预测下一个 token，模型再把刚采样的 token 送入网络；每层只为这个新位置计算 Q、K、V，把新 K/V 加到 cache，然后让新 query 读取 prompt 和当前 token 的 K/V。

| 发生的事 | 当前 query 行数 | 可读取的 K/V 位置 | 输出 |
| --- | ---: | ---: | --- |
| Prefill 处理 4 个输入 token | 4 行 | 第 1–4 行分别读取 1、2、3、4 个位置 | 保存 4 组 K/V；用末位置 logits 采样第一个新 token |
| 处理第一个新 token | 1 行 | 4 个 prompt 位置 + 当前 token，共 5 个 | 预测下一个 token |
| 处理第二个新 token | 1 行 | 4 个 prompt 位置 + 2 个新位置，共 6 个 | 继续生成 |

如果不保留 cache，生成下一 token 时就要重新计算前缀里旧 token 的各层状态。因果 attention 下，未来位置不会回头改变旧位置的 K/V；只要模型参数、旧 token、位置编号和可见规则没变，缓存复用与重新计算旧前缀在数学上等价，浮点实现仍可能因累加顺序而有舍入差异。Cache 存的是推理过程中可复用的中间状态，不是模型权重，也不是对话文本本身。

## 11.2 Prefill 与 Decode 的工作量不是一回事

Prefill 一次处理许多 query；Decode 每次只处理一个新位置的 query，但这个 query 要读取越来越长的历史。用 prompt 长度为 4、之后处理 3 个新增 token 位置的例子，三个 decode query 分别读取 5、6、7 个 key；每个 head 合计 18 个 query-key 位置对。更长 prompt 的计算方式相同，先按每一行能看到多少历史位置求和。

一般地，设 prompt 长度为 $n$，decode 阶段要处理 $m$ 个新增 token 位置。第 $j$ 个新位置在加入 cache 后可读取 $n+j$ 个 key，位置对总数为：

~~~math
N_{\mathrm{decode\ pairs}}
= B H_q \sum_{j=1}^{m}(n+j)
= B H_q\left(mn+\frac{m(m+1)}{2}\right)
~~~

这里的 $m$ 是送入模型处理的新位置数，不是把 prefill 已给出的首个采样 token 再算一次。请求长度不同时，应对每个请求分别用它当前的历史长度求和。这个式子只数 attention 的位置交互，不含 projection、MLP、softmax、KV 读写实现和调度开销。

| 阶段 | Query 与 key 的长度 | 主要做什么 | 额外要看的指标 |
| --- | --- | --- | --- |
| 训练 | 通常 $T_q=T_k=T$ | 并行处理整段序列，并计算反向梯度 | step 时间、activation 和训练总显存 |
| Prefill | prompt 长度为 $n$，通常 $T_q=T_k=n$ | 读入 prompt，产生各层 K/V，并给出首个采样 token | 首 token 延迟、输入长度与并发 |
| Decode 单步 | $T_q=1$，key 长度随历史增长 | 新 query 读取已有 K/V，再写入当前 token 的 K/V | 每 token 延迟、历史状态的读取和活跃请求数 |

Cache 省掉的是旧位置的重复计算；它没有让新 query 不再访问历史 K/V。首 token 延迟、Decode 每 token 延迟和整体吞吐是不同指标。下一节先把 cache 容量算清楚；attention 的 pair 计算见[第十章](10-o-n2-attention的计算与显存瓶颈.md)。

## 11.3 先算一个 token 的 K/V，再算整批请求

一个 token 在每层各保存一份 key 和一份 value。因此，每 token 的 cache 大小由四件事决定：模型层数、K/V heads 数、每个 head 的维度，以及数据类型占用的字节数。

先用上一节的模型配置手算。若有 32 层、32 个 K/V heads、每个 head 128 个元素，K 和 V 都用 BF16（每个元素 2 bytes），一个请求每多处理一个 token，要增加：

~~~math
2\times32\times32\times128\times2
=524{,}288\ \mathrm{bytes}
=512\ \mathrm{KiB}
~~~

前面的因子 2 是 K 和 V 两份。一个请求保留 8192 个 token，cache payload 约 4 GiB；16 个相同长度请求约 64 GiB。若 K/V heads 改成 8，一个 token 降为 128 KiB，一个 8192-token 请求约 1 GiB，16 个请求约 16 GiB。以下数字假设层数、head dimension 和精度不变：

| K/V heads | 每请求每新增 token | 每请求保留 8192 token | 16 个同长度请求 |
| ---: | ---: | ---: | ---: |
| 32 | 512 KiB | 4 GiB | 64 GiB |
| 8 | 128 KiB | 1 GiB | 16 GiB |
| 1 | 16 KiB | 128 MiB | 2 GiB |

这张表说明了 MHA、GQA 和 MQA 对 cache payload 的直接影响：在 head dimension、层数和精度相同的假设下，payload 随 K/V heads 数成比例变化。它不能仅凭比例推断质量和实测速度。MQA 原论文说明共享 K/V heads 可减少增量解码反复读取的 K/V 数据；GQA 论文则研究了 query heads 分组共享 K/V heads，并报告了其特定 uptraining 设置下的质量与速度结果。[MQA 原论文](https://arxiv.org/abs/1911.02150)，[GQA 原论文](https://arxiv.org/abs/2305.13245)

现在把手算推广。令 $L$ 为层数，$B$ 为同时保留 cache 的请求数，$T_i$ 为第 $i$ 个请求实际保留的位置数，$H_{\mathrm{kv}}$ 为 K/V heads 数，$d_h$ 为每个 head 的维度，$s$ 为每个 K/V 元素占用的 bytes。若各层使用相同形状和精度：

~~~math
M_{\mathrm{KV}}
=2L H_{\mathrm{kv}}d_hs\sum_{i=1}^{B}T_i
\quad\mathrm{bytes}
~~~

若所有请求长度相同为 $T$，则 $\sum_i T_i=BT$。MHA 通常有 $H_{\mathrm{kv}}=H_q$；GQA/MQA 的 K/V heads 更少。真实实现可能改变张量维度顺序、按 block 存储或分到多张卡上，但逻辑 payload 仍由实际保存的状态数量决定。

估算值只包括 K/V 数据本身。它没有包含模型权重、workspace、分页元数据、量化尺度、尾部空槽、allocator 预留，也没有反映 tensor parallel 等并行策略如何分片。不同层若采用不同 head 数、不同状态或滑动窗口长度，应逐层相加，不能把一个统一的 $H_{\mathrm{kv}}$ 公式硬套到全模型。

## 11.4 Decode 为什么经常碰到显存带宽压力

Decode 时，每层新位置的 query 都要读取可见历史 K/V 来算分数和加权结果。沿用上表配置，把单个请求的历史长度改成 32K：32 个 K/V heads、32 层、BF16 时，历史 K/V payload 约为 16 GiB；8 个 K/V heads 时约为 4 GiB。它们是整条历史状态的容量，也给出了每个 decode 位置可能要访问的数据量级。

这不是说 profile 一定会显示每步从显存芯片搬运恰好 16 GiB：GPU 的缓存层级、GQA 下的复用方式、kernel、batch 和数据布局都会影响实际流量。但历史越长，query 要处理的 K/V 越多；当权重和 cache 的读取成为主要成本时，单纯增加算力不一定能同比降低 token latency。MQA 与 GQA 的论文也把增量解码时加载历史 K/V 的带宽成本作为设计动机。

容量和带宽要分开排查：

- **容量问题：** 活跃请求的历史 K/V 是否能留在设备上？是否被挤出、换出或迫使降低并发？
- **带宽问题：** 每个 decode step 要读多少 K/V？请求长度和 batch 增大后，token latency 如何变化？
- **计算问题：** query-key 点积、softmax 和其它模型层是否占主要时间？

这三类问题的解决方案不同。线上测量至少应记录 prompt 与输出长度分布、并发、模型和精度、硬件、cache 命中/换出情况、首 token 延迟与 decode token 延迟。单看显存占用或平均 tokens/s，很难定位瓶颈。

## 11.5 减少每个 token 的状态，或把状态移到别处

模型结构可以减少每 token 要保存的内容；系统也可以用更低精度表示状态，或把状态放到 GPU 以外的存储层。它们能解决不同的预算约束，比较时不要把“显存更省”直接当作“推理必然更快”。

| 方法 | 直接改变什么 | 要继续核对什么 |
| --- | --- | --- |
| MQA / GQA | 减少 K/V heads，使每 token 保存的 K/V 数量减少 | 质量和延迟受训练/转换方法、模型和 kernel 影响；head 数比例只描述 payload |
| MLA | 将 K 和 V 联合压缩到较短 latent；DeepSeek-V2 还使用与内容 latent 分离的 RoPE key | 是特定架构的缓存表示，不能当成任意 Transformer 的通用压缩开关；维度和实现见论文 |
| Sliding-window attention | 每层只直接读取固定窗口内的位置，因此对应层可只保留窗口内的 K/V | 窗口改变了直接可见连接；多层传播可携带较早信息，但不能把它等同于直接访问窗口外原始 token |
| KV cache 量化 | 每个缓存值用更少 bits 表示，减少 payload | 量化尺度、异常值处理、反量化开销和任务质量；KIVI 的 2-bit 结果属于其方法与实验设置 |
| CPU/SSD offload | 把一部分状态移出 GPU，缓解 GPU 容量限制 | 传输时间、带宽、调度和访问模式；FlexGen 评估的是其特定 GPU/CPU/磁盘配置 |

MLA 的核心是把 K/V 投影到较低维共同 latent，推理时缓存该 latent；DeepSeek-V2 的 RoPE 设计还把位置相关的 key 与内容压缩路径分开处理。[DeepSeek-V2 原论文](https://arxiv.org/html/2405.04434v5)报告其模型相对 DeepSeek 67B 的 KV cache 降幅，但这是整套模型及特定比较基线的报告，不能将该百分比套用到其他架构。

滑动窗口对 cache 的影响可以按层核算：全局 attention 层随实际历史增长，窗口 attention 层只需保留窗口长度范围内的直接 K/V；混合模型则把两者分别相加。[Mistral 7B 论文](https://arxiv.org/abs/2310.06825)描述了其窗口 attention 和 rolling cache。窗口外 token 不再是当前层可直接读取的 key/value；较早信息可能已经通过前面层传入当前隐藏状态，但这和保留并读取完整旧 K/V 不是一回事。

KV cache 量化会增加表示与反量化的工程工作。比如 [KIVI](https://arxiv.org/abs/2402.02750)研究非对称 2-bit cache 量化；它并不意味着所有模型都能把 cache 无损地转成 2-bit。量化质量要按长上下文检索、生成和目标业务任务测试。offload 则把部分传输纳入生成流程；[FlexGen](https://arxiv.org/abs/2303.06865)展示了 GPU、CPU、磁盘分层和压缩协同的特定配置，不能据此推导任意设备上的速度。

## 11.6 PagedAttention 管理物理地址，不会压缩 K/V

假设一个 cache block 能放 4 个 token。某请求已经有 6 个 token 的历史，它可以这样映射：

| 逻辑 block | 保存的 token | 物理 block | 剩余位置 |
| --- | --- | --- | ---: |
| 0 | token 1–4 | 物理块 7 | 0 |
| 1 | token 5–6 | 物理块 2 | 2 |

逻辑上这两个 block 连续，物理显存却不需要连在一起。请求再长出 token 时，系统先用掉第二块的空位；填满之后才申请新的物理块，并更新 block table。这样不必在请求开始时就为最大生成长度预留一大片连续显存。

[PagedAttention 原论文](https://arxiv.org/abs/2309.06180)借鉴操作系统分页，把逻辑 K/V block 映射到物理 block，并展示了动态分配和 prefix block 共享。它改善的是碎片、预分配浪费与共享机会；对同一批活跃 token 来说，K/V 数学 payload 没有因分页自动变小。最后一个 block 最多留下 block size 减一处 token 空槽。论文还指出 block table 和非连续访问带来 kernel 开销；它的特定微基准中，attention kernel latency 比高度优化的 FasterTransformer 实现高 20%–26%，而论文评测的端到端 serving workload 仍可受益。这个数字是 2023 年论文设置，不是当前所有实现的性能结论。

Continuous batching 是调度方式：请求可以在 decode 迭代之间加入或退出。PagedAttention 是 cache 的内存管理方式；两者可以配合，但分页本身不会让调度器自动接纳新请求。前缀 cache 也只有在 token 前缀、模型/适配器状态、位置和可见规则兼容时才可复用；各引擎实际采用的匹配条件需要按实现核对。

## 11.7 能接收长输入、放得下、找得到是三道不同的问题

讨论“支持 128K 上下文”时，至少要拆成三项：

1. **模型配置能否接收该长度。** 位置编码、mask、模型实现和推理引擎必须支持相应输入形状。
2. **目标服务能否在目标并发下保留状态。** 按真实的 K/V heads、层数、窗口、精度和活跃请求长度估算，再加上权重与运行时余量。
3. **模型能否从输入中用对位置上的信息。** 要在不同位置、不同长度和目标任务上评测，而不能只验证请求没有报错。

[Lost in the Middle](https://arxiv.org/abs/2307.03172)对多种长上下文模型的实验发现，相关信息的位置改变会影响任务表现，中间位置在其评测中常出现性能下降。这是特定模型和任务的实验结果；它提醒我们要测位置敏感性，并不证明所有模型都具有相同曲线。FlashAttention 优化 attention 计算中的数据搬运和中间矩阵，也不会自动取消后续 decode 所需的历史 K/V。[第十章](10-o-n2-attention的计算与显存瓶颈.md)和[第二十章](20-FlashAttention与PagedAttention.md)分别展开这些实现边界。

一次可复核的服务容量评审，可以这样做：

1. 从模型配置中确认每层的 K/V heads、head dimension、cache dtype、全局或窗口 attention。
2. 从请求日志抽取并发时刻各请求的 prompt 与已生成长度，不用平均长度替代长尾。
3. 按每层状态估 payload；再计入权重、workspace、量化元数据、分页尾槽、并行分片和安全余量。
4. 在目标硬件和推理引擎上回放代表性 workload，记录峰值显存、请求接纳数、首 token 延迟、decode 延迟、吞吐和换出/驱逐。
5. 如果服务用途依赖检索长上下文信息，再加入不同位置的检索和生成任务评测。

面试时可以这样回答：“KV cache 是按层保存历史 K/V，让 decode 每步只算新位置，但 query 仍需读取历史。以 32 层、每层 32 个 K/V heads、head dimension 128、BF16 为例，每请求每 token 约 512 KiB，8192-token 请求约 4 GiB；16 个同长度请求约 64 GiB，还没算权重和运行时空间。GQA 把 K/V heads 减到 8 时 payload 按比例降到四分之一，但实际延迟和质量要测。PagedAttention 管理物理分块和碎片，不压缩 K/V；长上下文上线还要分别验证配置、容量和位置敏感的任务效果。”

回答中同时给出了状态复用机制、预算计算、优化边界和验证方案。下一步可继续看长上下文检索与有效上下文能力。

## 本章面试题

**Q1：KV Cache 在推理时到底缓存了什么？**
回答要点：缓存每层历史 token 的 key 和 value 表示，供后续 decode 的 query 直接做 attention，避免重复计算历史。它不等于缓存完整 hidden state 或模型内部全部状态；位置、层数和 head 维度共同决定大小。

**Q2：Prefill 与 decode 的工作量为什么不同？**
回答要点：Prefill 一次处理整个 prompt，query 长度大、计算密集；decode 每步只有一个新 token，要对历史 KV 做注意力读取，受显存带宽和延迟影响更大。两者瓶颈不同，需要分别测。

**Q3：怎样估算一个模型的 KV cache 大小？**
回答要点：每层缓存 K/V 两份，元素数约 2×序列长度×KV head 数×head_dim×batch（若 MHA 则 KV head=query head），乘层数和每元素字节；再加上 block 对齐和管理开销。GQA/MLA 要改用对应 KV 结构。

**Q4：为什么长上下文主要受显存容量和带宽限制？**
回答要点：序列变长使 KV cache 线性增长，batch 增大再乘倍数；decode 每步要读取大量历史 K/V。即使 FLOPs 不算高，显存容量不足会限制并发，带宽不足会推高每 token 延迟。

**Q5：有哪些减少 KV cache 压力的路线？**
回答要点：共享 KV 头（MQA/GQA）、压缩 latent（MLA）、稀疏/局部注意力、递归状态/SSM、内存分页与量化、prefix caching。每条路线改变容量/质量/实现复杂度不同，不能只承诺“省显存”。

**Q6：PagedAttention 会压缩 K/V 吗？**
回答要点：不会。它把 KV cache 分成 block 并按需分配，减少碎片和保留浪费，支持逻辑到物理块映射；缓存内容本身仍在，大小取决于 token 数与每 token 状态。

**Q7：Prefix caching 能省什么，风险是什么？**
回答要点：相同前缀（系统提示、few-shot、共享上下文）的 KV 可复用，减少 prefill 计算；要求 token 序列、模型、位置和注意力上下文一致。不同用户共享时要注意权限、缓存隔离和失效。

**Q8：能接收长输入、放得下、找得到分别指什么？**
回答要点：接收是 API/位置配置支持的窗口；放得下是显存和调度能否容纳 KV/中间状态；找得到是模型在长上下文中检索和使用证据的质量。三者需要分别验证。

**Q9：连续批处理（continuous batching）怎样影响延迟？**
回答要点：它让新请求动态加入批次提高利用率，但可能让长请求等待或与 decode 竞争资源；TTFT、ITL 和尾延迟会受调度影响。需要用调度策略和 SLA 测量，不能只看平均吞吐。

**Q10：怎样验证长上下文 KV 优化没有损害质量？**
回答要点：固定模型/输入长度/提示和评估任务，比较优化前后的检索、推理、问答和引用准确性，同时测显存、TTFT、ITL/TPOT、吞吐与错误；在目标长度和硬件上分层验证。
