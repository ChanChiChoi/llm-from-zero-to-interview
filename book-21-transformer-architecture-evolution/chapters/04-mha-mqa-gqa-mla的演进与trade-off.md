# 第 4 章：MHA、MQA、GQA、MLA 的演进与 Trade-off

## 4.1 为什么注意力结构要改变 K/V 的保存方式

假设你负责一项文本生成服务。模型有 32 个 Query heads，每个 head 宽 128；用户上传的文档越来越长，同时在线请求也越来越多。服务开始遇到两个现象：GPU 显存先被历史状态占满，可接入的并发请求变少；长上下文生成时，每一步都要读取越来越多的历史数据。

这里的历史状态就是 KV cache。模型处理一个 token 时会生成它的 Key 和 Value。生成后续 token 时，模型可以复用先前 token 的 K/V，不必重新计算整段前缀。代价是每个请求、每一层都要保存这些数据；解码每一步也要读取可见历史。

本章沿用“32 个 Query heads、每头宽 128”的服务例子，逐步回答一个工程问题：**在 Query 数不变时，能不能少存一些 K/V，又不让模型损失太多能力？**

- **MHA**：32 个 Query heads 各自保存一套 K/V。
- **MQA**：32 个 Query heads 共用一套 K/V。
- **GQA**：把 Query heads 分组，每组共用一套 K/V，例如 4 个 Query heads 共用一套，总共 8 套。
- **MLA**：不按 Query head 逐套保存完整 K/V，而是保存 K/V 的低维联合表示，并单独保留位置相关部分。

这四者改的是模型表示与缓存方式。它们可能降低 KV cache 容量，但不能单凭结构推断服务会快多少。本章先把账算清，第十一章再把层数、请求数、上下文长度、数据类型和缓存管理放在一起估算。

## 4.2 MHA：每个 Query Head 都有自己的 K/V

先看基线多头注意力（Multi-Head Attention，MHA）。32 个 Query heads 各有一套自己的 Key 和 Value。一个 Query 先与自己的历史 Key 比较，再按比较结果从自己的历史 Value 中取信息。模型把这些 head 的输出合并后继续计算。

如果每头的 Key 和 Value 各有 128 个数，那么单个 token 在单层需要保存：

- 32 份 Key，每份 128 个数；
- 32 份 Value，每份 128 个数。

合计是 $2\times32\times128=8192$ 个数。若使用 BF16，每个数占 2 字节，所以这里示意的单 token、单层缓存约为 16 KiB。实际模型会有很多层，也会同时处理多条请求，所有请求中的历史 token 都要计入。

把例子换成一般配置，若每个 K/V head 宽度相同，单 token、单层缓存元素数是：

$$
E_{\mathrm{KV}}=2H_{\mathrm{kv}}d_h
$$

其中 $H_{\mathrm{kv}}$ 是 K/V head 数，$d_h$ 是每个 K/V head 的宽度。公式里的 2 是一份 Key 加一份 Value。若两者宽度不同，应使用 $H_{\mathrm{kv}}(d_k+d_v)$。

这个公式只在问“要存多少 K/V 数值”。它还没有乘层数、token 数、请求数，也没有换算成字节。工程师先确认比较条件：如果每头宽度固定，减少 K/V heads 会减少缓存；如果只把相同总宽度切成不同数量的 heads，元素总数不会因此改变。

## 4.3 MQA：保留多个 Query，共享一套 K/V

MHA 的显存账很清楚，但 32 个 Query heads 各保存一份 K/V，历史越长越占空间。多查询注意力（Multi-Query Attention，MQA）采取最直接的共享方式：Query 仍有 32 个，K/V 却只有一组。

想象前文中有 100 个 token。MHA 会保留 32 组历史 Key 和 32 组历史 Value；MQA 只保留一组历史 Key 和 Value。当前 token 的 32 个 Query 仍分别计算与历史 Key 的匹配分数，所以它们可以用不同权重，从同一组历史 Value 中读出不同结果。**共享的是 K/V 表示，不是 Query，也不是最后的读取结果。**

在前面固定的 head 宽度下，MQA 单 token、单层只需 $2\times1\times128=256$ 个缓存元素，是对应 MHA 的 $1/32$。这是缓存元素数的比例，不是端到端延迟一定降低 32 倍。真实 decode 还要读取模型权重、运行 kernel 并处理批次；这些成本不会按 K/V head 比例一起消失。

Shazeer 提出 MQA 时，把增量解码反复加载历史 K/V 的内存带宽开销作为主要动机。论文报告在其模型、任务和 TPU 设置中，MQA 解码更快，质量变化较小；这不能直接变成现代 GPU 服务的速度承诺，也不能保证所有任务都只有很小的质量变化（[Shazeer，2019](https://arxiv.org/html/1911.02150)）。

## 4.4 GQA：用 K/V 组数调节共享程度

MQA 把 32 个 Query heads 全部放进同一组，缓存最小，但共享最多。分组查询注意力（Grouped-Query Attention，GQA）允许工程师在 MQA 与 MHA 之间选择 K/V 组数。

沿用 32 个 Query heads，假设配置为 8 个 K/V heads：每 4 个 Query heads 共用一个 K/V head。分组关系是：

| Query heads | 共用的 K/V head |
| --- | --- |
| Q0–Q3 | K0、V0 |
| Q4–Q7 | K1、V1 |
| Q8–Q11 | K2、V2 |
| Q12–Q15 | K3、V3 |
| Q16–Q19 | K4、V4 |
| Q20–Q23 | K5、V5 |
| Q24–Q27 | K6、V6 |
| Q28–Q31 | K7、V7 |

组内的 Query 还是各自打分、各自读取。因此 GQA 降低 K/V 表示的份数，但没有把 4 个 Query 合并成一个 Query。

在每头宽度相同的例子中，8 个 K/V heads 需要 $2\times8\times128=2048$ 个元素，也就是对应 MHA 的四分之一。一般地，当 $H_q$ 个 Query heads 平均分给 $H_{\mathrm{kv}}$ 组，且每个 K/V head 宽度一致时，缓存比例是 $H_{\mathrm{kv}}/H_q$。$H_{\mathrm{kv}}=1$ 时是 MQA；$H_{\mathrm{kv}}=H_q$ 时是 MHA。

这个选择还涉及模型质量。Ainslie 等人研究了把已有 MHA checkpoint 转成 MQA/GQA 的方法：将一组原 K/V 投影做平均池化，再继续预训练，让模型适应改过的结构。论文在 T5 encoder-decoder 设置中报告使用约 5% 的原预训练计算量进行 uptraining，并观察到 GQA 质量接近 MHA、速度接近 MQA。该比例和结论都绑定论文的模型与训练配方，不是任意 checkpoint 的通用转换承诺；作者也指出其实验没有覆盖 decoder-only 模型（[Ainslie 等，2023](https://aclanthology.org/2023.emnlp-main.298/)）。

## 4.5 MLA：压缩 K/V 表示，并单独保存位置部分

MHA、MQA、GQA 都能用 K/V head 数描述：每个 token 留下几组 Key 和 Value。多头潜变量注意力（Multi-head Latent Attention，MLA）换了一个问题：**能否把 K/V 相关信息先压缩，再把压缩结果留在缓存里？**

以 DeepSeek-V2 的 MLA 为例，可以按一次 token 的处理顺序理解：

1. 模型收到这个 token 的隐藏表示 $h_t$。
2. 一个下投影把它压成较短的 K/V latent $c_t^{KV}$。
3. 在计算 attention 时，模型从 latent 对应地取得各 Query head 需要的内容 Key 和 Value；推理实现可把上投影与 Query、输出投影合并计算，不必把所有完整 K/V 重新展开。
4. 生成结束后，缓存保留 latent，而不是为每个 head 保存一整套内容 Key、Value。

先只看内容部分：

$$
c_t^{KV}=W^{DKV}h_t,\qquad
k_t^C=W^{UK}c_t^{KV},\qquad
v_t^C=W^{UV}c_t^{KV}
$$

$W^{DKV}$ 把输入压短，$W^{UK}$ 和 $W^{UV}$ 表示如何从 latent 还原各 head 所需的内容 Key、Value。这些公式描述数据流，不意味着推理时必须真的把每个 K/V 张量完整物化。

还剩位置问题。DeepSeek-V2 使用 RoPE；RoPE 会根据 token 的位置改变 Key。如果把 Key 的所有信息都塞进同一份压缩 latent，位置变换会与上投影纠缠，使论文所述的投影合并计算失效。DeepSeek-V2 的处理方式是把内容部分与位置部分拆开：缓存内容 latent，同时为每个 token 另存一份带有 RoPE 的位置 Key。Query 也分成内容和位置两部分，两边共同参与匹配。

因此，在 DeepSeek-V2 这套 MLA 形式中，每 token、每层缓存元素数约为：

$$
E_{\mathrm{MLA}}=d_c+d_h^R
$$

$d_c$ 是 K/V latent 宽度，$d_h^R$ 是单独缓存的位置 Key 宽度。不能把 MLA 简单叫作“一个 KV head”：它缓存的是另一种表示，宽度要按 latent 与位置 Key 实际配置计算（[DeepSeek-V2，第 2.1 节](https://arxiv.org/html/2405.04434v5)）。

MLA 的省缓存效果也要和实现一起看。serving runtime 需要理解这类 cache 格式，并使用适配的 attention 实现；只看模型名字或纸面元素数，不能确认目标引擎、硬件和并行方式已经支持同样的执行路径。

## 4.6 按每个 Token 的 K/V 状态比较

现在把刚才的账放在一起。表格比较的是**单 token、单层缓存中的元素数**，还没有乘层数、序列长度、并发请求数和每个元素的字节数。

| 结构 | 一个 token 在一层中缓存什么 | 缓存元素数 |
| --- | --- | ---: |
| MHA | 每个 Query head 一组 Key 和 Value | $2H_qd_h$ |
| MQA | 所有 Query heads 共用一组 Key 和 Value | $2d_h$ |
| GQA | 每组 Query heads 共用一组 Key 和 Value | $2H_{\mathrm{kv}}d_h$ |
| MLA（DeepSeek-V2 形式） | K/V latent 与位置 Key | $d_c+d_h^R$ |

表中的前三行假设每头 K/V 宽度相同。MLA 不用 K/V head 数来记账；应读取实际配置中的 latent 和位置维度。比较两种配置时，也要确认层数、缓存精度和请求 token 数相同。否则“比例”并不是同口径的比较。

若所有层结构相同，每个请求缓存 $T$ 个 token，同时处理 $B$ 条请求，每个缓存元素占 $b$ 字节；再把本章所选结构的单 token、单层缓存元素数记为 $E_{mathrm{state}}$（MHA/MQA/GQA 代入对应的 $E_{mathrm{KV}}$，DeepSeek-V2 MLA 代入 $E_{mathrm{MLA}}$），就可以得到粗略容量估算：

$$
M_{\mathrm{KV}}=B\times L\times T\times b\times E_{\mathrm{state}}
$$

这个估算适用于理解变化方向，不是完整显存预算。服务还有模型权重、临时工作区和运行时开销；不同请求长度、滑动窗口、混合架构、分页和量化也会改变实际占用。[第十一章](./11-kv-cache长上下文推理和显存增长问题.md)会系统计算这些项目。

## 4.7 论文结果说明了什么，又没有说明什么

结构账能告诉我们“少存了多少元素”，不能单独告诉我们模型回答是否变差，也不能给出生产环境的实际速度。比较论文时，先看模型、训练方式、任务和硬件是否对齐。

| 来源与实验 | 作者报告的结果 | 读者应保留的条件 |
| --- | --- | --- |
| [Shazeer，2019](https://arxiv.org/html/1911.02150)：翻译和语言建模 | 其 TPU 增量解码设置中，MQA 解码更快，质量变化较小 | 论文的模型、任务和 TPU 设置，不是现代服务的固定收益 |
| [Ainslie 等，2023](https://aclanthology.org/2023.emnlp-main.298/)：T5 checkpoint 转换 | uptraining 后，GQA 在所测任务中质量接近 MHA、速度接近 MQA | 仅评估 encoder-decoder；5% 指定 recipe 的附加训练成本 |
| [DeepSeek-V2 附录 D.1](https://arxiv.org/html/2405.04434v5)：约 7B 的 dense 模型 | 四个 hard benchmarks 上，MHA 得分高于 GQA-8 和 MQA | 各模型训练 1.33T tokens，并通过调整层数对齐参数量；结论限于这些模型和任务 |
| [DeepSeek-V2 附录 D.2](https://arxiv.org/html/2405.04434v5)：两种规模的 MoE 消融 | MLA 缓存约为对应 MHA 模型的 14% 和 4%；所列 benchmark 分数更高 | 激活参数量不完全相同；结果不能归因于 MLA 单一因素或外推到所有模型 |

这些结果不支持“GQA 一定保住 MHA 的质量”，也不支持“MLA 在所有任务上都比 MHA 好”。较稳妥的结论是：**减少显式 K/V 状态或压缩缓存表示，会减少按配置计算的缓存元素；质量和速度必须在目标模型、任务与部署路径上单独核验。**

## 4.8 架构、Kernel 与 Cache 管理不是同一种优化

调优时容易把几个不同层面的技术都叫作“attention 优化”。可以用一次 decode 的历史 K/V 读取来区分：

| 方法 | 它改动的位置 | 对历史 K/V 做什么 |
| --- | --- | --- |
| MQA、GQA、MLA | 模型架构 | 改变 K/V 的共享方式或缓存表示 |
| FlashAttention | attention kernel | 改变计算过程中的分块与读写方式；dense 版本仍计算完整 attention，不会自动删掉历史 K/V |
| PagedAttention | serving cache 管理 | 把历史 K/V 按块组织和分配，不改模型 attention 公式 |
| MoE | FFN 路径 | 为 token 选择专家；可以与这些 attention 结构组合 |

PyTorch 工程团队公开的 INT4 GQA 实践提供了一个有用提醒：最初的低精度实现虽然读取的数据少了，但没有观察到延迟改善；他们随后通过面向 A100/H100 的 kernel 优化，相对该文给出的基线实现在自己的测试中报告最高约 1.8× 和 1.9× 的加速。这个案例不用于预测其他设备的加速倍数，而是说明“缓存变小”与“kernel 能高效读取”是两项需要分别验证的事情（[PyTorch：INT4 Decoding GQA CUDA Optimizations](https://pytorch.org/blog/int4-decoding/)）。

同一模型可以同时使用 GQA、FlashAttention 和分页缓存，因为它们解决的是不同问题。第十章讲 attention 计算与 FlashAttention；第十一章讲 KV cache 容量和推理服务；第五章讲 MoE FFN。线性注意力、SSM 和混合架构会改变或组合历史状态表示，分别见[第二十四章](./24-Linear-Attention基本思想与核技巧.md)、[第二十九章](./29-SSM数学直觉.md)、[第四十二章](./42-替代架构横向对比.md)及[第六十三章](./63-gated-mla门控潜变量注意力.md)。

## 4.9 比较架构时需要核对的条件

读模型配置或评估一个新模型时，可以按这个顺序做一次工程核对：

1. **从配置确认实际结构。** 找到 Query head 数和 K/V head 数；常见配置字段可能是 num_attention_heads 与 num_key_value_heads，但字段名要以该模型和实现为准。若看到 32 和 8，先判断这是 32 个 Query heads、8 个 K/V heads，再算每组几个 Query；不要仅凭架构名称猜。
2. **把缓存账写全。** 记录每层的 head 宽度、K/V 或 latent/位置维度、层数、精度，以及服务中活动请求的历史 token 总数。先用公式算元素，再乘元素字节数；标清估算未包括什么。
3. **核对模型怎样得到这种结构。** 它是原生按 GQA/MLA 训练，还是由已有 checkpoint 转换后继续训练？转换办法、数据和训练量会影响质量，不能只看结构标签。
4. **确认部署路径真实支持。** 查目标推理引擎的模型支持、attention backend、cache layout 和硬件条件。若实现会把共享 K/V 展开或在 kernel 中重复读取，理论缓存比例不一定等于实际流量节省。
5. **用同一服务负载测结果。** 固定模型版本、提示长度分布、输出长度、并发、batch 与硬件，分别看 KV 显存、decode 延迟、吞吐、并发上限和任务质量。只报一个 token/s 数字，无法说明该优化对目标业务是否有效。

如果面试官追问“你会选哪种”，先问服务主要受什么限制：显存容量、长上下文 decode 带宽、质量目标，还是现有模型和 kernel 的兼容性。再用目标工作负载的测量结果作决定，不把某一种结构当成所有系统的默认答案。

## 4.10 面试问题与练习

### 4.10.1 面试问题

**问题一：MHA、MQA 和 GQA 的核心区别是什么？**

MHA 为每个 Query head 保留独立 K/V；MQA 让所有 Query heads 共用一组 K/V；GQA 让每组 Query heads 共用一组 K/V。Query heads 可以保持不变，所以共用 K/V 的 Query 仍然可以各自计算注意力权重。

**问题二：32 个 Query heads、8 个 K/V heads、head width 为 128 时，GQA 每 token、每层要缓存多少元素？**

有 8 组 K/V，每组各保存 Key 和 Value，所以是 $2\times8\times128=2048$ 个元素。在对应的 MHA 设置中需要 $2\times32\times128=8192$ 个元素，因此缓存元素数为四分之一。若使用 BF16，再乘每个元素 2 字节得到字节数；若还要估整批服务，再乘层数与活动历史 token 数。

**问题三：MLA 与 GQA 的缓存思路有什么不同？**

GQA 缓存显式的 Key/Value，但减少 K/V heads 数；DeepSeek-V2 的 MLA 缓存 K/V 的联合低维 latent，并另外保存位置相关 Key。因此 MLA 的缓存要按 latent 与位置宽度计算，不是“一个 K/V head”。

**问题四：为什么缓存元素减少，不代表服务一定同比变快？**

实际延迟还包括权重读取、kernel 效率、内存布局、并行策略和请求调度。实现可能无法充分利用共享的 K/V；即使搬运字节减少，kernel 的访存效率或其他瓶颈也可能主导延迟。应在目标模型、硬件和负载上测量。

**问题五：FlashAttention、PagedAttention 和 GQA 能互相替代吗？**

不能。GQA 改变模型的 K/V 结构；FlashAttention 改 attention kernel 的计算与读写方式；PagedAttention 管理 serving 时的缓存块。它们处在不同层，可以组合。

### 4.10.2 练习

1. 设 $H_q=8$、$H_{\mathrm{kv}}=2$、$d_h=64$。画出 Query 与 K/V head 的分组，再计算单 token、单层 K/V 缓存元素数。
2. 用两句话说明：同一组内的两个 Query 为什么可以从同一组历史 K/V 中读出不同结果？
3. 阅读一个公开模型的配置，记录 Query head 数、K/V head 数、每头宽度、层数和 KV cache 数据类型。按本章公式估算单请求缓存，并注明估算边界。
4. 比较 MQA、GQA、MLA 的原始研究：各自改的是共享 head 数还是缓存表示？实验中的模型、任务和训练条件是什么？
5. 把 GQA、FlashAttention、PagedAttention、MoE 分别归到“模型架构、kernel、serving cache 管理、FFN 路由”层，并说明哪些能组合使用。

## 4.11 本章总结

MHA 为每个 Query head 保存独立 K/V。MQA 让 Query heads 共用一组 K/V；GQA 用 K/V 组数控制共享程度。MLA 改为缓存 K/V 的低维 latent，并在 DeepSeek-V2 的设计中额外保存位置相关 Key。

判断显存变化时，先从模型配置确认 K/V head 或 latent 维度，再按 token、层、活动历史长度和数据类型估算。这个结构账不能单独预测任务质量或端到端 decode 延迟。训练方式、kernel、硬件、请求形状和服务负载都要放到实际评估中。

## 本章面试题

**Q1：为什么注意力结构要改变 K/V 的保存方式？**
回答要点：长上下文推理时每个 token 的 KV cache 随序列增长，成为显存和带宽瓶颈。MQA/GQA 共享 K/V head，MLA 压缩成 latent 表示；改变的是保存与读出结构，仍需看质量和实现代价。

**Q2：MHA、MQA、GQA 的核心区别是什么？**
回答要点：MHA 每个 query head 有独立 K/V；MQA 所有 query head 共享一套 K/V；GQA 将 query heads 分成若干组，每组共享一套 K/V。共享程度减少缓存，但可能损失多样性并增加训练/推理取舍。

**Q3：MLA 怎样压缩 K/V，又怎样保留位置信息？**
回答要点：MLA 把每个 token 的 key/value 压缩成低维 latent 表示缓存，计算时再投影恢复多头 K/V；RoPE 位置部分单独保存，避免压缩破坏位置信号。具体公式和配置依论文与模型版本。

**Q4：GQA 的组数如何影响模型？**
回答要点：组数越少共享越多、KV cache 越小，但 query 多样性受约束；组数越多越接近 MHA，质量可能更好而缓存更大。应看具体模型配置、训练方式和目标硬件下的质量/延迟曲线。

**Q5：比较 MHA/MQA/GQA 时应核对哪些条件？**
回答要点：模型规模、层数、head 数、每头维度、训练 token、数据、任务、计算精度和推理实现都要对齐；只比缓存大小不考虑质量或只比质量不考虑实现，都得不出可迁移结论。

**Q6：为什么 K/V 共享不等于每个 head 读出相同结果？**
回答要点：query 和输出投影仍各不相同，每个 query head 用自己的 query 与共享 K/V 打分并读 value；共享的是 K/V 存储/投影，不是最终输出。因此可保留多路读取，但多样性仍受约束。

**Q7：MQA/GQA 对推理有哪些潜在收益和风险？**
回答要点：收益是更小 KV cache、更高并发和更少内存搬运；风险是模型质量下降、训练不稳定或 kernel/硬件适配不足。需要通过控制实验和线上负载测量，不能仅由理论字节数推断。

**Q8：MLA 的 latent cache 为什么还要保存位置路径？**
回答要点：压缩 latent 可能不保留 RoPE 所需的旋转位置信息，所以实践中分离位置 key/维度。读取时由 latent 恢复内容 K/V，同时用位置分支维持相对位置；版本不同实现细节会变化。

**Q9：论文结果说明了什么，又没有说明什么？**
回答要点：论文通常报告模型质量、显存/吞吐或消融在特定训练配置下的结果；它不能直接证明另一模型、另一硬件、另一上下文长度也会获得相同收益，也不能说明内部每个 head 的作用。

**Q10：怎样用一行公式估算 GQA 的 KV cache 字节？**
回答要点：字节数≈2×层数×KV head 数×head_dim×序列长度×数据类型字节数（K/V 两份），再乘 batch 并计入 block/对齐开销。若用 MLA latent 要改用 latent 维度与额外位置维度，不能用同一公式。
