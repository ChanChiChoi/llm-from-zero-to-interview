# 第 89 章：GLM-5：MoE、MLA 与 DSA 的长上下文架构

GLM-5 把稀疏专家容量、Multi-head Latent Attention（MLA）和 DeepSeek Sparse Attention（DSA）组合在同一主干里：MoE 决定一个 token 经过哪些前馈专家，MLA 决定每个历史位置以什么紧凑表示留在缓存中，DSA 决定当前 query 从这些历史位置中挑哪些来读。本章沿这三条路径说明模型怎样处理长上下文，以及结构上的节省为何不能直接换算成端到端速度或任务质量。

模型级数字以 [GLM-5 技术报告 v2](https://arxiv.org/html/2602.15763v2) 与[固定配置 revision](https://huggingface.co/zai-org/GLM-5/blob/c35b39f62af17ae76fd6dc5e95a7824d8c01a207/config.json) 为依据；DSA 的一般机制参考 [DeepSeek-V3.2 技术报告](https://arxiv.org/html/2512.02556v1)。报告、配置和一般算法来源承担不同证据职责，不能互相代替。

## 89.1 GLM-5 的模型身份与结构账本

先固定公开资料中能确认的模型结构，再区分参数容量、每 token 激活、层数和位置范围。这里有一处不能忽略的来源差异：技术报告正文写 80 层，附录表列出的主干层数为 3 个 dense 加 75 个 MoE，固定配置则写 78 个 hidden layers。报告没有说明如何对齐这些口径，因此下文并列保留，不猜测哪一项应该替代另一项。

| 结构项 | GLM-5 报告 / 固定配置 | 能支持的判断 | 不能直接推出 |
|---|---|---|---|
| 参数规模 | 744B total、40B active | 总容量与发布方每 token 激活口径不同 | 权重常驻量、单请求显存、TTFT 或 p99 |
| MoE 结构 | 256 个 routed experts；每 token 选 8 个 routed experts，另有 1 个 shared expert | 前馈路径采用稀疏专家选择 | 专家通信拓扑、每卡权重驻留和负载均衡效果 |
| 层数 | 报告正文 80；表 10 为 3 dense +75 MoE；配置 `num_hidden_layers=78` | 来源之间存在未解释的计数差异 | 不能自行把 MTP 层加进或从主干中扣除来“修正”报告 |
| 位置范围 | 配置 `max_position_embeddings=202752` | 固定配置允许表示到该位置范围 | 任意任务都能同等质量地利用这一长度 |
| DSA 字段 | `index_topk=2048`、32 个 indexer heads、head dim 128 | 固定配置中存在这些候选选择字段 | 所有请求最终恰好只读取 2048 个历史 token |

### 89.1.1 报告层数与固定配置的冲突

报告表 10 还单独列出 1 个 MTP layer，并注明其参数统计包含 MTP 参数、不包含 word embeddings 和输出层。这个表注没有解释正文的 80 与 `3 + 75`、配置 78 之间的差异，所以本章将它视为公开材料中的未解决口径冲突。引用时应说明数值来自哪一处，而不是把不同字段合并成一张看似一致的账本。

报告可能把层总数与 MTP/embedding 参数混在不同表中：表 10 的层数/参数口径需注明是否含 MTP、是否不含 embedding；固定配置的 num_hidden_layers 与发布表不一致时，要并列版本/口径，不能简单判错或相加。

### 89.1.2 Total、active 与最大位置数各自回答什么

744B 表示报告统计口径下的总参数量；40B 是每个 token 经过模型时的激活参数口径。对 MoE 来说，这两个数字回答不同问题：总参数与专家容量有关，active 参数描述一条 token 路径参与计算的规模。

但 40B 不等于“推理只需存下 40B 参数”。某个 token 只会触发部分 routed experts，不代表其他专家权重无需加载或驻留。实际内存还取决于权重量化格式、专家如何分片、并行方式、共享专家、通信缓冲区、MLA/索引状态以及同时处理的请求数。只凭 total/active 不能推导单机部署容量或延迟。

配置的 `max_position_embeddings=202752` 是位置范围字段，报告中的 28.5T 是训练 token 规模；前者不证明任意任务都能有效使用同样长的上下文，后者也不披露完整数据组成或训练 recipe。

### 89.1.3 Dense 与 MoE 层及路由字段

报告表 10 和固定配置共同给出 3 个 dense 层、后续 MoE 层的频率，以及 256 个 routed experts、每 token 选择 top-8、1 个 shared expert。它们可以说明主干中 dense 与稀疏前馈层的排列和公开路由宽度，但不足以恢复 router 的完整负载均衡算法、专家通信拓扑或生产溢出策略。

沿着一枚 token 的隐状态追踪：它进入 MoE 层后，router 在候选专家中产生选择；该 token 被送往选中的 8 个 routed experts，同时 shared expert 也参与共享路径；各分支结果随后汇合，进入后续主干层。

这里的“8 个”是 routed expert 的选择数，不含 shared expert。路由分支稀疏不代表前馈层没有通信成本：token dispatch/combine 会在专家分片时带来跨设备搬运，热门专家也可能造成负载不均。GLM-5 的公开参数字段没有给出目标部署中的通信拓扑、溢出行为和每卡常驻权重，因此这些应留作系统测量问题。

## 89.2 MLA-256：用 latent KV 表示历史

标准注意力若为每个历史位置保留所有头的完整 key 和 value，缓存会随上下文长度和层数持续增长。MLA 的思路是先把每个位置的 KV 信息压到较紧凑的 latent 表示，再由当前 query 路径恢复或读取所需的头部表示。这样减少的是每个位置需要保存的历史表示维度；它没有把历史文本变成摘要，也没有消除 query 与历史内容之间的注意力计算。

GLM-5 报告称其 latent KV-cache 为 576 维；固定配置提供了更细的字段分解：KV latent rank 为 512，RoPE 相关 QK 子空间为 64，QK head dim 为 256，其中 NoPE 部分为 192，value head dim 也为 256。这里的维度分别指不同对象，不能都当成同一份缓存大小。

### 89.2.1 Query latent 与 KV latent 分别保留什么

当前 token 的查询侧表示决定它怎样询问历史；历史位置的 KV latent 则保存后续可被读取的键值信息。GLM-5 配置给出 `q_lora_rank=2048`、`kv_lora_rank=512`。[Transformers v5.12.0 的 GLM-MoE-DSA 文档](https://huggingface.co/docs/transformers/v5.12.0/model_doc/glm_moe_dsa)及[固定实现](https://github.com/huggingface/transformers/blob/v5.12.0/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py)说明，该版本的 DSA indexer 使用 MLA 的 query latent 路径，因此 query 低秩路径也是选择历史候选时的输入来源之一。这只支持该版本 Transformers 实现，不代表 Z.ai 私有或其他 serving runtime 的 kernel。

这个结构把两种工作分开：indexer 先用较轻的查询/索引表示挑出位置；主 attention 再对选中位置的内容表示计算注意力。latent 是模型内部表示，不是可独立解释的自然语言摘要；512 这个 rank 也不能单独回答实际 cache 使用多少字节，因为还需要知道数据类型、位置子空间、索引键和运行时布局。

### 89.2.2 576 维缓存与 QK 位置子空间

固定配置的 `kv_lora_rank=512` 与 `qk_rope_head_dim=64`，和报告给出的 576 维 latent KV-cache 相呼应。对 QK head，配置另外列出 `qk_nope_head_dim=192` 与 `qk_rope_head_dim=64`，合成 256 维 QK head；value head 则是 256 维。KV cache 的 576 维与 QK head 的 256 维不是一个量，不能拿后者替代前者做缓存估算。

若只想做一个简化字节估算，可以明确假设每个缓存维度使用 BF16，再估计 latent 部分；这只是一项教学计算。真实每 token 缓存还可能包含 DSA indexer key、其他位置状态、对齐填充和系统元数据，配置字段本身并未给出完整部署账本。

### 89.2.3 MLA-256 与 Muon Split 的训练/解码取舍

GLM-5 报告把 MLA 与 GQA-8 作了模型实验比较：576 维 latent KV-cache 在其 Muon 训练设置中未达到 GQA-8 对照表现。Muon Split 将 Q/K/V 上投影按注意力头拆开，分别做矩阵正交化，使不同头可以有各自的更新尺度；报告称这改善了 MLA 对照结果，并观察到预训练 attention logits 的尺度稳定。

报告还讨论 MLA-256：将 QK head dimension 从 192 增至 256，同时把 head 数减少三分之一；作者称这样维持训练计算和参数量口径，并降低解码时的计算量。上述结论绑定报告中的实验设计和训练配方。它说明架构、优化器与 head 维度需要协同考虑，不能直接推成任意硬件上的 decode 加速或所有任务上的质量结论。

## 89.3 DSA：从相关性评分到稀疏主注意力

DSA 将长历史访问拆成两步。第一步由轻量 indexer 给历史位置打分并挑选候选；第二步由主 attention 在候选上计算内容权重。理解这一分工很重要：indexer 只决定主 attention 有机会读取哪些位置，候选内的注意力权重仍由主 attention 根据自己的 query-key 关系计算。[Evan Feng 的 GLM-5 Notes](https://fyf-spec.github.io/blogs/GLM-5-notes/GLM_Notes.html)也以这两步帮助读者连接 DSA 与 MLA；具体模型字段和通用算法定义仍分别以固定配置和原始报告为准。

### 89.3.1 Indexer 为当前位置筛选历史位置

对当前位置 $t$，indexer 使用当前 query 侧表示与历史位置的键产生逐位置分数；因果可见范围外的位置不能成为候选。分数表达的是“是否让主 attention 有机会读取”，不是主 attention 的 softmax 权重，也不是对历史内容的语义摘要。下面公式给出 DeepSeek-V3.2 报告中的一般形式。

DeepSeek-V3.2 报告给出的通用 DSA index score 是[原报告 §2.1](https://arxiv.org/html/2512.02556v1)：

```math
I_{t,s}=\sum_{j=1}^{H^I} w^I_{t,j}\,\mathrm{ReLU}\left(\mathbf{q}^I_{t,j}\cdot\mathbf{k}^I_s\right), \qquad s\le t.
```

这里 $t$ 是当前 query 位置，$s$ 是一个因果可见的历史位置，$j$ 遍历 indexer heads。$\mathbf{q}^I_{t,j}$ 来自当前 token，$\mathbf{k}^I_s$ 来自历史 token，$w^I_{t,j}$ 用于合并不同 indexer heads 的分数。这个公式说明 DSA 一般怎样对位置形成相关性分数；它来自 DeepSeek-V3.2 原报告，不意味着 GLM-5 已公开完全相同的 scorer 训练目标或 kernel。

### 89.3.2 Top-k 候选与 MLA 主 attention 的衔接

将全部可见历史分数送入 Top-k，得到当前位置的候选集合：

```math
\mathcal{S}_t=\mathrm{TopK}_{s\le t}(I_{t,s}).
```

随后，主 attention 在选中的 KV 条目上计算自己的 softmax 权重并汇总内容：

```math
\mathbf{u}_t=\sum_{s\in\mathcal{S}_t}a_{t,s}\mathbf{v}_s.
```

这里 $a_{t,s}$ 表示主 attention 在候选集合内归一化得到的内容权重，$\mathbf{v}_s$ 是对应的 value 表示；该式是普通 attention 加权求和的简写，不是 GLM-5 专属实现公式。因此有三种不同的量：$I_{t,s}$ 是筛选分数，$\mathcal{S}_t$ 是位置集合，$a_{t,s}$ 是候选内的主 attention 权重。即使某个历史位置很重要，只要它没有进入 $\mathcal{S}_t$，当前这一步的主 attention 就无法通过这条读取路径看到它。

配置中的 `index_topk=2048` 是候选数相关字段，不足以断言每种请求、每一层或每一个 runtime 路径都恰好只读取 2048 个原始 token。因果约束、索引状态、实现布局和其他保留路径都可能影响最终访问集合。更准确的说法是：GLM-5 固定配置公开了 top-k 值 2048。

### 89.3.3 内容选择与固定稀疏模式的区别

滑动窗口等固定模式在模型结构中预先规定可访问的相对位置；DSA 则依据当前 query 与历史表示动态选择位置。固定窗口不需要为每个 query 再从整段历史中学习排序，但可能无法访问远处相关内容；DSA 可以把候选位置分配给不同内容，却需要付出索引扫描、Top-k 和漏召回风险。

第 19 章介绍固定窗口和稀疏连接模式；这里聚焦 GLM-5 采用的 query-conditioned 访问路径。DSA 不是“先做完整 softmax 再删掉小权重”，而是先由 indexer 形成候选集合，再让主 attention 对有限候选计算内容权重。

## 89.4 跟踪一次 DSA 读取并拆开成本

### 89.4.1 从历史候选到 attention 输出的执行轨迹

下面的玩具轨迹用五个历史位置说明一次 query 如何从打分走到内容聚合。所有分数、向量和权重均为教学设定，并非 GLM-5 的参数、日志或实测结果。

假设当前 query 可见历史位置 $p_1$ 至 $p_5$，indexer 给出的分数如下。为便于追踪，本例只选两个候选：

| 历史位置 | Indexer 分数 | 是否进入 Top-2 |
|---|---:|---|
| $p_1$ | $0.05$ | 否 |
| $p_2$ | $1.3$ | 是 |
| $p_3$ | $0.2$ | 否 |
| $p_4$ | $0.9$ | 是 |
| $p_5$ | $0.1$ | 否 |

主 attention 现在只读取 $p_2$ 与 $p_4$。假设主 attention 在这两个候选上的内容权重为 $0.75$ 和 $0.25$，对应的 value 向量分别为 $(2,0)$ 与 $(0,4)$，那么输出为：

```math
\mathbf{u}_t=0.75(2,0)+0.25(0,4)=(1.5,1).
```

这一步体现了两个不同判断。Indexer 根据自己的分数决定候选位置；主 attention 再根据当前内容表示决定候选内的权重。若 $p_3$ 才含有问题所需的定义，但它没有进入候选，后面的 attention 加权无法补回这条缺失信息。

### 89.4.2 主 attention 与 indexer 的序列复杂度

对长度为 $L$ 的序列，主 attention 每个 query 只处理 $k$ 个候选时，其核心注意力工作量可按 $O(Lk)$ 理解，其中 $k\ll L$。但要知道哪些位置进入 Top-k，indexer 仍需为 query 与历史位置打分；[DeepSeek-V3.2 报告 v1](https://arxiv.org/html/2512.02556v1)指出其序列级打分量级仍为 $O(L^2)$，只是每个打分的维度和成本较小。

在逐 token decode 中，新 query 仍需针对增长中的前缀筛选位置；所选内容的主 attention 则只处理候选集合。因而 DSA 把一部分成本从完整内容注意力转到轻量索引，不会自动将整条访问路径变成线性复杂度。

### 89.4.3 召回、缓存和硬件实现三本账

判断 DSA 是否有效，至少需要分开看三件事：indexer 选中的位置是否覆盖目标证据；MLA latent 和 indexer key 分别占用多少缓存；Top-k、稀疏 gather 和内存访问是否抵消主 attention 少读 token 的收益。候选召回、最终 evidence recall、任务成功、prefill/decode latency 与吞吐不能互相代替。

[NVIDIA 的稀疏注意力工程分析](https://developer.nvidia.com/blog/co-designing-sparse-attention-for-efficient-long-context-inference/)将 indexer、Top-k 和 core attention 拆成不同阶段，并说明稀疏性会把长上下文成本转移到 indexer 与数据访问上。文中的 kernel 结果绑定 DeepSeek-V3.2/NVIDIA 的实现和测量条件，不是 GLM-5 的吞吐或延迟数据。GLM-5 的配置和技术报告也没有提供本项目独立的 index recall、目标硬件 profile 或完整 kernel 复现。

## 89.5 从 dense 基座迁移到 DSA 的训练证据

DSA 不只是推理时加上的一个过滤器：候选集合决定主 attention 能读取哪些位置，模型必须适应这种稀疏访问模式。DeepSeek-V3.2 原报告披露了一种通用的 dense warm-up 与 sparse training 流程，可帮助理解 indexer 如何开始与主 attention 协作；GLM-5 报告则给出自己的继续训练阶段和部分预算。两类来源不能拼成同一份 GLM-5 recipe。

### 89.5.1 Dense warm-up 如何为 indexer 建立监督

在 [DeepSeek-V3.2 技术报告 v1](https://arxiv.org/html/2512.02556v1) 描述的 warm-up 中，主 attention 仍为 dense，训练目标让 indexer 输出的位置分布贴近聚合后的主 attention 分布；之后进入 sparse stage，模型在选出的候选集合上继续适配。这样安排的直觉是先让 indexer 学到较合理的选择信号，再让主模型适应真正受限的稀疏读取。

该论文给出的具体 warm-up 步数、序列长度、学习率和训练 token 数属于 DeepSeek-V3.2 自身。GLM-5 报告没有说它逐项复用了 DeepSeek 的 loss、冻结参数方式或训练预算，不能把两者混写。

### 89.5.2 GLM-5 报告披露的迁移阶段

据 [GLM-5 技术报告 v2](https://arxiv.org/html/2602.15763v2)，DSA 训练从 mid-training 末尾的基础模型开始，采用两阶段迁移：先进行 1,000 steps 的 dense warm-up，每步使用 14 条长度为 202,752 的序列，warm-up 最高学习率为 $5\times10^{-3}$；之后进行 20B tokens 的 sparse adaptation。附录另报告 sparse adaptation 使用常数学习率 $10^{-5}$。这些都是作者公开的训练说明，尚不足以恢复完整 indexer loss、数据组成、实现和本地复现过程。

### 89.5.3 MLA/DSA 长上下文表格的证据边界

[GLM-5 技术报告 v2](https://arxiv.org/html/2602.15763v2)列出了 MLA 与 DSA base models 的 128K 对照：

| 报告任务 | MLA | DSA |
|---|---:|---:|
| MQ-NIAH-128K | 100.0 | 100.0 |
| MV-NIAH-128K | 95.5 | 97.0 |
| SQuAD-128K | 79.7 | 86.0 |
| HotpotQA-128K | 66.3 | 63.0 |

这些数字是报告作者在指定基座、训练和评测任务下的结果；HotpotQA 一项中 DSA 低于 MLA。报告据此认为 DSA 继续训练后长上下文表现接近 MLA，但四个任务不能证明所有长上下文任务都无损。报告还给出长序列 attention-compute 降低约 1.5–2 倍的作者主张；它不是端到端延迟、吞吐或单位任务成本的独立测量。

## 89.6 GLM-5 系列边界与架构结论

系列名称相近不代表配置、训练结果或性能数据可以跨版本迁移；以下各节分别标明 GLM-5 与后续版本的章节职责。

### 89.6.1 GLM-5.2 的 IndexShare 与 MTP 属于增量专题

GLM-5.2 的跨层 IndexShare 改变的是候选选择的重复计算；MTP 则关联未来 token 预测与推测生成。二者是后续版本的独立字段和机制，不能倒写成 GLM-5 配置。[第 86 章](86-glm-5.2-indexshare-mtp长上下文架构.md)展开 IndexShare 与模型专属 MTP 证据；通用 MTP 训练目标见[第五册第五章](../../book-05-llm-training/chapters/05-预训练目标与训练循环.md)，推测解码和接受校正见[第二十四册相关章节](../../book-24-llm-inference-engine/chapters/61-mtp与多token预测.md)。

### 89.6.2 GLM-5.3-Flash 是独立混合架构案例

GLM-5.3-Flash 的 KDA/稀疏注意力混合、mHC 与视觉路径由[第 84 章](84-glm-5.3-flash混合注意力与视觉闭环.md)承接。该版本的递归 state、层布局、视觉模块和效率数字不能迁移为 GLM-5 主干的事实。

GLM-5.3-Flash 是独立 checkpoint/混合架构（KDA/稀疏注意力/mHC/视觉），不能把 GLM-5 的 DSA/MLA 配置直接套过去；跨模型比较要各自固定版本/层表/上下文/精度，再讨论机制相似与差异。

### 89.6.3 配置、报告、实现与实测分别支持什么

GLM-5 技术报告标题还讨论 slime、异步 Agent RL 与 Agentic Engineering；它们分别属于训练基础设施、后训练算法和宿主工作流，不是 DSA/MLA/MoE 主干的组成部分。本章聚焦注意力、专家路由和长上下文访问。固定配置可以确认公开字段，报告支持作者披露的训练/实验主张，通用 DSA 论文说明算法形式，固定版本源码只说明该版本实现；没有 GLM-5 专属召回评测、完整 kernel 和目标硬件数据时，不能把这些证据升级成端到端质量或性能结论。

可以用三条问题复核架构结论：配置是否说明了具体对象与版本；报告是否给出了支持相应效果的任务和条件；结构代价是否覆盖 indexer、主 attention、缓存、通信和候选漏检。若没有实现或目标硬件数据，就把 kernel、召回和端到端性能列为待测项，而不是从模型字段直接推出结果。

## 89.7 检查架构理解与面试讨论

### 89.7.1 面试追问：从路由、缓存与候选访问解释设计

**问：744B total / 40B active 能否直接告诉我们部署需要多少显存？**

答：不能。total 与每 token active 是不同的参数口径。还要知道专家如何分片和驻留、权重 dtype、共享专家、通信缓冲区、MLA 与 indexer 缓存、工作区和并发数。

**问：`index_topk=2048` 是否表示每个 query 最终只看 2048 个历史 token？**

答：它是固定配置里的候选选择字段，不能独自确定所有请求和实现路径最终读取的原始 token 集合。需要检查因果规则、候选路径和实现，再测 index recall 与最终 evidence recall。

**问：DSA 的主 attention 是 $O(Lk)$，为什么不能称整层注意力是线性的？**

答：indexer 仍要给 query 的历史位置打分，整段序列的打分量级仍可达 $O(L^2)$；Top-k 和稀疏 gather 也有代价。$O(Lk)$ 只描述稀疏主 attention 的核心项。

**问：GLM-5 的 576 维 latent KV-cache 能直接换算成完整请求显存吗？**

答：不能。它只描述报告中的 latent KV 维度；还缺 dtype、层数口径、indexer keys、workspace、批次和实际布局。配置与报告对层数的计数也存在未解释差异。

**问：报告写 80 层，为什么配置是 78？**

答：公开报告正文写 80；附录列 3 个 dense 加 75 个 MoE 主干层，固定配置是 78 个 hidden layers，并单列 MTP。材料没有解释差异，准确回答应保留未决状态，不能自行调和。

### 89.7.2 练习：账本计算与候选漏检分析

1. 仅用固定配置复原前三个 dense 前馈层、MoE 层、256 个 routed experts、top-8 与 shared expert 的结构账本；另列出 80/78 层来源差异。
2. 用任意合成分数给五个历史位置排序，手工执行 Top-2，再用另一组主 attention 权重和 value 向量算出输出。解释为什么 indexer 分数不能直接当成主 attention 权重。
3. 将 DSA 总工作拆成 indexer、Top-k、稀疏主 attention、缓存/索引搬运四项；说明哪一项有 $O(L^2)$ 的扫描量级，哪一项按 $O(Lk)$ 计算。
4. 在 BF16 假设下估算 512 维 latent 与 64 维 RoPE cache 的每位置 payload，再列出尚未计入的 indexer key、元数据和实际布局；不得把教学估算写成 GLM-5 实际显存。
5. 为报告中的四个 128K 任务制作一页 MLA/DSA 结果表，标记 DSA 较低的任务，并说明这些结果不支持哪些普遍结论。

## 本章面试题

**Q1：GLM-5 的模型身份与结构账本应包含什么？**
回答要点：固定发布/revision 的层数、hidden/head、MLA 配置（latent 维度/位置分支）、MoE 专家/top-k/共享、DSA 稀疏层与 indexer、上下文/位置、训练 token 和精度；模型名不替代配置/论文。

**Q2：MLA-256 用 latent KV 表示历史是什么？**
回答要点：MLA 将每 token 的 K/V 压成 latent（如 256 维或配置值）缓存，读取时投影恢复多头表示；另有位置分支/维度。256 不是全部 KV 字节，还乘层数/序列/batch/精度和位置开销。

**Q3：DSA 从相关性评分到稀疏主 attention 怎样工作？**
回答要点：indexer 对历史位置打分并选 Top-K 候选；主 attention 仅在候选上做 QK/softmax/V 加权，减少历史读取。indexer 扫全历史仍成本高，候选漏掉会影响证据访问。

**Q4：跟踪一次 DSA 读取并拆开成本？**
回答要点：当前 query→indexer 扫历史算分→Top-K 选择/取 KV→主 attention 在 K 项上聚合→输出/后续层；分别计 indexer 计算/内存、KV 读取、主 attention FLOPs、候选遗漏和训练适配成本。

**Q5：从 dense 基座迁移到 DSA 的训练证据包括什么？**
回答要点：公开报告可能描述 dense warm-up 后稀疏训练/继续训练、数据/预算和对质量的影响；需要看消融（直接稀疏 vs warm-up）、训练 token、任务/长度，不能假设加 Top-K mask 就复现。

**Q6：GLM-5 系列边界与架构结论是什么？**
回答要点：GLM-5/GLM-5.2/5.3-Flash 等配置和增量不同（IndexShare、MTP、混合层等）；只能在各自版本/条件下讨论，总体成绩归因需消融，未披露内部细节保留未知。

**Q7：DSA 与 MLA 怎样组合？**
回答要点：MLA 提供压缩 KV 表示/内存；DSA 决定每个 query 读取哪些位置的压缩 KV（sum index）。两者分别改存储与稀疏访问，也可与局部/递归混合；总成本/质量按配置测。

**Q8：DSA 的质量风险与评估？**
回答要点：indexer 漏选关键证据、Top-K 对长程/多跳不足、候选偏差；应测证据距离/位置/干扰、多跳检索和长上下文，比较 dense/full attention 与不同 K 的曲线。

**Q9：训练/推理实现为何会影响 DSA 结果？**
回答要点：indexer kernel、Top-K、KV 布局、block/并行、稀疏选择和融合实现决定效率；训练需与推理稀疏契约一致，否则质量/速度下降。配置正确不代表实现高效。

**Q10：面试中怎样回答 GLM-5 的 DSA 与 MLA？**
回答要点：先画 MLA 压缩存储与 DSA 稀疏选择两条账；再讲 indexer 成本/漏选、训练迁移和版本差异；最后给资源/质量测量与消融边界，不把 GLM-5 分数归给单一 DSA。
