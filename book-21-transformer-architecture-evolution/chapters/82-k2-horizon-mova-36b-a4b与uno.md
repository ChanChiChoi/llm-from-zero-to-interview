# 第 82 章：K2-Horizon：3.7B Dense、MoVA 36B-A4B 与 Uno 扩散适配器

K2-Horizon 同一家族里有 dense 模型、带稀疏专家的模型，也有附加扩散草稿分支的模型。读这类发布时，容易把模型名称、参数量、配置字段和推理方法混成一件事。本章沿一层 Transformer 的信息流拆开它们：3.7B 展示 dense 路径；36B-A4B 在 attention 的 value 生成和 FFN 两处加入专家；Uno 则给 0.9B 与 7B 的自回归模型附加并行草稿和精确验证机制。

读完本章，读者应能说明每种路由作用于什么张量、参数和 KV 状态分别怎样计数，以及公开比较能支持到什么结论。读者应已了解基础 Transformer、GQA、MoE 与自回归生成；MoE 的通用路由由本册第 21 章展开，本章聚焦 K2-Horizon 的具体结构。

## 82.1 固定 K2-Horizon 的模型身份与参数口径

“K2-Horizon”是模型家族名；“K2-Horizon-3.7B”和“K2-Horizon-MoVA-36B-A4B”是不同 checkpoint；技术报告、模型卡、配置文件和模型实现又是不同证据对象。讨论一项结构时，要先固定具体模型和版本：报告适合核对作者披露的训练与实验，配置适合核对字段，实现适合跟踪指定版本的前向计算。某个固定提交可复核它自己的内容，不能代表之后的提交或所有运行后端。

下表按 IFM 技术报告 Table 1 区分参数口径。3.7B 和 36B-A4B 是名义规模标签；报告列出的 total parameters、backbone parameters 和 active backbone parameters 不是同一个数。对 36B-A4B，发布标签中的“约 4B active”对应报告表中的 4.665B active backbone parameters。模型名和报告口径见 [IFM 作者技术报告](https://arxiv.org/abs/2611.21003v1)；结构字段分别可在 [36B 固定配置](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B/blob/3fb5edfa484350459fb6b7461f80b5701b7dd6b4/config.json) 和 [3.7B 固定配置](https://huggingface.co/IFM/K2-Horizon-3.7B/blob/364e884e27fad049a325b9246902a28d25f2da11/config.json) 中复核。

| 报告口径 | K2-Horizon-3.7B | K2-Horizon-MoVA-36B-A4B |
| --- | ---: | ---: |
| 名义模型标签 | 3.7B | 36B-A4B，约 4B active |
| Total parameters | 5.058B | 37.445B |
| Backbone parameters | 3.775B | 36.162B |
| Active backbone parameters / token | 3.775B | 4.665B |

### 82.1.1 报告、模型卡与固定 revision 分别支持什么

IFM 报告 v1 于 2026-11-16 提交，给出架构说明、训练阶段和作者自己的比较结果。模型卡描述对应模型的公开属性；固定配置把层数、头数和专家数写成字段；固定实现则能回答这些字段怎样进入前向计算。三者可以互相对照，但作用不同：例如配置中的最大位置数不是长上下文任务质量的测量，源码中的路由逻辑也不能证明某个 benchmark 的结果。

本章引用的 36B 固定配置与实现分别来自提交 3fb5edfa484350459fb6b7461f80b5701b7dd6b4；3.7B 配置来自提交 364e884e27fad049a325b9246902a28d25f2da11。这些链接让读者能复查本章的字段和实现语义。若仓库后来更新，应先比较 revision，再判断原文是否仍适用，不能把新旧实现无条件合并。

### 82.1.2 名义规模、存储参数和 active 参数不能互换

Total parameters 是报告所计入的完整模型参数口径；backbone parameters 排除 input embedding 与 output projection；active backbone parameters 描述每个 token 实际经过的 backbone 参数规模。dense 模型的参数每个 token 都会参与，因而 3.7B 的 active backbone 数与 backbone 数相同。36B-A4B 则把大量参数放在稀疏专家中，一个 token 只经过所选专家，所以 active 数小于存储数。

“active 参数较少”只描述参数激活口径，不能直接推出权重显存、FLOPs、吞吐或延迟。若推理时全部专家都常驻设备，存储仍受 total 参数影响；若专家分散在不同设备，通信和负载也会改变实际开销。每种结论都需要自己的计算或测量口径。

## 82.2 3.7B Dense 与 36B-A4B 的 block 排布

两个模型共享 hidden size、GQA 头数和长上下文配置，但层数与 FFN 路径不同。3.7B 的 36 层都走普通 attention 和 dense FFN；36B-A4B 的前 3 层仍是普通 attention 加 dense FFN，后 45 层同时启用 MoVA attention 与 sparse MoE FFN。这个排布来自配置和 `K2HorizonDecoderLayer` 对 `sparse-layer` 的判断，不能只凭模型名推断。

| 结构字段 | 3.7B dense | 36B-A4B |
| --- | ---: | ---: |
| Transformer 层 | 36 | 48 |
| Hidden size | 2,560 | 2,560 |
| Query heads / KV heads | 32 / 8 | 32 / 8 |
| Head dimension | 128 | 128 |
| Dense FFN intermediate size | 10,240 | 6,144（前三层） |
| 稀疏层 FFN | 无 | 后 45 层：100 routed experts，top-8，另有 1 个 shared expert |
| MoVA value experts | 无 | 后 45 层：64 个候选，top-4 |
| Attention gate | 关闭 | Softplus |

### 82.2.1 3.7B 的 dense attention、GQA 与 FFN

3.7B 配置列出 36 层、hidden size 2,560、32 个 query heads、8 个 KV heads、每个 head 128 维，以及 intermediate size 10,240。32 个 query heads 分成 8 组，每组 4 个 query heads 共用一组 K/V；这是 GQA 的头部关系，不是四个 query 合成一个 query。每层仍有一条普通 dense FFN 路径。

固定配置把 36 层都列入 `mlp_only_layers`，同时将 `num_experts` 和 `mova_num_experts` 设为 0，`attention_gate_func` 为空。因此在该 revision 中，3.7B 不做 FFN 专家路由、不做 MoVA value 路由，也不启用 softplus attention gate。这里讲的是这个 dense checkpoint 的结构，不代表家族的每个成员。

### 82.2.2 36B-A4B 的前三层与后四十五层

36B-A4B 的配置列出 `mlp_only_layers: [0, 1, 2]`、48 层和 `decoder_sparse_step: 1`。实现先判断当前层是否不在 `mlp_only_layers` 且启用了 FFN experts；这个 sparse-layer 条件同时决定 attention 和 FFN 的类型。于是 0、1、2 层走普通 attention 与 dense FFN；3 至 47 层走 MoVA attention 与 sparse MoE FFN，共 45 层。

字段名 mlp_only_layers 容易让人以为“只有 MLP 被改动”或“这些层仍用了 MoVA attention”。实际实现恰好把这些层标成非 sparse：它们的 attention 也回到普通路径。理解某个配置字段时，要看它在实现中的分支作用，而不是仅按字段名字面解释。

### 82.2.3 3.7B 不是 36B 的 matched dense baseline

3.7B 和 36B 的 hidden size、GQA 头数与位置配置相同，但层数分别是 36 和 48，dense FFN 尺度也不同；36B 还同时加入 MoVA、FFN MoE 和 attention gate。它适合作为同家族的 dense 架构案例，不是“只把 MoVA 关掉、其他设置完全相同”的 36B 配对版本。

IFM 报告拿来与 36B-A4B 比较的主要 dense 模型是 32B。即使训练数据与设置相同，这仍是整体模型配置的比较，不等同于对 MoVA 做单变量消融。不能拿 3.7B 与 36B 的分数差来归因 MoVA 的效果。

## 82.3 Grouped RMSNorm：在特征组内控制归一化尺度

3.7B 和 36B-A4B 都使用两组 Grouped RMSNorm。普通 RMSNorm 在一个 hidden vector 的全部特征上计算均方根；Grouped RMSNorm 先把特征分组，再分别在每组内部计算均方根。分组改变的是统计范围，归一化仍保留 RMSNorm 的核心做法：除以均方根，不减去均值。

### 82.3.1 标准 RMSNorm 与组内均方根

设一个 hidden vector 被分成 $G$ 组，每组有 $m=d/G$ 个分量，其中 $d$ 是 hidden size。对第 $g$ 组，先计算该组的 RMS，再对组内每个分量缩放：

$$
r_g = \sqrt{\frac{1}{m}\sum_{j=1}^{m}x_{g,j}^{2}+\epsilon},
\qquad
y_{g,j}=\gamma_{g,j}\frac{x_{g,j}}{r_g}.
$$

这里 $\epsilon$ 用于避免分母过小，$\gamma$ 是逐特征可学习缩放参数。若 $G=1$，统计范围就是整个向量；若 $G=2$，两半特征各自归一化，某一半的尺度不会直接被另一半的平方和稀释。K2-Horizon 的 layernorm_num_groups 为 2，hidden size 为 2,560，因此每组有 1,280 个特征。

在暂时省略 $\gamma$ 的归一化结果中，每个分量满足 $|x_{g,j}/r_g|\leq\sqrt{m}$：该分量的平方不会超过同组所有分量平方和，而分母使用的是组内均方根。加回可学习缩放后，上界还会乘以对应 $|\gamma_{g,j}|$；所以这个关系说明归一化尺度受组宽影响，不是最终网络输出的固定上界。

### 82.3.2 上界和稳定性主张的适用边界

IFM 报告用组内归一化的幅度讨论训练稳定性，并报告它在 K2-Horizon 多个模型规模的训练中有帮助。这是作者在其模型、数据和训练 recipe 下给出的经验结论（[技术报告 §2.1](https://arxiv.org/abs/2611.21003v1)）。它不证明 grouped RMSNorm 在任何模型、优化器或精度设置下都更稳定，也不意味着组数越多越好。

把统计范围切小会改变每组所依据的尺度；实际影响还取决于网络其他部分、可学习权重和训练过程。读者可以从公式推断“不同组的 RMS 分开计算”，但稳定性收益仍应作为报告中的实验观察，而非仅从公式推出的普遍定理。

## 82.4 MoVA：稀疏专家改变 attention 的 value 生成路径

标准 attention 对每个 token 生成 query、key 和 value。query 与 key 的相似度决定当前 token 从哪些历史位置读取；这些权重再对历史 value 做加权求和。MoVA（Mixture-of-Value Attention）只把 value projection 改成按 token 路由的多个候选映射：它不复制完整 attention head，也不替 query-key attention 选择历史位置。IFM 报告 §2.2 与固定实现中的 K2HorizonMoVAAttention 分别说明了设计和执行路径（[报告](https://arxiv.org/abs/2611.21003v1)，[固定实现](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B/blob/3fb5edfa484350459fb6b7461f80b5701b7dd6b4/modeling_k2_horizon.py)）。

在 36B-A4B 的稀疏层里，一条 token 的 value 路径可以概括为：

| 阶段 | 当前 token 上发生的动作 | 输出 |
| --- | --- | --- |
| 路由打分 | 当前 hidden state 对 64 个 value experts 打分 | 本 token 的候选专家排序 |
| Top-4 选择 | 从带 selection bias 的分数中选 4 个专家 | 4 个 expert id |
| 专家计算与合并 | 4 个 value projection 分别计算，经 SiLU 后按路由权重相加 | 一份合并后的 value |
| Attention | Q/K 分数对历史位置做 causal 加权，聚合缓存的 value | 当前 token 的 attention 输出 |

### 82.4.1 从单一 value projection 到 per-token value routing

在普通 attention 中，输入表示 $h_t$ 经过一个 value projection 得到 $v_t=h_tW_V$。GQA 中，value 的输出宽度是 8 个 KV heads 乘以每个 head 128 维，即 1,024 维；之后每 4 个 query heads 共用一组 key/value head。

MoVA 把一张 $W_V$ 换成 64 张候选 value projection，并用当前 token 的 hidden state 计算路由分数。于是两个位置即使经过同一层，也可能选到不同的 value experts。Q 与 K 仍按普通路径由 hidden state 投影并参与 causal attention；被选择的是“当前 token 的 value 怎样生成”，不是“当前 query 看哪些历史位置”。

### 82.4.2 sigmoid score、selection bias、top-4 与混合权重

固定实现先对 router logits 取 sigmoid，得到每个 expert 的原始分数 $s_e$。若配置含 router bias，bias 只加到用于排序的 selection scores 上；top-4 选好后，实现再从原始 $s_e$ 取回分数，做归一化并乘 `router_scaling_factor`。本 revision 的 scaling factor 为 2.5。

对选中的集合 $T$，权重为：

$$
\alpha_e = 2.5\frac{s_e}{\sum_{j\in T}s_j}, \qquad e\in T.
$$

因此这些权重之和是 2.5，不是概率分布，也不是和为 1 的凸组合。选择 bias 能改变“谁进入 top-4”，却不直接改变入选专家的混合比例。

例如，假设本 token 经 bias 排序后选出四个专家，而它们对应的原始 sigmoid 分数依次为 $0.8,0.6,0.4,0.2$。分数总和是 2.0，所以最终权重是 $1.0,0.75,0.5,0.25$，总和为 2.5。这个教学数值只演示归一化和缩放；它不是模型实测路由记录。

### 82.4.3 value experts 的形状、SiLU 与单 token 输出

36B-A4B 的 hidden size 是 2,560。每个 value expert 是一个无 bias 线性映射，把 2,560 维输入投影到 8×128=1,024 维，再经过 SiLU。设本 token 选中的四个专家为 $T$，合并结果为：

$$
v_t=\sum_{e\in T}\alpha_e\,\mathrm{SiLU}(W_eh_t),
\qquad v_t\in\mathbb{R}^{1024}.
$$

四个专家各自计算的是同一 token 的候选 value 表示。加权合并后只得到一份 1,024 维 value，再整理成 8 个 KV heads、每个 128 维，交给常规 attention。它不是为每个被选专家各留一份历史 value。

从公开形状可以推算，一个 MoVA 层存储 $64\times2560\times1024$ 个 value-expert 权重；36B 有 45 个 MoVA 层，合计约 7.55B 个参数。每个 token 在每层只执行其中 4 个专家，对应约 0.472B 个 active value-expert 参数。这是由固定配置和线性层形状推得的参数计数，不等于实测 FLOPs、显存峰值或生成延迟。

### 82.4.4 MoVA 与 query-key attention 的连接

合并好的 $v_t$ 与 K 一起进入 causal attention 的状态更新。对某个 query head，attention 仍按 query-key 分数得到对历史位置的权重，再用这些权重汇总对应 KV head 上的 value：

$$
\mathrm{Attention}(q_t,K_{\leq t},V_{\leq t})
=\mathrm{softmax}\left(\frac{q_tK_{\leq t}^{\mathsf T}}{\sqrt{d_h}}+M\right)V_{\leq t}.
$$

其中 $M$ 是因果 mask，$d_h=128$。MoVA 改变输入给这一步的 value 表示；它不改变这一步用 query-key 分数选择历史位置的逻辑。把“路由到 value expert”和“attention 读取历史位置”称作同一个路由，会把两个不同阶段混在一起。

## 82.5 FFN MoE：与 MoVA 并列的第二条稀疏路径

36B-A4B 后 45 层中的 FFN 也有一套独立的专家路由。每层含 100 个 routed FFN experts，每个 token 选择 top-8，并始终经过 1 个 shared expert。它接收的是 attention 子层之后的 token 表示，输出仍是 hidden-size 表示；MoVA 则在 attention 之前为当前 token 构造 value。两者的专家池、输入状态和输出作用都不同（[36B 固定配置](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B/blob/3fb5edfa484350459fb6b7461f80b5701b7dd6b4/config.json)，[固定实现](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B/blob/3fb5edfa484350459fb6b7461f80b5701b7dd6b4/modeling_k2_horizon.py)）。

### 82.5.1 routed expert 与 shared expert 怎样共同生成 FFN 输出

FFN router 根据当前 token 表示计算 100 个 routed experts 的分数，挑出 top-8。被选专家各自执行一份 SwiGLU 风格的 MLP：gate projection 与 up projection 的结果逐元素相乘后经非线性，再由 down projection 投回 hidden size。选中专家的输出按路由权重求和。

同一稀疏层还会无条件执行 shared expert，并把它的输出加到 routed experts 的聚合结果上。可以把 MoE 子层写成：

$$
y_t=\sum_{e\in T_t}\alpha_e E_e(x_t)+E_{\mathrm{shared}}(x_t),
\qquad |T_t|=8.
$$

其中 $T_t$ 是这个 token 的 8 个 routed experts。当前配置也对入选分数归一化并乘 2.5；shared expert 不在这 100 个候选之内，也不参与 top-8 排名。

### 82.5.2 一个 token 怎样依次走过 MoVA 与 FFN MoE

沿一个后段 block 看，token 表示先经过归一化，再生成 Q/K，并由 MoVA router 选出本层的 value experts。合并后的 value 与历史 K/V 进入 causal attention，attention 输出再通过 softplus gate 和 output projection，形成 attention 子层的输出。随后表示进入另一处归一化，FFN router 选择 8 个 FFN experts；它们的加权输出与 shared expert 输出相加，再回到 block 的残差路径。

这段执行顺序解释了为什么不能把两类选择合并成“每 token top-12”：MoVA 的 top-4 在 attention 输入侧选择 value projections，FFN 的 top-8 在后续子层选择 MLP experts。被选单元的参数形状、计算位置和输出张量都不相同。

### 82.5.3 stored、active、attention 与 dispatch 成本分账

37.445B total、36.162B backbone 和 4.665B active backbone/token 分别回答不同问题。MoVA 的 value experts 约有 7.55B 个存储参数，其中每 token 每层只执行 top-4；FFN experts 也大量存储、按 token 选择 top-8。稀疏结构因此扩大可存储的参数容量，同时限制单个 token 经过的专家子集。

但参数账本只给出结构规模。真实计算还取决于 token 分布、专家命中、batch 中专家复用、padding、通信、内存移动和 kernel 实现；稀疏路由还需要把 token 分派到不同专家并汇回结果。没有固定设备、精度、并行布局、batch 与软件的测量，就不能把 active 参数比例直接写成速度比例。

## 82.6 Softplus Attention Gate：调节 attention 分支输出幅度

36B-A4B 还在 attention 输出上使用 softplus gate。它由当前 hidden state 生成一个与 attention head 输出同形状的门控向量，逐元素乘在 attention 聚合结果上，之后才合并 heads 并经过 output projection。它不会选择专家，也不决定 query 读取哪些历史位置（[技术报告 §2.3](https://arxiv.org/abs/2611.21003v1)，[固定实现](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B/blob/3fb5edfa484350459fb6b7461f80b5701b7dd6b4/modeling_k2_horizon.py)）。

### 82.6.1 gate 在 attention block 的位置与函数

若 gate projection 的输出是 $z$，实现使用参数 $\beta=\ln 2$ 的 softplus：

$$
\mathrm{softplus}_{\beta}(z)=\frac{\ln(1+\exp(\beta z))}{\beta}.
$$

当 $z=0$ 时，门控值恰好为 1；当 $z$ 为负时，门控衰减 attention 输出；当 $z$ 为正时，门控可以大于 1。因此它是正值但没有 1 这个上限的调节器。实现把该 gate 乘在每个 query head 的 attention 输出特征上，位置在 output projection 前。

### 82.6.2 三类路由/门控的输入与作用对象

| 机制 | 输入状态 | 选择或调节对象 | 在本层的位置 |
| --- | --- | --- | --- |
| MoVA router | 当前 token 的 hidden state | 从 64 个 value projections 中选 4 个 | attention 计算前，生成 V |
| FFN MoE router | attention 子层之后的 token 表示 | 从 100 个 routed MLP experts 中选 8 个 | FFN 子层 |
| Softplus attention gate | attention 子层当前输入所投影出的 gate | 逐元素缩放 attention 聚合输出 | attention 之后、output projection 之前 |

3.7B 配置关闭 attention gate；所以它是 36B-A4B 的设计，而不是所有 K2-Horizon checkpoint 的共同属性。三个机制都含有“分数”或“门控”这个词，不代表它们共享同一种路由语义。

## 82.7 512K 上下文由阶段训练与位置配置共同支持

3.7B 与 36B-A4B 的配置都把 `max_position_embeddings` 设为 524,288，模型卡也将其标为 524K context。IFM 报告 §3.1 进一步给出从 8K pretraining 到多个长序列 midtraining 阶段的训练路线，并记录 RoPE base 的变化（[报告](https://arxiv.org/abs/2611.21003v1)，[36B 模型卡](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B)，[3.7B 模型卡](https://huggingface.co/IFM/K2-Horizon-3.7B)）。这些资料共同说明模型配置和训练经历；它们仍不能保证任意 512K 长度的检索、推理质量或运行成本。

### 82.7.1 8K、32K、128K 与 512K 阶段的 token 预算

报告列出的序列长度和 midtraining 增量如下。各阶段沿训练链继续，表中的 token 数描述阶段预算，不是几份彼此独立、互不衔接的数据集。

| 阶段 | 序列长度 | 报告列出的 token 预算 |
| --- | ---: | ---: |
| Pretraining | 8K | — |
| Midtraining Stage 1 | 32K | 1.1T |
| Midtraining Stage 2 | 128K | 498B |
| Midtraining Stage 3 | 512K | 110B |
| Midtraining Stage 4 | 512K | 199B |

把上下文扩展看成连续训练过程很重要：后续阶段从已有 checkpoint 接续，并使用更长的序列。若只看到最终配置里的 524,288，就会漏掉模型怎样获得长上下文训练经历，也无法区分“字段允许的长度”和“训练中实际使用的长度”。

### 82.7.2 RoPE base 随上下文扩展的变化

IFM 报告记录的 RoPE base 从 pretraining 的 500K 调到 Midtraining Stage 1 的 1M，后续长上下文阶段使用 10M；当前 3.7B 与 36B-A4B 配置中的 `rope_theta` 也为 10,000,000。这里的位置编码设置与序列长度扩展一起出现，是同一训练路线的组成部分。

RoPE base 决定位置旋转频率的尺度，不会单独创造长序列上的任务能力。仅凭最终 theta 或最大位置字段，不能推导任意长度下的检索准确度、位置敏感性或质量退化。

### 82.7.3 配置上限、训练经历和任务质量是三种证据

可以分别提出三个问题：模型配置接受多长的位置；训练阶段见过什么长度的序列、多少阶段 token；目标任务在该长度上表现如何。配置与报告回答前两项，第三项需要指定任务、长度分布、评测样本、位置和质量指标的独立测量。

因此，本章可以依据模型卡与训练报告说 K2-Horizon 的这些模型配置到 512K，并经历了 512K midtraining。不能由此声称“所有 512K 文档都能准确回答”，也不能推出固定的并发数或延迟。

位置配置/上限回答能接受多长的位置；训练经历回答模型见过多少长度/阶段 token；任务质量回答在该长度下是否做对。三者要分别记录来源和数值：配置大不保证训练覆盖，训练过也不保证特定任务，评测结果依赖任务/协议。

## 82.8 GQA KV cache：MoVA 不增加 expert 副本，绝对 cache 仍很大

MoVA 的四个候选 value 输出会在写入 attention/cache 前合并成一份 value，所以 cache 不需要为 64 个 value experts 各保存一份历史状态。这个相对结论不能误读成“长上下文 cache 很小”：36B-A4B 有 48 层，且每层要保存 GQA 的 K 与 V；序列长度到 512K 后，单个请求的静态状态本身就很大。

### 82.8.1 从层数、KV heads 和 head dimension 推导 cache 公式

设 batch size 为 $B$，当前缓存 token 数为 $T$，层数为 $L$，KV heads 数为 $H_{\mathrm{KV}}$，每个 head 维数为 $d_h$，每个元素占 $s$ 字节。若显式存储 K 和 V，cache 大小为：

$$
\mathrm{bytes}
=B\times L\times T\times H_{\mathrm{KV}}\times d_h\times 2\times s.
$$

式中的 2 来自每个位置各有一份 K 与 V。该账本只计算张量元素，不含权重、临时 workspace、allocator 保留、分页元数据或其他运行时状态。

### 82.8.2 36B 与 3.7B 的 512K 静态估算

取 $B=1$、$T=524{,}288$、BF16 的 $s=2$ bytes、不量化、不使用 sliding window，并显式保留完整的 K 和 V。36B-A4B 的 $L=48$、$H_{\mathrm{KV}}=8$、$d_h=128$，所以：

$$
1\times48\times524{,}288\times8\times128\times2\times2
=103{,}079{,}215{,}104\ \mathrm{bytes}
=96\ \mathrm{GiB}.
$$

3.7B 的层数是 36，其他上述字段相同，因此同一假设下约为 72 GiB。两者都只是由公开结构字段推算出的静态 KV 账本，不是实测峰值显存；量化 cache、滑窗、分页策略与并发都会改变实际占用或保留方式。

### 82.8.3 “MoVA 不加 cache”不等于“512K cache 很小”

MoVA 在当前 token 上计算 4 个 value expert，再将结果合成一份 value。缓存历史时，每层保存的仍是 GQA 的单份 K/V，而不是 64 份专家中间值。因此相较于“为所有 MoVA 专家分别存历史 value”的假想做法，MoVA 没有增加 expert 倍数的 KV 状态。

但是 MoVA 没有压缩每层 K/V，也没有减少 512K 历史位置。GQA 把 KV heads 设为 8，影响每个 token 的缓存宽度；48 层与长序列长度仍会线性增加状态。必须同时说清“没有额外专家副本”和“总 KV 仍大”这两个事实。

## 82.9 Dense 对照能支持的模型级结论

IFM 报告 §3.4 将 MoVA-36B-A4B 与 32B dense 放在相同训练数据和设置下比较。报告称 36B-A4B 的预训练 loss 接近但略逊于 dense 对照；在所列 1.1M-step checkpoint 的若干基准上，差距约为 1.2 至 3.7 分，active backbone 参数约为 dense 模型的七分之一（[IFM 技术报告](https://arxiv.org/abs/2611.21003v1)）。这支持有限的模型级结论：在该作者报告的设置中，稀疏模型用较少 active backbone 参数取得了接近 32B dense 的结果。

### 82.9.1 为什么真实 dense 比较对象是 32B

3.7B 是一个家族内的 dense sibling；报告中与 36B-A4B 作主要 dense 比较的是 32B。前者层数、宽度与训练规模均不同，不能因为它更小且是 dense，就替代报告的 matched dense comparator。面试或读表时先确认“这两个模型在比较什么”，再解释分数差。

即使 32B 与 36B-A4B 的训练数据和设置被报告为相同，模型间仍同时存在多项架构差异。它比任意两个公开 checkpoint 的榜单对照更可解释，但依然不是只改变一个变量的实验。

### 82.9.2 预训练 loss、benchmark 差距与 active-parameter 比例

报告的 loss 曲线支持“训练过程中的 loss 接近、dense 略占优”这一描述；benchmark 表的 1.1M-step checkpoint 则给出若干任务上的差值。两种证据回答的问题不同：loss 是训练目标上的轨迹，基准分数是在具体数据集和评价协议下的结果。报告中的 active parameter 比例描述每 token 激活的 backbone 规模，不是实测吞吐。

这些数字要与对应 checkpoint、任务、评测配置和来源一起读。不要改写成所有后训练版本、所有任务都等价，也不要把 active parameter 约七分之一说成速度提高七倍。

### 82.9.3 不能从整体比较推出 MoVA 单项贡献

36B-A4B 相比 dense 32B 同时改变了 FFN 稀疏性、attention value 路径、attention gate、深度、宽度与归一化设置。公开对比没有逐个隔离这些组件，因此不能说 1.2 至 3.7 分的差距由 MoVA 单独造成，也不能从整体结果判断移除 MoVA 会怎样。

要识别 MoVA 的单项因果贡献，需要控制其他条件并做组件消融；要判断端到端速度，则还要固定模型 revision、并行方式、设备、精度、batch、上下文、运行时和测量协议。本章引用的是作者报告的模型级证据，不是独立复现实验。

## 82.10 Uno：在 0.9B 与 7B 上附加并行 diffusion draft

Uno 是给自回归模型附加 diffusion adapter 的生成方法。IFM 报告第 9 节讨论其 K2-Horizon adapters 时，模型对象是 0.9B 与 7B；报告没有把它应用到本章讨论的 3.7B 或 36B-A4B（[IFM 技术报告](https://arxiv.org/abs/2611.21003v1)，[Uno 原论文](https://arxiv.org/abs/2609.04010v1)）。因此 Uno 与 K2-Horizon 家族有关，但不是 MoVA-36B-A4B 的一个 block，也不是 36B 的“扩散版”。

### 82.10.1 Uno 的 model scope 与 MoVA backbone 边界

Uno 的 base 仍是自回归模型：给定前缀，base 分布 $p$ 预测下一 token。扩散适配器另外提出多个未来 token 的候选草稿，验证器再利用同一个冻结的自回归模型确认哪些候选能接受。这样的旁路可以减少串行地产生 token 的轮数，但不改变 base checkpoint 的身份。

IFM 报告的 K2 Uno 对象是 0.9B 与 7B 的 adapter。不能从“方法在 K2-Horizon 上发布”推广成“每个 K2-Horizon 模型都带同一个 Uno adapter”。固定 base、adapter 和报告所覆盖的规模，是解释其训练与效果的必要条件。

### 82.10.2 冻结 AR 权重与 diffusion LoRA 分支

报告描述的 Uno adapters 采用 rank-128 LoRA、alpha 256，接入 attention 的 Q/K/V/O 投影和 MLP 的 gate/up/down 投影。训练时冻结自回归 base 权重，只训练 diffusion 权重。这样原模型继续定义目标分布，新增分支学习怎样并行提出草稿。

K2 7B Uno 的公开训练描述使用 7B SFT tokens：先在 16K context 下以 block size 2、4、8 各训练 600M tokens，再以 65K context、block size 8 训练 5.2B tokens。合计 1.8B 加 5.2B，即 7B tokens（[IFM 技术报告 §9](https://arxiv.org/abs/2611.21003v1)）。这个 schedule 是报告中 Uno 训练对象的具体设置，不能直接当作 0.9B、3.7B 或 36B 的共同 recipe。

### 82.10.3 一次并行 draft、一次 AR 验证与 rejection sampling

在一个固定前缀上，设 base AR 的目标分布为 $p$，Uno draft 对同一位置给出的候选分布为 $q$。draft 可以并行提出一段候选；base 模型再计算目标分布并按 $\Psi$-Spec 逐个验证。对第 $i$ 个候选，草稿分布 $q_i$ 和目标分布 $p_i$ 都以当前前缀及本轮已接受的草稿 token 为条件。候选通过后继续检查下一位置；遇到第一个拒绝时，从对应的正残差分布补出该位置的 token，并结束本轮 block。只有整段 $m$ 个候选全部通过，才从目标模型的下一位置分布 $p_{m+1}$ 抽取一个 bonus token。

对从 $q_i$ 抽出的候选 token $x_i$，接受概率为（[Uno 原论文](https://arxiv.org/abs/2609.04010v1)：

$$
a_i(x_i)=\min\left(1,\frac{p_i(x_i)}{q_i(x_i)}\right).
$$

若候选被拒绝，不能直接丢掉它再从 $p$ 任意抽一个替代；要从正残差分布采样：

$$
r_i(x)=\frac{[p_i(x)-q_i(x)]_+}{\sum_y[p_i(y)-q_i(y)]_+},
\qquad [u]_+=\max(u,0).
$$

所有候选都通过时，再从 base 分布抽取一个 bonus token。这个回退规则是“无损”结论的关键：只做并行草稿和 AR 校验并不足以保证最终 token 分布与 base 相同。

用两个 token 的教学设定可手算这一过程。令 $p(A)=p(B)=0.5$，而 draft 给出 $q(A)=0.8,q(B)=0.2$。抽到 A 的概率是 0.8，它以 $0.5/0.8=0.625$ 的概率被接受，接受质量为 0.5；剩余的 0.3 质量从正残差补给 B。B 的 draft 概率是 0.2，且 $p(B)/q(B)>1$，所以它总被接受。最终 A、B 的概率各为 0.5，恢复了目标分布 $p$。数值只是演示拒绝与补偿，不是模型的实测分布。

### 82.10.4 “lossless”的分布含义与吞吐条件

在论文所述的 $\Psi$-Spec 采样算法和对应分布条件下，最终输出保持 base AR 的目标分布。它不保证两次随机采样生成完全相同的字符串；它保证的是重复采样时的概率规律一致。也不能仅凭这个算法性质保证吞吐提升。

吞吐取决于 draft 与 base 的一致程度、block size、sampler、batch、context、硬件、内存带宽和实现成本。草稿通过得越多，一轮前向带回的 token 越多；若候选频繁被拒，验证器的额外工作可能抵消并行收益。论文里的实测速度须绑定其模型、硬件、负载和运行时，不能迁移成所有 K2 checkpoint 的速度承诺。

## 82.11 面试讨论：把结构、容量和评测分层回答

### 82.11.1 MoVA 与 FFN MoE 分别路由什么

回答时沿一层 block 的数据流说：MoVA 在 attention 前对当前 hidden state 选 4 个 value projections，合成一份 V；query-key attention 仍决定读取哪些历史位置。FFN MoE 在 attention 子层后另选 8 个 routed MLP experts，并加上一条 shared expert 路径。两处的 top-k 不是一个 top-12，因为它们处理的阶段、参数和输出形状都不同。

### 82.11.2 36B-A4B 与 3.7B/32B 的比较口径

先区分名称、total、backbone 与 active 参数，再指出 3.7B 是 dense sibling、32B 是报告中的主要 dense 对照。训练设置相同提高了模型级比较的可解释性，却没有隔离 MoVA 的单项贡献。若问题转向速度，还要补充硬件、batch、上下文、并行和运行时条件。

先确认名称里的 total/backbone/active 参数口径，再说明 3.7B 是 dense 对照、36B 是含 MoE/其他模块的总参数、A4B 是每 token 活跃参数（是否含共享/attention 需看配置）。不同口径不能直接比“大小”或效率。

### 82.11.3 为什么 512K 和 Uno speedup 都需要额外条件

512K 配置值、512K 训练经历和某个长上下文任务的质量是三种证据。Uno 的分布保持性与具体系统吞吐也是两种结论。回答需固定模型和 adapter revision、任务/采样器、context、batch、硬件与评测协议，不能从其中一个数字推出另外一个结论。

512K 位置设置只是配置；512K 训练经历取决于长度课程/数据/阶段；任务质量还要看评测。Uno 的分布保持性是算法/统计性质的论证，系统吞吐是硬件/实现测量；二者不能互相替代，都需要各自条件与基线。

## 82.12 练习：复原路由路径、缓存和 verifier 分布

以下练习只需使用本章公开配置、公式和教学假设，不要求下载权重或运行模型。区分结构推算与实际测量。

### 82.12.1 复原两种模型的层与参数表

从 3.7B 与 36B 配置整理每种模型的层数、hidden size、GQA 头数、dense FFN、MoVA experts、FFN experts、shared expert、attention gate 和 Grouped RMSNorm。另列 total、backbone 与 active 参数，并为每个数字标出来自报告表还是固定配置。重点检查 36B 的前三层为何两种子层都是 dense。

从配置层表核对 3.7B 与 36B-A4B 的层数、hidden、GQA 头、dense FFN、MoVA/FFN 专家数与 top-k、是否含嵌入/MTP；把每层参数加总并与模型卡口径对齐。若配置字段和发布数字不一致，应保留差异并标未知。

### 82.12.2 计算 MoVA value 权重与 512K KV shape

假设一组原始 sigmoid 分数为 $0.8,0.6,0.4,0.2$，先算归一化后的 top-4 权重，再应用 2.5 scaling，并说明它们是否构成概率分布。然后代入本章 KV 公式计算 36B 与 3.7B 在 batch=1、BF16、512K 下的静态大小，列出至少三项未包含的内存。

对原始 sigmoid 分数如 0.8、0.6、0.4、0.2，先按选中 top-4 做归一化得权重再乘 value 并求和（论文若另有 scale 也要乘）；KV shape 按每 token 的 KV head/维度×token 数×层数×字节计算，512K 时注意显存占用。

### 82.12.3 用小型分布走查 Ψ-Spec 接受与回退

使用 $p(A)=p(B)=0.5$、$q(A)=0.8,q(B)=0.2$，算出候选 A 的接受率、候选 B 的接受率和拒绝后的正残差分布。检查最终概率是否回到 $p$，再用一句话说明为什么“分布一致”不代表两次随机运行逐字相同，也不代表任何硬件上都更快。

给定目标分布 p 与草稿 q，逐 token 接受率可按 min(1, p/q)；若拒绝则按修正分布回退采样。用 A/B 两符号走一遍接受、拒绝和回退分支，能检查实现是否保持目标分布，以及 speedup 取决于接受率和验证/草稿成本。

## 82.13 来源、版本与前后章节

本章事实按来源角色阅读：

1. [IFM 作者技术报告：K2-Horizon: A Frontier Fleet of Open Source Language Models（arXiv:2611.21003v1）](https://arxiv.org/abs/2611.21003v1)：架构、Grouped RMSNorm、MoVA、softplus gate、训练阶段、32B 对比和 Uno 的作者披露；实验数字是报告中的作者结果。
2. [IFM/K2-Horizon-MoVA-36B-A4B 模型卡](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B)：核对发布对象与模型卡陈述。
3. [36B 固定配置](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B/blob/3fb5edfa484350459fb6b7461f80b5701b7dd6b4/config.json) 与 [固定实现](https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B/blob/3fb5edfa484350459fb6b7461f80b5701b7dd6b4/modeling_k2_horizon.py)：分别核对字段和该 revision 的路由、value 形状、gate 位置、KV 更新与层排布。
4. [IFM/K2-Horizon-3.7B 模型卡](https://huggingface.co/IFM/K2-Horizon-3.7B) 与 [3.7B 固定配置](https://huggingface.co/IFM/K2-Horizon-3.7B/blob/364e884e27fad049a325b9246902a28d25f2da11/config.json)：核对 dense sibling 的层数、GQA、FFN、归一化和位置配置。
5. [Uno 原论文：Unlocking Lossless Speedups in LLMs via Discrete Diffusion（arXiv:2609.04010v1）](https://arxiv.org/abs/2609.04010v1)：核对扩散 adapter、$\Psi$-Spec 和拒绝采样的分布保证；速度结果仅适用于其报告的模型与评测条件。
6. [IFM K2-Horizon 技术博客](https://ifm.ai/blog/k2/)：作者的设计动机和家族介绍；机制细节以技术报告和固定实现为准。

MoE 基础见本册第 21 章；推理引擎、服务部署与性能测试属于第 6、24 册，本章不提供部署命令或生产压测手册。Uno 在此作为与家族关联的扩散适配器机制讨论；0.9B 的 MOPD 训练分支不外推为 3.7B 或 36B-A4B 的架构事实。

## 本章面试题

**Q1：K2-Horizon 的 3.7B Dense 与 36B-A4B 参数口径是什么？**
回答要点：3.7B 是 dense 对照模型；36B 是总参数（含 MoE/其他），A4B 表示每 token 活跃约 4B 参数。要按配置核对总/激活、backbone/其他模块、是否含路由/多模态，不能直接相除。

**Q2：3.7B Dense 与 36B-A4B 的 block 排布如何影响比较？**
回答要点：Dense 使用全参数 FFN；36B-A4B 在 FFN/attention 中采用不同条件/稀疏结构和更多总参数。层数/宽度/专家/注意力类型不同，质量/速度比较需对齐训练/预算/激活参数。

**Q3：Grouped RMSNorm 在特征组内控制归一化尺度是什么？**
回答要点：把特征维分成组，在各组内做 RMS/尺度归一化（并可能有组级学习参数），而不是对整条 hidden 统一；它改变归一化统计/joint scale，可影响稳定性和表示，需看分组大小和实现。

**Q4：MoVA 的稀疏专家怎样改变 attention 的 value 生成路径？**
回答要点：MoVA 让 value 生成经过条件专家/稀疏选择，而非每个 token 固定投影；总专家容量大但每 token 只用部分，改变 value 表达与计算/缓存（KV 维度可能不变）。

**Q5：FFN MoE 与 MoVA 是两条独立稀疏路径吗？**
回答要点：是。FFN MoE 在 FFN 位置按 token 选专家；MoVA 在 attention 的 value 生成/投影路径使用专家。两者位置与影响不同，可同时存在，需分别统计活跃/token 成本与消融。

**Q6：Softplus Attention Gate 调节 attention 分支输出幅度是什么？**
回答要点：用 Softplus/门控函数把 attention 输出按输入/通道缩放后写入残差，控制分支贡献的幅度/稀疏性；它作用于输出，不改变可见窗口或 KV 大小，但会影响训练稳定性和表达。

**Q7：512K 上下文怎样由阶段训练与位置配置共同支持？**
回答要点：位置/窗口配置给出可处理长度；阶段训练（长度课程/长数据/继续训练）让模型学会利用；还要看评测任务/证据位置/硬件。配置、训练经历和质量是三类证据。

**Q8：GQA KV cache 下 MoVA 不增加 expert 副本，绝对 cache 仍很大——为什么？**
回答要点：MoVA 只影响 value 生成/参数，不改变每 token 保存的 KV head 数/维度/层数；专家权重是参数显存，不是 KV 副本。512K 序列的 KV 仍按 token 线性增长，可能仍限制显存/并发。

**Q9：Dense 对照能支持哪些模型级结论？**
回答要点：Dense 3.7B 与 MoVA 36B-A4B 在匹配训练/数据/评测下可说明该配置的质量/效率差异；不能把差异只归给 MoVA 模块（同时有总参数、FFN MoE、GQA、gate 等变化），需消融和固定条件。

**Q10：Uno 的并行 diffusion draft 怎样与目标模型配合？**
回答要点：Uno 在 0.9B/7B 设置附加并行 diffusion 草稿生成候选，再由目标模型验证；需看候选质量/接受率、草稿并行开销、KV/验证实现和与主模型配对，不能只报 speedup。
