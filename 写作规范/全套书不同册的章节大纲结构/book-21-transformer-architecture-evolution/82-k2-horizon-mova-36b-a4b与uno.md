# 第 82 章：K2-Horizon：3.7B Dense、MoVA 36B-A4B 与 Uno 扩散适配器 章节大纲

## 本章中心思想

K2-Horizon 同一家族里有 dense 模型、带稀疏专家的模型，也有附加扩散草稿分支的模型。读这类发布时，容易把模型名称、参数量、配置字段和推理方法混成一件事。

## 小节中心思想与知识范围

## 82.1 固定 K2-Horizon 的模型身份与参数口径

中心思想：“K2-Horizon”是模型家族名；“K2-Horizon-3.7B”和“K2-Horizon-MoVA-36B-A4B”是不同 checkpoint；技术报告、模型卡、配置文件和模型实现又是不同证据对象。

### 82.1.1 报告、模型卡与固定 revision 分别支持什么

中心思想：IFM 报告 v1 于 2026-11-16 提交，给出架构说明、训练阶段和作者自己的比较结果。模型卡描述对应模型的公开属性；固定配置把层数、头数和专家数写成字段；固定实现则能回答这些字段怎样进入前向计算。

### 82.1.2 名义规模、存储参数和 active 参数不能互换

中心思想：Total parameters 是报告所计入的完整模型参数口径；backbone parameters 排除 input embedding 与 output projection；active backbone parameters 描述每个 token 实际经过的 backbone 参数规模。

## 82.2 3.7B Dense 与 36B-A4B 的 block 排布

中心思想：两个模型共享 hidden size、GQA 头数和长上下文配置，但层数与 FFN 路径不同。3.7B 的 36 层都走普通 attention 和 dense FFN；36B-A4B 的前 3 层仍是普通 attention 加 dense FFN，后 45 层同时启用 MoVA attention 与 sparse MoE FFN。

### 82.2.1 3.7B 的 dense attention、GQA 与 FFN

中心思想：3.7B 配置列出 36 层、hidden size 2,560、32 个 query heads、8 个 KV heads、每个 head 128 维，以及 intermediate size 10,240。

### 82.2.2 36B-A4B 的前三层与后四十五层

中心思想：36B-A4B 的配置列出 `mlp_only_layers: [0, 1, 2]`、48 层和 `decoder_sparse_step: 1`。实现先判断当前层是否不在 `mlp_only_layers` 且启用了 FFN experts；这个 sparse-layer 条件同时决定 attention 和 FFN 的类型。

### 82.2.3 3.7B 不是 36B 的 matched dense baseline

中心思想：3.7B 和 36B 的 hidden size、GQA 头数与位置配置相同，但层数分别是 36 和 48，dense FFN 尺度也不同；36B 还同时加入 MoVA、FFN MoE 和 attention gate。

## 82.3 Grouped RMSNorm：在特征组内控制归一化尺度

中心思想：3.7B 和 36B-A4B 都使用两组 Grouped RMSNorm。普通 RMSNorm 在一个 hidden vector 的全部特征上计算均方根；Grouped RMSNorm 先把特征分组，再分别在每组内部计算均方根。

### 82.3.1 标准 RMSNorm 与组内均方根

中心思想：设一个 hidden vector 被分成 $G$ 组，每组有 $m=d/G$ 个分量，其中 $d$ 是 hidden size。对第 $g$ 组，先计算该组的 RMS，再对组内每个分量缩放：

### 82.3.2 上界和稳定性主张的适用边界

中心思想：IFM 报告用组内归一化的幅度讨论训练稳定性，并报告它在 K2-Horizon 多个模型规模的训练中有帮助。这是作者在其模型、数据和训练 recipe 下给出的经验结论（技术报告 §2.1）。

## 82.4 MoVA：稀疏专家改变 attention 的 value 生成路径

中心思想：标准 attention 对每个 token 生成 query、key 和 value。query 与 key 的相似度决定当前 token 从哪些历史位置读取；这些权重再对历史 value 做加权求和。

### 82.4.1 从单一 value projection 到 per-token value routing

中心思想：在普通 attention 中，输入表示 $h_t$ 经过一个 value projection 得到 $v_t=h_tW_V$。GQA 中，value 的输出宽度是 8 个 KV heads 乘以每个 head 128 维，即 1,024 维；之后每 4 个 query heads 共用一组 key/value head。

### 82.4.2 sigmoid score、selection bias、top-4 与混合权重

中心思想：固定实现先对 router logits 取 sigmoid，得到每个 expert 的原始分数 $s_e$。若配置含 router bias，bias 只加到用于排序的 selection scores 上；top-4 选好后，实现再从原始 $s_e$ 取回分数，做归一化并乘 `router_scaling_factor`。

### 82.4.3 value experts 的形状、SiLU 与单 token 输出

中心思想：36B-A4B 的 hidden size 是 2,560。每个 value expert 是一个无 bias 线性映射，把 2,560 维输入投影到 8×128=1,024 维，再经过 SiLU。

### 82.4.4 MoVA 与 query-key attention 的连接

中心思想：合并好的 $v_t$ 与 K 一起进入 causal attention 的状态更新。对某个 query head，attention 仍按 query-key 分数得到对历史位置的权重，再用这些权重汇总对应 KV head 上的 value：

## 82.5 FFN MoE：与 MoVA 并列的第二条稀疏路径

中心思想：36B-A4B 后 45 层中的 FFN 也有一套独立的专家路由。每层含 100 个 routed FFN experts，每个 token 选择 top-8，并始终经过 1 个 shared expert。

### 82.5.1 routed expert 与 shared expert 怎样共同生成 FFN 输出

中心思想：FFN router 根据当前 token 表示计算 100 个 routed experts 的分数，挑出 top-8。被选专家各自执行一份 SwiGLU 风格的 MLP：gate projection 与 up projection 的结果逐元素相乘后经非线性，再由 down projection 投回 hidden size。

### 82.5.2 一个 token 怎样依次走过 MoVA 与 FFN MoE

中心思想：沿一个后段 block 看，token 表示先经过归一化，再生成 Q/K，并由 MoVA router 选出本层的 value experts。合并后的 value 与历史 K/V 进入 causal attention，attention 输出再通过 softplus gate 和 output projection，形成 attention 子层的输出。

### 82.5.3 stored、active、attention 与 dispatch 成本分账

中心思想：37.445B total、36.162B backbone 和 4.665B active backbone/token 分别回答不同问题。MoVA 的 value experts 约有 7.55B 个存储参数，其中每 token 每层只执行 top-4；FFN experts 也大量存储、按 token 选择 top-8。

## 82.6 Softplus Attention Gate：调节 attention 分支输出幅度

中心思想：36B-A4B 还在 attention 输出上使用 softplus gate。它由当前 hidden state 生成一个与 attention head 输出同形状的门控向量，逐元素乘在 attention 聚合结果上，之后才合并 heads 并经过 output projection。

### 82.6.1 gate 在 attention block 的位置与函数

中心思想：若 gate projection 的输出是 $z$，实现使用参数 $\beta=\ln 2$ 的 softplus：

### 82.6.2 三类路由/门控的输入与作用对象

中心思想：3.7B 配置关闭 attention gate；所以它是 36B-A4B 的设计，而不是所有 K2-Horizon checkpoint 的共同属性。三个机制都含有“分数”或“门控”这个词，不代表它们共享同一种路由语义。

## 82.7 512K 上下文由阶段训练与位置配置共同支持

中心思想：3.7B 与 36B-A4B 的配置都把 `max_position_embeddings` 设为 524,288，模型卡也将其标为 524K context。

### 82.7.1 8K、32K、128K 与 512K 阶段的 token 预算

中心思想：报告列出的序列长度和 midtraining 增量如下。各阶段沿训练链继续，表中的 token 数描述阶段预算，不是几份彼此独立、互不衔接的数据集。

### 82.7.2 RoPE base 随上下文扩展的变化

中心思想：IFM 报告记录的 RoPE base 从 pretraining 的 500K 调到 Midtraining Stage 1 的 1M，后续长上下文阶段使用 10M；当前 3.7B 与 36B-A4B 配置中的 `rope_theta` 也为 10,000,000。

### 82.7.3 配置上限、训练经历和任务质量是三种证据

中心思想：可以分别提出三个问题：模型配置接受多长的位置；训练阶段见过什么长度的序列、多少阶段 token；目标任务在该长度上表现如何。配置与报告回答前两项，第三项需要指定任务、长度分布、评测样本、位置和质量指标的独立测量。

## 82.8 GQA KV cache：MoVA 不增加 expert 副本，绝对 cache 仍很大

中心思想：MoVA 的四个候选 value 输出会在写入 attention/cache 前合并成一份 value，所以 cache 不需要为 64 个 value experts 各保存一份历史状态。

### 82.8.1 从层数、KV heads 和 head dimension 推导 cache 公式

中心思想：设 batch size 为 $B$，当前缓存 token 数为 $T$，层数为 $L$，KV heads 数为 $H_{\mathrm{KV}}$，每个 head 维数为 $d_h$，每个元素占 $s$ 字节。

### 82.8.2 36B 与 3.7B 的 512K 静态估算

中心思想：取 $B=1$、$T=524{,}288$、BF16 的 $s=2$ bytes、不量化、不使用 sliding window，并显式保留完整的 K 和 V。36B-A4B 的 $L=48$、$H_{\mathrm{KV}}=8$、$d_h=128$，所以：

### 82.8.3 “MoVA 不加 cache”不等于“512K cache 很小”

中心思想：MoVA 在当前 token 上计算 4 个 value expert，再将结果合成一份 value。缓存历史时，每层保存的仍是 GQA 的单份 K/V，而不是 64 份专家中间值。

## 82.9 Dense 对照能支持的模型级结论

中心思想：IFM 报告 §3.4 将 MoVA-36B-A4B 与 32B dense 放在相同训练数据和设置下比较。报告称 36B-A4B 的预训练 loss 接近但略逊于 dense 对照；在所列 1.1M-step checkpoint 的若干基准上，差距约为 1.2 至 3.7 分，active backbone 参数约为 dense 模型的七分之一（IFM 技术报告）。

### 82.9.1 为什么真实 dense 比较对象是 32B

中心思想：3.7B 是一个家族内的 dense sibling；报告中与 36B-A4B 作主要 dense 比较的是 32B。前者层数、宽度与训练规模均不同，不能因为它更小且是 dense，就替代报告的 matched dense comparator。

### 82.9.2 预训练 loss、benchmark 差距与 active-parameter 比例

中心思想：报告的 loss 曲线支持“训练过程中的 loss 接近、dense 略占优”这一描述；benchmark 表的 1.1M-step checkpoint 则给出若干任务上的差值。

### 82.9.3 不能从整体比较推出 MoVA 单项贡献

中心思想：36B-A4B 相比 dense 32B 同时改变了 FFN 稀疏性、attention value 路径、attention gate、深度、宽度与归一化设置。

## 82.10 Uno：在 0.9B 与 7B 上附加并行 diffusion draft

中心思想：Uno 是给自回归模型附加 diffusion adapter 的生成方法。IFM 报告第 9 节讨论其 K2-Horizon adapters 时，模型对象是 0.9B 与 7B；报告没有把它应用到本章讨论的 3.7B 或 36B-A4B（IFM 技术报告，Uno 原论文）。

### 82.10.1 Uno 的 model scope 与 MoVA backbone 边界

中心思想：Uno 的 base 仍是自回归模型：给定前缀，base 分布 $p$ 预测下一 token。扩散适配器另外提出多个未来 token 的候选草稿，验证器再利用同一个冻结的自回归模型确认哪些候选能接受。

### 82.10.2 冻结 AR 权重与 diffusion LoRA 分支

中心思想：报告描述的 Uno adapters 采用 rank-128 LoRA、alpha 256，接入 attention 的 Q/K/V/O 投影和 MLP 的 gate/up/down 投影。

### 82.10.3 一次并行 draft、一次 AR 验证与 rejection sampling

中心思想：在一个固定前缀上，设 base AR 的目标分布为 $p$，Uno draft 对同一位置给出的候选分布为 $q$。draft 可以并行提出一段候选；base 模型再计算目标分布并按 $\Psi$-Spec 逐个验证。

### 82.10.4 “lossless”的分布含义与吞吐条件

中心思想：在论文所述的 $\Psi$-Spec 采样算法和对应分布条件下，最终输出保持 base AR 的目标分布。它不保证两次随机采样生成完全相同的字符串；它保证的是重复采样时的概率规律一致。

## 82.11 面试讨论：把结构、容量和评测分层回答

中心思想：回答时沿一层 block 的数据流说：MoVA 在 attention 前对当前 hidden state 选 4 个 value projections，合成一份 V；query-key attention 仍决定读取哪些历史位置。

### 82.11.1 MoVA 与 FFN MoE 分别路由什么

中心思想：回答时沿一层 block 的数据流说：MoVA 在 attention 前对当前 hidden state 选 4 个 value projections，合成一份 V；query-key attention 仍决定读取哪些历史位置。

### 82.11.2 36B-A4B 与 3.7B/32B 的比较口径

中心思想：先区分名称、total、backbone 与 active 参数，再指出 3.7B 是 dense sibling、32B 是报告中的主要 dense 对照。训练设置相同提高了模型级比较的可解释性，却没有隔离 MoVA 的单项贡献。

### 82.11.3 为什么 512K 和 Uno speedup 都需要额外条件

中心思想：512K 配置值、512K 训练经历和某个长上下文任务的质量是三种证据。Uno 的分布保持性与具体系统吞吐也是两种结论。回答需固定模型和 adapter revision、任务/采样器、context、batch、硬件与评测协议，不能从其中一个数字推出另外一个结论。

## 82.12 练习：复原路由路径、缓存和 verifier 分布

中心思想：以下练习只需使用本章公开配置、公式和教学假设，不要求下载权重或运行模型。区分结构推算与实际测量。

### 82.12.1 复原两种模型的层与参数表

中心思想：从 3.7B 与 36B 配置整理每种模型的层数、hidden size、GQA 头数、dense FFN、MoVA experts、FFN experts、shared expert、attention gate 和 Grouped RMSNorm。

### 82.12.2 计算 MoVA value 权重与 512K KV shape

中心思想：假设一组原始 sigmoid 分数为 $0.8,0.6,0.4,0.2$，先算归一化后的 top-4 权重，再应用 2.5 scaling，并说明它们是否构成概率分布。

### 82.12.3 用小型分布走查 Ψ-Spec 接受与回退

中心思想：使用 $p(A)=p(B)=0.5$、$q(A)=0.8,q(B)=0.2$，算出候选 A 的接受率、候选 B 的接受率和拒绝后的正残差分布。检查最终概率是否回到 $p$，再用一句话说明为什么“分布一致”不代表两次随机运行逐字相同，也不代表任何硬件上都更快。

## 82.13 来源、版本与前后章节

中心思想：本章事实按来源角色阅读：

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
