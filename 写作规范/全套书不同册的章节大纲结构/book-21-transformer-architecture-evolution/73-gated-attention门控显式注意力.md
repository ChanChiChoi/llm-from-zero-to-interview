# 第 73 章：Gated Attention：SDPA 输出后的输入依赖门控 章节大纲

## 本章中心思想

本章的 Gated Attention 专指 Qiu 等人在 NeurIPS 2025 系统研究的 softmax attention 变体：在 Scaled Dot-Product Attention（SDPA）输出之后、输出投影之前，用当前输入产生的 sigmoid gate 调节每个注意力头的输出特征。

## 小节中心思想与知识范围

## 73.1 Gated Attention 出现在 SDPA 的哪个位置

中心思想：这一节把标准注意力的 token 加权聚合与 G1 的输出特征调节连起来。关键区别是 gate 乘在已经混合好的注意力结果上；它不会在当前 SDPA 中重新归一化 token 权重，也不表示模型转去执行另一条路径。

### 73.1.1 标准 SDPA 把值向量混成每个 query 的输出

中心思想：对 query 位置 $i$ 和注意力头 $h$，softmax 根据 $q_i^h$ 与可见 key 的相似度生成权重，再对对应的 value 加权求和。本小节围绕这个聚合对象说明 attention weight 表示“本头在可见位置间如何分配读取权重”，而头输出是一个由多个 value 混合成的特征向量；它为之后辨认 gate 所调节的对象提供必要前置。

### 73.1.2 G1 在 SDPA 后、输出投影前逐元素调节结果

中心思想：Qiu 等人把 G1 定义为 head-specific sigmoid gate，输入取 pre-normalization hidden state；对每个 query/head，gate 逐维调节刚刚形成的 SDPA 输出，再交给多头输出投影。

### 73.1.3 gate 调节注意力结果，不负责选择另一条计算路径

中心思想：对两个可见 value $v_1=(0,2)$、$v_2=(4,0)$，若 attention weights 为 $(0.25,0.75)$，SDPA 先得到 $a=(3,0.5)$。

## 73.2 位置、粒度与共享方式共同定义 gate

中心思想：“门控”不是一个单独的配置轴。Qiu 等人分别改变门控所在阶段、每个头输出上使用标量还是向量、各头是否共用 gate，以及乘法/加法和激活函数；比较结果必须确认这些轴，而不能只按“用了 sigmoid gate”归类。

### 73.2.1 G1—G5 放在注意力计算的不同阶段

中心思想：论文将 G1 放在 SDPA 输出后，将 G2 放在 value 投影后，并把 G3、G4 分别放在 key、query 投影后；G5 则位于最终多头输出投影之后。

### 73.2.2 head-specific/shared 和 headwise/elementwise 是两组独立选择

中心思想：head-specific/shared 描述不同注意力头是否有各自或共享的 gate；headwise/elementwise 描述一个头是共用一个标量，还是对输出向量的各维分别给值。

### 73.2.3 乘法 sigmoid、加法与激活变体不可混作同一设置

中心思想：G1 的乘法 sigmoid 形式把各 gate 值限制在 $[0,1]$，用于缩放已经形成的输出特征；论文也比较了加法形式及 SiLU、非稀疏 sigmoid 等变体。

## 73.3 为什么论文偏向 G1

中心思想：论文提出的解释聚焦于 value 投影与输出投影之间的低秩复合，以及 G1 把输入依赖的非线性放在加权聚合之后。这个解释说明 G1 与 G2 为什么值得比较，但它是论文分析对结果的机制解释，不意味着单个 gate 在任意模型上必然提升表达能力或检索质量。

### 73.3.1 value 与输出投影之间的低秩复合限制 attention 输出映射

中心思想：先固定某头的 attention weights。value 投影把模型维映射到头维，头输出再经对应的输出投影回到模型维；两个线性映射可以合并成一个秩至多为 $d_k$ 的复合映射。

### 73.3.2 G1 把 query-dependent 非线性放在加权聚合之后

中心思想：G1 的 gate 来自当前 query 所在位置的 hidden state $x_i$，而 attention 输出已经汇总了可见 value。逐维乘法在聚合结果与输出投影之间增加非线性，使同一组线性投影能够随当前 query 改变保留哪些输出特征。

### 73.3.3 G1、G2 的效果差别涉及查询依赖与稀疏性

中心思想：G2 在 value 进入加权求和前调节各来源表示，gate 依赖各 key/value 位置；G1 则依赖当前 query，并在求和后调节结果。论文的 15A2B 对照中两者都改善基线，但 G1 的 PPL 和整体基准结果更好。

## 73.4 论文实验报告的质量、稳定性和额外成本

中心思想：Gated Attention 的收益应按模型规模、训练数据、序列长度、优化配置、指标和消融项阅读。不同实验回答不同问题：MoE 表格比较门控位置与形式，dense 实验报告训练稳定性与学习率容忍度，参数和延迟则只表示论文实际测量的实现设置。

### 73.4.1 15A2B 消融显示 G1 改善 PPL 与基准结果

中心思想：论文在 15B 总参数、2.54B activated 的 15A2B MoE 上训练了 400B tokens；序列长度为 4096，global batch 为 1024，共 100k steps。

### 73.4.2 Dense 实验报告更稳定训练与较大的学习率容忍度

中心思想：在 1.7B dense 模型上，作者报告 SDPA sigmoid gate 减少训练 loss spikes，并在较大的学习率设置下改善稳定性。加入 gate 时，实验减少 FFN width 以匹配总参数量。

### 73.4.3 参数与延迟成本属于论文的实验配置

中心思想：在 15A2B 的表格中，headwise G1 增加的参数约为 1.6M，论文正文称少于 2M；作者报告门控带来的 wall-time latency 在其实验设置中小于 2%。

## 73.5 Attention sink 与长上下文证据的边界

中心思想：论文报告训练后的模型出现较低的首 token attention mass 和较小的 massive activation，并在一个包含继续训练与 YaRN 的扩展实验中得到更好的 RULER 结果。

### 73.5.1 G1 训练后减少首 token attention mass

中心思想：论文在测试语言模型数据上观察到，baseline 各层平均有 46.7% 的 attention score 分配给第一个 token，SDPA gate 模型为 4.8%；baseline 的第 21 层为 83%，对应 gated 模型为 4%。

### 73.5.2 Massive activation 与 attention sink 是关联而非同一指标

中心思想：论文分别报告 massive activation（跨层 hidden state 最大绝对值的统计量）与 first-token attention mass。

### 73.5.3 RULER 外推结果绑定 32K 继续训练和 YaRN 设置

中心思想：长上下文实验先以 3.5T-token 模型为起点，将 RoPE base 从 10k 调到 1M，并在序列长度 32K 上继续训练 80B tokens，随后用 YaRN 扩展到 128K，再测 RULER。

## 73.6 Qwen3-Next 把 output-gated SDPA 放进 3:1 hybrid stack

中心思想：Qwen3-Next 是论文所述 SDPA output gating 的一个具体模型案例，模型卡同时披露了它与 Gated DeltaNet 的层间组合。这个例子展示 gate 如何出现在含普通 softmax attention 的 block 中，不用它推断全部混合架构的性能来源。

### 73.6.1 48 层周期布局包含 36 个 GDN 与 12 个 gated attention

中心思想：Qwen3-Next-80B-A3B-Instruct 的固定模型卡 revision 给出 48 层，重复 12 次“3 个 Gated DeltaNet → MoE，再 1 个 Gated Attention → MoE”；因此共有 36 个 GDN 层和 12 个 gated attention 层。

### 73.6.2 混合效率不能归结为 gate 单独节省 attention 计算

中心思想：Gated Attention 层仍执行显式 attention；G1 只调节其 SDPA 输出。该模型总体效率是包括 GDN 层比例、MoE、模型配置和实现路径在内的混合系统属性。

## 73.7 使用门控证据时不能跨越的推断

中心思想：G1 的 feature gate、softmax token weights、训练后 attention map 和真实执行成本是不同对象。阅读结果或设计消融时，需分别观察这些变量并对齐任务和训练条件；不从其中一项的变化单独推出其余结论。

### 73.7.1 gate 输出稀疏不等于 softmax token sparse

中心思想：当许多 G1 特征值接近零时，表示某些 query/head 的 SDPA 输出特征被压低；softmax attention 仍对 mask 允许的 key 计算归一化权重。

### 73.7.2 gate 值和 attention weight 都不能单独证明证据选择

中心思想：G1 的索引是 query、head 和输出特征维；attention weights 的索引则是 query 与来源 token。两者都可用于描述某种中间计算，但任何单张 gate heatmap 或 attention map 都不能单独说明哪条证据导致了正确答案。

### 73.7.3 2026 后续研究扩展机制解释但未解决大规模外推

中心思想：2026 年 9 月的 SinkProbe 预印本 v2 同时包含短长度受控训练模型与另行进行的 Kimi K3 长上下文诊断。其受控 gate 模型在长度 96 上训练、评估至 768；作者称 gate 的 sink-mass 差异处于 seed spread 内，平均 gate score 为 0.686，未学成 Qiu 等人模型中观察到的稀疏 gate（0.116）。

### 73.7.4 按相同训练/任务对齐比较 gate 位置与计算收益

中心思想：比较 gate 位置、粒度与共享方式时，应固定模型规模、数据、训练 token、序列长度和优化预算，并分别报告语言模型质量、下游任务、gate 分布、attention map 与资源测量。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
