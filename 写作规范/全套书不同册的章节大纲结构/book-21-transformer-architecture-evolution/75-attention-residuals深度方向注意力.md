# 第 75 章：# Attention Residuals：让网络沿深度选择历史表示 章节大纲

## 本章中心思想

Attention Residuals（AttnRes）把问题放在残差流的“深度轴”上：一个子层如何从此前多次计算中取得输入？标准残差将历史增量固定相加；Full AttnRes 为每次读入设置伪查询，并对历史来源做深度 softmax；Block AttnRes 则在块内累加、块间选择，以减少需要长期保存和传输的表示。

## 小节中心思想与知识范围

## 75.1 标准残差把历史计算累积到同一条状态

中心思想：理解 AttnRes 前，先把“残差流”拆成每次读取与写入。标准加法为 Transformer 提供直接的梯度路径，也让每个子层都能接收此前累积的状态；代价是历史各项没有独立的读入权重。

### 75.1.1 Transformer block 内有 attention 与 FFN 两次残差写入

中心思想：一个常见的 PreNorm Transformer block 先规范化当前状态，再执行 attention，并把 attention 的输出加回残差流；随后 FFN 再读取更新后的状态，并做第二次残差写入。

### 75.1.2 固定单位系数让旧增量无法在读入时单独调节

中心思想：令 $v_0$ 为当前 token 的 embedding；第 $i$ 个残差子层读取 $h_i$，产生输出增量 $v_i=f_i(h_i)$。以 $h_1=v_0$ 作为第一个子层的输入，标准残差的递推与展开为：

### 75.1.3 AttnRes 改的是深度信息汇总，不是 token 注意力或执行层数

中心思想：序列 self-attention 在同一个网络深度位置上读取不同 token 的表示；AttnRes 则针对一个 token，比较它在此前不同深度步骤产生的表示。

## 75.2 Full AttnRes：以深度 softmax 读取历史来源

中心思想：Full AttnRes 保留 token embedding 和每个已完成子层的输出增量。目标子层为这些来源打分，再用归一化权重组成自己的输入。关键关系是：同一历史向量既参与“该读多少”的打分，也作为“读到什么”的内容进入加权和；打分路径对它做 RMSNorm，输出路径使用原向量。

### 75.2.1 source bank 包含 embedding 与子层输出增量

中心思想：令 $v_0$ 表示当前 token 的 embedding，令 $v_i=f_i(h_i)$ 表示第 $i$ 个残差子层计算出的增量。目标子层 $l$ 读入时只能看到 $v_0,\ldots,v_{l-1}$；当前子层尚未产生的 $v_l$ 不在候选中。

### 75.2.2 每个读入位置用一个可学习伪查询

中心思想：每个目标深度位置 $l$ 有一个可学习向量 $w_l$，论文将它作为伪查询 $q_l=w_l$。这个参数在该位置对所有 token 共用，不是从当前 token 的 $h_l$ 经过查询投影得到的动态向量。

### 75.2.3 同一历史向量同时作为 key 与 value

中心思想：AttnRes 把历史增量同时用作 key 和 value，即 $k_i=v_i$。用 $w_l$ 与经 RMSNorm 处理的 $k_i$ 算分，再用未经归一化的 $v_i$ 贡献内容：

### 75.2.4 Softmax 沿深度来源归一化

中心思想：对目标子层 $l$，softmax 在所有已生成的深度来源 $i<l$ 上归一化。于是每个来源的权重非负，且可见来源的权重和为 $1$：

## 75.3 用一个 token 复走 Full AttnRes 的读入

中心思想：下面用两个 token 的历史向量追踪一次完整的 Full 读取。数值是教学设定，用来逐项复算 RMSNorm、分数、softmax 和 value 聚合，不代表论文实验。

### 75.3.1 从三条历史来源算出深度权重与混合结果

中心思想：取一个目标子层的伪查询 $w_l=(1,0)$。对 token A，三个来源值依次为 $v_0=(1,1)$、$v_1=(0,1)$、$v_2=(-1,1)$。

### 75.3.2 静态伪查询仍会产生 token 相关的权重

中心思想：保持同一个 $w_l=(1,0)$，另一个 token B 的三个来源可以是 $(-2,2)$、$(0,2)$、$(3,3)$。它们方向与 token A 的对应来源相同，因此 RMSNorm 后的分数仍分别为 $[-1,0,1]$；但原始 value 的幅度不同。

### 75.3.3 零初始化伪查询得到均匀平均，不等于恒等残差初始化

中心思想：原论文将所有伪查询向量初始化为零。此时对任意来源都有 $s_{i\to l}=0$，于是每个可见来源在初始化时权重相同：

## 75.4 Block AttnRes：块间保留摘要，块内保留 partial sum

中心思想：Full AttnRes 的历史列表随深度增长。Block AttnRes 把连续子层分组：一个块内，新产生的增量先通过普通加法累积成 partial sum；块完成时，这个和成为一个可被后续深度读取的表示。

### 75.4.1 连续子层增量形成一个已完成块表示

中心思想：设 $B_n$ 是第 $n$ 个块所含的残差子层，$v_j$ 是其中各子层的输出增量。该块完成时保存的表示为 $b_n$；块还未完成时，已产生增量的部分和记作 $p_n$：

### 75.4.2 首个子层与后续子层看到不同候选集合

中心思想：块开始时，尚无本块 partial sum，因此第一个子层只能读取 embedding 和之前完成的块。它写入输出增量后，partial sum 才出现；同块下一次读入便可以把 partial 也列为来源。

### 75.4.3 Attention 与 FFN 分别读取，输出头也需最终聚合

中心思想：Attention 子层和 FFN 子层是两个深度读入位置，各有自己的可学习伪查询。两者可以对同一历史 bank 产生不同权重；每次读入之后，各自的输出增量再写入当前块的 partial sum。

### 75.4.4 区分 block 数、block 宽度与 residual sublayer 数

中心思想：用 $L$ 表示残差写入位置总数，用 $N$ 表示把这些位置分成的块数，用 $S$ 表示每块包含的深度更新宽度。概念上 $S$ 约为 $L/N$，但末块可以不足一个完整宽度；embedding 是额外来源，不并入块宽度。

## 75.5 让深度读取在训练与推理中可承受

中心思想：方法定义说明了要读哪些向量，系统实现还要回答这些向量存在哪里、每层重复读取多少、何时跨设备传递。复杂度估算用于看懂成本来源；真实延迟还取决于 checkpointing、流水线并行、内存访问、通信融合和 kernel 调度。

### 75.5.1 Full AttnRes 的算术与历史存储随深度增长

中心思想：对一个 token，目标深度越深，可读来源越多。把每个目标子层的分数计算与向量加权都计入，$L$ 次读入总计约需 $O(L^2d)$ 运算，并要保留约 $O(Ld)$ 的历史表示；这里 $d$ 是隐藏宽度。

### 75.5.2 Block AttnRes 以块级历史源降低访存压力

中心思想：Block AttnRes 把需要长期保留的来源由逐子层的 $L$ 项降至约 $N$ 项，加上当前 partial 和独立 embedding，状态量约为 $O(Nd)$。

### 75.5.3 两阶段计算批量处理已完成块并在线合并 partial

中心思想：同一块的伪查询是已知参数，可以先批量查询之前已完成的块表示。进入块内逐层计算后，partial sum 按顺序产生，不能在第一阶段提前查询。第二阶段对新 partial 的分数和值做在线 softmax 合并，避免每次都重新扫描旧块。

### 75.5.4 Pipeline cache 与 GPU kernel 决定实际代价

中心思想：流水线训练中，若每次 stage 转换都传整个历史 bank，同一个块表示会被重复传输。论文的 cross-stage caching 方案让已完成块只在新边界出现时传递和缓存，并将此类状态成本与逐层激活缓存分开。

## 75.6 论文证据：损失、梯度、下游表现和开销分别判断

中心思想：原论文提供了缩放曲线、组件消融、48B Kimi Linear 训练与开销分析。它们分别回答“损失随预算怎样变化”“哪些机制选择在该消融中有效”“加入模型后的测试结果如何”和“系统成本多大”；不能将一种证据当成另一种证据，也不能超出实验配置外推。

### 75.6.1 Scaling law 比较报告特定预算下的 compute 等效

中心思想：论文在五个模型尺度上比较 PreNorm baseline、Full AttnRes 与约 $8$ 个块的 Block AttnRes。Scaling sweep 使用 $8192$ token context；各变体沿用根据 baseline 选择的同一组超参数。

### 75.6.2 16-layer 消融分离 Full、Block 与 baseline

中心思想：在论文的 16-layer ablation 中，PreNorm baseline 的验证损失为 $1.766$，Full AttnRes 为 $1.737$，Block AttnRes（$S=4$）为 $1.746$。

### 75.6.3 Kimi Linear 48B 实验报告训练动态和下游指标

中心思想：论文在 Kimi Linear 架构上训练一组 48B 总参数、3B 激活参数的模型。该模型有 $27$ 个 Transformer block，即 $54$ 个 attention/FFN 残差子层；AttnRes 按每块 $6$ 个残差子层分组，共 $9$ 个块，另加 embedding 来源。

### 75.6.4 成本数字和 PreNorm dilution 解释都保留实验范围

中心思想：作者把标准 PreNorm 残差中随深度增长的 hidden-state magnitude、较早层梯度更大等训练观察，解释为贡献稀释问题；AttnRes 的选择性汇总在该实验中使输出幅度和梯度分布更均匀。

## 75.7 Kimi K3：架构采用与总体模型成绩分开归因

中心思想：Kimi K3 把 Block AttnRes 用在一个更大的模型中，为“此机制在什么配置中被采用”提供了官方实例。但 K3 同时包含序列注意力、MoE、量化、训练和 serving 系统的多项设计，所以模型级能力或吞吐不能单独归因于 AttnRes。

### 75.7.1 K3 报告给出 8 个块、12-layer size 与 embedding 来源

中心思想：Kimi K3 技术报告 v2描述将层划分为 $8$ 个块、每块为 “12-layer size”，末块可以是不完整块，并把 embedding 作为单独来源；报告按包含 embedding 来源计为 $9$ 个深度来源。

### 75.7.2 K3 整体能力不能单独证明 AttnRes 因果收益

中心思想：K3 报告同时介绍 KDA、Gated MLA、Stable LatentMoE、量化、预训练和后训练等组件；固定配置只能确认公开字段，不能替代同一 K3 架构上关闭 AttnRes 的对照。

### 75.7.3 推理 kernel 的具体优化回链实现证据

中心思想：AMD 的 Kimi K3 on MI355X with TokenSpeed 工程记录描述一种具体执行路径：单遍访问快照并融合 score、加权混合与 normalization；对符合条件的 TP8 batch 采用 token-row 分片，在 reduce-scatter 之后分摊 AttnRes 与 normalization 工作，再为后续 MoE 汇集结果。

## 75.8 后续变体与残差路线的选择边界

中心思想：AttnRes 后续工作分别调整路由 key 的维数、查询与 value 的角色关系，或可读取的多流视图。它们都在研究深度方向的信息汇总，但改变点和证据规模不同；应称为各自论文提出的变体，不要回写成原始 AttnRes 定义。

### 75.8.1 Low-Rank AttnRes 将路由 key 维数与 value 宽度拆开

中心思想：Low-Rank Attention Residuals保留全宽度 value，用低维 key 计算深度路由分数；其一项方案使用 value 的末尾 $r$ 个维度作为 key。

### 75.8.2 RD-AttnRes 将匹配路径与 value 内容路径解耦

中心思想：Role-Decoupled Attention Residuals让 Q/K 共用一种深度路由，再为 V 学另一种读取分布，以检验“在哪里匹配”与“取回什么内容”是否应该采用同一份权重。

### 75.8.3 Multi-Stream AttnRes 为不同来源视图增加多流读取

中心思想：Multi-Stream Attention Residuals先用多尺度 causal depthwise convolution 形成不同序列上下文的 stream，再让这些 stream 分别读取历史深度表示，并通过轻量混合得到单流子层输入。

### 75.8.4 与 KDA、mHC 对齐问题后再决定采用哪条路线

中心思想：AttnRes 沿网络深度从历史子层或块表示中选择；KDA沿 token 序列递归更新状态；mHC维护同一深度上的多条残差流并约束它们的混合矩阵。三者都影响信息流，但状态轴和作用机制不同。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
