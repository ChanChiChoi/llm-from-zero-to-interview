# 第 88 章：Kimi K3：混合注意力、Block AttnRes 与 Stable LatentMoE

本章把 Kimi K3 看作一套沿三个方向安排信息流的混合专家（Mixture of Experts，MoE）架构：沿 token 序列，Kimi Delta Attention（KDA）的递归状态和门控多头潜变量注意力（Gated MLA）的逐 token 全局读取交替工作；沿网络深度，注意力残差（Attention Residuals，AttnRes）为同一个 token 保留可选择的层间表示；沿通道宽度，Stable LatentMoE 把共享变换与稀疏路由专家分开。读完后，读者应能沿一个 token 说明这些状态怎样产生、怎样传递，以及每条路径换来了什么、又留下什么成本。

K3 的架构事实以[技术报告 v2](https://arxiv.org/html/2607.24653v2)和[固定 Hugging Face config revision](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/config.json)为准。KDA 的通用递推、Gated MLA 的缓存表示和位置边界已分别在[第 61 章](61-kda递归注意力.md)、[第 63 章](63-gated-mla门控潜变量注意力.md)、[第 64 章](64-nope与隐式顺序.md)与[第 65 章](65-hybrid-attention局部全局与递归状态.md)讲解；本章聚焦这些机制在 K3 中怎样组合，并补足 Block AttnRes 和 Stable LatentMoE 的模型级账本。

## 88.1 Kimi K3 的结构账本：三条信息流的分工

### 88.1.1 序列、深度与通道三个轴

读模型架构时，先问信息沿哪个维度移动。KDA 更新的是同一注意力头在 token 序列上的递归状态；Gated MLA 按位置保存压缩后的 KV latent，供之后的 token 全局读取。AttnRes 处理同一个 token 穿过不同层时怎样选择较早的表示。MoE 则在每个 token 的通道变换阶段选择一小组专家。三者分别处理序列、深度和宽度，不能互相替代。

| 维度 | K3 的主要结构 | 保存或选择什么 | 关键代价 |
| --- | --- | --- | --- |
| token 序列 | KDA 与 Gated MLA 混合 | 固定形状递归状态；以及逐位置 KV latent | 递归摘要限制直接回看；全局 latent cache 随位置数增长 |
| 网络深度 | Block AttnRes | embedding、已完成块表示、当前块 partial | 减少逐层保存和传输；块内表示会被求和 |
| 通道宽度 | Stable LatentMoE | 全宽 shared expert 与低宽 routed expert | routed 分支更窄；增加投影、路由和专家通信 |

把三个维度分开后，就能避免把“一百万 token context”“8 个深度块”和“16 个激活专家”混成同一类容量指标。它们描述的是不同的状态轴和计算选择。

### 88.1.2 把报告参数映射到固定模型配置

技术报告的比较表给出 K3 约 2.78T 总参数、104.2B activated parameters、93 层、7168 hidden dimension 和 96 个 attention heads；摘要中将参数量约写为 2.8T 与 104B。104.2B 是报告的激活参数口径，不等于服务进程所需显存，也不表示只有这些权重会常驻。

| 配置项 | K3 披露值 | 它描述什么 |
| --- | ---: | --- |
| Transformer 层 | 93 | 主干层数 |
| KDA / full-attention 层 | 69 / 24 | 两种序列混合路径的层数 |
| hidden dimension / attention heads | 7168 / 96 | 主干宽度与注意力头数 |
| latent MoE width / routed expert intermediate width | 3584 / 3072 | routed 路径的压缩宽度与专家内部中间宽度 |
| routed experts / 每 token routed top-k | 896 / 16 | 候选 routed 池与每 token 选择数 |
| full-width shared experts | 2 | 每个 MoE 层始终参与的共享分支数 |
| 最大 context 配置 | 1,048,576 tokens | 配置和报告支持的长度上限 |

固定 config 能确认结构字段和版本；它本身不能证明权重已在本地下载、某种推理后端已正确加载，或这个长度下的任务质量。配置不是运行日志，也不是独立复现实验。

### 88.1.3 把架构披露与系统主张分开

“有 16 个 routed experts 被选中”是路由结构；“请求能以某个吞吐运行”还取决于权重布局、专家并行、通信、缓存、调度与硬件。“支持 1M context”是长度配置和训练路线披露；它不保证任意任务都能从百万 token 中准确找回信息。后文会分别沿机制和证据解释这些边界。

模型结构字段说明专家/层/路由配置；请求能以某吞吐运行还依赖权重精度、专家并行、通信、内核、batch/长度和硬件。不能从 16 个 routed experts 等配置推出服务性能，也不能用 benchmark 反推内部结构。

## 88.2 混合注意力：KDA 状态与 Gated MLA 全局读取

### 88.2.1 93 层中的 KDA 与 Gated MLA 排布

K3 主干以每 3 层 KDA 后接 1 层 Gated MLA 的节奏重复 23 次，得到 69 个 KDA 层和 23 个周期性 MLA 层；末尾再加 1 个 Gated MLA，因此总计 93 层和 24 个 full-attention 层。每个 attention layer 后还接 Stable LatentMoE 做通道混合。

混合的理由不是“线性注意力完全取代普通注意力”。KDA 把历史压入固定形状状态，处理序列时不需要为每个历史 token 保存一份 KDA KV；MLA 则为每个位置保留较小的 KV latent，让后续 query 仍能直接对所有历史位置做全局内容交互。MLA cache 仍随上下文长度增加，只是每个位置存的表示比完整多头 KV 更紧凑。K3 在多数层走递归路径，间隔插入全局读取，并确保最后一层也有全局读取。

### 88.2.2 KDA 怎样衰减并纠正递归状态

先看单个注意力头。它的状态矩阵把 key 特征与 value 特征联系起来。新 token 到来时，KDA 先按 key 通道衰减旧状态，再用当前 key 检查旧状态对当前 value 的预测误差，最后沿当前 key 写入一份修正。这样，状态既会忘记一部分旧内容，也不会把新观察无条件叠加到所有记忆上。

```math
\bar{\mathbf{S}}_t=\mathrm{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1},
\qquad
\hat{\mathbf{v}}_t=\bar{\mathbf{S}}_t^{\mathsf T}\mathbf{k}_t,
\qquad
\mathbf{e}_t=\mathbf{v}_t-\hat{\mathbf{v}}_t.
```

```math
\mathbf{S}_t=\bar{\mathbf{S}}_t+\beta_t\mathbf{k}_t\mathbf{e}_t^{\mathsf T},
\qquad
\tilde{\mathbf{o}}_t=\mathbf{S}_t^{\mathsf T}\mathbf{q}_t.
```

第一式中的 $\hat{\mathbf{v}}_t$ 是旧状态根据当前 key 预测的 value，$\mathbf{e}_t$ 是预测误差；第二式把误差按强度 $\beta_t$ 写回，再由 query 从更新后的状态读出。衰减向量 $\boldsymbol{\alpha}_t$ 按 key 通道分别作用，而不是对整张状态矩阵乘一个统一遗忘系数。这是报告中 KDA 递推的等价分解；更完整的前置推导见[第 61 章](61-kda递归注意力.md)。

用一个教学数值走过一次更新。令旧状态和衰减后的状态分别为：

```math
\mathbf{S}_{t-1}=
\begin{bmatrix}
1&0\\
0&2
\end{bmatrix},
\qquad
\boldsymbol{\alpha}_t=
\begin{bmatrix}
0.8\\
0.5
\end{bmatrix},
\qquad
\bar{\mathbf{S}}_t=
\begin{bmatrix}
0.8&0\\
0&1
\end{bmatrix}.
```

取 $\mathbf{k}_t=(1,0)^{\mathsf T}$、$\mathbf{v}_t=(3,4)^{\mathsf T}$。当前 key 从旧状态读到 $\hat{\mathbf{v}}_t=(0.8,0)^{\mathsf T}$，所以 $\mathbf{e}_t=(2.2,4)^{\mathsf T}$。若这一步的写入强度 $\beta_t=0.5$，则修正只写入由 key 指向的那一行：

```math
\mathbf{S}_t=
\begin{bmatrix}
1.9&2\\
0&1
\end{bmatrix}.
```

这些是为了看清“预测—误差—定向修正”而设的玩具值，不是 K3 的真实激活、参数或日志。实际模型由输入生成多头 query、key、value、衰减与写入强度，并在完整层内完成投影和门控。

### 88.2.3 下界衰减怎样连接到 16-token tile

若 log-decay 可以任意趋向负无穷，连续衰减的倒数可能很大；chunkwise 并行计算要把 token 对之间的累积衰减展开，这会扩大中间值的动态范围。Kimi Linear v2 使用负 Softplus，衰减没有有限下界；K3 改用有下界的 scaled sigmoid：

```math
\mathbf{g}_t^h
=
g_{\min}\mathrm{Sigmoid}\!\left(e^{A_h}\mathbf{z}_t^h\right),
\qquad
\boldsymbol{\alpha}_t^h=\exp(\mathbf{g}_t^h),
\qquad
g_{\min}=-5.
```

因此每个通道的 log-decay 落在 $(-5,0)$，单步 retention factor 大于 $e^{-5}\approx 0.0067$。报告据此指出，在 16-token tile 内，累计 log-decay 保持在有限范围，相关倒数重缩放小于 $e^{80}$，处于 BF16 动态范围内；于是 K3 的 chunkwise KDA 可以让 causal diagonal 与 off-diagonal tiles 都使用 dense Tensor Core 矩阵乘法，省去原路线中显式逐位置对计算的 diagonal path。

这解释了 K3 为什么修改衰减参数化：它同时约束数值范围并配合分块计算形状。它不是“每个通道最多记住 16 个 token”，也不代表所有硬件、chunk 尺寸和内核都会得到相同加速。报告的数值范围解释属于其 KDA 实现设计，实际 wall-clock 收益仍要在固定实现和硬件上测量；具体设计见[K3 技术报告 v2 §2.1.1](https://arxiv.org/html/2607.24653v2)。

### 88.2.4 Gated MLA 提供全局读取，输出门调节读回通道

Gated MLA 为每个历史位置保存低维 KV latent，再从这些位置做全局 attention；这与 KDA 的固定形状递归状态不同。NoPE 表示 K3 的 MLA query/key 不加显式位置编码，并不表示模型完全没有顺序信息：因果可见范围仍由 mask 决定，交错的 KDA 提供位置敏感、近期性相关的序列混合。顺序、距离和绝对位置索引是不同问题，不能由一个 NoPE 字段相互替代。

Gated MLA 在 attention 输出之后再施加输入依赖的逐通道 full-rank gate。门控根据当前 token 的表示调节全局读取结果的哪些通道写入下一步；它不负责选择某个历史 token，也不在“latent KV”和“显式 KV”之间选路。KDA 的输出同样使用输入依赖的 full-rank output gate，但其被调制的是递归状态读出。完整 MLA cache 与 NoPE 边界见[第 63 章](63-gated-mla门控潜变量注意力.md)和[第 64 章](64-nope与隐式顺序.md)。

## 88.3 Block AttnRes：沿深度选择 K3 历史表示

### 88.3.1 从固定残差和到深度方向读取

普通残差把这一层的新变换加到已有表示上，后续层沿着一个累积状态继续计算。AttnRes 则沿网络深度读取同一 token 的较早表示：每个读取位置使用学习得到的 pseudo-query，对可用来源打分，再把表示加权汇合。它像 attention，但候选轴是 layer/depth，而不是 token position。

```math
\alpha_{i\to l}
=
\frac{
\exp\!\left(\mathbf{w}_l^{\mathsf T}\mathrm{RMSNorm}(\mathbf{v}_i)\right)
}{
\sum_{j\in\mathcal{S}_l}
\exp\!\left(\mathbf{w}_l^{\mathsf T}\mathrm{RMSNorm}(\mathbf{v}_j)\right)
},
\qquad
\mathbf{h}_l=\sum_{i\in\mathcal{S}_l}\alpha_{i\to l}\mathbf{v}_i.
```

$\mathcal{S}_l$ 表示第 $l$ 层当前可读的深度来源。RMSNorm 先控制不同来源幅值对分数的影响，softmax 再让当前读取形成归一化权重。pseudo-query 是按读取位置学习的参数；分数仍会随着 token 的历史表示而变化。AttnRes 的完整方法与原始实验见[第 75 章](75-attention-residuals深度方向注意力.md)及[原论文](https://arxiv.org/abs/2603.15031)。

### 88.3.2 K3 的八个层块与九个深度来源

若把 93 层的每一个输出都长期保存，后续读取就要面对逐层增长的历史表示，并增加内存和跨 pipeline stage 的通信。Block AttnRes 将相邻层输出求和，作为下一块可读的摘要。K3 报告将主干分成 8 个 block，设置为 12-layer size；93 层因此是 7 个完整的 12 层块加上一个 9 层的部分末块。embedding 单独保留，连同 8 个块表示，共 9 个深度来源。

这里的 8 是层块数量，12 是每块的配置宽度，9 是把 embedding 算入后的来源数。它们都不是 93 个 Transformer layer 的改名，也不能与 AttnRes 原论文其他规模实验中的 block 或 residual sublayer 计数混用。固定 config 的 `attn_res_block_size` 字段为 12；具体解释以 K3 技术报告 v2 第 2.2 节为准。

### 88.3.3 跟踪一个 token 穿过当前块

以第 25 层的 token 表示为例。第 25 层位于第三个 12 层块。它是该块第一层，只能从 embedding 和前两个已完成块的摘要中选择输入。第 25 层产生的新表示进入第三块的 partial sum；第 26 层读取时，候选集合便多出这个当前块 partial。第 27 层再看到由第 25、26 层输出累加得到的更新 partial。第三块完成后，这份 partial 被定为新的块摘要，供第四块及之后的层读取。

因此，后续层能回看早先块级信息，同时无需永久保存每个层输出。块内则继续逐层形成 partial；不能把同一块中每个细粒度表示都当作独立的跨块来源。模型最终输出会再聚合各块级表示。这个过程是深度状态的压缩与选择，不是 token 序列上的 self-attention，也不直接解决 KV cache 增长。

## 88.4 Stable LatentMoE：在 latent 空间路由专家

### 88.4.1 两条分工不同的专家路径

MoE 的 router 不是先给专家贴上“数学”“语法”等人工标签；它根据 token 表示选择少数专家，专业分工由训练形成。K3 把两类工作路径拆开：两个 shared experts 对每个 token 都在 full hidden width 上计算；routed experts 只处理路由选中的 token，而且先进入较窄的 latent 表示。

令主干 token 表示为 $\mathbf{x}$，完整宽度为 $d$，routed latent 宽度为 $\ell$。routed 分支先下投影，执行选中的专家并加权合并，再归一化后升回主干宽度；shared 分支直接处理 $\mathbf{x}$：

```math
\mathbf{z}=\mathbf{W}^{\downarrow}\mathbf{x}\in\mathbb{R}^{\ell},
\qquad
\mathbf{u}
=
\sum_{i\in\mathcal{T}_k(\mathbf{x})}
p_i E_i^{\mathrm{routed}}(\mathbf{z}).
```

```math
\mathbf{y}
=
\sum_{j=1}^{2}E_j^{\mathrm{shared}}(\mathbf{x})
+
\mathbf{W}^{\uparrow}\mathrm{RMSNorm}(\mathbf{u})
\in\mathbb{R}^{d}.
```

K3 的 $d=7168$，$\ell=3584$，每个 routed expert 的中间宽度为 $3072$；这些数分别描述主干宽度、routed 表示宽度和专家内部 FFN 宽度，不能当成同一维度。每层有 896 个 routed experts，每个 token 选 16 个；两个 full-width shared experts 另外始终参与。[LatentMoE 原论文](https://arxiv.org/abs/2601.18089)解释低宽 routed 路径的设计；K3 特有的 RMSNorm、SiTU-GLU 与负载方法以[报告 §2.3](https://arxiv.org/html/2607.24653v2)为准，不能把原论文其他设置的效果移植给 K3。

### 88.4.2 路由选择和 mixture weight 是两个决定

对 token $i$ 和 expert $j$，router 先产生分数 $s_{i,j}$。当前 expert bias $b_j$ 加在分数上，只用于选择 Top-$k$；选中后，组合专家输出的权重仍用原始 router 分数归一化：

```math
\mathcal{T}_i=\mathrm{TopK}_k(\mathbf{s}_i+\mathbf{b}),
\qquad
p_{i,j}
=
\frac{s_{i,j}}{\sum_{r\in\mathcal{T}_i}s_{i,r}},
\quad j\in\mathcal{T}_i.
```

这个分离很关键：bias 能调整 dispatch，让少用的专家更容易被选中；选中后，专家输出的 mixture weight 仍由原始 router 分数计算。K3 的分数由 sigmoid router 得到。每 token 的 16 个 routed choices 不是 16 个 full-width 专家；它们处理的是 3584 宽 latent 表示。

### 88.4.3 Quantile Balancing 怎样按批次边界校准 bias

大量专家下，若常用固定步长根据“过载/欠载”增减 bias，步长太小会调得慢，太大又可能让负载来回摆动。Quantile Balancing（QB）直接从这批 token 的路由分数边界估计每个专家所需的 bias。设训练批次有 $m$ 个 token、$n$ 个 routed experts、每个 token 选 $k$ 个专家，目标平均负载是：

```math
q=\frac{mk}{n}.
```

对每个 token，先按当前 bias 取 Top-($k+1$) 分数。前 $k$ 个是本批实际选择，第 $k+1$ 个分数是进入该 token Top-$k$ 的 cutoff。为免与 KDA retention factor 混淆，下文把报告记作 $\alpha_i^{(t)}$ 的 cutoff 写成 $\tau_i^{(t)}$。对专家 $j$，逐 token 看原始分数与 cutoff 的 margin：

```math
m_{i,j}=s_{i,j}-\tau_i^{(t)}.
```

若把专家 $j$ 的选择阈值放在这些 margin 的目标分位数处，就能令恰好 $q$ 个 margin 高于阈值；对应的未中心化 bias 为：

```math
\widehat{b}_j^{(t+1)}
=
-\mathrm{Quantile}_{1-k/n}\!\left(\mathbf{s}_{:,j}-\boldsymbol{\tau}^{(t)}\right),
\qquad
\mathbf{b}^{(t+1)}
=
\widehat{\mathbf{b}}^{(t+1)}
-
\mathrm{mean}\!\left(\widehat{\mathbf{b}}^{(t+1)}\right)\mathbf{1}.
```

中心化只减去所有专家共同的偏移，不改变 Top-$k$ 排序。当前批次仍用旧 bias 路由，新 bias 留给下一训练步；模型推理时固定 bias 和 Top-$k$，不计算 quantile。

报告 Figure 5 用一个小批次说明计数过程：8 个 token、4 个 routed experts、每个 token 选择 1 个 routed expert 时，目标负载是每个 expert 2 个 token。当前分配的负载为 $(4,3,1,0)$，按分数 margin 算出的新 bias 把示意分配调到 $(2,2,2,2)$。这是报告图中的教学负载示意，不是 K3 训练日志；图没有公布整张路由分数矩阵，因而不能从这两个负载向量反推出具体 bias 数值。大规模训练中，报告用按 expert 汇总的直方图近似全局 quantile，再以 all-reduce 合并计数，避免收集每个 token 的全部 margin。

### 88.4.4 归一化和软饱和控制 routed 分支幅值

routed 分支经过下投影、带门控的专家 FFN 和上投影，多个矩阵运算串在一起；不同专家输出和 mixture weight 组合后，聚合幅值也可能变化。K3 在 routed 聚合后、上投影前加入 RMSNorm，降低不同路由组合带来的尺度变化。

专家内部使用 Sigmoid Tanh Unit GLU（SiTU-GLU）。令 $a$ 与 $u$ 分别为 gate 和 up 分支输入，$\sigma$ 为 sigmoid；K3 报告的两个缩放常数分别为 $\beta_1=4$ 和 $\beta_2=25$：

```math
\mathrm{SiTU\!-\!GLU}(a,u)
=
\left[\beta_1\tanh\!\left(\frac{a}{\beta_1}\right)\sigma(a)\right]
\left[\beta_2\tanh\!\left(\frac{u}{\beta_2}\right)\right].
```

两个 tanh 因子分别有界，sigmoid 也介于 0 与 1 之间，因此单个激活乘积的绝对值小于 $\beta_1\beta_2=100$。在原点附近它保留接近 SwiGLU 的响应，大输入下则软限制两个因子的幅值。该界约束的是 SiTU-GLU 激活，不是整条 routed branch、网络输出或训练过程的全局稳定保证。

这些设计处理的是不同故障来源：RMSNorm 处理聚合尺度，SiTU-GLU 软限制逐元素激活，QB 处理专家负载。它们仍无法保证任意 batch 都均匀、任意后端都高效或任何低精度配置都数值无误。latent 投影、专家 dispatch、跨设备 all-to-all 和 shared path 都要计入实际计算与通信成本；稀疏激活本身不等于端到端更快。

## 88.5 Native Vision：视觉特征进入共享主干

### 88.5.1 从图像和视频到共同表示

K3 报告把视觉输入路径描述为 MoonViT-V2 编码图像与视频帧，再由轻量 MLP projector 将视觉特征映射到共享 embedding 空间，之后和文本一起进入同一主干。报告表列出视觉编码器为 27 层、约 401M 参数、patch size 14。这里的 projector 是两种表示空间之间的接口；它不意味着视觉特征先由一个独立语言模型处理，再交给另一个模型回答。

K3 报告把视觉输入经 MoonViT-V2 编码图像/视频帧，再经轻量 MLP projector 映射到语言模型的 token 空间；要核对帧采样、时间/空间位置、token 数和与文本主干的共享层。仅看到“Native Vision”不能推出这些细节。

### 88.5.2 视觉结构披露的范围

报告称视觉和语言从预训练开始联合优化，视觉与文本 token 在共享主干中交错处理。对本章而言，读者需要掌握的是视觉输入怎样汇入共享信息流；视觉 patch、视频采样、空间位置编码、分辨率和多模态训练细节由[第十五册多模态模型章节](../../book-15-multimodal-generative-models/目录.md)主讲。单凭约 401M 的 encoder 参数或视觉任务成绩，不能推出某个服务端图像预处理规则或生产视觉吞吐。

## 88.6 从公开报告能得出什么结论

### 88.6.1 一百万 token 是长度支持，不是任务保证

K3 固定 config 的最大位置字段为 1,048,576，报告也将模型描述为支持最多 1M-token context。但长度上限只说明模型和训练路线面向这一范围，不能回答模型能否在任意位置稳定检索、比较或综合信息。报告描述长上下文训练从 8K 逐步扩到 64K，再在 cooldown 阶段延伸到 256K 和 1M；作者还描述了长文本清洗、长上下文数据构造和相应训练基础设施。报告同时提醒，序列长度本身不会自动产生长距离能力。

因此，评估长上下文主张时应对齐任务、信息位置、干扰内容、评分器和采样设置。NoPE、KDA 的递归衰减或 $3{:}1$ 层比都不是单独证明一百万 token 检索质量的因果证据；相关位置与路径判断见[第 64 章](64-nope与隐式顺序.md)和[第 65 章](65-hybrid-attention局部全局与递归状态.md)。

### 88.6.2 约 2.5 倍 scaling efficiency 不能归因给单一组件

K3 报告相对 Kimi K2 给出约 2.5× overall scaling efficiency 提升，并把它联系到架构、数据和训练改进的组合。这是报告方给出的整体 scaling 结论，不是 KDA、AttnRes、Stable LatentMoE 或 QB 某一项的单因素消融。若要回答某组件是否造成提升，需要模型、训练 token、数据、优化设置、预算和评测保持可比，仅改变目标组件，再比较相同指标。

同样，K3 的 total parameters、activated parameters、resident weights、KV/recurrent state、通信缓冲区和运行 workspace 是不同账本。104.2B activated 不会自动给出显存需求，也不单独决定每 token 延迟。由结构推断成本来源可以帮助设计测量，不能代替固定硬件、后端和负载的基准。

### 88.6.3 用一张架构账本复核模型主张

复核一个模型报告时，可把结论拆成三问：配置能确认什么结构字段；报告披露的训练与实验在什么条件下支持某项能力；哪些吞吐、部署、工具和任务成功主张还依赖实现或 harness。K3 的模型结构证据见本章与固定 config；KDA、AttnRes 和 LatentMoE 的基础机制分别见[第 61 章](61-kda递归注意力.md)、[第 75 章](75-attention-residuals深度方向注意力.md)和[第 76 章](76-kda从delta规则到线性注意力.md)。

Agent 状态与发布评测由[第十七册第 15 章](../../book-17-agent-tool-use/chapters/15-kimi-k3发布证据与长任务harness.md)承接；推测解码和 serving runtime 由[第二十四册第 31 章](../../book-24-llm-inference-engine/chapters/31-speculative-decoding在sglang中的角色.md)及相关章节承接。本章收束在架构、信息流和结构成本，不把这些相邻领域的职责混作 K3 架构事实。旧稿中移出的训练与系统专题是否已被其他书册充分覆盖，仍需跨册复审。

可以用下面三项自检本章的架构账本：

1. 画出一个 token 先后经过 KDA、Gated MLA 和 Stable LatentMoE 的状态路径，并区分随上下文增长的 KV latent 与固定形状 KDA state。
2. 按第 25、26 层走查 Block AttnRes 的候选来源，指出何时当前 block partial 会加入、何时变成跨块摘要。
3. 对一项 1M context 或整体 scaling efficiency 主张，分别写出公开配置、报告实验条件和仍需独立测量的部分。

## 本章面试题

**Q1：Kimi K3 的三条信息流怎样分工？**
回答要点：KDA 递归状态处理大多数序列历史/局部；Gated MLA 全局注意力提供按内容远程读取；Block AttnRes 沿深度选择历史层表示。三者分别改变序列状态、全局访问和深度残差混合。

**Q2：混合注意力中 KDA 状态与 Gated MLA 全局读取是什么关系？**
回答要点：KDA 层用固定状态（门控/衰减更新）高效传递历史，Gated MLA 层按 query 对可见历史做全局注意力并在输出加门控/通道调制；全局层补足精确远程检索，KDA 降长序列成本。

**Q3：Block AttnRes 沿深度选择 K3 历史表示怎样工作？**
回答要点：把前面层的输出/块摘要作为 source block，当前层用 query/权重选择读取，而不是只用固定残差；Block 版本控制 source 数量/内存，提供深度方向的条件路由。

**Q4：Stable LatentMoE 在 latent 空间路由专家是什么？**
回答要点：先把 token 表示投影到 latent/低维空间，再在该空间做专家路由/计算并映射回；相比直接在 hidden 空间路由可降低路由/专家计算/通信，但需稳定化设计（归一化/门控/初始化）与质量验证。

**Q5：Native Vision 视觉特征怎样进入共享主干？**
回答要点：公开报告中的视觉编码器（如 MoonViT）把图像/视频转成视觉 token，经投影/融合进入共享主干；视觉特征与文本共享后续层，但具体编码器/融合层需看模型卡，不能由名称推断。

**Q6：从公开报告能得出哪些结论、哪些不能？**
回答要点：可确认发布方报告的模块组合、配置/训练/评测条件；不能推断未披露的完整层表、路由器、训练数据或复现其质量/速度。K3 总分不能归给单个模块。

**Q7：K3 的混合架构与 K2/K2.6 有什么继承/变化？**
回答要点：公开材料通常显示从 K2 系列延续 MLA/MoE/视觉路径并引入 KDA/Gated MLA/Block AttnRes/LatentMoE 等新模块（依版本）；需固定模型/报告核对，不能按版本号假设。

**Q8：怎样核对 K3 的 KV/状态资源账？**
回答要点：分别算 KDA 状态（固定/按层）、Gated MLA 的压缩 KV（按 token）、Block AttnRes source、视觉 token 与 MoE 参数/通信；注意位置/精度/batch 和内核支持。

**Q9：K3 质量/效率证据的边界是什么？**
回答要点：报告中的模型规模/训练 token/数据/评测协议决定结果；与全 attention/其他混合比的比较要同预算/实现，长程检索、干扰和长度切片不可省略，未独立复现。

**Q10：面试中怎样组织 K3 架构回答？**
回答要点：先按序列访问（KDA/MLA）、深度残差（Block AttnRes）、条件计算（LatentMoE）、视觉/输入四条轴；再讲各模块机制与资源；最后给配置/证据/消融边界，不把总分当单模块功劳。
