# 第 83 章：Qwen3.8-Flash-Next：QSA、Gated Residual、N-gram Embedding 与 Muon

> 本章讨论 Qwen3.8-Flash-Next 这一开放权重 checkpoint 的内部架构与作者报告。它被 Qwen 官方称为 Qwen4 架构的早期预览；本章不把托管版 Qwen3.8-Flash、相邻型号或 serving runtime 当作同一证据对象。读者应能从固定配置重建信息流，并判断结构机制、训练选择和实验结论各自能支持什么。技术报告以 [Qwen Team 的 arXiv v1](https://arxiv.org/html/2608.30320v1) 为主，模型规格以 [固定 revision 模型卡](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md) 与[固定配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json)为准。

## 83.1 模型身份：一次架构预览，不等于整个 Qwen3.8 家族

开始讨论架构前，先固定对象：Qwen3.8-Flash-Next 是一个开放权重、多模态、稀疏 MoE checkpoint。官方把它称作 Qwen4 架构的早期预览；同一发布页还区分基于 Flash-Next、带有额外生产特性的托管版 Qwen3.8-Flash。名称相近不意味着两者公开了相同权重、配置或执行路径。本节用模型卡、配置和技术报告建立结构账目，后面所有结论都要回到这个对象和相应来源版本。

### 83.1.1 Flash-Next checkpoint 与托管模型的身份边界

模型卡将 Flash-Next 描述为可下载的 checkpoint，并将 Qwen3.8-Flash 描述为基于它、带额外生产特性的托管版本。托管产品的默认上下文、工具能力、请求参数或线上延迟，不能反向证明 checkpoint 内部的架构；其他 Qwen3.8 型号的结构也不能仅凭家族名称迁移到 Flash-Next。本章只在这项身份区分影响结构判断时提及相邻对象，不把产品接口扩展为本章主题。

Flash-Next 是开放 checkpoint，托管 Flash 可能带模板/后训练/服务配置；即使结构字段相同，能力/接口/上下文/价格也可能不同。引用时写清 checkpoint revision、API model ID 和日期，不把托管行为归给 checkpoint 结构。

### 83.1.2 主干、N-gram 表、MTP 与激活参数分别计账

固定模型卡列出约 125B 主模型参数、每 token 约 6B 激活参数、额外约 51B N-gram embedding 参数和约 4B MTP 参数。把后三项与主干相加可得到一个约 180B 的权重规模账目，但这只是把卡片列出的参数项相加，不能替代统一口径的驻留内存统计。N-gram 表按地址稀疏查取，MTP 是辅助预测模块；它们都不能简单并入每 token 的主干激活参数。权重 dtype、分片和表放置方式还会改变实际存储与带宽需求（见[固定 revision 模型卡](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md)）。

### 83.1.3 静态层布局与 QSA 训练阶段转换

模型卡给出的最终布局是每四层三层 GDN/linear-attention 加一层 QSA，共 48 层；每个 token-mixing 子层后接 MoE。技术报告补充了训练过程：初始混合结构中的全注意力槽，在继续预训练阶段被 QSA 替换。因而“配置中有 full-attention 槽”与“最终模型使用 QSA”描述的是阶段转换和最终结构的不同侧面，不是相互矛盾的两个静态规格。后文会把 GDN 的递归状态路径、QSA 的显式历史读取和每层的专家计算分开追踪（见[技术报告 v1](https://arxiv.org/html/2608.30320v1)）。

## 83.2 GDN 与周期性显式检索：混合 token mixing 的分工

GDN 和显式注意力回答的是两个不同问题：前者把已经读过的前缀压入固定大小、随 token 更新的递归状态；后者保留对特定历史位置的直接内容寻址。固定状态能降低序列增长带来的状态负担，却不保证能无损找回任意早期 token。Flash-Next 以三层 GDN 配一层 QSA，保留两种路径。通用 Gated DeltaNet 递推已由第 62 章主讲，这里只唤回理解本模型混合布局所需的差别。

### 83.2.1 GDN 将历史压入可更新的固定状态

可以把单个 head 的 GDN 状态看作一张小型关联表：key 指向一个方向，value 是沿该方向保存的信息。每步先按内容衰减旧状态，再检查当前 key 从旧状态读出的 value 与实际 value 相差多少，最后沿当前 key 的方向写入这份误差。query 随后从新状态读出结果。这样，历史被反复折叠到固定形状状态中，而不再为每个过去 token 保留一行 K/V。

如果连续输入两个相近 key，第二次写入会修正该方向上已有的关联，不是无条件追加一份完整 outer product。这种内容相关的擦除与写入让 GDN 与简单的累加式线性注意力不同。固定状态节省的是历史表示规模；它也带来容量竞争，因此不能声称每个旧 token 都能被精确恢复。

### 83.2.2 周期性 full attention 保留对原始位置的读取

每组四层中的注意力槽提供显式的全局 token 读取，其他三层用递归状态传递前缀信息。若一个 query 后来需要根据早期某个确切片段作判断，显式注意力可以直接比较 query 与该位置的 key；GDN 则必须依靠此前压入状态的信息。这两种路径互补，不是由一个单一模块同时实现的两种叫法。

报告用 25B-A3B、28 层代理模型比较 full attention、SWA hybrid 与 GDN hybrid。实验结果支持报告设置中的 hybrid 选择，但其训练规模、上下文阶段和完整架构均不同于最终 Flash-Next；不能从模型级基准变化单独归因于 GDN 或某一层布局（见[技术报告 v1 的表 1 与训练条件](https://arxiv.org/html/2608.30320v1)）。

### 83.2.3 从 Qwen3.5 的 Gated Attention 路线过渡到 QSA

Qwen3.5 的混合结构可作为短背景：它在 GDN 之外周期性保留带门控的显式注意力（见[Qwen3.5-397B-A17B 固定模型卡](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/7f74e137107f2d2e056d995ef37f898a1f270d8d/README.md)）。Flash-Next 的主要变化，是把这条显式路径改造成 QSA：不再让每个 query 都对所有历史 token 做完整注意力，而先筛选历史 micro-block，再让核心注意力读取选中的原始 token。这里讨论的是 token-mixing 机制的演进关系，不把 Qwen3.5/3.6 的完整配置、对话协议或服务特性当作 Flash-Next 事实。

## 83.3 QSA：先筛选上下文 micro-block，再执行稀疏 attention

QSA 分为 indexer 和 sparse core attention 两段。Indexer 对压缩后的 key block 估计相关性，决定哪些历史位置进入候选集合；core attention 再用实际 query、key、value 在这些位置上执行注意力计算。Indexer 分数不是最终 attention weight，也不是模型输出。把选择阶段和读取阶段分开，读者才能看清 QSA 如何减轻长上下文索引成本，又会在哪里引入漏选风险。

### 83.3.1 MQA indexer 将 key 压缩为 micro-block 表示

固定配置给出四个 indexer query heads、一个共享 key head、每个 head 128 维，压缩率为 $r=4$。因此连续四个 token 的 key 先平均成一个 block 表示，之后再做 RMSNorm；query 保持逐 token 粒度。这样的 MQA indexer 用较少的打分向量扫描更短的 key 序列，而核心注意力仍可在选中块展开后使用原始 token 级 K/V（见[技术报告 v1 的 QSA 设计](https://arxiv.org/html/2608.30320v1)及[固定 revision 配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json)）。

为分清符号：$r$ 是每个 block 的 token 数，$K$ 是模型卡报告的索引预算，$H_{\mathrm{idx}}$ 是 indexer query-head 数。它们描述的是 indexer 与候选选择，不等于核心注意力的 head 数或模型的 KV-cache 总量。

### 83.3.2 先池化再加 RoPE：保持位置相位的含义

同一 block 中的 token 位于不同位置，RoPE 会为它们施加不同旋转相位。如果先逐 token 旋转、再平均，平均结果会同时混入内容差异和相位抵消。QSA 先把 key 内容平均，再对压缩表示施加 block 起始位置的 partial RoPE；query 则仍保留自己的 token 位置。这样每个 block 先代表一段内容，再被赋予一个明确的块位置。

可把这一顺序理解为：压缩阶段回答“这一小段大致包含什么”，位置变换再回答“这一小段从哪里开始”。它不是消除位置，而是避免把多个不同位置的相位直接平均。报告对每个 128 维 indexer head 的 64 维施加 partial RoPE，与核心 attention 的 rotary dimension 对齐；这是该模型的配置，不是所有块稀疏方法都必须采用的比例（见[技术报告 v1 的 QSA indexer 说明](https://arxiv.org/html/2608.30320v1)）。

### 83.3.3 block-causal scoring、top-k 选择与尾部 token

对 query 位置 $i$，Indexer 只为因果上已经完整可见的 key block 打分；按报告的条件，block 最后一个位置不大于 $i$ 即可入选，所以 query 恰好落在 block 末尾时，该完整 block 也可评分。每个 indexer head 分别计算 query-key 内积，取 ReLU 后把各 head 的非负分数相加。负相似度不增加块的重要性，尚未完整可见的块不能参加 top-k（见[技术报告 v1 的 block-causal 定义](https://arxiv.org/html/2608.30320v1)）：

```math
I_{i,b}=\sum_{h=1}^{H_{\mathrm{idx}}}\mathrm{ReLU}\!\left(\left\langle \mathbf{q}^{h}_{i},\bar{\mathbf{k}}_{b}\right\rangle\right),
\qquad p_b+r-1\le i,
```

模型卡给出的 $K=2048$、$r=4$ 对应最多选择 $\lceil K/r\rceil=512$ 个完整 block。选中块展开为原始 token 位置后，核心注意力在这些 token 上计算；当前位置所在的未完成尾块中、因果可见的 token 会另外保留。按报告的描述，展开后的选中块按 $K$ 截断，尾部可见 token 再加入最终集合，因此不要把 $K$ 误说成任意输入下最终集合大小的硬上限。

走一个小轨迹：设 $r=4$，位置从 0 开始编号，当前 query 在 $i=9$。位置 0–3 与 4–7 已是完整块，可以评分；8–11 还没完成，不能让 10、11 泄漏进当前计算，但已可见的 8、9 会作为尾部 token 保留。若 $K=8$，Indexer 最多选两个完整块；这两个块展开后最多给出八个历史 token，尾部的 8、9 另行进入候选。这个例子说明了“块级选择”与“因果可见”如何共同确定候选，并没有规定模型必须选中哪个完整块。

### 83.3.4 core attention 在稀疏候选上完成内容读取

完成块选择和尾部合并后，QSA 将被选中的 token 索引展开为稀疏 mask，再在可见位置上执行核心 attention。也就是说，压缩 key 只供 indexer 估计重要性；它不替代核心 attention 的 K/V 内容。若某个块内只有一个 token 与 query 高度相关，平均压缩可能稀释该局部信号，top-k 就有漏掉整块的风险。提高压缩率能减少 indexer 工作，但块变大后候选粒度更粗；精度与开销需一起测量。

因此一个完整的 QSA 路径要能回答三个问题：哪些块有资格打分，哪些块被选中，以及选中的原 token 如何进入真正的 attention。只报告 top-k 数量而不说明块展开、尾部处理和核心读取，无法复现实际可见上下文。

## 83.4 QSA 的训练与评估：把索引器和主干一起适配稀疏路径

训练好的 dense attention 并不会因为加上稀疏 mask 就自然学会在小候选集上运行。若 indexer 选漏重要位置，核心 attention 看不到这些位置；若主干从未接受稀疏上下文训练，其表示也可能依赖原有的稠密读取。Qwen 报告因此先用 dense teacher 教 indexer 近似历史重要性，再在稀疏路径中联合训练主干与 indexer。训练损失、长上下文任务分数和 kernel 时间回答的是不同问题，不能混成一个“QSA 更好”的总指标。

### 83.4.1 dense teacher 用 block 级重要性监督 indexer

报告先把 teacher 各 attention head 的 softmax 权重相加，再对每个 query 做 $L_1$ 归一化，得到 token 级重要性分布。为变成 block 级监督，它对每个 block 内的 token 概率取最大值并重新归一化。使用 max 而非平均，意图是避免某个尖锐但关键的 token 被 block 内其他低权重位置冲淡；随后用 KL loss 让 indexer 的 block 分数分布接近 teacher。

warm-up 仅训练 indexer，作者报告的设置为 1,000 steps、每步 8 条 256K-token 序列，约 2B tokens。它是该模型继续预训练阶段的初始化方案，不是稀疏注意力通用训练配方（见[技术报告 v1 的 QSA 训练细节](https://arxiv.org/html/2608.30320v1)）。

### 83.4.2 sparse training 让主干适应候选上下文

Indexer 经过 dense distillation 后，模型切换到 top-k block 展开的 sparse attention，并联合训练 backbone 与 indexer。此时主干不再总能读取完整历史，必须适应候选集合和 indexer 的错误模式。作者报告的 sparse CPT 设置为 8,000 steps、每步 96 条 256K-token 序列，约 200B tokens；报告还称 sparse 与 dense loss 曲线的差距约在 $10^{-4}$ 量级（[技术报告 v1 §2.1.2](https://arxiv.org/html/2608.30320v1#S2.SS1.SSS2)）。

这个 loss 差距是报告特定数据、模型、阶段和训练条件下的观察。它不能保证新任务、新长度或新实现上都不损失质量。理解 QSA 的训练逻辑时，应把“teacher 给 indexer 提供起点”和“sparse 联训让主干适应”看作两个作用不同的阶段（见[技术报告 v1 的 QSA 训练细节](https://arxiv.org/html/2608.30320v1)）。

### 83.4.3 长上下文质量与 kernel 速度分开解释

报告中的 QSA/RULER 与 indexer 头数消融使用 35B-A3B 等研究配置，不能直接当成最终 Flash-Next 单模块的独立因果结果。另一个 1M-context 比较报告了相对 paged GQA 的 7.6× prefill 与 4.9× decode attention-module speedup：prefill 使用 16K chunk、batch 1；decode 使用 batch 4，并包含三个 MTP 预测步；计时覆盖 indexer 和 sparse core attention 的 attention 模块。

这组数字不是端到端请求延迟，也不自动包含模型其他层、MoE 通信、N-gram lookup、调度与网络开销。评价稀疏注意力还需要同时报告候选召回、任务质量、indexer 开销和核心 attention 时间；否则局部 kernel 更快仍不能回答最终质量成本是否合算（见[技术报告 v1 的 QSA 效率分析](https://arxiv.org/html/2608.30320v1)）。

## 83.5 Gated Residual：四条分支上的门控读取与写回

普通残差流让每层都从一条累加路径读取，再把新输出加回同一条路径。Gated Residual（GR）将每个 token 的 residual state 拓宽为四条分支：每个 block 根据当前状态，逐通道选择读哪些分支；block 输出再以每分支一个标量写回。读与写的分辨率不同，是 GR 的关键设计。它不保留 HC/mHC 的分支混合矩阵 $H_{\mathrm{res}}$，因此既改变深度方向的信息路径，也减少了 widened residual 上额外的混合操作。

### 83.5.1 从单流残差到四分支状态

对同一个 token，四条分支是四条并行的残差累积轨迹。每个分支仍包含模型宽度的向量，但不同 block 的输出可以用不同强度写到各条轨迹；后续 block 可再选择是否读取它们。四分支扩大的是 residual 路径的表示容量，不是复制四套完整 Transformer，也不表示每条分支都各自运行 attention 和 MoE。

这会增加 activation 状态及其读写字节，所以“分支更多”不是免费的宽度扩展。GR 的门控需要让这份额外容量发挥作用，同时控制残差幅度和跨层信息流。

### 83.5.2 read gate：逐分支、逐通道形成 block 输入

进入 block 时，每条分支先单独 RMSNorm，并带有该分支自己的缩放参数。低秩 gate 网络读取所有归一化分支，为每个分支的每个 hidden channel 产生一个 sigmoid 权重。每条分支按自己的 gate 逐元素缩放，再对分支求均值，形成该 block 的输入。报告中的 $\mathbf{W}_d$ 与 $\mathbf{W}_u$ 分别承担低秩降维和升维；公式中 $n_r=4$ 是分支数：

```math
\widehat{\mathbf{R}}_c=\mathrm{RMSNorm}(\mathbf{R}_c;\boldsymbol{\gamma}_c),\qquad
\mathbf{G}=\mathrm{unvec}\!\left(\sigma\!\left(\mathbf{W}_u\,\mathrm{SiLU}\!\left(\frac{1}{n_r}\mathbf{W}_d\,\mathrm{vec}(\widehat{\mathbf{R}})\right)\right)\right),\\
\mathbf{x}=\frac{1}{n_r}\sum_{c=1}^{n_r}\mathbf{G}_c\odot\widehat{\mathbf{R}}_c.
```

核心区别是 gate 可随 token 表示变化，并且细到 channel：同一时刻，某个分支可以对一个通道贡献较多、对另一通道贡献较少。它不是“挑一个最重要分支”的离散路由，也不是每个 batch 固定使用同一组分支系数（公式见[技术报告 v1 的 GR 设计](https://arxiv.org/html/2608.30320v1)）。

### 83.5.3 write gate 与移除 $H_{\mathrm{res}}$ 的作用

block 计算输出 $\mathbf{y}$ 后，GR 为每个分支预测一个输入相关标量，再把同一个 block 输出按不同强度写入四条状态。报告形式是 $2\sigma(\cdot)$，因此写入系数落在 0 与 2 之间；它与 read gate 的逐通道 sigmoid 权重不能混为一谈：

```math
\mathbf{s}=2\sigma\!\left(\frac{1}{n_r}\mathbf{W}_w\,\mathrm{vec}(\widehat{\mathbf{R}})\right),\qquad
\mathbf{R}'_c=\mathbf{R}_c+s_c\mathbf{y}.
```

为看清两种门控，可做一个教学化小算例：假设四条分支归一化后分别为 $[1,0]$、$[0,1]$、$[-1,0]$、$[0,-1]$。为便于手算，把 sigmoid gate 取成示意性近似值：第一个 hidden channel 的 read gate 依次为 $1,0,0,0$，第二个 channel 依次为 $0,1,1,0$。均值后的 block 输入是 $[0.25,0.25]$。再假设 block 输出为 $[2,1]$，四个写 gate 为 $[0.2,1.0,1.5,0.4]$，四条分支将分别加上 $[0.4,0.2]$、$[2,1]$、$[3,1.5]$、$[0.8,0.4]$。这些数值仅展示“read 按分支和通道选择、write 按分支缩放同一输出”的教学关系，不是报告参数或实测 gate 值（公式与设计消融见[技术报告 v1 的 GR 章节](https://arxiv.org/html/2608.30320v1)）。

GR 不再对旧分支状态施加 $H_{\mathrm{res}}$ 进行跨分支矩阵混合。移除它可以避免每个 block 为该矩阵操作额外搬运 widened residual 状态；报告的设计消融也发现，在 read/write 已足够灵活后加入 $H_{\mathrm{res}}$ 没有明显收益。GR 仍通过读所有分支、再把新输出写回各分支实现跨层信息流，不能把“没有 mixing matrix”误解成“分支之间完全隔绝”。

### 83.5.4 分支利用证据、效率与替代设计边界

在作者的 20-layer probe 中，GR 的额外容量被用于特定跨层路径：五个 checkpoint 都观察到一条分支更常保留较远层的信息，典型跳层约 10.9 层；其他三条更偏局部，典型跳层约 3.4–3.9 层。分支在初始化时可交换，因此“哪一编号分支负责长程”并不固定。这是作者对指定训练模型的路径分析，不是四分支必然形成同一角色的定律，细节见[技术报告 v1 的 residual 路径分析](https://arxiv.org/html/2608.30320v1)。

报告还发现，只读取 gate 最大的两个分支时，pretraining 指标变化较小，但 post-training 质量明显退化，因此没有采用该稀疏读法。FP8 residual storage 在作者设置下把 residual 状态搬运字节约减半，几乎不损失质量；融合 read/write kernel 也是其实现观察。它们都不意味着任意硬件或服务后端可以得到相同加速（见[技术报告 v1 的 GR 消融与效率分析](https://arxiv.org/html/2608.30320v1)）。

与相邻设计比较时，AttnRes 主要在深度方向选择历史 sublayer 输出；mHC 约束多分支之间的流动矩阵；GR 把表达能力集中到按通道的动态读取和按分支的标量写回。三者改变的信息路径不同，实验收益需分别回到各自报告判断。

## 83.6 N-gram Embedding：把局部 token 串变成条件查表

普通 token embedding 只由当前 token ID 寻址；N-gram embedding 还把当前 token 周围的短局部序列作为地址，让模型能从训练得到的表中查出条件向量。查出的内容经 contextual gate 注入指定层的 residual 表示。它扩展的是可寻址参数容量，不是外部文档检索，也不是随上下文增长的 attention cache。

### 83.6.1 从 token 后缀构造 bigram/trigram 地址

假设分词后某处连续三个 token ID 对应“缓存”“失效”“重算”。在处理第三个 token 时，局部查表可使用以当前位置结尾的二元或三元 token 序列作为键；多头 hashing 把这些离散键映射到有限 embedding slots，再从表中取回向量。不同 n-gram 可能哈希到同一个 slot，故 slot 是可学习的压缩地址，不是无碰撞的完整词组词典。

固定配置报告 n-gram size 为 3、约 20M slots，并将注入点列为第 2 层。作者使用 multi-head hashing 和 contextual gating，让查出的向量按当前上下文参与 residual 更新。具体 hash 和 gate 参数属于模型实现细节，不应从 N-Grammer、Engram 或其他局部记忆方案直接推定（见[固定 revision 配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json)与[技术报告 v1](https://arxiv.org/html/2608.30320v1)）。

### 83.6.2 条件记忆表、主干计算与 host-memory prefetch

这张表是在训练中学到的模型参数，地址来自当前 token 局部上下文。它与其他三种机制的对象不同：

| 机制 | 被保存或寻址的对象 | 读取方式 |
| --- | --- | --- |
| N-gram embedding | 训练所得的局部 token 序列向量 | 按当前后缀确定性 hash 查表，经门控注入主干 |
| RAG | 外部文档或知识片段 | 请求时按检索条件查询外部索引 |
| KV cache | 当前序列各层已计算的 key/value | 生成时按历史位置复用 |

模型卡列出的约 51B table parameters 若以 BF16 全量存储，粗略容量为 $51\times10^9\times2$ bytes，约 102 GB（十进制），即约 95 GiB；这是按参数量和 dtype 推得的原始数据量，不包含索引、分片、冗余和运行时缓冲，也不代表作者实际常驻方式。报告描述确定性寻址和 host-memory asynchronous prefetch，让容量与主干计算设备分开放置，并尝试将数据移动与前层计算重叠。这样可减少 accelerator 上需要驻留的表数据，但不能消除随机访问延迟和主机互连带宽成本（见[技术报告 v1 的 N-gram 设计与实现](https://arxiv.org/html/2608.30320v1)）。

### 83.6.3 表规模、插入层与质量指标不必同向

报告分别考察插入层位置、固定总参数预算和额外扩表。在固定预算实验中，增加 N-gram 表会相应减少 MoE expert 参数；loss 对表规模并非单调变化，多个下游指标也没有相对 MoE-only baseline 的一致增益。在额外参数实验中，词表从较小规模扩大时训练 loss 持续下降，但多数下游指标会饱和或波动，部分中文指标则随表规模提升。两种实验回答的问题不同，不能把后一种结果概括成“表越大模型就全面越强”（见[技术报告 v1 表 7–9](https://arxiv.org/html/2608.30320v1)）。

这个差异能帮助读者区分拟合能力和任务能力：查表容量增加可以更好地记住局部 token 组合，从而降低训练目标；若基准任务需要的能力不由这些局部模式主导，下游收益便不会按相同比例增长。成本判断还要把表参数量、每 token 查表频次、host-device 传输和下游任务价值放在一起，而不能只看预训练 loss。

## 83.7 Muon 与 AdamW：按参数几何拆分优化职责

Muon 不是把权重矩阵“变成正交矩阵”的约束，而是对 momentum 更新方向做近似正交化，再把所得方向用于更新参数。它针对二维线性映射权重；标量、向量、embedding 和输出层未必适合相同变换。Qwen 报告因此按参数语义把 Muon 与 AdamW/Adam 分工，并在正交化前拆开物理上融合、语义上独立的矩阵。

### 83.7.1 momentum 更新的近似正交化

先看一个理想化矩阵。若 momentum 更新 $M$ 的奇异值分解为 $M=U\Sigma V^\top$，其大部分幅度可能集中在少数奇异方向。理想的极分解方向 $UV^\top$ 保留左右奇异向量，却把奇异值尺度压平。Muon 用 Newton–Schulz 迭代近似这一步，使更新方向不完全被最大奇异值支配；近似发生在更新上，不是让模型权重本身始终正交。这个直觉可参看 [Muon 作者对更新正交化的解释](https://kellerjordan.github.io/posts/muon/)，具体算法版本和迭代策略以 Qwen 报告为准。

Qwen 报告对 Nesterov momentum 使用 $\mu=0.95$，以 Polar Express 的逐步系数做 Newton–Schulz 迭代，共 8 步，并按矩阵形状使用 $\gamma(A,B)=0.2\sqrt{\max(A,B)}$ 的更新缩放。可把报告实现的主要关系简记为（见[技术报告 v1 的优化器设置](https://arxiv.org/html/2608.30320v1)）：

```math
\widetilde{\mathbf{M}}_{t}=\mathrm{NS}_{8}\!\left(\frac{\mathbf{M}_{t}}{\lVert\mathbf{M}_{t}\rVert_{F}+10^{-14}}\right),\\
\mathbf{W}_{t+1}=\mathbf{W}_{t}-\eta\,\gamma(A,B)\,\widetilde{\mathbf{M}}_{t},
\qquad \mathbf{M}_{t}\in\mathbb{R}^{A\times B}.
```

这里 $\mathrm{NS}_8$ 表示报告采用的八步近似正交化流程，输入是做 Frobenius 归一化后的 Nesterov momentum，数值稳定项为 $10^{-14}$。它会改变线性层矩阵更新的奇异方向相对尺度；不能据此断言训练更快、梯度更准确或任意矩阵都获得无条件收益。作者报告把缩放系数与矩阵形状、迭代数作为训练方案的一部分。

### 83.7.2 参数分组与 fused matrix 拆分

报告把 attention 的 Q/K/V/O 投影、GDN 的输入与输出投影、MoE routed/shared expert 的 fc1/fc2，以及 N-gram 的 key/value 投影交给 Muon。输入 embedding、输出 head、MoE router 和 GR 的两个低秩投影用 AdamW；N-gram embedding table 使用关闭 weight decay 的 Adam。router 的早期波动、低秩矩阵的细长形状和 embedding/table 的参数角色，是报告采用不同优化器的背景，不能把这个分组提升为所有模型的通则（见[技术报告 v1 的优化器分组](https://arxiv.org/html/2608.30320v1)）。

Megatron 风格实现可能把 QKV、SwiGLU fc1 或 GDN 输入投影存成一个 fused matrix；但其中可能拼接了不同 head 或独立 gate/up 算子。若对拼接后的整体矩阵直接正交化，就会跨语义子矩阵混合奇异方向，而且用于更新缩放的矩阵形状也不再对应真实线性映射。报告在正交化前按 head 或 gate/up 等语义拆分，再分别处理并恢复原有布局。Muon 的多次矩阵运算和许多较小的分块更新也带来训练系统调度成本；CUDA graph 等属于报告的优化器实现，不是 Muon 数学定义。

### 83.7.3 联合 scaling law 与训练稳定性证据

优化器与架构不是互相独立的旋钮。Qwen 报告称，采用新架构和 Muon 后重新拟合 scaling hyperparameters，得到更大的近优 learning rate 与 batch size；作者还在提高到最优学习率数倍的 stress test 中观察训练稳定性，并报告最终训练阶段平稳。某个单变量对照能帮助隔离 GR gate 的稳定作用，但整体方案同时变更了架构、优化器与训练配置，不能把全部收益归给 Muon 或 GR 中的一个。

在报告的一组单变量对照中，作者固定 28-layer 模型、AdamW、结构和数据顺序，只切换 GatedNorm gate，并在最优学习率 3 倍处测量；开启 gate 后 loss spike 从每 10,000 步 32 次降到 3.2 次，越过 gradient-norm clipping threshold 的次数从 256 降到 20。这个对照支持 gate 在该压力测试中的稳定性贡献，不代表完整 GR、Muon 或生产模型的独立因果收益。报告中的代理规模、token budget、训练顺序、学习率倍率和 spike 判据都是结论的组成部分。它们支持的是作者所测模型和 recipe 下的判断。迁移到另一组模型时，应重新对齐数据、token budget、batch、学习率、优化器分组和训练系统，再比较 loss、下游基准、更新成本与梯度稳定性；不能把“报告里不需要 batch-size warmup”改写成 Muon 普遍不需要 warmup。条件见[技术报告 v1 的 stability 实验](https://arxiv.org/html/2608.30320v1)。

## 83.8 把组件放回一张模型账本：结构、状态与模型级证据

四项设计放在同一模型中，但改变的是不同资源和信息路径：GDN 表示压缩前缀的递归状态；QSA 限定周期性显式注意力读取哪些历史 token；GR 扩宽深度方向的 residual activation；N-gram 增加局部条件查表参数；MoE 按 token 选择部分专家参与计算；Muon 则改变训练时二维矩阵的更新方向。只有拆开这些账目，才不会把参数规模、激活参数、缓存和速度混成同一个“轻量”指标。

### 83.8.1 48 层结构里 attention 与 MoE 如何拼接

固定配置可整理为 12 组、每组四层：三层 GDN 后接一层 QSA，共 36 个 GDN token mixer 和 12 个 QSA 槽。模型卡列出 512 个 experts，每 token 选择 10 个 routed experts，并加一个 shared expert；MoE 位于 token mixer 之后。GR 为每个子层提供四分支 residual 读写，N-gram 表只在指定层注入（见[固定 revision 模型卡与配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md)）。

这几种“稀疏”不可合并成一个概念：QSA 稀疏选择历史 token，MoE 稀疏选择前馈专家，N-gram 是稀疏地址查表。它们作用于不同轴、保存不同对象，带来不同的质量风险与系统成本。

### 83.8.2 递归状态、稀疏历史读取、embedding 表与 residual 分支

| 组件 | 主要表示 | 主要节省或增加项 | 不能代替什么 |
| --- | --- | --- | --- |
| GDN | 每 head 固定形状递归状态 | 减少为每层保留完整历史 token 的需要 | 不能保证逐 token 无损回读历史 |
| QSA | indexer 分数、所选 token 与显式 attention K/V | 限制周期性 full-attention 槽的历史读取范围 | 不是无 indexer 开销的固定状态 |
| GR | 四路 residual activation | 增加深度方向的可选择信息路径 | 不等于四份独立模型或四倍参数 |
| N-gram | 训练得到的局部上下文 embedding 表 | 增加可寻址参数容量，lookup 算术量相对稀疏 | 不是 RAG，也不是 KV cache |
| MoE | 专家参数与路由结果 | 增大总容量而仅选部分专家计算 | 不等于 QSA 的 token 选择 |

因此，6B 每 token 激活参数不能单独代表部署成本：还要分别问权重怎样驻留和分片、QSA 如何访问历史、GDN 状态占多少、GR 搬运多少分支、N-gram 表的数据从哪里来，以及 MoE 路由是否需要跨设备通信。理论复杂度和参数计数只帮助列出成本来源，无法替代指定硬件与负载上的实测。

### 83.8.3 MTP 与 QSA index reuse 的窄边界

模型卡另列 MTP 辅助模块，技术报告说明其多步预测可在后续 speculative steps 重用 QSA 的 top-k indices，并报告特定四步推测解码设置下的平均接受长度几乎不变。这说明候选索引可以成为预测头之间共享的架构接口。它不等于已经说明完整的 speculative sampling、拒绝回退或线上推理策略；这些职责属于推理与部署内容，本章只保留索引复用这一窄连接（见[技术报告 v1 的 MTP/QSA 实验](https://arxiv.org/html/2608.30320v1)）。

### 83.8.4 Flash-Next 与 Qwen3.5 的模型级比较不能拆成单模块因果

技术报告摘要称，在 14 项预训练基准中，Flash-Next 有 8 项领先于 Qwen3.5-397B-A17B 前代模型，其余差距不超过 2.6 points；报告还比较了约三分之一 active parameters、三分之一 training tokens 和约九分之一 training FLOPs。它们是作者对整套模型与训练方案的报告。QSA、GR、N-gram、Muon、数据规模和训练超参数一起变化，所以整模型比较不能证明其中任何一项单独造成了质量或成本收益；数字只适用于报告所列模型、任务和训练口径（见[技术报告 v1 摘要与表 11](https://arxiv.org/html/2608.30320v1)）。

## 83.9 面试中的架构追问：从机制推出验证设计

面试中，能复述组件名称还不够；应把架构主张翻译成可以区分机制、质量和代价的实验。如果有人说“QSA 快而且不损质量”或“N-gram 表越大越好”，追问要先定位具体改动，再固定其他变量，分别测量候选质量、任务结果与资源消耗。

### 83.9.1 如何验证 QSA 候选选择既快又没有丢失关键信息

先测 indexer 选择是否覆盖任务所需的历史证据，例如 block recall、关键 token recall 和尾块边界行为；再固定模型、数据和训练路径，对齐长上下文任务的质量；最后分别测 indexer、sparse core attention 和整个模型请求的 prefill/decode 时间。要记录 context length、batch、chunking、MTP 设置、硬件和 paged-attention baseline。只拿 attention-module speedup 不能推导端到端延迟，只拿一个任务分数也不能说明索引开销值得。

### 83.9.2 为什么 N-gram loss 改善不能决定表预算

至少设计两组实验：一组固定总参数预算，扩表时同步调整 MoE 参数；另一组保持 MoE 预算不变、增加 N-gram 参数。分别报告训练 loss、多个下游任务、表容量、lookup 带宽和目标硬件上的存储成本。两组实验的因果问题不同；如果 loss 持续改善而任务收益饱和，应根据目标任务的边际收益与数据搬运成本选择表预算，而不是把 loss 当作总体能力的替代指标。

一组固定总参数预算，扩 N-gram 表时缩小 MoE 专家；另一组固定 MoE 预算只加表。比较 loss、参数/显存、命中率、访问开销和长程/泛化效果，才能判断收益来自表容量还是总容量，并决定表预算。

### 83.9.3 如何隔离 GR、QSA 与 Muon 的因果贡献

设计 matched ablations，共享 tokenizer、数据顺序、模型规模、token budget、训练 schedule 和评估 harness，再单独切换一个组件；如组件之间可能交互，再补交互项实验。对 GR 记录激活幅度、梯度稳定性与 post-training quality；对 QSA 记录 recall、长上下文任务分数和模块时间；对 Muon 记录训练 loss、稳定性与 optimizer step 成本。Flash-Next 的整模结果只能形成候选解释，不能替代这些控制变量证据。

## 83.10 来源、版本与本章结论边界

本章的 Qwen 专属事实应回到作者报告和固定 checkpoint 资料；关联方法只负责解释一般机制或提供比较入口。报告数字属于发布方的实验，不是本地运行或独立复现；模型卡和配置支持公开规格，不披露全部训练实现。研究与版本变化时应重新核对对象、来源和实验条件。

### 83.10.1 Qwen 技术报告和开放权重固定 revision

主架构、QSA 训练、GR、N-gram、Muon 和报告实验以 [Qwen Team 技术报告 v1](https://arxiv.org/html/2608.30320v1) 为准。模型卡、层类型、参数分项、indexer budget 和 N-gram 配置以 [固定 revision README](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md) 与[对应 config](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json) 为准。若报告描述训练阶段而模型卡描述最终权重，应保留各自的时间点，不把它们强行压成一张静态结构表。

### 83.10.2 related work 与 teaching sources 的边界

第 62 章的 Gated DeltaNet 负责通用递归机制；[Muon 作者说明](https://kellerjordan.github.io/posts/muon/)帮助理解矩阵更新的近似正交化；[N-Grammer](https://arxiv.org/abs/2207.06366) 与 [Engram](https://arxiv.org/abs/2601.07372) 提供局部 token 序列寻址记忆的相关背景；[Stanford CS336 Spring 2026](https://cs336.stanford.edu/)及其 attention alternatives/MoE 课程材料可用于对照讲解顺序。这些来源不能替代 Qwen 报告对该模型的定义、配置与实验核验。

## 本章面试题

**Q1：Qwen3.8-Flash-Next checkpoint 与托管 Qwen3.8-Flash 的身份边界是什么？**
回答要点：模型卡把 Flash-Next 描述为可下载 checkpoint，Qwen3.8-Flash 是托管/基于它的版本（带服务/模板/可能后训练）；仍管 checkpoint 的结构字段不代表托管 API 全部实现/配置，需分别锁定版本。

**Q2：GDN 与周期性显式检索怎样分工？**
回答要点：GDN（Gated DeltaNet 类）用递归状态高效处理历史；周期性显式检索/全局 attention 层按需访问历史 token，补足精确检索。混合比例/位置决定质量/成本，属模型配置。

**Q3：QSA 先筛选上下文 micro-block 再稀疏 attention 是什么？**
回答要点：QSA 把上下文分块，用 indexer/query 打分选择少量相关 micro-block，再只在选中块内做稀疏 attention；降低主 attention 读取，但索引器需训练/推理成本与候选遗漏风险。

**Q4：QSA 的训练与评估为什么要一起适配索引器？**
回答要点：索引器/稀疏路径若只推理时引入、训练未对齐，主模型可能不会使用被选块或分布不匹配；需要联合训练/稀疏适配（如 warmup、稀疏训练）并测召回/质量/延迟。

**Q5：Gated Residual 的四条分支门控读取与写回是什么？**
回答要点：在残差/block 中引入多条分支/门控路径（如 attention、FFN、卷积/状态等），每 token 生成 gate 控制读取与写回幅度；具体分支数和公式按配置。它改变信息路由/融合，不等于增加可见窗口。

**Q6：N-gram Embedding 把局部 token 串变成条件查表是什么？**
回答要点：把最近 n-gram/hash 映射到学习嵌入，与 token 表示结合，提供局部短语模式/记忆条件；参数表可能大、哈希冲突/覆盖和训练效率需管理，效果按任务验证。

**Q7：N-gram loss 改善为什么不能直接决定表预算？**
回答要点：表大小/哈希/hash 冲突/训练 token/参数预算共同影响；增大表可能改善 loss 但增加显存/稀疏访问/过拟合。要固定总参数或 MoE 预算做对照，测质量和系统成本。

**Q8：Muon 与 AdamW 怎样按参数几何拆分优化职责？**
回答要点：Muon 对矩阵参数使用正交化/谱范数更新，AdamW 用于其他参数（如 embedding/norm/1D）；拆分按参数形状/几何。学习率/权重衰减/正交化实现与混合比例需调参，不能默认更优。

**Q9：组件放回模型账本后应分别看什么？**
回答要点：GDN 状态、周期全局层 KV、QSA 索引器/micro-block 计算、N-gram 表、Gated Residual 参数、Muon 优化器状态；按显存/FLOPs/延迟/通信/训练稳定分别估算与实测。

**Q10：怎样判断 Qwen3.8-Flash-Next 哪些结论成立？**
回答要点：固定 checkpoint/配置，核对结构字段、训练数据/token、后训练和评测协议；公开报告质量/效率绑定这些条件。对未披露的训练/内核/模型细节保留未知，不能由名称推断。
