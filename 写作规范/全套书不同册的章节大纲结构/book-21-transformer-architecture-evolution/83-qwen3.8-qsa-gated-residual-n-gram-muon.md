# 第 83 章：Qwen3.8-Flash-Next：QSA、Gated Residual、N-gram Embedding 与 Muon 章节大纲

## 本章中心思想

本章围绕该章中心问题展开，具体小节与知识范围见下。

## 小节中心思想与知识范围

## 83.1 模型身份：一次架构预览，不等于整个 Qwen3.8 家族

中心思想：开始讨论架构前，先固定对象：Qwen3.8-Flash-Next 是一个开放权重、多模态、稀疏 MoE checkpoint。官方把它称作 Qwen4 架构的早期预览；同一发布页还区分基于 Flash-Next、带有额外生产特性的托管版 Qwen3.8-Flash。

### 83.1.1 Flash-Next checkpoint 与托管模型的身份边界

中心思想：模型卡将 Flash-Next 描述为可下载的 checkpoint，并将 Qwen3.8-Flash 描述为基于它、带额外生产特性的托管版本。托管产品的默认上下文、工具能力、请求参数或线上延迟，不能反向证明 checkpoint 内部的架构；其他 Qwen3.8 型号的结构也不能仅凭家族名称迁移到 Flash-Next。

### 83.1.2 主干、N-gram 表、MTP 与激活参数分别计账

中心思想：固定模型卡列出约 125B 主模型参数、每 token 约 6B 激活参数、额外约 51B N-gram embedding 参数和约 4B MTP 参数。把后三项与主干相加可得到一个约 180B 的权重规模账目，但这只是把卡片列出的参数项相加，不能替代统一口径的驻留内存统计。

### 83.1.3 静态层布局与 QSA 训练阶段转换

中心思想：模型卡给出的最终布局是每四层三层 GDN/linear-attention 加一层 QSA，共 48 层；每个 token-mixing 子层后接 MoE。技术报告补充了训练过程：初始混合结构中的全注意力槽，在继续预训练阶段被 QSA 替换。

## 83.2 GDN 与周期性显式检索：混合 token mixing 的分工

中心思想：GDN 和显式注意力回答的是两个不同问题：前者把已经读过的前缀压入固定大小、随 token 更新的递归状态；后者保留对特定历史位置的直接内容寻址。固定状态能降低序列增长带来的状态负担，却不保证能无损找回任意早期 token。

### 83.2.1 GDN 将历史压入可更新的固定状态

中心思想：可以把单个 head 的 GDN 状态看作一张小型关联表：key 指向一个方向，value 是沿该方向保存的信息。每步先按内容衰减旧状态，再检查当前 key 从旧状态读出的 value 与实际 value 相差多少，最后沿当前 key 的方向写入这份误差。

### 83.2.2 周期性 full attention 保留对原始位置的读取

中心思想：每组四层中的注意力槽提供显式的全局 token 读取，其他三层用递归状态传递前缀信息。若一个 query 后来需要根据早期某个确切片段作判断，显式注意力可以直接比较 query 与该位置的 key；GDN 则必须依靠此前压入状态的信息。

### 83.2.3 从 Qwen3.5 的 Gated Attention 路线过渡到 QSA

中心思想：Qwen3.5 的混合结构可作为短背景：它在 GDN 之外周期性保留带门控的显式注意力（见Qwen3.5-397B-A17B 固定模型卡）。Flash-Next 的主要变化，是把这条显式路径改造成 QSA：不再让每个 query 都对所有历史 token 做完整注意力，而先筛选历史 micro-block，再让核心注意力读取选中的原始 token。

## 83.3 QSA：先筛选上下文 micro-block，再执行稀疏 attention

中心思想：QSA 分为 indexer 和 sparse core attention 两段。Indexer 对压缩后的 key block 估计相关性，决定哪些历史位置进入候选集合；core attention 再用实际 query、key、value 在这些位置上执行注意力计算。

### 83.3.1 MQA indexer 将 key 压缩为 micro-block 表示

中心思想：固定配置给出四个 indexer query heads、一个共享 key head、每个 head 128 维，压缩率为 $r=4$。因此连续四个 token 的 key 先平均成一个 block 表示，之后再做 RMSNorm；query 保持逐 token 粒度。

### 83.3.2 先池化再加 RoPE：保持位置相位的含义

中心思想：同一 block 中的 token 位于不同位置，RoPE 会为它们施加不同旋转相位。如果先逐 token 旋转、再平均，平均结果会同时混入内容差异和相位抵消。

### 83.3.3 block-causal scoring、top-k 选择与尾部 token

中心思想：对 query 位置 $i$，Indexer 只为因果上已经完整可见的 key block 打分；按报告的条件，block 最后一个位置不大于 $i$ 即可入选，所以 query 恰好落在 block 末尾时，该完整 block 也可评分。

### 83.3.4 core attention 在稀疏候选上完成内容读取

中心思想：完成块选择和尾部合并后，QSA 将被选中的 token 索引展开为稀疏 mask，再在可见位置上执行核心 attention。也就是说，压缩 key 只供 indexer 估计重要性；它不替代核心 attention 的 K/V 内容。

## 83.4 QSA 的训练与评估：把索引器和主干一起适配稀疏路径

中心思想：训练好的 dense attention 并不会因为加上稀疏 mask 就自然学会在小候选集上运行。若 indexer 选漏重要位置，核心 attention 看不到这些位置；若主干从未接受稀疏上下文训练，其表示也可能依赖原有的稠密读取。

### 83.4.1 dense teacher 用 block 级重要性监督 indexer

中心思想：报告先把 teacher 各 attention head 的 softmax 权重相加，再对每个 query 做 $L_1$ 归一化，得到 token 级重要性分布。

### 83.4.2 sparse training 让主干适应候选上下文

中心思想：Indexer 经过 dense distillation 后，模型切换到 top-k block 展开的 sparse attention，并联合训练 backbone 与 indexer。

### 83.4.3 长上下文质量与 kernel 速度分开解释

中心思想：报告中的 QSA/RULER 与 indexer 头数消融使用 35B-A3B 等研究配置，不能直接当成最终 Flash-Next 单模块的独立因果结果。另一个 1M-context 比较报告了相对 paged GQA 的 7.6× prefill 与 4.9× decode attention-module speedup：prefill 使用 16K chunk、batch…

## 83.5 Gated Residual：四条分支上的门控读取与写回

中心思想：普通残差流让每层都从一条累加路径读取，再把新输出加回同一条路径。Gated Residual（GR）将每个 token 的 residual state 拓宽为四条分支：每个 block 根据当前状态，逐通道选择读哪些分支；block 输出再以每分支一个标量写回。

### 83.5.1 从单流残差到四分支状态

中心思想：对同一个 token，四条分支是四条并行的残差累积轨迹。每个分支仍包含模型宽度的向量，但不同 block 的输出可以用不同强度写到各条轨迹；后续 block 可再选择是否读取它们。

### 83.5.2 read gate：逐分支、逐通道形成 block 输入

中心思想：进入 block 时，每条分支先单独 RMSNorm，并带有该分支自己的缩放参数。低秩 gate 网络读取所有归一化分支，为每个分支的每个 hidden channel 产生一个 sigmoid 权重。

### 83.5.3 write gate 与移除 $H_{\mathrm{res}}$ 的作用

中心思想：block 计算输出 $\mathbf{y}$ 后，GR 为每个分支预测一个输入相关标量，再把同一个 block 输出按不同强度写入四条状态。报告形式是 $2\sigma(\cdot)$，因此写入系数落在 0 与 2 之间；它与 read gate 的逐通道 sigmoid 权重不能混为一谈：

### 83.5.4 分支利用证据、效率与替代设计边界

中心思想：在作者的 20-layer probe 中，GR 的额外容量被用于特定跨层路径：五个 checkpoint 都观察到一条分支更常保留较远层的信息，典型跳层约 10.9 层；其他三条更偏局部，典型跳层约 3.4–3.9 层。

## 83.6 N-gram Embedding：把局部 token 串变成条件查表

中心思想：普通 token embedding 只由当前 token ID 寻址；N-gram embedding 还把当前 token 周围的短局部序列作为地址，让模型能从训练得到的表中查出条件向量。

### 83.6.1 从 token 后缀构造 bigram/trigram 地址

中心思想：假设分词后某处连续三个 token ID 对应“缓存”“失效”“重算”。在处理第三个 token 时，局部查表可使用以当前位置结尾的二元或三元 token 序列作为键；多头 hashing 把这些离散键映射到有限 embedding slots，再从表中取回向量。

### 83.6.2 条件记忆表、主干计算与 host-memory prefetch

中心思想：这张表是在训练中学到的模型参数，地址来自当前 token 局部上下文。它与其他三种机制的对象不同：

### 83.6.3 表规模、插入层与质量指标不必同向

中心思想：报告分别考察插入层位置、固定总参数预算和额外扩表。在固定预算实验中，增加 N-gram 表会相应减少 MoE expert 参数；loss 对表规模并非单调变化，多个下游指标也没有相对 MoE-only baseline 的一致增益。

## 83.7 Muon 与 AdamW：按参数几何拆分优化职责

中心思想：Muon 不是把权重矩阵“变成正交矩阵”的约束，而是对 momentum 更新方向做近似正交化，再把所得方向用于更新参数。它针对二维线性映射权重；标量、向量、embedding 和输出层未必适合相同变换。

### 83.7.1 momentum 更新的近似正交化

中心思想：先看一个理想化矩阵。若 momentum 更新 $M$ 的奇异值分解为 $M=U\Sigma V^\top$，其大部分幅度可能集中在少数奇异方向。理想的极分解方向 $UV^\top$ 保留左右奇异向量，却把奇异值尺度压平。

### 83.7.2 参数分组与 fused matrix 拆分

中心思想：报告把 attention 的 Q/K/V/O 投影、GDN 的输入与输出投影、MoE routed/shared expert 的 fc1/fc2，以及 N-gram 的 key/value 投影交给 Muon。

### 83.7.3 联合 scaling law 与训练稳定性证据

中心思想：优化器与架构不是互相独立的旋钮。Qwen 报告称，采用新架构和 Muon 后重新拟合 scaling hyperparameters，得到更大的近优 learning rate 与 batch size；作者还在提高到最优学习率数倍的 stress test 中观察训练稳定性，并报告最终训练阶段平稳。

## 83.8 把组件放回一张模型账本：结构、状态与模型级证据

中心思想：四项设计放在同一模型中，但改变的是不同资源和信息路径：GDN 表示压缩前缀的递归状态；QSA 限定周期性显式注意力读取哪些历史 token；GR 扩宽深度方向的 residual activation；N-gram 增加局部条件查表参数；MoE 按 token 选择部分专家参与计算；Muon 则改变训练时二维矩阵的更新方向。

### 83.8.1 48 层结构里 attention 与 MoE 如何拼接

中心思想：固定配置可整理为 12 组、每组四层：三层 GDN 后接一层 QSA，共 36 个 GDN token mixer 和 12 个 QSA 槽。模型卡列出 512 个 experts，每 token 选择 10 个 routed experts，并加一个 shared expert；MoE 位于 token mixer 之后。

### 83.8.2 递归状态、稀疏历史读取、embedding 表与 residual 分支

中心思想：因此，6B 每 token 激活参数不能单独代表部署成本：还要分别问权重怎样驻留和分片、QSA 如何访问历史、GDN 状态占多少、GR 搬运多少分支、N-gram 表的数据从哪里来，以及 MoE 路由是否需要跨设备通信。

### 83.8.3 MTP 与 QSA index reuse 的窄边界

中心思想：模型卡另列 MTP 辅助模块，技术报告说明其多步预测可在后续 speculative steps 重用 QSA 的 top-k indices，并报告特定四步推测解码设置下的平均接受长度几乎不变。

### 83.8.4 Flash-Next 与 Qwen3.5 的模型级比较不能拆成单模块因果

中心思想：技术报告摘要称，在 14 项预训练基准中，Flash-Next 有 8 项领先于 Qwen3.5-397B-A17B 前代模型，其余差距不超过 2.6 points；报告还比较了约三分之一 active parameters、三分之一 training tokens 和约九分之一 training FLOPs。

## 83.9 面试中的架构追问：从机制推出验证设计

中心思想：面试中，能复述组件名称还不够；应把架构主张翻译成可以区分机制、质量和代价的实验。如果有人说“QSA 快而且不损质量”或“N-gram 表越大越好”，追问要先定位具体改动，再固定其他变量，分别测量候选质量、任务结果与资源消耗。

### 83.9.1 如何验证 QSA 候选选择既快又没有丢失关键信息

中心思想：先测 indexer 选择是否覆盖任务所需的历史证据，例如 block recall、关键 token recall 和尾块边界行为；再固定模型、数据和训练路径，对齐长上下文任务的质量；最后分别测 indexer、sparse core attention 和整个模型请求的 prefill/decode 时间。

### 83.9.2 为什么 N-gram loss 改善不能决定表预算

中心思想：至少设计两组实验：一组固定总参数预算，扩表时同步调整 MoE 参数；另一组保持 MoE 预算不变、增加 N-gram 参数。分别报告训练 loss、多个下游任务、表容量、lookup 带宽和目标硬件上的存储成本。

### 83.9.3 如何隔离 GR、QSA 与 Muon 的因果贡献

中心思想：设计 matched ablations，共享 tokenizer、数据顺序、模型规模、token budget、训练 schedule 和评估 harness，再单独切换一个组件；如组件之间可能交互，再补交互项实验。

## 83.10 来源、版本与本章结论边界

中心思想：本章的 Qwen 专属事实应回到作者报告和固定 checkpoint 资料；关联方法只负责解释一般机制或提供比较入口。报告数字属于发布方的实验，不是本地运行或独立复现；模型卡和配置支持公开规格，不披露全部训练实现。

### 83.10.1 Qwen 技术报告和开放权重固定 revision

中心思想：主架构、QSA 训练、GR、N-gram、Muon 和报告实验以 Qwen Team 技术报告 v1 为准。模型卡、层类型、参数分项、indexer budget 和 N-gram 配置以 固定 revision README 与对应 config 为准。

### 83.10.2 related work 与 teaching sources 的边界

中心思想：第 62 章的 Gated DeltaNet 负责通用递归机制；Muon 作者说明帮助理解矩阵更新的近似正交化；N-Grammer 与 Engram 提供局部 token 序列寻址记忆的相关背景；Stanford CS336 Spring 2026及其 attention alternatives/MoE 课程材料可用于对照讲解顺序。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
