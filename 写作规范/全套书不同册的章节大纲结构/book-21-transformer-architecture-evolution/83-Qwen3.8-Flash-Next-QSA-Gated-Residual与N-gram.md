# 第八十三章 Qwen3.8-Flash-Next：QSA、Gated Residual、N-gram Embedding 与 Muon

本章以 Qwen3.8-Flash-Next 的开放权重与作者架构报告为对象，说明四项改变如何共同重排 token mixing、层间残差读取、条件记忆和参数更新。读者需要能够从固定规格和训练阶段区分模型身份、结构机制、训练/实现选择及模型级实验结论；Qwen3.5/3.6、托管 API、工具 harness 和 serving runtime 只在会改变架构事实边界时简短对照，其完整职责由其他章节或书册承担。

## 83.1 模型身份：一次架构预览，不等于整个 Qwen3.8 家族

本节先限定后续讨论的对象和证据口径：Qwen3.8-Flash-Next 是 Qwen 官方发布的开放权重多模态 MoE checkpoint，也被说明为 Qwen4 架构的早期预览。应从模型卡和固定 config 建立基本结构与参数账目，并将托管版本、不同 Qwen3.8 型号及报告中的实验代理模型分开，避免将产品能力、家族名称和具体权重混为一谈。

### 83.1.1 Flash-Next checkpoint 与托管模型的身份边界

模型卡把 Qwen3.8-Flash-Next 描述为开放权重 checkpoint，并把 Qwen3.8-Flash 描述为基于它、带有额外生产特性的托管版本；官方仓库则将 Flash-Next 定位为 Qwen4 架构预览。此处只需把 checkpoint、托管产品和相邻模型作为不同证据对象，不展开 API、reasoning effort、缓存或工具协议。

### 83.1.2 主干、N-gram 表、MTP 与激活参数分别计账

固定模型卡将主模型列为 125B、约 6B 每 token 激活，并另列 51B N-gram embedding 与 4B MTP；固定 revision 的 safetensors 参数汇总约 180B。需要区分总权重/表项、每 token 激活规模、外置 embedding 容量、辅助预测参数与运行时状态，不能从某个单一数字推出驻留显存或推理成本。

### 83.1.3 静态层布局与 QSA 训练阶段转换

模型卡概括 48 层按每四层三层 GDN/linear-attention 加一层 QSA 的混合结构，每层有 MoE；作者报告又说明初始 full-attention 槽在继续预训练阶段被 QSA 替换。正文应把最终 checkpoint 的布局与“dense teacher 初始化—稀疏训练”的转换过程连接起来，并说明模型卡/配置里的层类型名称不必等同于稀疏索引器的全部执行细节。

## 83.2 GDN 与周期性显式检索：混合 token mixing 的分工

本节解释模型为何同时保留递归状态与对历史 token 的显式读取。GDN 把前缀压入固定大小状态，适合降低随序列增长的状态成本，但有限状态不等于对每个原 token 的精确、可任意寻址读取；周期性 attention 槽保留内容寻址的路径，形成表达与资源的互补。通用 Gated DeltaNet 递推已由第 62 章主讲，本章只回顾理解 Qwen3.8 混合布局所需的接口和证据。

### 83.2.1 GDN 将历史压入可更新的固定状态

沿用第 62 章的状态视角，本节聚焦 GDN 在本模型中的职责：当前 query/key/value 与衰减/写入门通过 delta 更新维护 fast-weight 状态，之后 query 从该状态读出结果。需要说明固定状态的记忆压缩与 full attention token cache 的差异，以及该表示不能保证复原全部历史细节。

### 83.2.2 周期性 full attention 保留对原始位置的读取

每四层中的一个 attention 槽为模型提供直接访问上下文 token 的全局路径，与 GDN 提供的压缩递归路径分工。Qwen 报告的 25B-A3B 架构消融比较了 full attention、SWA hybrid 和 GDN hybrid；读者需理解这项比较说明报告设置中的 hybrid 结果，不把模型级分数变化因果归给单一组件。

### 83.2.3 从 Qwen3.5 的 Gated Attention 路线过渡到 QSA

Qwen3.5 家族提供的是 GDN 与 Gated Attention 混合路线的背景，而 Flash-Next 的核心变化是将周期性显式路径推进到 QSA 的 micro-block 稀疏选择。此处只说明机制演进关系，避免重复讲解 Qwen3.5/3.6 的完整层配置、thinking 协议和服务行为，也不将其证据迁移为 Flash-Next 事实。

## 83.3 QSA：先筛选上下文 micro-block，再执行稀疏 attention

本节把 QSA 分解为轻量 indexer 和读取所选 token 的 core attention：indexer 不直接替代 attention 输出，而是为每个 query 形成有限的历史候选集，再由实际 attention 在该集合上计算。机制覆盖 block pooling、部分 RoPE、因果可见条件、top-k 展开与尾块处理，核心是理解选择单位由单 token 转为 token block 后，计算量与漏选风险如何共同变化。

### 83.3.1 MQA indexer 将 key 压缩为 micro-block 表示

固定配置给出 4 个 indexer query heads、1 个共享 key head、128 维 head，以及压缩率 $r=4$。报告先对不重叠 key block 求平均，再对 query 与压缩 key 添加 partial RoPE，使每个块有一个内容摘要和块起始位置；这些研究抓手用于区分 indexer 的低成本近似与 core attention 的实际 token 表示。

### 83.3.2 先池化再加 RoPE：保持位置相位的含义

同一个 block 内不同 token 原有的旋转位置相位不同，若先旋转再平均，池化结果会把内容变化与位置相位混在一起。QSA 先对 key 内容池化，之后用块起始位置施加 partial RoPE；本节应说明这个次序解决的表示问题，以及 query 仍保留自身 token 位置的差异。

### 83.3.3 block-causal scoring、top-k 选择与尾部 token

每个 query 只为因果上已经完整可见的 key block 打分，block 最后一个位置不大于当前 query 位置即可参与评分；各 indexer head 的 query/key 相似度经过 ReLU 后聚合，再选取最高分 block。选中 block 展开成 token 集合并截到 token budget，当前 query 所在未完成尾块中的可见 token 另行保留；固定配置给出 2048-token 预算，对应最多 512 个四-token block，需把这个选择预算与最终 cache size 区分。

### 83.3.4 core attention 在稀疏候选上完成内容读取

indexer 的分数只决定哪些历史位置进入 attention，不等于最后的注意力权重或模型输出。QSA 的 sparse core attention 对已选 token 继续执行 query-key attention，再通过 value 与输出路径形成当前层结果；读者应能指出选择误差在何处进入计算，以及块粒度减少 indexer 工作同时可能带来的 recall 边界。

## 83.4 QSA 的训练与评估：把索引器和主干一起适配稀疏路径

本节说明模型不能只把训练好的 dense attention 无缝替换成稀疏 mask 的原因，以及报告如何让 indexer 先学会近似 teacher 的历史重要性，再让主干适应被选中的上下文。评估需把训练 loss、长上下文任务分数、indexer 开销和 attention kernel 时间分别看待，并标出报告采用的 proxy 模型、基线和长度条件。

### 83.4.1 dense teacher 用 block 级重要性监督 indexer

报告先从 dense attention 汇总 teacher heads 的 token attention 分布，再在每个 block 内做 max-pooling 与归一化，训练 indexer 分数匹配 block 级目标。warm-up 阶段只训练 indexer，报告给出 1000 steps、每步 8 条 256K 序列，约 2B tokens；这些数字说明具体初始化配置，不构成通用稀疏注意力 recipe。

### 83.4.2 sparse training 让主干适应候选上下文

indexer 初始化后，模型在 top-k block 展开的 sparse attention 下联合训练 backbone 与 indexer，并只在当前选中候选中计算归一化后的 teacher/student 分布。报告给出最终 CPT 中 8000 steps、每步 96 条 256K 序列，约 200B tokens，并报告与 dense loss 轨迹约 $10^{-4}$ 量级的差距；该结论受数据、阶段和训练设置约束。

### 83.4.3 长上下文质量与 kernel 速度分开解释

QSA 的 RULER 与 indexer 消融在 35B-A3B 等研究配置上进行，最终 1M-context attention kernel 数字又绑定 16K chunked prefill、batch 1 与含三步 MTP 的 batch-4 decode。报告给出相对 paged GQA 的 7.6× prefill 与 4.9× decode attention-module speedup；本节需把这些数字限定为作者的模块级实验，不写成终端延迟或跨模型服务保证。

## 83.5 Gated Residual：四条分支上的门控读取与写回

本节解释单一 residual stream 如何拓宽成四条并行分支，以及每个 block 怎样读取并重写它们。GR 的读路径对不同分支、不同 hidden channel 做逐元素选择；写路径为每条分支预测一个标量强度；它删除 HC/mHC 的分支混合矩阵 $H_{\mathrm{res}}$，因此要同时讨论跨层信息流、稳定性与 widened state 的内存成本。

### 83.5.1 从单流残差到四分支状态

四条分支各自保存同一 token 在网络深度方向积累的信息。分支数增加表示容量和可选择路径增多，不意味着每层复制四份独立完整模型；本节还应区分分支 state 的信息流含义和额外 activation/memory traffic。

### 83.5.2 read gate：逐分支、逐通道形成 block 输入

每条分支先经独立 RMSNorm；低秩 gate 网络读取所有分支并为每个分支与通道生成 sigmoid gate，逐元素调制后对四分支求均值得到当前 block 输入。该机制将“哪条路径对当前通道有用”变成随 token 表示变化的读操作，而不是一个对所有 token 固定的分支系数。

### 83.5.3 write gate 与移除 $H_{\mathrm{res}}$ 的作用

block 输出按每分支一个输入依赖 scalar 写回各 branch；报告中写 gate 为 $2\sigma(\cdot)$，因此幅度范围和 read gate 不应混为一谈。GR 不对旧分支状态再施加 $H_{\mathrm{res}}$ 的跨分支矩阵混合，这减少了每个 block 对 widened residual state 的额外读取，也改变了残差路径约束方式。

### 83.5.4 分支利用证据、效率与替代设计边界

报告在特定 probe 上观察到有分支承担更长程信息路径、其他分支偏局部，并指出 attention 层更常读取某些长程路径；这是作者对训练模型内部路径的分析，不等同于所有模型必然学出固定 branch roles。与 mHC 的双随机 mixing 和 AttnRes 的深度注意力读取相比，GR 把额外表达能力放在 channel-wise read gate；报告还发现只读 top-2 branch 的方案在 post-training 后损伤质量，因此不能只凭 pretraining loss 决定稀疏化。

## 83.6 N-gram Embedding：把局部 token 串变成条件查表

本节讲清 N-gram 表与 MoE expert、普通词 embedding、RAG 和 KV cache 的区别：前者用当前 token 周围的离散局部上下文作地址，按需取回静态向量，再经上下文门控加入模型中间表示。需要从一次 token 序列到查表/融合的可追踪映射，推到 51B 表参数如何增加容量而非按同等规模对每 token 执行 dense 参数，并分析层位置、词表尺寸、预取和下游效果的不同账目。

### 83.6.1 从 token 后缀构造 bigram/trigram 地址

固定模型卡配置 N-gram size 3、20M slots，并列明大/三元组查表位于第 2 层；作者报告说明采用 multi-head hashing 和 contextual gating。叙述应明确查表键来自局部 token 序列、碰撞/压缩等实现细节如何影响地址语义，并把查得 embedding 与主干 token 表示的融合关系说清。

### 83.6.2 条件记忆表、主干计算与 host-memory prefetch

稀疏查表使参数容量、每 token 算术量和表数据带宽成为不同维度；确定性地址允许在作者方案中从 host memory 预取，并尝试与前层计算重叠。这里的工程讨论限于结构形成的存储/传输约束，不展开具体 serving runtime、PCIe benchmark 或机器配置；并明确它既不是按语义检索外部文档的 RAG，也不是 attention 的历史 KV cache。

### 83.6.3 表规模、插入层与质量指标不必同向

作者对表位置、固定参数预算和额外参数扩展分别做消融；固定模型卡将表置于第 2 层，而更大词表可持续压低作者报告的预训练 loss，却不会令每个下游 benchmark 同比例或单调提升。此处需把每项结果与训练规模、参数预算及评估指标绑定，避免把 lower loss 自动写成模型整体能力更强。

## 83.7 Muon 与 AdamW：按参数几何拆分优化职责

本节把 Muon 讲成一种对 momentum 矩阵更新应用 Newton–Schulz 迭代、近似正交化其更新方向的二维参数优化器，再解释为什么 Qwen 报告没有把所有参数都交给它。关键内容包括“矩阵的线性映射结构”与“向量/embedding/router”的差异、fused matrix 的语义拆分、优化器自身计算成本，以及 architecture+optimizer 联合改变 scaling hyperparameters 和训练稳定性的作者证据。

### 83.7.1 momentum 更新的近似正交化

Muon 对二维隐藏层权重取动量更新，再以 Newton–Schulz 多项式迭代逼近半正交方向；这一步改变的是更新矩阵的奇异方向尺度，不是将参数矩阵变成正交权重，也不意味着每一层都可直接套用。方法直觉参考 Muon 作者材料，Qwen 专属参数、系数和 step 数以技术报告为准。

### 83.7.2 参数分组与 fused matrix 拆分

报告把注意力/GDN/专家及特定 N-gram 投影矩阵交给 Muon，把输入 embedding、LM head、router、GR 低秩投影、门控或向量参数留给 AdamW/Adam。QKV、GDN input 与 SwiGLU fc1 即使物理上 fuse 成一个矩阵，也语义上是独立子矩阵；正交化前按 head 或 gate/up 拆分，避免跨子投影混合方向和错误使用合并后的矩阵尺度。

### 83.7.3 联合 scaling law 与训练稳定性证据

作者报告 architecture/optimizer 变更后重新拟合 learning rate 与 batch size，并在一组 20-layer、10.8B-A0.89B 与 48-layer、156B-A7B 训练/压力实验中观察到可用的更大 batch、learning rate 与无需 batch-size warmup 的配置。应按实验数据量、长短 token budget、旧 Qwen3.5+AdamW baseline 与 spike 定义呈现结果，不把组合改善单归因给 Muon 或 GR。

## 83.8 把组件放回一张模型账本：结构、状态与模型级证据

本节将 attention path、residual path、conditional memory、MoE 和 optimizer 放到一套相互连接但不混算的账本：主干参数与每 token 激活、N-gram 表存储、GDN recurrent state、QSA-selected token access、四路 residual activation 和 optimizer 更新 FLOPs。目标是让读者能从模型卡与报告重建信息流，并识别哪些结果是某组件消融、训练配置比较或整模型比较。

### 83.8.1 48 层结构里 attention 与 MoE 如何拼接

Flash-Next 的公开模型卡给出 12 组重复的“三层 GDN + 一层 QSA”，每个 token mixer 后接 MoE；模型有 512 个 experts，每 token 选择 10 个 routed experts 并加一个 shared expert。需把层间 token mixing、层内 FFN 专家路由和模型级专家参数分别呈现，避免误把 QSA 当作 MoE router 或将两种稀疏性合并。

### 83.8.2 递归状态、稀疏历史读取、embedding 表与 residual 分支

不同组件节省/扩展的资源并不在同一层面：GDN 把 token 历史压缩成固定状态，QSA 限定 full-attention 槽读取的历史 token，N-gram 扩充可按地址访问的表容量，GR 改变深度方向的 activation 路径，MoE 令 FFN 参数按 token 条件计算。比较时要分别估算历史状态、selected KV、表数据带宽、分支读写与专家激活，而不把 6B active parameter 当作唯一成本代理。

### 83.8.3 MTP 与 QSA index reuse 的窄边界

模型卡报告一层 MTP 头，技术报告说明 MTP speculative steps 可重用 QSA indices，并在其设置下比较平均接受长度。本章只把它作为 QSA 选择结果被后续预测头复用的架构接口；完整 speculative sampling、回退校正、模型服务配置和线上 acceptance-rate 测量由推理/部署书册承担。

### 83.8.4 Flash-Next 与 Qwen3.5 的模型级比较不能拆成单模块因果

报告在 14 项预训练 benchmark 上比较 Flash-Next 与 397B-A17B 前代模型，称 Flash-Next 在其中 8 项领先、其余差距至多 2.6 points，同时使用约三分之一 active parameters、三分之一训练 tokens 和约九分之一训练 FLOPs。由于模型结构、optimizer、数据量、token budget 等一同变化，这些是整套方案的作者报告结果，不证明 QSA、GR、N-gram 或 Muon 任一模块单独造成总收益。

## 83.9 面试中的架构追问：从机制推出验证设计

本节把前述机制转成可核验的架构判断，重点不是背诵模型卡，而是提出能区分“机制正确、结果有效、收益归因”三类问题的测量方案。问答围绕 QSA 漏选、N-gram 扩表收益、GR 的表达/访存取舍和 Muon 的参数适用性展开，并让读者主动指出实验条件和不能推出的结论。

### 83.9.1 如何验证 QSA 候选选择既快又没有丢失关键信息

面试追问应连接 indexer 的 block recall、tail handling、目标任务上的检索/生成质量、context length、稀疏 attention kernel 时间和端到端 decode/prefill；单独报告一个 latency speedup 无法说明稀疏候选是否覆盖关键证据，也不能把 kernel 测量换算成任务耗时收益。

### 83.9.2 为什么 N-gram loss 改善不能决定表预算

回答需对齐固定或额外参数预算，观察训练 loss、多个下游 benchmark、查表带宽与存储成本；若 loss 单调下降而任务指标饱和/波动，需要根据目标任务判断是否继续给表扩容，而非假设条件记忆普遍支配 MoE 或主干参数。

### 83.9.3 如何隔离 GR、QSA 与 Muon 的因果贡献

应设计共享数据、模型规模、token budget、训练 schedule 与评估 harness 的 matched ablations，并在需要时做交互项实验；预训练 loss、post-training quality、稳定性、prefill/decode 模块时间分别记录。Flash-Next 的整体结果不能替代组件级控制变量证据。

## 83.10 来源、版本与本章结论边界

本节为读者提供可回查的正式技术报告、官方模型卡/配置与相关方法/教学入口，并说明各来源的适用范围。技术定义和作者报告数字直连报告版本；参数和结构对照直连固定 revision；Muon 与 N-gram 的外部材料仅作方法/教学背景；来源未公开或未在本地复现的工程和服务结论明确保持未知。

### 83.10.1 Qwen 技术报告和开放权重固定 revision

核心架构证据以 Qwen Team 的 arXiv v1 报告为准，规格以 Qwen 官方模型卡固定 revision `812d96e10a0dd82b69d749e68693698cf6c36daa` 的 README/config 为准。若两者强调的对象或实验阶段不同，应保留差异而不是只选一个数字；更新版本须重新审查模型身份、结构和参数统计。

### 83.10.2 related work 与 teaching sources 的边界

Gated Delta Networks、Qwen3.5 架构、AttnRes、mHC、N-Grammer、Engram/Gemma PLE、Muon 作者讲解及 Stanford CS336 notes 分别用于章节前置、对比或教学组织，不能互相替代对 Qwen3.8 报告的核验。正文与研究记录标明何处是 Qwen 作者证据、何处是跨方法比较、何处是教学简化。

研究来源与边界见[Qwen3.8-Flash-Next 架构证据记录](../../../research/qwen38-flash-next-architecture-evidence-2026-11-25.md)。
