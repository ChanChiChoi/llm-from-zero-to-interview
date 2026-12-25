# 第 81 章：DeepSeek V4.1-Flash：CED、CSA2、缓存重算与原生多模态 章节大纲

## 本章中心思想

本章以开放权重仓库中的 DeepSeek-V4.1-Flash-1017 为当前模型对象，以 2026 年 9 月技术报告和固定配置说明其公开架构。需要回答的主问题是：长输入、逐 token 输出、可跨层共享的 global KV、每层局部的 SWA 状态和图像表示，分别由哪些结构处理？

## 小节中心思想与知识范围

## 81.1 模型身份与架构总图

中心思想：同名模型的报告、权重仓库、公开配置和托管服务不是同一证据对象。原始技术报告针对 2026 年 9 月发布的 V4.1-Flash；官方模型卡把 1017 标为后续 minor update。

### 81.1.1 0909 技术报告与 1017 checkpoint 的证据对象

中心思想：2026 年 9 月的技术报告公开了 V4.1-Flash 的结构、训练与评测方法。10 月 17 日，官方发布 V4.1-Flash-1017 更新，并给出更新后的 benchmark 成绩；截至本章研究日期，1017 是官方权重仓库中的当前更新对象。

### 81.1.2 参数量、激活量、cache 与长度不能互相换算

中心思想：模型卡和技术报告分别报告 552B backbone 参数、196B Engram 参数，以及每 token 的 8B prefill 激活参数和 16B decode 激活参数。

## 81.2 CED：输入与输出为何走不同计算路径

中心思想：CED（Causal Encoder-Decoder，因果编码器—解码器）把输入 prefill 的主要全局表示构建与逐 token 输出主干分开。它不是传统的“双向编码器加因果解码器”：前 20 层 encoder 仍遵守因果可见性，后 20 层 decoder 通过各自的投影读取 encoder 表示。

### 81.2.1 Decoder-only 基线如何建立 prefill 与 decode 状态

中心思想：设输入提示有 $N$ 个 token，模型要继续生成后续 token。标准 decoder-only 主干会让提示 token 逐层通过所有 $L$ 层；每层为之后的注意力保留历史 K/V。

### 81.2.2 Decoder 的 global KV 来自最后 encoder 层，SWA 仍逐层计算

中心思想：V4.1-Flash 把 40 层主干分成 20 层 causal encoder 和 20 层 decoder。因果 encoder 为每个位置形成隐状态，保证位置 $i$ 的表示只使用位置 $i$ 及之前可见的输入；因此后续位置的 decoder 不会因为 encoder 采用“编码器”名称而看到未来 token。

### 81.2.3 Prefill 计算近似及其短轮次边界

中心思想：报告把长输入 prefill 的计算写作近似形式：$O(NL/2+n_{\mathrm{win}}L/2)\approx O(NL/2)$，其中 $N\gg n_{\mathrm{win}}$。

## 81.3 CSA2：跨层共享 global KV 与稀疏选择

中心思想：CSA2（Compressed Sparse Attention 2，压缩稀疏注意力 2）解决两个不同问题：压缩历史表示，降低每层保留的 global 条目密度；按 query 选择稀疏历史，避免每层都读取完整 global 表示。

### 81.3.1 一个 query 使用哪些历史表示

中心思想：读一个 CSA2 attention 层，可以先分清五类对象：

### 81.3.2 Full、Reindex、Reuse 三种模式改变哪些状态

中心思想：可把三种模式理解成一次状态更新循环：

### 81.3.3 1017 公开配置中的 encoder/decoder 层排布

中心思想：报告的主干有 40 层。encoder 前两层是 SWA-only；其余 18 层按压缩率 $m=2$ 排成三组，每组是 Full + 5 Reuse。decoder 的 20 层使用 $m=1$：第一组是 Full + 3 Reuse，之后四组各是 Reindex + 3 Reuse。

## 81.4 Hierarchical Sparse Indexer：先建候选池，再让深层重排

中心思想：Hierarchical Sparse Indexer（HSI，层次化稀疏索引）只用于 CED decoder。它把稀疏选择拆成两层：第一个 Full layer 在当前 query 可见的长历史上建候选池；后续 Reindex layer 只在这个池里重排和选取较小的 Top-K。

### 81.4.1 2,048 个候选块如何形成 16,384 个候选位置

中心思想：报告的候选构造以 8 个位置为一块，Full layer 依据块内 index score 的最大值选择候选块。最多保留 2,048 个块，因此后续可重排的位置池上限是：$2{,}048\ \text{blocks}\times 8\ \text{positions/block}=16{,}384\ \text{candidate positions}$。

### 81.4.2 固定池缩短后续评分，但引入不可恢复的漏检路径

中心思想：若候选池大小固定，后续 Reindex 每次处理的候选数不会随完整上下文从 16K 扩展到更长而同比增长；但第一个 Full layer 仍要扫描当前 query 的完整因果可见范围。

## 81.5 SWA Bounded Replay：用有界重算换长期存储

中心思想：SWA Bounded Replay（有界重放）处理的是局部状态缺失后的恢复。V4.1 每层使用 128-token 窗口；global KV 可长期保留以便前缀复用，局部 SWA 状态则可按报告方案短期保存或在需要时重建。

### 81.5.1 精确恢复为何会跨层累积窗口依赖

中心思想：假设模型要恢复每层最近 128 个 token 的 SWA K/V。最高层这 128 个状态依赖低一层对应 token 的隐状态；低一层的窗口表示又依赖更早 token 在前一层产生的状态。

### 81.5.2 Encoder replay 复用 global KV，只重建局部 SWA 状态

中心思想：当前缀的 global KV 已命中、但局部 SWA 状态不可用时，encoder replay 重新处理这个前缀最近的窗口，以建立继续计算所需的局部状态。重放段直接使用已缓存的 global KV，不必重新写一遍 global cache；没有缓存的后缀则继续产生新的 global 与 local 状态。

### 81.5.3 Decoder replay 让 prefill 尾部生成 decode 所需的 SWA 状态

中心思想：CED 的 decoder global KV 可由 encoder 隐状态投影得到，但输出阶段的各 decoder 层仍需要自己的局部 SWA K/V。为让下一 token 能从正确的最近窗口继续，报告在 prefill 尾部对 prompt 的最近窗口执行 decoder replay，生成这些层级局部状态。

## 81.6 FP4 global KV：存储精度与字节账本

中心思想：FP4 降低的是 global main KV 的存储位宽。报告使用 E2M1 FP4 payload，并为每 16 个 channel 使用一个 E4M3 scale；SWA KV 保持 FP8。

### 81.6.1 分组 scale 怎样构成 FP4 cache 值

中心思想：设 $x_i$ 是已经应用 RoPE 的原始 cache 值，$g(i)$ 表示它所在的 16-channel 分组，$Q_{\mathrm{E2M1}}$ 是映射到 E2M1 可表示值的量化器。

### 81.6.2 890 bytes/token 的分母、组成与不包含项

中心思想：报告将 890 bytes/token 报作 V4.1-Flash 的 global KV footprint，约为 V4-Flash 对应 global KV 的四分之一。

### 81.6.3 低精度 cache 的质量与系统验证指标

中心思想：降低字节数有潜在收益，也改变了 cache 数值。验证时至少要分开观察：

## 81.7 MoE 与 Engram：计算专家和条件记忆的不同作用

中心思想：V4.1 的 MoE 与 Engram 都会影响参数规模和 token 路径，但作用不同。MoE 按当前 token 的路由结果选择计算分支；Engram 按 token n-gram 地址查找模型内部的条件记忆。

### 81.7.1 384 routed、1 shared、top-6 的含义和边界

中心思想：报告给出 384 个 routed experts 和 1 个 shared expert，每个 token 选择 6 个 routed experts。384 描述可选的 routed 参数库；top-6 描述某个 token 进入哪些 routed 分支，不是“384 个专家都为这个 token 做前向”。

### 81.7.2 Engram 用 n-gram 哈希访问模型内条件记忆

中心思想：Engram 是一个训练得到的条件记忆模块。它从当前位置附近 token 组成的 2/3/4-gram 形成哈希地址，按地址读取 embedding，再经模块自身的组合与门控路径提供给主干。

## 81.8 Single-Pass mHC：用前一层系数消除融合依赖

中心思想：mHC 的多路残差状态与双随机约束已在第 78 章展开。本节只说明 V4.1 报告的 Single-Pass 部署变化：它调整输入混合系数的可用时点，减少在一个 block 内为“先算系数、再读状态融合”而产生的额外数据往返。

### 81.8.1 原 mHC 的系数依赖怎样阻止单遍融合

中心思想：把第 $l$ 个 block 的多路残差状态记为 $x_l$，输入混合矩阵记为 $A_l$。原路径要由当前残差状态计算 $A_l$，再用 $A_l$ 混合这份残差状态，生成 attention 或 FFN 子层的输入。

### 81.8.2 将 $A_l$ 延迟到下一层如何降低激活流量

中心思想：Single-Pass 让当前 block 使用已经存在的前一层系数 $A_{l-1}$ 完成输入混合；当前残差状态随后可与系数预测、输入融合安排进同一数据路径。

## 81.9 DSpark：半自回归草稿仍需目标模型验证

中心思想：DSpark 是 V4.1 的 draft network，作用是为目标模型提出多个后续 token 候选。它与第 80 章的 MTP 在“预测未来位置”上相似，但架构、训练时序和推理责任不能混为一谈：草稿预测只是候选，最终提交仍由目标模型验证。

### 81.9.1 三层 draft、五个位置与 confidence-scheduled verify

中心思想：报告描述的 DSpark draft network 有 3 个 Transformer blocks，并使用 128-token SWA。一次 draft forward 可并行提出 5 个位置；Markov head 让这些位置的预测能条件化于先前候选，confidence head 为各位置估计接受信号。

### 81.9.2 DSpark 的训练时序与 MTP-3 的区别

中心思想：报告说明 DSpark 在 backbone pretraining 后单独训练；后续 post-training 可同时训练 backbone 与 DSpark，但 DSpark objective 不向 backbone 反向传播。

## 81.10 原生视觉输入：图像特征怎样进入因果语言主干

中心思想：视觉路径解释模型如何把图像表示变成语言主干能处理的序列位置。它说明的是模型输入架构，不代表聊天 API 的文件格式、图片配额、外部工具权限或托管服务行为。

### 81.10.1 DeepSeek-ViT、2D-RoPE 与 3×3 pixel-unshuffle

中心思想：报告中的视觉编码器 DeepSeek-ViT 使用线性 patch embedding，将图像切成具有空间位置的 patch 表示，并用 2D-RoPE 表达二维位置信息。

### 81.10.2 Projector 与文本共享序列后的模态路由

中心思想：pixel-unshuffle 后的视觉特征通过 MLP projector 映射到语言主干的 hidden dimension，并写入文本序列中对应的图像 token 位置。

## 81.11 效率与质量证据：不能把整机结果归给单个组件

中心思想：报告把 CED、CSA2、cache 精度、Engram、mHC、DSpark、视觉训练和后训练组合成一个模型方案。整体成绩或成本结果无法告诉我们每项组件单独贡献多少；要做因果归因，还需要在其他条件相同的对照或消融中改变一个组件，并使用与主张相匹配的指标。

### 81.11.1 KV、decode FLOPs、延迟和质量属于不同度量

中心思想：报告称 V4.1-Flash 用 45T 多模态 token 进行预训练，使用稀疏注意力从 64K 序列长度开始训练，并在处理约 34T token 后扩展至 1M 上下文。

### 81.11.2 1017 更新成绩不证明架构收益的来源

中心思想：官方更新日志和 1017 模型卡给出 1017 与原始发布版本的对照结果。例如，Terminal-Bench 4.0 为 31.2→42.3，官方说明该项使用 Claude Code framework；DeepSWE v1.1 为 74.2→77.0，使用 Mini-SWE-V2 framework；ProgramBench 为 20.3→29.1。

## 81.12 面试追问：从状态变化走到成本和证据

中心思想：回答这类题时，先说清每种结构操作了什么状态，再讨论省下和保留的计算；最后指出证据是否来自架构配置、模型报告、benchmark 还是目标引擎实测。

### 81.12.1 CED 与 CSA2 各自减少哪部分工作

中心思想：答题时应区分 CED 的输入侧 global 表示生成与 decoder 的局部窗口重放，再区分 CSA2 的压缩、跨层 cache 复用和稀疏读取。CED 不能消除输出 decoder 层；CSA2 的 Reuse 不能省掉本层 query、SWA 和 attention 输出。

### 81.12.2 Bounded Replay 用什么近似换取什么资源

中心思想：从窗口内状态对更早隐状态的跨层依赖说明，为什么精确重建会向历史扩展；再说明只重放 128 个 token 如何减少持久化 SWA cache 与恢复计算，同时丢掉窗口边界之前的部分影响。

### 81.12.3 1017 的指标变化能支持哪些结论

中心思想：先固定比较对象为 0909 报告模型与 1017 checkpoint，再核对任务、harness、采样和评分条件。公开配置相符支持所查看结构字段延续；benchmark 差异支持发布方在那些任务设置下报告了变化。

## 81.13 练习：复算结构账本并设计验证

中心思想：本节只使用公开配置和教学设定，不要求下载或运行完整权重。提交结果应把“配置复算”“假设演算”和“模型实测”分开标注。

### 81.13.1 从层表复原 CSA2 分组

中心思想：依据报告与固定配置列出 encoder 和 decoder 各层的编号、压缩率及 Full/Reindex/Reuse 模式。验证 encoder 的 20 层由 2 个 SWA-only 层加 3 组 Full + 5 Reuse 组成；验证 decoder 的 20 层由 1 组 Full + 3 Reuse 加 4 组 Reindex + 3 Reuse 组成。

### 81.13.2 拆分两级 Top-K 的候选预算

中心思想：用 2,048 个 8-position blocks 计算候选池最大位置数，再与最终 Top-512 比较。然后用一个教学例构造块级筛选漏掉高分位置的情况，说明为什么只报告最后 Top-K recall 会忽略候选池损失。

### 81.13.3 比较 SWA 持久化与有界重放方案

中心思想：为同一提示长度与 128-token 窗口建立两个方案的符号账本：持久化 SWA cache 需保留什么，Bounded Replay 需重算什么；两者分别关注存储字节、cache 读取、重放 token、cache miss 和恢复后质量。

## 81.14 来源与前置章节

中心思想：**主要架构来源**

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
