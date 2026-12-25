# 第 74 章：CSA/HCA：压缩历史与 query 读取路径 章节大纲

## 本章中心思想

本章讲 DeepSeek-V4 技术报告里的两种长历史 attention：Compressed Sparse Attention（CSA）和 Heavily Compressed Attention（HCA）。

## 小节中心思想与知识范围

## 74.1 长上下文要同时控制历史存储与每步读取

中心思想：普通自回归 attention 会为历史 token 保留可供后续 query 读取的 KV。上下文变长时，长期保存的条目增加，每次 decode 也需要处理更多历史候选。

### 74.1.1 传统 KV 逐 token 保存，改变宽度不等于缩短历史序列

中心思想：GQA 或 MQA 主要减少每个 token 要保存的 KV 头数；MLA 主要把每个 token 的 KV 表示换成较窄的 latent。它们可以降低单条目大小，却仍然按 token 逐步积累历史。

### 74.1.2 表示压缩与 query 级选择针对不同成本

中心思想：表示压缩把多个 token 的内容合成更少的 KV 条目，因此它改变长期存储对象，也可能混合掉原始位置之间的差别。query 级选择从已有候选中挑一部分送入 attention，限制这次读取哪些条目；它本身不说明候选表示是否仍保存原文细节。

### 74.1.3 CSA/HCA 是 DeepSeek-V4 中的具体混合注意力方案

中心思想：CSA 和 HCA 在这里专指 DeepSeek-V4 报告中的两个模块名称。报告把它们组合进混合 attention 架构，并分别定义压缩率、索引选择和读取路径；其他模型即使使用相同缩写，也需要按自己的论文或代码核对，不能直接套用本章公式。

## 74.2 Learned pooling 怎样形成新的压缩 KV

中心思想：CSA 和 HCA 都使用可学习的加权 pooling。压缩器先把每个输入位置映射成内容向量，再为每个输出特征维计算块内位置权重，最后把不同位置的内容合成一个向量。

### 74.2.1 content 与 gate logits 分头投影

中心思想：令块内位置 $j$ 的 hidden state 为 $h_j\in\mathbb{R}^{d}$。压缩器生成内容 $u_j$ 和打分 $z_j$：

### 74.2.2 每个特征维在块内位置间学习加权

中心思想：对于块 $\mathcal{B}$ 和输出维 $r$，权重沿位置维做 softmax：

### 74.2.3 压缩条目本身参与 attention，并非原始 KV 索引

中心思想：压缩器的输出就是后续 attention 读取的 KV 表示。它不只是一个指向原始 token 范围的地址，也不保证能从输出精确恢复组成它的每个原始 key/value。

## 74.3 CSA：重叠压缩后选择少量全局条目

中心思想：CSA 的长程路径可概括为：生成重叠 compressed KV 和另一组 compressed indexer keys；当前 query 对因果可用的 indexer keys 打分；top-$k$ 选中的主 KV 条目再进入 core attention。

### 74.3.1 a/b 两条投影令压缩窗口跨越相邻块

中心思想：CSA 为内容与 gate logits 各准备两条投影流，记作 $a$、$b$。对第 $i$ 个压缩条目，$a$ 流处理当前位置对应的 $m$ 个 token，$b$ 流处理前一个 $m$ 个 token。

### 74.3.2 Overlap 以 $m$ 为 stride，条目数仍约为 $n/m$

中心思想：注意“一个条目查看多少位置”和“压缩序列每次前进多少位置”不是同一回事。一个 CSA 条目最多合并当前块和前块，共覆盖 $2m$ 个原始位置；下一个条目则前进 $m$ 个位置。

### 74.3.3 Lightning Indexer 使用独立压缩 key 对候选条目打分

中心思想：Indexer 为候选历史再形成 compressed indexer keys。当前 query 先产生一个低秩 query latent，再由它构造 indexer query heads；这些 heads 计算与 indexer keys 的相似度，经过 ReLU 和当前 query 生成的 head 权重合并为一个条目分数。

### 74.3.4 top-k 选压缩条目，不等于选出正确证据

中心思想：对因果上可用的分数取 top-$k$，得到主 attention 本轮要读取的压缩条目集合。假设教学分数为 $(0.2,1.4,0.7,0.9)$ 且 $k=2$，选中的是索引 $1$ 与 $3$；这只演示排序步骤，并不表示这两个块一定包含任务答案。

## 74.4 HCA：粗粒度压缩后密集读取压缩序列

中心思想：HCA 使用与 CSA 相同类型的逐特征 learned pooling，但用一条内容流、一个不重叠块和更大的压缩跨度 $m'$。它不建立 CSA 的 Lightning Indexer，而是把全部可用 HCA compressed entries 交给 core attention。

### 74.4.1 单 stream 与非重叠块形成每 $m'$ 一个条目

中心思想：一个 HCA 条目由不重叠的 $m'$ 个 token 投影而来，gate logits 加上块内位置偏置，再为每个输出维沿块内位置归一化。用前节定义的内容向量 $u_{j,r}$ 和权重 $\alpha_{j,r}$ 表示，可写成：

### 74.4.2 Dense 作用在可用压缩条目上

中心思想：HCA 不用 indexer 或 top-$k$；query 对所有已经形成且因果可见的 HCA 条目做 dense attention。比如一个教学序列有 $12$ 个位置、$m'=3$，最多形成 $4$ 个压缩条目。

### 74.4.3 与 CSA 的差异在压缩尺度和选择阶段

中心思想：CSA 保留较细的压缩粒度，先打分并选少量全局条目；HCA 以较大跨度形成更短的序列，再完整读取其中可见的压缩条目。前者用索引搜索换较细的历史单元，后者用更粗的历史单元换去掉 top-$k$ 阶段。

## 74.5 长程压缩与近期原文共同进入 attention

中心思想：只有压缩器还不足以构成报告里的完整 attention 输入。CSA/HCA 都会把长程 compressed KV 与短期未压缩 KV 结合，让 query 同时有一条压缩历史路径和一段精细的近期路径。

### 74.5.1 未完成压缩块只有在其完成后才可见

中心思想：压缩条目代表一个完整块；块尚未结束时，压缩器不能把含未来 token 的结果提供给较早的 query。decode 到块末尾之后，该条目才进入因果可见的 compressed history。

### 74.5.2 局部窗口提供原始近期 token 和块边界内因果访问

中心思想：模型另存长度为 $w$ 的近期原始 KV 窗口。它让 query 逐 token 读取近处信息，并覆盖尚未完成压缩的尾部位置。因此局部路径既保持短程细节，也使当前压缩块尚未完成的部分仍能按因果次序参与 attention；窗口外旧历史则主要通过压缩条目访问。

### 74.5.3 Shared-KV MQA 让各 query heads 读取同一压缩 entry

中心思想：主 attention 通过多个 query heads 计算不同的查询，但 compressed KV entry 在这些 query heads 间共享，并同时作为 key 和 value。

### 74.5.4 local 与 compressed 候选共用核心 attention 归一化

中心思想：CSA 将 top-$k$ 选中的压缩条目与 local KV 合并为当前 query 的候选；HCA 则把全部因果可用的压缩条目与相同类型的 local KV 合并。

## 74.6 CSA/HCA 混合路径的成本与误差边界

中心思想：压缩倍率不能单独代表读取成本或答案质量。应该分别数出长期保存的条目、indexer 扫描的候选、core attention 读取的条目，再把压缩产生的表示损失与 top-$k$ 选择可能造成的漏选分开。

### 74.6.1 存储条目数、主读取数与 indexer 搜索不是同一成本

中心思想：在长度为 $n$ 的历史、单个 decode query、忽略边界项时，条目数量可粗略表示为：

### 74.6.2 CSA 面临压缩损失与 top-k 漏选，HCA 面临更粗的表示损失

中心思想：CSA 有两个连续的误差来源：压缩器可能将区分 query 所需的特征合到同一向量；indexer 也可能没有选出包含相关信息的 compressed entry。

### 74.6.3 压缩倍率、召回和延迟需在对齐条件下测量

中心思想：改变 $m$、$m'$ 或 $k$ 会同时改变历史表示数量、条目粒度和 query 计算路径。比较方案时，要固定模型、训练、任务、序列长度、精度、实现和硬件；分别报告质量、indexer/search 工作、core attention 工作、KV 占用与实测延迟。

### 74.6.4 百万 token 主张属于完整 V4 配置，详数由第 77 章承担

中心思想：DeepSeek-V4 报告的百万 token 效率来自具体模型的 CSA/HCA 层配置、shared-KV 与低秩路径、位置处理、滑动窗口、精度和实现共同作用。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
