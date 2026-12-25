# 第 67 章：iRoPE：局部 RoPE、全局 NoPE 与超长上下文 章节大纲

## 本章中心思想

读到 Llama 4 的 iRoPE，先把四个可分别配置的问题拆开：Q/K 是否接受 RoPE 变换、每层可以读取哪些历史 token、query 是否按位置缩放、RoPE 频率是否重映射。

## 小节中心思想与知识范围

## 67.1 iRoPE 的名称与公开口径

中心思想：Meta 在发布说明中把 RoPE 层与交错的 NoPE 层，以及推理期 attention temperature scaling 放在 iRoPE 的介绍中。

### 67.1.1 Meta 发布资料中的 iRoPE 命名

中心思想：Meta 在发布说明中把 RoPE 层与交错的 NoPE 层，以及推理期 attention temperature scaling 放在 iRoPE 的介绍中。

### 67.1.2 位置变换、可见范围与温度缩放是不同配置轴

中心思想：注意力层至少包含下面几项相互独立的问题。Llama 4 将其中若干项配对使用：

### 67.1.3 本章与相邻章节的分工

中心思想：第 18 章讲 Position Interpolation、NTK-aware、YaRN 等一般 RoPE 外推方法；第 64 章讲 NoPE 路径的顺序线索和长度泛化边界；第 65 章比较局部、全局与递归状态等通用历史路径；第 68 章讲 MetaP 的公开主张、超参数迁移及其与长上下文扩展之间的证据边界；训练配方与稳定性由第五册主讲；第 69—71 章分别展开显式 KV、…

## 67.2 RoPE 局部路径与 NoPE 全局路径怎样交错

中心思想：RoPE 在生成 attention logits 之前，按 token 位置旋转 query 和 key。第 18 章已推导旋转相位如何使点积包含相对位置关系，本章只需记住：RoPE 作用于 Q/K 的位置表达，不直接决定这一层能访问多远的 key。

### 67.2.1 RoPE 层的旋转与 chunked causal attention

中心思想：RoPE 在生成 attention logits 之前，按 token 位置旋转 query 和 key。第 18 章已推导旋转相位如何使点积包含相对位置关系，本章只需记住：RoPE 作用于 Q/K 的位置表达，不直接决定这一层能访问多远的 key。

### 67.2.2 NoPE 层的全局因果读取

中心思想：NoPE 层不对 Q/K 施加 RoPE。在多 token 的调用中，Llama 4 参考实现为 NoPE 层选择 global causal mask，当前位置可以与此前全部 token 的 key 计算相关性，再从相应 value 中读取内容。

### 67.2.3 追踪一个跨 chunk 事实经过相邻层

中心思想：用一个教学设置观察架构路径，并假设该层确实应用局部 chunk mask。把 token 分成长度为 $4$ 的 chunk，分别是 $0$–$3$ 和 $4$–$7$；假设 query 位于位置 $6$，相关事实位于位置 $1$。

## 67.3 NoPE 路径上的推理期温度调节

中心思想：当 query 可见的 key 数量增多时，softmax 要在更多候选之间分配概率。Nakanishi 的 Scalable-Softmax 研究分析了候选数增长时注意力分布可能变平的问题，并提出一套替代 softmax 的方法。

### 67.3.1 长前缀中的 softmax 竞争

中心思想：当 query 可见的 key 数量增多时，softmax 要在更多候选之间分配概率。Nakanishi 的 Scalable-Softmax 研究分析了候选数增长时注意力分布可能变平的问题，并提出一套替代 softmax 的方法。

### 67.3.2 位置依赖的 query scale 与 logit 变化

中心思想：Meta 参考实现为当前位置 $m$ 计算因子。下面用 $a$ 表示代码中的 `attn_scale`，用 $s$ 表示 `floor_scale`；位置编号从 $0$ 开始。

### 67.3.3 锐化权重不是新增证据或长程能力保证

中心思想：位置缩放会改变当前 query 对可见 key 的权重分布，却不会增加可见的 token，也不会补上缺少的跨段训练样本。放大 logits 后，模型更容易集中于高分 key；若高分候选来自干扰或训练偏差，集中度本身不会让证据变正确。

## 67.4 Scout 的 RoPE 频率缩放与 iRoPE 术语差异

中心思想：Meta 当前参考实现的 `args.py` 把 `use_scaled_rope`、`rope_scaling_factor`、`rope_high_freq_factor` 与 `nope_layer_interval`、`attention_chunk_size`、`attn_temperature_tuning` 分别设置。

### 67.4.1 Scout 的 scaled RoPE 是可独立核验的配置

中心思想：Meta 当前参考实现的 `args.py` 把 `use_scaled_rope`、`rope_scaling_factor`、`rope_high_freq_factor` 与 `nope_layer_interval`、`attention_chunk_size`、`attn_temperature_tuning` 分别设置。

### 67.4.2 后续论文对 iRoPE 的较宽描述

中心思想：ICLR 2026 的 Frequency Entropy 论文把 iRoPE 描述为两项组合：层间交错 RoPE/NoPE，以及按比例缩放 RoPE 旋转角。

## 67.5 Llama 4 的 10M context claim 能证明什么

中心思想：Meta 发布说明对 Scout 作了几项披露：其预训练和后训练长度为 256K；mid-training 使用专门数据集开展长上下文扩展；发布时宣称输入 context 可达 10M。

### 67.5.1 训练长度、mid-training 扩展与输入窗口

中心思想：Meta 发布说明对 Scout 作了几项披露：其预训练和后训练长度为 256K；mid-training 使用专门数据集开展长上下文扩展；发布时宣称输入 context 可达 10M。

### 67.5.2 针尖与长代码 NLL 的证据范围

中心思想：Meta 发布页提到针尖检索结果，以及在 10M token 代码上累计 negative log-likelihood 的测量。这两类结果覆盖的是具体检索和语言建模视角。

### 67.5.3 任务级有效长度应按位置与证据结构分层

中心思想：要判断某一长度对某项任务是否有效，至少同时记录：

## 67.6 路径计算、缓存与失败边界

中心思想：若每四层中三层使用长度为 $w$ 的局部 chunk attention、一层读取完整的 $n$ token 前缀，且执行后端能利用局部结构，则一个四层组的 attention 工作量可粗略写成：

### 67.6.1 局部层与全局层的计算账本

中心思想：若每四层中三层使用长度为 $w$ 的局部 chunk attention、一层读取完整的 $n$ token 前缀，且执行后端能利用局部结构，则一个四层组的 attention 工作量可粗略写成：

### 67.6.2 chunk mask 不等同于 KV eviction

中心思想：注意力 mask 控制某层本次计算读取哪些 key/value；cache 策略决定历史 K/V 是否保留、淘汰或压缩。Meta 参考实现按 token 位置写入 K/V，并把截至当前位置的缓存前缀交给 attention；当一次调用处理多个 token 时，局部或全局 mask 再限定可见范围。

### 67.6.3 把位置、训练与运行时故障分开定位

中心思想：超长输入退化可能来自不同层面：位置相位外推不稳、训练样本没有教会模型使用远处证据、global attention 对大量 key 分配不当、cache/runtime 对输入施加限制，或评测任务只测到了简单检索。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
