# 第 94 章：Kimi K2.7 Code：稀疏 MoE、MLA、INT4 与长程编码证据 章节大纲

## 本章中心思想

Kimi K2.7 Code 被发布为面向编码任务的模型。它的模型卡称其建立在 Kimi K2.6 之上，固定 revision 的配置又公开了 MoE、MLA、长上下文和量化字段。

## 小节中心思想与知识范围

## 94.1 固定模型对象，先分开四类证据

中心思想：研究模型结构时，模型名称、产品路由和某次评测中的系统结果经常出现在同一页面。本章固定到 Moonshot AI 在 Hugging Face 发布的 Kimi-K2.7-Code revision 74797c9c62378b951a1f6fcf5c4631024e9b8bef，并以该 revision 的模型卡和 `config.json` 为主要对象。

### 94.1.1 固定 revision 的 K2.7 Code 模型对象

中心思想：固定模型卡将 Kimi K2.7 Code 描述为 coding-focused agentic model，并列出参数、专家、注意力和上下文字段。该 revision 的模型卡和同一 revision 的配置使这些字段可以固定复查。

### 94.1.2 “Built upon K2.6”与“same architecture”各说到哪里

中心思想：K2.7 Code 模型卡称它 built upon Kimi K2.6；同一 revision 的部署指南称 K2.7 Code 与 K2.5/K2.6 采用相同架构。

### 94.1.3 架构字段、权重格式、后训练主张与评测结果

中心思想：先把页面上的句子分层。MoE、MLA 和层数属于架构信息；INT4 属于权重表示；模型卡所说的思考 token 使用量变化属于发布方的模型行为主张；coding benchmark 则是任务与运行系统共同产生的结果。

## 94.2 从公开字段还原稀疏 MoE 主干

中心思想：Kimi K2.7 Code 的公开主干是 Transformer 上的稀疏专家模型。模型卡给出总参数与激活参数、层数、专家池大小和每 token 选择数；配置文件提供相应字段。

### 94.2.1 总参数、激活参数与主干层字段

中心思想：固定模型卡报告约 $1T$ total parameters、$32B$ activated parameters、$61$ 层和 $1$ 个 dense layer。

### 94.2.2 一个代码 token 的 top-k 路由过程

中心思想：把一段代码中的一个位置当作当前教学对象，记它进入 MoE 层时的隐藏表示为 $h_t$。一般的 top-k MoE 会先用 router 对专家候选打分，只把 $k$ 个被选中的专家送入本次计算，再根据路由权重合并它们的输出。

### 94.2.3 Routed experts 与 shared expert 的计数关系

中心思想：模型卡把 $8$ 个 routed selections 与 $1$ 个 shared expert 分别列出。前者是 router 从 routed expert pool 选出的稀疏分支计数；后者是配置中另外声明的 shared expert 数量。

### 94.2.4 Active 参数不等于驻留权重、FLOPs 或延迟

中心思想：一个 token 只经过部分 routed experts，可以减少专家分支上该 token 实际执行的计算；但其他专家参数仍是模型的一部分，部署时还要决定如何存放、分片或调度。

## 94.3 MLA 与长上下文配置

中心思想：模型卡将 K2.7 Code 的注意力标为 Multi-head Latent Attention（MLA），配置文件还公开查询与 KV 低秩维度、RoPE 与 non-RoPE 头维度。

### 94.3.1 q 与 KV 低秩维度分别描述什么

中心思想：配置给出 `q_lora_rank` = $1536$、`kv_lora_rank` = $512$、`qk_nope_head_dim` = $128$、`qk_rope_head_dim` = $64$、`v_head_dim` = $128$。

### 94.3.2 低秩 KV 表示如何改变历史状态路径

中心思想：在标准多头注意力中，生成下一个 token 时需要读取先前各 token 的 key/value。MLA 的一般设计把 key/value 投影到一个共享的低秩 latent，并在读取阶段通过投影关系计算注意力；DeepSeek-V2 还将 RoPE 位置信息解耦到一条较小的 key 路径，以免位置旋转破坏低秩压缩结构。

### 94.3.3 256K 和 YaRN 是上下文配置，不是质量承诺

中心思想：模型卡列出 $256K$ context，配置中 `max_position_embeddings` = $262{,}144$，并将 `rope_scaling` 标为 `YaRN`、`factor` = $64$、`original_max_position_embeddings` = $4{,}096$。

### 94.3.4 从维度字段到实际 cache 账本还缺什么

中心思想：K2.7 的 rank 和头维度能帮助重建 MLA 的表示形状，但要计算实际显存，还需知道运行时缓存了哪些张量、采用何种 dtype、是否分块分页、采用什么 batch 与并发策略，以及工作区和权重如何驻留。

## 94.4 Native INT4：从名称读到配置

中心思想：“Native INT4”听起来像是整个 checkpoint 都由四位权重组成，但固定配置呈现了更细的选择：量化规则指向一类线性层，有分组粒度和对称量化字段，并列出多类被忽略的参数名模式。

### 94.4.1 模型卡的 native INT4 声明

中心思想：固定模型卡称 Kimi K2.7 Code 使用与 Kimi K2-Thinking 相同的 native INT4 quantization method。该句能说明发布方如何描述 checkpoint 的量化路线，不能独自说明每个权重张量的位宽、量化误差、runtime 计算精度或所有推理后端都采用相同实现。

### 94.4.2 group_size、symmetric 与 pack-quantized 配置

中心思想：配置文件的 `quantization_config` 标记 `quant_method` = `compressed-tensors`、`format` = `pack-quantized`，量化目标为 `Linear`。

### 94.4.3 ignore 列表与 bfloat16 dtype 字段

中心思想：同一配置的 `ignore` 列表包含匹配 `self_attn`、`shared_experts`、若干 `mlp` projection、`lm_head`、`vision_tower` 和 `mm_projector` 的命名模式。

### 94.4.4 总参数量不直接给出 checkpoint 和显存大小

中心思想：用总参数量乘四位再除以八，只能得到“所有参数都紧密打包为四位”这一人为假设下的原始权重数据量下界。K2.7 的配置有显式 ignore 模式，真实 artifact 还会受量化元数据、packing、切片对齐和文件容器影响；加载后还要考虑运行缓存、临时 buffer 与并发。

## 94.5 “Code”与长程编码结果的证据边界

中心思想：K2.7 Code 的编码定位很重要，但它属于模型发布与任务评价层。模型卡称其建立于 K2.6 之上，并报告思考 token 用量变化和多个编码基准分数；这些结果有助于描述发布方展示的任务表现，却不能单独说明结构为何有效。

### 94.5.1 Coding-focused 与 built upon K2.6 不是架构变更说明

中心思想：coding-focused 描述模型面向的任务，built upon K2.6 描述发布方给出的开发关系。它们都没有指出是新增了什么 Transformer 模块。

### 94.5.2 Coding benchmark 数值必须带上运行条件

中心思想：模型卡给出了三项 K2.6 与 K2.7 Code 的编码任务对照：

### 94.5.3 约 30% 思考 token 下降不能归因于架构

中心思想：模型卡另称思考 token 用量相较 K2.6 约减少 30%。所查材料没有在这项摘要旁给出足以完全复算的任务分母、样本构成或逐任务统计；也没有区分架构、数据、后训练、提示、harness 和停止规则的影响。

## 94.6 沿一个代码 token 复走结构路径

中心思想：下面用一个明确标为教学设定的代码片段走查单个 token。它展示公开 MoE/MLA 字段可以怎样放进 Transformer 计算路径，不对应 K2.7 Code 的实际隐藏状态、router 输出或模型运行记录。

### 94.6.1 当前 token 的表示与历史注意力信息

中心思想：假设输入中某个代码位置已经变成 token ID，并在第 $t$ 个位置形成隐藏向量 $h_t$。进入注意力模块后，模型从当前表示产生 query，并读取历史位置所保留的注意力状态。

### 94.6.2 从 hidden state 经过 top-8 与 shared expert

中心思想：注意力输出传到 MoE 子层后，router 面对 $384$ 个 routed expert 候选。按固定配置，每个 token 的 routed 选择数为 $8$；模型卡还单独列出 $1$ 个 shared expert。

### 94.6.3 把主干结构、权重表示和 Agent 执行收在不同层

中心思想：走完这条路径后，可以把结论放回各自层级：MLA 改变历史键值信息的表示；MoE 让 token 只经由部分专家分支；INT4 schema 描述 checkpoint 中一部分线性权重如何编码。

## 94.7 参考资料

中心思想：本节说明该主题的中心问题、关键概念及其与相邻部分的边界。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
