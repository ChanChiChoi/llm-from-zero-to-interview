# 第 77 章：# DeepSeek-V4：百万上下文配置与推理实现 章节大纲

## 本章中心思想

本章围绕该章中心问题展开，具体小节与知识范围见下。

## 小节中心思想与知识范围

## 77.1 先确定模型与来源版本

中心思想：“DeepSeek-V4”在报告、模型配置和后续 checkpoint 中对应不同证据对象。本章的层配置、Table 7 结果和 FLOPs/KV 估算来自 2026-04-26 的 DeepSeek-V4 技术报告 v1；Pro preview 的配置与参考实现链接锁定在同一个 Hugging Face revision。

### 77.1.1 V4 preview 报告定义模型规模与百万窗口

中心思想：技术报告将 Pro 定义为 1.6T 总参数、49B 激活参数，将 Flash 定义为 284B 总参数、13B 激活参数；两个 preview 模型的上下文窗口都是 1M token。

### 77.1.2 固定配置与参考代码是指定版本的实现证据

中心思想：Pro preview 的固定 config.json 暴露 `num_hidden_layers`、`index_topk`、`sliding_window`、`compress_ratios`、`q_lora_rank` 和 MoE 配置。

### 77.1.3 Pro-0813 与 preview 需要分开记账

中心思想：官方 Pro-0813 模型卡 将它标为 superseding preview 的正式发布，并说明它沿用 preview 结构、附带 DSpark draft head。

## 77.2 Flash 与 Pro 的逐层配置怎样兑现混合注意力

中心思想：第 74 章解释了 CSA/HCA 分别怎样压缩和读取历史；这里看它们如何被放进具体模型的层表。两种 preview 模型都采用 $m=4$ 的 CSA、$m'=128$ 的 HCA 和 $128$ token 的局部窗口，但层数、CSA top-k、query heads 与 MoE 容量不同。

### 77.2.1 Flash：前两层走纯 SWA，后续交错 CSA 与 HCA

中心思想：Flash 的 43 个 Transformer 层中，最初 2 层使用纯 Sliding Window Attention，其余层交错使用 CSA 和 HCA。

### 77.2.2 Pro：两层 HCA 起步，随后交错 CSA 与 HCA

中心思想：Pro 的 61 个 Transformer 层先放置 2 个 HCA 层，后续交错 CSA/HCA。其 CSA top-k 上限为 $1024$，HCA 压缩率仍为 $128$，局部窗口仍为 $128$；相比 Flash，Pro 的 query heads 增至 $128$，query compression dimension 为 $1536$。

### 77.2.3 把压缩比例换算成一百万 token 时的候选规模

中心思想：在接近配置上限的 $1{,}048{,}576$ 个位置处，按序列维压缩比例估算，CSA 约有 $1{,}048{,}576/4=262{,}144$ 个全局压缩候选；每 query 的主 attention 至多选择 Flash 的 $512$ 个或 Pro 的 $1024$ 个压缩条目。

## 77.3 百万 token 窗口和百万 token 检索成绩是两类证据

中心思想：Pro 固定配置的 `max_position_embeddings=1048576` 对应报告所称的 1M 窗口。这个字段描述模型配置允许的序列长度；它本身不是检索质量指标。

### 77.3.1 `max_position_embeddings` 描述配置容量

中心思想：设置一个 million-token position embedding 上限，表明模型和实现为该序列长度预留了位置处理能力。读者仍要问：给定任务需要找什么信息，证据离 query 多远，有多少干扰项，评测判定规则是什么。

### 77.3.2 按报告原指标比较 MRCR 1M 与 CorpusQA 1M

中心思想：DeepSeek-V4 技术报告 v1 Table 7 的长上下文分数如下；分数口径保留报告原名，不将其改写成百分比准确率。

### 77.3.3 128K 之后的下降限制“百万上下文”结论

中心思想：报告指出，Pro 的 MRCR 检索表现到 $128\text{K}$ 较稳定，超过这一长度后出现下降；在 $1\text{M}$ 处仍能在报告的比较中保持有竞争力的分数。

## 77.4 资源节省要按基线和精度拆开解释

中心思想：技术报告分别给出相对 DeepSeek-V3.2 的单 token FLOPs/KV cache 估算，以及相对 BF16 GQA8 baseline 的缓存比例。

### 77.4.1 V3.2 对照是模型级单 token FLOPs 与 KV 估算

中心思想：在 $1\text{M}$ token 设置下，报告估算 V4-Pro 使用 DeepSeek-V3.2 单 token inference FLOPs 的 $27\%$、KV cache 的 $10\%$；V4-Flash 分别为 $10\%$ 和 $7\%$。

### 77.4.2 BF16 GQA8 的约 2% 使用另一种缓存基线

中心思想：报告还以 BF16、GQA8、head dimension $128$ 的注意力配置为缓存 baseline，称 V4 系列在 1M 场景下 KV cache 约为该基线的 $2\%$。

### 77.4.3 压缩率之外还有混合精度和索引计算

中心思想：V4 将 KV 中 RoPE 相关维度存为 BF16，其他维度存为 FP8；报告称这种混合表示相较全 BF16 的 KV cache 几乎减半。Lightning Indexer 计算采用 FP4，MoE routed expert weights 也使用 FP4。

## 77.5 异构 KV cache 保存不同更新规则的状态

中心思想：混合层的 cache 不再是每层相同长度、每 token 固定字节数的一块数组。DeepSeek-V4 报告把 cache 分成 CSA/HCA 的 classical KV 和保存 SWA/未完成压缩 token 的 state cache；Lightning Indexer 还有维度不同的 key。

### 77.5.1 主 KV 与 state cache 的条目和更新规则不同

中心思想：CSA/HCA 的压缩条目在压缩块完成后进入主 KV cache；indexer 保存自己的检索 key；SWA state cache 保留最近的原始 token KV；当前块中还不足以形成压缩条目的 token 和 hidden states 必须留在 tail buffer。

### 77.5.2 LCM 对齐块把两种压缩流放入共同布局

中心思想：报告用 $\mathrm{lcm}(m,m')$ 个原始 token 作为 CSA/HCA 主 cache 的对齐跨度。V4 取 $m=4$、$m'=128$ 时，$\mathrm{lcm}(4,128)=128$：每个跨度包含 $32$ 个 CSA 压缩条目和 $1$ 个 HCA 压缩条目。

### 77.5.3 前缀缓存复用到完整块，窗口状态另行管理

中心思想：报告的 on-disk cache 可以复用已经完成的 CSA/HCA 压缩条目。若共享前缀末尾落在未完成压缩块中，那一段原 token state 并未作为压缩条目存入磁盘，恢复时仍须重算。

## 77.6 固定实现和框架案例展示结构之外的执行条件

中心思想：论文告诉我们设计和报告估算，固定参考代码让读者检查模型实现路径，而框架 SGLang v0.5.20 release 与 PR 描述某些 GPU 与 workload 下的实测。

### 77.6.1 固定参考实现把配置连接到模型与 kernel 文件

中心思想：Pro preview 固定 revision 下的 `inference/model.py` 中，attention 按 `compress_ratios[layer_id]` 选择层路径，并为 CSA 路径配置 indexer；`inference/kernel.py` 提供 FP4/FP8 GEMM、稀疏 attention 与 Sinkhorn 相关 kernel。

### 77.6.2 SWA 分支点缓存的收益绑定共享前缀负载

中心思想：SGLang v0.5.20 的 unified-tree PR #34565 为共享前缀请求保留 SWA 状态的分叉点。在 DeepSeek-V4-Flash-0731 的一个内部 shared-prefix 模拟中，64 条请求分成 8 组，每组共享 24,576 token 的 system prompt，question 为 8,192 token、输出 128 tok…

### 77.6.3 B200 kernel 与 SM120 serving 数字不能合并成一个加速倍数

中心思想：SGLang v0.5.20 release 报告，B200/SM100-103 上的 TRT-LLM CSA/HCA attention kernel 相对 FlashMLA，prefill 约 $1.2\times$、decode 约 $1.45\times$；对应 PR #30805 的 FP8、TP=1 kernel 级比较，不是模型端到端延迟。

## 77.7 用四种证据分别回答四个问题

中心思想：读到“支持百万上下文”时，先分别问配置允许多长、指定任务上检索如何、相对哪个 baseline 节省资源、哪个引擎和 workload 下测得什么延迟。V4 的公开证据说明：一套具体的 CSA/HCA 层表、局部窗口、低精度、缓存布局和服务内核共同支撑了长上下文；报告没有把百万窗口、任意任务的质量保证和通用线上速度合成一个结论。

### 77.7.1 配置、质量、资源和延迟不能互相代替

中心思想：最大位置数是配置事实；MRCR/CorpusQA 是模型在指定评测条件下的质量结果；FLOPs/KV 比例是相对基线的报告估算；SGLang PR 数字是指定硬件和负载的框架性能报告。

### 77.7.2 将机制、服务和版本问题交回相应章节

中心思想：CSA/HCA 的压缩与读取机制回到第 74 章；mHC、MoE 和 V4.1-Flash 分别见第 78 章、第 21 章和第 81 章。KV cache 账本可接读第六册第 3 章，PagedAttention 和引擎性能测试可接读第二十四册第 17 章与第 53 章。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
