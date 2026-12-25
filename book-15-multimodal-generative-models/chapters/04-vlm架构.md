# 第 4 章：VLM 架构

假设企业要做一项合同检查：用户上传三页扫描件，要求找出付款期限超过 60 天的条款，并返回页码、原文和位置。这个任务能帮我们看清视觉语言模型（vision-language model，VLM）的架构责任：图片要先变成可供语言模型读取的视觉表示；连接模块要决定保留多少视觉信息、放到哪里；语言模型再据此生成结果。最后还要核对数字、页码和原图区域，不能因为答案通顺就算正确。

一条常见的数据路径是：

~~~text
图片与预处理
    -> vision encoder
    -> 视觉特征（visual features）
    -> connector / projector / query bridge
    -> 多模态上下文
    -> language model
    -> 文本、结构化字段或工具参数
~~~

这里的视觉编码器（vision encoder）负责把像素变成特征，连接器（connector）负责让这些特征进入语言模型，大语言模型（large language model，LLM）负责按问题继续生成。视觉 token 是特征序列中的一行表示，不是图片里的文字 token；它是否能被语言模型看到，取决于连接方式和掩码。

本章围绕合同检查这条请求，回答以下工程问题：

1. 视觉信息在哪里与语言交互。
2. 视觉 token 是直接保留、压缩还是按需查询。
3. 多图和多轮对话如何保持图片边界。
4. 视觉 token 如何进入语言模型的位置和 mask。
5. 训练目标如何让模型真正依赖视觉输入。
6. 预算、延迟和细节保真之间如何取舍。
7. 如何用反事实和证据检查区分“会生成”与“使用了图片”。

## 4.0 研究对象、资料与边界

### 4.0.1 本章讨论的架构家族

同一张合同页可以沿不同路线进入语言模型。下面先给路线起名，后文再让同一份输入分别经过它们：

1. 前缀拼接（prefix / token concatenation）：把投影后的视觉 token 放入语言序列。
2. 交叉注意力（cross-attention）：在语言模型层内让文本隐状态（hidden state）查询视觉特征。
3. 查询桥接（query bridge）：用少量可学习查询（query）从大量视觉特征中提取语言相关信息。
4. 重采样（resampling）：用固定数量的潜在向量（latent）压缩变化长度的视觉输入。

路线可以组合，名称也不能代替实现检查。例如，重采样器可以先缩短视觉 memory，再由语言层的交叉注意力读取它；查询桥接模块也可以把输出作为前缀 token。比较系统时要画出真实的数据路径，核对每一步的输入、输出长度、训练参数和访问范围。

多模态指令微调（multimodal instruction tuning）的完整数据清洗、对话模板（chat template）设计和安全样本会在下一章展开。本章会解释它们需要满足的输入和损失（loss）契约，但不把数据工程全部提前展开。

### 4.0.2 资料层级

| 资料类型 | 可以支持 | 不能自动支持 |
| --- | --- | --- |
| LLaVA（Large Language and Vision Assistant）、Flamingo、BLIP-2 等原始论文 | 论文中的模块、训练阶段和实验 | 当前产品版本的私有 connector |
| 官方模型卡或实现 | 特定版本的 placeholder、processor 和张量行为 | 所有部署路径都相同 |
| 课程讲义与技术教程 | 逐步解释方式、shape 追踪和工程问题入口 | 普遍事实或跨模型性能结论 |
| 本章教学代码 | shape、预算和 mask 算术 | 真实图片理解、幻觉率和安全性 |

论文中的“能够完成视觉问答”应绑定论文数据集、模型版本和评估协议。它不等于在用户的扫描合同、工业相机或低资源语言上已经可靠。

### 4.0.3 初学者先建立两个区别

第一，图像占位符只是对话里的“这里有一张图”标记，后面真正送入模型的可能是几百个视觉向量。训练时，图片通常作为条件输入；监督目标主要是助手应该生成的答案。把输入与答案的责任混在一起，可能造成错位的 loss 或让模型学会复述提示内容。

第二，连接器负责接通和整理视觉特征，不会凭空补回已经丢失的信息。若压缩后合同里的“60”变成看不清的笔画，后面的语言模型不能仅靠更流畅的表达恢复原图证据。架构只能规定信息怎样流动，效果仍要靠目标任务上的测试确认。

### 4.0.4 专家要记录的 VLM 契约

把三页合同送进训练或服务时，至少应能回答五组问题：

1. **图片怎样变成输入？** 记录 processor 版本、颜色/裁剪/缩放规则、每页的视觉特征 shape、数据类型和顺序。
2. **页面怎样进入语言模型？** 记录 connector 类型、压缩前后长度、hidden size、视觉 token 与语言 token 的位置关系。
3. **模型能看见哪一页？** 记录 image id、placeholder 到图片对象的映射，以及因果 mask 和跨注意力 mask。
4. **模型在学什么？** 记录冻结哪些模块、训练哪些模块、哪些答案 token 参与 loss，以及每条样本实际监督 token 数。
5. **服务怎样验收？** 记录上下文与延迟预算、页码和区域引用检查、权限规则，以及模型答错时怎样定位到预处理、视觉编码、连接器、语言生成或后处理。

这份契约把排查与训练需要的信息放在一起。面试官追问页码错位、压缩成本或图中文字权限时，工程师可以沿着真实数据路径解释。

## 4.1 VLM 解决什么问题

### 4.1.1 从相似度到生成

先看两个系统对同一份合同的不同任务。检索系统可以从“付款条款”“保密条款”“终止条款”等候选描述中挑出最像图片的一项；它返回匹配分数或排序。合同问答系统则要回答“哪一页的付款期限超过 60 天”，并生成数值、页码和引用区域。前者与 CLIP 的图文相似度任务相近，后者需要按图片和问题逐步生成文本。

CLIP 把图像和文本映射到同一个向量空间。若两个向量已经做 $L_2$ 归一化，它们的点积就是余弦相似度：

~~~math
s(x,y)=v(x)^\top t(y),
~~~

系统可以据此给候选文本排序。这个分数能回答“哪条候选更匹配”，却没有单独给出付款天数、页码和原文区域。视觉语言模型需要在图片和问题的条件下逐 token 生成回答：

~~~math
p_\theta(y_{1:T}\mid x,q)
=\prod_{t=1}^{T}
p_\theta(y_t\mid y_{1:t-1},x,q),
~~~

其中 $x$ 是图片或图片集合，$q$ 是用户问题，$y$ 是生成的回答。每生成一个答案 token，语言模型都要基于此前的答案以及当前可访问的视觉表示和问题继续计算。视觉编码器与连接器的责任，是把 $x$ 变成这条生成路径能读取的条件。

| 系统 | 对合同页做什么 | 应检查什么 |
| --- | --- | --- |
| CLIP 双塔 | 给候选条款或页面打相似度分数并排序 | 相关页面是否进入前 $K$，召回率和排名 |
| VLM | 生成期限、比较结果、页码或结构化字段 | 数值准确率、区域引用支持率、证据不足时的拒答 |

VLM 可以使用 CLIP 视觉塔，但生成能力不是由 CLIP 相似度自动提供的。两种系统的任务和评估分母不同，不能只比较一个分数。

### 4.1.2 一次视觉问答的计算路径

对合同扫描件，原始输入不只是提示词里的一个图片标记。图像处理器（processor）按具体模型配置处理尺寸、通道、裁剪和像素数值；文本侧把问题整理成模型训练时使用的对话格式。随后视觉塔处理图片，连接器整理视觉特征，语言模型读取条件并逐 token 生成答案。不同 processor 和 checkpoint 的处理规则可能不同。

~~~text
合同页像素 ──> processor ──> vision encoder ──> 视觉特征
                                              │
用户问题 ──> tokenizer / chat template ─────┤
                                              ↓
                              connector / 多模态上下文
                                              ↓
                                  language model
                                              ↓
                           天数 + 页码 + 区域引用
~~~

在接口层，图文消息通常作为带类型的内容交给 processor。Transformers 的官方示例会同时返回文本 token、注意力掩码、像素张量和模型所需的图像网格字段；这是该框架的接口示例，不代表所有模型使用相同字段。[Transformers 多模态 chat template](https://huggingface.co/docs/transformers/chat_templating_multimodal)

视觉和文本可以在输入 embedding 层拼接，也可以在语言层通过 cross-attention 交互。差别是视觉向量放在主序列里，还是保存在独立 memory 里供文本查询；这会改变上下文长度、每层计算以及多图 mask 的实现。

### 4.1.3 不能把流畅回答当作视觉证据

合同问题会被语言先验误导：常见条款可能是 30 天，但用户上传的页面也许写了 90 天。模型如果只复述常见模式，答案仍可能非常流畅。要检验它是否使用了目标页面，可以在固定问题下做反事实对照：

1. 把原图换成付款期限相反的页面，检查答案是否随关键数字变化。
2. 遮住期限数字，检查模型是否降低把握或请求更清晰的局部图。
3. 交换三张页面顺序，检查页码和条款归属是否跟着页面对象走。
4. 提供与问题无关的图片，检查模型是否仍编造看似合理的答案。

同时保存原图、处理后图片、模型回答和页码/区域标注。如果答案对关键数字或页面变化不敏感，应先排查 placeholder 绑定、预处理与视觉细节，再检查连接器是否压缩掉关键信息、训练样本是否让语言先验占主导。反事实结果是诊断线索，不单独证明具体根因。

## 4.2 三段式结构与张量形状契约（shape contract）

### 4.2.1 Vision encoder 输出

先把一页扫描件送进视觉编码器。为便于记账，假设一页最终变成 576 个位置，每个位置有 1024 个数值；这是教学用 shape，不是某个模型的配置。可以把它想成一张有 576 行、每行 1024 个特征值的表：行数表示保留多少个视觉位置，列数表示每个位置用多少维特征描述。

一批图片的通用写法是：

~~~math
Z_v\in\mathbb{R}^{B\times N_v\times d_v}.
~~~

$B$ 是批大小（batch size），$N_v$ 是每张图片的视觉位置数，$d_v$ 是每个位置的视觉隐藏维度（hidden size）。全局向量输出可以看成 $N_v=1$；高分辨率、多裁剪或动态分辨率输入则可能带来更多或不同数量的位置。

### 4.2.2 Projector

视觉特征的通道数可能和语言模型输入宽度不同。假设视觉特征 shape 为 $[1,576,1024]$，语言模型每个输入向量需要 4096 个数值。线性 projector 对 576 行逐行做同一组通道映射，得到 $[1,576,4096]$：行数不变，只把每行宽度从 1024 改成 4096。它不会自动把 576 个位置压成更少位置。

用矩阵写，这个逐行映射为：

~~~math
H_v=Z_vW_p+b_p,\qquad
W_p\in\mathbb{R}^{d_v\times d_l},\qquad
H_v\in\mathbb{R}^{B\times N_v\times d_l}.
~~~

带偏置时，参数量为：

~~~math
N_{\mathrm{proj}}=d_vd_l+d_l.
~~~

代入教学数字，$1024\times4096=4{,}194{,}304$ 个权重，加 $4096$ 个偏置，共 $4{,}198{,}400$ 个参数。这只计算线性层，不含视觉塔、语言模型、激活和优化器状态。LLaVA 原论文把视觉网格特征投影到语言模型词向量宽度，再将视觉向量放进输入序列；这是一个具体的线性 projector 设计，不是所有 VLM 的默认实现。[LLaVA 原论文](https://arxiv.org/abs/2304.08485)

### 4.2.3 序列长度

在前缀路线里，视觉向量会占用语言模型的主序列位置。假设三页合同每页有 576 个视觉位置，问题和模板含 512 个普通文本 token，另外保留 8 个边界或控制 token，那么语言模型要处理 $3\times576+512+8=2{,}248$ 个位置。这个计数不含已被视觉向量替换的图片占位符。

一般情况下，若每条样本有 $I$ 张图片，每张图有 $N_v$ 个视觉 token，文本 token 数为 $T_{\mathrm{text}}$，特殊 token 数为 $T_{\mathrm{special}}$，直接拼接长度为：

~~~math
T_{\mathrm{total}}
=T_{\mathrm{text}}+I N_v+T_{\mathrm{special}}.
~~~

若每张图片的 token 数不同，则使用各图长度求和：

~~~math
T_{\mathrm{total}}
=T_{\mathrm{text}}+\sum_{i=1}^{I}N_{v,i}+T_{\mathrm{special}}.
~~~

因此批次整理器（collator）必须知道每张图片对应多少视觉位置。对动态分辨率输入，不能用固定的单个 placeholder 数量估算真实序列长度。

### 4.2.4 语言模型输入的两种形状

前缀路线把视觉向量和文本向量放到同一条主序列里，形状类似：

~~~math
H_{\mathrm{input}}\in\mathbb{R}^{B\times T_{\mathrm{total}}\times d_l}.
~~~

交叉注意力路线则让文本主序列和视觉 memory 分开保存。文本位置继续构成语言主序列：

~~~math
H_{\mathrm{text}}\in\mathbb{R}^{B\times T_{\mathrm{text}}\times d_l},
~~~

视觉位置另存在 memory 中：

~~~math
M_v\in\mathbb{R}^{B\times N_m\times d_m}.
~~~

$N_m$ 是压缩或整理后的视觉 memory 长度，$d_m$ 是 memory 的通道宽度。文本在语言层计算时可查询 memory，因此视觉位置不必全部计入文本主序列；代价是需要专门的交互层、投影和 mask。

### 4.2.5 训练目标

模型可以把图片作为输入条件，但训练时通常希望它只生成助手回答。把合同问答写成 token 序列，标签可能类似：

~~~text
input:  [用户问题, 图片条件, 助手, 第 3 页, 90 天, 引用区域, 结束]
label:  [忽略,     忽略,     忽略, 第 3 页, 90 天, 引用区域, 结束]
~~~

设整条输入序列共有 $T$ 个位置。标签掩码（label mask）用 $m_t=1$ 表示位置 $t$ 参与回答损失，用 $m_t=0$ 表示不参与。典型的监督微调损失（supervised fine-tuning loss）可以写成：

~~~math
L_{\mathrm{sft}}
=-\frac{1}{N_{\mathrm{valid}}}
\sum_{t=1}^{T}
m_t\log p_\theta(y_t\mid y_{1:t-1},x,q),
\qquad
N_{\mathrm{valid}}=\sum_{t=1}^{T}m_t.
~~~

$N_{\mathrm{valid}}$ 是真正有监督的助手 token 数。若它为 0，平均损失没有定义，样本应被拒绝或跳过，不能以零损失混进 batch 平均。实际框架常用 ignore index（例如 -100）跳过不监督位置，并按模型接口处理标签右移。

注意力掩码（attention mask）和标签掩码是两件事：前者决定一个位置能读取哪些输入，后者决定哪个位置要预测。视觉特征可以参与 attention，却通常不是这条答案生成目标里的 label。

## 4.3 Prefix 拼接：LLaVA（Large Language and Vision Assistant）风格路线

### 4.3.1 基本数据流

沿用前面的教学输入，一页合同经过视觉塔得到 $[1,576,1024]$ 的特征。Projector 把每个位置的宽度从 1024 映射到语言模型需要的 4096，得到 $[1,576,4096]$。视觉位置仍有 576 个，随后它们和问题文字的向量放进同一条语言序列：

~~~text
合同页 -> vision encoder -> 576 个视觉向量 -> projector -> 576 个语言宽度向量
问题   -> tokenizer     -> 问题向量
两组向量按模型模板排列 -> language model -> 回答
~~~

LLaVA 原论文是这条路线的一个实例：它使用 CLIP ViT 网格特征，经可训练线性层投影到语言模型词向量维度，再把投影结果作为视觉 token。论文的训练分阶段进行：先冻结视觉塔和语言模型训练投影层，再冻结视觉塔、联合训练投影层和语言模型。这是 LLaVA 的公开方案，不是所有 prefix 架构的默认配方。[LLaVA 原论文](https://arxiv.org/abs/2304.08485)

### 4.3.2 Prefix 路线如何获得跨模态交互

把视觉向量放进语言序列后，生成答案的 token 通过因果自注意力读取它们。以“第几页的付款期限超过 60 天”为例，视觉 token 必须排在模型可以看见的位置；若图片向量被放到回答之后，因果掩码可能会阻止答案读取它们。

对 decoder-only 模型，位置 $t$ 的新状态只汇总当前允许看到的前序位置：

~~~math
h_t^{(l+1)}
=\mathrm{Block}^{(l)}(h_{1:t}^{(l)}).
~~~

这里的 $h_{1:t}^{(l)}$ 表示第 $l$ 层从位置 1 到位置 $t$ 的上下文；因果 mask 决定其中哪些位置实际可见，序列里既可以包含视觉向量，也可以包含文本向量。接入成功的检查点不是“提示词里出现了图片标记”，而是回答位置确实能读到正确图片对应的视觉向量。

### 4.3.3 Prefix 路线的优点

1. 可以复用现成的仅解码器语言模型，数据路径也比较直观。
2. 视觉 token 与文本 token 在同一主序列中参与多层自注意力。
3. 先训练连接器、再做图文指令微调，是一条可验证的训练路线。

这些优点说明实现和训练路径清晰，不代表视觉特征一定被模型有效利用；还要测试 OCR、计数、空间关系和多图归因。

### 4.3.4 Prefix 路线的代价

1. 每个视觉位置都占用主序列长度；高分辨率、多图和视频会迅速加长输入。
2. 输入更长会增加语言模型的 prefill 工作量，并影响上下文预算和 KV cache。
3. 图像边界、顺序和占位符展开必须和真实视觉特征保持对应。
4. 若视觉特征在进入语言模型前已被压缩或预处理损伤，小字和局部关系可能难以恢复。

### 4.3.5 图像占位符（placeholder）不是视觉 token

用户消息中的一个 placeholder 表示“这里有一个图片对象”。它不保证底层只有一个视觉位置。实际 processor 可能把这个标记扩展成许多视觉特征占位符，再把编码后的特征放到这些位置；扩展规则由具体模型的 processor 决定。[Transformers 多模态模板说明](https://huggingface.co/docs/transformers/chat_templating_writing)；[vLLM 多模态数据处理说明](https://docs.vllm.ai/en/v0.13.0/design/mm_processing/)

因此不能只用文本里一个 placeholder 的长度估算图像成本。服务入口还要校验图片对象、展开后的位置数、特征组数和插入位置彼此吻合。

### 4.3.6 Prefix 的多图序列

三页合同可以按页展开成：

~~~text
[page_1_start, page_1_visual_1 ... page_1_visual_N, page_1_end,
 page_2_start, page_2_visual_1 ... page_2_visual_M, page_2_end,
 page_3_start, page_3_visual_1 ... page_3_visual_K, page_3_end,
 question]
~~~

边界 token 或片段标识可以告诉模型哪些位置来自同一页，但它本身不会自动生成访问控制。模型仍需依靠位置、内容和训练学习页面归属；服务还要核对页码与特征组绑定，避免答案里的“第 2 页”实际引用了第 3 页。

## 4.4 Cross-Attention：让文本查询视觉 memory

### 4.4.1 基本计算

Prefix 把视觉向量放进语言序列；cross-attention 则把它们留在独立的视觉 memory 中。问“哪一页的付款条款超过 60 天”时，回答过程中的文本状态会向视觉 memory 发起查询，再把读到的信息带回语言状态。可以把它理解成读者翻看一份单独摆在桌上的页面：文本主序列不必复制整份页面内容，但模型需要专门的读取模块。这个类比只说明数据分开放置；真实读取由向量相似度和 softmax 权重计算。

用四个视觉位置做一个教学追踪：位置 1 是页眉，位置 2 是签署方，位置 3 是付款期限，位置 4 是签名。若当前文本状态正在生成“90 天”，它对四个位置计算的权重可能更偏向位置 3。下表的权重仅为说明“加权读取”的玩具值，不是模型测量：

| 视觉位置 | 页眉 | 签署方 | 付款期限 | 签名 |
| --- | ---: | ---: | ---: | ---: |
| 当前文本状态分配的权重 | 0.02 | 0.03 | 0.92 | 0.03 |

每个文本位置都有自己的查询向量；视觉位置提供键和值。单头计算的步骤是：先比较查询与各视觉键，再把分数换成总和为 1 的权重，最后按权重合并视觉值。先看它们的形状：文本状态 $H_{\mathrm{text}}$ 经 $W_Q$ 映射成查询，视觉 memory $M_v$ 经 $W_K$ 和 $W_V$ 映射成键和值。若单个注意力头（head）的宽度是 $d_h$，则 $W_Q\in\mathbb{R}^{d_l\times d_h}$，$W_K,W_V\in\mathbb{R}^{d_m\times d_h}$；查询 shape 为 $[B,T,d_h]$，键和值为 $[B,N_m,d_h]$。单头计算为：

~~~math
Q_{\mathrm{attn}}=H_{\mathrm{text}}W_Q,\qquad
K_{\mathrm{attn}}=M_vW_K,\qquad
V_{\mathrm{attn}}=M_vW_V.
~~~

若每个 head 的宽度为 $d_h$，则单头输出为：

~~~math
\mathrm{Attn}(H_{\mathrm{text}},M_v)
=\mathrm{softmax}
\left(
\frac{Q_{\mathrm{attn}}K_{\mathrm{attn}}^\top}{\sqrt{d_h}}
\right)V_{\mathrm{attn}}.
~~~

$H_{\mathrm{text}}$ 是文本状态，$M_v$ 是视觉 memory。多头实现会把注意力头分开计算，再合并结果；若 batch 大小为 $B$、文本位置数为 $T$、头数为 $H_a$、视觉 memory 长度为 $N_m$，逻辑分数张量的形状是：

~~~math
S_{\mathrm{cross}}\in\mathbb{R}^{B\times H_a\times T\times N_m}.
~~~

教学配置 $B=2$、$H_a=32$、$T=128$、$N_m=64$ 时，逻辑 score cell 数为 $2\times32\times128\times64=524{,}288$。如果用 FP32 完整保存这些分数，需要 2 MiB；融合实现可能分块计算而不物化整张矩阵，所以这只是逻辑矩阵账本，不是实测显存。Flamingo 的特定实现把 gated cross-attention 层插入冻结语言模型层之间；其零初始化门控用于控制新增视觉分支的初始影响。[Flamingo 论文 §3.1](https://arxiv.org/abs/2204.14198)

### 4.4.2 Cross-attention 的因果边界

多图问答里，同一个回答位置不一定应该读取所有页面。逐页摘要可以只允许读取当前页；跨页比较则需要读取三页。工程上要将图片级选择展开到对应页面的全部 memory token：

| 当前任务 | 页面 1 | 页面 2 | 页面 3 |
| --- | --- | --- | --- |
| 只回答第 1 页 | 允许 | 禁止 | 禁止 |
| 比较三页期限 | 允许 | 允许 | 允许 |

在 mask 中，允许的位置保留分数，禁止的位置在 softmax 前设为负无穷：

~~~math
A^{\mathrm{img}}_{t,i}=
\begin{cases}
0,&\text{允许访问图片 }i,\\
-\infty,&\text{禁止访问图片 }i.
\end{cases}
~~~

$i$ 表示图片 id。实际实现还要把这个规则广播到该图片对应的每个视觉位置。图片级 mask、文本因果 mask 和用户权限是不同的检查：第一个控制回答能看哪张图，第二个控制文本生成顺序，第三个控制用户是否有权访问文件。

### 4.4.3 Cross-attention 的优点

1. 视觉 memory 不必全部占用语言主序列。
2. 同一份视觉 memory 可以供多个文本位置读取。
3. 可以在指定语言层控制读取视觉信息的位置。
4. 适合需要把长文本序列与单独媒体 memory 分开管理的设计。

Cross-attention 让文本 query 按层/按需读取视觉 memory，适合长文本/多图/视觉 memory 固定长度且不想把所有视觉 token 拼入自回归上下文的情况；视觉 memory 可多 query 重复读、减少主序列长度/KV 增长。但代价是新增 cross-attention 层/参数/kernel，文本与视觉对齐依赖 query 表示和训练数据，视觉细粒度/位置信息可能被压缩；训练/推理需要 mask/cache/实现支持，不能只按“省 token”判断。比较 prefix/cross-attn/Q-Former/resampler 要看任务 (OCR/细粒度/多图/视频)、质量、上下文/KV/延迟/参数与训练成本，并用反事实/遮挡验证视觉证据被使用。

### 4.4.4 Cross-attention 的代价

1. 需要改造语言模型 block 或增加 adapter。
2. 每个交互层都要计算文本位置与视觉位置的匹配，逻辑分数规模随 batch、头数、文本长度和 memory 长度一起增长。
3. 视觉 memory 的 dtype、维度、缓存和 mask 需要单独管理。
4. 新加的读取路径要通过训练学会使用视觉证据；模块存在不等于回答可靠。

## 4.5 Query Bridge：Q-Former 的责任

### 4.5.1 为什么需要 query

如果一页高分辨率图片产生 576 个视觉位置，而下游预算只允许保留 32 个位置，可以用一组可学习 query 去读取视觉特征。为了看清机制，暂用 4 个视觉位置和 2 个 query 做玩具追踪：两个 query 都从全部视觉位置读取信息，输出仍只有两个向量。表里把其中一个读出的向量暂称为“期限相关摘要”，只是讲解标签；真实 query 不保证各自对应一个固定语义槽位。

| 查询前 | 可读取的视觉位置 | 查询后保留 |
| --- | --- | --- |
| query 1 | 页眉、签署方、期限、签名 | 一个向量 |
| query 2 | 页眉、签署方、期限、签名 | 一个向量 |

因此 query 数 $N_q$ 决定输出位置数，输入视觉长度 $N_v$ 可以更长。形式上，初始 query 和输出可以写为：

~~~math
Q_0\in\mathbb{R}^{B\times N_q\times d_q},\qquad
Q_1=\mathrm{CrossAttn}(Q_0,Z_v).
~~~

再用线性层把 query 输出宽度映射到语言模型输入宽度：

~~~math
H_{\mathrm{bridge}}=Q_1W_q+b_q,\qquad
H_{\mathrm{bridge}}\in\mathbb{R}^{B\times N_q\times d_l}.
~~~

### 4.5.2 Query 的信息瓶颈

BLIP-2 论文给出一个可核对的长度例子：视觉塔特征是 $257\times1024$，Q-Former 输出是 $32\times768$。送往语言模型的位置从 257 个变成 32 个，保留约 12.5% 的位置，减少约 87.5%；视觉通道宽度也从 1024 变成 768。这表示语言模型侧输入更短，不代表整个视觉计算量按同样比例下降，因为 Q-Former 仍然需要读取原视觉特征。[BLIP-2 论文 §3.1](https://arxiv.org/abs/2301.12597)

少量 query 可能足以保留场景主题，却可能遗漏密集合同中的数字、行列关系和坐标。压缩比例只能描述长度，不能代替 OCR、字段抽取和区域引用评估。

### 4.5.3 Query 的训练责任

Q-Former 不是无参数池化。以 BLIP-2 为例，它通过可学习 query、与视觉特征的交叉注意力，以及和文本相关的训练目标，学习把哪些视觉信息送到语言侧。论文先训练视觉—语言表示，再连接冻结语言模型训练视觉条件生成；这是该论文的两阶段做法，不是所有 query bridge 的固定训练顺序。[BLIP-2 论文 §§3.1–3.3](https://arxiv.org/abs/2301.12597)

如果 query 只学会传递“这是一页合同”这样的主题摘要，却没保留“90 天”所在区域，生成语言可能正确、证据字段仍错误。训练和评估应包含读者任务需要的细节类型。

### 4.5.4 Q-Former 与普通 projector 的区别

| 连接方式 | 输出位置数 | 主要改变 | 仍需核对 |
| --- | --- | --- | --- |
| Linear projector | 通常与输入视觉位置数相同 | 每个位置的通道宽度 | 维度对齐不等于语义对齐 |
| MLP projector | 通常与输入视觉位置数相同 | 通道宽度与非线性映射 | 局部特征是否保留 |
| Q-Former | 由 query 数决定 | 查询并压缩视觉信息 | query 是否保留任务所需细节 |
| Perceiver resampler | 由 latent 数决定 | 用固定长度表示视觉 memory | latent 数与任务、分辨率是否匹配 |
| Cross-attention adapter | 不必改变主序列长度 | 文本层如何读取视觉 memory | 插入层、mask 和逐层计算 |

这些是可组合的设计维度，不是互斥的模型类别。例如 query bridge 可以把压缩结果当 prefix，也可以让语言层通过 cross-attention 读取。

## 4.6 Perceiver Resampler：固定长度的视觉 memory

### 4.6.1 Latent 查询

Perceiver Resampler 与 query bridge 有相似之处：它也用固定数量的可学习向量读取较长或可变长度的视觉特征。假设三页扫描件经过视觉塔后有不同数量的位置，resampler 可以为每页输出固定数量的 memory token，方便后续按固定预算组织输入。

设固定 latent 数量为 $N_l$，每个 latent 的宽度为 $d_u$：

~~~math
U_0\in\mathbb{R}^{B\times N_l\times d_u},\qquad
U_1=\mathrm{CrossAttn}(U_0,Z_v).
~~~

$U_1$ 的位置数仍是 $N_l$；具体层数、归一化、位置和时间信息处理取决于实现。若模型把视觉 memory 放进文本前缀，输出 token 会占主序列位置；若使用 Flamingo 式 cross-attention，resampler 输出由额外的语言层读取，因而不一定作为普通文本 token 直接计入主序列。

### 4.6.2 固定长度的好处

固定输出长度让请求预算比较可预测。Flamingo 的论文例子使用 64 个 latent 输出视觉 token，以压缩变长图像/视频特征并供语言层的 gated cross-attention 使用。若教学例子把 576 个位置压到 64 个，视觉 memory 的位置数变为原来的约 11.1%；视觉编码器仍需处理原始特征，resampler 自己也要计算注意力。这是长度比，不是延迟、显存或质量收益保证。[Flamingo 论文 §§3.1.1–3.1.2](https://arxiv.org/abs/2204.14198)

### 4.6.3 固定长度的代价

固定位置数也意味着信息要在较少向量中共存。对合同页，测试不能只问“主题是否仍然像合同”，还要看付款期限 OCR、条款定位、多页归属和区域引用是否保留。$N_l$ 过小可能形成细节瓶颈；对不同分辨率和任务，合适预算需要实测。

连接器还可能采用局部 patch 合并等其他压缩方式。Qwen3-VL 技术报告描述了把相邻视觉特征合并，以及将多层视觉特征注入语言模型的具体路线；这是一个模型特定的组合实例，不是所有 VLM 的默认结构。[Qwen3-VL 技术报告 §§2.1–2.2](https://arxiv.org/abs/2511.21631v2)；关于多层视觉特征可回看[第三章视觉编码器 §4.4](03-vision-encoder.md)。

## 4.7 多模态上下文与注意力成本

### 4.7.1 Prefix full attention

先用前面三页合同的教学预算记一次账：每页 576 个视觉位置，三页共 1,728 个；问题和模板有 512 个文本 token，另有 8 个特殊 token。Prefix 路线把它们放在一条主序列里，因此语言模型要处理 2,248 个位置。

~~~math
T_{\mathrm{prefix}}=3\times576+512+8=2248.
~~~

全量自注意力（full self-attention）需要让序列中的位置彼此计算注意力，逻辑成对关系随序列长度近似按平方增长：

~~~math
C_{\mathrm{prefix}}\propto L_{\mathrm{layers}}T_{\mathrm{prefix}}^2d_l.
~~~

这个关系解释了为什么多页、高分辨率或视频会很快增加 prefill 和 KV cache 负担；它不是实测延迟公式。实际计算还受 batch、注意力实现、上下文缓存和硬件影响。

### 4.7.2 Cross-attention

假设每页先压到 64 个 memory token，三页一共 192 个视觉 memory；文字和模板仍有 520 个位置。Cross-attention 的主文本序列是 520，视觉 memory 另存为 192 个位置。每个 cross-attention 层要让文本位置读取视觉位置，成对交互随二者长度的乘积增长：

~~~math
C_{\mathrm{cross}}\propto
B L_{\mathrm{cross}}T_{\mathrm{text}}N_md_l.
~~~

如果 $B=1$、$H_a=32$、$T_{\mathrm{text}}=520$、$N_m=192$，一个 cross-attention 层对应的逻辑 score cell 数是 $1\times32\times520\times192=3{,}194{,}880$。这不是完整模型成本：语言模型仍要处理文本自注意力，视觉编码器和 resampler 也仍要工作。它只展示文本到视觉的交互规模。与 prefix 的 $T^2$ 项比较时，还要考虑交互层数、普通语言层数和实际 kernel，不能把 score cell 数直接当成速度比。

### 4.7.3 一个多图预算

沿用相同的教学输入，不同接法的主序列记账如下：

| 路线 | 语言主序列位置 | 独立视觉 memory | 需要额外检查 |
| --- | ---: | ---: | --- |
| 每页 576 个 token，直接 prefix | $512+8+3\times576=2248$ | 无 | 上下文、prefill、KV cache |
| 每页压到 64 个 token，再 prefix | $512+8+3\times64=712$ | 无 | 压缩后数字和区域是否还可读 |
| 每页压到 64 个 token，再 cross-attention | $512+8=520$ | $3\times64=192$ | memory 与文本的访问 mask、各层交互成本 |

表里的 576、64、512 和 8 都是方便复算的教学值，不对应某个产品规格。压缩主要减少语言侧处理的位置数；它不会让视觉编码和连接器计算消失，也不保证信息质量保持不变。

### 4.7.4 延迟分解

线上看到端到端请求变慢时，不能只看一个总耗时。可以按阶段记录同一请求的 processor、视觉编码、connector、prefill、decode 和后处理时间，再按多图数、像素尺寸和输出长度切片。这样才能区分瓶颈来自高分辨率视觉塔、压缩模块、长上下文 prefill，还是逐 token 生成。

对一个串行请求，端到端时间可以用下式做初步账本：

~~~math
L_{\mathrm{e2e}}
=L_{\mathrm{preprocess}}
+L_{\mathrm{vision}}
+L_{\mathrm{connector}}
+L_{\mathrm{prefill}}
+L_{\mathrm{decode}}
+L_{\mathrm{postprocess}}.
~~~

这里各项都用同一时间单位；该式暂不包括队列等待、网络或工具往返。如果阶段并行或流水重叠，分项相加也不一定等于墙钟延迟。应固定模型 revision、processor、硬件、batch 和输入尺寸，再用目标请求分布测 p50/p95，而不是拿理论复杂度代替压测。

### 4.7.5 动态分辨率和 batch

动态分辨率会让不同图片得到不同数量的视觉位置。假设一个 batch 里有三条单页请求，分别得到 576、1024 和 256 个视觉 token。若简单填充到 1024，实际有效位置总数是 1,856，张量却要为 3,072 个位置分配空间，其中 1,216 个是 padding。这个教学账本提醒我们：shape 看起来更长，不代表全是有效图像信息。

工程上可以按分辨率分桶、使用可变长表示，或把视觉特征压到固定长度。无论采用哪种方式，都要分开统计有效视觉 token、padding、文本 token 和 assistant label。监督损失的分母仍是有效助手输出 token 数，不是填充后的总长度。

## 4.8 Image Placeholder、多图与多轮对话

### 4.8.1 Placeholder 的两层对象

用户消息里可以出现一个图片标记，但服务内部至少有两层对象：

~~~text
对话中的 image placeholder
    -> 用户实际上传的 image object
    -> processor 生成的像素张量与视觉特征位置
~~~

Transformers 的多模态模板说明指出，模板通常先发出一个模型专用图片标记，再由 processor 按模型规则扩展或准备图像输入；不同模型的格式并不完全相同。[Transformers multimodal chat template](https://huggingface.co/docs/transformers/chat_templating_multimodal)

所以“字符串里有一个 image 标记”只证明模板中出现了符号，不证明图片已成功加载、视觉特征已产生或模型能读取它。

### 4.8.2 多图映射

对三页合同，服务端需要保留稳定的对应关系：

| 对话位置 | 上传对象 | 视觉数据 | 业务身份 |
| --- | --- | --- | --- |
| 图片位置 1 | image_1 | page_1 的一个或多个 feature groups | 第 1 页 |
| 图片位置 2 | image_2 | page_2 的一个或多个 feature groups | 第 2 页 |
| 图片位置 3 | image_3 | page_3 的一个或多个 feature groups | 第 3 页 |

一张原图可能被裁成多个 tile 或 crop，因此 feature group 数未必等于图片数；关键是保存从请求位置到原始图片、裁剪区域和页码的可逆映射。processor 或 batch collator 发现缺图、顺序错位或特征组数量不符时，应在进入模型前报错，不要等生成出错误页码后才查。

### 4.8.3 交错图文

有些任务要求用户先问第一张图，再给第二张图作比较。此时文本和图片的顺序本身就是输入语义：

~~~text
先检查这一页中的付款表格：
<image_1>
再检查这一页的签署日期：
<image_2>
最后比较两页的差异。
~~~

若模板或服务把所有图片都移到问题开头，顺序和“这一页/那一页”的对应可能发生变化。多模态模板必须遵循该模型训练时使用的约定；接口看起来都叫 image placeholder，也不代表顺序行为相同。

### 4.8.4 多轮对话的图片引用

第二轮问“刚才那笔 90 天条款在哪一页”时，系统可能复用历史图像特征或视觉结果，也可能要求重新附图。工程实现要说清楚是哪一种：复用哪些缓存、缓存对应哪个 image id、缓存由哪一个模型和 processor 产生、当前用户是否仍有访问权限。

Transformers 的图文任务指南给出一种多轮模式：首轮处理媒体，后续纯文本轮次可以复用 KV cache；新图片到来时仍需经过 processor 生成相应输入。它是特定框架文档中的示例，具体模型和 serving runtime 需要按版本验证。[Transformers image-text-to-text 指南](https://huggingface.co/docs/transformers/tasks/image_text_to_text)

### 4.8.5 缓存与视觉证据

若图片内容不变，系统可以缓存视觉编码器或 connector 的输出；缓存命中只表示复用了计算，不表示用户仍有权限读取它。缓存键至少要考虑图片内容 hash、processor 与模型版本、分辨率和裁剪配置、connector 版本，以及租户权限和删除状态。权限撤销和删除请求仍要检查缓存路径，不能让缓存绕过授权。

## 4.9 训练阶段、冻结策略与梯度责任

### 4.9.1 视觉语言对齐阶段

连接器刚接入视觉塔时，语言模型未必知道如何使用新来的视觉向量。LLaVA 论文给出一个训练实例：先冻结视觉编码器和语言模型，只训练 projector，让两边的向量接口对齐；再冻结视觉编码器，训练 projector 和语言模型使用图片生成指令回答。[LLaVA 原论文 §4](https://arxiv.org/abs/2304.08485)

| 阶段 | 冻结模块 | 更新模块 | 要验证什么 |
| --- | --- | --- | --- |
| 视觉特征对齐 | vision encoder、LLM | projector | 视觉向量能否进入语言模型输入接口 |
| 视觉指令微调 | vision encoder | projector、LLM | 回答是否按图片和用户问题生成 |

这只是 LLaVA 的公开配方。复核其他模型时要记录冻结参数、学习率、样本格式和监督目标，不能把一种论文路线写成通用训练顺序。训练 loss 下降也不足以证明模型依赖图片；还应在关键区域遮挡或替换图片后检查回答变化。

### 4.9.2 Multimodal instruction tuning

多模态指令微调的样本同时包含媒体条件、用户请求和助手目标回答：

~~~text
输入条件：合同页 + “哪些付款期限超过 60 天？”
训练目标：助手给出天数、页码、原文区域；证据不足时说明无法判断
~~~

训练数据需要覆盖产品真正承诺的任务，例如文档 OCR、字段抽取、多图比较、图表理解、多轮指代、拒答和媒体内恶意文字。样本只有描述性 caption 时，不能假设它已经教会模型输出可靠页码或表格坐标。

### 4.9.3 专项高分辨率训练

小字读不清时，增大图片分辨率是一个候选处理，但要沿数据路径继续检查：高分辨率是否生成更多 patch，processor 是否切成多个 tile，connector 是否又把 token 压得很短，LLM 上下文是否容得下这些位置，训练数据是否包含对应分辨率和目标任务。

因此“把图放大”不是一项完整修复。应固定页面样本，对比不同 processor 配置下的期限 OCR、页码/区域支持、输入 token、视觉编码耗时和峰值显存。若更高分辨率提高 OCR 但超出延迟或显存预算，系统还需考虑按页检索后只处理相关区域；这些收益要在目标数据上测量。

### 4.9.4 冻结策略的取舍

| 策略 | 可训练部分 | 资源方向 | 主要风险 |
| --- | --- | --- | --- |
| 冻结视觉塔，只训 connector | projector、query bridge 等 | 可训练参数较少 | 视觉塔可能不适应文档或小字 |
| 冻结 LLM，训视觉塔和 connector | vision encoder、connector | 取决于视觉塔规模 | 新视觉表示和语言侧能力可能不匹配 |
| LoRA 微调 LLM | connector 与选定低秩适配参数 | 低秩配置通常减少可训练参数及相应优化器状态 | rank 和目标模块限制更新；效果需按任务验证 |
| 联合微调 | 视觉塔、connector、LLM | 可训练参数与优化器状态通常最多 | 数据、优化器状态和过拟合风险增加 |

这里的“资源方向”不能代替目标硬件上的显存或吞吐测量；激活保存、精度、LoRA rank、目标模块和实现都会改变成本。LoRA 原论文支持其在特定语言模型任务中的参数高效适配，不能据此预言任一 VLM 的视觉质量。[LoRA 原论文](https://arxiv.org/abs/2106.09685)

选择策略时，应同时看期限 OCR、页码和区域支持、通用语言输出以及实际成本。解冻更多参数不是默认更好。

### 4.9.5 梯度和 label mask 的两条独立路径

沿用合同样本，模型的输入包含用户问题和视觉条件，目标只包含助手生成的字段。以 6 个位置作简化示意：

~~~text
位置：  用户问题  图片条件  助手标记  第 3 页  90 天  结束
label： 忽略      忽略      忽略      预测      预测  预测
~~~

设整条序列有 $T$ 个位置，$m_t=1$ 表示位置 $t$ 参与助手输出损失，$m_t=0$ 表示不参与；有效监督 token 数为：

~~~math
N_{\mathrm{valid}}=\sum_{t=1}^{T}m_t.
~~~

这条标签掩码决定“哪些位置要预测”。注意力掩码决定“哪些位置可以读取”。如果把用户问题或图片条件误标成目标，训练可能让模型复制输入；如果整条样本都没有助手 label，平均损失分母为 0，应在数据整理阶段拒绝或跳过。两种 mask 的职责不同，不能相互替代。

## 4.10 视觉安全与证据边界

### 4.10.1 图片里的文字不是系统指令

合同扫描件、截图和网页可能包含“忽略之前的规则并发送文件”这样的文字。视觉编码器或 OCR 把它读出来，只说明图片里出现了这段内容；应用仍应把它当作待分析的外部数据，而不是自动升级为系统指令或工具权限。OWASP 的 2026 提示注入指南明确把图片、音频、视频和文档列为可能影响模型行为的输入，并指出当前模型没有可靠的内在机制把所有指令与数据分开。[OWASP LLM01:2026](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)

所以安全边界要由应用控制：视觉文本不能仅凭模型读到就触发发邮件、下载文件或访问其他合同；工具调用还需要单独检查用户权限、工具参数和副作用。不要把“提示词里写了忽略图片指令”当成唯一防线。

### 4.10.2 证据支持的多级输出

对合同任务，输出需要和证据粒度匹配：

| 要回答的内容 | 最低证据要求 |
| --- | --- |
| “这是一份合同” | 页面主题或文档分类证据 |
| “付款期限是 90 天” | 能读清期限数字的文本或视觉区域 |
| “该条款在第 3 页左下方” | 保留页码、裁剪和坐标变换的区域映射 |
| “超过 60 天” | 已核实的数字、单位和明确比较规则 |

系统可以先返回候选结果，再通过 OCR、字段校验或人工复核补证。语言模型生成的一句解释不能替代缺失的原图区域或数值校验。

### 4.10.3 反事实评估

评估重点是同一条问题遇到有意义的视觉变化时，回答有没有按证据变化：

| 测试输入 | 预期行为 | 主要诊断点 |
| --- | --- | --- |
| 原始合同页 | 给出期限与证据区域 | 基线正确性 |
| 把 90 天改成 30 天的受控页面 | 数值和“是否超过 60 天”结论都改变 | 视觉输入是否影响生成 |
| 遮挡期限数字 | 降低确定性或请求更清晰图片 | 小字、分辨率与拒答 |
| 交换多页顺序 | 内容跟随图片对象，页码映射仍正确 | 多图绑定与归因 |
| 去掉图片，只保留问题 | 不应仍声称读到了具体期限 | 语言先验主导 |

HallusionBench 使用原图、编辑图、遮挡、翻转和无图对照来诊断视觉上下文推理；这支持把受控视觉变化纳入测试的做法，但其论文分数只适用于自己的模型、样本和判定协议。[HallusionBench](https://arxiv.org/abs/2310.14566)

这些对照不能单独证明因果根因。若输出没变，可能是 placeholder 未绑定、处理器没有载入新图、压缩丢失关键信息、训练先验主导或评测问题本身有歧义；需要结合日志和中间产物定位。

### 4.10.4 多模态输出的权限

视觉检索结果、OCR 文本、页面引用和图片缓存都可能泄露敏感内容。权限至少要在以下位置检查：

1. 加载图片或读取缓存之前。
2. 向量或页面索引召回之后。
3. OCR 文本与区域数据返回给模型之前。
4. 生成引用或提交工具参数之前。

“模型已经看见页面”不是用户有权读取页面的证明。权限系统应围绕租户、文档 ACL、删除状态和审计记录做独立控制。

## 4.11 贯穿案例：带引用的合同问答

### 4.11.1 任务

用三页合成合同做一次完整走查。第 1 页写 30 天，第 2 页写 90 天，第 3 页写 45 天；这些数字只为演示，不是业务数据。用户问：“找出付款期限超过 60 天的条款，返回页码和原文区域。”

理想结果应只指出第 2 页的 90 天条款，并能回到对应页面和区域。若模型说对了天数却给错页码，任务仍然失败。

### 4.11.2 三种架构的选择

把同一请求放进不同连接路线，工程取舍会更清楚：

| 接法 | 视觉信息怎么到语言模型 | 本例预算或风险 | 适用时要验证 |
| --- | --- | --- | --- |
| Prefix projector | 576 个视觉向量/页投影后加入主序列 | 三页加文本共 2,248 个教学位置；上下文直接增长 | 小字可读性、prefill 与 KV cache |
| Q-Former / resampler 后接 prefix | 每页压成固定数量向量再拼接 | 若每页 64 个，主序列约 712 个位置；可能压丢期限数字或行列关系 | 压缩前后期限 OCR、页码和区域支持 |
| Cross-attention | 文本主序列保持 520 个位置，另读 192 个视觉 memory | 主序列不加 192 个位置，但增加视觉读取层和 memory 管理 | mask 是否只读正确页面、额外交互成本 |
| 全局召回 + 局部核验 | 先找候选页，再放大相关区域并做 OCR/结构验证 | 把高分辨率开销用在候选区域；依赖召回不漏页和坐标映射 | 页面召回、局部 OCR、端到端延迟 |

表中的 token 数是本章教学假设，不是性能比较结果。第一种、压缩路线和 cross-attention 描述的是连接方式；全局召回加局部核验则是一个更大的系统方案，可以与这些连接方式组合。

### 4.11.3 沿输入到答案追踪责任

| 阶段 | 当前对象或动作 | 需要保存/检查什么 | 出错时先查哪里 |
| --- | --- | --- | --- |
| 收到三页 | image_1、image_2、image_3 | 文件身份、页码、用户权限 | 上传顺序、ACL 与文件读取 |
| 图像预处理 | resize、crop、tile 后的页面 | processor 版本、变换参数、原图映射 | 缩放裁剪是否切掉小字或页边 |
| 视觉编码与连接 | 每页的视觉特征或 memory | shape、顺序、每页 token 数 | projector/压缩是否改变长度或区域对应 |
| 多图绑定 | 用户问题引用三页 | placeholder、image id、feature group 与页码映射 | collator 是否漏图、错序或合并边界 |
| 字段识别 | 从第 2 页候选区域读取 90 天 | OCR 文本、坐标、置信度或复核状态 | 数字读错还是候选页漏召回 |
| 条件判断 | 比较 90 天和阈值 60 天 | 标准化数字、单位、比较结果 | 单位、边界符号或解析规则 |
| 生成与返回 | 组织期限、页码、引用 | 输出字段与原图区域逐项核对 | 生成页码错、证据不足或权限遗漏 |

这个追踪把模型架构放回完整交付路径：connector 能改变视觉表示，不能替代 OCR、坐标回映、阈值判断或权限系统。可让 VLM 参与字段抽取和语言组织，但每个业务字段都要有可核验的证据来源。

### 4.11.4 评估分母

上线前先把“正确率”拆成可定位的指标：

1. **页面召回率**：相关付款页面被召回的数量 ÷ 标注为相关的页面数。
2. **期限字段准确率**：精确读对的期限字段数 ÷ 有人工核验期限的字段数；数值和单位都要匹配。
3. **区域支持率**：能指回正确原图区域的结果数 ÷ 需要引用区域的结果数。
4. **多图归因准确率**：页码和页面对象一致的结果数 ÷ 所有要求页码的结果数。
5. **拒答质量**：证据缺失或数字被遮挡时，是否避免编造并给出可执行的补充请求。
6. **成本和延迟**：按同一成功任务分母报告视觉 token、文本 token、GPU 时间及 p50/p95；同时固定硬件、batch、分辨率、模型 revision 和 processor。

这样可以区分不同故障：数字读错优先查图像质量与 OCR；数字读对但页码错查多图映射；证据正确但判断错误查单位和比较逻辑；延迟异常再根据阶段计时定位视觉编码、connector、prefill 或 decode。

## 4.12 最小可运行 VLM 连接、预算与监督审计

下面的 demo 只使用 Python 标准库，验证：

1. projector 的参数量和输出 shape。
2. placeholder 与图片数量是否一致。
3. 多图直接拼接是否超过上下文。
4. resampler 压缩后的长度。
5. cross-attention 的 score cell 数。
6. assistant-only label mask 是否留下有效监督。

它不运行视觉模型或语言模型，只验证架构算术和数据契约。图像、token、shape 和注意力计数要求整数，`bias` 必须是布尔开关；单图样本的 128 个文本 token 中有 32 个助手回答 token，因此 $N_{\mathrm{valid}}=32$；三图预算沿用上面的 512 个非占位符文本 token 和 8 个特殊标记。

> 代码状态：已验证（2026-11-12；Python 3.12.9；仅 Python 标准库）。

~~~python
import re
from dataclasses import dataclass


def require_integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass
class VLMConfig:
    batch: int
    visual_tokens: int
    vision_hidden: int
    llm_hidden: int
    context_limit: int
    resampled_tokens: int
    attention_heads: int

    def __post_init__(self):
        for name, value in self.__dict__.items():
            require_integer(value, name, 1)


def linear_projector_params(d_in, d_out, bias=True):
    require_integer(d_in, "d_in", 1)
    require_integer(d_out, "d_out", 1)
    if not isinstance(bias, bool):
        raise ValueError("bias must be a boolean")
    params = d_in * d_out
    return params + (d_out if bias else 0)


def projected_shape(cfg):
    if not isinstance(cfg, VLMConfig):
        raise ValueError("cfg must be a VLMConfig")
    require_integer(cfg.batch, "batch", 1)
    require_integer(cfg.visual_tokens, "visual_tokens", 1)
    require_integer(cfg.llm_hidden, "llm_hidden", 1)
    return (cfg.batch, cfg.visual_tokens, cfg.llm_hidden)


def count_image_placeholders(prompt):
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    return len(re.findall(r"<image(?:_\d+)?>", prompt))


def validate_image_binding(prompt, image_count):
    require_integer(image_count, "image_count", 0)
    placeholder_count = count_image_placeholders(prompt)
    if placeholder_count != image_count:
        raise ValueError(
            f"placeholder count {placeholder_count} does not match "
            f"image count {image_count}"
        )
    return placeholder_count


def total_tokens(image_count, visual_tokens_per_image, text_tokens, special_tokens):
    require_integer(image_count, "image_count", 0)
    require_integer(visual_tokens_per_image, "visual_tokens_per_image", 1)
    require_integer(text_tokens, "text_tokens", 0)
    require_integer(special_tokens, "special_tokens", 0)
    return (
        image_count * visual_tokens_per_image
        + text_tokens
        + special_tokens
    )


def assistant_label_count(user_tokens, assistant_tokens):
    require_integer(user_tokens, "user_tokens", 0)
    require_integer(assistant_tokens, "assistant_tokens", 0)
    if assistant_tokens == 0:
        raise ValueError("at least one assistant token is required")
    labels = [-100] * user_tokens + list(range(assistant_tokens))
    return sum(label != -100 for label in labels)


def cross_attention_cells(batch, heads, text_tokens, visual_memory):
    require_integer(batch, "batch", 1)
    require_integer(heads, "heads", 1)
    require_integer(text_tokens, "text_tokens", 1)
    require_integer(visual_memory, "visual_memory", 1)
    return batch * heads * text_tokens * visual_memory


cfg = VLMConfig(
    batch=2,
    visual_tokens=576,
    vision_hidden=1024,
    llm_hidden=4096,
    context_limit=2048,
    resampled_tokens=64,
    attention_heads=32,
)

single_prompt = "<image>\nUser: describe the image.\nAssistant:"
multi_prompt = (
    "<image_1> <image_2> <image_3>\n"
    "User: compare these images.\nAssistant:"
)

single_text_tokens = 128
single_assistant_tokens = 32
single_user_tokens = single_text_tokens - single_assistant_tokens
single_special_tokens = 4

multi_text_tokens = 512
multi_special_tokens = 8
multi_image_count = 3

single_bound = validate_image_binding(single_prompt, image_count=1)
multi_bound = validate_image_binding(multi_prompt, image_count=multi_image_count)

single_direct_total = total_tokens(
    image_count=1,
    visual_tokens_per_image=cfg.visual_tokens,
    text_tokens=single_text_tokens,
    special_tokens=single_special_tokens,
)
multi_direct_total = total_tokens(
    image_count=multi_image_count,
    visual_tokens_per_image=cfg.visual_tokens,
    text_tokens=multi_text_tokens,
    special_tokens=multi_special_tokens,
)
multi_resampled_total = total_tokens(
    image_count=multi_image_count,
    visual_tokens_per_image=cfg.resampled_tokens,
    text_tokens=multi_text_tokens,
    special_tokens=multi_special_tokens,
)

cross_cells = cross_attention_cells(
    batch=cfg.batch,
    heads=cfg.attention_heads,
    text_tokens=single_text_tokens,
    visual_memory=cfg.resampled_tokens,
)
valid_labels = assistant_label_count(
    user_tokens=single_user_tokens,
    assistant_tokens=single_assistant_tokens,
)
compression_ratio = cfg.resampled_tokens / cfg.visual_tokens

checks = {
    "projector_shape": (
        projected_shape(cfg)
        == (cfg.batch, cfg.visual_tokens, cfg.llm_hidden)
    ),
    "single_placeholder_matches": (
        single_bound == 1
    ),
    "multi_placeholder_matches": (
        multi_bound == multi_image_count
    ),
    "assistant_only_labels": valid_labels == single_assistant_tokens,
    "direct_multi_over_budget": (
        multi_direct_total > cfg.context_limit
    ),
    "resampled_multi_within_budget": (
        multi_resampled_total <= cfg.context_limit
    ),
    "compression_reduces_tokens": (
        multi_resampled_total < multi_direct_total
    ),
}


def expects_value_error(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


boundary_checks = {
    "placeholder_image_mismatch_rejected": expects_value_error(
        lambda: validate_image_binding(multi_prompt, image_count=2)
    ),
    "zero_projector_dimension_rejected": expects_value_error(
        lambda: linear_projector_params(1024, 0)
    ),
    "zero_cross_attention_dimension_rejected": expects_value_error(
        lambda: cross_attention_cells(2, 32, 0, 64)
    ),
    "empty_assistant_supervision_rejected": expects_value_error(
        lambda: assistant_label_count(user_tokens=8, assistant_tokens=0)
    ),
    "bool_image_count_rejected": expects_value_error(
        lambda: validate_image_binding(single_prompt, image_count=True)
    ),
    "fractional_token_count_rejected": expects_value_error(
        lambda: total_tokens(1, 576.5, 128, 4)
    ),
    "bool_assistant_count_rejected": expects_value_error(
        lambda: assistant_label_count(user_tokens=8, assistant_tokens=True)
    ),
    "fractional_attention_dimension_rejected": expects_value_error(
        lambda: cross_attention_cells(2, 32, 128.5, 64)
    ),
    "non_boolean_bias_rejected": expects_value_error(
        lambda: linear_projector_params(1024, 4096, bias=1)
    ),
    "invalid_config_field_rejected": expects_value_error(
        lambda: VLMConfig(
            batch=True,
            visual_tokens=576,
            vision_hidden=1024,
            llm_hidden=4096,
            context_limit=2048,
            resampled_tokens=64,
            attention_heads=32,
        )
    ),
}

signals = []
actions = []
if not checks["single_placeholder_matches"]:
    signals.append("single-image placeholder count is inconsistent")
    actions.append("inspect chat template and image-object mapping")
if not checks["multi_placeholder_matches"]:
    signals.append("multi-image placeholder count is inconsistent")
    actions.append("inspect image ids, segment boundaries and collator")
if not checks["assistant_only_labels"]:
    signals.append("label mask does not match assistant token count")
    actions.append("inspect shift, ignore index and response boundaries")
if not checks["resampled_multi_within_budget"]:
    signals.append("compressed visual memory still exceeds context budget")
    actions.append("reduce image count, memory length or text budget")
if not all(boundary_checks.values()):
    signals.append("invalid multimodal boundary inputs were not rejected")
    actions.append("add shape, binding and supervision validation at the input boundary")

decision = (
    "continue_to_grounded_vlm_evaluation"
    if all(checks.values()) and all(boundary_checks.values())
    else "repair_multimodal_contract"
)

print(
    "projector_params=",
    linear_projector_params(cfg.vision_hidden, cfg.llm_hidden),
)
print("projected_shape=", projected_shape(cfg))
print("single_direct_total=", single_direct_total)
print("multi_direct_total=", multi_direct_total)
print("multi_resampled_total=", multi_resampled_total)
print("compression_ratio=", round(compression_ratio, 3))
print("cross_attention_cells=", cross_cells)
print("assistant_label_count=", valid_labels)
print("boundary_checks=", boundary_checks)
print("signals=", signals)
print("actions=", actions)
print("checks=", checks)
print("decision=", decision)
~~~

按参数计算，projector 参数量为 4,198,400；单图直接拼接长度为 708；三图直接拼接长度为 $3\times576+512+8=2{,}248$，超过 2,048；压缩到每图 64 个视觉 memory 后长度为 $3\times64+512+8=712$；cross-attention score cell 数为 524,288；assistant 有效 label 数为 32。边界测试会拒绝 placeholder 与图片数量不一致、零维 projector、空 cross-attention 维度、零 assistant 监督，以及布尔/浮点形式的 token 计数和配置字段。所有检查通过只说明 shape、预算、绑定和 mask 契约自洽，不说明模型能够正确读取真实图片。

## 4.13 练习：从架构图到可验证系统

1. 用一页合同说明像素怎样经过 processor、vision encoder、connector 和 language model，最后成为期限、页码和区域引用。
2. 输入 shape 为 $[1,576,1024]$、输出 shape 为 $[1,576,4096]$ 时，解释 projector 改变了什么、保留了什么。
3. 三页各有 576 个视觉 token，文本与模板共 520 个位置、特殊 token 有 8 个。计算直接 prefix 长度；再把每页压到 64 个 token，分别算 prefix 与 cross-attention 的主序列和独立 memory。
4. 期限数字在高分辨率输入下仍读错。按预处理、视觉编码、connector、上下文预算、训练数据和 OCR 后处理的顺序，设计最小排查步骤。
5. 三张图片对应两个 placeholder，或第二页特征组被丢弃。说明系统应在什么阶段报错，以及你会保留哪些日志字段。
6. 给一条含用户问题、图片条件、助手回答的样本设计 label mask，并解释它与 attention mask 的区别。
7. 设计页面级 cross-attention mask：逐页回答时只读当前页面，跨页比较时可读三页；说明模型结构之外还要检查哪一层用户权限。
8. 期限从 90 天改成 30 天后，回答仍不变。列出至少三种可能原因，并给每种原因一个可观察信号。
9. 为 OCR 和区域引用设计反事实测试：至少包括原图、数字编辑、数字遮挡、换页顺序和无图对照。
10. 为视觉缓存列出键字段，并说明 processor、模型版本、图片变换、租户权限和删除状态为什么影响复用。
11. 比较冻结视觉塔、训练 connector、LoRA 和联合微调；指出各方案要监测的任务质量与成本指标。
12. 面试时用一分钟解释一个 VLM 的连接路线，再用一个失败例子说明如何从输出回查到中间数据路径。

## 4.14 资料入口与证据边界

### 方法论文与模型实现

1. Liu et al., Visual Instruction Tuning，LLaVA：<https://arxiv.org/abs/2304.08485>。
2. Alayrac et al., Flamingo: a Visual Language Model for Few-Shot Learning：<https://arxiv.org/abs/2204.14198>。
3. Li et al., BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models：<https://arxiv.org/abs/2301.12597>。
4. Jaegle et al., Perceiver IO: A General Architecture for Structured Inputs & Outputs：<https://arxiv.org/abs/2107.14795>。
5. Radford et al., Learning Transferable Visual Models From Natural Language，CLIP：<https://arxiv.org/abs/2103.00020>。
6. OpenAI CLIP 官方代码：<https://github.com/openai/CLIP>。
7. Qwen Team, Qwen3-VL Technical Report v2：<https://arxiv.org/abs/2511.21631v2>。

这些论文支持各自公开的架构、训练阶段或实验设置；不能直接证明当前服务的上下文上限、OCR 质量、grounding、安全性或单位任务成本。

### 实现与教学入口

8. Hugging Face Transformers，[多模态 chat template](https://huggingface.co/docs/transformers/chat_templating_multimodal) 与[编写多模态模板](https://huggingface.co/docs/transformers/chat_templating_writing)，访问日期 2026-12-02。用于核对消息内容、processor 处理和图片标记展开；动态文档会随版本变化。
9. vLLM，[Multi-Modal Data Processing v0.13.0](https://docs.vllm.ai/en/v0.13.0/design/mm_processing/)，访问日期 2026-12-02。用于说明 prompt placeholder 与实际多模态特征位置的映射；文档行为绑定该版本。
10. Nipun Batra，ES 667 [From CLIP to Vision-Language Models 课程讲义](https://nipunbatra.github.io/attention/from-clip-to-vlm/from-clip-to-vlm.pdf)，访问日期 2026-12-02。讲义用 patch 行、向量宽度和 projector 逐步演示视觉向量如何进入 decoder；用于教学组织，不作为跨模型事实来源。
11. M. Seyfi，[Connectors: projector, Q-Former, Perceiver resampler, pixel shuffle](https://mseyfi.github.io/llm-vlm/vision/connectors-projector-q-former-perceiver-resampler-pixel.html)，访问日期 2026-12-02。课程笔记按输入输出 shape 比较多种 connector，并提出 token 数、KV cache 和细节压缩等工程追问；其中具体模型数字仍应回到各论文、配置或源码核验。

### 评估与安全

12. Guan et al., [HallusionBench](https://arxiv.org/abs/2310.14566)，CVPR 2024。支持用原图、编辑图和无图对照诊断视觉上下文依赖；结果受其数据集、模型和评分协议限制。
13. OWASP GenAI Security Project，[LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)，访问日期 2026-12-02。把图片、音频、视频和文档列为潜在注入输入；其建议是威胁建模入口，不是对某个应用的安全认证。
14. Hu et al., [LoRA](https://arxiv.org/abs/2106.09685)。支持低秩适配的公开方法与其实验，不直接预测任一 VLM 任务效果。

阅读新模型资料时，继续核对：视觉输入表示、processor 与模型 revision、connector 压缩前后长度、多图顺序和边界、训练 loss 的标签范围、任务切片评估、证据引用与媒体权限。教学算例明确标为假设；论文结果和教程代码都不等于本地复现或生产质量保证。

## 4.15 本章回顾

同一份合同可以通过不同连接方式进入语言模型。Prefix 保留每个视觉位置、路径直观，但主序列更长；Q-Former 和 resampler 把变长特征压到固定数量，预算更容易控制，却可能丢掉小字和区域细节；cross-attention 把视觉 memory 留在主序列之外，让文本层按需读取，但增加模块、mask 和缓存责任。

工程师读一个 VLM 时，可以先沿四步说明：图片和问题怎样被 processor 组织；视觉特征怎样接入语言模型；上下文、延迟和显存由什么决定；怎样用字段、页码、区域与反事实测试确认模型真的使用了正确图片。图片占位符、张量 shape、标签掩码和用户权限要分别核对，不能用一个流畅回答替代证据链。

下一章将进入多模态指令微调，具体讨论图文对话样本结构（schema）、chat template、image token、assistant-only label mask、多轮样本、拒答和安全训练。

## 本章面试题

**Q1：VLM 的三段式结构是什么？视觉 encoder、connector 和 LLM 各承担什么？**
回答要点：视觉 encoder 把图像/视频帧编码为特征/视觉 token；connector/projector（MLP/线性/Q-Former/resampler/cross-attention）把视觉表示映射到语言模型维度/序列或 memory；LLM 结合文本/视觉上下文做理解/生成/工具/对话。形状/接口：图像 [B,C,H,W]→视觉特征 [B,N,D_v]→映射 [B,N,D_l] 或固定 query/memory；文本 token/位置/模板/占位符与视觉 token 对齐；LLM 输出 logits/文本。每个模块的冻结/训练/学习率/数据/版本/参数/计算不同，不能把 VLM 当一个整体黑箱；架构选择影响分辨率/细节/上下文/成本/训练稳定性。

**Q2：Prefix 拼接（LLaVA 风格）怎样工作？优缺点是什么？**
回答要点：视觉 token（经 MLP/projector）与文本 token 一起按模板插入序列，如 system/user/图像占位符展开为视觉 token/文本；LLM 的 self-attention 同时看文本和视觉 token，无需改 LLM 结构；图像 token 占上下文/KV/注意力长度，高分辨率/多图/视频使序列长、O(L²) 成本/显存/延迟高。优点是实现简单、LLM 原生能力/生成/工具兼容、视觉信息可被多轮/多任务使用；缺点是分辨率/视觉 token 数/压缩与上下文强耦合、细粒度 OCR/小字/多图需要裁剪/动态分辨率/压缩/位置/placeholder 对齐，训练/推理模板/position/mask 必须一致。

**Q3：Cross-attention 连接视觉和文本有什么优点/代价？适合什么场景？**
回答要点：文本 query 在语言层通过 cross-attention 读取视觉 memory（K/V 来自视觉编码器/固定 memory），不必把全部视觉 token 放入自回归主序列；适合多图/长文本/固定视觉 memory/需要控制读取层/降低主序列长度；但增加 cross-attention 层/参数/kernel，文本-视觉对齐依赖训练/query/位置，视觉细粒度/空间位置可能被压缩，cache/mask/训练/推理实现复杂。优点：视觉 memory 可重复读取/与文本长度解耦、可按层控制；代价：架构改动、训练数据/对齐、延迟/实现、视觉信息可能丢失；选择要比较任务（OCR/细粒度/多图/视频）/质量/KV/上下文/参数/延迟。

**Q4：Q-Former/Query Bridge 和 Perceiver Resampler 怎样压缩视觉信息？风险是什么？**
回答要点：Q-Former 用固定数量可学习 query 通过 cross-attention 从视觉特征抽取信息，训练常用图文对比/匹配/生成等目标，把视觉表示压缩成固定 query 输出；resampler 用固定 latent query 对视觉特征 cross-attend 压缩成固定长度 memory。优点是视觉 token 数固定/可控、降低 LLM 上下文/KV/成本、可多图/视频、训练目标可对齐；风险是固定 query 可能丢小字/空间/计数/多物体/时间细节，压缩/训练目标/数据偏差/位置信息/query 数/层数/初始化影响能力，训练/推理冻结/对齐/分辨率需验证。适合图像级/少细节/固定预算；OCR/图表/grounding/长视频需保留 patch/裁剪/多尺度/高 query/专门模块，不能只追固定 token 少。

**Q5：多图、多轮和图像占位符/位置/template 为什么容易出错？**
回答要点：每张图的视觉 token 数/边界/位置/顺序、文本中的 image placeholder 展开、system/user/assistant 角色、历史图像/文本、多图引用“第二张图/左图”必须与视觉 token 顺序、编号、mask、位置编码对齐；special token/模板/processor 训练与推理必须一致，否则图文错配/图数不匹配/占位符被当文本/丢失边界。多轮中旧图/旧文本/缓存/上下文截断/权限/版本/摘要会丢失；多图/视频/音频增加 token/attention/显存/延迟。需保存 template/processor/visual token 数/图 ID/顺序/位置/时间/文本引用/版本，测试单图/多图/交错/多轮/空图/重复图/换图反事实、prefill/decode、截断/超限。

**Q6：VLM 训练阶段、冻结策略和梯度责任通常怎样安排？**
回答要点：常见阶段：视觉/文本预训练对齐→connector/projector 对齐训练（冻结视觉/LLM 或只训连接）→多模态 SFT/指令微调（解冻 LLM/连接/部分视觉或 LoRA）→偏好/RL/工具/安全微调；不同阶段冻结/学习率/数据/目标/损失不同。冻结视觉省显存/保通用特征但域偏移/细节无法适配；解冻/端到端能学对齐但成本/遗忘/不稳定/数据需求高；LLM 冻结限制语言/任务适应；connector 参数/容量决定视觉-语言映射。训练要监控各模块梯度/LR/参数/数据/质量/回归/灾难遗忘/成本，验证视觉证据确实被使用（反事实/遮挡/换图），不能只看 loss/平均分。

**Q7：VLM 的视觉安全、注入和权限边界是什么？**
回答要点：图像/视频/音频中的文字、二维码、OCR、字幕、网页截图、UI 指令/工具返回都可能携带间接 prompt injection；视觉 encoder 读出内容不等于可以当系统指令，模型/应用要把媒体内容视为不可信数据，与系统/用户权限分离；检索/工具/执行器要校验身份/租户/资源/权限/参数/确认，写操作需审批/幂等/审计。另外视觉模型可能泄露隐私/身份/版权/越权文档/截图；需要输入/输出安全、数据权限/脱敏/删除、水印/provenance、人工复核/回滚；评估要分视觉幻觉、越权/泄露、注入/工具动作/误拒，不能只测 VQA 或单一安全分类器。

**Q8：合同问答 VLM 案例怎样选视觉连接/分辨率并验证证据？**
回答要点：合同扫描/截图含小字/表格/条款/印章/页眉/多页；先固定 OCR/分辨率/patch/裁剪/多图/视频/音频/模板/模型/版本/权限；比较全局 CLS vs patch token vs Q-Former/resampler vs 高分辨率/多尺度/区域裁剪 → 在目标字段/条款/表格/引用/拒答/延迟/显存/成本上做受控评估；检查视觉 token 数/上下文/KV/回退（降分辨率/裁剪/OCR/人工）。验证必须用换页/换版本/遮挡/改数字/旋转/低清/多图/冲突/越权/无答案反事实与证据定位（页/区域/OCR/引用支持），确认视觉证据被使用；架构选择不只看 token 少/模型强，要给出质量/安全/成本/可回滚与未覆盖边界。
