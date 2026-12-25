# 第 94 章：Kimi K2.7 Code：稀疏 MoE、MLA、INT4 与长程编码证据

Kimi K2.7 Code 被发布为面向编码任务的模型。它的模型卡称其建立在 Kimi K2.6 之上，固定 revision 的配置又公开了 MoE、MLA、长上下文和量化字段。阅读这类模型时，先把四件事分开：模型结构、权重如何表示、模型能力或训练变化的发布方主张，以及带有工具和评测环境的任务结果。它们可能相互影响，但不能相互替代。

本章用一条合成代码 token 轨迹走查 MoE 和 MLA，再把权重表示放到同一套模型证据中解读。路由示意不是模型运行日志；参数表也不是显存或速度测量。读者的目标是能够从公开模型卡和配置还原结构，并判断每项结论属于哪一层.

## 94.1 固定模型对象，先分开四类证据

研究模型结构时，模型名称、产品路由和某次评测中的系统结果经常出现在同一页面。本章固定到 Moonshot AI 在 Hugging Face 发布的 Kimi-K2.7-Code revision 74797c9c62378b951a1f6fcf5c4631024e9b8bef，并以该 revision 的模型卡和 `config.json` 为主要对象。模型卡给出结构摘要和发布方任务主张；配置进一步暴露架构字段和量化 schema。

| 资料中的内容 | 这类证据能说明什么 | 它不能单独说明什么 |
|---|---|---|
| MoE、MLA、层数和参数字段 | 发布方披露的模型结构摘要 | 真实请求中每层的路由编号、实际显存和速度 |
| INT4 量化配置 | 被指定量化规则的目标与分组字段 | 所有权重均为 4 bit，或某个 runtime 的实际执行精度 |
| “coding-focused”与思考 token 主张 | 发布方对模型定位或行为的描述 | 具体训练目标、后训练配方或架构因果 |
| Coding benchmark 分数 | 指定工具、参数和任务集上的报告结果 | 单个架构部件造成分数变化，或其他环境下的结果 |
| API、Agent 工具和 serving 说明 | 模型之外的使用合同与运行配置 | Transformer 内部结构 |

### 94.1.1 固定 revision 的 K2.7 Code 模型对象

固定模型卡将 Kimi K2.7 Code 描述为 coding-focused agentic model，并列出参数、专家、注意力和上下文字段。[该 revision 的模型卡](https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/74797c9c62378b951a1f6fcf5c4631024e9b8bef/README.md)和[同一 revision 的配置](https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/74797c9c62378b951a1f6fcf5c4631024e9b8bef/config.json)使这些字段可以固定复查。模型卡的结构值是发布方提供的摘要，配置值则是该提交中的字段；配置本身并不展示所有运行时张量和算子。

这和客户端里可选的 model ID 或高速路由不是同一个对象。动态服务路由会随时间变化，本章只据固定的模型文件描述架构，不从 API 名称或服务速度反推模型结构。

### 94.1.2 “Built upon K2.6”与“same architecture”各说到哪里

K2.7 Code 模型卡称它 built upon Kimi K2.6；同一 revision 的部署指南称 K2.7 Code 与 K2.5/K2.6 采用相同架构。K2.6 固定模型卡也称 K2.6 与 K2.5 架构相同，并列出与 K2.7 Code 相同的主要 MoE 和 MLA 摘要字段。这里得到的是一条发布方描述的架构延续关系，不是同一 checkpoint 的证明。

因此可以说，K2.7 Code 的公开结构字段与 K2.6/K2.5 的主干相符；不能进一步说两者使用相同权重、相同训练数据、相同后训练方案、相同 router 状态或相同推理结果。模型卡和配置没有给出 K2.7 Code 的完整训练与后训练配方，也没有独立技术报告解释具体改动。[K2.6 模型卡](https://huggingface.co/moonshotai/Kimi-K2.6/blob/81bcaaa7947338ce2641983d98947bca0cc1a4d4/README.md)提供家族对照，[K2.7 固定部署指南](https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/74797c9c62378b951a1f6fcf5c4631024e9b8bef/docs/deploy_guidance.md)提供发布方“same architecture”说法；两者都不能补出未披露的训练事实。

### 94.1.3 架构字段、权重格式、后训练主张与评测结果

先把页面上的句子分层。MoE、MLA 和层数属于架构信息；INT4 属于权重表示；模型卡所说的思考 token 使用量变化属于发布方的模型行为主张；coding benchmark 则是任务与运行系统共同产生的结果。API 对思考参数的限制、工具调用流程和服务后端配置都是模型之外的运行约定，不作为本章的结构证据。

这一区分会在后面反复用到。例如模型卡可以同时说“架构相同”和“代码任务得分提高”，但这两句话没有说明增益来自数据、后训练、提示/harness 还是评测条件。没有直接证据时，原因应保留为未知。

## 94.2 从公开字段还原稀疏 MoE 主干

Kimi K2.7 Code 的公开主干是 Transformer 上的稀疏专家模型。模型卡给出总参数与激活参数、层数、专家池大小和每 token 选择数；配置文件提供相应字段。下面先读这些数字各自表示的对象，再跟踪一个 token 如何经过一层通用 top-k MoE。模型结构和路由背景也可回看本册[MoE 路线章节](21-MoE路线Switch-GShard-Mixtral-DeepSeek.md)及[MoE 工程取舍章节](22-Dense与MoE训练服务trade-off.md)。

### 94.2.1 总参数、激活参数与主干层字段

固定模型卡报告约 $1T$ total parameters、$32B$ activated parameters、$61$ 层和 $1$ 个 dense layer。它还报告 $384$ 个 experts、每 token 选择 $8$ 个 routed experts、$1$ 个 shared expert、每专家 MoE hidden dimension 为 $2{,}048$，主干 hidden dimension 为 $7{,}168$。[模型卡](https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/74797c9c62378b951a1f6fcf5c4631024e9b8bef/README.md)与[固定配置](https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/74797c9c62378b951a1f6fcf5c4631024e9b8bef/config.json)可交叉核对这些字段。

| 字段 | K2.7 Code 公布值 | 它描述的对象 |
|---|---:|---|
| Total parameters | 约 $1T$ | 整个 checkpoint 的参数容量口径 |
| Activated parameters | $32B$ | 发布方给出的每 token 激活规模口径 |
| Transformer layers / dense layers | $61$ / $1$ | 主干层数与 dense 层计数 |
| Routed experts / top-k | $384$ / $8$ | routed 专家池大小与每 token 选择数 |
| Shared experts | $1$ | 单独列出的共享专家数量 |
| Hidden / expert intermediate size | $7{,}168$ / $2{,}048$ | 主干宽度与专家内部宽度 |
| Attention heads / vocabulary | $64$ / $160{,}000$ | 模型卡列出的注意力头与词表字段 |

这些计数不是同一个“参数规模”。total 是整体容量；active 是每 token 激活规模口径；专家池是可选计算分支的数量；上下文长度和权重驻留量还要分别读。具体系统资源不能从其中任意一个数直接换算。

### 94.2.2 一个代码 token 的 top-k 路由过程

把一段代码中的一个位置当作当前教学对象，记它进入 MoE 层时的隐藏表示为 $h_t$。一般的 top-k MoE 会先用 router 对专家候选打分，只把 $k$ 个被选中的专家送入本次计算，再根据路由权重合并它们的输出。这样，同一层里的不同 token 可以走不同的专家子网络，而不是每个 token 都计算完整专家池。

对 K2.7 Code，模型卡给出专家池规模和 top-k 数值；它没有提供这个教学 token 的 router 分数、实际专家编号或路由权重。因此，举例说“本 token 选中 E17 和 E42”只能是合成路由演示，不能写成 K2.7 的实际日志。通用 top-k 路由和专家输出关系见 [DeepSeek-V2 技术报告 §2.2](https://arxiv.org/html/2405.04434v5)；本节只借其解释通用结构。

### 94.2.3 Routed experts 与 shared expert 的计数关系

模型卡把 $8$ 个 routed selections 与 $1$ 个 shared expert 分别列出。前者是 router 从 routed expert pool 选出的稀疏分支计数；后者是配置中另外声明的 shared expert 数量。不能把它简单改写成“top-9”，因为模型卡没有把 shared expert 定义为 top-k 竞争对象，也没有公开此 checkpoint 中各路径的精确组合与归一化规则。

通用 MoE 文献会用共享路径处理多种 token 都需要的变换；这是帮助理解 shared expert 的一种机制解释。对于 K2.7 的具体激活和合并行为，仍以固定实现中可核实的路径为准。当前模型卡和配置只支持计数层面的描述，不能补写未披露的 K2.7 专属路由算法。

### 94.2.4 Active 参数不等于驻留权重、FLOPs 或延迟

一个 token 只经过部分 routed experts，可以减少专家分支上该 token 实际执行的计算；但其他专家参数仍是模型的一部分，部署时还要决定如何存放、分片或调度。模型计算也包括 attention、router、shared path、专家分发与合并等。模型卡的 $32B$ active 参数并不意味着模型只需存放 $32B$ 权重，也不能直接推出 FLOPs、显存、通信量或时延。

实际资源账本依赖量化规则、并行方案、专家放置、cache 表示、输入长度、并发和后端工作区。这里的边界属于模型结构对系统的影响；部署方案和性能测量由[第六册](../../book-06-llm-deployment/目录.md)及[第二十四册推理引擎](../../book-24-llm-inference-engine/chapters/32-multi-turn-tool-use和agent-serving支持.md)展开。

## 94.3 MLA 与长上下文配置

模型卡将 K2.7 Code 的注意力标为 Multi-head Latent Attention（MLA），配置文件还公开查询与 KV 低秩维度、RoPE 与 non-RoPE 头维度。要理解这些字段，先看 MLA 的一般机制：每个历史 token 的 key/value 信息被映射到较紧凑的 latent 表示，注意力头读取历史时可利用这一表示；位置线索则需要与内容压缩保持兼容。K2.7 的配置数字说明了结构参数，但实际服务端缓存张量仍取决于实现。

### 94.3.1 q 与 KV 低秩维度分别描述什么

配置给出 `q_lora_rank` = $1536$、`kv_lora_rank` = $512$、`qk_nope_head_dim` = $128$、`qk_rope_head_dim` = $64$、`v_head_dim` = $128$。`q_lora_rank` 指向 query 投影的低秩维度字段，`kv_lora_rank` 指向联合 key/value latent 的低秩维度字段。两个 rank 作用于不同对象，不能把它们加起来当作 cache 大小，也不能只据字段名推断具体 kernel 如何融合矩阵。

### 94.3.2 低秩 KV 表示如何改变历史状态路径

在标准多头注意力中，生成下一个 token 时需要读取先前各 token 的 key/value。MLA 的一般设计把 key/value 投影到一个共享的低秩 latent，并在读取阶段通过投影关系计算注意力；DeepSeek-V2 还将 RoPE 位置信息解耦到一条较小的 key 路径，以免位置旋转破坏低秩压缩结构。[DeepSeek-V2 原始论文 §2.1](https://arxiv.org/html/2405.04434v5)给出了这条机制。

用一句直觉描述：历史状态可以保留一个压缩表示供多个 head 读取，而不是把每个 head 的完整 K 和 V 都原样保存在 cache 里。该机制解释了 MLA 的 cache 设计目标；不能把 DeepSeek-V2 的实测缓存比例或质量结果移植成 K2.7 Code 的实测值。第 90 章已经讨论 K2.6 的 MLA 结构，本章只把 K2.7 配置中的 rank 字段映射回通用机制。

### 94.3.3 256K 和 YaRN 是上下文配置，不是质量承诺

模型卡列出 $256K$ context，配置中 `max_position_embeddings` = $262{,}144$，并将 `rope_scaling` 标为 `YaRN`、`factor` = $64$、`original_max_position_embeddings` = $4{,}096$。这几项共同描述发布配置中的长度和位置扩展字段，不代表任意 coding task 都能有效检索所有历史内容，也不等于官方 API 每次都接受这么长的请求。

长上下文能力还受训练分布、任务结构、位置分布、cache 精度和推理实现影响。配置没有给出每种长度下的准确率、cache layout 或延迟曲线；这些属于评测与 serving 证据，不能从 YaRN 配置直接推出。

### 94.3.4 从维度字段到实际 cache 账本还缺什么

K2.7 的 rank 和头维度能帮助重建 MLA 的表示形状，但要计算实际显存，还需知道运行时缓存了哪些张量、采用何种 dtype、是否分块分页、采用什么 batch 与并发策略，以及工作区和权重如何驻留。固定配置并未给出这些目标后端数据。

因此本章不把 rank 直接换算成某个服务场景的每 token cache 字节数。实际布局、KV 管理和 profile 属于[第二十四册推理引擎](../../book-24-llm-inference-engine/chapters/32-multi-turn-tool-use和agent-serving支持.md)与第六册部署内容。

## 94.4 Native INT4：从名称读到配置

“Native INT4”听起来像是整个 checkpoint 都由四位权重组成，但固定配置呈现了更细的选择：量化规则指向一类线性层，有分组粒度和对称量化字段，并列出多类被忽略的参数名模式。因此应一起读模型卡的名称、配置的作用域与 ignore 列表，而不是只凭 “INT4” 推算模型文件或显存。

### 94.4.1 模型卡的 native INT4 声明

固定模型卡称 Kimi K2.7 Code 使用与 Kimi K2-Thinking 相同的 native INT4 quantization method。该句能说明发布方如何描述 checkpoint 的量化路线，不能独自说明每个权重张量的位宽、量化误差、runtime 计算精度或所有推理后端都采用相同实现。

native INT4 声明说明权重表示/量化方式（具体是否为训练/推理原生、分组/尺度/激活精度需看模型卡）；它不等同于所有张量 INT4，也不直接说明层数/专家/MLA。显存要按权重位宽+尺度元数据+K V/激活分项计算。

### 94.4.2 group_size、symmetric 与 pack-quantized 配置

配置文件的 `quantization_config` 标记 `quant_method` = `compressed-tensors`、`format` = `pack-quantized`，量化目标为 `Linear`。权重项写明 `num_bits` = $4$、`strategy` = `group`、`group_size` = $32$、`symmetric` = `true`。这些字段说明所匹配线性权重采用按组的对称四位整数表示并以打包格式存储；它们不是完整权重字节数或运行时速度数据。

### 94.4.3 ignore 列表与 bfloat16 dtype 字段

同一配置的 `ignore` 列表包含匹配 `self_attn`、`shared_experts`、若干 `mlp` projection、`lm_head`、`vision_tower` 和 `mm_projector` 的命名模式。换句话说，不能把这个配置概括成所有 checkpoint 权重都被压成四位。

配置还列出 `dtype` = `bfloat16`。它是量化 schema 之外的配置字段，不足以证明每个算子在运行时都以 bfloat16 计算，也不否定被标记 Linear 权重的打包量化格式。具体 loader 如何恢复、反量化或混合执行，需要查指定后端的实现。

### 94.4.4 总参数量不直接给出 checkpoint 和显存大小

用总参数量乘四位再除以八，只能得到“所有参数都紧密打包为四位”这一人为假设下的原始权重数据量下界。K2.7 的配置有显式 ignore 模式，真实 artifact 还会受量化元数据、packing、切片对齐和文件容器影响；加载后还要考虑运行缓存、临时 buffer 与并发。

因此，不根据 $1T$ total 和 INT4 名称写出一个“模型需要多少显存”的结论。若要回答 checkpoint 文件大小，应检查固定 revision 的实际文件；若要回答 GPU 驻留与峰值内存，应在声明后端和负载下测量。

## 94.5 “Code”与长程编码结果的证据边界

K2.7 Code 的编码定位很重要，但它属于模型发布与任务评价层。模型卡称其建立于 K2.6 之上，并报告思考 token 用量变化和多个编码基准分数；这些结果有助于描述发布方展示的任务表现，却不能单独说明结构为何有效。

### 94.5.1 Coding-focused 与 built upon K2.6 不是架构变更说明

coding-focused 描述模型面向的任务，built upon K2.6 描述发布方给出的开发关系。它们都没有指出是新增了什么 Transformer 模块。固定配置和部署指南反而将主要架构字段与 K2.6/K2.5 结构相连，因此应把编码改进视为模型版本行为证据，而不是新架构模块的证据。

“coding-focused”描述训练/任务聚焦，“built upon K2.6”描述开发继承关系；两者都不说明新增/修改了哪些层、路由、位置或训练配方。要比较架构需查配置/模型卡字段，区分能力主张、训练数据与结构事实。

### 94.5.2 Coding benchmark 数值必须带上运行条件

模型卡给出了三项 K2.6 与 K2.7 Code 的编码任务对照：

| 发布方列出的 benchmark | K2.6 | K2.7 Code |
|---|---:|---:|
| Kimi Code Bench v2 | $50.9$ | $62.0$ |
| Program Bench | $48.3$ | $53.6$ |
| MLS Bench Lite | $26.7$ | $35.1$ |

脚注说明，K2.6 和 K2.7 Code 均开启 thinking，通过 Kimi Code CLI 运行，temperature 为 $1.0$、top-p 为 $0.95$，context length 为 $262{,}144$ tokens；最终分数为评测点 pass rate 的平均，并取三次运行平均。Kimi Code Bench v2 是发布方自建 benchmark；另外两项 benchmark 的题目与评测流程各有具体边界。数值应作为该模型卡报告的比较结果引用，不能改写成独立架构消融或普遍性能保证。[模型卡和脚注](https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/74797c9c62378b951a1f6fcf5c4631024e9b8bef/README.md)支持报告的数值及条件。

### 94.5.3 约 30% 思考 token 下降不能归因于架构

模型卡另称思考 token 用量相较 K2.6 约减少 30%。所查材料没有在这项摘要旁给出足以完全复算的任务分母、样本构成或逐任务统计；也没有区分架构、数据、后训练、提示、harness 和停止规则的影响。因此这里保留为发布方的行为主张，不将其写成延迟降低、成本等比例下降或架构升级效果。

编码 Agent 的工具权限、状态恢复、patch 验证和任务级 verifier 属于模型外系统。若要分析完整任务成功率，应同时看到模型、工具和评分流程；Agent harness 见[第十七册](../../book-17-agent-tool-use/目录.md)及[第二十册](../../book-20-agent-harness-runtime/目录.md)，多轮 serving 与执行账本见[第二十四册第 32 章](../../book-24-llm-inference-engine/chapters/32-multi-turn-tool-use和agent-serving支持.md)。

## 94.6 沿一个代码 token 复走结构路径

下面用一个明确标为教学设定的代码片段走查单个 token。它展示公开 MoE/MLA 字段可以怎样放进 Transformer 计算路径，不对应 K2.7 Code 的实际隐藏状态、router 输出或模型运行记录。

### 94.6.1 当前 token 的表示与历史注意力信息

假设输入中某个代码位置已经变成 token ID，并在第 $t$ 个位置形成隐藏向量 $h_t$。进入注意力模块后，模型从当前表示产生 query，并读取历史位置所保留的注意力状态。按通用 MLA 机制，历史 key/value 信息通过较紧凑的 KV latent 表示，位置相关信息走与 RoPE 兼容的路径；K2.7 配置公开了 query/KV rank 和 rotary/non-rotary 维度。

| 当前看到的对象 | 在路径中的作用 | K2.7 固定配置能确认什么 |
|---|---|---|
| 当前隐藏表示 $h_t$ | 产生当前注意力 query | 具体数值未公开 |
| 历史 KV latent | 提供已读 token 的内容信息 | 配置公开 `kv_lora_rank` 字段，实际缓存张量未给出 |
| rotary 位置线索 | 让注意力区分历史位置关系 | 配置公开 `qk_rope_head_dim`，具体 kernel 未披露 |

这一步说明 MLA 调整的是历史注意力状态的表示方式；它没有告诉我们一次 K2.7 Code 请求实际占用多少缓存字节，也不能证明某个长代码文件一定能被准确检索。

### 94.6.2 从 hidden state 经过 top-8 与 shared expert

注意力输出传到 MoE 子层后，router 面对 $384$ 个 routed expert 候选。按固定配置，每个 token 的 routed 选择数为 $8$；模型卡还单独列出 $1$ 个 shared expert。为了让读者看清状态变化，可以在教学表里把被选项写成 E17、E42 等假名，但不能声称它们就是 K2.7 实际选择的专家。

选中分支对这个 token 的表示执行专家变换，路由权重和该层其他路径共同产生新的隐藏表示，随后继续进入后续层。真实分数、权重、expert-to-device placement 和通信轨迹都未在模型卡/config 中公开。本节用通用 MoE 机制说明流程，以[DeepSeek-V2 论文](https://arxiv.org/html/2405.04434v5)和[本册 MoE 专题](21-MoE路线Switch-GShard-Mixtral-DeepSeek.md)为机制入口。

为了看清一次路由后的状态变化，设一个教学用的标量投影：384 个候选中已选出的 8 个 routed experts 得到归一化权重 $0.20, 0.16, 0.15, 0.13, 0.12, 0.10, 0.08, 0.06$，对应的专家输出假设为 $1, 0, 2, 1, -1, 0, 2, 1$。那么 routed 分支对这个玩具表示的加权贡献为：

```math
y_{\mathrm{routed}} = 0.20 \times 1 + 0.16 \times 0 + 0.15 \times 2 + 0.13 \times 1 + 0.12 \times (-1) + 0.10 \times 0 + 0.08 \times 2 + 0.06 \times 1 = 0.73
```

这里的权重和输出都是人为设置的标量，目的是让读者复算“选中的专家各自变换表示，再按路由权重汇合”这一局部动作；它们不对应 K2.7 的真实向量、路由分数或专家编号。该算式只表示 routed 分支，K2.7 公开材料没有给出 shared expert 与 routed 输出的精确合并公式。

### 94.6.3 把主干结构、权重表示和 Agent 执行收在不同层

走完这条路径后，可以把结论放回各自层级：MLA 改变历史键值信息的表示；MoE 让 token 只经由部分专家分支；INT4 schema 描述 checkpoint 中一部分线性权重如何编码。它们都是架构或权重层面的公开事实，但不是 Coding Agent 如何打开文件、执行命令、恢复会话或验证补丁的完整解释。

K2.7 Code 的长程编码任务表现还依赖模型训练、提示、工具与评分环境，而这些因果信息没有被公开配置充分区分。面试时可以据此先问“这条结论属于哪个层”，再追问“对应什么来源、条件与未公开变量”。这比把激活参数、上下文长度、量化位宽和 benchmark 分数直接拼成性能结论更可靠。

## 94.7 参考资料

- [Kimi K2.7 Code 模型卡固定 revision](https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/74797c9c62378b951a1f6fcf5c4631024e9b8bef/README.md)
- [Kimi K2.7 Code 配置固定 revision](https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/74797c9c62378b951a1f6fcf5c4631024e9b8bef/config.json)
- [Kimi K2.7 Code 部署指南固定 revision](https://huggingface.co/moonshotai/Kimi-K2.7-Code/blob/74797c9c62378b951a1f6fcf5c4631024e9b8bef/docs/deploy_guidance.md)
- [DeepSeek-V2 技术报告 v5](https://arxiv.org/html/2405.04434v5)，§2.1–2.2
- [MS&E 319 Lecture 4：Mixtures of Experts](https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf)
- [LLM & VLM Course：Attention variants and the KV cache](https://mseyfi.github.io/llm-vlm/transformers/attention-variants-1-mha-mqa-gqa-mla.html)

## 本章面试题

**Q1：Kimi K2.7 Code 的模型卡与配置公开了哪些结构字段？**
回答要点：公开配置/模型卡可能确认稀疏 MoE、MLA、长上下文/位置、INT4 量化与上下文窗口等；模型称为 K2.6 基础上，需对比两版配置/报告。未披露训练数据/路由/编码实现。

**Q2：从公开字段还原稀疏 MoE 主干时要注意什么？**
回答要点：区分总参数、活跃参数/top-k、专家数/共享专家、dense 层、注意力层数/MLA 维度、embedding/多模态；模型卡命名/metadata 可能简化，需要固定 revision 查 config。

**Q3：MLA 与长上下文配置怎样一起读？**
回答要点：MLA 压缩 KV latent/位置分支，影响每 token 缓存；上下文窗口/位置字段说明可处理长度，但有效检索还需训练/评测。INT4 权重减少参数显存，不自动减少 KV 或激活。

**Q4：Native INT4 的“Native”能说明什么？**
回答要点：可能说明权重以 INT4 格式存储/训练/推理支持（而非事后量化），但仍需看量化粒度/分组、尺度、激活精度和内核支持；名称不证明精度损失或速度提升。

**Q5：“Code”与长程编码结果的证据边界是什么？**
回答要点：公开报告可能展示编码 benchmark/任务成功率；结果绑定任务、语言、仓库、工具/harness、上下文/预算、评分器与模型版本。编码能力不等于通用推理或生产代码质量。

**Q6：沿一个代码 token 复走结构路径应展示什么？**
回答要点：token 进入 embedding→经 MoE 路由（top-k 专家/共享）→MLA attention（压缩 KV+位置）→多层残差/FFN→输出；同时标注 INT4 权重/激活、KV 精度和上下文长度对路径/成本的影响，明确是示意非运行日志。

**Q7：INT4 与 MLA 的显存账本怎样分开？**
回答要点：权重显存≈总参数×位宽/8+尺度元数据；KV cache 按 MLA latent 维度/层数/序列/batch/精度；激活/缓存另算。降低权重位数不按比例降低 KV。

**Q8：K2.7 Code 与 K2.6 的继承/变化应怎样验证？**
回答要点：比较公开配置/模型卡/报告的字段：层数、专家、MLA/上下文、量化、训练/后训练/代码任务；若未公开则标未知，不能按版本号假设架构变化。

**Q9：长程编码代理场景需要哪些系统证据？**
回答要点：工具/沙箱、仓库/测试环境、权限、上下文/压缩、步数/预算、失败恢复、diff/测试验收和成本；模型架构只一部分，编码 benchmark/Agent 结果不能替代系统验证。

**Q10：面试中怎样回答 K2.7 Code 架构？**
回答要点：先固定版本/配置，说明稀疏 MoE+MLA+长上下文+INT4 可确认部分；区分权重表示/模型结构/训练与代码能力证据；讲 INT4 与 KV 账本和 harness 边界，不把产品名当内部实现。
