# 第 87 章：GPT-OSS：开放权重 MoE、Harmony 协议与可变推理

GPT-OSS 是一组公开权重的自回归 MoE Transformer。读懂它，需要把几个经常混在一起的量分开：模型总共有多少参数、一个 token 的路由路径经过多少参数、checkpoint 存了多少字节；还要看每层注意力直接能读多远、哪些层恢复全局读取，以及模型输出的 Harmony 标记分别结束消息、结束采样还是交出控制权。本章沿这些结构关系解释 GPT-OSS-120b 和 GPT-OSS-20b，并将模型公开字段与部署性能、宿主执行能力区分开来。

本章以 OpenAI [官方模型卡](https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf)和[发布说明](https://openai.com/index/introducing-gpt-oss/)为模型证据，以固定版本的 [Harmony 格式说明](https://github.com/openai/harmony/blob/e0ce87d1c3b9f59dec2e27de4770c769f03ebbd3/docs/format.md)核对协议字段。MoE、稀疏注意力、参数统计、量化及 reasoning effort 的通用机制由相关章节主讲；这里聚焦 GPT-OSS 的具体组合。

## 87.1 GPT-OSS 模型身份与公开结构字段

两个 GPT-OSS 尺寸共享主要的 decoder block 设计，但层数、权重总量和每 token 激活参数不同。先把发布简称与模型卡的精确口径对齐，才能进一步判断计算路径、参数容量和文件大小各自代表什么。

### 87.1.1 120b 与 20b：两种规模而非两个结构路线

OpenAI 模型卡给出的两个模型规模如下。发布说明使用更易记的 117B 和 21B 简称；这些是四舍五入后的总参数量，不是另一组检查点。

| 模型 | 层数 | 总参数 | 每 token active 参数 | checkpoint 大小 |
| --- | ---: | ---: | ---: | ---: |
| gpt-oss-120b | 36 | 116.83B（发布简称 117B） | 5.13B | 60.8 GiB |
| gpt-oss-20b | 24 | 20.91B（发布简称 21B） | 3.61B | 12.8 GiB |

模型卡的 active 参数统计包含 unembedding 参数，不包含 embedding 参数。比较不同来源时必须保留这个口径，否则相近的数字可能实际数了不同的模型组件。checkpoint 大小是发布文件的体积，不能直接当成推理时的显存占用。

“开放权重”描述的是发布了可取得的模型参数。模型卡将权重发布在 Apache 2.0 许可下，并同时引用 OpenAI 使用政策；这不代表训练数据、清洗代码和完整训练配方都一并公开。

### 87.1.2 Decoder block 的共有部分与 MoE 落点

两种模型的 residual stream 维度都是 2880。模型卡说明 attention 和 MoE block 前都对激活应用 RMSNorm，因此属于 Pre-LN 布局。对一层输入来说，attention 子层读取归一化后的表示，再把输出加回 residual stream；随后 MoE 子层读取更新后的表示，再将自己的输出加回去。残差支路保留此前的表示，子层则在其上写入新的信息。

前馈部分采用 gated SwiGLU。发布方特别说明实现包含 clamp 和 residual connection，但模型卡没有在架构概述中给出足以重建全部算子的细节。本章保留这项结构说明，不把某个框架实现的细节推成模型定义。

## 87.2 Top-4 MoE：总容量与 token 路径如何分离

GPT-OSS 的稀疏性出现在前馈路径：router 为每个 token 选择少数专家，而模型仍保有所有专家的权重。120b 模型每个 MoE block 有 128 个专家，20b 有 32 个；两者都为每个 token 选择其中 4 个。被选中的 expert output 按 router 分数归一化后合并。总专家数说明模型有多大的参数容量，top-4 则说明一个 token 在该 MoE block 中经过哪些专家。

### 87.2.1 从 token 表示到四个专家输出

在一个 MoE block 中，输入表示先经过线性 router，得到每个专家的分数。router 取分数最高的四个专家，再只在这四个分数上做 softmax。四个 expert 分别变换同一个 token 表示，最后以对应权重合成一个结果并回到 residual stream。

下面的分数是教学设定，用于展示“先选、后归一化”的顺序，不是 GPT-OSS 实际 router 输出：

| 专家 | router 分数 | 是否入选 | 入选集合内的权重 |
| --- | ---: | --- | ---: |
| E0 | 0.3 | 否 | — |
| E1 | 1.2 | 是 | 0.242 |
| E2 | 1.7 | 是 | 0.398 |
| E3 | −0.4 | 否 | — |
| E4 | 0.8 | 是 | 0.162 |
| E5 | 1.0 | 是 | 0.198 |
| E6 | −0.9 | 否 | — |
| E7 | 0.2 | 否 | — |

四个入选权重相加约为 1；其余专家没有参与这个 token 在当前 block 的前馈变换。这个轨迹说明 top-4 如何把稀疏计算落到单个 token 上，但不表示整模型只需要容纳四个专家。通用 MoE 路由及容量、dispatch 和负载平衡问题见[第二十一章](21-MoE路线Switch-GShard-Mixtral-DeepSeek.md)。

### 87.2.2 Total、active 与 checkpoint size 的统计口径

三个数字回答不同问题：

- **Total parameters** 记录模型权重账本的总规模，其中包括所有专家以及共享组件。
- **Active parameters per token** 按模型卡的口径，记录一个 token 前向路径会使用的参数规模。
- **Checkpoint size** 记录模型文件的字节数；格式、打包和元数据会影响它，且文件不是推理时全部内存的清单。

因此，5.13B 或 3.61B active 参数不能直接换算成模型只需存下这些权重，也不能独立预测显存、延迟或吞吐。推理时仍要处理全部模型权重的驻留或分片，以及 KV cache、运行时工作区和并发状态。参数账本的一般口径见[第六十六章](66-total-parameters与active-parameters.md)。

## 87.3 交替局部与全局 attention：稀疏层如何保留远程路径

GPT-OSS 的 attention block 交替使用带宽为 128 token 的 banded pattern 与 fully dense pattern。两类层分工不同：局部层限制单层的直接读取范围，dense 层让当前位置重新访问更早的因果上下文。这样的组合建立了跨长距离的信息通路，但可达不等于可靠记住或检索。

### 87.3.1 128-token banded attention 的直接可见范围

在 banded 层中，一个 query 只能对配置窗口内的因果历史位置计算注意力。窗口限制了该层形成的 query-key 配对数量；当序列变长时，这一层不必像 dense attention 那样为每个位置直接比较整个前缀。

这个结构字段只说明单层 attention mask 的直接范围。它不能单独证明端到端速度更快，因为完整推理还受 dense 层、张量布局、内存带宽、批量大小和实现 kernel 影响。滑窗与稀疏 attention 的通用分析见[第十九章](19-Sliding-Window与稀疏注意力.md)。

### 87.3.2 Dense attention 的跨段交换作用

dense 层的 query 可以访问整个可用因果前缀。在局部层之间插入这样的层，模型便能让此前形成的表示与远距离位置直接交互；之后的局部层还能把 dense 层写入的上下文信息继续带入新的表示。

这解释了局部层与全局层为什么能够协作，也限定了结论：dense 层提供的是直接的信息通路，不保证注意力一定落在任务相关位置，更不保证某种长文档问题会得到正确答案。窗口大小、位置范围、任务召回和实际延迟是不同的观测量。

在局部窗口中，信息只能逐层向后传播；插入 dense/full attention 层后，该层 query 可直接读取整个可用因果前缀，把远处证据拉入表示。全局层数量/位置决定跨段交换频率，减少它可能损伤长程检索/整合。

### 87.3.3 GQA 头数改变注意力通道与 KV 规模

模型卡披露每层有 64 个 query heads，每头维度为 64，并使用 8 个 key/value heads。也就是说，每组 8 个 query heads 共用一组 key/value heads，而不是让每个 query head 各自保存独立的 K/V 表示。

较少的 KV heads 缩小了 K/V 投影与缓存表示的头数维度。实际 KV 字节数还取决于层数、上下文长度、batch、数据类型和缓存策略；不能只凭“64 个 Q、8 个 KV”推导某个服务的显存或延迟。GQA 的架构比较见[第十七章](17-LLaMA-GPT-Mistral架构对比.md)，KV 账本见[第十一章](11-kv-cache长上下文推理和显存增长问题.md)及[第六册第三章](../../book-06-llm-deployment/chapters/03-kv-cache与内存管理.md)。

### 87.3.4 RoPE、YaRN 与 128K/131072 字段

模型卡说明模型使用 RoPE，并通过 YaRN 将 dense attention 层的位置范围扩展到 131,072 token；[发布说明](https://openai.com/index/introducing-gpt-oss/)将上下文概览写为 128K。两个数字分别是精确位置数与常用的二进制单位简称。

位置字段描述模型可处理的序列范围，不等同于该范围内每个 token 都能被任务可靠利用。模型质量还受训练、输入内容、注意力路径和任务要求影响。RoPE 与外推机制见[第十八章](18-RoPE与长上下文位置外推.md)。

### 87.3.5 Learned attention bias 提供的无读取选项

模型卡还说明，每个 attention head 的 softmax denominator 带有可学习 bias，使这个 head 可以不把注意力分给任何输入 token。通常的 softmax 会把权重分给可见位置；额外的 bias 为模型增加了“当前无需读取这些位置”的选择。

模型卡将这一设计描述为与 off-by-one attention 和 attention sink 相似，但这个类比不足以重建完整公式或 kernel。本节只解释发布方披露的作用，不把它等同于任一 attention-sink 方法的精确实现。

## 87.4 MXFP4：MoE 权重精度与模型容量

OpenAI 报告使用 post-training quantization 将 MoE 权重表示为 MXFP4，并指出这些权重占模型总参数的 90% 以上。量化落在参数占比最大的专家部分，因而能显著影响权重文件和权重驻留需求；这并不表示所有模型张量都使用相同格式。通用量化格式、误差和部署条件见[第六册第七章](../../book-06-llm-deployment/chapters/07-量化与模型压缩.md)。

### 87.4.1 4.25 bits/parameter 指 MoE 权重

模型卡所列的 4.25 bits per parameter 是 MoE 权重的口径。不能把这个平均位数直接乘以模型卡的全部参数，再当作总 checkpoint 字节数；embedding、attention 和其他组件并不因这句话而自动具有同样表示。它也不表示中间激活采用 4.25 bit，更没有给出某个后端上的量化误差、速度或精度变化。

4.25 bits/parameter 是 MoE 权重的 MXFP4 量化口径（含块尺度等平均开销），不是整模型所有权重/优化器状态或激活的位数。算显存要分权重/优化器/激活/KV/缓存，并按精度/分组/对齐核对，不能直接用总参数乘该位数。

### 87.4.2 checkpoint 字节、GPU 容量与推理性能

模型卡列出 120b 和 20b 的 checkpoint 大小分别为 60.8 GiB 与 12.8 GiB，并将前者对应到单张 80GB GPU、后者对应到低至 16GB 内存系统的发布目标。这是 OpenAI 对模型和其量化权重的发布描述，不是对任意运行时、上下文长度和并发配置的容量保证。

文件大小与推理峰值显存之间还隔着 KV cache、临时工作区、内存碎片和并发状态。即使权重能够驻留，也不能仅由 checkpoint 大小推出每秒 token 数或端到端延迟。此处应将“权重文件大小”“权重驻留”和“服务性能”作为三项分别测量的结果。

## 87.5 Harmony：把角色、channel 与控制权写入响应序列

Harmony 是 GPT-OSS 训练和推理所使用的响应格式。它用特殊 token 标出消息结构，再由角色、channel 和 recipient 等 header 字段说明消息由谁发出、属于什么类型、是否指向工具。模型卡把 Harmony 作为训练格式介绍；固定版本的 [Harmony 文档](https://github.com/openai/harmony/blob/e0ce87d1c3b9f59dec2e27de4770c769f03ebbd3/docs/format.md)进一步列出消息与停止标记。

### 87.5.1 Message 边界、header 字段与 tokenizer

GPT-OSS 使用 o200k_harmony tokenizer。Harmony 消息可以看作由开始标记、header、header/body 分界、内容和结束标记组成。几个关键特殊 token 的职责如下：

| Token | 在消息中的职责 |
| --- | --- |
| **<|start|>** | 开始一条消息，随后是 header |
| **<|channel|>** | 在 header 中引出 channel 字段 |
| **<|message|>** | 结束 header 并开始 body |
| **<|end|>** | 结束一条消息 |
| **<|return|>** | 停止本次 assistant 采样 |
| **<|call|>** | 停止采样并标记工具交接 |

**system**、**developer**、**user**、**assistant** 或工具名称说明消息作者。**analysis**、**commentary**、**final** 是 channel 值；**to=...** 是 recipient 值。这些可见字段文字不是各自独立的特殊 token。token 边界决定字段位置，普通 header 值则说明该位置上的具体角色或含义。模型卡描述了 System、Developer、User、Assistant、Tool 的指令优先级，但这只是对输入关系的说明，不是 Transformer block 的新组件。

Tokenizer、特殊 token 与训练样本的关系由[第五册第三章](../../book-05-llm-training/chapters/03-tokenizer与数据格式.md)主讲。

### 87.5.2 Message end、assistant return 与 tool handoff

下面的合成轨迹用查询状态的工具说明三种结束标记。它展示的是协议结构，不是实际 GPT-OSS 输出：

```text
<|start|>user<|message|>读取请求 R42 的状态。<|end|>
<|start|>assistant<|channel|>commentary to=functions.lookup_status <|constrain|>json<|message|>{"id":"R42"}<|call|>
<|start|>functions.lookup_status to=assistant<|channel|>commentary<|message|>{"status":"ready"}<|end|>
<|start|>assistant<|channel|>final<|message|>请求 R42 已就绪。<|return|>
```

用户消息以 **<|end|>** 结束，表示这一条消息写完；它本身不表示 assistant 已完成回答。assistant 发出带 recipient 的工具请求，并以 **<|call|>** 结束生成，表示接下来要由外部工具处理。工具结果作为一条以工具名为作者的新消息进入序列，之后 assistant 才继续生成最终消息并以 **<|return|>** 停止本次采样。

因此，end 讲的是一条消息的边界，return 讲的是当前模型采样已结束，call 讲的是采样因工具交接而停止。call 并不证明工具已被允许、运行或返回成功；它只是模型生成的协议标记。

### 87.5.3 Harmony 协议不等于模型结构或工具授权

MoE、attention 和权重表示描述模型内部如何处理 token；Harmony 描述输入与输出序列如何把消息和控制状态表达出来。一个模型可以学会生成工具请求，但“生成请求”与“宿主执行动作”是两个不同事件。

工具权限、执行器状态、重试和副作用属于宿主/runtime 的职责，详见[第十七册第二章](../../book-17-agent-tool-use/chapters/02-tool-use与function-calling.md)与[第二十册第二章](../../book-20-agent-harness-runtime/chapters/02-agent-runtime架构.md)。本章只使用这个边界来解释 Harmony 的控制标记，不展开 provider API 或回放机制。

## 87.6 Variable-effort reasoning：固定权重上的请求级选择

GPT-OSS 支持 low、medium、high 三种 reasoning effort。Harmony 格式说明示例在 system message 中写入 “Reasoning: high” 来设置条件。这个设置改变模型在当前输入下的推理行为，不会因此产生三个新的 checkpoint。

### 87.6.1 同一模型身份下的 low、medium 与 high

在模型表格中，low、medium、high 是同一模型身份下的 effort 条件。OpenAI 模型卡报告了两个模型在 AIME 2025 和 GPQA Diamond 上的三档评估，并绘出准确率与平均 CoT 加答案长度之间的关系；该图显示在所测任务中，随着档位和平均输出长度增加，准确率呈平滑上升。

这是两个指定评测上的发布方结果，不能外推成所有任务都按同一幅度受益。实验或报告应把模型身份与 effort 条件分别记录，不能把高 effort 结果当作新模型结构。

### 87.6.2 延迟与表现主张的测量边界

OpenAI 发布说明将 effort 用作在复杂推理和较低延迟响应目标间调整模型行为的选项。模型卡没有公布每档固定 token 配额，也没有给出确定的 GPU 时间或跨实现延迟换算。平均 CoT 长度随 effort 增加，是模型卡对总体评测的观察；它不能预测某一次生成会写出多少 token。

比较 effort 条件时，应固定模型版本、任务、输入和评价方法，并同时报告质量与实际消耗。只知道配置写了 high，不能得出这一次一定更准、更慢或恰好多生成多少 token。

推理预算与不同模型的 thinking-level 约定见[第十六册第十三章](../../book-16-reasoning-models/chapters/13-reasoning-effort与推理预算.md)和[第十四章](../../book-16-reasoning-models/chapters/14-thinking-levels.md)。

## 87.7 从模型卡形成架构判断与面试回答

读 GPT-OSS 的公开字段时，可以沿三条线追问：字段落在模型的哪条路径、它直接支持什么结论、还缺少什么证据。下面的判断题将参数账本、注意力模式、量化格式和协议配置重新连到这些问题。

### 87.7.1 Active parameters 能否回答单卡显存需求

不能只用 active 参数回答。active 参数描述每 token 经过的参数路径，总参数描述模型权重总量，checkpoint 则描述序列化文件大小。实际推理还需要容纳或分片管理权重，并保存上下文 KV 与运行时状态。MXFP4 降低了 MoE 权重的存储位数，但发布方给出的部署目标仍绑定模型、格式和实现条件。

面试中应先问清对方说的“显存”是权重驻留、预填充峰值还是给定并发下的服务峰值，再确定需要哪些参数和缓存数据。把 5.13B active 直接说成 5.13B 权重所需显存，会混淆计算路径与模型存储。

### 87.7.2 局部/全局层如何协作以及不能保证什么

128-token banded layer 限制每个 query 可直接访问的局部历史；dense layer 则允许 query 直接读完整因果前缀。dense 层让远处信息有机会进入当前表示，之后的层可继续处理这份表示。这个机制解释了远程信息如何有路径抵达当前 token，但没有说明模型会在某个任务中正确使用它。

所以，长上下文能力至少要区分最大位置配置、信息通路和任务级检索结果。报告 131,072 位置并不能代替长文档召回测试，也不能单独证明 dense layer 的实测代价。

### 87.7.3 MXFP4 的模型与实现依赖

MXFP4 出现在模型卡的 MoE 权重描述中，4.25 bits per parameter 也只用于该集合。这个字段支持“专家权重使用低位宽量化”的结构判断；它不单独支持精度损失、速度提升或所有权重的内存估算。回答部署问题时，还需区分权重格式、对应算子实现、硬件和实测工作负载。

MXFP4 需要目标硬件/推理框架支持对应低精度算子与反量化；不支持时可能回退到 BF16/FP16，导致显存和速度变化，量化误差也会影响任务。部署前按硬件/内核/精度/任务测质量、延迟和显存。

### 87.7.4 Harmony 和 reasoning effort 属于不同的变化层

Harmony 把消息边界、角色、channel 与控制事件写进序列；reasoning effort 是输入中指定的行为条件；MoE、attention 和 MXFP4 才描述模型计算路径或参数表示。三者作用层次不同，不能把 Harmony 的工具交接标记当成真实执行，也不能把 high effort 当作新权重结构。

回答时先说清楚观察到的字段属于哪一层，再指出该字段能够支持的结论和仍需测量或查询的部分。

Harmony 是输入/输出序列格式与控制 token（角色/channel/事件），属于模型接口/训练数据表示层；reasoning effort 是请求时选择推理强度的控制面，属于生成长度/行为预算。二者都与“能力”有关但改动对象不同，需分别记录。

## 87.8 来源、跨册分工与未公开证据

本章以固定来源记录公开结构，不以实时榜单或运行时 API 作为模型结构的替代证据。模型卡的实验结果、发布博客的圆整数和 Harmony 的特殊 token 分别属于不同资料口径；只有将对象与来源对齐，参数、上下文和 effort 数字才可比较。

### 87.8.1 模型卡、发布博客与 Harmony revision

OpenAI [模型卡 PDF](https://cdn.openai.com/pdf/419b6906-9da6-406c-a19d-1bb078ac7637/oai_gpt-oss_model_card.pdf) 支持 exact 参数、模型组件、量化口径和模型卡评测设置；[发布说明](https://openai.com/index/introducing-gpt-oss/)支持模型简称、128K 概览与 effort 的公开介绍；[固定 Harmony revision](https://github.com/openai/harmony/blob/e0ce87d1c3b9f59dec2e27de4770c769f03ebbd3/docs/format.md)支持消息结构和终止标记语义。模型卡成绩是发布方在指定评测下的结果，不能隔离某一个架构组件的因果贡献。

讲解路径参考了 Cameron Wolfe 的 [GPT-OSS from the Ground Up](https://cameronrwolfe.substack.com/p/gpt-oss) 对 decoder block、GQA、稀疏注意力和 MoE 的逐步组织，以及 Sebastian Raschka 的 [GPT-OSS 120B 架构图](https://sebastianraschka.com/llm-architecture-gallery/models/gpt-oss-120b/)对模型字段的可视化。Ali Janati 的 [20B attention 与 MoE 重实现](https://alijanati.com/articles/gpt-oss-20b/)帮助观察局部 mask 和 top-4 专家路径怎样落到具体张量操作；它是组件重实现，不是 OpenAI 的完整模型或生产 profile。上述解释材料用于理解对象关系，涉及公开规格的主张均以模型卡和固定格式说明为准。

### 87.8.2 基础机制和跨册职责

MoE 路由、稀疏 attention、模型配置对照、RoPE 和 active/total 参数账本分别由[第二十一章](21-MoE路线Switch-GShard-Mixtral-DeepSeek.md)、[第十九章](19-Sliding-Window与稀疏注意力.md)、[第十七章](17-LLaMA-GPT-Mistral架构对比.md)、[第十八章](18-RoPE与长上下文位置外推.md)和[第六十六章](66-total-parameters与active-parameters.md)主讲；KV cache 见[第十一章](11-kv-cache长上下文推理和显存增长问题.md)。

Harmony token 与训练数据的连接见[第五册第三章](../../book-05-llm-training/chapters/03-tokenizer与数据格式.md)，量化细节见[第六册第七章](../../book-06-llm-deployment/chapters/07-量化与模型压缩.md)，通用推理预算和档位见[第十六册第十三、十四章](../../book-16-reasoning-models/chapters/13-reasoning-effort与推理预算.md)和[第十四章](../../book-16-reasoning-models/chapters/14-thinking-levels.md)。模型调用工具后的宿主执行由[第十七册第二章](../../book-17-agent-tool-use/chapters/02-tool-use与function-calling.md)和[第二十册第二章](../../book-20-agent-harness-runtime/chapters/02-agent-runtime架构.md)主讲；GPT-OSS 特定 provider、回放与安全细节属于宿主/runtime 和安全讨论，不属于本章架构范围。

### 87.8.3 未披露信息和后续核验条件

公开模型卡没有提供足以完整重建训练流程的数据集清单、优化器和 reward/rollout recipe，也没有按单一组件隔离整模型 benchmark 的结果。模型卡所列的参数、注意力、量化和 effort 信息不能替代这些缺项。

上述公开资料没有给出独立测量的 MXFP4 误差、各后端的实际缓存占用与速度，也没有为每一种 effort 条件建立跨任务的收益保证。性能结论必须绑定具体模型版本、运行时、任务与测量口径；模型卡的内存目标或总体 benchmark 分数都不能补齐这些证据。

## 本章面试题

**Q1：GPT-OSS 的模型身份与公开结构字段有哪些？**
回答要点：OpenAI 开放权重模型，公开配置可确认层数、hidden/head、GQA、MoE 专家/top-k、交替局部/全局 attention、MXFP4 等（按模型卡/revision）；训练数据细节/架构未完全公开。

**Q2：Top-4 MoE 怎样分离总容量与 token 路径？**
回答要点：每层有多个专家，每 token 通过 router 选择 top-4 专家计算 FFN；总参数包括全部专家，激活参数仅 top-4 专家加共享/attention。总容量大但每 token 计算较低，路由/负载需管理。

**Q3：交替局部与全局 attention 怎样保留远程路径？**
回答要点：多数层使用滑动窗口/局部（或banded）attention 降低计算，周期性/稀疏插入 dense/full attention 层让 query 直接访问远距离历史；远程信息可通过全局层加载/整合，窗口层负责局部细节。

**Q4：为什么 dense attention 层对跨段交换重要？**
回答要点：局部层只能看窗口，远处信息需经过多层传播；dense/global 层使任意 query 直接读取整个可用前缀，提供跨段直接路径和全局交换。去掉它可能削弱长程检索/整合。

**Q5：MXFP4 的 4.25 bits/parameter 指哪些权重？**
回答要点：模型卡的 MXFP4 指 MoE 权重以 4-bit 浮点块格式存储（含块尺度等开销，平均约 4.25 bits/parameter）；不是所有权重/激活/优化器都用同一精度，显存要分项计算。

**Q6：MXFP4 的模型与实现依赖是什么？**
回答要点：需要对应量化 kernel/硬件支持（如目标 GPU 的 FP4 指令/反量化路径）和推理框架；不支持时回退/反量化会改变速度/显存，质量也受量化误差影响。

**Q7：Harmony 把角色、channel 与控制事件写进序列是什么？**
回答要点：Harmony 是模型响应/对话格式协议，使用结构化 token 区分角色、channel（分析/最终）、工具/控制事件等，让模型输入输出可解析/控制；它改变接口/数据格式，不是 attention 架构本身。

**Q8：Harmony 与 reasoning effort 为什么属于不同变化层？**
回答要点：Harmony 是序列/消息格式和控制 token 协议（训练/推理接口）；reasoning effort 是请求时选择推理强度/预算的控制面。前者影响表示格式，后者影响生成长度/行为，需按 API 文档核对。

**Q9：Variable-effort reasoning 在固定权重上怎样工作？**
回答要点：同一模型受理层 effort（低/中/高）控制可用的推理 token/计算/搜索策略；高 effort 通常更慢/更贵，质量收益按任务变化。它不改变模型参数，不能跨模型映射等级。

**Q10：面试中怎样评价 GPT-OSS 的开放架构？**
回答要点：说明它公开权重/配置，适合本地部署和架构研究；同时注意 MoE 总/激活、MXFP4 量化、交替局部/全局与 Harmony/effort 分层，性能/质量须按硬件/实现/任务测量。
