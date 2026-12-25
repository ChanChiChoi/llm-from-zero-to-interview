# 第 87 章：GPT-OSS：开放权重 MoE、Harmony 协议与可变推理 章节大纲

## 本章中心思想

GPT-OSS 是一组公开权重的自回归 MoE Transformer。读懂它，需要把几个经常混在一起的量分开：模型总共有多少参数、一个 token 的路由路径经过多少参数、checkpoint 存了多少字节；还要看每层注意力直接能读多远、哪些层恢复全局读取，以及模型输出的 Harmony 标记分别结束消息、结束采样还是交出控制权。

## 小节中心思想与知识范围

## 87.1 GPT-OSS 模型身份与公开结构字段

中心思想：两个 GPT-OSS 尺寸共享主要的 decoder block 设计，但层数、权重总量和每 token 激活参数不同。先把发布简称与模型卡的精确口径对齐，才能进一步判断计算路径、参数容量和文件大小各自代表什么。

### 87.1.1 120b 与 20b：两种规模而非两个结构路线

中心思想：OpenAI 模型卡给出的两个模型规模如下。发布说明使用更易记的 117B 和 21B 简称；这些是四舍五入后的总参数量，不是另一组检查点。

### 87.1.2 Decoder block 的共有部分与 MoE 落点

中心思想：两种模型的 residual stream 维度都是 2880。模型卡说明 attention 和 MoE block 前都对激活应用 RMSNorm，因此属于 Pre-LN 布局。

## 87.2 Top-4 MoE：总容量与 token 路径如何分离

中心思想：GPT-OSS 的稀疏性出现在前馈路径：router 为每个 token 选择少数专家，而模型仍保有所有专家的权重。120b 模型每个 MoE block 有 128 个专家，20b 有 32 个；两者都为每个 token 选择其中 4 个。

### 87.2.1 从 token 表示到四个专家输出

中心思想：在一个 MoE block 中，输入表示先经过线性 router，得到每个专家的分数。router 取分数最高的四个专家，再只在这四个分数上做 softmax。

### 87.2.2 Total、active 与 checkpoint size 的统计口径

中心思想：三个数字回答不同问题：

## 87.3 交替局部与全局 attention：稀疏层如何保留远程路径

中心思想：GPT-OSS 的 attention block 交替使用带宽为 128 token 的 banded pattern 与 fully dense pattern。

### 87.3.1 128-token banded attention 的直接可见范围

中心思想：在 banded 层中，一个 query 只能对配置窗口内的因果历史位置计算注意力。窗口限制了该层形成的 query-key 配对数量；当序列变长时，这一层不必像 dense attention 那样为每个位置直接比较整个前缀。

### 87.3.2 Dense attention 的跨段交换作用

中心思想：dense 层的 query 可以访问整个可用因果前缀。在局部层之间插入这样的层，模型便能让此前形成的表示与远距离位置直接交互；之后的局部层还能把 dense 层写入的上下文信息继续带入新的表示。

### 87.3.3 GQA 头数改变注意力通道与 KV 规模

中心思想：模型卡披露每层有 64 个 query heads，每头维度为 64，并使用 8 个 key/value heads。也就是说，每组 8 个 query heads 共用一组 key/value heads，而不是让每个 query head 各自保存独立的 K/V 表示。

### 87.3.4 RoPE、YaRN 与 128K/131072 字段

中心思想：模型卡说明模型使用 RoPE，并通过 YaRN 将 dense attention 层的位置范围扩展到 131,072 token；发布说明将上下文概览写为 128K。

### 87.3.5 Learned attention bias 提供的无读取选项

中心思想：模型卡还说明，每个 attention head 的 softmax denominator 带有可学习 bias，使这个 head 可以不把注意力分给任何输入 token。

## 87.4 MXFP4：MoE 权重精度与模型容量

中心思想：OpenAI 报告使用 post-training quantization 将 MoE 权重表示为 MXFP4，并指出这些权重占模型总参数的 90% 以上。量化落在参数占比最大的专家部分，因而能显著影响权重文件和权重驻留需求；这并不表示所有模型张量都使用相同格式。

### 87.4.1 4.25 bits/parameter 指 MoE 权重

中心思想：模型卡所列的 4.25 bits per parameter 是 MoE 权重的口径。不能把这个平均位数直接乘以模型卡的全部参数，再当作总 checkpoint 字节数；embedding、attention 和其他组件并不因这句话而自动具有同样表示。

### 87.4.2 checkpoint 字节、GPU 容量与推理性能

中心思想：模型卡列出 120b 和 20b 的 checkpoint 大小分别为 60.8 GiB 与 12.8 GiB，并将前者对应到单张 80GB GPU、后者对应到低至 16GB 内存系统的发布目标。

## 87.5 Harmony：把角色、channel 与控制权写入响应序列

中心思想：Harmony 是 GPT-OSS 训练和推理所使用的响应格式。它用特殊 token 标出消息结构，再由角色、channel 和 recipient 等 header 字段说明消息由谁发出、属于什么类型、是否指向工具。

### 87.5.1 Message 边界、header 字段与 tokenizer

中心思想：GPT-OSS 使用 o200k_harmony tokenizer。Harmony 消息可以看作由开始标记、header、header/body 分界、内容和结束标记组成。

### 87.5.2 Message end、assistant return 与 tool handoff

中心思想：下面的合成轨迹用查询状态的工具说明三种结束标记。它展示的是协议结构，不是实际 GPT-OSS 输出：

### 87.5.3 Harmony 协议不等于模型结构或工具授权

中心思想：MoE、attention 和权重表示描述模型内部如何处理 token；Harmony 描述输入与输出序列如何把消息和控制状态表达出来。一个模型可以学会生成工具请求，但“生成请求”与“宿主执行动作”是两个不同事件。

## 87.6 Variable-effort reasoning：固定权重上的请求级选择

中心思想：GPT-OSS 支持 low、medium、high 三种 reasoning effort。Harmony 格式说明示例在 system message 中写入 “Reasoning: high” 来设置条件。

### 87.6.1 同一模型身份下的 low、medium 与 high

中心思想：在模型表格中，low、medium、high 是同一模型身份下的 effort 条件。OpenAI 模型卡报告了两个模型在 AIME 2025 和 GPQA Diamond 上的三档评估，并绘出准确率与平均 CoT 加答案长度之间的关系；该图显示在所测任务中，随着档位和平均输出长度增加，准确率呈平滑上升。

### 87.6.2 延迟与表现主张的测量边界

中心思想：OpenAI 发布说明将 effort 用作在复杂推理和较低延迟响应目标间调整模型行为的选项。模型卡没有公布每档固定 token 配额，也没有给出确定的 GPU 时间或跨实现延迟换算。

## 87.7 从模型卡形成架构判断与面试回答

中心思想：读 GPT-OSS 的公开字段时，可以沿三条线追问：字段落在模型的哪条路径、它直接支持什么结论、还缺少什么证据。下面的判断题将参数账本、注意力模式、量化格式和协议配置重新连到这些问题。

### 87.7.1 Active parameters 能否回答单卡显存需求

中心思想：不能只用 active 参数回答。active 参数描述每 token 经过的参数路径，总参数描述模型权重总量，checkpoint 则描述序列化文件大小。实际推理还需要容纳或分片管理权重，并保存上下文 KV 与运行时状态。

### 87.7.2 局部/全局层如何协作以及不能保证什么

中心思想：128-token banded layer 限制每个 query 可直接访问的局部历史；dense layer 则允许 query 直接读完整因果前缀。dense 层让远处信息有机会进入当前表示，之后的层可继续处理这份表示。

### 87.7.3 MXFP4 的模型与实现依赖

中心思想：MXFP4 出现在模型卡的 MoE 权重描述中，4.25 bits per parameter 也只用于该集合。这个字段支持“专家权重使用低位宽量化”的结构判断；它不单独支持精度损失、速度提升或所有权重的内存估算。

### 87.7.4 Harmony 和 reasoning effort 属于不同的变化层

中心思想：Harmony 把消息边界、角色、channel 与控制事件写进序列；reasoning effort 是输入中指定的行为条件；MoE、attention 和 MXFP4 才描述模型计算路径或参数表示。

## 87.8 来源、跨册分工与未公开证据

中心思想：本章以固定来源记录公开结构，不以实时榜单或运行时 API 作为模型结构的替代证据。模型卡的实验结果、发布博客的圆整数和 Harmony 的特殊 token 分别属于不同资料口径；只有将对象与来源对齐，参数、上下文和 effort 数字才可比较。

### 87.8.1 模型卡、发布博客与 Harmony revision

中心思想：OpenAI 模型卡 PDF 支持 exact 参数、模型组件、量化口径和模型卡评测设置；发布说明支持模型简称、128K 概览与 effort 的公开介绍；固定 Harmony revision支持消息结构和终止标记语义。

### 87.8.2 基础机制和跨册职责

中心思想：MoE 路由、稀疏 attention、模型配置对照、RoPE 和 active/total 参数账本分别由第二十一章、第十九章、第十七章、第十八章和第六十六章主讲；KV cache 见第十一章。

### 87.8.3 未披露信息和后续核验条件

中心思想：公开模型卡没有提供足以完整重建训练流程的数据集清单、优化器和 reward/rollout recipe，也没有按单一组件隔离整模型 benchmark 的结果。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
