# 第 87 章 GPT-OSS：开放权重 MoE、Harmony 协议与可变推理

本章以 OpenAI 官方模型卡披露的 `gpt-oss-120b` 与 `gpt-oss-20b` 为固定案例，沿稀疏专家路径、交替局部/全局注意力、MoE 权重 MXFP4 表示和 Harmony 响应序列解释其结构与使用边界。两种规模、active 参数、上下文字段、推理档位和部署目标分别属于模型结构、报告口径、协议或发布方主张，不能合并为同一性能结论。通用 MoE、滑窗注意力、Harmony 训练格式、量化、reasoning effort 和 Agent runtime 分别由本册其他章节及第 5、6、16、17、20 册主讲。

## 87.1 GPT-OSS 模型身份与公开结构字段

本节界定两个开放权重模型的共同骨架与规模差异，并把模型卡中精确值和发布博客的 rounded figures 分开记录。读者应能据固定来源辨认模型层数、残差维度、注意力/FFN 组成和 checkpoint 字节口径，而不把 GPT-OSS 结构迁移到 OpenAI 的闭源 GPT 产品。

### 87.1.1 120b 与 20b：两种规模而非两个结构路线

模型卡分别列出 36/24 层、116.83B/20.91B total parameters、5.13B/3.61B active parameters 和 60.8/12.8 GiB checkpoint size；官方发布页将 total 参数量简写为 117B/21B。开放权重指公开模型参数，并不自动表示训练数据与完整 recipe 全部开放。两种规模共享主要 block 选择，但权重容量、激活规模与层数不同，不应按简称抹去精确口径。

### 87.1.2 Decoder block 的共有部分与 MoE 落点

两种模型均以 residual stream、Pre-LN/RMSNorm、attention 子层和 SwiGLU MoE FFN 构成自回归 Transformer。模型卡给出残差维度 2880，并指出该 SwiGLU 实现含 clamping 与 residual connection；MoE 的完整 token 路由和方法差异由[第二十一章](21-MoE路线Switch-GShard-Mixtral-DeepSeek.md)讲解，本节只定位 GPT-OSS 的实例结构。

## 87.2 Top-4 MoE：总容量与 token 路径如何分离

两个模型的 MoE 层都让 router 为每个 token 选择 4 个专家，并只在选中集合内对路由分数归一化后组合专家输出。120b 从 128 个专家中选 4 个，20b 从 32 个中选 4 个；这使每个 token 的 FFN 计算路径比总专家容量窄，但没有让未选专家权重从 checkpoint 或部署系统中消失。

### 87.2.1 从 token 表示到四个专家输出

模型卡支持的具体路径是 residual activation 经线性 router 评分、top-4 专家选择、对被选分数作 softmax 权重、执行 SwiGLU expert 并合并输出。该数据流说明条件计算发生在 FFN 路径；capacity、token packing、设备 dispatch 与 all-to-all 的实现细节不由模型卡完整规定。

### 87.2.2 Total、active 与 checkpoint size 的统计口径

模型卡报告 total/active 参数和 60.8/12.8 GiB checkpoint size，并注明 active 口径计入 unembedding、不计 embedding。active 数可帮助读者比较每 token 路径规模，但不等于全部权重字节、运行显存或延迟；一般账本见[第六十六章](66-Total-Parameters与Active-Parameters.md)。

## 87.3 交替局部与全局 attention：稀疏层如何保留远程路径

GPT-OSS 沿用交替的 banded-window 与 fully dense attention pattern，窗口带宽为 128 token。局部层限制单层直接读取的历史范围，dense 层重新提供对远程历史的直接交换路径；跨层传播理论上可把局部信息带到更远位置，但不保证长上下文任务可靠召回。模式与信息传播的通用机制见[第十九章](19-Sliding-Window与稀疏注意力.md)。

### 87.3.1 128-token banded attention 的直接可见范围

局部层只让当前位置读取模型卡所述带宽内的因果历史，因此单层 attention pair 数低于全历史连接。该数字描述该层的窗口配置，不是整个模型的上下文长度，也不能单独推出实际 kernel 加速。

### 87.3.2 Dense attention 的跨段交换作用

交替中的 dense 层能够在其位置直接访问更早的上下文，使局部层产生的表示可重新与全序列信息交互。分析它的作用应跟踪层序和信息路径，同时区分理论可达、训练形成的可用表征与任务测得的远程检索质量。

### 87.3.3 GQA 头数改变注意力通道与 KV 规模

模型卡列出 64 个 query heads、每头维度 64，并使用 8 个 key/value heads。每组 8 个 query heads 共用一组 key/value heads，改变了 K/V 投影与缓存表示；配置比较见[第十七章](17-LLaMA-GPT-Mistral架构对比.md)，KV 记账见[第十一章](../../../book-21-transformer-architecture-evolution/chapters/11-kv-cache长上下文推理和显存增长问题.md)和[第六册第三章](../../../book-06-llm-deployment/chapters/03-kv-cache与内存管理.md)。

### 87.3.4 RoPE、YaRN 与 128K/131072 字段

模型卡说明使用 RoPE，并通过 YaRN 将 dense attention 的位置范围扩展到 131,072；OpenAI 发布页把上下文概览写为 128K。两种表达与各自来源口径相符，均不能证明任意任务可稳定使用全部位置。RoPE 与长上下文扩展的通用机制见[第十八章](18-RoPE与长上下文位置外推.md)。

### 87.3.5 Learned attention bias 提供的无读取选项

模型卡称每个 attention head 在 softmax denominator 中带有 learned bias，使注意力可以对任何 token 都不分配权重。公开说明支持这一机制意图，但不提供从该描述复原完整实现的依据；它与某篇 attention-sink 方法的具体公式或 kernel 不应混同。

## 87.4 MXFP4：MoE 权重精度与模型容量

OpenAI 报告对模型进行 post-training quantization，将 MoE 权重表示为 MXFP4，并称此类权重占总参数 90% 以上。该设计把低比特存储放在模型结构中占比最大的专家权重上；它降低权重存储门槛，也要求后端支持相应布局和计算路径。一般量化误差、格式、kernel 与部署账本由[第六册第七章](../../../book-06-llm-deployment/chapters/07-量化与模型压缩.md)主讲。

### 87.4.1 4.25 bits/parameter 指 MoE 权重

模型卡给出的 4.25 bits/parameter 是 MXFP4 MoE 权重口径，不能套到 embedding、attention 等所有参数，也不表示模型计算时所有中间激活都采用相同精度。该数值支持格式和存储表述，不单独揭示舍入误差、量化校准或各层敏感度。

### 87.4.2 checkpoint 字节、GPU 容量与推理性能

模型卡报告 60.8/12.8 GiB checkpoint，并称 120b 单张 80GB GPU 和 20b 最低 16GB 系统为目标条件。文件大小与部署峰值显存之间还隔着 KV、workspace、通信、并发与 runtime 临时量；官方目标不代表任意后端都达到相同吞吐或服务质量。

## 87.5 Harmony：把角色、channel 与控制权写入响应序列

OpenAI 将 Harmony 作为 GPT-OSS 训练与推理使用的响应格式。它把 message 边界、header 元数据、角色、channel、recipient 与 body 序列化到同一 token 流中，使 assistant 的普通消息、回合结束和工具交接具有不同标记。这里关注模型输入/输出的协议结构及其与模型 block 的边界；tokenizer 与训练数据处理见[第五册第三章](../../../book-05-llm-training/chapters/03-tokenizer与数据格式.md)，模型提出工具调用后的宿主执行由[第十七册第二章](../../../book-17-agent-tool-use/chapters/02-tool-use与function-calling.md)和[第二十册第二章](../../../book-20-agent-harness-runtime/chapters/02-agent-runtime架构.md)主讲。

### 87.5.1 Message 边界、header 字段与 tokenizer

`o200k_harmony` 为 GPT-OSS 使用的 tokenizer；特殊 token 为消息建立 start、header/body 分界、channel 和消息结束等结构位置。`system`、`developer`、`user`、`assistant` 或工具名标明 message 作者，`analysis`、`commentary`、`final` 及 `to=...` 是 header 中的普通字段值，不是额外的模型角色，也不等同于 Transformer 内部层。正文与 header 由明确的边界 token 分开，解析时必须按 token 序列而不是可见字符串猜测字段。

### 87.5.2 Message end、assistant return 与 tool handoff

同一序列中 `<|end|>` 结束当前 message，后续仍可接另一条 assistant message；`<|return|>` 是模型完成本次采样的停止标记；`<|call|>` 是模型交出控制权、请求工具处理的停止标记。以查询状态为例，assistant 的工具定向 message 在 header 写出 recipient，body 交付参数并以 `<|call|>` 结束；工具结果以工具名作为作者形成新 message，assistant 再继续生成。`<|call|>` 只表达协议中的交接，不证明宿主已授权或工具已执行；具体 token 语义按固定 Harmony 文档版本解释。

### 87.5.3 Harmony 协议不等于模型结构或工具授权

Harmony 描述的是模型接收/生成的序列化结构与控制标记，不能据此推断新的 attention 或 MoE 组件。角色层级影响模型对指令冲突的排序，但不等同于运行时授权系统；模型输出带 recipient 的请求也不等于工具已经执行。权限、执行、状态回放与 provider API 属于宿主/runtime 主题，本章只说明模型协议的边界。

## 87.6 Variable-effort reasoning：固定权重上的请求级选择

OpenAI 将 `low`、`medium`、`high` 描述为 gpt-oss 的 reasoning effort 选择，Harmony 文档示范把 `Reasoning: high` 等要求写入 system message。档位不构成额外 checkpoint，也没有公开固定的一档 token 数、GPU 时间或跨实现的等价预算；通用预算与 thinking-level 见[第十六册第十三章](../../../book-16-reasoning-models/chapters/13-reasoning-effort与推理预算.md)和[第十四章](../../../book-16-reasoning-models/chapters/14-thinking-levels.md)。

### 87.6.1 同一模型身份下的 low、medium 与 high

档位是随输入提供给模型的条件，模型权重和公开架构并未因此变成三种版本。实验中应把固定模型身份与 effort 条件分列，避免把模型卡里的 `high` 评测行当成新的 checkpoint 或模型结构。

### 87.6.2 延迟与表现主张的测量边界

模型卡报告在 AIME 2025 和 GPQA Diamond 的测试中，effort 提高时平均 CoT 与答案长度增加，图示准确率随长度呈平滑上升；发布页将 effort 作为选择较低延迟响应等目标的手段。它们是特定测试和发布方报告，不提供各档位的固定 token 配额、延迟差值或普遍质量保证。比较时应固定模型、任务、输入和评估口径，不能从档位名称直接推出任一请求的准确率或延迟。

## 87.7 从模型卡形成架构判断与面试回答

本节把模型卡中的参数、注意力、量化、Harmony 与 effort 连接到可核验的架构判断。读者应能指出每项变化发生在哪条路径、能说明什么、不能证明什么，而不是把一个公开字段直接当成整机性能结论。

### 87.7.1 Active parameters 能否回答单卡显存需求

应区分每 token 选中的专家计算、模型全部专家权重的存储、checkpoint 文件大小与运行时额外状态。active 参数是路由路径口径，不是单卡显存公式；权重格式、上下文长度、并发和后端都会改变真实资源需求。

### 87.7.2 局部/全局层如何协作以及不能保证什么

回答应先说明 128-token banded layer 限制单层直接访问、dense layer 提供对因果前缀的全局读取，再解释跨层传递不保证精确找回远程证据。还要区分配置位置范围、任务级召回和实测速度。

### 87.7.3 MXFP4 的模型与实现依赖

模型卡把 post-training MXFP4 用于 MoE 权重，4.25 bits/parameter 只适用于此权重集合；它不说明整模型其他权重和运行状态的大小，也不单独证明量化误差或特定后端的延迟/吞吐。

### 87.7.4 Harmony 和 reasoning effort 属于不同的变化层

Harmony 定义输入/输出序列中的消息结构与控制标记；reasoning effort 是 system message 中的条件；MoE、attention 与 MXFP4 描述公开的模型计算或权重表示。协议标记不能替代执行器，effort 档位也不等于模型权重改变。

## 87.8 来源、跨册分工与未公开证据

本章架构数字以 OpenAI 模型卡 PDF 为主要固定来源，官方发布页提供 rounded figures、128K 概览和 effort 说明；Harmony 术语和终止标记以固定 commit 的格式说明为准。官方发布方披露、模型配置、接口协议和外部实测承担不同证据角色，不合并成单一性能结论。

### 87.8.1 模型卡、发布博客与 Harmony revision

模型卡支持 exact 参数、组件和权重格式；发布页支持其公开介绍的模型能力和 effort 用法；固定 Harmony 文档支持协议序列与控制标记。Model Card/发布页成绩属于作者所报实验，不隔离单个结构贡献；本章未独立测量模型或硬件。

### 87.8.2 基础机制和跨册职责

MoE 路由、稀疏注意力、模型对比、RoPE 和参数统计分别回链[第二十一章](21-MoE路线Switch-GShard-Mixtral-DeepSeek.md)、[第十九章](19-Sliding-Window与稀疏注意力.md)、[第十七章](17-LLaMA-GPT-Mistral架构对比.md)、[第十八章](18-RoPE与长上下文位置外推.md)和[第六十六章](66-Total-Parameters与Active-Parameters.md)；KV 口径另见[第十一章](../../../book-21-transformer-architecture-evolution/chapters/11-kv-cache长上下文推理和显存增长问题.md)。Harmony tokenizer/训练数据见[第五册第三章](../../../book-05-llm-training/chapters/03-tokenizer与数据格式.md)，量化方法见[第六册第七章](../../../book-06-llm-deployment/chapters/07-量化与模型压缩.md)，effort 与推理预算见[第十六册第十三、十四章](../../../book-16-reasoning-models/chapters/13-reasoning-effort与推理预算.md)和[第十四章](../../../book-16-reasoning-models/chapters/14-thinking-levels.md)。宿主工具执行由第十七、二十册主讲；GPT-OSS 特定 provider、回放和安全细节属于跨册宿主/runtime 与安全讨论，不归入本章架构范围。

### 87.8.3 未披露信息和后续核验条件

公开模型卡没有给出足以重建全部训练流程的完整数据清单、优化器和 reward/rollout recipe、router 负载记录，也没有按单一组件隔离模型级 benchmark 结果。具体 runtime kernel、不同硬件 profile 和每个 effort 档位的预算映射不属于本章已核实事实；发布目标或整模型 benchmark 都不能补齐这些缺失。
