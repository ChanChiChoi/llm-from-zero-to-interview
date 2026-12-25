# 第 90 章：Kimi K2.6：Native Multimodal、Agent Swarm 与推理验收

本章用 Kimi K2.6 展示怎样从模型卡和论文重建一条公开的多模态架构路径，也说明产品里的 Agent Swarm 和推理验收属于模型之外的系统层。K2.6 模型卡公开了 MoE、MLA 和 MoonViT 等结构字段，并声明它与 K2.5 架构相同；图像和视频编码细节则见 K2.5 技术报告。因此，本章会把“模型卡直接披露”和“沿架构继承关系重建”明确分开。多模态基础见[第十五册的 Vision Encoder](../../book-15-multimodal-generative-models/chapters/03-vision-encoder.md)、[VLM 架构](../../book-15-multimodal-generative-models/chapters/04-vlm架构.md)和[Native Multimodal token 预算](../../book-15-multimodal-generative-models/chapters/14-native-multimodal-token-budget.md)；Agent 协作回链[第十七册第 14 章](../../book-17-agent-tool-use/chapters/14-agent-swarm并行协作.md)，推理验收回链[第二十四册第 32 章](../../book-24-llm-inference-engine/chapters/32-multi-turn-tool-use和agent-serving支持.md)。

## 90.1 固定模型对象，分开读架构、任务系统与评测

K2.6 的公开资料同时提到架构、量化、Agent Swarm、基准和部署验收。读这些资料时先判断一个数字或名称属于哪一层：模型卡里的层数是架构字段；INT4 是权重表示；sub-agent 是运行系统对象；KVV 是推理实现的检查工具。只有先分层，才能避免把产品能力倒推成模型结构。

### 90.1.1 K2.6 模型卡公开了哪些结构字段

下面的字段来自 Moonshot 维护的 [K2.6 模型卡固定 revision](https://huggingface.co/moonshotai/Kimi-K2.6/blob/81bcaaa7947338ce2641983d98947bca0cc1a4d4/README.md)。模型卡按约数写出总参数和激活参数；表中的字段用于重建公开结构，不等于一次推理的资源测量。

| 模型卡字段 | K2.6 公布值 | 可读出的结构信息 |
|---|---:|---|
| 总参数 / 激活参数 | 约 1T / 32B | 分别表示模型总容量和发布方给出的每 token 激活规模口径 |
| Transformer 层 / dense 层 | 61 / 1 | 主干层数以及被标为 dense 的层数 |
| Routed experts / 每 token 选择 | 384 / 8 | 专家池大小和每 token 的 routed 选择数 |
| Shared expert | 1 | 另外公开的一条共享专家路径 |
| Attention hidden dimension / 每专家 MoE hidden dimension | 7168 / 2048 | 主干注意力宽度与单个专家的隐藏宽度 |
| 注意力 / context length | MLA / 256K | 注意力类型和上下文长度字段 |
| 视觉编码器 | MoonViT，约 400M 参数 | 视觉侧编码器及模型卡披露的参数量 |

这些字段没有给出每层的完整张量布局、路由分数和组合规则、权重的实际驻留方式或视觉输入经过服务端处理后的 token 数。K2.6 卡还称模型采用与 K2 Thinking 相同的 native INT4 量化方法；这描述权重表示路线，不是新的 Transformer 子层，也不能单独推出完整 checkpoint 的文件大小或运行显存。

### 90.1.2 K2.6 继承 K2.5 架构声明的范围

模型卡明确写明 K2.6 与 K2.5 使用相同架构，并称部署方法可以复用。[K2.5 技术报告 v2 §4.1–4.2](https://arxiv.org/abs/2602.02276v2)则将语言主干的基础指向 [Kimi K2](https://arxiv.org/abs/2507.20534v2)，后者说明该主干采用 MoE 与 MLA。因此，可以用 K2.5 报告中的视觉路径帮助解释 K2.6，但要把这一步标成根据官方架构继承声明作出的重建，而不是 K2.6 自己的技术报告重新公开了所有细节。

这条继承关系只支持结构路线上的有限复用。K2.5 报告中的数据量、预训练阶段、后训练配方和评测成绩不自动成为 K2.6 的独立证据；“同架构”也不表示权重、训练数据、产品运行版本或所有部署配置完全相同。

### 90.1.3 架构、权重格式、harness 和 benchmark 分属不同层

| 资料中的内容 | 所属层 | 可以支持什么 | 不能单独支持什么 |
|---|---|---|---|
| MoE、MLA、MoonViT、层数与专家数 | 模型架构 | 被公开的模块类别和配置字段 | 生产显存、kernel 性能或任务成功率 |
| native INT4 | 权重表示 | 发布方采用的量化路线 | 全部权重都是 4-bit，或特定后端已正确实现 |
| Agent Swarm 和 sub-agent 数量 | 产品/harness | 发布方描述的协作规模与运行能力 | Transformer 内部的专家数量或独立性能对照 |
| 任务 benchmark | 评测配置 | 某模型、工具、参数和评分器组合的表现 | 单一架构模块造成了分数变化 |
| Kimi Vendor Verifier | 推理实现验收 | 指定检查项下的实现差异线索 | 对所有模型行为、硬件和负载的通用证明 |

## 90.2 MoE 与 MLA：K2.6 文本主干的结构账本

MoE 和 MLA 在本书已有机制章节。本节只把 K2.6 公开配置映射到这些机制，让读者能够说清一个 token 经过哪些计算路径，并解释参数总量、每 token 激活规模和服务资源为何不是同一个数。MoE 的基本结构见[第 5 章](05-ffn-swiglu-gated-mlp与moe-ffn.md)、[第 21 章](21-MoE路线Switch-GShard-Mixtral-DeepSeek.md)和[第 22 章](22-Dense与MoE训练服务trade-off.md)；注意力机制演进见[第 4 章](04-mha-mqa-gqa-mla的演进与trade-off.md)，latent cache 见[第 70 章](70-latent-cache压缩历史表示.md)。

### 90.2.1 一个 token 如何经过 routed 与 shared expert

看一个经过 MoE 层的 token。路由器面对 384 个 routed expert 候选；K2.6 模型卡给出的配置是每个 token 选择 8 个 routed experts，并另列 1 个 shared expert。被选中的 routed experts 对这个 token 执行专家变换；shared expert 是不同于 routed 选择数的单独计数项。

这里的 384 表示可选专家池，8 表示该 token 的 routed 选择数，1 表示单独列出的 shared expert。专家不是按产品说明预先标记成“数学专家”或“代码专家”；模型卡也没有公开 shared 路径的具体激活与组合规则、路由打分或负载均衡实现。本节只解释公开字段能支持的路径，不用通用 MoE 的细节替 K2.6 填空。

### 90.2.2 1T total 与 32B active 各自描述什么

1T total 表示专家与其他权重构成的模型总容量，32B active 是模型卡给出的每 token 激活参数规模。每个 token 只经过一部分 routed experts，能降低单 token 的稠密计算量；这并不表示其余专家权重可以从模型文件和服务进程中消失。模型还要处理 attention、shared expert、路由与专家分发、历史缓存、媒体输入以及运行工作区。

所以 32B 不能直接回答“需要多少显存”或“单请求延迟是多少”。实际资源还取决于权重精度和分片、专家并行和通信、cache dtype、上下文长度、batch、并发及后端工作区。它们属于具体部署配置和测量，不能从模型卡的 active 参数字段推出。

### 90.2.3 MLA 与 256K：上下文长度不等于检索保证

MLA 的关键点是改变历史键和值的表示与缓存路径：不是为每个 token 原样存下完整多头 K/V，而是使用更紧凑的 latent 表示承载历史信息。[Harvard 的 serving 讲义](https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf)和 [Sebastian Raschka 的 MLA 图解](https://sebastianraschka.com/llm-architecture-gallery/mla/)都用“压缩并缓存 latent，再在读取时恢复或吸收投影”的流程解释这一点；完整的 K2.6 维度和具体 cache layout 应回到模型配置与固定后端，不能从通用讲解中移植。

模型卡的 256K 是长度字段，不表示每个任务都能可靠地利用全部上下文，也不是 KV 显存、有效检索率或吞吐保证。媒体 token、工具结果和其他请求状态也会影响实际可用空间；这些系统账本由第二十四册展开。

## 90.3 MoonViT-3D：图像和视频怎样进入 Kimi K2 主干

K2.6 模型卡直接给出 MoonViT 和约 400M 视觉编码器字段，并声明沿用 K2.5 架构。[K2.5 技术报告 v2 §4.2](https://arxiv.org/abs/2602.02276v2)把该视觉架构拆成三部分：MoonViT-3D 视觉编码器、MLP projector、Kimi K2 MoE 语言模型。下面的时空处理细节都基于这份 K2.5 报告；将其用于 K2.6 时，应保留“由架构继承声明支持”的证据标签。

### 90.3.1 原生分辨率与 patch packing

K2.5 报告将 MoonViT 描述为原生分辨率视觉编码器，并采用 NaViT 的 patch packing：把单张图像划分成 patch、展开，再依次拼成一维序列。报告说明这种组织方式避免复杂的子图切分和拼接，并支持不同分辨率图像同时处理。理解这条路径时，应把“原生分辨率”与“patch 序列化”看作编码结构信息。

“原生分辨率”说明了视觉编码路线，不足以说明某个 API 对输入图片完全不缩放、不裁剪，也不能推出每张图片固定产生多少视觉 token。实际输入预处理和 token 计数须绑定模型 revision 与目标 processor；通用图像编码基础见[第十五册第 3 章](../../book-15-multimodal-generative-models/chapters/03-vision-encoder.md)。

### 90.3.2 MoonViT-3D 把局部时间片并入视觉编码

单张图像主要包含空间关系；视频还需要描述画面随时间怎样变化。K2.5 报告把最多四个连续帧当作一个时空体，将每帧的二维 patch 一同展平和打包。视觉注意力可以在这个表示中跨空间和时间读取，图像与视频使用共享参数和表示空间。

报告还说明，在 MLP projector 之前，模型通过 temporal pooling 聚合每个时间块中的 patch，使时间维得到四倍压缩。这是特定结构中的局部时间压缩，不表示完整视频的帧数、所有视觉 token 或 API 输入预算都恰好缩小四倍。报告没有替每种部署方式规定抽帧采样率；时间覆盖与实际视觉质量仍需按任务检查。

### 90.3.3 MLP projector 将视觉表示接到 MoE 语言模型

可以把公开的视觉路径分成三个相接的模块：

| 阶段 | 输入与动作 | 输出与作用 |
|---|---|---|
| MoonViT-3D | 图像 patch 或视频时空 patch 进入视觉编码器 | 形成视觉表示，并在视频路径中处理局部时空关系 |
| MLP projector | 将视觉表示映射到语言主干可接收的表示空间 | 让视觉特征在表示维度上接入语言模型 |
| Kimi K2 MoE | 接收文本条件与映射后的视觉表示 | 在共享语言主干中结合上下文并生成输出 |

视觉向量不是文本 tokenizer 产出的 token ID。这里说“视觉和文本进入共享语言主干”，指它们的表示在后续模型计算中协作；它不表示它们从输入起就是同一种编码，也不表示系统没有专门的图像或视频预处理。更一般的视觉 encoder、projector 与语言模型组合见[第十五册第 4 章](../../book-15-multimodal-generative-models/chapters/04-vlm架构.md)。

### 90.3.4 跟踪一个图像加视频问题的输入路径

设读者拿到一张图表截图和一段包含四个连续采样帧的视频，提问“图表里的增长趋势是否也出现在视频中”。这是教学轨迹，不对应 K2.6 的实际 processor 输出或模型日志。

1. **文本问题先形成语言输入。** 问句进入语言模型的文本路径，指出要比较图表与视频中的趋势。
2. **截图进入图像路径。** MoonViT 将图像划分成 patch，再把这些 patch 表示组织成视觉序列；单个 patch 保留局部图表区域的信息。
3. **视频帧形成局部时空表示。** 报告描述的 MoonViT-3D 将最多四帧作为一个时空体处理，使模型可以沿帧内空间和帧间时间关系读取视觉特征。
4. **池化缩短局部时间表示。** projector 之前的 temporal pooling 聚合时间块中的 patch，减少该时间维表示的长度；具体采样位置和时间戳合同仍由实现决定。
5. **projector 对齐视觉与语言表示。** 图像与视频编码结果映射到 Kimi K2 语言主干可以接收的表示空间，文本问题与这些视觉证据在主干中共同参与后续计算。
6. **MoE 层为每个 token 选择专家路径。** 进入模型主干后，token 依照模型的稀疏路径处理；K2.6 卡公开的是 384 个 experts、top-8 和一个 shared expert，不公开本次请求里每个 token 实际选中的专家编号。

这个追踪说明了架构把输入变成什么、模块怎样衔接；它没有给出视频取帧策略、真实中间向量、每帧 token 数或最终答案正确率。要评估长视频是否覆盖目标时刻，还需记录处理范围和任务结果，见[第十五册第 14 章](../../book-15-multimodal-generative-models/chapters/14-native-multimodal-token-budget.md)。

## 90.4 Agent Swarm：外部协作编排不是 MoE 路由

K2.6 固定模型卡把 Agent Swarm 描述为可扩展到 300 个 sub-agent、执行 4,000 个 coordinated steps。官方帮助页称 Swarm 最初随 K2.5 推出，K2.6 时升级；该页在 K2.6 发布回顾中写有 300 个 sub-agent instances 和超过 4,000 次 tool calls，后文又写 up to 4,000 steps，并称现行 Swarm 由 K3 驱动。页面没有定义 steps 与 tool calls 是否严格对应，因此应保留来源原词，不把它们合并为统一计数上限或当成两项独立指标。帮助页还自述，在大规模搜索场景中相较单 Agent 顺序执行，critical steps 数量降低 3–4.5 倍、实际执行时间最高缩短 4.5 倍；该页没有提供足够的评测协议和运行条件供独立复核。这些是产品与运行系统的发布方描述，不是 Transformer 主干字段或独立对照实验。当前状态以[官方帮助页](https://www.kimi.com/en/help/agent/agent-swarm)（访问日期：2026-11-26）为准，不能把后续产品模型倒写成 K2.6 checkpoint 的内部架构。

### 90.4.1 384 experts/top-8 与 sub-agent 数量不是同类结构

两者的差别不只在数量，而在它们处理的对象和时间尺度：

| 对象 | 发生位置 | 处理对象 | 生命周期 |
|---|---|---|---|
| MoE expert | Transformer 的专家层 | 单个 token 的隐藏表示 | 一次模型前向传播中的一层计算 |
| Agent sub-agent | 模型外的任务 harness | 一个被分解的子任务、工具与产物 | 跨越多轮模型调用和工具执行 |

所以“本 token 从 384 个专家中选择 8 个”与“Agent Swarm 最多创建 300 个 sub-agent”描述的是不同机制。前者不意味着 8 个独立 Agent 获得工具权限；后者也不意味着 K2.6 模型里有 300 个专家。

### 90.4.2 发布期能力与当前产品运行模型要按日期区分

K2.6 模型卡写的是 4,000 个 coordinated steps；帮助页对 K2.6 的回顾写“超过 4,000 次 tool calls”，并在后文使用“最多 4,000 steps”。来源没有说明这些词是否采用同一计数定义，正文因此逐项保留措辞，不把它们合并为统一上限或两项独立指标。帮助页还称 Agent Swarm 最初随 K2.5 推出、K2.6 时升级、现行版本由 K3 驱动。比较发布材料、当前产品行为和公开 Agent benchmark 时，应分别记录模型版本、产品发布日期、来源措辞、工具与 harness；不能把当前 Swarm 的 K3 状态回写为 K2.6 checkpoint 属性。任务图、并行依赖、隔离 workspace、权限、artifact 合并和恢复机制由[第十七册第 14 章](../../book-17-agent-tool-use/chapters/14-agent-swarm并行协作.md)完整承担。

## 90.5 Kimi Vendor Verifier：验收推理实现，不是架构证明

Moonshot 将 Kimi Vendor Verifier（KVV）作为检查不同推理实现的项目发布。其价值在于帮助定位模型能力与后端实现之间的差异：同一组权重遇到参数处理、视觉预处理、长输出 cache 或工具解析问题时，验收项目可以把这些问题显露出来。具体测试类别见[Kimi 官方说明](https://www.kimi.com/en/blog/kimi-vendor-verifier)。

### 90.5.1 六类检查覆盖不同实现故障面

| 官方测试 | 主要检查对象 | 可以发现的偏差 |
|---|---|---|
| Pre-verification | API 参数约束 | temperature、top-p 等请求参数是否按合同处理 |
| OCRBench | 多模态 smoke test | 基础视觉输入管线是否工作 |
| MMMU-Pro | 视觉预处理 | 图片预处理差异是否造成输出偏差 |
| AIME2025 | 长输出压力 | 长序列中的 KV cache 或量化退化线索 |
| K2VV ToolCall | 调用触发与 JSON Schema | 工具调用一致性和 schema 准确度 |
| SWE-Bench | 完整 Agent coding 流程 | 工具、sandbox 和 Agent harness 端到端问题 |

这些测试针对发布方选定的故障面。KVV 页面还说明 SWE-Bench 依赖 sandbox，因此该部分未随 verifier 一并开源。表中项目不是统一的通用模型能力量表，也没有相同的输入、评分和输出单位。

### 90.5.2 KVV 结果不能反推某个内部架构必然正确

KVV 通过表示指定模型版本、测试环境和验收项目下的实现符合相应检查，不代表所有 kernel 与模型数学上等价，也不证明其他硬件、并发、请求长度和视觉处理路径都能得到相同结果。若测试失败，排查时要分开看 checkpoint/revision、权重格式、后端、预处理、cache、tool parser 和 sandbox；不能把所有偏差归因于“模型能力”。

从架构研究角度，KVV 的作用是提示“模型文件之外还有影响结果的层”，而不是替模型卡补充结构。第二十四册[第 32 章](../../book-24-llm-inference-engine/chapters/32-multi-turn-tool-use和agent-serving支持.md)承接具体 serving、状态和部署验收。

## 90.6 架构阅读与面试验收

读完本章，读者应能够沿公开材料说明 K2.6 的结构路径，同时明确哪些解释直接来自模型卡，哪些细节由 K2.5 报告承接，哪些结论需要目标环境实测。

### 90.6.1 从文本、图像和视频分别画出信息路径

- **文本：** 文本 token 进入语言主干；在 MoE 层按公开的稀疏专家配置计算。
- **图像：** 图像像素进入 MoonViT，形成 patch 表示，经 projector 后接入 Kimi K2 MoE 主干。
- **视频：** 连续帧形成 MoonViT-3D 的局部时空输入，时间池化压缩视觉表示，再由 projector 接入语言主干。

这三条路径在后段模型计算中相接，但原始数据类型和进入主干前的编码过程不同。若画图，应把 MoonViT-3D 与 K2.6 之间的跨版本证据标清，并把 processor、时间戳、抽帧规则和真实 token 数标为模型卡未充分披露。

### 90.6.2 面试追问与证据审计练习

**问：32B active 是否表示服务只需驻留 32B 参数？**

答：不表示。它是每 token 激活参数规模口径，不等于全部权重的驻留方式。专家权重、shared path、attention、cache、通信缓冲区、workspace 和并发都会影响部署资源。

**问：300 个 sub-agent 是否代表 K2.6 内部有 300 个 MoE expert？**

答：不是。384/top-8 属于模型内部逐 token 路由；sub-agent 是产品/harness 在任务级调度的运行实例，两者的对象、权限和生命周期都不同。还要记录发布期资料与当前 K3-powered Swarm 的日期边界。

**问：KVV 通过是否证明 K2.6 架构正确或所有供应商推理质量相同？**

答：不证明。它只支持所指定模型版本、后端、环境和测试项下的有限验收结论。换硬件、精度、视觉预处理、负载或工具协议后仍需相应检查。

**练习：** 依据 K2.6 固定模型卡与 K2.5 技术报告，制作三栏表：“K2.6 直接披露”“沿架构继承关系重建”“仍未知或需运行测量”。至少填入 MoE/MLA、MoonViT、四帧时空处理、pooling、projector、Agent Swarm 和 KVV；练习结果不得冒充权重运行或服务端测量。

## 90.7 来源

- [Kimi K2.6 模型卡固定 revision](https://huggingface.co/moonshotai/Kimi-K2.6/blob/81bcaaa7947338ce2641983d98947bca0cc1a4d4/README.md)
- [Kimi K2.5 技术报告 v2](https://arxiv.org/abs/2602.02276v2)，§4.1–4.3
- [Kimi K2 技术报告 v2](https://arxiv.org/abs/2507.20534v2)
- [Kimi-VL 技术报告](https://arxiv.org/abs/2504.07491)
- [Agent Swarm 官方帮助页](https://www.kimi.com/en/help/agent/agent-swarm)，访问日期：2026-11-26
- [Kimi Vendor Verifier 官方说明](https://www.kimi.com/en/blog/kimi-vendor-verifier)
- [Harvard CS2680 LLM Serving Basics slides：MLA](https://cs2680.seas.harvard.edu/slides/9_llm_serving_basics_1.pdf)
- [Sebastian Raschka：Multi-Head Latent Attention](https://sebastianraschka.com/llm-architecture-gallery/mla/)

## 本章面试题

**Q1：读 Kimi K2.6 公开资料时要分开哪几层？**
回答要点：模型结构（MoE/MLA/MoonViT 等）、权重精度/量化、Agent Swarm/工具等系统编排、benchmark/推理验收；模型卡字段与系统功能不能互相推算，版本/日期要固定。

**Q2：K2.6 与 K2.5 在架构披露上的关系是什么？**
回答要点：模型卡称 K2.6 沿用 K2.5 架构，公开 MoE/MLA/MoonViT 等；图像/视频编码细节需查 K2.5 技术报告。应区分 K2.6 直接披露和沿继承关系重建，未披露部分保留未知。

**Q3：MoE 与 MLA 在 K2.6 文本主干中各做什么？**
回答要点：MoE 在 FFN 位置按 token 路由专家，扩大总容量/控制激活；MLA 压缩 KV 表示并保留位置分支，降低长上下文缓存。二者分别条件计算和注意力存储，不改变视觉编码器。

**Q4：MoonViT-3D 怎样把图像和视频送入主干？**
回答要点：公开材料描述视觉编码器处理图像/视频帧为视觉 token，经投影/时间/空间建模进入文本主干；要核对帧采样、3D patch/位置编码和 token 预算，具体细节按技术报告。

**Q5：Agent Swarm 为什么不是 MoE 路由？**
回答要点：MoE 路由在模型内部按 token 选 FFN 专家；Agent Swarm 是模型外的多 Agent 编排/分工/工具调用，涉及提示、状态、合并和外部执行。位置/对象不同，不能把 Agent 数当专家数。

**Q6：Kimi Vendor Verifier 验收的是什么？**
回答要点：它是对推理实现/供应商的验收与测量（如精度/性能/一致性/部署配置），不是模型架构证明；要看 verifier 的任务、协议、版本和通过标准，不能从验收通过推断内部结构。

**Q7：Agent benchmark 结果为什么属于系统配置？**
回答要点：结果依赖 Agent harness、工具、提示、步数/预算、沙箱、评分器和任务版本；同一模型换 harness 可能不同。报告需固定这些条件并区分模型/系统贡献。

**Q8：K2.6 的架构与系统能力怎样分别评估？**
回答要点：架构层测配置/权重/长上下文/视觉结构；系统层测工具任务、Agent 协作、验收和成本；不要用系统 benchmark 推断 MoE/MLA 优势，也不要用架构字段预测 Agent 性能。

**Q9：K2.6 公开证据的边界是什么？**
回答要点：模型卡/报告只支持公开模型版本、配置、任务与设置的结果；训练数据/完整配方/部署内核可能未披露，benchmark 未独立复现。引用需给来源/日期/条件。

**Q10：面试中怎样讲 Kimi K2.6 案例？**
回答要点：先固定模型身份，分文本主干（MoE/MLA）、视觉（MoonViT-3D）和系统（Swarm/Verifier）；讲每个机制/接口和证据，最后说明架构与评测/编排的边界，不把总分归给模型结构。
