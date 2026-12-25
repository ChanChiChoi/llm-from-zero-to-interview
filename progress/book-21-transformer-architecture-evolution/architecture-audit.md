# 第二十一册《Transformer 架构详解、升级变种与未来架构演进》架构审视

审视日期：2026-11-20；状态更新：2026-11-26。册级架构审视完成；截至本次更新，已完成第 1—89 章正文首轮审阅与修订。第 12 章两处、第 14 章一处、第 18 章一处、第 20 章两处、第 21 章一处及第 24—27、29—33、35、37—44、52 章公式和第 53—55、61—83、88—89 章公式的 GitHub MathJax 实际渲染尚待验收；第 32、33、43 章 Mermaid 的 GitHub 页面渲染也待验。第 56—60 章无公式、代码或 Mermaid 图；第 90—95 章尚未逐章审阅，共 6 章，不能据目录提前判定章节内容正确或可合并。全套书精修 goal 继续 active；不更新 PDF 或 `plan.md`。

## 书册契约

- **定位与类型：** Transformer、替代序列架构和现代大模型架构的专题教材；同时包含历史演进和带版本边界的模型案例。核心内容是结构、信息流、训练/推理代价、证据边界与适用条件，不把排行榜、API 产品能力或模型服务系统误称为内部架构。
- **读者起点：** 已理解基础 Transformer 和 next-token prediction；能够阅读常见线性代数记号、模型配置字段及论文图表。关键符号应在本书首次使用处解释，不假设有训练 frontier 模型或部署大规模 serving 的经验。
- **读者结果：** 读者能复述 Transformer 的信息路由和并行优势；逐步估算 dense attention、KV cache、MoE 等结构成本；比较 Linear Attention、SSM/RNN、卷积、检索/记忆与混合结构的计算、表达、数据访问和硬件约束；分析模型论文/模型卡中的架构披露及未披露项；把结构创新与训练、serving、Agent harness 和 benchmark 结果分开归因。
- **中心问题：** 什么信息流和状态表示值得由模型内部计算，架构改变了哪些计算/内存/通信代价，所宣称的能力证据能否支持该结构结论？
- **书系边界：** 第一册负责从零实现和解释标准 Transformer；第二册给出有限篇幅的架构总览；第五册把架构选择转成训练配置、预算和稳定性回归；第六册和第二十四册负责服务与推理引擎细节；第十五册主讲多模态模型；第十六册主讲 reasoning 方法；第十七册和第二十册主讲 Agent 行为与运行时。本册保留架构与 serving/多模态/Agent 的交界案例，但不重复主讲 API、协议、产品 runtime、量化内核或统计评估。

## 目录架构地图

| 范围 | 主题职责 | 复核重点 |
| --- | --- | --- |
| 1—8 | Attention、QKV/head、FFN/norm、位置与 mask 的结构复习 | 从直觉到符号、shape/复杂度逐步推进，不重复第一册完整推导 |
| 9—15 | Transformer 的并行/表达优势与注意力、缓存、检索、流式瓶颈 | 明确任务、输入长度和硬件条件；区分模型结构、kernel、retrieval 和评测 |
| 16—23 | Decoder-only、现代 block、长上下文、经典稀疏 pattern、kernel、MoE/Dense trade-off 与小模型/端侧效率 | 第 19 章负责窗口/dilation/global/random pattern；第 21—22 章负责 MoE 路由与成本；第 23 章比较小模型设计和设备约束，避免把 serving 速度直接当成结构优越证据 |
| 24—28 | Linear Attention、核近似与稀疏/block-sparse attention 深入比较 | 第 26 章负责块布局、输入依赖路由和执行边界；与第 19 章的经典 pattern 介绍明确分工 |
| 29—36 | SSM/RNN/CNN 信息流、S4/Mamba/Mamba-2 与替代证据 | 统一状态更新与序列复杂度口径；按数据访问/精确检索、硬件扫描和生态解释限制 |
| 37—42 | RWKV、RetNet、Hyena、早期混合路线与跨架构比较 | 使用相同任务与成本维度比较，不以渐近复杂度代替实际吞吐 |
| 43—50 | Attention/SSM/卷积/retrieval/memory/MoE/Agentic 的组合与开放题 | 第 49 章区分模型参数/提示能力、外部动作闭环和 Agent 评测归因；Agent 方法、Runtime 和协议分别回链第十七、二十、二十二册；第 50 章综合层间、head 级、记忆分支和分数级组合及递归模型独立演进的证据，限制“未来以混合架构为主”的趋势判断 |
| 51—60 | GPT、训练规模、后训练、LLaMA/Mistral/Qwen/DeepSeek 谱系与综合判断 | 是按历史模型组织的教学章节；独立时间线文件应定位为索引/速查，不再整段复述章节正文 |
| 61—78 | KDA/Gated DeltaNet/Gated MLA、NoPE、Hybrid Attention、cache、mHC、CSA/HCA、AttnRes 等机制 | 明确机制所属模型、版本、来源和变量；区分论文、模型卡、源码与发布方性能报告 |
| 79—95 | 近期模型架构和系统案例：Mistral、Step、DeepSeek、Kimi、Qwen、GLM、GPT-OSS、Gemini 等 | 仅把可确认的结构创新作为本册主线；协议、Agent runtime、benchmark、硬件和 API 事实按需压缩并回链对应主讲书 |

## 首轮架构发现与处理决定

1. 目录现有 95 个连续编号章节。保留全部文件路径，先按现有顺序逐章审阅；只有正文诊断确认重复或读者结果缺失后，才考虑移动、合并或删减。
2. 目录原把第 61—95 章统一放在“Frontier Model 架构独立专题”，机制论文与近期模型专题跨度过大。现已拆为“前沿架构机制”（61—78）和“前沿模型架构专题”（79—95），保留全部章节路径和编号；具体章节边界仍须逐章核验。
3. 第 51—60 章和 `主流大模型架构创新时间线.md` 有潜在重复。前者负责按模型谱系解释机制和训练历史，后者负责短时间线、canonical 模型目录、每项关键证据和章节入口；后续精修需要按此职责审查时间线中的长篇重复讲解。
4. 独立时间线中的后续模型发现流程原指向不存在的 `model-inventory.md`。现已改为链接项目计划第 2.3 节的榜单候选发现原则，并将真实 source notes、`PAPERS.md`、`BOOK_SERIES.md`、时间线和有读者结果的正式章节接入同步流程；未创建空白模型目录。
5. 第 79—95 章标题含 API、工具、Agent swarm、安全与 benchmark 等系统材料；逐章时先提炼其可验证架构问题，无法形成架构读者结果的部分应缩减并回链第 6、8、15—17、20、24 册，不以“前沿模型”名义扩展出第二套产品综述。
6. `PAPERS.md`、`BOOK_SERIES.md` 的相关模型条目仍有跨书缺失的 source-note 链接；此前扫描已登记于[共享索引本地链接复核](../写作与维护/shared-index-local-links-audit-2026-11-19.md)。第二十一册处理时按对应章节来源逐项修复，不把缺失路径当作证据。

## 待逐章核验的高风险主题

- 2025—2026 闭源模型的结构通常未披露；从 API、榜单、产品 benchmark 或运行时行为推断 Dense/MoE、注意力或训练配方属于越界结论。
- 2026 开放/半开放模型专题需要固定模型 ID、模型卡/配置/权重 revision、官方报告日期，并把发布方自报、源码可见和独立复现分开。
- Linear Attention 与 SSM 的线性复杂度声明要交代状态大小、特征映射/扫描、因果性、精确性、训练和 decode 适用条件；不能把算法复杂度写成普遍的 wall-clock 性能优势。
- GQA/MLA/KV、稀疏 attention、CSA/HCA、latent/recursive cache 之间需要统一 cache 单位和比较对象；kernel/量化/provider 的性能归第二十四册及相关实测条件。
- 多模态编码器、语音流式、Agent swarm 和 safety/runtime 与其他书重叠明显；保留的是结构和信息流解释，系统合同与安全评测按证据回链。
- 现有全书审计尚未处理 95 章的链接、公式、围栏、source-note、配套题目和代码声明；由逐章精修建立证据后再做整册终验。

## 资料和基线

- 本轮完整读取《简介.md》《目录.md》和 `主流大模型架构创新时间线.md`。时间线 793 行中含有现行模型登记、历史机制教学及 2026 案例；正文核验日期和各模型来源需在逐章阶段重新对照。简介新增了从机制、替代架构、历史谱系到近期案例的阅读路线，目录将 61—78 与 79—95 分组，并把原“优先扩写”清单改为核心主线速读。
- `chapters/` 当前有 95 个 Markdown 文件，编号 1—95 无缺号。册内 98 份 Markdown 的首轮本地链接扫描发现 139 个链接实例、28 个失效实例及 20 个目标文件，集中在 12 份时间线/模型专题资料；详见[本地链接首轮扫描](local-links-audit.md)。静态围栏检查发现 2,092 个围栏标记均成对；将 10—12 章的 `x.0` 作为范围/资料前言后，显眼的 H2 序号异常是第 88 章若干追加小节次序倒置，留待该章全文审阅时修复。此扫描不代替数学、图表渲染或内容验收。
- 已发现的非引用路径 `model-inventory.md` 在书册目录中不存在；已删除这一错误流程依赖。架构初审阶段未读 95 章正文；其后逐章精修进度见当前入口。未运行代码/测试/模型/API、未构建或更新 PDF。

## 截至第 27 章完成时的入口（历史记录）

简介阅读路径、目录分组和时间线维护入口已完成结构同步。第 1—27 章的正文审阅与修订见对应 `chapter-XX-audit.md`。第 13 章审计记录长距离依赖、位置敏感行为和 LURCH/CRE 边界；第 14 章记录归纳偏置、顺序/局部性、逐位置历史与递归状态的职责及 MQAR 证据范围；第 15 章记录流式输入/输出、自回归延迟、KV 历史与 runtime 调度边界；第 16 章记录架构/目标/任务格式、通用续写接口及架构比较边界；第 17 章记录 GPT、LLaMA、Mistral 的公开 block 配置与证据边界；第 18 章记录 RoPE 位置映射、频率分配、继续训练和有效上下文；第 19 章记录 causal sliding window、dilation、Longformer global、BigBird local/random/global 与 query-conditioned sparse selection。第 19 章仅承担 attention pattern 与信息路径；第 20 章负责 dense attention kernel、decode 分段并行与分页 KV 映射，审计见[第二十章精修审计](chapter-20-audit.md)。第 26 章现负责 token mask 到 block layout、输入相关路由、选择成本及执行边界；审计见[第二十六章精修审计](chapter-26-audit.md)，研究来源见[研究记录](../../research/book-21-transformer-architecture-evolution/block-sparse-attention-layout-and-routing-2026-11-20.md)。第 27 章现主讲 Longformer、BigBird、Reformer 的专属方法机制，审计见[第二十七章精修审计](chapter-27-audit.md)，研究来源见[研究记录](../../research/book-21-transformer-architecture-evolution/longformer-bigbird-reformer-methods-2026-11-20.md)；第 89 章负责 GLM-5 DSA 模型案例。第 7 章负责位置表示分类和能力边界，第 8 章负责可见性、监督目标与样本边界，第 9 章负责并行路径、理论表达力与 scaling 证据边界，第 10 章负责 pair 计算、实现相关显存、在线 softmax 与不同阶段的成本口径，第 11 章负责逐层 KV 复用、显式 cache 容量与 serving 状态分配，第 12 章负责固定参数下的 ICL、示例信息、上下文证据使用及其机制边界，第 13 章负责远距离证据依赖和位置效应；第 14 章负责序列结构先验、顺序/局部性与状态记忆的概念桥接，不重复第 29—33 章的状态空间推导和硬件分析，也不重复第 42 章的横向架构比较；第 15 章负责输入流与输出流的架构边界及其对低延迟的影响，只用调度案例区分 runtime 缓解，不重复第六册的服务设计；第 16 章负责解释 decoder-only 如何用统一 token 接口承载通用生成，并把“主流”与“普遍最优”分开；第 17 章负责按版本比较公开 block 配置，不重复第 4、6、7、11、18、23 章的机制推导或第 51 章的谱系与 scaling/ICL 深讲；第 18 章负责位置映射、长上下文训练与任务级有效长度，不重推 RoPE 基础；第 23 章负责小模型参数预算、结构改造与端侧设备证据。第 24 章负责有限 kernel 特征分解、分子/分母前缀状态、固定特征宽度下的成本边界与状态可寻址性；第 25 章负责 Performer/FAVOR+ 的 softmax 随机特征、估计器误差和保证条件，不重复第 24 章的状态递推。第 25 章精修审计见[链接](chapter-25-audit.md)，研究来源见[研究记录](../../research/book-21-transformer-architecture-evolution/performer-favor-plus-random-features-2026-11-20.md)。SSM 动力学交第 29—30 章；第 21、22、23、24 章审计见对应链接。第 1—27 章已修订，28—95 章共 68 章待逐章精修；下一步进入第 28 章《高效 Attention 为什么没有完全替代标准 Attention》。每个章节完成后更新对应 `chapter-XX-audit.md`，事实与来源进入 `research/`，本书状态和结构决定仅留在本目录。


## 第三十六章完成时的入口（历史记录）

第二十一册第 1—36 章已完成首轮正文审阅与修订；第 37—95 章共 59 章待精修。第 29 章将固定参数线性时不变 SSM 的连续方程、离散递归、因果卷积和衰减/稳定性边界收束为五节；职责、删改和交接见[第二十九章精修审计](chapter-29-audit.md)，数学来源见[SSM 基础研究记录](../../research/book-21-transformer-architecture-evolution/state-space-model-foundations-2026-11-23.md)。第 30 章以四节比较 RNN/SSM 递归状态、CNN 感受野、causal Attention 可见历史，以及训练并行与生成状态；改写决定见[第三十章精修审计](chapter-30-audit.md)，研究来源见[序列信息流研究记录](../../research/book-21-transformer-architecture-evolution/sequence-architecture-information-flow-comparison-2026-11-23.md)。第 31 章现以五节解释 HiPPO 投影、NPLR/DPLR 坐标变换、resolvent/Woodbury/Cauchy 核生成及 S4 的卷积/递归双视图；审计见[第三十一章精修审计](chapter-31-audit.md)，事实来源见[S4/HiPPO 研究记录](../../research/book-21-transformer-architecture-evolution/s4-hippo-dplr-kernel-2026-11-23.md)。第 32 章现以五节解释内容选择缺口、输入依赖的 $\Delta_t,B_t,C_t$、仿射前缀 scan 和 Mamba block，并将合成任务证据限制在论文设置内；审计见[第三十二章精修审计](chapter-32-audit.md)，事实来源见[Mamba 选择性状态与扫描研究记录](../../research/book-21-transformer-architecture-evolution/mamba-selective-state-and-scan-2026-11-23.md)。第 33 章现以五节解释理论复杂度与阶段口径、HBM/SRAM 中的融合 scan、反向重计算、固定状态与 KV 容量，以及原论文三类效率基准的实验条件；审计见[第三十三章精修审计](chapter-33-audit.md)，研究来源见[Mamba 硬件感知扫描与效率证据](../../research/book-21-transformer-architecture-evolution/mamba-hardware-aware-scan-and-benchmarks-2026-11-23.md)。第 34 章现以五节区分检索信息路径、MQAR 条件、ICL 任务切片、规模/版本证据和 workload/生态核查；完整重写及取舍见[第三十四章精修审计](chapter-34-audit.md)，来源见[Mamba 检索与 ICL 研究记录](../../research/book-21-transformer-architecture-evolution/mamba-retrieval-icl-evidence-2026-11-23.md)。第 35 章现以六节讲清 SSD 的三层含义、Mamba-2 状态参数化、半可分离矩阵、与 softmax attention 的边界和 chunk state-passing 算法；论文的 $2$–$8$ 倍结果限定为特定 SSD 核心层对优化 selective scan 的条件性比较，见[第三十五章精修审计](chapter-35-audit.md)和[Mamba-2/SSD 研究记录](../../research/book-21-transformer-architecture-evolution/mamba-2-ssd-duality-2026-11-23.md)。第 36 章现以六节综合替代主张范围、约 8B 匹配模型证据、复制/ICL 任务差异、Mamba-3 与 hybrid 结果，并将纯模型和混合模型分开归因；详见[第三十六章精修审计](chapter-36-audit.md)及[跨架构比较研究记录](../../research/book-21-transformer-architecture-evolution/ssm-transformer-replacement-evidence-2026-11-23.md)。第 12、14、18、20—27、29—33、35 章公式的 GitHub MathJax 实际渲染仍待验收；第 32、33 章 Mermaid 页面渲染也待验。下一入口为第 37 章《RWKV：RNN 式状态与 Transformer 式训练的结合》；第 37—95 章共 59 章待精修。目标读者试读、外链最终逐条复核和第二十一册连续复读仍待全册门禁。

## 第三十七章完成时的入口（历史记录）

第二十一册第 1—37 章已完成首轮正文审阅与修订；第 38—95 章共 58 章待精修。第 37 章按六节重写 RWKV-4 的 token shift、time-mixing/channel-mixing、逐通道 WKV 归一化状态，以及训练 scan 与递归生成的关系；再区分 RWKV-5 Eagle、RWKV-6 Finch、RWKV-7 Goose 的矩阵状态、动态衰减和 delta 更新，并将 RWKV-8 的官方实验性 DeepEmbed/ROSA 资料限于版本边界。章审计见[第三十七章精修审计](chapter-37-audit.md)，来源见[RWKV 状态与训练形态研究记录](../../research/book-21-transformer-architecture-evolution/rwkv-state-training-evolution-2026-11-23.md)。

第 12、14、18、20—27、29—33、35、37 章公式的 GitHub MathJax 实际渲染仍待验收；第 32、33 章 Mermaid 页面渲染也待验。下一入口为第 38 章《RetNet：Retention 机制与并行/递推统一》；目标读者试读、外链最终逐条复核和第二十一册连续复读仍待全册门禁。

## 第五十一章开始前入口（历史记录：2026-11-23）

第二十一册第 1—50 章已完成首轮正文审阅与修订；第 51—95 章共 45 章待精修。第 41 章按六节说明局部卷积、长卷积与混合主干的不同职责，并把 Qwen3、H3+LongConvs 和 StripedHyena 证据绑定各自设置，见[第四十一章精修审计](chapter-41-audit.md)及[卷积序列模型研究记录](../../research/book-21-transformer-architecture-evolution/convolution-sequence-models-in-llms-2026-11-23.md)。第 42 章按比较层级、历史表示/查询路径、任务证据、序列复杂度、硬件与生态及条件化结论六节横向综合；删除旧稿重复的比较清单、虚构评分器和越界的 serving 操作流程，并明确与第四十三章混合架构专题的分工。第 43 章区分层间串接与层内并行融合，并将比例、层位置、任务成绩与速度预测限定在各自实验条件内；见[第四十三章精修审计](chapter-43-audit.md)及[Attention–SSM 混合架构研究记录](../../research/book-21-transformer-architecture-evolution/hybrid-attention-ssm-architectures-2026-11-23.md)。第 44 章按历史表示、读取方式与融合位置比较卷积、SSM 和 Attention，删除固定的“局部/长程/全局”职责推断及越界的状态协议、rollback 和生产验收流程；见[第四十四章精修审计](chapter-44-audit.md)及[模块路径研究记录](../../research/book-21-transformer-architecture-evolution/attention-convolution-ssm-module-roles-2026-11-23.md)。第 45 章按外部语料的信息路径、检索接入位置、失效阶段与分层评估重写，删除重复 RAG 清单、toy 检索代码及缓存/回滚/p99/生产验收流程；见[第四十五章精修审计](chapter-45-audit.md)及[检索增强架构研究记录](../../research/book-21-transformer-architecture-evolution/retrieval-augmented-architecture-evidence-2026-11-23.md)。第 46 章将模型架构记忆限定为跨片段/步骤可访问的状态，按外部 K/V 记忆、解耦读取网络、潜在情景记忆和原生递归状态比较 Memorizing Transformer、LongMem、Larimar 与 MemT-1.0；删除重复的个人记忆权限/删除运维清单、generic memory toy 代码及与第四十九章重叠的 Agent 状态内容。详见[第四十六章精修审计](chapter-46-audit.md)和[模型记忆架构研究记录](../../research/book-21-transformer-architecture-evolution/memory-augmented-transformer-architectures-2026-11-23.md)。第 47 章改为比较 Jamba 的混合主干加 FFN-MoE、BlackMamba 的 Mamba+routed MLP，以及 Routing Mamba 在 SSM 投影和 Samba 混合主干中的专家化；删除无来源通用成本模型、假设性路由代码与 serving/Agent 运维流程。详见[第四十七章精修审计](chapter-47-audit.md)和[组合架构研究记录](../../research/book-21-transformer-architecture-evolution/moe-ssm-attention-composition-2026-11-23.md)。 第 48 章将职责收窄到视觉语言与长视频模型中 Mamba 所在位置、视觉序列化/连接、跨模态对齐和文本读取路径；删除与第十五册重复的通用多模态预算、serving、安全及系统工作流。详见[第四十八章精修审计](chapter-48-audit.md)及[多模态 Mamba 架构研究记录](../../research/book-21-transformer-architecture-evolution/multimodal-mamba-architectures-2026-11-23.md)。第 49 章区分模型能力层、宿主执行层与环境结果层，比较 ReAct 提示、Toolformer/Gorilla/ToolLLM 工具能力路径及外部 Agent 闭环；以 AgentBench、OSWorld、τ-bench 说明评测成绩绑定完整交互配置，详见[第四十九章精修审计](chapter-49-audit.md)及[Agentic Model Architecture 研究记录](../../research/book-21-transformer-architecture-evolution/agentic-model-architecture-boundaries-2026-11-23.md)。第 50 章从层间、head 级、记忆分支和分数级融合综合当前架构证据，并将未来趋势保留为条件化推断；详见[第五十章精修审计](chapter-50-audit.md)及[未来架构组合研究记录](../../research/book-21-transformer-architecture-evolution/future-architecture-composition-2026-11-23.md)。

第 12、14、18、20—27、29—33、35、37—44 章公式的 GitHub MathJax 实际渲染仍待验收；第 32、33、43 章 Mermaid 页面渲染也待验。第四十五至五十章无公式、代码或 Mermaid 图。下一入口为第 51 章《GPT 系列：Decoder-only、Scaling 与 In-Context Learning》；目标读者试读、外链最终逐条复核和第二十一册连续复读仍待全册门禁。

## 第五十二章开始前入口（历史记录：2026-11-23）

第二十一册第 1—51 章已完成首轮正文审阅与修订；第 52—95 章共 44 章待精修。第五十一章把 GPT-1/2/3 的任务适配、早期 scaling 证据和 ICL 历史位置拆成五节，区分语言模型损失与下游任务指标，并把机制、架构配置、compute-optimal 训练及后训练分别交接到第十二、十六/十七、五十二和五十三章；详见[第五十一章精修审计](chapter-51-audit.md)与[研究记录](../../research/book-21-transformer-architecture-evolution/gpt-lineage-scaling-icl-evidence-2026-11-23.md)。

第 12、14、18、20—27、29—33、35、37—44 章公式的 GitHub MathJax 实际渲染仍待验收；第 32、33、43 章 Mermaid 页面渲染也待验。第四十五至五十一章无公式、代码或 Mermaid 图。下一入口为第 52 章《Chinchilla、PaLM 与 compute-optimal training》；目标读者试读、外链最终逐条复核和第二十一册连续复读仍待全册门禁。

## 第六十章完成时的入口（2026-11-24）

第二十一册第 1—57 章已完成首轮正文审阅与修订；第 58—95 章共 38 章待精修。第五十四章把原始 LLaMA 的稠密 decoder 基线、RMSNorm/RoPE/SwiGLU 组件位置、Llama 2/3 的版本演进以及 Llama 4 的 MoE/early-fusion 边界放在同一条架构历史线上；将家族级讨论与第十七章配置读取、第五十七章训练工程分开。旧稿重复讲解模块、数据、显存/服务成本和工程清单的 26 个小节已收束为五节；详见[第五十四章精修审计](chapter-54-audit.md)、[章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/54-LLaMA现代开源LLM基线.md)与[研究记录](../../research/book-21-transformer-architecture-evolution/llama-family-architecture-evidence-2026-11-24.md)。

第五十五章聚焦 Mistral 7B v0.1 的 GQA/SWA 与 Mixtral 8x7B 的 FFN 稀疏专家，区分 KV 状态、直接注意力范围、总权重和激活计算，并把论文 benchmark 结论限定到原评测。旧稿 28 个标题对 GQA、滑窗、MoE 路由、资源成本和 serving 流程有重复展开；精修后分为五节，结构与职责见[第五十五章精修审计](chapter-55-audit.md)、[章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/55-Mistral-Mixtral高效与MoE.md)和[研究记录](../../research/book-21-transformer-architecture-evolution/mistral-mixtral-architecture-evidence-2026-11-24.md)。

第五十六章改为固定版本的公开证据阅读：Gemini 1.0/1.5 的结构披露，GPT-4V 与 Claude 3 的视觉接口与未披露内部路径，以及产品窗口和 NIAH 实验之间的边界。旧稿 31 个 H2 反复展开通用评测、安全、权限、服务成本和工具 harness 清单，且没有对应章节大纲；精修后按五节整理公开结构、接口、产品和实验观察，并将多模态架构、长上下文评估和 Agent 执行细节回链各自主讲章节。详见[第五十六章精修审计](chapter-56-audit.md)、[章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/56-Gemini-GPT4V-Claude3多模态与长上下文公开证据.md)与[研究记录](../../research/book-21-transformer-architecture-evolution/gemini-gpt4v-claude3-disclosure-evidence-2026-11-24.md)。

第五十七章以 Qwen2.5、Llama 3.1 与 Gemma 2 的固定版本报告为案例，比较公开证据能支持的数据规模与混合、tokenizer、训练阶段、基础设施和蒸馏信息，并区分开放权重、训练数据、完整配方与许可证。旧稿将多个版本及数据、后训练、评估和服务清单混在一起；精修后采用五节历史案例结构，并将训练方法、数据工程与模型架构细节交回第五册及前序章节主讲。详见[第五十七章精修审计](chapter-57-audit.md)、[章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/57-Qwen2.5-Llama3.1-Gemma2训练工程.md)与[研究记录](../../research/book-21-transformer-architecture-evolution/open-weight-training-engineering-qwen25-llama31-gemma2-2026-11-24.md)。

第五十八章以固定版本报告区分 V2/V3 架构延续、MTP 训练目标和 V3-Base 上的 R1 后训练路线；旧稿 26 个小节重复展开 MLA、MoE、RL、serving 和通用评估清单，精修后按版本边界、V2 架构、V3 负载均衡、MTP、R1 多阶段后训练和稠密蒸馏证据组织。详见[第五十八章精修审计](chapter-58-audit.md)、[章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/58-DeepSeek-V2-V3-R1-架构与训练路线.md)与[研究记录](../../research/book-21-transformer-architecture-evolution/deepseek-v2-v3-r1-architecture-training-2026-11-24.md)。

第五十九章把第五十一至五十八章的固定版本案例归入架构、训练/适配、接口和披露证据四组比较轴；旧稿 32 个二级标题重复通用评估、资源账本、Pareto、发布和回滚清单，现已改为六节、24 个编号标题，目录与章节大纲同步。新建本册完整当前目录索引并链接本章大纲；同步练习 31BQ、面试题 31BR、`PAPERS.md` 第 56 项和知识图谱。审计见[第五十九章精修审计](chapter-59-audit.md)、[章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/59-主流模型创新点架构训练证据.md)及[研究记录](../../research/book-21-transformer-architecture-evolution/mainstream-model-architecture-training-evidence-2026-11-24.md)。

第六十章从通用 checklist 改为“读懂新架构主张”的机制与证据章节。旧稿的 27 个标题扩展到通用评测、单位成功成本、serving/回滚、安全和 Agent 运维，并与第四十二、五十、五十九章和其他册冲突；新稿按六节、十六个小节解释变化层、MLA/MoE/SSM/记忆检索/Agent 的信息路径、资源预测、任务压力点和证据归因。同步正文、完整结构大纲、读者目录、设计目录、练习 31BS、面试题 31BT、`PAPERS.md` 第 57 项及知识图谱。详见[第六十章精修审计](chapter-60-audit.md)、[章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/60-新架构主张的信息路径资源与证据.md)和[研究记录](../../research/book-21-transformer-architecture-evolution/architecture-claims-mechanisms-and-evidence-2026-11-24.md)。

第 12、14、18、20—27、29—33、35、37—44、52 章公式及第五十三至五十五章公式的 GitHub MathJax 实际渲染仍待验收；第 32、33、43 章 Mermaid 页面渲染也待验。第五十六至六十章无公式、代码或 Mermaid 图。第二十一册第 1—60 章已完成首轮正文审阅与修订，第 61—95 章共 35 章待精修，下一入口为第 61 章《KDA：把历史表示成可门控的递归状态》；目标读者试读、外链最终逐条复核和第二十一册连续复读仍待全册门禁。

## 第六十一章完成时的入口（2026-11-24）

第六十一章收束到 Kimi Linear 报告中的 KDA 状态转换：逐 key 通道对角衰减、value 预测误差与标量 delta 写入，以及 chunkwise WY/UT 训练视图。章节职责与正文诊断、版本和实验边界见[第六十一章精修审计](chapter-61-audit.md)，公式来源见[KDA 研究记录](../../research/book-21-transformer-architecture-evolution/kimi-delta-attention-kda-2026-11-24.md)。第 62 章继续负责通用 Gated DeltaNet，避免重复讲 KDA 专属参数化；第 63 章负责 Gated MLA latent cache，第 88 章负责 Kimi K3 全模型案例。第六十一章公式源码与数学含义已静态核对，GitHub MathJax 页面渲染仍待验；未更新 PDF。全套书精修 goal 继续 active。

## 第六十二章完成时的入口（2026-11-24）

第六十二章聚焦通用 Gated DeltaNet 的递归状态读写：从 key-by-value 矩阵方向推导 delta correction，再说明全局衰减与定向写入的先后关系、独立 output gate、chunkwise WY/UT 和固定状态的能力边界；与 KDA、Gated DeltaNet-2 的门控维度按公式区分。旧稿 30 个二级标题重复并混合 DeltaNet 机制、相互不一致的状态方向与公式、缓存/回滚/租户隔离等通用 serving 清单；重写与编辑决定见[第六十二章精修审计](chapter-62-audit.md)，章节结构见[大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/62-Gated-DeltaNet带门控的Delta状态更新.md)。

依据 Gated Delta Networks v3、Gated DeltaNet-2 v2 原始论文核对状态更新、WY/UT 视图、GDN/KDA/GDN-2 的特例关系与作者报告的匹配实验；两份教学材料仅用于检查在线回归和 WY 的解释路径。来源版本、阅读位置和不能外推的边界见[Gated DeltaNet 研究记录](../../research/book-21-transformer-architecture-evolution/gated-delta-net-evidence-2026-11-24.md)。同步第二十一册 reader TOC 和设计 TOC、练习 31BU、面试题 31BV、`PAPERS.md` 第 59 项及 `KNOWLEDGE_GRAPH.md`；术语表已有相关词条，未重复添加。

静态验收：正文、大纲和两份目录的 16 个标题名称、层级和顺序匹配；状态递推矩阵方向、残差与在线回归梯度、二维示例、GDN-2 的 erase/write 公式已手工核对；练习和面试题编号唯一；新增本地链接目标存在。`git diff --check` 通过。正文公式源码及其含义已静态检查，GitHub MathJax 页面实际渲染仍待验收；目标读者试读、外链终审和第二十一册连续复读仍属全册门禁。未运行测试或构建，未更新 PDF/`plan.md`。第二十一册第 1—62 章已完成首轮正文修订，第 63—95 章共 33 章待精修，下一入口为第 63 章《Gated MLA：潜变量缓存与通道输出门》。全套书精修 goal 继续 active。

## 第六十三章完成时的入口（2026-11-24）

第六十三章聚焦 Kimi K3 Gated MLA：MLA 为每个历史 token 保存共享低秩 KV latent，仍通过全局 attention 按位置读取，再用输入依赖的逐通道 full-rank gate 调制 attention 输出。旧稿 34 个二级标题反复展开 latent cache、一般性压缩评估和 serving 生命周期，并把 Gated MLA 错写成显式 KV 与 latent KV 的动态选路/融合；新稿将通用 cache 保真交第 70 章、NoPE 性质交第 64 章、混合层间结构交第 65 章、Kimi K3 全模型交第 88 章。诊断和决定见[第六十三章精修审计](chapter-63-audit.md)，结构见[章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/63-Gated-MLA潜变量缓存与通道输出门.md)。

依据 DeepSeek-V2 v5 与 Kimi K3 v2 原论文，及 Moonshot 官方固定 config revision，核对 MLA 的 KV latent、可吸收投影、decoupled RoPE、Kimi K3 NoPE、输出 gate 公式与参数披露。来源版本、阅读位置和不能据整模型成绩归因给 gate 的边界见[Gated MLA 研究记录](../../research/book-21-transformer-architecture-evolution/kimi-gated-mla-evidence-2026-11-24.md)。同步 reader TOC、设计 TOC、练习 31BV、面试题 31BW、`PAPERS.md` 第 60 项与 `KNOWLEDGE_GRAPH.md`；术语表已有 Gated MLA 条目，未重复添加。

静态验收：正文、大纲和两份目录的 7 个 H2、8 个 H3 名称、层级和顺序匹配；输出 gate 的作用位置、latent/位置分支维度、每 token cache 账本及三组教学数值已手工核对；新增本地链接目标存在，配套编号唯一。`git diff --check` 通过。公式源码与形状已静态核对，GitHub MathJax 实际渲染、目标读者试读、外链终审和全册连续复读仍待验收。未运行测试或构建，未更新 PDF/`plan.md`。第二十一册第 1—63 章已完成首轮正文修订，第 64—95 章共 32 章待精修，下一入口为第 64 章《NoPE：没有显式位置变换，不等于没有顺序》。全套书精修 goal 继续 active。

## 第七十五章完成时的入口（2026-11-25）

第七十五章《Attention Residuals》按主题思想不变重写。旧稿已区分深度选择与 token self-attention，也给出简化的 Full 计算代码，但示例用任意分数说明 softmax，未沿论文的同 key=value 来源向量走查 RMSNorm 打分、深度权重和 raw value 聚合；零初始化的均匀平均、Block 首次/后续读入候选集、块提交及最终输出读入也未构成完整轨迹。旧稿对残差子层/块宽计数、论文消融和 K3 配置比较概括，且把 K3 “12-layer size”直接表述为每块 12 层。新稿按“标准残差—Full 定义与 token 轨迹—Block 状态轨迹—训练与推理成本—论文证据—K3 实例—后续变体”展开，并明确标准残差从 $h_1=v_0$ 初始化。

核心方法与数字依据 Kimi Team 原论文；Kimi K3 report v2 和固定 Hugging Face config revision 只作为 K3 个案配置；AMD MI355X/TokenSpeed 文章只支持其特定 kernel 实践。Low-Rank、RD 与 Multi-Stream 结果分别限定于各自预印本实验。完整来源、版本、阅读位置和不能外推的范围见[AttnRes 研究记录](../../research/book-21-transformer-architecture-evolution/attention-residuals-evidence-2026-11-24.md)。第 61 章负责 KDA 机制，第 76 章负责 Kimi Linear 混合模型案例，第 78 章负责 mHC，第 88 章负责 K3 全模型；本章不将 K3 总成绩归因给 AttnRes。

已新增[第七十五章大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/75-Attention-Residuals深度方向聚合.md)，重写正文并同步 reader/design TOC、练习第 1 题、面试题 31CI 与 Frontier Architecture Q1、AttnRes/伪查询/Block AttnRes 术语、`PAPERS.md` 和 `KNOWLEDGE_GRAPH.md`。大纲、正文和两份目录的 8 个 H2、29 个 H3 标题名称、层级和顺序匹配；11 个 math 围栏成对、行内 `$` 定界平衡，无 `\operatorname` 或意外双反斜杠。相关本地链接目标存在，面试题号唯一，`git diff --check` 通过。

数学源码与含义、Markdown/math 围栏、本地链接和题号唯一性已完成静态检查；`git diff --check` 已通过。GitHub MathJax 页面尚未实际渲染，故公式视觉验收未完成；目标读者试读、外链终审和第二十一册连续复读仍属整册门禁。未运行程序、测试、模型、API、kernel、benchmark 或 PDF 构建；未更新 PDF 或 `plan.md`。第 77 章与第 74 章重复讲解 CSA/HCA 的旧稿问题仍待按序精修。第二十一册第 1—75 章已完成首轮正文修订，第 76—95 章共 20 章待精修，下一入口为第 76 章《Kimi Delta Attention：从可更新记忆到线性注意力》。全套书精修 goal 继续 active。


## 第七十六章完成时的结构与证据边界（2026-11-25）

第六十一章主讲 KDA 的递归状态机制；第七十六章转为 Kimi Linear 模型级案例，解释 KDA、全局 MLA、NoPE 与 MoE 的分工，并区分 1.4T matched runs 和 5.7T 发布 checkpoint。KDA/MLA 的 3:1 层比仅是该报告配置，不作为通用配比；第六十三章、第六十四章、第六十五章和第六十九章分别承担 Gated MLA、NoPE、混合路径比较和 cache 表示，第八十八章承担 Kimi K3 全模型案例。

本章正文、大纲和两份目录现有 7 个 H2、21 个 H3，标题、层级与顺序一致。1.4T 质量结果、5.7T 发布模型、RULER@1M、KV cache、prefill 与 TPOT 数字均绑定论文 v2 的相应表格/图及各自条件，详细研究来源与边界见[Kimi Linear 模型级证据记录](../../research/book-21-transformer-architecture-evolution/kimi-linear-model-evidence-2026-11-25.md)。正文跨章链接和配套资料同步情况、修改诊断与验收结果见[第七十六章精修审计](chapter-76-audit.md)。公式源码检查已完成，GitHub MathJax 实际页面渲染仍待验；不更新 PDF。第二十一册第 1—76 章已完成首轮正文修订，第 77—95 章共 19 章待精修，下一入口为第七十七章《CSA/HCA：从压缩 KV 到百万上下文》。全套书精修 goal 继续 active。

## 第七十七章完成时的结构与证据边界（2026-11-25）

第七十七章从第七十四章承接 CSA/HCA 通用机制，收束到 V4 preview Pro/Flash 的逐层配置、1M 评测与独立资源基线、异构 cache、固定参考实现和有明确硬件/负载的 SGLang 案例。旧稿重复展开第七十四章的机制，插入不能代表真实推理路径的玩具公式/代码，并混入 API、Agent harness 和 DataCurve 结果；重写后按来源版本、模型层表、质量、资源、缓存与实现证据组织。具体诊断和写作决定见[第七十七章精修审计](chapter-77-audit.md)，正文设计见[章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/77-DeepSeek-V4百万上下文配置与推理实现.md)，新知识来源与证据限制见[DeepSeek-V4 百万上下文研究记录](../../research/book-21-transformer-architecture-evolution/deepseek-v4-million-context-implementation-2026-11-25.md)。

已更新正文、读者目录与设计目录，并将练习入口和知识图谱关联到本章；`PAPERS.md` 已有正确的第 77 章责任说明，无需重复改写。正文、大纲及两份目录的 7 个 H2、20 个 H3 名称、层级和顺序一致；正文、两份目录与 `EXERCISES.md` 的本地 Markdown 链接检查无失效项，`git diff --check` 通过。正文与练习新增的行内公式定界源码已静态检查，数学含义已按报告与配置核对；GitHub MathJax 实际渲染仍待验收。未运行代码、测试、模型或 benchmark，未更新 PDF 或 `plan.md`。第二十一册第 1—77 章已完成首轮正文审阅与修订，第 78—95 章共 18 章待精修，下一入口为第七十八章《mHC：用双随机矩阵约束残差流》。全套书精修 goal 继续 active。

## 第七十八章完成时的结构与证据边界（2026-11-25）

第七十八章主讲 mHC 对 H_res 残差流混合矩阵的双随机约束；只对残差项说明流轴总和/均值守恒、谱范数非扩张和精确矩阵乘积封闭，不将这些性质推广为整层范数恒定或全训练绝对稳定。Sinkhorn 从 exp(logits) 出发，论文顺序为先列后行；实验用 20 轮近似，不能表述为有限迭代严格双随机。论文 n=4、27B 下游结果与 6.7% 大规模训练时间开销均保留作者设置。原始 HC、mHC-lite 与 cmHC 来源、教学资料、证据等级和版本边界见[研究记录](../../research/book-21-transformer-architecture-evolution/mhc-manifold-constrained-hyper-connections-2026-11-25.md)。

正文、大纲和两份目录的 9 个 H2、26 个 H3 标题名称、层级和顺序一致；练习、面试题、术语、PAPERS.md 和知识图谱已同步。第 84 章旧稿 Sinkhorn 示意顺序与 mHC 论文 Eq. 9 不同，保留到顺序审阅第 84 章时处理。GitHub MathJax 公式视觉验收仍待完成；不更新 PDF 或 plan.md。第二十一册第 1—78 章已完成首轮正文审阅与修订，第 79—95 章共 17 章待精修，下一入口为第七十九章《Mistral Small 4：混合推理与 EAGLE/NVFP4 部署》。全套书精修 goal 继续 active。

## 第七十九章完成时的结构与证据边界（2026-11-25）

第七十九章保留 Mistral Small 4 模型案例，重写为“发布对象分层—固定配置与 MLA/MoE—参数及 cache 账本—请求级 reasoning effort—EAGLE 候选验证与残差校正—Mistral 草稿制品边界—NVFP4 格式与资源边界—逐项部署评估”。配置与实现推导限定到所引用的 revision；发布方 6B/8B 与模型卡约 6.5B 的 active 参数口径并列保留；256K 产品窗口不从配置的 1,048,576 位置字段外推。EAGLE 的精确采样只相对于实际 verifier 分布，所查 Mistral 卡未标注草稿代际，也未确认 EAGLE 与 NVFP4 checkpoint 的配对结果。完整来源和未验证项见[研究记录](../../research/book-21-transformer-architecture-evolution/mistral-small-4-eagle-nvfp4-2026-11-25.md)。

旧稿将请求配置、模型结构、EAGLE、NVFP4、多模态/API、工具和许可证揉在一起，且把独立制品写成可直接组合；现按第 79 章完整大纲重写正文，收窄产品层信息，补入 MLA latent cache 的实现级估算和 EAGLE 接受/残差修正的可追踪推理。同步两份目录、`PAPERS.md`、`EXERCISES.md`、`INTERVIEW_BANK.md` 与 `KNOWLEDGE_GRAPH.md`。详见[第七十九章精修审计](chapter-79-audit.md)。

第二十一册第 1—79 章已完成首轮正文审阅与修订，第 80—95 章共 16 章待精修；下一入口为第八十章《Step 3.5 Flash：MTP-3、滑动窗口和 11B 激活参数》。本章含 MathJax 公式，源码与数学含义已静态核对，GitHub 页面实际渲染仍待验收。目标读者试读、外链终审和第二十一册连续复读仍属于全册门禁。全套书精修 goal 继续 active。


## 第八十章完成时的结构与证据边界（2026-11-25）

第八十章把 Step 3.5 Flash 的参数统计、45 层注意力布局、MTP 训练偏移和推测解码运行时分开说明。正文依据配置还原为 leading Full 加 11 组 S3F1（33 个 SWA、12 个 Full），手算 4096-token/512-window 的可见 pair 账，并把 30B-A3B 消融限定为 proxy 实验。MTP-3 表示三个额外未来预测偏移，不能直接换算为每轮接受或提交的 token 数。报告 196B/11B、含 MTP-3 的 198B/13B 和模型卡 196.81B 口径并列保留；公开资料没有完整对账。运行时对照绑定当前模型卡和 vLLM recipe，未作本地模型测试。

正文、[完整章节大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/80-Step-3.5-Flash-S3F1-MTP-3与11B激活参数.md)、读者目录、设计目录和配套索引已同步。来源版本、检索词及边界见[研究记录](../../research/book-21-transformer-architecture-evolution/step-3-5-flash-s3f1-mtp-evidence-2026-11-25.md)；旧稿诊断与修改范围见[第八十章精修审计](chapter-80-audit.md)。

正文与大纲各有 9 个 H2、22 个 H3，标题顺序一致；两份目录也列出 80.1–80.9 与下级标题。四组 math 围栏源码成对，pair 数和标准 speculative sampling 状态关系已静态核对，跨章本地链接存在，git diff --check 通过。GitHub MathJax 实际页面渲染尚待验收；未运行代码、测试、模型、API、kernel、benchmark 或 PDF 构建，未更新 PDF 或 plan.md。目标读者试读、外链终审和第二十一册连续复读仍属于全册门禁。

第二十一册第 1—80 章已完成首轮正文审阅与修订，第 81—95 章共 15 章待精修；下一入口为第八十一章《DeepSeek V4.1-Flash：CED、CSA2、缓存重算与原生多模态》。全套书精修 goal 继续 active。


## 第八十二章完成时的结构与证据边界（2026-11-25）

第八十二章按主题思想不变重写，收束到 3.7B dense sibling、36B-A4B 的双路稀疏层、Grouped RMSNorm、selection-only MoVA bias、Softplus attention gate、分阶段长上下文和 GQA KV 账本，并将 Uno 限定为 0.9B/7B diffusion adapters。32B 是 IFM 报告中的主要 dense comparator；其模型级比较不能隔离 MoVA 单项因果贡献。旧稿将 MOPD、服务/parser、H200 性能与其他规模架构混排，修订诊断和交接见[第八十二章精修审计](chapter-82-audit.md)。

事实、固定 revision、教学材料与外推边界见[K2-Horizon 架构与 Uno 研究记录](../../research/book-21-transformer-architecture-evolution/k2-horizon-architecture-and-uno-evidence-2026-11-25.md)。正文、大纲、读者目录与设计目录的 13 个 H2、35 个 H3 标题名称、层级和顺序一致；两份目录链接有效。10 组块公式和行内定界通过源码检查，关键参数/缓存计算及 Ψ-Spec 拒绝残差已手工复核；`git diff --check` 通过。GitHub MathJax 页面尚未实际渲染，公式视觉验收仍待完成；未运行测试、代码、模型或 benchmark，未更新 PDF 或 `plan.md`。

第二十一册第 1—82 章已完成首轮正文审阅与修订，第 83—95 章共 13 章待精修；下一入口为第八十三章《Qwen3.8：Qwen3.5 前置、QSA、Gated Residual、N-gram Embedding 与 Muon》。全套书精修 goal 继续 active。

## 第八十三章完成时的结构与证据边界（2026-11-25）

第八十三章保留 Qwen3.8-Flash-Next 的内部架构主线，按模型身份与参数账目、GDN/QSA 混合 token mixing、QSA indexer 与两阶段训练、四分支 GR 读写、N-gram 条件查表、Muon/AdamW 分工和作者实验边界重写。Qwen3.5 仅作 GDN+Gated Attention 的短背景；Max hosted API/cache、serving runtime、Qwen3.6 独立主题和长服务审计 demo 已移出本章。固定 revision、作者报告、教学来源及外推边界见[研究记录](../../research/book-21-transformer-architecture-evolution/qwen38-flash-next-architecture-evidence-2026-11-25.md)，诊断与编辑决定见[第八十三章精修审计](chapter-83-audit.md)。

正文、章节大纲、读者目录和设计目录的 10 个 H2、32 个 H3 标题名称、层级和顺序一致；共享索引与配套题目已同步。QSA 的完整块因果边界按报告条件表述，并明确 query 位于块末尾时该块可参与评分；资源数字、训练结果和模型级比较均限定到报告/配置条件。公式源码和数学含义已静态复核；GitHub MathJax 页面实际渲染仍待验收。未运行代码、测试、模型、API、kernel 或 benchmark，未更新 PDF 或 plan.md。

第二十一册第 1—83 章已完成首轮正文审阅与修订，第 84—95 章共 12 章待精修；下一入口为第八十四章《GLM-5.3-Flash：混合注意力与视觉闭环》。全套书精修 goal 继续 active。

## 第八十四章完成时的结构与证据边界（2026-11-25）

第八十四章按主题思想不变重写，主线收束为固定 checkpoint 的 45 层混合布局、KDA 与稀疏 MLA/DSA、IndexPool 候选压缩、mHC 残差流、视觉执行反馈和资源/效率证据。标准 GLM-5.3 与 Flash 的模型对象分开；索引器候选漏检、有限轮 Sinkhorn、视觉执行与宿主验收，以及发布方 3.01×/4.44× 比较均注明适用边界。MTP、EPD、API、逐版本 serving recipe 和 runtime 源码审计不再归入第 84 章；配套索引中的相关 Serving/runtime 资料保留为跨册参考。完整事实、revision、来源和待核项见[研究记录](../../research/model-update-2026-09/glm-5.3-flash-source-notes.md)，旧稿诊断与写作决定见[第八十四章精修审计](chapter-84-audit.md)。

正文、大纲、读者目录和设计目录的 10 个 H2、26 个 H3 标题逐项一致；正文两组概念图共 4 个围栏标记且成对，本章没有 MathJax 公式或可执行代码。章节、大纲与两份目录的本地 Markdown 链接静态检查均通过，`git diff --check` 通过。未运行代码、测试、模型、API、kernel、benchmark 或 PDF 构建；目标读者试读、外链终审、GitHub 页面查看和第二十一册连续复读仍属于后续门禁。未更新 PDF 或 `plan.md`。

第二十一册第 1—84 章已完成首轮正文审阅与修订，第 85—95 章共 11 章待精修；下一入口为第八十五章《DeepSeek V4 Flash Vision：多模态 API、工具回灌与路由账本》。全套书精修 goal 继续 active。

## 第八十五章完成时的结构与证据边界（2026-11-25）

第八十五章重定为 DeepSeek-V4-Flash-Vision-Exp 模型身份与架构证据案例。按日期区分实验发布名称、请求 alias、旧名兼容路由和 2026-11-25 当前 V4.1-Flash-1017 服务对象；历史 384 与当前最多 1024 tokens/image 仅作为接口处理/计费规则，不推导视觉架构。V4.1-Flash 的技术报告和固定配置归属第 81 章；本轮查阅的官方来源没有给出 Vision-Exp 独立固定 checkpoint/config，内部结构保留 unknown。旧稿的 Files/Responses/Agent API 操作、榜单快照和长 demo 从本章移除，交由相关书册章节承接。

正文、[第八十五章大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/85-DeepSeek-V4-Flash-Vision-Exp模型身份与架构证据边界.md)、读者目录与设计目录各有 8 个 H2、15 个 H3，层级和顺序一致。定向链接检查 17 个目标均存在，`git diff --check` 通过；正文没有公式或可执行代码。未调用 API、运行测试/模型/benchmark，未更新 PDF 或 `plan.md`。读者试读、GitHub 页面查看、外链终审及第二十一册连续复读仍待全册门禁。

第二十一册第 1—85 章已完成首轮正文审阅与修订，第 86—95 章共 10 章待精修；下一入口为第八十六章《GLM-5.2：IndexShare、MTP 与长轨迹 RL》。全套书精修 goal 继续 active。

## 第八十六章完成时的结构与证据边界（2026-11-25）

第八十六章按主题思想不变重写，范围收束为 GLM-5.2 长上下文架构：DSA 候选访问路径、四层 IndexShare、IndexCache 方法边界、MTP 训练目标与推理 draft，以及 KVShare 所针对的 hidden-state/KV 来源差异。旧稿中的 SAO、长轨迹 harness、critic-PPO、compaction 和 anti-hack 内容没有声称已迁移，是否已由第 5、17、20 册现有章节覆盖仍待跨册复审；serving/runtime 也待按第 6、24 册职责复核。来源与证据边界见[GLM-5.2 研究记录](../../research/model-update-2026-09/glm-5.2-source-notes.md)，旧稿诊断与编辑决定见[第八十六章精修审计](chapter-86-audit.md)。

正文、大纲、读者目录和设计目录的 9 个 H2、22 个 H3 标题名称、层级和顺序一致；配套论文、练习、面试题、术语、知识图谱、模型时间线及前沿索引已同步。正文没有公式或代码；正文、大纲与审计记录的本地链接检查和 `git diff --check` 均通过，详细范围见[第八十六章精修审计](chapter-86-audit.md)。未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建，未更新 PDF 或 `plan.md`。独立 index recall、目标硬件端到端 profile、跨册 RL/harness 与 serving 覆盖、外链终审、读者试读及第二十一册连续复读仍待后续检查。

第二十一册第 1—86 章已完成首轮正文审阅与修订，第 87—95 章共 9 章待精修；下一入口为第八十七章《GPT-OSS：开放权重 MoE、Harmony 与可变推理》。全套书精修 goal 继续 active。

## 第八十七章完成时的结构与证据边界（2026-11-25）

第八十七章按主题思想不变重写，将范围收束到 GPT-OSS-120b/20b 的公开架构、模型级 Harmony 协议和 variable-effort 条件。正文分别解释 total/active/checkpoint 口径、top-4 MoE、交替 banded/dense attention、GQA、RoPE/YaRN、仅用于 MoE 权重的 MXFP4，以及 `<|end|>`、`<|return|>`、`<|call|>` 的协议语义与宿主边界。模型卡成绩与发布方部署目标不被写成单组件因果或通用性能保证。旧稿中的 provider 兼容、raw CoT 回放、安全治理和 Agent benchmark 不声称已迁移；跨册覆盖仍待复审。来源和版本边界见[GPT-OSS 研究记录](../../research/model-update-2026-09/gpt-oss-source-notes.md)，旧稿诊断与编辑决定见[第八十七章精修审计](chapter-87-audit.md)。

正文、大纲、读者目录和设计目录的 8 个 H2、23 个 H3 标题名称、层级和顺序一致；Harmony 轨迹使用一个成对的 `text` 围栏，无 MathJax 公式或可执行代码。第 87 章资料包中 382 个本地 Markdown 链接目标静态核对无缺失；`git diff --check` 通过。共享索引其他章节仍存在历史缺失链接，未计入本章结果。`PROJECTS.md` 中 GPT-OSS 审计项目已明确为跨册模型/runtime 集成实验，并区分静态架构字段、provider adapter 与宿主责任。未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建，未更新 PDF 或 `plan.md`。外链终审、读者试读和第二十一册连续复读仍待全册门禁。

第二十一册第 1—87 章已完成首轮正文审阅与修订，第 88—95 章共 8 章待精修；下一入口为第八十八章《Kimi K3：KDA、AttnRes、Stable LatentMoE 与百万 token Agent》。全套书精修 goal 继续 active。

## 第八十八章完成时的结构与证据边界（2026-11-26）

第八十八章按主题思想不变重写，将旧稿中 KDA、MoE 与 1M context 主线及大量训练配方、benchmark、Agent harness、serving、cache、kernel 和 runtime 拼接内容收敛为架构案例。新正文按序列、深度、通道三个轴解释 KDA/Gated MLA 混合注意力、Block AttnRes 和 Stable LatentMoE，补足 MoonViT-V2 进入共享主干的结构入口，并区分模型配置、报告训练/效果主张和系统验收。旧稿中的 QAT/Per-Head Muon、MoonEP/sandbox、XTM/harness/benchmark、serving/cache/kernel/runtime、vLLM/SGLang/DSpark/ROCm、FlashKDA 与 DFlash 没有声称已迁移；其跨册主讲位置仍待复核。研究来源与编辑诊断见[Kimi K3 架构来源记录](../../research/model-update-2026-09/kimi-k3-source-notes.md)和[第八十八章精修审计](chapter-88-audit.md)。

正文、大纲、读者目录和设计目录的 6 个 H2、19 个 H3 标题名称、层级和顺序一致。逐式静态核对 KDA 状态递推与教学矩阵、衰减参数化、AttnRes 深度权重、LatentMoE 路由/投影、QB quantile 与 SiTU-GLU 幅值关系；正文 13 个 math block fences 和行内数学定界符成对，源码扫描发现的裸露 `\mathbf{x}` 已修复。第 88 章公式的 GitHub MathJax 页面渲染仍待确认；本章正文、大纲、两份目录、来源记录及进度文件的本地 Markdown 链接静态解析无缺失，`git diff --check` 通过。未运行代码、测试、API、模型、benchmark 或 PDF 构建，未更新 PDF 或 `plan.md`。旧稿运行时内容的跨册覆盖、外链终审、目标读者试读及第二十一册连续复读仍待后续门禁。

第二十一册第 1—89 章已完成首轮正文审阅与修订，第 90—95 章共 6 章待精修；下一入口为第九十章《Kimi K2.6：Native Multimodal、Agent Swarm 与推理验收》。全套书精修 goal 继续 active。

## 第九十章完成时的结构与证据边界（2026-11-26）

第九十章按主题思想不变重写，将架构、Agent harness、API、KVV、榜单和 Kimi Code 资料从混合清单改为明确分层。正文聚焦 K2.6 的 MoE/MLA 文本主干和由 K2.5 报告承接的 MoonViT-3D 视觉路径；跨版本细节标为架构继承下的重建，不把 K2.5 训练或评测结果转给 K2.6。Agent Swarm 保留模型卡和动态帮助页的计数措辞及 K2.5 首发/K2.6 升级/当前 K3 状态；steps 与 tool calls 的对应关系未被来源定义，发布方速度主张没有写成独立 benchmark。KVV 只作为指定后端实现的验收边界。

正文、[第九十章大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/90-Kimi-K2.6-Native-Multimodal-Agent-Swarm与推理验收.md)、读者目录与设计目录的 6 个 H2、16 个 H3 标题名称、层级和顺序已核对一致。正文、大纲和研究记录共 17 个本地 Markdown 链接目标静态检查无缺失，两份目录的正文目标存在。共享论文、路线、术语、知识图谱、练习、面试题和项目索引已同步本章职责。正文无公式、代码或 Mermaid 图；外链只做了本章来源核对，不代表全册外链终审。全章审计见[第九十章精修审计](chapter-90-audit.md)。

本轮 27 个章节相关本地链接目标和标题结构检查均通过，`git diff --check` 通过。未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建；未更新 PDF 或 `plan.md`。读者试读、旧稿边缘内容的跨册覆盖、全册外链终审及第二十一册连续复读仍待全册门禁。

第二十一册第 1—90 章已完成首轮正文审阅与修订，第 91—95 章共 5 章待精修；下一入口为第九十一章《Qwen3-Omni：Thinker-Talker、AuT 与流式多模态》。全套书精修 goal 继续 active。

## 第九十一章完成时的结构与证据边界（2026-11-26）

第九十一章按主题思想不变重写，固定讨论 Qwen Team 2025 年技术报告 v1 和固定 revision 官方 README。正文围绕 AuT/视觉输入表示、TM-RoPE 时间与空间位置、Thinker/Talker 职责、多码本语音生成、MTP 残差预测与 Code2Wav 波形解码展开。AuT 的 12.5 Hz/约 80 ms 明确为表示粒度；Talker 文本条件的报告差异和 timestamp 映射细节保留为公开证据边界；MTP 不再被写成一次性并行输出残差码本。2026 年 Qwen3.8-Omni-Flash 标为另一模型报告。来源和主张边界见[第九十一章来源记录](../../research/model-update-2026-09/qwen3-omni-source-notes.md)，旧稿诊断和取舍见[第九十一章精修审计](chapter-91-audit.md)。

正文、[第九十一章大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/91-Qwen3-Omni-Thinker-Talker-AuT与流式多模态.md)、读者目录和设计目录的 6 个 H2、19 个 H3 标题名称、层级与顺序一致。面试题、练习、项目、术语、知识图谱、PAPERS、书系入口与架构时间线已同步本章范围。正文的 32 组行内公式完成源码与数学口径检查；GitHub 页面逐式渲染仍待确认，故公式专项门禁未全部通过。章节正文、大纲、研究记录及目录入口的本地链接静态检查无缺失，`git diff --check` 结果见[本章审计](chapter-91-audit.md)。未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建，未更新 PDF 或 `plan.md`。读者试读、外链终审与第二十一册连续复读仍待后续门禁。

第二十一册第 1—91 章已完成首轮正文审阅与修订，第 92—95 章共 4 章待精修；下一入口为第九十二章《Qwen3-VL：Interleaved-MRoPE、DeepStack 与视频时间戳》。全套书精修 goal 继续 active。

## 第九十二章完成时的结构与证据边界（2026-11-26）

第九十二章按主题思想不变重写，将模型身份/榜单、训练课程、Agent 奖励、GUI/宿主、serving 和无来源时间戳取整 demo 从架构正文主线移出。正文沿视觉编码器—merger—decoder、MRoPE 三轴、Interleaved-MRoPE、DeepStack、显式视频时间文本和一段合成多帧走查展开。DeepStack 结果限于报告的内部 15B-A2B、200B 预训练 tokens、未做 post-training 验证条件；不将视频总体结果归给单组件，也不补写报告未披露的 ViT 层索引。研究依据见[来源记录](../../research/model-update-2026-09/qwen3-vl-source-notes.md)，编辑诊断见[第九十二章精修审计](chapter-92-audit.md)。

正文、[第九十二章大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/92-Qwen3-VL-Interleaved-MRoPE-DeepStack与视频时间戳.md)、读者目录和设计目录的 6 个 H2、20 个 H3 标题名称、层级与顺序一致；书系入口、路线、论文索引、时间线、知识图谱、术语、面试题、练习和项目索引已同步。正文 8 个本地链接、PAPERS 专题块 2 个本地链接和两份目录正文入口静态检查无缺失。正文无代码、公式或 Mermaid；`git diff --check` 通过。未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建；未更新 PDF 或 `plan.md`。目标读者试读、全书历史链接重扫及全册连续复读仍待后续门禁。

第二十一册第 1—92 章已完成首轮正文审阅与修订，第 93—95 章共 3 章待精修；下一入口为第九十三章《Qwen3.5-Omni：ARIA、AuT 时间粒度与流式语音》。全套书精修 goal 继续 active。

## 第九十三章完成时的结构与证据边界（2026-11-26）

第九十三章按主题思想不变重写，将正文聚焦于 Hybrid MoE Thinker/Talker、AuT 的 16 倍下采样与 6.25 Hz/约 160 ms 表示、TM-RoPE/timestamp、ARIA 前缀 speech:text 比率约束，以及 RVQ/MTP/Code2Wav 的语音输出路径。v1 的 12.5 Hz/约 80 ms 仅作表示粒度比较，不推断首包延迟；报告未披露的 timestamp 取整公式、完整 ARIA 学习细节和 ARIA 独立消融均保留为未知。合成音视频轨迹与比例上限明确标为教学设定。研究依据见[来源记录](../../research/model-update-2026-09/qwen3.5-omni-source-notes.md)，旧稿诊断与取舍见[第九十三章精修审计](chapter-93-audit.md)。

正文、[第九十三章大纲](../../写作规范/全套书不同册的章节大纲结构/book-21-transformer-architecture-evolution/93-Qwen3.5-Omni-ARIA-AuT时间粒度与流式语音.md)、读者目录与设计目录的 6 个 H2、20 个 H3 标题名称、层级与顺序一致；书系入口、路线、论文、练习、面试题、术语、知识图谱、项目索引和架构时间线已同步。章节相关的 12 份文件中 15 个本地链接目标静态检查均存在。正文没有公式、代码或 Mermaid 图。git diff --check 通过。未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建；未更新 PDF 或 plan.md。目标读者试读、外链终审、历史链接全册重扫及第二十一册连续复读仍待全册门禁。

## 第九十四章完成时的结构与证据边界（2026-11-26）

第九十四章按主题思想不变重写，聚焦 K2.7 固定 revision 中的 1T/32B active、384/top-8/1 shared MoE、MLA rank/位置维度、256K/YaRN 配置、pack-quantized INT4 schema 与 coding benchmark 条件。正文区分模型卡的 “built upon K2.6”、部署指南的同架构声明和 config 字段；不将其扩展成相同权重、训练配方或 runtime 的结论。API/工具状态、视频循环、高速服务路由和部署配方已从架构正文移出，旧的缺失脚本链接也已清除。研究依据见[来源记录](../../research/model-update-2026-09/kimi-k2.7-code-architecture-evidence-2026-11-26.md)，诊断与决定见[第九十四章精修审计](chapter-94-audit.md)。

正文、大纲、读者目录和设计目录的 6 个 H2、21 个 H3 标题名称、层级与顺序一致；书系入口、路线、论文、练习、面试题、术语、知识图谱、项目索引和架构时间线已同步。相关正文/大纲/来源/目录与索引块中 15 个本地链接静态解析无缺失。新增一条教学用 MoE 标量演算，源码定界及算术检查通过；GitHub 公式视觉渲染未验证，故公式专项门禁未全部通过。无代码或 Mermaid 图。`git diff --check` 通过。未运行测试、代码、模型、API、kernel、benchmark 或 PDF 构建；未更新 PDF 或 `plan.md`。目标读者试读、外链终审、历史链接全册重扫及第二十一册连续复读仍待整册门禁。
第二十一册第 1—95 章已完成首轮正文审阅与修订；读者试读、全册连续复读和历史链接末轮复核仍待整册门禁。第 94 章 GitHub 公式实际渲染仍待验收。第 95 章正文与配套修改已完成，详见[第九十五章精修审计](chapter-95-audit.md)。全套书精修 goal 继续 active。
