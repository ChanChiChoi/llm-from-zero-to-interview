# 第 19 章：Sliding Window Attention、Global Attention 与稀疏注意力

假设一张很长的支持工单开头写着“P1 故障需要在 30 分钟内首次响应”，中间有环境信息和几条讨论，最后用户问“P1 的首次响应时限是多少？”模型能否回答，首先取决于最后这个 query 在当前 attention pattern 下能直接读取哪些历史位置。

本章把每个 token 想成一张工单上的位置，把 query 到可读 key 的连线画成信息图。Query 是当前位置发出的查询；key/value 是历史位置提供给它打分和读取的表示。用同一条工单比较局部窗口、扩张窗口、全局连接、BigBird 的组合连接和 DSA 的内容选择。读完后，你应该能分清三件事：模型结构允许信息走哪条路，模型是否学会利用那条路，以及目标硬件是否真的因此运行得更快。

## 19.1 Attention pattern 改变的是“谁能读谁”

把这条工单简化成五个位置：

| 位置 | 内容 |
| --- | --- |
| 0 | P1 首次响应时限：30 分钟 |
| 1 | 服务版本 |
| 2 | 一段运行日志 |
| 3 | 讨论中有人猜测“可能是两小时” |
| 4 | 用户提问：P1 首次响应时限是多少？ |

每一层 attention pattern 都会规定：位置 4 的 query 能读取哪些位置的 key/value。不同规则下，直接可见的位置不同：

| 位置 4 使用的规则 | 这一层能直接读取的位置 | 对这条工单意味着什么 |
| --- | --- | --- |
| 标准 causal attention | 0、1、2、3、4 | 开头的正式 SLA 和中间猜测都可见，模型仍需判断证据 |
| 宽度为 3 的 causal sliding window | 2、3、4 | 能看到日志和猜测，直接读不到位置 0 的正式 SLA |
| 每隔一个位置取样的 dilation 示例 | 0、2、4 | 接触到较早信息，但漏掉相邻位置 1、3 |
| 双向文档模型中的 question-global 规则 | 问题位置可以读取全段；普通位置也可以读取问题位置 | 问题 token 能直接汇总全文；这是 Longformer 一类 encoder 规则 |
| BigBird 风格的 local + random + global | 近邻之外还可能有随机边和全局边 | 远处位置可能接通；随机边不是按问题内容挑选 |
| Query-conditioned 选择 | indexer 为当前 query 给历史位置打分，再选择 Top-K | 每个问题可读不同历史位置；如果关键位置没选中，本层就读不到它 |

这是用于说明连接关系的简化例子，不是实际模型输出。窗口宽度、dilation 取法、global 位置以及随机连接，都要以具体模型的 mask 和实现为准。只看到“稀疏 attention”这个名称，还不知道 query 实际能读取哪里。

在长度为 n 的 causal dense attention 中，每个位置要查看它之前的全部位置，允许的 query-key 对数量约为 n² 的一半。若每个 query 固定只读最近 W 个位置，连接数约为 n×W；W 不随输入长度增长时，pair 数近似线性增长。稀疏连接的数量只能说明结构上计算了多少位置对，不直接说明长文答案正确，也不保证 GPU 上更快。

标准 FlashAttention 通过分块和减少 GPU 内存读写来精确计算既定的 attention；它的核心不靠删去原本允许的连接来获得稀疏。另有 block-sparse 扩展，但那是明确改变 pattern 的情形。[FlashAttention 原论文](https://arxiv.org/html/2205.14135) 本册[第二十章](20-FlashAttention与PagedAttention.md)讲精确 attention 的执行优化；本章讲的是连接规则本身。

## 19.2 Causal Sliding Window：近处直接可读，远处要经过层间传递

宽度 W 表示每个 query 最多直接读取最近的 W 个 token，并且本章按“包含当前位置”计数。W=3 时，窗口会逐步向前移动：

| 查询位置 | 可读位置 |
| --- | --- |
| 0 | 0 |
| 1 | 0、1 |
| 2 | 0、1、2 |
| 3 | 1、2、3 |
| 4 | 2、3、4 |

位置 4 这一层不能直接读取位置 0 的 SLA。不过，位置 0 的信息仍可能沿着多层 hidden state 传过来：第一层的位置 2 能读取位置 0；第二层的位置 4 能读取第一层的位置 2。于是结构图里存在一条从 0 到 4 的两层路径。

这条路径只说明信息有机会传递。位置 2 的表示可能混合附近内容，也可能没有保留“30 分钟”这个精确值；路径存在，不等于模型答对。Mistral 7B 论文用滑动窗口作为 causal LLM 的具体案例，并报告其窗口结构可经层间传播触及更早输入；论文中的理论跨度不应被当成已验证的有效检索长度。[Mistral 7B 原论文](https://arxiv.org/html/2310.06825)

工程上还要分开看训练 pattern 和推理时的 KV cache 保留策略。训练时的窗口规定每层允许读取哪些位置；服务可以用滚动缓存只保留近期 KV，也可以采用其他保留规则。保留若干开头 token 的 attention-sink 策略属于推理缓存设计，不代表模型训练时用了同一种 attention pattern。缓存容量见[第十一章](11-kv-cache长上下文推理和显存增长问题.md)，流式边界见[第十五章](15-Transformer流式在线与低延迟局限.md)。

## 19.3 Dilated 与结构化稀疏：够得更远，可能漏掉中间位置

回到位置 4。如果每隔一个位置连一条边，它可以读取位置 0、2、4。相比连续窗口，它能用相近的连接数触及更早位置；代价是位置 1 和 3 没有直接连进来。假如日志关键字恰好只出现在位置 3，这种 dilation 反而会跳过需要的内容。

Longformer 论文把 sliding window、dilated window 和 global connection 作为不同 pattern 讨论；它还在不同 head 或层上采用不同窗口和 dilation，让部分通道照顾近邻、部分通道尝试远处信息。[Longformer 原论文](https://arxiv.org/html/2004.05150) 读配置时要看清楚哪些层或 head 使用间隔连接，不能只凭最大跨度判断信息覆盖完整。块级稀疏布局和执行见[第二十六章](26-稀疏与块稀疏Attention.md)。

“稀疏”也不代表只有一种复杂度。固定局部窗口大致按 n×W 增长；Sparse Transformer 则用特定结构化分解，在论文设置中把 attention 复杂度降到 O(n√n)。O 记号表达的是输入长度增长时的规模趋势，不是 GPU 实际用时；这里的结果也只适用于论文采用的分解，不能推广到任意稀疏 pattern。[Sparse Transformer 原论文](https://arxiv.org/html/1904.10509)

## 19.4 Global Attention：让少数位置汇总全文

Longformer 为少量任务相关的位置增加 global 连接。文档分类可以把分类位置设为 global；问答可以把 question token 设为 global。在论文的双向 encoder 中，global 问题位置可以读取全文，文档 token 也能读取它，于是问题表示有机会聚合全文证据，再传给普通 token。

这条规则不能原样挪到 causal decoder。双向 encoder 里允许相互读取的问题位置，可能让 decoder 的较早 token 看见未来，造成因果泄漏。decoder 必须另行设计 global 连接，并确保 query 仍不能读取未来 token。

假设窗口宽度 W 固定，而且 global token 数 G 也固定，连接数大致随 n×W 加 n×G 增长，因此仍是随序列长度近似线性。Longformer 论文说明少量 global 位置与局部窗口组合时的结构及复杂度，并展示了不同任务怎样指定 global token。[Longformer 原论文](https://arxiv.org/html/2004.05150)

Global 位置缩短了信息图中的路径，但它自身仍是有限维表示，不是能无损装下全文的总线。要验证它有没有保存业务所需的证据，仍要用任务数据测量。

## 19.5 BigBird：近邻、随机边和全局位置一起工作

BigBird 把三种边组合起来：

- **Local 边**连接相邻位置，让每个 token 处理附近语境。
- **Random 边**提供跨段连接，使远处位置有机会直接接通。
- **Global 边**让少量位置与全序列建立连接，负责汇总或广播任务信息。

放回工单例子，local 边让问题看到附近的日志和讨论；random 边可能把问题接到开头的 SLA；global 位置也可能提供到全文的路径。随机边的生成规则通常是预先设定的 pattern，它不会像内容选择器那样先读问题再判断哪个位置相关。某个随机连接图里恰好连到了位置 0，也不代表所有 query 都必定读到关键事实。

在每个位置的 local、random 连接数固定且 global 位置数固定时，pair 数可以随输入长度线性增长。BigBird 原论文进一步在其理论条件下分析表达能力，并报告长序列任务实验；理论结果不是任意深度、宽度和训练数据下匹配 dense 模型质量的保证，也不能证明随机连接在目标 GPU 上更快。[BigBird 原论文，NeurIPS 2020](https://papers.neurips.cc/paper_files/paper/2020/file/c8512d142a2d849725f31a9a7a361ab9-Paper.pdf)

## 19.6 内容选择式稀疏：先挑候选，再由主 attention 读取

固定窗口、dilation 和 BigBird 的 pattern 不会因为当前问题换了而自动改变。DeepSeek Sparse Attention（DSA）展示了另一种路线：让一个轻量 indexer 根据当前 query 为历史位置打分，再让主 attention 读取选中的 KV。可以把一次读取分成三步：

1. 当前 query 的 indexer 扫描此前位置，为每个候选位置计算分数。
2. 选出分数最高的 Top-K 位置，并取回这些位置的 KV。
3. 主 attention 在选中项上重新计算自己的注意力分数和权重，再产生输出。

继续用位置 4 的问题作一个教学小例子：indexer 给位置 0 到 3 排序，假设位置 0 的 SLA 和位置 3 的讨论被选中。主 attention 才会比较“正式 30 分钟”与“有人猜两小时”。这里的排序是假设例子，不是模型真实分数。若 indexer 没把位置 0 选进 Top-K，主 attention 就无法在这一步使用原始 SLA；后续能否补救取决于模型的其他层和训练结果。

因此，indexer 分数只负责挑候选，不是主 attention 最终采用的权重。DeepSeek-V3.2 技术报告把两部分成本分开：L 表示序列长度，k 表示每个 query 选出的位置数；主 attention 只处理选中项，计算量随 L×k 增长。Indexer 仍需扫描完整历史，报告指出它的计算量仍为 L² 级，但每个候选的打分开销较低。报告还描述了先 dense warm-up、再 sparse training 的适配过程。所以“加一个 Top-K mask”并不等同于复现一个训练和推理都适配好的 DSA 模型。[DeepSeek-V3.2 技术报告](https://arxiv.org/html/2512.02556)；[Stanford MS&E 319 Lecture 5，§2.2](https://web.stanford.edu/class/msande319/lectures/lecture-5-notes.pdf)。DeepSeek 模型级 DSA 配置案例见[第八十九章](89-glm-5-dsa-mla-moe-long-context.md)。

### 19.6.1 选型前把三类证据分开

| 要回答的问题 | 应看什么 | 不能用什么代替 |
| --- | --- | --- |
| 结构允许读哪些位置？ | 逐层 attention mask、窗口定义、global/dilation/Top-K 规则 | 模型名称里的“long”或“sparse” |
| 模型实际找到了证据吗？ | 相同问题下，把证据放在开头、中间、末尾并加入干扰；检查引用和答案 | 理论可达路径、单条 needle 演示 |
| 目标 GPU 上更快了吗？ | 同一模型质量、输入长度、硬件和推理实现下，分别测 prefill、decode、显存、延迟和吞吐 | O(n) 连接数或 paper FLOPs |

Longformer 论文也记录了不同稀疏实现之间的速度差异：结构上只算部分连接，不会自动带来快 kernel。[Longformer 实现讨论](https://arxiv.org/html/2004.05150) 因此上线验证要固定模型版本、推理框架和硬件，先确认 pattern，再测业务质量和服务性能。

面试中可以这样回答：**“我会先画出 query 到 key 的可见位置，确认 pattern 是固定窗口、全局/随机连接，还是按 query 选择；再沿层检查证据是否存在可达路径，但不会把路径当成模型一定能用到证据。最后我会用业务问题做位置和干扰测试，并在目标 GPU 上比较质量、prefill/decode 延迟、显存和吞吐。稀疏 pair 数说明理论计算关系变少，不能单独证明端到端更快。”**

本章的 attention pattern 改变的是模型内部位置间的读取关系；RAG 改变的是送入模型前挑选哪些文档。KV cache 保留、attention kernel 和稀疏块布局分别由[第十一章](11-kv-cache长上下文推理和显存增长问题.md)、[第二十章](20-FlashAttention与PagedAttention.md)和[第二十六章](26-稀疏与块稀疏Attention.md)展开；长距离证据评测和 RoPE 位置扩展分别见[第十三章](13-长距离依赖与lost-in-the-middle.md)与[第十八章](18-RoPE与长上下文位置外推.md)。

## 本章面试题

**Q1：Attention pattern 改变的是什么？**
回答要点：改变的是 query 能读取哪些 key 的结构图：局部窗口、扩张、全局 token、块稀疏或内容选择。它调整可见性和计算量，但不自动保证模型会用或被稀疏连接的证据。

**Q2：Causal Sliding Window 怎样限制可见范围？**
回答要点：每个 token 只能看最近 w 个 token，远处信息需要经过多层逐跳传播；计算降到 O(n·w)，但单层无法直接访问远处证据，长程任务可能受限。

**Q3：滑动窗口为什么会依赖层间传播？**
回答要点：窗口内的局部层可以把信息逐层向后传，理论上经过足够多层覆盖更远距离；但路径变长、表示被压缩和训练难度上升，不等价于全注意力直接读取。

**Q4：扩张（dilated）和结构化稀疏有什么取舍？**
回答要点：扩张窗口可以跳过中间位置覆盖更远距离，但可能漏掉被跳过的细节；固定模式计算高效、实现简单，却不一定匹配任务的信息分布，需要和内容选择比较。

**Q5：Global Attention 的作用是什么？**
回答要点：让少量指定位置（如 [CLS]、问题 token、记忆槽）对所有位置可见并对所有位置可见，提供全局汇总通道；关键是哪些 token 被选为 global，以及是否在训练中学会使用。

**Q6：BigBird 的组合稀疏怎样工作？**
回答要点：结合局部窗口、随机连接和全局 token，既保留局部细节又通过随机/全局边保证信息传播与表达力理论；实际效果取决于比例、训练和任务。

**Q7：内容选择式稀疏（如 DSA）与固定模式有什么不同？**
回答要点：先用 indexer/打分网络为每个 query 选择候选 key，再让主 attention 在候选上计算；更贴近内容，但需要训练 indexer、处理候选遗漏和额外打分成本。

**Q8：稀疏注意力一定会更快吗？**
回答要点：不一定。稀疏模式可能引入不规则访存、mask 管理和 kernel 低效；实际速度取决于硬件、block 粒度、实现和 batch。需要测端到端 prefill/decode。

**Q9：怎样验证稀疏模式没有丢关键信息？**
回答要点：把关键证据放在不同距离、不同窗口边界和干扰中，比较全注意力与稀疏版本；统计候选召回、回答正确、引用和延迟，按距离/层级分析。

**Q10：怎样设计选型证据？**
回答要点：先固定任务和模型/训练条件，区分结构可达性、实际证据利用和硬件速度三层；做同预算对照，报告质量、长程检索、显存、延迟和实现复杂度。
