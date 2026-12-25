# 第 21 章：MoE 路线：Switch、GShard、Mixtral 与 DeepSeek-MoE

## 21.1 稀疏 MoE 把 FFN 容量变成条件路径

先从一个线上问题开始：一段请求经过 Transformer 时，每个 token 都要经过 FFN。如果所有 token 都调用同一套 FFN 参数，这就是常见的 dense 路径。MoE 在这个位置准备多套接口相同、参数不同的 FFN，再根据 token 当前的表示，决定这次调用其中哪几套。

因此，MoE 的选择单位是某一层里的 token 表示，不是整条请求，也不是整段 prompt。一个请求里的不同 token 可以走不同 expert；同一个 token 到了另一层，也会重新经过那一层自己的 router。GShard、Switch 和 DeepSeekMoE 都将 MoE 放在 Transformer 的 FFN 位置；Mixtral 也把相应层的 FFN 组织成多个 expert。[GShard](https://arxiv.org/html/2006.16668) [Switch Transformer](https://arxiv.org/html/2101.03961) [Mixtral](https://arxiv.org/html/2401.04088) [DeepSeekMoE](https://aclanthology.org/2024.acl-long.70/)

可以先把 MoE 看作“模型里有多条可选的 FFN 路径”。模型保存了多少 expert，是总参数容量问题；某个 token 实际调用了多少 expert，是这次计算的路径问题。它们是两件事，不能只看模型总参数量就推断一次请求的计算量、速度或显存需求。参数账本和服务成本由[第五册第四章](../../book-05-llm-training/chapters/04-模型架构与初始化.md)和[第二十二章](22-Dense与MoE训练服务trade-off.md)分别展开。

“专家”也不是工程师预先写好标签的数学模块、代码模块或中文模块。每个 expert 是训练得到的一组变换参数。路由统计可以告诉我们哪些 token 经常被送往哪些 expert，但这还不能证明某个 expert 只掌握一种人类能命名的知识。

## 21.2 跟踪一个 token 如何经过 router 与 expert

读 MoE 代码或论文时，可以沿一条 token 记录追踪，不要只盯着 router 输出的一个分数。下面用三个位置 T0、T1、T2 做教学示例；表里的分数和选择是虚构的，只演示数据怎样流动，不代表任何公开模型的实际路由。

| token 位置 | Router 给出的候选顺序 | 教学示例中的选择 |
| --- | --- | --- |
| T0 | E0、E2、E1 | E0、E2 |
| T1 | E1、E2、E0 | E1、E2 |
| T2 | E0、E2、E1 | E0、E2 |

接下来发生的是一串具体的数据操作：

1. **计算路由分数。** Router 读取当前 token 的 hidden state，为候选 expert 排序。分数说明 router 当前更倾向哪些路径，具体分数如何变成 gate 权重由模型定义。
2. **确定本层要调用的 expert。** 表中的教学路由是 top-2，因此每行留下两个 expert。top-1 模型每行只会留下一个。
3. **按 expert 重新打包 token。** E0 收到 T0、T2；E1 收到 T1；E2 收到 T0、T1、T2。同一 expert 收到的多行表示可以合成一批运算。
4. **分别执行 expert FFN。** 每个 expert 只处理派给自己的 token 表示，返回对应的输出。
5. **按 token 身份还原位置。** 数据刚才按 expert 分组；系统必须保留原 token 的索引，把输出送回 T0、T1、T2 对应的位置。
6. **合并被选中路径的结果。** 对一个被两个 expert 处理的 token，模型按自己的 gate 规则加权合并两路输出，再继续 Transformer block 后续计算。

这条路径里有一个容易漏掉的工程细节：数据可以暂时按 expert 重新排列，但 token 的身份和原位置不能丢。否则，expert 输出回来后就不知道该合并到哪个 token 上。若 expert 分布在不同设备上，dispatch 和返回还会涉及跨设备通信；这里先只看数据关系，设备通信和并行布局留给第二十二章。课程讲义也用 token 到 expert 的映射讲解这条执行路径。[CMU 15-780 MoE 讲义](https://www.cs.cmu.edu/~aditirag/teaching/15780S26_files/Lecture19.pdf) [Stanford MS&E 319 MoE 讲义](https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf)

## 21.3 Top-1、Top-2 与容量策略如何改变路由

最直观的路由叫 token-choice：每个 token 按 router 分数选定若干 expert。top-1 表示每个 token 选择一个 routed expert；top-2 表示选择两个，再按模型的 gate 规则合并输出。top-k 说明的是“选择了几条路径”，并没有单独规定 gate 权重如何计算、是否重新归一化，也没有规定拥塞时怎么处理。

例如 Switch 使用 top-1：router 在全部 expert 中选择分数最高的一个，并用该选择对应的 gate 值缩放 expert 输出。所以“top-1”不等于“输出权重必然是 1”。GShard 论文使用的是一种 top-2 gating 变体，第二路的选择和容量处理有自己的定义。这些差异要回到对应模型说明，不能把某篇论文的实现细节当成 MoE 通用规则。[Switch Transformer，§2.1–2.2](https://arxiv.org/html/2101.03961) [GShard，§2.2](https://arxiv.org/html/2006.16668)

接着看容量。为了让一个 expert 的批次和计算资源有上限，系统可能为它设定本轮可接收的 token 数量。假如 router 派来的 token 超过这个上限，多出来的 assignment 怎么办，要看具体方法和实现：有的设置会丢弃溢出的路径，有的可能采用其他处理。读论文或排查训练问题时，应检查被丢弃或改派的比例、受影响的 token 类型以及质量变化；不能从“MoE 有容量上限”直接推断“所有 MoE 都会丢 token”。容量公式、负载均衡损失和训练期溢出指标在[第五册第四章](../../book-05-llm-training/chapters/04-模型架构与初始化.md)集中讲解。

还可以反过来分配：expert-choice 让每个 expert 从 token 中挑自己的固定数量。这样每个 expert 收到的批次大小较容易控制，但每个 token 最后被多少个 expert 选中可能不同。它与 token-choice 的差别是“谁来挑选、预算固定在哪一侧”。原论文也说明了其自回归生成和较小服务批次的适用限制，不能只看训练实验就断言它在所有在线推理场景更好。[Expert Choice Routing](https://arxiv.org/html/2202.09368) 课程讲义可辅助理解两种分配方向。[CMU 15-780 MoE 讲义](https://www.cs.cmu.edu/~aditirag/teaching/15780S26_files/Lecture19.pdf)

| 路由方式 | 固定了什么 | 读实现时要问什么 |
| --- | --- | --- |
| token-choice top-1 | 每个 token 选择一个路径 | gate 值怎样缩放输出？expert 容量满时怎样处理？ |
| token-choice top-2 | 每个 token 选择两个路径 | 两路结果怎样组合？第二路是否有单独的分配规则？ |
| expert-choice | 每个 expert 从 token 中选固定数量 | 每个 token 收到的路径数如何变化？小批次推理是否适用？ |

## 21.4 GShard、Switch 与 Mixtral 的路由落点

下表对比的是各自论文报告的结构，不是把同一个模型放在同一数据、设备和训练预算下做的横向实验。不要仅凭论文发表顺序，或仅凭 expert 个数，对它们排出通用性能名次。

| 路线 | 论文报告的结构 | 读者需要保留的范围 |
| --- | --- | --- |
| [GShard](https://arxiv.org/html/2006.16668) | 在其多语翻译 Transformer 中，将隔层 FFN 替换为逐位置 MoE，并使用一种 top-2 gating 变体；还结合自动分片和 XLA 编译支持大规模训练 | 结果依赖论文的任务、TPU 与系统配置；MoE 路由和分布式执行是两项相关但不同的设计 |
| [Switch Transformer](https://arxiv.org/html/2101.03961) | 把稀疏路由简化为每个 token 选择一个 expert，并以选择对应的 gate 值缩放输出 | top-1 是结构选择；论文中的质量和效率结论限于其 T5 变体、数据和训练设置 |
| [Mixtral 8x7B](https://arxiv.org/html/2401.04088) | 每个 MoE 层有八个 FFN expert，router 为每个 token 选择两个 expert 并组合输出 | 这是该论文报告的模型配置；不能据此推断其他模型或部署系统有相同延迟与成本 |

用一句话记忆差异：GShard 同时展示了 MoE 和自动并行系统路线；Switch 以 top-1 简化每 token 的选择；Mixtral 论文报告八个 FFN expert、每 token 选两个。面试时再补上“这些结果不是同条件对照”，会比只背模型名称更准确。Dense 与 MoE 的训练、推理和成本比较放在[第二十二章](22-Dense与MoE训练服务trade-off.md)。

## 21.5 DeepSeekMoE：细粒度切分与共享路径

DeepSeekMoE 提出两种不同的结构调整，可以分别从“可选路径有多细”和“所有 token 是否共用一条路径”来理解。

第一种是**细粒度 expert 切分**。把原来较宽的 FFN expert 拆成更多较窄的 expert 后，router 可以用更多种组合来处理 token。为了做有意义的对照，论文在其设计中相应调整激活 expert 数，并按指定口径比较总参数和激活参数。把一个 expert 切得更细并不会自动让模型更好；收益要看论文的消融、任务和训练设置。

第二种是**shared expert**。MoE 层中的一部分 expert 不参与 router 竞争，而是每个 token 都会经过；router 再从其余 routed experts 中为当前 token 选择路径。论文提出它的设计动机，是让所有 token 都需要的信息由共享路径承接，减少 routed experts 重复学习共同内容的负担。固定经过 shared expert 是结构事实；它是否真的学到可称为“通用知识”的内容，还需要实验支持。

可以用一条 token 路径来区分两者：每个 token 先经过 shared path，再由 router 送往所选 routed experts；细粒度切分则改变后者可选的 expert 颗粒度和组合数量。DeepSeekMoE 的论文在特定模型与消融条件下报告了相应效果，不能把这些效果当作所有 MoE 任务的保证。[DeepSeekMoE，ACL 2024](https://aclanthology.org/2024.acl-long.70/)

## 21.6 专家分工的证据边界与章节边界

看到某个 expert 收到很多代码 token，不等于它就是“代码专家”。路由频率只回答“哪些输入更常走这条路径”，不能单独回答“这个 expert 能做什么、替换它会损失什么、这种分工能否迁移到新任务”。课程材料也提醒，expert 学习的是 hidden representation 上的变换，不一定对应人类习惯的主题分类。[Stanford MS&E 319 MoE 讲义](https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf)

在项目评审中，可以追问三类证据：作者怎样定义“专业化”；是否比较了不同任务、输入分组或反事实样本；屏蔽、替换或消融某个 expert 后，能力指标具体怎样变化。这是读结果的检查方法，不意味着某一种探针能独立证明专家语义。还应核对训练数据、模型版本和评估范围，避免把一个模型上的观察扩成整个 MoE 架构的性质。

DeepSeek-V2 同时使用 MLA 和 DeepSeekMoE，但两者改的是不同部分：MLA 改变 attention 的 key/value 表示与缓存，MoE 改变 FFN 的 token 路由。某个模型的联合结果不能未经对照就全部归因给其中一项。[DeepSeek-V2](https://arxiv.org/html/2405.04434v5) MLA 与 KV cache 的结构见[本册第四章](04-mha-mqa-gqa-mla的演进与trade-off.md)和[第十一章](11-kv-cache长上下文推理和显存增长问题.md)。

本章回答“token 怎样被分发给 FFN experts、不同论文路线具体改变了什么”。训练期 router loss、capacity 数学与负载均衡回到[第五册第四章](../../book-05-llm-training/chapters/04-模型架构与初始化.md)；expert 并行通信、Dense/MoE 的服务预算和成本由[第二十二章](22-Dense与MoE训练服务trade-off.md)完整比较。

## 本章面试题

**Q1：稀疏 MoE 怎样把 FFN 容量变成条件路径？**
回答要点：在 FFN 位置放置多个专家，router 按 token 表示选择 top-k 专家并只计算被选中的前馈；总参数可增大而每 token 激活参数受控。代价是路由、负载均衡、通信和训练稳定性。

**Q2：跟踪一个 token 经过 router 与 expert 的流程？**
回答要点：token hidden 进入 router 计算专家分数，经 top-k 选择并（可能）归一化权重；专家各自做 FFN，输出按 gate 权重加权求和，再经残差进入下一层。未被选中的专家不参与该 token 计算。

**Q3：Top-1、Top-2 与容量策略有什么影响？**
回答要点：Top-1 每 token 选一个专家，计算省但路由更硬、负载波动大；Top-2 增加组合与容量但成本上升。capacity factor 限制每专家 token 数，超出可能丢弃或重路由，影响训练稳定和效率。

**Q4：GShard、Switch 与 Mixtral 的路由关键差异是什么？**
回答要点：GShard 采用 top-2 专家和容量/辅助损失，Switch 用 top-1 简化路由并强调负载平衡；Mixtral 8x7B 在每层使用 8 个专家、每 token 选 2 个。它们都需处理路由与通信，具体实现不同。

**Q5：DeepSeekMoE 的细粒度和共享专家是什么？**
回答要点：它把 FFN 专家切得更细（更多小专家）让组合更灵活，并设置始终激活的共享专家捕捉通用知识；路由 token 到部分细粒度专家。是否有效需看负载均衡、训练和任务结果。

**Q6：MoE 负载不均衡会怎样？**
回答要点：少数专家接收大量 token 导致容量溢出、丢弃或重路由，其他专家训练不足，通信和显存负载不均；辅助 load-balancing loss 或路由策略可缓解，但会与主任务损失权衡。

**Q7：辅助负载均衡损失有什么副作用？**
回答要点：它鼓励 router 均匀使用专家，但可能牺牲路由与内容的匹配、引入超参依赖或使专家趋同；权重需调，效果依模型/数据。不能把均衡当无代价。

**Q8：专家分工的证据边界在哪里？**
回答要点：router 选择和专家使用频率可显示路由统计，但不等于人类语义分工；解释专家功能需消融、替换或分析，且受训练随机性影响。不同专家可能冗余。

**Q9：MoE 的训练难点有哪些？**
回答要点：路由不可微/离散、负载波动、容量丢弃、专家并行通信、数值稳定性（gate 权重/精度）和优化超参；batch 内 token 分布影响专家利用率，需要系统和算法共同处理。

**Q10：怎样比较 MoE 与 Dense 的质量和效率？**
回答要点：对齐总参数或激活参数、训练 tokens、算力、数据、精度和实现，报告每 token 激活参数、显存、通信、吞吐和质量；区分训练阶段和服务阶段的瓶颈。
