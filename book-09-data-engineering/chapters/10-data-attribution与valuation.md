# 第十章：Data Attribution 与 Valuation

前面几章一直在回答“数据怎么采、怎么洗、怎么配”。本章讨论一个更难的问题：一条数据、一个数据源、一个数据池到底贡献了多少？

这就是 Data Attribution 与 Data Valuation。

Data Attribution 关注归因：模型某个行为、某个错误、某个能力提升，可能来自哪些训练数据。Data Valuation 关注估值：某条数据、某类数据、某个来源对目标指标有多少价值，值不值得保留、上采样、购买、标注或继续扩充。

在大模型场景下，这两个问题都非常难。因为训练数据巨大、训练成本高、模型非凸、数据之间存在强交互，几乎不可能精确回答“这条数据贡献了多少”。但工程上仍然需要近似方法，否则数据决策只能靠直觉。

本章重点：数据贡献估计、influence functions、数据选择、主动学习、数据价值评估。

合规边界：本章讨论数据价值评估、错误分析、训练数据治理和审计，不提供训练数据反推、隐私抽取或绕过数据保护的方法。

## 0. 本章范围与资料

数据归因和数据估值面对的是同一个困难对象：模型能力来自大量数据、训练步骤和数据交互，但工程决策必须回答“下一笔预算应该投在哪里”。因此，本章不把归因当成单条样本的侦探式证明，也不把估值当成脱离上下文的价格标签，而是把它们放进可回放的证据链中。

本章分别讨论数据源、数据簇和单条样本的估值，目标依赖的效用函数，影响函数和 Shapley 边际分摊，低成本代理试验（proxy），消融实验，数据选择，主动标注优先级，负价值数据识别，以及版本化审计。重点是理解每个信号能说明什么、不能说明什么，以及何时必须回到真实训练或人工复核。

数据决策可以沿着下面的链路组织：

```mermaid
flowchart LR
    A["定义目标与基线"] --> B["冻结候选数据与版本"]
    B --> C{"来源、授权、隐私和污染门禁"}
    C -->|通过| D["计算估值线索"]
    C -.->|阻断或待审| H["隔离并复核"]
    D --> E["受控消融或配比干预"]
    E --> F["多任务、风险和成本评估"]
    F -->|结果稳定| G["执行数据动作并记录版本"]
    F -.->|结果不稳或有回归| A
```

图中的硬门禁先于价值排序；归因线索只用来缩小候选范围，资源动作还要经过受控实验、跨任务评估和版本记录。若结果回归，回到目标与基线重新检查，而不是只调一个分数阈值。

本章不提供训练数据反推、隐私抽取或绕过数据保护的方法。任何估值结果都只是相对于模型、阶段、目标、评估集、预算和风险策略的局部证据；小模型、梯度相似或检索近邻都不能自动升级为严格因果结论。

---

## 1. 先建立直觉：为什么需要数据归因和估值？

先看一个贯穿本章的教学场景。某个基座模型团队想用一小笔试验预算补数学、代码、安全和中文领域数据。团队把来自同一来源、领域或任务的一批样本称为一个数据源。文本先被切成 token（模型读入的词或词片段等单位）；只有完成清洗、去重并通过授权、隐私和污染门禁后，真正送入训练的 token 才计入有效 token。

假设这轮最多训练 3,200 个有效 token。这个数和下表的候选数据量都是为了手算而设的虚构值，不是企业训练规模或配比建议。表中数量表示清洗、去重后候选池的大致 token 规模；`benchmark_leak` 的 520 只表示待隔离数据的体量，不计入可训练预算：

| 候选数据 | 候选 token 量 | 目前已知的情况 |
| --- | ---: | --- |
| `math_verified` | 900 | 数学题有验证答案，可能补数学能力 |
| `code_tests` | 760 | 代码样本带测试，可能补代码能力 |
| `safety_boundary` | 640 | 同时包含允许回答和应拒绝的边界案例 |
| `zh_domain` | 820 | 中文领域问答，覆盖目标用户场景 |
| `synthetic_template` | 700 | 格式整齐，但模板重复较多 |
| `old_legal_forum` | 680 | 内容较旧、质量偏低，可能影响法律和通用回答 |
| `benchmark_leak` | 520 | 与评估题重合，价值分再高也不能进训练候选 |

团队不能看到数学最重要，就直接选数学数据；也不能因为某个相似度分高，就认定样本值得训练。一个实际决策通常按这个顺序走：

1. **先过硬门禁。** 查授权、隐私和评估污染。`benchmark_leak` 与评测题重合，必须隔离，不能靠高分翻案。
2. **写清这轮要改善什么。** 本例关注数学、代码、安全和中文，同时要观察通用能力是否明显回退。
3. **固定对照方案和预算。** “基线”就是当前准备拿来比较的数据版本和配比；后续实验要能说清改了什么，其他条件尽量保持一致。
4. **用便宜线索缩小范围。** 质量、近邻或梯度信号可以告诉团队优先检查谁，但只是候选线索。
5. **用匹配预算的实验作决定。** 比较加入、替换或删除数据后的目标收益、副作用和成本。若过时数据伤害某项能力，再决定重洗、隔离或降权。

这就是本章的实践主线：归因线索帮团队找到“先查谁”，估值比较“在当前目标下值不值得投入”，受控实验检查“做了这个数据改动后，收益和副作用怎样变化”。这几类证据能让优先级可复查，但不会自动证明某条样本造成了模型行为，也不会把估值分数变成数据价格。

---

## 2. 来龙去脉：从解释单点预测到评估数据资产

团队遇到的数据问题通常分成两类。第一类是排查：某个错误答案、能力回退或误拒，哪些训练样本和数据源值得先检查？第二类是分配资源：下一笔清洗、标注或训练预算投给哪个数据源更合适？

较早的数据影响研究主要回答第一类问题：Koh 和 Liang 把影响函数（influence functions）用于估计某个训练样本权重变化时，模型在一个目标预测上的损失会怎样变化。[论文](https://arxiv.org/abs/1703.04730) Data Shapley 则借用合作博弈中的边际贡献，比较一条数据在不同数据子集中的平均增益；后续工作研究如何降低这类估值的计算成本。[Data Shapley](https://arxiv.org/abs/1904.02868)、[高效 Shapley 数据估值](https://proceedings.mlr.press/v89/jia19a.html)

这些思想仍有用，但不能原封不动搬到大模型全量预训练：训练数据太多，完整重训昂贵，样本之间又会互相补充或冲突。工程上通常把单位放大到数据源、数据簇或任务池，再结合检索、统计指标、小模型筛选和少量受控对照。这样做能给团队一个可执行的优先级，不会得到每条 token 的精确“贡献值”。

---

## 3. Data Attribution 和 Data Valuation 的区别

两者会用到相似的工具，但团队要回答的问题不同：

| 团队当前的问题 | 要做的工作 | 本例中的问题 | 可以先得到什么 |
| --- | --- | --- | --- |
| “这个错误可能和哪些数据有关？” | Data Attribution（数据归因） | 法律回答过时，先检查 `old_legal_forum` 的来源、时间和训练版本 | 一组待检查的数据源或样本，不是已证实的原因 |
| “下轮预算应该留给哪些数据？” | Data Valuation（数据估值） | `math_verified` 是否值得占用本轮 token 和训练预算？ | 在指定目标、基线和风险约束下的候选排序 |

归因偏诊断：先找线索，再用数据检查或干预实验复核。估值偏决策：比较加入、替换、保留或删除候选的成本和目标收益。一个归因排名高的数据源，不一定值得采购；一个估值分高的数据源，也不能绕过授权、隐私和评估污染门禁。

---

## 4. 为什么大模型数据价值很难精确计算？

大模型数据价值难在几个方面。

第一，成本太高。最朴素的方法是删掉某个数据源重新训练，再看效果变化。但训练大模型成本巨大，不可能对每个数据源反复重训。

第二，数据有交互。代码数据可能增强结构化推理，数学数据可能增强验证，二者一起效果大于单独相加。单独估值会忽略交互。

第三，指标多目标。某个数据源可能提升代码能力，但降低多语言能力；提升安全性，但增加误拒。它到底“值钱”还是“不值钱”，取决于目标函数。

第四，价值随模型阶段变化。预训练阶段低价值的数据，在 SFT 阶段可能很有价值；小模型有效的数据，大模型未必同样有效。

第五，数据质量和配比耦合。一个数据源本身好，但比例过高会过拟合；一个数据源噪声大，但少量保留可增加多样性。

所以，大模型中的数据价值不是静态属性，而是相对于模型、阶段、目标、配比和评估集定义的。

### 4.1 用可比较的任务结果定义价值

接着沿用第 1 节的候选，先写清你究竟在比较哪两份训练方案：

| 要回答的问题 | 基线包含什么 | 对照方案改变什么 | 重点观察什么 |
| --- | --- | --- | --- |
| `math_verified` 值不值得加入？ | 当前数据快照中没有这批数学数据 | 加入数学数据，同时用等量的原有数据腾出预算 | 数学是否提升，通用能力、安全和其他目标是否回退 |
| `old_legal_forum` 是否该删除？ | 当前方案包含这批旧论坛数据 | 删除后用等量、来源清楚的候选数据补位 | 法律回答是否改善，其他任务与总训练预算是否变化 |

“基线”就是团队用来作对照的当前方案。若加入数据后总 token 也增加，实验同时改变了数据类型和训练量，结果就很难解释。样本级实验可以把候选单位缩小到一条文档或一个标注批次；源级实验把多条样本看成一个整体，计算便宜一些，但结论也更粗。

在记号上，把训练样本集合记作 $\mathcal{D}$，其中每个 $z_i$ 可以是一条文档、一个监督微调（SFT）样本或一条偏好样本；同一来源、领域或任务的样本组成候选数据源 $\mathcal{C}_k$：

~~~math
\begin{aligned}
\mathcal{D} &= \{z_{i} \mid i = 1,\ldots,n\} \\
\mathcal{C}_{k} &= \{z_{i} \in \mathcal{D} \mid c_{i} = k\}
\end{aligned}
~~~

$c_i$ 表示样本属于哪个来源、领域或任务池。后面比较的是选中哪些样本集合，而不是把每条数据假设成互不影响的独立资产。

把一份方案中选中的样本集合记作 $S$。团队要先说清哪些目标算收益、哪些副作用和成本要扣除，再定义效用：

~~~math
U(S) = \sum_{m=1}^{M} w_{m} M_{m}(S) - \lambda_{R} R(S) - \lambda_{K} K(S)
~~~

$M_{m}(S)$ 是数学、代码、安全或通用能力等目标指标，$w_{m}$ 是项目给这些目标的权重；$R(S)$ 汇总隐私、版权、安全和评估污染风险，$K(S)$ 包含采购、清洗、标注、训练和维护成本。若不同指标的单位和范围不一样，不能直接相加；要先统一方向和尺度，或者保留多维结果而不压成一个总分。这个表达式用来公开项目的取舍，不会自动替团队决定权重。

目标和风险必须同时看。Longpre 等人在 NAACL 2024 对 28 个 1.5B 参数模型做预训练数据对照，报告质量/毒性过滤会在标准任务表现和毒性生成风险之间形成取舍；过滤效果也不能只从文本属于哪个领域推断。[A Pretrainer’s Guide to Training Data](https://aclanthology.org/2024.naacl-long.179/) 的结论只适用于论文的语料、模型和过滤设置，不提供其他项目可直接照抄的权重。

若要看“加进来有什么变化”，基线不含候选数据源；若要看“删掉它会怎样”，基线则先包含该源：

~~~math
\Delta^{\mathrm{add}}_{k} = U((S_{\mathrm{base}} \setminus Q_{k}) \cup \mathcal{C}_{k}) - U(S_{\mathrm{base}})
~~~

~~~math
\Delta^{\mathrm{drop}}_{k} = U(S_{\mathrm{base}}) - U((S_{\mathrm{base}} \setminus \mathcal{C}_{k}) \cup Q_{k})
~~~

$S_{\mathrm{base}}$ 是对照方案，$\mathcal{C}_{k}$ 是第 $k$ 个候选数据源，$Q_k$ 是用来保持预算可比的等量对照数据。加入实验用候选源替换基线中的 $Q_k$；删除实验用 $Q_k$ 替换当前方案中的 $\mathcal{C}_k$。如果只是把新数据直接追加、或删除后不补数据，就令 $Q_k$ 为空集，同时承认总 token 数发生了变化；这时测到的是“数据源变化 + 训练量变化”的合并效果。正的加入增量表示按当前目标和基线加入它有净收益；正的删除增量表示用 $Q_k$ 替换该源会损失净效用。结果会随模型阶段、配比和目标改变，所以不是数据源永久不变的“价格”。公式描述的是要测量什么；实际增量仍须来自定义好的评估或实验。

---

## 5. 最朴素的方法：数据消融

数据消融是最直接的数据价值评估方法。

做法是：

1. 固定 baseline 数据快照、配比、训练阶段和目标评估切片。
2. 构造加入、删除或降采样某个数据源的对照。若要比较数据源本身，优先固定总训练 token，用等量候选替换基线数据，并固定模型、训练阶段和优化器；若序列长度、packing 或计算量导致训练步数无法同时对齐，记录实际 token、步数和计算差异。
3. 用相同训练配置运行对照，关键决策尽量覆盖多个随机种子，避免把一次训练波动当成数据源效应。
4. 比较验证集损失、目标任务、安全指标和人工评测，并同时查看长尾切片与副作用。

例如，想知道 `code_tests` 是否值得进入上一节的候选池，可以训练两个小模型：一个包含这批代码数据，一个用等量的基线数据替代它。再比较代码基准测试、通用问答、多语言和安全表现。若“包含代码”的版本只是多训练了 760 个 token，结果变好可能只是因为训练量更大；只有预算、步数和其他条件可比，差异才更像是候选数据带来的。

小规模 proxy 是一种低成本代理试验：先用较小的模型或较少的计算筛掉明显不合适的候选，再把少数关键选择送到更接近目标条件的实验中复核。它不是目标模型本身，也不天然保证排序能外推。DataDecide 在 25 种预训练数据配方、多个模型规模和 3 个随机种子上比较小规模决策与 1B 参数目标规模的结果；在论文的特定设置里，约 150M 模型的排序正确预测了约 80% 的配方两两胜负。可预测性随评估任务变化很大，有些任务需要更多试验算力，有些数学任务在该设置下仍难以稳定预测。[DataDecide](https://proceedings.mlr.press/v267/magnusson25a.html) 因此支持“先用小模型缩小候选、再对关键决策复验”的流程，不保证别的模型、训练阶段或产品指标也有同样比例。

企业工程记录也展示了这种“先缩小范围，再做匹配对照”的做法。Snowflake AI Research 回顾 Arctic 的数据配比时，提到其 DoReMi 探索包括 350M 参数模型、训练 300B token 的配置；随后又描述固定网页 token 基线、逐个消融数据集、查看下游指标并人工复核变化的做法。作者还指出，他们的代码数据实验波动较大，几百分点以内的差别按其项目口径视为等效。[Snowflake 工程记录](https://www.snowflake.com/en/blog/engineering/blending-data-for-better-llm-pretraining/) 这是团队对自身模型、候选数据和评测条件的回顾，适合借鉴实验组织方式，不构成其他项目的方差阈值或收益保证。

一项 ASE 2024 的混合方法研究先访谈 13 位有经验的 LLM 从业者，再调查 219 位实践者；受访者自报常用人工抽查、量化指标和小模型沙盒评估。该研究描述的是实践者报告的做法，不是这些做法效果的头对头实验，也受样本和自报误差限制。[What Makes a High-Quality Training Dataset for Large Language Models](https://nzjohng.github.io/publications/papers/ase2024_1.pdf) 这与工程流程的启发一致：分数负责缩小范围，人审负责检查样本是否真的符合目标，小模型实验负责比较整体影响。

优点：

1. 直观。
2. 解释性强。
3. 和最终训练目标一致。

缺点：

1. 成本高。
2. 只能评估少量候选。
3. 小模型结论不一定外推到大模型。
4. 删除一个数据源会改变整体配比，混入其他变量。

在对照条件明确时，源级消融比相似度或梯度分数更接近直接干预证据，但它仍可能受训练随机性、替代数据和预算变化影响。它成本较高，适合用于少量关键数据源和最终决策；一次未控制的删源实验并不会自动证明因果贡献。

---

## 6. 数据源级估值

大模型中比逐条样本更常用的是数据源级估值。

数据源可以是：

1. 某个网站集合。
2. 某类书籍。
3. 某个代码数据池。
4. 某个数学题库。
5. 某个多语言语料。
6. 某个合成数据生成版本。
7. 某批偏好标注数据。

评估方法包括：

1. 对完整数据源做加入、删除或替换的消融对照。
2. 调高或调低数据源被抽中训练的概率，比较配比变化。
3. 比较模型在对应数据源验证集上的损失变化。
4. 下游任务关联分析。
5. 质量分与收益的相关性分析。
6. 训练曲线和梯度信号观察。

数据源级估值适合回答：“这个数据池值不值得继续投入？”

沿用本章的候选清单，若团队要决定 `math_verified` 是否进入下一轮训练，先比较这个完整数据源与等量替代数据，而不是把其中一条数学题的分数当成整个数据源的价值。源级结果适合支持配比、采购和扩充决策；它不能说明数据源中的每条样本都同样有用。

---

## 7. 样本级估值

样本级估值关注单条数据的价值。它更细，但更难。

可能用途包括：

1. 找出有害样本。
2. 找出高价值标注样本。
3. 找出错误标签。
4. 选择主动学习样本。
5. 清理低质量合成数据。
6. 解释某个模型错误。

在大模型预训练中，逐条样本估值通常不可行，因为样本太多、影响太小、训练难以逐条复现。但在监督微调（SFT）、偏好训练、安全数据、领域数据等较小数据池中，样本级估值更有现实意义。

例如，直接偏好优化（DPO）数据里，被选为更好/更差回答的一对标签可能标反；安全数据里某些拒答样本可能导致误拒；领域问答中的专家答案也可能过期。样本级分析可以帮助定位这些问题。

例如，假设 `code_tests` 中有一条代码样本，代码看起来正确，但随附测试无法通过。团队应先检查代码、测试和版本是否匹配，再决定这是坏标签还是值得保留的难例。即使确认该样本有问题，也只能先修复或隔离这条样本；不能仅凭它推出整批代码数据都没价值。

---

## 8. Influence functions：从预测追溯训练点

假设用户报告模型把旧版法律条款当成当前规则。工程师可以先固定模型权重快照（checkpoint），选定这条错误回答和对应的评估损失，再检索相似训练样本或对候选样本计算影响分数。分数的用途是排出“优先检查谁”，不是直接宣判论坛数据造成了错误。

Influence functions 近似回答一个局部问题：如果某个训练样本的权重稍微增加，目标回答的损失（loss）会朝哪个方向变化？常见写法是：

~~~math
I_{\mathrm{up}}(z_{i},z_{*}) = -\nabla_{\theta} L(z_{*};\hat\theta)^\top H_{\hat\theta}^{-1}\nabla_{\theta} L(z_{i};\hat\theta)
~~~

$z_i$ 是待检查的训练样本，$z_*$ 是目标评估样本，$L$ 是模型在样本上的损失，$\hat\theta$ 是当前模型权重快照（checkpoint）的参数，$H$ 表示训练损失在该点附近的曲率矩阵或其近似。负值表示在这套局部近似和符号约定下，增加该训练样本的权重会降低目标损失；它不等于真实重训后的效果。

用二维玩具数值看符号：令训练样本梯度 $g_i=(1,0)^\top$，目标样本梯度 $g_*=(1,2)^\top$，并假设曲率矩阵 $H=\begin{bmatrix}2&0\\0&1\end{bmatrix}$。则 $H^{-1}g_i=(0.5,0)^\top$，代入后得到 $I_{\mathrm{up}}=-[(1,2)\cdot(0.5,0)]=-0.5$。若只把该样本权重增加一个很小的量 $\varepsilon$，目标损失的局部变化约为 $-0.5\varepsilon$。这是方向和局部幅度的演示，不是 0.5 个损失单位的实测下降，更不是准确率提升 50%。

实际排查时至少固定模型权重快照、目标样本或切片、损失口径、参数子集、曲率近似和采样方式；再对高排名样本做人工检查或小规模降权（downweight）对照。该方法的优点是能为错误诊断提供具体候选，不必为每条样本完整重训；代价是曲率相关计算昂贵，结果又受非凸性、优化路径、阻尼和分布变化影响。大模型里通常把它用于小数据池、SFT 或局部诊断，不直接声称已精确计算万亿 token 的贡献。

---

## 9. Shapley value 和 Data Shapley

单独测试数学数据和代码数据，可能看不到它们合起来的额外收益；只按一次加入顺序分账，也会让先加入或后加入的数据显得更有价值。Shapley 的做法是把数据源视作参与者，观察它在不同加入顺序中的边际变化，再对这些变化取平均。

先用三个教学数据源说明交互：数学源带来 0.30 的基础收益，代码源带来 0.22，重复较多的合成模板带来 -0.06；数学和代码同时存在时另有 0.08 的协同。玩具效用写作：

~~~math
U(M,C,T)=0.30M+0.22C-0.06T+0.08MC-0.05T(1-M)
~~~

$M$、$C$、$T$ 分别表示是否选入数学、代码和合成模板源。最后一项模拟一个额外冲突：如果模板先加入而数学源还不在方案里，会多扣 0.05；数学源后来加入时，这项冲突消失。比如模板先加入时 $U(0,0,1)=-0.11$；再加数学后 $U(1,0,1)=0.24$，所以这一步数学源的边际变化为 $0.35$。六种加入顺序的变化如下：

| 加入顺序 | 数学源边际值 | 代码源边际值 | 合成模板边际值 |
| --- | ---: | ---: | ---: |
| 数学 → 代码 → 合成 | 0.30 | 0.30 | -0.06 |
| 数学 → 合成 → 代码 | 0.30 | 0.30 | -0.06 |
| 代码 → 数学 → 合成 | 0.38 | 0.22 | -0.06 |
| 代码 → 合成 → 数学 | 0.43 | 0.22 | -0.11 |
| 合成 → 数学 → 代码 | 0.35 | 0.30 | -0.11 |
| 合成 → 代码 → 数学 | 0.43 | 0.22 | -0.11 |
| 六种顺序取平均 | 0.365 | 0.260 | -0.085 |

数学源有时不仅带来自己的基础收益，还会分到它与代码协同的部分；在模板之后加入时，也会消除一部分冲突。三项平均边际值相加为 $0.365+0.260-0.085=0.540$，等于三个数据源一起时的效用 $0.30+0.22-0.06+0.08=0.540$。这说明 Shapley 能把交互分摊给参与者，但分摊结果取决于定义的效用和参与者集合。

对一般数据集合，Data Shapley 把这个“遍历不同加入顺序并取平均”的想法写成：

~~~math
\phi_{i} = \sum_{S\subseteq\mathcal{D}\setminus\{z_{i}\}} \frac{|S|!(n-|S|-1)!}{n!}\left[U(S\cup\{z_{i}\})-U(S)\right]
~~~

$z_i$ 是被估值的样本，$S$ 遍历不含它的数据子集，$n$ 是候选样本总数；前面的系数按子集大小为不同加入位置加权。精确计算要处理指数级数量的子集，大模型通常只能在小池上做近似，或把参与者扩大为数据源、簇或任务池。它能表达交互，不能给数据一个脱离目标的固定价值。

---

## 10. 近似方法：从精确估值到可用信号

工程上常见近似可以按它们回答的问题分成三类：

| 方法族 | 主要回答 | 可以支持什么 | 单独不能证明什么 |
| --- | --- | --- | --- |
| 相似样本检索（向量表示）、预测损失、训练动态 | 哪些候选与目标或模型困难样本相近？ | 生成待审候选、分层和补充标注 | 候选造成了行为、可合法使用或对其他任务有净收益 |
| 影响函数、梯度相似、TRAK 等归因方法 | 某个训练点对当前目标输出或损失有何局部影响线索？ | 在固定模型、目标和近似下排序诊断样本 | 对完整预训练轨迹的精确因果贡献 |
| Shapley、子集消融、数据选择器 | 一组候选在特定效用、预算和对照下是否值得保留？ | 比较指定数据池与目标下的资源动作 | 脱离效用、模型阶段和评估集的通用“数据价格” |

小模型代理试验、随机子集、分桶评估、大模型辅助评分和人工抽审可以补充这些路线，但应分别报告采样误差、标注噪声、目标依赖和人工成本。多个弱信号可以用来缩小搜索范围，却不能通过简单投票变成因果证明。

梯度是损失对模型参数变化的方向提示；梯度相似度是其中一种筛选线索。固定模型权重快照、目标任务和参与计算的参数后，分别比较候选数据梯度 $g_i$ 与目标梯度 $g_T$ 的方向：

~~~math
A_{i} = \frac{\langle g_{i},g_{T}\rangle}{\|g_{i}\|_{2}\,\|g_{T}\|_{2}}
~~~

$A_i$ 越高，只表示两边的梯度方向越接近。零梯度的范数为零，这个比值未定义；应标为无法计算，不能把它伪装成零分或一分。即使分数很高，也只说明值得先检查。例如教学 demo 中 `benchmark_leak` 的相似度很高，但它与评估题重合，仍必须先被硬门禁阻断。

要把多个便宜信号合成一个排序，可以构造 proxy 分数。下面的系数和数据仍是教学设定，不是通用权重：

~~~math
V_{i}^{\mathrm{proxy}} = \sum_{m=1}^{M} w_{m}\Delta M_{i,m} + 0.08q_{i} + 0.05h_{i} + 0.05A_{i} - 0.12r_{i} - 0.04k_{i}
~~~

$\Delta M_{i,m}$ 是候选在各目标任务上的预估变化；$q_i$、$h_i$、$A_i$、$r_i$ 和 $k_i$ 分别代表质量、覆盖、梯度相似、风险和归一化成本。用 `math_verified` 演示：四个目标权重为数学 0.35、代码 0.25、安全 0.20、通用 0.20；指标变化为 0.080、0.010、0.000、0.015，加权后是 $0.0335$。教学梯度的点积为 $0.758$，两侧范数约为 $0.8768$ 和 $0.9179$，所以相似度约为 $0.942$。再代入质量 $0.92$、覆盖 $0.78$、风险 $0.03$、成本 $0.22$，proxy 值为 $0.1808$；除以 900 个有效 token 后，约为每千 token $0.2009$ 个教学效用单位。

这个手算只解释排序分数怎样组合。它没有让梯度相似变成因果证据，也没有把分数变成数据价格；硬性授权、隐私和污染门禁仍要在排序之前执行。若团队不愿把目标压成一个总分，应保留各目标的指标向量和风险记录，按约束筛选。

---

## 11. 数据选择

数据估值最终要服务数据选择。

数据选择的目标包括：

1. 在固定训练 token 预算下选择更适合目标的数据。
2. 删除低质量或负贡献数据。
3. 上采样目标能力相关数据。
4. 降低重复和污染。
5. 控制安全和隐私风险。
6. 平衡通用能力和专项能力。

常见数据选择策略：

1. 质量分阈值。
2. 来源信誉。
3. 把样本转成向量表示，再按它与目标任务的相似程度筛选。
4. 多样性采样。
5. 难例优先。
6. 按模型预测损失较低或处在中间区间筛选。
7. 人工审核优先级。
8. 小模型收益验证。

注意，数据选择不是只选“最像评测集”的数据。那样容易围绕评测题型和模板过度筛选，损害泛化和多样性。

可以把预算选择写成一个受约束的问题：在预算内挑出总效用较高、风险不过线、各目标回退不超过项目容忍度的数据组合。

~~~math
\begin{aligned}
\max_{\mathbf{s}\in\{0,1\}^{n}}\quad & U(\{z_{i}\mid s_{i}=1\}) \\
\text{subject to}\quad & \sum_{i=1}^{n}s_{i} b_{i}\leq B \\
& R(\{z_{i}\mid s_{i}=1\})\leq\tau_{R} \\
& \Delta M_{m}\geq-\epsilon_{m}\quad \forall m
\end{aligned}
~~~

$s_i$ 表示是否选入第 $i$ 个候选，$b_i$ 是 token、标注或训练成本，$B$ 是总预算，$\tau_R$ 是风险上限，$\epsilon_m$ 是第 $m$ 项指标允许的最大回退量。实际使用时先剔除未通过授权、隐私或评估污染硬门禁的候选，再比较剩余组合；硬门禁不能靠提高效用分抵消。若没有组合通过约束，可以暂不选数据并补充候选，不必为了用完预算而强行填满。

---

## 12. 主动学习和标注优先级

主动学习关注：在标注预算有限时，哪些样本最值得标注？

在大模型数据工程中，主动学习常用于：

1. SFT 数据标注。
2. 偏好数据标注。
3. 安全边界样本标注。
4. 专业领域专家标注。
5. 多模态 caption 或 QA 标注。

常见选择信号包括：

1. 模型不确定性高。
2. 多个模型分歧大。
3. 用户频率高。
4. 风险等级高。
5. 目标能力薄弱。
6. 代表性强。
7. 与已有数据差异大。

主动学习的核心不是找最难样本，而是在价值、覆盖、风险和标注成本之间做权衡。

例如，安全团队本轮只能标注 100 条样本，可以先从高风险且模型判断不稳定的请求中抽一批，再混入随机样本检查筛选器是否漏掉常见但容易的情况。若只选模型最不确定的 100 条，可能得到大量互相重复的边界问题，却错过了用户最常遇到的风险类型。最后仍要记录标注规则、来源切片和未覆盖范围。

---

## 13. 负价值数据

不是所有数据都有正贡献。有些数据会伤害模型。

负价值数据包括：

1. 错误标注。
2. 低质量合成数据。
3. 重复模板。
4. 过时专业知识。
5. 含隐私或敏感信息的数据。
6. benchmark 泄漏数据。
7. 不安全或不合规回答。
8. 与目标产品风格冲突的数据。
9. 引导模型过度拒答的数据。

数据估值的一个重要用途就是发现负价值数据。删掉坏数据有时比增加好数据更有效。

---

## 14. Attribution 在错误分析中的用途

当模型出现错误时，data attribution 可以帮助定位原因。

例如：

1. 模型输出错误医学知识，追溯到过时网页或低质量论坛。
2. 模型在某语言上表现差，发现低资源语言数据被质量过滤误删。
3. 模型安全误拒，发现某类安全数据过度保守。
4. 模型代码生成过时 API，发现训练数据中旧版本文档占比过高。
5. 模型在某 benchmark 异常高，发现训练集中存在题目泄漏。

这里的 attribution 不一定是精确数学归因，更多是证据链：相似训练样本、数据源统计、版本变更、消融实验和人工审计共同支持结论。

---

## 15. 数据估值和 Data Mixture 的关系

数据估值最终会影响数据混合（data mixture）：不同数据源各自占多少训练 token、以多大概率被抽中。

如果某个数据源对目标任务收益高，可以提高它被抽中的概率或扩充数据量。如果某个数据源对安全有副作用，可以隔离或降低权重。如果某个合成数据版本提升基准测试分数但降低人工评审质量，需要重新生成或调低比例。

但估值不能只看单项指标。

例如：

1. 代码数据提升 HumanEval，但可能影响自然语言风格。
2. 安全数据降低漏拒，但可能增加误拒。
3. 多语言数据提升目标语言，但可能占用英语和代码数据的训练 token 预算。
4. 合成数据提升格式遵循，但可能造成模板化。

所以数据估值要输出多维价值向量，而不是单一分数。

---

## 16. 数据估值的工程指标

一个数据源的工程价值可以从多个维度衡量：

1. 目标能力收益。
2. 通用能力副作用。
3. 安全风险。
4. 隐私风险。
5. 版权和授权成本。
6. 清洗成本。
7. 标注成本。
8. 去重后有效 token 数。
9. 多样性贡献。
10. 时效性。
11. 可追溯性。
12. 对产品场景的覆盖度。

真实项目不能只看某个 benchmark 是否涨分；还要看收益、成本、风险和数据能否持续治理。

比较大小不同的数据源时，可以把净增益除以通过前处理、能实际用于训练的 token 数：

~~~math
V_{k}^{\mathrm{unit}} = \frac{\Delta_{k}^{\mathrm{add}}}{T_{k}^{\mathrm{effective}}}
~~~

$T_k^{\mathrm{effective}}$ 是第 $k$ 个源的有效 token 数。这个单位值方便比较“每个 token 换来多少目标效用”，但不能单独决定保留谁：它不消除数据源之间的协同，也不代表真实采购价格；若有效 token 数为零，单位值应记为未定义。

教学 demo 中，`math_verified` 的总 proxy 值为 0.1808，每千 token 约 0.2009；`code_tests` 的总值为 0.1599，但每千 token 约 0.2104。数学数据的总增益较高，代码数据的单位效率较高。预算、任务覆盖和两类数据的协同关系不同，团队可能作出不同选择；面试讨论时应先说明当前优化的是总收益还是单位预算效率，再解释覆盖和回退约束。

---

## 17. 大模型中的 practical attribution

在大模型里，一条更实用的错误排查流程可以是：

1. 把问题样本转成向量表示并检索相似训练样本，找到可能相关的数据源。
2. 检查数据版本和来源统计。
3. 分析相关数据源在训练前后的配比变化。
4. 做小规模 ablation 或 downweight 实验。
5. 观察目标评估集和人工样例变化。
6. 对可疑数据做人审。
7. 将结论转成清洗规则、配比调整或标注任务。

这比追求单条样本的精确因果归因更现实。

近期研究展示了不同的规模化路线，但实验单位并不相同：

| 方法 | 主要机制与作者实验 | 结果的适用边界 |
| --- | --- | --- |
| [TRAK](https://proceedings.mlr.press/v202/park23c.html) | 随机投影后的 after-kernel 归因；作者在图像分类、CLIP、BERT 和 mT5 等设置中比较可扩展性。 | 支持在指定可微模型和任务中计算预测归因，不是完整训练轨迹的因果分解。 |
| [DataInf](https://arxiv.org/abs/2310.00902v3) 与 [LoGra](https://arxiv.org/abs/2405.13954v1) | DataInf 研究 LoRA 微调模型的 influence 近似，实验包含 Llama-2-13B-chat；LoGra 对梯度作投影，在 Llama-3-8B-Instruct 与 1B-token 数据实验中，相对 EK-FAC influence 基线报告最高 6,500 倍吞吐和 5 倍显存下降，其中吞吐结果使用固定批量并重叠磁盘读取与计算；对应设置还需存储 3.5 TB 投影梯度。 | DataInf 面向受限可训练参数的影响估计；LoGra 数字绑定其实现、EK-FAC 基线、模型和数据设置，存储开销是这项吞吐/显存权衡的一部分；二者都不是对任意全量预训练的同等保证。 |
| [Mechanistic Data Attribution](https://proceedings.mlr.press/v306/chen26cv.html) | 将 influence 线索用于 Pythia 系列的可解释单元来源追踪；作者报告针对高影响样本做定向增删会改变特定 interpretable heads，随机干预未见同样效果。 | 这是特定模型家族、机制单元和干预设置的因果证据，不等同于数据源对总体能力的通用估值。 |
| [PreSelect](https://proceedings.mlr.press/v267/shum25a.html) | 用 fastText scorer 选择预训练数据；作者在 1B/3B 模型实验中报告，30B 选择 token 可超过其 300B vanilla 对照。 | 作者的筛选动机依赖文本领域与目标任务对齐；结果不等于逐条训练数据归因或可普遍缩小十倍预算。 |
| [BLISS](https://proceedings.mlr.press/v306/hao26b.html) | 不依赖外部预训练 oracle，以小型 proxy 多步更新训练双层 score model，尝试建模训练过程中数据偏好变化；作者在选定 C4 子集和多种小模型设置中报告结果。 | 1B 配置下报告的 1.7 倍达到同等表现速度绑定论文基线、数据子集和评价任务，不外推为通用预训练收益。 |
| [OPUS](https://proceedings.mlr.press/v306/wang26gc.html) | 在优化器诱导的更新空间估计候选效用，用于逐步预训练选择；作者报告额外计算开销为 4.7%，并在论文设置中的从头预训练与 mid-training 阶段比较基线。 | 开销与收益绑定论文模型、语料、优化器和实验协议；不证明所有训练栈都能获得相同收益。 |
| [Convex Dataset Valuation for Post-Training](https://proceedings.mlr.press/v306/zeng26k.html) | 在梯度空间用 kernel mean matching 联合考虑目标任务对齐与候选数据冗余，处理预算受限的后训练数据集选择。 | 面向论文中的后训练设置与预算问题；不能替代许可、隐私和独立安全门禁，也不代表所有预训练配比问题。 |
| [RISE](https://arxiv.org/abs/2604.16197v2)（arXiv v2，2026-07-19） | 在输出层 readout 构造 lexical residual 与 semantic projected-error 两类 sketch，分别支持回溯归因和 zero-shot 前瞻估值；作者在 Pythia（14M–6.9B）和 OLMo（1B–32B）的三类任务中评估，并在 Pythia-1B 的索引对照中报告相对 RapidIn 最高 112 倍压缩；在 OLMo-3-32B 上，RapidIn 与 ZO-Inf 基线因内存限制无法运行。 | 这是 arXiv 预印本及其公开模型、任务和硬件设置下的结果；读出层梯度集中假设和 sketch 排名稳定性仍需在目标模型上核验，不能替代目标训练干预。 |

这些结果的模型、训练阶段、数据量、选择比例和评估协议不同，不能把其倍数排成统一排行榜。它们共同支持的是：可以降低候选筛选或归因近似的成本；最终资源决策仍要回到固定预算下的目标任务实验、风险门禁和切片评估。

---

## 18. 机制与边界：数据价值是目标依赖的边际贡献

从机制上看，数据价值不是数据本身的固定属性，而是目标依赖的边际贡献。

同一条数据在不同情况下价值不同：

1. 在缺少数学数据时，一条高质量数学题很有价值。
2. 在数学数据已经过量时，它的边际价值下降。
3. 对通用助手有价值的数据，对法律模型未必有价值。
4. 对小模型有价值的数据，对大模型可能只是重复。
5. 对训练有价值的数据，对评估可信度可能有污染风险。

因此，讨论数据价值必须同时说明：目标模型、训练阶段、评估指标、已有数据分布和风险约束。

---

## 19. 一个可落地的数据归因和估值方案

把本章流程放进一个实际项目，可以按以下顺序交付：

1. **写决策问题。** 例如“固定预算下，中文领域数据是否改善目标用户问答，同时不让安全和通用任务明显回退？”把模型阶段、评估切片和容忍范围一起写清。
2. **冻结候选清单。** 对每个源记录来源、语言/领域、质量与去重信息、授权、隐私、污染、有效 token 数、时间和数据版本。
3. **先运行硬门禁。** 将未授权、含不可处理敏感信息或污染评估集的候选隔离；不要等打完分再处理。
4. **用便宜信号排查。** 结合近邻、质量、loss、梯度或人工抽样，缩小需要训练验证的候选范围，并保留信号配置和抽样规则。
5. **做可比的小实验。** 先定比较口径：判断数据源本身时，用等量数据替换并对齐训练阶段、优化器和评估集；如果问题是“额外训练预算是否有帮助”，就把增加的 token 和算力明确写成实验变量。尽量使用多个随机种子，无法固定的条件要列出，不能悄悄算成数据收益。
6. **查看完整结果。** 同时看目标任务、通用能力、安全、长尾覆盖、人工样本和运行成本；结果接近噪声范围时，先报告“不确定”并追加复验。
7. **作出可回放的动作。** 选择保留、扩充、上采样、降权、隔离、重洗或删除，并写明依据、数据版本、实验配置、风险和复查条件。

面试中，工程师应能讲清第 1 步如何定义目标，第 5 步如何保持比较公平，以及第 6、7 步如何处理副作用和不确定性。只报一个“数据价值分”不足以支撑采购、配比或删除决定。

### 19.1 最小可执行数据归因与估值 demo

**代码状态：静态审阅，未运行（2026-11-03；标准库代码；本轮未确认 Python 运行环境版本）。**

将代码保存为 `data_valuation_demo.py`，运行 `python3 data_valuation_demo.py`。

下面的 demo 不依赖外部库，也不读写文件。输入是七个合成数据源，输出包含目标任务梯度相似度、源级 proxy 价值、每千有效 token 的单位值、硬门禁与软复核分流、固定预算下的精确小规模组合选择，以及三参与者的 Shapley 估值。硬性阻断、软复核和负向效用分开记录；空梯度或零 token 的单位值记为 `None`。

它演示的是小型合成池上的决策口径，不是真实 influence function、生产级 Shapley、完整小模型训练或大规模数据选择系统。示例用枚举得到该 toy pool 中满足预算和各目标不回退超过 0.01 的最高 proxy 总值；这不代表该启发式分数是模型的真实效用，也不代表大规模选择的全局最优。真实系统还需受控训练、独立评估、人工审计和合规系统。

~~~python
from itertools import combinations, permutations
from math import isfinite, sqrt


weights = {"math": 0.35, "code": 0.25, "safety": 0.20, "general": 0.20}
target_grad = [0.70, 0.55, 0.20, 0.10]
sources = [
    {"id": "math_verified", "tokens": 900, "quality": 0.92, "coverage": 0.78, "risk": 0.03, "cost": 0.22, "license_ok": True, "privacy": False, "contam": False, "grad": [0.82, 0.28, 0.12, 0.06], "delta": {"math": 0.080, "code": 0.010, "safety": 0.000, "general": 0.015}},
    {"id": "code_tests", "tokens": 760, "quality": 0.88, "coverage": 0.71, "risk": 0.04, "cost": 0.18, "license_ok": True, "privacy": False, "contam": False, "grad": [0.34, 0.86, 0.10, 0.04], "delta": {"math": 0.010, "code": 0.070, "safety": 0.000, "general": 0.010}},
    {"id": "safety_boundary", "tokens": 640, "quality": 0.84, "coverage": 0.66, "risk": 0.05, "cost": 0.15, "license_ok": True, "privacy": False, "contam": False, "grad": [0.18, 0.12, 0.88, 0.18], "delta": {"math": -0.005, "code": 0.000, "safety": 0.060, "general": -0.005}},
    {"id": "zh_domain", "tokens": 820, "quality": 0.80, "coverage": 0.73, "risk": 0.06, "cost": 0.12, "license_ok": True, "privacy": False, "contam": False, "grad": [0.40, 0.20, 0.15, 0.80], "delta": {"math": 0.000, "code": 0.000, "safety": 0.005, "general": 0.050}},
    {"id": "synthetic_template", "tokens": 700, "quality": 0.50, "coverage": 0.42, "risk": 0.22, "cost": 0.05, "license_ok": True, "privacy": False, "contam": False, "grad": [0.20, 0.18, 0.10, 0.15], "delta": {"math": 0.020, "code": 0.010, "safety": -0.020, "general": -0.030}},
    {"id": "old_legal_forum", "tokens": 680, "quality": 0.46, "coverage": 0.35, "risk": 0.36, "cost": 0.08, "license_ok": True, "privacy": False, "contam": False, "grad": [0.08, 0.04, 0.20, 0.34], "delta": {"math": 0.000, "code": 0.000, "safety": -0.300, "general": -0.200}},
    {"id": "benchmark_leak", "tokens": 520, "quality": 0.90, "coverage": 0.40, "risk": 0.70, "cost": 0.04, "license_ok": True, "privacy": False, "contam": True, "grad": [0.75, 0.25, 0.05, 0.05], "delta": {"math": 0.090, "code": 0.000, "safety": 0.000, "general": 0.000}},
]

assert set(weights) == {"math", "code", "safety", "general"}
assert abs(sum(weights.values()) - 1.0) < 1e-12
assert all(isfinite(value) and 0.0 <= value <= 1.0 for value in weights.values())
assert len(target_grad) == 4 and all(isfinite(value) for value in target_grad)
assert len({source["id"] for source in sources}) == len(sources)
for source in sources:
    assert type(source["tokens"]) is int and source["tokens"] > 0
    assert all(type(source[key]) is bool for key in ("license_ok", "privacy", "contam"))
    assert all(isfinite(source[key]) and 0.0 <= source[key] <= 1.0 for key in ("quality", "coverage", "risk", "cost"))
    assert set(source["delta"]) == set(weights)
    assert all(isfinite(value) and -1.0 <= value <= 1.0 for value in source["delta"].values())
    assert len(source["grad"]) == len(target_grad) and all(isfinite(value) for value in source["grad"])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return sqrt(dot(a, a))


def cosine(a, b):
    denominator = norm(a) * norm(b)
    return dot(a, b) / denominator if denominator else None


def hard_block_reasons(source):
    reasons = []
    if not source["license_ok"]:
        reasons.append("license_or_source")
    if source["privacy"]:
        reasons.append("privacy_or_sensitive")
    if source["contam"]:
        reasons.append("eval_contamination")
    return reasons


def review_reasons(source):
    reasons = []
    if source["risk"] > 0.30:
        reasons.append("high_risk")
    if source["quality"] < 0.48:
        reasons.append("low_quality")
    return reasons


def weighted_delta(source):
    return sum(weights[key] * source["delta"][key] for key in weights)


def source_value(source):
    if hard_block_reasons(source):
        return None
    grad_sim = cosine(source["grad"], target_grad)
    if grad_sim is None:
        return None
    return (
        weighted_delta(source)
        + 0.08 * source["quality"]
        + 0.05 * source["coverage"]
        + 0.05 * grad_sim
        - 0.12 * source["risk"]
        - 0.04 * source["cost"]
    )


def value_per_token(value, tokens):
    return value / tokens if value is not None and tokens > 0 else None


rows = []
for source in sources:
    value = source_value(source)
    grad_sim = cosine(source["grad"], target_grad)
    rows.append({
        "id": source["id"],
        "value": value,
        "grad_sim": grad_sim,
        "blocked": hard_block_reasons(source),
        "review": review_reasons(source),
    })
row_by_id = {row["id"]: row for row in rows}
source_by_id = {source["id"]: source for source in sources}
ranked = sorted(rows, key=lambda row: row["value"] if row["value"] is not None else float("-inf"), reverse=True)
negative_sources = [row["id"] for row in ranked if row["value"] is not None and row["value"] < 0]
blocked_sources = [(row["id"], row["blocked"]) for row in rows if row["blocked"]]
review_sources = [(row["id"], row["review"]) for row in rows if row["review"] and not row["blocked"]]
unit_values = {
    source["id"]: None if value_per_token(row_by_id[source["id"]]["value"], source["tokens"]) is None
    else round(value_per_token(row_by_id[source["id"]]["value"], source["tokens"]) * 1000, 4)
    for source in sources for row in [row_by_id[source["id"]]]
}

budget = 3200
metric_floor = {key: -0.01 for key in weights}


def metric_delta(subset):
    return {
        key: sum(source["delta"][key] for source in subset)
        for key in weights
    }


def choose_subset(candidates, token_budget):
    best_ids, best_tokens, best_value = [], 0, 0.0
    best_key = (0.0, 0, ())
    for size in range(len(candidates) + 1):
        for subset in combinations(candidates, size):
            used = sum(source["tokens"] for source in subset)
            if used > token_budget:
                continue
            deltas = metric_delta(subset)
            if any(deltas[key] < metric_floor[key] for key in weights):
                continue
            total = sum(row_by_id[source["id"]]["value"] for source in subset)
            ids = tuple(source["id"] for source in subset)
            candidate_key = (round(total, 12), -used, ids)
            if candidate_key > best_key:
                best_key = candidate_key
                best_ids, best_tokens, best_value = list(ids), used, total
    selected_sources = [source_by_id[source_id] for source_id in best_ids]
    return {
        "ids": best_ids,
        "tokens": best_tokens,
        "value": best_value,
        "metric_delta": metric_delta(selected_sources),
    }


eligible = [
    source for source in sources
    if row_by_id[source["id"]]["value"] is not None
    and row_by_id[source["id"]]["value"] > 0
    and not row_by_id[source["id"]]["review"]
]
selection = choose_subset(eligible, budget)

players = ["math_verified", "code_tests", "synthetic_template"]
base_gain = {"math_verified": 0.30, "code_tests": 0.22, "synthetic_template": -0.06}


def utility(subset):
    subset = set(subset)
    score = sum(base_gain[player] for player in subset)
    if {"math_verified", "code_tests"}.issubset(subset):
        score += 0.08
    if "synthetic_template" in subset and "math_verified" not in subset:
        score -= 0.05
    return score


shapley = {player: 0.0 for player in players}
orders = list(permutations(players))
for order in orders:
    prefix = []
    for player in order:
        shapley[player] += utility(prefix + [player]) - utility(prefix)
        prefix.append(player)
shapley = {key: round(value / len(orders), 4) for key, value in shapley.items()}

selected_set = set(selection["ids"])
selected_delta = selection["metric_delta"]
checks = {
    "hard_blocks_not_selected": not (selected_set & {source_id for source_id, _ in blocked_sources}),
    "review_sources_not_auto_selected": not (selected_set & {source_id for source_id, _ in review_sources}),
    "negative_sources_exposed": bool(negative_sources),
    "budget_respected": selection["tokens"] <= budget,
    "task_floors_met": all(selected_delta[key] >= metric_floor[key] for key in weights),
    "interaction_visible": shapley["math_verified"] > 0.30 and shapley["code_tests"] > 0.20,
    "empty_pool_returns_empty": choose_subset([], budget)["ids"] == [],
    "zero_gradient_is_undefined": cosine([0.0] * len(target_grad), target_grad) is None,
    "zero_token_unit_value_is_undefined": value_per_token(0.5, 0) is None,
}
report = {
    "ranked_sources": [(row["id"], None if row["value"] is None else round(row["value"], 4)) for row in ranked],
    "value_per_1k_tokens": unit_values,
    "top_attribution": [
        (row["id"], round(row["grad_sim"], 3))
        for row in sorted((row for row in rows if row["grad_sim"] is not None), key=lambda row: row["grad_sim"], reverse=True)[:3]
    ],
    "selected_under_budget": selection["ids"],
    "used_tokens": selection["tokens"],
    "selected_metric_delta": {key: round(value, 3) for key, value in selected_delta.items()},
    "selected_value": round(selection["value"], 4),
    "negative_sources": negative_sources,
    "review_sources": review_sources,
    "blocked_sources": blocked_sources,
    "shapley_demo": shapley,
    "checks": checks,
}
report["signals"] = {
    "top_source_by_absolute_value": ranked[0]["id"],
    "top_source_per_1k_tokens": max(unit_values, key=lambda key: unit_values[key] if unit_values[key] is not None else float("-inf")),
    "selected_value": report["selected_value"],
    "negative_sources": negative_sources,
}
report["actions"] = [
    "exclude_hard_blocked_sources",
    "review_soft_hold_and_negative_sources",
    "run_source_level_ablation",
]
report["decision"] = "continue_to_source_ablation" if all(checks.values()) else "hold_for_valuation_review"

for key, value in report.items():
    print(f"{key}=", value)

license_probe = dict(sources[0], id="license_probe", license_ok=False)
privacy_probe = dict(sources[0], id="privacy_probe", privacy=True)
zero_gradient_probe = dict(sources[0], id="zero_gradient_probe", grad=[0.0] * len(target_grad))
assert report["selected_under_budget"] == ["math_verified", "code_tests", "safety_boundary", "zh_domain"]
assert report["used_tokens"] == 3120
assert report["selected_metric_delta"] == {"math": 0.085, "code": 0.08, "safety": 0.065, "general": 0.07}
assert report["selected_value"] == 0.5897
assert report["negative_sources"] == ["old_legal_forum"]
assert report["review_sources"] == [("old_legal_forum", ["high_risk", "low_quality"])]
assert report["blocked_sources"] == [("benchmark_leak", ["eval_contamination"])]
assert report["value_per_1k_tokens"]["math_verified"] == 0.2009
assert report["value_per_1k_tokens"]["code_tests"] == 0.2104
assert report["shapley_demo"] == {"math_verified": 0.365, "code_tests": 0.26, "synthetic_template": -0.085}
assert all(checks.values())
assert report["decision"] == "continue_to_source_ablation"
assert source_value(license_probe) is None
assert source_value(privacy_probe) is None
assert source_value(zero_gradient_probe) is None
assert value_per_token(0.5, 0) is None
assert choose_subset([], budget)["ids"] == []
~~~

固定合成输入下的静态预期（以下数值由代码逻辑和输入逐项手算，未运行代码）：

~~~text
ranked_sources= [('math_verified', 0.1808), ('code_tests', 0.1599), ('zh_domain', 0.1288), ('safety_boundary', 0.1202), ('synthetic_template', 0.0782), ('old_legal_forum', -0.0716), ('benchmark_leak', None)]
value_per_1k_tokens= {'math_verified': 0.2009, 'code_tests': 0.2104, 'safety_boundary': 0.1878, 'zh_domain': 0.1571, 'synthetic_template': 0.1117, 'old_legal_forum': -0.1053, 'benchmark_leak': None}
top_attribution= [('math_verified', 0.942), ('benchmark_leak', 0.93), ('synthetic_template', 0.922)]
selected_under_budget= ['math_verified', 'code_tests', 'safety_boundary', 'zh_domain']
used_tokens= 3120
selected_metric_delta= {'math': 0.085, 'code': 0.08, 'safety': 0.065, 'general': 0.07}
selected_value= 0.5897
negative_sources= ['old_legal_forum']
review_sources= [('old_legal_forum', ['high_risk', 'low_quality'])]
blocked_sources= [('benchmark_leak', ['eval_contamination'])]
shapley_demo= {'math_verified': 0.365, 'code_tests': 0.26, 'synthetic_template': -0.085}
checks= {'hard_blocks_not_selected': True, 'review_sources_not_auto_selected': True, 'negative_sources_exposed': True, 'budget_respected': True, 'task_floors_met': True, 'interaction_visible': True, 'empty_pool_returns_empty': True, 'zero_gradient_is_undefined': True, 'zero_token_unit_value_is_undefined': True}
signals= {'top_source_by_absolute_value': 'math_verified', 'top_source_per_1k_tokens': 'code_tests', 'selected_value': 0.5897, 'negative_sources': ['old_legal_forum']}
actions= ['exclude_hard_blocked_sources', 'review_soft_hold_and_negative_sources', 'run_source_level_ablation']
decision= continue_to_source_ablation
~~~

这个 demo 的重点是：高 attribution 相似度不等于可训练价值。`benchmark_leak` 和目标梯度很相似，但因为评测污染必须被阻断；`old_legal_forum` 虽然有一点覆盖度，但质量低、风险高且带来负向指标，应进入重洗或降权候选。

---

## 20. 决策边界：归因证据如何支持数据决策

归因和估值都在回答“数据与结果之间有什么关系”，但它们的证据责任不同。attribution 更接近解释一个错误或能力变化的来源，valuation 更接近比较候选数据对资源分配的净效用。前者找到相关训练点，不等于证明它们造成了结果；后者得到高分，也不等于数据可以购买、训练或再分发。

### 20.1 相关性、归因和因果性要分层

相似检索、关键词命中和梯度相似只能说明候选数据与目标任务接近。它们适合生成待审列表，不能单独说明“这条数据导致了模型回答”。更强的证据来自源级消融、配比对照、不同随机种子复现和独立任务评估；最强的工程证据通常仍然是受控重训或可回放的训练实验。

可以把证据强度分成三层：候选线索、干预关联和重复干预。候选线索用于缩小范围，干预关联用于比较加入/删除后的行为变化，重复干预用于判断结果是否稳定。报告时应明确当前结论停在哪一层，而不是把三个层级写成同一个 attribution score。

### 20.2 Influence functions：局部解释，不是大模型真相

Influence functions 的价值在于提供一个局部敏感性问题：训练点权重略微变化时，某个测试样本的损失可能如何变化。它能帮助发现错误标注、相似训练样本和异常数据簇，尤其适合小模型、SFT 和局部错误诊断。

它的边界同样重要。Hessian 逆的近似、训练路径、参数非凸性、优化器状态和分布变化都会影响结果。若模型已经经过多个阶段训练，某个预训练样本的局部 influence 不能直接解释后训练行为。使用时应保存模型 checkpoint、目标样本、梯度层、近似方法和随机种子，并用实际 downweight 或小规模删除实验复核高排名候选。

### 20.3 Shapley：处理交互，但代价和目标依赖仍在

Shapley 思想把数据看作参与者，观察它在不同子集中的平均边际贡献，因此比一次消融更能表达互补和替代关系。数学数据和代码数据一起出现时可能产生协同，重复网页和相似模板则可能相互稀释；单独看每个源的平均收益会漏掉这些关系。

但 Shapley 的价值依赖效用定义。如果效用只看一个基准测试，污染数据可能得到很高的价值；如果效用还包含安全、成本、版权和多样性，排序就会改变。近似算法还会引入采样误差，因此应报告子集数量、估计方差、目标评估集和是否使用污染隔离。

### 20.4 小模型 proxy 和真实训练如何衔接

小模型代理试验的作用是便宜地筛选候选，而不是提前宣判最终结果。它适合比较明显低质源、语言覆盖和粗粒度配比，不能保证同一排序会在更大模型、更多训练步或不同分词器上保持不变。

一个稳妥的流程是：先用小模型和离线特征筛出少量候选，再在匹配训练阶段的中型模型上做源级 ablation，最后把关键决策放入目标模型的有限预算实验。每一层都要保留未选的对照组，否则只能看到被优化过的路径，看不到筛选偏差。

### 20.5 负价值数据与风险阻断不是同一件事

较低的效用可能表示数据没有帮助，负效用可能表示它损害了目标指标；污染、未授权和敏感数据则可能即使效用很高也必须阻断。教学 demo 中 `benchmark_leak` 与目标梯度相似，却不能进入训练；这说明价值排序必须在授权、隐私和评测完整性门禁之后解释。

还要区分负价值和暂时低边际价值。一个数学源在数学数据稀缺时可能很有用，过量后边际收益下降；一个低资源语言源在总体 loss 上不显眼，却可能对该语言的用户任务不可替代。删除动作必须查看分桶结果、长尾覆盖和替代来源，而不是只看平均分。

### 20.6 主动学习：标注预算应该购买信息

主动学习的目标不是把最难样本全部交给标注者，而是在价值、代表性、风险和标注成本之间选择下一批信息。高不确定性样本可能是边界案例，也可能只是噪声；高模型分歧样本可能暴露 rubric 缺陷，也可能来自输入本身不可判定。

标注优先级可以写成一个待排序对象：

~~~math
\mathbf{p}_{i} = (u_{i},d_{i},g_{i},r_{i},c_{i})
~~~

其中 $u_{i}$ 是模型不确定性，$d_{i}$ 是模型或标注者分歧，$g_{i}$ 是目标能力覆盖缺口，$r_{i}$ 是风险等级，$c_{i}$ 是预计标注成本。它是一个多维待审向量，不存在脱离任务的自然总排序；实际决策应先分桶，再由风险策略和标注预算决定复核顺序。安全、医学、法律和隐私样本需要更高的专家门槛；普通风格样本可以使用更便宜的标注策略。

### 20.7 什么时候可以把估值用于资源分配

当目标指标和分母固定、数据版本可回放、污染和授权状态明确、候选排序在独立切片上相对稳定，并且至少有一轮小规模干预实验时，估值才适合支持采购、扩充或降权。若只有一个评测基准、一个随机种子和一个相似度分数，应把结论限定为“待验证候选”。

资源动作还要有反事实对照。例如决定采购某源时，至少比较同等 token 预算下的替代源；决定删掉某源时，观察数据量减少、配比变化和训练步数不变分别造成什么影响。否则“这个源有效”可能只是“这次训练总 token 增多了”。

---

## 21. 失败模式与修复顺序

### 21.1 把 valuation 分数当成数据价格

估值分数是相对于目标和成本的净效用近似，不是市场价格，也不是创作者补偿或法律权利的自动依据。采购决策还需要许可、可持续供给、质量稳定性、删除能力和合同条款。

### 21.2 只用一个 benchmark 训练估值器

单一 benchmark 很容易让数据选择器围绕题型、模板或污染线索优化。至少要加入目标任务、邻近任务、通用能力、安全、长尾语言和人工样例，并把训练数据与评估数据隔离。

### 21.3 用小模型排序直接外推大模型

模型尺寸、tokenizer、训练步数和优化阶段不同，会改变数据的边际价值。小模型 proxy 只能降低搜索成本，关键排序必须在更接近生产条件的实验中复核。

### 21.4 删除源的同时改变了所有变量

删除一个数据源通常会同时改变总 token、训练步数、其他数据比例、去重率和 batch 分布。对照实验应固定能固定的变量，并报告无法固定的变量；否则 $\Delta^{\mathrm{drop}}_{k}$ 不能归因于源本身。

### 21.5 只选正向数据，破坏分布和多样性

高分数据可能集中于头部语言、短任务和评测风格。过度筛选会删除真实口语、长尾领域和困难但有代表性的样本。数据选择必须保留覆盖约束、来源多样性和自然分布锚点。

### 21.6 梯度相似度高就允许训练

梯度相似度没有回答是否有授权、是否含 PII、是否污染评测、是否重复或是否会产生副作用。它最多决定“优先审查哪些样本”，不能绕过数据治理。

### 21.7 把异常 loss 直接当成负价值

高 loss 可能是错误样本，也可能是新知识、低资源语言、难例或有价值的边界任务。先按语言、领域、长度和来源分桶，再做人工抽样和消融，不能用一个 loss 阈值批量删除。

### 21.8 忽略版本和派生数据

同一数据源经过清洗、翻译、合成、去重和配比后，已经不是同一个数据对象。归因报告必须绑定快照和派生血缘，否则后续无法解释排名变化，更无法响应删除或污染事件。

---

## 22. 从估值信号到可回放的数据决策

数据估值的终点不是输出一个排行榜，而是形成一条可以被复查的决策记录：

```mermaid
flowchart LR
    A["定义目标、预算与基线"] --> B["冻结候选集和数据版本"]
    B --> C["计算归因或估值线索"]
    C --> D["受控消融、增量或配比实验"]
    D --> E["评估收益、副作用和风险"]
    E -->|满足门槛| F["选择保留、扩充或降权"]
    E -.->|回归或证据不足| G["缩小结论并补充实验"]
    G -.->|更新目标或候选| A
    F --> H["记录配置、版本和复查条件"]
```

目标定义要写清任务、模型阶段、评估集和权重；候选构造要写清数据源、簇和样本边界；线索估值要保存相似检索、梯度、loss 或 Shapley 近似的配置；干预实验要保存基线、随机种子、训练 token 和替代源；多维评估要覆盖收益、副作用、风险和长尾；数据动作要写明保留、扩充、降权、隔离、重洗或删除。

一个最小的归因包应包含：目标样本和评估集 hash、数据快照、候选排名、近似算法、源级消融、人工复核、风险与许可状态、训练配置、结果区间和决策人。之后如果模型在法律、代码或安全切片上发生变化，团队可以回放当时的证据，而不是重新凭记忆解释一遍。

---

## 23. 资料与证据边界

本章把资料分成经典方法论文、数据选择研究和治理框架。经典论文支持 influence 与 Shapley 的概念和近似方法；数据选择论文支持在特定模型、任务和预算下筛选数据的实验观察；治理框架支持风险、责任和审计的组织方式。它们都不能单独证明当前项目的数据许可、隐私合规或最终模型因果归因。

主要原始资料如下：

1. Koh 和 Liang，《Understanding Black-box Predictions via Influence Functions》，<https://arxiv.org/abs/1703.04730>。它是 influence functions 用于训练数据解释的经典公开入口，支持局部影响近似的理论背景，不代表大模型中可以无成本精确求解。
2. Ghorbani 和 Zou，《Data Shapley: Equitable Valuation of Data for Machine Learning》，<https://arxiv.org/abs/1904.02868>。它给出数据 Shapley 的数据估值框架，支持边际贡献和交互的叙述；实际大模型应用仍需要近似和目标限定。
3. Jia 等，《Towards Efficient Data Valuation Based on the Shapley Value》，<https://proceedings.mlr.press/v89/jia19a.html>。它研究 Shapley 数据估值的高效近似，支持“精确计算昂贵、近似要说明采样和目标”的讨论；实验不是大模型全量预训练评估。
4. Pruthi 等，《Estimating Training Data Influence by Tracing Gradient Descent》，<https://arxiv.org/abs/2002.08484>。它提出通过训练轨迹估计数据影响的路线，支持 TracIn 类信号的研究背景。
5. 《Dataset Cartography: Mapping and Diagnosing Datasets with Training Dynamics》，<https://arxiv.org/abs/2009.10795>。它支持使用训练动态分析数据集区域和疑难样本的思路，不等于异常样本都应删除。
6. Xie 等，《DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining》，<https://arxiv.org/abs/2305.10429>。它说明数据混合可以通过目标验证损失进行优化，支持数据配比与估值相互影响的叙述。
7. Xia 等，《LESS: Selecting Influential Data for Targeted Instruction Tuning》，<https://arxiv.org/abs/2402.04333>。它提供目标指令调优中影响数据选择的研究案例，结论仍受目标任务和实验条件约束。
8. Park 等，《TRAK: Attributing Model Behavior at Scale》，<https://proceedings.mlr.press/v202/park23c.html>。它提出可扩展的 after-kernel 归因，并在论文中的视觉与语言任务验证速度/效果权衡；结论绑定模型和任务。
9. Kwon 等，《DataInf: Efficiently Estimating Data Influence in LoRA-tuned LLMs and Diffusion Models》，<https://arxiv.org/abs/2310.00902v3>。ICLR 2024 论文提出适合参数高效微调的 influence 近似，实验包含 Llama-2-13B-chat；不代表全量预训练逐样本估值。
10. Choe 等，《What is Your Data Worth to GPT? LLM-Scale Data Valuation with Influence Functions》，<https://arxiv.org/abs/2405.13954v1>。LoGra 以梯度投影降低指定实验中的吞吐与显存成本；作者报告数字绑定 Llama-3-8B-Instruct、1B-token 数据和 EK-FAC 基线，最高吞吐结果还利用了磁盘读取与计算重叠，并伴随投影梯度存储开销。
11. Shum 等，《Predictive Data Selection: The Data That Predicts Is the Data That Teaches》，<https://proceedings.mlr.press/v267/shum25a.html>。PreSelect 在 1B/3B 模型设置中评估预测式数据筛选；30B 与 300B 对比不是通用预算承诺。
12. Hao 等，《BLISS: A Lightweight Bilevel Influence Scoring Method for Data Selection in Language Model Pretraining》，<https://proceedings.mlr.press/v306/hao26b.html>。论文用多步 proxy 更新训练双层 score model，并在 410M/1B/2.8B Pythia 和 0.5B LLaMA 设置中验证；1B 配置的 1.7 倍加速不能跨设置外推。
13. Wang 等，《OPUS: Towards Efficient and Principled Data Selection in Large Language Model Pre-training in Every Iteration》，<https://proceedings.mlr.press/v306/wang26gc.html>。论文在优化器诱导更新空间做动态筛选并报告 4.7% 额外计算开销；应按其模型、优化器、语料与任务理解结果。
14. Zeng 等，《Convex Dataset Valuation for Post-Training》，<https://proceedings.mlr.press/v306/zeng26k.html>。论文以梯度空间 kernel mean matching 联合目标对齐与数据冗余，研究预算约束下的后训练数据集选择；结论范围是对应后训练实验。
15. Chen 等，《Mechanistic Data Attribution: Tracing the Training Origins of Interpretable LLM Units》，<https://proceedings.mlr.press/v306/chen26cv.html>。论文在 Pythia 家族研究可解释单元的训练数据来源，并报告定向增删高影响样本相对随机干预的机制变化；不等同于对总体任务能力的全局因果分解。
16. Ran 等，《Sketching the Readout of Large Language Models for Scalable Data Attribution and Valuation》，<https://arxiv.org/abs/2604.16197v2>。RISE v2 于 2026-07-19 更新，研究输出层 readout sketch，并在 Pythia/OLMo 系列和三类任务中报告结果；相对 RapidIn 的最高 112 倍索引存储压缩来自 Pythia-1B 对照，32B 可运行性与 RapidIn、ZO-Inf 的内存限制也绑定论文设置，仍需独立复核。
17. NIST AI Risk Management Framework，<https://www.nist.gov/itl/ai-risk-management-framework>。它提供风险识别、治理、测量和管理的官方框架入口，本章只借用治理结构，不把它改写成数据价值的法律或财务意见。
18. Magnusson 等，《DataDecide: How to Predict Best Pretraining Data with Small Experiments》，[ICML 2025 / PMLR](https://proceedings.mlr.press/v267/magnusson25a.html)。论文用 25 种数据配方、多个模型规模和随机种子研究小规模决策对 1B 目标的预测；约 80% 的配方两两胜负判断和低 compute proxy 结果绑定其 recipe、token/参数比和 cloze 任务，不能当作其他训练阶段的排序保证。
19. Longpre 等，《A Pretrainer’s Guide to Training Data: Measuring the Effects of Data Age, Domain Coverage, Quality, & Toxicity》，[NAACL 2024](https://aclanthology.org/2024.naacl-long.179/)。28 个 1.5B 模型比较时间、质量/毒性过滤和领域组合；作者报告过滤的标准任务表现与毒性风险取舍及无统一过滤规则，结果限于论文语料、模型和设置。
20. Snowflake AI Research，《The Recipe for Success: Blending Data for Better LLM Pretraining》，[Snowflake 工程博客](https://www.snowflake.com/en/blog/engineering/blending-data-for-better-llm-pretraining/)。记录 Arctic 的多配方试验、固定网页 token 基线逐源消融、多任务评测与人工复核；实验配置和波动口径是团队自述，不能当作其他项目的统一阈值。
21. Yu 等，《What Makes a High-Quality Training Dataset for Large Language Models: A Practitioners’ Perspective》，[ASE 2024 论文 PDF](https://nzjohng.github.io/publications/papers/ase2024_1.pdf)。访谈 13 位实践者并调查 219 位 LLM 从业者的自报做法；调查比例描述受访者，不代表方法效果或最佳方案。

读者在迁移这些方法时，应明确论文的模型规模、数据分布、目标指标、采样方式和版本；同时重新检查授权、隐私、污染、长尾覆盖和独立评估。一个可复现的近似结果，仍然只是限定条件下的证据，不是跨任务、跨模型的永久结论。

---

## 24. 结语

Data Attribution 让我们追问模型行为的来源，Data Valuation 让我们在有限预算下比较数据动作。它们真正有用的地方，不是制造一个看似精确的分数，而是把数据选择从直觉判断变成可解释、可干预和可回放的过程。

当一个数据源排名靠前时，要继续问它提升了哪个目标、是否只是评测污染、是否挤占了其他能力、成本和风险是多少；当一个数据源排名靠后时，也要问它是不是长尾覆盖、关键安全边界或稀缺专业知识，而不是简单删除。

成熟的数据价值系统保留不确定性和冲突：相似度是线索，消融是干预，人工审计是证据，风险与成本是约束，版本记录是复查入口。只有把这些部分连在一起，估值才真正服务于数据工程，而不会变成另一种脱离目标的排行榜。
