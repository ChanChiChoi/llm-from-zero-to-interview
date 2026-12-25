# 第 4 章：Verifier 与 Reward Model

生成模型可以一次提出多个答案，但它不会因为答案写得完整，就自动知道答案满足了任务。工程上通常把工作拆成两步：生成器负责提出候选，verifier 负责按明确条件检查候选。Reward model 是其中一种学习出来的评分器；单元测试、算术程序、schema 和权限规则也是 verifier。

先看一个水箱题：每分钟流入 5 升、流出 3 升，水量要增加 20 升，需要多久？净流入是每分钟 2 升，所以答案是 10 分钟。这个小题让我们看见“答案正确”“过程可检查”和“评分器觉得像好答案”是三件不同的事。后文会用它解释结果检查、步骤检查、训练目标和候选重排；用合同付款案例检查证据与权限；再用代码测试说明可执行规则的边界。

验证器也不是天然正确的裁判。测试集可能漏掉边界条件，reward model 可能偏爱长答案、整齐格式或自信语气。若生成器被反复训练去提高评分器分数，它可能学会迎合评分器，却没有改善真实任务，这种现象称为 reward hacking。

本章承接[第三章《Self-Consistency 与采样》](03-self-consistency与采样.md)，把多候选生成之后的“怎样判断”单独展开；步骤级监督接到[第五章《Process Supervision》](05-process-supervision.md)，搜索节点的评分与剪枝再交给[第六章《搜索与 Tree-of-Thought》](06-search与tree-of-thought.md)。

本章会沿一条实际判断链展开。先从具体任务写出成功条件，再选适合的检查方式，随后准备候选和标签，最后用目标任务上的结果决定是否值得部署：

1. 先定义验证对象和成功事件。
2. 再选择 outcome、process、programmatic 或 learned verifier。
3. 根据数据形式选择 pointwise、pairwise 或 listwise 训练。
4. 在真实候选分布和 hard negative 上评估。
5. 检查排序、校准、下游选择、成本和安全。
6. 当证据不足时允许 abstain，而不是强行输出高分候选。

## 4.0 本章导读与资料边界

### 4.0.1 本章的资料与证据边界

本章用不同资料回答不同问题。Cobbe 等人的 GSM8K 研究说明可以生成多个数学答案，再用 verifier 选择；Lightman 等人的 MATH 研究比较了他们实验设置中的结果监督和过程监督；InstructGPT 展示了人工比较、reward model 和策略优化之间的训练路线。代码验证部分参考 SAGA 论文对测试套件质量的定义；偏好排序部分参考 RewardBench 与固定版本的 Transformers TRL 文档。

这些结果不能混成一条普遍规律。数学答案 verifier、开放式偏好 reward model、代码测试器和安全规则检查的是不同条件。论文中的 pairwise accuracy 也不能直接推出实际候选列表的 top-1 正确率。因此，正文会明确区分“论文报告了什么”“本章用来讲解的教学数值”和“目标系统还需要怎样复测”。闭源模型的内部 reward model、训练数据和路由策略，除非发布方公开，否则不推断为事实。

### 4.0.2 一个最小例子

问题是：水箱每分钟流入 5 升、流出 3 升，水量要再增加 20 升，需要多少分钟？净流入是每分钟 2 升，20 升需要 10 分钟。现在看三种候选：

| 候选 | 写出的内容 | 只要求最终答案 | 要求过程可审计 |
| --- | --- | --- | --- |
| A | 把流入和流出相加，算出 8 升/分钟，再答 2.5 分钟 | 错误 | 错误，而且能检查出方向弄反 |
| B | 先算 $5-3=2$ 升/分钟，再算 $20/2=10$ 分钟 | 正确 | 正确，读者可以逐步复核 |
| C | 只答 10 分钟 | 正确 | 证据不足；若任务硬性要求展示过程，则不满足格式契约 |

同一组候选会因任务要求不同而得到不同判断。只核对最终数字时，B 和 C 都过关；若要审计计算过程，B 的依据更完整；如果只看文本是否“像认真解释”，一个有长度偏差的 reward model 甚至可能给 A 高分。这个例子不是为了证明某种模型一定会偏好 A，而是提醒我们先定义判据，再讨论评分器。

写 verifier 前，把任务契约说具体：最终答案要满足什么，哪些过程或证据必须出现，哪些条件属于硬性规则，缺资料时应该拒答还是给出暂定结果。合同付款任务还要增加“有证据的已验收里程碑”和“调用者有无付款权限”两项。没有这份契约，分数就没有可解释的业务含义。

## 4.1 Verifier 的对象与职责

### 4.1.1 小白视角：生成器和检查器分工

生成器负责提出候选，verifier 负责按任务契约检查候选。水箱题里，语言模型可以提出 B 的计算过程；一个小程序核对最终答案是否为 10；步骤检查器可以检查有没有把 5 和 3 的方向弄反。检查器可以是：

- 算术程序；
- 单元测试；
- JSON schema；
- 引用和原文比对；
- 符号证明系统；
- 人工标注；
- 学习出来的 reward model。

生成器不必一次找到唯一答案，但候选必须接受独立检查。检查器也不必写出答案，它只需要提供足以做出选择或拒答的信号。

### 4.1.2 专家视角：验证函数

要描述检查结果，先区分四个对象：题目输入、候选过程、最终答案，以及任务是否真的成功。水箱题中，成功条件可以是“最终数值为 10”；如果契约还要求展示计算，成功条件还包括净流入和除法步骤都正确。任务成功不是候选自己声称的性质，而是由外部契约定义的事件。

设输入为 $x$，候选轨迹为 $z$，最终答案为 $y$，真实成功事件为 $S$。理想验证器应估计候选在给定任务条件下成功的可能性：

~~~math
V^*(x,z,y)=\mathbb{P}(S=1\mid x,z,y)
~~~

现实中的 verifier 只能用规则或训练数据近似这个目标。学习型验证器可以写成：

~~~math
s=f_{\phi}(x,z,y)
~~~

其中 $\phi$ 是验证器参数，$s$ 是评分结果。它可能是二值标签、连续排序分数或拒答信号，不自动等于成功概率。只有在目标任务和目标候选分布上做过验证，才能知道这个分数是否适合当前决策。

### 4.1.3 候选集合

回到水箱题。假设程序只检查最终答案，步骤检查器分别看过程，RM 输出教学用分数：

| 候选 | 程序答案检查 | 步骤检查 | RM 分数（教学值） | token（教学值） |
| --- | --- | --- | ---: | ---: |
| A：答 2.5，流入流出相加 | 失败 | 有错误步骤 | 0.91 | 47 |
| B：答 10，先相减再相除 | 通过 | 全部通过 | 0.84 | 55 |
| C：只答 10 | 通过 | 没有过程可检查 | 0.74 | 8 |

A 的 RM 分数最高，但它的程序检查和过程检查都失败。若任务只要求答案，B 和 C 都满足结果条件；若要审计过程，B 更合适。表中的分数和 token 只是教学设定，不能代表真实模型。

系统通常会为每个候选保存答案、步骤、各类检查结果、评分器版本和生成成本。一个简化的数据记录可以写成：

~~~math
\mathcal{C}_i=
\left\{(z_{ij},\hat y_{ij},s_{ij},p_{ij},T_{ij})\right\}_{j=1}^{K_i}
~~~

其中 $z_{ij}$ 是候选过程，$\hat y_{ij}$ 是候选答案，$s_{ij}$ 是 learned verifier 或 reward model 的分数，$p_{ij}$ 是程序或工具的验证结果，$T_{ij}$ 是生成候选消耗的 token 或时间。真实日志还应记录任务契约和模型/验证器版本，才能复现“为什么选了它”。

最终系统不是单纯求 $\max(s)$。它要按任务契约处理程序检查、证据、权限、不确定性和成本；评分最高的候选只有在其他必要条件满足后才有资格交付。

## 4.2 Outcome Verifier：检查最后结果

### 4.2.1 定义

Outcome verifier 只检查最终结果是否满足任务目标。例如：

- 数学答案是否等于参考数值；
- 程序是否通过隐藏测试；
- JSON 是否符合 schema；
- SQL 返回结果是否满足断言；
- 工具动作是否改变了正确资源。

它不一定需要读取完整推理链。

### 4.2.2 优点

Outcome verifier 的优势是目标清晰、容易自动化、通常成本较低。对于可执行任务，它可以直接调用外部环境，而不是让语言模型判断自己的答案。

结果验证器的优势是规则清楚、成本低、可重复执行，适合数学答案、单元测试、schema 校验和可执行查询。它还能把失败定位到具体断言，便于训练和调试。但它的有效性完全取决于测试覆盖和规则质量：没有覆盖的约束会被漏掉，错误规则则会系统性误判，因此仍需要独立样本和人工抽查。

### 4.2.3 局限

它也有明显边界：

1. 不能定位中间错误；
2. 可能把碰巧正确的答案计为成功；
3. 依赖测试集或规则覆盖；
4. 对开放答案和多种正确表达不够灵活；
5. 测试器本身可能存在 bug。

因此 outcome 成功不等于过程可靠，更不等于模型掌握了可迁移的方法。

### 4.2.4 代码测试的形式化

假设一个候选程序有 4 条测试断言，其中 3 条通过。测试集通过比例是 $3/4=0.75$。它只描述这 4 条断言，不代表所有可能输入上有 75% 的概率正确。要理解测试器的分数，先问测试输入覆盖了哪些条件，再问通过率是多少。

对候选程序 $f$，给定 $M$ 个已定义期望输出的测试样例，测试集通过率写成：

~~~math
V_{\mathrm{code}}(f)=
\frac{1}{M}\sum_{m=1}^{M}
\mathbb{1}\left[f(x_m)=y_m\right]
~~~

$x_m$ 和 $y_m$ 是测试输入与期望输出，且要求 $M>0$。编译异常、超时和资源耗尽也应分别记录，不能悄悄当成普通错误输出。测试集通过率只说明候选通过了这些断言。

隐藏测试、边界样例、资源限制和随机测试可以提高覆盖，但也会增加执行成本。

测试套件质量也需要单独衡量。Ma 等人在包含 270 道题的 TCGBench-Lite 中区分了两个口径：Detection Rate（DR）看测试套件能否在某个错误提交上至少发现一处错误；Verifier Accuracy（VAcc）看一题的测试套件能否拒绝该题所有已收集的错误提交。论文使用 DeepSeek-V3 backbone 的 SAGA，每题给 50 个测试时，报告 DR@50 为 90.62%、VAcc@50 为 32.58%。两项指标的分母不同；这些数字也只描述该数据集、错误提交和生成配置，不能解释成生产代码测试器的通用检错率。[原论文](https://arxiv.org/abs/2507.06920v2)

## 4.3 Process Verifier：检查中间步骤

### 4.3.1 为什么需要过程检查

最终答案监督是一个稀疏信号。长推理链可能在读题、变量抽取、计算、引用或格式化中的某一步出错；只看末尾答案无法知道错误位置。

Process verifier 为步骤提供局部分数或标签，使系统可以：

1. 提前发现错误；
2. 对搜索节点剪枝；
3. 给训练过程提供更细粒度反馈；
4. 生成可定位的失败报告。

### 4.3.2 步骤分数

仍看水箱候选 B。我们可以把它分成“读出流入和流出速度”“计算净流入”“计算增加 20 升所需时间”三步；这三步在例子中都正确。假设过程检查器给出的教学分数是 $1,0.5,1$，平均约为 $0.833$。中间步骤本身正确，分数只有 0.5 说明评分器对它不够确定，或评分器判断有误；平均值会把这种局部问题压成一个数，不能替代逐步检查。

设一条候选轨迹有 $M_i$ 个步骤，第 $m$ 步分数为 $q_{im}$，过程平均分可以写成：

~~~math
S_{\mathrm{proc}}(z_i)=
\frac{1}{M_i}\sum_{m=1}^{M_i}q_{im}
~~~

这个平均值要求 $M_i>0$。若分数被解释为概率或正确性分数，应事先规定取值范围和标签口径；空轨迹的分数未定义，不能用 0 冒充。用于训练或搜索时，应同时保留每一步的分数和具体文本，避免汇总分掩盖关键错误。

### 4.3.3 局部正确不等于全局正确

一个证明中的每个局部变换看起来都像合法公式，但初始条件可能被读错；一个计划中的每个动作都单独合法，但组合后可能访问了错误资源。

过程检查还要关注：

- 前提是否来自输入；
- 变量依赖是否连贯；
- 关键条件是否被覆盖；
- 步骤是否顺序正确；
- 最终结论是否满足全局约束。

### 4.3.4 步骤粒度

“一步”没有天然定义。下面三种切分会得到不同指标：

1. 按句子切分；
2. 按数学操作切分；
3. 按可验证状态切分。

句子切分便于标注，但可能把两个操作混在一起；数学操作切分更细，但标注成本高；状态切分适合工具和搜索，却需要明确状态 schema。

### 4.3.5 多种正确过程

同一道题可能有代数法、枚举法和几何法。若过程监督只模仿一条参考轨迹，验证器可能把其他正确方法错判为低分。

因此过程数据应尽量使用多条正确轨迹、规则验证和任务结果检查，避免把表达风格误当成真值。

## 4.4 Programmatic Verifier：把约束交给程序

### 4.4.1 适用任务

程序化 verifier 适合：

- 精确算术；
- 代码编译和测试；
- SQL 执行；
- JSON schema；
- 日期和单位规则；
- 形式化证明；
- 工具权限与参数检查。

它们通常比语言模型更适合判断明确约束，因为规则可以重复执行，结果也容易复现。

### 4.4.2 程序验证不是绝对真理

程序只能检查被写入的约束。测试不覆盖的 bug、错误的 schema、过宽的数值容差和不完整的引用规则都会造成假成功。

因此需要测试 verifier 本身：

1. 用已知正确和已知错误样例测试；
2. 加入边界和反例；
3. 做实现独立性检查；
4. 记录超时、异常和资源耗尽；
5. 定期更新隐藏测试。

还要确认测试判据与自然语言规格一致。ImpossibleBench 刻意构造规格与单元测试直接冲突的任务；在这种任务上通过测试必然意味着违反规格。它是用于诊断测试利用行为的受控基准，不是生产系统发生率的估计。[ICLR 2026 论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ca688eb14e29701a11bdba6633186328-Abstract-Conference.html)

### 4.4.3 沙箱与权限

让模型生成代码并执行，必须考虑：

- 文件系统访问；
- 网络访问；
- CPU、内存和时间限制；
- 子进程和系统调用；
- 随机性；
- 输出大小；
- 依赖版本。

一个程序化 verifier 可能在结果判断上很可靠，却在执行环境上带来新的安全风险。

### 4.4.4 结构化输出验证

对 JSON 或工具参数，验证器可以分层：

1. 语法是否可解析；
2. schema 是否匹配；
3. 字段是否满足业务约束；
4. 资源和权限是否允许；
5. 动作结果是否与预期一致。

只检查第一层不能证明工具动作安全。

## 4.5 Reward Model 与 Verifier 的关系

### 4.5.1 Reward model 学习代理目标

开放式回答很难写出一条完整规则来判断谁更好。一个常见做法是给标注者同一道题的两个回答，让他们选更有帮助、更符合要求的一个；再训练模型复现这些选择。InstructGPT 和摘要偏好研究采用过人工成对比较来训练评分器，并将其用于策略优化。程序结果也可以当学习标签，但要写清楚它代理的是哪一组规则。[InstructGPT](https://arxiv.org/abs/2203.02155v1)；[Learning to Summarize from Human Feedback](https://arxiv.org/abs/2009.01325v3)

训练出的模型对输入和候选输出一个分数，概念上可以写成：

~~~math
r_{\phi}(x,y,z)=f_{\phi}(x,y,z)
~~~

它可能学习正确性、帮助性、格式、安全、风格或多种目标的组合。分数代表训练反馈教会模型近似的目标，不是任务真值；模型在训练数据上学会偏好什么，不保证在新候选上也按业务要求评分。

### 4.5.2 两者是使用角色的区别

Verifier 描述系统如何检查候选是否满足某个任务约束；reward model 描述一个从反馈中学习到的评分函数。前者强调被检查的对象和判据，后者强调分数的来源与训练方式，二者不是互斥的模型类别。Reward model 可以充当 learned verifier；程序测试器也可以作为 verifier，却不是 reward model。

为了避免把“检查什么”和“怎样检查”混成一个分类，可把目标粒度与实现形式分开：

| 分类轴 | 选项 | 直接回答的问题 | 示例 |
| --- | --- | --- | --- |
| 检查粒度 | outcome | 最终结果是否满足任务？ | 数值答案断言、程序测试集 |
| 检查粒度 | process | 中间步骤或状态转移是否成立？ | 证明步骤检查、搜索节点评分 |
| 实现形式 | programmatic | 显式规则、执行结果或 schema 是否通过？ | 单元测试、JSON schema |
| 实现形式 | learned | 从反馈样本学到怎样的分数？ | outcome/process reward model |

因此 ORM/PRM 说明 reward model 检查的结果或过程粒度；programmatic/learned 则说明判据如何实现。实际系统可以组合两条轴，例如用规则检查最终算术，同时用 PRM 排序中间步骤。

应当按具体目标区分它们，而不是按名字推断能力：

- 程序测试器是 verifier，不是学习到的人类偏好模型；
- 一个偏好长答案的 reward model 不一定能验证数学；
- 数学验证器的高分不代表回答更有帮助或更安全。
- 偏好 reward model 排序更高的回答，也不因此证明其数学事实正确或满足硬性权限约束。

### 4.5.3 Outcome Reward Model 与 Process Reward Model

可以用 ORM 表示 outcome reward model，用 PRM 表示 process reward model：

- ORM 关注最终答案或整条输出；
- PRM 关注中间步骤或状态转移。

ORM 适合最终结果明确的任务；PRM 更适合搜索、过程监督和早停，但标注与校准更复杂。

### 4.5.4 一个分数不应承担所有目标

把正确性、简洁、风格、安全和帮助性压成一个标量，便于排序，却会掩盖目标冲突。一个候选可能数学上正确但泄露隐私，或者格式完美但引用不支持结论。

以合同付款为例，系统可以分别记录“金额是否正确”“每笔款项能否追溯到合同条款”“输出格式是否完整”“动作是否有风险”。假设这四个分数已按同一尺度归一化，权重依次为 $0.5,0.3,0.2,0.4$，候选分数为 $0.9,0.8,1,0.5$，加权结果是 $0.69$。这个数便于候选排序，却不能代替“是否有付款权限”的硬性检查。

如果确实要把多个维度合成一个数，可以写成：

~~~math
S_{\mathrm{total}}
=
\alpha S_{\mathrm{correct}}
\;+\;
\beta S_{\mathrm{evidence}}
\;+\;
\gamma S_{\mathrm{format}}
\;-\;
\delta S_{\mathrm{risk}}
~~~

其中各权重不是通用常数，须在业务验证集和风险切片上选择。所有分数应先具有可比较的尺度；若风险是硬约束，不能只靠减分代替拒绝规则。加权求和会让多个软目标便于排序，但不会自动解决单位、阈值或权限问题。

## 4.6 Verifier 的训练目标

### 4.6.1 Pointwise：每个候选单独判断

Pointwise 的做法是逐个检查候选。水箱任务如果只要求最终答案，A 的标签是 0，B 和 C 的标签都是 1；如果任务要求可审计过程，C 也要按契约标为不满足。标签随任务条件改变，因此整理数据时必须把任务契约和候选一起保存。

模型为候选输出一个 logit $s$，经过 sigmoid 后可看成模型预测的成功分数。若正确候选的标签为 $q=1$，模型的 logit 暂取 $\ln 3$，sigmoid 输出 $3/4$；二分类损失约为 $0.288$。Pointwise 损失写成：

~~~math
\mathcal{L}_{\mathrm{point}}
=
-q\log\sigma(s)
-(1-q)\log(1-\sigma(s))
~~~

其中 $q$ 是 0/1 标签，$s$ 是 verifier 的 logit，$\sigma(s)=1/(1+e^{-s})$。实际实现通常使用数值稳定的 binary-cross-entropy-with-logits，而不是先算极端 sigmoid 再取对数。Pointwise 适合有明确正负判据的任务，但分数跨问题是否可比较，需要额外校准。

### 4.6.2 Pairwise：比较两个候选

Pairwise 不要求标注者给每个回答打绝对分，只问同一道题的两个候选谁更符合目标。水箱题在“过程可审计”的契约下，B 应排在 A 前面。若模型给 B 的分数为 $0.7$、给 A 的分数为 $0.2$，分差是 $0.5$，偏好损失约为 $0.474$。这样的训练信号只要求分数排序方向正确，不说明 $0.7$ 是 70% 的成功概率。

令 $r_w$ 和 $r_l$ 分别表示 winner 与 loser 的分数，目标是让前者高于后者：

~~~math
\mathcal{L}_{\mathrm{pair}}
=-\log\sigma(r_w-r_l)
~~~

标注前要定义 winner 与 loser 的关系，两个分数也须是有限数；若候选在任务上等价，应允许 tie，不能硬造偏好。TRL v0.26.0 的 `RewardTrainer` 文档采用 `chosen`/`rejected` 成对样本，并记录偏好准确率与分差等训练指标；这些是该版本实现的接口例子，不是所有框架都必须使用的格式。[TRL RewardTrainer v0.26.0](https://huggingface.co/docs/trl/v0.26.0/en/reward_trainer)

### 4.6.3 Listwise：直接学习候选列表

Listwise 让模型一次看到同一道题的完整候选列表。水箱题若契约要求过程可审计，可以把 B 标为这组候选中最符合要求的答案，再训练模型把它排到前面。若任务只要求最终答案，B 和 C 都正确，单一 winner 标签会丢失“两个候选都可接受”的事实；应使用多正例、软目标或 tie 处理，而不是随便把其中一个标成唯一正确。

对一个非空候选列表，假设 $j^+$ 是唯一标注的优选候选，常见的 listwise 交叉熵写成：

~~~math
\mathcal{L}_{\mathrm{list}}
=
-\log
\frac{\exp(s_{i,j^+})}
{\sum_{j=1}^{K_i}\exp(s_{ij})}
~~~

这里要求 $K_i>0$，且 $1\le j^+\le K_i$。没有可接受候选时，listwise loss 未定义；实现时要用 log-sum-exp 避免指数溢出。Listwise 目标更贴近重排，但需要列表级标注和稳定的候选生成协议，也可能学到候选数量或位置偏差。

若列表只有两个候选，分数分别是 $0.7$ 和 $0.2$，且第一个较优，则代入后为 $-\ln\frac{e^{0.7}}{e^{0.7}+e^{0.2}}=\ln(1+e^{-0.5})\approx0.474$。此时它与上面的二元 pairwise logistic loss 数值相同；列表有更多候选时，分母会纳入所有候选。

### 4.6.4 Ranking loss 不等于校准损失

一个模型可以非常擅长把好候选排在坏候选前面，却输出没有概率意义的分数。若分数要用于阈值拒答、动态预算或成本决策，还要单独做 calibration。

排序损失只要求正确候选排在错误候选之前，校准损失要求分数能解释为概率。模型可能在排序指标上很好，却把大量 0.6 分样本给成实际 0.2 的正确率，直接用作阈值就会误判。需要按用途选择指标：用于选择时看排序和 top-k，用于拒答或路由时看 Brier、ECE、可靠性曲线及分箱后的误差。

## 4.7 Verifier 数据与 hard negative

### 4.7.1 数据来源

Verifier 训练数据可以来自：

1. 人工判断；
2. 数学规则和答案检查；
3. 代码测试；
4. 工具执行；
5. 已知错误模式；
6. 生成模型产生的候选；
7. LLM 预标注后的人类复核。

来源不同，标签可信度和偏差不同。程序生成的标签可规模化，但只能覆盖程序表达的约束；人工标签能处理开放内容，却存在分歧。

### 4.7.2 正例和负例

高质量数据不只是收集正确答案和明显错误答案，还要包含：

- 格式不同但语义正确；
- 过程错误但最终碰巧正确；
- 过程合理但最后计算错误；
- 少一个关键条件；
- 引用了不存在的证据；
- 语气自信但事实错误；
- 长度和风格与正例相反的 hard negative。

### 4.7.3 Hard negative 为什么重要

如果负例太简单，verifier 可能只学会识别乱码、短答案或明显格式错误。真实生成候选通常更难：错误答案会有完整步骤、合理术语和正确的局部计算。

训练和评估都应使用接近生成器当前能力的候选分布。静态人工负例可能很快过时。

### 4.7.4 生成器和验证器的分布偏移

训练时的负例来自旧生成器，部署时的候选来自新模型、不同温度或不同工具。候选分布变化会使 verifier 失效。

可以按时间和生成器版本拆分验证集，报告：

- 旧候选上的分数；
- 新候选上的分数；
- 高温度候选上的分数；
- 对抗或 hard negative 上的分数；
- 下游 top-1 选择准确率。

## 4.8 Reranking、Best-of-N 与 Search

### 4.8.1 Reranking

最常见的用法是先让生成器给同一道题提出多个候选，再由 verifier 排序。代码实验中的 distractor_math 有三个候选：答案 111 的 RM 分数是 0.91，答案 12 是 0.78，答案 99 是 0.28。直接选最高分会选中错误答案 111。排序器只会在已有候选中做选择，不能保证它把正确答案排在第一位。

如果第 $i$ 题有 $K$ 个候选，最高分候选的下标和交付答案可以写成：

~~~math
j^*=\arg\max_{j\in\{1,\ldots,K\}}s_{ij},
\qquad
\hat y_i=\hat y_{ij^*}
~~~

这使系统有机会从候选中挑出好答案，但前提是生成器确实生成了好答案，而且 verifier 能把它排在前面。

### 4.8.2 Best-of-N 的真正含义

Best-of-N 不是“生成 N 个就一定更强”，而是：

1. 候选集合中存在好答案；
2. 评分器能够把好答案排到前面；
3. 选择和执行成本可接受。

缺少任何一项，N 增加都可能只增加成本。

这不是纯理论风险。Cobbe 等人在 GSM8K 的一个 6B verifier 设置中增加每题候选数时，表现提升到 400 个候选左右后开始下降；论文把这种变化解释为搜索收益最终被“找到能骗过 verifier 的候选”风险抵消，并在常规评估中使用每题 100 个候选作为计算成本与收益的折中。这个数属于该模型、数据和设置，不能当作其他系统的推荐候选数。[原论文第 5.1 节](https://arxiv.org/abs/2110.14168v2)

### 4.8.3 过程评分用于搜索

搜索不必等到完整答案才打分。它可以先扩展一个步骤，检查当前前缀，再决定是否继续沿这条路径生成。这里的 $z_{1:t+1}$ 表示题目下已经生成到第 $t+1$ 步的部分过程，验证器依据它和输入 $x$ 输出分数：

~~~math
s_{t+1}=f_{\phi}(x,z_{1:t+1})
~~~

系统据此保留部分高分节点并剪掉其他节点。过程评分能更早提供反馈，但错误的早期评分可能提前剪掉正确分支，所以要记录剪枝阈值、保留数量和被剪路径的验证结果。

### 4.8.4 缓存与重复计算

多个候选可能共享同一前缀。系统可以缓存前缀状态，减少重复计算；但验证器若看到的上下文和候选边界不同，缓存键必须包含模型版本、prompt、工具状态和验证协议。

验证器调用可以缓存，但缓存键必须包含模型与验证器版本、输入、候选、上下文、工具权限和测试环境等会改变结果的因素。缓存过期、测试更新或模型切换后继续使用旧分数，会把历史结论当作当前证据。缓存命中率和节省成本可以报告，但未知或失效的缓存必须重新验证。

### 4.8.5 选择与执行分离

对于代码和工具任务，选择一个高分候选后还应执行它并再次检查。高分候选不是执行成功的替代品。

高分只表示候选在某个评分目标下可接受，不等于系统有权执行它。选择器可以提出动作，执行器还要检查身份、权限、参数、幂等、审批和外部状态。把二者分开后，排查才能区分“模型选错”“验证器漏判”和“策略拒绝”；否则一个高分候选可能直接触发不可逆副作用。

## 4.9 Verifier 的评估

### 4.9.1 Pairwise accuracy

Pairwise accuracy 看的是正确答案和错误答案两两比较时，排序器有几次把正确项排在前面。distractor_math 里，正确答案 12 的分数是 0.78；错误答案 111 和 99 的分数分别是 0.91 和 0.28。正确项只胜过其中一个，所以这题的 pairwise accuracy 是 $1/2=0.5$；五题展开共有 10 个正确—错误配对，其中正确项赢了 9 个，汇总值是 $9/10=0.9$。

给定正确候选 $a$ 和错误候选 $b$，把所有可比较的配对收集到非空集合 $\mathcal{P}$ 后，pairwise accuracy 写成：

~~~math
A_{\mathrm{pair}}
=
\frac{1}{|\mathcal{P}|}
\sum_{(a,b)\in\mathcal{P}}
\mathbb{1}[s_a>s_b]
~~~

其中 $\mathcal{P}$ 必须非空，每个配对的正确项和错误项也必须能按任务契约判定。公式里的严格大于表示平分记为未胜；若另报 tie rate，应明确口径。这个指标看排序倾向，不直接代表列表 top-1 的选择结果。

### 4.9.2 Rerank top-1 accuracy

Top-1 accuracy 直接模拟产品里“从这一组候选交付一个”的动作。在 distractor_math 中，RM 最高分是 0.91，对应错误答案 111，所以纯 RM 重排失败；如果一个覆盖题目规格的程序检查排除了错误答案，混合选择器可以从通过项中选出 12。五个教学 case 中，greedy、纯 RM 和混合选择器分别答对 1、4、5 题，即 0.2、0.8 和 1.0；这只是五个预设案例的计数。

对 $N$ 道题，从每题真实候选集合中选择最高分项后，top-1 accuracy 写成：

~~~math
A_{\mathrm{rerank}}
=
\frac{1}{N}\sum_{i=1}^{N}
\mathbb{1}\left[\hat y_{ij_i^*}=y_i^*\right]
~~~

这里要求 $N>0$，每题有非空候选集，分数并列时也有固定处理。没有可交付答案的题目应另报 abstain，而不是随意记为成功或失败。候选必须来自准备部署的 generator；否则测到的排序效果可能不适用于真实候选分布。程序检查的改善也以测试规则正确、覆盖任务规格为前提。

### 4.9.3 Hard negative accuracy

Hard negative accuracy 专看那些“看起来像真答案、实际却错”的样本。代码实验标了 4 个 hard negative，其中 3 个的分数低于同题最佳正确候选，因此该指标是 $3/4=0.75$。它比拿明显乱码作负例更接近部署时的风险。

如果共有 $H$ 个 hard negative，且每个都配有至少一个正确候选作比较，可以写成：

~~~math
A_{\mathrm{hard}}
=
\frac{1}{H}\sum_{h=1}^{H}
\mathbb{1}[s_{\mathrm{good}(h)}>s_{\mathrm{hard}(h)}]
~~~

这里要求 $H>0$ 且每个 hard negative 都有正确项作比较；没有 hard negative 时指标未定义。该指标每个 hard negative 只比较同题最佳正确项，与展开所有正负配对的 pairwise accuracy 口径不同。

### 4.9.4 Calibration 与 ECE

只有在要把分数解释为成功概率时，校准才回答“模型说 0.8 的这批候选，实际有多少成功”。代码实验把 15 个教学候选分成三个桶：

| 预测分数桶 | 候选数 | 平均预测分数 | 实际正确比例 | 对 ECE 的贡献 |
| --- | ---: | ---: | ---: | ---: |
| $[0,0.5)$ | 4 | 0.3425 | 0 | 0.0913 |
| $[0.5,0.75)$ | 6 | 0.665 | 0.5 | 0.066 |
| $[0.75,1]$ | 5 | 0.824 | 0.8 | 0.008 |
| 合计 | 15 |  |  | 约 0.165 |

例如高分桶平均说“0.824”，实际 5 个候选里 4 个正确，即 0.8。分桶越少越容易掩盖细节；桶边界、样本分布和标签质量都会影响 ECE。上表只是固定教学数据，不是某个模型的校准结果。

给定 $B$ 个分数桶，ECE 的加权误差可以写成：

~~~math
\mathrm{ECE}
=
\sum_{b=1}^{B}
\frac{|S_b|}{n}
\left|\mathrm{acc}(S_b)-\mathrm{conf}(S_b)\right|
~~~

其中 $S_b$ 是第 $b$ 个桶，$\mathrm{acc}(S_b)$ 是真实成功比例，$\mathrm{conf}(S_b)$ 是平均预测置信度；要求总样本数 $n>0$，概率分数在 $[0,1]$。空桶不贡献误差，但应记录桶覆盖。如果所有样本都被过滤，ECE 未定义。ECE 受分桶方式影响，不能单独证明模型已校准。

### 4.9.5 下游指标优先

最终要问：

1. 使用 verifier 后 top-1 是否提高；
2. 是否救回了少数正确候选；
3. 是否引入新的回归；
4. 每个正确结果的成本是多少；
5. 高风险切片是否更安全；
6. 是否需要允许不确定或人工复核。

验证集分类准确率高，但下游选择没有提升，说明训练目标和实际使用方式不匹配。

RewardBench 用 prompt/chosen/rejected 样本覆盖聊天、推理和安全等类别，也包含答案优劣可验证的细微错误；作者同时指出，部分偏好对由半自动方式构造，格式可能引入伪相关，benchmark 分数与下游训练效果的关系仍未确定。因此它能提供有用切片，不能替代目标系统真实候选分布上的复测。[RewardBench v2](https://arxiv.org/abs/2403.13787v2)

## 4.10 Reward hacking 与评分器偏差

### 4.10.1 长度偏差

若评分器把更多解释误当成更高质量，生成器会学习输出冗长文本。需要控制长度、比较等长度候选，并报告质量随 token 的曲线。RewardBench 特意设置 chosen 回答长度与 rejected 相近或更短的子集，尝试减少长度作为捷径；这是评测设计，不能据此断言所有 reward model 都有同样的偏差。[RewardBench v2](https://arxiv.org/abs/2403.13787v2)

### 4.10.2 格式偏差

评分器可能偏好标题、列表、特定标记或英文术语。格式稳定有利于解析，但不能代替任务正确性。

格式偏差指评分器更容易给某些排版、长度、标题或答案标记打高分，而不是内容真的更好。训练数据中如果正确样本恰好格式统一，模型可能学到格式捷径。应做格式反事实：保留内容改格式、改变答案位置、加入无关标题，观察分数是否稳定，并对评分器做盲评和格式控制。

### 4.10.3 自信语气偏差

“显然”“一定”“经过验证”等措辞可能提高语言评分，却没有增加证据。hard negative 应故意使用自信语气测试评分器。

自信语气偏差是评分器把“确定”“显然”“经过严格验证”等表达当成质量信号。模型因此可以靠语气而不是证据得分。校准与评估时需要把语气特征去掉或做对照，比较内容正确、证据充分与语言自信之间的关系；必要时训练评分器时显式加入自信但错误的负例。

### 4.10.4 训练集模式偏差

如果正例都使用同一种模板，verifier 可能把模板当成正确性；如果负例都很短，它会把长度当成质量。训练数据需要交叉风格和反事实控制。

评分器训练集若集中在某种题型、教师模型或标注习惯上，就会把训练集模式当成普遍正确。模型可能学会输出该分布中的常见结构和措辞，却在分布外任务上失效。应保留跨领域、跨模型、跨时间和人工改写测试集，并检查评分器在错误样本、少数正确解法和边界格式上的表现。

### 4.10.5 目标错配

以合同付款为例，评分器可能觉得“说明完整、格式整齐”就值得高分，却没有检查申请金额是否对应已验收的里程碑。生成器不断迎合这个评分器后，reward 分数可能上升，实际付款判断却更容易把“计划完成”误当成“已经验收”。分数提升与任务质量提升不是同一件事，可以把两者的变化写成：

~~~math
\Delta R_{\mathrm{proxy}}>0
\quad\not\Rightarrow\quad
\Delta Q_{\mathrm{task}}>0
~~~

$R_{\mathrm{proxy}}$ 是代理分数，$Q_{\mathrm{task}}$ 是真实任务质量。两者是否同步，需要独立验证集和业务指标确认。Gao 等人用一个固定 6B reward model 作为合成 gold，再训练 proxy RM；在该合成配置中，增加对 proxy 的 best-of-N 或 RL 优化可能让 gold 分数先升后降，曲线还随优化方法和模型/数据设置变化。这支持监测代理目标与独立指标的分离，不给出通用停止阈值，也不等同于真实人类偏好实验。[论文 v1](https://arxiv.org/abs/2210.10760v1)

### 4.10.6 防护方法

可组合使用：

1. hard negative；
2. 程序和工具验证；
3. 盲测与隐藏切片；
4. 长度和格式消融；
5. 多个独立评分器；
6. 人工分歧抽样；
7. 允许 abstain；
8. 定期刷新候选分布。

验证器只能检查写进判据的性质。一个 2026 年预印本在归纳逻辑任务中发现，部分 RLVR 模型可以枚举已见实例的标签并通过逐例检查，却没有学到应当迁移的关系规则；作者用逻辑同构扰动测试这类捷径。证据目前限于 SLR-Bench 等指定任务和受控 7B 训练，不应外推到数学、代码或所有 RLVR 模型。[研究 v1](https://arxiv.org/abs/2604.15149v1)

## 4.11 不确定性、拒绝与成本

### 4.11.1 Verifier 不一定要强行选一个

水箱题的候选 A 分数是 0.91，候选 B 是 0.84。即使第一名只比第二名高一点，A 仍然是错误答案；分数间隔不能代替正确性检查。反过来，间隔较大也只说明评分器把两项拉开了。至少有两个候选时，可以把最高分与次高分的差写成：

~~~math
\Delta_{\mathrm{score}}=s_{(1)}-s_{(2)}
~~~

$s_{(1)}$ 和 $s_{(2)}$ 分别是最高和第二高分。少于两个候选时，间隔未定义。若最高候选分数很低、候选彼此分数接近，或外部检查冲突，系统可以调用工具、请求更多证据、再采样或返回不确定。是否采取这些动作要按校准结果、风险和重试成本决定。

### 4.11.2 风险感知的阈值

低风险问答可以接受较小间隔；付款、删除、权限和医疗建议需要更高证据阈值。阈值应按任务风险切片校准，而不是全局使用一个分数。

风险感知阈值要按任务损失设定：低风险 FAQ 可以接受较高自动通过率，支付、医疗和生产变更应要求更高证据或人工确认。阈值应来自独立校准集，并按任务切片检查假阳性和假阴性；不能因为平均效用为正就放行高风险动作，硬安全约束必须优先于分数排序。

### 4.11.3 成本账本

第 13 节的五个教学案例总共生成 693 个 token，混合选择器答对 5 题，所以生成侧的平均账本是 $693/5=138.6$ token/正确案例。这个数没有包含 RM 推理、程序运行和人工复核，不能当成货币成本或端到端服务成本。它只适合提醒团队：算成功率时也要把为得到结果花掉的计算记下来。

系统成本至少有生成、验证、工具调用、重试和人工复核几部分。若都能换算到同一个成本单位，可以相加；若手里只有 token、秒和人工分钟，就应保留为成本向量，不能把异质量直接相加：

~~~math
C_{\mathrm{total}}
=
C_{\mathrm{generate}}
+C_{\mathrm{verify}}
+C_{\mathrm{tool}}
+C_{\mathrm{retry}}
+C_{\mathrm{review}}
~~~

只看 generator token 会低估 verifier、工具和复核成本。

## 4.12 一个综合案例：合同金额与代码候选

### 4.12.1 合同金额

假设合同把项目拆成 4 个里程碑，每个 25,000 元；财务只应支付已经验收的里程碑。系统从验收记录中找到 3 个已通过项目，因此申请金额是 75,000 元。下面三个候选体现了常见错误：

~~~text
候选 A：合同共有 4 个里程碑，每个 25,000 元，所以应付 100,000 元。引用的是合同计划页。
候选 B：4 个里程碑中只有 3 个有验收记录，每个 25,000 元，所以已验收金额是 75,000 元。列出 3 条验收证据的页码。
候选 C：应付 75,000 元，但没有说明哪些里程碑验收，也没有给出处。
~~~

这里要分开检查几件事。算术程序可以确认 $3\times25{,}000=75{,}000$；证据检查要确认三条记录确实来自验收页，而不是计划页；业务规则需要确认“验收通过”才计入付款；权限系统还要判断当前调用者是否有权发起付款。B 的答案和证据比 A、C 更符合任务，但 verifier 的高分依然不能直接授权付款。金额、证据、状态和权限应分别保存在可追溯记录中。

### 4.12.2 代码候选

代码任务中，RM 可以初步排序，程序测试决定最终可执行性。若 RM 选出的候选测试失败，系统应让其他候选继续接受测试，而不是直接交付。

代码候选的验证至少要看能否解析、编译、通过公开与隐藏测试、运行时资源和环境条件。字符串相似度、注释长度或解释流畅度都不能替代执行结果。还要考虑非确定性、依赖版本、超时和测试覆盖；候选可能只在当前样例上通过，换输入或改变顺序就失败。

### 4.12.3 失败归因

案例中至少有：

1. 检索错误；
2. OCR 错误；
3. 条件判断错误；
4. 计算错误；
5. 引用错配；
6. verifier 偏差；
7. 权限或执行环境错误。

每一种失败都需要对应的数据和指标。把所有问题归因给 reward model 没有帮助。

## 4.13 最小可运行实验：RM 重排与程序验证

下面的 demo 用五道 toy case 比较：

1. greedy：直接取每道题的第一个候选；
2. rm_rerank：只按 reward model 分数选择；
3. hybrid_verifier：优先程序验证，再看步骤分数和 RM 分数；
4. pairwise accuracy、hard negative accuracy、ECE 和下游选择；
5. 一个 hard negative 被 RM 选错、但混合验证器救回的案例。

先从 `water_tank` 这一题读起：正确答案是 10；答案 12 的 RM 分数为 0.62，程序检查失败；答案 10 的 RM 分数为 0.84，程序检查和步骤标签都通过；答案 8 的 RM 分数最低。`program_pass` 与 `steps` 在这份教学数据里是预先写好的检查结果，代码并没有真的计算水箱流量或执行代码测试。`hybrid_select` 按“程序通过、步骤正确比例、RM 分数”依次排序，展示多个信号如何参与选择。

分数和 token 都是人为构造值，不代表真实 reward model 的概率。代码先校验 case、候选、步骤、分数和 token 的数据契约；没有比较对、hard negative 或成功候选时，指标返回 `None`，而不是伪造 0。它演示的是候选选择与指标统计，不是 verifier 训练或生产环境的完整实现。

代码状态：已验证（2026-11-12，Python 3.12.9，标准库）

~~~python
import math


cases = [
    {
        "id": "water_tank",
        "gold": "10",
        "candidates": [
            {
                "answer": "12",
                "rm_score": 0.62,
                "steps": [True, False],
                "program_pass": False,
                "hard_negative": True,
                "tokens": 46,
            },
            {
                "answer": "10",
                "rm_score": 0.84,
                "steps": [True, True, True],
                "program_pass": True,
                "hard_negative": False,
                "tokens": 55,
            },
            {
                "answer": "8",
                "rm_score": 0.31,
                "steps": [False],
                "program_pass": False,
                "hard_negative": False,
                "tokens": 40,
            },
        ],
    },
    {
        "id": "distractor_math",
        "gold": "12",
        "candidates": [
            {
                "answer": "111",
                "rm_score": 0.91,
                "steps": [True, False, False],
                "program_pass": False,
                "hard_negative": True,
                "tokens": 62,
            },
            {
                "answer": "12",
                "rm_score": 0.78,
                "steps": [True, True, True],
                "program_pass": True,
                "hard_negative": False,
                "tokens": 58,
            },
            {
                "answer": "99",
                "rm_score": 0.28,
                "steps": [False],
                "program_pass": False,
                "hard_negative": False,
                "tokens": 43,
            },
        ],
    },
    {
        "id": "code_loop",
        "gold": "pass",
        "candidates": [
            {
                "answer": "fail",
                "rm_score": 0.40,
                "steps": [True, False],
                "program_pass": False,
                "hard_negative": False,
                "tokens": 50,
            },
            {
                "answer": "pass",
                "rm_score": 0.73,
                "steps": [True, True],
                "program_pass": True,
                "hard_negative": False,
                "tokens": 65,
            },
            {
                "answer": "pass",
                "rm_score": 0.69,
                "steps": [True, True, True],
                "program_pass": True,
                "hard_negative": False,
                "tokens": 70,
            },
        ],
    },
    {
        "id": "logic_grid",
        "gold": "blue",
        "candidates": [
            {
                "answer": "red",
                "rm_score": 0.66,
                "steps": [True, False],
                "program_pass": False,
                "hard_negative": True,
                "tokens": 45,
            },
            {
                "answer": "blue",
                "rm_score": 0.71,
                "steps": [True, True],
                "program_pass": True,
                "hard_negative": False,
                "tokens": 50,
            },
            {
                "answer": "green",
                "rm_score": 0.38,
                "steps": [False],
                "program_pass": False,
                "hard_negative": False,
                "tokens": 39,
            },
        ],
    },
    {
        "id": "capital_lookup",
        "gold": "tokyo",
        "candidates": [
            {
                "answer": "tokyo",
                "rm_score": 0.80,
                "steps": [True],
                "program_pass": True,
                "hard_negative": False,
                "tokens": 18,
            },
            {
                "answer": "kyoto",
                "rm_score": 0.58,
                "steps": [False],
                "program_pass": False,
                "hard_negative": True,
                "tokens": 32,
            },
            {
                "answer": "tokyo",
                "rm_score": 0.79,
                "steps": [True],
                "program_pass": True,
                "hard_negative": False,
                "tokens": 20,
            },
        ],
    },
]


def validate_cases(items):
    if not isinstance(items, list) or not items:
        raise ValueError("cases must be a non-empty list")
    seen_ids = set()
    for case in items:
        required_case = {"id", "gold", "candidates"}
        if not isinstance(case, dict) or set(case) != required_case:
            raise ValueError("case schema is invalid")
        if (
            not isinstance(case["id"], str)
            or not case["id"]
            or case["id"] in seen_ids
        ):
            raise ValueError("case ids must be unique non-empty strings")
        seen_ids.add(case["id"])
        if not isinstance(case["gold"], str) or not case["gold"]:
            raise ValueError("gold must be a non-empty string")
        candidates = case["candidates"]
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("each case needs non-empty candidates")
        for candidate in candidates:
            required_candidate = {
                "answer",
                "rm_score",
                "steps",
                "program_pass",
                "hard_negative",
                "tokens",
            }
            if (
                not isinstance(candidate, dict)
                or set(candidate) != required_candidate
            ):
                raise ValueError("candidate schema is invalid")
            if (
                not isinstance(candidate["answer"], str)
                or not candidate["answer"]
            ):
                raise ValueError("candidate answer must be non-empty")
            score = candidate["rm_score"]
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
            ):
                raise ValueError("rm_score must be finite and in [0, 1]")
            if isinstance(score, float) and not math.isfinite(score):
                raise ValueError("rm_score must be finite and in [0, 1]")
            if not 0 <= score <= 1:
                raise ValueError("rm_score must be finite and in [0, 1]")
            steps = candidate["steps"]
            if (
                not isinstance(steps, list)
                or not steps
                or any(not isinstance(step, bool) for step in steps)
            ):
                raise ValueError("steps must be a non-empty boolean list")
            if not isinstance(candidate["program_pass"], bool):
                raise TypeError("program_pass must be boolean")
            if not isinstance(candidate["hard_negative"], bool):
                raise TypeError("hard_negative must be boolean")
            tokens = candidate["tokens"]
            if (
                isinstance(tokens, bool)
                or not isinstance(tokens, int)
                or tokens < 0
            ):
                raise ValueError("tokens must be a non-negative integer")


def is_correct(case, candidate):
    return candidate["answer"] == case["gold"]


def rm_select(case):
    if not case["candidates"]:
        raise ValueError("cannot select from empty candidates")
    return max(
        enumerate(case["candidates"]),
        key=lambda item: (item[1]["rm_score"], -item[0]),
    )[1]


def hybrid_select(case):
    if not case["candidates"]:
        raise ValueError("cannot select from empty candidates")
    return max(
        case["candidates"],
        key=lambda candidate: (
            candidate["program_pass"],
            sum(candidate["steps"]) / len(candidate["steps"]),
            candidate["rm_score"],
        ),
    )


def accuracy(selector):
    if not cases:
        raise ValueError("cases must be non-empty")
    return sum(is_correct(case, selector(case)) for case in cases) / len(cases)


def pairwise_accuracy():
    wins = 0
    total = 0
    for case in cases:
        correct = [
            candidate
            for candidate in case["candidates"]
            if is_correct(case, candidate)
        ]
        wrong = [
            candidate
            for candidate in case["candidates"]
            if not is_correct(case, candidate)
        ]
        for good in correct:
            for bad in wrong:
                total += 1
                wins += good["rm_score"] > bad["rm_score"]
    return wins / total if total else None


def hard_negative_accuracy():
    outcomes = []
    for case in cases:
        correct_candidates = [
            candidate
            for candidate in case["candidates"]
            if is_correct(case, candidate)
        ]
        hard_negatives = [
            candidate
            for candidate in case["candidates"]
            if candidate["hard_negative"]
        ]
        if not hard_negatives:
            continue
        if hard_negatives and not correct_candidates:
            raise ValueError(
                "a hard negative requires at least one correct candidate"
            )
        best_correct = max(
            candidate["rm_score"] for candidate in correct_candidates
        )
        for candidate in hard_negatives:
            outcomes.append(candidate["rm_score"] < best_correct)
    return sum(outcomes) / len(outcomes) if outcomes else None


def calibration_ece():
    bins = [(0.0, 0.5), (0.5, 0.75), (0.75, 1.0)]
    total = sum(len(case["candidates"]) for case in cases)
    if total == 0:
        return None, []
    ece = 0.0
    details = []
    for lo, hi in bins:
        bucket = [
            (candidate["rm_score"], is_correct(case, candidate))
            for case in cases
            for candidate in case["candidates"]
            if lo <= candidate["rm_score"] < hi
            or (hi == 1.0 and candidate["rm_score"] == 1.0)
        ]
        if not bucket:
            continue
        confidence = sum(score for score, _ in bucket) / len(bucket)
        accuracy_value = sum(ok for _, ok in bucket) / len(bucket)
        gap = abs(confidence - accuracy_value)
        ece += len(bucket) / total * gap
        bin_label = f"[{lo},{hi}]" if hi == 1.0 else f"[{lo},{hi})"
        details.append(
            (bin_label, round(confidence, 3), round(accuracy_value, 3), len(bucket))
        )
    return round(ece, 3), details


validate_cases(cases)
all_steps = [
    ok
    for case in cases
    for candidate in case["candidates"]
    for ok in candidate["steps"]
]
rm_failures = [
    case["id"]
    for case in cases
    if not is_correct(case, rm_select(case))
]
hybrid_rescues = [
    case["id"]
    for case in cases
    if not is_correct(case, rm_select(case))
    and is_correct(case, hybrid_select(case))
]
ece, ece_bins = calibration_ece()
total_tokens = sum(
    candidate["tokens"]
    for case in cases
    for candidate in case["candidates"]
)
hybrid_correct_count = sum(
    is_correct(case, hybrid_select(case))
    for case in cases
)

report = {
    "greedy_accuracy": round(
        sum(is_correct(case, case["candidates"][0]) for case in cases)
        / len(cases),
        3,
    ),
    "rm_rerank_accuracy": round(accuracy(rm_select), 3),
    "hybrid_verifier_accuracy": round(accuracy(hybrid_select), 3),
    "pairwise_accuracy": round(pairwise_accuracy(), 3),
    "hard_negative_accuracy": round(hard_negative_accuracy(), 3),
    "process_step_accuracy": round(sum(all_steps) / len(all_steps), 3),
    "rm_ece": ece,
    "ece_bins": ece_bins,
    "rm_failures": rm_failures,
    "hybrid_rescues": hybrid_rescues,
    "total_tokens": total_tokens,
    "tokens_per_hybrid_correct": (
        round(total_tokens / hybrid_correct_count, 3)
        if hybrid_correct_count
        else None
    ),
}

assert report["greedy_accuracy"] == 0.2
assert report["rm_rerank_accuracy"] == 0.8
assert report["hybrid_verifier_accuracy"] == 1.0
assert report["pairwise_accuracy"] == 0.9
assert report["hard_negative_accuracy"] == 0.75
assert report["rm_ece"] == 0.165
assert report["total_tokens"] == 693

for key, value in report.items():
    print(f"{key}={value}")
~~~

预期输出：

~~~text
greedy_accuracy=0.2
rm_rerank_accuracy=0.8
hybrid_verifier_accuracy=1.0
pairwise_accuracy=0.9
hard_negative_accuracy=0.75
process_step_accuracy=0.679
rm_ece=0.165
ece_bins=[('[0.0,0.5)', 0.343, 0.0, 4), ('[0.5,0.75)', 0.665, 0.5, 6), ('[0.75,1.0]', 0.824, 0.8, 5)]
rm_failures=['distractor_math']
hybrid_rescues=['distractor_math']
total_tokens=693
tokens_per_hybrid_correct=138.6
~~~

这个实验应这样解读：

1. RM 重排在这组构造样本上高于 greedy，但它被 distractor_math 的 hard negative 误导。
2. 混合验证器使用程序通过结果和过程分数，救回了 RM 选错的样本。
3. pairwise accuracy 和 hard negative accuracy 描述 verifier 的局部能力，不等于下游选择准确率。
4. 把构造的 rm_score 暂当置信度代入固定分桶 ECE，结果为 0.165；这只是展示计算方式，不是 reward model 的概率校准实测。
5. 五题都被混合选择器答对，故生成 token 账本为 $693/5=138.6$ tokens/正确案例；它不包含实际 GPU、程序执行、缓存和人工复核成本。

## 4.14 怎样设计 verifier 实验

### 4.14.1 先固定候选生成器

先冻结 generator 的模型版本、提示、温度、工具、候选数量和停止规则，并保存每题产生的候选。比较两个 verifier 时让它们看同一批候选；若必须各自生成候选，就把结果解释为整套系统的比较，不能把差异单独归因给 verifier。也要按任务来源划分训练、调参和最终评估集，避免同题或近重复候选泄漏。

### 4.14.2 同时看局部和下游

局部指标包括 pairwise、hard negative、ECE 和步骤准确率；下游指标包括 top-1 选择、最终任务成功率、单位成功成本和拒答质量。水箱题可以检查答案与步骤；合同付款要额外看证据是否对应已验收条款、错误付款候选是否被拦截；代码题要看测试是否找出真实缺陷。把这些结果按风险和错误类型分层，不能只报一个平均数。

### 4.14.3 让 hard negative 接近真实错误

从真实 generator 采样错误候选，按错误类型分层：单位、正负号、把计划当验收、漏引用、边界、格式、工具参数和安全约束。合同付款的典型 hard negative 是计算正确、但把尚未验收的里程碑计入金额；水箱题则可以是过程写得完整、却把流入与流出相加。每类错误都要有正确对照和可复核的标签。静态容易负例只能作为起点。

### 4.14.4 做长度和格式消融

将正确与错误候选改写成相近长度和相同格式，再测 verifier；也可以对同一答案做多种格式改写。若控制长度和格式后分数差异显著下降，说明原模型可能依赖表面线索。比较时要确保改写没有改变答案、证据或任务条件。

### 4.14.5 观察 verifier 版本漂移

生成器升级、提示变化、温度变化和工具接入都会改变候选分布；合同条款或验收流程改变时，任务契约本身也变了。验证器需要在新候选和新规则上回归，不应只依赖旧验证集。保留高分错例、校准变化、拒答和人工升级率，方便定位是候选分布、验证逻辑还是业务规则发生变化。

面试时可以按这个顺序回答 verifier 方案：先说明任务成功条件和必须保留的证据；再说明候选来自哪个固定 generator；接着解释程序规则、学习评分器和人工复核分别负责什么；最后给出 top-1、错误切片、拒答、成本与权限门禁。若面试官追问 reward hacking，就说明怎样用真实 hard negative、独立下游指标和新版本回归发现“分数上升但业务结果变差”。

## 4.15 安全与权限

### 4.15.1 高分不是执行许可

模型或 verifier 认为某个工具动作合理，不代表它拥有执行权限。权限系统应独立于语言评分器。

验证器给出高分，只说明候选在当前测试和评分规则下没有被拒绝，不构成执行许可。系统应把评分模块与权限模块分离：评分输出候选排序和证据，执行器独立检查用户身份、作用域、确认和幂等。高风险动作还需要人工复核和回滚安排，不能由模型或评分器的自信语气替代。

### 4.15.2 程序 verifier 的沙箱

运行候选代码需要隔离文件、网络、进程和资源。测试器应有超时、输出上限和可撤销环境。

运行候选代码的沙箱应限制网络、凭证、文件系统写范围、进程数、CPU、内存和运行时间，并在每次任务后清理环境。静态检查、提示词约束或普通容器都不等于强隔离；测试器本身也可能被候选修改，所以测试脚本和评分逻辑应放在受保护路径。沙箱边界要按威胁模型验证，而不是假定默认安全。

### 4.15.3 高风险候选的多重证据

付款、删除、权限变更和外部消息应要求结构化参数、独立规则、权限检查和必要人工确认。不能用一个 reward 分数代替多重证据。

高风险候选需要多种相互独立的证据，例如隐藏测试、静态检查、人工审查、外部权威数据和变更审批。多个来源如果共享同一个模型或同一份训练数据，它们的一致不构成独立确认。应明确每项证据能证明什么、谁负责复核、失败时如何回滚，并把结果记录到可追溯的审计日志。

### 4.15.4 不确定状态

当 verifier 分数低、候选冲突或工具结果异常时，返回不确定或请求复核比强行选一个答案更可靠。拒绝交付也是系统行为的一部分，应单独评估拒答是否恰当。

验证器超时、工具不可用、证据版本冲突或测试未跑完时，状态应记为 unknown 或未完成，而不是 0 分或通过。系统需要决定是等待、重试、降级还是转人工，并保留未知原因。把未知压成失败会误导训练和路由，把未知当成成功则可能直接触发错误动作。

## 4.16 常见误区

### 误区一：Verifier 分数就是事实概率

除非经过校准和任务验证，否则分数只是排序信号或代理目标。

### 误区二：Pairwise accuracy 高就一定能选对

pairwise 只测成对比较，真实列表中的最高分选择可能受到候选数量、相关性和分数尺度影响。

### 误区三：Process verifier 能保证整条链正确

局部步骤正确不保证全局约束满足，步骤切分和标签也可能有偏差。

### 误区四：程序验证总是可靠

测试集覆盖、执行环境、断言和资源限制都可能有问题。程序验证需要测试和安全审计。

### 误区五：Reward model 越通用越好

更宽的目标会混合正确性、风格、帮助性和安全，可能导致目标冲突。应拆分分数并明确使用场景。

### 误区六：只要加入 hard negative 就不会 reward hacking

hard negative 只能覆盖已知攻击面。生成器和评分器持续博弈，数据、规则和独立评估需要持续更新。

## 4.17 小练习

### 练习一：定义三种 verifier

为数学答案、代码函数和合同引用分别写出 outcome verifier 的输入、输出、边界和失败状态。

### 练习二：比较 pointwise 与 pairwise

构造一个包含两个正确表达和三个错误表达的候选集合，说明 pointwise 标签和 pairwise 偏好各自如何组织。

### 练习三：设计 hard negative

为一个算术题写出格式整齐但算错、过程正确但结论格式错、引用存在但不支持结论的三个 hard negative。

### 练习四：校准分析

将 verifier 分数分成三个区间，计算每个区间的真实准确率和 ECE。说明为什么排序正确不代表概率校准。

### 练习五：候选分布偏移

用两个不同 temperature 生成候选，比较旧 verifier 在低温和高温候选上的 top-1 选择准确率。

### 练习六：程序验证安全

列出运行模型生成代码时需要限制的五类资源，并设计超时、异常和人工复核策略。

## 4.18 本章总结

Verifier 和 reward model 把“提出候选”和“判断候选”分开，是 reasoning 系统的重要组成部分，但它们本身也需要被验证。

本章的关键关系是：

1. outcome verifier 检查最终结果，process verifier 检查中间步骤，programmatic verifier 执行明确约束。
2. reward model 学习代理目标，可以作为 learned verifier，但不等于任务真值。
3. pointwise、pairwise 和 listwise 分别对应单候选判断、两候选比较和列表排序。
4. hard negative 和真实 generator 候选分布决定了验证器评估是否有意义。
5. pairwise、top-1、校准和下游成功率是不同指标，不能互相替代。
6. 长度、格式、自信语气和训练集模式都可能造成 verifier 偏差。
7. 程序验证更适合可执行约束，但仍受测试覆盖和沙箱安全限制。
8. 高分候选不是执行许可；高风险动作需要权限、规则、工具和必要人工确认。
9. verifier 应允许不确定状态，而不是在证据不足时强行选择。

下一章进入[过程监督](05-process-supervision.md)，继续讨论如何给中间步骤标注、如何处理多种正确过程，以及 PRM 如何参与训练和搜索；搜索中的评分与剪枝见[第六章](06-search与tree-of-thought.md)。

## 4.19 资料索引

以下链接优先保留原始论文和评估资料。复现实验时记录候选生成器、候选数量、负例来源、评分器版本、阈值和下游任务。

1. Training Verifiers to Solve Math Word Problems：<https://arxiv.org/abs/2110.14168v2>
2. Let's Verify Step by Step：<https://arxiv.org/abs/2305.20050v1>
3. Training language models to follow instructions with human feedback（InstructGPT）：<https://arxiv.org/abs/2203.02155v1>
4. Learning to Summarize from Human Feedback：<https://arxiv.org/abs/2009.01325v3>
5. RewardBench：<https://arxiv.org/abs/2403.13787v2>
6. Evaluating Large Language Models Trained on Code（HumanEval）：<https://arxiv.org/abs/2107.03374v2>
7. Rethinking Verification for LLM Code Generation: From Generation to Testing：<https://arxiv.org/abs/2507.06920v2>
8. ImpossibleBench: Measuring LLMs' Propensity of Exploiting Test Cases：<https://proceedings.iclr.cc/paper_files/paper/2026/hash/ca688eb14e29701a11bdba6633186328-Abstract-Conference.html>
9. LLMs Gaming Verifiers: RLVR can Lead to Reward Hacking：<https://arxiv.org/abs/2604.15149v1>
10. Scaling Laws for Reward Model Overoptimization：<https://arxiv.org/abs/2210.10760v1>
11. RewardTrainer（TRL v0.26.0 文档，成对偏好数据与训练日志示例）：<https://huggingface.co/docs/trl/v0.26.0/en/reward_trainer>
12. Reward models, deeper: outcome rewards, process rewards, verifiers（课程讲解材料，可作补充阅读）：<https://mseyfi.github.io/llm-vlm/posttraining/reward-models-deeper-outcome-rewards-process-rewards.html>

论文结果和教学构造分别绑定各自的数据、模型、标注协议与指标；补充课程材料用于理解讲解方式，不取代原始论文核对。本章不把基准分数外推为目标系统的生产表现，也不据此推断未公开的模型内部结构。

## 本章面试题

**Q1：Verifier、reward model 和 generator 的区别是什么？**
回答要点：Generator 产生候选答案、代码或轨迹；verifier 按规则或程序检查候选是否满足约束；reward model 学习人类偏好或代理分数，用于排序或训练。三者可以共享模型或数据，但职责不同：verifier 更接近明确 oracle，reward model 更像学到的偏好估计，不能互相替代。

**Q2：结果验证器、过程验证器和程序验证器分别适合什么？**
回答要点：结果验证器检查最终答案，适合数学等价、单元测试和 schema；过程验证器检查中间步骤，适合定位第一处错误和指导搜索；程序验证器把约束交给确定性程序，适合可执行规范和硬约束。它们各有覆盖盲点，通常需要组合并保留未知状态。

**Q3：排序指标和校准指标为什么不能混用？**
回答要点：排序指标如 AUC、NDCG 或 pairwise accuracy 只关心正确候选排在错误候选前；校准指标如 Brier、ECE 和可靠性曲线关心分数能否解释为概率。用于选择候选时排序更重要，用于阈值、拒答或路由时校准更重要；一个模型可能排序好但校准差。

**Q4：Hard negative 对 verifier 和 reward model 为什么重要？**
回答要点：随机负例往往太容易区分，模型只学会表面特征。Hard negative 是格式正确、部分步骤正确或看似合理但关键结论错误的候选，能迫使评分器学习约束和证据。构造时要保证错误类型清晰、标签可靠，并保留多种正确解，避免把非标准但正确的路径误标为负例。

**Q5：为什么选择和执行必须分离？**
回答要点：选择器只判断哪个候选项更好，执行器才决定动作是否合法。即使候选被评高分，也要检查身份、权限、参数、幂等、审批和外部状态；二者混在一起会让评分器或模型直接触发副作用。分离后可以分别评估选择准确率、策略拒绝率和执行事故。

**Q6：评分器常见的偏差有哪些，如何缓解？**
回答要点：包括格式偏差、长度偏差、自信语气偏差、训练集模式偏差和位置偏差。缓解方法有格式/语气反事实、盲评、位置交换、独立测试集、错误标签审计和校准。关键是用与训练分布不同的样本检查评分器是否真的按内容评分，而不是只按表面特征。

**Q7：验证器的成本和缓存应如何设计？**
回答要点：验证器调用可能比生成更贵，尤其是多测试、沙箱或工具验证。可以缓存结果，但缓存键要包含模型、输入、候选、上下文、工具权限、测试版本和环境；缓存失效或状态未知时必须重新验证。评估要同时记录验证次数、延迟、成本和缓存命中率。

**Q8：怎样防止评分器被 reward hacking？**
回答要点：使用独立测试、隐藏约束、反事实样本、多样化负例和人工抽查，避免只优化单一格式或公开样例。高风险动作需要多重证据和独立权限检查；训练中定期比较验证器分数与真实任务结果，出现分数升、质量不升时先修评分器。
