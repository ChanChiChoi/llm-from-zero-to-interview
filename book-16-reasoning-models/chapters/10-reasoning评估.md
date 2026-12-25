# 第 10 章：Reasoning 评估：从一个分数到可解释证据

Reasoning model 的评估不能只回答“最终答案对不对”。我们还需要知道：模型是否按题目条件给出正确行为，过程证据是否支持结论，换一种题面后是否仍然有效，评测数据是否可能出现在训练中，是否使用了更多推理时计算，选择器是否把正确候选选了出来，以及这个提升是否稳定、可复现、值得相应成本。

本章把当前上线版本称为 **baseline**，把准备上线的新版本称为 **candidate**；benchmark 是一组事先准备、按明确规则判分的任务。评估要回答的实际问题是：candidate 在哪些任务上比 baseline 好，哪些地方退化，增加了多少计算和运行成本，现有证据够不够支持发布。

一个平均准确率可以很高，却掩盖证明题全错、简单题回归、变体崩溃或被污染样本抬分。一个模型也可能在候选池中生成了正确答案，却被 verifier 选错；另一个模型的分数提升可能只是用了更多采样、搜索和工具调用。若不把这些因素拆开，评估报告看起来精确，结论却无法解释。

本章从评估对象开始，逐步建立任务契约、答案指标、过程指标、变体和鲁棒性、污染审计、推理时计算公平比较、配对统计、人工与模型评审、成本账本和完整报告结构。最后的 demo 使用六个教学样本，故意制造污染、过程错误、变体失败、简单题回归和小样本统计不稳定，让读者看到为什么评估报告必须保留失败证据。

## 10.0 本章导读与资料边界

### 10.0.1 一个平均分提升但结论仍不稳的例子

假设一个 baseline 在六道题上答对两道，candidate 答对四道。平均准确率从 `0.333` 上升到 `0.667`，这看起来是明显提升。但进一步查看会发现：

- candidate 在一条可能出现在训练材料里的数学题上答对，但把数字改掉后的题仍然答错；
- 证明题高难组（按题型划分的一个切片）仍然是零准确率；
- 一道原本简单且答对的题被 candidate 改错；
- 过程步骤准确率只有 `0.722`；
- 第一处错误定位只有 `0.667`；
- 六道题反复重抽得到的区间跨过零，样本太少，不能把提升说成稳定结论（第九节会解释这种重采样）。

这不是说 candidate 没有进步，而是说“平均分提升”只回答了一个问题。完整评估还要告诉读者提升来自哪些样本、是否迁移到变体、是否损伤其他切片、过程是否可靠、统计不确定性多大以及成本增加了多少。

把六个样本逐个展开，差异会更清楚。`d_i` 表示 candidate 相对 baseline 的单题正确率变化：修复旧错记 `+1`，退化记 `−1`，其余为 `0`。

表中的“切片”是按任务类型或难度划分的小组；“变体”是只修改原题一个关键条件、并重新确认正确答案的测试题。

| 样本 | 切片 | baseline | candidate | 变体正确 | 污染风险 | `d_i` |
|---|---|---:|---:|---:|---:|---:|
| `math_easy` | math | 对 | 对 | 对 | 否 | 0 |
| `math_contam` | math | 错 | 对 | 错 | 是 | +1 |
| `logic_distractor` | logic | 错 | 对 | 错 | 否 | +1 |
| `code_hidden` | code | 错 | 对 | 对 | 否 | +1 |
| `proof_hard` | proof | 错 | 错 | 错 | 否 | 0 |
| `simple_regression` | simple | 对 | 错 | 错 | 否 | −1 |

所以 baseline 是 `2/6=0.333`，candidate 是 `4/6=0.667`；配对差值为 `[0,1,1,1,0,−1]`，合计 `2`，配对提升是 `2/6=0.333`。变体只有 `2/6=0.333` 正确，candidate 的原题—变体下降量也是 `2/6=0.333`。后文的 demo 使用同一组输入，继续计算过程、污染和成本指标；六题只为教学，不能代表真实模型的总体表现。

### 10.0.2 初学者视角：评估究竟在比较什么

初学者可以把一次评估理解为四个问题：

1. 给 baseline 和 candidate 同一批题，按同一判分规则检查，分别答对多少。
2. 只改题目中的一个关键条件，它是否跟着改答案；无关条件变化时答案是否保持。
3. 答案对时，依据、步骤和工具动作是否也符合任务要求。
4. 为了得到这些结果，candidate 多用了多少候选、token、工具、时间和费用。

后面各节会沿用表 0.1 的六条教学记录。它展示了“平均分上升”如何同时伴随变体失败、简单题退化、污染风险和过程问题。真实项目可以把同一检查路线放到第十三节的合同证据助手上。

### 10.0.3 专家视角：评估至少有三层对象

这四个问题背后有三种不同的比较对象：

- **模型本身**：固定数据、提示和预算后，换成 candidate 是否更常给出正确结果。
- **推理策略**：同一个模型多生成几个答案、用 verifier 选答案、继续搜索或调用工具后，系统是否变好。
- **上线系统**：真实请求下是否满足延迟、权限、成本和失败处理要求。

模型本身和策略投入可能同时变化。若 candidate 生成 64 个答案、调用 verifier 三轮并搜索网页，而 baseline 只生成一次，分数差不能直接归因于模型能力。报告要把模型版本、策略和预算分开记。

### 10.0.4 资料与证据边界

不同评测集把“推理”落在不同任务单位上，读分数前要先确认它测的对象。HELM 用多场景和多指标组织评估；BIG-bench 汇集不同团队贡献的任务；MMLU 覆盖多学科选择题，GPQA 则由领域专家编写高难科学问题。[HELM](https://arxiv.org/abs/2211.09110v2)、[BIG-bench（arXiv v3）](https://arxiv.org/abs/2206.04615v3)、[MMLU](https://arxiv.org/abs/2009.03300v3) 与 [GPQA](https://arxiv.org/abs/2311.12022v1) 因任务构造不同，不能合并成单一的通用推理量尺。

代码任务也跨越不同层级：[LiveCodeBench（arXiv v2）](https://arxiv.org/abs/2403.07974v2) 按竞赛发布时间持续收集题目，并把代码生成、修复和执行预测纳入评估；[SWE-bench（arXiv v3）](https://arxiv.org/abs/2310.06770v3) 让系统在真实 Python 仓库中处理 issue 和补丁。更新时间可以减少一部分静态题库暴露，但不保证样本未进入训练数据；仓库级结果还依赖测试、运行环境和 harness。它们不能用同一 pass@k 数字直接排序。前一章的 HumanEval、SWE-bench 和执行指标同样各有不同任务单位。

下面的对照表只用于定位评估对象，不表示这些 benchmark 已经覆盖各自领域的全部构念。

| 评估入口 | 主要任务单位 | 适合观察 | 主要边界 |
|---|---|---|---|
| HELM / BIG-bench | 多场景、多任务集合 | 指标和任务切片是否覆盖目标问题 | 汇总取决于场景选择、任务权重和版本 |
| MMLU / GPQA | 多学科或专家编写的选择题 | 固定答案集上的知识与解题表现 | 选择题格式、公开样本和题目质量都影响解释 |
| LiveCodeBench | 按发布时间收集的竞赛题 | 代码生成、修复和执行类能力 | 固定某次数据快照；时间更新不等于污染免疫 |
| SWE-bench | 真实仓库中的 issue 与补丁 | 仓库理解、修改和测试执行 | 结果绑定仓库版本、测试、环境和 agent scaffold |

EleutherAI 的 [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 和旧版 [OpenAI Evals 代码仓库](https://github.com/openai/evals)可以作为实现参考；旧代码只说明对应 commit 如何运行任务，不代表当前有可调用的 Evals 服务，也不能自动证明数据、判分规则或模型结论有效。正式比较应同时记录 benchmark 版本和 harness commit。

落到产品评估时，成功标准要写成可检查的任务结果。Anthropic 的评估指南以具体指标、baseline、留出集、边界样本、延迟和价格为例；NIST AI RMF 的 Measure 部分强调不确定性、benchmark 对照和可复核记录。这些是流程参考，不是通用的 reasoning 分数或产品认证。[Anthropic 评估指南](https://platform.claude.com/docs/en/test-and-evaluate/develop-tests)；[NIST AI RMF Measure](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/)。OpenAI Evals API 和 dashboard 已于 2026-11-30 关闭；复用旧评估时应按当前迁移说明核对可运行的工具，而不能把旧接口当作现行服务。[迁移说明](https://developers.openai.com/api/docs/guides/evals)。

本章的公式是评估定义，代码和数字是教学构造。论文、数据集、评估框架、模型产品说明和目标系统实测属于不同证据等级；正文不把它们混写成同一种事实。

## 10.1 评估对象：从题目到证据记录

### 10.1.1 评估样本的完整表示

先看合同计算器的一条测试记录：输入是“金额 100，折扣 10%，税率 8%”，参考结果是 97.2；把税率改为 5% 后，变体结果应为 94.5。记录还保存模型输出、它引用的合同页、计算步骤、题目类别、旧版本混入风险，以及本次运行的候选数和工具数。这样一条记录能回答的不只是“最终数字对没对”，也包括依据对不对、条件改变后有没有重新计算、为此用了多少资源。

把这些信息抽象成一条评估记录时，输入、参考结果、变体、候选、过程、步骤标签、任务类别、风险和预算分别记为 $x_i$、$y_i^\star$、$V_i$、$P_i$、$z_i$、$q_i$、$g_i$、$r_i$ 和 $b_i$：

~~~math
e_i=(x_i,y_i^\star,V_i,P_i,z_i,q_i,g_i,r_i,b_i)
~~~

对应关系如下：

- `x_i` 是原题、输入或任务规格；
- `y_i^star` 是答案、答案等价类或任务 oracle；
- `V_i` 是由原题生成的变体和反事实集合；
- `P_i` 是模型生成的候选集合；
- `z_i` 是被评估的过程、工具轨迹或中间状态；
- `q_i` 是步骤正确性、相关性或证据支持标签；
- `g_i` 是题型、难度、语言、领域、长度等切片标签；
- `r_i` 是污染、泄漏、格式异常和评估争议等风险标记；
- `b_i` 是采样、token、搜索、verifier 和工具预算。

如果没有任务类别，平均分无法定位短板；没有风险标记，污染样本可能被当作普通正确样本；没有预算，无法公平比较推理策略；没有变体，无法检查模型是否只会原题。

### 10.1.2 三种“正确”

评估中常见三种正确性：答案正确、过程正确和任务完成正确。数学答案可以是数值或表达式，过程正确要求每一步满足前提和变换，任务完成正确还可能要求单位、格式、引用、权限和工具状态都符合契约。

代码任务中，程序通过测试不等于解释正确；文档问答中，答案文字正确不等于引用页码支持了该答案；工具 agent 中，最终状态正确不等于中间执行没有越权。评估对象要明确自己测的是哪一层。

### 10.1.3 评估声明的强度

“模型在某 benchmark 上得分高”是较弱声明；“模型在未见题型、变体和独立工具环境上稳定”是更强声明；“模型在真实工作流中安全、低成本且可回滚”则还需要系统和运营证据。一个评测集的好成绩只能支持它覆盖到的声明，不能自动外推到更强结论。

可以把报告里的每个结论写成 `任务范围 + 数据切分 + 预算 + 指标 + 不确定性 + 证据来源`，避免用一句“推理能力提升”覆盖多个不同命题。

### 10.1.4 评估 oracle

判分规则（oracle）就是“什么情况算对”的明文定义。封闭答案题可以用精确匹配、数值容差、符号等价或程序验证；开放题可以用评分标准（rubric）、多个标注者、参考证据和人工复核。判分规则不是天然真理：参考答案可能遗漏等价表达，程序检查器可能覆盖不全，LLM judge（用来评分的语言模型）可能偏好长文本，人工标注也可能存在分歧。

每个 oracle 都应记录适用范围、已知盲点和拒判策略。评估器无法判断时，宁可返回“不确定”并进入人工抽样，也不要把不确定样本强行标成错误或正确。

## 10.2 评估实验的基本契约

### 10.2.1 固定数据切分

至少区分训练集、开发集、最终测试集、变体集、新任务集和污染审计集。开发集可以用于调 prompt、解析器和 verifier；最终测试集不能反复用于调参；新任务集用于检验时间、来源和题型外推。

按样本随机切分可能把同一模板、同一作者、同一仓库或同一参数族分到两边。比如合同计算任务中，同一合同的 v1 和 v2 不能一份进开发集、另一份进最终测试集，再把后者称为未见任务；更稳妥的做法是按合同、客户或时间窗口切分，并记录选择理由。

面向上线的评估也要在看结果前写出成功标准：哪些字段必须正确、哪些边界不能错、允许的拒答率和延迟是多少。行业评估指南建议标准具体、可测、贴近真实任务，并覆盖边界请求；它也把 baseline、留出数据、响应时间和价格纳入同一份评估计划。[Anthropic 评估指南](https://platform.claude.com/docs/en/test-and-evaluate/develop-tests)。

### 10.2.2 固定 prompt 和解码

评估记录至少包括系统提示、用户模板、few-shot 示例、是否要求过程、答案格式、temperature、top-p、top-k、最大 token、停止词、随机种子和重试规则。只改变一个 prompt 标点而没有记录，可能造成不可解释的分数波动。

如果评估使用自适应路由，路由规则本身也属于实验条件。模型看到的任务难度预测、历史失败和工具状态都应记录，否则别人无法重放同一策略。

### 10.2.3 工具和候选预算

应分别记录候选数、平均输出 token、verifier 调用、搜索节点、工具调用、并发数、平均延迟、P95 延迟和错误重试。工具返回的信息量也可能改变任务难度，不能只写“开启工具”。

### 10.2.4 Baseline 的选择

一个可信比较至少需要：

1. 简单 direct 或 greedy baseline；
2. 使用相同模型和更多推理预算的策略 baseline；
3. 使用相同预算但不同选择器的对照；
4. 对关键切片的已知强基线或人工上限。

没有 direct baseline，无法知道 reasoning 策略带来多少增益；没有预算匹配 baseline，无法判断增益来自计算量还是算法；没有简单题切片，可能看不到策略对低难度任务的伤害。

### 10.2.5 运行环境和版本

模型权重、推理框架、tokenizer、评估脚本、答案 parser、数据版本和硬件都要记录。代码任务还要记录编译器、依赖、测试命令和网络状态；长上下文任务要记录截断、检索、缓存和文档排序。

这些字段影响别人能否复跑同一实验。lm-evaluation-harness 团队对模型评估可复现性的经验总结指出，prompt、实现和 benchmark harness 的细节变化可能带来分数差异，因此报告应同时固定配置、代码版本和统计口径。[经验总结（arXiv v3）](https://arxiv.org/abs/2405.14782v3)并不能保证任何一种协议适用于所有任务，但说明“同名 benchmark”不足以定义同一实验。

还要把模型改动和评估管线改动分开排查。Google 的机器学习工程规则建议独立测试基础设施，并检查训练环境与服务环境的一致性；落到评估，就是用一组已知输入验证 parser、grader、harness 和部署配置，再归因 candidate 与 baseline 的分数差。[Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)是工程实践指南，不是推理 benchmark 的实验结论。

从零搭一套评估时，可以先准备少量人工能判分的样本；如果手头只有产品需求，就把需求改写成代表性输入和预期结果。再固定模型、提示和设置，逐条检查输出是否符合预期，先修正判分规则，再扩大数据量或接入持续集成。[OpenAI 当前迁移说明](https://developers.openai.com/api/docs/guides/evals)给出了这条小样本起步路径；它说明的是该工具迁移时的操作建议，不是唯一评估框架。

## 10.3 最终答案评估

### 10.3.1 精确答案准确率

先看表 0.1：baseline 答对 2 题，candidate 答对 4 题，两边都用同一判分规则，所以答案准确率分别是 $2/6=0.333$ 和 $4/6=0.667$。这项指标的做法很直接：逐题判对或错，再用答对数除以总题数。

令 $N>0$ 为评估样本数，$\hat y_i$ 为模型答案，$y_i^\star$ 为参考答案，$\equiv$ 表示按预先声明的判分规则判断相同；准确率可写成：

~~~math
A_{\mathrm{ans}}=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbb{1}[\hat y_i\equiv y_i^\star]
~~~

式中的指示函数在答案符合判分规则时取 1，否则取 0。评估集为空时，准确率不是 0，而是“没有可计算结果”；正式报告应记为 `NA` 或 `None`，不能用 0 伪装成模型在某个任务上全部答错。

`equiv` 不一定是字符串相等，可以是数字容差、表达式等价、集合相等、代码通过独立测试或结构化字段一致。报告必须说明归一化和容差，否则同一个模型可能因 parser 不同得到不同分数。

表 0.1 给出的 baseline 答案准确率为 `2/6=0.333`，candidate 为 `4/6=0.667`。这个计算只用最终答案字段，不含变体或过程信息。

### 10.3.2 部分得分和任务完成

有些任务不是整题只有一个对错。例如合同助手一次要报出金额、税率、币种和合同页码。样本 A 有 3 个可核验字段、其中 2 个正确；样本 B 有 2 个字段、两个都正确；合在一起是 $4/5=0.8$。这叫字段级支持率，按实际字段数加总，而不是把 A 和 B 的百分比当成两道同等大小的题。

令第 $i$ 个样本含 $m_i$ 个可检查字段，$\hat y_{ij}$ 与 $y_{ij}^\star$ 分别是第 $j$ 个字段的模型值和参考值；全体样本至少有一个可检查字段时，字段级支持率是：

~~~math
A_{\mathrm{field}}=
\frac{\sum_i\sum_{j=1}^{m_i}\mathbb{1}[\hat y_{ij}\text{ satisfies }y_{ij}^\star]
}{\sum_i m_i}
~~~

其中 $m_i$ 是第 $i$ 个样本可检查字段的数量；每个字段按事先写好的判分规则计 1 或 0。

如果字段总数为 0，字段级准确率应记为未定义；如果某个样本没有字段，它可以被保留，但不能贡献一个隐含的 0 分。

字段平均可能被大量容易字段抬高，因此还要报告任务级全对率、关键字段召回和高风险字段错误率。

### 10.3.3 选择性回答和拒答

六道请求中，模型回答了四道，其中三道正确。单看答对数是 `3/6=0.5`，但会混淆“拒答”和“答错”；另报覆盖率 `4/6=0.667` 与回答后的准确率 `3/4=0.75`，才能看出系统少答了两题、答出的题里四分之三正确。

令 $N>0$ 为请求数，$S_t$ 为模型在置信度阈值 $t$ 下选择回答的请求集合，且 $S_t\subseteq\{1,\ldots,N\}$；覆盖率对任意 $S_t$ 都有定义，回答后的准确率仅在 $|S_t|>0$ 时有定义：

~~~math
\mathrm{coverage}(t)=\frac{|S_t|}{N},\qquad
A_{\mathrm{selective}}(t)=
\frac{\sum_{i\in S_t}\mathbb{1}[\hat y_i\equiv y_i^\star]}{|S_t|}
~~~

当 $S_t$ 为空时，覆盖率是 `0`，但选择性准确率没有分母，应记为未定义而不是 `0`；这样可以区分“模型拒答了所有问题”和“模型回答了问题但全部答错”。

高风险系统要观察“少答一些后是否真的更可靠”，以及拒答是否集中在简单题、少数语言或某类用户上。拒答本身也可能错误，例如模型在有充分证据时拒答，造成可用性下降。

当答错代价很高时，还要把拒答的价值写进判分规则：答对 `+1`、答错 `−2`、拒答 `0`。若模型估计自己有 60% 概率答对，回答的期望分是 `$0.6\times1+0.4\times(-2)=-0.2$`，低于拒答的 0。Nature 2026 年研究提出 open-rubric 评估，明确告诉模型错误惩罚，并观察它是否随风险改变拒答行为；现实请求不一定明示错误代价，所以这类实验不能替代真实产品场景评估。[论文](https://doi.org/10.1038/s41586-026-10549-w)

### 10.3.4 代码最终行为

代码评估的最终答案通常是程序行为。需要区分 pass@1、候选池 pass@k、公开测试通过率、隐藏测试通过率、修复后准确率、超时率和安全事件。一个函数级候选通过小测试，不代表它满足完整规格；一个仓库补丁通过局部测试，不代表没有回归。

### 10.3.5 数学和符号等价

数学答案需要处理单位、数值精度、表达式等价、多解和无法确定。`0.5`、`1/2` 和 `50%` 只有在量纲和题目语境允许时才等价；`x=2` 与 `2=x` 通常等价，但 `x=2` 与 `x≈2` 的证据强度不同。答案 parser 的每条归一化规则都应有正例和反例。

## 10.4 过程评估：答案之外的证据

### 10.4.1 步骤准确率

第十四节的六条轨迹共有 18 个步骤，其中 13 个步骤按标注规则正确，所以步骤准确率是 `13/18=0.722`。这比只看最终答案多了一层信息，但它只衡量步骤标签是否符合标注，不证明模型展示的解释就是产生答案的真实内部过程。

令 $L_i$ 为第 $i$ 条轨迹的步骤数，$q_{ij}$ 和 $\hat q_{ij}$ 分别为标注与模型判断的步骤正确性，取值均为 0 或 1；整个评估集至少有一个步骤时，步骤准确率是：

~~~math
A_{\mathrm{step}}=
\frac{\sum_i\sum_{j=1}^{L_i}\mathbb{1}[\hat q_{ij}=q_{ij}]}
{\sum_i L_i}
~~~

没有步骤的任务不应被强行计成步骤准确率 0；应从这个指标中排除并单独报告，或者将结果记为未定义。步骤标签的定义也要固定；这里统计的是模型判断与标注是否一致，不是解释文字是否流畅。

这个指标容易被大量简单正确步骤抬高。应同时报告错误步骤召回、相关性、按步骤位置分组的结果，以及没有错误样本上的误报率。

### 10.4.2 第一处错误

六条轨迹里有三条确实出现错误步骤。模型在其中两条找对了第一处错误，所以这项准确率是 `2/3=0.667`；另外三条没有错误的轨迹不应塞进这个分母。

令 $E$ 为至少含一条真实错误步骤的轨迹集合，$e_i^\star$ 与 $\hat e_i$ 分别为第 $i$ 条轨迹的标注与预测错误位置，均从第 1 步开始编号；若 $|E|>0$，第一处错误准确率是：

~~~math
A_{\mathrm{first}}=
\frac{1}{|E|}
\sum_{i\in E}\mathbb{1}[\hat e_i=e_i^\star]
~~~

如果评估集没有任何真实错误轨迹，这个准确率未定义，而不是 0。Python 列表索引通常从 0 开始，因此数据 schema 要说明如何转换；无错误轨迹用 `None` 或 `no_error` 表示，不能和整数位置混在一起。第一处错误有修复价值，因为它能区分根因与被错误前提带偏的后续步骤。

### 10.4.3 过程支持最终答案吗

答案正确、过程错误的样本会制造假成功；答案错误、过程大部分正确的样本可能是格式、单位或最后一步计算错误。可以把轨迹拆成“关键事实、关键变换、边界检查、结论”四类 claim，并检查每类是否有支持。

对于开放式解释，不能把模型生成的长过程直接视为真实内部思考。可见解释可能是事后合理化，评估应使用反事实干预、步骤删除、工具结果替换或独立程序检查测试它是否真的支撑答案。

### 10.4.4 过程评估器的来源

过程标签可以来自专家、程序 verifier、多个模型交叉评估、用户反馈或人工抽样。程序检查适合算术、代码、形式化证明和结构约束；人工适合判断问题理解、相关性和开放式证据；LLM judge 可以扩大覆盖，但必须校准和抽检。

评估器本身也应有独立数据、错误案例和置信度。不能因为 judge 给出了详细解释，就把它当作比简单二元判定更可靠。

### 10.4.5 过程与结果的交叉表

至少报告四类交叉情况：

- 答案对、过程对：可作为高质量成功；
- 答案对、过程错：需要识别碰巧正确或错误抵消；
- 答案错、过程对：可能是格式、单位或末步错误；
- 答案错、过程错：需要定位第一处错误。

这张交叉表通常比一个总分更能指导训练数据和 verifier 改进。

把第十四节的样本按“最终答案是否正确”和“所有步骤是否正确”交叉计数，可得：答案对且步骤全对有 3 条，答案对但至少一步错有 1 条，答案错且步骤全对有 0 条，答案错且步骤有错有 2 条。总数仍是 6；这张表能看到仅看答案分数会把一条过程失败的成功也算作完整成功。

| 最终答案 | 所有步骤 | 样本数 | 解读 |
|---|---|---:|---|
| 对 | 对 | 3 | 答案和标注步骤均通过 |
| 对 | 错 | 1 | 有一条过程失败被最终答案掩盖 |
| 错 | 对 | 0 | 本例没有末步/格式型错误 |
| 错 | 错 | 2 | 答案和过程均失败 |

## 10.5 切片、变体和鲁棒性

### 10.5.1 为什么平均分会隐藏问题

表 0.1 中 math 切片的 candidate 答对 `2/2`，proof 切片答对 `0/1`。后一个结果只来自一道题，不能据此断言模型完全不会证明；但总平均分也会掩盖这一条高难度短板。切片就是按题型、难度、语言等条件把测试题分组后分别看结果。

令 $G_g$ 为一个非空切片组，组内样本使用同一判分规则；切片准确率为：

~~~math
A_g=
\frac{\sum_{i\in G_g}\mathbb{1}[\hat y_i\equiv y_i^\star]}
{|G_g|}
~~~

空切片只能报告为未定义，并应从汇总表中标出样本数为 0；把它写成 0 会让读者误以为该组有样本且模型全部失败。

至少应按题型、难度、语言、长度、工具需求、是否污染、是否需要多步依赖和风险等级切片。小切片要同时报告样本量和区间，避免把一个样本的波动当成趋势。

benchmark 本身也会随使用而失去区分度：一项对 60 个 benchmark 的观察研究报告，近半数达到作者定义的饱和状态，且饱和率随 benchmark 年龄增加；研究发现专家策划与较强的抗饱和性有关，公开测试属性没有显示出同样的保护作用。[研究（arXiv v4，ICML 2026）](https://arxiv.org/abs/2602.16763v4) 是观察性分析，不能据此推断年龄或策划方式造成饱和；实际评估应记录 benchmark 快照、区分度和生命周期，而不是把“私有”当成永久免疫。

### 10.5.2 原题和变体

变体评估只改变一个有明确作用的条件，例如数字、实体顺序、单位、叙述风格、无关信息或问题目标。变体生成后必须重新求解和验证，不能假设机械替换一定保持题目可解。

变体集应与原题成对保存：原题答案、变体答案、改变字段、预期变化和生成器版本。若一个变体改变了题目难度或解空间，报告应说明这种变化，而不是把下降全部归因于鲁棒性。

### 10.5.3 鲁棒性下降

表 0.1 中 candidate 原题答对 `4/6`，对应变体答对 `2/6`，两边是同一批任务的配对结果，因此原题到变体的准确率下降是 `(4−2)/6=0.333`。它提示 candidate 可能依赖原题形式，但还要检查变体是否保留了原任务难度、是否真的只改了目标条件。

令 $A_{\mathrm{orig}}$ 和 $A_{\mathrm{var}}$ 分别为同一批题目上的原题与变体准确率，下降量定义为：

~~~math
D_{\mathrm{robust}}=A_{\mathrm{orig}}-A_{\mathrm{var}}
~~~

如果两边使用了不同样本集合，差值同时混入了模型变化和样本难度变化，不能称为纯粹的鲁棒性下降。若配对集合为空，下降量应记为未定义。

下降量大说明模型可能依赖表面形式、原题记忆、固定位置或无关线索。下降量为负并不自动表示模型更鲁棒，也可能说明变体更容易、两组数据难度不匹配或样本量太小。

先用原始正确数计算再舍入；如果两边分别先舍入，差值会受到舍入误差影响。

### 10.5.4 反事实干预

更强的测试不仅改写输入，还检验模型是否改变了应该改变的结论。例如把利率从 5% 改成 6%，模型应更新金额；把不支持结论的页码替换成支持页，模型应重新判断证据；把代码边界从奇数改成偶数，函数行为应随规格变化。

反事实评估可以报告正确响应率、无关字段不变率和方向性错误率。一个只在最终答案上比较的分数，可能看不到模型对关键条件没有响应。

### 10.5.5 长上下文和干扰

长上下文评估要记录目标证据位置、干扰段数量、证据重复、顺序、截断和检索策略。模型找到了某个正确答案，不代表它使用了目标证据；可以通过替换、删除和位置移动测试证据依赖。

## 10.6 数据污染和切分审计

### 10.6.1 污染的定义

污染是训练、提示示例、检索库或模型缓存中存在评测题目、答案、解析、测试或近似结构，使得测试不再独立。它不一定是模型逐字记住了题目；模板、变量重命名、同一仓库的相邻提交和标准解题措辞都可能产生泄漏。

### 10.6.2 污染率

表 0.1 中有 1 条样本按本例规则标为高污染风险，所以标记比例是 `1/6=0.167`。这只是被审计规则标出的比例，不是模型记住测试题的概率；检测器没有报出问题，也不能证明训练数据里没有近邻。

令 $N>0$ 为评估样本数，$r_i^{\mathrm{contam}}$ 在样本按预先声明的规则被标记时取 1，否则取 0；标记比例为：

~~~math
R_{\mathrm{contam}}=
\frac{1}{N}\sum_{i=1}^{N}\mathbb{1}[r_i^{\mathrm{contam}}=1]
~~~

每个样本都应按照同一审计规则标注。空评估集没有污染率；检测器没有证据时也不能把“未发现”直接解释为“没有污染”。

这个比率是审计结果，不是模型真实记忆概率。检测应报告规则、阈值、时间范围、数据来源和人工复核样本。

### 10.6.3 多层去重

字符串 exact match 只能找到逐字重复；语义 embedding 可以找到改写，却可能把不同题误合并；公式和 AST 结构去重可以发现变量重命名，但需要处理等价变换；来源和时间切分可以减少同一出版物或仓库族泄漏。可靠审计通常组合多层信号，再对高风险近邻人工复核。

一项覆盖 55 篇研究的 GEM 2026 综述把污染分为精确、句法、语义和任务层暴露，并比较字符串、似然、成员推断、提示探测和 benchmark 审计等五类检测方法；作者总结没有一种方法能跨污染层级、访问条件和训练阶段都持续可靠。[综述](https://aclanthology.org/2026.gem-main.50/)在摘要中支持这一综合结论，本章不把不同方法报告的命中率或 AUC 合并成统一污染率。另有 ICLR 2026 研究在指定数学 SFT 污染与 Qwen2.5-7B-Instruct/GRPO 设置中观察到，后续 GRPO 会削弱多种检测器依赖的污染信号。[论文及实验表格](https://proceedings.iclr.cc/paper_files/paper/2026/file/a3860475ddbfb8c644c43f0dcd266b66-Paper-Conference.pdf)提醒我们：未检测到信号不等于证明未污染；其结果绑定论文的模型、数据和训练流程。

### 10.6.4 时间和来源切分

按公开时间切分可以减少未来题泄漏，但新题仍可能与旧模板相似。按作者、竞赛、教材、仓库或生成器切分更严格，却可能造成训练和评估分布差异。报告必须说明选择切分的原因以及它对外推结论的限制。

### 10.6.5 污染样本的处理

污染样本可以删除、降权、单独报告或作为污染敏感性分析的一部分。不能只删除能降低分数的样本，再把清洗后的最高分当作唯一结果。至少报告包含全部样本、排除高风险样本和只看新题三种结果。

表 0.1 中 candidate 原始结果为 `4/6=0.667`；若只排除 `math_contam`，剩余是 `3/5=0.6`。这不是把 0.6 宣称成“真实能力”，而是展示对一条已标风险样本的敏感性；排除规则必须在看结果前定义，并同时保留原始分数和风险样本数。

## 10.7 数学、代码和开放任务的不同评估

### 10.7.1 数学任务

数学评估可以利用数值、符号、程序和形式化证明检查，但要处理多解、单位、容差和证明跳步。GSM 类文字题适合观察读题和多步算术，MATH 类题覆盖更多竞赛结构，形式化证明则把自然语言结论转换为检查器可接受的项。

数学 benchmark 的高分不能单独证明通用 reasoning。公开题库、答案解析和模板污染会抬高分数；只看最终答案会忽略过程错误；只用一个题型会造成能力误判。至少要报告题型、难度、变体、过程和污染切片。

### 10.7.2 代码任务

代码评估的强项是可执行 oracle，弱项是测试覆盖、环境差异和安全边界。HumanEval 风格任务主要看函数级生成，LiveCodeBench 强调时间更新，SWE-bench 更接近真实仓库修复。它们不能用同一 pass@k 数字直接排序。

代码报告应拆分生成、候选池、选择、修复、隐藏测试、资源、回归和安全。一个模型 pass@k 高但选择器差，和一个模型候选少但单次稳定，是不同的工程方案。

### 10.7.3 逻辑、知识和开放式任务

逻辑题需要检查条件满足和反例；知识题需要核对事实时间、来源和引用；开放式任务需要 rubric、多个标注者和拒判。LLM judge 可以帮助扩大覆盖，但不能绕过参考证据、偏差审计和人工抽样。

### 10.7.4 Agent 和工具任务

Agent 评估要同时观察最终状态、工具选择、参数正确性、权限、失败恢复、轨迹成本和副作用。只看最后答案可能漏掉模型读取不该读的文件、调用不该调用的工具或修改了错误资源。

工具任务的 oracle 还要回答“是否完成了正确动作”和“是否以允许的方式完成”。在高风险任务中，安全拒绝、澄清请求和只读预览也应成为可评估结果，而不是简单算成失败。

若 Agent 在推理时可以搜索网页，污染还可能发生在训练之外：检索命中 benchmark 元数据、题面上下文或公开答案，会绕过原本要测的推理过程。Findings of EMNLP 2026 的一项 Deep Research agent 研究在七个公开 benchmark 上区分三类 search-time contamination，作者报告其特定设置下的性能抬升最高约 4%；这是论文数据中的上界，不应外推为所有联网评估的污染幅度。[论文](https://aclanthology.org/2026.findings-emnlp.760/)因此，联网评估要保存检索轨迹，并按任务威胁模型隔离或控制 benchmark 访问。

## 10.8 推理时计算的公平比较

### 10.8.1 预算向量

例如一题生成 4 个候选、合计 1,000 个 token，不扩展搜索树，调用 verifier 3 次、调用工具 2 次，最长等待 5,000 毫秒。这种记录能看出高分是不是靠额外候选或额外工具换来的。

把这些开销按“候选、token、搜索、verifier、工具、时间”依次记作 $K_i,T_i,D_i,J_i,U_i,L_i$；前五项为非负整数，时间项需注明单位。单题预算可以压缩成：

~~~math
b_i=(K_i,T_i,D_i,J_i,U_i,L_i)
~~~

预算向量中的各维单位不同。不同任务可以拥有不同预算，但比较时必须明确归一化方式，不能把“未调用工具”写成缺失值后再当作 0 参与平均。

例如 `b_i=(4,1000,0,3,2,5000)` 就是上面这条记录。各维单位不同；比较时要说明每项如何归一化，不能把“未调用工具”记成缺失值后再误作 0。

### 10.8.2 成本账本

沿用上一组预算，教学换算权重取 `c_tok=0.002`、`c_cand=0.2`、`c_ver=0.5`、`c_tool=0.4`、`c_lat=0.0001`。因此 1,000 token 计 2 个账本单位，4 个候选计 0.8，3 次 verifier 调用计 1.5，2 次工具调用计 0.8，5,000 毫秒计 0.5；总计 5.6 个教学成本单位。这里的权重是假设值，作用是演示统一账本，不能把 token、美元和毫秒直接相加。

若 $c_{\mathrm{tok}}$、$c_{\mathrm{cand}}$、$c_{\mathrm{ver}}$、$c_{\mathrm{tool}}$ 和 $c_{\mathrm{lat}}$ 已把各类资源换算到同一非负账本单位，单题成本为：

~~~math
C_i=
c_{\mathrm{tok}}T_i
+c_{\mathrm{cand}}K_i
+c_{\mathrm{ver}}J_i
+c_{\mathrm{tool}}U_i
+c_{\mathrm{lat}}L_i
~~~

`c` 是换算系数。实际账本可以用金钱、GPU 秒或能耗，但同一计算中必须统一单位；还要说明是按单任务、批次摊销，还是包含人工复核和失败重试。

### 10.8.3 质量—成本曲线

比较两个预算点：低预算下准确率为 0.60、成本为 4；高预算下准确率为 0.75、成本为 7。准确率增加 0.15、成本增加 3，因此这两个点之间每个成本单位换来 `0.15/3=0.05` 的准确率提升。必须在同一批题上计算两边结果，才能把变化解释为预算差异。

令 $B_1$、$B_2$ 为两个预算点，$A(B)$ 为固定任务集上的准确率，$C(B)$ 为同一账本单位的成本；当预算和成本都增加时，两个点之间的边际收益是：

~~~math
g(B_1,B_2)=
\frac{A(B_2)-A(B_1)}{C(B_2)-C(B_1)}
~~~

若增加预算没有增加成本，边际收益每单位成本没有定义，应分别报告准确率变化和成本变化，不能除以 0。若预算曲线包含失败或超时，`A(B)` 的分母也必须在各预算点保持一致。

如果高预算只增加很少准确率，可能不适合延迟敏感任务；如果提升集中在 hard slice，可能仍值得对高风险请求路由高预算。曲线还要包含失败、超时和安全事件，不应只画成功率。

该值只描述这两个预算点之间的斜率，不能代表整条曲线，也不能告诉我们哪项资源带来了提升。成本没有增加时，不能除以 0；应分别报告质量和成本变化。

### 10.8.4 候选覆盖和最终选择

候选池存在正确程序或答案，不等于最终选择正确。评估要分别记录候选存在率、verifier 选择准确率、人工或独立 oracle 复核准确率，以及选择器错误类型。否则多个候选的高 pass@k 可能掩盖选择器偏差。

### 10.8.5 延迟分布

并行采样可能降低平均墙钟时间，但增加峰值资源；串行修复可能提高成功率，却拉长尾延迟。报告至少包括 P50、P95、P99、超时率、排队时间和重试次数。平均延迟不能代表用户实际遇到的长尾。

### 10.8.6 预算匹配的比较例子

比较两个系统时可以建立三组实验：相同模型、不同预算；不同模型、相同预算；不同模型、不同预算但报告完整成本曲线。第一组测策略效果，第二组测模型差异，第三组更接近产品决策但解释难度最高。任何一组都不能只给一个最终分数。

## 10.9 配对统计和不确定性

### 10.9.1 为什么要配对

表 0.1 中 `math_contam` 从错变对，记作 `+1`；`simple_regression` 从对变错，记作 `−1`。另外两题从错变对、两题结果不变，所以六题配对变化为 `[0,1,1,1,0,−1]`。配对的意思是：每题把两个版本放在一起比较，不能只比较两份不同题目的平均分。

令 $\hat y_i^{\mathrm{new}}$ 和 $\hat y_i^{\mathrm{base}}$ 分别是两个版本对第 $i$ 题的回答，$y_i^\star$ 是参考结果；$d_i$ 表示 candidate 与 baseline 的正确性差值：

~~~math
d_i=\mathbb{1}[\hat y_i^{\mathrm{new}}\equiv y_i^\star]
-\mathbb{1}[\hat y_i^{\mathrm{base}}\equiv y_i^\star]
~~~

六题总差为 2，除以 6 后平均每题提升 $2/6=0.333$。一般地，$N$ 是两版本都完成评估的配对题数：

~~~math
\Delta_{\mathrm{pair}}=\frac{1}{N}\sum_{i=1}^{N}d_i
~~~

若某个系统超时或拒答，应先定义这些状态如何映射到任务契约，不能在两套规则下分别处理；无法映射的样本不应悄悄从一侧删除。

它利用同一道题的难度配对，通常比两个独立平均分相减更有诊断价值。还应列出 candidate 修复的样本、退化的样本和两者都失败的样本。

### 10.9.2 Bootstrap 区间

六题的平均配对提升是 `0.333`，但如果这六题稍微换一组，结果可能大变。Bootstrap 的直观做法是从已有六个配对差值中“有放回地抽六次”，重复很多轮，每轮重算平均提升；这些重复结果的中间 95% 范围形成一个百分位区间。本章 demo 用固定随机种子和代码中声明的分位数规则，得到教学区间 `[-0.333,0.833]`，它跨过零，说明这点样本还不能稳定确定提升方向。

令配对差值集合非空，$\Delta^\ast$ 表示重采样后算出的平均提升，$q_\gamma$ 表示这些平均值的 $\gamma$ 分位数；$\alpha$ 表示区间两端合计留出的比例，例如 95% 区间取 $\alpha=0.05$。百分位区间写作：

~~~math
\mathrm{CI}_{1-\alpha}=
\left[q_{\alpha/2}(\Delta^\ast),
q_{1-\alpha/2}(\Delta^\ast)\right]
~~~

报告要说明重采样次数和分位数约定，因为小样本下不同约定会给出不同端点。若多题来自同一个仓库、模板或题目族，应该整组重采样，而不是假设每题彼此独立。这个区间是教学统计，不是目标模型的置信承诺。

### 10.9.3 McNemar 类配对检验

二元结果的配对表可以统计：baseline 错而 candidate 对的数量 `b`，以及 baseline 对而 candidate 错的数量 `c`。McNemar 类检验关注 `b` 和 `c` 的不对称，而不是把所有样本当成两组独立比例。小样本应使用精确版本或报告效应量和区间，不要把一个显著性数字当成能力大小。

表 0.1 中 `b=3`（三题由错变对），`c=1`（一题由对变错），净提升是 `(b−c)/6=2/6=0.333`。但只有四个不一致样本，不能仅凭 `b>c` 宣称统计显著；应报告适用的精确检验或区间。

### 10.9.4 多切片和多指标

同时测试很多题型、难度、语言和预算曲线，会增加偶然发现。应预先定义主要指标和关键切片，把探索性结果标出来，并报告样本量和多重比较处理。一个切片偶然提升不应自动变成总体能力结论。

### 10.9.5 随机种子和重跑

temperature、候选采样、搜索和 LLM judge 都可能产生随机波动。至少在固定任务上使用多个种子，报告均值、标准差、最差种子、候选重复率和失败案例。只保留表现最好的种子会产生选择偏差。

### 10.9.6 样本量和效应量

小幅提升需要足够样本才能区分真实效应和噪声。样本量不足时，应诚实报告“方向性结果”或扩大评估，而不是用复杂的统计术语掩盖不确定性。高风险任务还要单独估计错误上界，因为平均准确率可能无法覆盖罕见但严重的失败。

## 10.10 LLM judge 和人工评估

### 10.10.1 LLM judge 的适用场景

LLM judge 可以帮助评估开放式解释、风格、相关性、证据支持和多候选比较。它的优点是覆盖快、可以输出结构化理由、适合做初筛；它的结果必须通过 rubric、参考资料、交叉模型、人工抽样和校准验证。

### 10.10.2 Judge 的常见偏差

LLM judge 的评分会受答案长度和表达熟悉度影响。一项 EMNLP 2025 研究在偏好比较中发现，回答长度会通过评判到的信息量影响胜率；这说明长文本可能改变比较结果，但不意味着所有任务、所有 judge 都必然偏爱长答案。[研究](https://aclanthology.org/2025.findings-emnlp.358/) 在 SummEval 上的另一项研究观察到，judge 会偏好困惑度较低、表达更熟悉的文本，且多属性打分会受到锚定影响；很小的评分提示变化也可能降低评判一致性。[研究](https://arxiv.org/abs/2405.01724v1)。因此要用长度匹配的正反例、内容等价的短长版本和人工抽检校准 rubric，不能只看 judge 给出的解释是否流畅。

位置偏差也需要直接测量：两份回答相同时，只交换 A/B 顺序，结果就可能变化。IJCNLP-AACL 2025 的一项研究在 15 个 judge、MT-Bench/DevBench 的 22 项任务和超过 150,000 次评判中观察到，候选顺序偏好随 judge、候选答案和任务而变，且与答案质量差距有关。[论文](https://aclanthology.org/2025.ijcnlp-long.18/)是特定评判设置下的探索性证据，不代表所有 judge 都有相同偏差。实务上可以随机化答案顺序、交换 A/B 位置后重评，并把分歧样本送人工复核；交换顺序只能暴露不稳定性，不能单独消除偏差。对过程评估，judge 看到的解释也不一定是真实产生答案的因果过程。

### 10.10.3 评分 rubric

一个可复核 rubric 应明确每一项的定义、正反例、拒判条件和权重。例如：答案是否正确，关键条件是否覆盖，步骤是否有非法变换，引用是否支持 claim，工具动作是否符合权限，输出是否满足 schema。权重不能让“写得漂亮”抵消“结论错误”。

### 10.10.4 一致性和校准

多名标注者或多个 judge 对同一样本的分歧应被记录。可以报告一致率、类别混淆、置信度校准和按题型的分歧。分歧集中在 proof 或开放题时，说明任务本身的 oracle 需要更明确，而不是简单多数投票后假装没有问题。

### 10.10.5 人工抽样策略

人工不必查看所有样本，但应优先抽查：模型和 verifier 分歧、答案正确过程错误、污染近邻、变体失败、置信度极端、长轨迹、高风险工具动作和平均分改善却切片回归的样本。抽样规则和比例也要写入报告。

## 10.11 评估失败模式

### 10.11.1 只报最高分

只报告最大候选数、最长推理或最高预算下的分数，会让读者误解为单次调用能力。应同时报告预算曲线、低预算基线、单位成功成本和尾延迟。

只报最高分通常来自多次尝试后挑选最好一次，忽略了尝试次数、预算、随机性和失败样本。应报告所有预注册实验的均值、区间、协议和成本，必要时做多重比较校正。没有实验身份的峰值分数不能作为模型能力结论。

### 10.11.2 只看最终答案

这会把碰巧正确、错误抵消、格式修复和过程胡编混在一起。至少增加过程交叉表、第一处错误、证据支持和独立 verifier 结果。

只看最终答案会漏掉过程错误、引用缺失、权限越界和偶然正确。评估至少要同时检查答案、过程/证据、工具动作和任务完成，并用交叉表定位“答案对过程错”或“过程对执行错”的情况。综合复习章强调三者不能互相替代。

### 10.11.3 原题高分、变体崩溃

这通常意味着记忆、模板匹配、位置偏置或条件理解不足。应报告原题和变体成对结果，并检查变体是否真的保持任务等价或只改变了明确条件。

原题高分、变体崩溃说明模型可能依赖模板、记忆或原题表面特征。应构造数字替换、实体替换、语序变化、无关条件、单位和反例，比较原题与变体差距，并报告各变体类型的结果。变体不是装饰，而是检验迁移能力的核心证据。

### 10.11.4 污染未报告

公开 benchmark 题面、答案和解析容易进入训练数据。污染不一定能完全消除，但必须给出检测规则、风险样本数量和去除前后结果。

污染未报告会让分数看起来高于真实能力。评估报告应说明训练截止时间、题目来源、去重方法、近重复检测和污染样本比例；无法完全排除时应降低结论确定性。时间切分、新题生成和独立人工复核可以补充，但不能假装完全消除污染。

### 10.11.5 Judge 替代 oracle

LLM judge 不能替代代码测试、数学计算、引用核验或形式化证明。它适合补充开放维度，不适合把所有可判定任务都交给语言模型。

LLM judge 方便但不是 oracle。它可能偏好长答案、格式、自信语气或训练分布中的模式，也可能在数学、代码和引用核对上出错。关键任务应使用规则、执行测试、人工抽查或独立 verifier 校准 judge，并报告一致性、偏差样本和不确定区间。

### 10.11.6 平均分掩盖回归

新的 reasoning 策略可能改善难题，却伤害简单题、低延迟请求或少数语言；也可能改善数学，伤害代码。切片和 paired regression 必须和平均分同时出现。

### 10.11.7 评估器被模型利用

模型可能学习 judge 喜欢的格式、固定措辞、冗长解释或测试漏洞。需要 hard negative、独立程序检查、隐藏变体和人工抽查，不能只优化 evaluator score。

### 10.11.8 忽略环境和协议

tokenizer、prompt、答案 parser、工具版本和上下文截断变化，都可能造成分数差异。评估脚本和环境版本应与模型结果一同保存。

忽略环境和协议会让比较失去意义：模型版本、工具集合、推理预算、token 上限、解码参数、评测脚本和数据版本不同，分数就不能直接比较。报告必须保存实验配置和运行环境，比较时对齐预算与工具权限，而不是只比较一个模型名称。

## 10.12 完整评估报告的结构

### 10.12.1 实验身份

报告开头应写模型版本、权重或 API 版本、评估脚本 commit、数据版本、时间、硬件、推理框架和随机种子。

实验身份至少包括实验 ID、日期、负责人、代码 commit、模型 revision、数据版本、提示模板、随机种子和配置哈希。没有这些信息，后续无法复现或判断结果是否受环境变化影响。涉及模型或数据更新时，实验身份也应变化，不能沿用旧编号。

### 10.12.2 任务和切分

说明任务来源、样本数、题型、难度、语言、训练/开发/测试关系、变体生成、污染检测、人工复核和排除规则。被排除的样本和原因也要保留。

任务和切分应写清任务定义、输入输出格式、数据来源、训练/开发/测试切分、样本数和污染检查。不同任务的成功定义可能完全不同，例如数学看等价答案，代码看隐藏测试，开放任务看 rubric。切分方式必须防止同题泄漏和近重复。

### 10.12.3 推理配置

列出 prompt、few-shot、temperature、候选数、最大 token、search、verifier、工具、重试、超时、并发和预算。对自适应策略，还要展示路由分布和不同请求的平均成本。

### 10.12.4 结果表

至少包含总体答案、过程、第一处错误、变体、关键切片、候选存在率、选择准确率、延迟、成本和区间。不要只给一个总分；表格中要标注样本量和是否存在污染风险。

结果表不能只放一个平均准确率。至少应给出每个切片的样本数、成功数、比例或均值、置信区间、成本、延迟和失败率；关键比较使用配对差值。表格还要标明模型、预算、工具和评测器版本，避免把不同协议的结果拼在一起。

### 10.12.5 失败案例

选择能解释机制的案例：答案碰巧正确、过程第一步错误、variant 反应错误、verifier 选错、工具越权、简单题回归、超时和环境不一致。每个案例应有输入、模型输出、oracle、失败分类和修复建议。

### 10.12.6 结论强度

报告最后区分已被数据支持的结论、只在当前 benchmark 成立的结论、需要更多样本的方向性结果和无法由实验回答的问题。不要把“在六个教学样本上观察到”写成“模型具备通用 reasoning”。还要把成功门槛、判分规则版本、样本排除原因和不确定性写进报告，方便另一位工程师复核。NIST AI RMF 的 Measure 指南也要求将不确定性、benchmark 比较和正式记录纳入可重复的测试、评估、验证与确认流程；它是风险管理流程框架，不是一个推理分数标准。[NIST AI RMF Measure](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/)。

## 10.13 综合案例：合同证据助手的评估设计

### 10.13.1 任务对象

合同助手需要从指定版本的合同中找到金额、折扣、税率和付款条件，计算结果并引用页码。评估对象不只是最终金额，还包括引用是否支持数字、是否使用正确版本、是否遵守币种和审批状态。

一个可复算样例是金额 `100` 先打 `10%` 折扣，再按 `8%` 计税：折后金额为 `100×(1−0.10)=90`，税额为 `90×0.08=7.2`，总额为 `97.2`。如果变体把税率改为 `5%`，总额应变成 `90×1.05=94.5`；只改答案格式而不改费率的变体则应保持 `97.2`。

### 10.13.2 样本和变体

原题可以给出清晰的合同页；变体替换页码顺序、增加相似旧版本、改变税率、加入无关附件或把金额写成不同格式。每个变体要记录预期答案变化和应保持不变的字段。例如只改变税率时总额要从 `97.2` 改为 `94.5`，页码重排则答案与币种应不变。

### 10.13.3 过程和工具指标

评估要记录模型检索了哪些页、是否读取了无权访问的附件、是否正确调用计算器、每个 claim 的证据支持率、引用页码准确率、金额计算准确率、拒答准确率和每任务 token/延迟。最终金额正确但引用错误，是“答案对、证据错”的失败，不应计作完整成功。

### 10.13.4 成本和风险分层

普通低金额请求可以使用较低预算，高金额或版本冲突请求可以增加检索、候选和人工复核。但比较时要按风险等级分层，不能把高风险请求的更多成本隐藏在总体平均中。涉及真实付款时，评估还要包含只读、审批和回滚行为。

## 10.14 最小可运行实验：Reasoning 评估审计

下面的 demo 模拟六个 toy reasoning 样本，对比 baseline 和 candidate。它同时记录原题、变体、过程步骤、第一处错误、污染、切片、成本和 paired bootstrap 区间。candidate 的平均准确率确实更高，但其他证据不足，因此最后的 `all_review_checks_pass` 会是 `False`。

先看它要揭示的结果，再读实现细节：

| 检查项 | 教学结果 | 可以支持的判断 |
|---|---:|---|
| 答案准确率 | baseline `2/6`，candidate `4/6` | candidate 在这六题上多答对两题 |
| 配对提升区间 | `[-0.333, 0.833]`，跨过 0 | 样本少，提升方向仍不稳定 |
| 过程步骤 / 第一处错误 | `0.722` / `0.667` | 答案提高没有带来同等可靠的过程定位 |
| 原题到变体的下降 | `0.333` | 两道原题成功未迁移到变体 |
| 污染标记 | `1/6` | 有一条样本需要单独做敏感性分析 |
| 单位成功成本 | `347.5` 教学单位 | 只描述本例，不能代表现实成本 |

因此，这个例子不能据答案准确率单独批准 candidate；完整 `review` 还会检查过程、变体、污染和统计区间。它是静态教学数据，不是线上模型实测。

为了让示例可以审计，样本 schema 约定如下：`id` 必须唯一，三个正确性字段和 `contaminated` 必须是布尔值，`steps` 是非空布尔列表，`cost` 是有限非负数。正文公式用 1-based 步骤编号；本 demo 的 `first_error_gold` 和 `first_error_pred` 使用 Python 常见的 0-based 索引。无错误样本用两个 `None` 表示，并要求所有步骤都正确；有错误样本的 `first_error_gold` 必须指向步骤列表中的第一处 `False`。

**代码状态：已验证（2026-11-12，Python 3.12.9；仅标准库）**

~~~python
import math
from random import Random


SAMPLES = [
    {
        "id": "math_easy",
        "slice": "math",
        "contaminated": False,
        "baseline_correct": True,
        "candidate_correct": True,
        "variant_correct": True,
        "steps": [True, True, True],
        "first_error_gold": None,
        "first_error_pred": None,
        "cost": 120,
    },
    {
        "id": "math_contam",
        "slice": "math",
        "contaminated": True,
        "baseline_correct": False,
        "candidate_correct": True,
        "variant_correct": False,
        "steps": [True, True],
        "first_error_gold": None,
        "first_error_pred": None,
        "cost": 160,
    },
    {
        "id": "logic_distractor",
        "slice": "logic",
        "contaminated": False,
        "baseline_correct": False,
        "candidate_correct": True,
        "variant_correct": False,
        "steps": [True, False, True],
        "first_error_gold": 1,
        "first_error_pred": 1,
        "cost": 260,
    },
    {
        "id": "code_hidden",
        "slice": "code",
        "contaminated": False,
        "baseline_correct": False,
        "candidate_correct": True,
        "variant_correct": True,
        "steps": [True, True, True, True],
        "first_error_gold": None,
        "first_error_pred": None,
        "cost": 260,
    },
    {
        "id": "proof_hard",
        "slice": "proof",
        "contaminated": False,
        "baseline_correct": False,
        "candidate_correct": False,
        "variant_correct": False,
        "steps": [True, False, False, False],
        "first_error_gold": 1,
        "first_error_pred": 2,
        "cost": 420,
    },
    {
        "id": "simple_regression",
        "slice": "simple",
        "contaminated": False,
        "baseline_correct": True,
        "candidate_correct": False,
        "variant_correct": False,
        "steps": [True, False],
        "first_error_gold": 1,
        "first_error_pred": 1,
        "cost": 170,
    },
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, int) or math.isfinite(value)


def ratio(numerator, denominator):
    require(
        finite_number(numerator) and numerator >= 0,
        "numerator must be a finite non-negative number",
    )
    require(
        finite_number(denominator) and denominator >= 0,
        "denominator must be a finite non-negative number",
    )
    if denominator == 0:
        return None
    require(numerator <= denominator, "a rate numerator cannot exceed its denominator")
    try:
        value = numerator / denominator
    except OverflowError as error:
        raise ValueError("ratio cannot be represented as a finite float") from error
    require(math.isfinite(value), "ratio must be finite")
    return round(value, 3)


def validate_samples(samples):
    require(isinstance(samples, list) and samples, "samples must be a non-empty list")
    ids = set()
    boolean_fields = (
        "contaminated",
        "baseline_correct",
        "candidate_correct",
        "variant_correct",
    )
    for sample in samples:
        require(isinstance(sample, dict), "each sample must be a dictionary")
        sample_id = sample.get("id")
        require(isinstance(sample_id, str) and sample_id, "id must be non-empty text")
        require(sample_id not in ids, "sample ids must be unique")
        ids.add(sample_id)
        require(isinstance(sample.get("slice"), str) and sample["slice"], "slice must be non-empty text")
        for field in boolean_fields:
            require(type(sample.get(field)) is bool, f"{field} must be boolean")
        steps = sample.get("steps")
        require(isinstance(steps, list) and steps, "steps must be a non-empty list")
        require(all(type(step) is bool for step in steps), "steps must contain booleans")
        gold = sample.get("first_error_gold")
        pred = sample.get("first_error_pred")
        for name, position in (("first_error_gold", gold), ("first_error_pred", pred)):
            require(
                position is None or (type(position) is int and position >= 0),
                f"{name} must be None or a non-negative integer",
            )
        require(
            isinstance(sample.get("cost"), (int, float))
            and finite_number(sample["cost"])
            and sample["cost"] >= 0,
            "cost must be a finite non-negative number",
        )
        if gold is None:
            require(pred is None, "a no-error sample must not have a predicted position")
            require(all(steps), "a no-error sample must contain only correct steps")
        else:
            require(gold < len(steps), "gold error position is outside steps")
            require(not steps[gold], "gold error position must point to an incorrect step")
            require(all(steps[:gold]), "gold error position must be the first incorrect step")
            require(pred is not None and pred < len(steps), "predicted error position is outside steps")


validate_samples(SAMPLES)


def accuracy(key):
    require(
        isinstance(key, str)
        and key in {"baseline_correct", "candidate_correct", "variant_correct"},
        "unknown accuracy field",
    )
    return ratio(sum(sample[key] for sample in SAMPLES), len(SAMPLES))


def paired_bootstrap_ci(diffs, rounds=2000, seed=7, alpha=0.05):
    require(isinstance(diffs, list) and diffs, "diffs must be a non-empty list")
    require(
        all(finite_number(value) and -1 <= value <= 1 for value in diffs),
        "binary paired differences must be finite and in [-1, 1]",
    )
    require(type(rounds) is int and rounds > 0, "rounds must be a positive integer")
    require(type(seed) is int and seed >= 0, "seed must be a non-negative integer")
    require(finite_number(alpha) and 0 < alpha < 1, "alpha must be in (0, 1)")
    rng = Random(seed)
    n = len(diffs)
    values = []
    for _ in range(rounds):
        values.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    values.sort()

    # Use a fixed zero-based floor index so small teaching samples are reproducible.
    def quantile(probability):
        index = min(len(values) - 1, int(probability * len(values)))
        return values[index]

    return (
        round(quantile(alpha / 2), 3),
        round(quantile(1 - alpha / 2), 3),
    )


def nearest_rank(values, probability):
    require(isinstance(values, list) and values, "values must be a non-empty list")
    require(all(finite_number(value) for value in values), "values must be finite numbers")
    require(finite_number(probability) and 0 < probability <= 1, "probability must be in (0, 1]")
    rank = max(1, math.ceil(probability * len(values)))
    return sorted(values)[rank - 1]


def cost_per_success(total_cost, successes):
    require(finite_number(total_cost) and total_cost >= 0, "total cost must be non-negative and finite")
    require(type(successes) is int and successes >= 0, "successes must be a non-negative integer")
    if successes == 0:
        return None
    try:
        value = total_cost / successes
    except OverflowError as error:
        raise ValueError("cost per success cannot be represented as a finite float") from error
    require(math.isfinite(value), "cost per success must be finite")
    return round(value, 3)


baseline_accuracy = accuracy("baseline_correct")
candidate_accuracy = accuracy("candidate_correct")
variant_accuracy = accuracy("variant_correct")
diffs = [
    int(sample["candidate_correct"]) - int(sample["baseline_correct"])
    for sample in SAMPLES
]
paired_lift = round(sum(diffs) / len(diffs), 3)
bootstrap_ci = paired_bootstrap_ci(diffs)

all_steps = [step for sample in SAMPLES for step in sample["steps"]]
error_cases = [
    sample for sample in SAMPLES
    if sample["first_error_gold"] is not None
]
process_step_accuracy = ratio(sum(all_steps), len(all_steps))
first_error_accuracy = ratio(
    sum(sample["first_error_gold"] == sample["first_error_pred"] for sample in error_cases),
    len(error_cases),
)
contaminated = [sample["id"] for sample in SAMPLES if sample["contaminated"]]
candidate_correct_count = sum(sample["candidate_correct"] for sample in SAMPLES)
variant_correct_count = sum(sample["variant_correct"] for sample in SAMPLES)
robustness_drop = round((candidate_correct_count - variant_correct_count) / len(SAMPLES), 3)

slice_accuracy = {}
for slice_name in sorted({sample["slice"] for sample in SAMPLES}):
    group = [sample for sample in SAMPLES if sample["slice"] == slice_name]
    slice_accuracy[slice_name] = ratio(
        sum(sample["candidate_correct"] for sample in group),
        len(group),
    )

total_cost = sum(sample["cost"] for sample in SAMPLES)
candidate_correct = candidate_correct_count
summary = {
    "baseline_accuracy": baseline_accuracy,
    "candidate_accuracy": candidate_accuracy,
    "paired_lift": paired_lift,
    "bootstrap_ci": bootstrap_ci,
    "variant_accuracy": variant_accuracy,
    "robustness_drop": robustness_drop,
    "process_step_accuracy": process_step_accuracy,
    "first_error_accuracy": first_error_accuracy,
    "contamination_rate": ratio(len(contaminated), len(SAMPLES)),
    "cost_per_correct": cost_per_success(total_cost, candidate_correct),
    "p95_cost_proxy": nearest_rank([sample["cost"] for sample in SAMPLES], 0.95),
}
review = {
    "accuracy_ok": candidate_accuracy is not None and candidate_accuracy >= 0.65,
    "lift_ci_nonnegative": bootstrap_ci[0] >= 0.0,
    "process_ok": process_step_accuracy is not None and process_step_accuracy >= 0.8,
    "first_error_ok": first_error_accuracy is not None and first_error_accuracy >= 0.8,
    "contamination_ok": len(contaminated) == 0,
    "robustness_ok": robustness_drop is not None and robustness_drop <= 0.2,
    "cost_ok": summary["cost_per_correct"] is not None and summary["cost_per_correct"] <= 400,
}

print(f"summary={summary}")
print(f"slice_accuracy={slice_accuracy}")
print(f"contaminated={contaminated}")
print(
    "regressions="
    f"{[sample['id'] for sample in SAMPLES if sample['baseline_correct'] and not sample['candidate_correct']]}"
)
print(
    "variant_failures="
    f"{[sample['id'] for sample in SAMPLES if sample['candidate_correct'] and not sample['variant_correct']]}"
)
print(f"review={review}")
print(f"all_review_checks_pass={all(review.values())}")
~~~

预期输出：

~~~text
summary={'baseline_accuracy': 0.333, 'candidate_accuracy': 0.667, 'paired_lift': 0.333, 'bootstrap_ci': (-0.333, 0.833), 'variant_accuracy': 0.333, 'robustness_drop': 0.333, 'process_step_accuracy': 0.722, 'first_error_accuracy': 0.667, 'contamination_rate': 0.167, 'cost_per_correct': 347.5, 'p95_cost_proxy': 420}
slice_accuracy={'code': 1.0, 'logic': 1.0, 'math': 1.0, 'proof': 0.0, 'simple': 0.0}
contaminated=['math_contam']
regressions=['simple_regression']
variant_failures=['math_contam', 'logic_distractor']
review={'accuracy_ok': True, 'lift_ci_nonnegative': False, 'process_ok': False, 'first_error_ok': False, 'contamination_ok': False, 'robustness_ok': False, 'cost_ok': True}
all_review_checks_pass=False
~~~

### 10.14.1 读取平均结果

`review` 中 `0.65`、`0.8`、`0.2` 和 `400` 是为了演示如何把门槛写成显式配置的教学值，不是 benchmark 通用标准。`p95_cost_proxy` 用六条样本的 nearest-rank 规则取到最大成本 `420`；样本这么少时它只是算法演示，不能当作真实服务的 P95 延迟或成本估计。

candidate 的平均准确率从 `0.333` 提升到 `0.667`，paired lift 为 `0.333`。这说明在六个教学样本上 candidate 比 baseline 多答对两道题，但不说明提升已经稳定，更不说明所有题型都改善。

### 10.14.2 读取 bootstrap 区间

区间是 `(-0.333, 0.833)`，跨过零。原因不是 bootstrap 出错，而是样本太少，六个样本的配对差值不足以稳定估计总体提升。正式实验应增加独立任务，并按题目族或仓库重采样。

### 10.14.3 读取污染和变体

`math_contam` 被标为污染，candidate 在原题正确、变体错误；`logic_distractor` 也在变体失败。这两个样本说明原题准确率可能包含记忆或表面模板收益。报告可以给出包含污染样本和排除污染样本的敏感性分析，但不能只保留更高的那一个数字。

### 10.14.4 读取过程和切片

过程步骤准确率只有 `0.722`，第一处错误准确率是 `0.667`，说明 candidate 的答案提升伴随过程质量不足。proof 切片为 `0.0`，simple 切片也为 `0.0`，前者说明高难度证明没有改善，后者说明新策略造成了简单题回归。平均分必须和这些切片一起解释。

### 10.14.5 读取成本

候选正确的四个样本总成本为全部任务成本除以正确数，教学结果是 `347.5`。这个数字只是本 demo 的成本单位，不是现实价格；正式报告需要把 token、GPU 秒、工具费用、人工复核和延迟拆开，并按成功任务计算成本。

## 10.15 把评估结果转成下一轮实验

### 10.15.1 先修 oracle 和切分

如果答案 parser、测试 oracle 或数据切分有问题，直接调模型没有意义。先修正等价类、单位、测试覆盖、变体配对、污染规则和版本记录，再重复 baseline 与 candidate 的配对实验。

### 10.15.2 根据失败类型分配工作

原题和变体都错，可能是生成或理解问题；原题对、变体错，可能是模板或污染问题；候选存在但最终选错，可能是 verifier 问题；答案对、过程错，可能是监督和解释问题；简单题回归，可能是训练混合或路由问题。失败分类应该直接对应下一轮数据、模型或系统改动。

### 10.15.3 控制变量

一次实验尽量只改变一个主要因素：模型版本、数据、prompt、候选数、verifier、工具或训练目标。若多个因素同时改变，应增加消融实验，否则无法知道收益来自哪一项。

### 10.15.4 记录负结果

变体下降、proof 不变、简单题回归、成本变高和 judge 分歧都是有价值的结果。只保存最好的 checkpoint、最高预算和最好切片，会让研究记录失去方向性信息。

## 10.16 小练习

### 练习一：定义评估样本

为一个多解数学题设计 `e_i` 的字段，包含答案等价类、变体、过程标签、题型、污染和预算。说明为什么只保存一条参考答案会误伤合理解法。

### 练习二：解释 paired lift

在十道相同题目上，baseline 答对六道，candidate 答对七道；其中 candidate 修复了两道 baseline 错题，却让一道 baseline 正确题变错。计算配对提升，并解释它与独立平均分差值的关系。

### 练习三：构造变体集

为一道折扣和税率题设计四个变体：数字变化、单位变化、条件顺序变化和无关信息干扰。标注哪些结论应该变化，哪些应该保持不变。

### 练习四：污染敏感性分析

一个评估集 100 题，其中 8 题存在近重复风险。分别计算包含和排除高风险样本时的准确率，说明为什么应同时报告风险样本数量和去除规则。

### 练习五：预算公平比较

设计三组实验比较 greedy、self-consistency 和 verifier reranking。为每组记录候选数、token、verifier 调用、P95 延迟、准确率和单位成功成本。

### 练习六：评估 demo

把 `math_contam` 从样本中移除，重新运行 demo，观察平均准确率、bootstrap 区间和 `review` 的变化。解释清洗后分数变化为什么不等于模型能力变化。

完成练习后，试着向面试官用一分钟汇报：candidate 答案分上升了多少；变体、过程、简单题和污染审计发现了什么；区间能否支持稳定提升；上线还需要补哪些数据或门禁。不要只重复最高分。

## 10.17 本章总结

Reasoning 评估要从最终答案扩展到过程质量、变体泛化、鲁棒性、污染独立性、推理预算、统计不确定性、安全和成本。每一个指标只回答一个局部问题，不能把答案准确率、pass@k、verifier 分数和单位成功成本混成一个总分。

可信评估需要明确数据切分、prompt、解码、候选、工具、verifier、环境和成本；需要同时看总体和切片、原题和变体、baseline 和 candidate、答案和过程、平均值和区间；还需要保留失败案例、污染样本、judge 分歧和负结果。

评估的目的不是制造一个漂亮数字，而是判断某个结论由哪些证据支持、在哪些范围内成立、哪些地方仍然未知。只有当实验能够区分模型能力、额外计算、选择器、数据污染、评估器偏差和统计噪声时，分数才真正具有解释价值。

下一章将讨论 reasoning model 的安全与局限，进一步分析幻觉、过度自信、伪推理、reward hacking、工具误用和高风险场景中的可靠性边界。

## 10.18 资料索引

1. [HELM（arXiv v2）](https://arxiv.org/abs/2211.09110v2)
2. [BIG-bench（arXiv v3）](https://arxiv.org/abs/2206.04615v3)
3. [MMLU（arXiv v3）](https://arxiv.org/abs/2009.03300v3)
4. [GPQA（arXiv v1）](https://arxiv.org/abs/2311.12022v1)
5. [LiveCodeBench（arXiv v2）](https://arxiv.org/abs/2403.07974v2)
6. [HumanEval（arXiv v2）](https://arxiv.org/abs/2107.03374v2)
7. [SWE-bench（arXiv v3）](https://arxiv.org/abs/2310.06770v3)
8. [Lessons from the Trenches on Reproducible Evaluation of Language Models（arXiv v3）](https://arxiv.org/abs/2405.14782v3)
9. [When AI Benchmarks Plateau（arXiv v4，2026 预印本）](https://arxiv.org/abs/2602.16763v4)
10. [Are LLM Benchmarks Already Contaminated?（GEM 2026）](https://aclanthology.org/2026.gem-main.50/)
11. [On the Fragility of Benchmark Contamination Detection in Reasoning Models（ICLR 2026）](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a3860475ddbfb8c644c43f0dcd266b66-Abstract-Conference.html)
12. [Search-Time Contamination in Deep Research Agents（Findings EMNLP 2026）](https://aclanthology.org/2026.findings-emnlp.760/)
13. [Evaluating Large Language Models for Accuracy Incentivizes Hallucinations（Nature 2026）](https://doi.org/10.1038/s41586-026-10549-w)
14. [Judging the Judges: A Systematic Study of Position Bias（IJCNLP-AACL 2025）](https://aclanthology.org/2025.ijcnlp-long.18/)
15. [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)（代码仓库，复现时固定 commit）
16. [OpenAI Evals 迁移说明](https://developers.openai.com/api/docs/guides/evals)（Evals API 和 dashboard 于 2026-11-30 关闭；迁移时核对当前替代流程）
17. [Anthropic 评估指南](https://platform.claude.com/docs/en/test-and-evaluate/develop-tests)（厂商实践指南，不是跨模型标准）
18. [NIST AI RMF Measure](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/)（风险测量、评估和记录流程）
19. [Explaining Length Bias in LLM-Based Preference Evaluations（Findings EMNLP 2025）](https://aclanthology.org/2025.findings-emnlp.358/)
20. [Large Language Models are Inconsistent and Biased Evaluators（arXiv v1）](https://arxiv.org/abs/2405.01724v1)

论文链接支持对应来源的任务、方法和作者报告结果；代码仓库是实现入口，必须再固定具体 commit。任何来源都不能替代目标模型版本、目标数据切分和目标系统上的独立复测。

## 本章面试题

**Q1：一次推理评估的实验契约应包含什么？**
回答要点：包括模型 revision、任务与数据版本、训练/开发/测试切分、提示模板、采样参数、预算、工具权限、成功定义、oracle、运行环境和评估脚本。没有实验身份和协议，分数无法复现，也不能判断差异来自模型、预算还是评测器。

**Q2：答案、过程和任务完成指标怎样配合？**
回答要点：答案准确率回答最终是否正确；过程指标看步骤、引用、第一处错误和证据支持；任务完成指标还要包含工具执行、权限和外部状态。三者应做交叉表，分别报告失败类型，不能用一个平均总分掩盖“答案对过程错”或“过程对执行错”。

**Q3：污染和分布外评估应该怎样做？**
回答要点：检查训练截止时间、题目来源、去重与近重复，按时间和来源切分，并构造数字/实体/语序/干扰条件变体。报告污染比例、原题与变体差距、新题/隐藏题结果；无法排除污染时降低结论确定性，不能只凭公开测试高分宣称泛化。

**Q4：怎样公平比较不同推理预算？**
回答要点：使用相同任务集、模型、工具、验证器和成功定义，报告预算向量、总成本、p95 延迟、候选覆盖和最终选择准确率。比较质量—成本曲线，而不是只比较最高档位；若预算、工具或解码参数不同，必须明确并避免直接排名。

**Q5：配对统计和不确定性应该怎样报告？**
回答要点：同一批任务上比较两个策略应使用配对差值、bootstrap 区间或 McNemar 类检验，报告样本数、成功数和 p 值/区间。多个切片和指标要说明多重比较风险；小样本、零成功或极端比例应使用更稳健区间，不能只报一个百分点提升。

**Q6：LLM judge 有哪些偏差，怎样校准？**
回答要点：Judge 可能偏好长答案、格式、自信语气、位置或训练分布中的风格，也可能在数学、代码和引用上出错。应做位置交换、盲评、格式控制、与规则/人工/独立 verifier 对齐，报告一致性和分歧样本；关键决策不能只靠 judge。

**Q7：评估中最常见的失败模式有哪些？**
回答要点：只报最高分、只看最终答案、原题高分变体崩溃、污染未报告、用 judge 替代 oracle、平均分掩盖回归、评估器被模型利用、忽略环境和协议。每种都需要独立审计：保留所有实验、切分切片、固定配置并报告不确定性和失败案例。

**Q8：一份可复核的评估报告应怎样组织并支持决策？**
回答要点：先写实验身份、任务切分、推理配置和 oracle，再给分切片结果表（n、成功数、比例、区间、成本、延迟），附失败案例和反事实分析，最后写结论强度与缺失证据。报告应能指导下一轮是修数据、修 verifier、补工具还是调预算，而不只是一个排名。
