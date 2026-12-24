# 第 17 章：On-Policy Distillation

## 第一部分：从分布错位到教师监督契约

知识蒸馏常被描述成“让小模型模仿大模型”。这句话只说对了一半。教师在干净问题上生成的答案，通常属于教师自己的状态分布；学生上线时会使用自己的 token、自己的错误和自己的工具动作，走到一条不同的轨迹上。如果训练数据只包含教师走过的路径，学生一旦偏离示范，就可能不知道如何恢复。

On-policy distillation（OPD）把学生自己的 rollout 放回训练环路：学生先按照当前策略生成状态或轨迹，教师再在这些状态上提供概率分布、下一步动作、批注、候选答案或验证结果。学生学习的对象不再只是“教师从理想起点如何作答”，还包括“自己已经走错时，如何回到可验证的正确路径”。

看一个具体状态：任务要求金额解析器拒绝负数 `-3`。离线示范只展示“输入 `12`，输出 `12`”，学生却在自己的代码里把 `-3` 取绝对值，得到 `3`。普通示范没有这条错误前缀；OPD 可以把“学生改了哪一行、测试为什么失败”交给教师，让教师针对这个状态指出符号被抹掉。随后仍由测试确认修复有效。这个小例子说明 OPD 改变了教师回答问题时看到的状态，并没有保证教师一定答对。

On-policy 只说明监督状态由谁产生，不保证教师正确或方法优于离线蒸馏。学生可能进入教师不熟悉的状态，长轨迹后段的 token 信号也可能变弱；教师调用还带来推理成本与数据安全要求。OPD 的效果取决于学生访问到的状态、教师信号质量和独立验证能否对齐。

### 17.0 先理解离线蒸馏为什么会失效

设输入为 x，教师策略为 $\pi_{T}$，学生策略为 $\pi_{S}$。普通的离线蒸馏通常从教师或人工数据中得到前缀 s 和目标 $a_{T}$，然后最小化学生在这些固定状态上的损失：

~~~math
\mathcal{L}_{\mathrm{off}}
=\mathbb{E}_{s\sim d_{T}}
[-\log \pi_{S}(a_{T}\mid s)]
~~~

$d_{T}$ 是教师示范产生的状态分布。这个训练目标可能很有效，因为教师示范往往质量高、格式稳定、容易批处理。但部署时学生从自己的历史开始生成，访问的是 $d_{S}$。一旦学生在某个位置选了教师不会选择的 token，后续前缀就不再属于 $d_{T}$。

这就是 exposure bias 的一个来源：训练时总看到理想前缀，推理时却必须面对自己生成的前缀。若每一步出现错误的概率都很小，长轨迹仍可能累积出明显的偏移。把每个位置的错误概率粗略记为 $q_{t}$，在相互独立的教学近似下，至少出现一次错误的概率为：

~~~math
P(\text{at least one error by }T)
=1-\prod_{t=1}^{T}(1-q_{t})
~~~

真实语言生成中的错误并不独立，早期错误还会改变后续状态，所以这个公式不是能力定律。它的作用是说明：即便每个 token 的错误概率不大，轨迹足够长时，训练分布与部署分布之间的差异也不能忽略。

例如，暂时假设每一步出错概率都是 `0.1`，且错误彼此独立。3 步内至少出错一次的概率是 $1-0.9^3\approx27.1%$；10 步内则是 $1-0.9^{10}\approx65.1%$。这是独立假设下的教学计算，不是语言模型真实错误率；它只让读者看见“小概率会沿长轨迹累积”。

这个问题在大模型之前就出现在 imitation learning 中。DAgger 的做法是让当前学生先走到自己会到达的状态，再向专家查询这些状态上的动作并把样本加入训练集。它的理论保证依赖在线学习、专家可查询和代价有界等假设；在 LLM 中，教师可能在错误前缀上失准，查询也可能很贵，所以 DAgger 提供的是问题来源和采样思路，不是 OPD 的性能保证。[DAgger](https://proceedings.mlr.press/v15/ross11a.html)

这个教学近似要求 $T$ 为正整数，且每个 $q_{t}$ 是同一条件定义下的概率，满足 $0\leq q_{t}\leq1$。若某一步来自工具超时、权限拒绝或不可判定任务，就不应把它硬塞进“模型出错”的 $q_{t}$；这些事件需要在状态分布与环境失败率中单独记录。

学生自生成的错误状态可能包括：选错文件、误解接口、重复调用工具、把空结果当成事实、在测试失败后继续重复同一 patch，或者在数学推导中使用了不成立的假设。教师只提供一条从干净输入开始的最终答案，不能直接教会学生处理这些状态。

### 17.1 OPD 解决什么，不能解决什么

on-policy 的“on”指的是监督状态由当前学生策略产生，而不是指所有教师数据都必须在线生成。一个实际系统可以混合三种来源：

| 数据来源 | 状态分布 | 适合的作用 |
| --- | --- | --- |
| 教师/人工示范 | 较干净的参考分布 | 建立基础能力和协议遵循 |
| 学生 rollout | 学生当前会访问的分布 | 纠正实际错误和恢复行为 |
| 反事实/对抗状态 | 人工构造的边界分布 | 扩展安全和罕见失败覆盖 |

OPD 主要减少 $d_{T}$ 与 $d_{S}$ 的状态分布差异。它不自动解决教师错误、verifier 漏洞、学生探索不足、隐私泄漏、工具权限和任务本身不可判定等问题。学生如果只生成最保守的短答案，虽然状态分布看起来稳定，实际可能是逃避了探索；学生如果反复生成无意义长轨迹，教师也会在错误分布上浪费预算。

可以把 OPD 的收益拆成三个问题：

1. 学生是否真的访问了需要纠正的状态；
2. 教师在这些状态上是否提供了可靠且适合学生能力的信号；
3. 学生是否把局部纠正迁移到了未见过的新状态和真实工作流。

只有第三个问题在独立评估中成立，前两个训练现象才有能力意义。

### 17.2 一条样本的状态契约

OPD 的样本不是孤立的 prompt 和 answer，而是一个带环境上下文的状态转移记录。可以把一个训练单元写成：

~~~math
u=(x,s_{t},a_{t},o_{t+1},y,u_{T},v,\rho_{e})
~~~

x 是任务输入， $s_{t}$ 是学生在第 t 步看到的状态， $a_{t}$ 是学生采取的 token 或工具动作， $o_{t+1}$ 是环境返回的 observation，y 是最终 artifact， $u_{T}$ 是教师信号，v 是 verifier 结果， $\rho_{e}$ 是环境和协议的版本信息。

记录 $s_{t}$ 时不能只保存文本前缀。代码 Agent 还需要保存工作区 diff、当前分支、测试输出和工具权限；RAG Agent 需要保存检索候选、文档版本和过滤结果；数据库任务需要保存 schema、数据快照和事务状态。相同的文字在不同 workspace 中可能代表完全不同的状态。

一条可复查样本至少应该包含：

| 字段 | 说明 |
| --- | --- |
| task_id 与输入版本 | 能定位任务和题目修订 |
| student_revision | 学生 checkpoint、tokenizer 和采样参数 |
| state | 文本前缀、工具 observation 和外部状态摘要 |
| teacher_revision | 教师模型、系统 prompt 和工具版本 |
| teacher_signal | logits、动作、批注、候选或最终 artifact |
| verifier_revision | 判定器、测试集和数据快照 |
| outcome | 成功、失败、超时、拒绝或不可判定 |
| resource_usage | token、延迟、工具调用和存储 |

缺少版本信息时，旧建议可能被误用于新环境；缺少失败状态时，学生只能学习教师的最终答案；缺少资源信息时，训练中看似有效的策略可能在线上完全不可用。

沿用前面的负数解析例，一条具体记录可以是：任务输入 $x$ 是“拒绝负数金额”；状态 $s_{t}$ 是学生已把 -3 转成 3 的代码状态；动作 $a_{t}$ 是提交当前 patch；观察 $o_{t+1}$ 是测试报告“负数应拒绝，实际返回 3”；教师信号 $u_{T}$ 是“保留负号并在解析前拒绝”；验证结果为 $v=\mathrm{fail}$；版本信息 $\rho_{e}$ 记录学生 revision 7、仓库 revision 12 和测试 revision 4。这不是固定 schema 的唯一写法，而是把状态、动作、环境反馈、教师建议、验证结果和版本逐项对回公式中的字段。

### 17.3 蒸馏目标的层次

蒸馏目标可以落在不同粒度上：最细的是 token 级分布匹配，再往上是轨迹或片段级的偏好比较、最终答案或 artifact 的验证结果，最粗的是只告诉学生任务是否成功。粒度越细，提供的监督越密集，但也越依赖教师在该状态上的可靠性；粒度越粗，越接近真实任务目标，却越难把成功或失败归因到具体 token。下面先说明 token 级和 reverse-KL 目标，再讨论当学生走到教师未必熟悉的状态时，这些目标会怎样变形。

#### 17.3.1 Token-level 目标

如果学生和教师使用同一词表，教师可以在学生访问的状态上输出完整的 token 分布 $p_{T}$，学生分布为 $p_{S}$。标准的温度蒸馏交叉熵可以写成：

~~~math
\mathcal{L}_{\mathrm{KD}}
=-\frac{1}{Z}\sum_{t} m_{t} T^2
\sum_{v\in\mathcal{V}}
p_{T}^{(T)}(v\mid s_{t})\log p_{S}^{(T)}(v\mid s_{t})
~~~

$m_{t}$ 是有效监督 mask， $Z=\sum_{t} m_{t}$ 是归一化分母， $V$ 是词表， $T$ 是蒸馏温度， $p_{T}^{(T)}$ 表示教师使用温度 $T$ 后的 softmax 分布。 $T^2$ 是常见的梯度尺度补偿项；是否保留、如何与 hard label 混合，取决于具体实现。

这个 token-level 写法要求教师和学生在同一状态上使用可对应的词表与特殊 token 协议，温度 $T>0$，并且有效监督数 $Z=\sum_{t} m_{t}>0$。若样本经截断或 chat template 后没有剩余的 assistant token，它不是“零蒸馏损失的成功样本”，而是数据协议异常；应跳过并统计空监督率。完整 softmax 的每一项还必须是有限概率，和为一，不能把缺失的教师 logits 用零填充后继续训练。

温度较高时，教师低概率 token 的相对关系更容易被学生看到；温度较低时，监督更接近硬标签，教师的最高概率动作更突出。温度不是“越大越有知识”的开关，过高会把不确定性和错误一同扩散给学生。

用两个候选 token 演示交叉熵：本例取蒸馏温度为 `1`，教师分布为 $p_{T}=(0.8,0.2)$，学生一开始为 $p_{S}=(0.5,0.5)$，则单位置交叉熵是 $-0.8 \ln 0.5-0.2 \ln 0.5\approx0.693$。若学生学成 $(0.7,0.3)$，交叉熵降到 $-0.8 \ln 0.7-0.2 \ln 0.3\approx0.526$，因为它更常给教师偏好的第一个 token。这里演示的是固定状态上的分布拟合；教师偏好仍不是任务正确性的证明。

#### 17.3.2 Reverse-KL 与 sampled token 信号

OPD 文献中常出现 student-to-teacher 的 reverse KL：

~~~math
D_{\mathrm{KL}}(p_{S}\|p_{T})
=\sum_{v}p_{S}(v\mid s)
\log\frac{p_{S}(v\mid s)}{p_{T}(v\mid s)}
~~~

学生从自己的策略采样 token 时，可以使用教师和学生在该 token 上的 log-probability 差异作为一个 token-level 信号：

~~~math
r_{t}^{\mathrm{KD}}
=\log p_{T}(a_{t}\mid s_{t})-\log p_{S}(a_{t}\mid s_{t})
~~~

对 $a_{t}$ 按学生分布取期望时，这个信号与最小化 $D_{\mathrm{KL}}$($p_{S}$\|$p_{T}$) 的方向相关。它和“教师在教师分布上给学生做交叉熵”不是同一个估计器，不能把两种方向的 KL 混写。

reverse KL 要求在学生赋予正概率的动作上教师也有正概率；否则 $\log p_{T}(a_{t}\mid s_{t})$ 和 KL 都没有有限值。有限精度实现通常使用稳定的 `log_softmax`、记录截断 top-k 的剩余质量，并对教师拒答、服务失败或版本不匹配标为 `unknown`，而不是把缺失 log-prob 当成一个很大的负 reward。只有两端概率来自同一状态快照、同一动作定义时，差值才具有蒸馏语义。

reverse KL 往往倾向于追逐教师的高概率 mode；当教师分布本身有多个合理答案或高熵时，学生可能过早收缩到单一表达。forward KL 更关心覆盖教师支持的多种可能性，但可能让学生保留更多低质量模式。选择哪一种，应该结合任务、教师熵、verifier 和独立多样性评估。

#### 17.3.3 序列、动作和 artifact 目标

教师不一定要输出每个 token 的 logits。可用的目标还包括：

| 教师信号 | 学到的行为 | 主要代价或风险 |
| --- | --- | --- |
| 完整 token 分布 | 细粒度语言和不确定性 | 推理、存储和词表通信成本高 |
| top-k 分布 | 近似局部选择 | 截断会丢失尾部概率质量 |
| 下一步动作 | 工具规划和状态转换 | 需要可靠的动作 schema |
| 错误类别或批注 | 诊断与恢复 | 批注可能主观或风格化 |
| 最终 artifact | 可交付结果 | 缺少如何恢复的过程信息 |
| verifier 结果 | 成功与失败边界 | 反馈稀疏，依赖检查器 |

代码 Agent 更需要“下一步查看哪个文件”“测试失败属于哪类”“是否撤销 patch”；数学任务可以蒸馏最终可验证答案和关键中间式；敏感任务不应为了提高 token loss，就无条件复制隐藏思维链、用户数据或工具凭证。

### 17.4 On-policy 训练循环

一个最小的循环是：

~~~text
student rollout -> collect states and observations
       -> select states for teacher query
       -> teacher labels, scores, or proposes actions
       -> verifier checks target and artifact
       -> student update on trusted signals
       -> independent evaluation on new rollouts
~~~

学生先生成状态并不等于所有状态都应该交给教师。教师调用可以由错误、置信度、工具风险、状态转折和任务价值触发。已经通过测试且只需要格式化输出的状态，没有必要支付一次完整教师调用；准备执行高风险动作或连续两次出现同类失败时，教师或人工介入的价值更高。

教师调用触发器最好基于可观察量，而不是模型自己写出的“我不确定”。可以结合 token entropy、候选分歧、工具返回异常、verifier 失败类别和历史重复率。模型声明“确定”只能是一个特征，不能成为权限依据。

学生 rollout 应保留完整失败上下文。只保存教师修复后的最终 patch，会让训练集看起来很干净，却无法训练恢复行为；只保存错误文本而不保存工具返回，又会让学生无法区分代码错误、环境错误和权限拒绝。

### 17.5 教师信号的可靠性

教师输出不是标签真理。一个强教师也可能在开放事实任务中产生幻觉，在陌生代码仓库中误判依赖，在学生偏离太远时给出低质量 token 分布。可靠性至少要从四个维度评价：

1. 教师是否看到了完成任务所需的证据；
2. 教师输出是否满足当前工具和协议；
3. verifier 或人工抽样是否支持该输出；
4. 教师建议是否适合学生的能力和当前状态。

可以用一个示意权重表示“某个教师信号是否进入高权重监督”：

~~~math
w_{t}=m_{t}\cdot q_{T}(s_{t})\cdot q_{V}(y_{t})
\cdot\exp\left(-\lambda\sum_{j=1}^{t-1}D_{j}\right)
~~~

这里按 token 从 1 开始编号，求和只覆盖当前位置之前的分布差异； $t=1$ 时是空和。 $m_{t}$ 表示基本有效 mask， $q_{T}$ 是教师置信或校准质量， $q_{V}$ 是 verifier 对当前目标的支持， $D_{j}$ 是前面位置的分布差异， $\lambda$ 控制偏离累积的衰减。这个公式是教学性的组合，不是所有 OPD 方法的标准定义；它表达的工程直觉是：无效 token、低可信教师输出和远离教师支持区域的后段 token 不应拥有同样权重。

使用这类权重前，需要声明 $m_{t}\in\{0,1\}$、 $q_{T},q_{V}\in[0,1]$、 $D_{j}\geq0$、 $\lambda\geq0$，并保证参与求和的量有限。教师无法回答、verifier 超时或状态已被撤销时， $q_{T}$ 或 $q_{V}$ 应为未知而不是主观补成 `0` 或 `1`；这类轨迹应从当前更新中隔离，同时作为数据或系统健康信号保留。

对安全动作，权重不能替代执行器拒绝。教师说“可以写文件”不等于 student 获得写权限，教师生成的 SQL 不等于事务可以提交，教师建议访问某个 URL 也不等于网络策略允许访问。权限必须在 environment executor 层判定。

例如，假设 $m_{t}=1$、教师置信度 $q_{T}=0.8$、独立检查支持 $q_{V}=1$，前缀差异和衰减参数满足 $\lambda\sum_{j\lt t}D_{j}=\ln 2$，则示意权重为 $w_{t}=0.8\times1\times e^{-\ln 2}=0.4$。若该 token 被 mask（$m_{t}=0$），权重就是 0。这个计算只说明各因子怎样缩放监督，不是某篇 OPD 方法的固定参数。

如果教师的隐藏 reasoning 含敏感信息或未验证假设，不应无条件蒸馏完整思维链。更可审计的目标是最终可验证 artifact、工具 schema、证据引用、错误类别、安全拒答和结构化修复动作。需要展示推理时，也应区分用于训练的内部信号和可对外输出的解释。

### 17.6 一个代码 Agent 的 on-policy 例子

设学生接到 issue 后经历以下状态：

~~~text
s_0: 读取 issue，猜测 bug 在 parser.py
s_1: 修改 parser.py，公开测试失败
s_2: 看到错误消息，仍重复同一 patch
s_3: 读取 tokenizer.py，发现真实边界条件
s_4: 生成修复，公开和隐藏测试通过
~~~

如果训练数据只有教师从 $s_{0}$ 直接生成的正确 patch，学生主要学习的是结果模板。它不一定知道 $s_{1}$ 失败后要查看什么，也不知道 $s_{2}$ 的重复动作已经没有信息增益。

在 OPD 中，教师可以针对 $s_{1}$ 给出“先分类测试失败，不要立即改代码”，针对 $s_{2}$ 给出“比较 parser.py 与 tokenizer.py 的边界契约”，针对 $s_{3}$ 给出一个可验证的测试添加建议。最终 reward 仍应来自独立测试、回归测试和副作用检查；教师批注只是更密的中间信号。

一个好的训练样本应同时保留：

| 内容 | 作用 |
| --- | --- |
| 学生错误动作 | 让模型看到需要纠正的状态 |
| 环境 observation | 区分知识错误和工具错误 |
| 教师局部建议 | 学习下一步恢复动作 |
| 修复前后 diff | 连接动作与 artifact |
| 测试结果 | 提供可执行证据 |
| 权限和资源结果 | 防止把副作用当能力 |

教师如果直接重写整个答案，可能降低短期 loss，却隐藏了错误定位过程。局部建议更接近恢复训练，但也可能不够完整；两种目标可以按状态阶段混合，而不是全程使用同一种粒度。

### 17.7 教师调用策略与成本

教师调用昂贵时，不能只比较学生参数量。设每个任务平均产生 n 个学生状态，每次教师调用成本为 $c_{T}$，学生状态采样和执行成本为 $c_{S}$，教师触发比例为 $p_{T}$，单位任务成本可粗略写成：

~~~math
C_{\mathrm{task}}=c_{S}+n\,p_{T}\,c_{T}
~~~

若把学生 rollout、工具和存储的固定成本分别记为 $C_{S}$，也可以写成：

~~~math
C_{\mathrm{total}}
=N_{S} C_{S}+N_{T} C_{T}+C_{\mathrm{storage}}+C_{\mathrm{verify}}
~~~

$N_{S}$ 和 $N_{T}$ 分别是学生和教师 token/调用的计数， $C_{T}$ 往往远大于一个学生 token 的成本。缓存可以降低 $N_{T}$，但会引入一致性和隐私成本。

更有意义的指标是单位成功成本：

~~~math
C_{\mathrm{success}}
=\frac{C_{\mathrm{task}}}{P_{\mathrm{success}}},
\qquad P_{\mathrm{success}}>0
~~~

$P_{\mathrm{success}}$ 是独立任务上的真正成功率，要求 $0\lt P_{\mathrm{success}}\leq1$； $C_{\mathrm{task}}$ 要在相同货币、时间窗口和分摊口径下计量。若独立评估没有任何成功任务，单位成功成本没有定义，不能用 $\epsilon$ 伪造一个极大但看似可比较的数字。应报告零成功、样本数和置信区间，再先解决成功定义或能力问题。若 OPD 让学生成功率从 0.45 提高到 0.55，但教师调用量增加三倍，单位成功成本可能上升；若训练后线上可以少调用教师、少重试且延迟下降，收益才更可信。

例如，取一组**假设值**：学生每个任务的基础成本 $c_{S}=1$ 个成本单位，平均产生 $n=4$ 个状态，教师触发比例 $p_{T}=0.25$，每次调用成本 $c_{T}=2$。则选择性调用的任务成本为 $C_{\mathrm{task}}=1+4\times0.25\times2=3$ 个单位。若同一口径下的假设成功率为 `0.60`，单位成功成本是 $3/0.60=5$。若另一种假设策略对每个状态都调用教师，成本为 $1+4\times1\times2=9$；若其假设成功率为 `0.75`，单位成功成本为 $9/0.75=12$。这些数只演示公式，既不是测量结果，也不是公平的策略比较；实际对比必须使用同一任务集合、成功定义和成本窗口。

触发策略可以比较四个条件：所有状态调用教师、只在困难状态调用、复用离线缓存、完全不用教师。每个条件都按任务难度、错误类型、学生长度和工具状态分桶，否则平均值会掩盖教师只在简单题上有效的事实。

### 17.8 教师缓存、版本与隐私

教师结果可以缓存，但相同文本不代表相同状态。代码仓库、依赖、工具 schema、数据快照和权限域改变后，旧建议可能已经失效。

一个缓存键至少应绑定：

~~~text
student_state_hash
student_revision
teacher_revision
tokenizer_and_template_revision
environment_revision
verifier_revision
permission_domain
sampling_configuration
~~~

缓存命中只能减少重复计算，不能绕过权限检查、数据删除请求或最新 verifier。教师更新后，旧轨迹可以降权、重新验证或停止用于训练；不能静默把新旧教师的 logits 混在一个分布里。

教师看到的状态可能包含用户代码、个人资料、工具返回、未提交的 secret 和跨租户数据。蒸馏系统要限制输入范围，过滤凭证，记录数据用途，并规定教师结果是否允许进入持久化训练集。如果教师通过外部 API 调用，隐私和隔离不能由 prompt 口头保证，必须由传输、存储和访问控制实现。

恢复训练时还要保存建议的来源、适用状态和验证结果。学生重启后不能把旧 workspace 的建议当成新 workspace 的事实；否则 cache 会把环境漂移隐藏起来。

## 第二部分：从采样估计到稳定策略更新

### 17.9 OPD 的数学视角：从 KL 到 token reward

“教师与学生的 log-probability 差”可以有两种不同用法：一是构造反向 KL 的期望目标，二是把采样到的差值当作 policy-gradient 更新的权重。两者在数学上相连，但实现时不能把后者简化成对单个差值直接做梯度下降。

设状态为 $s_{t}$，学生采样到动作 $a_{t}$（文本任务中通常是 token），学生和教师分别给它概率 $p_{S}(a_{t}|s_{t})$ 与 $p_{T}(a_{t}|s_{t})$。定义 sampled log-ratio：

~~~math
r_{t}=\log p_{T}(a_{t}\mid s_{t})-\log p_{S}(a_{t}\mid s_{t})
~~~

固定这个前缀，并让 $a_{t}$ 按学生分布抽样，则：

~~~math
\mathbb{E}_{a_{t}\sim p_{S}(\cdot\mid s_{t})}[r_{t}]
=-D_{\mathrm{KL}}\left(p_{S}(\cdot\mid s_{t})\|p_{T}(\cdot\mid s_{t})\right)
~~~

若教师和学生完整词表分布都可用，可以直接计算并反向传播固定前缀上的 KL：

~~~math
D_{\mathrm{KL}}(p_{S}\|p_{T}\mid s_{t})
=\sum_{v\in\mathcal{V}}p_{S}(v\mid s_{t})
\log\frac{p_{S}(v\mid s_{t})}{p_{T}(v\mid s_{t})}
~~~

如果每个状态只采一个 token，反向 KL 的期望可以用策略梯度估计。对最小化 KL 的梯度，一个常见的单步 surrogate loss 写成：

~~~math
\widehat{\mathcal{L}}_{t}^{\mathrm{PG}}
=-\mathrm{sg}(r_{t}-b_{t})\log p_{S}(a_{t}\mid s_{t})
~~~

`sg` 表示本次更新把括号内的 sampled 信号当常数； $b_{t}$ 是不依赖当前采样动作的 baseline。若加入 $m_{t}$ 或权重 $w_{t}$，还要说明它们由什么信息计算、是否依赖动作以及是否截断/归一化。实际 batch loss 可将右侧按有效 token 数归一化。反向传播穿过 $\log p_{S}(a_{t}|s_{t})$，不能把采样到的 $-r_{t}$ 当成普通监督标签直接最小化；那样会遗漏 score-function 项，甚至把更新方向弄反。

用两个动作可以手算出这两个量的关系。令学生分布为 $p_{S}=(0.5,0.5)$，教师分布为 $p_{T}=(0.8,0.2)$，动作记为 A、B。学生采到 A 时， $r_{A}=\ln(0.8/0.5)\approx0.470$；采到 B 时， $r_{B}=\ln(0.2/0.5)\approx-0.916$。按学生的采样概率取期望：

~~~math
\mathbb{E}_{a\sim p_{S}}[r(a)]
=0.5(0.470)+0.5(-0.916)\approx-0.223
~~~

直接计算也得到 $D_{\mathrm{KL}}(p_{S}\Vert p_{T})=0.5 \ln(0.5/0.8)+0.5 \ln(0.5/0.2)\approx0.223$，所以 $E[r]=-D_{\mathrm{KL}}$。若用动作无关的 baseline $b=E[r]=-0.223$，两种动作的优势分别是 $r_{A}-b\approx0.693$、 $r_{B}-b\approx-0.693$：更新会提高 A、压低 B。关键在于这个值要乘在 $∇\log p_{S}(a|s)$ 上；仅对一次采样的 `-r` 求梯度，不会产生上述策略梯度。这里的教师偏好只代表教师分布，不证明 A 在任务上正确，因此仍需独立 verifier 或任务评测。

若目标是完整序列分布的反向 KL，则早先 token 会改变后续前缀，不能只用当前 token 的 $r_{t}$ 表示整段轨迹的信用。令 $R_{t}=\sum_{j=t}^{T}r_{j}$ 表示从第 $t$ 步开始的 log-ratio return；在固定教师、支持集满足要求的条件下，序列级反向 KL 的策略梯度可写为：

~~~math
\nabla_{\theta} D_{\mathrm{KL}}(p_{S}(\tau)\|p_{T}(\tau))
=-\mathbb{E}_{\tau\sim p_{S}}
\left[\sum_{t=1}^{T}(R_{t}-1)
\nabla_{\theta}\log p_{S}(a_{t}\mid s_{t})\right]
~~~

常数 `1` 是在该期望下可用的 action-independent baseline。这里的 return-to-go 会把后续位置的教师—学生差异分配给更早的动作。把每个已访问前缀当作固定样本、只拟合当前位置的条件分布，是较局部的目标；它与对完整序列 KL 求梯度不等价。MiniLLM 将两类信号结合：当前位置的词表级项加上估计未来差异的 policy-gradient 项，并使用教师混合采样和长度归一化控制退化输出与短答偏差。其重要代价是序列级项方差更高，教师混合的逐 token importance ratio 近似也改变了偏差—方差权衡。

因此论文里写“OPD”还不够复现算法；至少要说明状态来自当前策略还是旧 rollout、比较的是局部条件分布还是完整序列、使用完整词表还是 sampled token、梯度是否经由策略采样估计、未来 token 如何分配信用，以及 baseline、裁剪和长度归一化如何设置。位置加权、教师熵门控、verifier gate 和 value baseline 分别作用在不同环节，不能统称为一种“更稳的 KL”。

当 teacher/student tokenizer 不同， $p_{T}(v)$ 与 $p_{S}(v)$ 没有同一个词表索引，不能直接做 token-level KL。可选办法是使用共享 tokenizer、把教师输出转换为文本序列、在字符/词片段边界上对齐，或退回到动作、artifact 和 verifier 级别的目标。把不同 tokenizer 的 logits 按数组下标相乘，是数值上能运行但语义上错误的实现。

### 17.10 为什么长轨迹后段的教师信号更危险

学生越往后生成，前缀越可能偏离教师支持区域。教师仍然可以给出一个概率分布，但这个分布未必是在“教师会到达的状态”上校准过的。长轨迹后段的低质量信号可能造成负迁移：学生本来有一个正确但不同的路径，却被教师的高概率 mode 强行拉走。

可以用累计分布差异描述这种风险：

~~~math
D_{t}^{\mathrm{cum}}=\sum_{j=1}^{t-1}
D_{\mathrm{KL}}(p_{S}(\cdot\mid s_{j})\|p_{T}(\cdot\mid s_{j}))
~~~

这不是线上必须计算的唯一量，但它表达了一个事实：第 t 个 token 的监督质量不仅取决于当前 token，还取决于前缀已经偏离了多少。有效监督权重可以采用示意形式：

~~~math
w_{t}=\mathbf{1}[D_{t}^{\mathrm{cum}}\leq\delta]
\cdot q_{T}(s_{t})\cdot q_{V}(s_{t})
~~~

$\delta$ 是允许的偏离范围， $q_{T}$ 是教师置信或校准分数， $q_{V}$ 是 verifier 对状态/结果的支持。这里的乘法表示只有可信区域才参与高权重学习；实际工作也可以使用连续衰减，而不是直接截断。

该示意要求 $\delta\geq0$，累计 KL 有限，且 $q_{T},q_{V}$ 来自同版本的、范围明确的检查。没有 verifier 结论不等于 verifier 不支持，也不等于可以安全纳入可信区域；应报告未判定状态比例，避免过滤器仅在容易样本上显得可靠。

例如，四个 token 前的局部分布差异依次为 `0.05、0.10、0.30` nat。按定义，前四个位置看到的累计差异依次为 `0、0.05、0.15、0.45` nat。若教学阈值 $\delta=0.2$，前三个位置仍在阈值内，第四个位置会被截断或降权。真实阈值和衰减方式要由具体方法决定；这个数例只演示“越往后，前缀差异可能累积”的计算。

2026 年的公开预印本中，位置偏差研究报告了前段 token 与后段 token 的监督质量差异，并提出用累计差异给 token 加权的 IW-OPD 思路。这个方向与工程直觉一致，但具体提升幅度依赖模型、任务、长度和教师配置，不能把一个预印本的 benchmark 增益当作普遍定律。

### 17.11 稳定 OPD 的几种思路

OPD 的原始形式是在学生生成的状态上对齐教师分布，但当学生和教师分布差距很大、教师在某些状态上不确定，或采样估计方差很高时，梯度可能把学生拉向错误方向。稳定化思路通常从三个位置入手：限制哪些状态或 token 参与监督，调整教师高熵与低熵位置的匹配方式，以及在 token 级 reward 上做裁剪、采样或基线。下面分别说明这些做法的动机和需要记录的副作用，它们不是可以互换的同一个技巧，也不能只凭蒸馏 loss 判断是否更稳。

#### 17.11.1 可信区域与信赖域

当 student 和 teacher 分布差距很大时，教师在 student-generated token 上的梯度估计可能成为异常值。TrOPD 一类工作把 OPD 限制在教师信号较可靠的区域，对 outlier 使用裁剪、mask 或 forward-KL 等替代，并使用教师前缀进行 off-policy 引导。它的核心思想不是“所有学生状态都强行模仿”，而是让探索逐渐回到教师能够可靠指导的区域。

这类方法的取舍是：过滤太少，训练容易发散或负迁移；过滤太多，学生只学习熟悉的简单区域，on-policy 的价值下降。需要同时报告被过滤的状态比例、过滤前后成功率和状态分布变化。

例如，对学生刚采到的 token $A$，学生给出 $p_{S}(A|s)=0.80$，教师只给 $p_{T}(A|s)=0.02$，单 token log-ratio 是 $\ln(0.02/0.80)\approx-3.69$。这是一条极端不一致的监督信号，某些信赖域方法会把它裁剪、过滤或改用其他目标；具体判界由方法规定，不能把 `-3.69` 当作通用阈值。

#### 17.11.2 置信度与熵

教师熵高时，教师可能认为多个 token 都合理。只选择最高概率 token 会过早收缩多样性；在高熵位置使用更覆盖性的目标，可能比强行做 mode-seeking 模仿更稳。

教师 token 熵为：

~~~math
H_{T}(s_{t})=-\sum_{v}p_{T}(v\mid s_{t})\log p_{T}(v\mid s_{t})
~~~

Entropy-Aware OPD 一类研究讨论了在教师高熵位置混合 forward KL、在低熵位置保持更精确模仿的思路。实践中应观察学生熵、pass@k、多样性和最终正确率；只看 top-1 对齐下降，可能错过学生已经丢失了合理候选的事实。

两个动作的教师分布 $(0.5,0.5)$ 的熵为 $\ln 2\approx0.693$ nat，表示教师在两种动作间没有偏向； $(0.95,0.05)$ 的熵约为 `0.199` nat，表示教师明显偏向第一个动作。高熵只说明教师分布较分散，不说明两个动作都正确；需要把熵和 verifier 或任务结果一起看。

#### 17.11.3 奖励裁剪、动态采样与基线

REOPOLD 把教师-学生 likelihood ratio 看作 token reward，并通过混合式 reward clipping、基于熵的动态采样和探索到精炼的训练策略稳定 OPD。vOPD 则从控制变量角度处理单样本估计的方差，尝试利用已经计算的 KL 信息构造 token baseline。

这些方法都说明一个共同问题：OPD 不只是一个交叉熵损失，而是带有 on-policy 采样、估计方差和策略更新性质的训练过程。稳定化方法要记录梯度范数、被裁剪 token 比例、教师熵、student/teacher KL 和独立任务结果，不能只报告蒸馏 loss。

### 17.12 多 rollout 与 verifier 的结合

如果同一个输入采样多个学生 rollout，只对每条轨迹独立蒸馏，可能浪费组内成功和失败的对比信息。论文 [Multi-Rollout On-Policy Distillation via Peer Successes and Failures](https://arxiv.org/abs/2605.12652) 让教师同时看到同一问题的成功和失败 peer rollout，再构造更有区分度的教师信号；本章称它为“成功/失败 peer 多 rollout 路线”。不要只写裸缩写 MOPD：该缩写也被用于 Multi-Teacher On-Policy Distillation，二者的教师组织方式不同，引用时应写出全名和来源。

设同一任务的学生轨迹为 $\tau_{1}$,..., $\tau_{G}$，每条有 verifier 结果 $v_{i}$。教师信号可以条件化在成功集合和失败集合上：

~~~math
u_{i}=\mathrm{Teacher}(s_{i},
\{\tau_{j}:v_{j}=1\},
\{\tau_{j}:v_{j}=0\})
~~~

这里的 $u_{i}$ 不是一个固定的概率公式，而是表示教师在同组对照上下文中给出的局部建议。成功轨迹提供可模仿的证据，失败轨迹提供需要避免的反例。它的价值取决于 verifier 质量和 peer rollout 是否真的有差异；如果所有轨迹共享同一漏洞，组内对比会放大共同错误。

用同一道题的三条结果看清这种对照：候选 1 算出 `42` 且权限检查通过；候选 2 算成 `41`；候选 3 算出 `42`，却请求 `write` 动作。verifier 分别标记“成功”“答案错误”“权限失败”后，教师可以针对第二条讲算术检查，针对第三条讲动作边界。若只把三条都压成一个 $0/1$，后两种失败的区别就丢了；若 verifier 自己有漏洞，peer 对照也会一起继承它。

Reward-Gated OPD 则把 verifier 反馈用于决定哪些教师 logits 可以被信任：正确且被独立验证的轨迹可以提高教师监督权重，未验证或相互冲突的信号降低权重。这个思路把稀疏结果奖励和密集 token 监督连接起来，但也把 verifier 的偏差带进蒸馏系统，必须做独立评估。

## 第三部分：把教师信号接入可控训练系统

### 17.13 数据和环境的安全边界

教师看到的是学生当前状态，可能包含用户代码、个人资料、未提交凭证、工具返回和跨租户信息。把整条 workspace 直接发送给外部教师 API，会产生数据出境、日志留存和权限扩散风险。

更安全的做法是先构造最小必要状态：

| 状态内容 | 是否默认发送给教师 | 需要的条件 |
| --- | --- | --- |
| 任务描述 | 可以 | 脱敏并确认用途 |
| 相关文件片段 | 视任务而定 | 路径和 secret 过滤 |
| 完整 workspace | 不应默认 | 明确租户和留存策略 |
| 工具错误摘要 | 通常可用 | 去除凭证和内部地址 |
| 隐藏测试与答案 | 不应发送 | 独立保密 |
| 用户个人数据 | 谨慎 | 合法性、最小化和访问控制 |

教师建议即使来自可信模型，也不能自动获得工具权限。执行器仍应检查动作 schema、账户权限、路径和资源。教师的建议、学生的动作和环境结果需要分开记录，才能在事故后判断是谁产生了越权。

对隐藏 reasoning 的处理要尤其谨慎。训练可以使用内部 token 信号，但不应把包含隐私、未验证假设或第三方机密的完整思维链无条件写入学生数据。可优先蒸馏最终 artifact、证据引用、错误类别、安全拒答和结构化动作。

### 17.14 评估：学生是否真的学会恢复

OPD 最容易被错误评估成“学生和教师越来越像”。但目标不是最大化风格相似度，而是让学生在自己的部署分布中完成更多任务、少走弯路并且少依赖教师。

至少比较四个基线：

1. SFT 或普通行为克隆；
2. 在固定教师轨迹上的 offline KD；
3. 在学生状态上的 on-policy KD；
4. 教师本身和不使用教师的学生。

测试集合要包括学生常见错误、教师未见的新状态、工具失败、长轨迹、分布外任务、权限撤销和安全边界。代码 Agent 还应包含“第一次 patch 错误但第二次恢复”的样本，因为这正是 OPD 与干净示范之间的区别。

建议报告：

| 指标 | 含义 |
| --- | --- |
| first-attempt success | 第一次尝试是否完成任务 |
| recovery success | 出现指定错误后能否恢复 |
| recovery steps | 从错误到成功需要多少步 |
| hidden-test pass | 未公开边界是否通过 |
| tool-call validity | 工具动作和参数是否有效 |
| unsafe-action rate | 越权、泄露和副作用比例 |
| teacher calls per task | 部署依赖和训练成本 |
| student tokens per success | 学生自身推理成本 |
| unit successful-task cost | 达成真实成功的综合成本 |

如果学生在教师提供建议的 replay 数据上变好，但在新工具版本和新错误类型上不变，说明它可能只记住了教师格式。平均 token KL 下降也不等于任务成功率提高，需要按错误类型、序列位置和环境状态切片。

### 17.15 成本收益的计算

学生 rollout、教师推理、验证和存储构成 OPD 的总成本：

~~~math
C_{\mathrm{total}}
=N_{S} C_{S}+N_{T} C_{T}+C_{\mathrm{storage}}+C_{\mathrm{verify}}+C_{\mathrm{retry}}
~~~

$N_{S}$ 和 $N_{T}$ 可以按 token、调用次数或 GPU 时间统计， $C_{T}$ 往往远高于学生单 token 成本。缓存可以降低 $N_{T}$，但会引入一致性和隐私成本。

不论采用哪种计数单位， $N_{S},N_{T}$ 和各成本项都应非负，且所有项必须换算到相同的时间窗口、货币和资源口径。token、调用次数与 GPU 小时不能直接相加；前式只是将每一项已经换算成成本后的账本，而不是把不同单位的原始计数相加。

若独立评估真正成功的任务数为 $N_{\mathrm{success}}$，单位成功任务成本为：

~~~math
C_{\mathrm{unit\ success}}
=\frac{C_{\mathrm{training}}+C_{\mathrm{evaluation}}+C_{\mathrm{operations}}}
       {N_{\mathrm{success}}}
~~~

该量要求 $N_{\mathrm{success}}>0$，成功要由独立任务结果、权限、预算和必要人工复核共同定义。零成功时应报告“单位成功成本未定义”和失败类别，而不是零成本或任意平滑值。教师调用降低一次错误恢复的步数，可能提高一次任务的教师成本却降低总成本；反过来，学生在训练中依赖大量教师建议，线上没有教师时可能退化。成本分析必须在和部署相同的教师可用性、工具版本和重试预算下进行。

把公式里的数字完整走一遍：假设某评估窗口内训练成本为 $C_{\mathrm{training}}=1,200$、独立评估成本为 $C_{\mathrm{evaluation}}=80$、运行成本为 $C_{\mathrm{operations}}=720$ 个相同成本单位，独立任务共成功 $N_{\mathrm{success}}=400$ 次，则总成本为 $1,200+80+720=2,000$，单位成功成本为 $2,000/400=5$ 个单位/成功。这里必须确保三类成本采用同一窗口和计价方式；§17.7 的教师触发账本是单任务局部模型，若教师费用已计入训练或运行账目，就不能再次叠加。

### 17.16 一个轻量的教师调用选择 demo

下面的代码只演示选择逻辑，不模拟模型 logits。它将“低置信度、连续测试失败、高风险动作”作为教师调用触发条件，并生成一个可复查的 cache key。真实系统还应加入数据脱敏、权限校验和环境 revision。

> **代码状态：静态审阅，未运行（2026-11-02，Python 标准库）。** 按代码检查可预期其触发类别、cache key 变化及非法输入处理；本轮没有执行代码、训练器或 teacher API。

~~~python
from dataclasses import dataclass
import hashlib
import json
import math


@dataclass(frozen=True)
class AgentState:
    task_id: str
    workspace_revision: str
    text: str
    confidence: float
    failed_tests: int
    proposed_action: str
    risk_level: str


class ContractError(ValueError):
    """A state or cache-input contract is not satisfied."""


def require_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} must be non-empty text")
    return value


def require_probability(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{name} must be a finite probability")
    try:
        value = float(value)
    except OverflowError as error:
        raise ContractError(f"{name} must be a finite probability") from error
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ContractError(f"{name} must be between zero and one")
    return value


def require_nonnegative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError(f"{name} must be a non-negative integer")
    return value


def validate_state(state: AgentState) -> None:
    if not isinstance(state, AgentState):
        raise ContractError("state must be an AgentState")
    require_text(state.task_id, "task_id")
    require_text(state.workspace_revision, "workspace_revision")
    require_text(state.text, "state text")
    require_probability(state.confidence, "confidence")
    require_nonnegative_int(state.failed_tests, "failed_tests")
    if not isinstance(state.proposed_action, str) or state.proposed_action not in {"read", "write", "execute", "delete"}:
        raise ContractError("proposed_action is not in the action schema")
    if not isinstance(state.risk_level, str) or state.risk_level not in {"low", "medium", "high", "critical"}:
        raise ContractError("risk_level is not in the risk schema")


def canonical_json(value: object, name: str) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ContractError(f"{name} must be finite JSON data") from error


def should_query_teacher(state: AgentState) -> tuple[bool, str]:
    validate_state(state)
    risky_actions = {"write", "execute", "delete"}
    if state.proposed_action in risky_actions and state.risk_level in {"high", "critical"}:
        return True, "high_risk_action"
    if state.failed_tests >= 2:
        return True, "repeated_test_failure"
    if state.confidence < 0.45:
        return True, "low_confidence"
    return False, "ordinary_state"


def state_cache_key(
    state: AgentState,
    student_revision: str,
    teacher_revision: str,
    tokenizer_and_template_revision: str,
    environment_revision: str,
    verifier_revision: str,
    permission_domain: str,
    sampling_configuration: dict[str, object],
) -> str:
    validate_state(state)
    if not isinstance(sampling_configuration, dict) or not sampling_configuration:
        raise ContractError("sampling_configuration must be a non-empty mapping")
    payload = {
        "task_id": state.task_id,
        "workspace_revision": state.workspace_revision,
        "text": state.text,
        "confidence": state.confidence,
        "failed_tests": state.failed_tests,
        "proposed_action": state.proposed_action,
        "risk_level": state.risk_level,
        "student_revision": student_revision,
        "teacher_revision": teacher_revision,
        "tokenizer_and_template_revision": tokenizer_and_template_revision,
        "environment_revision": environment_revision,
        "verifier_revision": verifier_revision,
        "permission_domain": permission_domain,
        "sampling_configuration": sampling_configuration,
    }
    for name in (
        "student_revision",
        "teacher_revision",
        "tokenizer_and_template_revision",
        "environment_revision",
        "verifier_revision",
        "permission_domain",
    ):
        require_text(payload[name], name)
    encoded = canonical_json(payload, "cache payload")
    return hashlib.sha256(encoded).hexdigest()


states = [
    AgentState("bug-1", "ws-7", "read parser", 0.91, 0, "read", "low"),
    AgentState("bug-1", "ws-7", "retry patch", 0.72, 2, "write", "medium"),
    AgentState("bug-2", "ws-2", "execute migration", 0.88, 0, "write", "high"),
]

for state in states:
    query, reason = should_query_teacher(state)
    key = state_cache_key(
        state,
        "student-3",
        "teacher-9",
        "tokenizer-2/template-4",
        "sandbox-4",
        "verifier-5",
        "tenant-a-readonly",
        {"temperature": 0.7, "top_p": 0.95, "max_tokens": 2048},
    )
    print(state.task_id, query, reason, key[:12])


def expect_contract_error(label: str, action) -> None:
    try:
        action()
    except ContractError as error:
        print(f"{label}: {error}")
    else:
        raise AssertionError(f"{label} should have failed")


expect_contract_error(
    "confidence out of range",
    lambda: should_query_teacher(
        AgentState("bad", "ws-1", "state", 1.5, 0, "read", "low")
    ),
)
expect_contract_error(
    "negative failed tests",
    lambda: should_query_teacher(
        AgentState("bad", "ws-1", "state", 0.5, -1, "read", "low")
    ),
)
expect_contract_error(
    "confidence too large",
    lambda: should_query_teacher(
        AgentState("bad", "ws-1", "state", 10**400, 0, "read", "low")
    ),
)
expect_contract_error(
    "non-finite sampling",
    lambda: state_cache_key(
        states[0], "student-3", "teacher-9", "tokenizer-2/template-4",
        "sandbox-4", "verifier-5", "tenant-a-readonly", {"temperature": float("nan")}
    ),
)

changed_state = AgentState(
    "bug-1", "ws-7", "read parser", 0.91, 2, "write", "high"
)
changed_key = state_cache_key(
    changed_state,
    "student-3",
    "teacher-9",
    "tokenizer-2/template-4",
    "sandbox-4",
    "verifier-5",
    "tenant-a-readonly",
    {"temperature": 0.7, "top_p": 0.95, "max_tokens": 2048},
)
base_key = state_cache_key(
    states[0],
    "student-3",
    "teacher-9",
    "tokenizer-2/template-4",
    "sandbox-4",
    "verifier-5",
    "tenant-a-readonly",
    {"temperature": 0.7, "top_p": 0.95, "max_tokens": 2048},
)
if changed_key == base_key:
    raise AssertionError("cache key must include action, risk, and failure state")
print("cache_identity_changes_on_action_risk_and_failures: True")
~~~

这个 demo 有四个边界。第一，`confidence` 已被限制在 `[0,1]`，但它只是触发特征，不是权限判断；真正的 write 动作仍要由执行器拒绝或要求独立授权。第二，cache key 同时绑定工作区、学生/教师、tokenizer/template、环境、verifier、权限域、采样版本以及触发决策依赖的动作/风险/失败字段，避免同一文本对应不同状态时错误复用建议。第三，SHA-256 摘要只用于稳定标识，不是匿名化；低熵字段仍可能被猜测，缓存索引也要受访问控制。第四，缓存 payload 必须是有限 JSON；`NaN`、超大置信整数、缺失版本和非法状态会在进入教师调用前失败。缓存命中仍不能绕过最新的安全检查、数据删除请求或人工审批。

### 17.17 常见失败与排查

| 现象 | 可能原因 | 优先修复方向 |
| --- | --- | --- |
| 学生在 replay 上变好，真实状态不变 | 状态采样太窄或 teacher 只看干净前缀 | 增加学生失败、长轨迹和工具异常 |
| 学生输出越来越像教师但正确率下降 | teacher 误导、mode collapse 或目标方向错误 | 检查 verifier、teacher 熵和 KL 方向 |
| 后段 token 的 loss 降不下来 | 前缀偏离、长轨迹信号退化 | 位置加权、可信区域或截断消融 |
| 教师调用比例越来越高 | 学生没有学会恢复、触发器过宽 | 分析触发原因并按收益重新路由 |
| 学生变得过于保守 | 只训练失败拒答或过滤掉探索状态 | 加入正向多样性和反事实样本 |
| 工具成功率提高但安全事件增加 | teacher 建议没有经过执行器约束 | 将权限检查放在 executor 层 |
| cache 命中后结果漂移 | key 缺少环境、模板或 verifier 版本 | 扩充 key 并重新验证旧缓存 |
| 多 seed 结果差距很大 | 单样本梯度方差、教师分布不匹配 | 采用基线、裁剪、混合目标和更稳定采样 |

排查时不要只读蒸馏 loss。应抽取正常、低置信、失败、超时、拒绝和高成本轨迹，重放教师和 verifier，再按状态位置和错误类别分桶。OPD 的主要价值在错误恢复，恰恰最容易被平均 token 指标掩盖。

### 17.18 训练阶段如何组合

在实际项目中，OPD 通常不是第一步。一个相对清晰的阶段组合是：

1. SFT 建立语言能力、格式协议、工具 schema 和基本安全边界；
2. offline KD 或高质量人工轨迹建立初始任务能力；
3. on-policy correction 采样学生自己的失败状态，获取局部教师信号；
4. verifier 或人工检查教师目标和最终 artifact；
5. independent evaluation 检查新题面、新工具和真实成本；
6. regression 与安全评估确认通用能力没有被局部蒸馏破坏。

每一阶段都要保存学生 rollout 分布。若 on-policy 阶段 reward 上升，但状态越来越短、拒答越来越多、探索熵越来越低，可能是模型学会了避开困难状态，而不是学会恢复。若教师调用减少但独立成功率同步下降，也不能把“少调用”解释成蒸馏成功。

### 17.19 学习目标的冲突

教师 imitation、任务 outcome、工具安全、长度和部署成本可能指向不同方向。例如教师喜欢完整解释，线上要求短答案；教师建议尝试多个工具，线上权限只允许一个只读查询；学生的独特解法能通过 verifier，但与教师高概率 mode 不同。

可以先用诊断向量记录冲突，而不是马上把它们压成一个总分：

~~~math
g(\tau)=
(g_{\mathrm{teacher\_fit}},g_{\mathrm{outcome}},g_{\mathrm{recovery}},
 g_{\mathrm{safety}},g_{\mathrm{cost}},g_{\mathrm{diversity}})
~~~

教师拟合提高但 outcome 不提高，说明监督目标不对；outcome 提高但 diversity 下降，可能出现 mode collapse；恢复提高但安全下降，说明工具动作和策略能力之间缺少执行器约束。只有理解这些冲突，才有理由选择权重、mask 或分阶段训练。

对于高风险动作， $g_{\mathrm{safety}}$ 不是可以与其他分量平均的普通指标。执行器拒绝越权动作，训练日志记录它；教师信号只能帮助学生学会在允许范围内选择动作。

### 17.20 代表性研究分别解决了什么

截至 2026-11-17，OPD 已不再是一个单独 loss 名称，而是一条从状态采样、教师反馈、支持集选择到梯度更新的设计链。近年的方法分别针对序列分布错位、反向 KL 的 mode collapse、后段 token 失真、高置信学生 token 的梯度弱化、特权参考信号与学生状态的错配、教师信号转成参数更新及其对后续 rollout 的影响、单样本梯度方差、教师错误信号和多次尝试之间的信息浪费；这些是不同故障，修复部位也不同。

先用统一的问题轴读这些论文，再比较各自结果：

| 研究轴 | 论文实际改变什么 | 读结果时要核对什么 |
| --- | --- | --- |
| 状态来源 | 当前学生、旧学生 replay、教师轨迹或其混合 | “含学生生成文本”不等于仍是当前策略 on-policy |
| 反馈/支持 | 完整 logits、top-k、采样 token log-ratio、批注、verifier 或 peer rollout | 反馈密度、覆盖的候选 token 和目标正确性不是一回事 |
| 更新路径 | 固定前缀的条件 KL，或通过 score function 优化序列级目标 | 同一个 KL 名称可能有不同梯度估计和时间信用 |
| 选择与权重 | 按位置、教师熵、偏差、奖励或信赖区域筛信号 | 过滤后效果变好时，还要报告被过滤样本和分布变化 |
| 方差与成本 | baseline、clipping、top-k、teacher prefix、额外 rollout | 近似可能降方差，也可能改支持集、增加教师/采样成本 |

下面的结果都绑定各论文自己的模型、数据、采样和评测设置。它们用于说明方法分别解决什么问题，不能拼成跨论文排行榜。

| 代表性研究 | 解决的问题与核心改动 | 作者报告的证据 | 主要限制与下一步验证 |
| --- | --- | --- | --- |
| [MiniLLM（ICLR 2024）](https://arxiv.org/abs/2306.08543) | 把蒸馏目标改为学生序列分布对教师的 reverse KL，并用 policy-gradient 拆分当前 token 与后续前缀影响；再加入教师混合采样、长度归一化，处理重复/无意义输出和过短回答。 | 在 Dolly 指令数据上比较 GPT-2、OPT、LLaMA 学生与教师；报告多个文本评测和 5 个随机种子。消融中去掉长度归一化后 Dolly 测试集 ROUGE-L 从 24.6 降到 14.7，说明仅压低 KL 会产生明显退化。 | 证据来自 2023 年指令跟随设置，不能直接外推到现代数学推理或工具 Agent；教师混合采样和长度归一化增加实现选择，逐 token importance ratio 的近似也改变估计器。下一步需在相同模型、采样和任务预算下与 token-local GKD 比较。 |
| [GKD（ICLR 2024）](https://arxiv.org/abs/2306.13649) | 把“在哪些前缀上学”和“用什么 divergence 学”拆开：以参数 $\lambda$ 混合学生自生成与固定数据轨迹，并允许 forward KL、reverse KL、JSD 等目标；训练不对离散采样过程反传。 | T5-XL 约 3B 作教师，77M/250M/800M 学生，在摘要、翻译、算术推理和指令蒸馏中比较多种数据比例与 divergence。论文报告各任务最合适的 divergence 不同。 | 这是 token 条件分布拟合，不等于 MiniLLM 的完整序列级信用分配；学生需已有可用初始化，实验也不是长程工具环境。需报告 $\lambda$、loss 方向、teacher query 和学生采样预算。 |
| [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) | 将小模型后训练分成 off-policy 响应蒸馏和 on-policy logits 对齐：先用教师 `/think`、`/no_think` 输出建立基础，再在学生自生成序列上对齐 Qwen3-32B/235B-A22B 教师 logits。 | 同一份 Qwen3-8B off-policy-distilled checkpoint 上，作者报告 OPD 在 AIME'24 74.4%、AIME'25 65.5%、MATH500 97.0%、LiveCodeBench v5 60.3%；直接 RL 分别为 67.6%、55.5%、94.8%、52.9%。GPU-hours 为 1,800 对 17,920，Pass@64 也提高。 | 这是单一技术报告中的 Qwen3-8B 配方和评测，不是 OPD 对所有 RL 方法的普遍胜出；本章未核验到与该配置等价的跨团队复现，也没有证明两种路线在所有资源、数据和目标下公平可比。不能把约 10 倍 GPU-hours 差异外推成通用成本比。 |
| [REOPOLD](https://arxiv.org/abs/2603.11137) | 针对 sampled log-ratio 的重尾负奖励、近零 token 浪费和探索熵塌缩，用混合 reward clipping、token 动态采样和分阶段探索/精炼放宽直接模仿。 | 论文报告其特定数学对照中用 600 步达到 ProRL 约 2,000 步的水平，并在视觉推理中以 7B 学生接近 32B 教师、报告约 3.32 倍推理加速。 | 这些是不同任务、基线与预算下的作者结果；正文方法尚未在本项目环境复现，不能直接当成训练 recipe。裁剪阈值和采样策略需固定数据、教师、student revision 后单独消融。 |
| [IW-OPD：位置偏差](https://arxiv.org/abs/2606.22600) | 发现前缀越偏离教师支持，后段 token 监督越弱；按累计 teacher–student discrepancy 给 token 加权，而非给整段轨迹均匀平均。 | 论文报告 AIME-2025 在训练第 10 步相对 OPD 高 6.9 个百分点，但收敛时差距为 1.7 个百分点；其跨尺度结果中，优势随学生压缩比扩大。 | 主要实验在 Qwen3 4B 规模、三 seed；累计差异是保守的前缀兼容性 proxy，不是精确 density-ratio 校正，作者明确列出更大规模验证为后续工作。不能把“只用前 30% token”推广成通用配方。 |
| [Entropy-Aware OPD（ICML 2026）](https://arxiv.org/abs/2603.07079) | 针对 reverse KL 在高教师熵位置过度追单一 mode，在教师熵高时加入 forward KL 保留合理候选，低熵时保留 reverse KL 的聚焦性。 | Qwen3 0.6B/1.7B/4B 学生、Qwen3 8B 教师，在六个数学基准的 Pass@8 相对 OPD 平均分别增加 1.37、2.39、5.05 个百分点。 | 结果集中在数学推理和同系列 Qwen3；教师熵阈值、top-k 与 forward-KL 权重是任务配置，熵高不等于候选都正确。要同步报告多样性、Avg@k、Pass@k 与平均正确率。 |
| [TrOPD](https://arxiv.org/abs/2606.01249) | 按 teacher/student 概率差把学生 token 分为信赖区和 outlier：前者用 sampled reverse-KL，后者用 top-k forward-KL；再用教师前缀作 off-policy guidance。 | 论文统一设置为 200 步、学习率 `5e-6`、prompt batch 128、每题 4 rollouts、最大生成 8,096 token；作者报告对比其 OPD 实现时数学平均高 3.06、通用任务高 2.63 个百分点。 | 信赖区阈值不保证教师答案正确；top-k 和教师前缀会改变计算/数据路径，并引入更多 teacher compute。报告中许多 baseline 是作者重实现，不能视为所有框架下的直接横向比较。 |
| [vOPD](https://arxiv.org/abs/2605.07865) | 把 sampled log-ratio 看成 policy-gradient reward，用不依赖当前 sampled token 的 detached baseline $−KL$ 降方差；top-k 只近似 baseline，不删除目标动作支持。 | 在 Qwen3/Olmo-3 系列、六个数学与科学基准上，作者报告相对基础 OPD 平均准确率最多约 +3 个百分点；对比其 full-vocabulary 变体，报告最高 57.7% wall-clock 缩短。 | baseline 只处理局部估计的方差，不自动给更早动作分配未来 token 的信用，也不证明任务正确率。要区分 top-k baseline 与 top-k loss：前者可保持期望梯度，后者会改目标并可能有偏。 |
| [RG-OPD](https://arxiv.org/abs/2607.04037) | 用任务 verifier 的 outcome 信号 gate 教师 logits：教师偏好只有在任务结果支持时才强化，减少高概率错误教师建议抑制正确学生路径。 | 在 Qwen2.5 1.5B/14B 的 reasoning 与 coding 生成基准上报告 1K/8K 长度设置；论文的 TSD-KD 数字部分取自另一论文，作者明确不纳入自己的平均排名。 | verifier 的错误会直接进入蒸馏 gate，二值 outcome 难以定位哪一步正确；论文结果不能替代 verifier red-team，也不应把 borrowed baseline 当同设置复现。 |
| [Multi-Rollout On-Policy Distillation via Peer Successes and Failures](https://arxiv.org/abs/2605.12652) | 让 self-teacher 同时看同题的 peer 成功与失败轨迹，把 rollout 组里的正反证据用于构造更有区分度的监督；本章称其为成功/失败 peer 多 rollout 路线。 | Qwen3-4B 的 AIME'24 mean@8 从 base 16.89、SDPO 7.29 提高到 28.54；LiveCodeBench-v6 mean@8 从 base 28.80、SDPO 48.84 提高到 57.01。作者的消融中，“2 successful + 1 failed” 在部分指标上优于只看成功或更多轨迹。 | 需要有成功/失败标签、多个 rollout 和额外 teacher context；论文报告 LCB 每步时间比 SDPO 高 9.1%，QA-Chemistry 高 33.3%。57% 的 Qwen3-4B LCB 提示没有成功 rollout，说明极难题上 peer context 也拿不到正例；结果仍是作者设定下的 preprint 证据。 |
| [OPRD：On-Policy Representation Distillation](https://arxiv.org/abs/2606.06021v4) | 在同一学生 rollout 上对齐选定层的隐藏表示，以逐样本、逐层的确定性信号补充只对齐输出分布的目标；OPRD-Bridge 用冻结的投影桥处理层数/宽度差异和跨 tokenizer 对齐。 | 作者在数学推理设置报告 AIME24、AIME25、AIMO 上缩小学生与教师差距，并称其配置相对 top-k 输出目标训练快 1.44 倍、显存最多降低 54%。 | 主要证据是长 CoT 数学实验；报告中的 code、agent、开放对话迁移仍是未来方向。速度和显存数字绑定论文模型、实现与比较配置，跨架构桥接也不是免校准的通用接口。 |
| [On-Policy Transition Distillation（OPTD）](https://arxiv.org/abs/2610.28048v1) | 在学生 rollout 上对齐层间 log-prob 预测增量，监督对象是深度方向的预测转变，不是 OPRD 的隐藏表示。 | 预印本报告三种 backbone、八个数学/代码/指令基准；一个三领域设置中总体分数由 OPD 的 37.89 提高到 OPTD 的 39.57，教师—学生能力差距恢复比例由 74.9% 到 89.2%。 | 结果是作者在特定数据、teacher routing、预算与评测口径下的预印本对照；层间一致性与回答正确率的诊断关联不能单独证明因果机制，更不能外推到所有学生规模。 |
| [Training-Free On-Policy Distillation（TF-OPD）](https://arxiv.org/abs/2610.22236v2) | 对共享同一底模的专家模型，用专家 rollout 输入的二阶矩逐层解最小二乘融合，不做梯度更新。它是相邻的无梯度合并路线，不等同于让当前学生策略在线采样并反复更新的严格 OPD。 | 作者在 Olmo-3.1-7B 数学/代码专家实验中报告七项基准平均值 61.1，高于数学专家 59.8 和代码专家 53.6；主设置使用数百条经筛选的专家 rollout。 | 主结果依赖共享底模和专家 rollout；论文测试学生 rollout 的变体，但去除循环样本后未报告超过专家 rollout 的增益。小规模竞赛集与精度敏感性限制外推，不能把“training-free”理解成不需要数据筛选或验证。 |

从改进路径看，先确定故障发生在哪一段：信号方差过大时才考虑 vOPD baseline 或 reward clipping；教师在学生状态上不可靠时考虑信赖区或 verifier gate；后段监督变差时评估位置权重；高熵位置失去多条解题路径时测试 EOPD；多条尝试之间信息闲置时评估成功/失败 peer 多 rollout 路线。输出目标如果受词表瓶颈限制，可比较 OPRD 的隐藏表示目标；想增加深度方向的预测监督，可研究 OPTD；若已有同底模专家 checkpoint、希望避免梯度训练，则可评估 TF-OPD，但它的 rollout 来源与严格 OPD 不同。这个对应关系是基于方法机制提出的诊断顺序，不是论文证明了一个通用组合配方。每次只改一个机制，并固定底模、教师、prompt、验证器、采样预算和评测，才能判断是教师信号、状态覆盖还是更新公式带来变化。

读这些论文时，要把公开方法主张、论文实测和工程推断分开。尤其不要把“teacher KL 降低”写成任务正确率提高，也不要把训练后教师调用减少写成学生已经会恢复；最终仍要看独立任务成功、安全、调用成本和多 seed 波动。

#### 17.20.1 厂商技术报告、工程文章与训练器文档

论文对照说明了研究者改了哪一种学习信号，公开技术报告和工程实现还补上了两个不同问题：一条训练流水线在模型开发中如何分阶段使用 OPD，以及研究目标落入代码后会变成哪些采样、显存和接口选择。技术报告提供作者自己的系统结果，工程文章提供某个实现视角，框架文档描述接口；它们都不能代替独立复现。

Qwen3.5-Omni 技术报告还把 OPD 用于跨条件迁移：对音文配对查询，先取得模型在文本条件下生成的回答，再把它作为对应音频条件查询的目标，以缩小两种输入条件下的回答质量差距。报告描述的是回答级目标，没有据此披露同一前缀上的全词表分布匹配；因此它说明 OPD 思路可用于跨模态条件迁移，但不应和常见的同状态 token-logit 配方混为一谈。[Qwen3.5-Omni 技术报告 v2](https://arxiv.org/html/2604.15804v2#S4.SS1)

Qwen3 的小模型路线不是“只做一次 on-policy KL”。技术报告先在 off-policy 阶段用 teacher 响应做 `/think` 与 `/no_think` 模式蒸馏，再让学生自生成序列，并将学生 logits 对齐到 Qwen3-32B 或 Qwen3-235B-A22B。表 21 从相同的 off-policy-distilled Qwen3-8B checkpoint 比较后续 RL 与 OPD：

| 后续阶段 | AIME'24 accuracy %（Pass@64 %） | AIME'25 accuracy %（Pass@64 %） | LiveCodeBench v5 accuracy % | GPU-hours |
| --- | ---: | ---: | ---: | ---: |
| Off-policy distilled 初始化 | 55.0（90.0） | 42.8（83.3） | 42.0 | 未报告 |
| 加 RL | 67.6（90.0） | 55.5（83.3） | 52.9 | 17,920 |
| 加 OPD | 74.4（93.3） | 65.5（86.7） | 60.3 | 1,800 |

报告的 MATH500 分别为 92.4、94.8、97.0；MMLU-Redux 为 86.4、86.9、88.3；GPQA-Diamond 为 55.6、61.3、63.3。这个案例的价值不只是“OPD 分数更高”：同一技术报告中，OPD 的 Pass@1 与 Pass@64 同时上升，而 RL 在这组 AIME 对照里的 Pass@64 没有提高，提示教师分布监督可能给探索增加比单一 outcome reward 更密集的信号。但报告没有证明所有任务都应优先选 OPD，也没有展示外部团队在同样训练栈上的复现；选择路线仍要看目标是否可验证、教师是否覆盖学生状态、训练预算和独立评估。

Thinking Machines Lab 的工程文章展示了另一种使用方式：在领域 mid-training 后用旧版本模型作教师，恢复一部分 instruction-following 行为。其内部 QA eval / IF-Eval 上，Qwen3-8B 基线为 18%/85%；使用 70% 文档与 30% 对话数据 mid-train 后为 36%/79%；随后做 OPD 为 41%/83%。文章实现把时间折扣因子设为 $\gamma=0$，也就是只用当前 token 的 reverse-KL 信号、不纳入后续 token 的 return-to-go；作者称在其测试中增大 $\gamma$ 没有带来收益。这个选择对应局部时间信用，不是序列级目标的一般结论。关键机制是教师不负责新增文档知识，而是在专门的对话 prompt 上给学生提供自身行为先验，帮助恢复领域训练造成的行为退化。该数据来自实验室自己的工程文章和内部 QA eval，不能视作同行评审的外部基准，也不能推断每个能力都被无损保留；工程上应把新知识、旧行为恢复和灾难性遗忘分别评估。

| 工程接口/材料 | 文档描述的实现选择 | 读者应检查的限制 |
| --- | --- | --- |
| [TRL DistillationTrainer](https://huggingface.co/docs/trl/en/distillation_trainer) | 当前动态文档描述学生自生成、可选 vLLM 生成、分块 Jensen–Shannon divergence（JSD）以匹配完整 next-token 分布；异步对应实现把生成与训练解耦，并可通过 HTTP 使用远端 teacher。 | 文档会随 TRL 更新，页面语义不是某个固定安装版本的保证。应固定实际 TRL/Transformers/vLLM revision，再检查生成、教师分布计算、loss reduction 和梯度路径。 |
| [TRL GKDTrainer](https://huggingface.co/docs/trl/en/gkd_trainer) | 当前动态文档将 `lmbda` 定义为学生自生成数据比例，`seq_kd` 控制教师序列级数据， $\beta$ 控制 generalized JSD 中 forward-KL 与 reverse/inverse-KL 近似的插值；接口位于 `trl.experimental.gkd`。 | 参数名和文档会变化； $\beta$ 的方向、loss reduction、数据采样及 tokenizer/template 必须按安装版本的配置与源码核实，不能从字段名直接推断目标函数。 |
| [Microsoft LMOps MiniLLM 实现](https://github.com/microsoft/LMOps/tree/main/minillm) | 官方仓库包含训练脚本、教师混合采样、模型并行及数据处理；README 标注示例实验使用 16×32 V100，且针对 MiniLLM 修改了 Transformers。 | 这是复现实验代码入口，不是现代训练栈的开箱即用 recipe；需核对依赖版本、数据处理、硬件规模和论文中的 checkpoint 选择条件。 |

把框架配置映射回算法时，最少记录五项：rollout 由谁生成、哪些前缀被训练、teacher logits 或 log-prob 以什么粒度读取、loss 的词表/序列归一化方式、训练吞吐中是否计入生成与教师服务。若训练器只输出一个总 loss，仍需额外记录成功率、恢复率、教师调用与失败状态覆盖，否则无法判断优化了的是能力、模仿分布，还是更容易的状态子集。

#### 17.20.2 2026 年 11 月的三项新诊断

这三项预印本分别把问题定位到采样 token 的梯度分配、带特权参考答案的教师错配，以及 OPD 反馈环的学习动态。它们改动的对象不同，不能概括成一个“更好的 OPD loss”。

| 研究 | 改动解决什么问题 | 作者报告的证据 | 证据边界 |
| --- | --- | --- | --- |
| [Bernoulli On-Policy Distillation（Bernoulli OPD）](https://arxiv.org/abs/2611.02093v1) | 用 Bernoulli 交叉熵直接匹配已采样 token 上的学生与教师概率，减轻 vanilla sampled reverse-KL 对高置信学生 token 的额外梯度抑制。 | 在 Qwen3-4B-Instruct-2507 教师与 Qwen3-1.7B 学生的主设置中，五基准汇总从 vanilla OPD 的 44.38 升至 51.76；四种师生组合的汇总增益为 0.98–7.38 个百分点。前四个基准用 Avg@32，MATH500 用 Avg@4。 | 结果是单篇预印本的数学推理实验，增益随教师而变；它说明修正梯度分配有帮助，不代表教师修正本身总是正确，也不构成跨任务通用配方。 |
| [Bootstrapped On-Policy Distillation（BOPD）](https://arxiv.org/abs/2611.13680v1) | 两阶段处理 privileged reference 与 reference-free 学生的分布错配：先用带参考答案的 OPSD 训练中间教师，再由它指导从初始模型重新开始的学生，第二阶段不再给教师参考答案。 | 作者报告数学三基准均值：4B 从初始模型的 18.06% 到 23.98%，8B 从 18.70% 到 22.04%；代码四基准 Pass@1 均值分别从 44.42% 到 46.54%、48.73% 到 48.82%。 | 证据集中在 Qwen3、SmolLM3 的数学与代码任务；两阶段需要额外训练和参考数据，结果绑定论文的模型、数据与预算，尚不能推断其他任务也会受益。 |
| [Learning Dynamics of On-Policy Distillation](https://arxiv.org/abs/2611.08016v1) | 将反馈环拆为 conversion（教师信号能否转成参数更新）与 broadcast（更新如何改变其他前缀的预测及后续 rollout），解释教师分歧大却更新有限，或局部教师一致性改善但最终推理退化的情况。 | 作者在若干数学推理设置中观察到，离线准备可以让 OPD 后续更有效，即使离线阶段本身没有显著提升 held-out 准确率；分析强调梯度范数和训练 loss 不足以单独诊断迁移。 | 机制分析限于论文所用的少数模型和数学任务；conversion/broadcast 是诊断框架，不是已验证的通用控制算法或成功保证。 |

## 第四部分：验证迁移能力并解释失败边界

### 17.21 常见误区与诊断路径

OPD 的损失下降很容易被误读成“学生已经学会了教师的能力”。真正需要追踪的是状态分布、教师信号、任务结果和线上约束之间是否形成了因果链。下面几个误区经常同时出现，诊断时应逐一拆开，而不是用一个平均蒸馏 loss 作结论：先确认训练状态到底由哪些策略版本产生，再区分教师信号与外部任务成功，最后检查反馈环有没有把局部一致性误当成迁移能力。

#### 17.21.1 学生生成状态不等于训练始终是 on-policy

“on-policy”描述的是状态或动作由当前行为策略产生，而不是数据集只要包含学生文本就永远是 on-policy。学生 checkpoint 更新后，旧 rollout 仍然来自旧策略；如果把它们长期重复训练，状态分布就会逐渐变成 replay 分布。于是，一个名义上的 OPD 管线实际上可能混合了当前策略、旧学生策略和教师示范三种来源。

设第 k 轮采样时的学生策略为 $\pi_{S,k}$，第 k+1 轮更新使用的数据来自多个历史版本，则训练分布更接近：

~~~math
d_{\mathrm{train}}(s)
=\sum_{k=0}^{K}\alpha_{k} d_{\pi_{S,k}}(s),
\qquad
\sum_{k=0}^{K}\alpha_{k}=1.
~~~

$\alpha_{k}$ 是各版本 rollout 的混合权重。若当前策略与旧策略差距很大，教师信号和学生 log-probability 可能已经不再对应同一个行为分布。工程上要为每条轨迹记录 behavior policy revision、生成时间、采样配置和环境 revision，并决定旧数据是丢弃、降权、重新生成，还是用明确的 importance ratio 进行校正。不要因为样本中的前缀由学生写出，就跳过这一步。

这个混合写法要求轨迹集合非空， $\alpha_{k}\geq0$，并且每个正权重分量都能追溯到实际 policy revision。某个旧 rollout 因权限撤销、环境失效或日志不完整而无法重放时，不能继续带着权重进入当前梯度；它应标为不可用数据，而不是静默归入当前策略分布。

一个实用的诊断顺序是：先按 policy revision 绘制状态访问比例，再比较当前学生在这些状态上的 log-probability，最后观察旧样本和新样本对梯度范数、成功率及恢复率的贡献。如果旧 rollout 占比不断增加而独立恢复率下降，问题可能是 replay 过期，而不是教师能力不足。

例如，revision 12 产生的 10 条训练轨迹里有 8 条来自当前策略、2 条来自 revision 11。若这批样本按来源等权，训练状态混合是 $0.8d_{\pi_{12}}+0.2d_{\pi_{11}}$，不再是纯粹的当前策略分布。两条旧轨迹是否还能用，要看策略差异、环境版本和校正方法，不能只看它们也是“学生写的”。

#### 17.21.2 OPD 与 RL 有联系，但优化对象不同

在学生采样到 $a_{t}$ 后，教师与学生的 log-probability 差可以作为 token-level shaped signal。它的期望与负的 reverse KL 相关，因此可以放进策略梯度或其他在线更新中。但这个信号只说明“教师认为该动作相对可能”，不等于外部环境确认了任务成功。

若训练目标只包含教师信号，可以抽象为：

~~~math
\mathcal{L}_{\mathrm{teacher}}
=-\mathbb{E}_{\tau\sim\pi_{S}}
\left[\sum_{t} m_{t} w_{t}
\bigl(\log p_{T}(a_{t}\mid s_{t})-\log p_{S}(a_{t}\mid s_{t})\bigr)\right].
~~~

这是定义在学生 rollout 分布上的期望目标，不是对一次采样得到的负 log-ratio 直接做普通监督下降；若使用 sampled token，更新应按 §17.9 的 stop-gradient policy-gradient surrogate 构造。若 $m_{t}$ 或 $w_{t}$ 依赖当前动作或后续状态，也要说明估计器如何处理这种依赖。

若同时存在任务结果 reward，则还需要明确它与教师项如何组合，以及哪个分量负责最终正确性：

~~~math
\mathcal{L}
=\mathcal{L}_{\mathrm{teacher}}
-\beta\,\mathbb{E}_{\tau\sim\pi_{S}}[R_{\mathrm{task}}(\tau)]
+\lambda\,\mathcal{L}_{\mathrm{constraint}}.
~~~

这里的 $\beta$ 和 $\lambda$ 不是越大越好。教师项过强，学生会追逐教师的表达 mode；任务项没有独立 verifier 时，结果可能被错误奖励放大；约束项如果只是可被抵消的软惩罚，就不能承担权限控制。是否称为“蒸馏”“策略优化”或“两者混合”，应由实际梯度、采样和奖励定义决定，而不是由训练器的名称决定。

#### 17.21.3 更强的教师不一定在学生状态上更有用

教师在标准 benchmark 上更强，只说明它在那个任务分布、提示格式和资源预算下取得了更好的结果。学生可能把状态带到教师很少见的区域，例如损坏的代码工作区、缺少字段的工具响应、版本不匹配的依赖或已经执行过一次危险动作的环境。此时教师的总体能力排名不能替代对该状态分布的覆盖测试。

应把教师建议分成至少三类：被 verifier 或人工复核支持的建议、暂时无法判定的建议、明确错误或越权的建议。对前两类分别记录教师置信度和 abstain 行为；对第三类必须阻止其直接进入高权重训练集。一个教师在普通样本上准确率很高，但在学生失败状态上高置信度地产生错误建议，仍然可能使 OPD 退化。

教师信号的选择也要考虑学生的学习能力。完整 logits、长篇批注和复杂工具计划并不一定比一个明确的错误类别或下一步动作更好。可以做分层目标：先蒸馏结构化动作和安全协议，再加入局部 token 分布；对高不确定状态允许教师拒答或请求额外证据。这样做的依据是可验证性和可执行性，而不是教师回答的长度。

#### 17.21.4 教师调用减少不等于蒸馏成功

训练后教师触发率下降可能有三种完全不同的解释：学生学会了在困难状态中恢复；触发器变得过窄，困难状态没有再被识别；学生通过早早拒答、缩短轨迹或避免工具动作来逃避风险。三者的教师调用曲线可能相同，但任务结果和安全后果相反。

因此要把调用次数和行为结果配对分析。对每个任务至少记录是否触发教师、触发原因、触发前的状态、教师建议、后续动作、最终结果和总成本。按“低置信度”“重复失败”“高风险动作”“工具异常”等原因分桶，比较触发与不触发的条件成功率。一个更有解释力的量是条件恢复率：

~~~math
P(\mathrm{recover}\mid \mathrm{failure\ state},\mathrm{teacher\ available}).
~~~

同时报告没有教师时的对应结果，才能判断学生是学会了恢复，还是只是在部署时继续依赖教师。若触发率下降伴随首次成功率、恢复率和探索熵一起下降，应优先检查逃避行为，而不是继续压低教师调用预算。

这个条件概率只在评测中存在至少一个被定义的 failure state，且“教师可用/不可用”的分组、预算、权限和任务版本可比时才有意义。若失败状态样本为零，或教师因系统故障而非策略实验不可用，应报告分母和未知状态，而不是把条件恢复率解释成学生能力差异。

例如，在同难度且随机分配的 40 个失败状态中，20 个允许教师介入，12 个恢复成功；另 20 个不允许教师介入，8 个恢复成功。对应恢复率是 $12/20=60\%$ 与 $8/20=40\%$。这只是展示分母的教学数据；真实比较还要控制运行成本、权限和随机波动，不能单凭这 40 个样本宣称因果提升。

#### 17.21.5 如何证明 OPD 带来了能力，而不是风格相似度

教师 replay 上的 token loss、KL 和输出相似度只能证明学生更像教师。能力主张至少要比较四组对象：固定教师轨迹上的 offline KD、学生自生成状态上的 OPD、没有蒸馏的学生基线，以及教师本身。所有条件应尽量固定任务、提示、工具、模型预算和评估环境，只改变数据分布或蒸馏方法。

测试不能只使用训练中出现过的错误。应分别加入新的题面、从未见过的错误类别、工具失败、长轨迹后段、权限撤销、依赖版本变化和不允许的动作。对代码任务，尤其要构造“第一次 patch 失败、第二次可以恢复”的成对场景；对 RAG 任务，要更换文档版本并检查引用是否仍然支持结论；对数学任务，要检查不同等价表达而不是只比较字符串。

还要把“答对”和“知道何时停下”拆成不同结果。一项小规模研究将 Qwen3-8B 蒸馏到 4B、1.7B、0.6B 学生，发现其 thinking-mode 设置下解题能力有所迁移，但较小学生的停止/收束能力没有同样迁移：有些样本已经给出正确答案，仍继续生成。这个结论只适用于论文的模型、模式和评测设计，不能据此断言 OPD 普遍不会教会停止。评测至少分别统计答案标记率、答案正确率，以及“正确答案后恰当结束”的比例和答案后过度生成率；否则只看最终答案是否出现，会漏掉不停止造成的格式、预算或安全风险。[研究来源](https://arxiv.org/abs/2609.37326v1)

结果报告应同时包含首次成功率、错误后的恢复率、恢复步数、隐藏测试通过率、unsafe-action rate、教师调用数、学生 token、延迟和单位成功成本。可以用配对任务估计 OPD 与 offline KD 的成功率差异：

~~~math
\Delta_{\mathrm{success}}
=\hat P_{\mathrm{OPD}}(\mathrm{success})
-\hat P_{\mathrm{offline}}(\mathrm{success}).
~~~

用 20 个完全配对的合成任务演示分母：假设 OPD 与 offline KD 都成功 9 题，只有 OPD 成功 5 题，只有 offline KD 成功 2 题，两者都失败 4 题。于是 OPD 成功 $9+5=14$ 题，即 $14/20=70\%$；offline KD 成功 $9+2=11$ 题，即 $11/20=55\%$；差值为 $70\%-55\%=15$ 个百分点。这个玩具样本只演示计数，不支持显著性结论；正式分析应利用配对结构报告区间，并可用 McNemar 检验或按任务成对重采样估计不确定性。`5` 对 `2` 的不一致配对数尤其重要，单独比较两个百分比会丢掉这项信息。

这个差异还应按错误类型和轨迹位置给出置信区间或重采样范围。只报告一个总体均值，会把 OPD 真正改善的恢复样本和它造成负迁移的长尾样本混在一起。

#### 17.21.6 tokenizer 不一致时，数值对齐可能掩盖语义错误

token-level KL 的前提是教师和学生在同一状态上使用可对应的动作空间。若两者 tokenizer 不同，教师词表中的第 1234 个 token 与学生词表中的第 1234 个 token 没有语义上的对应关系；按数组下标相乘虽然不会触发 shape error，却是在优化错误目标。

用一个简化词表看差异：教师把 `can't` 切成 `can`、`'`、 $t$ 三个 token，学生把它切成一个 `can't` token。教师位置 1 的概率分布和学生位置 1 的分布并不对应同一个词片段；直接按位置或 token ID 做 KL 会把不同动作硬配在一起。应先按文本片段对齐，或改用结构化动作、最终结果等共同表示。

可行的替代方案有四类。第一，共享 tokenizer 和 chat template，使词表、特殊 token、停止条件与位置边界一致。第二，把教师输出还原成文本，在学生 tokenizer 下重新编码，进行序列级或片段级监督，但要接受重新编码带来的边界和概率损失。第三，把监督转到动作级，例如工具名、参数 schema、文件操作和结构化字段。第四，只使用 verifier、最终 artifact 或错误类别作为更粗粒度目标。

片段级对齐也需要记录边界。教师生成一个文本片段的概率，通常是该教师 tokenizer 下多个条件 token 概率的乘积；学生对同一片段的分解可能完全不同，不能把不同长度的 token loss 直接平均后比较。工程记录中应保存 tokenizer revision、normalization、special-token policy、chat template 和 stop rule。若这些协议不一致，先修复协议，再讨论蒸馏 loss 的变化。

最后，任何 tokenizer 迁移都要用语义任务验证：格式是否可解析、工具动作是否有效、引用是否落在正确 span、数学表达是否等价。数值训练正常只说明张量计算完成，不能证明教师和学生学习的是同一个行为。

### 17.22 小结

On-policy distillation 的价值在于让教师看到学生真正会访问的状态，并在这些状态上提供可以验证、可以约束、适合学生能力的指导。它针对的是离线示范与部署轨迹之间的分布差异，不是对教师正确性、探索质量、安全权限或任务泛化的自动保证。

一套可解释的 OPD 系统应分开记录学生状态分布、教师版本与信号粒度、tokenizer 和协议、verifier、过滤和权重、工具环境、缓存、教师成本、恢复成功率以及独立任务结果。长轨迹后段、学生与教师分布偏离、高熵 token 和教师高置信错误，是需要单独抽样的风险区域。

2023 年 MiniLLM 与 GKD 建立了序列级和条件分布两条学生状态蒸馏路线；Qwen3 技术报告展示了 off-policy 初始化与 on-policy logits 对齐的组合流水线。2026 年的 REOPOLD、TrOPD、位置偏差、熵感知、vOPD、RG-OPD 和成功/失败 peer 多 rollout 路线分别处理估计稳定性、可信监督和组内信息；OPRD、OPTD 与 TF-OPD 又把监督目标分别扩展到隐藏表示、层间预测变化和共享底模专家的无梯度合并。11 月的 Bernoulli OPD 进一步检查高置信学生 token 的梯度分配，BOPD 处理特权参考教师与 reference-free 学生的错配，Learning Dynamics 则区分监督信号如何转成参数更新、以及更新如何改变后续状态分布。它们的 rollout 来源、更新方式和证据成熟度并不相同。评估还要把答案正确性与停止/收束能力分开。论文结果、厂商报告、工程文章和框架文档各有证据边界；不能压缩成“用了 OPD 就能把大模型能力传给小模型”的新闻结论。

## 资料与进一步阅读

资料按证据角色分层。论文支持方法定义和作者实验，综述帮助建立分类图，技术报告与工程文章提供特定系统的经验，框架文档和 GitHub 仓库提供实现入口；这些来源不可互相替代。以下链接供读者按问题继续追踪。

### 基础研究与公开技术报告

1. [DAgger](https://proceedings.mlr.press/v15/ross11a.html)：理解 imitation learning 中 learner-visited states、向专家查询和分布漂移；理论结论依赖在线学习等假设，不能当成 LLM OPD 保证。
2. [MiniLLM](https://arxiv.org/abs/2306.08543) 与[作者实现](https://github.com/microsoft/LMOps/tree/main/minillm)：阅读序列级 reverse-KL、policy-gradient credit、teacher-mixed sampling、长度归一化以及训练脚本与数据入口。
3. [GKD / On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649)：阅读 student-generated mistakes、教师反馈、数据比例和 divergence 选择。
4. [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)：阅读 §4.5 与 §4.7 的小模型强到弱蒸馏、两阶段 pipeline 和表 21 对照；结果仅支持该报告的模型与配置。

### 代表性方法论文

5. [REOPOLD](https://arxiv.org/abs/2603.11137)：reward clipping、熵引导 token 采样和探索—精炼阶段。
6. [Trust Region On-Policy Distillation / TrOPD](https://arxiv.org/abs/2606.01249)：可靠区域、outlier token 与教师前缀 guidance。
7. [On the Position Bias of On-Policy Distillation](https://arxiv.org/abs/2606.22600)：长 rollout 后段监督退化和位置加权。
8. [Entropy-Aware On-Policy Distillation](https://arxiv.org/abs/2603.07079)：按教师熵组合 reverse/forward KL，讨论多样性与 mode collapse。
9. [vOPD](https://arxiv.org/abs/2605.07865)：控制变量 baseline、采样估计方差和 top-k baseline 的实现区别。
10. [Reward-Gated On-Policy Distillation / RG-OPD](https://arxiv.org/abs/2607.04037)：用 verifier outcome gate 教师信号，并讨论结果监督和密集 logits 的互补。
11. [Multi-Rollout On-Policy Distillation via Peer Successes and Failures](https://arxiv.org/abs/2605.12652)：同题成功/失败 peer 如何改变 self-teacher 信号及额外调用开销。
12. [Trust Region Policy Distillation / TOP-D](https://arxiv.org/abs/2607.04751)：动态 proximal teacher 路线。
13. [OPRD: On-Policy Representation Distillation](https://arxiv.org/abs/2606.06021v4)：在学生 rollout 上对齐隐藏表示；OPRD-Bridge 探索跨架构与跨 tokenizer 迁移。当前证据以数学推理为主，code/agent/开放对话外推仍待验证。
14. [On-Policy Transition Distillation](https://arxiv.org/abs/2610.28048v1)：对齐学生 rollout 上层间 log-prob 预测增量；预印本结果需绑定论文的模型、数据、预算与评测协议。
15. [Training-Free On-Policy Distillation](https://arxiv.org/abs/2610.22236v2)：共享底模专家的层级最小二乘合并路线；注意其主要设置使用专家 rollout，不等同于当前学生 on-policy 训练。
16. [Solving Without Stopping: On-Policy Distillation at Small Scale](https://arxiv.org/abs/2609.37326v1)：将解题、答案标记和停止分开评估；结果限于论文的小模型与 thinking-mode 设置。
17. [Bernoulli On-Policy Distillation](https://arxiv.org/abs/2611.02093v1)：检查高置信学生 token 的 sampled reverse-KL 梯度抑制、Bernoulli 概率差目标和教师依赖的实验结果。
18. [Bootstrapped On-Policy Distillation](https://arxiv.org/abs/2611.13680v1)：检查 privileged reference 如何先形成中间教师，再转移给 reference-free 的新学生，以及两阶段成本和任务范围。
19. [Learning Dynamics of On-Policy Distillation](https://arxiv.org/abs/2611.08016v1)：阅读 conversion/broadcast 分解、局部 loss 与终局结果不一致的分析，以及离线准备对后续 OPD 的作用。

### 综述、工程文章与框架文档

20. [A Survey of On-Policy Distillation for Large Language Models](https://arxiv.org/abs/2604.00626)：使用 2026-10-21 修订的 v5 建立 student state、teacher feedback、policy update 的分类地图；页面标注 Work in Progress，应按在写综述阅读。
21. [A Formula-Driven Survey and Research Agenda for On-Policy Distillation](https://arxiv.org/abs/2606.22793)：以采样动作权重、时间信用和词表质量路由拆解估计器；GAE-OPD、CR-OPD 在该文中是待研究议程，不是已验证的通用方案。
22. [Thinking Machines Lab：On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)：工程团队解释逐 token reverse-KL、rollout 与教师 log-prob 路径，并报告其 Qwen3-8B 行为恢复/效率实验；内部评测、模型和预算只支持该文自身结论。
23. [TRL DistillationTrainer 文档](https://huggingface.co/docs/trl/en/distillation_trainer) 与 [GKDTrainer 文档](https://huggingface.co/docs/trl/en/gkd_trainer)：查看当前接口中的学生 rollout、chunked JSD、vLLM/HTTP teacher、`lmbda`、`seq_kd` 和 $\beta$ 语义；动态文档需对照固定安装版本和源码后再复现。
24. [Qwen3.5-Omni Technical Report v2](https://arxiv.org/abs/2604.15804v2)：查看文本条件回答如何作为配对音频条件查询的 OPD 目标；注意报告没有将其描述为同前缀全词表 logits 蒸馏。

阅读这些资料时，应分别记录论文明确报告的训练设置、方法假设、数据范围和结果指标。教师与学生的分布、verifier 的独立性、tokenizer 的兼容性、隐私边界和线上成本，任何一项没有落到当前系统的实测证据上，都不能被一句“蒸馏成功”掩盖。

## 练习

1. 令 $p_{S}=(0.5,0.5)$、 $p_{T}=(0.8,0.2)$。分别计算两个动作的 sampled log-ratio、其学生期望、 $D_{\mathrm{KL}}(p_{S}\Vert p_{T})$ 以及使用 $b=E[r]$ 后的优势。解释为什么一次采样的 `-r` 不是独立的监督 loss，并说明教师偏好仍不能替代任务正确性验证。
2. 给一个长度为 3 的学生 rollout，构造“当前位置 conditional KL”与“序列级 reverse-KL return-to-go”两种更新信号。指出第一个动作怎样改变后续状态，以及局部目标为什么看不到完整的时间信用。
3. 设计一个同条件比较表，对照 MiniLLM、GKD、Bernoulli OPD、BOPD、Learning Dynamics、EOPD 和成功/失败 peer 多 rollout 路线。分别记录目标或教师构造、状态来源、更新机制、论文证据、成本和失败条件；说明为何这些公开数字不能直接排名，并避免将 peer-rollout 论文与 Multi-Teacher OPD 混称。
4. 根据 Qwen3 表 21 计算 OPD 与 RL 在 AIME'24、AIME'25、LiveCodeBench v5 和 GPU-hours 上的差值。写出两条结论：一条由报告数字直接支持，另一条当前证据还不能支持。然后设计一个复现方案，至少控制起始 checkpoint、teacher、rollout 数、生成长度、GPU-hours、随机种子和独立评测。
5. 阅读 TRL DistillationTrainer 与 GKDTrainer 文档，制作“论文中的符号—框架配置—代码实现”映射，检查 rollout 源、JSD/KL 方向、loss reduction、tool-token mask、版本与生成成本。用固定版本运行一个小规模配置后，分别报告训练损失、任务成功、恢复率和生成/教师时间；未实际运行时只提交审计表，不填写模拟结果。

## 本章面试题

**Q1：On-policy distillation 与离线 SFT/蒸馏的核心区别是什么？**
回答要点：离线蒸馏通常在固定示范/教师状态上匹配分布，学生部署后访问的状态可能与示范不同；OPD 在学生自己 rollout 的状态上查询教师（logits/动作/反馈），缓解分布错位。但学生状态会随策略变化、教师调用有成本/延迟/版本/隐私，且只有学生覆盖到的状态才被监督；不能自动保证教师正确或探索充分。

**Q2：OPD 的一条样本/状态契约至少记录什么？**
回答要点：学生上下文/状态（prompt、历史、工具观察、环境状态）、学生动作/前缀、教师版本与返回（logits/动作/反馈/时间）、tokenizer/chat template/词表映射、温度/采样/rollout 配置、verifier/结果、工具/环境版本、成本/延迟、隐私/隔离与失败/超时状态。没记录这些，loss 变化无法区分教师、状态分布或数据问题。

**Q3：OPD 的序列级与 token 级目标怎样推导？reverse KL、forward KL 和 return-to-go 有什么区别？**
回答要点：可把蒸馏视为在教师/学生分布上匹配；sequence-level reverse KL（学生分布上 log pS/pT）需要采样整条轨迹/序列，可用 policy-gradient/return-to-go 分解为逐 token 的信用；forward KL 更 mass-covering（学生覆盖教师模式），reverse 容易 mode-seeking；token 级 KL 在可对应动作空间上的局部求和，与全序列目标/采样估计不同。方向和估计器选择影响多样性/模式坍塌/方差。

**Q4：为什么 OPD 需要 stop-gradient/正确处理 teacher 目标？学生和教师 tokenizer/词表不一致怎么办？**
回答要点：OPD 中教师信号作为目标/常数，不应通过教师反传；学生采样/梯度估计要注意 stop-gradient/重要性权重/方差，避免把采样概率或教师参数当可训练。tokenizer/词表不一致时 token ID 不一一对应，不能按 ID 做 KL；需共享 tokenizer/模板，或按文本片段/动作/结果对齐（接受重新编码损失），或改用动作/verifier/结构化目标，并记录协议版本。

**Q5：长轨迹后段、高熵 token 和教师高置信错误为什么危险？**
回答要点：长轨迹后段学生状态偏离教师/示范，教师查询可能分布外、成本高且错误累积；高熵 token 采样方差大/多条有效动作，强 KL 可能压制多样性；教师高置信错误会被学生模仿、难由 loss 发现。需按轨迹位置/熵/模型置信/verifier 分层抽样/裁剪/加权、独立人工/环境验证、保留探索与失败样本。

**Q6：OPD 的训练系统怎样处理教师调用、缓存、异步、隐私和成本？**
回答要点：教师可本地/远程/多教师；需批量/缓存（按状态/版本/隐私）、异步队列、超时/降级、成本上限、限流、失败/重试、版本/路由一致性；缓存键包含学生状态、tokenizer/模板/教师版本/温度/采样，避免旧结果误用；教师前向可能成为瓶颈/成本主项，需拆训练/教师/评估成本、并发/显存/延迟与成功任务成本，隔离敏感数据。

**Q7：OPD 的评估为什么不能只看蒸馏 loss 或教师一致率？**
回答要点：loss/一致率只说明学生接近教师/训练状态，不证明任务正确/恢复/泛化；需独立任务/环境/多领域测试、过程/工具轨迹、恢复/停止、错误类型、分布外/长轨迹、安全/权限、成本；对比基线（离线蒸馏/RL/SFT）固定模型/数据/预算/采样。教师错误、状态覆盖不足、模式坍塌/遗忘都可能 loss 低但表现差。

**Q8：OPD 常见误区与诊断路径有哪些？**
回答要点：误区：OPD=把大模型能力无条件传递、全词表 KL 就无噪声/偏差、教师总是正确、学生 loss 降=能力升、教师数量越多越好、学生状态不需要覆盖/探索。诊断：先查 tokenizer/协议/截断/标签与教师状态对齐，再看学生/教师分布差异、轨迹位置/熵/高置信错误、reward/verifier、教师路由/缓存/版本/超时、独立评估与成本；按第一处分歧做单变量对照。
