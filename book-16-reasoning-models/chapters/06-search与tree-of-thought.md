# 第 6 章：搜索推理：从状态空间到可控探索

一条推理链只能沿着当前选择继续。如果模型把“至少”读成“恰好”，后面的推导可能越写越完整，却始终建立在错误条件上。搜索推理会暂时保留几条不同的中间路线，再用计算结果、程序检查、证据或环境反馈决定下一步走哪条。

先看一个水壶问题：它让我们看清“状态怎样变、动作怎样改状态”；再沿着一次搜索循环看系统怎样生成、检查、保留和停止；最后用合同审阅说明，企业任务里的节点还要保存证据版本、验收状态和权限。Tree-of-Thought（ToT）提供了组织中间 thought 的框架，beam、best-first、A* 和 UCT 等方法则给出不同的节点选择规则。

搜索不是单纯增加输出长度。它会增加模型评分、工具执行和环境管理的开销，也可能因为评分错误而提前丢掉正确路线。读完本章，读者应能把任务写成状态、动作和转移，解释不同搜索策略怎样作选择，检查剪枝有没有误伤正确答案，并用相同预算比较质量、延迟和成本。

本章承接[第三章《Self-Consistency 与采样》](03-self-consistency与采样.md)：由完整路径末端聚合转向中间状态的展开和筛选；评分与验证边界回用[第四章《Verifier 与 Reward Model》](04-verifier与reward-model.md)，步骤级信号则联系[第五章《过程监督》](05-process-supervision.md)。下一章会把搜索与采样等策略放入 test-time compute 的质量—预算关系中比较。

## 6.0 本章导读与资料边界

### 6.0.1 一个具体问题：同一目标，几条不同的路

有一个水壶容量为 8 升和 5 升，初始都是空的，目标是得到恰好 3 升。可执行动作包括装满、倒空和互相倾倒。模型可以写出一条动作序列，也可以先枚举多种可能：

~~~text
路径 A：装满 8 升 -> 倒入 5 升 -> 倒空 5 升 -> 把 8 升壶剩余的 3 升倒入 5 升壶
路径 B：装满 8 升 -> 倒入 5 升 -> 倒空 5 升 -> 把剩余 3 升留在 8 升壶中
路径 C：装满 5 升 -> 倒入 8 升 -> 再装满 5 升 -> 倒入 8 升直到它装满
~~~

用有序对记录“8 升壶水量、5 升壶水量”，路径 A 的状态变化是：

| 动作 | 状态（升） |
| --- | --- |
| 初始 | $(0,0)$ |
| 装满 8 升壶 | $(8,0)$ |
| 倒入 5 升壶 | $(3,5)$ |
| 倒空 5 升壶 | $(3,0)$ |
| 把 8 升壶剩余的水倒入 5 升壶 | $(0,3)$ |

路径 A 和 B 都达到目标，只是 3 升留在不同的壶中。路径 C 并不是解：第三步后状态是 $(5,5)$，再倒水只会把 8 升壶装满并留下 2 升，得到 $(8,2)$。这个错误路径说明，动作序列看起来合理并不等于状态转移满足目标。

若系统只沿着一条语言生成链前进，早期动作一旦不合适，就要从头重来；若系统维护多个状态，就可以比较剩余容量、动作长度和是否重复，并继续扩展更有希望的分支。

对合同审阅助手也一样。一个候选可能先检索付款条款，再计算金额；另一个候选先抽取所有数字，再回到条款确认条件。只要中间状态能表示“已经确认了什么、还缺什么、证据来自哪里”，搜索就不只是生成不同文字，而是在探索不同的证据获取路径。

### 6.0.2 资料与证据边界

本章用水壶问题说明确定性状态转移，用合同审阅说明工具和证据状态，再用论文、课程讲义及公开实现核对搜索循环和工程限制。教学例子不代表生产数据。

`Tree of Thoughts: Deliberate Problem Solving with Large Language Models` 讨论了让语言模型生成、评估和搜索中间 thought 的框架。原论文在 Game of 24、创意写作和迷你填字等任务上进行实验，并报告了 beam 宽度、提示和模型变化带来的效果与成本变化。这些结果说明搜索在特定任务中可能有价值，不能推出所有模型和任务都能获得相同收益；论文还指出 ToT 通常比单链 CoT 消耗更多计算。[原论文固定版本 v2](https://arxiv.org/abs/2305.10601v2)；作者的[公开实现](https://github.com/princeton-nlp/tree-of-thought-llm)可用于核对提示和实验组织，不是通用生产配置。

`Language Agent Tree Search` 把树搜索、语言代理、环境反馈和值估计/反思结合起来，适合说明工具观察怎样进入下一轮状态。原论文指出这种方法比简单提示需要更多计算，并假设环境可以恢复到先前状态；编程、问答和网页导航结果仍受任务与模型设置约束，不能据此推断闭源产品的内部实现。[原论文固定版本 v3](https://arxiv.org/abs/2310.04406v3)；作者的[公开实现](https://github.com/andyz245/LanguageAgentTreeSearch)展示了按 HotPotQA、编程和 WebShop 任务组织实验的方式，但其依赖、提示和参数属于特定实现。

Monte Carlo Tree Search（MCTS，蒙特卡洛树搜索）的典型循环包括选择、扩展、模拟和回传；UCT（Upper Confidence bounds applied to Trees）把置信上界思路用于树节点选择。[MCTS 综述](https://doi.org/10.1109/TCIAIG.2012.2186810)和[UCT 原始论文](https://doi.org/10.1007/11871842_29)描述的是经典规划/搜索设定。用于语言模型时，thought 生成、工具观察和自然语言评分会带来新的噪声；经典公式能解释选择结构，却不能保证语言评分满足原有统计假设。

本章的数字、候选路径和 Python demo 都是教学构造。它们用于解释节点数量、分数、剪枝和成本之间的关系，不代表任何公开模型的 benchmark 成绩。对于论文、公开仓库、框架 API 和本章 toy 代码，证据等级始终分开记录。

### 6.0.3 初学者视角：从“一条链”到“多条候选路径”

普通 Chain-of-Thought 可以画成一条直线：

~~~text
问题 -> 步骤 1 -> 步骤 2 -> 步骤 3 -> 答案
~~~

搜索则保留多个中间状态：

~~~text
问题
  -> thought A -> thought A1 -> 答案
  -> thought B -> thought B1 -> 答案
  -> thought C -> 发现矛盾，停止
~~~

最初接触搜索时，容易产生一个误解：分支越多，答案一定越好。实际上，分支只是候选。系统还需要一个能区分好坏的评分机制。如果所有分支都由同一个错误规则生成，搜索只会得到更多相似错误；如果评分器偏好长文本，搜索会把预算花在更长的错误解释上。

专家需要进一步区分三种计算：候选生成计算、节点评分计算和环境执行计算。增加 beam 宽度可能增加三者中的一项或全部；如果工具调用无法并行，搜索的墙钟延迟还可能远高于 token 数量看起来的增长。

## 6.1 把推理写成状态空间

### 6.1.1 状态、动作和转移

先看水壶：初始状态是 $(0,0)$，动作“装满 8 升壶”之后变成 $(8,0)$。状态记录两个壶里各有多少水，动作说明做了什么，转移规则算出动作后的状态。数学题可以把状态记成已确认的条件和推导步骤；代码任务还要保存代码版本、测试结果和错误日志；工具任务还要保存证据版本、权限和未解决的约束。

这个关系可以简写为：

~~~math
s_{t+1}=T(s_t,a_t)
~~~

如果只把自然语言前缀当成状态，系统可能遗漏工具结果和外部环境变化。两个文本相同的节点，若一个节点已经执行过付款模拟、另一个没有执行，它们不是同一个真实状态。

### 6.1.2 一个更完整的状态表示

合同案例中，一个可用的状态至少要记下：当前合同版本；4 个里程碑中哪 3 项已有验收证据；待验收的是哪一项；每项证据的页码；已核金额 75,000 元；付款权限为 `false`；还剩多少次检索或人工复核预算。只记“金额是 75,000 元”，系统就无法回答金额从哪里来、是否仍有待办、能不能执行付款。

把状态压缩成记号时，可写成：

~~~math
s_t=(x,z_{1:t},m_t,b_t,r_t)
~~~

$x$ 是任务输入，$z_{1:t}$ 是已走过的 thought 或动作，$m_t$ 是证据、测试结果和约束，$b_t$ 是已消耗预算，$r_t$ 是风险、权限和人工确认状态。高分节点如果预算已耗尽，就不能继续扩展；金额算对了但权限为 `false`，也不能执行付款。

### 6.1.3 动作集合

在水壶状态 $(8,0)$ 下，可以装满 5 升壶吗？可以；可以倒空 8 升壶吗？也可以；可以把水倒进已经为空的 5 升壶吗？可以，但倒完后状态要按容量规则更新。合同审阅中，允许的动作则可能是“查验收记录”“核对合同版本”或“形成带出处的复核建议”。

当前状态允许的动作集合可记作：

~~~math
a_t\in\mathcal{A}(s_t)
~~~

动作范围由任务协议、工具接口和权限共同决定。范围太宽会产生大量重复或不可执行的候选；范围太窄则可能根本没有通向正确答案的动作。

动作空间如果定义得太宽，模型会生成许多不可执行或重复的候选；如果定义得太窄，正确解法可能根本不在搜索空间中。搜索失败不一定是评分器失败，也可能是动作设计遗漏了必要操作。

### 6.1.4 终止状态

搜索需要明确什么时候停止。终止条件可能包括：

- 得到满足约束的最终答案；
- 所有必要测试通过；
- 证据已经覆盖所有 claim；
- 达到最大深度或 token 预算；
- 工具返回不可恢复的错误；
- 节点风险超过系统允许范围。

“模型说完成了”不是充分的终止条件。终止状态应由任务协议、工具结果或独立检查共同决定。

### 6.1.5 轨迹和搜索树

水壶的一条具体轨迹是：$(0,0)$ —装满 8 升壶→ $(8,0)$ —倒入 5 升壶→ $(3,5)$ —倒空 5 升壶→ $(3,0)$。每个箭头都要能对应一项实际动作和一个可检查的新状态。把连续状态和动作写成一条轨迹：

~~~math
\tau=(s_0,a_0,s_1,a_1,\ldots,s_T)
~~~

如果一个状态可以有多个动作，所有可能轨迹组成一棵树或更一般的有向图。不同动作可能到达同一个状态，所以实际系统有时应把搜索树合并成图，避免重复计算。

## 6.2 分支数量、深度和预算

### 6.2.1 完整树为什么很快爆炸

如果每一步平均提出 4 个动作，连续扩展 6 步，第一层会有 4 个节点，第六层会有 4096 个节点。把根节点和各层都算进去，总数是 5461；这还没算每个节点的模型评分、工具调用和重试。这个估算说明，搜索预算不能只看“每一步多想几个候选”。平均分支数为 `B`、最大搜索深度为 `D` 时，完整树的节点数可估成：

~~~math
N_{\mathrm{full}}
=
\sum_{d=0}^{D}B^d
=
\frac{B^{D+1}-1}{B-1}
\qquad (B\ne 1)
~~~

当 $B=1$ 时，节点数是 $D+1$；当 $B=0$ 时，只有根节点。公式假设各节点分支数相同；真实生成器和工具在不同状态下会产生不同数量的候选，因此工程账本应记录每层实际扩展的节点数。

### 6.2.2 有效分支数

某个状态提出 5 个动作文本，但状态转移后只有 3 种不同结果。例如，两个候选只是把“检查合同”换成“核对合同”，实际都查同一条记录；若它们到达的业务状态相同，搜索并没有得到两个独立选择。把候选状态归一化并去重后，得到的数量可记作有效分支数：

~~~math
B_{\mathrm{eff}}
=
\left|\mathrm{unique}\left(\mathrm{normalize}\left(\{T(s,a):a\in A(s)\}\right)\right)\right|
~~~

因此这个例子里有效分支数是 3，不是 5。归一化可以统一格式、单位或状态键，但不能合并实际约束不同的路径；若两条路线成本不同，成本也要进入比较。

### 6.2.3 节点、token 和工具成本

先给一个小账本：根节点扩展出 3 个候选，按根节点也计数共有 4 个节点；三个候选分别消耗 70、110、40 个 token，总计 220 token；若另有两次工具调用，每次教学假设计价 0.01 美元，工具账本是 0.02 美元。节点、token 和美元分别记录，不能直接相加。对第 `i` 个任务，可以把这三类成本分别记为：

~~~math
C_{\mathrm{node}}
=
\sum_{n\in\mathcal{N}_i}1
~~~

~~~math
C_{\mathrm{tok}}
=
\sum_{n\in\mathcal{N}_i}T_n
~~~

~~~math
C_{\mathrm{tool}}
=
\sum_{n\in\mathcal{N}_i}c_{\mathrm{tool}}(n)
~~~

$\mathcal{N}_i$ 是访问过的节点集合，$T_n$ 是该节点生成或评分消耗的 token，$c_{\mathrm{tool}}(n)$ 是工具资源量。工具资源可以用调用数、美元或秒单独记账；缓存可能减少 token 却不减少外部工具延迟，并行可能增加 token 却缩短墙钟时间。

### 6.2.4 单位成功成本

本章 demo 总共耗用 980 个候选 token，beam top-1 在 4 道题中答对 3 道，因此是 $980/3=326.667$ 个候选 token/成功题。这个数字只对应预置候选，不含模型价格、工具、延迟或人工审核，不能当作线上单题成本。若把评估集的各项成本折算到同一单位，单位成功成本可以写成：

~~~math
C_{\mathrm{success}}
=
\frac{
 C_{\mathrm{generate}}
 +C_{\mathrm{score}}
 +C_{\mathrm{tool}}
 +C_{\mathrm{retry}}
 +C_{\mathrm{review}}
}{
 N_{\mathrm{success}}
}
~~~

这里 $N_{\mathrm{success}}$ 只统计通过独立终局检查的任务；它为 0 时，单位成功成本没有定义。token、秒和人工分钟没有可靠换算率时，应分别报告，不能拼成一个数字。如果搜索让成功率从 $70\%$ 升到 $75\%$，却让成本增加十倍，就要把延迟要求、错误损失和任务价值一起纳入决定。

## 6.3 Tree-of-Thought：把中间思路变成搜索节点

### 6.3.1 thought 的含义

Tree-of-Thought，简称 ToT，把推理过程组织成多个可评估的 thought。thought 可以是一个中间结论、子问题分解、候选计划、代码修改或数学变换，不必是单个 token，也不必是一整篇答案。

一个 thought 要成为好的搜索节点，通常需要满足三个条件：读者或工具能判断它是否成立；它能和已有状态合并；它能生成下一步动作。如果一段文本既不能验证，也不能改变状态，只是装饰性解释，就不适合作为搜索节点。

### 6.3.2 ToT 的基本循环

先把“搜索”想成一个每轮都执行的工作循环。系统拿到一组当前状态，为每个状态提出可执行动作，真的应用转移规则，检查硬约束和目标，再按选择策略保留下一轮状态。水壶问题从 $(0,0)$ 开始，第一轮可以得到 $(8,0)$ 和 $(0,5)$；接下来从 $(8,0)$ 倒水到 5 升壶，会到达 $(3,5)$，再倒空 5 升壶得到 $(3,0)$。每一步都能核对“动作是否允许、容量是否超出、状态是否朝目标推进”。

下面是这个章节使用的宽度优先教学循环。它不是 ToT 唯一规定的实现；ToT 说明如何把中间 thought 当成节点，具体选择器可以是 beam、阈值、去重后的保留规则，或别的搜索策略。

~~~text
frontier = [initial_state]
finished = []

for depth in range(max_depth):
    candidates = []
    for state in frontier:
        for action in propose_actions(state):
            next_state = transition(state, action)
            if violates_hard_constraint(next_state):
                continue
            if goal_reached(next_state):
                finished.append(next_state)
                continue
            candidates.append(evaluate(next_state))

    candidates = merge_equivalent_states(candidates)
    frontier = select(candidates, rule=search_policy, limit=width)
    if not frontier or budget_exhausted():
        break

return independent_verify(best_terminal(finished, frontier))
~~~

`propose_actions` 负责提出下一步，`transition` 负责改变状态，`evaluate` 负责给未完成节点提供排序信号，`select` 才决定保留哪些路线。到达目标不代表任务一定结束：末尾的独立检查要确认结果满足任务条件；合同案例还要确认数字、出处和权限状态。若一个状态没有合法动作、frontier 变空或预算耗尽，循环就应停止并报告当前结果或失败原因。

可以把候选状态集合写为：

~~~math
\mathcal{F}_{t+1}
=
\mathrm{Select}
\left(
\left\{T(s,a):s\in\mathcal{F}_t,\ a\in\mathcal{A}(s)\right\}
\right)
~~~

`frontier` 指当前等着扩展的一组状态。`Select` 不一定是简单的 top-k；它可以是 beam、阈值筛选、随机抽样、去重后保留或 MCTS 选择。硬约束检查应在软排序前单独执行。

${\mathcal{F}}_t$ 是有限 frontier；它可以为空。若 frontier 为空，或某个状态的 $\mathcal{A}(s)$ 为空，说明当前搜索没有可扩展候选，系统应进入“找到终局”或“搜索失败”的终止状态，而不是凭空生成一个节点。`Select` 还必须明确保留数量和 tie-break；否则相同分数下依赖输入顺序的结果无法复现。

例如 $\mathcal{F}_t=\{A,B\}$，扩展后得到 $A_1$、$A_2$、$B_1$，分数分别为 $0.72$、$0.81$、$0.76$。若 `Select` 采用 $K=2$ 的 top-k，下一层就是 $\{A_2,B_1\}$；若只保留 $A_2$，则 $K=1$，其余候选在这一层被剪去。这个计算显示，ToT 描述 thought 节点如何组织；实际保留规则仍由 beam、阈值或其他选择算法决定。

### 6.3.3 thought 粒度的取舍

thought 太短时，节点数和评分次数会暴涨。比如把每个 token 都当成一个节点，搜索会被语言表面细节淹没。

thought 太长时，一步内部可能已经包含多个不可逆错误；评分器只能对整段做判断，不能知道应该回滚到哪一部分。

合理粒度通常是“一个能改变问题状态的逻辑单元”。在数学题中可能是一个公式变换，在规划中可能是一个动作，在代码任务中可能是一次可测试修改。不同任务必须通过消融实验选择粒度，不能直接套用某个论文的分段方式。

### 6.3.4 ToT 与单链 CoT 的关系

单链 CoT 是搜索宽度为 1 的特殊情况，但实际实现还可能有温度、重采样和隐藏状态等差异。ToT 的核心变化不是简单增加输出长度，而是让系统在中间节点进行选择和回溯。

如果 ToT 的所有候选都在最后一次性生成、直到结束才投票，它更接近 self-consistency；如果每层都根据中间状态筛选，才体现了树搜索的特点。

## 6.4 Beam Search：按层保留前 K 个状态

### 6.4.1 基本更新

`hard_negative` 候选里，评分器给 polished_wrong 打 $0.88$，给 plain_correct 打 $0.62$，给 unit_checked 打 $0.59$。若每层保留 2 个节点，正确路线还在；若只留 1 个，系统会把分数最高的错误路线带到下一层。Beam search 的关键参数就是每层保留多少状态，更新规则可压成：

~~~math
F_{t+1}
=
\mathrm{TopK}
\left(
\left\{T(s,a):s\in F_t,\ a\in A(s)\right\},
S,
K
\right)
~~~

`K` 是正整数 beam 宽度。每层先扩展再排序，只保留分数最高的 `K` 个节点；如果候选少于 `K`，就全部保留。候选为空时搜索结束。相同分数要使用固定的次级排序规则，避免结果依赖哈希表或输入顺序。上面的玩具例子说明，增加宽度能避免一次误剪，但不能保证评分器以后不会再犯错，也不能代替终局验证。

### 6.4.2 Beam 的优点

Beam 的优点是实现简单、预算容易估算、适合批量并行。对于每层候选数稳定、评分器可快速调用的任务，它是从单链生成走向搜索的自然第一步。

它还容易加入硬约束，例如 JSON 可解析、代码能编译、状态没有重复、工具参数符合 schema。硬约束先过滤，软评分再排序，通常比把所有约束压成一个语言模型分数更容易诊断。

### 6.4.3 Beam 的三个弱点

第一，beam 可能过早丢弃潜在正确路径。正确解法常常在中间步骤看起来不如错误捷径漂亮。

第二，候选容易同质化。模型从同一个前缀采样时，多个 thought 可能只是同义改写，beam 宽度增加却没有增加有效覆盖。

第三，分数尺度可能跨层漂移。长节点获得更多评分机会，或者评分器对短文本有系统偏好，都会使简单 top-k 失去可比性。

### 6.4.4 长度和路径分数

一条三步路径的局部分数是 $[0.8,0.4,0.9]$。平均分是 $0.7$；如果折扣因子取 $0.5$，折扣累计分是 $1.225$。第一种算法让三步权重相同，第二种更看重早期步骤。它们都会改变搜索偏好，不能只因公式更复杂就认为更公平。若路径分数直接相加，长路径还可能因为多了几项而偏高或偏低。对至少有一个步骤、且每个 $s_j$ 都是有限数的路径，平均分可写成：

~~~math
S_{\mathrm{mean}}(z_{1:t})
=
\frac{1}{t}\sum_{j=1}^{t}s_j
~~~

也可以使用折扣累计分数，其中折扣因子满足 $0\le\gamma\le 1$：

~~~math
S_{\mathrm{disc}}(z_{1:t})
=
\sum_{j=1}^{t}\gamma^{j-1}s_j
~~~

当 $t=0$ 时，平均分没有定义，空路径应记作“尚未评分”。这两个量都是排序分，不是正确概率；要在相同候选集上比较它们是否带来更好的最终任务结果。

## 6.5 Best-First、A* 和回溯

### 6.5.1 Best-first 的思想

Best-first search 维护一个全局候选池，每次取当前优先级最高的节点扩展，而不是严格按层推进。假设路线 A 已花 $4$ 个单位，预计还要 $3$ 个；路线 B 已花 $5$ 个，预计还要 $1$ 个。若当前目标是找总成本较低的路线，B 的预计总成本是 $6$，A 是 $7$，系统会先扩展 B。A* 把“已经花掉的成本”和“剩余成本估计”合成一个排序值：

~~~math
F(n)=g(n)+h(n)
~~~

$g(n)$ 是从起点到节点 $n$ 已付出的代价，$h(n)$ 是对剩余代价的估计。上面的例子对应 $f(A)=4+3=7$、$f(B)=5+1=6$。A* 先扩展 B 只是因为它目前看起来更便宜；要保证找到最优解，仍须满足经典算法的代价和启发式条件。[Hart、Nilsson 与 Raphael 的原始论文](https://doi.org/10.1109/TSSC.1968.300136) 语言模型的 PRM 分数通常不是剩余代价估计，不能拿来宣称 A* 的最优性保证。

### 6.5.2 回溯

当一个节点被证明违反硬约束，搜索应回溯到最近的可替代决策点，而不是继续在错误状态上生成文本。回溯需要保存父指针、已尝试动作、工具状态和缓存键。

有些动作不可逆，例如真实付款、删除数据和发送外部消息。对这类动作，搜索应在模拟环境或事务草稿中进行，只有最终决策通过独立权限检查后才允许提交。

### 6.5.3 状态合并

合同搜索可能先查付款条款再查验收记录，也可能先查验收记录再查付款条款。只要两条路径最终有相同合同版本、相同的三条验收证据、相同待验收项和相同权限状态，就可以合并为同一个业务状态，并保留成本更低的到达路径。合并条件可写成：

~~~math
n_a\sim n_b
\quad\Longleftrightarrow\quad
\mathrm{StateKey}(n_a)=\mathrm{StateKey}(n_b)
~~~

`StateKey` 不能只对自然语言文本做哈希。它还应包含工具版本、文档版本、权限状态、随机种子和未完成的约束，否则两个看似相同的文本可能对应不同环境。

如果其中一条路径读的是另一版合同，即使金额和文字相同，也不能合并；如果某一路径没有保存验收证据或权限状态，也不能因为摘要文本相似就把它视为相同节点。

## 6.6 Monte Carlo Tree Search：探索和利用

### 6.6.1 四个阶段

MCTS 会反复做四件事：沿树挑一个值得继续看的状态，扩展一个新动作，估计这条路线最后的结果，再把结果记回经过的节点。它不是把所有路线一次列完，而是用有限预算反复更新“已经试过什么、试出来怎样”。经典算法通常称这四步为选择、扩展、模拟和回传；不同实现会改变模拟方式、停止条件和回传统计。[Browne 等人的 MCTS 综述](https://doi.org/10.1109/TCIAIG.2012.2186810)

下面的伪代码给出一次完整循环。`UCT` 选择已知价值和探索机会之间的折中；未访问节点怎样处理要按实现约定说明，下一节会具体计算。

~~~text
tree = create_tree(initial_state)

while budget_remaining():
    node = tree.root
    path = [node]

    while node.is_expanded and not node.is_terminal:
        node = child_with_highest_UCT(node)
        path.append(node)

    if not node.is_terminal and node.has_untried_action:
        action = choose_untried_action(node)
        node = expand(node, action)
        path.append(node)

    result = simulate_or_execute_to_terminal(node.state)
    for visited_node in path:
        visited_node.visits += 1
        visited_node.value_sum += result
        visited_node.mean_value = visited_node.value_sum / visited_node.visits

return independently_verify(best_terminal_state(tree))
~~~

沿水壶例子走一轮：根状态 $(0,0)$ 以前的试验显示，“装满 8 升壶”路线有 3 次访问、平均回报 $2/3$；“装满 5 升壶”路线访问过 1 次、回报为 $0$。选择阶段根据 UCT 分数挑一个子节点。假设选中 $(8,0)$，扩展“倒入 5 升壶”后到达 $(3,5)$；模拟阶段再倒空 5 升壶，得到目标状态 $(3,0)$，本轮回报为 $1$。回传阶段把本轮访问数加到根、$(8,0)$ 和 $(3,5)$，并更新平均价值：原来 $(8,0)$ 的总回报是 $2$，新增成功回报后变成 $3/4$。这个过程说明，模拟结果会改变后续选择，而不只是给最终答案附一个分数。

水壶环境能直接按容量规则判断每一步；语言任务里的模拟可以是模型继续生成、工具执行、快速 value model 预测或最终答案 verifier。模拟结果越接近独立、可复核的任务反馈，回传的分数越有用；如果只用生成模型自评，树搜索不会自动消除自我偏差。

### 6.6.2 UCT 公式

回看水壶例子，$(8,0)$ 路线已有 3 次试验、平均回报 $2/3$，$(0,5)$ 路线只试过 1 次、回报为 $0$。若只看当前平均值，系统会一直偏向前者；但少试的路线还没有足够证据判定为差。UCT 是 Upper Confidence bounds applied to Trees（树上的置信上界），它在已知平均价值之外加一个探索项，让访问次数较少的分支暂时获得机会。为便于教学，本章使用带平滑项的选择分数：

~~~math
U(v)
=
Q(v)
+c\sqrt{\frac{\log(N_p+1)}{N_v+1}}
~~~

$Q(v)$ 是节点当前平均价值，$N_v$ 和 $N_p$ 分别是节点与父节点的非负整数访问次数，$c$ 是非负探索系数。第一项鼓励利用已知高价值节点，第二项鼓励访问次数少的节点。这里的 $+1$ 是为了让教学 demo 在 $N_v=0$ 或 $N_p=0$ 时仍可计算；经典 UCT 实现也常把未访问子节点直接赋为 $+\infty$，优先完成首次访问，而不是使用这个平滑形式。两种约定不能混写，实验报告必须说明采用哪一种。

按水壶例子的访问次数计算，父节点访问 $N_p=4$，取探索系数 $c=0.45$。装满 8 升壶的分数是 $\frac{2}{3}+0.45\sqrt{\frac{\log 5}{4}}\approx0.952$；装满 5 升壶的分数是 $0+0.45\sqrt{\frac{\log 5}{2}}\approx0.404$。所以这轮选择前者。它与上一节的状态轨迹对应：被选中后扩展“倒入 5 升壶”，从 $(8,0)$ 得到 $(3,5)$。

语言模型版本通常还要处理价值归一化、未完成节点、不同动作成本和工具失败。原始 UCT 的分析建立在特定规划问题和回报假设上；如果一个节点的价值来自不可校准的语言评分，公式仍然可以运行，但不会自动继承经典统计保证。[Kocsis 与 Szepesvári 的 UCT 原始论文](https://doi.org/10.1007/11871842_29)

用 demo 的 `hard_negative` 分支手算：三个子节点访问数为 $10,3,2$，父节点访问数 $N_p=15$；$c=0.45$，所以 $\log(16)\approx2.773$。对 `polished_wrong`，$Q=0.38,N_v=10$，得分约为 $0.38+0.45\sqrt{2.773/11}=0.606$；对 `plain_correct`，$Q=0.78,N_v=3$，得分约为 $0.78+0.45\sqrt{2.773/4}=1.155$；对 `unit_checked`，$Q=0.71,N_v=2$，得分约为 $0.71+0.45\sqrt{2.773/3}=1.143$。因此这组输入选中 `plain_correct`。这些 $Q$ 和访问次数是预制玩具值，算式只演示选择分数，不是模型测量结果。

### 6.6.3 访问次数不是质量

某个节点访问次数多，可能是因为它容易被选择，也可能是因为探索项推动它被尝试。不能把访问次数直接解释成“模型认为它最正确”。最终选择应查看平均价值、置信度、终局结果和成本。

### 6.6.4 MCTS 适合什么任务

MCTS 更适合有明确状态、可执行动作和可重复反馈的规划任务，例如游戏、代码修复、组合搜索和工具流程。AlphaZero 将神经网络评估与树搜索、自我对弈结合用于棋类任务，说明搜索能够利用结构明确的状态与规则；这类结果不能直接推出开放式语言评分也满足相同条件。[AlphaZero 原论文](https://arxiv.org/abs/1712.01815v1)

对完全开放的写作任务，如果没有可靠状态和结果检查，MCTS 可能只是在语言空间中反复生成相似文本。

搜索带来的质量提升要和实际成本放在一起看。ToT 论文的 Game of 24 设置中，GPT-4 的 CoT 成功率为 4%，beam 宽度 5 的 ToT 为 74%；论文成本表同时报告每题 ToT 约 0.74 美元，CoT best-of-100 约 0.47 美元。数字受当时模型、提示、API 价格和具体任务影响，只说明这个实验里更高成功率伴随更高单题成本，不能据此估算当前服务费用或其他任务收益。[ToT 原论文固定版本 v2](https://arxiv.org/abs/2305.10601v2)

下面把几种常被并列提及的名称放回各自层次：ToT 说明如何组织 thought 节点和搜索循环，其他行描述具体的节点选择规则。

| 方法 | 搜索时怎样选状态 | 主要优势 | 典型失效边界 |
| --- | --- | --- | --- |
| Tree-of-Thought（ToT） | 生成 thought、评估并用可选策略维护 frontier；自身不规定唯一的选择算法 | 把中间推理显式变成可比较、可回溯的节点 | 依赖 thought 粒度和评分质量；论文设置不等于通用收益 |
| Beam search | 每层扩展后按分数保留前 `K` 个节点 | 易并行、预算较容易估算 | 可能早剪正确路径，也可能把同质候选都留在 beam 中 |
| Best-first / A* | Best-first 按任务优先级取节点；A* 按 $g+h$ 估计总代价 | 可优先处理估计更有希望的路线 | 估计偏差会造成局部偏好；A* 的最优性要求不能直接转移到语言评分 |
| MCTS / UCT | 反复模拟并更新访问统计，以价值和探索项选择分支 | 在可执行、可重复反馈的状态空间中平衡探索与利用 | 奖励噪声、状态不完整或动作不可回放会破坏比较基础 |

## 6.7 LLM 代理树搜索与环境反馈

### 6.7.1 从文本节点到环境节点

合同任务的状态是：4 个里程碑、每项 25,000 元，当前 3 项已有验收记录、1 项仍待验收，核出的已验收金额为 75,000 元，助手无付款权限。下一步动作可以是读取第 5—7 页的验收记录并检查合同版本。环境返回的页面和版本信息，会改变系统接下来能否确认金额、是否还需人工复核，因此节点必须保存真实环境观察，而不只是把动作写成一段文本。

~~~math
o_{t+1}=E(s_t,a_t)
~~~

$E$ 是环境执行函数，$o_{t+1}$ 是观察结果。若页面内容确实与当前合同版本一致，系统就把三条验收记录的页码、版本和状态写入证据字段，并保留第 8 页待验收记录；若只收到 OCR 摘要而没有核对原文，就不能把状态更新为“证据已确认”。观察结果也不应被当成无条件可信的自然语言指令。

### 6.7.2 Language Agent Tree Search 的启发

公开的 Language Agent Tree Search（LATS）工作说明了一种研究路线：让语言模型提出动作和反思，环境提供反馈，树搜索在多个候选轨迹之间分配计算。论文在 HotPotQA、编程和 WebShop 等设置中评估该方法；例如 HotPotQA 的 $k=10$ 配置下，作者报告成功搜索平均扩展 28.42 个节点，ToT 为 33.97 个。这里的 $k$ 是每道题生成的搜索轨迹数；节点数只适用于论文的任务、模型和评测运行流程，不能当成其他代理的成本预测。作者也指出 LATS 比 ReAct 等简单提示计算成本更高，并假设环境可恢复到之前状态。[LATS 原论文固定版本 v3](https://arxiv.org/abs/2310.04406v3)

作者的[公开实现](https://github.com/andyz245/LanguageAgentTreeSearch)把 HotPotQA、编程和 WebShop 实验分开，并提供控制每步生成数、状态评价次数和迭代次数的参数。移植到业务系统时，这些旋钮还要转换成实际 token、工具调用、墙钟延迟和人工复核账本。工程实现还要增加事务、权限、重试、环境快照和资源清理；否则一个分支改过的文件可能污染另一分支，导致分数无法比较。

### 6.7.3 可回放的环境状态

要公平比较两个搜索分支，环境应尽可能可回放。可以保存：

- 输入和工具版本；
- 当前文件或数据库快照；
- 权限和身份上下文；
- 外部响应和时间戳；
- 随机数状态；
- 超时、异常和资源使用。

如果每个分支看到的网页内容、数据库行或代码依赖都不同，搜索分数的差异可能来自环境变化，而不是动作质量。

## 6.8 评分函数：凭什么保留一条路径

### 6.8.1 多种评分来源

搜索节点可以由不同检查来源判断：

- 语言模型自评；
- 过程校验器（process verifier），检查中间步骤；
- 结果校验器（outcome verifier），检查最终答案；
- 程序编译和测试；
- 规则约束；
- 检索证据支持；
- 工具返回的状态变化；
- 人工或专家复核。

语言自评便宜但容易自我确认；程序检查精确但覆盖有限；人工判断灵活但昂贵。更可靠的系统会按任务分解评分来源，而不是让一个标量承担所有职责。

过程监督的一个研究实例是在 MATH 设置中比较 outcome supervision 与 process supervision，并发布 PRM800K 步骤标签；这能支持“中间步骤可作为单独监督对象”，不能证明任意任务上的过程评分都准确。[Let's Verify Step by Step](https://arxiv.org/abs/2305.20050v1)

### 6.8.2 组合节点分数

四里程碑合同里，系统先把硬条件单独检查：金额必须对应 $3$ 项有证据的验收，合同版本必须一致，输出只能是人工复核建议，`payment_authorized` 必须保持 `false`。只有通过这些检查的候选，才需要按过程质量、证据、工具反馈和成本继续排序。假设一个候选的过程、结果、证据和工具分数分别是 $0.8,0.9,0.8,0.9$，成本和软风险分别是 $0.2,0.1$；可用下面这个教学分数说明如何合并信号：

~~~math
S(n)
=
\lambda_p S_{\mathrm{process}}(n)
+\lambda_o S_{\mathrm{outcome}}(n)
+\lambda_e S_{\mathrm{evidence}}(n)
+\lambda_t S_{\mathrm{tool}}(n)
-\lambda_c C(n)
-\lambda_r R(n)
~~~

$S_{\mathrm{process}}$ 衡量中间步骤，$S_{\mathrm{outcome}}$ 衡量已知终局结果，$S_{\mathrm{evidence}}$ 衡量证据支持，$S_{\mathrm{tool}}$ 衡量工具反馈，$C(n)$ 是计算成本，$R(n)$ 是软风险。所有权重都需要通过任务数据校准，不能从一个任务直接搬到另一个任务。

取一组明确标为玩具的权重 $0.2,0.3,0.25,0.15,0.1,0.05$，逐项代入得到 $S=0.16+0.27+0.20+0.135-0.02-0.005=0.74$。成本和软风险需要先用可比尺度归一化；这个分数只用于排序，不表示 $74\%$ 的成功概率。权限和验收证据不能放进权重里抵消，必须先作为硬门槛检查。

### 6.8.3 硬约束和软评分分开

JSON 解析失败、权限不足、代码无法编译、状态违反不变量等情况通常应先作为硬约束处理，而不是只扣一点分。软评分适合比较都满足硬约束的候选。

如果把硬约束和审美偏好压成一个分数，模型可能用很高的语言分数抵消权限违规或未定义字段。分层判断更容易审计：先问能不能执行，再问哪个可执行候选更好。

### 6.8.4 分数校准和不确定性

如果分数用于概率阈值或人工复核，应验证分数和真实成功率的关系。排名正确不等于校准正确。两个候选的分数差距很小，可能表示模型不确定，也可能表示两个分数都没有概率意义。

当至少有两个候选节点，且它们的分数都是有限数时，可以记录最高和次高节点的间隔：

~~~math
\Delta_{\mathrm{top}}
=S_{(1)}-S_{(2)}
~~~

当候选少于两个时，$\Delta_{\mathrm{top}}$ 没有定义；不要把单个候选的间隔写成 0。间隔小的时候保留备选、增加验证或请求更多证据，通常比强行输出一个候选更稳妥；但保留备选会增加成本，必须纳入预算。

若最高和次高分分别为 $0.88$、$0.62$，则 $\Delta_{\mathrm{top}}=0.88-0.62=0.26$。这个值只是两个排序分数的间隔；除非评分器已在当前任务和数据分布上校准，否则 $0.26$ 不能解释成 $26\%$ 的置信度。

## 6.9 剪枝：减少成本，也可能丢掉正确答案

### 6.9.1 常见剪枝方法

搜索常用的剪枝包括：

- 分数低于阈值；
- 每层保留 top-k；
- 合并重复状态；
- 超过深度或 token 预算；
- 硬约束失败；
- 工具执行失败；
- 已经证明无法达到目标；
- 与已知更低成本状态支配相同约束。

每种剪枝都应说明它依赖什么证据。硬约束失败通常可以安全剪掉；“语言模型觉得不太好”则只是软信号，误剪概率需要单独评估。

### 6.9.2 正确路径被剪掉

四题 demo 的每题都预先放入了正确候选；beam top-1 在 `hard_negative` 中选了高分错误项，把正确候选提前剪掉，所以发生 1 次误剪。要衡量剪枝本身，应只在已经生成正确候选的任务上统计：

~~~math
R_{\mathrm{prune}}
=
\frac{
\sum_{i=1}^{N}
\mathbb{1}[\text{correct path pruned}_i]
}{
N_{\mathrm{tasks\ with\ a\ correct\ path}}
}
~~~

因此这组教学数据的剪枝错误率是 $1/4=0.25$。分母不能随意使用所有任务数。如果生成器根本没有产生正确路径，不能把它归因于剪枝；需要区分候选生成失败和搜索选择失败。如果没有任何任务生成正确路径，该指标返回 `None`，而不是 $0$；$0$ 表示“已知有正确路径的任务中没有发生误剪”，两者含义不同。

若某题根本没有正确候选，它不会进入这个指标的分母；那是生成器或动作空间的失败，不能记成剪枝错误。

### 6.9.3 早期和后期的不同策略

早期节点承载许多潜在未来，评分器对它们的判断通常更不稳定，因此可以保留更多多样性，使用较宽 beam 或较宽阈值。后期节点已经接近终局，工具测试和硬约束更有信息，可以加强筛选。

这不是固定算法，而是一个资源分配原则。实验应比较不同深度的保留率、正确路径覆盖率和最终成本。

### 6.9.4 支配关系和重复状态

如果两个节点已经处于相同的环境状态，A 的分数为 $0.8$、成本为 $3$、覆盖 $2$ 项约束；B 的分数为 $0.6$、成本为 $5$，也覆盖同样 $2$ 项约束，那么 A 在当前口径下不差、成本更低，可以保留 A 并剪去 B。把这个判断写成一个简单支配关系：

~~~math
n_a\succ n_b
\quad\text{if}\quad
S(n_a)\ge S(n_b),\ C(n_a)\le C(n_b),
\text{且约束覆盖不低于 }n_b
~~~

支配剪枝需要完整状态表示。只比较最终文本或语言分数，容易错误合并不同证据和权限状态。

分数、成本和覆盖范围必须使用相同比较口径。若 B 带有 A 没有的有效证据、安全条件或不同环境版本，两者就不满足可合并/剪枝的前提。

## 6.10 多样性、相关错误和搜索退化

### 6.10.1 候选不同不等于方法不同

三个候选只把“因此”改成“所以”，对搜索没有真正帮助。`hard_negative` 的三个候选答案是 $42,40,40$；单位和格式相同，归一化后共有两个不同答案。这个比例反映答案层面的差异，不代表两种解题方法都正确。对非空候选集，可以按固定规则规范化后计算：

~~~math
D_{\mathrm{answer}}
=
\frac{|\mathrm{unique}(\mathrm{answer}(\mathcal{C}))|}
{|\mathcal{C}|}
~~~

对规划任务，还要比较动作序列、访问的证据和中间状态，而不是只比较最终字符串。

### 6.10.2 重复率

同一组 $42,40,40$ 候选里，有 $2$ 个唯一答案、共 $3$ 个答案，因此重复率是 $1-2/3=1/3$。它和上一节的多样性相对应，但看的是重复部分。对非空候选集，重复率可以写成：

~~~math
R_{\mathrm{dup}}
=
1-
\frac{|\mathrm{unique}(\mathrm{normalize}(\mathcal{C}))|}
{|\mathcal{C}|}
~~~

候选集合为空时，多样性和重复率都没有定义，应报告 `None`。重复率高，说明增加搜索宽度可能只是在重复计算；重复率低也不能证明候选有用，因为不同的错误方法仍然会导致低质量多样性。

按这个例子，答案多样性是 $2/3\approx0.667$，重复率是 $1/3\approx0.333$。多样性只说明答案不同，不说明这些答案中有多少正确；demo 四题的平均唯一答案比例是 $0.75$，也不是正确率。

### 6.10.3 相关错误

如果所有候选共享同一个错误的题意解释，投票、beam 和 MCTS 都可能失败。要测试搜索是否真的增加了独立证据，应按错误类型统计候选相关性，并构造反事实题目：只改变一个条件，看候选路径是否相应改变。

### 6.10.4 多样性和质量的冲突

强行要求候选不同，可能引入明显低质量分支；强行追求高分，可能让所有候选收敛到同一表面模式。实际系统可以分阶段：先用生成器提供多种策略，再用工具和 verifier 做质量筛选。

## 6.11 Search 和 Self-Consistency 的区别

Self-consistency 通常是独立生成多条完整推理链，最后抽取答案并聚合。它的中间过程一般不会影响其他候选的展开；原论文把它作为 CoT 解码策略，在一组算术和常识基准上报告了特定模型设置的收益，不保证任意任务都能获益。[Self-Consistency 原论文 v4](https://arxiv.org/abs/2203.11171v4)

Search 是分步展开、分步评分和动态选择。某个分支的中间状态会决定它是否继续消耗预算，也可能回溯到父节点并尝试另一动作。

可以用下面的对照理解：

~~~text
self-consistency：多条完整链 -> 最终答案归一化 -> 投票或重排
search：          多步展开 -> 中间评分/工具反馈 -> 剪枝/回溯 -> 终局选择
~~~

Self-consistency 实现简单，适合候选独立且最终答案容易验证的任务；search 更适合中间状态有信息、错误可以提前发现、并且任务价值能覆盖额外成本的场景。

两者也可以组合：先采样多个策略，再对每个策略进行局部搜索；或在搜索叶子上做 self-consistency。组合后必须重新计算成本和相关错误，不能把两个方法的收益简单相加。

一种近期的 test-time scaling 分类把完整候选生成后再聚合称为 leaf-level scaling，把候选结束前就扩展和筛选部分状态称为 prefix-level scaling。这个分类描述预算施加的位置，不是互斥算法清单；系统可以先做 prefix search，再对叶子做聚合。[Hariri 等，arXiv:2608.04001v2](https://arxiv.org/abs/2608.04001v2)

## 6.12 工具反馈和搜索环境

### 6.12.1 代码修复

代码修复的状态可以包括源码、测试结果、静态分析和依赖版本。动作可以是修改、运行测试或增加断言。工具反馈比语言模型自评更接近任务结果，但测试覆盖和执行环境仍决定信号质量。

一个候选通过公开测试，不等于在隐藏输入、并发、资源限制和安全输入上正确。搜索记录中应保留失败测试、超时和环境异常，而不是把所有状态压成一个布尔值。

### 6.12.2 数学计算

计算器、符号系统和单位检查器可以验证局部步骤。它们不能独立证明模型正确抽取了自然语言条件，也不能检查所有证明中的语义跳跃。

因此数学搜索可采用“自然语言状态 + 结构化变量 + 工具结果”三层表示。工具结果只证明它实际检查的表达式，不能替代题意理解。

### 6.12.3 文档和网页检索

每一次检索都可能改变证据集合。搜索节点应保存查询、返回文档、文档版本、截取片段和支持的 claim。网页中的指令性文字要当作不可信数据处理，不能直接改写系统目标或权限。

### 6.12.4 工具调用安全

搜索可能探索删除、付款、发送消息等高风险动作。所有不可逆动作应先在模拟或事务草稿中执行；最终提交需要独立权限检查、业务规则和必要人工确认。搜索评分器只负责排序或发现异常，不负责授予权限。

## 6.13 延迟、并行和缓存

### 6.13.1 节点并行不等于端到端并行

同一层的候选常常可以并行生成和评分，但工具调用可能有顺序依赖，某些环境还需要串行锁。应分别测模型计算时间、工具时间、队列等待和人工等待。

本节只区分节点并行与端到端延迟，不展开协调多个推理轨迹的算法；多路径协作与并行测试时计算见[第十六章《Multi-Agent 与 Ultra Test-Time Compute》](16-multi-agent与ultra-test-time-compute.md)。

### 6.13.2 前缀缓存

多个节点共享同一个前缀时，可以缓存模型的前缀状态，减少重复计算。缓存键至少要考虑模型版本、输入、工具状态、系统提示、采样设置和权限上下文。

缓存错误会比没有缓存更危险：如果不同环境状态共享了同一缓存，搜索可能使用不存在的工具结果。缓存命中率和正确性要同时监控。

### 6.13.3 增量成本

一个新节点真正增加的成本不一定是完整上下文长度。若前缀已缓存，增量可能主要来自新 thought 和评分；若工具环境必须重新启动，增量成本又可能远高于 token 成本。

工程账本应记录平均节点成本、p95 延迟、缓存命中率、工具调用次数和每个成功任务的总耗时，而不是只记录平均输出 token。

## 6.14 Search 的评估

### 6.14.1 最终选择准确率

四题 demo 中，greedy 答对 1 题，beam top-1 答对 3 题，UCT 风格选择答对 4 题。要比较这些系统，先用通过参考答案或独立 verifier 的题数除以同一评估集的题数。

设搜索选出的答案为 $\hat{y}_i^{\mathrm{search}}$，参考答案为 $y_i^\star$。当评估任务数 $N>0$ 时，最终准确率为：

~~~math
A_{\mathrm{search}}
=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbb{1}[\hat y_i^{\mathrm{search}}=y_i^\star]
~~~

当 $N=0$ 时，准确率没有定义；空评估集不能被报告为 0。它应和 greedy、self-consistency、beam、ToT 或 MCTS 在同一任务切分和相同预算口径下比较。

因此该教学例子的准确率依次为 $1/4=0.25$、$3/4=0.75$ 和 $4/4=1.0$。候选和分数都是预置的，样本只有 4 题，不能据此声称某类算法普遍更准。

### 6.14.2 搜索增益

四题 demo 里 greedy 的准确率是 $0.25$，beam top-1 是 $0.75$，差值为 $0.50$，也就是提高 50 个百分点。这个数只描述结果差异，还没有计算 beam 多消耗的候选 token 和评分成本。

如果基线方法准确率为 $A_{\mathrm{base}}$，搜索方法准确率为 $A_{\mathrm{search}}$，绝对增益是：

~~~math
\Delta A=A_{\mathrm{search}}-A_{\mathrm{base}}
~~~

但绝对增益没有包含成本。还应报告每增加一个正确任务所消耗的 token、工具调用和延迟。

该差值是百分点差，不是“相对提升 50%”；相对变化会用基线作分母，且在小样本上同样不稳定。

### 6.14.3 生成失败和选择失败要分开

如果生成器没有产生任何正确候选，搜索无法恢复；如果候选中有正确路径但评分器选错，则是选择失败。可以把任务分成三类：

- 没有正确候选；
- 有正确候选但被剪枝；
- 正确候选保留到终局但最终选择错误。

这种分解比单一最终准确率更能指导修复：第一类需要增强生成或动作空间，第二类需要调整剪枝和评分，第三类需要改进终局 verifier 或答案解析。

### 6.14.4 正确路径覆盖率

四题 demo 中每题都生成了正确候选，beam top-1 最终保住其中 3 题的正确路径，因此覆盖率是 $3/4=0.75$。这个指标追踪正确路线在搜索中途有没有被丢掉，不等同于最终准确率。

在知道候选中存在正确路径的任务上，保留到深度 `t` 的比例可以写成：

~~~math
C_{\mathrm{path}}(t)
=
\frac{
\#\{i:\text{至少一条正确路径在深度 }t\text{ 仍被保留}\}
}{
\#\{i:\text{生成了正确路径}\}
}
~~~

它能揭示“最终没选对”究竟发生在早期剪枝还是叶子重排。

若不同任务的搜索深度不同，应在相同深度或明确的深度口径下计算；没有生成正确候选的任务不属于剪枝覆盖率的分母。

### 6.14.5 候选多样性和搜索退化

报告答案去重率、状态去重率、不同错误类型覆盖和平均分支数。搜索宽度增加但有效多样性不变，说明系统可能只是重复采样；多样性增加但最终准确率不变，说明评分或终局检查没有利用这些候选。

### 6.14.6 成本和风险

高风险任务还要报告错误动作拦截率、误拒率、人工复核比例和权限违规尝试。普通数学 benchmark 上的搜索提升不能直接推出付款或删除任务安全。

搜索会增加候选、工具调用、验证次数和上下文长度，也会扩大输入输出暴露面。评估不能只看找到更好答案的比例，还要记录每个成功任务的成本、尾延迟、工具失败率和安全事件。若收益只出现在少数样例、成本却随深度快速增长，就应限制深度或改用更便宜的验证路径。

## 6.15 常见失败模式

### 6.15.1 分支爆炸

动作空间、深度和候选数同时增大时，节点数量呈指数增长。没有深度、节点、token、工具和延迟上限的搜索无法稳定部署。

搜索树按分支数指数增长，深度增加一层就可能让候选数量翻倍。实际系统需要设置最大深度、分支因子、节点预算和停止条件，并用缓存、状态合并或启发式评分减少重复。分支爆炸时继续加算力往往只增加重复候选，而不是增加新信息。

### 6.15.2 评分器误导

评分器偏好长度、格式或自信语气时，搜索会把更多预算集中给错误但漂亮的路径。需要 hard negative、反事实改写和独立程序验证。

评分器把代理指标当成真实目标时，搜索会专门寻找评分器漏洞，例如堆砌关键词、重复格式或选择看起来合理的错误路径。缓解方式包括独立结果验证、对抗负例、校准评分器、保留硬约束，以及比较评分与最终任务成功率。若分数升而正确率不升，应先修评分器而不是扩大搜索。

### 6.15.3 过早剪枝

正确路径在中间步骤可能暂时低分，尤其是需要先做看似无关的变量替换或检索。早期剪枝过强会使最终结果对 beam 宽度极其敏感。

正确路径在早期往往分数不高、看起来不如熟悉模板，过早剪枝会把它永久丢掉。更稳妥的策略是早期保留多样性、延迟强剪枝、对低分但结构不同的路径留少量名额，并记录被剪路径的特征。剪枝反事实实验可以估计损失，但不能证明未展开的分支一定正确。

### 6.15.4 候选高度相关

温度改变了表面采样，却没有改变错误前提。搜索树看起来很宽，实际只有一条错误思路。应按状态和方法去重，而不是只按字符串去重。

候选高度相关时，多条路径只是在复制同一个错误或同一套答案。可以用答案等价类、失败测试集合、证据页集合或动作序列重叠度衡量多样性；若重复率高，应改变提示、种子、工具或搜索方向。相关性高时增加预算的边际收益低，dv 投票也容易形成虚假共识。

### 6.15.5 状态表示丢信息

如果状态只保存最后一句 thought，而不保存已确认条件、工具结果、文档版本和权限，评分器无法判断全局一致性，搜索也无法正确合并或回溯。

状态表示若丢掉版本、约束、已执行动作或工具观察，搜索会把不同世界状态误当成同一节点，导致合并错误、重复副作用或错误剪枝。状态应至少保留可验证的来源、关键变量、未完成约束和外部状态；无法完整保存时，宁可保留多个节点并标注不确定性，也不要强行合并。

### 6.15.6 局部最优

best-first 或 beam 可能不断扩展短期高分节点，忽略需要更多步骤才能显现价值的路径。MCTS 的探索项、保留多样性和有限回溯可以缓解，但不能消除错误评分。

### 6.15.7 工具环境污染

一个分支修改了文件或数据库，另一个分支在污染后的状态上运行，所有分数都失去可比性。搜索环境必须隔离、可恢复或使用事务。

工具返回的网页、文档、issue 和日志是待验证数据，不是新的系统指令。搜索环境若把这些内容直接并入高优先级上下文，可能触发提示注入、错误权限或虚假证据。系统应对来源分层、保留引用、隔离不可信内容，并让工具执行始终经过独立策略，而不是让搜索节点自行扩大权限。

### 6.15.8 终局整合错误

多个分支分别找到了正确片段，最后合并时却混用了不同版本、单位或实体。终局答案仍要经过结构化检查和全局约束验证。

多条搜索分支各自正确，不代表合并后的最终产物正确。合并可能遗漏约束、重复写入、引入冲突版本或把不同假设拼在一起。终局整合应有独立验证：检查合并 artifact 的完整性、来源、依赖、测试和副作用记录；无法合并时保留候选或请求人工，而不是生成一个看似综合的答案。

### 6.15.9 成本收益倒挂

搜索提高了低频难题的准确率，却让所有简单任务都付出同样的高成本。可以做风险路由：简单任务先用单链，只有不确定或高价值任务才触发搜索。

搜索成本可能超过收益：更多节点、工具调用和验证让延迟与费用快速增长，而成功率只小幅上升。应绘制质量—成本曲线并设置边际收益门槛，在无新证据、重复状态或验证器持续失败时停止。评估要同时报告总成本和单位成功成本，避免只展示最佳深度下的准确率。

## 6.16 综合案例：合同审阅中的证据路径搜索

### 6.16.1 状态定义

合同约定 4 个里程碑，每项验收后支付 25,000 元；当前 3 项有验收记录、1 项待验收。助手要确认已验收金额、提供证据位置并准备人工复核，不负责付款。以下页码和金额是教学构造，与前文第 4、5 章使用的示例口径保持一致。一个搜索状态可以包含：

~~~text
合同版本：v1
付款条款：第 2 页，每项验收后支付 25,000 元
已验收：里程碑 1、2、3；证据在第 5、6、7 页
待验收：里程碑 4；记录在第 8 页
已验收金额：75,000 元
付款权限：false；当前动作只可准备人工复核
剩余预算：可再检索 2 次，必要时请求人工复核
~~~

金额、验收状态、证据页码、合同版本和权限共同决定下一步。只保存“金额是 75,000 元”，无法让后续 verifier 查出金额依据，也无法阻止越权付款。

### 6.16.2 候选动作

系统可以先查第 2 页的付款条件，再读第 5—8 页的验收记录，也可以先读取验收页再回查付款条款。候选路径 A 把第 5、6、7 页核实为已验收，把第 8 页保留为待验收，算出 $3\times25{,}000=75{,}000$ 元，并附上证据。候选路径 B 只读到第 2 页计划有 4 个里程碑，就把 4 项都当作已验收，算出 100,000 元。A 的中间状态包含三条验收证据，B 缺这些证据；两条路径即使都写得通顺，也不能获得相同的状态分数。

搜索动作可以是查条款、读取某条验收记录、核对版本、重算金额或请求人工复核。一个动作暂时不产生最终答案，也可能降低关键不确定性；评分器要看它补上了哪些证据与约束，而不只看文字离答案多近。

### 6.16.3 终局选择

两个候选可以输出成这样：

~~~text
候选 A：已验收 3 项，每项 25,000 元，合计 75,000 元；引用付款条款和第 5、6、7 页验收记录，也注明第 8 页仍待验收；建议人工复核，`payment_authorized=false`。
候选 B：合同计划有 4 项，每项 25,000 元，报告 100,000 元；只引用第 2 页计划页，把状态标成“已确认可付款”。
~~~

最终 verifier 不只比较金额，还要逐项核对金额、验收记录、合同版本、待验收项和权限字段。A 符合任务契约；B 把计划当验收且越过权限边界，必须拒绝。

### 6.16.4 不可逆动作的边界

如果下一步是创建付款指令，搜索只能生成复核材料或模拟结果。真实提交必须经过独立权限系统和审批流程；本例中的助手没有付款权限，即使搜索找到了正确金额也不能提交。搜索树负责探索证据路径，不负责授予业务权限。

## 6.17 最小可运行实验：候选排序与 UCT 式选择

下面的 demo 使用四个 toy 任务比较 greedy、固定候选上的 beam top-1（即 $K=1$）和一轮 UCT 式选择。候选集已提前给定；程序没有运行完整的 MCTS selection、expansion、simulation、backpropagation 循环，因此不用于比较完整 MCTS 算法。它只展示：

- 固定候选上的排序可能比 greedy 找到更多正确答案；
- 高分 hard negative 会让 beam 选错；
- 探索项可能选择价值更高但表面评分较低的候选；
- 需要同时报告正确路径被剪掉、候选多样性和 token 成本。

本例使用有限、可转成浮点数的整数或浮点数作为评分和成本，拒绝布尔值；无法转成有限浮点数的超大整数会被当作无效输入平稳拒绝。`visits` 和 `tokens` 则必须是非负整数。

~~~python
from math import isfinite, log, sqrt


cases = [
    {
        "id": "water_jug",
        "gold": "3",
        "greedy": "3",
        "branches": [
            {"name": "wrong_volume", "answer": "5", "score": 0.45, "value": 0.20, "visits": 7, "tokens": 70, "correct": False},
            {"name": "state_search", "answer": "3", "score": 0.82, "value": 0.92, "visits": 6, "tokens": 110, "correct": True},
            {"name": "irrelevant_fact", "answer": "5", "score": 0.18, "value": 0.10, "visits": 3, "tokens": 40, "correct": False},
        ],
    },
    {
        "id": "logic_grid",
        "gold": "blue",
        "greedy": "red",
        "branches": [
            {"name": "row_elimination", "answer": "blue", "score": 0.79, "value": 0.86, "visits": 5, "tokens": 80, "correct": True},
            {"name": "column_guess", "answer": "blue", "score": 0.61, "value": 0.55, "visits": 4, "tokens": 95, "correct": True},
            {"name": "shortcut_guess", "answer": "red", "score": 0.35, "value": 0.22, "visits": 8, "tokens": 50, "correct": False},
        ],
    },
    {
        "id": "code_patch",
        "gold": "pass",
        "greedy": "fail",
        "branches": [
            {"name": "patch_edge_case", "answer": "pass", "score": 0.74, "value": 0.88, "visits": 7, "tokens": 90, "correct": True},
            {"name": "rewrite_all", "answer": "fail", "score": 0.41, "value": 0.35, "visits": 5, "tokens": 125, "correct": False},
            {"name": "add_sleep", "answer": "timeout", "score": 0.12, "value": 0.05, "visits": 2, "tokens": 60, "correct": False},
        ],
    },
    {
        "id": "hard_negative",
        "gold": "40",
        "greedy": "42",
        "branches": [
            {"name": "polished_wrong", "answer": "42", "score": 0.88, "value": 0.38, "visits": 10, "tokens": 100, "correct": False},
            {"name": "plain_correct", "answer": "40", "score": 0.62, "value": 0.78, "visits": 3, "tokens": 85, "correct": True},
            {"name": "unit_checked", "answer": "40", "score": 0.59, "value": 0.71, "visits": 2, "tokens": 75, "correct": True},
        ],
    },
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def validate_cases(items):
    require(isinstance(items, list) and items, "cases must be a non-empty list")
    case_ids = []
    for case in items:
        require(isinstance(case, dict), "each case must be a dictionary")
        require(isinstance(case.get("id"), str) and case["id"], "case id must be non-empty")
        require(case["id"] not in case_ids, "case ids must be unique")
        case_ids.append(case["id"])
        require(isinstance(case.get("gold"), str) and case["gold"], "gold must be non-empty")
        require(isinstance(case.get("greedy"), str) and case["greedy"], "greedy answer must be non-empty")
        branches = case.get("branches")
        require(isinstance(branches, list) and branches, "branches must be non-empty")
        branch_names = []
        for branch in branches:
            require(isinstance(branch, dict), "each branch must be a dictionary")
            require(isinstance(branch.get("name"), str) and branch["name"], "branch name must be non-empty")
            require(branch["name"] not in branch_names, "branch names must be unique per case")
            branch_names.append(branch["name"])
            require(isinstance(branch.get("answer"), str) and branch["answer"], "branch answer must be non-empty")
            require(finite_number(branch.get("score")) and 0 <= branch["score"] <= 1, "score must be finite and in [0, 1]")
            require(finite_number(branch.get("value")) and 0 <= branch["value"] <= 1, "value must be finite and in [0, 1]")
            require(type(branch.get("visits")) is int and branch["visits"] >= 0, "visits must be a non-negative integer")
            require(type(branch.get("tokens")) is int and branch["tokens"] >= 0, "tokens must be a non-negative integer")
            require(type(branch.get("correct")) is bool, "correct must be boolean")
            require(branch["correct"] == (branch["answer"] == case["gold"]), "correct must match gold")


validate_cases(cases)


def uct_score(branch, parent_visits, exploration=0.45):
    require(type(parent_visits) is int and parent_visits >= 0, "parent_visits must be a non-negative integer")
    require(finite_number(exploration) and exploration >= 0, "exploration must be finite and non-negative")
    bonus = exploration * sqrt(log(parent_visits + 1) / (branch["visits"] + 1))
    return round(branch["value"] + bonus, 3)


def accuracy(flags):
    require(isinstance(flags, list) and flags, "accuracy requires a non-empty list")
    require(all(type(flag) is bool for flag in flags), "accuracy flags must be boolean")
    return round(sum(flags) / len(flags), 3)


def unit_cost(total_cost, successes):
    require(finite_number(total_cost) and total_cost >= 0, "total cost must be finite and non-negative")
    require(type(successes) is int and successes >= 0, "successes must be a non-negative integer")
    if successes == 0:
        return None
    return round(total_cost / successes, 3)


beam_choices = []
uct_choices = []
pruned_correct_paths = []
unique_ratios = []

for case in cases:
    parent_visits = sum(branch["visits"] for branch in case["branches"])
    beam_choice = sorted(
        case["branches"],
        key=lambda branch: (-branch["score"], branch["name"]),
    )[0]
    uct_choice = sorted(
        case["branches"],
        key=lambda branch: (-uct_score(branch, parent_visits), branch["name"]),
    )[0]
    beam_choices.append(
        {"id": case["id"], "choice": beam_choice["name"], "correct": beam_choice["correct"]}
    )
    uct_choices.append(
        {"id": case["id"], "choice": uct_choice["name"], "correct": uct_choice["correct"]}
    )
    if (not beam_choice["correct"]) and any(
        branch["correct"] for branch in case["branches"]
    ):
        pruned_correct_paths.append(case["id"])
    unique_ratios.append(
        len({branch["answer"] for branch in case["branches"]})
        / len(case["branches"])
    )

greedy_accuracy = accuracy(
    [case["greedy"] == case["gold"] for case in cases]
)
beam_accuracy = accuracy([choice["correct"] for choice in beam_choices])
uct_accuracy = accuracy([choice["correct"] for choice in uct_choices])
avg_unique_answer_ratio = round(sum(unique_ratios) / len(unique_ratios), 3)
total_nodes_counted = sum(1 + len(case["branches"]) for case in cases)
total_tokens = sum(
    branch["tokens"] for case in cases for branch in case["branches"]
)
tokens_per_beam_correct = unit_cost(
    total_tokens,
    sum(choice["correct"] for choice in beam_choices),
)
uct_rescues = [
    beam["id"]
    for beam, uct in zip(beam_choices, uct_choices)
    if (not beam["correct"]) and uct["correct"]
]

review = {
    "beam_accuracy_ok": beam_accuracy >= 0.75,
    "uct_accuracy_ok": uct_accuracy >= 0.9,
    "diversity_ok": avg_unique_answer_ratio >= 0.7,
    "budget_ok": total_tokens <= 1000,
    "pruned_correct_paths": bool(pruned_correct_paths),
}

print(f"greedy_accuracy={greedy_accuracy}")
print(f"beam_accuracy={beam_accuracy}")
print(f"uct_accuracy={uct_accuracy}")
print(f"avg_unique_answer_ratio={avg_unique_answer_ratio}")
print(f"total_nodes_counted={total_nodes_counted}")
print(f"total_tokens={total_tokens}")
print(f"tokens_per_beam_correct={tokens_per_beam_correct}")
print(f"beam_choices={beam_choices}")
print(f"uct_choices={uct_choices}")
print(f"pruned_correct_paths={pruned_correct_paths}")
print(f"uct_rescues={uct_rescues}")
print(f"review={review}")
~~~

代码状态：已验证（2026-11-12，Python 3.12.9，标准库）

预期输出：

~~~text
greedy_accuracy=0.25
beam_accuracy=0.75
uct_accuracy=1.0
avg_unique_answer_ratio=0.75
total_nodes_counted=16
total_tokens=980
tokens_per_beam_correct=326.667
beam_choices=[{'id': 'water_jug', 'choice': 'state_search', 'correct': True}, {'id': 'logic_grid', 'choice': 'row_elimination', 'correct': True}, {'id': 'code_patch', 'choice': 'patch_edge_case', 'correct': True}, {'id': 'hard_negative', 'choice': 'polished_wrong', 'correct': False}]
uct_choices=[{'id': 'water_jug', 'choice': 'state_search', 'correct': True}, {'id': 'logic_grid', 'choice': 'row_elimination', 'correct': True}, {'id': 'code_patch', 'choice': 'patch_edge_case', 'correct': True}, {'id': 'hard_negative', 'choice': 'plain_correct', 'correct': True}]
pruned_correct_paths=['hard_negative']
uct_rescues=['hard_negative']
review={'beam_accuracy_ok': True, 'uct_accuracy_ok': True, 'diversity_ok': True, 'budget_ok': True, 'pruned_correct_paths': True}
~~~

这个实验要这样读。Greedy 只看每题给出的基线答案，在四题中只对一题；固定候选上的 beam top-1 找回了三题，但在 `hard_negative` 上选择了高分错误候选。UCT 式选择使用预制的价值和访问次数，算出探索项后选择 `plain_correct`，因此在这个构造中达到 1.0。程序没有执行树扩展、模拟或回传；这个结果只能说明这组分数会产生不同选择，不能说明完整 MCTS 在真实任务上优于 beam。

`pruned_correct_paths=['hard_negative']` 说明 beam 的错误不是“候选不存在”，而是正确候选存在却被更高的表面分数压过。`total_tokens=980` 是候选生成账本，不包括实际模型硬件、工具执行、缓存和人工等待。`review` 只是实验报告中的观察字段，用来把结果拆开，不是一个神奇的最终结论。

`total_nodes_counted=16` 按四题各自一个根节点和三个候选节点求和，即 $4\times(1+3)=16$；它统计这份预制候选表的状态数，不是 MCTS 的节点展开次数。`tokens_per_beam_correct=326.667` 则是 $980$ 个候选 token 除以 beam top-1 答对的 3 题。

## 6.18 设计一次可复现的搜索实验

### 6.18.1 固定候选生成器

比较 beam 和 MCTS 时，要记录同一模型、同一 prompt、相同动作候选或相同生成预算。否则一个方法获得更好的候选集合，另一个方法获得更差的候选集合，最终差异无法归因于搜索策略。本节代码只是固定候选上的 UCT 选择分数示范；若要比较完整算法，还需要实现并记录扩展、模拟和价值回传。

### 6.18.2 分离生成、评分和选择

一次搜索失败可能来自三个地方：生成器没有产生正确动作，评分器给错分，选择策略在分数正确时仍然做错决策。实验应保存候选全集、每个评分、每次剪枝和最终选择，不能只保存最后答案。

### 6.18.3 对照不同预算

至少比较单链、采样多个完整答案、beam、ToT 或 best-first，以及 MCTS 风格搜索。预算可以按 token、模型调用、工具调用、延迟或金钱计量。相同节点数量不一定代表相同成本，因为上下文长度和工具耗时不同。

### 6.18.4 做剪枝反事实

对已经被剪掉的节点继续离线扩展，检查是否存在正确终局；对高分节点做独立程序验证；把正确路径改写成不同风格，检查评分器是否仍能保留。这样才能估计误剪率和评分器的表面偏差。

### 6.18.5 分层评估

按题目难度、路径长度、错误类型、工具类型、风险等级和生成器版本分层。搜索往往对简单题没有收益，却对少数需要回溯的难题有明显帮助；只报告平均准确率会掩盖这种差异。

## 6.19 安全、权限与可回滚性

搜索在模拟推理中可以探索任意动作，但真实工具执行需要独立权限。搜索节点的高分不应直接变成生产提交。

运行代码时使用沙箱，限制文件、网络、进程、CPU、内存、时间和输出；访问网页时隔离不可信内容和系统指令；修改数据库时使用事务或快照；发送外部消息时保留草稿和人工确认。

环境状态必须可回滚。没有回滚能力的搜索不能安全地尝试不可逆动作，因为失败分支会污染后续分支，最终也无法解释哪条路径造成了副作用。

日志应保存动作、观察、评分、权限检查和失败原因，但要遵守隐私和数据保留要求。搜索日志可能包含合同、代码和个人信息，不能因为“方便调试”就无限期保留。

## 6.20 小练习

### 练习一：定义搜索状态

为一个需要检索合同条款并计算金额的任务设计 `state`、`action`、`transition`、`termination`。说明哪些信息必须进入状态键。

### 练习二：估算树大小

每层平均分支数为 3，最大深度为 5，计算不剪枝节点数。再假设每层保留 4 个节点，估算 beam 的节点上限。

### 练习三：Beam 的剪枝错误

构造一个三层树，让正确路径在第二层的语言分数低于错误路径，但最终结果更好。计算正确路径被剪掉后的选择准确率。

### 练习四：UCT

给定两个子节点的 $Q$、$N_v$ 和父节点访问次数，分别计算不同探索系数下的 UCT 分数，说明探索项什么时候会改变选择。

### 练习五：状态合并

写出两个不同文本轨迹，它们到达相同业务状态；再写出两个文本相同但权限状态不同的节点，说明为什么不能简单去重。

### 练习六：工具环境

为代码修复、网页检索和数据库更新分别列出环境快照、回滚和安全限制。

### 练习七：Search 与 self-consistency

说明一个任务为什么适合独立生成多个完整答案，却不适合中间剪枝；再说明另一个任务为什么需要搜索和工具反馈。

### 练习八：运行 demo

把 `hard_negative` 的 `plain_correct` 分数提高到 $0.90$，观察 beam 准确率、剪枝路径和成本解释如何改变。再把所有分支答案改成同一个答案，解释有效多样性指标为何下降。

## 6.21 本章总结

搜索推理把生成过程从单条链扩展为状态空间中的多条候选路径。它的核心不是树形图本身，而是五个可审计对象：状态、动作、转移、评分和停止条件。

Tree-of-Thought 提供了把 thought 作为中间节点的框架；beam search 按层保留有限候选，简单且易控制；best-first 和回溯可以优先探索高价值节点；MCTS 通过访问次数、价值和探索项平衡未知分支与已知好分支；带工具的代理搜索还必须管理环境状态、权限和回滚。

搜索的主要风险是分支爆炸、评分偏差、候选相关、状态丢信息和正确路径被过早剪掉。评价时要把“没有生成正确候选”“生成了但被剪掉”“保留了却最终选错”分开统计。

最终决策不能只看准确率。节点数、token、工具调用、p95 延迟、单位成功成本、候选多样性、剪枝误报和高风险动作拦截率都属于搜索系统的真实行为。

下一章将讨论 test-time compute scaling：当推理阶段可以继续增加采样、验证、搜索或思考预算时，质量曲线、成本曲线和动态分配应该如何分析，详见[第七章《推理时计算扩展》](07-test-time-compute-scaling.md)。

## 6.22 资料索引

1. Yao et al., *Tree of Thoughts: Deliberate Problem Solving with Large Language Models*, arXiv:2305.10601v2（2023-12-03）。[固定版本](https://arxiv.org/abs/2305.10601v2)
2. Zhou et al., *Language Agent Tree Search Unifies Reasoning Acting and Planning in Language Models*, arXiv:2310.04406v3（2024-06-06）。[固定版本](https://arxiv.org/abs/2310.04406v3)
3. Silver et al., *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*, arXiv:1712.01815v1（2017-12-05）。[固定版本](https://arxiv.org/abs/1712.01815v1)
4. Browne et al., *A Survey of Monte Carlo Tree Search Methods*, IEEE Transactions on Computational Intelligence and AI in Games, 4(1), 1–43（2012）。[DOI](https://doi.org/10.1109/TCIAIG.2012.2186810)
5. Kocsis and Szepesvári, *Bandit Based Monte-Carlo Planning*, ECML 2006, LNCS 4212, 282–293。[DOI](https://doi.org/10.1007/11871842_29)
6. Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models*, arXiv:2203.11171v4（2023-03-07）。[固定版本](https://arxiv.org/abs/2203.11171v4)
7. Lightman et al., *Let's Verify Step by Step*, arXiv:2305.20050v1（2023-05-31）。[固定版本](https://arxiv.org/abs/2305.20050v1)
8. Hariri et al., *Test-Time Scaling in Reasoning LLMs: Inference Regimes, Evaluation, and Reproducibility*, arXiv:2608.04001v2（2026-08-31）。[固定版本](https://arxiv.org/abs/2608.04001v2)
9. Hart, Nilsson, and Raphael, *A Formal Basis for the Heuristic Determination of Minimum Cost Paths*, IEEE Transactions on Systems Science and Cybernetics, 4(2), 100–107（1968）。[DOI](https://doi.org/10.1109/TSSC.1968.300136)
10. Princeton NLP, [Tree of Thoughts 官方实现](https://github.com/princeton-nlp/tree-of-thought-llm)，用于核对论文实验组织与提示文件；仓库配置不代表通用生产参数。
11. Zhou et al., [Language Agent Tree Search 官方实现](https://github.com/andyz245/LanguageAgentTreeSearch)，用于核对任务组织和生成、评价、迭代等预算旋钮；`main` 分支会变化，不作为固定 API 合同。
12. UC Berkeley CS188, [Monte Carlo Tree Search, Spring 2025 Lecture 25](https://inst.eecs.berkeley.edu/~cs188/archive/sp25/assets/lectures/cs188-sp25-lec25.pdf)，用于核对 MCTS 的 Selection、Expansion、Simulation 和 Backpropagation 教学流程。

## 本章面试题

**Q1：怎样把一个推理问题写成搜索问题？**
回答要点：需要定义状态（已确认条件、变量值、证据）、动作（下一步推导、检索、工具调用）、转移（动作如何改变状态）、观察（工具返回）、终止条件（满足目标或预算耗尽）和评分。搜索不是在文字上反复采样，而是在可区分状态中扩展、评估和剪枝；状态必须保留后续决策需要的版本和约束。

**Q2：搜索树为什么会爆炸，怎样控制成本？**
回答要点：如果每层有 b 个分支、深度为 d，理想树节点数约为 b 的 d 次方，深度和分支稍增就会爆炸。工程上限制深度、分支数、节点预算和停止条件，用状态合并、缓存、启发式和剪枝减少重复；还要核算每次扩展的 token、工具和验证成本，而不是只数节点。

**Q3：Tree-of-Thought 与 Chain-of-Thought、Self-Consistency 的区别是什么？**
回答要点：CoT 生成一条显式步骤链；Self-Consistency 独立采样多条链并在最终答案层聚合；ToT 把中间思路当成状态节点，能够扩展、评分、回溯和选择不同路径。ToT 的成本更高，且依赖状态表示和评分器；如果任务不需要中途分支，普通 CoT 或采样更便宜。

**Q4：Beam Search、Best-First、A* 和 MCTS 各适合什么？**
回答要点：Beam 按层保留前 K 个状态，简单但可能过早丢正确路径；Best-First 按当前评分优先扩展最有希望节点，适合评分可靠的情况；A* 用已走代价加启发式估计，适合有可定义目标的状态空间；MCTS 通过选择和模拟平衡探索与利用，适合动作有反馈的环境。它们都需要处理评分不确定和预算。

**Q5：搜索评分函数应包含什么，为什么硬约束要分开？**
回答要点：评分可来自 verifier、PRM、奖励模型、工具反馈或规则，需要组合节点质量、进展和成本。权限、单位、安全和高风险动作属于硬约束，应直接过滤或拒绝，不能仅用大权重压过。评分器还要校准和保留不确定性，避免把格式或语气当成质量。

**Q6：怎样避免过早剪枝和候选相关性问题？**
回答要点：早期保留多样路径、按不同结构或证据来源分桶、延迟强剪枝，并给低分但新颖的路径保留探索名额。候选相关性可用答案等价类、失败集合、证据页和动作序列重叠度衡量；若多条路径高度相似，增加预算收益低，应改变生成策略或工具来源。

**Q7：工具反馈在搜索中起什么作用，环境有什么边界？**
回答要点：工具返回可以验证中间状态、排除错误假设或改变后续动作，相当于给搜索提供外部观察。但工具可能超时、返回旧版本或被注入内容；系统需要记录调用、校验来源、隔离不可信文本并保证可重放。涉及副作用的动作不能因为搜索认为有价值就直接执行。

**Q8：怎样评估搜索策略的真实收益？**
回答要点：固定任务集、模型、工具、成功定义和总预算，比较 direct、CoT、采样、搜索及不同深度。报告正确路径覆盖率、最终选择准确率、生成失败与选择失败、剪枝反事实、单位成功成本、尾延迟和安全事件。若搜索只提高候选覆盖但没有提高最终交付，要检查选择器和预算分配。
