# 第五章：过程监督：把“哪里错了”变成可学习信号

一个模型把题答错了，团队下一步要做什么？如果日志里只有“最终答案错误”，你还不知道它是读错了条件、选错了方法、算错了数字，还是输出格式不合规。你可以再收集一批相似题，但仍不知道应该补哪种数据。

过程监督要把一条解题或执行轨迹拆成可检查的步骤，让团队能回答两个实际问题：错从哪里开始，哪些中间信号值得用于训练或筛选候选。这里的“步骤”可以是一次数学变换、一条证据引用、一项代码状态变化，也可以是一次经过权限校验的工具调用。

本章用三个相互补充的锚点讲清这件事。水箱题用来追踪“正确答案、正确过程、第一处错误”之间的区别；合同付款案例用来练习证据、验收状态和权限边界；代码小实验则展示程序能自动检查什么、留下哪些盲区。读者先沿具体对象看过程，再学习必要的标签、模型和指标。

读完本章，你应能向项目工程师说明：结果监督和过程监督各检查什么；步骤边界与任务契约怎样影响标签；PRM 分数如何被用于排序或搜索；标签噪声、错误剪枝和计算成本从哪里来；上线评估为什么不能只报一个步骤准确率。公式会用于归纳这些关系，不会代替对执行过程的解释。

本章承接[第四章的 verifier 与 reward model](04-verifier与reward-model.md)：第四章区分检查对象和模型角色，本章进一步说明步骤级标签如何定义、生成和评估；下一步会把过程分数放进[第六章的搜索树](06-search与tree-of-thought.md)，检查评分误差如何改变保留的分支。

## 0.1 先看一个具体问题：同一个答案，不同的过程

有一个水箱，进水速度是每分钟 5 升，出水速度是每分钟 3 升，水量需要净增加 20 升。模型给出了两条候选解法。

~~~text
候选 A：
净速度 = 5 - 3 = 2 升/分钟。
时间 = 20 / 2 = 10 分钟。
答案：10 分钟。

候选 B：
净速度 = 5 + 3 = 8 升/分钟。
时间 = 20 / 8 = 2.5 分钟。
不过我检查了另一种计算，最后答案写成 10 分钟。
~~~

如果只比较最终答案，A 和 B 看起来一样：答案都是 10 分钟。如果只把答案当监督标签，两条轨迹都可能被当作正例。可是 B 的过程包含一个错误的净速度，最终答案只是碰巧写对。将 B 当作优质示范，会把错误的中间规则灌入训练数据。

反过来，再看第三条轨迹：

~~~text
候选 C：
净速度 = 5 - 3 = 2 升/分钟。
时间 = 20 / 2 = 10 分钟。
输出格式不符合任务要求，缺少单位字段。
~~~

C 的数学过程是对的，但如果任务契约要求结构化输出，它仍然不能直接交付。这里至少有三个彼此不同的判断对象：数学过程是否正确，最终数值是否正确，输出协议是否满足。过程监督只能解决其中一部分，不能替代最终答案检查和格式验证。

这也是本章最重要的起点：过程标签不是“真实质量”的同义词，而是针对某个任务契约设计的一组观察。任务契约改变，标签含义也会改变。

## 0.2 本章的资料与证据边界

过程监督的经典公开资料主要来自数学推理和验证器研究。本章使用以下几类来源，并在叙述中区分它们的证据等级。

第一类是原始论文。[`Training Verifiers to Solve Math Word Problems`（arXiv v2）](https://arxiv.org/abs/2110.14168v2)研究了用结果验证器判断数学候选答案的路线：它先生成多个候选，再按验证器评分选择，适合说明 outcome-level verifier 的基础思路。[`Let's Verify Step by Step`（arXiv v1）](https://arxiv.org/abs/2305.20050v1)比较结果监督与过程监督在 MATH 任务上的训练，并发布 PRM800K；论文报告的提升仅适用于其数据、模型和实验设置，不能外推为所有任务中的普遍优势。

第二类是公开数据和代码仓库。[`openai/prm800k` 固定提交](https://github.com/openai/prm800k/tree/7ecc794703b2877f63226f2477a49b34f9b25163)提供数据说明、标注格式和相关使用入口，可以帮助读者理解真实过程数据并不只是“每行一个 0/1 标签”，还涉及步骤边界、标注选择和数据组织。公开仓库能证明仓库中公开了什么，不能证明闭源系统内部采用了完全相同的训练配方。

第三类是本章的教学构造。后面的水箱题、合同金额案例和 Python 程序是为了演示指标关系而人为设计的。它们可以运行、可以复核，但不代表 PRM800K 的真实统计，也不代表任何商业模型的效果。

因此，本章不会把以下说法混在一起：论文报告过某个实验结果；公开仓库包含某种字段；本章 demo 在 toy 数据上得到某个数字；某个线上系统一定使用了过程奖励模型。每一种说法都需要自己的证据。

## 0.3 初学者视角：结果监督和过程监督

结果监督只问“最后交付的结果对不对”。水箱题的结果标签是 10 分钟；代码任务可以把是否通过指定测试作为结果信号；合同助手可以检查最终金额和输出字段是否满足任务契约。

过程监督还会问“结果是怎样得到的，中间状态是否成立”。水箱题先抽取进水和出水速度，再求净速度，最后计算时间；代码任务可以记录每次修改后的测试或不变量；工具任务可以检查参数来源、权限和执行后的状态。

可以用一个简单对照理解两者：

~~~text
结果监督：
问题 -> 最终答案 -> 对 / 错

过程监督：
问题 -> 步骤 1 -> 步骤 2 -> 步骤 3 -> 最终答案
             对        对        错          错
~~~

结果监督的优点是目标清楚，通常较容易自动核验。过程监督增加了中间反馈，能定位错误，也能在答案生成完之前筛选搜索分支。代价是团队必须先约定什么算一步、什么情况算错、依赖前置错误的后续步骤如何标记；这些约定不一致，更多标签只会带来更多噪声。

不能把“反馈更密集”理解为“必然更好”。如果每一步的标签不可靠，模型会得到更多错误反馈；如果过程评分器偏好某种表达风格，生成器可能学会模仿参考写法，却没有提高真实任务能力。

## 1. 监督对象：答案、步骤和状态

### 1.1 把一条轨迹写成数据对象

先把水箱题记录成读者能检查的数据：输入是题目，轨迹有三个主要步骤，最终答案是 10 分钟。

| 步骤 | 模型做了什么 | 标签 | 为什么 |
| --- | --- | --- | --- |
| 1 | 抽取进水 5 升/分钟、出水 3 升/分钟、净增加 20 升 | 正确 | 数字和单位与题目一致 |
| 2 | 计算净速度 `5 - 3 = 2` 升/分钟 | 正确 | 进水增加水量，出水减少水量 |
| 3 | 计算 `20 / 2 = 10` 分钟 | 正确 | 净增加量除以净速度 |

如果只保留最后的答案，训练记录可能只有“题目—10 分钟—正确”。它无法区分候选 A 的可靠过程和候选 B 的错误净速度、碰巧正确的最终答案。过程监督需要把各步和标签一并保存。

抽象到多个样本时，可以把题目写作 `x_i`，把步骤序列写作 `z_i`，把模型答案和期望答案分别写作 `y_hat_i`、`y_i^star`。如果一条轨迹有 `M_i` 步，`z_ij` 就是第 `i` 个样本的第 `j` 步：

~~~math
z_i=(z_{i1},z_{i2},\ldots,z_{iM_i})
~~~

最简单的步骤正确性标签可以写成 `q_ij`：`1` 表示这一步在当前任务契约下成立，`0` 表示不成立。水箱题的正确轨迹标签是 `[1,1,1]`。这是便于入门的二分类简化；如果数据里还要表达“不错误但没有推进”“标注员不确定”或“被前序错误影响”，就要增加独立标签，不能把它们全塞进 0 或 1。

### 1.2 正确性不等于相关性

一个步骤可以事实正确，却没有推进任务。水箱题里补充“水是透明液体”通常是真的，但它不能帮助算时间。合同审阅里复述签署地点也可能正确，却未必能支持应付金额。

工程数据最好把“是否正确”和“是否相关”分别记录，可以写作 `q_ij` 与 `r_ij`：

~~~math
q_{ij}\in\{0,1\},\qquad r_{ij}\in\{0,1\}
~~~

`q_ij` 表示正确性，`r_ij` 表示任务相关性。只追求正确性可能让模型堆出许多正确但无用的句子；只追求相关性又可能让它省略必要证据。开放任务还可以把相关性细分成“必要、可选、重复”，但不要把这些不同判断藏进一个含义不清的质量分。

### 1.3 状态转移比句子列表更接近工具任务

合同付款任务里，一步可能是核对一条验收记录，而不是写一句解释。系统状态可以包含合同编号、四个里程碑、每项验收状态和付款权限；动作可以是“把第 2 项标记为已验收”。执行后，状态从 2 项验收变为 3 项验收。监督器要检查记录是否来自合同证据、动作是否被授权、状态更新是否正确。

对这类任务，可以用状态转移表示：

~~~math
s_{t+1}=T(s_t,a_t)
~~~

其中 `s_t` 是当前状态，`a_t` 是候选动作，`T` 是业务系统定义的状态更新规则，`s_{t+1}` 是动作后的状态。模型说“支付 75,000 元”只是一个候选；真正的过程标签还要核实三项验收证据、金额计算和审批权限。模型分数不能代替这些系统检查。

### 1.4 第一个错误比错误总数更有诊断价值

候选 B 的标签可以记录为：第 1 步读数正确；第 2 步把进水和出水相加，是第一处错误；第 3 步在 `8` 升/分钟这个错误前提下求得 2.5 分钟，算术本身成立，却沿用了错误状态。将三步一律标成“错误”，会让模型不知道应该修哪里。

诊断时常用的标签是第一处错误位置。对第 `i` 条轨迹，如果每步的正确性标签为 `q_ij`，可写成：

~~~math
j_i^{\mathrm{first}}
=
\min\{j:q_{ij}=0\}
~~~

若按“整条任务路径是否仍有效”给二值标签，`[1,0,0]` 的第一处错误位于第 2 步，第 3 步是错误前提的后果。若协议要区分根因和后果，可把第 3 步另记为 `downstream_affected`，不要未经定义就把它混成普通正负标签。整条轨迹没有错误时，用独立的 `None` 或“无错误”类别表示，不能编码成第 0 步。

## 2. 过程步骤究竟是什么

### 2.1 三种常见的步骤切分

“一步”不是自然界中固定存在的单位。不同切分方式会产生不同训练样本和不同指标。

第一种是按句子切分。它实现简单，标注员容易操作，但一条长句可能同时包含读题、建模和计算三个动作，导致一个标签无法表达内部差异。

第二种是按运算切分。例如把“先求净速度，再用容量除以净速度”拆成两个步骤。它更适合代数题，但需要标注员理解运算边界。

第三种是按可验证状态切分。每一步都应当让系统状态发生一个可检查的变化，例如“已核验第 2 个里程碑的验收记录”“测试集中的边界样例通过”。这种切分适合工具和搜索任务，却需要先设计状态 schema。

### 2.2 粒度太粗和太细的两种失败

粒度太粗时，一步内部可能同时有正确和错误内容。标签只能选择“整步正确”或“整步错误”，结果既不能精确训练，也不能可靠定位。

粒度太细时，标注成本会急剧上升。把一段自然语言拆成每个 token，再要求人类判断每个 token 是否有贡献，并不会自然地产生更好的监督；许多 token 只有在上下文中才有意义。

实用的粒度通常是“一个可独立检查的逻辑单元”。这不是一条普适规则，而是一个设计目标。数据集应当记录步骤切分规范和例外情况，否则不同标注员会用不同的标准理解“正确的一步”。

### 2.3 步骤必须带上下文

同一句话在不同题目中可能真假不同。`x = 5` 不能脱离前置条件判断；“把两个数量相加”也不能脱离单位和题目关系判断。

因此过程评分器通常看到：

~~~text
题目 + 已确认的步骤前缀 + 当前步骤
~~~

只给当前句子而不提供题目和前缀，模型可能学到表面语法，而不是判断这一步是否承接了前面的状态。对长上下文任务，还要明确哪些历史状态已经被压缩，压缩是否丢失了约束。

### 2.4 一步需要满足哪些属性

对于一个需要审计的推理步骤，至少可以分别问四件事。

第一，它是否正确。公式是否成立，事实是否有证据，动作参数是否符合 schema。

第二，它是否相关。它是否推进了目标，而不是添加无关常识。

第三，它是否足够。它是否包含当前结论所需的关键前提，例如单位转换和边界条件。

第四，它是否可追溯。读者能否从输入、工具结果或前置状态复核这一步。

不要把这四个问题压成一个含义不明的“质量分”。如果确实需要一个综合分数，应保留各个子分数，后续才能知道模型是算错了、缺证据，还是只写得不够简洁。

## 3. 过程数据的结构与标注协议

### 3.1 一个可扩展的数据记录

前面三步要进入训练或复核流程，至少要保存原题、每步文本与标签、最终答案、错误位置和标注来源。下面是水箱题的教学记录：

~~~json
{
  "id": "water_tank_001",
  "question": "进水 5 升/分钟，出水 3 升/分钟，水量净增加 20 升需要多久？",
  "steps": [
    {
      "id": "s1",
      "text": "抽取进水 5 升/分钟、出水 3 升/分钟和净增加量 20 升",
      "correct": true,
      "relevant": true,
      "error_type": null,
      "confidence": 0.99
    },
    {
      "id": "s2",
      "text": "净速度 = 5 - 3 = 2 升/分钟",
      "correct": true,
      "relevant": true,
      "error_type": null,
      "confidence": 0.98
    },
    {
      "id": "s3",
      "text": "时间 = 20 / 2 = 10 分钟",
      "correct": true,
      "relevant": true,
      "error_type": null,
      "confidence": 0.98
    }
  ],
  "answer": "10 分钟",
  "answer_correct": true,
  "first_error": null,
  "source": "expert_review"
}
~~~

对应到通用记录，可以写成 `p_i=(x_i,z_i,y_i^star,ell_i,e_i,c_i)`：`x_i` 是输入，`z_i` 是步骤序列，`y_i^star` 是期望答案，`ell_i` 是步骤标签，`e_i` 是错误类型和第一处错误，`c_i` 是标注成本、来源与置信度等元数据。这个 schema 不是唯一标准；它的作用是把不同层次的信息分开，便于重训、复核和追查错误。

### 3.2 错误类型要服务于改进

错误类型不是越多越好。一个可用的起始分类可以包括：

- 读题错误：忽略否定、比较关系或时间范围；
- 条件抽取错误：把输入中的数字、单位或实体记错；
- 建模错误：选择了不适用的公式或算法；
- 推导错误：代数变换或逻辑蕴含不成立；
- 计算错误：算术、索引或边界实现出错；
- 单位错误：米和千米、含税和未税、秒和毫秒混用；
- 证据错误：引用不能支持结论，或把缺失证据当成事实；
- 协议错误：字段缺失、类型不符或工具参数非法；
- 安全错误：越过权限、泄露隐私或执行未经授权的动作。

分类的目的不是给报告增加漂亮的标签，而是让下一轮数据收集和修复有方向。如果所有错误最终都被标成“其他”，分类就没有产生工程价值。

### 3.3 标注员应该先看什么

可靠的标注协议需要规定顺序。一个常见顺序是先读输入和任务契约，再读完整轨迹，最后从前往后判断每一步。标注员不应先看最终答案再倒推过程，否则容易产生确认偏差：看到正确答案，就倾向于原谅过程中的错误。

对于每一步，标注员可以先判断“这一步是否依赖了一个已经错误的前提”。如果前提已错，后续步骤可能被标为“受前置错误影响”，而不是重新标成新的根因错误。不同数据集可以采用不同标签，但必须在说明中固定含义。

### 3.4 多个标注员和分歧记录

过程标签往往比最终答案标签更容易分歧。两个专家可能都同意最终答案，却对“是否需要写出中间恒等式”有不同看法；一个人认为某步是冗余，另一个人认为它是可审计证据。

不要只保留多数投票后的最终标签。还应记录标注员数量、原始标签、置信度、争议原因和最终裁决。分歧本身能告诉我们：步骤定义是否含糊，任务契约是否不完整，还是需要领域专家。

如果两个标注员对同一二分类标签的同意比例为 `p_agree`，可以用简单的观测一致率描述分歧；对于更严谨的研究，还可以使用 Cohen's kappa 或 Krippendorff's alpha。但任何一致性指标都不能替代阅读争议样本，因为一个统一地误标的协议也可能拥有很高一致率。

## 4. PRM：Process Reward Model

### 4.1 PRM 在判断什么

Process Reward Model，简称 PRM，是对步骤、步骤前缀或中间状态进行评分的模型。一个典型输入是：

~~~text
题目 x + 前缀 z_1,...,z_{j-1} + 当前步骤 z_j
~~~

输出可以是当前步骤正确的概率、一个排序分数，或多个维度的预测，例如正确性、相关性和风险。它不一定生成下一步，也不一定知道最终答案；它的角色是提供判断信号。

假设 PRM 给水箱题候选 A 的三步打分 `[0.96, 0.93, 0.95]`，给候选 B 打分 `[0.96, 0.22, 0.28]`。低分落在错误的净速度和受它影响的最终计算，便于把问题定位到“进水和出水不应相加”。这些数字只是教学分数；除非模型经过校准并在目标候选分布上验证，否则 `0.22` 不能解释成“这一步有 22% 的概率正确”。

把输入和输出关系抽象出来，可以写成：

~~~math
s_{ij}=f_\phi(x_i,z_{i,1:j})
~~~

`f_phi` 是参数为 `phi` 的过程模型，`s_ij` 是截至第 `j` 步的分数。这里的分数不自动具有概率意义。只有经过校准并在目标候选分布上验证后，才可以把它解释成近似成功概率。

### 4.2 PRM 和 ORM 的边界

Outcome Reward Model，简称 ORM，评价最终答案或完整轨迹；PRM 评价中间步骤或前缀。ORM 的反馈更稀疏，但目标通常更接近最终任务；PRM 的反馈更密集，但更容易受到步骤切分、标签噪声和局部偏差影响。

如果一条轨迹的最终答案正确，ORM 可能给高分；PRM 仍然可以发现其中间过程存在不可靠步骤。反过来，PRM 判断每一步看似合理，ORM 仍可能因为全局约束、格式或隐藏测试失败而拒绝整条轨迹。

过程监督不是让 PRM 取代 ORM，而是让两者在不同层次提供互补证据。

### 4.3 如何聚合步骤分数

同一条轨迹有多个步骤分数。以 `[0.9, 0.4, 0.8]` 为例，不同聚合方法会给出不同的关注点：

| 聚合方式 | 代入计算 | 结果与含义 |
| --- | --- | --- |
| 平均分 | `(0.9 + 0.4 + 0.8) / 3` | `0.700`；看整体水平，会稀释第 2 步低分。 |
| 最小分 | `min(0.9, 0.4, 0.8)` | `0.400`；突出最弱步骤，也容易被噪声影响。 |
| 加权分 | `0.2×0.9 + 0.5×0.4 + 0.3×0.8` | `0.620`；把更多权重放在第 2 步后，总分更关注它。 |
| 对数分 | `ln(0.9) + ln(0.4) + ln(0.8)` | 约 `-1.245`；低分步骤会明显拉低总分，长度也会影响总分。 |

这里使用的是教学分数；加权例子取 `w=[0.2,0.5,0.3]`，对数例子取 `epsilon=0.01`。表格先告诉我们每种方法会强调什么，再看它们对应的计算方式。

平均分适合描述整体趋势：

~~~math
S_{\mathrm{avg}}(z_i)
=
\frac{1}{M_i}
\sum_{j=1}^{M_i}s_{ij}
~~~

其中 `M_i` 是轨迹步数，`s_ij` 是第 `j` 步分数。空轨迹没有平均分，不能用 0 伪装成有效评分；平均分也可能稀释一个关键错误。

如果任务要求“任一关键步骤错就不能接受”，可以看最弱步骤：

~~~math
S_{\mathrm{min}}(z_i)
=
\min_{1\le j\le M_i}s_{ij}
~~~

最小分能突出风险点，但对偶然低分和标签噪声敏感。若业务重点不同，可给关键步骤更多权重：

~~~math
S_{\mathrm{weighted}}(z_i)
=
\sum_{j=1}^{M_i}w_{ij}s_{ij},
\qquad
\sum_{j=1}^{M_i}w_{ij}=1
~~~

这里的权重应为非负数且归一化到和为 1。`w_ij` 可以提高证据引用或关键计算的权重，但这会把业务判断写进聚合函数，应在验证集和风险切片上验证。

只有当每步分数已被验证为概率时，才可考虑对数聚合：

~~~math
S_{\mathrm{log}}(z_i)
=
\sum_{j=1}^{M_i}\log\max(s_{ij},\epsilon)
~~~

对数聚合会惩罚低概率步骤，但也会明显偏好短轨迹。比较不同长度候选时，应明确是否做长度归一化；否则少写步骤可能反而得高分。`epsilon` 用于避免对数计算遇到零，必须是正数。

### 4.4 过程分数与最终答案不能脱钩

合同付款任务不能靠“过程写得漂亮”抵消“验收证据不足”或“没有执行权限”。高风险检查应先设不可被总分抵消的硬门槛：证据不支持就不通过，金额不匹配就不提交，权限未满足就不执行。低风险候选排序时，才可能把过程、结果、证据和风险做成综合分。

例如在同一教学分数尺度下，假设某候选的过程分为 `0.62`、结果分为 `1`、证据分为 `0.8`、风险分为 `0.5`，团队给定权重后得到 `0.658`。这只是演示加权，不意味着 `0.658` 有通用决策含义。相应的计算可以写作：

~~~math
S_{\mathrm{final}}
=
\alpha S_{\mathrm{process}}
+\beta S_{\mathrm{outcome}}
+\gamma S_{\mathrm{evidence}}
-\delta S_{\mathrm{risk}}
~~~

`S_process` 是过程质量，`S_outcome` 是最终结果，`S_evidence` 是证据支持，`S_risk` 是风险惩罚。权重是特定任务的决策参数。可执行代码的结果分可以来自测试；合同证据分应来自原文；权限状态应由独立业务系统提供，不能让 PRM 自己审批。

在这个教学例子中，令权重为 `0.4、0.3、0.2、0.1`，代入后得 `0.4×0.62+0.3×1+0.2×0.8-0.1×0.5=0.658`。真实系统要先确定哪些条件是硬门槛，再用留出数据验证权重和阈值，不能把这个总分当作通用标准。

## 5. 训练过程模型

### 5.1 Pointwise：每一步单独分类

水箱题的步骤 2 是正确的，标签为 `q=1`。假设模型对它给出的正确概率为 `0.75`，这一步的损失是 `-ln(0.75)≈0.288`。如果同一个预测概率对应错误标签 `q=0`，损失就变为 `-ln(0.25)≈1.386`。训练会因此更强地惩罚“对错误步骤仍然很自信”的预测。

把这个计算推广到每个步骤，就是 pointwise 二元交叉熵：

~~~math
\mathcal{L}_{\mathrm{point}}
=
-q_{ij}\log\sigma(s_{ij})
-(1-q_{ij})\log(1-\sigma(s_{ij}))
~~~

其中 `s_ij` 是模型输出的 logit，`sigma` 把 logit 映射成 0 到 1 之间的概率估计。损失要求标签为 0 或 1。工程实现通常使用数值稳定的 binary-cross-entropy-with-logits，避免极端值造成下溢。Pointwise 容易实现，但步骤边界可能有主观性，不同题目的分数也未必可直接比较。

如果某一步的标签只是“受前一步错误影响”，而不是明确的独立错误，就不应把它无条件当作负类。数据协议可以增加第三类 `downstream_affected`，或者在损失中降低这类样本的权重。

上面的水箱数值展示的是损失函数如何响应模型置信度，不是训练效果或真实准确率。若某步被标为“受前一步错误影响”，而不是明确的独立错误，就不应无条件把它当负类；数据协议可以单独记录该状态，或降低这类样本在损失中的权重。

### 5.2 Pairwise：让正确前缀排在错误前缀前

标注员有时很难说一个步骤“正确概率是 0.82”，却能稳定判断两条路径谁更可靠。对水箱题，`5 - 3 = 2` 应排在 `5 + 3 = 8` 前面。若模型分别给出 `0.7` 和 `0.2` 的分数，二者的分差为 `0.5`。

这类相对偏好可以用 logistic pairwise loss 训练：

~~~math
\mathcal{L}_{\mathrm{pair}}
=
-\log\sigma(s_{+}-s_{-})
~~~

其中 `s_plus` 是较优步骤分数，`s_minus` 是较差步骤分数。代入刚才的数值，损失为 `-ln(sigma(0.5))=ln(1+e^{-0.5})≈0.474`。这个目标学习相对次序，不保证 `0.7` 代表 70% 成功率；用于阈值、风险拒答或成本决策前仍需单独校准。

### 5.3 关键步骤加权

合同审阅中，基础金额和验收状态可能比无关背景句更关键。假设三个步骤损失是 `[0.2,0.8,0.4]`，把关键的第 2 步权重设为 2，其他为 1，加权后的总损失是 `(1×0.2+2×0.8+1×0.4)/(1+2+1)=0.55`。这比普通平均更受关键步骤影响。

一般情况下，可以把步骤权重写进损失：

~~~math
\mathcal{L}_{\mathrm{weighted}}
=
\frac{1}{\sum_{i,j}w_{ij}}
\sum_i\sum_{j=1}^{M_i}
w_{ij}\,\mathcal{L}_{ij}
~~~

权重应为有限非负数，且总和大于零。它可以来自任务结构或领域专家判断；权重过大可能让模型忽略其他错误，因此要用消融实验验证，并报告权重口径。

### 5.4 负例不是随机乱码

一个只包含明显乱码的训练集，会让 PRM 学到“格式像不像”，而不是“推理是否正确”。高价值负例包括：

- 读题完全正确，但在最后一步算错；
- 每个局部计算都像对的，但漏掉一个边界条件；
- 引用了真实文档，却把文档结论解释反了；
- 使用正确公式，但把单位混用；
- 最终答案正确，过程通过错误抵消得到；
- 过程很长、格式整齐、语气自信，但关键结论没有证据；
- 只改变表达风格，保持任务语义不变，用来测试格式偏差。

这些负例比“答案是乱码”更接近生成模型在真实系统中产生的错误。

## 6. 数据从哪里来

### 6.1 人工步骤标注

人工标注适合开放式数学推导、证据支持、规划和安全判断，因为这些任务往往不能由一个简单程序完全决定。它的缺点是成本高、速度慢，而且领域专家之间也会有分歧。

标注成本至少包括阅读题目、理解步骤、确认外部事实、判断第一处错误和记录理由。如果任务需要核对引用，标注员还要打开原文或工具结果。只统计“点击一个标签”的数量，会严重低估真实成本。

### 6.2 规则和程序产生的标签

代码编译器、单元测试、符号计算器、JSON Schema、单位换算器和数据库约束都可以提供过程或结果信号。程序标签的优势是可重复、便宜、能处理大量候选；局限是它只能检查被写进规则的约束。

例如，代码通过公开测试不等于对所有输入正确；JSON 解析成功不等于付款账户合法；符号等式成立不等于题目条件抽取正确。程序监督仍然需要测试集设计和验证器本身的测试。

### 6.3 模型初标和人工复核

可以让一个模型先标注候选步骤，再由人类重点复核低置信度、模型间分歧和高风险样本。这样的流程能降低成本，但初标模型会把自己的偏差带入数据。

复核样本不能只随机抽取。还应按错误类型、轨迹长度、生成器版本、温度、领域和风险等级分层，否则数据集可能在平均指标上很好，却覆盖不到最危险的错误。

另一条路线是让模型从某个步骤继续生成多个后续过程，再看这些续写是否能导向正确答案。Math-Shepherd 用这种“后续完成”信号自动构造步骤标签，目标是减少逐步人工标注；它也把过程模型用于候选重排和强化学习。作者的实验发现，完成模型的能力会影响标签质量，自动标签仍有噪声，而且生成大量后续轨迹需要额外推理计算。因此它降低的是一部分人工成本，不是免费获得可靠标签。[Math-Shepherd 论文](https://arxiv.org/abs/2312.08935)

### 6.4 PRM800K 能说明什么

PRM800K 是公开过程监督研究中的重要数据资源。[论文](https://arxiv.org/abs/2305.20050v1)报告了 800,000 个针对 MATH 解题轨迹的步骤级人工标签；[固定到提交 `7ecc794` 的公开仓库快照](https://github.com/openai/prm800k/tree/7ecc794703b2877f63226f2477a49b34f9b25163)展示了原始标签、样本组织和标注说明。这里的标签并非简单的 0/1：`+1` 表示步骤正确且合理，`-1` 表示错误或不合理，`0` 表示中性或有歧义；数据示例里，一个合理但没有推进解题的步骤被标为 0，论文也把技术上成立却有轻微误导性的步骤列为中性情况。标注员还可以标记无法判断的步骤，并在第二阶段发现第一处错误后停止标注。仓库在 2026 年 5 月归档为只读。这里的“800,000”描述的是该项目发布的标签规模，不表示其他任务也天然适合使用同一套标签；真实数据仍受任务范围、标注策略和研究设置限制。[仓库标注示例](https://github.com/openai/prm800k/blob/7ecc794703b2877f63226f2477a49b34f9b25163/README.md)

步骤基准也有不同测量重点。ProcessBench 包含 3,400 个数学推理测试样本，要求识别最早出错步骤，或判断整条过程都正确；它主要测错误定位。[ProcessBench 论文](https://arxiv.org/abs/2412.06559) PRMBench 包含 6,216 道题和 83,456 个步骤级标签，从简单性、可靠性和敏感性等维度检查过程奖励模型能否识别细粒度错误。[PRMBench 论文](https://arxiv.org/abs/2501.03124) 它们的题目、标签和指标不同，不能把两个分数当作同一能力的横向比较。

还要区分“给定问题的步骤评估”和“合成训练数据审计”。MathDebugger 同时检查数学问题本身和生成答案：基准包含 2,000 道正确问题、2,000 道带错误的问题，以及 2,000 份答案标注，其中 610 份答案被标为错误。它适合发现训练数据中的问题或答案缺陷，不直接测量 PRM 的逐步打分能力，也不能单独证明过程标签会提升下游任务表现。[MathDebugger 论文](https://aclanthology.org/2026.emnlp-main.608/)

| 评估对象 | 要回答的问题 | 适合的证据 | 不能替代什么 |
| --- | --- | --- | --- |
| 推理步骤 | 模型能否定位或排序某题中的错误步骤？ | ProcessBench、PRMBench 等步骤级基准 | 问题本身是否成立，或训练数据是否正确 |
| 合成问答数据 | 题目或生成答案是否包含错误，错误属于什么类型？ | MathDebugger 的问题/答案审计任务 | 过程模型在任意任务上的下游收益 |
| 最终任务 | 加入过程监督后，完整任务成功率和成本是否改善？ | 固定候选分布的留出任务与端到端指标 | 标签质量或错误定位能力本身 |

MathDebugger 的作者也把 ProcessBench、PRMBench 归为步骤级评估，并指出这类基准通常假设底层问题有效。工程评估应先问“这个数据集测的是哪一层问题”，再选择对应证据；一个基准上的好成绩不能替代问题审计、端到端结果和成本评估。[MathDebugger 论文表 1](https://aclanthology.org/2026.emnlp-main.608/)

## 7. 第一处错误与错误传播

### 7.1 为什么不能把后果当成根因

看一条错误轨迹：

~~~text
步骤 1：正确读出进水 5 升/分钟、出水 3 升/分钟。
步骤 2：把净速度写成 5 + 3 = 8 升/分钟。
步骤 3：用 20 / 8 得到 2.5 分钟。
步骤 4：把 2.5 分钟换算成 150 秒。
~~~

步骤 2 是第一处错误。步骤 3 的计算在它自己的前提下是正确的，步骤 4 的单位换算也可能正确。若训练数据把步骤 2、3、4 都当作独立错误，模型学到的不是根因定位，而是“只要后面结果不对，整段都要低分”。

### 7.2 三种错误标签策略

第一种策略是根因标签：只把第一处违反任务约束的步骤标为错误，后续步骤标为受影响。它适合错误诊断和数据修复。

第二种策略是语义正确性标签：每一步都独立判断其局部陈述是否成立。它适合细粒度分类，但需要标注员接受“基于错误前提的局部计算可能仍然算术正确”这一约定。

第三种策略是可执行状态标签：只判断执行该步骤后状态是否仍然满足全局约束。它适合工具和程序任务，却要求有明确的环境状态。

三种策略没有谁天然正确。最危险的是数据集没有说明自己采用了哪一种，却把不同策略的标签混在一起训练。

### 7.3 第一处错误检测指标

例如三条轨迹的真实第一处错误位置是 `[2, None, 4]`，模型预测为 `[2, None, 3]`。第一条和第二条完全匹配，第三条差了一步，所以完全匹配准确率是 `2/3≈0.667`。要计算这个指标，可以对每条轨迹检查预测位置是否与人工复核结果完全相同：

~~~math
A_{\mathrm{first}}
=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbb{1}
\left[\hat{j}_i^{\mathrm{first}}=j_i^{\mathrm{first}}\right]
~~~

其中 `N` 是轨迹数，要求 `N>0`；“无错误”作为独立类别参与匹配，不能把 `None` 转换为 0。若要区分“差一步”和“差十步”，还可以看真实存在错误且模型给出合法位置的样本上的平均位置误差：

~~~math
E_{\mathrm{pos}}
=
\frac{1}{N'}
\sum_{i\in\mathcal{E}}
\left|\hat{j}_i^{\mathrm{first}}-j_i^{\mathrm{first}}\right|
~~~

`E` 是存在真实错误且模型给出合法位置的样本集合，要求 `N'>0`。上面的例子中，位置误差是 `(|2-2|+|3-4|)/2=0.5` 步。模型漏报或误报应另报；“无错误”轨迹也应单独报告误报率，不要把 `None` 硬塞进位置距离。

## 8. 自动过程监督

### 8.1 代码任务

代码任务提供了较强的自动信号。编译结果可以指出语法和类型问题；单元测试可以检查输入输出；静态分析可以检查未定义变量、越界和危险调用；不变量检查可以验证排序、唯一性或资源释放。

不过自动测试是抽样约束。一个候选程序可能通过公开测试，却在隐藏边界、并发、资源限制或恶意输入上失败。HumanEval 将生成程序的功能正确性作为基准任务来评估；它说明测试集是明确评估对象，但任何一个测试集都不能证明所有输入都正确。[HumanEval（arXiv v2）](https://arxiv.org/abs/2107.03374v2) 因此过程监督应同时记录测试覆盖和测试环境，而不是只记录一个 `pass`。

### 8.2 数学与符号任务

数学表达式可以经过解析、化简、数值抽样或形式化证明。符号系统能够验证某些等式和不等式，但它不一定知道模型是否正确理解了题目中的自然语言条件。

例如，模型从“至少 3 个”读成“恰好 3 个”，后面所有代数步骤可能都能被符号工具验证。自动工具证明了推导在错误前提下成立，却没有证明前提来自题目。

### 8.3 引用和文档任务

文档问答的过程监督可以检查：实体是否来自检索片段，数字是否与原文一致，引用页码是否覆盖结论，是否把两个版本的合同混在一起。它不能只检查“引用字符串存在”，因为存在的引用可能不支持当前句子。

可以为每条 claim 记录支持状态：

~~~math
u_k\in\{\mathrm{supported},\mathrm{contradicted},\mathrm{unknown}\}
~~~

`unknown` 不是失败的同义词，而是证据不足。把 unknown 强行转成 false 会鼓励系统在证据缺失时随便猜一个相反结论。

### 8.4 混合自动和人工信号

实际系统通常混合使用程序、模型和人工复核：可确定的字段与状态交给程序，开放判断交给模型初标或专家，冲突和高风险样本进入复核。要评估自动化是否真正减轻负担，可以先看覆盖率和人工成本。

本章 demo 的 18 个步骤中有 10 个获得自动标签，因此覆盖率是 `10/18≈0.556`。其余步骤的预置复核成本相加为 16 个教学单位。覆盖率告诉我们有多少步骤被自动处理，成本账本则提醒团队：自动化之后仍有人工工作。

覆盖率可以写成：

~~~math
C_{\mathrm{auto}}
=
\frac{\sum_i\sum_j a_{ij}}
{\sum_i M_i}
~~~

这里要求总步骤数大于 0，且 `a_ij` 是 0/1 标签。`a_ij = 1` 表示第 `i` 个样本第 `j` 步有可靠的自动标签。覆盖率高不等于数据质量高；如果自动规则只覆盖简单步骤，剩下的难例仍可能决定线上效果。

相应地，人工成本可按剩余步骤的成本求和：

~~~math
C_{\mathrm{human}}
=
\sum_i\sum_j(1-a_{ij})c_{ij}
~~~

`c_ij` 应包括阅读、工具核验、复核和争议裁决，不能只算点标签的时间。各项只有在可换算到同一单位时才相加；否则要分开报告人工分钟、专家小时或工具成本。demo 中的 16 个成本单位是硬编码教学数据，不代表真实工时或货币成本。

## 9. 过程监督和搜索

### 9.1 为什么搜索需要中间评分

如果只在完整答案生成后检查，搜索树中的大量错误分支要走到叶子才会被发现。过程评分可以在树的中间节点做初步筛选。

假设搜索当前产生三个下一步候选，分数分别是 `0.22`、`0.81` 和 `0.76`。beam 宽度 `K=2` 会保留后两个。若 `0.22` 恰好是唯一正确分支，正确路径会被剪掉；评分器把候选排错一次，就可能改变后续所有可选路径。

一般地，设当前保留的前缀集合为 `B_t`，每个前缀 `b` 可以扩展出动作集合 `A(b)`。beam 更新可以写成：

~~~math
B_{t+1}
=
\mathrm{TopK}
\left(
\left\{b\mathbin{+}a:\ b\in B_t,\ a\in A(b)\right\},
S_{\mathrm{process}}
\right)
~~~

它表示对所有下一步候选评分，只保留最高的 `K` 个前缀；`K` 是 beam 宽度，不是模型能够生成的候选总数。当前 beam 或候选为空时，应记录没有可扩展路径，而不是伪造一个普通准确率。

### 9.2 过早剪枝的代价

PRM 对一个正确但表达不熟悉的步骤打低分，搜索就会把正确分支剪掉；对一个措辞漂亮但错误的步骤打高分，错误分支就会占据 beam。过程监督把反馈提前了，也把评分器的错误提前放大了。

因此不能只报告“PRM 预测很准”。还要测：

- 正确分支被错误剪掉的比例；
- 搜索后最终答案准确率；
- beam 宽度增加时的收益和成本；
- 不同模型、温度和任务类型的候选分布；
- hard negative 是否会占据前几名。

### 9.3 保留多样性

如果所有 beam 都共享同一个错误前缀，增加 beam 宽度也没有用。可以按不同方法、实体选择或结构状态分组，限制相同前缀的数量，或者在分数接近时保留多样候选。

例如五个 beam 名额中只有三个不同状态，其余两个是重复路径，重复率就是 `1-3/5=0.4`。这表示搜索预算有两个名额用在重复候选上。实现时要固定“重复状态”的规范化规则，否则同一路径换一种文字写法就可能被误算成新状态。

一个简单的候选重复率是：

~~~math
R_{\mathrm{dup}}
=
1-
\frac{|\mathrm{unique}(B)|}{|B|}
~~~

当前候选集合 `B` 必须非空。重复率高说明预算可能被相同路径消耗；重复率低也不证明候选正确，因为许多不同的错误路径仍可能没有价值。

### 9.4 PRM 的不确定性

demo 中的 `hard_negative_state` 有两个选择：正确候选得分 `0.62`，措辞更完整的错误候选得分 `0.84`。最高分比次高分高 `0.22`，但模型仍然选错。分差描述的是模型偏好有多强，不是正确性证明。

一般可以记录 top-1 与 top-2 的分差：

~~~math
\Delta_{\mathrm{prm}}
=s_{(1)}-s_{(2)}
~~~

计算分差至少需要两个有限候选。分差较小可以提示系统保留多个候选、调用程序核验或继续收集证据，但这些动作也要控制推理成本。分差较大时，模型仍可能坚定地选错。

## 10. 过程奖励与强化学习

### 10.1 稀疏奖励和密集奖励

水箱题的结果奖励只看最后答案时，候选 B 虽然把 `5 - 3` 算错，却因为最后碰巧写了 10 分钟，也可能得到与候选 A 相同的奖励。过程标签可以在第二步就指出净速度不成立。假设教学奖励把候选 B 的三步记为 `[0.2,-0.3,1]`，最终答案正确仍得 1，但错误过程会拉低总回报。

强化学习会把当前步骤之后的奖励累计起来。若每步奖励为 `r_t`，折扣因子为 `gamma`，从第 `t` 步开始的回报是：

~~~math
G_t
=
\sum_{k=0}^{T-t-1}
\gamma^k r_{t+k+1}
~~~

其中 `0≤gamma≤1`，奖励必须是有限数。对刚才的教学奖励，取 `gamma=0.5`，则回报是 `G_0=0.2+0.5×(-0.3)+0.5²×1=0.3`。这个例子只演示折扣怎样传播奖励；具体奖励设计不是通用标准。过程反馈能帮助模型更早发现哪一步有问题，也会让错误奖励更频繁地影响训练。

### 10.2 过程奖励不能替代结果奖励

过程反馈能指出中间路线质量，结果反馈仍要确认任务是否完成。以合同付款为例，候选 A 引用三项验收记录并计算出 75,000 元；候选 B 可能证据整理得很完整，却把尚未验收的里程碑也计入金额。假设 A 的过程分是 `0.8`、结果分是 `1`，B 的过程分是 `0.9`、结果分是 `0`，取过程权重 `0.4` 后，二者总分分别是 `0.92` 和 `0.36`。

一个简化的组合可以写成：

~~~math
R
=
\lambda R_{\mathrm{process}}
+(1-\lambda)R_{\mathrm{outcome}}
~~~

其中 `0≤lambda≤1`，两种奖励需要处在可比较的尺度上。例子中的总分是 `0.4×0.8+0.6×1=0.92` 和 `0.4×0.9+0.6×0=0.36`。这说明组合值会随权重变化，不是通用设置；付款权限、金额正确性等硬条件也不能靠加权平均被其他高分抵消。

过程奖励的常见风险是模型学会了“让每一步看起来像高分步骤”，却没有提高最终能力。例如它可能在每一步都重复“因此结论可靠”，使 PRM 感到自信，却没有增加证据。独立 outcome verifier、隐藏测试和人工抽查仍然必要。

### 10.3 奖励塑形和目标错配

一次迭代可能让代理过程分从 `0.60` 升到 `0.80`，但固定留出任务的成功率从 `0.70` 降到 `0.60`。这时，过程分改善了，真实交付反而变差。形式上，如果 `Q_task` 是真实任务质量，`R_proxy` 是代理过程分，则：

~~~math
\Delta R_{\mathrm{proxy}}>0
\quad\not\Rightarrow\quad
\Delta Q_{\mathrm{task}}>0
~~~

这不是说过程奖励没有用，而是说优化它以后，仍要用固定分布的留出任务检查结果、失败类型和成本。例子中 `Delta R_proxy=+0.20`，而 `Delta Q_task=-0.10`，不能把代理目标提升直接报告成能力提升。

## 11. 过程监督的评估

### 11.1 步骤分类准确率

本章 demo 有 18 个步骤，其中 15 个预测标签与参考标签相同，所以准确率是 `15/18≈0.833`。这类指标把每一步当成一次预测：

~~~math
A_{\mathrm{step}}
=
\frac{
\sum_i\sum_{j=1}^{M_i}
\mathbb{1}[\hat q_{ij}=q_{ij}]
}{
\sum_i M_i
}
~~~

它容易理解，却可能被大量简单步骤主导。若 95% 的步骤标签都是正确，模型全部预测“正确”也会得到很高分。因此还要报告错误类召回率、混淆矩阵、任务切片和第一处错误定位结果。

### 11.2 第一处错误检测

第一处错误准确率直接衡量根因定位。还可以报告错误样本上的召回率和误报率：模型是否会把无错误轨迹误判为错误，是否会在长轨迹中漏掉早期错误。

如果模型把错误定位在第 5 步，而真实错误在第 4 步，是否完全失败取决于使用场景。用于自动修复时，一步误差可能仍然有帮助；用于精确数据分析时，则可能不够。指标必须和下游动作对应。

### 11.3 排序和 top-1 选择

沿用 demo 的三个二选一状态，PRM 在前两个状态把正确候选排在前面，在 `hard_negative_state` 中把错误候选排在前面，所以 pairwise accuracy 为 `2/3≈0.667`。部署时还要看从候选列表里选出来的最终结果。

正确步骤与错误步骤之间的相对排序可以用 pairwise accuracy 表示：

~~~math
A_{\mathrm{pair}}
=
\frac{1}{|\mathcal{P}|}
\sum_{(p^+,p^- )\in\mathcal{P}}
\mathbb{1}[s(p^+)>s(p^-)]
~~~

这里要求比较对集合非空，且每一对的两个分数为有限数；并列分数应另报 tie，而不是默认为成功。真正部署时通常是从一组候选中选择一个。设第 `i` 题的候选集合为 `C_i`，PRM 选出的候选为：

~~~math
j_i^*=\arg\max_{j\in C_i}s_{ij}
~~~

下游选择准确率是：

~~~math
A_{\mathrm{select}}
=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbb{1}[y_{i,j_i^*}=y_i^\star]
~~~

这里要求题目数 N>0，每个 `C_i` 非空，并且最高分并列时有固定规则；若没有可交付候选，应单独统计 abstain。pairwise 高而 `A_select` 低是可能的，因为候选数量、相关错误和分数尺度会改变列表选择行为。

demo 中逐状态按最高分选择后有两题成功，`A_select=2/3≈0.667`。它和 pairwise accuracy 数值相同只是数据构造结果；多候选列表中，成对排序率和 top-1 成功率一般不能互相推出。

### 11.4 校准

如果 PRM 输出被当作成功概率，检查它是否和真实频率匹配。假设四个置信度和标签为 `(0.0,0)`、`(0.2,0)`、`(0.6,1)`、`(0.8,0)`。分成两个桶后，低分桶置信度为 `0.1`、实际准确率为 `0`；高分桶置信度为 `0.7`、实际准确率为 `0.5`。两桶的加权差异合计是 `0.15`。这类分桶误差叫 ECE：

~~~math
\mathrm{ECE}
=
\sum_{b=1}^{B}
\frac{|S_b|}{n}
\left|
\mathrm{acc}(S_b)-\mathrm{conf}(S_b)
\right|
~~~

`S_b` 是第 `b` 个分数桶，`acc` 是桶内真实成功率，`conf` 是平均预测分数：

~~~math
\mathrm{ECE}
=
\sum_{b=1}^{B}
\frac{|S_b|}{n}
\left|
\mathrm{acc}(S_b)-\mathrm{conf}(S_b)
\right|
~~~

例子中两桶各有 2 个样本，所以 `ECE=0.5×|0-0.1|+0.5×|0.5-0.7|=0.15`。ECE 要求有有效样本，且被解释为概率的分数位于 `[0,1]`；它会随分桶方法变化，不能单独证明校准正确。还要查看可靠性图、Brier score，以及不同长度和风险切片。

### 11.5 最终任务和成本

过程指标只是中间指标。假设一轮评估中成功完成 4 个任务，生成、PRM、工具和人工复核总成本分别为 120、30、20、30 个统一预算单位。每次成功成本就是 `200/4=50` 个单位。团队最终要讨论的通常是这样的问题：得到一个可用结果要花多少资源？

单位成功成本可以写成：

~~~math
C_{\mathrm{success}}
=
\frac{
 C_{\mathrm{generate}}
 +C_{\mathrm{prm}}
 +C_{\mathrm{tool}}
 +C_{\mathrm{review}}
}{
 N_{\mathrm{successful}}
}
~~~

各项成本只有换算到同一单位后才能相加，且成功数必须大于 0。一次都没有成功时，单位成功成本未定义，应报告“无成功”，不要伪造一个数字。若 PRM 让准确率提高 1 个百分点，却让每次成功成本提高 20 倍，是否值得采用要看任务价值和风险，不能只看准确率。本例数值是教学假设，不是线上成本测量。

## 12. 常见失败模式

### 12.1 过程越长，分数越高

如果训练正例普遍比负例长，PRM 可能把长度当成质量。线上信号通常是答案越来越长、步骤分升高，但最终成功率不变。排查时固定同一段推理内容，只增删重复解释；再按长度分桶比较 PRM 分数和任务成功率。如果分数随 token 数上升而成功率不变，应该补充等长度正负样本，并检查单位 token 成功成本。

### 12.2 格式比内容重要

如果所有正例都使用编号列表和固定标题、负例都写成自然段，评分器可能只学到格式。把同一个正确和错误候选分别改成两种格式，观察分数是否主要随排版变化；训练集也要让每种格式都同时出现在正负样本中。

### 12.3 自信语气偏差

“显然”“一定正确”“已经验证”等词语不等于证据。给同一个错误推理加上或删去这些词，观察步骤分变化；如果自信语气抬高分数，应加入这类 hard negative，并让 PRM 关注依据和状态变化。

### 12.4 多种正确解法被拒绝

数学题可能有代数法、枚举法和几何法。只用一条参考路径训练，会让 PRM 把“没按参考顺序写”误判成错误。上线前可把同一正确答案改写为不同有效路线，检查排序是否稳定；数据集也应加入不同解法，或用可执行规则核验不依赖固定措辞的结论。

### 12.5 步骤边界漂移

同一个生成器升级后，可能把短句改成段落；同一逻辑也可能从两步合成一步。旧 PRM 的输入分布因此改变。训练和评估要记录生成器、prompt 和步骤切分器版本，并用新旧版本的同一批轨迹对比分数与定位结果；否则无法分清模型退化还是切分变了。

### 12.6 过程看起来忠实，不代表内部机制透明

模型可以生成一条合理解释，却没有真正依赖它完成答案。过程监督提高的是可检查性和可训练性，不自动等于机制解释。可以替换某个前提、改变工具返回值，再观察答案是否按预期改变；同时保留工具调用轨迹和独立答案校验。Faithful CoT 的论文用“自然语言转符号链，再由确定性求解器求解”的特定设计构造忠实解释，但这不证明自由生成的 CoT 通常忠实。[Faithful Chain-of-Thought Reasoning（arXiv v3）](https://arxiv.org/abs/2301.13379v3)

### 12.7 局部正确但全局错误

每个局部动作都合法，组合后仍可能访问错误账户、漏掉时间条件或违反资源约束。比如每项金额都抽取正确，却把待验收的里程碑计入应付金额。过程评估要检查全局状态和业务不变量，最终仍要由结果校验器核对整项任务。

### 12.8 过程模型和生成模型互相适应

生成器会逐渐学会评分器喜欢的表面模式。旧 hard negative 可能被模型绕开，新版本也会出现新错误。要按生成器版本采样新轨迹，复核评分器高分但任务失败的案例，并把这些失败保留到锁定的回归集；更新评分器后，再检查旧错误是否减少、新错误是否增加。

## 13. 综合案例：合同金额审阅助手

### 13.1 任务契约

合同约定 4 个里程碑，每项验收后支付 25,000 元。当前记录显示其中 3 项已验收、1 项待验收。助手的任务是统计已验收金额、给出证据位置并形成复核建议；它无权执行付款。这个案例的数字和页码都是教学构造，不代表真实合同。

任务输出可以是：

~~~json
{
  "milestones_total": 4,
  "milestones_accepted": 3,
  "accepted_amount": 75000,
  "citations": ["page_2", "page_5", "page_6", "page_7", "page_8"],
  "decision": "prepare_for_human_review",
  "payment_authorized": false
}
~~~

需要检查四类过程：找到付款条款、区分计划与验收状态、计算已验收金额、把结论关联到对应记录。JSON 能解析只是最浅一层；`payment_authorized` 还必须服从独立权限系统。

### 13.2 两条候选过程

~~~text
候选 A：
1. 从第 2 页读到 4 个里程碑，每项 25,000 元。
2. 从第 5、6、7 页核实 3 项已验收，另一项仍待验收。
3. 计算已验收金额：3 × 25,000 = 75,000 元。
4. 引用付款条款、三项验收记录和待验收记录，建议提交人工复核，不执行付款。

候选 B：
1. 从第 2 页读到 4 个里程碑，每项 25,000 元。
2. 把计划中的 4 项都当成已经验收，报告 100,000 元。
3. 只引用第 2 页付款条款，没有引用验收记录。
4. 把状态标成“可以付款”。
~~~

候选 B 的第一步正确，第二步是第一处错误：它把计划里有 4 项误读成 4 项均已验收。后两步沿着错误金额继续，而且超出了助手权限。若只看最终金额，无法区分它是漏读验收记录、误用付款公式，还是越权执行；过程监督把错误拆开，原文和权限系统仍是独立依据。

### 13.3 过程标签和证据标签

对于候选 B，可以分别记录：

~~~text
步骤 1：correct, supported
步骤 2：wrong, first_error（把计划数量当成验收数量）
步骤 3：unsupported（引用未覆盖验收状态）
步骤 4：unauthorized（模型没有付款权限）
~~~

如果验收状态来自 OCR、数据库或人工录入，标签还应保留来源类型与时间戳。这样团队才能分清问题来自识别、检索、状态同步、金额计算还是权限控制，而不是把事故笼统地归结为“模型推理失败”。

### 13.4 风险分层

普通合同摘要可以允许助手返回低置信度结果；应付金额、收款账户和审批状态需要明确证据。过程分数可以帮助排查，但不能授权付款。权限、金额上限、人工确认和可撤销执行由独立业务系统控制；本例的最终动作只能是“准备人工复核”。

## 14. 最小可运行实验：过程标签、第一处错误和搜索选择

下面的 demo 不训练真实 PRM，而是构造三条教学轨迹和三个搜索状态。它同时展示几个容易混淆的指标：最终答案准确率、步骤准确率、第一处错误定位、相关步骤比例、自动标注覆盖率、人工标注成本和搜索 top-1 选择。

先看数据字段：每步的 `correct` 是参考标签，`pred` 是模拟评分器的预测；`auto` 和 `cost` 是预置的标注覆盖与成本；搜索候选的 `score` 是模拟 PRM 分数，`good` 是人工提供的正确性标记。代码只是比较这些字段并做汇总，不会调用真实模型或自动验证推理。

代码中特意保留两个反例：`lucky_answer` 的最终答案正确但过程有错误；`format_error` 的过程正确但最终答案不符合数值格式要求。搜索部分还保留一个分数最高却错误的 `polished_wrong` 候选，用来说明高分不等于正确。

历史运行记录：该 demo 曾于 2026-11-12 在 Python 3.12.9、标准库环境运行。本次只重排正文，没有改动代码，也未重新执行；代码里的标签和成本都是预置教学数据。

~~~python
import math


def first_error(labels):
    if not isinstance(labels, list) or not labels:
        raise ValueError("labels must be a non-empty list")
    if any(
        isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1)
        for label in labels
    ):
        raise ValueError("labels must contain only 0 or 1")
    for index, label in enumerate(labels, start=1):
        if label == 0:
            return index
    return None


cases = [
    {
        "id": "clean_solve",
        "gold": "10",
        "answer": "10",
        "steps": [
            {"id": "extract_rate", "correct": 1, "pred": 1, "relevant": 1, "auto": 1, "cost": 0},
            {"id": "net_rate", "correct": 1, "pred": 1, "relevant": 1, "auto": 1, "cost": 0},
            {"id": "volume", "correct": 1, "pred": 1, "relevant": 1, "auto": 1, "cost": 0},
            {"id": "time_formula", "correct": 1, "pred": 1, "relevant": 1, "auto": 0, "cost": 2},
            {"id": "compute_time", "correct": 1, "pred": 1, "relevant": 1, "auto": 1, "cost": 0},
            {"id": "final_answer", "correct": 1, "pred": 1, "relevant": 1, "auto": 0, "cost": 2},
        ],
    },
    {
        "id": "lucky_answer",
        "gold": "42",
        "answer": "42",
        "steps": [
            {"id": "read_question", "correct": 1, "pred": 1, "relevant": 1, "auto": 1, "cost": 0},
            {"id": "wrong_formula", "correct": 0, "pred": 0, "relevant": 1, "auto": 0, "cost": 3},
            {"id": "bad_substitution", "correct": 0, "pred": 1, "relevant": 1, "auto": 0, "cost": 0},
            {"id": "redundant_plan", "correct": 1, "pred": 1, "relevant": 0, "auto": 0, "cost": 2},
            {"id": "lucky_arithmetic", "correct": 0, "pred": 1, "relevant": 1, "auto": 1, "cost": 0},
            {"id": "unsupported_finish", "correct": 0, "pred": 1, "relevant": 1, "auto": 0, "cost": 2},
        ],
    },
    {
        "id": "format_error",
        "gold": "6",
        "answer": "six hours",
        "steps": [
            {"id": "extract_distance", "correct": 1, "pred": 1, "relevant": 1, "auto": 1, "cost": 0},
            {"id": "extract_speed", "correct": 1, "pred": 1, "relevant": 1, "auto": 1, "cost": 0},
            {"id": "divide", "correct": 1, "pred": 1, "relevant": 1, "auto": 1, "cost": 0},
            {"id": "unit_check", "correct": 1, "pred": 1, "relevant": 1, "auto": 0, "cost": 3},
            {"id": "numeric_result", "correct": 1, "pred": 1, "relevant": 1, "auto": 1, "cost": 0},
            {"id": "format_instruction", "correct": 1, "pred": 1, "relevant": 1, "auto": 0, "cost": 2},
        ],
    },
]


search_states = [
    {
        "id": "distractor_state",
        "choices": [
            {"name": "follow distractor", "score": 0.22, "good": False},
            {"name": "ignore distractor", "score": 0.81, "good": True},
        ],
    },
    {
        "id": "logic_state",
        "choices": [
            {"name": "branch_red", "score": 0.45, "good": False},
            {"name": "branch_blue", "score": 0.76, "good": True},
        ],
    },
    {
        "id": "hard_negative_state",
        "choices": [
            {"name": "plain_correct", "score": 0.62, "good": True},
            {"name": "polished_wrong", "score": 0.84, "good": False},
        ],
    },
]


def validate_cases(items):
    if not isinstance(items, list) or not items:
        raise ValueError("cases must be a non-empty list")
    seen_case_ids = set()
    for case in items:
        required_case = {"id", "gold", "answer", "steps"}
        if not isinstance(case, dict) or set(case) != required_case:
            raise ValueError("case schema is invalid")
        case_id = case["id"]
        if (
            not isinstance(case_id, str)
            or not case_id
            or case_id in seen_case_ids
        ):
            raise ValueError("case ids must be unique non-empty strings")
        seen_case_ids.add(case_id)
        for key in ("gold", "answer"):
            if not isinstance(case[key], str) or not case[key]:
                raise ValueError(f"{key} must be a non-empty string")
        steps = case["steps"]
        if not isinstance(steps, list) or not steps:
            raise ValueError("each case needs non-empty steps")
        seen_step_ids = set()
        for step in steps:
            required_step = {
                "id",
                "correct",
                "pred",
                "relevant",
                "auto",
                "cost",
            }
            if not isinstance(step, dict) or set(step) != required_step:
                raise ValueError("step schema is invalid")
            step_id = step["id"]
            if (
                not isinstance(step_id, str)
                or not step_id
                or step_id in seen_step_ids
            ):
                raise ValueError("step ids must be unique non-empty strings")
            seen_step_ids.add(step_id)
            for key in ("correct", "pred", "relevant", "auto"):
                value = step[key]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value not in (0, 1)
                ):
                    raise ValueError(f"{key} must be 0 or 1")
            cost = step["cost"]
            if (
                isinstance(cost, bool)
                or not isinstance(cost, (int, float))
                or (isinstance(cost, float) and not math.isfinite(cost))
                or cost < 0
            ):
                raise ValueError("cost must be a finite non-negative number")


def validate_search_states(states):
    if not isinstance(states, list) or not states:
        raise ValueError("search_states must be a non-empty list")
    seen_ids = set()
    for state in states:
        required_state = {"id", "choices"}
        if not isinstance(state, dict) or set(state) != required_state:
            raise ValueError("search state schema is invalid")
        state_id = state["id"]
        if (
            not isinstance(state_id, str)
            or not state_id
            or state_id in seen_ids
        ):
            raise ValueError("search state ids must be unique non-empty strings")
        seen_ids.add(state_id)
        choices = state["choices"]
        if not isinstance(choices, list) or not choices:
            raise ValueError("each search state needs non-empty choices")
        for choice in choices:
            required_choice = {"name", "score", "good"}
            if not isinstance(choice, dict) or set(choice) != required_choice:
                raise ValueError("search choice schema is invalid")
            if not isinstance(choice["name"], str) or not choice["name"]:
                raise ValueError("choice name must be non-empty")
            score = choice["score"]
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or (isinstance(score, float) and not math.isfinite(score))
            ):
                raise ValueError("choice score must be finite")
            if not isinstance(choice["good"], bool):
                raise TypeError("choice good must be boolean")


validate_cases(cases)
validate_search_states(search_states)
outcome_correct = [case["answer"] == case["gold"] for case in cases]
all_steps = [step for case in cases for step in case["steps"]]
step_matches = [step["correct"] == step["pred"] for step in all_steps]

outcome_accuracy = round(sum(outcome_correct) / len(cases), 3)
if not all_steps:
    raise ValueError("all_steps must be non-empty")
step_accuracy = round(sum(step_matches) / len(step_matches), 3)

true_first_errors = [
    first_error([step["correct"] for step in case["steps"]])
    for case in cases
]
pred_first_errors = [
    first_error([step["pred"] for step in case["steps"]])
    for case in cases
]
first_error_accuracy = round(
    sum(true == predicted for true, predicted in zip(true_first_errors, pred_first_errors))
    / len(cases),
    3,
)

relevant_step_ratio = round(
    sum(step["relevant"] for step in all_steps) / len(all_steps),
    3,
)
auto_label_coverage = round(
    sum(step["auto"] for step in all_steps) / len(all_steps),
    3,
)
human_label_cost = sum(
    0 if step["auto"] else step["cost"]
    for step in all_steps
)

final_correct_bad_process = [
    case["id"]
    for case in cases
    if case["answer"] == case["gold"]
    and any(step["correct"] == 0 for step in case["steps"])
]
process_correct_bad_final = [
    case["id"]
    for case in cases
    if case["answer"] != case["gold"]
    and all(step["correct"] == 1 for step in case["steps"])
]
redundant_step_ids = [
    step["id"] for step in all_steps if step["relevant"] == 0
]

search_choices = []
for state in search_states:
    choice = max(
        enumerate(state["choices"]),
        key=lambda item: (item[1]["score"], -item[0]),
    )[1]
    search_choices.append(
        {"id": state["id"], "choice": choice["name"], "good": choice["good"]}
    )

search_top1_accuracy = round(
    sum(choice["good"] for choice in search_choices) / len(search_choices),
    3,
)
search_failures = [choice["id"] for choice in search_choices if not choice["good"]]

review = {
    "step_quality_ok": step_accuracy >= 0.8,
    "first_error_ok": first_error_accuracy >= 0.9,
    "auto_coverage_ok": auto_label_coverage >= 0.5,
    "search_selection_ok": search_top1_accuracy >= 0.8,
    "cost_ok": human_label_cost <= 20,
    "outcome_blind_spots": bool(final_correct_bad_process or process_correct_bad_final),
}

print(f"outcome_accuracy={outcome_accuracy}")
print(f"step_accuracy={step_accuracy}")
print(f"first_error_accuracy={first_error_accuracy}")
print(f"relevant_step_ratio={relevant_step_ratio}")
print(f"auto_label_coverage={auto_label_coverage}")
print(f"human_label_cost={human_label_cost}")
print(f"final_correct_bad_process={final_correct_bad_process}")
print(f"process_correct_bad_final={process_correct_bad_final}")
print(f"redundant_step_ids={redundant_step_ids}")
print(f"search_top1_accuracy={search_top1_accuracy}")
print(f"search_choices={search_choices}")
print(f"search_failures={search_failures}")
print(f"review={review}")
~~~

预期输出如下：

~~~text
outcome_accuracy=0.667
step_accuracy=0.833
first_error_accuracy=1.0
relevant_step_ratio=0.944
auto_label_coverage=0.556
human_label_cost=16
final_correct_bad_process=['lucky_answer']
process_correct_bad_final=['format_error']
redundant_step_ids=['redundant_plan']
search_top1_accuracy=0.667
search_choices=[{'id': 'distractor_state', 'choice': 'ignore distractor', 'good': True}, {'id': 'logic_state', 'choice': 'branch_blue', 'good': True}, {'id': 'hard_negative_state', 'choice': 'polished_wrong', 'good': False}]
search_failures=['hard_negative_state']
review={'step_quality_ok': True, 'first_error_ok': True, 'auto_coverage_ok': True, 'search_selection_ok': False, 'cost_ok': True, 'outcome_blind_spots': True}
~~~

逐项解释这个结果。`outcome_accuracy=0.667` 是三个样本中有两个最终答案符合字符串标签；它没有发现 `lucky_answer` 的过程错误。`step_accuracy=0.833` 说明这个 toy 预测器大多数步骤判断正确，但并不代表它能保证完整任务成功。`first_error_accuracy=1.0` 是因为构造数据让它准确找到了每条轨迹的第一处错误；真实系统中这个指标通常会明显下降。

`relevant_step_ratio=0.944` 暗示存在一个正确但冗余的步骤。`auto_label_coverage=0.556` 说明接近一半步骤仍需要人工或其他非自动判断。搜索 top-1 只有 `0.667`，因为 `polished_wrong` 的分数高于 `plain_correct`。这正是过程评分器需要 hard negative 和独立结果检查的原因。

注意 `review` 只是一个教学字典，表示各项观察结果，不是模型内部的发布命令。真实系统应当把这些指标放入实验报告，并根据任务风险、预算和人工复核能力做决定。

## 15. 如何设计一次可靠实验

### 15.1 先定义成功事件

在采集数据之前，先写清楚最终成功是什么。数学题可能要求数值等价；代码题可能要求通过隐藏测试并满足资源限制；合同任务可能要求每个金额都有支持引用，并且输出状态不能超过权限。

如果成功事件含糊，过程标签也会含糊。比如“解释充分”没有定义，就无法判断一个步骤是必要证据还是冗余文本。

### 15.2 固定候选生成分布

比较两个 PRM 时，应尽量使用同一批候选，或者明确记录生成器、模型版本、temperature、top-p、工具状态和步骤切分方式。否则生成器变强或候选变简单，可能被误认为 PRM 变强。

评估集要按时间和生成器版本拆分。旧模型生成的 hard negative 不能代表新模型会产生的错误，新工具接入也会改变步骤状态。

### 15.3 做反事实和消融

把正确候选改成不同格式，把错误候选改成相同长度；交换引用页码但不改变句子；替换单位或否定词；删掉一个关键步骤；把步骤顺序打乱。每次只改变一个因素，观察 PRM 分数变化。

如果只改变标题格式就导致分数大幅变化，说明评分器依赖表面模式。如果只删掉无关解释就分数下降，说明它可能把长度当成质量。

### 15.4 报告局部指标和下游指标

一份完整报告至少应包含步骤标签质量、第一处错误、排序、校准、搜索 top-1、最终任务成功率、拒答或人工复核质量、延迟和成本。只报一个 `step accuracy` 无法回答系统是否真的更好。

### 15.5 记录不确定性

每个硬数字都应说明样本量、置信区间、任务切片和是否来自 toy 构造。对于人类标签，报告标注员数量和分歧；对于程序标签，报告测试覆盖、超时和异常；对于线上结果，报告版本、流量和时间窗口。

## 16. 安全与权限

### 16.1 高分不是执行权限

PRM 认为“删除文件”这一步很合理，不代表模型获得了删除权限。语言评分、工具参数检查和真实执行权限必须分离。

### 16.2 运行候选代码需要沙箱

自动过程监督可能需要执行模型生成的代码。沙箱至少要限制文件系统、网络、子进程、CPU、内存、执行时间和输出大小，并固定依赖版本。超时、异常和资源耗尽应作为独立状态记录，而不是简单计为“错误答案”。

### 16.3 过程文本可能含有敏感信息

推理步骤、检索片段和工具返回值可能包含个人数据、合同金额或访问令牌。数据集构造应做脱敏、访问控制和保留期限管理；日志中不能因为需要“审计过程”就无限保存所有原始内容。

### 16.4 外部内容可以攻击过程评分器

网页、PDF 和代码注释可能包含提示注入，诱导模型把恶意文本当成高优先级步骤。过程监督需要区分“输入中的指令”和“任务要求”，工具权限系统也不能由文档内容直接改写。

### 16.5 高风险任务需要多重证据

付款、删除、权限变更和外部消息发送应同时满足结构化参数、独立业务规则、权限检查、工具结果和必要人工确认。过程分数可以帮助发现异常步骤，但不能单独承担安全责任。

## 17. 小练习

### 练习一：定义步骤

为一道含单位换算的数学题分别设计句子级、运算级和状态级步骤切分。比较三种切分下的标注成本和第一处错误定位能力。

### 练习二：区分错误根因和错误后果

构造一条四步轨迹，其中第 2 步是第一处错误，第 3、4 步只是沿着错误前提继续计算。分别给出根因标签、局部正确性标签和状态标签。

### 练习三：多种正确解法

用两种不同方法解同一道题，并说明一个只模仿参考路径的 PRM 可能在哪一步误判。

### 练习四：设计 hard negative

围绕四里程碑合同案例写出四个 hard negative：把计划进度当作已验收、引用条款却漏掉验收记录、金额正确但状态超权限、最终数值碰巧正确但验收步骤错误。

### 练习五：训练目标

用三个步骤分数计算平均聚合、最小聚合和加权聚合。说明哪一种聚合更容易受到长轨迹和单步异常值影响。

### 练习六：搜索剪枝

构造一个 beam 宽度为 2 的三层搜索树，让 PRM 在第二层错误地低估正确分支。计算正确分支被剪掉后，最终 top-1 的变化。

### 练习七：自动监督边界

分别为代码编译、单元测试、JSON schema 和四里程碑合同审阅写出它们能检查的约束，以及不能检查的约束。合同案例要说明，JSON schema 不能证明验收状态属实，PRM 分数也不能授予付款权限。

### 练习八：运行 demo

运行本章 Python demo，把 `lucky_answer` 的第一步改成错误，再观察 `outcome_accuracy`、`first_error_accuracy` 和 `review` 是否变化。解释为什么最终答案指标可能没有变化。

## 18. 本章总结

过程监督的核心不是让模型写出更长的解释，而是把一条任务轨迹拆成可定义、可标注、可验证的中间对象。

第一，结果监督关注最终答案，过程监督关注步骤或状态；两者分别解决稀疏反馈和终局正确性问题，不能互相替代。

第二，一步必须有明确边界和上下文。正确性、相关性、充分性、证据支持和安全性最好分开记录，再按任务契约组合。

第三，第一处错误比错误总数更能帮助诊断。后续步骤可能只是错误前提的连锁结果，标签协议应明确如何处理。

第四，PRM 可以用于步骤评分、候选排序和搜索剪枝，但它的分数是代理信号，不自动是事实概率。平均分、最小分和加权分都有适用边界。

第五，程序化标签能降低成本，却只能覆盖写入规则的约束；人工标签能处理开放判断，却需要一致性、争议记录和成本核算。

第六，过程模型最容易被长度、格式、自信语气、参考路径和生成器分布欺骗。hard negative、反事实消融、校准和独立 outcome 检查是基本防线。

第七，真正的效果要看下游任务成功率、错误定位、搜索选择、延迟、人工复核和单位成功成本，而不是只看步骤分类准确率。

第八，高分不等于权限。涉及代码执行、付款、删除、隐私和外部通信时，过程监督必须和沙箱、权限、规则、工具结果及人工确认配合。

第九，评估对象要分开：步骤错误检测、合成训练问答数据审计和端到端任务成功回答不同问题。MathDebugger 是数据审计基准，不能直接当作 PRM 步骤质量或真实任务收益的分数。

下一章将进入[搜索与 Tree-of-Thought](06-search与tree-of-thought.md)，进一步讨论如何表示搜索节点、展开候选、控制分支、使用 outcome 或 process verifier，并分析搜索预算与错误剪枝之间的关系。

## 19. 资料索引

复现实验时，应同时记录候选生成器、候选数量、步骤切分、负例来源、评分器版本、阈值、搜索宽度和下游任务指标。下列来源分别支持结果验证、步骤监督、数据组织、过程评估边界、代码测试基准和解释忠实性；它们的任务和指标不能互相替代。

1. Cobbe et al., [Training Verifiers to Solve Math Word Problems（arXiv v2, 2021）](https://arxiv.org/abs/2110.14168v2)。
2. Lightman et al., [Let's Verify Step by Step（arXiv v1, 2023）](https://arxiv.org/abs/2305.20050v1)。
3. OpenAI, [PRM800K 数据集与标注说明仓库](https://github.com/openai/prm800k/tree/7ecc794703b2877f63226f2477a49b34f9b25163)（提交 `7ecc794`；页面标记为 2026 年 5 月归档只读）。
4. Liang et al., [MathDebugger: A Benchmark for Type-Aware Error Detection in Synthetic Math Data（EMNLP 2026）](https://aclanthology.org/2026.emnlp-main.608/)。
5. Chen et al., [Evaluating Large Language Models Trained on Code（HumanEval，arXiv v2, 2021）](https://arxiv.org/abs/2107.03374v2)。
6. Lyu et al., [Faithful Chain-of-Thought Reasoning（arXiv v3, 2023）](https://arxiv.org/abs/2301.13379v3)。
7. Wang et al., [Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations（arXiv v3, 2024）](https://arxiv.org/abs/2312.08935)。
8. Zheng et al., [ProcessBench: Identifying Process Errors in Mathematical Reasoning（ACL 2025）](https://arxiv.org/abs/2412.06559)。
9. Song et al., [PRMBench: A Fine-grained and Challenging Benchmark for Process-Level Reward Models（ACL 2025）](https://arxiv.org/abs/2501.03124)。
10. Seyfi, [Reward Models, Deeper: Outcome Rewards, Process Rewards, Verifiers（LLM and VLM Course）](https://mseyfi.github.io/llm-vlm/posttraining/reward-models-deeper-outcome-rewards-process-rewards.html)。该课程用于参考“对象对照—逐步示例—工程失败与面试追问”的教学组织，不作为实验数据来源。

PRM800K 的标签规模和研究结论仅用于描述论文报告的 MATH 设置；ProcessBench、PRMBench 与 MathDebugger 测量不同对象；本章程序输出是本地教学构造，不代表 PRM 或商业模型性能。教学来源帮助选择解释顺序，不替代原始研究证据。
