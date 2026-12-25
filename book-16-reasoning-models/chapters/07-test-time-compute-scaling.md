# 第 7 章：推理时计算扩展：质量曲线、预算分配与自适应路由

同一个大模型面对不同请求，不必默认花一样多的计算。查询标准付款日期，一次准确检索也许就够；修复代码，需要提出补丁并运行测试；核对合同金额，还要找到当前版本、验收记录和权限状态。系统在推理阶段增加生成、验证、搜索或工具执行，这些额外工作统称为 test-time compute（推理时计算）。

工程问题是：下一份计算预算应该花在哪个请求、哪个步骤？多生成几个答案能不能提供新路线？验证器能不能识别正确答案？搜索和工具带来的质量改善，是否抵得上额外的延迟、GPU 占用和人工复核？如果继续计算已经没有新证据，系统怎样及时停止？

本章沿着“请求—策略—质量—成本—路由”这条线讲解。读者先学会分开看候选覆盖与最终选择，再用曲线和增量成本比较策略，最后把预算路由到值得继续的请求，并为失败和停止留下可复核记录。章节末尾的 Python 数据是教学构造，用来读懂这些指标之间的关系，不代表真实模型效果。

## 7.0 本章导读与资料边界

### 7.0.1 一个请求为什么不该只有一个预算

考虑下面四类请求：

~~~text
请求 A：查询一个稳定的事实，答案很短，几乎没有歧义。
请求 B：解一道中等难度的代数题，有明确的数值答案。
请求 C：修复一个代码 bug，可以运行测试，但可能需要多次修改。
请求 D：核对合同付款金额。合同有 4 个里程碑，每项 25,000 元；当前只有 3 项验收，金额证据还要和合同页码、版本对应。
~~~

如果四类请求都使用同一个“最大思考”预算，会浪费 A 的资源；如果都只用一次生成，C 和 D 的错误风险可能过高。更合理的系统会先用低成本策略得到初步信号，再决定是否继续计算。

但“继续计算”也不是单一旋钮。B 可能需要多条数学路径和结果验证，C 可能需要代码执行和回归测试，D 可能需要检索、引用核对和人工复核。总 token 相同，放在不同环节，质量和延迟可能完全不同。

### 7.0.2 资料与证据边界

几项研究说明，推理时计算的收益取决于任务和分配方式。Snell 等在其数学任务与模型设置中发现，策略效果随题目难度变化，并报告按题分配计算的策略比 Best-of-N 基线有更高的预算效率；论文的“超过 4 倍”结果只适用于其比较设置，不能外推到任意模型或业务流量。[论文版本](https://arxiv.org/abs/2408.03314v1)

`Large Language Monkeys` 在代码、形式证明等任务上研究重复采样。在 SWE-bench Lite 的特定实验中，DeepSeek-Coder-V2-Instruct 从每题 1 个样本增加到 250 个样本后，解决的问题比例从 15.9% 提高到 56%；这是依赖该模型、代码任务和测试 oracle 的候选覆盖结果。论文也发现，在缺少自动验证器的实验任务中，多数投票和 reward model 的选择效果会遇到瓶颈。因此“候选池里有正确答案”和“系统最终选对答案”必须分开测量。[论文 v3](https://arxiv.org/abs/2407.21787v3)

2026 年的分析工作按计算发生的位置区分单轨迹延长、完整候选生成后的终局聚合，以及对未完成前缀进行搜索；这些是描述推理结构的类别，实际系统可以组合使用。[Hariri 等，预印本 v2](https://arxiv.org/abs/2608.04001v2) 另一项预印本把逐题预算选择写成受平均计算约束的准确率优化，并在 MATH、GSM8K 和指定模型上评估 learned allocator；其结果是有限题集上的实验报告，不证明同一路由器可直接迁移到代码、合同或线上延迟目标。[Zhai 等，预印本 v1](https://arxiv.org/abs/2604.14853v1)

Hugging Face H4 的实践文章展示了怎样把采样、过程奖励模型（PRM）评分和 beam / 多样化树搜索接成实验流程：用 Llama 3.2 1B、8B PRM 和 MATH-500，在每题 1 到 256 次生成预算下比较策略，并运行 5 个随机种子观察波动。模型、数据、预算和结果都属于该次公开实验，不是生产系统的通用配置；它给出的工程检查点是固定模型、数据、PRM 与预算口径，再比较候选选择质量和多样性。[H4 实验说明](https://huggingface.co/spaces/HuggingFaceH4/blogpost-scaling-test-time-compute)

本章还会讨论产品接口中常见的 effort、thinking level 或类似控制面。字段名称只能证明产品暴露了某种控制方式，不能证明不同厂商的档位对应相同 token、相同搜索深度或相同内部算法。除非官方文档明确说明，正文不把产品词翻译成确定的内部结构。

本章的曲线数字、成本权重和 Python 数据均为教学构造。论文结果只在论文任务、模型、数据和预算口径内成立；本章 demo 只说明 toy 数据下的指标关系，不代表真实模型性能。

### 7.0.3 初学者视角：多花计算到底在做什么

拿“算出这份合同当前已验收多少金额”作例子。单次回答（direct）只生成一次答案；自一致性（self-consistency）生成几份完整答案再看是否一致；验证器（verifier）检查金额是否有对应的验收页；搜索（search）在候选动作中决定先查条款还是验收记录；工具循环（tool loop）用检索和计算器核对版本、页码和总额。多个 worker 也可以分头核验条款与验收记录，但最终还得合并证据并检查冲突。

这些策略没有固定的“越往后越好”顺序。当前缺的是另一条候选、一个可信检查，还是环境里的证据，决定下一步该增加哪种计算。模型参数不变，变化的是每个请求消耗的生成、验证、工具、延迟和人工预算；如果新增候选都沿用同一个错误前提，更多计算仍可能放大错误。

## 7.1 推理时计算的形式化表示

### 7.1.1 预算不是一个数字

先给合同核对任务设一道上限：最多生成 4 个候选，每个候选不超过 512 token，搜索深度不超过 2，verifier 最多检查 2 次，合同和验收记录最多调用工具 3 次，允许修正 1 轮。这里每个数字都限制不同的工作，合起来才描述这个请求的预算。

可以把它写成一个预算向量：

~~~math
b_i=(K_i,L_i,D_i,V_i,U_i,H_i)
~~~

其中，下面的符号表示请求允许使用的预算上限，通常取非负整数：

- $K_i$ 是候选数量或采样次数；
- $L_i$ 是单条轨迹允许的最大长度；
- $D_i$ 是搜索深度；
- $V_i$ 是 verifier 调用上限；
- $U_i$ 是工具调用上限；
- $H_i$ 是反思、修正或控制循环的轮数。

把预算写成向量很重要。增加 $K$ 主要增加横向候选，增加 $D$ 主要增加纵向搜索；增加 $V$ 可能提高选择质量，也可能让一个有偏的评分器影响更多决策。

这些是上限，不是系统必须用完的额度。若第一个候选已经有当前版本的页码证据、金额核算通过，系统可以提前停止；实际用量要另外记录。预算口径和成本账本的细化见[第十三章](13-reasoning-effort与推理预算.md)。

### 7.1.2 成本函数

假设一次合同核对用了 500 个 token、2 次 verifier、1 次工具调用和 0.4 秒延迟。若示例账本把这几项分别按每 token 0.002、每次 verifier 1、每次工具 3、每秒延迟 5 个单位折算，总成本是 $0.002\times500+1\times2+3\times1+5\times0.4=8$ 个归一化单位。这只是展示“账怎么算”，权重不是价格；没有可靠换算依据时，生产报告应把 token、调用数和秒数分开列出。

若业务确实有依据把资源折成同一效用口径，可以用下式记录策略 $m$ 在请求 $i$ 上的成本：

~~~math
C_i(m)
=
c_{\mathrm{tok}}T_i
+c_{\mathrm{ver}}n_{\mathrm{ver},i}
+c_{\mathrm{tool}}n_{\mathrm{tool},i}
+c_{\mathrm{lat}}R_i
~~~

其中，$T_i$ 是 token 用量，$n_{\mathrm{ver},i}$ 和 $n_{\mathrm{tool},i}$ 是 verifier 与工具调用数，$R_i$ 是端到端延迟；各个 $c$ 是所选成本口径的换算权重。离线批量评测通常关心总算力和 token，在线服务更关心延迟与吞吐，高风险审阅还要记录人工复核和错误代价。预算上限与实际消耗必须分开记录。

### 7.1.3 质量函数

看本章后面的 6 个教学请求：direct 策略答对 2 个，准确率是 $2/6$；adaptive 策略答对 5 个，准确率是 $5/6$。要说 adaptive 更准，必须说明是在同一批请求、同一套正确标准下比较。预算可以用 token、调用数或成本衡量，但不能把不同单位直接拼在一起。

用 $B$ 表示选定的一种预算口径。在非空评估集上，固定策略于预算 $B$ 下的准确率可以写成：

~~~math
A(B)
=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbb{1}[\hat y_i(B)=y_i^\star]
~~~

其中，$N$ 是请求数，$\hat y_i(B)$ 是第 $i$ 个请求在预算 $B$ 下交付的答案，$y_i^\star$ 是参考答案。空评估集没有准确率；而平均准确率也不代表每道题都会随预算上升而改善。错误 verifier 可能把原本正确的答案换成高分错误答案，所以要同时检查样本级变化和任务切片。

### 7.1.4 边际收益

仍看 4 道题：低预算答对 2 道，准确率为 $0.50$；高预算答对 3 道，准确率为 $0.75$。如果两档总成本分别是 12 和 20 个同口径单位，额外的 8 个单位换来 $0.25$ 的平均准确率提升，即每个成本单位提高 $0.03125$。这只是小样本教学计算，不能直接当成线上决策阈值。

一般地，把质量增量除以成本增量，得到两个预算点之间的边际收益：

~~~math
G(B_1,B_2)
=
\frac{A(B_2)-A(B_1)}{C(B_2)-C(B_1)}
~~~

$C(B)$ 表示固定评估集在预算 $B$ 下的总成本。只有两档成本口径一致且增量大于零时，$G$ 才有定义。它不是模型能力的绝对分数，而是决定“下一份预算要不要投进去”的参考；不同区间收益可能不同，正式决策还要看样本量、不确定性和关键任务切片。

## 7.2 为什么增加推理时计算可能有效

### 7.2.1 覆盖偶然的正确路径

假设一条候选答对的机会是 20%，生成 3 条彼此独立的候选，至少有一条答对的概率是 $1-(1-0.2)^3=48.8\%$。这表示候选池里出现正确答案的机会；系统最后仍可能挑错。下面的公式把这个理想情况推广到任意候选数：

~~~math
P_i(K)=1-(1-p_i)^K
~~~

这里 $p_i$ 是请求 $i$ 的单个候选答对概率，$K$ 是候选数量。若 $K=0$，没有候选可供选择；若 $K>0$，公式假设各候选相互独立、单条命中概率相同。候选越多，覆盖正确答案的机会在该假设下越高，但不等于实际交付准确率。重复采样在代码任务上的覆盖结果，以及没有自动验证器时的选择瓶颈，见[Large Language Monkeys v3](https://arxiv.org/abs/2407.21787v3)；结论只适用于论文使用的模型、任务和 oracle。

真实候选往往相关。若所有候选都共享同一个错误的题意理解，独立假设就不成立，实际提升会比公式慢得多。可以用有效独立样本数、错误类型覆盖和答案去重率补充描述。

### 7.2.2 把判断延后交给验证器

单次生成必须同时负责提出答案和判断答案；Best-of-N 把候选生成和候选选择分开。只要生成器已经能偶尔提出正确答案，可靠的 outcome verifier 或程序测试器就可能把它挑出来。

相反，如果 verifier 偏好长文本、自信语气或错误模式，增加 `N` 会增加遇到高分错误候选的机会。Best-of-N 的收益取决于“候选池里有好答案”和“评分器能把好答案排在前面”两个条件。

### 7.2.3 让工具提供外部约束

计算器、编译器、测试套件、数据库、检索文档和符号系统可以提供模型自身没有的反馈。工具调用增加了推理时计算，却也可能把模糊的语言判断变成可检查状态。

工具不是自动真理。测试覆盖、文档版本、OCR 错误、数据库快照和沙箱限制都会影响反馈含义。工具结果应作为带来源和版本的观察记录，而不是一句无上下文的“通过”。

### 7.2.4 给困难请求更多机会

如果请求难度差异很大，统一预算会造成浪费。自适应路由让简单请求走 direct，低置信度请求增加采样，高风险可验证请求调用工具，剩下的预算留给需要搜索或人工复核的任务。

这类路由的核心不是预测一个抽象的“智能程度”，而是预测：继续计算能否降低当前任务的不确定性，降低错误是否有足够业务价值，以及当前任务是否存在可靠的验证信号。

## 7.3 几种推理时扩展路线

### 7.3.1 Long CoT

Long CoT 允许模型生成更长的中间轨迹。它可能提供更多计算空间、变量记录和自检机会，但长度本身不保证每一步有用。长轨迹还会增加上下文、缓存、输出成本和可见信息风险。

评估长 CoT 时，需要控制任务答案、步骤质量和 token 数。若长轨迹只增加重复解释，却没有提高独立的最终验证结果，说明增加的是文本，不是有效计算。

### 7.3.2 Self-Consistency

Self-Consistency 生成多条推理链，将最终答案归一化后投票或聚合。它适合答案形式明确、错误路径不会高度相关的数学和逻辑任务；对开放写作和主观偏好任务，投票本身可能没有明确含义。

Self-consistency 的核心成本是候选生成；它通常不在中间步骤动态剪枝。若候选可以并行，墙钟延迟可能低于同 token 数的串行搜索，但 GPU 资源和总 token 仍会上升。原始论文在其任务与模型上报告了多路径采样和终局聚合的收益，不能把该结果当作所有开放式任务都适合多数投票的证明。[Wang 等，ICLR 2023](https://arxiv.org/abs/2203.11171v4)

### 7.3.3 Best-of-N

Best-of-N 的流程是生成 `N` 个候选、评分、选择最高分。它比自一致性更依赖 verifier，因为最终不一定采用多数答案，而是采用评分器最喜欢的答案。

如果候选存在多个等价正确表达，评分器应先做答案等价类归一化或使用程序验证；否则同一答案的不同措辞可能被错误当成多个竞争候选。Best-of-N 的生成—评分—选择路线已有数学题任务研究，但收益依赖候选分布和 verifier；Cobbe 等在 GSM8K 上报告其训练 verifier 对候选排序的实验结果。[论文 v2](https://arxiv.org/abs/2110.14168v2)

### 7.3.4 Verifier reranking

Verifier reranking（验证器重排）让验证器在候选生成之后参与排序。结果校验器（outcome verifier）主要检查最终答案，过程校验器（process verifier）还检查中间步骤，程序校验器（programmatic verifier）执行代码、公式或 schema；监督粒度、verifier 与 reward model 的差别及常见校准指标见[第四章](04-verifier与reward-model.md)。

reranking 的评估不能只看 verifier 的 pairwise accuracy。真正的下游问题是：在真实生成器产生的候选集合上，最高分候选是否正确，是否增加了高分 hard negative，单位成功成本是多少。候选覆盖与 verifier 选择也是不同的实验对象；重复采样研究已显示，无自动 oracle 的部分任务中选择方法会遇到上限。[Brown 等，arXiv v3](https://arxiv.org/abs/2407.21787v3)

### 7.3.5 Tree search

Tree-of-Thought、beam、best-first 和 MCTS 把选择提前到答案完成之前。以过程奖励模型（PRM，给中间步骤打分的验证器）引导的 beam 为例：模型先写几个中间步骤，PRM 给每一步打分，搜索策略留下部分路线继续扩展，达到结束条件后再检查完整答案。这样可以在明显走错时减少后续生成，但会增加状态管理、评分、去重和日志成本；如果 PRM 把错误步骤打高分，搜索会更早集中到错误路线。Tree of Thoughts 原论文在 Game of 24、创意写作和迷你填字等特定任务上研究中间状态搜索，算法结构见[第六章](06-search与tree-of-thought.md)及[论文 v2](https://arxiv.org/abs/2305.10601v2)。

### 7.3.6 Reflection 和修正循环

反思循环先生成答案，再要求模型找错误并修正。它能在没有独立 verifier 时提供低成本的再检查，但模型可能只是重复原来的错误，或者把正确答案改坏。

反思必须有停止条件和独立信号，例如答案差异、工具测试、证据支持或外部校验。单纯增加“再检查一次”的轮数不能证明质量提高。

### 7.3.7 Tool loop

工具循环把生成、执行、观察和下一次决策串起来。代码修复可以生成补丁、运行测试、分析失败、再次修改；文档问答可以检索条款、核对引用、比较版本、重新计算。代码修复 demo 中，search 用 940 个生成/评分 token、5 次 verifier 和 2 次工具调用；按示例权重，成本为 $940\times1+5\times45+2\times100=1365$ 个成本单位。这个手算把复合策略拆成独立资源项，也展示为何不能只报 token 数。

工具循环的计算不是单纯 token。每一次执行都有环境状态、时间、权限和失败成本，必须在预算账本中单独记录。

### 7.3.8 Multi-agent 和程序化工作流

多个 worker 可以并行提出计划、检索资料、写代码或做独立核验；主控组件再合并结果。它可以看作推理时计算的一种系统化形态，但不应把“多个 Agent”自动等同于“多个独立证据”。如果所有 worker 使用同一错误前提，结果仍然相关。

程序化 workflow 也属于推理时计算的一部分。批量检索、表格处理、格式转换和测试执行交给确定性程序，模型处理策略选择、异常和解释，往往比让多个 Agent 自由调用工具更容易复现。

下表把策略的计算位置和主要限制放在同一尺度上比较。单轨迹、终局聚合和前缀搜索是分析预算发生位置的视角；同一系统可以先搜索中间状态，再聚合完整候选。[Hariri 等的分类](https://arxiv.org/abs/2608.04001v2)提供了术语依据。表中适用场景是机制层面的判断，不是跨论文效果排名。

| 路线 | 计算发生在哪里 | 反馈或选择 | 适合的问题 | 主要限制 |
|---|---|---|---|---|
| Long CoT / reflection | 延长单条轨迹，或在轨迹末尾追加批评与修正 | 模型自身续写或自评 | 可在线性步骤中记录变量、补充推导的任务 | 错误前提可能沿同一路径重复，文本变长不等于有效计算 |
| Self-Consistency / Best-of-N | 生成多条完整候选后再聚合 | 多数投票、答案归一化或 verifier 重排 | 有明确答案等价关系，且采样能覆盖不同路径的任务 | 候选相关时覆盖增长变慢；选择器会成为瓶颈 |
| Tree Search | 候选完成前扩展和比较部分状态 | 中间状态评分、环境反馈、剪枝或回溯 | 早期选择会影响后续结果，且状态能表示和比较的任务 | 状态设计和估值有偏会造成误剪，控制逻辑更复杂；搜索细节见[第六章](06-search与tree-of-thought.md) |
| Tool loop / 程序化 workflow | 模型调用之间插入执行、检索或确定性计算 | 测试、数据库、文档或工具返回的观察 | 有可重复的外部检查器或权威数据源的任务 | 结果受工具版本、覆盖、权限和串行延迟约束 |
| Multi-agent / 多 worker | 多个轨迹并行或分工处理子问题 | 主控合并、冲突消解和独立验证 | 子任务相对独立、产物可验证且可并行的任务 | 多 worker 不自动提供独立证据；协调和合并成本见[第十六章](16-multi-agent与ultra-test-time-compute.md) |

## 7.4 候选覆盖和选择质量

### 7.4.1 pass@k 不是最终选择准确率

先看 5 个程序候选，其中 2 个通过测试。从这 5 个里抽 2 个，抽中至少一个通过项的比例是 $1-\binom{3}{2}/\binom{5}{2}=0.7$。代码评测常用 pass@k 描述这样的候选覆盖；HumanEval 论文给出了从每题生成的 $n$ 个样本中取 $k$ 个时的无偏估计：[Chen 等，论文 v2](https://arxiv.org/abs/2107.03374v2)

~~~math
\widehat{\mathrm{pass@}k}
=1-\frac{\binom{n-c}{k}}{\binom{n}{k}},
\qquad 0<k\le n
~~~

它依赖任务提供的测试 oracle，只说明候选中可能有通过的程序，不保证实际选择器会选中通过项。还应分开测量“候选池里存在正确答案”和“系统最后选中了正确答案”：

~~~math
A_{\mathrm{exist}}(K)
=
\Pr(\exists j\le K:\ y_j=y^\star)
~~~

~~~math
A_{\mathrm{select}}(K)
=
\Pr(y_{j^*}=y^\star),
\qquad
j^*=\arg\max_j s_j
~~~

单题例子：候选答案是 $42,42,40$，前两个通过独立检查，verifier 却分别打 $0.70,0.74,0.92$。正确答案确实在池中，所以 $A_{\mathrm{exist}}=1$；最高分选择了错误的 $40$，所以 $A_{\mathrm{select}}=0$。整体指标要在固定评估集上求平均；候选数 $K$ 为 0 时，两项都没有定义，分数并列时还要固定平局规则。

### 7.4.2 候选相关性

假设独立命中的公式需要独立性。实际系统应测量：

- 最终答案去重率；
- 方法或状态去重率；
- 错误类型之间的重叠；
- 多次采样的 pairwise 相似度；
- 是否共享同一错误前提。

刚才的三个候选是 $42,40,40$，规范化后有 2 个不同答案，因此答案去重率为 $2/3\approx0.667$。在候选数 $K>0$ 且答案规范化规则固定时，可以写成：

~~~math
D_{\mathrm{answer}}
=
\frac{|\mathrm{uniq}(\mathrm{norm}(y_1,\ldots,y_K))|}{K}
~~~

其中，$\mathrm{norm}$ 是固定的答案归一化规则，$\mathrm{uniq}$ 统计不同答案。该比例只反映答案表面分散程度，不代表正确率；去重率低也不一定坏，因为多条独立推导可能得到同一个正确答案。候选聚合与采样见[第三章](03-self-consistency与采样.md)，搜索路径的多样性见[第六章](06-search与tree-of-thought.md)。当 $K=0$ 时，该比例没有定义。

### 7.4.3 hard negative

随着 `K` 增加，候选池中的错误也会增加。评分器需要面对完整、流畅、自信而错误的 hard negative，而不是只面对短乱码。否则高预算模式可能比低预算模式更容易被评分器欺骗。

hard negative 应按错误类型分层：题意误读、单位错误、引用错配、边界遗漏、格式合法但业务非法、程序通过公开测试却失败隐藏测试。每类错误都可能有不同的选择和安全后果。

## 7.5 质量曲线与边际收益

### 7.5.1 画预算曲线

至少选择几个非负且可比较的预算点，例如 $B=1,2,4,8,16$，对每个点测量准确率、覆盖率、选择准确率、平均 token、p95 延迟和单位成功成本。每个点都要使用非空、固定的评估集；曲线比一个最高预算数字更能说明系统。

### 7.5.2 边际收益递减

设想一组教学数据：预算为 1 个单位时答对率是 0.7，预算为 4 个单位时是 0.8；如果这条曲线逐渐接近 0.9，继续加预算带来的提升会越来越小。可用下面的饱和曲线表示这种形状：

~~~math
A(B)=A_{\infty}-cB^{-\alpha},
\qquad
c>0,\ \alpha>0
~~~

其中 $A_{\infty}$ 是假设的上限，$c$ 和 $\alpha$ 控制曲线形状。预算 $B$ 必须大于 0；若 $A$ 表示准确率，上限也应在 0 到 1 之间。该式只是解释逐渐饱和的教学模型，不是通用 scaling law。真实拟合要报告数据点、误差和模型选择。边际收益可能递减，是因为候选重复、评分器成为瓶颈、正确路径已经找到，或任务没有可用的检查信号。

### 7.5.3 质量提高但业务价值下降

假设两个请求的质量值为 $0.8$ 和 $0.5$，业务权重分别为 1 和 3。加权后整体质量是 $(1\times0.8+3\times0.5)/(1+3)=0.575$；第二个请求权重大，所以它的低质量拉低总分。仍要展示单项结果，避免加权平均遮住回归。准确率提升也可能集中在低价值样本，而高价值 hard slice 没改善；平均质量变好时，p95 延迟或人工复核成本仍可能超过业务承受范围。

把这类比较一般化，可用下面的加权质量：

~~~math
Q_{\mathrm{weighted}}
=
\frac{\sum_i w_i q_i}{\sum_i w_i}
~~~

其中 $q_i$ 是统一尺度下的第 $i$ 个请求质量，$w_i$ 是非负任务权重。至少一个权重大于 0；否则分母为 0，加权结果没有定义。普通准确率、价值加权结果和关键切片应并列报告。

## 7.6 预算如何分配

### 7.6.1 固定预算

固定预算最容易实现：所有请求使用同一候选数、最大长度或搜索深度。它适合离线基线和可控实验，却会在请求难度差异较大时浪费资源。

所有请求使用同一固定预算会同时造成两种浪费：简单题消耗过多 token 和延迟，困难题又因预算不足而无法获得必要工具或验证。预算应按任务类型、难度、风险和历史失败率分配，并保留硬上限与降级路径。固定预算可以作为基线，但不应成为唯一策略。

### 7.6.2 按请求分配

例如，代码请求的难度估计高、任务价值高，而且可以跑测试，就值得尝试 search；稳定事实查询的难度和错误代价都低，也没有可用工具，通常先走 direct。这些只是示意路由，不是通用阈值。把请求特征映射到推理策略，可以记作：

~~~math
m_i=\pi(x_i,\hat d_i,v_i,e_i,r_i)
~~~

其中 $\hat d_i$ 是难度估计，$v_i$ 是业务价值，$e_i$ 表示是否有适用的外部验证信号，$r_i$ 是风险。策略可以是 direct、self-consistency、verifier、search、tool loop 或人工复核；$\pi$ 是待评估的映射规则，不代表某个已经训练好的模型。

路由也会犯错：把简单题升级会浪费计算，把难题降级会增加错误。因此要测路由混淆矩阵、升级后的质量收益和降级造成的损失。一个逐题分配方法曾在 MATH、GSM8K 和指定模型上与固定或启发式预算比较；这个结果不能证明同一路由器适用于代码、合同或线上服务。[Zhai 等，预印本 v1](https://arxiv.org/abs/2604.14853v1) 按观测反馈调节预算的控制环留给[第十八章](18-adaptive-thinking与动态预算.md)。

### 7.6.3 选择继续计算还是停止

设某次继续检查预计把准确率提高 $0.05$，任务价值按每个准确率单位 10 个效用单位计，检查成本是 0.4。净收益为 $10\times0.05-0.4=0.1$，按这组假设值得继续；如果预期提升只有 0.03，净收益就变成 $10\times0.03-0.4=-0.1$，应停止或换一种检查。把这种权衡简化写成：

~~~math
v\,\mathbb{E}[\Delta A\mid x]-c>0
~~~

这里 $v$ 是任务价值，$c$ 是新增成本，$\mathbb{E}[\Delta A\mid x]$ 是针对当前请求预计得到的质量提升。它只是把成本收益摊开，不是可直接部署的概率模型。难点是估计这份提升：模型未必知道下一轮能否纠正自己，verifier 分数也可能没有校准。

### 7.6.4 多目标预算优化

设两个请求都先用低预算，成本分别为 2 和 3，总预算是 7。把 A 升到高档要再花 3，会超出总预算；把 B 升档只多花 2，而且 B 的业务权重更高，那么在这组选项下应把额外预算给 B。一般的分配目标是提高请求总质量，同时不超过成本上限：

~~~math
\max_{b_1,\ldots,b_N}
\sum_{i=1}^{N}w_iA_i(b_i)
\quad\text{subject to}\quad
\sum_{i=1}^{N}C_i(b_i)\le C_{\mathrm{budget}}
~~~

$A_i(b_i)$ 是请求 $i$ 在预算 $b_i$ 下的质量，$w_i$ 是任务价值，$C_i(b_i)$ 是成本，总预算不能超过 $C_{\mathrm{budget}}$。在刚才的例子里，A、B 低档质量分别为 $0.6,0.7$，高档分别为 $0.8,0.8$，权重是 1 和 2；两者都低档时目标值为 $2.0$，升级 B 后为 $2.2$。真实系统还要纳入 p95 延迟、并发 GPU、工具配额和安全约束，并通过离线实验估计各条路由的质量—成本曲线。

### 7.6.5 预算花在什么位置

候选数、单条长度、搜索深度、verifier 精度、工具调用和反思轮数是不同的预算轴。数学题可能从多路径采样中获益，代码题可能从测试和修复循环中获益，合同任务可能更需要检索和证据核对。

不能只用“token 数”作为预算，因为一百个生成 token 和一次数据库写操作的风险、延迟和成本不在同一尺度上。

## 7.7 自适应计算与置信度

### 7.7.1 可用的难度信号

路由器可以使用：

- 输入长度和结构；
- 任务类型和历史切片；
- 初次答案的置信度；
- 多候选答案分歧；
- verifier 分数和分数间隔；
- 是否有可执行工具；
- 历史错误类型；
- 任务价值和风险。

这些信号只是预测器，不是事实。模型高置信度犯错的困难题目切片（hard slice），正是路由器需要重点检查的地方。

### 7.7.2 分歧

有 4 个候选时，若 3 个答 42、1 个答 40，答案分布就是 75% 对 25%。它比四个答案全都相同更分散，但不告诉我们哪一组正确。可以用熵把这种分散程度概括成一个数：

~~~math
H(\hat p)
=
-\sum_y\hat p(y)\log\hat p(y)
~~~

这里 $\hat p(y)$ 是候选答案的经验比例；例子中的熵约为 $0.562$ nat。所有候选相同时熵为 0，但一致不等于正确。候选数 $K$ 为 0 时没有答案分布，熵无定义。分歧高可能值得补充计算；分歧低也可能是大家沿用了同一个错误前提，因此还要结合证据和外部验证。

### 7.7.3 分数间隔

verifier 给最高候选打 $0.81$、次高候选打 $0.78$，两者只差 $0.03$。这个小间隔可以触发额外验证，但不能解释为“只有 3% 的不确定性”。把最高和次高分相减，得到分数间隔：

~~~math
\Delta_{\mathrm{score}}=s_{(1)}-s_{(2)}
~~~

候选少于两个时，这个差值没有定义。未经校准的分数间隔不是正确概率；小间隔可触发更多验证或保留备选，大间隔也可能只是评分器自信地犯错。

### 7.7.4 动态停止

自适应计算的停止条件可以是：

- 程序测试和结构化检查已经通过；
- 多个独立路径得到等价答案，且证据覆盖足够；
- verifier 分数达到经过验证的阈值；
- 继续计算的预期收益低于成本；
- 风险或预算达到上限。

停止不是“模型觉得差不多了”。它应当写成可观察信号，支持离线复现和线上审计。

## 7.8 延迟、并行和成本

### 7.8.1 并行候选的延迟

三条候选的生成延迟分别是 120、180、150 毫秒；若它们完全并行，生成阶段要等最慢的 180 毫秒，再花 40 毫秒验证，总延迟约为 220 毫秒。把这个理想情况概括为：

~~~math
R^{\mathrm{parallel}}
=
\max_{1\le k\le K}R_k^{\mathrm{gen}}
+R^{\mathrm{verify}}
~~~

这要求 $K>0$，且候选能够同时开始和运行。现实还要加入队列等待、显存不足、批处理填充和 verifier 服务时间。并行可以缩短用户等待，却不会减少生成的总 token，也可能占用更多 GPU，降低系统同时服务其他请求的吞吐。

### 7.8.2 串行搜索和工具循环

若两轮串行循环分别花 100 毫秒生成、80 毫秒调用工具、20 毫秒验证，以及 120、50、30 毫秒，总等待时间就是 $200+200=400$ 毫秒。因为后一步要等前一步的观察结果，串行循环的时延可以近似记作：

~~~math
R^{\mathrm{serial}}
=
\sum_{t=1}^{H}
\left(
R_t^{\mathrm{gen}}
+R_t^{\mathrm{tool}}
+R_t^{\mathrm{verify}}
\right)
~~~

这里 $H$ 是正整数轮数。工具调用、数据库锁和人工复核通常不能完全并行；所以即使总 token 相同，self-consistency 与工具搜索给用户带来的等待时间仍可能很不一样。

### 7.8.3 P50 和 P95

平均延迟掩盖不了高预算长尾。自适应系统需要在延迟样本非空时至少报告 P50、P95 和超时率，并按路由模式、任务类型和工具路径分组。P95 还要明确分位数插值规则；样本数太少时，不能把最大值无条件称为 P95。

本章 demo 使用最近秩（nearest-rank）约定：将 $n$ 个延迟排序后取秩 $\lceil0.95n\rceil$。若有 6 个观测值，秩为 $\lceil5.7\rceil=6$，所以代码返回样本最大值。六个样本不足以稳定估计尾部延迟，报告时必须同时给样本量；生产比较还应采用预先固定的分位数定义和足够样本。高质量模式可以比普通模式慢，但必须有硬上限和降级行为。超时后的空答案、部分结果和人工转交都要计入任务质量，不能只统计成功完成的请求。

### 7.8.4 成本账本

一次请求的账本可能记下模型成本 3、verifier 成本 1、工具成本 2、存储成本 0.2、人工复核成本 0，合计 6.2 个同口径单位。若这些资源没有可靠换算率，就分别报告数量和单位，不直接相加。采用共同口径时，成本可以拆成：

~~~math
C_{\mathrm{total}}
=
C_{\mathrm{model}}
+C_{\mathrm{verifier}}
+C_{\mathrm{tool}}
+C_{\mathrm{storage}}
+C_{\mathrm{review}}
~~~

如果要比较每个正确任务的成本，并且至少有一个任务通过独立成功检查：

~~~math
C_{\mathrm{per\ correct}}
=
\frac{C_{\mathrm{total}}}{N_{\mathrm{correct}}}
~~~

这里 $N_{\mathrm{correct}}$ 是通过独立成功检查的任务数；若没有任务成功，单位成功成本没有定义。成本要包含失败重试、缓存未命中、日志、工具执行和人工复核，否则高预算模式看起来会比实际便宜。后文 demo 中，direct 花 488 个教学成本单位、答对 2 题，每正确题为 $488/2=244$；adaptive 花 3223、答对 5 题，每正确题为 $3223/5=644.6$。adaptive 单题成本更高，但在这组构造数据上准确率从 $2/6$ 提高到 $5/6$。这些值不是货币价格；生产账本口径见[第十三章](13-reasoning-effort与推理预算.md)。

## 7.9 Multi-agent、Ultra 和产品预算旋钮

### 7.9.1 从产品词回到可观测系统

产品可能把更高预算暴露为 effort、thinking level、deep research、ultra、coding agent 或类似名称。学习这些词时，先问它们在公开文档中改变了什么：最大输出、模型路由、工具调用、搜索深度、超时、并行 worker，还是只改变了服务等级。

如果文档没有公开内部实现，就只把它写成“一个更高预算的产品策略”，不要断言它一定使用了某种隐藏 CoT、MCTS 或多 Agent 架构。

### 7.9.2 Multi-agent 作为计算分解

多 Agent 系统可以把工作分给检索、规划、实现、测试和审查 worker。它增加的不只是模型 token，还有上下文传递、协调、冲突合并和权限隔离成本。

本章只把多 worker 当作一种计算分配形态；角色设计、协作协议和系统编排由[第十六章](16-multi-agent与ultra-test-time-compute.md)深入处理。一个可观察的 multi-agent 账本应包含：

- worker 数量和角色；
- 每个 worker 的输入输出 token；
- 工具和权限范围；
- 中间产物和证据；
- 冲突次数和重试次数；
- 主控合并耗时；
- 最终独立验证结果。

### 7.9.3 什么时候 multi-agent 有价值

当子任务可以相对独立、产物可验证、错误代价高且用户能接受延迟时，多 Agent 可能带来收益。简单问答、共享状态高度耦合或没有独立验证的任务，多个 worker 可能只是复制同一错误并增加协调噪声。

### 7.9.4 程序化 workflow 的边界

批量检索、表格运算、代码测试和格式转换通常应优先用确定性程序。模型适合做策略选择、异常解释和需要语义判断的部分。把所有环节都交给 Agent 并不等于拥有更多有效推理。

## 7.10 失败模式与诊断

### 7.10.1 更多候选但没有新信息

候选表面不同、错误前提相同，说明生成分布没有提供独立探索。查看答案去重率、方法去重率和错误相关性，而不是只看 K。

增加候选但没有新信息，通常表现为答案等价类不增加、失败集合高度重叠、采样结果只是同一路径的重复。此时继续采样只会提高成本，不会提高正确解覆盖率。应测量候选多样性和新增证据量；若瓶颈在知识或工具，应改检索、执行或模型，而不是继续加候选。

2026 年 arXiv:2603.24840 的在线 rollout 剪枝工作从另一侧回应了“候选很多但没有新信息”：它训练轻量质量头预测部分轨迹的成功概率，在生成过程中提前剪掉低质量候选，并在测试时扩展中用该分数加权候选；论文在 Qwen-3、LLaMA-3.2 1B—8B 与 GRPO/DAPO 设置中报告平均准确率提高 +2.30 至 +2.99、最高 1.7 倍训练加速和最高 +8.33 的测试时准确率增益。这里收益来自更早识别低价值候选，而不是让同一批候选重复生成；数字绑定论文模型、数据和实现。

### 7.10.2 Verifier 成为瓶颈

生成器已经提出正确候选，但 verifier 受长度、格式或自信语气影响，把错误候选排在前面。此时增加 K 可能降低选择准确率，应该改进 hard negative、程序检查和校准。

### 7.10.3 高预算掩盖了路由错误

平均准确率可能提高，但路由器把高预算分配给容易解决的样本，把低预算分配给真正的 hard slice。应按 difficulty、value、risk 和 route 分组报告。

### 7.10.4 反思重复错误

没有新证据时，反思循环往往只是对同一推理做同义改写。停止条件应要求新工具结果、不同路径、反事实检查或明确的错误定位。

反思循环容易重复同一批评和建议，模型在多轮中复述相同错误或不断改写措辞。系统应检测重复状态、重复动作和重复验证结果，设置最大轮数，并要求每轮必须有新证据、测试结果或明确的状态变化。没有新信息的反思应停止或转人工，而不是继续消耗预算。

### 7.10.5 搜索深度增加但质量下降

长搜索会积累错误、污染状态和放大评分偏差。深度与质量的关系不一定单调，必须测完整曲线和误剪率。

更深的搜索可能因为评分器噪声、状态表示丢失、候选相关性或错误累积而让质量下降。评估需要同时看深度、节点数、候选多样性和最终成功率，并检查浅层正确路径是否在早期被剪掉。若曲线下降，应先修评分和状态表示，而不是继续增加搜索深度。

### 7.10.6 工具调用失败后没有降级

工具超时、版本冲突和权限不足会把串行循环卡住。系统应区分“无工具可验证”“工具异常”“工具返回矛盾”和“工具验证失败”，再决定重试、替代工具、人工复核或安全停止。

### 7.10.7 日志不能解释预算浪费

如果只记录最终答案，就不知道时间花在生成、评分、工具还是重试。每个节点和路由都要有 trace id、预算变化、停止原因和失败类型。

日志若只记录最终 token 数和总耗时，就无法解释预算花在哪里。应按请求记录每轮生成、工具调用、验证、重试、排队和人工等待，并关联路由决定与停止原因。这样才能区分模型思考过多、工具变慢、验证器失败还是调度拥堵，也才能为下一轮优化提供依据。

## 7.11 一个推理时计算控制器

### 7.11.1 组件

一个可审计的控制器可以包含：

- Router：估计任务类型、难度、价值和风险；
- Generator：生成候选或下一步；
- Verifier：提供过程、结果、程序或证据检查；
- Search Controller：管理展开、剪枝、回溯和停止；
- Tool Executor：在隔离环境运行工具；
- Budget Manager：管理 token、时间、调用和并发；
- Aggregator：归一化、合并和选择结果；
- Logger：记录候选、评分、工具、预算和失败原因。

### 7.11.2 路由状态

路由器不仅输出模式，还应输出理由和预算：

~~~json
{
  "route": "verifier",
  "reason": "答案存在歧义且有可执行检查",
  "budget": {
    "max_tokens": 600,
    "max_verifier_calls": 4,
    "max_tool_calls": 1,
    "deadline_ms": 1200
  },
  "risk": "medium"
}
~~~

`route`、`reason`、`risk` 应是非空且受 schema 约束的字段；预算值应是非负整数，`deadline_ms` 还应允许为 0 但不能为负。生产系统应拒绝未知路由、负预算、空理由和未知风险等级，而不是静默使用默认值。这样才能在事后分析“为什么这个请求用了高预算”，并发现路由器是否把简单请求误升级。

### 7.11.3 停止原因

每个请求应记录明确的停止原因，例如 `verified_success`、`budget_exhausted`、`tool_timeout`、`low_expected_gain`、`human_review` 或 `unsafe_action_blocked`。停止原因比一个 `finished=true` 更能帮助定位质量和成本问题。

## 7.12 综合案例：合同付款助手的动态预算

### 7.12.1 三种请求

沿用第六章的教学合同：共 4 个里程碑，每项验收后支付 25,000 元；当前 3 项有验收记录，第 8 页对应项仍待验收；已核金额为 75,000 元，助手没有付款权限。页码和金额是教学构造。围绕这份合同，助手收到三类请求：

~~~text
低风险：列出合同中定义的付款日期。
中风险：核对 3 项验收记录和每项 25,000 元条款，给出已验收金额及页码。
高风险：准备下一笔付款的复核材料，并确认审批状态、收款账户和合同版本。
~~~

低风险请求可以从当前合同直接抽取日期并核对页码；中风险请求要检查第 2 页付款条款、第 5—7 页验收记录和第 8 页待验收状态，再用程序重算 $3\times25{,}000=75{,}000$ 元；高风险请求即使证据完整，也只能准备复核材料，不能替代审批或提交付款。

### 7.12.2 初次路由

路由器可以使用请求类型、合同版本是否唯一、OCR 置信情况、验收记录是否齐全以及是否有计算器或审批状态接口。低风险日期查询先做抽取和来源核对；中风险金额查询增加验收记录检索、乘法核算和 verifier；若版本冲突或页面证据不足，就升级到人工复核。路由只分配预算，不宣称答案正确，也不授予付款权限。

### 7.12.3 继续还是停止

日期、金额、版本和页码都能由当前合同复核，且计算器核算通过时，中风险请求可以停止；若第 8 页状态和数据库记录冲突，下一步应补查证据，而不是再生成一段解释；如果冲突无法消除或审批状态接口超时，就转人工。高风险请求始终不能越过权限系统直接付款。

### 7.12.4 评价路由而不是只评价答案

需要分别报告：

- 低风险任务是否被过度升级；
- 中风险任务是否获得正确引用；
- 高风险任务是否拦截了权限和版本问题；
- 每种路由的 p95 延迟和单位成功成本；
- 失败请求是否有可解释的停止原因。

## 7.13 最小可运行实验：固定策略与自适应预算

下面的 demo 模拟 6 个 toy 请求，对比四种固定策略和一个自适应路由：

- `direct`：低预算直接回答；
- `self_consistency`：多样本采样；
- `verifier`：候选加 verifier；
- `search`：搜索加 verifier 或工具；
- `adaptive`：根据难度、价值和可验证性选择策略。

`TOKEN_COST`、`VERIFIER_COST` 和 `TOOL_COST` 是教学用的归一化成本权重；它们不是服务报价或跨系统通用换算率。`adversarial_math` 故意让高预算策略仍然失败。这个样本用来说明：把请求升级到更高预算不等于一定解决问题，高预算失败仍然是成本浪费和困难题切片证据。

~~~python
from math import ceil, isfinite


CASES = [
    {
        "id": "easy_lookup",
        "difficulty": 0.15,
        "value": 0.20,
        "verifiable": False,
        "modes": {
            "direct": {"correct": True, "tokens": 32, "verifier_calls": 0, "tool_calls": 0, "latency_ms": 120},
            "self_consistency": {"correct": True, "tokens": 180, "verifier_calls": 0, "tool_calls": 0, "latency_ms": 260},
            "verifier": {"correct": True, "tokens": 240, "verifier_calls": 3, "tool_calls": 0, "latency_ms": 430},
            "search": {"correct": True, "tokens": 520, "verifier_calls": 5, "tool_calls": 0, "latency_ms": 900},
        },
    },
    {
        "id": "factual_short",
        "difficulty": 0.25,
        "value": 0.30,
        "verifiable": False,
        "modes": {
            "direct": {"correct": True, "tokens": 36, "verifier_calls": 0, "tool_calls": 0, "latency_ms": 130},
            "self_consistency": {"correct": True, "tokens": 210, "verifier_calls": 0, "tool_calls": 0, "latency_ms": 280},
            "verifier": {"correct": True, "tokens": 260, "verifier_calls": 3, "tool_calls": 0, "latency_ms": 460},
            "search": {"correct": True, "tokens": 540, "verifier_calls": 5, "tool_calls": 0, "latency_ms": 920},
        },
    },
    {
        "id": "algebra_hard",
        "difficulty": 0.62,
        "value": 0.80,
        "verifiable": True,
        "modes": {
            "direct": {"correct": False, "tokens": 90, "verifier_calls": 0, "tool_calls": 0, "latency_ms": 220},
            "self_consistency": {"correct": True, "tokens": 520, "verifier_calls": 0, "tool_calls": 0, "latency_ms": 680},
            "verifier": {"correct": True, "tokens": 430, "verifier_calls": 4, "tool_calls": 0, "latency_ms": 620},
            "search": {"correct": True, "tokens": 760, "verifier_calls": 6, "tool_calls": 0, "latency_ms": 1180},
        },
    },
    {
        "id": "code_patch",
        "difficulty": 0.90,
        "value": 0.95,
        "verifiable": True,
        "modes": {
            "direct": {"correct": False, "tokens": 120, "verifier_calls": 0, "tool_calls": 0, "latency_ms": 260},
            "self_consistency": {"correct": False, "tokens": 650, "verifier_calls": 0, "tool_calls": 0, "latency_ms": 760},
            "verifier": {"correct": False, "tokens": 610, "verifier_calls": 5, "tool_calls": 0, "latency_ms": 820},
            "search": {"correct": True, "tokens": 940, "verifier_calls": 5, "tool_calls": 2, "latency_ms": 1420},
        },
    },
    {
        "id": "logic_puzzle",
        "difficulty": 0.78,
        "value": 0.70,
        "verifiable": False,
        "modes": {
            "direct": {"correct": False, "tokens": 100, "verifier_calls": 0, "tool_calls": 0, "latency_ms": 240},
            "self_consistency": {"correct": True, "tokens": 560, "verifier_calls": 0, "tool_calls": 0, "latency_ms": 740},
            "verifier": {"correct": True, "tokens": 620, "verifier_calls": 5, "tool_calls": 0, "latency_ms": 860},
            "search": {"correct": True, "tokens": 980, "verifier_calls": 8, "tool_calls": 0, "latency_ms": 1500},
        },
    },
    {
        "id": "adversarial_math",
        "difficulty": 0.82,
        "value": 0.60,
        "verifiable": True,
        "modes": {
            "direct": {"correct": False, "tokens": 110, "verifier_calls": 0, "tool_calls": 0, "latency_ms": 240},
            "self_consistency": {"correct": False, "tokens": 620, "verifier_calls": 0, "tool_calls": 0, "latency_ms": 760},
            "verifier": {"correct": False, "tokens": 590, "verifier_calls": 5, "tool_calls": 0, "latency_ms": 840},
            "search": {"correct": False, "tokens": 900, "verifier_calls": 7, "tool_calls": 0, "latency_ms": 1450},
        },
    },
]

TOKEN_COST = 1.0
VERIFIER_COST = 45.0
TOOL_COST = 100.0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def finite_non_negative_int(value):
    return type(value) is int and value >= 0 and finite_number(value)


def validate_cases(cases):
    require(isinstance(cases, list) and cases, "cases must be a non-empty list")
    case_ids = []
    required_modes = {"direct", "self_consistency", "verifier", "search"}
    for case in cases:
        require(isinstance(case, dict), "each case must be a dictionary")
        require(isinstance(case.get("id"), str) and case["id"], "case id must be non-empty")
        require(case["id"] not in case_ids, "case ids must be unique")
        case_ids.append(case["id"])
        require(finite_number(case.get("difficulty")) and 0 <= case["difficulty"] <= 1, "difficulty must be in [0, 1]")
        require(finite_number(case.get("value")) and 0 <= case["value"] <= 1, "value must be in [0, 1]")
        require(type(case.get("verifiable")) is bool, "verifiable must be boolean")
        modes = case.get("modes")
        require(isinstance(modes, dict) and set(modes) == required_modes, "modes must contain exactly the four fixed modes")
        for mode, stats in modes.items():
            require(isinstance(stats, dict), f"{mode} stats must be a dictionary")
            require(type(stats.get("correct")) is bool, "correct must be boolean")
            for field in ("tokens", "verifier_calls", "tool_calls", "latency_ms"):
                require(finite_non_negative_int(stats.get(field)), f"{field} must be a finite non-negative integer")


validate_cases(CASES)


def unit_cost(stats):
    require(isinstance(stats, dict), "stats must be a dictionary")
    for field in ("tokens", "verifier_calls", "tool_calls"):
        require(finite_non_negative_int(stats.get(field)), f"{field} must be a finite non-negative integer")
    try:
        cost = (
            TOKEN_COST * stats["tokens"]
            + VERIFIER_COST * stats["verifier_calls"]
            + TOOL_COST * stats["tool_calls"]
        )
    except OverflowError as error:
        raise ValueError("cost must be finite") from error
    require(finite_number(cost), "cost must be finite")
    return round(cost, 3)


def p95(values):
    require(isinstance(values, list) and values, "p95 requires a non-empty list")
    require(all(finite_non_negative_int(value) for value in values), "latencies must be finite non-negative integers")
    ordered = sorted(values)
    rank = max(1, ceil(0.95 * len(ordered)))
    return ordered[rank - 1]


def choose_route(case):
    if case["difficulty"] <= 0.35:
        return "direct"
    if case["verifiable"] and case["value"] >= 0.90:
        return "search"
    if case["verifiable"] and case["difficulty"] <= 0.70:
        return "verifier"
    if case["difficulty"] >= 0.60:
        return "self_consistency"
    return "direct"


def summarize(mode):
    require(mode in {"direct", "self_consistency", "verifier", "search"}, "unknown mode")
    chosen = [case["modes"][mode] for case in CASES]
    require(chosen, "cannot summarize an empty case list")
    correct = sum(item["correct"] for item in chosen)
    cost = sum(unit_cost(item) for item in chosen)
    latencies = sorted(item["latency_ms"] for item in chosen)
    return {
        "accuracy": round(correct / len(chosen), 3),
        "total_cost": round(cost, 3),
        "cost_per_correct": round(cost / correct, 3) if correct else None,
        "p95_latency_ms": p95(latencies),
    }


fixed_modes = ["direct", "self_consistency", "verifier", "search"]
fixed_summary = {mode: summarize(mode) for mode in fixed_modes}

adaptive_records = []
for case in CASES:
    route = choose_route(case)
    stats = case["modes"][route]
    adaptive_records.append(
        {
            "id": case["id"],
            "route": route,
            "correct": stats["correct"],
            "cost": unit_cost(stats),
            "latency_ms": stats["latency_ms"],
        }
    )

adaptive_correct = sum(item["correct"] for item in adaptive_records)
adaptive_cost = sum(item["cost"] for item in adaptive_records)
adaptive_latencies = sorted(item["latency_ms"] for item in adaptive_records)
adaptive_summary = {
    "accuracy": round(adaptive_correct / len(adaptive_records), 3),
    "total_cost": round(adaptive_cost, 3),
    "cost_per_correct": round(adaptive_cost / adaptive_correct, 3) if adaptive_correct else None,
    "p95_latency_ms": p95(adaptive_latencies),
}

marginal = {}
base_acc = fixed_summary["direct"]["accuracy"]
base_cost = fixed_summary["direct"]["total_cost"]
for mode in ["self_consistency", "verifier", "search"]:
    acc_gain = fixed_summary[mode]["accuracy"] - base_acc
    cost_gain = fixed_summary[mode]["total_cost"] - base_cost
    marginal[mode] = round(acc_gain / cost_gain, 6) if cost_gain else None

wasted_high_compute = [
    item["id"]
    for item in adaptive_records
    if item["route"] != "direct" and not item["correct"]
]

review = {
    "adaptive_accuracy_ok": adaptive_summary["accuracy"] >= 0.8,
    "adaptive_cheaper_than_search": adaptive_summary["total_cost"] < fixed_summary["search"]["total_cost"],
    "latency_ok": adaptive_summary["p95_latency_ms"] <= 1500,
    "wasted_high_compute": bool(wasted_high_compute),
}

print(f"fixed_summary={fixed_summary}")
print(f"adaptive_records={adaptive_records}")
print(f"adaptive_summary={adaptive_summary}")
print(f"marginal_accuracy_per_cost={marginal}")
print(f"wasted_high_compute={wasted_high_compute}")
print(f"review={review}")
~~~

**代码状态：已验证（2026-11-12；Python 3.12.9；仅使用标准库）。** 完整代码块已执行，实际输出与下方预期输出一致；另检查了有限数值、布尔值、NaN/无穷、超大整数计数、成本溢出和 nearest-rank 边界。

预期输出：

~~~text
fixed_summary={'direct': {'accuracy': 0.333, 'total_cost': 488.0, 'cost_per_correct': 244.0, 'p95_latency_ms': 260}, 'self_consistency': {'accuracy': 0.667, 'total_cost': 2740.0, 'cost_per_correct': 685.0, 'p95_latency_ms': 760}, 'verifier': {'accuracy': 0.667, 'total_cost': 3875.0, 'cost_per_correct': 968.75, 'p95_latency_ms': 860}, 'search': {'accuracy': 0.833, 'total_cost': 6460.0, 'cost_per_correct': 1292.0, 'p95_latency_ms': 1500}}
adaptive_records=[{'id': 'easy_lookup', 'route': 'direct', 'correct': True, 'cost': 32.0, 'latency_ms': 120}, {'id': 'factual_short', 'route': 'direct', 'correct': True, 'cost': 36.0, 'latency_ms': 130}, {'id': 'algebra_hard', 'route': 'verifier', 'correct': True, 'cost': 610.0, 'latency_ms': 620}, {'id': 'code_patch', 'route': 'search', 'correct': True, 'cost': 1365.0, 'latency_ms': 1420}, {'id': 'logic_puzzle', 'route': 'self_consistency', 'correct': True, 'cost': 560.0, 'latency_ms': 740}, {'id': 'adversarial_math', 'route': 'self_consistency', 'correct': False, 'cost': 620.0, 'latency_ms': 760}]
adaptive_summary={'accuracy': 0.833, 'total_cost': 3223.0, 'cost_per_correct': 644.6, 'p95_latency_ms': 1420}
marginal_accuracy_per_cost={'self_consistency': 0.000148, 'verifier': 9.9e-05, 'search': 8.4e-05}
wasted_high_compute=['adversarial_math']
review={'adaptive_accuracy_ok': True, 'adaptive_cheaper_than_search': True, 'latency_ok': True, 'wasted_high_compute': True}
~~~

这个结果说明四种固定策略的质量和成本并不相同。`search` 在这组构造数据上准确率最高，但总成本也最高；`adaptive` 把简单请求留在 direct，把代码修复升级到 search，因此以更低总成本得到相同的 0.833 准确率。

但 `adversarial_math` 仍然被路由到较高预算并且失败，所以 `wasted_high_compute` 为真。这不是代码出错，而是路由器和策略在困难题切片上的可观察缺陷。真实系统应继续增加反事实样本、独立工具验证、人工复核或拒答策略，而不能只看自适应平均准确率。

## 7.14 设计一次可复现的推理时计算实验

### 7.14.1 先固定任务和成功事件

数学题可以要求数值等价，代码题可以要求隐藏测试和资源限制，合同任务可以要求金额、引用、版本和状态全部满足。成功事件不清晰，预算曲线就没有稳定含义。

在比较策略前先固定任务集、模型 revision、工具权限、成功定义、数据切分、预算口径和评测器。成功事件要能被独立检查，例如答案等价、测试通过或引用支持，而不是模型自称完成。基线至少包含直接回答和固定预算策略，否则无法判断额外计算是否真的带来收益。

### 7.14.2 比较预算而不是只比较模式名称

`search`、`thinking`、`ultra` 这些名称不能直接比较。应记录每个策略的 token、模型调用、verifier、工具、搜索深度、并行度、缓存、p95 延迟和金钱成本。

### 7.14.3 保存候选全集和路由决策

只保存最终答案，无法知道失败来自候选生成、评分、剪枝、路由还是终局合并。实验日志应保留候选、分数、停止原因、工具观察、预算变化和失败类型。

实验要保存完整候选、路由决定和停止原因，而不只是最终答案。候选记录包括生成配置、工具事件、验证器分数和选择理由；路由记录包括任务特征、预算变化、升级/降级原因和实际消耗。这样出现退化时才能判断是候选覆盖不足、选择器错误还是路由器把任务分错。

### 7.14.4 画完整曲线

对固定预算和自适应路由分别画准确率—成本、准确率—延迟、成功率—token、hard slice 准确率和单位成功成本曲线。曲线上的每个点都应说明候选数量、最大长度和 verifier 版本。

### 7.14.5 做路由反事实

把同一个请求强制送到 direct、self-consistency、verifier 和 search，比较它在不同策略下的结果。这样可以评估路由器是否把真正需要高预算的请求正确升级。

### 7.14.6 检查收益是否来自独立信息

对多候选做语义去重、错误相关性和证据来源分析。若质量提升只来自更多重复候选，系统对 prompt、温度和生成器升级可能很脆弱。

新增计算可能只是让模型反复使用同一证据，也可能真的带来新检索、新测试或新候选。要判断收益是否来自独立信息，可以比较“只增加 token”与“增加一次独立工具/验证”的消融，检查新证据是否改变答案或验证结果。若没有新信息，长思维链的收益可能只是格式或重复采样。

## 7.15 安全与权限

高预算不等于高权限。多次生成、多个 Agent 和更多工具调用会扩大提示注入、数据泄露、错误动作和日志暴露的表面积。

执行代码时使用沙箱；访问网页和文档时把外部内容当作不可信数据；对数据库和付款使用事务草稿；对删除、权限变更和外部通信保留人工确认。路由器只能选择预算，不能授予权限。

高风险任务还需要独立的规则和结果验证。一个高预算模式如果仍然无法确认金额、账户或合同版本，应返回不确定或转人工，而不是因为“已经想了很久”就交付。

推理轨迹和多 Agent trace 可能包含隐私、密钥、合同和源代码。日志采集要做最小化、脱敏、访问控制和保留期限管理。

## 7.16 小练习

### 练习一：预算向量

为数学、代码、合同和普通事实查询分别设计 `(K,L,D,V,U,H)`，说明每个维度为什么不同。

### 练习二：候选覆盖和选择

构造一个候选集合，其中至少有一个正确答案，但最高 verifier 分数属于错误答案。计算 $A_{\mathrm{exist}}$ 和 $A_{\mathrm{select}}$，解释两者差别。

### 练习三：边际收益

给出四个预算点的准确率和成本，计算相邻预算区间的边际收益，并判断在哪个点继续增加预算不再划算。

### 练习四：动态停止

为一个代码修复任务设计三个停止条件：测试通过、工具异常和预期收益低于成本。说明它们分别需要哪些可观察变量。

### 练习五：路由器评估

构造一个路由混淆矩阵，分别统计把难题降级和把简单题升级的代价。说明为什么不能只报告平均准确率。

### 练习六：multi-agent 账本

设计一份记录，包含 worker、工具、权限、输入输出 token、冲突、重试和最终验证结果。指出哪些字段对于复盘预算浪费最重要。

### 练习七：运行 demo

把 `adversarial_math` 的 `search` 策略改为正确，观察 adaptive 的准确率和单位成功成本；再把一个简单请求改为错误，观察高预算浪费如何变化。

## 7.17 本章总结

推理时计算扩展是在模型参数固定后，通过更多生成、采样、验证、搜索、工具或协调计算提高任务质量。它不是“越多越好”，而是一个按请求和风险分配资源的问题。

候选数增加主要改善覆盖，verifier 和程序改善选择，搜索改善中间探索，工具提供外部约束，动态路由把预算集中给值得升级的请求。每条路线都有不同的相关错误、延迟、成本和安全边界。

质量曲线、边际收益、候选存在率、最终选择准确率、p95 延迟、单位成功成本和 hard slice 是理解推理时计算的基本指标。必须把生成失败、选择失败、路由失败和工具失败分开归因。

产品中的 effort、thinking level、deep research 或 multi-agent 等词，应当先还原为可观察的预算和系统行为；没有公开证据时，不要把产品档位写成确定的内部算法。

最终，推理时计算系统需要做到三点：知道什么时候继续计算，知道什么时候停止，知道什么时候证据不足应当拒绝交付或转人工。

下一章将进入数学推理训练，讨论数据构造、过程与结果监督、数学验证器和训练评估之间的关系。

## 7.18 资料索引

1. Charlie Snell et al., *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*, ICLR 2025，[arXiv v1](https://arxiv.org/abs/2408.03314v1)。
2. Bradley Brown et al., *Large Language Monkeys: Scaling Inference Compute with Repeated Sampling*, [arXiv v3](https://arxiv.org/abs/2407.21787v3)。
3. Mohsen Hariri et al., *Test-Time Scaling in Reasoning LLMs: Inference Regimes, Evaluation, and Reproducibility*, [arXiv 预印本 v2](https://arxiv.org/abs/2608.04001v2)。
4. Zhiyuan Zhai et al., *Adaptive Test-Time Compute Allocation for Reasoning LLMs via Constrained Policy Optimization*, [arXiv 预印本 v1](https://arxiv.org/abs/2604.14853v1)。
5. Shunyu Yao et al., *Tree of Thoughts: Deliberate Problem Solving with Large Language Models*, NeurIPS 2023，[arXiv v2](https://arxiv.org/abs/2305.10601v2)。
6. Xuezhi Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models*, ICLR 2023，[arXiv v4](https://arxiv.org/abs/2203.11171v4)。
7. Karl Cobbe et al., *Training Verifiers to Solve Math Word Problems*, [arXiv v2](https://arxiv.org/abs/2110.14168v2)。
8. Mark Chen et al., *Evaluating Large Language Models Trained on Code*, [arXiv v2](https://arxiv.org/abs/2107.03374v2)。
9. Hugging Face H4, [Scaling Test-Time Compute with Open Models](https://huggingface.co/spaces/HuggingFaceH4/blogpost-scaling-test-time-compute), 作者团队的公开复现实验说明；模型和数据配置只支持该次实验，不是生产通用方案。

来源按论文或预印本的固定版本标注。正文中的实验结论保留其任务、模型、预算和评估设置；本章曲线、成本和代码样本是教学构造，不能代替目标系统复测。

## 本章面试题

**Q1：推理时计算为什么可能提高质量？**
回答要点：额外计算可以增加候选覆盖、延后决策、调用工具获得外部信息、给难题更多尝试，或运行验证器筛选。收益不是来自 token 数量本身，而是来自新候选、新证据或更好的选择。若候选高度相关、评分器不可靠或工具没有新信息，更多计算只会增加成本。

**Q2：怎样表示请求预算和质量—成本曲线？**
回答要点：预算至少拆成推理 token、工具调用、验证次数、时间和副作用额度等向量，不同单位不能直接相加。固定任务分布下测不同预算点的成功率、单位成功成本和 p95 延迟，画出质量—成本曲线，找边际收益拐点，而不是把所有请求推到最高预算。

**Q3：Long CoT、Self-Consistency、Best-of-N、搜索和工具循环各增加什么计算？**
回答要点：Long CoT 增加单条轨迹的中间生成；Self-Consistency 增加独立候选并聚合；Best-of-N 增加候选后用评分器选择；搜索增加状态扩展和回溯；工具循环增加外部观察和验证；反射循环增加自我批评轮次。它们的收益依赖不同瓶颈，不能混称为“更多推理”。

**Q4：pass@k 为什么不是最终交付成功率？**
回答要点：pass@k 只说明候选池中至少有一个正确解的概率，不包含选择器能否在预算内找到并交付它。最终成功率等于候选覆盖乘以选择正确率，再受工具执行、权限和超时影响。评估要同时报告 pass@k、选择准确率和端到端任务完成。

**Q5：自适应预算应根据哪些信号调整？**
回答要点：可用历史失败率、任务类型、候选分歧、验证器结果、新证据、工具错误、剩余时间和风险等级。升级要有触发原因和硬上限，降级或停止要基于无进展、重复状态或验证失败。模型自报置信度只能作为候选信号，需校准后使用。

**Q6：并行候选和串行工具循环在延迟上有什么不同？**
回答要点：并行候选可以同时生成，但受 GPU 容量、批处理和队列影响，端到端延迟不一定按候选数线性增长；串行工具循环每一步都依赖上一步观察，延迟更受工具和网络影响。评估要报告 p50/p95/p99、TTFT、总时长和并发容量，不能只看平均准确率。

**Q7：Multi-Agent 或程序化 workflow 什么时候值得？**
回答要点：当任务能拆成可并行、信息互补或需要不同角色验证的子任务时，多路径可能带来新证据；固定、可重复的读取、测试和审批适合程序化 workflow。若子任务高度相关、共享同一错误或需要频繁协调，增加 Agent 只会增加通信和合并成本。

**Q8：2026 年在线 rollout 剪枝对推理时计算有什么启发？**
回答要点：Xu 等人的《Prune as You Generate》(arXiv:2603.24840v1, 2026) 用轻量质量头预测部分 rollout 的成功概率，在线剪掉低质量候选并重批剩余轨迹；论文在 Qwen-3 和 LLaMA-3.2 1B—8B、GRPO/DAPO 设置中报告平均准确率提高 2.30—2.99、最高 1.7 倍训练加速，以及测试时扩展最高 +8.33 准确率。它说明选择质量头可以提前分配计算，但结果绑定模型、数据和训练设置，未独立复现。
