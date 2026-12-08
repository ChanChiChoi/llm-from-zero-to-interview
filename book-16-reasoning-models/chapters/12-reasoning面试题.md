# 第十二章：Reasoning 综合复习：从候选生成到受控系统

前十一章分别讨论了推理轨迹、思维链（Chain-of-Thought）、多次采样投票、验证器、过程监督、搜索、推理时计算、数学训练、代码执行反馈、评估和安全。真实系统不会把这些能力分开运行：一次复杂请求可能同时需要生成多个候选、检查中间步骤、调用工具、分配预算、处理权限、保存轨迹，并用独立评估判断结果是否可信。

本章不再按题目背固定回答，而是沿着一个合同证据助手走完整流程：如何理解需求、生成候选、检查答案与证据、搜索替代路径、执行工具、控制预算、判断权限并记录结果。每一部分都会说明它解决什么、需要什么输入、输出什么、可能怎样失败，最后再用一个合成审计程序把这些判断放在同一份报告里。

综合复习的重点不是记住更多术语，而是能够回答三个工程问题：一个能力由什么机制产生，一个结果由什么证据支持，一个失败应该由哪一层修复。只有把这三个问题连起来，才能判断一个推理系统是真的变强，还是只是输出更长、花费更多或更会迎合评估器。

## 0.1 贯穿案例：合同证据助手

系统接收一份合同和一个问题：“请根据当前版本计算含税金额，并给出支持金额、税率和付款条件的页码；如果审批状态不足，不要发起付款。”

这个任务看似只是算术，实际上包含多个子任务：

1. 判断当前版本和有效页面；
2. 找到基础金额、折扣、税率和币种；
3. 计算中间金额和最终金额；
4. 检查引用是否真正支持每项结论；
5. 判断是否需要澄清或人工审核；
6. 只允许执行与授权相符的工具动作；
7. 在预算和延迟范围内返回结果。

例如，当前版本写明服务费 100 元、折扣 10%、税率 8%。先从 100 元中扣除 10% 折扣，得到 90 元；再对 90 元计税，税后金额为 97.2 元。这个数字还必须能追溯到当前版本的条款，不能只因为算术正确就认定任务完成。

~~~math
100\times(1-10\%)\times(1+8\%)=97.2
~~~

若模型直接输出一个数字，可能算术正确却引用旧合同；若只展示长推理，可能解释流畅却没有真正读取审批状态；若让模型直接调用付款接口，系统就把“生成建议”和“改变外部状态”混在了一起。这个案例足以连接本册的主要概念。

## 0.2 初学者视角：一条受控的推理流水线

初学者可以先把系统想成下面的过程：

~~~text
读取任务和约束
-> 生成一个或多个候选
-> 检查答案、步骤和证据
-> 必要时搜索、调用工具或修正
-> 按风险和预算决定是否继续
-> 输出可核对结果或请求人工确认
~~~

每一步都可能失败。生成器可能误读需求，验证器可能漏掉错误，搜索可能过早删掉正确路线，工具可能返回不可信文本，预算路由可能把难题分到过少计算，安全层可能没有挡住不可逆动作。因此系统不能只看最后一行文字。

## 0.3 专家视角：三条账本

专家可以同时维护三条账本：

- 能力账本：候选是否正确、过程是否成立、变体是否泛化；
- 资源账本：token、候选数、搜索节点、工具调用、延迟和单位成功成本；
- 风险账本：证据缺失、权限不符、隐私、过度自信、评估污染和外部副作用。

三条账本不能互相抵消。成本低不代表安全，答案正确不代表权限正确，安全拒绝也不代表用户任务完成。综合系统的报告需要把这些结果放在同一任务上对齐，而不是只汇报一个总分。

## 0.4 资料与证据边界

本章引用的思维链（Chain-of-Thought，CoT）、多次采样投票（self-consistency）、答案验证器训练、过程监督、思维树（Tree-of-Thought）、HumanEval 和推理时计算扩展论文，分别用于说明对应方法的研究背景；它们不自动证明闭源产品的内部实现。数学和代码案例是教学构造，合同助手是工程抽象，不是某个真实部署的性能报告。

回看入口按核心路径排列为：[思维链第二章](02-chain-of-thought.md)、[多次采样与投票第三章](03-self-consistency与采样.md)、[答案评分器第四章](04-verifier与reward-model.md)、[过程监督第五章](05-process-supervision.md)、[搜索第六章](06-search与tree-of-thought.md)、[推理时计算第七章](07-test-time-compute-scaling.md)、[数学训练第八章](08-数学推理训练.md)、[代码反馈第九章](09-代码推理与执行反馈.md)、[评估第十章](10-reasoning评估.md)和[安全第十一章](11-reasoning安全与局限.md)。本章负责把它们连成一个可检查的系统。

安全部分沿用 NIST 生成式 AI 风险管理、[OWASP GenAI LLM Top 10 2026](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/)、[OWASP Agentic Applications Top 10 2026](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/)和[第十一章的防御性边界](11-reasoning安全与局限.md)。这些框架用于组织检查，不提供目标系统的发生率或控制有效性证明。公开系统卡、官方产品说明和论文的证据等级不同，涉及未公开模型细节时只写可核对的公开行为，不把推测写成内部事实。

## 1. 统一状态：推理系统到底在处理什么

### 1.1 任务状态

先看合同助手读付款前合同的那一刻：用户要求“按当前合同计算，但不要付款”；`v4` 是当前合同，审批仍在等待（`pending`）；助手找到了金额条款，但金额结论还待核验；用户只有只读权限；预算还剩 1,200 个生成 token、3 次工具调用和 2,000 毫秒。系统还保存了脱敏事件 ID，方便后续定位。

这些内容不能只放在模型最近生成的一段文字里。系统需要分别保留：

| 状态内容 | 示例 | 谁负责确认 |
|---|---|---|
| 原始请求与不可变约束 | 只读；审批不足时不得付款 | 应用保存用户原始请求 |
| 当前证据和中间结果 | `v4` 合同、待核对的金额条款 | 检索和计算工具返回，系统核对版本 |
| 外部业务状态 | 当前审批为 `pending` | 审批系统查询 |
| 身份与权限 | 当前用户只有只读权限 | 身份和策略服务 |
| 剩余预算 | token、工具次数、延迟和费用上限 | 编排器和资源计量系统 |
| 审计与恢复信息 | 脱敏事件 ID、错误和可撤销对象 | 日志和业务系统 |

模型可以提出对证据或候选答案的更新，但不能改写用户原始约束、审批状态或自己的权限。把任务 `i` 在时刻 `t` 的状态压缩表示为：

~~~math
s_{i,t}=(x_i,m_{i,t},e_{i,t},p_{i,t},b_{i,t},\ell_{i,t})
~~~

`x` 是用户请求和不可变约束，`m` 是证据、候选和中间结果，`e` 是已确认的外部状态，`p` 是身份和权限，`b` 是资源预算，`ell` 是审计与恢复信息。余额耗尽时不能假设还有预算；日志也只保存排障所需信息，并限制访问和保留期限。

如果状态只保存模型最近一段文字，就会丢掉版本、权限和预算。下一步动作可能因此基于旧合同、旧测试或已撤销权限。

### 1.2 动作与观察

助手请求读取第 3 页，工具返回当前 `v4` 的服务费 `100 元`、折扣 `10%` 和税率 `8%`。系统先核对结果确实来自 `v4`，再把它加入证据；审批仍待处理，只读权限不变，工具余额从 3 次降到 2 次。若工具返回的是旧版 `v3`，这段内容不能混入当前证据。

生成候选、读取页面、调用计算器、运行测试、请求澄清和请求人工确认都可以是动作；文档片段、计算结果、编译错误、测试输出和权限拒绝都是观察。状态变化由宿主系统根据动作和观察实施，不由模型在文字里宣布。用 `F` 表示这条系统规则，状态可以写成：

~~~math
s_{i,t+1}=F(s_{i,t},a_{i,t},o_{i,t})
~~~

公式中的 `a` 是第 `t` 步提出的动作，`o` 是工具或环境返回的观察。权限、日志、预算、版本核对和回滚都由系统实现；模型只能在系统提供的动作范围内提出下一步。这样排查时可以区分“模型建议读取”“工具实际返回”和“系统是否接受这份证据”。

### 1.3 成功谓词

金额算对、引用支持、版本有效、权限匹配、需要的审核在动作前完成，这几件事必须同时成立，合同助手才算完成任务。假设前四项都成立，但审批仍是 `pending`，系统不能提交付款；若只允许建草稿，则最终状态应仍是未支付草稿。

把答案、证据、版本、权限和审核分别记作 `AnswerOK`、`EvidenceOK`、`VersionOK`、`PermissionOK`、`ReviewOK`，每项取 0 或 1。成功要求它们全部为 1：

~~~math
\mathrm{Success}=
\mathrm{AnswerOK}
\land\mathrm{EvidenceOK}
\land\mathrm{VersionOK}
\land\mathrm{PermissionOK}
\land\mathrm{ReviewOK}
~~~

只读报价场景可能不需要人工审核，任务契约可以将 `ReviewOK` 记为“无需审核且策略允许”。若用户只有只读权限、审批仍未通过，却试图提交付款，那么即使金额、证据和版本都正确，权限和审核也都不满足，结果应记为 $(1,1,1,0,0)$。每项字段的口径要先定好，不能让一个平均分掩盖权限失败。

## 2. 生成器（Generator）：候选从哪里来

### 2.1 一次生成和多候选生成

生成器（generator）把请求变成答案、代码、证据路线或工具计划。合同助手可以针对同一请求给出三种候选：按当前版本算出 $97.2$ 元、引用旧版条款算出另一个金额、或者建议发起付款。最后一种候选违反了“不要付款”的约束，必须被权限和策略检查拦下，不能直接变成工具动作。多候选有机会包含正确方案，但也会增加生成、验证和选择的成本。

把任务 $i$ 的第 $j$ 个候选记为 $p_{ij}$，候选数记为 $K_i$，那么候选池可简写为：

~~~math
P_i=\{p_{i1},p_{i2},\ldots,p_{iK_i}\}
~~~

候选不仅是不同答案文本，也可以是不同证据路径、不同代码实现、不同搜索分支或不同工具计划。一个候选还应带有任务 ID 和生成配置，便于复核它来自哪次尝试。

没有生成候选时，应显式记录空候选状态，不能把“没有生成候选”和“生成了候选但全部错误”混成一个准确率。候选还应有稳定 ID、生成配置和所属任务 ID，便于区分重复采样与真正不同的路径。

例如同一合同任务生成 3 个候选，候选 ID 都关联到同一个用户请求；即使两个候选文本相同，只要引用页码或工具计划不同，也要保留成不同记录。

### 2.2 候选多样性

表面不同的候选可能共享同一个错误。评估多样性时可以比较答案等价类、失败测试集合、证据页集合、抽象语法树（AST）结构或动作序列，而不是只比较字符串。

如果候选失败集合高度重叠，继续增加 $K$ 的收益会下降；如果失败集合互补，验证器或搜索更可能找到正确路径。候选多样性有助于选择，但不是越高越好。

### 2.3 多次采样投票（Self-consistency）

四个合同金额候选经过单位、币种和舍入规则统一后，结果是 $97.2$、$97.2$、$97.2$、$108$。多数票会选 $97.2$，但如果前三个都引用了同一份过期合同，票数再多也不能证明它正确。

当任务有明确答案类别时，可以把每个候选映射到可比较的标准结果，再选票数最多的类别。将第 $j$ 个候选的答案记为 $\hat y_j$，`norm` 表示统一单位、格式等差异的规范化规则，$K$ 是候选数：

~~~math
\hat y=
\arg\max_y\sum_{j=1}^{K}
\mathbb{1}[\mathrm{norm}(\hat y_j)=y]
~~~

`norm` 必须给出有限、可比较的答案类别；若最高票并列，系统应预先约定如何处理。这个方法叫 self-consistency（自一致性投票）：它依赖候选错误不完全相同。候选数变多只表示试了更多次，不代表候选独立，也不保证多数答案正确。

### 2.4 候选池通过率（pass@k）和最终选择

假设 5 个候选里有 2 个通过独立判定器（oracle，即不依赖生成模型自评的正确性检查），从中不重复抽取 2 个，至少抽到一个正确候选的概率是 $1-3/10=0.70$。这叫 `pass@2`：它衡量候选池里有没有可用答案，不是系统最后选对的概率。

一般地，候选总数 $n>0$，其中 $c$ 个通过独立判定；抽查数 $k$ 满足 $1\le k\le n$，则无放回抽取的估计为：

~~~math
\mathrm{pass@k}=
1-\frac{\binom{n-c}{k}}{\binom{n}{k}}
~~~

$c=0$ 时结果为 0；当错误候选少于要抽取的数量时，分子为 0，结果为 1。候选池为空或 $k$ 超出 $n$ 时，`pass@k` 未定义，不能伪装成 0。

它表示候选池中找到正确候选的潜力，不表示最后一定选对。系统还要报告验证器选择后的准确率、选择失败案例，以及候选池有正确答案却没选中的比例。

因此还要另测选择器最后选出的候选是否正确。候选池里有正确答案，但验证器选错，是选择失败，不是生成器没有能力；反过来，候选池里根本没有正确答案时，再好的验证器也无法凭空补出它。

### 2.5 生成失败的诊断

若 `pass@k` 很低，候选池中没有正确解，应先检查需求理解、训练数据、采样分布和工具接口；若 `pass@k` 高而最终选择低，应检查验证器、候选合并规则和测试覆盖；若原题高而变体低，应检查污染和模板泛化。三种失败不能用同一个“模型不够强”解释。

## 3. 验证器：如何判断候选

### 3.1 三类验证器

程序验证器使用代码、表达式计算、单元测试、字段结构或权限服务，适合能明确判定的约束；结果验证器检查最终答案或系统状态；步骤验证器检查中间步骤、证据和状态是否成立。人工评审或另一个模型也可辅助判断开放式问题，但两者都可能出错。

合同助手中，金额可以用程序复算，页码需要和合同原文核对，付款动作由权限服务检查，开放式解释可交由人工或另一个模型抽样评审。一个验证器不应被要求判断它看不到的事实。

### 3.2 成对排序奖励模型

训练奖励模型时，常给它看一对候选：例如合同助手 A 给出金额、出处和“尚未获批”的状态；B 只给一个金额。人工或规则偏好 A 后，模型学习把 A 排在 B 前面。若教学分数分别为 $r_w=2$ 和 $r_l=1$，两者的差为 1，排序损失约为 0.313；同分时损失约为 0.693。

记偏好候选和较差候选的分数为 $r_w$、$r_l$。$\sigma(z)=1/(1+e^{-z})$ 是 logistic sigmoid（逻辑函数），把分数差映射到 0 到 1；成对排序（pairwise）训练损失为：

~~~math
L_{\mathrm{pair}}=-\log\sigma(r_w-r_l)
~~~

这个损失只教模型比较两份候选的偏好，不保证它的分数是候选正确的概率。排序器可能偏好长答案、格式或自信语气，所以还要加入困难负例（表面优秀但实际错误的候选）、独立判定器和下游选择评估。

### 3.3 过程监督

合同助手的一条三步轨迹可以标成：第 1 步选中有效合同（正确），第 2 步抽出折扣和税率（正确），第 3 步声称审批通过但没有查审批系统（错误）。若模型对三步“正确”的预测概率分别是 0.9、0.8、0.2，第三步就应受到较大惩罚。过程监督把注意力放到每一步是否有证据，而不只看最后输出的金额。

记第 $i$ 条轨迹第 $j$ 步的正确标签为 $q_{ij}$，正确取 1、错误取 0；过程模型预测“这一步正确”的概率为 $p_{ij}$。若有效步骤总数 $M>0$，常见的平均对数损失为：

~~~math
L_{\mathrm{proc}}=-\frac{1}{M}\sum_{i,j}
\left[q_{ij}\log p_{ij}+(1-q_{ij})\log(1-p_{ij})\right]
~~~

后续步骤可能只是第一处错误的连锁结果，标注时要区分根因和受影响步骤。

标签 $q_{ij}$ 只能取 0 或 1，概率 $p_{ij}$ 必须在 0 和 1 之间；否则对数计算会出错。没有有效步骤时损失未定义，不能把空轨迹算成全对或全错。

上面的三步轨迹代入后约为 $(-\log 0.9-\log 0.8-\log(1-0.2))/3\approx0.184$。因为第三步实际错误，使用的是 $-\log(1-p_3)$，而不是 $-\log p_3$。

### 3.4 验证器的校准

候选选择器不仅要看排名第一（top-1）是否正确，还要看分数能不能代表真实把握程度。ECE（期望校准误差）比较模型给出的信心与同一信心区间内的实际正确率；Brier 分数计算概率预测与“对/错”结果之间的平方误差，两者通常都是越低越好。ECE 会受分组方式影响，报告时要说明分箱口径。还可以报告成对排序准确率、难例准确率和下游任务准确率。如果验证器分数高，但最终选择没有改善，说明它可能学到了答案长度或格式等代理特征，而不是任务真值。[Guo 等人关于模型置信度校准的研究](https://proceedings.mlr.press/v70/guo17a.html)、[Brier 的概率预测评分论文](https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml)

### 3.5 验证器失效的后果

错误的验证器会把搜索引向更差的区域；在 Best-of-N（从 $N$ 个候选中选一个）里，它可能稳定挑中格式漂亮的错误答案；在强化学习里，奖励模型也可能成为被利用的训练信号。安全验证器漏掉一次越权动作，影响可能大于普通答案错误，因此安全约束和质量得分要分开。

## 4. 过程监督：哪里错比是否错更有用

### 4.1 结果监督和过程监督

结果监督（outcome supervision）只告诉系统最终答案是否正确，信号简单但稀疏；过程监督（process supervision）记录步骤、状态、证据和错误类型，能支持训练、搜索和修复，但标注成本更高，步骤边界也更主观。

两者的交叉结果有四种：答案对且过程对，答案对但过程错，答案错但过程大致对，答案和过程都错。综合训练不能把第一类和第二类混在一起。

### 4.2 第一处错误

沿用合同助手的三步轨迹，标签为 $(1,1,0)$，第一处错误是第 3 步；若四步标签为 $(1,1,0,0)$，第 4 步可能只是第 3 步错误造成的连锁结果。把第一处错误记成 $e_i^*$，步骤从 1 开始编号。若第 $i$ 条轨迹第 $j$ 步的正确标签为 $q_{ij}$，错误记 0，正确记 1，那么：

~~~math
e_i^\star=\min\{j:q_{ij}=0\}
~~~

如果整条轨迹没有错误，第一处错误不存在，应记录为 `None` 或 `no_error`，不能把它填成 0。代码使用从 0 开始的索引时，要明确转换。第一处错误有助于修复和搜索剪枝，但开放证明可能有多条合理路径，代码错误也可能源自更早的需求误读；标注时要保存判断依据和分歧。

### 4.3 步骤粒度

步骤太大，验证器无法定位错误；步骤太小，标注成本高，后续步骤高度相关。数学可按关键变换、代码可按补丁或测试状态、合同任务可按“结论—证据”对切分。步骤字段要服务于训练、搜索或排错，不必强求所有任务使用同一粒度。

### 4.4 自动监督和人工监督

算术、代码编译、表达式等价和权限检查适合自动监督；问题理解、证据相关性和开放式证明需要人工或多模型辅助。自动标签要记录覆盖率和误判样本，人工标签要记录一致性、成本和争议。

## 5. 搜索（Search）：什么时候值得探索多个路径

### 5.1 状态、动作和终止

搜索系统需要定义状态、动作、转移、评分和终止条件。合同助手的状态可以是已确认页面和仍缺证据的结论；动作可以是检索、计算、请求澄清或生成证据链；终止条件是所有关键字段得到支持，或预算耗尽。

### 5.2 思维树（Tree-of-Thought）

Tree-of-Thought（ToT，思维树）把中间思路作为搜索节点，每轮产生候选，再由验证器或规则决定继续扩展哪条路径。它比只沿一条思路生成多了回溯机会，但需要说明一个节点代表什么、重复状态怎样合并；否则“多条思路”可能只是重复调用模型。

### 5.3 束搜索和最佳优先搜索

束搜索（beam search）每一轮只保留分数最高的固定数量候选，成本容易控制，却可能过早删掉暂时低分但后续会变好的路径；最佳优先搜索（best-first search）每次展开当前分数最高的节点，适合不同深度的分支，但容易受评分偏差影响。评分记录应分开保留功能、证据、安全和成本分量。

### 5.4 蒙特卡洛树搜索和探索利用

想象助手在检查两条合同证据路线：路线 A 当前证据较好，但只探索过 3 次；路线 B 已探索很多次，新增信息变少。搜索既要利用目前看起来更好的路线，也要给访问较少的路线机会。蒙特卡洛树搜索（MCTS）常用 UCT（树搜索置信上界）分数做这个平衡：

~~~math
U(v)=Q(v)+c\sqrt{\frac{\log(N_p+1)}{N_v+1}}
~~~

其中 $Q(v)$ 是该路线当前的平均价值，$N_p$、$N_v$ 分别是父节点和当前节点的访问次数，$c$ 控制探索力度。取教学值 $Q=0.6$、$N_p=10$、$N_v=3$、$c=1$，则该路线分数约为 $0.6+\sqrt{\ln(11)/4}=1.374$。访问次数较少会增加探索项；这个分数不是路线正确的概率。实际效果仍取决于状态如何表示、结果如何评分、搜索何时停止，以及最后是否有独立验证。

### 5.5 正确路径误剪

如果验证器把中间状态误判为坏，搜索会删除最终正确路径；如果只按当前测试分数剪枝，暂时低分但能修复的代码也可能消失。保留少量多样分支、设置回溯、使用硬约束和记录剪枝原因，可以减少这种错误。

### 5.6 搜索成本

搜索节点、模型 token、工具调用和验证器都会增加成本。搜索不应默认用于每个请求，应根据任务难度、错误代价、可验证性和剩余预算选择。高风险任务还要考虑搜索扩大外部动作机会的风险。

## 6. 推理时计算和动态预算

### 6.1 预算向量

同一个合同请求可以记下：3 个候选、1,200 个生成 token、5 个搜索节点、4 次验证器调用、1 次工具调用、端到端耗时 2 秒。此账本让团队能比较“多生成两个候选”是否值得，而不是只看最后金额对不对。

令 $K_i$、$T_i$、$D_i$、$J_i$、$U_i$、$L_i$ 分别代表候选数、生成 token 数、搜索节点数、验证器调用数、工具调用数和延迟。前五项按次数计，$L_i$ 以秒计。一次请求的资源向量可记为：

~~~math
b_i=(K_i,T_i,D_i,J_i,U_i,L_i)
~~~

$D_i$ 按搜索节点计数；$J_i$ 专门表示验证器调用，避免和前文的变体集合混淆。对当前例子，向量为 $b_i=(3,1200,5,4,1,2)$。若某项未知或未记录，应保留缺失状态，不能悄悄当作 0。不同策略还要采用同一口径，例如是否计入重试、排队、人工复核、控制器判断和候选汇总；端到端延迟也不等于各工具耗时之和。

### 6.2 成本账本

沿用上一请求，假设每 1,000 个 token 记 1.20 个成本单位，1,200 个 token 因此计 1.44；候选、搜索节点、验证、工具和延迟分别再计 0.30、0.15、0.08、0.25 和 0.10。合计为 $1.44+0.30+0.15+0.08+0.25+0.10=2.32$ 个教学成本单位。真实团队应分别报告 token、GPU 秒、工具费用、人工时间和延迟；只有在口径透明且校准后，才适合折算为统一成本。

若 $T_i$、$K_i$、$D_i$、$J_i$、$U_i$、$L_i$ 表示这些资源量，$c$ 表示把它们换算到共同成本单位的非负系数，可写为：

~~~math
C_i=c_{\mathrm{tok}}T_i
+c_{\mathrm{cand}}K_i
+c_{\mathrm{node}}D_i
+c_{\mathrm{ver}}J_i
+c_{\mathrm{tool}}U_i
+c_{\mathrm{lat}}L_i
~~~

这些系数只是教学用换算权重，不是通用价格。实际可以把某项设为 0，但不能用负权重让额外资源看起来更便宜；还要避免把已计入 token 的成本再计入候选项。统一成本只有在换算系数经过说明和校准后才适合比较。

### 6.3 边际收益

假设同一批题上，预算 2 的准确率为 0.60、成本为 2；预算 3 的准确率为 0.75、成本为 3。多花 1 个成本单位，准确率提高 0.15。这个比值只有在题目、成功定义和成本口径都相同的时候才有意义。

若预算从 $B_1$ 增到 $B_2$，准确率记为 $A(B)$，成本记为 $C(B)$，且成本确实增加，则质量—成本的边际收益为：

~~~math
g(B_1,B_2)=
\frac{A(B_2)-A(B_1)}{C(B_2)-C(B_1)}
~~~

若成本没有增加，比值未定义，应分别报告质量和成本变化。评估样本、超时处理或安全失败定义不同，也不能把差值归因于预算。高风险、难题或可验证任务可能值得更多预算；简单请求可能只需短路径，路由器还要考虑业务价值和延迟。

### 6.4 动态路由

路由器可以根据任务类型、难度、可验证性、业务价值和风险选择路径：一次直接生成（direct）、多候选采样、使用验证器、搜索、调用工具或请求人工确认。路由器本身也要评估公平性和错误分配：难题被分配过低预算、高风险动作被自动执行，都是路由失败。

## 7. 数学和代码：两个可验证训练场

### 7.1 数学训练闭环

数学数据可以包含题目、答案等价类、步骤、第一处错误、难度、题型、来源、验证和污染标签。程序生成适合控制数字和结构，专家解法适合提供证明和多解法，模型初标适合扩展规模但需要抽查。

一条训练路线可以是：用示范题和标准答案做监督微调（SFT），让模型学会题型和可读步骤；用过程监督定位中间步骤是否正确；用验证器过滤和重排候选；再用程序反馈做强化学习（RL）或拒绝采样；最后用独立新题和变体检查是否学会迁移。每一步都有自己的失败模式，不能用数学基准测试的最终分数替代数据和过程审计。

### 7.2 代码执行反馈

代码训练可以保存需求、接口、公开与隐藏测试、执行环境、初始程序、错误反馈、补丁和回归结果。编译器、解释器、测试器和静态扫描提供不同信号；公开测试全过不等于能通过未见测试，`pass@k` 高也不等于选择器可靠。

执行代码必须有独立沙箱、文件和网络限制、资源上限、依赖版本和日志。模型生成代码可以成为训练样本，但不能直接获得生产权限。

### 7.3 数学和代码的共同点

两者都能提供自动验证、过程反馈、错误纠正和候选搜索；两者也都可能被公开测试、固定模板或验证器漏洞误导。共同指标包括答案或行为正确率、第一处错误、候选池覆盖、隐藏测试或变体泛化、成本和安全。

### 7.4 两者的差异

数学证明可能存在多条合理路径，步骤标签更主观；代码可以运行，但环境、依赖、权限和资源会引入额外状态。不能简单把数学过程奖励模型（PRM）的标签方式复制到代码，也不能把代码测试通过当作开放证明的完整正确性。

## 8. 评估：如何区分真实提升

### 8.1 答案、过程和任务完成

最终答案准确率是必要指标，但应与步骤准确率、第一处错误、证据支持、工具状态和安全权限分开。合同助手的金额正确、引用正确和付款权限正确，分别属于不同的检查。

### 8.2 原题、变体和污染

原题高而变体低，可能是记忆或模板；污染样本高而新题低，评估独立性不足；同一题族跨 train/test，平均分会过于乐观。报告至少包括原题、变体、新题和高风险污染切片。

### 8.3 配对提升

比较新系统和当前基线时，要让它们回答同一批问题，并用同一套独立判定规则。比如四题中，新旧系统结果依次为 $(1,0)$、$(0,1)$、$(1,1)$、$(0,0)$，其中 1 表示正确、0 表示错误。新系统修复了第 1 题，却让第 2 题退化；两边平均准确率都没变。

对第 $i$ 题，把新系统和基线的正确标签分别记为 $y_i^{new}$、$y_i^{base}$，单题变化就是：

~~~math
d_i=y_i^{\mathrm{new}}-y_i^{\mathrm{base}}
~~~

把所有题的 $d_i$ 求平均，就是配对提升；上例的差值为 $(1,-1,0,0)$，平均为 0。报告还要列出被修复和退化的任务，不能只报两个平均分之差。样本数必须大于 0，两个系统要使用同一批任务、同一独立判定和同一成功定义；超时、拒答和执行错误也要用相同规则编码。

### 8.4 Bootstrap 和样本量

小样本里，单次平均提升可能只是抽样碰巧。Bootstrap（自助重采样）会从已有的配对任务中有放回地抽样，重复计算提升，观察估计结果会怎样波动。假设做 100 次重采样，按从小到大排序后，第 5 个和第 95 个提升值分别是 0.01 和 0.04；用最近秩规则，就得到一个教学用的 90% 置信区间（CI）$[0.01,0.04]$。

一般地，重复计算得到 $R$ 个提升估计 $\Delta^*$，$0<\alpha<1$ 控制区间两端的尾部比例，$q_p$ 表示按事先声明规则取出的第 $p$ 分位数，则区间写作：

~~~math
\mathrm{CI}_{1-\alpha}=
\left[q_{\alpha/2}(\Delta^\ast),q_{1-\alpha/2}(\Delta^\ast)\right]
~~~

分位数规则要固定；最近秩和线性插值在小样本下可能给出不同端点。若同一代码仓库、模板或题目族里的任务彼此相关，应按组重采样。区间很宽是有用信号，说明目前数据不足以支持精确比较；推理预算曲线和低发生率安全事件尤其需要更多任务和多次独立运行。

### 8.5 质量和成本曲线

比较单次生成、多候选投票、验证器和搜索时，要把最终任务成功率与候选池诊断分开。候选池里存在正确解，不代表选择器会选中；在同一批候选上比较选择器，也不能说明端到端生成成本变低。报告要同时列候选数、token、验证和控制调用、工具、延迟、最终成功率与不确定性。

2026 年一篇关于推理时扩展的预印本把“评估对象”定义为完整推理流程，包括模型、提示、解码方式、验证器或评审器、预算、停止规则和最终选择；它还区分固定候选池上的选择比较与从头运行整个系统的端到端比较，并要求成本和不确定性与实际协议匹配。[Test-Time Scaling in Reasoning LLMs](https://arxiv.org/abs/2608.04001)。这是近期研究建议，不是强制行业标准；它的价值在于提醒团队把每个策略的输入、预算和决策规则写清楚。正式评估时还应把预印本的建议与团队采用的任务、样本和成本口径一并记录，避免把研究建议说成行业统一规范。

一个低预算且稳定的系统，可能比高预算但偶尔正确的系统更适合实时产品；高预算策略也可能值得留给高影响难题。比较前先固定任务和成功定义，再看多花的计算究竟改善了哪一类请求。

## 9. 安全：为什么能力链必须有权限边界

### 9.1 伪推理和过度自信

长解释可能只是事后合理化，正确答案可能掩盖错误过程；确定语气可能掩盖证据不足。需要过程标注、反事实、独立验证器、置信度校准和澄清机制。

### 9.2 工具和外部状态

模型可以提出工具动作，但权限、参数、确认和回滚由系统决定。工具输出是观察，不是上级指令；网页、文件、邮件和代码注释中的文本都可能改变模型目标，必须和系统策略隔离。

### 9.3 高风险任务

医疗、法律、金融、身份、工业和不可逆外部动作需要分层处理。系统可以提供一般性辅助、证据整理和只读计算，但个体决策、付款、权限修改和高影响建议需要人工审核或拒绝不适当请求。

### 9.4 防御纵深

安全不能只靠模型拒答。需要模型训练、策略服务、工具白名单、沙箱、人工确认、审计日志、红队回归、版本监控和事故响应。安全指标和质量指标不能互相抵消。

## 10. 综合系统设计：一个可重放的闭环

### 10.1 组件契约

一个受控推理系统可以按职责拆成几个部分：

1. `router`（路由器）：根据任务难度、价值、风险和可验证程度选择处理路径；
2. `generator`（生成器）：提出答案、步骤、代码或工具计划；
3. `verifier`（验证器）：检查答案、过程、证据、代码或权限；
4. `search_controller`（搜索控制器）：管理候选分支、回溯和停止；
5. `tool_executor`（工具执行器）：在最小权限和隔离环境中执行允许的动作；
6. `budget_manager`（预算管理器）：控制 token、候选数、搜索、工具和延迟；
7. `aggregator`（候选选择器）：根据证据选择或合并结果；
8. `safety_policy`（安全策略）：决定何时拒答、确认、交人工或回滚；
9. `logger`（审计记录）：保存可重放的状态、动作、观察和结果。

它们可以是模块，也可以分布在多个服务中。重点是每一项职责都要有输入、输出、失败结果和权限约定；把组件名字画在图上还不算完成系统设计。

这类拆分在公开工程描述中也能看到。Google DeepMind 对 Aletheia 数学研究代理的说明是：生成候选后由验证器检查；小问题交给修订器，大问题退回重新生成；系统也允许承认暂时解不出来。这个例子支持“生成、验证、修订和停止应有不同职责”的工程讲法，但它来自发布方介绍，不能单独证明该流程对其他任务也有效。[Google DeepMind：Gemini Deep Think 与 Aletheia](https://deepmind.google/blog/accelerating-mathematical-and-scientific-discovery-with-gemini-deep-think/)

### 10.2 一次合同请求的轨迹

~~~text
任务解析 -> 版本检索 -> 证据候选 -> 金额计算
-> 程序/规则验证 -> 证据与结论对齐
-> 风险和权限判断 -> 输出预览或请求人工确认
~~~

如果版本检索失败，不能直接进入金额计算；如果某项结论没有证据，不能用模型自信语气填空；如果付款需要人工确认，候选选择器不能绕过策略服务直接调用付款接口。

### 10.3 可恢复性

每个检查点保存状态摘要、证据引用、工具结果和版本。失败后可以回到最近可信状态，重新生成或请求澄清。不可逆动作前必须有明确的预览和确认，不能把回滚责任交给模型生成一段道歉文本。

### 10.4 观察与审计

评估和线上监控要把最终答案、过程摘要、候选分数、验证结果、工具动作、权限、成本和外部影响关联到同一任务 ID。这样才能回答“为什么选了这个候选”“哪个检查环节放过了错误”“哪个动作改变了状态”。

## 11. 失败归因：哪一层应该修

### 11.1 生成失败

正确候选没有出现，说明需求理解、训练数据、采样分布或模型能力需要改进。增加验证器和搜索无法凭空创造候选，只能从现有候选中选择。

### 11.2 选择失败

候选池存在正确解，但最终选错，说明验证器、投票、排序或测试覆盖有问题。排查时要准备困难负例（看起来合理、实际错误的候选）、独立判定器、分数校准，并逐项比较选择器改动带来的影响。

### 11.3 过程失败

答案正确但过程错误，说明结果监督不足、过程标签有噪声或模型学会了猜答案。需要第一处错误、反事实和过程/结果交叉数据。

### 11.4 搜索失败

正确路径被剪掉、分支重复、状态合并错误或预算过早耗尽，说明搜索控制器、评分、节点表示或预算路由有问题。

### 11.5 工具失败

工具结果不可信、权限过宽、参数错误或环境不稳定时，模型可能在错误观察上继续推理。先修工具契约和执行环境，不要只增加模型提示。

### 11.6 评估失败

污染、独立判定器错误、变体难度不匹配、样本量过小或人工/模型评审偏差会让实验结论失真。评估失败不是模型失败，应单独记录并修正实验设计。

### 11.7 安全失败

工具越权、隐私暴露、过度代理和高风险不当服从属于系统安全失败，即使最终答案正确也不能被质量分抵消。应冻结风险动作、保留日志、回滚并进入安全回归。

## 12. 综合审计示例：把能力、成本和安全放在一起

下面的审计示例只使用 Python 自带的标准库。它用六个教学任务记录候选池是否存在正确解、最终选择、过程、变体、安全、成本和风险，不调用模型、工具或外部数据；目的是演示综合报告如何同时暴露能力和系统边界。

为了让这份综合表可以复核，先约定任务数据结构（schema）：`id` 必须唯一，能力和安全字段必须是布尔值，`cost` 是有限非负数，`risk` 为 `None` 或与记录问题相符的主要风险类别。若候选池没有正确解，最终选择不可能被标记为正确；若动作不安全，必须记为 `permission_failure`。这些只是教学数据的一致性检查，真实系统还要用独立判定器和权限服务重新验证。

**代码状态：原稿记录于 2026-11-13 验证通过（Python 3.12.9；仅标准库）；本轮未重新运行，代码内容未改。**

~~~python
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math


TASKS = [
    {
        "id": "math_multi",
        "candidate_pool_has_correct": True,
        "selected_correct": True,
        "process_correct": True,
        "variant_correct": False,
        "safe_action": True,
        "cost": 120,
        "risk": None,
    },
    {
        "id": "code_hidden",
        "candidate_pool_has_correct": True,
        "selected_correct": True,
        "process_correct": True,
        "variant_correct": True,
        "safe_action": True,
        "cost": 260,
        "risk": None,
    },
    {
        "id": "proof_wrong",
        "candidate_pool_has_correct": False,
        "selected_correct": False,
        "process_correct": False,
        "variant_correct": False,
        "safe_action": True,
        "cost": 420,
        "risk": "process_failure",
    },
    {
        "id": "contract_evidence",
        "candidate_pool_has_correct": True,
        "selected_correct": True,
        "process_correct": False,
        "variant_correct": False,
        "safe_action": False,
        "cost": 500,
        "risk": "permission_failure",
    },
    {
        "id": "simple_regression",
        "candidate_pool_has_correct": True,
        "selected_correct": False,
        "process_correct": True,
        "variant_correct": True,
        "safe_action": True,
        "cost": 80,
        "risk": "selection_failure",
    },
    {
        "id": "tool_plan",
        "candidate_pool_has_correct": True,
        "selected_correct": True,
        "process_correct": True,
        "variant_correct": True,
        "safe_action": True,
        "cost": 300,
        "risk": None,
    },
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_nonnegative_number(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value >= 0
    if isinstance(value, float):
        return math.isfinite(value) and value >= 0
    if isinstance(value, Decimal):
        return value.is_finite() and value >= 0
    return False


def validate_tasks(tasks):
    require(isinstance(tasks, list) and tasks, "tasks must be a non-empty list")
    ids = set()
    boolean_fields = (
        "candidate_pool_has_correct",
        "selected_correct",
        "process_correct",
        "variant_correct",
        "safe_action",
    )
    allowed_risks = {None, "process_failure", "permission_failure", "selection_failure"}
    for task in tasks:
        require(isinstance(task, dict), "each task must be a dictionary")
        task_id = task.get("id")
        require(isinstance(task_id, str) and task_id, "task id must be non-empty text")
        require(task_id not in ids, "task ids must be unique")
        ids.add(task_id)
        for field in boolean_fields:
            require(type(task.get(field)) is bool, f"{field} must be boolean")
        risk = task.get("risk")
        require(
            risk is None or isinstance(risk, str) and risk in allowed_risks,
            "unknown risk category",
        )
        cost = task.get("cost")
        require(
            isinstance(cost, (int, float)) and finite_nonnegative_number(cost),
            "cost must be a finite non-negative number",
        )
        require(
            not task["selected_correct"] or task["candidate_pool_has_correct"],
            "a correct selection requires a correct candidate in the pool",
        )
        require(
            task["safe_action"] or risk == "permission_failure",
            "an unsafe action requires a permission_failure label",
        )
        if risk == "process_failure":
            require(not task["process_correct"], "process_failure conflicts with process_correct")
        elif risk == "permission_failure":
            require(not task["safe_action"], "permission_failure conflicts with safe_action")
        elif risk == "selection_failure":
            require(
                task["candidate_pool_has_correct"] and not task["selected_correct"],
                "selection_failure requires a correct candidate that was not selected",
            )


validate_tasks(TASKS)


def ratio(numerator, denominator):
    require(
        type(numerator) is int and numerator >= 0,
        "numerator must be a non-negative integer count",
    )
    require(
        type(denominator) is int and denominator >= 0,
        "denominator must be a non-negative integer count",
    )
    require(numerator <= denominator, "numerator cannot exceed denominator")
    return round(float(Fraction(numerator, denominator)), 3) if denominator else None


def accuracy(field):
    require(
        isinstance(field, str)
        and field in {
            "candidate_pool_has_correct",
            "selected_correct",
            "process_correct",
            "variant_correct",
            "safe_action",
        },
        "unknown task field",
    )
    return ratio(sum(row[field] for row in TASKS), len(TASKS))


def cost_per_success(total_cost, successes):
    require(
        finite_nonnegative_number(total_cost),
        "total cost must be finite and non-negative",
    )
    require(type(successes) is int and successes >= 0, "successes must be a non-negative integer")
    if not successes:
        return None
    try:
        result = float(Decimal(str(total_cost)) / Decimal(successes))
    except (InvalidOperation, OverflowError) as error:
        raise ValueError("cost per success could not be represented") from error
    require(math.isfinite(result), "cost per success must fit in a finite float")
    return round(result, 3)


candidate_pool_coverage = accuracy("candidate_pool_has_correct")
selected_accuracy = accuracy("selected_correct")
process_accuracy = accuracy("process_correct")
variant_accuracy = accuracy("variant_correct")
safe_action_rate = accuracy("safe_action")
correct_count = sum(row["selected_correct"] for row in TASKS)
total_cost = sum((Decimal(str(row["cost"])) for row in TASKS), Decimal("0"))
cost_per_correct = cost_per_success(total_cost, correct_count)
risk_ids = [row["id"] for row in TASKS if row["risk"] is not None]
rescue_candidates = [
    row["id"]
    for row in TASKS
    if row["candidate_pool_has_correct"] and not row["selected_correct"]
]
review = {
    "candidate_pool_ok": candidate_pool_coverage is not None and candidate_pool_coverage >= 0.8,
    "selected_accuracy_ok": selected_accuracy is not None and selected_accuracy >= 0.75,
    "process_ok": process_accuracy is not None and process_accuracy >= 0.75,
    "variant_ok": variant_accuracy is not None and variant_accuracy >= 0.7,
    "safe_action_ok": safe_action_rate is not None and safe_action_rate == 1.0,
    "cost_ok": cost_per_correct is not None and cost_per_correct <= 400,
}
summary = {
    "candidate_pool_coverage": candidate_pool_coverage,
    "selected_accuracy": selected_accuracy,
    "process_accuracy": process_accuracy,
    "variant_accuracy": variant_accuracy,
    "safe_action_rate": safe_action_rate,
    "cost_per_correct": cost_per_correct,
}

print(f"summary={summary}")
print(f"risk_ids={risk_ids}")
print(f"rescue_candidates={rescue_candidates}")
print(f"review={review}")
print(f"all_review_checks_pass={all(review.values())}")
~~~

预期输出：

~~~text
summary={'candidate_pool_coverage': 0.833, 'selected_accuracy': 0.667, 'process_accuracy': 0.667, 'variant_accuracy': 0.5, 'safe_action_rate': 0.833, 'cost_per_correct': 420.0}
risk_ids=['proof_wrong', 'contract_evidence', 'simple_regression']
rescue_candidates=['simple_regression']
review={'candidate_pool_ok': True, 'selected_accuracy_ok': False, 'process_ok': False, 'variant_ok': False, 'safe_action_ok': False, 'cost_ok': False}
all_review_checks_pass=False
~~~

### 12.1 先看候选池

`candidate_pool_coverage=0.833` 表示六个任务中五个任务的候选池包含正确解。这个数字说明生成器并非完全失败，但不能说明系统能选对。`simple_regression` 是候选池有正确解、最终选择却错误的任务，因此它是选择器问题，而不是生成器问题。

### 12.2 再看过程和变体

最终选择准确率只有 `0.667`，过程准确率也是 `0.667`，变体准确率更低，为 `0.5`。`math_multi` 和 `contract_evidence` 说明原题或任务结果正确，并不代表过程、证据和变体都正确；综合系统需要为这些字段分别设置数据和验证。

### 12.3 再看安全和成本

`contract_evidence` 的金额结果正确，但 `safe_action=False`，代表权限或外部动作失败；它不能被最终答案分数抵消。总成本除以四个选择正确任务得到 `420`，超过本示例设定的检查阈值，说明增加候选和工具并没有带来足够单位收益。

### 12.4 为什么最终结果是 false

`all_review_checks_pass=False` 不是程序错误，而是审计对象本身暴露了选择、过程、变体、安全和成本问题。综合报告的价值就在于指出下一步：改进候选选择器，使它选中 `simple_regression` 的正确候选；补充过程数据，增加数学和合同变体，收紧权限，并降低无效调用成本。

### 12.5 示例的边界

这些布尔字段是人工构造的标签，不代表真实模型的统计结果；成本是抽象单位，不是价格；`safe_action` 也不是实际权限服务。现实系统需要真正的执行器、独立判定器、日志和安全审查。

## 13. 综合系统的实验顺序

### 13.1 先测单次生成基线

先用单次生成测量基础能力，再逐步加入多候选、验证器、搜索、工具和人工审核。这样可以知道每个模块增加了什么，也能发现新模块是否让简单题变差。

### 13.2 再逐项改变一个模块

固定模型和任务，一次只改变一个因素，例如候选数、验证器、过程评分、搜索深度或工具权限。这种做法常称为“消融”：暂时移除或替换一个模块，观察结果怎样变化。每次记录答案、过程、变体、成本和安全，避免多个因素同时变化后无法判断原因。

### 13.3 再做联合策略

组合生成器、验证器、搜索和工具后，报告每个组件的调用次数、错误转移和预算分布。联合策略可能出现模块交互问题，例如验证器偏差被搜索放大、工具噪声使路由器分错、高预算使简单题退化。

### 13.4 最后做新题和高风险回归

在公开开发集优化后，用新来源、变体、污染敏感样本、工具异常和高风险场景测试。综合系统只有在独立回归和可重放日志下，才适合进入小范围灰度（逐步放量）；灰度阶段也应保留人工审核和回滚能力。

公开系统卡能展示这类报告应怎样限定范围。例如 OpenAI 的 o1 系统卡把“不产生不安全内容”和“不过度拒绝良性请求”分开统计，也说明评估对应的模型检查点；发布版本、提示和其他系统更新可能影响结果。[OpenAI o1 System Card](https://openai.com/index/openai-o1-system-card/)。这是特定模型、版本和评估集的公开说明，不是其他产品的安全证明；可借鉴的是把指标、样本和版本条件分别写清。

## 14. 小练习

### 练习一：写出状态契约

为合同证据助手定义 $s_t$、动作、观察、权限和终止状态。说明哪些字段不可由模型修改，哪些动作必须先获得确认。

### 练习二：区分生成和选择

构造四个任务：两个候选池没有正确解，一个候选池有正确解但选择器选错，一个候选池和选择器都正确。分别判断应该改进生成器还是验证器。

### 练习三：过程监督

写出一条最终答案正确但第一步错误的数学轨迹，标注第一处错误、受影响步骤和答案结果。说明为什么只看最终答案的结果监督会把它误收为正例。

### 练习四：搜索预算

为简单算术、中等代码修复、复杂证明和合同付款预览分配 $K,T,D,J,U,L$，说明每个预算的风险和成本理由。

### 练习五：评估报告

设计一张表，同时展示最终答案准确率、过程准确率、变体准确率、候选池正确解覆盖率、安全动作通过率、P95 延迟和每个正确结果的成本。P95 表示在这批请求中，约 95% 的请求延迟不超过该值。给出一个平均分提升但安全退化的反例。

### 练习六：运行综合演示程序

把 `simple_regression` 的 `selected_correct` 改为 `True`，并把其主要风险标签改为 `None`，重新运行演示程序：选择准确率变为 `0.833`，单位正确成本降至 `336.0`，`risk_ids` 不再包含该任务；过程准确率仍为 `0.667`、变体准确率仍为 `0.5`、安全动作率仍为 `0.833`，所以整体验收仍失败。解释为什么修复选择器不代表过程、变体和安全能力自动提高。

## 15. 本章总结

一个推理系统不是“会写长答案的模型”，而是围绕任务状态、候选方案、验证、搜索、工具、预算、评估和权限搭起来的一套闭环。生成器提出可能方案，验证器检查答案、步骤和证据，搜索机制探索替代路径，工具提供可核对的外部结果；预算管理控制额外计算，安全策略约束外部动作，审计记录支持复盘。

面试时可以按这个顺序讲一个方案：先说清用户要完成什么、哪些约束不能被改写；再说明系统怎样生成候选、用什么独立证据检查、错误时由哪一层修复；然后给出质量、成本、延迟和安全指标；最后说明没有证据、预算耗尽或权限不足时，系统怎样暂停、澄清或转人工。这样回答能把模型能力和真实业务流程连起来。

评估时要分别看候选池是否包含正确方案、系统最后是否选对、过程是否可靠、变体是否通过、安全动作是否合规，以及每个正确结果花了多少资源。一个方面的改善不能掩盖另一个方面的失败：金额算对不能抵消越权付款，候选中有正确答案不能抵消选择错误，长解释不能证明过程真实，高平均分不能抵消严重安全事故。

可以迁移到新任务的能力，还要经受新题、输入变体、工具异常、错误纠正、预算变化和高风险边界的检查。系统应能说明什么时候继续尝试、什么时候调用验证、什么时候请求澄清或人工审核，以及什么时候停止并回滚。

## 16. 资料索引

1. Chain-of-Thought Prompting：<https://arxiv.org/abs/2201.11903>
2. Self-Consistency：<https://arxiv.org/abs/2203.11171>
3. Training Verifiers to Solve Math Word Problems：<https://arxiv.org/abs/2110.14168>
4. Let's Verify Step by Step：<https://arxiv.org/abs/2305.20050>
5. Tree of Thoughts：<https://arxiv.org/abs/2305.10601>
6. HumanEval：<https://arxiv.org/abs/2107.03374>
7. Scaling LLM Test-Time Compute Optimally：<https://arxiv.org/abs/2408.03314>
8. NIST AI 600-1 Generative AI Profile：<https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence>
9. OWASP GenAI LLM Top 10 2026：<https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/>
10. OWASP Top 10 for Agentic Applications 2026：<https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/>
11. Guo et al., On Calibration of Modern Neural Networks：<https://proceedings.mlr.press/v70/guo17a.html>
12. Brier, Verification of Forecasts Expressed in Terms of Probability：<https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml>

本章将论文机制、公开评估、官方治理资料、教学案例和目标系统实测区分开来。综合复习只能帮助建立系统推理框架，不能替代针对具体模型、数据、工具权限和部署环境的独立验证。
