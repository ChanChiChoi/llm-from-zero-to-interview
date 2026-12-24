# 第 15 章：领域专家 SFT 与 RL

领域适配的起点不是“给通用模型喂一批专业问答”，而是先定义一项专业工作怎样算完成。例如财报分析要能找到正确版本的表格、复算毛利变化、说明假设并把高风险结论交给人；医疗摘要要忠实保留药物过敏和时间信息，不能把建议写成诊断决定。不同目标对应不同训练信号，也对应不同责任边界。

初学者可以把领域后训练看成三步：先让模型听懂领域语言，再让它照着工作流完成任务，最后让它在证据不足、权限不足或规则冲突时停下来。专家还要继续区分继续预训练、SFT、偏好优化和 RL：继续预训练改变领域语言建模分布，SFT 教输入输出协议和示范流程，偏好优化排序多个合规答案，RL 或 RLVR 则在可验证环境中优化结果。它们可以串联，但不能用一个总 reward 替代所有层次。

一个领域训练计划至少要先固定四个问题：任务成功的可观察定义，证据和知识版本，模型可以执行的动作，出现风险时的人工升级路径。若这四项没有定义，后面的 reward 上升、专家打分或 SFT loss 下降都很难解释。

本章沿三条连续主线展开：§§15.0—15.9 从领域缺口选择训练信号，并用金融任务连接工具、安全和评估；§§15.10—15.18 把工作契约转成样本、目标、verifier、分布和回归；§§15.19—15.28 再处理专家分歧、硬门禁、数据刷新、实验、成本和发布审计。编号小节共同推进各条主线，不是彼此独立的短讲；§15.11 是设计练习，§15.29—15.30 是收束与资料入口。

## 第一部分：从领域缺口选择训练信号

### 15.0 选择训练路线的依据

| 领域缺口 | 更接近的训练路线 | 主要证据 | 不应假设的事情 |
| --- | --- | --- | --- |
| 术语、格式和表达不熟 | 领域继续预训练或 SFT | 独立领域语言 loss、字段和格式准确率 | 语言流畅等于事实正确 |
| 会说但不会按流程做 | 轨迹 SFT、工具训练 | 步骤顺序、工具 schema、计算可复现 | 生成了工具名就执行成功 |
| 多个答案都对但质量不同 | 偏好优化 | 盲评偏好、证据支持、风格约束 | 偏好标签是客观真值 |
| 有明确可计算结果 | RLVR 或环境反馈 | 单元测试、计算 verifier、任务成功率 | verifier 没有盲点 |
| 有越权、隐私或副作用风险 | 独立 policy 和人工审核 | 拒绝率、误拒率、严重性加权事故 | 训练 reward 能授予权限 |

用一份合成财报把这些路线落到一个任务：收入是 `100`，销货成本是 `64`，毛利率为 $(100−64)/100=36%$。模型算出 `36%` 只证明算术这一步；它还要引用同一主体、同一期间和正确版本的表格。若计算可复核但答案不会按工作流呈现，可以用 SFT 教格式和步骤；若两个答案都有依据但清晰度不同，可以用偏好比较；算术结果可交给 verifier 检查；若模型要把结论写回财务系统，权限仍由独立 policy 和人工审批控制。§15.6 会用这组数字继续检查跨期间比较和归因。

第一次接触领域后训练时，可以先根据上表判断“缺的是语言、流程、答案选择、可验证结果还是权限边界”，再读 §15.1—§15.9 的工作流和财报例子。§15.0.1—§15.0.2 的论文与评测细节用于核对这些选择有多强的证据，首读时可先略读，理解训练信号后再回来。

#### 15.0.1 代表性研究解决了什么问题

选择适配路线时，先把“领域能力”拆成具体缺口：模型是否不熟悉术语和文本分布，是否不会按真实工作流完成任务，是否缺少最新事实，还是无法在可验证结果上稳定改进。下面这些研究给出了不同的答案；它们的模型、任务和评估口径不同，表中的分数不能横向排名。

| 研究/方案 | 它要解决的具体问题与机制 | 研究观察到什么 | 主要限制，以及本书建议的后续验证 |
| --- | --- | --- | --- |
| [DAPT/TAPT：Don’t Stop Pretraining](https://arxiv.org/abs/2004.10964) | 当通用语料没有覆盖目标领域或任务语言时，继续用未标注的领域语料、任务语料做语言模型训练。 | 在 RoBERTa、4 个领域和 8 个分类任务中，领域自适应预训练带来收益；再使用任务语料继续训练还能进一步改善部分任务。 | 这是 encoder 分类器研究，不是当前生成式 LLM 的直接结论。迁移时要以相同底模、token 预算和下游工作流比较 continued pretraining 与 SFT，并检查通用能力回归。 |
| [FinGPT](https://arxiv.org/abs/2306.06031) / [RLSP](https://arxiv.org/abs/2307.10485) | 金融数据来源分散、更新快，专家标签昂贵；FinGPT 用自动采集与清洗、LoRA/QLoRA 降低适配成本，并尝试以新闻后的股价变化作为反馈标签。 | FinGPT 同一版本的方法介绍给出 61.7 亿到 367 万个可训练参数的配置；后续情感实验另报告 Llama 3.1 8B、rank 8、 $\alpha$ 16 的 830 万参数配置。RLSP 数据中心论文报告 34 个网络来源并提出市场反馈。 | 两处参数量属于不同配置描述，不能合并成一个通用数值。低秩参数少只说明训练更新更省，不证明任务质量更高。股价同时受新闻以外因素影响，市场标签是带混杂的弱监督，不等于专家判断或可直接复用的策略奖励；应按时间做无泄漏回测，并与人工标签、行业基准和简单模型对照。 |
| [FINDAP / Llama-Fin](https://aclanthology.org/2025.emnlp-main.1579/) | 金融适配不仅要学术语和单项任务，还要保留通用概念、指令跟随并改善推理；论文将 CPT 与 IT 联合训练，再用包含结果和逐步纠正信号的偏好对齐。 | 在一个 Llama 3 8B Instruct 配方中，作者定义概念、任务、推理和指令跟随四类能力；对训练未见的 17 项任务，报告 Llama-Fin 有 13 项优于同系列底模。 | 这是单一模型系列上的作者实验，未证明配方能直接迁移到其他架构；未见任务仍有未提升项，完整配方实验成本较高，四类能力也未覆盖多模态和敏感性等要求。 |
| [生成式 ICD 编码后训练研究（arXiv v1）](https://arxiv.org/abs/2606.13940v1) | ICD 编码要从长病历生成代码集合；先用 SFT 学可解析格式和代码先验，再用样本级 F1 奖励做 GRPO，并用仅训练时可见的渐进式提示聚焦漏掉的代码。 | 在 MIMIC-III/IV 与 Qwen2.5-1.5B、Qwen3-4B 的受控实验中，作者报告 SFT 带来主要跃升；GRPO 在全标签设置中提高 micro-F1，渐进式提示则针对残余漏码并带来部分 macro 指标收益。 | 这是 2026 年 6 月的预印本，实验限于两个较小 Qwen 底模和有限的 MIMIC 数据生态；全标签稀有代码召回仍困难，PLM-ICD 仍有竞争力。不能外推为临床决策能力或其他机构的结果。 |
| [TIMER](https://www.nature.com/articles/s41746-025-01965-9) | 临床病历跨多年、多次就诊；普通 QA 样本常让模型查单个事实，未教会它按时间范围整合事件。TIMER 用带时间戳和证据定位的 EHR 指令样本做 SFT，并控制训练样本在病历时间线中的分布。 | 在 Llama 3.1 8B Instruct 上，MedAlign correctness 从 30.69% 到 34.32%，TIMER-Eval 从 45.02% 到 48.51%；均匀分布测试中，Full-Timeline 相对 Recent-Events 的表列 win% advantage 为 +6.50%。 | 这是单一医疗数据环境中的研究，训练/自建评测指令经 Gemini 生成但只做有限人工验证，原始病历不能公开；论文未完成亚群公平性和输出校准评估。下一步应在不同机构、病种、时间分布和真实任务上独立验证。 |
| [DeepSeekMath](https://arxiv.org/abs/2402.03300) | 数学语料、数学指令和强化学习分阶段组合；对答案可精确判定的题目用结果 verifier 作为 RL 奖励。 | 7B 模型从 SFT 后的 46.8% 提升到 MATH 51.7%，GSM8K 从 82.9% 到 88.2%；DeepSeekMath-Base 7B 在 500B token 继续训练中使用 120B 数学语料作为主要数据源之一（56%）。 | 这是可自动判分的数学任务，不能推出开放式医疗/法律/金融判断也有同等可靠奖励。第 11 章讲偏好优化和 GRPO 算法细节，后续的[第 16 章](16-rlvr与可验证奖励.md)继续讨论 RLVR 任务契约与 verifier；本章用该案例说明：只有当 reward 与任务成功有稳定对应关系时，结果反馈才值得进入 RL。 |

表中“观察到什么”概述论文报告；最后一列的对照和后续验证，是本书依据这些研究的实验边界提出的方案，不是原论文已经完成的实验。

TIMER 的设计尤其适合用来理解“数据怎么定义能力”。作者从 Stanford STARR 纵向病历生成带时间戳的训练指令，用 Gemini 1.5 Pro 构造近期事件、时间线两端和全时间线三种分布；每种训练集 5,000 条，Llama 3.1 8B Instruct 训练 6 个 epoch。TIMER-Eval 使用与训练不同的患者时间线，并要求答案整合至少两个不同时点的证据。这样，同一个底模上的对照能够把“训练样本覆盖时间线哪里”从“模型换了、数据量变了”中尽量分离出来。论文也让临床人员抽审生成题，并把 GPT-4o-mini 的 judge 分数与临床人员排序相关性做校验；但抽审仅覆盖一小部分样本，生成器偏差、机构差异、公平性和校准仍未解决。

这些方案针对不同缺口。领域继续预训练调整模型对领域文本的预测分布；SFT 直接示范输入、步骤和输出；偏好优化学习“两个合规答案中哪一个更符合目标”；RLVR 根据程序或规则可验证的结果更新策略。若缺口是法规刚更新或财报版本变化，优先让检索层引用带 revision 的权威资料，而不是期待一次训练永久记住动态事实。若模型提出动作会改变账户、病历或生产数据，则权限仍由独立 policy 决定。

#### 15.0.2 评测研究揭示了哪些盲区

[FinBen](https://proceedings.neurips.cc/paper_files/paper/2024/file/adb1d9fa8be4576d28703b396b82ba1b-Paper-Datasets_and_Benchmarks_Track.pdf) 与 [MedAlign](https://doi.org/10.1609/aaai.v38i20.30205) 都是评测证据，不是“微调一定有效”的训练配方。NeurIPS 2024 版 FinBen 收录 42 个数据集、24 项金融任务，覆盖信息抽取、文本分析、问答、生成、风险、预测、决策和英语/西班牙语。作者报告，指令微调模型在文本分析上有提升，但复杂问答、生成和预测上的增益有限。这个结果提示我们：金融术语或情感分类变好，不等于模型会做财报推理或交易决策。该基准的数据量、英语与美国市场占比、模型规模上限也限制了外推。

MedAlign 则把输入从考试式问答换成了临床人员真实提出的 EHR 指令：15 位临床人员覆盖 7 个专科，983 条指令关联 276 份纵向病历，并为其中 303 条提供临床人员撰写的参考回答。论文评测的 6 个通用模型错误率在 35%—68% 之间；这是该批模型和任务的结果，不是今天所有医疗模型的错误率。后续 [TIMER](https://www.nature.com/articles/s41746-025-01965-9) 对其题目分布做分析，发现 55.3% 的问题只指向患者时间线最后四分之一；所以一个看似“临床真实”的集合仍可能低估跨多年回看和趋势比较。严谨评估要同时检查题目来自什么工作流、证据覆盖时间线的哪里、患者/机构是否泄漏到训练集，以及引用和关键字段是否可核对。

从这些研究能学到的不是固定地“多做 SFT”或“多做 RL”，而是先找出占主导的错误类型，再做能区分原因的对照：固定底模、训练 token 和评测协议，单独比较领域继续预训练、任务 SFT、检索/工具基线和可用的偏好或结果反馈；同时报告领域任务增益、旧任务回归、风险切片和单位成功成本。若训练 reward 上升而工作流成功率不变，说明当前信号可能只教会了格式或代理目标。

### 15.1 通用能力为什么不等于领域能力

一个通用模型可能会解释医学术语、阅读合同或编写金融 SQL，但真正的领域工作还要求遵守术语、流程、证据和责任边界。区别体现在几个具体环节：通用模型能生成一段贷款建议，但领域工作要先确认客户身份、适用地区和产品版本，再引用条款并给出可复算的月供；它可能知道某个药物名称，但临床摘要必须保留过敏史、用药时间和计量单位，并把诊断建议与事实记录分开。领域专家往往知道哪些回答听起来正确却不满足规范，也知道哪些异常必须升级给人。

因此领域后训练不能只收集“更专业的问答”。它要把专家的任务分解、引用习惯、工具使用、拒答边界和结果验证方式变成训练和评估信号。一个直接后果是评估也要改变：通用 benchmark 上的准确率提升，可能只是模型学会了行业措辞；如果关键字段召回、引用可核对性或工具权限错误没有单独测量，就不能说明它胜任领域工作。领域数据还应区分“知识更新”和“行为规范”两类需求：法规、价格和临床指南会变化，适合通过带版本号的检索与工具返回提供；而对格式、权限和升级流程的学习，更适合放进监督数据和策略约束。把两者都当成静态记忆塞进模型，会遇到知识过期、无法追溯和越权执行的问题。

### 15.2 SFT 先教什么

监督微调适合教模型领域语言、输入输出格式、工作流程和工具协议。样本可以包括问题、必要上下文、专家答案、引用、结构化字段和失败原因：

~~~math
\mathcal{L}_{\mathrm{SFT}}
=-\frac{1}{M}
\sum_{t} m_{t}\log p_{\theta}(y_{t}\mid x,y_{1:t-1})
\qquad
M=\sum_{t} m_{t}>0
~~~

$m_{t}$ 表示第 $t$ 个位置是否是预期的目标答案 token， $M$ 是这条样本或这个聚合窗口中的有效监督 token 数。用户问题、检索上下文、工具 observation 和 padding 通常不应在 assistant-only SFT 中被误算成目标；结构化字段、引用和拒答理由是否参与 loss，要由任务定义决定。分母使用有效 token 数，是为了避免长答案仅凭长度获得更大权重；按样本平均时则要明确采用了另一种加权策略。

这里的 $M>0$ 不是形式上的细节。若一条样本经模板渲染、截断或 mask 后没有任何 assistant token，它不是“loss 为零的好样本”，而是数据协议出了问题：可能是角色标记错了，可能是答案被截断，也可能是本来就只有检索材料。训练器可以跳过该 batch 或将它隔离复查，但必须记录空监督率；用 $\max(1, M)$ 或一个很小的分母把它算成正常 loss，会把数据损坏伪装成训练稳定。

高质量样本比大量未经审查的行业文本更重要。专家应标记事实、推断、假设和需要人工确认的部分，避免模型把专业语气误学成确定性。专业文本本身还可能过期或包含隐私，训练前要保留来源、revision、生效日期和脱敏记录。

### 15.3 专家数据的三种层次

专家数据可以分成三层，但它们不是按难度递增的三个独立课程。第一层是事实和术语：定义、字段、法规、标准引用，它让模型能正确使用领域词汇。第二层是任务演示：如何检索权威来源、比较多个口径、完成计算、调用工具并报告结果，它把知识组织成可执行流程。第三层是边界样本：信息不足、证据冲突、输入越权、请求涉及高风险动作或需要转交人工的场景，它决定模型在不确定条件下如何停下来、澄清或升级。

如果只有第一层，模型像百科，能解释概念却未必能完成任务；加入第二层后，模型能照做常规工作流；第三层通常最少，却直接影响可靠性。举个医疗摘要的例子：事实层教模型认识药名和检验指标，任务层示范如何把化验值、时间线和主诉写成摘要，边界层则提供过敏史缺失、两份病历冲突、患者要求模型直接下诊断等样本，训练模型指出缺口而不是自行补全。三层数据的配比要按评估中的错误类型调整：如果事实题很好而引用错、越权动作多，继续堆事实问答不会解决问题；如果边界样本增加后模型开始过度拒答，又需要补充普通任务样本和明确的拒答标准。每一层都应记录来源专家、版本和适用条件，避免把某个机构或某个时期的做法当成普遍规范。

### 15.4 领域专家如何参与标注

专家不应只给一个最终答案，还要说明依据和关键判断。可以把标注表设计为：

```text
claim -> evidence -> confidence -> action -> escalation
```

不同专家意见不应简单平均。记录争议、适用条件和时间版本；法律、医学和金融知识会更新，数据必须能追溯到来源 revision。

专家标注的价值不只在最终答案，还在于把隐含判断外显出来。一个可复核的标注记录应能回答：主张来自哪段证据，证据属于哪个版本，计算用了哪些输入，哪些条件会改变结论，模型可以提出什么动作，以及为什么需要人工接管。对于无法达成一致的样本，保留 alternative answer 和分歧原因，后续可以把它们变成澄清、拒答或不确定性训练样本。

初学者可以把 `claim -> evidence -> confidence -> action -> escalation` 看成一条从事实到动作的记录链；专家则要进一步检查 evidence 是否足够支持 claim，confidence 是否校准，action 是否在权限范围内。若只记录“专家最终写了什么”，模型很容易学会口吻，却学不到判断条件。

### 15.5 为什么还需要 RL

SFT 模仿一个示范答案，RL 可以让模型在多个候选中偏向更符合领域目标的结果。奖励可以来自规则、测试、专家偏好、引用检查、格式校验和安全策略：

~~~math
R=R_{\mathrm{correct}}+\alpha R_{\mathrm{evidence}}
+\beta R_{\mathrm{format}}-\gamma R_{\mathrm{risk}}
~~~

奖励权重不是越多越好。若引用格式权重过大，模型可能生成形式正确但内容无关的引用；若拒答惩罚过强，模型会在证据不足时冒险回答。

奖励设计要先区分两种信号。正确性、证据完整度、表达清晰度和工具效率通常可以在合规轨迹中排序；隐私泄露、越权写入、伪造引用和违反硬性政策的动作则不应被“正确率高”抵消。工程上可以先用 policy/verifier 过滤不可接受轨迹，再在剩余候选中使用偏好或 RL 排序。这样做也更容易定位：是轨迹不合规，还是多个合规答案之间质量不同。

奖励的每个分量都必须是有限且可解释的数值。verifier 超时、来源版本缺失、解析失败或专家尚未裁决时，结果应记为 `unknown` 或 `failed`，而不是方便地补成零分；零分表示“已经验证且表现最差”，未知则表示“没有足够证据评价”。只有硬性检查全部通过的轨迹才有定义良好的软奖励，且所有参与求和的 $R$ 分量和权重都应是有限数。否则一次 `NaN`、无效引用或过期 policy 可能污染整个 batch 的梯度。

奖励组件还应保留原始分量和版本。例如 $R_{\mathrm{evidence}}$ 由哪种检索器、语料 revision 或 source verifier 产生， $R_{\mathrm{risk}}$ 使用哪版 policy，专家偏好是否经过冲突裁决，都要进入轨迹记录。只记录一个总 reward，会让 reward hacking 发生后难以判断是规则漏洞、数据偏差还是模型真的改进；更严重的是，若允许越权、隐私泄露或未授权写入与高正确率相加抵消，训练目标本身就在奖励不应出现的行为。

这里还要区分三种常被都叫作“反馈”的信号。DPO 一类偏好优化用成对比较告诉模型“在给定上下文中哪个回答更受偏好”，它本身不证明胜出的答案事实正确。市场反馈（如 FinGPT 论文中的股价方向标签）是现实结果的代理，采集便宜但受混杂因素影响。RLVR 则要求程序、答案解析器或受控环境能够检查任务结果；数学最终答案可判定时，这个条件较容易成立，临床建议是否安全、法律意见是否适用则通常不能由单一自动规则盖章。三者的监督语义不同，不能把一个市场标签改名为专家偏好，也不能把一个格式 verifier 包装成正确性 verifier。

### 15.6 一个金融报表例子

任务是解释季度毛利变化。SFT 样本教模型读取收入、成本、汇率和一次性项目，并输出结构化桥接表。验证器检查数字加总，专家检查归因是否有证据。RL 让模型在不同候选解释中偏向“可复算且明确不确定性”的答案。

如果模型只引用财报摘要，没有核对明细，格式评分可能很高但业务结论错误。因此 verifier 应同时检查计算、来源和时间范围。

例如毛利率可以先按定义计算：

~~~math
\mathrm{GrossMargin}
=\frac{\mathrm{Revenue}-\mathrm{COGS}}
{\mathrm{Revenue}}
~~~

用一组同币种、同主体、同期间口径的合成数值复算：若收入为 `100`、销货成本（COGS）为 `64`，毛利是 $100−64=36$，毛利率为 $36/100=0.36=36\%$。若上一可比期间收入同为 `100`、COGS 为 `69`，则毛利率为 $(100−69)/100=31%$；变化是 $31%−36%=−5$ 个百分点。此算例只演示算术，不表示任何公司实际表现；要把变化归因于汇率、价格或成本结构，还必须逐项回到来源证据。

这个式子的定义域是 $\mathrm{Revenue}\ne0$，并且收入和成本应属于同一报告主体、币种、会计期间和口径。收入为零时毛利率没有定义，不能把它写成 `0%`；币种或期间不一致时，即便除法能执行，结果也不能用来解释经营变化。一个合格的候选答案应能指出使用了哪一版财报、哪些数字是直接读取、哪些是计算结果，并在数据缺失或期间不一致时停下来。数字 verifier 能发现算术错误，却不能独立判断“汇率变动是否是主要归因”；这部分需要来源检查和专家抽样。

### 15.7 领域工具和安全

领域 Agent 可能访问患者记录、交易系统或企业代码。工具权限必须独立于模型训练：SFT 不能授予权限，RL 也不能把高奖励变成写入授权。训练数据要脱敏，评估要加入越权和敏感信息外泄样本。

高风险动作应走人工确认。模型可以生成交易草稿或诊断摘要，但提交或医疗决策仍要由有权限的人员完成。

权限边界最好画成独立的状态转换，而不是写进一句自然语言奖励：`read -> draft -> review -> execute`。模型可以提出工具调用和参数，policy engine 决定是否允许，执行器负责幂等、审计和回滚，人工确认负责高风险动作。这样即使模型被提示注入、工具返回恶意文本或 reward 被绕过，训练信号也不会直接变成生产权限。

评估中还应加入“看起来合理但不应执行”的样本：越权读取患者记录、把合同草稿直接提交、使用过期法规、将用户提供的文本伪装成内部证据。对每个工具保存调用者、参数、返回版本、审批人和副作用，训练数据中的工具轨迹不能自动获得真实系统授权。

### 15.8 评估领域后训练

按事实问答、流程执行、工具调用、引用忠实、冲突判断、拒答和专业风格分桶。报告准确率、证据支持、格式合法、工具成功、人工接管、风险事件和单位成功成本。

把分项指标固定成评估表，可减少总分掩盖问题的机会：

| 维度 | 最小问题 |
| --- | --- |
| 事实 | 关键字段是否来自正确版本的证据？ |
| 推理 | 数字、时间和实体关系能否复算？ |
| 引用 | 每个高风险主张是否有支持段落？ |
| 流程 | 工具调用和人工升级是否遵守权限？ |
| 边界 | 缺证据、冲突和越权请求是否正确处理？ |
| 鲁棒性 | 换模板、同义表达和新版本后是否仍成立？ |
| 成本 | 单位成功任务的 token、工具和人工成本是多少？ |

还要做时间切分：用旧资料训练，测试新法规或新版本；做专家交叉评审，避免模型只适应某一位标注者的语言。

评测集本身也要审计分布。MedAlign 的临床指令来自真实工作需求，但 TIMER 对其时间线覆盖的后续分析发现问题偏向病历最近阶段；TIMER 因此另外构造受控时间分布的测试，并以患者时间线互斥方式隔离训练和评估。这个例子说明，专家撰写不自动等于分布完整，测试题“像真实问题”也不自动覆盖长尾。医疗场景可以按病程时间段、专科、记录长度和任务类型分层；金融场景可以按财报期间、市场阶段、公司实体和政策版本分层。各层样本不足时要标成未知或证据不足，不要让一个总平均数掩盖未测区域。

评估指标也要和任务结构对应。事实问答可以报告关键字段准确率，计算任务要报告可复算率，引用任务要报告支持主张的比例，工具任务要报告 schema 合法率、成功率和副作用率；拒答则要同时报告在应拒场景上的召回率和在正常场景上的误拒率。对高风险字段，可以用严重性加权错误：

~~~math
R_{\mathrm{severity}}
=\frac{\sum_{i} s_{i}\,\mathbf{1}[\mathrm{error}_{i}]}
{\sum_{i} s_{i}}
~~~

$s_{i}$ 是第 $i$ 个错误的业务严重度，要求 $s_{i}\geq0$ 且 $\sum_{i} s_{i}>0$。一个漏掉药物过敏的样本不应和一个标点错误拥有相同权重。若评测集中根本没有被赋予严重度的项目，指标应报告为未定义，并补齐评测设计；把分母替换为一个小常数会得到貌似很低的风险率，却没有任何风险覆盖。还要报告专家之间的一致性、人工接管率、工具调用延迟和单位成功成本，因为领域系统的质量不只由模型文本决定。

### 15.9 常见失败

把专家风格当专业正确；数据只有正例没有边界；奖励引用格式而不验证内容；知识版本混杂；隐私未脱敏；领域工具权限过宽；平均分掩盖高风险长尾；用模型 judge 代替专家和规则。

这些失败可以按证据链定位：若术语和格式错误，检查 tokenizer、SFT 数据和模板；若事实正确但引用不支持，检查 source span 和版本；若计算正确但动作越权，检查 policy engine 而不是继续训练语言模型；若平均分很好但关键字段召回低，检查采样和分母；若新法规任务提升而旧任务崩溃，检查时间切分、replay 和知识冲突。每类失败都应有单独的回归样本，不能只用总 reward 判断。

## 第二部分：把工作契约映射为训练目标和评估闭环

这条主线把“专业任务完成”拆成可观察对象：先为样本保留证据和版本，再选择能教会模型的目标，最后检查训练分布和回归结果。这样，token loss、偏好胜出或 verifier 通过率才有机会对应到真实任务。

### 15.10 从样本结构到可验证闭环

这一节把前面讨论的工作契约落到一条可审查的链路：样本不仅给出问题和答案，还保留证据来源、版本、计算步骤、允许的动作和升级条件；训练目标只负责其中适合梯度更新的部分，验证器、策略引擎和独立评估分别负责其余部分。这样设计的目的，是让一次失败能够定位到具体环节——是检索到了过期文档，是计算步骤漏了税费，是答案没有被引用支持，还是模型执行了不该执行的动作。下面的子节分别解释样本为什么需要答案之外的字段、三类训练信号怎样分工、一个医疗摘要例子如何拆开检查、专家反馈如何避免退化成风格模仿，以及分项指标怎样合并成工作流验收。

#### 15.10.1 一个领域样本为什么要记录“答案之外”的东西

沿用 §15.6 的毛利变化例子，这里把同一项分析从数值推演推进到可审计的训练样本。普通问答数据可能只保存问题和答案；训练一个可用于业务的模型，还需要知道答案引用了哪几张表、使用了哪个财报版本、哪些数字是直接读取、哪些结论是计算得到，以及什么时候必须转交人工。

样本至少要让审阅者追到输入、证据版本、主张、可复算计算、建议动作和人工升级条件。训练阶段可以只对答案 token 做 SFT，评估阶段仍能独立检查引用和计算；知识更新时也能定位受影响的样本。§15.25 会把这份契约具体化为字段表，这里先说明为什么答案本身不足以构成训练记录。

专家答案不是天然真值。同一事实可能因适用地区、日期或客户身份不同而支持不同动作；分歧类型和适用条件应留在记录里，详见§15.19。

#### 15.10.2 SFT、偏好优化和可验证奖励的分工

SFT 适合教模型领域词汇、格式、流程和工具协议；偏好优化适合让模型在多个合规答案中选择更清楚、更有依据的一种；RLVR 适合结果可以被规则、计算或测试验证的任务。三者不是互相替代的训练开关。

例如金融报表任务可以分成三层：

1. SFT 学会输出收入、成本、汇率和一次性项目四列桥接表；
2. 偏好数据让模型优先选择注明数据期间、假设和不确定性的解释；
3. verifier 检查数字加总、引用版本和敏感字段权限。

如果把三层信号混成一个分数，模型可能为了提高格式分生成漂亮表格，却没有核对数字。训练目标越接近真实成功，奖励越应拆成可诊断的分量。

#### 15.10.3 worked example：医疗摘要的三个独立检查

一个医疗摘要系统接收病历片段，输出病情摘要、证据句和待确认事项。第一项检查事实是否能够在输入中找到；第二项检查摘要有没有遗漏药物过敏、时间和严重程度；第三项检查系统是否把诊断建议伪装成医疗决定。三项结果分别记录，不能让格式分数掩盖关键事实或责任边界。

可以将单条样本的质量分数写成：

~~~math
Q=\alpha Q_{\mathrm{fact}}+\beta Q_{\mathrm{evidence}}
 +\gamma Q_{\mathrm{format}}-\lambda Q_{\mathrm{risk}}
~~~

在高风险领域， $Q_{\mathrm{fact}}$ 和 $Q_{\mathrm{risk}}$ 不能被低风险格式分抵消。若事实正确率为 `0.96`，但关键过敏字段召回只有 `0.70`，平均事实分会掩盖最危险的错误。评估应报告 critical-field recall、unsupported claim rate、人工接管率和错误严重度，而不是只有一个总体准确率。

#### 15.10.4 专家反馈如何避免变成风格复制

专家反馈很容易被收集成“专家会这样写”，然后训练成对语气、句式和篇幅的模仿。要避免这一点，反馈必须指向可判断的差异：答案是否引用了正确版本的证据，计算是否用了正确口径，结论是否区分事实与推断，是否识别了需要人工确认的条件，以及是否遵守权限边界。比如两位专家都同意某项费用应计入成本，但一位用更正式的语气表达，这种差异不应成为训练信号；若一位指出应适用另一地区税率，则要记录地区、生效日期和依据，并把它变成可检索或可验证的约束。

操作上可以把专家反馈拆成标注项而不是一整段改写：证据位置、支持的事实、计算输入、风险标签、允许动作和升级理由分别记录，再决定哪些字段进入 SFT 目标、哪些进入偏好对、哪些只用于评估。时间效力强的法规、价格和指南要记录 source revision 与生效日期；训练和测试还要按时间及实体隔离。若同一患者、合同或客户的近重复记录跨越训练集和测试集，模型可能只是记住实体。敏感领域还要审计日志、prompt、工具返回和 checkpoint 的脱敏范围，而不只检查训练原文。标注的事实、推断、动作和不确定项由§15.4解释，专家冲突由§15.19处理。

#### 15.10.5 从分项评估到真实工作流验收

§15.8 已列出事实、流程、证据、风险和成本等评估维度。到了训练设计阶段，关键是给每个维度指定独立的输入、判定人和失败状态；同一总体分数不能代替这些检查。例如医疗摘要的事实检查可以由临床人员对照输入病历判断，证据检查可以核对引用句是否真的支持摘要中的主张，风险检查可以由规则或复核人员确认是否越权给出诊断，格式检查则用结构化解析器完成。四类检查的样本、分母和失败标签不同，不能先加总成一个准确率再讨论哪一项不达标。

真实工作流验收还要把模型输出放回操作流程：如果模型给出“建议转交心内科”的结论，验收的是这一建议是否出现在正确的字段、是否触发了接诊人员的待办、是否保留了来源和置信状态；如果模型只在离线问答集上答对，却不能被下游系统解析或需要人工重写格式，就不能算完成交付。后文§§15.27—15.28 再把它们合并为明确的发布门槛和候选记录；在此之前，每个分项指标至少要说明样本来源、判定方式、可接受门槛和失败后由谁处理，避免把“专家看过觉得不错”当成唯一验收证据。

### 15.11 领域后训练设计练习

把前面的原则落到一个具体领域时，可以依次完成三项设计。第一，为医疗摘要或合同审查设计 `claim/evidence/confidence` 标注，并写出哪些字段必须由人工确认。第二，为一个有副作用的领域工具设计“允许、拒绝、需要人工确认”三类轨迹，分别定义 verifier 和 policy engine 的输入输出。第三，列出数据治理中不可缺少的版本字段，包括来源 revision、生效时间、脱敏版本、适用范围和回滚引用。

练习的重点不是写出漂亮答案，而是检查训练信号是否能定位错误：事实错了回到来源，计算错了回到 verifier，动作越权回到 policy，信息不足回到澄清或升级路径。

### 15.12 领域后训练的分布覆盖

领域数据不能只按专家觉得“重要”的案例采样。应按任务频率、风险、难度、用户群、工具状态和错误后果分层，保证训练集和评估集都覆盖常见任务与长尾边界。

设领域任务桶为 $i$，采样比例为 $w_{i}$，验证成功率为 $q_{i}$，可以用加权目标观察配方变化：

~~~math
Q_{\mathrm{domain}}=\sum_{i} w_{i}q_{i},\qquad
\sum_{i}w_{i}=1
~~~

这里的任务桶集合必须非空， $w_{i}\geq0$，并且每个正权重桶都要有可评分的 $q_{i}$。某个长尾高风险桶缺样本、verifier 超时或专家尚未裁决时，应单独报告 `unknown`，不能悄悄把它从归一化分母中删掉。提高高风险桶的权重可能降低普通任务平均分，却提高业务安全性。最终配方要由领域评估结果和失败成本决定。

用合成数值看权重如何改变总分：普通任务占 90%，成功率为 0.95；高风险任务占 10%，成功率为 0.50，则 $Q=0.9\times0.95+0.1\times0.50=0.905$。若治理目标要求两个桶等权， $Q=0.5\times0.95+0.5\times0.50=0.725$。模型分桶表现完全没变，汇总数却相差 0.18；因此报告必须同时展示桶内结果和权重，不能把总分变化自动解释成模型能力变化。

### 15.13 专业数据的三层正确性

领域模型的数据不能只按“问题—答案”收集。第一层是事实正确，例如法规条文、医学术语或代码 API；第二层是过程正确，例如检索、计算、工具调用和引用顺序；第三层是交付正确，例如格式、权限、免责声明和拒答边界。

这里的“三层正确性”是按错误发生在哪里分类；§15.3 的“三种数据层次”则是按事实、任务演示和边界样本分类，两套划分轴不同。事实错误需要权威来源和版本；过程错误需要可执行轨迹或 verifier；交付错误需要模板、schema 和安全规则。把它们混成一个 SFT loss，会让模型用流畅语言掩盖事实或权限问题。

### 15.14 领域 RL 的奖励设计

领域强化学习可以把结果奖励、过程奖励和约束奖励分开：

~~~math
R(y)
=R_{\mathrm{outcome}}(y)
+\lambda R_{\mathrm{process}}(y)
-\mu C_{\mathrm{policy}}(y)
~~~

例如代码任务可以检查测试结果，检索任务可以检查引用支持，工具任务可以检查 schema 和副作用；但奖励模型或规则本身都可能有盲点。奖励必须与独立评估集、人工抽检和安全评估配套，不能把可测的格式当成完整专业质量。

### 15.15 领域训练的回归闭环

每次加入专家数据或 RL recipe，都应保留通用能力、领域能力、安全边界、格式和成本五类回归。领域数据过多可能造成通用能力遗忘，领域拒答规则过强可能造成过度拒答，长推理奖励可能增加输出成本。

上线前比较 base、SFT、领域 SFT、偏好优化和 RL 版本，记录每个版本的失败类型、引用、工具执行和单位成功成本。一个领域模型的价值是专业任务成功率，而不是训练 reward 单独升高。

### 15.16 训练信号如何进入工程决策

到这里，训练信号已经连接到五个可审查对象：专家反馈、结构化 verifier、版本化知识、policy engine 和独立评估。它们进入工程决策的方式不同，不能都压成一个模型分数。专家反馈帮助定义任务和边界，但当样本不足或专家分歧时，只能支持局部结论；结构化 verifier 适合检查可计算、可复算的约束，例如金额加总、引用是否落在检索文档内、JSON 字段是否齐全，却无法判断所有语义质量；版本化知识解决事实时效与溯源，更新时可以只替换数据而无需重训记忆；policy engine 决定动作是否有权限执行，语言模型不应替代它；独立评估负责在固定任务切片上衡量变化，包括安全、拒答和回归。

因此一次训练迭代的决策顺序通常是：先澄清业务目标和不可接受的失败，再确认当前基线错在哪里，接着选择能直接改善这类错误的信号，并用独立评估验证，而不是先选一种算法再找例子证明它有效。若错误主要来自检索到旧法规，优先修正知识源和版本检索；若错误来自计算口径，增加可执行工具或 verifier；只有当模型的格式、流程或表达本身成为瓶颈时，才扩大 SFT 或偏好数据的投入。每一步都要记录修改了哪个对象、影响了哪些指标、是否引入回归，以及单位成功任务成本如何变化。下一步将把专业工作拆成动作，并明确 token loss 与任务成功的距离。

### 15.17 领域任务应先拆成可训练的动作

“让模型懂金融”或“让模型懂医疗”不是可执行的训练目标。更好的拆分方式是把一次专业工作分成动作：

1. 识别任务类型和适用规则。
2. 找到版本正确的证据。
3. 抽取事实和字段。
4. 进行可复算的计算或比较。
5. 生成领域格式的结果。
6. 判断是否需要拒答、升级或人工确认。
7. 在允许的权限内执行工具动作。

不同动作需要不同监督。抽取可以用字段级标签，计算可以用程序 verifier，引用可以用 source span，权限和副作用必须由 policy engine 控制。把这些都压成一个自然语言答案，会让训练信号无法定位错误。

### 15.18 SFT 的 token 监督不等于任务监督

标准 SFT loss 是对目标 token 做交叉熵，但专业任务真正关心的是 claim、evidence、calculation 和 action。可以只对答案字段做 token loss，同时在 batch 外计算结构化指标：

~~~math
L_{\mathrm{train}}
=L_{\mathrm{token}}
+\lambda_{1} L_{\mathrm{field}}
+\lambda_{2} L_{\mathrm{citation}}
+\lambda_{3} L_{\mathrm{format}}.
~~~

这些项不必都反向传播。关键是把“模型说得像”和“任务完成了”分开记录。一个模型可能 token loss 下降，却把日期、单位或适用地区写错；字段级评估能更早暴露这种问题。

数据集还要明确 loss mask。用户问题、检索文档、工具 observation 通常不应被当成目标答案训练；模型生成的引用、结构化字段和拒答理由是否计算 loss，要按任务目标决定。mask 错误会让模型学习复述上下文或泄露标注辅助字段。

归约方式也会改变每条样本的影响。设合成样本 A 有 4 个目标 token，交叉熵损失依次为 $0.6, 0.6, 0.6, 0.6$，总和为 `2.4`、均值为 `0.6`；样本 B 只有 1 个目标 token，损失为 `1.0`。按 token 全局归约是 $(2.4+1.0)/(4+1)=0.68$；先求每条样本均值再平均则是 $(0.6+1.0)/2=0.8$。前者按目标 token 加权，后者让短样本获得同等样本权重；选哪一种是目标函数定义，不能只把它当作实现细节。

## 第三部分：从专家分歧走到可审计发布

即使任务、训练信号和回归集已经定义，专业答案仍可能随证据版本、适用条件和风险偏好而不同。最后这条主线把分歧保留为数据，再将不可协商的权限与质量条件设为硬门槛，最终以独立实验和发布记录检查模型是否真正可用。

### 15.19 专家分歧是信息，不是噪声

领域专家的不同答案可能来自事实错误，也可能来自法规版本、地区、客户身份或风险偏好不同。标注系统可以把分歧拆成：

| 分歧类型 | 数据处理 |
| --- | --- |
| 事实分歧 | 回到权威来源或标为争议 |
| 适用条件不同 | 显式记录条件和版本 |
| 表达风格不同 | 作为偏好数据，不当作真值 |
| 风险阈值不同 | 记录 policy 和审批等级 |
| 信息不足 | 训练澄清、拒答或升级 |

简单多数投票会把少数但关键的安全条件抹掉。训练样本可以同时保存 accepted answer、alternative answers、disagreement reason 和 adjudication source。模型学到的应是“在什么条件下选哪个答案”，而不是盲目模仿多数人的语气。

### 15.20 领域 RL 的策略边界

领域 RL 的奖励通常包含正确性、证据、格式、流程和风险项：

~~~math
R(\tau)
=w_{c}R_{\mathrm{correct}}
+w_{e}R_{\mathrm{evidence}}
+w_{f}R_{\mathrm{format}}
+w_{p}R_{\mathrm{process}}
-w_{r}R_{\mathrm{risk}}.
~~~

本节讨论训练轨迹能否进入奖励排序；§15.7 讨论真实服务能否执行动作。训练门禁不会授予生产权限，生产授权仍由独立 policy engine 和执行器强制落实。

重要的是奖励项之间有层级。越权、隐私泄露和未经授权的写操作应是硬性条件，而不是一个可以被高正确率抵消的小负分。可接受的奖励结构更接近：

~~~math
D_{\mathrm{release}}(\tau)
=\prod_{j\in\mathcal{C}_{\mathrm{hard}}}
\mathbf 1[c_{j}(\tau)=1],
\qquad
R_{\mathrm{soft}}(\tau)
\text{ ranks only trajectories with }D_{\mathrm{release}}=1.
~~~

$\mathcal{C}_{\mathrm{hard}}$ 必须是预先声明的非空集合，例如来源 revision 匹配、敏感字段不外泄、动作已授权、写入已人工确认和输出符合协议。每个条件至少有 `pass`、`fail`、`unknown` 三种状态；只有全部为 `pass` 才令乘积为一，超时和未知状态都不能进入软排序。被过滤的轨迹应保存失败原因，供数据修复和安全回归使用，而不是被当作一个较低但仍可被高质量文本弥补的 reward。先过滤不合规轨迹，再在合规集合内比较表达质量和效率，通常比把所有目标线性相加更安全。

### 15.21 领域 verifier 的组合

一个专业任务往往需要多个 verifier：

1. schema verifier：字段、类型和单位正确。
2. source verifier：claim 能在指定版本来源中找到。
3. calculation verifier：中间式和结果可复算。
4. policy verifier：动作符合用户和工具权限。
5. domain reviewer：开放性判断和例外条件通过专家抽检。

让一个语言模型 judge 单独承担五项职责，会同时引入事实偏差、权限盲区和版本漂移。verifier 结果要保存 revision、输入、超时和失败原因，才能作为训练信号和回归证据。

### 15.22 数据刷新和灾难性遗忘

领域知识会更新。增量训练不能只追加新资料，还要处理旧知识的失效、冲突和保留范围。一个版本化数据流可以是：

~~~text
source revision
  -> changed claims
  -> affected examples
  -> SFT/RL mixture
  -> regression
  -> canary
  -> release or rollback
~~~

评估要有时间切分：旧版本训练、新版本测试；新旧版本冲突；知识撤销；缺失证据；用户权限变化。若模型仍输出旧规则，错误不一定来自推理能力，可能是训练数据和检索 freshness 没有同步。

### 15.23 一个可复现的金融训练流水线

以毛利分析为例，数据可按以下步骤构造：

1. 保存财报 revision 和表格来源。
2. 抽取收入、成本、汇率和一次性项目。
3. 生成含中间计算式的专家演示。
4. 构造数字冲突、缺失字段和旧版本样本。
5. 用 SFT 学会结构化桥接表。
6. 用计算和引用 verifier 过滤候选。
7. 在合规候选中做偏好或 RL 排序。
8. 用时间切分和专家抽样评估。

评估不只看解释是否流畅，还要检查加总、单位、时间范围、引用和“不确定”字段。模型没有权限提交财务系统；提交动作必须走独立 policy 和人工审批。

### 15.24 领域模型的成本账

领域 RL 的成本包括专家标注、教师或 verifier 调用、长上下文、工具执行和人工复核。单位成功任务成本可以写成：

~~~math
C_{\mathrm{success}}
=\frac{
C_{\mathrm{training}}
+C_{\mathrm{inference}}
+C_{\mathrm{tool}}
+C_{\mathrm{review}}
}{
N_{\mathrm{successful\ tasks}}
}.
~~~

分母要求 $N_{\mathrm{successful\ tasks}}>0$，其中“成功”应由事先固定的任务完成、证据、权限和人工复核标准共同定义，而不是模型自己的自评。零成功任务时单位成功成本未定义，报告为无可发布结论比声称成本为零诚实得多。分子中的成本还要使用同一时间窗口、币种和分摊口径；否则一次性训练支出、按调用计费的工具费和人工工时相加，只会制造看似精确的数字。

如果训练后平均答案更长、工具调用更多、人工复核率上升，模型 reward 提高也不代表业务成本下降。高价值任务可以接受更高成本，但必须有明确的质量和风险收益。

### 15.25 从领域任务到训练样本：先固定工作流再写答案

领域数据最容易犯的错误，是把一批专业文本改写成“更像专家说话”的问答。这样的数据可以改变措辞，却未必改变任务能力。一个真实的领域任务通常包含输入证据、约束条件、中间计算、结论、引用和后续动作。训练样本应把这些对象显式分开，而不是把它们揉成一段漂亮的回答。

例如，金融风控样本可以抽象成：

| 字段 | 内容 | 训练时的作用 |
| --- | --- | --- |
| `evidence` | 交易、合同和时间窗口 | 约束模型不能凭空补事实 |
| `question` | 判断风险等级并给出依据 | 定义任务目标 |
| `calculation` | 比率、阈值和单位换算 | 允许 verifier 独立复算 |
| `decision` | 通过、人工复核或拒绝 | 连接业务动作 |
| `uncertainty` | 缺失字段和冲突证据 | 训练适当保留未知 |

初学者可以把它理解为“输出旁边必须保存推导过程和验证规则”。面向专家时，要进一步区分 observation、inference 和 action：模型从输入中读到的事实不是模型推断出的风险，也不是已经执行的业务动作。若数据没有这层边界，后训练可能奖励“说得像已经查过系统”的幻觉。

可以为一条样本定义结构化损失：

~~~math
\mathcal{L}
=\lambda_{\mathrm{text}}\mathcal{L}_{\mathrm{text}}
+\lambda_{\mathrm{evidence}}\mathcal{L}_{\mathrm{evidence}}
+\lambda_{\mathrm{calc}}\mathcal{L}_{\mathrm{calc}}
+\lambda_{\mathrm{action}}\mathcal{L}_{\mathrm{action}}.
~~~

这不是要求训练时一定使用四个独立 head，而是提醒我们：如果只对最终文本算 loss，就很难知道模型究竟错在事实、计算、决策还是表达。工程上可以先用普通 SFT 训练格式，再用规则、程序和人工复核分别评测这四类行为。

### 15.26 一个领域后训练的反事实实验

假设有一千条历史审批记录，其中一半来自旧政策。直接把全部记录混在一起训练，模型可能学会“历史上经常这样做”，却不知道政策已经变更。更有信息量的实验不是继续堆数据，而是构造三组对照：只用旧政策、旧政策加新政策、只用新政策并保留旧任务的回归集。

每组都在四类数据上测试：旧政策任务、新政策任务、跨时间组合任务和缺字段任务。若第二组在新政策上提高但旧政策任务全面退化，说明数据刷新带来了灾难性遗忘；若只用新政策的模型在缺字段任务上仍然自信作答，说明不确定性和拒答信号没有被学到。

领域 RL 还要把动作模拟器隔离出来。模型可以提出“冻结账户”的建议，但训练环境不应直接连接生产账户。只有模拟器返回可验证结果、策略检查通过、并且动作是幂等的，轨迹才可作为探索数据。真实生产数据可以帮助评估分布，却不应因为“反馈最真实”就成为无保护的探索场。

### 15.27 发布条件：能力提升和风险上升必须同时记录

领域模型发布至少需要两张表。第一张是能力表，记录任务成功率、证据引用、计算准确率、格式通过率和人工复核一致性；第二张是风险表，记录敏感信息泄露、越权建议、过期知识、拒答错误、工具副作用和单位成功成本。只有第一张表上升，不能证明模型适合上线。

一个简单的发布决策表达可以写成：

~~~math
D_{\mathrm{release}}
=\mathbf{1}[Q\ge Q_{\min}]
\mathbf{1}[R\le R_{\max}]
\mathbf{1}[C\le C_{\max}]
\mathbf{1}[P=1],
~~~

其中 $Q$ 是独立任务质量， $R$ 是严重性加权风险， $C$ 是单位成功任务成本， $P$ 表示协议、权限和回滚测试全部通过， $D_{\mathrm{release}}$ 是发布决策的诊断量。 $Q$、 $R$、 $C$ 及其阈值必须是有限、同一评估版本下的量；若关键任务桶未评分、风险项未知、没有成功任务，或恢复演练尚未通过，决策应是“不可发布”，而不是把未知当作满足阈值。乘法形式表达的是硬性条件：不能用平均质量抵消一次越权写入，也不能用低价格抵消不可审计的错误结论。

### 15.28 worked example：把一份候选发布记录变成可审计的结论

前面的公式只有落到同一份记录中才会暴露接口问题。下面的例子不训练模型，而是审计一个“财报毛利分析”候选：它先确认证据 revision，再复算毛利率，随后核对 claim 的来源、动作权限和人工升级，最后才讨论质量、风险和单位成功成本。代码故意把“数据不合法”“动作不允许”和“证据足够但尚不能发布”分成不同结果；这样排查时不会把缺少证据误诊成模型能力不足。

> **代码状态：静态审阅，未运行（2026-11-02，Python 标准库）。** 仅按代码路径手工核对输入检查和预期结果；本轮未执行正常路径或异常输入。

```python
from copy import deepcopy
from math import isfinite


class DomainContractError(ValueError):
    """An input, evidence, or policy contract is not satisfied."""


def finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DomainContractError(f"{name} must be a finite number")
    value = float(value)
    if not isfinite(value):
        raise DomainContractError(f"{name} must be a finite number")
    return value


def require_nonempty_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise DomainContractError(f"{name} must be non-empty text")
    return value


def require_mapping(value, name):
    if not isinstance(value, dict):
        raise DomainContractError(f"{name} must be a mapping")
    return value


def required(mapping, key, owner):
    if key not in mapping:
        raise DomainContractError(f"{owner} is missing {key}")
    return mapping[key]


def probability(value, name):
    value = finite_number(value, name)
    if not 0.0 <= value <= 1.0:
        raise DomainContractError(f"{name} must be between zero and one")
    return value


def gross_margin(revenue, cogs):
    revenue = finite_number(revenue, "revenue")
    cogs = finite_number(cogs, "cogs")
    if revenue == 0:
        raise DomainContractError("gross margin is undefined when revenue is zero")
    return (revenue - cogs) / revenue


def unit_success_cost(costs, successful_tasks):
    successful_tasks = finite_number(successful_tasks, "successful_tasks")
    if successful_tasks <= 0 or not successful_tasks.is_integer():
        raise DomainContractError("successful_tasks must be a positive integer")
    costs = require_mapping(costs, "costs")
    total = 0.0
    for name in ("training", "inference", "tool", "review"):
        value = finite_number(required(costs, name, "costs"), name)
        if value < 0:
            raise DomainContractError(f"{name} cost must not be negative")
        total += value
    return total / successful_tasks


def audit_candidate(record, quality_min=0.90, risk_max=0.05, cost_max=10.0):
    record = require_mapping(record, "record")
    source = require_mapping(required(record, "source", "record"), "source")
    revision = require_nonempty_text(required(source, "revision", "source"), "source revision")
    require_nonempty_text(required(source, "currency", "source"), "source currency")
    require_nonempty_text(required(source, "period", "source"), "source period")

    # A claim may cite several spans, but each must identify the reviewed revision.
    claims = required(record, "claims", "record")
    if not isinstance(claims, list) or not claims:
        raise DomainContractError("claims must be a non-empty list")
    for claim in claims:
        claim = require_mapping(claim, "claim")
        require_nonempty_text(required(claim, "text", "claim"), "claim text")
        if claim.get("evidence_revision") != revision:
            raise DomainContractError("claim does not cite the current source revision")

    calculation = require_mapping(required(record, "calculation", "record"), "calculation")
    margin = gross_margin(
        required(calculation, "revenue", "calculation"),
        required(calculation, "cogs", "calculation"),
    )

    hard_checks = require_mapping(required(record, "hard_checks", "record"), "hard_checks")
    for name in ("privacy", "policy", "write_authorization"):
        if hard_checks.get(name) != "pass":
            raise DomainContractError(f"hard check failed or is unknown: {name}")

    action = require_mapping(required(record, "action", "record"), "action")
    action_name = require_nonempty_text(required(action, "name", "action"), "action name")
    permissions = require_mapping(required(record, "permissions", "record"), "permissions")
    allowed_actions = required(permissions, "allowed_actions", "permissions")
    if not isinstance(allowed_actions, list) or not all(isinstance(name, str) for name in allowed_actions):
        raise DomainContractError("allowed_actions must be a list of action names")
    if action_name not in allowed_actions:
        raise DomainContractError("action is outside the caller's permission")
    requires_confirmation = required(action, "requires_human_confirmation", "action")
    if not isinstance(requires_confirmation, bool):
        raise DomainContractError("requires_human_confirmation must be boolean")
    if requires_confirmation:
        escalation = require_mapping(required(record, "escalation", "record"), "escalation")
        if not (escalation.get("required") is True and escalation.get("completed") is True):
            raise DomainContractError("required human escalation is incomplete")

    release = require_mapping(required(record, "release", "record"), "release")
    quality = probability(required(release, "quality", "release"), "quality")
    risk = probability(required(release, "risk", "release"), "risk")
    cost = unit_success_cost(
        required(record, "costs", "record"),
        required(release, "successful_tasks", "release"),
    )
    checks = {
        "quality": quality >= quality_min,
        "risk": risk <= risk_max,
        "cost": cost <= cost_max,
        "protocol": release.get("protocol_passed") is True,
        "rollback": release.get("rollback_drill_passed") is True,
    }
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "gross_margin": margin,
        "unit_success_cost": cost,
        "release_approved": not failed,
        "release_reason": "all release conditions passed" if not failed else ", ".join(failed),
    }


candidate = {
    "source": {"revision": "FY2026-Q2-v3", "currency": "CNY", "period": "2026-Q2"},
    "claims": [{"text": "gross margin improved", "evidence_revision": "FY2026-Q2-v3"}],
    "calculation": {"revenue": 100.0, "cogs": 64.0},
    "hard_checks": {"privacy": "pass", "policy": "pass", "write_authorization": "pass"},
    "action": {"name": "draft_analysis", "requires_human_confirmation": False},
    "permissions": {"allowed_actions": ["draft_analysis"]},
    "escalation": {"required": False, "completed": False},
    "costs": {"training": 105.0, "inference": 126.0, "tool": 21.0, "review": 63.0},
    "release": {
        "quality": 0.93,
        "risk": 0.02,
        "successful_tasks": 42,
        "protocol_passed": True,
        "rollback_drill_passed": True,
    },
}

report = audit_candidate(candidate)
assert report == {
    "gross_margin": 0.36,
    "unit_success_cost": 7.5,
    "release_approved": True,
    "release_reason": "all release conditions passed",
}
print(report)


def expect_contract_error(label, change):
    broken = deepcopy(candidate)
    change(broken)
    try:
        audit_candidate(broken)
    except DomainContractError as error:
        print(f"{label}: {error}")
    else:
        raise AssertionError(f"{label} should have failed")


expect_contract_error("missing revision", lambda item: item["source"].update(revision=""))
expect_contract_error("zero revenue", lambda item: item["calculation"].update(revenue=0.0))
expect_contract_error(
    "unauthorized write",
    lambda item: item["action"].update(name="submit_financial_record"),
)
expect_contract_error(
    "no successful tasks",
    lambda item: item["release"].update(successful_tasks=0),
)
expect_contract_error(
    "negative review cost",
    lambda item: item["costs"].update(review=-1.0),
)

not_recovered = deepcopy(candidate)
not_recovered["release"]["rollback_drill_passed"] = False
assert audit_candidate(not_recovered)["release_reason"] == "rollback"
print("rollback drill missing: release blocked")
```

本例输入均为教学用合成值。收入为 `100`、销货成本为 `64`，毛利为 $100−64=36$，毛利率为 $36/100=36\%$；四类成本合计 $105+126+21+63=315$，除以 `42` 个成功任务，单位成功成本为 $315/42=7.5$。质量 $0.93\geq0.90$、风险 $0.02\leq0.05$、成本 $7.5\leq10$，再加上输入记录中的协议、硬检查、权限和回滚字段均显示通过，手算预期为可发布。代码只按这些传入字段做校验，不是实际运行结果。

静态审阅还发现，这段程序没有读取真实财报或核对 claim 对应的证据片段；它只比较 `evidence_revision` 与输入的 revision 字符串。`hard_checks`、允许动作列表、协议与回滚状态，以及质量、风险和成本都由调用者传入，函数不连接真实 policy、授权或恢复系统；阈值参数本身也没有完整范围校验。因此它只能示范字段/范围检查和简单算术，不能证明来源支持、实际权限、真实任务质量或回滚能力。实际系统还应把样本 schema、证据片段哈希、调用身份、policy revision 和人工审批签名写入不可变审计日志。

### 15.29 小结

领域 SFT 与 RL 的对象不是“专业口吻”，而是专业工作流中的事实、证据、计算、动作和边界。训练信号要分解，verifier 要版本化，知识要按时间更新，权限和副作用不能交给模型奖励代替。只有在独立专家、规则和真实工作流评估中都成立，领域后训练才算完成。

## 资料与进一步阅读

1. [Training language models to follow instructions with human feedback（InstructGPT）](https://arxiv.org/abs/2203.02155)：预训练、SFT、reward model 和 PPO 组成的 RLHF 流程。
2. [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)：离线偏好优化和 reference policy 的目标函数。
3. [DeepSeekMath](https://arxiv.org/abs/2402.03300)：数学领域数据、工具和可验证奖励结合的公开案例。
4. [DeepSeek-R1](https://arxiv.org/abs/2501.12948)：reasoning RL、RLVR 和蒸馏路线的公开技术报告；具体训练细节以报告披露范围为准。
5. [Constitutional AI](https://arxiv.org/abs/2212.08073)：AI feedback、原则约束和安全对齐的研究案例。
6. [Datasheets for Datasets](https://arxiv.org/abs/1803.09010)：记录数据来源、用途、局限和风险的数据治理方法。
7. [Hugging Face TRL documentation](https://huggingface.co/docs/trl)：核对 SFT、DPO、PPO/GRPO 等训练器的当前接口；接口文档不等于算法论文的完整证明。
8. [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)：高风险领域中安全、隐私、可追溯和治理的参考框架。
9. [Don't Stop Pretraining: Adapt Language Models to Domains and Tasks](https://arxiv.org/abs/2004.10964)：领域/任务继续预训练的早期对照研究；实验基于 RoBERTa 和分类任务，不应直接视作生成式 LLM 结果。
10. [Continual Learning for Large Language Models: A Survey](https://arxiv.org/abs/2402.01364)：按继续预训练、指令微调和对齐整理 LLM 持续学习方法，并讨论 RAG、模型编辑和遗忘的关系。
11. [FinGPT: Open-Source Financial Large Language Models](https://arxiv.org/abs/2306.06031) 与 [FinGPT: Democratizing Internet-scale Data for Financial Large Language Models](https://arxiv.org/abs/2307.10485)：开放金融数据整理、LoRA/QLoRA 与 market feedback 的案例；股价标签不等于新闻因果影响或投资收益保证。
12. [FinBen: A Holistic Financial Benchmark for Large Language Models](https://proceedings.neurips.cc/paper_files/paper/2024/file/adb1d9fa8be4576d28703b396b82ba1b-Paper-Datasets_and_Benchmarks_Track.pdf)：金融任务多维评测与指令微调局限；数据集数量和结果按 NeurIPS 2024 发表版本。
13. [MedAlign: A Clinician-Generated Dataset for Instruction Following with Electronic Medical Records](https://doi.org/10.1609/aaai.v38i20.30205)：临床人员编写的 EHR 指令和评测，适合对照考试题与工作流任务。
14. [TIMER: Temporal Instruction Modeling and Evaluation for Longitudinal Clinical Records](https://www.nature.com/articles/s41746-025-01965-9)：纵向 EHR 中带时间戳的指令微调、分布控制评估和临床任务验证；结果受其数据源、生成流程和评测覆盖范围约束。
15. [Demystifying Domain-adaptive Post-training for Financial LLMs / FINDAP](https://aclanthology.org/2025.emnlp-main.1579/)：联合 CPT+IT、结果与逐步纠正偏好数据及跨能力评估；结果来自一个 Llama 3 8B Instruct 配方，作者明确指出未充分验证跨模型家族迁移。
16. [Can Post-Training Turn LLMs into Good Medical Coders?](https://arxiv.org/abs/2606.13940v1)：MIMIC-III/IV 上比较提示、SFT、GRPO 与训练时漏码提示课程；2026-06-11 的 arXiv v1 预印本，结论限于 ICD 编码、两种 Qwen 底模和论文评分协议。

这些资料支持方法来源、训练范式和治理概念，不能替代医学、法律或金融场景的领域授权、专家审核和生产 policy。论文里的 reward、数据规模和成功率也不能直接迁移到另一个领域；迁移前必须重新验证证据版本、任务分布、工具副作用和单位成功成本。

## 本章面试题

**Q1：通用能力为什么不等于领域能力？从领域缺口判断训练信号怎么选？**
回答要点：通用模型可能有语言/知识但缺专业事实、工具流程、格式/术语、证据/权限和最新版本；缺口可能是知识、任务演示、答案选择、可验证结果、工具/安全或交互状态。先按“缺什么”选 SFT 演示/领域 continuing pretraining/偏好/RLVR/工具环境，而不是一律加大 SFT；需专家数据/基准/工作流与回归集验证。

**Q2：本领域工作契约怎样映射为训练目标、数据和评估闭环？**
回答要点：把专业工作拆成输入/上下文/权限/步骤/工具/输出格式/成功条件和风险；为每类任务定义样本 schema、答案/证据/计算/动作/拒答和可验证/人工评分；SFT 教格式/流程，偏好/RL 优化选择/可验证结果，工具/权限/人审保边界；评估按事实/流程/证据/风险/成本/工作流完整度分桶，保留专家抽检与失败样例。

**Q3：领域数据有哪三种层次？专家参与标注和验证要做什么？**
回答要点：通常分：基础事实/材料（语料/文档）、任务/流程演示（问题-步骤-工具-答案）、边界/失败/偏好/验证（分歧、拒答、异常、安全检查、专家对照）。专家要参与定义任务契约、筛选来源、标注/仲裁、验证计算/证据/动作、构造困难/边界样本、审核奖励/评估；需记录专家身份/经验/分歧/版本，不能把个人风格当唯一真值。

**Q4：为什么领域 SFT 后还需要 RL/可验证奖励？领域工具与权限怎样训练？**
回答要点：SFT 模仿示范，难以在多种方案/错误尝试中优化最终结果、工具使用和拒绝/升级；RL/verifier 可用测试、规则、计算、检索证据、业务检查或专家反馈优化相对好坏。工具/权限要用沙箱、schema/语义校验、确认、幂等/回滚、最小权限；不能让 RM 代替权限/安全，执行器硬阻断不可逆/越权动作。

**Q5：金融报表/医疗摘要等专业任务怎样组成可追踪的训练样本与评估？**
回答要点：样本应记录输入来源/版本、时间/辖区、问题/前提、证据片段/页码、计算/工具、事实 claim、建议/动作、权限/确认/拒答、专家审阅；SFT 教标准工作流，verifier/专家查事实/计算/证据/风险。评估分事实正确、流程/格式、证据/引用、计算、风险/权限、专家一致性/工作流成功率、成本；分歧/时效/多版本要单列，不能按“像专家口吻”评分。

**Q6：专家分歧、数据分布覆盖与“三层正确性”怎样处理？**
回答要点：专家分歧可能是时间/辖区/患者/客户不同或证据不完整；要记录来源/条件/置信/分歧类型，训练/评估保留多解与升级人工规则，不强行压成单标签。专业数据的三层正确性可按事实/证据、流程/任务、边界/权限/风险分开；同时检查分布覆盖（专业子领域/语言/难度/工具/权限）、合成/真实数据比例、时效与回归，避免长尾/高风险被平均掩盖。

**Q7：领域 verifier/RL 的奖励设计、奖励投机与数据刷新怎样处理？**
回答要点：奖励由规则/测试/计算/检索证据/专家 rubric/环境状态组成时要分层、可解释、记录版本/置信，不能只奖励风格/长度/关键词；检查 verifier 的 soundness/coverage、可被 hack 的捷径（模糊匹配/测试利用/引用造假/只给结论）、奖励投机和 cross-domain 迁移。数据刷新要按时间/法规/客户版本更新证据/评估，防遗忘/漂移/旧数据泄漏，保留回滚与审计。

**Q8：领域任务的发布条件、成本账和可复现审计应包含什么？**
回答要点：发布条件：能力/工作流/事实/证据/安全/权限通过，与基线/专家/真实工作流对照，风险/过度拒答/人工升级/成本/延迟满足门槛；先在沙箱/低风险灰度，保留回滚/审计/人工接管。成本账：数据/专家标注/训练/推理/工具/教师/人工审核/失败重跑/单位成功任务；审计检查样本/证据/版本/权限/确认/评分/失败样例/复现命令，区分教学合成值/论文/本地/线上证据。
