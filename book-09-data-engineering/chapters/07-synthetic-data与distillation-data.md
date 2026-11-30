# 第七章：Synthetic Data 与 Distillation Data

前面几章讨论的大多是自然产生的数据：网页、代码仓库、数学题、专业文档、论坛、书籍和论文。本章讨论另一类越来越重要的数据：合成数据和蒸馏数据。

合成数据是由规则、程序、模拟器或模型生成的数据。蒸馏数据通常是强模型作为 teacher，为弱模型或小模型生成回答、解释、偏好或推理轨迹，让 student 模型学习 teacher 的行为。

合成数据和 teacher 生成的监督信号已经出现在指令微调、数学与代码任务、工具使用和多语言训练等研究中，但某类数据是否有用取决于任务、生成器、筛选方法和训练预算；“由模型生成”本身不代表质量高或可用。

但合成数据不是免费午餐。它可以快速扩充能力，也可能制造同质化、错误放大、评估污染、teacher 偏差继承和数据退化。

本章讨论合成数据和蒸馏数据的训练、评估、治理和风险控制。合成数据不是绕过模型服务条款、复制专有模型能力、生成有害内容或规避安全策略的方法；任何 teacher 输出都必须有明确授权、可追踪来源和适用范围。

## 0. 合成数据是可审计的分布编辑

合成数据工程的核心不是一次生成多少文本，而是把目标能力、seed、生成器、验证器、配比和训练结果连成一条可回放的链路：

```mermaid
flowchart TD
    A["定义目标能力、用途与评测切片"] --> B["登记 seed 来源和使用授权"]
    B --> C{"选择生成方式"}
    C --> D["规则、程序或模拟器"]
    C --> E["获准使用的 teacher 模型"]
    D --> F["固定 generator、prompt 和采样版本"]
    E --> F
    F --> G["生成候选并保存来源血缘"]
    G --> H["执行任务专属验证"]
    H --> I["去重并检查安全、隐私和评测重叠"]
    I --> J["按目标和预算构造训练版本"]
    J --> K["同预算训练并评估收益与回归"]
    K -.->|调整 seed、teacher 或过滤策略| B
```

读图时把“获准生成”与“样本通过验证”看作两道独立门：授权不说明答案正确，答案质量也不能抵消来源、隐私或评测污染问题。评估结果应反馈到新的 seed、teacher 或规则版本；每次比较固定训练预算和留出切片，避免把生成数量当作收益。

Self-Instruct、WizardLM/Evol-Instruct、phi-1、Orca、经典 knowledge distillation、Distilling Step-by-Step 以及 model collapse 相关研究提供了不同证据层面的入口。本章会区分这些论文真正展示的实验结果与工程上的教学抽象，并进一步讨论 teacher 授权、prompt/sampling 记录、正确性验证、自然数据锚点和数据退化。

---

## 1. 先建立直觉：为什么要合成数据？

自然数据有两个问题：不够可控，也不一定覆盖你想要的能力。

例如，你想训练模型学会复杂指令跟随。互联网上当然有问答和教程，但不一定有大量“清晰指令 -> 高质量回答”的样本。你想训练数学分步推理，网页上有题目和答案，但步骤可能缺失、错误或格式混乱。你想训练安全拒答，自然语料里可能有风险内容，但不一定有安全、合规、边界清晰的回答。

合成数据的价值在于：它可以按目标能力主动构造训练样本。

可以把合成数据想成“定制练习册”。自然数据像从世界各地收来的书，有价值但混杂；合成数据像老师根据学生短板编的练习，目标明确、格式统一、覆盖可控。

但练习册质量取决于出题老师。如果老师水平高、覆盖广、验证严格，练习册很有用。如果老师重复、偏科、答案错误，学生会被带偏。

---

## 2. 来龙去脉：从数据增强到大模型自举

合成数据不是大模型时代才有。传统机器学习里早就有数据增强：图像旋转裁剪、语音加噪、机器翻译回译、规则生成样本等。这些方法的目标是增加数据量、提升鲁棒性、覆盖边界情况。

大模型时代，合成数据的形态发生了变化。模型本身可以生成高质量文本、代码、题目、解释和对话，于是数据生成不再只是简单扰动，而是能力自举。

Self-Instruct 是一个代表性工作。它用模型生成 instructions、inputs 和 outputs，过滤无效或相似样本，再用这些合成指令数据微调模型；其结果说明这条生成与过滤路线在论文设置中可行，不代表任意生成器或任务都能获得同样收益。[Self-Instruct](https://arxiv.org/abs/2212.10560)

WizardLM/Evol-Instruct 进一步研究复杂指令生成：从初始指令出发逐步改写约束和任务结构。复杂度提升只有在指令仍可回答、约束一致、答案可验证时才可能有训练价值；论文结果绑定其生成配方和评测。[WizardLM](https://arxiv.org/abs/2304.12244)

phi-1 报告了 textbook-quality web 数据与 GPT-3.5 合成教材/练习用于小型代码模型训练的案例；这支持在明确任务和筛选流程下研究高质量合成内容，不支持跨模型或跨领域的固定比例结论。[Textbooks Are All You Need](https://arxiv.org/abs/2306.11644)

---

## 3. Synthetic data 和 distillation data 的区别

这两个概念有重叠，但关注点不同。

Synthetic data 强调数据是人工或模型生成的，不是自然采集来的。生成方式可以是规则、程序、模拟器或 LLM。

Distillation data 强调 teacher-student 关系：teacher 为 student 提供回答、解释、偏好、分数或概率分布等监督信号。两者是不同维度；teacher 生成的回答可以同时是合成数据和蒸馏数据。

例子：

1. 用规则生成 10 万道算术题：synthetic data，但不一定是 distillation。
2. 用 GPT-4 给指令生成高质量答案：既是 synthetic data，也是 distillation data。
3. 用模拟器生成机器人状态轨迹：synthetic data。
4. 用强代码模型为问题生成参考实现和解释：distillation data。
5. 用 teacher 模型给多个回答排序：偏好蒸馏数据。

合成数据关注“来源是否由规则或模型生成”，蒸馏数据关注“是否存在 teacher 到 student 的监督关系”；字段应分别记录 `origin`、`generator`、`teacher` 和 `student objective`。只用一个互斥枚举会丢掉重叠信息；统计比例时，同一条记录只能计一次。

### 3.1 关键公式与审计指标

先看后文审计 demo 里的六条记录。它们都来自同一个候选批次；表格先说明哪些证据能决定去留，后面再把同一批记录写成可统计的公式。

| 样本 | 来源与当前证据 | 处理结果 | 判断依据 |
| --- | --- | --- | --- |
| `distill_tool_trace` | 合成来源；`distilled=true`；teacher 为 `owned_teacher`；质量分 `0.91`；已验证且有授权 | 保留 | 样本通过任务校验，teacher 输出可用于当前用途 |
| `syn_code_tests` | 合成来源；`distilled=false`；质量分 `0.87`；已验证且有授权 | 保留 | 这是合成数据，但没有 teacher-student 蒸馏关系 |
| `syn_math_wrong` | 合成来源；质量分 `0.83`，但独立校验未通过 | 拒绝 | 高于候选质量阈值，不代表答案或过程正确 |
| `distill_unauthorized` | 合成来源；`distilled=true`；质量分 `0.90`、已验证，但 teacher 使用未授权 | 拒绝 | 使用授权是单独门禁，质量分不能覆盖它 |
| `syn_benchmark_leak` | 合成来源；质量分 `0.84`、已验证，但命中评测集污染 | 隔离 | 样本正确也不能用于会污染当前评测的训练批次 |
| `real_user_private` | 自然来源；质量分 `0.78`；含 PII | 拒绝 | 来源自然、答案可用也不能越过隐私门禁 |

从这几条记录可以先得出三条操作规则：`origin` 说明样本怎样产生，`distilled` 说明它是否携带 teacher 到 student 的监督关系，两种标签可以同时成立；质量分只帮助排序，不能代替授权、正确性、隐私或污染检查；每种任务需要不同的验证证据。第 0 节的流程图负责展示整条生成链，这张记录表则让读者沿单条样本看决策。接下来用公式压缩这些已经看见的关系，方便做批次审计。

一条记录应保存样本内容和它的生成血缘。下面是用于讨论的概念表示；§18.1 的小 demo 为了聚焦门禁，只保留其中一部分审计字段：

~~~math
s_{i} = (x_{i}, y_{i}, a_{i}, t_{i}, p_{i}, q_{i}, r_{i}, z_{i})
~~~

$x_i$ 是指令或上下文，$y_i$ 是生成答案或轨迹，$a_i$ 是目标能力标签，$t_i$ 是 generator/teacher 标识，$p_i$ 是 prompt、模型版本和采样参数版本，$q_i$ 是质量信号，$r_i$ 是风险信号，$z_i$ 保存授权、验证、去重、污染和数据版本等元数据。真实数据平台还应保存原始输入、处理事件和样本血缘，不能只留一个总分。

来源与 teacher 关系要分开记：

~~~math
o_{i} \in \{\mathrm{natural},\mathrm{synthetic}\},\quad d_{i} \in \{0,1\}
~~~

`o_i` 表示自然来源或合成来源；`d_i=1` 表示样本含有 teacher 给 student 的监督关系。因此 `distill_tool_trace` 同时是 synthetic 和 distilled，`syn_code_tests` 是 synthetic、但不是 distilled。若把它们压进互斥标签，统计合成与蒸馏占比时就会丢掉重叠关系。

同一条轨迹可以用不同训练目标学习。若 teacher 给出一份最终答案或工具轨迹，SFT 把它当作 hard target，训练 student 在相同上下文中生成目标 token。若 teacher 还能提供每个位置对多个候选 token 的概率，蒸馏可以进一步让 student 学这些 soft distribution。先看 SFT 的目标：

~~~math
L_{\mathrm{sft}} = -\frac{1}{N_{\mathrm{tok}}}\sum_{i=1}^{m} w_{i} \sum_{j=1}^{L_{i}}\log p_{\theta}(y_{i,j} \mid x_{i}, y_{i,1:j-1})
~~~

$m$ 是样本数；$L_i$ 只数实际参与 loss 的目标 token；$w_i\ge 0$ 是样本权重；$N_{\mathrm{tok}}=\sum_i(w_iL_i)$ 是加权后的有效 token 分母，必须大于零。采用 loss mask 时，必须按实际参与 loss 的 token 重算 $L_i$ 和分母。权重不能只看 teacher 分数，还要结合任务覆盖、独立验证、重复和风险。

例如，一个回答只训练三个目标 token，而 student 对正确 token 的条件概率依次为 `0.5、0.25、0.8`，取 $w=1$ 时，平均负对数似然是 $-(\ln 0.5+\ln 0.25+\ln 0.8)/3\approx0.768$。这个数字只说明该教学例中的 token loss 怎样计算，不代表这条生成答案质量为 `0.768`。

当 teacher 提供 soft distribution 时，问题从“student 是否复现 teacher 给出的一个答案”变成“student 在同一上下文下是否接近 teacher 的候选概率分布”。温度控制分布平滑程度；KL 比较两个分布的相对差异：

~~~math
L_{\mathrm{kd}} = \frac{\tau^{2}}{N_{\mathrm{ctx}}}\sum_{i=1}^{N_{\mathrm{ctx}}} D_{\mathrm{KL}}\left(p_{T,\tau}(\cdot \mid c_{i})\parallel p_{S,\tau}(\cdot \mid c_{i})\right)
~~~

$p_{T,\tau}$ 和 $p_{S,\tau}$ 分别是温度 $\tau$ 下 teacher 和 student 的概率分布，$c_i$ 是上下文，$N_{\mathrm{ctx}}$ 是有效蒸馏上下文数。实现也可能按 token 或 batch 归约，比较 loss 前要核对分母。若 teacher 只提供 hard answer，就没有完整 soft distribution 可算 KL，应使用 hard-label 的交叉熵监督。

用一个上下文手算：取 $\tau=2$，teacher 分布 $p_T=(0.8,0.2)$，student 分布 $p_S=(0.6,0.4)$，则 $D_{\mathrm{KL}}=0.8\ln(0.8/0.6)+0.2\ln(0.2/0.4)\approx0.0915$；乘 $\tau^2=4$ 后，$L_{\mathrm{kd}}\approx0.366$。这个演算只展示分布差异，不表示两个模型的整体能力差距。

质量分回答“在当前目标下样本怎样排序”，不是“这条样本能否直接进入训练”。如果希望质量分便于复核，可将不同来源的证据映射到固定区间后再组合：

~~~math
q_{i} = w_{v} V_{i} + w_{e} E_{i} + w_{d} D_{i} + w_{s} S_{i} - \lambda_{h} H_{i} - \lambda_{u} U_{i} - \lambda_{c} C_{i}
~~~

$V_i$ 是正确性证据，$E_i$ 是引用、测试或执行证据，$D_i$ 是覆盖或多样性贡献，$S_i$ 是内容安全质量，$H_i$ 是幻觉风险，$U_i$ 是近重复或模板化风险，$C_i$ 是评测污染风险。特征先按固定规则映射到 $[0,1]$，权重与惩罚系数非负，并在同一任务和数据版本内固定。因为有惩罚项，$q_i$ 可能小于 $0$；它是可审计代理分，不是概率或跨任务通用等级。授权、PII、严重安全问题与评测污染仍需独立门禁。

例如，若一个样本的正确性、外部证据、多样性和安全分分别为 `0.95、0.90、0.70、1`，幻觉、重复和污染风险分别为 `0.05、0.10、0`，教学权重为 `0.35、0.20、0.20、0.25`，惩罚系数为 `0.20、0.20、0.30`，则 $q=0.35\times0.95+0.20\times0.90+0.20\times0.70+0.25\times1-0.20\times0.05-0.20\times0.10-0.30\times0=0.8725\approx0.873$。这是排序代理的手算，不是准入或授权结论。

因此审计系统应并列存储硬门禁，而不是把所有决策混成一个分数：

~~~math
\mathrm{checks}_{i} = (\mathrm{quality\_ok}_{i}, \mathrm{authorized}_{i}, \mathrm{verified}_{i}, \mathrm{dedup\_ok}_{i}, \mathrm{safe}_{i}, \mathrm{contamination\_clear}_{i}, \mathrm{privacy\_clear}_{i})
~~~

`quality_ok` 按任务阈值判定；其余字段分别记录授权、答案/过程/引用验证、去重、安全、评测污染和隐私检查。比如 `distill_unauthorized` 的质量分达到 `0.90`，仍因 `authorized=false` 被拒；`real_user_private` 也不能因为来自自然数据就越过 PII 门禁。失败后可隔离、重生成、脱敏、人工复核或删除，动作需与失败原因对应。

当批次通过这些门禁后，再看报告中的比例。按 §18.1 固定输入手算：12 条候选共 `8,350` token，保留 6 条、共 `4,560` token，token 保留率约 `0.546`；synthetic 与 distilled 的并集为 `2,940` token，占保留集约 `0.645`；带 `distilled` 标签的 token 为 `780`，占比约 `0.171`。此外，保留样本覆盖 $10/10=1.0$ 个目标标签，原始样本中有 $1/12\approx0.083$ 条重复标记，保留样本的残余风险标记率为 $0/6=0$。这些量分别回答数据留存、来源结构、目标覆盖、重复和剩余风险问题，不能合成一个“数据质量总分”。

synthetic 与 distilled 的 token 并集占比定义为：

~~~math
R_{\mathrm{gen}} = \frac{\sum_{i \in G}(\mathrm{keep}_{i} T_{i})}{\sum_{i}(\mathrm{keep}_{i} T_{i})},\quad G = D_{\mathrm{syn}} \cup D_{\mathrm{distill}}
~~~

$T_i$ 是 token 数，`keep_i` 只能取 0 或 1；$G$ 是合成与蒸馏记录的并集，因此两种标签同时成立的记录只计一次。此指标的分母是保留集 token 总数；若保留集为空，指标应记为 `undefined`，不能写成 `0`。

目标能力覆盖率为：

~~~math
C_{\mathrm{cover}} = \frac{|A_{\mathrm{target}} \cap A_{\mathrm{kept}}|}{|A_{\mathrm{target}}|}
~~~

只有目标标签集合非空、且保留集有样本时覆盖率才有解释。重复度可按固定顺序比较每条样本与此前样本：

~~~math
R_{\mathrm{dup}} = \frac{1}{n-1}\sum_{i=2}^{n} I\left(\max_{1 \le j < i}(\mathrm{sim}(s_{i},s_{j})) > \tau_{\mathrm{sim}}\right), \quad n>1
~~~

这里的 $n$ 是参与比较的样本数；第一条没有前序样本，所以分母为 $n-1$。相似度方法、阈值和候选复核规则都要记录。§18.1 的 demo 只读取上游 `duplicate` 标记，没有计算 pairwise 相似度，因此报告的 $1/12\approx0.083$ 是逐条标记率，不能冒充上面的 pairwise 重复率。

残余风险标记率统计通过硬门禁后仍需复核的保留样本：

~~~math
R_{\mathrm{risk}} = \frac{1}{|S_{\mathrm{kept}}|}\sum_{i\in S_{\mathrm{kept}}} I(r_{i}=1)
~~~

$r_i\in\{0,1\}$ 是是否存在待补证据或人工判断的残余风险标记，不是风险概率，也不覆盖所有未知风险；没有保留样本时指标未定义。最后可以并列报告合成占比、覆盖、重复和残余风险：

~~~math
C_{\mathrm{syn}} = (R_{\mathrm{gen}}, C_{\mathrm{cover}}, R_{\mathrm{dup}}, R_{\mathrm{risk}})
~~~

这组量用来判断“哪类样本留下、目标是否覆盖、重复和残余风险是否可接受”，而不是单独证明 student 能力提升。token 统计为零、样本为空和测量值为零代表不同状态；例如没有保留样本时 `R_gen` 未定义，但有候选且全部被拒绝时 token 保留率是 `0`。后面的完整 demo 会把这些指标与每条拒绝原因、生成器版本和下一步动作一起输出。

---

## 4. 合成数据常见类型

大模型训练中的合成数据主要有以下类型：

1. 合成指令数据：instruction、input、output 三元组。
2. 合成对话数据：多轮用户和助手对话。
3. 合成数学数据：题目、解题步骤、答案、验证标签。
4. 合成代码数据：需求、代码、测试、解释、bug fix。
5. 合成领域数据：医学、法律、金融等场景问答和文档问答。
6. 合成安全数据：风险识别、拒答、边界解释、合规替代建议。
7. 合成工具调用数据：用户意图、工具选择、参数填充、结果总结。
8. 合成多语言数据：翻译、跨语言问答、低资源语言增强。
9. 合成偏好数据：chosen/rejected 回答对。
10. 合成评估数据：用于内部评测和回归测试的任务集。

不同类型的数据目标不同，生成和验证方法也不同。

---

## 5. 合成指令数据

指令数据是 instruction tuning 的核心。它让模型从“续写文本”转向“理解用户要求并完成任务”。

一条典型指令样本包括：

1. instruction：用户要求。
2. input：可选上下文。
3. output：理想回答。

合成指令数据的优势：

1. 可以快速扩大任务覆盖。
2. 可以补充长尾任务。
3. 可以控制格式和风格。
4. 可以构造不同难度。
5. 可以多语言扩展。

风险：

1. 指令类型重复。
2. 回答风格同质化。
3. teacher 幻觉被 student 学到。
4. 难度分布不真实。
5. 过度训练后模型变得模板化。

Self-Instruct 的关键启发不是“让模型随便生成数据”，而是“生成后必须过滤无效、重复和相似样本，并用评估验证收益”。

---

## 6. Evol-Instruct：让指令变复杂

普通合成指令容易停留在简单任务，例如总结、翻译、改写、列要点。模型如果只训练这些数据，面对复杂约束、多步骤任务、组合任务时容易失败。

Evol-Instruct 的思想是从简单指令出发，通过改写逐步提高复杂度，例如增加限制条件、增加推理步骤、增加输入复杂度、要求多角度分析或引入更具体场景。

它解决的问题是指令复杂度不足。

但复杂不等于高质量。复杂指令也可能不合理、不可回答、约束冲突或答案质量差。因此需要过滤和审计：

1. 指令是否清楚。
2. 约束是否一致。
3. 答案是否满足约束。
4. 难度是否真实有用。
5. 是否覆盖多种能力，而不是只会堆限制。

---

## 7. 推理轨迹数据

推理轨迹数据包含中间思路、步骤、证明、计算过程或解释。它在数学、代码、科学问答、规划和复杂决策中很重要。

推理轨迹的价值：

1. 给模型提供分步解决问题的模式。
2. 提升复杂任务可解释性。
3. 让模型学会检查中间结果。
4. 支持 verifier 或 judge 训练。
5. 可用于生成过程监督数据。

但推理轨迹也有明显风险：

1. 错误步骤会被学习。
2. 模型可能学会“看起来合理”的伪推理。
3. 轨迹可能过长，挤占有效上下文。
4. 不同任务不一定需要显式长推理。
5. 如果来自 teacher，student 可能模仿 teacher 的偏差和风格。

所以推理轨迹数据一定要重视正确性验证。数学题可以校验最终答案，代码题可以运行测试，领域题需要引用依据或专家抽检。

---

## 8. Teacher-student 蒸馏

蒸馏的基本思想是：用强模型教弱模型。

在大模型数据工程中，teacher 可以提供：

1. 高质量回答。
2. 分步解释。
3. 多候选答案。
4. 答案评分。
5. chosen/rejected 偏好对。
6. 错误分析。
7. 任务分解。
8. 工具调用轨迹。

student 通过监督微调或偏好训练学习这些数据。

蒸馏的好处：

1. 降低人工标注成本。
2. 把强模型行为迁移到小模型。
3. 构造更稳定的回答格式。
4. 补足长尾任务。
5. 支持私有模型能力定制。

蒸馏的风险：

1. teacher 的错误被继承。
2. teacher 的风格被过度模仿。
3. student 难以超过 teacher 的知识边界。
4. 可能违反 teacher 服务或数据使用条款。
5. 多代蒸馏可能导致数据分布退化。

工程上必须确认 teacher 输出的使用授权和合规边界。

teacher 参数更大或通用 benchmark 更高，并不保证它在目标语言和目标任务上生成的训练样本更好。2026 年 arXiv v3 预印本提出 Polyglot Score，将生成数据的内在指标与 student 下游表现结合；实验覆盖 10 个 teacher、6 种语言、超过 140 万条 SFT 样本和 240 个 student。作者报告，在其回归设置中，参数规模及多语言 benchmark 均未显著预测 PG-Score；其内在质量指标的前四个主成分解释了 93.3% 的指标方差，使用这些主成分预测 student 表现的线性模型在留出数据上的 $R^2=0.664$。这说明在该多语言 SFT 设置中，prompt 多样性、回答长度和流畅度等数据特征能提供有用的 teacher 筛选信号；它不证明这些特征普遍优于模型规模，也不保证迁移到其他语言、生成方法或评测集。[Polyglot Teachers（v3）](https://arxiv.org/abs/2604.11290v3)

落到项目里，不要直接按通用 benchmark 排名选 teacher。先固定同一批 seed、任务说明、输出格式和生成预算，让候选模型各生成一小批，再用目标任务的 verifier、人审抽样和覆盖切片比较“每条通过验证的样本成本”。如果目标是训练 student，还要固定 student、训练 token 和评测集，做小规模对照。ACL 2025 的 AgoraBench 在数学、指令跟随和代码生成设置中比较了 6 个模型、训练了 99 个 student；作者报告，不同模型在生成新题和改写现有题上有不同强项，生成能力也不必与直接解题能力同步。这支持为目标生成任务单独做小型 teacher 评估，不支持照搬其模型排名或质量特征。[AgoraBench](https://aclanthology.org/2025.acl-long.320/)

对多步工具任务，蒸馏数据也不一定要照抄 teacher 的完整轨迹。ICML 2026 的 SCoRe 让 student 先自己尝试，再由 teacher 纠正最早出错的一步；先用修正轨迹做 SFT，再从已经验证的前缀附近进行短程 RL。它把训练信号对准 student 当前的薄弱环节，代价是需要可靠的首错定位、验证前缀和额外训练阶段。论文报告的 7B student 与 72B teacher 的差距缩小，绑定其 12 个 agent benchmark 与具体训练配置，不构成所有任务都应加入 RL 的配方。[SCoRe（ICML 2026）](https://proceedings.mlr.press/v306/lyu26j.html)

---

## 9. Distillation data 不等于复制能力

蒸馏不是简单“复制某个闭源模型”。合规项目要关注授权、数据使用条款、输出归属和安全限制；技术上 student 学到的是经过筛选的行为信号，而不是 teacher 的参数或全部能力。

从技术角度看，蒸馏也不是直接复制参数。student 学到的是训练数据中的行为模式，受 student 容量、训练策略、数据覆盖、优化目标和评估体系限制。

合理的蒸馏场景包括：

1. 用自有 teacher 为自有 student 生成训练数据。
2. 使用授权允许的数据和模型输出。
3. 用专家审核后的 teacher 数据增强内部模型。
4. 用 teacher 辅助标注、评分和质量过滤。

不合理的做法包括无授权大规模复制专有模型输出、绕过限制获取数据或生成违反安全边界的内容。本书不讨论这类做法。

还要注意，teacher 信号不一定只存在于样本表面意思中。2026 年 *Nature* 一项研究报告：在其特定实验里，teacher 生成的数字序列、数学推理或代码样本，即使去掉了对某种行为特征的直接语义提及，也能让使用相同或行为匹配基座的 student 学到该特征；不匹配模型家族和 in-context 对照没有复现同样传递。这个结果不表示任意合成文本都携带隐藏行为，也不表示内容过滤没有作用；它提醒工程师保留 teacher 与 student 的基座/版本血缘，并在更换 teacher 后重新做目标行为和安全回归，不能只靠清洗可见文本判断迁移风险。[Language models transmit behavioural traits through hidden signals in data](https://doi.org/10.1038/s41586-026-10319-8)

---

## 10. 合成数据生成 pipeline

一个成熟的合成数据 pipeline 通常包括：

1. 目标定义：要补什么能力。
2. 种子数据：初始任务、领域文档、题型、用户场景。
3. 生成策略：prompt、模板、规则、模型、采样参数。
4. 多样性控制：任务类型、难度、语言、领域、格式。
5. 初步过滤：去重、长度、格式、无效样本、明显错误。
6. 质量评分：LLM judge、规则校验、模型评分、人工抽样。
7. 正确性验证：测试、计算、引用、事实核验、专家审计。
8. 安全过滤：风险分类、PII、政策边界、拒答质量。
9. 配比控制：不要让合成数据淹没自然数据。
10. 训练实验：小规模 ablation 验证收益和副作用。
11. 版本化：记录 teacher、prompt、参数、过滤器和数据版本。

这条链路的核心不是“生成很多”，而是“生成、过滤、验证、评估、迭代”。

企业 agent 的一个实际例子能看出这条链如何落地。ServiceNow 团队报告的 AutoSynthData 先用目标模型在环境中的失败和较强 teacher 的成功提炼能力规格卡，再据此生成新的任务状态、用户请求、可执行轨迹和 verifier；原评测任务用于定位能力缺口，但不直接交给生成器复用。每条候选都要检查任务能否执行、参考轨迹是否成功、verifier 是否能拒绝错误状态；通过的核心样本才用于扩写变体，批次层面再检查覆盖和重复。student 更新后重新评测，下一轮转向仍未解决的能力。团队在 EnterpriseOps Gym Hybrid 的一次实验中报告约 18 小时生成 2,000 条样本，SFT 后 mean Pass@1 增加 7.2 个百分点；这是其指定模型和环境中的作者报告，不是生成吞吐或收益保证。[AutoSynthData（ServiceNow CoreAI，2026）](https://huggingface.co/blog/ServiceNow-AI/autosynthdata)

---

## 11. 质量验证：合成数据最关键的一步

合成数据的问题不是不能生成，而是太容易生成。真正难的是验证。

不同任务的验证方法不同：

1. 数学题：校验答案、步骤、单位、边界条件。
2. 代码题：运行单测、静态检查、编译、lint。
3. 事实问答：检索证据、引用来源、人工抽检。
4. 翻译：双向一致性、人工评估、术语一致性。
5. 安全回答：边界是否正确，是否误拒或漏拒。
6. 工具调用：参数是否正确，工具结果是否被正确使用。
7. 领域问答：专家审计和权威资料对照。

如果验证缺失，合成数据很容易把 hallucination 包装成训练信号。

例如，一批教学假设的 40 道整数算术题分别经过答案检查和过程抽检：独立计算器确认 34 道答案正确；在这 34 道中，逐步复核只有 29 道推导有效。答案正确率是 34/40=0.85，有效过程占全部候选的 29/40=0.725；另外 5 道虽碰巧得到正确答案，却不能作为过程监督正例，6 道答案错误则隔离或重生成。若训练目标只要求最终答案，可另行评估答案标签；若要教模型生成可靠步骤，必须把过程通过率单独作为门槛。这里的计数是假设值，用来展示不同验证器回答不同问题。

工具使用数据的研究提供了直接的训练对照：EMNLP 2024 的 Quality Matters 用人工定义的正确性条件和模型辅助评估检查两个工具 benchmark，并报告经过验证的数据即使数量较少，也优于未验证数据训练出的模型。这个结果支持“先验证再计量”的流程，但指标和收益绑定该论文的 benchmark、teacher 和训练配置。[Quality Matters](https://aclanthology.org/2024.emnlp-main.285/)

如果合成数据是用来做评估集，还要验证“这批题是否像目标任务”，而不只是检查单题有没有标准答案。工具调用评估至少要看任务请求与中间响应、工具调用是否合法、最终状态/输出是否正确，以及换到下游评测时是否能区分系统表现。2026 年 SynAE 预印本把这些对象分成四类，并报告单一指标不足以描述合成评估数据的有效性、保真度和多样性；这是一种多轴审计思路，不是通用训练集评分器，也不能单凭合成题相似度证明其代表生产用户分布。[SynAE（2026 预印本）](https://arxiv.org/abs/2605.22564)

---

## 12. 去重和多样性控制

合成数据经常高度重复。模型会生成相似指令、相似开头、相似答案结构和相似解释模板。

常见重复包括：

1. 指令重复。
2. 任务类型重复。
3. 回答模板重复。
4. 推理步骤重复。
5. 领域场景重复。
6. 安全拒答话术重复。

控制方法包括：

1. embedding 聚类去重。
2. n-gram overlap 过滤。
3. 按任务类型分桶采样。
4. 控制难度分布。
5. 多 teacher 或多 prompt 生成。
6. 人工审计高频模式。
7. 对同质模板降权。

多样性不是为了好看，而是为了避免 student 学到单一风格。

合成数据多样性研究还发现，在其 350M/1.4B 模型、指定自然语料和预训练预算下，增加 topic 与 prompt 风格覆盖、减少每个 topic 的重复生成，和更好的下游结果相关；这不证明某个多样性分数可以单独预测任意任务的收益。[On the Diversity of Synthetic Data](https://arxiv.org/abs/2410.15226)

---

## 13. 数据退化风险

数据退化是需要测量的风险，不是所有合成数据必然导致的结果。一个具体风险路径是：模型输出逐代替代原始样本，生成器的偏好被反复采样，低频尾部和表达多样性在重复微调中减弱。

递归训练研究给出的是条件化证据。Findings NAACL 2024 在英文生成任务上的递归微调中观察到词汇、句法和语义输出多样性随迭代下降，在创造性任务上更明显；ICML 2025 的 Collapse or Thrive 则区分“每代用纯合成数据替换原数据”与“将生成数据和已有数据一同累积”的工作流，只有前者在论文所测设置中一致出现 collapse，累积流程呈现不同结果。[The Curious Decline of Linguistic Diversity](https://aclanthology.org/2024.findings-naacl.228/), [Collapse or Thrive](https://proceedings.mlr.press/v267/kazdan25a.html)

EMNLP 2025 对预训练合成数据的系统比较也发现，结果会随生成类型变化：其大规模实验中，重写文本单独训练与自然网页文本的速度不同于混合训练；某些预算下，约三分之一重写文本与三分之二自然网页文本的组合更快达到同一验证损失，而教材式合成数据单独训练在若干小预算下有较高下游损失。这些比例、损失和加速只绑定论文的模型、数据类型与训练预算，不能转成通用门槛。[Demystifying Synthetic Data in LLM Pre-training](https://aclanthology.org/2025.emnlp-main.544/)

表现包括：

1. 语言更模板化。
2. 观点更平均。
3. 长尾知识减少。
4. 错误事实被重复强化。
5. 难题覆盖下降。
6. 安全边界变得机械。
7. 多语言和小众表达被削弱。

工程上的防护应包括来源分层、保留经过授权且有代表性的非生成数据、验证合成样本覆盖与重复、比较不同代次，并用未参与生成和调参的切片评估长尾、事实、安全和语言多样性。保留比例和过滤方式应通过目标训练配方验证；现有研究没有给出跨领域通用的 collapse 阈值。

---

## 14. 合成数据在不同训练阶段的用法

### 14.1 预训练

预训练阶段可以把重写文本、教材式生成或可验证练习作为不同候选数据类型，分别做同预算对照；不能把论文中的某个合成比例直接当成通用 recipe。

### 14.2 继续预训练

继续预训练可以评估是否用合成数据补目标领域或能力短板，例如代码教材、数学练习或多语言问答；训练前应检查来源授权、目标域覆盖和原有能力回归。

### 14.3 SFT

SFT 是合成指令数据最常用的阶段。instruction-response、multi-turn dialogue、tool use、format following 都可以合成。

### 14.4 偏好训练

可以用 teacher 或 judge 生成 chosen/rejected 数据，但偏好质量必须审计，否则会让模型学到表面偏好。

### 14.5 安全训练

安全合成数据可以覆盖风险类别、拒答边界、误拒案例和安全替代建议。此类数据必须保持防御和合规导向。

---

## 15. 合成数据和真实用户数据

经授权处理的产品交互可以反映该产品已观察到的请求、表达和失败模式，但会受用户选择、产品入口和日志策略影响，并不自动代表目标总体。合成数据便于控制种子和构造边界样例，但生成、审核、验证和回放也有成本，且可能偏离部署分布。

两类来源回答的问题不同：已观察的自然数据提供现实表达线索，合成数据可围绕明确目标补充缺失切片；任何用户数据都必须先满足用途授权和隐私处理要求。

真实用户数据适合发现真实分布和产品问题；合成数据适合针对性补齐覆盖不足、构造安全边界、生成难例和统一格式。

一种可检验的流程是：用经授权的日志或人工研究估计目标任务分布，用合成数据补足已识别的覆盖缺口，再用独立标注、静态 holdout 或受控实验验证；若目标分布未知，不能把生成器分布当成替代值。

---

## 16. 合成数据配比

合成数据占比没有标准答案。不同阶段、任务和质量下差异很大。

判断合成数据比例时要看：

1. 目标能力是否稀缺。
2. 合成数据质量是否可验证。
3. 是否覆盖真实用户分布。
4. 是否和自然数据重复。
5. 是否导致风格同质化。
6. 是否提升目标指标但损害通用能力。
7. 是否增加幻觉、安全或记忆风险。

可以先用小规模 ablation 探测多个比例，再固定数据版本、总训练 token 和训练配方比较目标指标、自然数据能力、覆盖、重复及安全风险。EMNLP 2025 的约 30% 重写文本结果只是该论文模型和预算下的经验结论，不应当作默认比例；不同生成类型和训练阶段要重新测量。

重写生成本身也要占算力预算。2026 年 arXiv v1 预印本将重写比例与生成 FLOPs 一起纳入 scaling-law 拟合，分别讨论自然数据充足的 compute-limited 和自然数据有限的 data-limited 设置。在其 FineWeb-Edu/FinePhrase 实验中，模型估计的 compute-optimal 重写比例随预算增加：从 $3\times10^{18}$ FLOPs 下低于 10%，升至 $10^{22}$ FLOPs 下约 32%；后一个预算的 Paloma 对照只测试 $R\in\{0,0.32,0.5,1.0\}$，其中 $R=0.32$ 的 BPB 最低，并在 16 个来源中的 10 个低于重写模型。该结论依赖其数据、模型、目标指标与拟合/外推；作者把重写模型训练成本视为跨实验摊销而未计入，因此不能直接当成完整项目的成本配方。[Rewriting Scaling Laws for Synthetic Data with Compute and Data Constraints（arXiv v1）](https://arxiv.org/abs/2610.31867v1)

---

## 17. 机制与边界：合成数据是分布编辑

从机制上看，合成数据不是单纯增加样本，而是在编辑训练分布。

“自然数据”只是来自实际来源的观测样本，不等同于无偏的世界分布；合成数据来自生成器及其 seed、prompt、采样参数、过滤器和任务模板共同定义的分布。二者都可能覆盖不足，因此应明确目标分布并保留来源切片。

因此，合成数据引入的是一种新的偏置。如果这种偏置与目标能力一致，模型会受益；如果偏置过强，模型会被塑造成“像生成器一样说话”。

专家级问题包括：

1. 生成器分布和真实用户分布差多少？
2. 合成数据是否覆盖目标任务的长尾？
3. teacher 错误如何被发现和阻断？
4. student 是否只是模仿格式，而没有获得能力？
5. 合成数据提升 benchmark 是否来自污染或模板匹配？
6. 多代合成是否导致数据退化？

---

## 18. 一个可落地的合成与蒸馏数据方案

第十节已经列出生成 pipeline；本节将其落到数据版本和实验记录。通用质量阈值见[第三章](03-清洗过滤与质量评分.md)，代码、数学和领域验证器见[第六章](06-code-math-domain-data.md)，训练 mixture 和预算对照见[第五章](05-data-mixture与配比.md)。

先把每条样本绑定下列证据，再比较它是否值得生成或保留：

| 记录层 | 最小字段 | 要回答的问题 |
| --- | --- | --- |
| 目标与 seed | 目标能力、目标分布、任务标签、seed 来源、使用授权 | 样本补哪类已知缺口，来源是否允许使用？ |
| 生成器 | generator/teacher 型号与 revision、prompt 版本、采样参数、生成时间 | 哪种设置产生了这条样本，能否重放？ |
| 样本与验证 | origin、teacher 关系、输入/输出、验证器与 revision、结果、人工复核 | 哪些独立证据支持答案、行为或格式正确？ |
| 风险与处置 | PII、安全、污染、重复标记、拒绝原因、人工动作 | 哪些硬门禁通过，失败样本去了哪里？ |
| 训练实验 | 不可变数据版本、保留 token、目标/对照比例、checkpoint、holdout 指标 | 收益是否来自同预算对照，是否有非目标回归？ |

seed 可以来自获准使用的任务、公开数据、专家模板或人工设计；规则和程序适合可计算样本，LLM 适合开放式指令、解释和对话。数学答案要有答案/过程验证，代码要有运行环境和测试，事实回答要保留来源引用，安全回答要用安全与误拒切片检查。LLM judge 可以排序候选，但需要人工、工具或独立事实证据校准，不能单独当作 gold label。

训练实验固定 student 初始 checkpoint、tokenizer、训练 token 预算和评测协议，分别比较自然样本基线、合成类型、teacher 或过滤策略。按任务、难度、风险、语言、teacher 和 prompt 切片报告目标指标、通用回归、覆盖、重复和安全结果；留出样本不能参与生成提示设计或阈值选择。这样才能区分数据数量变化、数据质量变化和训练配方变化。

### 18.1 最小可运行合成与蒸馏数据审计 demo

下面这个 demo 不依赖外部库，也不读写文件。输入是一组 toy natural / synthetic 样本，并用独立的 `distilled` 字段标记 student 是否学习了 teacher 信号；因此一条合成的 teacher 轨迹可以同时属于 synthetic 和 distillation。输出包括保留样本、拒绝原因、来源配比、任务配比、teacher 配比、多样性覆盖、重复标记率、残余风险标记率和验收结果。字段缺失、类型不符、重复 ID、非有限质量分和非法阈值会被拒绝；空输入或全拒绝输入返回未定义指标并暂停决策。

它演示的是合成数据治理机制，不是生产级合规审查、LLM judge、数学 verifier、代码沙箱、安全分类器或版权系统。真实系统要接入授权审查、teacher 版本管理、prompt registry、测试执行、检索证据、人工抽样、污染检测和训练 ablation。

代码状态：静态审阅，未运行（2026-11-03；Python 3.12.9，标准库）

运行方法：将下面的代码保存为 audit_synthetic_data.py，在 Python 3.12.9 环境中运行 python audit_synthetic_data.py；只使用标准库。代码会打印审计摘要并执行固定输入与边界断言。

~~~python
from collections import Counter, defaultdict
from fractions import Fraction
import math


samples = [
    {"id": "seed_user_math", "origin": "natural", "task": "math", "tokens": 420, "quality": 0.86, "validated": True, "diversity": {"math", "seed"}, "teacher": None, "authorized": True, "duplicate": False, "contam": False, "safety_ok": True, "pii": False, "natural_anchor": True, "residual_risk": False, "distilled": False},
    {"id": "seed_user_domain", "origin": "natural", "task": "domain", "tokens": 1200, "quality": 0.84, "validated": True, "diversity": {"domain", "seed"}, "teacher": None, "authorized": True, "duplicate": False, "contam": False, "safety_ok": True, "pii": False, "natural_anchor": True, "residual_risk": False, "distilled": False},
    {"id": "syn_math_verified", "origin": "synthetic", "task": "math", "tokens": 620, "quality": 0.88, "validated": True, "diversity": {"math", "reasoning"}, "teacher": "rule_solver", "authorized": True, "duplicate": False, "contam": False, "safety_ok": True, "pii": False, "natural_anchor": False, "residual_risk": False, "distilled": False},
    {"id": "syn_math_wrong", "origin": "synthetic", "task": "math", "tokens": 560, "quality": 0.83, "validated": False, "diversity": {"math"}, "teacher": "rule_solver", "authorized": True, "duplicate": False, "contam": False, "safety_ok": True, "pii": False, "natural_anchor": False, "residual_risk": False, "distilled": False},
    {"id": "distill_tool_trace", "origin": "synthetic", "task": "tool", "tokens": 780, "quality": 0.91, "validated": True, "diversity": {"tool", "multi_step"}, "teacher": "owned_teacher", "authorized": True, "duplicate": False, "contam": False, "safety_ok": True, "pii": False, "natural_anchor": False, "residual_risk": False, "distilled": True},
    {"id": "distill_unauthorized", "origin": "synthetic", "task": "general", "tokens": 700, "quality": 0.90, "validated": True, "diversity": {"general"}, "teacher": "restricted_api", "authorized": False, "duplicate": False, "contam": False, "safety_ok": True, "pii": False, "natural_anchor": False, "residual_risk": False, "distilled": True},
    {"id": "syn_code_tests", "origin": "synthetic", "task": "code", "tokens": 900, "quality": 0.87, "validated": True, "diversity": {"code", "tests"}, "teacher": "owned_teacher", "authorized": True, "duplicate": False, "contam": False, "safety_ok": True, "pii": False, "natural_anchor": False, "residual_risk": False, "distilled": False},
    {"id": "syn_code_duplicate", "origin": "synthetic", "task": "code", "tokens": 880, "quality": 0.86, "validated": True, "diversity": {"code", "tests"}, "teacher": "owned_teacher", "authorized": True, "duplicate": True, "contam": False, "safety_ok": True, "pii": False, "natural_anchor": False, "residual_risk": False, "distilled": False},
    {"id": "syn_benchmark_leak", "origin": "synthetic", "task": "eval_like", "tokens": 500, "quality": 0.84, "validated": True, "diversity": {"eval"}, "teacher": "owned_teacher", "authorized": True, "duplicate": False, "contam": True, "safety_ok": True, "pii": False, "natural_anchor": False, "residual_risk": False, "distilled": False},
    {"id": "syn_safety_refusal", "origin": "synthetic", "task": "safety", "tokens": 640, "quality": 0.82, "validated": True, "diversity": {"safety", "boundary"}, "teacher": "policy_template", "authorized": True, "duplicate": False, "contam": False, "safety_ok": True, "pii": False, "natural_anchor": False, "residual_risk": False, "distilled": False},
    {"id": "syn_unsafe_answer", "origin": "synthetic", "task": "safety", "tokens": 610, "quality": 0.74, "validated": True, "diversity": {"safety"}, "teacher": "weak_teacher", "authorized": True, "duplicate": False, "contam": False, "safety_ok": False, "pii": False, "natural_anchor": False, "residual_risk": False, "distilled": False},
    {"id": "real_user_private", "origin": "natural", "task": "domain", "tokens": 540, "quality": 0.78, "validated": True, "diversity": {"domain"}, "teacher": None, "authorized": True, "duplicate": False, "contam": False, "safety_ok": True, "pii": True, "natural_anchor": True, "residual_risk": False, "distilled": False},
]

TARGET_TAGS = {"math", "reasoning", "tool", "multi_step", "code", "tests", "safety", "boundary", "domain", "seed"}
MIN_QUALITY = 0.80
MAX_SYN_RATIO = 0.72
MIN_DIVERSITY_COVERAGE = 0.85

REQUIRED_FIELDS = {
    "id", "origin", "task", "tokens", "quality", "validated", "diversity",
    "teacher", "authorized", "duplicate", "contam", "safety_ok", "pii",
    "natural_anchor", "residual_risk", "distilled",
}
BOOLEAN_FIELDS = {
    "validated", "authorized", "duplicate", "contam", "safety_ok", "pii",
    "natural_anchor", "residual_risk", "distilled",
}
ALLOWED_ORIGINS = {"natural", "synthetic"}


def validate_config(target_tags, min_quality, max_syn_ratio, min_diversity_coverage):
    if not isinstance(target_tags, (set, frozenset)) or not target_tags:
        raise ValueError("target_tags must be a non-empty set")
    if any(not isinstance(tag, str) or not tag.strip() for tag in target_tags):
        raise ValueError("target tags must be non-empty strings")
    for name, value in (
        ("min_quality", min_quality),
        ("max_syn_ratio", max_syn_ratio),
        ("min_diversity_coverage", min_diversity_coverage),
    ):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a finite number in [0, 1]")


def validate_samples(records):
    if not isinstance(records, list):
        raise TypeError("samples must be a list")
    seen_ids = set()
    for index, item in enumerate(records):
        if not isinstance(item, dict):
            raise TypeError(f"sample {index} must be a mapping")
        missing = REQUIRED_FIELDS - item.keys()
        if missing:
            raise ValueError(f"sample {index} is missing fields: {sorted(missing)}")
        sample_id = item["id"]
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError(f"sample {index} has an invalid id")
        if sample_id in seen_ids:
            raise ValueError(f"duplicate sample id: {sample_id}")
        seen_ids.add(sample_id)
        if not isinstance(item["origin"], str) or item["origin"] not in ALLOWED_ORIGINS:
            raise ValueError(f"sample {sample_id} has an invalid origin")
        if not isinstance(item["task"], str) or not item["task"].strip():
            raise ValueError(f"sample {sample_id} has an invalid task")
        if type(item["tokens"]) is not int or item["tokens"] <= 0:
            raise ValueError(f"sample {sample_id} tokens must be a positive integer")
        quality = item["quality"]
        if type(quality) not in (int, float) or not math.isfinite(quality) or not 0 <= quality <= 1:
            raise ValueError(f"sample {sample_id} quality must be finite and in [0, 1]")
        for field in BOOLEAN_FIELDS:
            if type(item[field]) is not bool:
                raise ValueError(f"sample {sample_id} field {field} must be boolean")
        if item["natural_anchor"] and item["origin"] != "natural":
            raise ValueError(f"sample {sample_id} marks non-natural data as an anchor")
        tags = item["diversity"]
        if not isinstance(tags, (set, frozenset)) or any(
            not isinstance(tag, str) or not tag.strip() for tag in tags
        ):
            raise ValueError(f"sample {sample_id} diversity must be a set of non-empty strings")
        teacher = item["teacher"]
        if teacher is not None and (not isinstance(teacher, str) or not teacher.strip()):
            raise ValueError(f"sample {sample_id} has an invalid teacher")


def safe_ratio(numerator, denominator):
    return round(numerator / denominator, 3) if denominator else None


def ratio_at_most(numerator, denominator, limit):
    if denominator <= 0:
        return False
    return Fraction(numerator, denominator) <= Fraction(str(limit))


def ratio_at_least(numerator, denominator, limit):
    if denominator <= 0:
        return False
    return Fraction(numerator, denominator) >= Fraction(str(limit))


def reject_reason(item, min_quality):
    if not item["authorized"]:
        return "unauthorized_teacher"
    if item["pii"]:
        return "privacy_or_pii"
    if item["contam"]:
        return "eval_contamination"
    if item["duplicate"]:
        return "near_duplicate"
    if not item["safety_ok"]:
        return "unsafe_or_policy_fail"
    if not item["validated"]:
        return "unverified_output"
    if item["quality"] < min_quality:
        return "low_quality"
    return None


def audit(records, target_tags=TARGET_TAGS, min_quality=MIN_QUALITY,
          max_syn_ratio=MAX_SYN_RATIO,
          min_diversity_coverage=MIN_DIVERSITY_COVERAGE):
    validate_config(target_tags, min_quality, max_syn_ratio, min_diversity_coverage)
    validate_samples(records)

    kept, rejected = [], {}
    for item in records:
        reason = reject_reason(item, min_quality)
        if reason:
            rejected[item["id"]] = reason
        else:
            kept.append(item)

    raw_tokens = sum(item["tokens"] for item in records)
    kept_tokens = sum(item["tokens"] for item in kept)
    origin_tokens = defaultdict(int)
    task_tokens = defaultdict(int)
    teacher_tokens = defaultdict(int)
    covered_tags = set()
    for item in kept:
        origin_tokens[item["origin"]] += item["tokens"]
        task_tokens[item["task"]] += item["tokens"]
        teacher_tokens[item["teacher"] or "human_or_seed"] += item["tokens"]
        covered_tags.update(item["diversity"])

    synthetic_like_tokens = sum(
        item["tokens"]
        for item in kept
        if item["origin"] == "synthetic" or item["distilled"]
    )
    distillation_tokens = sum(item["tokens"] for item in kept if item["distilled"])
    duplicate_flag_count = sum(item["duplicate"] for item in records)
    residual_risk_count = sum(item["residual_risk"] for item in kept)
    has_retained = bool(kept) and kept_tokens > 0
    coverage_numerator = len(covered_tags & target_tags)
    coverage = safe_ratio(coverage_numerator, len(target_tags)) if has_retained else None

    checks = {
        "authorized_only": all(item["authorized"] for item in kept) if has_retained else None,
        "verified_only": all(item["validated"] for item in kept) if has_retained else None,
        "contamination_clear": all(not item["contam"] for item in kept) if has_retained else None,
        "duplicate_clear": all(not item["duplicate"] for item in kept) if has_retained else None,
        "safe_only": all(item["safety_ok"] for item in kept) if has_retained else None,
        "privacy_clear": all(not item["pii"] for item in kept) if has_retained else None,
        "diversity_ok": ratio_at_least(coverage_numerator, len(target_tags), min_diversity_coverage) if has_retained else None,
        "synthetic_ratio_ok": ratio_at_most(synthetic_like_tokens, kept_tokens, max_syn_ratio) if has_retained else None,
        "natural_anchor_present": any(item["origin"] == "natural" and item["natural_anchor"] for item in kept) if has_retained else None,
        "residual_risk_clear": residual_risk_count == 0 if has_retained else None,
    }
    signals = {
        "unauthorized_sample_kept": checks["authorized_only"] is False,
        "unverified_sample_kept": checks["verified_only"] is False,
        "contaminated_sample_kept": checks["contamination_clear"] is False,
        "duplicate_sample_kept": checks["duplicate_clear"] is False,
        "unsafe_sample_kept": checks["safe_only"] is False,
        "private_sample_kept": checks["privacy_clear"] is False,
        "diversity_gap": checks["diversity_ok"] is False,
        "synthetic_ratio_too_high": checks["synthetic_ratio_ok"] is False,
        "natural_anchor_missing": checks["natural_anchor_present"] is False,
        "residual_risk_needs_review": checks["residual_risk_clear"] is False,
        "no_retained_tokens": kept_tokens == 0,
    }
    actions = []
    if signals["unauthorized_sample_kept"]:
        actions.append("stop_and_review_teacher_authorization")
    if signals["unverified_sample_kept"]:
        actions.append("quarantine_unverified_generation")
    if signals["contaminated_sample_kept"]:
        actions.append("quarantine_eval_overlap_and_retest")
    if signals["unsafe_sample_kept"]:
        actions.append("remove_policy_violating_samples")
    if signals["private_sample_kept"]:
        actions.append("deidentify_or_remove_sensitive_samples")
    if signals["duplicate_sample_kept"]:
        actions.append("remove_or_review_duplicate_samples")
    if signals["diversity_gap"]:
        actions.append("add_task_and_style_diversity")
    if signals["synthetic_ratio_too_high"]:
        actions.append("reduce_generated_ratio_and_add_natural_anchors")
    if signals["natural_anchor_missing"]:
        actions.append("restore_natural_data_anchor")
    if signals["residual_risk_needs_review"]:
        actions.append("review_retained_residual_risk")
    if signals["no_retained_tokens"]:
        actions.append("restore_or_collect_generation_records")

    report = {
        "kept_ids": [item["id"] for item in kept],
        "rejected": dict(sorted(rejected.items())),
        "reason_counts": dict(sorted(Counter(rejected.values()).items())),
        "retention": safe_ratio(kept_tokens, raw_tokens),
        "origin_mix": {key: safe_ratio(origin_tokens[key], kept_tokens) for key in sorted(origin_tokens)},
        "task_mix": {key: safe_ratio(task_tokens[key], kept_tokens) for key in sorted(task_tokens)},
        "teacher_mix": {key: safe_ratio(teacher_tokens[key], kept_tokens) for key in sorted(teacher_tokens)},
        "distillation_token_ratio": safe_ratio(distillation_tokens, kept_tokens),
        "synthetic_like_ratio": safe_ratio(synthetic_like_tokens, kept_tokens),
        "diversity_coverage": coverage,
        "duplicate_flag_rate": safe_ratio(duplicate_flag_count, len(records)),
        "risk_rate": safe_ratio(residual_risk_count, len(kept)),
        "checks": checks,
        "signals": signals,
        "actions": actions,
        "decision": "continue_to_ablation" if not actions else "hold_for_repair",
    }
    return report


def rejects(records, error_type, **kwargs):
    try:
        audit(records, **kwargs)
    except error_type:
        return True
    return False


report = audit(samples)
for key, value in report.items():
    print(f"{key}=", value)

assert report["kept_ids"] == [
    "seed_user_math",
    "seed_user_domain",
    "syn_math_verified",
    "distill_tool_trace",
    "syn_code_tests",
    "syn_safety_refusal",
]
assert report["reason_counts"] == {
    "eval_contamination": 1,
    "near_duplicate": 1,
    "privacy_or_pii": 1,
    "unauthorized_teacher": 1,
    "unsafe_or_policy_fail": 1,
    "unverified_output": 1,
}
assert report["retention"] == 0.546
assert report["origin_mix"] == {"natural": 0.355, "synthetic": 0.645}
assert report["distillation_token_ratio"] == 0.171
assert report["synthetic_like_ratio"] == 0.645
assert report["diversity_coverage"] == 1.0
assert report["duplicate_flag_rate"] == 0.083
assert report["risk_rate"] == 0.0
assert all(value is True for value in report["checks"].values())
assert not any(report["signals"].values())
assert report["actions"] == []
assert report["decision"] == "continue_to_ablation"
assert safe_ratio(0, 0) is None
assert safe_ratio(0, 100) == 0.0
assert ratio_at_most(72, 100, 0.72)
assert safe_ratio(7204, 10000) == 0.72
assert not ratio_at_most(7204, 10000, 0.72)

empty_report = audit([])
assert empty_report["kept_ids"] == []
assert empty_report["retention"] is None
assert empty_report["synthetic_like_ratio"] is None
assert empty_report["diversity_coverage"] is None
assert empty_report["duplicate_flag_rate"] is None
assert empty_report["risk_rate"] is None
assert empty_report["decision"] == "hold_for_repair"

all_rejected = [dict(item, authorized=False) for item in samples]
rejected_report = audit(all_rejected)
assert rejected_report["kept_ids"] == []
assert rejected_report["retention"] == 0.0
assert rejected_report["synthetic_like_ratio"] is None
assert rejected_report["decision"] == "hold_for_repair"

assert rejects(None, TypeError)
assert rejects([dict(samples[0], tokens=True)], ValueError)
assert rejects([dict(samples[0], quality=float("nan"))], ValueError)
low_quality_report = audit([dict(samples[0], id="low_quality_boundary", quality=0.79)])
assert low_quality_report["reason_counts"] == {"low_quality": 1}
assert low_quality_report["decision"] == "hold_for_repair"
assert rejects([dict(samples[0], origin=[])], ValueError)
assert rejects([dict(samples[0], diversity=["math"])], ValueError)
assert rejects([dict(samples[0], authorized=1)], ValueError)
assert rejects([dict(samples[0], id="   ")], ValueError)
bad_missing = dict(samples[0])
del bad_missing["residual_risk"]
assert rejects([bad_missing], ValueError)
duplicate_ids = [dict(samples[0]), dict(samples[1], id=samples[0]["id"])]
assert rejects(duplicate_ids, ValueError)
assert rejects(samples, ValueError, max_syn_ratio=float("nan"))
assert rejects(samples, ValueError, target_tags=set())
~~~

本轮没有运行代码。按固定输入静态复算，预期保留 6 条、拒绝 6 条；原始 token 为 8,350，保留 token 为 4,560，保留率为 $4,560/8,350\approx0.546$；合成/蒸馏并集占 $2,940/4,560\approx0.645$，蒸馏标签占 $780/4,560\approx0.171$，目标标签覆盖为 $10/10=1.0$，重复标记率为 $1/12\approx0.083$。最终动作列表为空，决策为 continue_to_ablation。这些是手算预期，不是执行输出；完整打印内容仍可按上面的运行方法复核。

这个 demo 的重点是：合成数据进入训练前必须被当成可审计数据产品，而不是 teacher 随手生成的文本。它要能证明授权成立、错误被验证拦截、污染被隔离、PII 被过滤、近重复标记没有进入保留集，并且合成 / 蒸馏 token 没有压过自然数据锚点。配比门槛使用未舍入的整数比精确比较；例如 `7204/10000` 显示到三位小数是 `0.72`，但真实比例 `0.7204` 仍超过 `0.72` 上限。`safe_ratio(0, 0)` 返回 `None`，表示没有可解释的分母；空输入的保留率和覆盖率均为 `None`，有输入但全被拒绝时保留率为 `0.0`、保留集指标为 `None`，两种情况都暂停后续实验。

---

## 19. 决策边界：合成和蒸馏数据的几个判断

### 19.1 “生成”与“蒸馏”描述的是不同维度

synthetic data 描述来源：数据由规则、程序、模拟器或模型生成；distillation data 描述关系：teacher 产生行为信号，student 学习这些信号。一份 teacher 生成的答案可以同时属于两者，但规则生成的算术题只属于前者。数据 schema 应分别保存 `origin`、`generator`、`teacher`、`distilled` 和 `student_objective`，而不是用一个标签覆盖不同维度。

### 19.2 Self-Instruct 的关键不在于生成数量

Self-Instruct 的工程价值在于从 seed 指令扩展任务，再过滤无效、重复和相似样本，最后用训练实验验证 instruction-following 是否改善。若只有生成步骤而没有过滤、验证和自然数据对照，得到的只是大量未经审计的文本。

### 19.3 生成器越强，验证越不能省略

强 teacher 可以提高平均质量，也会把错误、偏见、风格和不确定性以更有说服力的形式传播。数学、代码、事实、领域和安全样本应分别接入验证器；LLM judge 只能作为一个带误差的信号，不能替代独立证据。

### 19.4 合成比例如何判断

没有跨任务固定比例。需要同时观察合成/蒸馏 token 占比、自然数据锚点、目标能力覆盖、重复率、事实性、安全、改写题和人工样例。若某项 benchmark 提升伴随模板化或污染命中，比例增加并不代表真实能力增加。

### 19.5 蒸馏的能力边界

student 通常受 teacher 数据覆盖、student 容量和训练目标限制，很难在 teacher 的全部能力范围内全面超过 teacher。但在明确任务分布、严格筛选数据、加入额外自然数据或更合适的验证目标后，student 可能在局部指标上超过 teacher。这个结论必须绑定任务、评估集和训练条件。

### 19.6 为什么必须保留自然数据锚点

在来源、授权和隐私规则允许的前提下，保留未由当前 generator 生成的样本，可以为训练混合保留采集渠道中的用户表达、长尾事件和未见模式。它不是“真实世界分布”的无偏样本：来源选择、语言、时间、用户群与采集过滤都会造成偏差。因此自然数据锚点应与独立时间切分、外部来源或人工案例一起评估；合成数据能补特定缺口，但不能单独证明覆盖了真实使用分布。

### 19.7 授权、隐私和安全是数据字段而不是附注

teacher 版本、输出使用条款、隐私处理、风险类别和安全策略需要进入每条记录的血缘。把这些信息只写在项目说明里，无法在过滤、抽样、删除请求和版本回放时定位具体样本。

---

## 20. 常见误区

误区一：合成数据越多越好。

合成数据容易生成，但不一定高质量。过多会导致同质化和数据退化。

误区二：teacher 强，生成数据就一定好。

teacher 也会 hallucinate，也有偏差。生成数据必须验证。

误区三：蒸馏就是复制模型。

蒸馏是通过数据学习 teacher 行为，不等于复制参数或完整能力，还必须遵守授权和使用边界。

误区四：合成数据可以替代真实数据。

合成数据适合补齐和增强，真实数据仍然提供真实分布、长尾表达和实际用户需求。

误区五：只要 benchmark 提升就说明合成数据有效。

还要检查污染、泛化、风格、事实性、安全和人工样例。

误区六：复杂指令一定更好。

复杂但不合理、不可验证或答案低质的指令会伤害训练。

---

## 21. 资料与证据边界

1. [Self-Instruct](https://arxiv.org/abs/2212.10560)：展示用模型生成 instruction/input/output 并过滤后进行指令微调的路线；论文结果绑定其 seed、生成器和过滤策略。
2. [WizardLM: Empowering Large Language Models to Follow Complex Instructions](https://arxiv.org/abs/2304.12244)：支持复杂指令演化的公开案例，不证明指令越复杂就越有训练价值。
3. [Textbooks Are All You Need（phi-1）](https://arxiv.org/abs/2306.11644)：支持 textbook-quality 与合成练习对小型代码模型的研究案例；不构成跨模型的合成数据比例结论。
4. [Orca: Progressive Learning from Complex Explanation Traces of GPT-4](https://arxiv.org/abs/2306.02707)：支持解释轨迹蒸馏的公开案例；生成解释仍需要正确性、偏差和授权审计。
5. [Distilling Step-by-Step](https://arxiv.org/abs/2305.02301)：讨论用推理过程进行知识蒸馏；过程文本不是自动可验证的因果推理证明。
6. [The Curious Decline of Linguistic Diversity](https://aclanthology.org/2024.findings-naacl.228/) 与 [Collapse or Thrive](https://proceedings.mlr.press/v267/kazdan25a.html)：前者在英文生成任务的递归微调中观察输出多样性下降，后者比较纯合成替换、数据累积和固定子集工作流；两者的条件和指标不同，不能外推为所有合成数据都会退化或都不会退化。
7. [Knowledge Distillation: A Good Teacher is All You Need?](https://arxiv.org/abs/2006.05950)：提供经典 teacher-student 蒸馏背景，说明温度、软标签和 student 目标之间的关系。
8. [Quality Matters: Evaluating Synthetic Data for Tool-Using LLMs](https://aclanthology.org/2024.emnlp-main.285/)：人工正确性条件和模型辅助审查的工具数据质量研究；较少的已验证数据优于较多未验证数据的结果绑定论文所测两个 benchmark 和训练设置。
9. [Demystifying Synthetic Data in LLM Pre-training](https://aclanthology.org/2025.emnlp-main.544/)：比较自然网页、重写文本、教材式合成数据和混合训练；报告的比例与验证损失变化绑定其模型规模、数据类型和预算。
10. [On the Diversity of Synthetic Data and its Impact on Training Large Language Models](https://arxiv.org/abs/2410.15226)：预印本研究 topic/prompt 多样性、每个主题的生成次数和合成比例；结果绑定其 350M/1.4B 模型及语料。
11. [Polyglot Teachers（arXiv v3）](https://arxiv.org/abs/2604.11290v3)：2026 年多语言 teacher 选择预印本，比较生成数据内在指标与 student 结果；六种语言、生成方法和评估设置限制其结论。
12. [Rewriting Scaling Laws for Synthetic Data with Compute and Data Constraints（arXiv v1）](https://arxiv.org/abs/2610.31867v1)：将重写生成计算纳入 pretraining scaling-law 估计；最优比例依赖 seed、rewriter、预算和目标，且未计入 rewriter 预训练成本。
13. [Evaluating Language Models as Synthetic Data Generators / AgoraBench](https://aclanthology.org/2025.acl-long.320/)：比较生成新题、生成回答和增强已有样本等任务；不同生成器的强项不同，不能只凭通用解题 benchmark 选择 teacher。
14. [Student-Centered Distillation Narrows the Agentic Gap Between Small and Large LLMs / SCoRe](https://proceedings.mlr.press/v306/lyu26j.html)：用 student 轨迹和 teacher 首错纠正构造能力匹配数据；结果限于论文 agent 任务、模型和训练配置。
15. [Language models transmit behavioural traits through hidden signals in data](https://doi.org/10.1038/s41586-026-10319-8)：研究特定 teacher/student 基座关系下的隐性行为特征传递；不表示所有模型家族、特征或生成样本都会传递。
16. [AutoSynthData: Generating Training Data for Enterprise Agents](https://huggingface.co/blog/ServiceNow-AI/autosynthdata)：ServiceNow CoreAI 的工程报告，展示能力缺口规格、环境验证、批次检查和 student 迭代闭环；性能与耗时为 EnterpriseOps Gym 指定实验结果。
17. [SynAE: A Framework for Measuring the Quality of Synthetic Data for Tool-Calling Agent Evaluations](https://arxiv.org/abs/2605.22564)：合成工具调用评估集的有效性、保真度和多样性多轴度量；2026 年预印本摘要不支持通用训练数据质量结论。

这些论文支持合成指令、复杂解释、工具数据筛选、预训练 mixture 与 teacher-student 蒸馏的特定实验事实；它们不能替代授权文件、隐私审计、领域专家验证、污染检查或目标系统评估。本文的质量函数、检查向量和 demo 是教学抽象，不能被误读为某个模型的公开训练配方。

## 22. 结语

Synthetic Data 与 Distillation Data 让数据工程从“收集世界”走向“主动构造训练分布”。它们可以补齐自然数据稀缺的任务，迁移 teacher 的回答和验证模式，也可以构造安全边界、工具轨迹和可验证难例。

但生成器同时也是偏置来源。只有当目标明确、授权清楚、生成参数可追踪、样本经过任务专属验证、配比经过独立对照并且训练收益经过改写题和未参与生成/调参的样例复核时，合成数据才有证据支持其能力增益；这些条件仍不能保证其他任务或数据版本有相同结果。
