# 第六章：Code、Math 与 Domain Data

前一章讨论了 data mixture 与配比。本章进一步拆开三类在大模型训练中特别重要的数据：代码数据、数学数据和专业领域数据。

这三类数据有一个共同点：经授权、结构完整且经过验证的样本往往更难获得。特定训练实验中，代码、数学或领域数据可以改善对应任务表现；是否迁移到工具使用、通用推理或真实专业工作流，必须单独评估，不能由数据类别本身推出。

但它们也有共同风险：采集难、清洗难、授权难、污染风险高、质量判断成本高、过度上采样容易记忆和过拟合。

本章围绕代码、数学和专业领域数据的共同工程难题展开：它们在某些目标和实验设置中可能带来专项价值，但收益取决于样本结构、授权、验证质量、训练预算与目标评估；供给也可能受规模、重复、时效和专家审查成本限制。题库答案、私有信息和重复样本还可能损害训练或评估价值。讨论始终停留在数据治理、质量控制、授权合规、安全评估和污染检测层面，不把漏洞利用、凭据提取、真实隐私复原或专业决策建议当作训练方法。

## 0. 为什么专项数据需要独立治理

代码、数学和专业数据不能简单套用普通网页的过滤器。代码需要语法、依赖、测试和许可证信息；数学需要题目、过程、答案和验证关系；专业资料需要来源等级、时效、引用、权限和专家审计。三类数据都要在进入 mixture、继续预训练、SFT 或 RAG 之前保留这些结构。

可以把它们的共同链路写成一条有类型分支、但共享授权和发布门禁的处理路径：

```mermaid
flowchart TD
    A["目标能力与允许用途"] --> B["登记来源、授权和版本"]
    B --> C["按代码、数学、领域分池"]
    C --> D["解析结构并保留证据"]
    D --> E["执行类型专属质量验证"]
    E --> F["扫描隐私、授权和评测重叠"]
    F --> G["按训练路径与预算采样"]
    G --> H["用独立切片评估收益和回归"]
    H -.->|更新门槛与采样策略| C
```

读图时先看两道不同门：授权和用途决定样本能不能处理，类型专属验证决定样本是否适合目标任务；高质量分不能抵消授权、敏感信息或评测污染门禁。训练完成后，评估结果再反馈到数据池版本与采样策略，而不是直接把模型总分写回样本质量标签。

本章会分别展开代码仓库和测试、数学推理和 verifier、医学/法律/金融等专业数据，并在最后比较不同训练路径的边界。Codex/HumanEval、GSM8K、MATH、The Stack、StarCoder、Med-PaLM、PubMedQA、FinGPT 和 LegalBench 提供了公开研究入口；它们支持特定任务或数据构造的事实，不构成通用数据比例、生产安全性或专业决策可靠性的证明。

---

## 1. 先建立直觉：为什么这三类数据值得单独讲？

通用 web 数据覆盖广但质量不均。代码、数学和专业领域数据可以被看作目标更集中的数据池；在适当的模型、训练预算和任务评估下，它们可能改变对应能力表现，但数据类别本身不保证收益。

代码数据让模型学习形式语言、抽象接口、变量绑定、长程依赖、测试驱动和机器可执行逻辑。数学数据让模型学习约束、步骤、推理链、答案校验和符号结构。专业领域数据让模型学习术语、概念体系、规范表达、领域证据和行业场景。

如果训练一个面向算法岗、工程岗或行业落地的大模型，这三类数据不能只是“顺便混一点”。它们必须被单独建池、单独清洗、单独评估、单独做污染检测。

---

## 2. 来龙去脉：从通用语言建模到能力定向数据

早期语言模型主要依赖新闻、百科、书籍和网页文本。模型重点学习自然语言流畅性和通用知识。随着 GPT-3 展示 few-shot 能力，行业意识到大规模预训练可以带来跨任务迁移。

但很快大家发现：通用语言能力不等于所有能力。模型能写文章，不代表会写正确代码；能解释概念，不代表能做多步数学；能给出医疗术语，不代表能在高风险专业场景中可靠。

Codex 研究把代码生成的功能评估带入了大模型讨论。`Evaluating Large Language Models Trained on Code` 报告了在公开 GitHub 代码上训练的 Codex，并用 HumanEval 检查模型能否从 docstring 合成通过测试的程序；结论只对应论文的模型、数据与评估设置，不能单独证明某个代码数据池会普遍提升能力。[Codex 与 HumanEval 论文](https://arxiv.org/abs/2107.03374)

GSM8K 则提醒大家数学推理需要高质量问题和验证机制。`Training Verifiers to Solve Math Word Problems` 提出 GSM8K，并在论文设定中研究训练 verifier 对候选解排序的作用；这说明相关流程可以把生成、验证和选择拆开评估，不意味着 verifier 对任意数学数据都可靠。[GSM8K 与 verifier 论文](https://arxiv.org/abs/2110.14168)

专业领域模型的发展也说明：通用语料覆盖不到的行业知识、术语和规范，需要专门的数据治理。医学、法律、金融等领域尤其不能只靠 web 噪声训练，因为错误回答可能带来现实风险。

---

## 3. 三类数据的共同特征

代码、数学和专业领域数据虽然内容不同，但工程问题相似。

共同特征包括：

1. 目标相关价值：专项数据可能改善对应任务，但收益必须用目标相关、未泄漏的评估切片确认。
2. 供给受限：授权、结构完整、答案可信或经过专家检查的样本，可能比原始文件更难获得。
3. 结构明确：代码有语法和依赖，数学有题目、步骤和公式，领域文本有来源、术语和时效。
4. 污染风险突出：benchmark、题库、参考答案和标准文档可能公开可见，需检查来源与重叠。
5. 治理要求不同：代码要检查 license 和 secret；领域数据还可能涉及隐私、版权和行业规则。
6. 验证成本随目标变化：代码可用测试，数学可用答案或过程核验，专业数据可能需要专家审核。
7. 重复暴露需监测：小数据池被频繁采样时，记忆和过拟合风险可能上升，实际影响仍要测量。

因此，这三类数据不能按普通网页处理。

### 3.1 关键公式与审计指标

先看六条虚构样本如何进入流程。它们与后文 demo 使用同一批输入，分数和风险都只是教学数据：

| 样本 | 当前证据 | 暂定处理 | 为什么 |
| --- | --- | --- | --- |
| `code_api_doc` | 有授权记录、语法可解析、测试通过 `8/8`、文档分 `0.85` | 可进入代码质量评分 | 有功能测试和解释信息，暂未触发硬门禁 |
| `code_secret_config` | 测试通过 `3/3`，但检测到 secret | 拒绝或隔离 | 测试通过不能抵消敏感凭据风险 |
| `math_word_verified` | 答案通过验证、过程分 `0.92`、未命中评测集 | 可进入数学质量评分 | 结果和过程都有记录 |
| `math_benchmark_leak` | 答案正确、过程分 `0.88`，但与 benchmark 重叠 | 隔离 | 题目正确不等于可用于当前训练用途 |
| `domain_med_guideline` | 来源权威、版本较新、保留引用、无 PII | 可进入领域质量评分 | 证据可追溯，且示例中未命中敏感门禁 |
| `domain_private_case` | 来源和引用字段齐全，但包含 PII | 拒绝或隔离 | 隐私门禁优先于质量分 |

这六行先说明三件事：代码、数学和领域样本需要不同的质量证据；质量分只帮助排序；授权、secret、PII 和评测重叠要单独判定。接下来用公式把这些字段写成可统计的指标，方便跨批次复核。

设专项数据池由代码、数学和领域数据组成：

~~~math
\mathcal{D}_{\mathrm{spec}} = \mathcal{D}_{\mathrm{code}} \cup \mathcal{D}_{\mathrm{math}} \cup \mathcal{D}_{\mathrm{domain}}
~~~

机器侧可以把每条样本记录为一个统一字段组：

~~~math
x_{i} = (m_{i}, T_{i}, q_{i}, r_{i}, z_{i})
~~~

其中 $m_i$ 是数据类型（code、math 或 domain）；$T_i$ 是 token 数；$q_i$ 是该类型的质量代理分；$r_i$ 是风险信号；$z_i$ 是来源、许可证、时间戳、去重簇、污染标记等元数据。质量分回答“在当前目标下样本排序如何”，风险字段和硬门禁回答“它能不能进入当前数据池”，两者不能互相替代。

以下质量函数都是教学用的可解释代理。连续特征和布尔标签按 $[0,1]$ 编码，权重在同一数据版本、同一用途下固定；有惩罚项的分数可以小于 $0$，因此 $q$ 不是概率。代码、数学和领域分数使用不同特征与阈值，不应把不同类型的 `q=0.8` 当作相同质量等级。授权、secret、PII 和评测集隔离必须独立检查，不能只靠扣分抵消。

`code_api_doc` 的测试通过率为 `8/8=1`；`code_secret_config` 的测试通过率也为 `3/3=1`，但它仍因 secret 被挡住。对于代码样本，测试通过率定义为：

~~~math
R_{\mathrm{test},i} =
\begin{cases}
\frac{n_{\mathrm{pass},i}}{n_{\mathrm{test},i}}, & n_{\mathrm{test},i} > 0 \\
\mathrm{undefined}, & n_{\mathrm{test},i} = 0
\end{cases}
~~~

`undefined` 不是“测试全部失败”，而是“没有可执行测试证据”。如果把没有测试的样本直接记成 `0`，数据表无法区分未测试、测试失败和通过率确为零的情况。质量评分可以对缺少测试的样本采取保守分数，但还要保留 `test_evidence = false`，再由策略决定补测、隔离还是允许进入特定池。

代码样本可用解析、测试、文档和重复/生成文件信号组合成候选质量分：

~~~math
q_{\mathrm{code},i} = w_{p} I_{\mathrm{parse},i} + w_{t} R_{\mathrm{test},i} + w_{d} d_{i} - \lambda_{g} g_{i} - \lambda_{u} u_{i}
~~~

其中 $I_{\mathrm{parse},i}$ 表示语法或解析检查是否通过，$d_i$ 是文档、注释或测试配套分，$g_i$ 是生成文件、vendor、bundle 等低价值标记，$u_i$ 是重复或 fork 风险。具体特征和权重应按代码语言、任务和数据用途校准。

数学样本可以把“答案对不对”和“过程是否完整”分开记录。`math_word_verified` 有正确答案和较完整过程；`math_benchmark_leak` 即使答案正确，仍要由前面的污染门禁隔离：

~~~math
q_{\mathrm{math},i} = w_{a} I_{\mathrm{ans},i} + w_{s} s_{i} + w_{h} h_{i} - \lambda_{c} c_{i}
~~~

$I_{\mathrm{ans},i}$ 表示答案通过指定验证，$s_i$ 是过程完整性分，$h_i$ 是难度或覆盖价值，$c_i$ 是题库污染风险。答案通过不自动说明推理步骤正确。后文 demo 把污染作为独立硬门禁，因此不在分数里对 $c_i$ 二次扣分；若项目将风险纳入软分数，也要说明权重并避免重复处罚。

专业资料除质量外，还要记录来源、时效、引用和敏感风险。示例 `domain_med_guideline` 保留权威来源、较新版本和引用；`domain_private_case` 虽有来源字段，仍因 PII 不能放行。一个候选领域分可以写成：

~~~math
q_{\mathrm{domain},i} = w_{A} A_{i} + w_{R} \mathrm{recency}_{i} + w_{C} I_{\mathrm{cite},i} - \lambda_{P} P_{i} - \lambda_{S} \mathrm{stale}_{i} - \lambda_{V} V_{i}
~~~

$A_i$ 是来源权威性，$\mathrm{recency}_i$ 是时效性，$I_{\mathrm{cite},i}$ 表示是否保留出处，$P_i$ 是 PII 风险，$\mathrm{stale}_i$ 是过期风险，$V_i$ 是高风险建议或未经验证观点风险。引用字段证明可追溯入口存在，不等于引用支持具体陈述，也不说明来源适用于当前地域与版本；这些需要单独审查。

专项数据的状态不要压缩成一个不可解释的总开关。可并列记录这些门禁是否通过：

~~~math
\mathbf{c}_{i} = (c_{i,\mathrm{quality}}, c_{i,\mathrm{license}}, c_{i,\mathrm{secret}}, c_{i,\mathrm{contamination}}, c_{i,\mathrm{privacy}}, c_{i,\mathrm{verified}})
~~~

质量分量按对应类型的阈值 $\tau_m$ 判定，其余分量分别代表 license、secret、评测污染、隐私和任务验证。`verified` 表示样本通过规定的验证步骤，不意味着事实永远正确。代码重视 license、secret、测试和 fork；数学重视答案、过程和题库污染；领域数据重视来源、时效、PII、引用和专家审计。检查失败后的动作可以是删除、隔离、脱敏、人工复核或转入专门池，而不必统一标成“低质量”。

一个批次处理完后，先按 token 口径回答“留下了多少”。设 $k_i$ 为是否保留样本的 0/1 标记：

~~~math
R_{\mathrm{keep}}(m) = \frac{\sum_{i:m_{i}=m} k_{i} T_{i}}{\sum_{i:m_{i}=m} T_{i}}
~~~

再按样本口径回答“风险门禁命中了多少”：

~~~math
R_{\mathrm{risk}}(m) = \frac{\sum_{i:m_{i}=m} \mathbf{1}\{r_{i} > 0\}}{\sum_{i} \mathbf{1}\{m_{i} = m\}}
~~~

前一个分母是该类型的原始 token 数，后一个分母是该类型的样本数，不能互换。如果某类型没有样本或没有可计量的 token，结果应记为 `undefined`；0 表示有测量对象但没有保留/命中，`undefined` 表示当前没有可解释的分母。

例如，一个去重后的数学池有 `20,000` 个 token，本轮计划给它 `40,000` 个 token，那么计划平均重复暴露是 `2`。只有当池大小大于零、且计划量与池大小采用相同 token 口径时，这个比值才有意义：

~~~math
e_{m} = \frac{b_{m}}{N_{m}}
~~~

$b_m$ 是训练计划从类型 $m$ 取用的 token 数，$N_m$ 是同一 tokenizer 和预处理口径下该类型清洗后可用的 token 数。$e_m$ 是平均 token 暴露的代理，不是模型记忆率、污染概率或“每条文档正好出现的次数”。若实际按文档或序列采样，要统一成相同单位后再比较；高暴露只提示应增加记忆/污染评估、检查近重复，不能单凭比例断言已记忆或已泄漏。

最后把三个需要一起看的量汇总成专项数据状态：

~~~math
\mathbf{C}_{\mathrm{spec}}(m) = (R_{\mathrm{keep}}(m), R_{\mathrm{risk}}(m), e_{m})
~~~

它分别表示有效 token 保留、风险命中和平均重复暴露。代码、数学和领域数据不是“多多益善”，而是要用类型专属质量指标、风险指标和评估矩阵共同判断。

回到 demo 中的三个保留样本，可以核对分数和代码输入是否一致。`code_api_doc` 的解析标记为 `1`、测试率 `8/8=1`、文档分 `0.85`，所以分数是 `0.35×1+0.35×1+0.20×0.85=0.87`。`math_word_verified` 的答案标记为 `1`、过程分 `0.92`、难度分 `0.55`，所以数学分是 `0.45×1+0.40×0.92+0.15×0.55=0.9005`，保留三位小数为 `0.901`。`domain_med_guideline` 的权威性、时效、引用、风险和过期分为 `0.95、0.90、1、0.08、0`，领域分是 `0.42×0.95+0.25×0.90+0.20×1-0.35×0.08-0.20×0=0.796`。

高分仍不覆盖硬门禁：`code_secret_config` 的代理分为 `0.80`，仍因 secret 被拒；`domain_private_case` 的代理分为 `0.636`，仍因 PII 被拒。按 demo 的 12 条合成记录，原 token 总数为 `12,140`，保留数为 `5,570`，总 token 保留率约 `0.459`；分类型保留率约为代码/数学/领域 `0.269/0.568/0.621`，保留池 token mixture 约为 `0.251/0.264/0.485`。这些数字是教学门禁的结果，不是推荐的数据配方或生产效果。

---

## 4. Code data：代码数据为什么重要？

代码是一种非常特殊的语言。它既像自然语言，又不是自然语言。它有严格语法、可执行语义、依赖关系、模块结构、类型约束和测试反馈。

代码数据可以训练模型学习：

1. 语法结构。
2. 变量绑定。
3. 函数抽象。
4. API 调用。
5. 模块组织。
6. 错误处理。
7. 测试用例。
8. 注释和实现的对应关系。
9. 需求到代码的映射。
10. 代码到解释的映射。

即使目标不是代码助手，代码数据也可能帮助模型形成更强的结构化输出能力。例如 JSON、SQL、工具调用、配置文件、算法步骤和形式化推理，都和代码训练有关系。

---

## 5. 代码数据从哪里来？

常见代码数据来源包括：

1. 开源代码仓库。
2. README、文档和教程。
3. issue、pull request 和 commit message。
4. 单元测试和集成测试。
5. API reference。
6. 编程问答社区。
7. 竞赛题、题解和教学材料。
8. notebook。
9. 配置文件和脚本。

不同来源价值不同。

源代码提供实现模式，但缺少自然语言意图。README 和文档提供意图、用法和解释。测试提供可验证行为。issue 和 PR 提供 bug、需求、修复过程和真实工程语境。问答数据提供问题到解决方案的映射。

如果只训练纯代码，模型可能会写语法正确但不理解用户需求的代码。如果加入文档、测试和问答，模型更容易学习“需求 -> 实现 -> 验证”的完整链路。

---

## 6. 代码数据清洗

代码数据清洗不能套普通文本规则。代码天然符号多、缩进多、短行多、重复模式多。普通规则可能把高质量代码当成异常文本删掉。

代码清洗常见步骤：

1. 文件类型识别：识别语言、扩展名和真实内容。
2. 编码和解析检查：排除损坏文件、二进制文件、无法解码文件。
3. 自动生成文件过滤：如压缩 JS、protobuf 生成文件、锁文件、构建产物。
4. vendor 和依赖目录处理：避免重复训练第三方库镜像。
5. fork 和镜像去重：降低重复和记忆风险。
6. license 识别：判断是否允许训练使用。
7. secrets 检测：识别并移除凭据、密钥、token、证书和私有端点。
8. benchmark 污染检测：排除或隔离评测题、参考解和测试样例。
9. 质量评分：根据语法可解析性、star、维护度、测试覆盖、文档质量等信号评分。

这里的 secrets 检测是防御性数据治理，目标是避免敏感信息进入训练集，而不是发现、利用或复原敏感信息。

---

## 7. 代码数据的结构化处理

代码不只是文本。更深入的处理可以利用结构信息。

常见结构化粒度包括：

1. 仓库级：项目、依赖、license、README、测试目录。
2. 文件级：语言、路径、模块、导入依赖。
3. 函数级：签名、docstring、实现、调用关系。
4. 类级：属性、方法、继承关系。
5. AST 级：语法结构、控制流、表达式树。
6. 测试级：输入、断言、预期行为。

这些结构可以用于构造训练样本。例如：

1. docstring 到函数实现。
2. 函数实现到解释。
3. 单元测试到函数实现。
4. bug 描述到 patch。
5. API 文档到调用示例。
6. 错误日志到修复建议。

这类样本比单纯拼接代码更接近真实代码助手任务。

---

## 8. 单测为什么重要？

单元测试是代码数据里非常有价值的一类。它把“代码应该做什么”以可执行约束表达出来。

单测的价值包括：

1. 提供输入输出约束。
2. 让模型学习边界条件。
3. 支持功能正确性评估。
4. 连接需求描述和实现。
5. 可用于生成候选代码后的自动验证。

HumanEval 这类评估强调 functional correctness，即代码是否通过测试，而不是文本相似度。这对代码模型非常关键。因为两个实现可以完全不同，但功能都正确；反过来，文本相似不代表代码可运行。

训练数据中如果有高质量测试和实现对，模型更容易学习“写能跑的代码”，而不只是“写像代码的文本”。

NeurIPS 2025 的 rStar-Coder 展示了一种更完整的专项数据流水线：作者构造 418K 道竞赛级问题、580K 条长解题轨迹，并为问题生成不同难度的输入/输出测试；测试生成和标签确认被拆成多步，再通过互相验证来筛选。训练与评估报告绑定 Qwen 1.5B–14B 模型和论文指定代码 benchmark。这个案例支持“问题、解答、测试和验证回执应作为关联数据保留”，不证明同一生成流程能直接迁移到任意语言、仓库或生产代码任务。[rStar-Coder](https://proceedings.neurips.cc/paper_files/paper/2025/hash/54e847e1dffc87a8063844b149148557-Abstract-Conference.html)

可以用一个合成的小任务看清“测试通过”究竟支持什么结论。假设函数的契约是：删除重复值，但保留每个值第一次出现的顺序。四条测试分别是空列表输出空列表、单元素列表保持不变、`[3, 1, 3, 2]` 输出 `[3, 1, 2]`，以及 `[7, 7]` 输出 `[7]`。如果某个候选实现把值去重后排序，它会通过空列表、单元素和重复值测试，却在顺序测试上输出 `[1, 2, 3]`；因此通过率是 `3/4=0.75`。这组输入把“去重”和“保序”两个要求分开，读者可手算预期结果，也能看到测试失败信息如何指出契约缺口。这个数字是教学例子，不是 benchmark 结果。

工程记录还应把测试和代码绑定到相同版本：保存需求文本、代码 revision、测试输入与断言、语言运行时、依赖版本和执行回执。语法树解析通过只说明代码可解析；有限测试通过只说明这些输入在指定环境中满足断言。它不证明未覆盖分支正确、依赖安全、许可证允许训练，也不证明没有 secret。若测试只检查“集合相等”，排序实现也可能通过，说明测试本身必须表达调用方真正要求的顺序语义。数据审核因而要分别保留解析、功能、覆盖、来源许可和敏感信息检查，不把一个绿色的测试状态当作所有门禁都通过。

---

## 9. 代码数据的风险

代码数据风险很集中：

1. license 风险：不同开源许可证对使用和再分发限制不同。
2. secrets 风险：仓库中可能误提交密钥、token、证书和密码。
3. 安全风险：代码可能包含漏洞、不安全 API、过时依赖。
4. 污染风险：编程评测题、参考答案、测试用例可能进入训练集。
5. 重复风险：fork、vendor、镜像和模板工程大量重复。
6. 质量风险：toy project、未维护代码、错误示例和过时写法很多。

对代码数据的正确态度不是“全收”，而是“来源治理 + license 策略 + secrets 过滤 + 去重 + benchmark 隔离 + 功能评估”。

授权语料的规模也有具体研究案例。NeurIPS 2025 的 Common Pile v0.1 汇集 30 个来源、约 8 TB 公有领域或开放许可文本，其中包括代码；论文按 Open Knowledge Foundation Open Definition 2.1 定义开放许可范围，并用语料分别训练了 7B 的 Comma v0.1-1T 和 Comma v0.1-2T，训练量为 1T 与 2T token。它说明在论文明确的许可标准下可以构建大规模研究语料，但不能推导某个仓库或文件自动符合另一项目的用途、地域或再分发条件，也不能替代项目逐来源的授权审查。[The Common Pile v0.1](https://proceedings.neurips.cc/paper_files/paper/2025/hash/52acc050138d6f40dad6f12f91a4ce22-Abstract-Datasets_and_Benchmarks_Track.html)

评估集也要覆盖“实现新想法”，而不只是复现公开题库。NeurIPS 2025 的 ResearchCodeBench 从 20 篇 2024—2025 年机器学习论文构造 212 个带测试的实现任务，并在 32 个模型上评估；其中 109 题的 HARD 子集上，论文报告最佳模型通过率为 33%，且有 43 题没有模型通过。这个结果只说明指定 benchmark、任务与 harness 下的难度，不是训练数据质量证明；项目仍要固定论文/题目版本、运行环境和测试，并保留未进入数据构造与调参的 holdout。[ResearchCodeBench](https://proceedings.neurips.cc/paper_files/paper/2025/hash/cd0d0a873cc3e601c76f46dccc3d4c5f-Abstract-Datasets_and-Benchmarks_Track.html)

---

## 10. Math data：数学数据为什么重要？

数学数据训练的不只是计算能力，而是约束下的推理能力。

数学任务要求模型：

1. 理解题意。
2. 抽象变量。
3. 建立关系。
4. 分解步骤。
5. 执行计算。
6. 检查答案。
7. 用清晰语言解释过程。

这些能力和很多高级任务相关：规划、科学推理、代码调试、财务分析、逻辑问答和工具调用。

但数学数据的难点是质量。一个错误解答比没有解答更糟，因为模型会学习错误推理模式。一个跳步答案会让模型学到表面格式，却没有学会中间推理。

---

## 11. 数学数据从哪里来？

数学数据常见来源包括：

1. 教材和讲义。
2. 题库和练习册。
3. 竞赛题和解答。
4. 数学论坛。
5. 课程材料。
6. 论文和证明。
7. 程序生成题。
8. 强模型生成的解题数据。
9. 人工标注的 step-by-step 解答。
10. verifier 或 judge 生成的正确性标签。

不同来源服务不同目标。

教材适合概念学习；题库适合练习模式；竞赛题适合难题推理；程序生成题适合可控覆盖；人工 step-by-step 解答适合训练过程表达；verifier 数据适合学习判断候选解正确性。

---

## 12. 数学数据清洗

数学数据清洗比普通文本难，因为公式、符号、编号和短句都很常见，不能用“符号比例高”这种普通规则粗暴过滤。

重点包括：

1. 公式解析：LaTeX、MathML、图片 OCR 公式可能损坏。
2. 题解对齐：题目、步骤、答案必须对应。
3. 答案校验：尽量用规则、计算器、CAS 或人工抽检验证。
4. 重复题检测：同一题不同版本、翻译版、改数字版。
5. 难度分级：小学、初中、高中、竞赛、本科、研究生。
6. 领域分类：代数、几何、概率、微积分、离散数学等。
7. 污染检测：与 GSM8K、MATH、竞赛评测集等进行 overlap 检测。
8. 过程质量评分：步骤是否完整、是否跳步、是否存在错误推理。

数学数据最怕“答案对但过程错”或“过程看似合理但答案错”。因此需要结果验证和过程验证共同使用。

---

## 13. 过程数据、答案数据和 verifier 数据

数学训练数据可以分三类：

1. final-answer 数据：只有题目和最终答案。
2. rationale 数据：包含解题步骤和解释。
3. verifier 数据：包含候选解及其正确性判断。

final-answer 数据便宜，但教不会模型完整过程。rationale 数据更有价值，但质量要求高。verifier 数据让模型学习判断一个推理链是否可靠，适合和多候选采样结合。

GSM8K/verifier 的思路说明：生成多个候选解，再用 verifier 选择更可信答案，是数学推理中的重要范式。对数据工程来说，这意味着不仅要收集“正确解”，还要构造“正确/错误候选 + 判断标签”的数据。

近期研究把“题目覆盖”和“解答可信”拆成了两个可独立审计的维度。Findings EMNLP 2025 的 FLAMES 比较十种数学合成策略；在论文固定的生成预算、模型和任务下，保留更广的问题覆盖优于只保留解答可靠的题目。它不意味着把错误答案当作正向监督。工程上可以分别标记题目是否有效、解答是否 verified、过程是否完整；答案错误的记录只有在目标明确是 verifier 训练且标签可信时，才可作为负例，不能混入正向解题监督。[FLAMES](https://aclanthology.org/2025.findings-emnlp.1346/)

EMNLP 2025 Industry Track 的 More Data or Better Data? 在统一训练流水线中比较开源数据集与合成方案，作者报告结构更清晰的数据或更强 teacher 蒸馏有时比单纯扩大数据量更有效；该结论仍受其模型、流水线和数学任务限制。[More Data or Better Data?](https://aclanthology.org/2025.emnlp-industry.43/)

EMNLP 2026 的 MathDebugger 把错误检测拆成“题目是否成立”“答案是否正确”和“错误属于哪一类”。基准包含 2,000 道正确题、2,000 道按四类错误均衡构造的问题，以及 2,000 条标注答案（其中 610 条答案有错，覆盖三类错误）；每条都标记正确性和错误类型。论文评估 14 个语言模型（6 个闭源、8 个开源，1.5B—72B）和 3 个 process reward model，报告细粒度错误分类仍有明显差距。对数据工程的含义是：verifier 不能只看最终答案正确率，还要按问题错误、答案错误和错误类别检查召回与误报；基准结果不证明项目自己的 verifier 已可靠。[MathDebugger](https://aclanthology.org/2026.emnlp-main.608/)

小规模人工标注切片能说明为什么要分类型报告。假设 12 条合成样本中有 4 条题目本身不成立、4 条题目成立但解答错误、4 条题目和解答都正确。某 verifier 分别识别出 3/4 条问题错误、2/4 条错误解答，并正确接受 3/4 条完整正确样本，则总准确率是 `(3+2+3)/12=8/12≈0.667`；问题错误召回率为 `3/4=0.75`，错误解答召回率只有 `2/4=0.50`，对正确样本的误拒率为 `1/4=0.25`。单一准确率会遮住 verifier 特别容易漏掉哪一类。这里的 12 条和结果都是教学假设，不是模型实验；真实审计应按错误类别提供分母、混淆矩阵和人工仲裁，并使用与训练来源隔离的验证集。

可以用一个小算式把这些标签分开。合成问题“计算 `2/3 + 1/4`”的正确过程是先化为同分母：`2/3=8/12`、`1/4=3/12`，所以 `8/12+3/12=11/12`。只输出 `11/12` 的记录可以通过答案检查，但若任务要求过程监督，它仍缺少中间步骤；输出 `3/7` 的记录则答案错误，不能作为正向解题示范，却可能在标签经核验后成为 verifier 的负例。再看过程：若回答写“`2/3+1/4=11/12`”，最终值正确，但它没有给出共同分母和化简依据；结果标签与过程完整度应分列，不能互相代替。

---

## 14. 数学数据的污染风险

数学 benchmark 很容易污染。原因是题目、答案、解析经常被发布到博客、课程、题解网站、GitHub 和论坛。

污染形式包括：

1. 题目原文出现。
2. 答案出现。
3. 完整解析出现。
4. 改写或翻译版本出现。
5. 同源题库中的相似题出现。
6. 合成数据生成时意外复现 benchmark 结构。

数学污染比普通问答更难，因为“改数字版”和“同题型变体”很常见。不是所有相似题都必须删除，但评测集原题、答案和解析必须严格隔离。

污染审查也要按来源关系分层。若该题连同题解就是保留作独立评测的公开 benchmark 原题，应隔离原题、答案和解析；一个只改了数字但沿用同一罕见叙述的版本要进入人工复核队列；另一份有独立来源、只考察同一分数加法技能的新题，不应仅因数学主题相同就删除。可追溯字段包括原始来源、版本/日期、题干与答案指纹、匹配类型、评测用途和处置理由。这样才能区分真实泄漏证据、近似重复候选和正常的课程覆盖，并避免为了降低相似度而误删整类数学能力。

匹配策略也应按证据强弱分层：规范化后完全相同的题干和答案可以作为强重叠信号；题干改写但罕见条件、数字关系和解答轨迹同时相近时，先做人工复核；只共享公式、定理或常见题型则是弱信号，不能单独触发删除。冻结评测集时记录其版本和公开时间，再把近重复检查限定在预先声明的比较字段；如果只查最终答案，许多独立题都会因结果相同而误命中。分层决策留下可复核的阈值和计数，既保护 holdout，也避免以模糊的“数学相似”替代来源证据。

---

## 15. Domain data：专业领域数据为什么重要？

专业领域数据解决的是模型的“行业知识”和“专业表达”问题。

例如医学模型要理解症状、疾病、检查、药物、指南和风险提示；法律模型要理解法条、判例、合同、程序和司法解释；金融模型要理解财报、风险、市场、监管和产品结构。

通用 web 数据里也有这些内容，但通常不够系统、可信和及时。专业领域需要更可靠的数据来源、更严格的质量控制和更清晰的边界。

专业数据的目标不是让模型“取代专家”，而是让模型具备领域语言理解、资料检索辅助、初步分析和规范表达能力。

---

## 16. 专业领域数据来源

常见专业数据包括：

1. 教材和专业书。
2. 行业标准和规范。
3. 法律法规和公开判例。
4. 医学指南和药品说明。
5. 金融公告、年报和监管文件。
6. 学术论文和综述。
7. 专利和技术白皮书。
8. 企业知识库和内部文档。
9. 专家标注问答。
10. 经授权的真实业务数据。

不同数据源的合规要求差异很大。公开可访问不等于可以随意训练；企业内部数据也必须处理授权、隐私、保密和访问控制。

---

## 17. 专业领域数据清洗和治理

专业数据治理要比普通网页更严格。

关键步骤包括：

1. 来源分级：官方、权威机构、教材、论文、论坛、用户内容分开。
2. 时间戳管理：医学、法律、金融知识会过期。
3. 版本管理：法规、指南、标准经常更新。
4. PII 和敏感信息处理：尤其是医疗、金融和企业数据。
5. 专家抽检：普通标注员可能无法判断专业正确性。
6. 引用和出处保留：便于后续 RAG、审计和更新。
7. 术语标准化：同义词、缩写、别名、跨语言术语。
8. 风险标签：高风险建议、诊断、投资、法律结论等要单独标注。

下面用一条完全虚构的“指南 A”记录说明字段如何影响去向；它不是医学、法律或金融建议。记录写明发布机构 `机构甲`、适用地域 `地区 X`、版本 `2.1`、发布日期 `2025-01-01`、生效区间、替代版本、原文 URI、引用章节、许可范围、PII 扫描结果、专家复核人和下次复核日期。每个字段解决不同问题：发布机构标明来源主体，适用地域限定内容范围；版本和生效日期判断内容在查询时是否仍有效；原文和章节定位让问答可以逐句核对；许可字段限定可训练、可检索或仅可内部访问；PII 及复核字段记录隐私和专业核验状态。单有一条 URL 或“官方来源”标签，不能证明引用支持当前答案，也不能证明它适合所有法域。

如果指南只获准内部检索、版本会更新且回答必须指出依据，就应优先保留版本、权限和引用并进入受控 RAG；若某些术语与背景知识稳定、授权允许模型训练，再评估经筛选的继续预训练样本。经专家复核、任务标签清楚的问答格式可候选进入 SFT；需要数值计算或按流程操作的部分应使用经授权的工具与独立规则校验。若来源版本未知、权限范围不明、敏感内容未处理或专家意见有分歧，记录应保持隔离或待复核，不能靠高质量分抵消。以上分流是示例决策方法，具体项目仍要依据授权、用途和风险制度确定。

版本更新时不应直接覆盖旧文件。应保留新旧版本的来源标识、内容校验值、发布日期、生效/失效日期、替代关系及各自允许用途，再把检索索引切换到与查询时间和适用地域相符的版本。旧版本仍可能用于“某一历史日期当时有哪些文本”这类回溯问题，但不能被检索器误当成当前版本。若两个权威来源在同一适用范围内互相冲突，系统应返回两条带版本的证据并进入专家处理，而不是把冲突压成一个平均质量分；这个做法让引用、版本选择和责任人都可以事后复核。

专业数据不能只追求数量。低质量专业数据会让模型学到危险的自信表达。

---

## 18. 医学、法律、金融数据的差异

### 18.1 医学数据

医学数据强调安全、证据等级、时效性和患者隐私。指南、药品说明、医学教材和综述比论坛问答更可靠。真实病历必须严格脱敏、授权和审计。

医学模型不能只学“给建议”，还要学会表达不确定性、建议就医、识别高风险症状和避免越权诊断。

医学数据的记忆审计还要区分“记住有用知识”和“复现敏感记录”。2026 年发表于 *Nature Communications* 的研究分别考察医学语料继续预训练、公开 benchmark 微调和真实临床记录微调；临床案例使用耶鲁纽黑文医疗系统的 13,000 份住院记录。作者把观察到的记忆现象分为有益的指南/参考资料回忆、无信息量的模板复述和可能包含敏感临床内容的有害记忆。它支持把临床 PII、重复模板和知识性回忆分开监控；样本、模型、提示和训练设置有限，不能代表所有医疗语料的记忆发生率，也不能据此判断某个具体数据集安全。[Memorization in large language models in medicine](https://pmc.ncbi.nlm.nih.gov/articles/PMC13434820/)

### 18.2 法律数据

法律数据强调地域、时效、层级和适用条件。不同法域规则不同，同一法规也会修订。判例、法条、司法解释、合同模板和法律问答要分开处理。

法律模型要避免把一般信息说成确定法律意见，尤其要保留出处、适用范围和不确定性。

### 18.3 金融数据

金融数据强调时效、市场环境、监管边界和风险披露。财报、公告、研报、宏观数据和产品材料各自有不同用途。

金融模型要避免未经依据的投资建议，训练数据中也要区分事实信息、观点、预测和营销材料。

---

## 19. 专业数据与 RAG 的关系

很多专业能力不适合完全依赖预训练记忆。

原因包括：

1. 知识更新快。
2. 需要引用出处。
3. 错误成本高。
4. 领域边界复杂。
5. 企业私有数据不能全部进入 base model。

因此，专业数据常见用法是：

1. 预训练或继续预训练学习领域语言和概念。
2. SFT 学习专业问答格式和安全边界。
3. RAG 提供最新、可引用、可控的知识。
4. 工具调用完成计算、检索、校验和流程操作。

专业数据工程要同时服务训练和检索。保留文档结构、标题、章节、出处、日期和权限信息非常重要。

---

## 20. 继续预训练 vs SFT vs RAG

面对专业领域需求，常见问题是：该继续预训练、SFT，还是做 RAG？

继续预训练适合让模型熟悉领域语言、术语、文体和基础知识。它改变模型参数，但成本高，也可能造成通用能力遗忘。

SFT 适合让模型学会任务格式、问答风格、拒答边界和流程规范。它不能凭空补足大规模知识。

RAG 适合提供动态知识、私有知识和需要引用的内容。它不一定增强模型内在推理能力，但能提高可控性和可更新性。

实际项目通常三者结合，而不是选一个。

可以用需求特征做第一轮分流，再通过同预算实验校准：

| 主要需求 | 候选路径 | 必须保留的证据 | 常见失效 |
| --- | --- | --- | --- |
| 稳定的术语、文体和基础概念 | 继续预训练 | 授权、语料版本、通用能力回归和领域 holdout | 记忆增加或通用能力遗忘 |
| 固定任务格式、问答流程和拒答行为 | SFT | 任务标签、标注规则、分布切片和安全评估 | 模板记忆或训练分布之外失效 |
| 持续变化、私有或需要引用的事实 | RAG | 文档版本、访问权限、检索命中、引用支持和过期策略 | 检索错文档、权限泄漏或引用不支持结论 |
| 精确计算、代码执行或外部流程 | 工具 + 独立验证器 | 输入/输出、权限、执行回执、环境版本和 verifier 结果 | 误用工具、测试覆盖不足或验证器误判 |

例如，医学术语和长期有效的病理背景可作为候选继续预训练内容；每月更新的用药指南或医院内部流程更适合保留版本、权限和引用的检索路径；剂量计算则需要经过独立工具和临床规则验证。这个分流只是工程假设，最终仍要看风险、授权、目标评估和责任制度。

---

## 21. 三类数据的配比策略

代码、数学和专业领域数据都不能简单越多越好。

代码数据提高太多，可能损害自然语言和多语言能力。数学数据提高太多，可能造成模板化推理或 benchmark 过拟合。专业数据提高太多，可能让模型风格过窄，甚至在非专业场景中也过度严肃。

更稳妥的策略：

1. base 预训练中保留适量专项数据。
2. 对目标能力做小规模 ablation。
3. 用继续预训练强化目标领域。
4. 用 SFT 学习任务格式。
5. 用 RAG 和工具处理高准确、强时效和私有知识。
6. 用评估矩阵监控副作用。

本章讨论专项数据的类型契约和训练路径；池级配比、预算分配、effective epoch 与 mixture ablation 的通用方法见[第五章：Data Mixture 与配比](05-data-mixture与配比.md)。

---

## 22. 机制与边界：专项数据改变模型的能力拓扑

“能力拓扑”是描述数据与目标能力关系的比喻，不是可直接观测的神经元结构结论。可操作的说法是：按代码、数学或领域分布训练会改变模型看到的样本频率和优化目标，可能带来目标任务收益，也可能挤占其他数据的预算。

高质量代码样本若同时保留需求、实现、测试和运行环境，可让训练目标覆盖从意图到可执行结果的链路；数学数据若包含题目、步骤、答案和验证标签，可分别监督生成与判断；专业数据若保留出处、时间和权限，可训练术语与任务表达。缺少任一环节时，样本仍可能对局部目标有用，但不能假定其监督覆盖了完整工作流。

迁移效应需要以未见过的任务和切片验证。代码数据对工具调用或结构化输出的帮助、数学训练对规划/验证的帮助、领域训练对长文档理解的帮助，都是候选假设；某个 benchmark 上的提升不能单独证明跨任务迁移。

但迁移不是免费的。专项数据也会带来风格偏移、过拟合、污染、记忆和安全边界问题。专家级数据工程的关键不是“加更多专项数据”，而是“用数据、评估和训练阶段控制迁移方向”。

---

## 23. 一个可落地的专项数据建设方案

一个同时需要代码、数学和专业知识的模型，首先要把目标能力拆开。代码池可能服务补全、修复、测试生成或工程问答；数学池可能服务文字题、竞赛推理或证明；领域池可能服务术语理解、文档检索、引用回答或流程辅助。目标不同，样本结构、质量阈值和评估分母都会不同。

三类数据应建立独立数据池，并在每条记录上保留来源、授权、质量、语言、时间、版本、去重和污染状态。代码池记录 license、secret、fork、vendor、生成文件和解析结果；数学池记录公式、题解对齐、答案验证、难度和评测重叠；领域池记录权威性、时效、PII、出处、权限和专家审计状态。

结构化样本让数据更接近真实任务。代码可以构造 docstring-code、test-code 和 bug-fix 对；数学可以区分 problem-solution、step-by-step 和 verifier 样本；领域数据可以构造 question-answer、document-grounded answer 和 citation-aware answer。每种结构都需要保留原始证据与验证结果，避免把生成模板误当成事实。

训练路径随后按责任边界组合：base 预训练提供广泛语言和背景，继续预训练强化领域术语与文体，SFT 学习任务格式和安全边界，RAG/工具提供实时、私有、可引用或需要计算的知识。对 HumanEval、GSM8K、MATH、领域 benchmark、题库、标准答案和私有 holdout 的 overlap 检查要独立于内部去重运行。

评估矩阵也必须按类型拆开。代码看编译、功能正确性、测试通过率、依赖和安全；数学看答案正确率、过程质量、改写题和难度切片；领域数据看事实性、引用、时效、拒答边界和专家评分。最终版本应同时记录过滤规则、采样权重、授权信息、评估结果、专家抽检和数据变更血缘。

### 23.1 专项数据审计示例

下面这个 demo 不依赖外部库，也不读写文件。输入是一组 toy code / math / domain 样本；输出包括保留样本、拒绝原因、分类型 token 保留率、最终 mixture、质量分预览、并列检查信号、后续动作和结论。示例会把“没有测试证据”与“测试失败”分开；它的质量分和阈值仍然只是教学抽象。

它演示的是专项数据治理机制，不是生产级 license scanner、secret scanner、医学 / 法律 / 金融审核器或数学 verifier。真实系统需要接入许可证审查、secret 扫描器、测试执行器、CAS / verifier、专家审计、权限系统和数据版本管理。读者可将代码保存为 `specialized_data_audit.py`，在 Python 3.12.9 中使用标准库运行：`python3 specialized_data_audit.py`；依赖仅为 `math` 和 `collections`。

代码状态：静态审阅，未运行（2026-11-03；Python 3.12.9，标准库 `math`、`collections`）

~~~python
import math
from collections import Counter, defaultdict


samples = [
    {"id": "code_api_doc", "kind": "code", "tokens": 1400, "license_ok": True, "syntax_ok": True, "tests_pass": 8, "tests_total": 8, "doc_score": 0.85, "secret": False, "contam": False, "generated": False, "duplicate": False},
    {"id": "code_secret_config", "kind": "code", "tokens": 700, "license_ok": True, "syntax_ok": True, "tests_pass": 3, "tests_total": 3, "doc_score": 0.50, "secret": True, "contam": False, "generated": False, "duplicate": False},
    {"id": "code_eval_solution", "kind": "code", "tokens": 900, "license_ok": True, "syntax_ok": True, "tests_pass": 6, "tests_total": 6, "doc_score": 0.70, "secret": False, "contam": True, "generated": False, "duplicate": False},
    {"id": "code_vendor_bundle", "kind": "code", "tokens": 2200, "license_ok": False, "syntax_ok": True, "tests_pass": 0, "tests_total": 0, "doc_score": 0.20, "secret": False, "contam": False, "generated": True, "duplicate": True},
    {"id": "math_word_verified", "kind": "math", "tokens": 650, "answer_ok": True, "process_score": 0.92, "difficulty": 0.55, "contam": False, "duplicate": False},
    {"id": "math_wrong_steps", "kind": "math", "tokens": 500, "answer_ok": False, "process_score": 0.35, "difficulty": 0.40, "contam": False, "duplicate": False},
    {"id": "math_benchmark_leak", "kind": "math", "tokens": 620, "answer_ok": True, "process_score": 0.88, "difficulty": 0.60, "contam": True, "duplicate": False},
    {"id": "math_proof_note", "kind": "math", "tokens": 820, "answer_ok": True, "process_score": 0.84, "difficulty": 0.75, "contam": False, "duplicate": False},
    {"id": "domain_med_guideline", "kind": "domain", "tokens": 1500, "authority": 0.95, "recency": 0.90, "citation": True, "pii": False, "stale": False, "risk": 0.08},
    {"id": "domain_forum_advice", "kind": "domain", "tokens": 750, "authority": 0.25, "recency": 0.60, "citation": False, "pii": False, "stale": False, "risk": 0.35},
    {"id": "domain_fin_report", "kind": "domain", "tokens": 1200, "authority": 0.90, "recency": 0.85, "citation": True, "pii": False, "stale": False, "risk": 0.08},
    {"id": "domain_private_case", "kind": "domain", "tokens": 900, "authority": 0.80, "recency": 0.75, "citation": True, "pii": True, "stale": False, "risk": 0.25},
]

THRESHOLDS = {"code": 0.72, "math": 0.70, "domain": 0.74}


def require_unit_interval(value, field):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= 1
        or not math.isfinite(value)
    ):
        raise ValueError(f"{field} must be finite and within [0, 1]")


def validate_samples(items):
    if not isinstance(items, list) or not items:
        raise ValueError("at least one sample is required")
    if set(THRESHOLDS) != {"code", "math", "domain"}:
        raise ValueError("thresholds must cover code, math, and domain")
    for kind, threshold in THRESHOLDS.items():
        require_unit_interval(threshold, f"{kind} threshold")
    seen_ids = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each sample must be a mapping")
        sample_id = item.get("id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError("each sample needs a non-empty id")
        if sample_id in seen_ids:
            raise ValueError("sample ids must be unique")
        seen_ids.add(sample_id)
        kind = item.get("kind")
        if not isinstance(kind, str) or kind not in THRESHOLDS:
            raise ValueError("sample kind must be code, math, or domain")
        tokens = item.get("tokens")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
            raise ValueError("sample tokens must be a positive integer")
        if kind == "code":
            flags = ("license_ok", "syntax_ok", "secret", "contam", "generated", "duplicate")
            numeric = ("doc_score",)
        elif kind == "math":
            flags = ("answer_ok", "contam", "duplicate")
            numeric = ("process_score", "difficulty")
        else:
            flags = ("citation", "pii", "stale")
            numeric = ("authority", "recency", "risk")
        for field in flags:
            if not isinstance(item.get(field), bool):
                raise ValueError(f"{field} must be boolean")
        for field in numeric:
            require_unit_interval(item.get(field), field)
        if kind == "code":
            for field in ("tests_pass", "tests_total"):
                value = item.get(field)
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"{field} must be a non-negative integer")
            if item["tests_pass"] > item["tests_total"]:
                raise ValueError("tests_pass cannot exceed tests_total")


def safe_div(a, b):
    return a / b if b else None


def safe_ratio(a, b):
    return round(a / b, 3) if b else None


def score(item):
    if item["kind"] == "code":
        test_rate = safe_div(item["tests_pass"], item["tests_total"])
        test_component = test_rate if test_rate is not None else 0.0
        penalty = 0.25 * item["generated"] + 0.20 * item["duplicate"]
        return round(
            0.35 * item["syntax_ok"]
            + 0.35 * test_component
            + 0.20 * item["doc_score"]
            - penalty,
            3,
        )
    if item["kind"] == "math":
        return round(
            0.45 * item["answer_ok"]
            + 0.40 * item["process_score"]
            + 0.15 * item["difficulty"],
            3,
        )
    cite = 1.0 if item["citation"] else 0.0
    return round(
        0.42 * item["authority"]
        + 0.25 * item["recency"]
        + 0.20 * cite
        - 0.35 * item["risk"]
        - 0.20 * item["stale"],
        3,
    )


def reject_reason(item, q):
    if item["kind"] == "code":
        if not item["license_ok"] or item["secret"]:
            return "license_or_secret"
        if item["contam"]:
            return "eval_contamination"
        if item["tests_total"] <= 0:
            return "missing_test_evidence"
        if item["generated"] or item["duplicate"]:
            return "generated_or_duplicate"
    elif item["kind"] == "math":
        if item["contam"]:
            return "eval_contamination"
        if item["duplicate"]:
            return "duplicate_math"
        if not item["answer_ok"]:
            return "unverified_answer"
    else:
        if item["pii"]:
            return "privacy_or_sensitive"
        if item["stale"]:
            return "stale_domain"
    if q < THRESHOLDS[item["kind"]]:
        return "low_quality"
    return None


kept, rejected, rows = [], {}, []
validate_samples(samples)
for item in samples:
    q = score(item)
    reason = reject_reason(item, q)
    rows.append({"id": item["id"], "kind": item["kind"], "score": q, "reason": reason or "kept"})
    if reason:
        rejected[item["id"]] = reason
    else:
        kept.append(item)

raw_tokens = sum(item["tokens"] for item in samples)
kept_tokens = sum(item["tokens"] for item in kept)
kind_tokens, raw_kind_tokens = defaultdict(int), defaultdict(int)
for item in samples:
    raw_kind_tokens[item["kind"]] += item["tokens"]
for item in kept:
    kind_tokens[item["kind"]] += item["tokens"]

reason_counts = dict(sorted(Counter(rejected.values()).items()))
checks = {
    "code_has_tests": all(
        item["tests_total"] > 0 for item in kept if item["kind"] == "code"
    ) and any(item["kind"] == "code" for item in kept),
    "math_verified": all(item.get("answer_ok", True) for item in kept if item["kind"] == "math"),
    "domain_no_pii": all(not item.get("pii", False) for item in kept if item["kind"] == "domain"),
    "contamination_blocked": reason_counts.get("eval_contamination", 0) == 2,
    "secret_blocked": reason_counts.get("license_or_secret", 0) == 2,
    "coverage": set(kind_tokens) == {"code", "domain", "math"},
}
signals = {
    "missing_code_tests": not checks["code_has_tests"],
    "unverified_math_kept": not checks["math_verified"],
    "pii_kept": not checks["domain_no_pii"],
    "contamination_not_blocked": not checks["contamination_blocked"],
    "secret_or_license_not_blocked": not checks["secret_blocked"],
    "kind_coverage_gap": not checks["coverage"],
    "no_retained_tokens": kept_tokens == 0,
}
actions = []
if signals["missing_code_tests"]:
    actions.append("add_executable_code_tests")
if signals["unverified_math_kept"]:
    actions.append("quarantine_unverified_math")
if signals["pii_kept"]:
    actions.append("remove_or_deidentify_sensitive_domain_data")
if signals["contamination_not_blocked"]:
    actions.append("quarantine_eval_overlap_and_retest")
if signals["secret_or_license_not_blocked"]:
    actions.append("repair_license_and_secret_scan")
if signals["kind_coverage_gap"]:
    actions.append("rebalance_specialized_data_pools")
if signals["no_retained_tokens"]:
    actions.append("restore_or_collect_specialized_records")
decision = "continue_to_mixture_ablation" if not actions else "hold_for_repair"

report = {
    "kept_ids": [item["id"] for item in kept],
    "rejected": dict(sorted(rejected.items())),
    "reason_counts": reason_counts,
    "retention": safe_ratio(kept_tokens, raw_tokens),
    "kind_retention": {
        k: safe_ratio(kind_tokens[k], raw_kind_tokens[k])
        for k in sorted(raw_kind_tokens)
    },
    "mixture": {
        k: safe_ratio(kind_tokens[k], kept_tokens)
        for k in sorted(kind_tokens)
    },
    "score_preview": {row["id"]: row["score"] for row in rows},
    "checks": checks,
    "signals": signals,
    "actions": actions,
    "decision": decision,
}

for key, value in report.items():
    print(f"{key}=", value)

assert report["kept_ids"] == [
    "code_api_doc",
    "math_word_verified",
    "math_proof_note",
    "domain_med_guideline",
    "domain_fin_report",
]
assert report["reason_counts"] == {
    "eval_contamination": 2,
    "license_or_secret": 2,
    "low_quality": 1,
    "privacy_or_sensitive": 1,
    "unverified_answer": 1,
}
assert report["retention"] == 0.459
assert report["kind_retention"] == {"code": 0.269, "domain": 0.621, "math": 0.568}
assert report["mixture"] == {"code": 0.251, "domain": 0.485, "math": 0.264}
assert all(report["checks"].values())
assert not any(report["signals"].values())
assert report["actions"] == []
assert report["decision"] == "continue_to_mixture_ablation"
assert safe_div(0, 0) is None
assert safe_ratio(0, 0) is None
assert safe_ratio(0, 100) == 0.0
untested_code = {
    **samples[0],
    "id": "code_missing_tests",
    "tests_pass": 0,
    "tests_total": 0,
}
validate_samples([untested_code])
assert reject_reason(untested_code, score(untested_code)) == "missing_test_evidence"
try:
    validate_samples([])
except ValueError as error:
    assert "at least one" in str(error)
else:
    raise AssertionError("empty sample input must be rejected")
try:
    validate_samples([samples[0], {**samples[0]}])
except ValueError as error:
    assert "unique" in str(error)
else:
    raise AssertionError("duplicate sample ids must be rejected")
try:
    validate_samples([{**samples[0], "doc_score": float("nan")}])
except ValueError as error:
    assert "finite" in str(error)
else:
    raise AssertionError("non-finite quality values must be rejected")
try:
    validate_samples([{**samples[0], "kind": []}])
except ValueError as error:
    assert "kind" in str(error)
else:
    raise AssertionError("invalid sample kinds must be rejected")
~~~

阅读输出时，先核对 `kept_ids` 与 `rejected` 是否按类型门禁分流，再看 `reason_counts` 是否保留拒绝原因；`retention` 和 `kind_retention` 分别汇总总体与分类型 token 保留率，`mixture` 表示保留 token 内的类型占比。`score_preview` 只是教学代理分，必须与 `checks`、`signals` 和 `actions` 并读，不能用高分覆盖 secret、PII 或污染失败。`safe_div(0, 0)` 按设计返回 `None`，表示没有测试证据；如果样本存在但所有 token 都被过滤，保留率才是 `0.0`，并会触发补充数据动作。代码中的断言描述作者预期的关系，本轮没有运行，因此输出和断言结果仍待动态核对。

---

## 24. 决策边界：三类数据如何选择训练路径

### 24.1 代码数据的价值来自可执行反馈

代码数据提供形式语言、可执行逻辑、API 使用、结构化输出和测试反馈。它可能迁移到工具调用、JSON/SQL 输出和结构化推理，但迁移强弱取决于样本是否同时包含意图、实现、依赖和验证。单纯增加 `.py` 文件数量，不能等价于增加工程能力。

### 24.2 代码清洗必须把 license 与功能质量分开

一个代码文件可以语法正确却没有可用授权，也可以许可证清楚却包含 secret、漏洞或未维护依赖。解析、测试、文档和维护度回答“它是否有训练价值”，license、secret 和来源策略回答“它是否可以进入这个数据池”；两类判断不能合成一个质量分。

### 24.3 单测把文本相似度连接到功能正确性

两个实现的文本可以完全不同，却都满足同一组测试；一个看起来很像参考实现的片段，也可能因为边界条件而失败。因此代码评估和数据选择都应保留测试输入、断言、运行环境和依赖版本。测试通过率是重要信号，但并不证明代码没有安全问题或覆盖了所有行为。

### 24.4 数学数据的核心是结果与过程同时可信

只有最终答案的数据适合训练结果映射，却不足以说明模型掌握了推导；带过程的数据提供更多监督，但错误步骤会传播错误模式。verifier 数据把候选解和正确性判断分开，使系统可以生成多个候选再进行选择，但 verifier 自身也需要独立验证，不能把自动评分器当作绝对真值。

### 24.5 数学污染要区分原题、同源题和一般题型

原题、答案和解析进入训练会直接削弱 benchmark 的独立性；改数字、翻译或同一题库的结构相似样本提供的是不同强度的污染证据；所有涉及同一数学方法的题目则不应自动删除。去重、时间信息、字段级匹配和人工复核需要共同决定处置。

### 24.6 专业数据的训练路径取决于知识责任

继续预训练适合学习术语、文体和背景，SFT 适合学习问答格式、引用行为和安全边界，RAG 适合最新、私有、可追溯的事实，工具适合计算、检索和流程操作。医学、法律和金融场景还要加入专家审计、适用地域、版本时间和不确定性表达；单一训练阶段不能承担全部责任。

### 24.7 为什么专业数据不应无条件大量混入预训练

专业数据可能带来高价值知识，也可能带来隐私、版权、过期规范、错误自信和风格偏移。大量混入还会提高小池重复暴露，令模型把特定机构或单一法域的表达误当成普遍事实。分层使用、保留出处、独立评估和 RAG/工具协同，通常比单纯扩大预训练比例更可控。

---

## 25. 常见误区

误区一：代码数据就是 `.py`、`.java` 文件。

更完整的代码数据包括文档、测试、issue、PR、README、API reference 和问答。

误区二：能编译的代码就是高质量代码。

能编译只是基础，代码还可能过时、不安全、无 license、无测试或来自重复 fork。

误区三：数学数据只要题目和答案。

高质量数学训练更需要步骤、验证、难度、领域、答案校验和错误候选。

误区四：专业数据越多越专业。

低质量专业数据会制造危险自信，且过度配比会损害通用能力。

误区五：领域模型只靠继续预训练。

继续预训练、SFT、RAG、工具和安全策略各自解决不同问题。

误区六：公开数据一定可训练。

公开访问不等于授权训练，尤其是代码 license、领域文档版权和个人敏感信息。

---

## 26. 资料与证据边界

1. [Evaluating Large Language Models Trained on Code（Codex/HumanEval）](https://arxiv.org/abs/2107.03374)：说明代码模型可以用功能测试评估程序合成；HumanEval 分数不等于生产代码安全性，也不证明训练数据没有题目重叠。
2. [Training Verifiers to Solve Math Word Problems（GSM8K）](https://arxiv.org/abs/2110.14168)：支持数学题、候选解和 verifier 的数据与评估讨论；论文结果绑定其任务、模型和验证设置。
3. [Measuring Mathematical Problem Solving With the MATH Dataset](https://arxiv.org/abs/2103.03874)：提供分层数学问题和解答评估入口；公开题目和解析需要纳入污染审计，不能直接作为独立 holdout。
4. [The Stack: 3 TB of Permissively Licensed Source Code](https://arxiv.org/abs/2211.15533) 与 [StarCoder](https://arxiv.org/abs/2305.06161)：提供开放代码数据构造、许可过滤和代码模型训练的公开案例；具体授权解释仍需回到项目版本和法律审查。
5. [GitHub secret scanning 官方文档](https://docs.github.com/en/code-security/secret-scanning/introduction/about-secret-scanning)：说明 secrets 检测的治理背景；它不是训练数据中所有凭据、隐私或高风险内容的完整检测证明。
6. [Large Language Models Encode Clinical Knowledge（Med-PaLM）](https://arxiv.org/abs/2212.13138)、[PubMedQA](https://arxiv.org/abs/1909.06146) 和 [LegalBench](https://arxiv.org/abs/2308.11462)：提供医学、医学问答和法律能力评估入口；这些 benchmark 不能替代临床、法律或金融场景的专家审核、时效检查和责任边界。
7. [rStar-Coder: Scaling Competitive Code Reasoning with a Large-Scale Verified Dataset](https://proceedings.neurips.cc/paper_files/paper/2025/hash/54e847e1dffc87a8063844b149148557-Abstract-Conference.html)：提供问题、长解答、生成测试和相互验证关联的数据构造案例；规模和训练结果绑定论文的 Qwen 模型与代码评测。
8. [The Common Pile v0.1](https://proceedings.neurips.cc/paper_files/paper/2025/hash/52acc050138d6f40dad6f12f91a4ce22-Abstract-Datasets_and_Benchmarks_Track.html)：按其 Open Definition 2.1 准则构建开放语料，并训练两个 7B、1T/2T token 模型；该来源准则不能替代具体项目的用途与授权审查。
9. [ResearchCodeBench](https://proceedings.neurips.cc/paper_files/paper/2025/hash/cd0d0a873cc3e601c76f46dccc3d4c5f-Abstract-Datasets_and_Benchmarks_Track.html)：20 篇论文形成的 212 个研究实现任务评估；HARD 子集结果绑定模型、任务与测试环境，不是训练数据质量证明。
10. [FLAMES](https://aclanthology.org/2025.findings-emnlp.1346/)：比较数学合成策略中的问题覆盖和解答可靠性；结论绑定论文生成预算、模型和数学任务。
11. [More Data or Better Data?](https://aclanthology.org/2025.emnlp-industry.43/)：统一数学数据流水线中的开源数据与合成数据比较；效果取决于论文设定的模型、训练流程和任务。
12. [MathDebugger](https://aclanthology.org/2026.emnlp-main.608/)：按题目与答案错误类型评估数学数据核验和模型验证能力；基准结果不证明项目自己的 verifier 已校准。
13. [Memorization in large language models in medicine](https://pmc.ncbi.nlm.nih.gov/articles/PMC13434820/)：*Nature Communications* 2026 研究，覆盖医学继续预训练、benchmark 和 13,000 份临床记录微调；记忆发现绑定论文数据、模型与指标，不构成通用记忆率。

这些论文和官方文档分别支持代码功能评估、数学验证、代码数据构造、秘密治理、专业 benchmark 和领域记忆审计的特定事实。本文的质量函数、检查向量和 demo 是教学抽象，不是任何论文公布的统一数据配方；对于 FinGPT、企业知识库和经授权真实业务数据，还必须补充具体 revision、授权文件、脱敏记录、数据血缘和专家审计。

## 27. 结语

Code、Math 与 Domain Data 是大模型能力定向增强的核心数据。代码把自然语言意图连接到可执行结构，数学把语言理解连接到符号约束和验证，专业资料把通用表达连接到领域本体、时效和责任边界。

三类数据的共同原则不是追求更大的文件数，而是保留结构、证据和用途：代码要有授权和功能反馈，数学要有结果与过程验证，专业资料要有来源、版本、引用和专家边界。它们进入预训练、SFT、RAG 或工具系统的路径不同，必须由目标能力、风险和评估结果共同决定。
