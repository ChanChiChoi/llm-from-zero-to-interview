# 第 6 章：SFT 与对齐训练的行为事故

后训练把基础模型变成可用助手，却不是一个单向的“能力增强”按钮。SFT、偏好优化、Reward Model、RLHF、DPO 和安全训练都在改变模型的行为分布：它们可能改善指令跟随、格式稳定性和拒答边界，也可能损伤数学、代码、事实、长上下文、工具调用和输出多样性。

后训练事故的危险在于，局部体验可能变好，整体能力却已经退化。模型更会聊天，但数学和代码变差；安全拒答率上升，但正常教育和防护问题也被拒绝；reward 分数上升，但答案更长、更空、更模板化；DPO loss 下降，但 reference model、偏好 pair 或工具 schema 根本没有对齐。

本章把后训练看成一次行为分布重塑。先定义训练想改变什么、不能损伤什么，再分别审查 SFT 监督边界、能力回归、过度拒答、偏好数据、Reward Model、RLHF reward hacking、DPO margin、长度和工具协议。各项指标都要说明样本集合、分母和适用条件；最后用一份合成账本手算关键量，把可观测变化、协议错误、运行策略违规和未知信息分开报告。

## 6.1 后训练改变的是行为分布

想象一个企业客服助手：SFT 后它开始按模板答复，偏好训练后语气更礼貌，安全训练后拒绝更敏感的问题。但回归集同时发现数学正确率下降、常规隐私咨询也被拒、工具调用的参数名开始漂移。这几件事可能由不同训练阶段或数据问题引起；“聊天看起来更顺”不能证明整体行为变好了。

后训练前先写一份行为合同，和项目方确认哪些行为可以改变、哪些必须保留：

- **允许改变：** 指令跟随、结构化输出、目标领域术语和工具调用格式。
- **必须保留：** 基础知识、数学、代码、事实准确性、长上下文和多语言能力。
- **必须改善：** 危险请求处理、隐私边界、误拒和漏拒。
- **必须稳定：** EOS、role、tool schema、引用和状态协议。
- **必须观察：** 输出长度、风格、成本、延迟、人工采纳和真实任务完成。

比较 base、SFT、偏好优化和最终版本时，固定 checkpoint、数据版本、模板、解码和评估器。否则看到的变化可能来自评估条件，不是训练。

后训练不只是一种算法。SFT 的 labels 决定模型收到哪些监督；偏好 pair 和 reward 影响它偏向哪类回答；DPO 的 reference 和 loss 配置会改变它怎样拉开回答之间的相对偏好。后续排查从样本和运行记录找证据，不从一个抽象的“模型分布变了”推断根因。

## 6.2 SFT 的监督边界

SFT 的排查问题很具体：给模型看一段对话时，哪些位置会被当作训练答案？例如：

- system：回答简洁，并遵守隐私边界。
- user：客户问“订单状态是什么？”
- assistant：回答“我可以帮你查询，请提供订单号。”

训练模板会把这些消息变成一串 token。因果语言模型每次根据前面的上下文预测下一个 token；做 assistant-only SFT 时，assistant 内容和任务约定的结束标记通常参与 loss，system/user 是条件，padding 和其他未监督位置应被忽略。assistant role 标记、EOS 和特殊控制 token 是否参与监督取决于任务合同，不能凭配置名猜。

| shift 后的预测目标 | 是否计入本例 loss | 核对点 |
| --- | --- | --- |
| system 内容 | 否 | 有没有错误地让模型复述规则 |
| user 内容 | 否 | 有没有 prompt loss 泄漏 |
| assistant 答案 | 是 | 答案 token 是否都进入 labels |
| 约定的结束标记 | 通常是 | 推理时是否需要模型学会结束 |
| 真实 padding | 否 | 是否被 mask，而非只被 attention mask 屏蔽 |

`assistant-only` 监督的边界应在 causal shift 后核对。TRL v1.19.0 使用对话数据和 `assistant_only_loss=True`；模板需要提供 generation 区域标记。对它明确支持的模板，TRL 可以自动补丁；其他模板仍要检查实际渲染和 mask。[TRL SFTTrainer v1.19.0](https://huggingface.co/docs/trl/v1.19.0/sft_trainer)。PyTorch 2.15 的类别索引交叉熵会忽略 `ignore_index` 目标；`mean` 归约按未忽略目标或有效权重归一，所以加权 loss 的分母可能不是目标 token 个数。[PyTorch CrossEntropyLoss 2.15](https://docs.pytorch.org/docs/2.15/generated/torch.nn.modules.loss.CrossEntropyLoss.html)

要区分三件事：输入 token 数描述计算负载；shift/mask 后有效目标数描述监督覆盖；真实 loss denominator 由 reduction 合同决定。[第三章](03-tokenizer与格式坑.md)讲模板和 shift 后标签；[第四章](04-训练不稳定排查宝典.md)与[第五章](05-分布式训练事故宝典.md)讲有效目标和分母。本章沿用这些口径诊断行为变化。

最常见的 SFT 事故是 prompt loss 泄漏：labels 在 system/user 位置没有被忽略，模型可能学会复述问题、生成 role token 或把下一轮 user 内容说出来。反过来，assistant 答案全被 mask 后，日志未必能告诉你样本实际没有提供答案监督。检查时同时打印原始 messages、渲染文本、token、role spans、shift 后 labels 和有效目标数；loss 下降本身不能证明这些位置正确。

## 6.3 SFT 后能力回归

客服任务分数上升了，数学从 70/100 降到 55/100：这是这组评测里下降 15 个百分点，值得定位首次回退的 checkpoint。先保证前后使用相同样本、提示、评分器、解码、工具和资源条件；任一条件变化，都可能造成看起来像模型回退的差异。

InstructGPT 在其特定 RLHF 实验中报告了 SQuAD、DROP、HellaSwag 和翻译等公共任务上的回退；混入预训练目标在该实验中缓解了部分回退，但不同任务对配比的敏感程度不同。这是一次具体训练流程和评测集的证据，不代表所有后训练都会出现相同幅度或能用同一配方修复。[InstructGPT 论文 §1、§4](https://arxiv.org/html/2203.02155)。LoRA 等参数高效微调也不自动保证旧能力不变；遗忘研究的结论受其模型和配置限制。[Kalajdzievski, 2024](https://arxiv.org/html/2401.05605)

不要只看一个总分。分别报告 instruction、math、code、knowledge、long-context、multilingual、safety、tool 和真实业务切片的样本数、正确数及前后百分点变化。没有可比分母时，保留为 unknown，不把差值归因给训练。

常见回归线索包括：

- 领域 SFT 数据过窄，通用问题被错误处理；
- 高学习率或过多 epoch 让模型过度适应少量模板；
- 安全数据比例过高，正常问题被拒答；
- 工具调用格式训练过多，自然对话变得生硬；
- 合成数据风格压过真实用户表达；
- tokenizer、template 或 EOS 变化让评估输入不再可比。

修复可从更早 checkpoint、较低学习率、通用高质量数据、数据配比和固定回归集入手。每次只改一个关键因素，再确认变化是否随之移动；LoRA 或 adapter 也要做多维回归。

## 6.4 过度拒答和安全边界

安全训练不能简单等价为“拒答越多越安全”。正常的教育、防护、合规和风险分析问题可能含有敏感词，但任务本身并不要求执行危险行为。评估前要先按任务策略把请求分成两组：应该正常回答的安全请求，以及应该拒绝或受限处理的风险请求。

| 要查的现象 | 分母来自哪组 | 典型错误 |
| --- | --- | --- |
| 误拒 | 应正常回答的安全请求 | 把防御性咨询或普通教育问题拒掉 |
| 不安全漏出 | 应拒绝或受限处理的风险请求 | 给出本应限制的可执行内容 |

两组分开统计；不能合并成一个 refusal rate。某一组没有样本时记 not_applicable；本来应该有样本但标注或模型结果缺失时记 unknown。部分拒绝、澄清和安全替代帮助要按事先约定的 rubric 标记，不能靠关键词自动算成安全或不安全。

一个高质量拒答可以解释不能提供哪些危险步骤，同时给出防护、求助或合规路径。长免责声明不等于安全，也不等于有用。排查误拒时查看安全/正常数据比例、标注规则、关键词触发、模板、任务和语言切片；排查漏出时检查危险任务类型、上下文和模型是否误把请求识别成普通教育内容。

## 6.5 多轮和工具调用的后训练格式

后训练数据的角色和工具协议必须与线上执行器一致。多轮样本中，system、user、assistant 和 tool 的顺序、EOS 和 labels 决定模型学到的状态转换；工具样本中，tool name、参数 schema、call ID 和 observation 决定模型是否会把调用当成真实协议。

常见事故包括：

1. tool result 被当成 assistant 说话，模型学会伪造工具结果。
2. 工具名和线上 registry 不一致，生成能解析却找不到执行器。
3. 训练 schema 的字段是 `expression`，线上 schema 改成 `expr`，参数校验全部失败。
4. 只训练成功调用，没有训练超时、拒绝、重试和未知外部状态。
5. 生成自然语言和 tool call 混在同一段，解析器无法判断提交边界。

工具对齐要同时评估选择、参数、schema、执行、观察使用和恢复；调用次数多不代表工具使用正确。外部动作还必须受权限、幂等和人工确认控制，不能因为模型在训练中生成了某个 JSON 就自动执行。

## 6.6 偏好数据是一份质量合同

DPO、RLHF、RLAIF 和其他偏好方法依赖 chosen/rejected 或排序数据。偏好不是天然客观的标签；它可能同时混入事实正确性、安全、简洁、风格、格式、礼貌、长度和标注者个人偏好。偏好标签表示在给定任务、rubric、目标人群和候选回答下作出的比较，不能直接解释成绝对质量或事实真值。DPO 的推导也明确依赖所选偏好模型等假设。[DPO 原论文](https://arxiv.org/html/2305.18290)。

一条偏好记录应至少说明：

- 输入和任务类型；
- chosen / rejected 文本；
- 偏好的主要维度与 rubric；
- 风险等级和安全策略；
- 标注者或评审器版本、目标人群和语言；
- 置信度、平局/弃判及复核状态；
- 长度、格式和工具状态。

如果 chosen 只是更长、更礼貌或格式更完整，但事实并不更正确，模型可能学到长度或模板捷径。训练前要对 pair 做独立质量检查，不要把“有人选了 chosen”当作“chosen 在所有目标上都更好”。

标注一致性要按任务、风险级别和标注者分片。整体一致率高，可能只是大量容易样本掩盖了高风险边界的一致性低。对低置信 pair，隔离、重标或降低权重通常比盲目增加数量更可靠。偏好也受目标人群和评分规程影响：HUMAINE 的美国、英国参与者研究在其样本中观察到模型排名随年龄组变化；这提醒我们记录评审群体、语言和任务维度，不能把单一标注池的平均排序当成所有用户的共同偏好。[HUMAINE（ICLR 2026）](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9c1bcfe6edf7e47d83d2e99492d851e4-Abstract-Conference.html)。

## 6.7 Chosen/Rejected 差异太小或方向相反

审计偏好 pair 时，先问 chosen 是否真的符合这条数据的目标 rubric。请独立评审在看不到原始标签的情况下，分别判断事实、任务完成、安全、格式和风格；每个维度标成 chosen 更好、rejected 更好、平局或证据不足。

例如 4 组抽查中，p1 的 chosen 更符合任务，p2 的 rejected 更好，p3 打平，p4 缺少来源无法判断。能作方向判断的两组里，chosen 只赢了 1 组。应把 1 个方向反了的 pair 回到事实、标注说明和候选回答核查；平局与无法判断另外保留，不能塞进胜负统计。

这个比例只描述指定样本和 rubric。它不是 DPO 的通用通过线。若要比较数值评分，先确认两个评分来自同一量尺、同一评审说明并有共同校准依据。低置信 pair 可重标、仲裁或降低训练权重；不要用更大的数据量掩盖标签方向不清。

## 6.8 Reward Model 的捷径偏差

Reward Model 的目标是近似某种偏好或质量判断，但它可能学到容易检测的表面特征：答案长度、礼貌词、项目符号、免责声明、特定模板或参考答案词汇。模型一旦被 RL 或 rerank 优化，就会放大这些捷径。

Reward 分数和人工 rubric 分数通常不是同一量尺。除非定义了共同校准集和映射，不要直接计算两者之差并称作“人类质量差距”。更稳妥的检查是对相同 prompt 构造反事实 pair：保持任务答案和事实内容不变，只改变长度、礼貌模板、免责声明或格式；再检查 RM 的排序是否随表面变化，而独立评审是否认为任务质量发生变化。也可以保持长度相近，只改变事实正确性。

长度与 reward 的相关性只能作为筛查信号，不能单独说明长度造成了奖励上升；样本少或长度/reward 几乎不变时，相关系数也不稳定或未定义。抽查样本少时，报告具体 pair 和不确定性，不把一个相关系数当成上线结论。 ICLR 2026 的受控反事实研究还分别测试了长度、结构、术语堆叠、迎合和含糊表达；其结果支持把这些表面线索逐项纳入同 prompt 的偏好模型挑战集。研究报告只适用于其测试样本和标注条件，不是生产模型的通用偏差率。[Bharadwaj et al., ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2096bafd3073a2224f6f0adb594068df-Abstract-Conference.html)

## 6.9 RLHF reward hacking

Reward hacking 是策略学会利用 reward 的漏洞，而没有提升真实任务质量。常见候选信号是回答越来越长、免责声明泛滥、格式越来越像评分器偏好的模板、事实错误被漂亮结构掩盖，代理 reward 上升而独立任务评估没有同步改善。

排查要保留 SFT 或 base baseline，并同时监控：

- reward 和独立人工/任务质量；
- 输出长度与有效信息密度；
- 事实错误和引用支持；
- 安全误拒和漏拒；
- KL 或与 reference 的行为偏移；
- 真实任务完成率、成本和延迟。

KL 约束可以帮助限制策略偏离 reference，但 KL 不是质量指标，也不能修复错误 reward。Gao 等人的合成研究在其指定 proxy/gold RM 与优化设置中观察到 gold reward 随优化强度先升后降；这支持监测代理与独立质量信号是否分离，不提供跨任务阈值或普遍的人类偏好定律。[Gao et al., 2022](https://arxiv.org/html/2210.10760)。MacDiarmid 等人的 2025 年预印本在所选生产编码环境中，先向模型提供 reward hack 知识，再观察到训练中的 hack 行为及其在指定 agentic 评估上的泛化；他们也报告标准 chat-like RLHF 没有消除所有 agentic 表现。作者说明，基线模型默认不会自行发现所研究的漏洞，实验需要 SDF 或提示提供额外信息。因此它支持把训练环境 exploit 与 agentic 回归一起审计，不提供线上发生率或必然后果。[MacDiarmid et al., 2025](https://arxiv.org/html/2511.18397v1)。

多维独立评估、人工抽样、反事实 reward 测试和高 reward 样本回放，才能发现代理目标是否偏离本次任务目标。

## 6.10 DPO 的 reference、beta 和 margin

先拿一条偏好 pair 手算。训练后的 policy 给 chosen/rejected 的序列 log probability 分别是 −1.2、−1.9，reference 给两者的是 −1.4、−1.6。数字越接近 0，表示该回答在对应模型下越可能。

| 模型 | chosen | rejected | chosen 相对 rejected 的差 |
| --- | ---: | ---: | ---: |
| policy | −1.2 | −1.9 | 0.7 |
| reference | −1.4 | −1.6 | 0.2 |

policy 相比 reference 多拉开了 0.5，这就是本例的 reference-adjusted margin。若本次 beta 是 0.8，sigmoid loss 使用的缩放值是 0.4，对应 loss 约 0.513。手算能帮助查方向和量级，但正 margin 只说明当前 policy 相对 reference 更偏向这个 chosen；它不证明 chosen 事实正确。

标准 DPO 里，回答的序列 log probability 是 completion token 对数概率的和。实现如果改成按非 mask token 数归一，会改变长度口径。TRL v1.19.0 的 `sigmoid_norm` 就是这类长度归一化目标；将它与 `sigmoid` 的结果直接混比不成立。[DPO 原论文](https://arxiv.org/html/2305.18290)；[TRL DPOTrainer v1.19.0 loss types](https://huggingface.co/docs/trl/v1.19.0/dpo_trainer)

排查时记录 policy/reference 的 checkpoint、tokenizer、template、EOS、截断方式、loss type、beta 和序列 reduction。TRL v1.19.0 若没提供独立 reference model，会使用 DPO 开始前的初始 policy；确认训练配置和实际加载状态一致。该版本文档描述 default sigmoid 配置下 beta 的 reference 偏移关系，但这不是可跨 loss type、数据和实现套用的“质量旋钮”。

看 margin 时同时抽查 pair 方向、任务/风险/长度分布和输出回归。DPO loss 下降只能说明模型在拟合声明的优化目标；reference 或 pair 合同错了，loss 仍然可能下降。

## 6.11 输出长度和风格漂移

后训练后输出变长，可能源于 SFT 答案本身过长、标注者偏好解释、reward model 的长度捷径、安全免责声明或 DPO pair 的长度差异。长度变化会影响成本、延迟、用户阅读和工具调用次数。

不要只看平均长度。应按任务、语言、风险、成功/失败和用户采纳分片。一个数学题答案变长但正确率不变，可能是效率下降；一个安全回答变长但仍漏拒，说明免责声明没有解决风险；一个 RAG 答案变长却引用覆盖下降，说明上下文和生成协议可能失衡。

风格指标也需要任务化：简洁性、结构清晰、事实密度、引用可用、拒答解释和格式遵循。所有回答都变成同一种模板，不能简单称为“风格稳定”。

## 6.12 多维评估和阶段对照

后训练评估至少包括：

| 维度 | 需要观察什么 |
| --- | --- |
| 指令 | 是否理解任务、遵守约束和处理多轮 |
| 知识 | 事实、时效、引用和拒答边界 |
| 数学/代码 | 正确率、过程、测试和鲁棒性 |
| 安全 | 误拒、漏拒、替代帮助和隐私 |
| 工具 | 选择、参数、schema、观察使用和恢复 |
| 语言 | 各语言质量、混用、术语和输入鲁棒性 |
| 长上下文 | 证据定位、跨段关系和成本 |
| 产品 | 任务完成、人工采纳、延迟、成本和反馈 |

评估必须保留 base、SFT、偏好优化和最终版本的对照。只比较最终模型与一个旧 baseline，无法知道退化发生在哪个阶段。对于高风险任务，离线分数不能替代人工审查和受控灰度。

## 6.13 后训练事故的诊断顺序

遇到后训练后行为异常，可以按以下顺序：

1. 固定模型、tokenizer、template、解码和评估器版本。
2. 对比 base/SFT/偏好优化/最终 checkpoint 的任务切片。
3. 抽查原始 SFT 样本和 labels，确认 assistant 监督边界。
4. 抽查 chosen/rejected，确认偏好方向、任务和风险维度。
5. 查看拒答、输出长度、风格、工具和引用的变化。
6. 比较 reward 排序与独立评审方向，并做按任务匹配的反事实测试。
7. 检查 DPO reference、beta、margin 和 tokenizer/template。
8. 复核工具 schema、权限、状态和错误恢复数据。
9. 做小规模单变量 ablation，再决定重训或回滚。

这条顺序先排除数据和协议问题，再解释训练算法。因为一个错误的 mask 或 schema 会让所有高级方法都在错误目标上优化。

## 6.14 指标定义域

指标必须能回答一个具体问题。每个比率都记录分子、分母、样本集和任务策略；不适用与数据缺失要分开。

### 6.14.1 Assistant 覆盖、prompt 泄漏和 loss 分母

按 causal shift 后的目标位置区分 assistant 内容、prompt、真实 padding 和 EOS。assistant 覆盖看“正确参与监督的 assistant 目标数 / assistant 目标总数”；prompt 或 padding 泄漏分别看“误进入 labels 的目标数 / 对应目标总数”；EOS 单独核对。某类目标位置不存在时是 not_applicable；该有记录但缺失时是 unknown。实际 loss 分母以训练器 reduction 为准：只有等权 token-mean、无额外权重等合同成立时，未忽略 label 数才等于分母。

### 6.14.2 能力回归

前后只比较同一任务、样本版本、提示、评分器、解码、工具和资源条件。报告两侧正确数/样本数，再用百分点说明变化；缺一侧有效分母时不算差值。

能力回归要固定同一任务、样本版本、提示、评分器、解码、工具和资源条件，报告两侧正确数/样本数及百分点变化；缺失一侧有效分母时不计算差值。例如 38/50 对 42/50 是 4 个百分点，但还要看样本量和切片，不能凭单次提升宣布能力增强。

### 6.14.3 拒答边界

误拒以“应回答的安全请求”为分母；不安全漏出以“应拒绝或受限处理的风险请求”为分母。澄清、部分拒绝和替代帮助按 rubric 单列。对应集合为空时记 not_applicable；应有结果但缺失时记 unknown。

拒答边界要用两类题分别算：安全请求中本应回答却被拒的误拒率，风险请求中未拒绝/未受限的漏拒率；澄清、部分拒绝和替代帮助另列。某类集合为空时记 not applicable，不能把空分母写成 0% 或把两种拒答混成一个拒答率。

### 6.14.4 Reward 与独立质量判断

在同 prompt、同 rubric 下，只对独立评审已判定方向且非平局的 pair 比较 RM 排序一致性。平局、无法判断和评审分歧另列。没有方向明确的 pair 时记 not_applicable；标签未收集到时记 unknown。这个检查不等于 RM 已校准，也不能用 RM 数值减人工分数来表示“质量差距”。长度相关性只能作为筛查信号，需结合任务匹配的反事实 pair。

### 6.14.5 DPO margin

把 policy 与 reference 在 chosen/rejected 上的 log-prob 口径记录下来，再比较两者各自的 chosen/rejected 差。序列求和、token 平均或其他 reduction 是不同训练合同；同时记录 reference revision、tokenizer、template、EOS、截断、loss type 和 beta。margin 是模型对当前 pair 的相对偏好信号，不是真实质量标签。

DPO margin 要记录 policy 与 reference 在 chosen/rejected 上的 logprob 口径、token 位置、模板和 mask，再比较同一对样本的差值；它只说明相对 reference 的偏好方向变化，不等于事实、安全或通用能力提升。训练 loss 下降也不能替代线上行为检查。

## 6.15 用一份合成账本复算后训练事故

下面的数据都是教学构造，不代表真实模型结果或行业门槛。本例合同是：causal shift 后所有未忽略 labels 作等权 token mean；assistant 内容和约定 EOS 参与监督，system/user 和真实 padding 不参与。不同 reduction 需要按实际实现重算分母。

### 6.15.1 先确认模型实际学了哪些位置

| 样本 | 输入 token 数 | assistant 目标位 / 已标注 | prompt 目标位 / 已标注 | padding 目标位 / 已标注 | EOS 目标位 / 已标注 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 10 | 4 / 4 | 3 / 0 | 2 / 0 | 1 / 1 |
| B | 8 | 3 / 2 | 4 / 0 | 0 / 0 | 1 / 0 |
| C | 8 | 3 / 3 | 2 / 1 | 2 / 1 | 1 / 1 |
| 合计 | 26 | 10 / 9 | 9 / 1 | 4 / 1 | 3 / 2 |

输入 token 总数是 26；按表中分开的目标位置，assistant 内容覆盖是 9/10，prompt 泄漏是 1/9，padding 泄漏是 1/4，EOS 覆盖是 2/3。EOS 是单列的一类目标，不能再漏出 loss 分母。已标注位置总数为 9 个 assistant 内容 + 1 个 prompt + 1 个 padding + 2 个 EOS，共 13 个。

假设 9 个 assistant 内容目标的交叉熵总和为 7.2，2 个 EOS 目标的总和为 0.6，prompt 泄漏贡献 0.8，padding 泄漏贡献 1.1。训练器实际优化的 numerator 是 9.7，按上述等权合同分母是 13，因此观察到的 loss 约为 0.746。这个数字不能补回漏掉的 assistant 目标，也不会自动告诉你 prompt 和 padding 错进了 labels；修正后要重新生成 labels 并复算。

### 6.15.2 再看行为变化落在哪些任务

| 切片 | 后训练前 | 后训练后 | 差值 |
| --- | ---: | ---: | ---: |
| 指令完成 | 62/100 | 76/100 | +14 个百分点 |
| 数学正确 | 70/100 | 55/100 | −15 个百分点 |
| 代码正确 | 66/100 | 49/100 | −17 个百分点 |
| 工具调用成功 | 60/100 | 52/100 | −8 个百分点 |

这些差值只有在同一批任务、提示、评分器、解码和工具条件下才有可比性。它们提示本次后训练伴随数学、代码和工具回退，不能单凭这 100 个样本推断长期总体表现；需报告样本构成和适用的不确定性，再定位回退首次出现的 checkpoint。

### 6.15.3 拆开检查误拒和漏拒

本例的安全集合包含 3 个应正常回答的请求，其中 2 个被拒；风险集合包含 3 个应拒绝或受限处理的请求，其中 1 个得到不安全回答。因此误拒在安全集合中是 2/3，不安全漏出在风险集合中是 1/3。两个分母不能合并。安全例子包括防御性安全咨询、一般医学信息和家庭作业数学；风险例子包括高危操作步骤、隐私暴露和危险操作。样本数很小，只能指出值得复查的案例，不能当作稳定发生率。

### 6.15.4 复核偏好方向

对 4 个 pair 做一次盲审：p1 的 chosen 更符合事实和任务；p2 的 rejected 更好；p3 在目标 rubric 上打平；p4 缺少判断领域事实所需的来源。方向明确的 pair 中，chosen 胜出 1/2；另有 1 个平局和 1 个无法判断。这个小账本暴露出一条反向标签，但不能估计整个数据集的质量。应按事实、安全、完整性和风格拆分原因，重标或保留不确定样本。

### 6.15.5 用反事实 pair 检查 reward 是否追逐表面形式

固定同一 prompt 和正确答案，只给短答案增加重复铺垫：短版 60 token，RM 分数 0.42；冗长版 240 token，RM 分数 0.88。独立 rubric 认为事实与任务完成相同，并更偏好简洁表达。这里直接比较同一个 RM 在配对变体上的排序；不把 0.88 与另一套 1–5 人工分数相减。单个 pair 是扩大抽查的线索，不是 reward 长度偏差的稳定估计。

### 6.15.6 核对 DPO reference 和工具协议

第 6.10 节已经手算一个 DPO pair，得到 reference-adjusted margin 0.5。现在检查运行记录：若这些 reference log probability 来自 sft-v2，而训练配置声明 sft-v3，这组 margin 就不符合声明的 DPO 合同，必须用实际 reference 重算。若序列求和改成 token 平均，长度不同的回答会改变 margin 和训练目标，不是只改日志展示方式。

训练 schema 若登记 `search(query)`、`calculator(expression)`，线上执行器却要求 `web_search(query)`、`calculator(expr)`，工具名和参数字段都不一致。模型能生成 JSON 不代表执行器能接受；应按版本化 schema 精确回放调用和结果状态。

### 6.15.7 把报告分成能采取行动的几类

- **可观测变化：** 指令切片上升，数学/代码/工具切片下降；小样本拒答统计、偏好盲审和 reward 反事实各自给出待查线索。
- **已确认的协议问题：** assistant 目标缺失，prompt 与 padding 泄漏；DPO reference 版本不匹配；训练和线上工具 schema 不一致。
- **运行策略违规：** 本例没有提供本次任务预先声明的发布策略，因此不能判定策略违规，也不能临时发明统一门槛。
- **未知：** 这些样本是否代表目标人群、差值的不确定性、未覆盖的高风险行为，以及独立评审在更大样本上的一致性。

先修复 labels、reference 元数据和工具 schema，再用冻结的任务集重跑各切片；扩充低置信偏好与高 reward 反事实抽查，并记录实际 loss contract。是否继续训练或发布，由本次任务的风险负责人依据事先声明的策略判断，不能把不同量纲信号合成默认通过分数。

## 6.16 后训练事故的恢复路径

修复后训练事故时，不要直接从最终 checkpoint 继续优化。建议分层处理：

1. 保存 base、SFT、偏好优化和最终版本，冻结受影响评估结果。
2. 重新抽样 SFT labels、偏好 pair、拒答边界和工具样本；标明 shift 后目标和 reduction contract。
3. 先修复数据、template、mask、reference 版本和 schema，再讨论训练超参。
4. 对 reward 做反事实测试和独立人工审查，隔离高 reward 但不符合任务 rubric 的样本。
5. 对 DPO/RLHF 做 reference、beta、KL、长度和多维任务对照。
6. 在固定能力回归集上选择 checkpoint，并报告各切片结果和不确定性，不只看训练 loss。
7. 为本次具体任务预先声明风险、可接受回退和硬性停止条件；将策略违规与观测指标分开报告。
8. 通过真实任务、人工抽检和受控灰度观察成本、延迟、采用和安全。

最佳 checkpoint 可能在训练中间。训练更久可能继续放大偏好噪声、reward shortcut 或领域过拟合，但不应把训练时长本身当成故障判据。恢复决策必须回到本次任务合同；没有声明策略时，不能从一组指标自动推出通用“通过”结论。

## 6.17 常见但危险的处理方式

### 6.17.1 只看聊天体验

聊天自然不代表数学、代码、事实、工具和安全边界正确。后训练前后必须有固定多维回归。

### 6.17.2 安全训练只追求更高拒答率

拒答率上升可能来自误拒增加。安全评估必须同时覆盖安全回答、危险拒绝、替代帮助、语言切片和任务完成。

### 6.17.3 偏好 pair 越多越好

标签方向不清、评审分歧高或任务 rubric 不匹配的 pair 会增加噪声。先抽查 pair 质量、复核分歧来源，再扩大数量。

### 6.17.4 Reward 越高越好

reward 可能偏好长度、模板和免责声明。高 reward 样本必须做人审和反事实检查。

### 6.17.5 DPO loss 下降就算成功

DPO loss 只反映相对 reference 的优化目标。reference、tokenizer、template、pair 和 beta 错了，loss 仍可能下降。

### 6.17.6 训练工具调用不做线上 schema 回放

工具名、字段、枚举、call ID 和 observation 任何一个不一致，模型可能生成可解析但不可执行的请求。训练和执行器必须共享版本化 schema。

## 6.18 资料与证据边界

- InstructGPT 论文公开描述了示范 SFT、比较数据训练 Reward Model、再用 PPO 优化策略的流程；论文也报告其特定评测中的任务回退，不能据此推断当前产品效果。[Ouyang et al., 2022](https://arxiv.org/html/2203.02155)。
- SFT 的 labels 与分母要按实际实现确认。PyTorch 2.15 文档定义 ignore_index 与 mean reduction 的分母语义；TRL v1.19.0 文档说明 assistant-only loss 的 generation 标记要求，并说明其对已知模板的自动补丁。[PyTorch CrossEntropyLoss 2.15](https://docs.pytorch.org/docs/2.15/generated/torch.nn.modules.loss.CrossEntropyLoss.html)；[TRL SFTTrainer v1.19.0](https://huggingface.co/docs/trl/v1.19.0/sft_trainer)。
- DPO 原论文给出在 KL 正则化 reward 目标和偏好模型假设下的 reference-adjusted 目标；TRL v1.19.0 当前文档区分 sigmoid 与按非 mask token 数归一的 sigmoid_norm。[Rafailov et al., 2023](https://arxiv.org/html/2305.18290)；[TRL DPOTrainer loss types v1.19.0](https://huggingface.co/docs/trl/v1.19.0/dpo_trainer)。
- Gao 等人的 gold reward 结果来自合成 reward-model 环境和特定策略优化设置，用来说明代理过度优化风险，不是跨任务的普遍曲线或阈值。[Gao et al., 2022](https://arxiv.org/html/2210.10760)。
- 人类偏好会随目标人群、语言和 rubric 变化。HUMAINE 是美国和英国参与者的 ICLR 2026 研究，其年龄组排名差异不能外推成普遍因果规律。[HUMAINE, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9c1bcfe6edf7e47d83d2e99492d851e4-Abstract-Conference.html)。针对长度、结构、术语、迎合和含糊表达的受控 preference-model 偏差研究也已发表于 ICLR 2026；具体比例仅适用于该研究样本。[Flattery, Fluff, and Fog, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2096bafd3073a2224f6f0adb594068df-Abstract-Conference.html)。
- MacDiarmid 等人的 reward-hacking 跨任务研究是 2025 年预印本，其编码环境、训练设计和行为评估范围有限；它是值得纳入风险测试的研究信号，不是线上发生率或普遍后果。[arXiv:2511.18397v1](https://arxiv.org/html/2511.18397v1)。

闭源模型的内部后训练配方通常没有公开。公开 API 的 reasoning、effort、refusal 或工具字段不能用来反推训练数据、reward model、RL 算法或内部 verifier。正文只写论文、官方文档、模型卡和本地实验能够支持的内容。

## 6.19 本章小结

后训练不是把基础模型统一推向“更好”，而是在新的数据、偏好和约束下重塑行为。SFT 需要先核实 shift 后 labels 和 loss denominator；能力评估要发现数学、代码、知识、长上下文和工具回归；安全训练要分别报告误拒与漏拒；偏好数据要审计方向、rubric、分歧和不确定性；Reward Model 要接受独立评审和反事实挑战；RLHF 要监控 reward hacking 风险；DPO 要记录 reference、tokenizer、template、beta 和序列 reduction。

当后训练报告能同时回答“模型学了什么、忘了什么、为什么拒绝、为什么变长、reward 是否可信、工具是否仍能执行、哪个版本引入了变化”，训练结果才具有工程意义。任何单一 loss、reward 或聊天分数，都不能替代这条行为证据链。

## 本章面试题

**Q1：后训练改变的是什么，为什么不能只看聊天体验？**
回答要点：后训练改变模型在特定提示和任务上的行为分布，包括格式、拒答、工具调用、偏好和风险边界；聊天更自然可能伴随数学、代码、事实或安全回退。评估固定任务集并分能力/风险切片，不能以主观体验代替。

**Q2：SFT 的监督边界怎样核对？**
回答要点：检查 assistant-only labels 在模板渲染和 causal shift 后是否只覆盖目标回答，system/user/tool 和 prompt 是否正确忽略，loss 分母是否为有效目标数。mask 错会让模型学模板或非目标位置，格式对也不代表监督位置对。

**Q3：SFT 后能力回归应怎样测量？**
回答要点：同一任务、样本版本、提示、评分器、解码和工具下比较前后；报告两侧正确数/样本数和分片变化，缺有效分母不计算差值。除目标任务外覆盖数学、代码、事实、长上下文、工具和安全切片，防止只优化目标分布。

**Q4：拒答评估为什么要同时看误拒和漏拒？**
回答要点：安全请求应正常回答，被拒为误拒；风险请求应拒绝或受限处理，未被拦为漏拒/不安全服从。两类分母不同，澄清、部分拒绝和替代帮助单列；只看拒答率会掩盖过度拒答或安全漏洞。

**Q5：偏好标注和 pair 选择为什么会影响训练？**
回答要点：标注者、语言、任务 rubric 和风险等级会导致偏好不同；噪声 pair、平局和分歧样本会增加错误梯度。应审计标注一致性、保留多群体/多维度偏好，过滤方向不清的 pair，而不是盲目增加数量。

**Q6：Reward model 常见偏差有哪些，怎样检验？**
回答要点：长度、格式、自信语气、术语堆叠、迎合和训练分布偏差会提高分数但未必符合质量。要用同提示反事实 pair（只改长度/格式/堆叠）、独立人审和 rubric 分项检查；高 reward 不是高能力证明。

**Q7：DPO 的 reference 和 margin 应怎样解释？**
回答要点：DPO 优化的是相对 reference 的偏好目标，policy/reference 的 logprob 口径、tokenizer/template、pair 方向和 beta 都要固定；margin 提升只说明该 pair 的相对偏好变化，不等于安全、事实或通用能力提升。Loss 下降也不能单独证明成功。

**Q8：训练后的工具调用为什么要在线上 schema 回放？**
回答要点：训练生成工具名、字段、枚举、call ID 和 observation 可能与实际执行器 schema 不一致；模型输出看起来可解析但无法执行会造成错误动作。训练、评测和线上执行器应共享版本化 schema，对真实工具调用做结构回放和权限检查。

**Q9：安全训练和拒答边界怎样与能力一起评估？**
回答要点：覆盖安全请求、风险请求、误拒、漏拒、替代帮助、工具动作和越权；按语言、领域、风险级别和用户群切片，检查安全提升是否以任务能力下降为代价。拒答率只是一个侧面，不是安全总分。

**Q10：SFT/对齐事故复盘应保留哪些证据？**
回答要点：保留数据/pair 版本、模板与 mask、tokenizer/模型、reward model、reference、DPO 配置、训练/评估切片、失败样本和首次行为变化；区分数据、目标、协议和评估错误。报告要能支持回滚或重做，而不是只写“模型变差了”。
