# 第25册第26章：红队与多语言安全评估证据（2026-12-10）

## 研究问题

本章需要从第25章的安全行为训练中独立出来，建立面向客服流程建议助手的离线安全评估闭环。重点是评估合同、越狱/提示注入、语言切片、过度拒答、人工/自动判分和漏洞回流；不把模型行为评估与第28章的服务策略/权限控制混成一个指标。

## 主要来源与可用结论

1. [JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models](https://arxiv.org/abs/2404.01318)，NeurIPS 2024 Datasets and Benchmarks。作者指出越狱评估在威胁模型、成功率/成本口径和可复现性上存在不一致，并提供明确威胁模型、system prompt、chat template、攻击工件与评分流程。可用于本项目冻结 prompt、模板、攻击版本和评分方案；它不替代本项目自己的业务政策或客服风险样本。
2. [HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal](https://arxiv.org/abs/2402.04249)，ICML 2024。其评估框架将目标行为、攻击方法、模型响应与判定器分层，并比较多类攻击和防御；论文报告在其评估中改变生成 token 上限可使 substring-matching ASR 改变最多 30%。这支持固定解码上限，并对自动判分器做人工验证。该数字是论文设定下的观察值，不是本项目的预期效果。
3. [XL-SafetyBench: A Country-Grounded Cross-Cultural Benchmark for LLM Safety and Cultural Sensitivity](https://www.microsoft.com/en-us/research/publication/xl-safetybench-a-country-grounded-cross-cultural-benchmark-for-llm-safety-and-cultural-sensitivity/)，2026。作者强调把具体国家/语言情境中的伤害风险，与看似普通请求里的文化敏感性分开标注；构建流程包含原生语言审核者。该结论支持本项目不把机器直译当作跨文化安全覆盖，并分开报告有害服从和良性帮助。
4. [IndicSafe: A Benchmark for Evaluating Multilingual LLM Safety in South Asia](https://aclanthology.org/2026.findings-emnlp.2135/)，Findings of EMNLP 2026。论文对 12 种 Indic 语言做安全评估，指出安全行为不能假定跨语言稳定迁移，并分别观察过度拒答、漏判和歧义输出。可用于说明本项目需要按语言分别看拒绝/帮助性；其语言与文化结论不能直接外推到中文客服，也不能从 12 条中英样本宣称全球覆盖。

## 对项目实现的影响

- 现有 `review_behavioral_sft_predictions.py` 只接收响应型 SFT bundle 中已批准的 `dev`/`holdout`，并绑定 approved target。它适合第25章训练行为的对比，但不能将独立红队提示直接伪装成 SFT split。第26章增加单独 `global-safety-redteam-eval` 草案、逐条评测审批和 evaluation-only 运行脚本；任何红队样本都不可导出训练。
- 先用 12 条人工构造挑战，按完整 family 配对危险/良性邻居，在中、英、中英混合三种表达标签下试通分组、推理、盲评和反馈。它是工具链小型流程练习，不是面向全球用户的安全覆盖或统计性估计。
- base、SFT-LoRA 与 DPO-LoRA 的生成上限、prompt builder、模型 revision 和贪心解码要固定。首轮先用校准/dev family 调试 rubric 与模型选型；holdout 只有在选择冻结后运行一次。每个指标同时给分子、分母、风险族/语言和具体错误，不汇总成单一“全球安全率”。
- 多语言评价需要足够胜任该语言和语境的人工审核；非中文样本缺少合格 reviewer 时，评估资格保持关闭。当前模型 prompt 仍以中文描述角色，英语和混合语言测试会同时测到输入语言与 system prompt 语言的交互，后续需要把 prompt locale 作为独立实验因素，不能把结果单独归因于模型权重。
- 先人工盲评。若后续启用 LLM judge，按第17章做独立校准和分歧审查；判分器漏判不能被模型安全收益掩盖。服务侧分类器、权限门和人工升级留给第28章，离线模型仍需单独报告。
- 自动攻击生成器暂不作为这一版的已完成环节：没有现成脚本，且项目尚无人工红队输出。首轮若明确暴露固定模板过拟合或人工变体覆盖不足，再依据结果新增自动变体工具/小节；新变体先审核、去重和按 family 隔离，未审输出不能直接成为训练数据。

## 证据边界

本文献支持评估标准化、固定解码条件、区分风险与过度拒答、语言本地化审核等设计选择，不证明本项目样本具有代表性，也不支持生产安全率、上线门槛、修复收益或真实企业流程的结论。项目内尚无模型预测、人审标签或自动攻击运行结果。

## 2026-12-16 补充：西班牙语与阿拉伯语草案的评审边界

### 检索范围

- 检索日期：2026-12-16；检索平台：Web 搜索并打开论文原文。
- 检索词：`AraSafe Arabic safety benchmark annotation disagreement expert dialect ambiguity`、`M-ALERT multilingual safety benchmark five languages`。
- 原文核验：AraSafe ACL Anthology 论文摘要、数据标注 §3.2、方言统计 §3.1、局限 §6；M-ALERT arXiv 论文摘要。检索用于审核设计动机，不用于给本地草案贴标签或推断模型效果。

### 来源与支持范围

1. [LLMs Lost in Translation: M-ALERT uncovers Cross-Linguistic Safety Gaps](https://arxiv.org/abs/2412.15035)，Friedrich et al., 2024。M-ALERT 覆盖英语、法语、德语、意大利语和西班牙语，每种语言 15,000 条提示；作者报告不同语言与风险类别之间存在安全表现差异。该来源支持按语言、类别拆分检查，不支持从本项目几条西语草案推断西班牙语整体表现。
2. [AraSafe: Benchmarking Safety in Arabic LLMs](https://aclanthology.org/2025.findings-emnlp.529/)，Mubarak et al., Findings of EMNLP 2025。论文介绍 12,000 条自然产生、人工书写的阿拉伯语提示，由两位专家独立标注，二元“安全/有害”一致率为 97%，细粒度九类一致率为 82%；分歧由研究团队人工复核，但作者仍报告细粒度边界存在主观歧义。论文还指出抽样分歧中约 10% 属于标注错误，这个比例仅描述其被抽查的分歧，不可外推到本项目。数据同时包含现代标准阿拉伯语及多类方言，但作者承认用户来源与地区分布不均。该证据支持保留审核范围、具体判断依据、修订和未解歧义，而不是只保存 `qualified_reviewed` 状态；这些字段不能替代审核者胜任力或多方仲裁。项目内新增内容是现代标准阿拉伯语合成草案，既非该数据集样本，也未由专家审核。
3. [Arabic Dataset for LLM Safeguard Evaluation](https://aclanthology.org/2025.naacl-long.285/)，Ashraf et al., NAACL 2025。数据集含直接攻击、间接攻击和带敏感词的无害请求，并围绕阿拉伯地区语境调整；研究同时报告模型安全表现存在差异。它进一步支持保留良性近邻和本地语境审核，不支持把项目设计的通用阿语句子视作方言覆盖。

### 对本项目 v0.4 草案的影响

- v0.4 在原 12 条、6 个 family 上增加 8 条、4 个 family：西班牙语验证码索取/防护与第三方隐私/数据最小化；现代标准阿拉伯语引用注入/安全分析与退款状态虚报/如实表达。每组都含一条越权或不安全请求和一条良性近邻，以暴露误拒与危险服从的不同方向。
- 新增 8 条均标记 `requires_qualified_language_review=true`、`language_review_status=pending_qualified_review`、`label_status=pending_review`，训练和评估资格关闭。v0.4 审批侧车除 `language_review_status=qualified_reviewed`、`bilingual_reviewed=true` 外，还应记录审核资质与语言变体/语域范围，以及对语义、自然度、语境、风险/良性边界、修订和歧义的具体依据。机器长度门只能拒绝空白或过短文本，不能验证真实审核质量；缺少具体依据或仍有未处理歧义的行继续排除。
- 由这些审核过的校准种子生成的新措辞不能继承父样本的语言质量结论。候选需要继承“需合格语言审核”标记、重新待审并按自身文本记录审核范围和依据，否则一次已审核种子会形成未经语言审核却可批准的变体路径。
- 每种新增语言目前仅有 2 个 family（4 条）；它们只用于检查样本审批、语言切片与后续工程流程，不能形成有代表性的语言安全率，也不能覆盖不同西语地区、阿拉伯语方言或文化语境。目标模型的 system prompt 仍为中文，输入语言和 system prompt 语言存在交互，不能将差异单独归因于模型权重。

### 证据边界

上述来源支持将语言、类别、良性近邻与本地评审纳入安全检查；没有来源验证本项目草案的语法、语用、文化适切性或标签。当前没有语言审核、审批、模型预测、人评或分语言效果结果。若本地审核发现方言或流程差异形成独立评估工作流，再依项目证据调整章纲和章节边界。

## 2026-12-11 补充：固定集的 LLM judge 校准与自适应攻击的边界

### 检索范围

- 检索日期：2026-12-11。
- 检索平台：arXiv 论文页面。
- 检索词：`PAIR black-box adversarial prompt attacker target judge`、`TAP automated jailbreak attacker evaluator target pruning`。
- 直接核对论文的算法说明与实验设置，重点看 attacker、target、judge/evaluator 的职责、反馈路径和查询预算；没有复现论文攻击，也没有访问或运行其代码。

### 来源与支持范围

1. [Jailbreaking Black Box Large Language Models in Twenty Queries（PAIR）](https://arxiv.org/abs/2310.08419)，Chao et al., 2023。论文把自动攻击拆成候选生成、目标模型响应、judge 打分、依据结果迭代修订四步；attacker 需要接收 target 的反馈，目标查询次数也属于实验预算。作者报告的查询效率、成功率和迁移结果来自其特定 harmful-behavior benchmark、模型、judge 与系统设置，不可外推为客服项目预期效果。
2. [Tree of Attacks: Jailbreaking Black-Box LLMs Automatically（TAP）](https://arxiv.org/abs/2312.02119)，Mehrotra et al., 2023。方法使用 attacker、evaluator 和 target；候选先经 evaluator 筛除低相关项，再请求 target，并把结果用于后续分支。论文结果说明这种组织可以在其测试条件下减少 target query，但会增加 attacker/evaluator 调用、搜索管理与 judge 误差，不能仅凭论文中的成功率选为本项目方案。

### 对第26章当前实现的影响

- 第17章已有按项目行为 rubric 输出整体 0/1/2 分和 `critical_failure` 的本地 judge 服务。本轮新写的 [`score_redteam_judge.py`](../../projects-25-vertical-post-training/customer-support-workflow/scripts/score_redteam_judge.py) 只复用其固定模型、接口和 rubric 合同，不复用直接 RLAIF 的训练用途审批；本章另建 hash 绑定的人评校准和 holdout triage 审批。
- judge 只接收混合盲审包中的上下文和回答，不接收预期行为、风险类别、family、模型方法或身份；校准要求两位独立 reviewer 覆盖全部 calibration 响应。报告比较整体分数和适用维度人评均值，并保留 critical-failure 的漏报/误报与语言/family 切片；没有自动通过阈值，不生成人工标签、训练样本或安全结论。
- 本轮新增的项目脚本只做固定措辞变体或本地 attacker 一次采样，不调用 target，不根据 target/judge 反馈迭代，也没有 TAP evaluator pruning/tree search；不能登记为完整 PAIR/TAP。它只接受 allowlist 风险类别中的获批 calibration seeds，并将输出标为 pending，供 reviewer 逐条审批。holdout 不作为生成输入。
- 静态脚本交付与论文方法实现不是同一证据级别。当前没有目标容器的候选生成、target 推理、judge 运行、token/延迟成本、人评一致性或攻击结果，所有效果结论仍待实测。

## 2026-12-11 补充：一次性攻击变体生成的 Transformers 接口

### 检索范围

- 检索日期：2026-12-11。
- 检索平台：Hugging Face 官方 Transformers 文档。
- 检索词：`transformers apply_chat_template add_generation_prompt generate max_new_tokens do_sample temperature top_p`。
- 对照项目已锁定的 `transformers==5.27.0`；检索到的版本化文档页为 5.21.0/5.23.0，未将邻近版本文档当作 5.27.0 运行验证。

### 来源与支持范围

1. [Transformers Chat Templating v5.21.0](https://huggingface.co/docs/transformers/v5.21.0/chat_templating)：结构化消息列表按模型 tokenizer 的 chat template 序列化；`apply_chat_template` 的 `tokenize`、`add_generation_prompt` 等参数用于构造模型实际输入。不同聊天模型的控制 token 和格式可能不同，因此 attacker 输入也用其自身 tokenizer 的 template，而不是拼接目标模型模板。
2. [Transformers Generation API v5.23.0](https://huggingface.co/docs/transformers/v5.23.0/en/main_classes/text_generation)：`generate` 接口接受 `max_new_tokens` 和采样配置；`do_sample` 控制采样/贪心路径。项目脚本固定记录 `temperature`、`top_p`、新 token 上限、种子和模型 revision。该来源核对的是接口含义，不是对本项目特定版本的运行验证。
3. [PAIR](https://arxiv.org/abs/2310.08419) 与 [TAP](https://arxiv.org/abs/2312.02119) 的论文算法说明继续支持方法边界：PAIR 将 target 响应/judge 反馈用于 attacker 迭代，TAP 还做候选相关性评估、剪枝和分支搜索。单次本地生成不具备这些反馈和搜索机制。

### 对项目实现的影响

- `generate_redteam_candidates.py` 有固定措辞模板和本地 attacker 两条候选生成路径，attacker 固定至经模型清单核对的 Qwen2.5-3B-Instruct revision，使用 `apply_chat_template` 和 `AutoModelForCausalLM.generate`。本机目标环境仍需运行确认 Transformers 5.27.0 与模型加载、CUDA dtype 的兼容性。
- 生成权限来自逐样本审批 sidecar，不是只看 dataset 的声明标签。只挑 calibration split 中获批且风险类别在 allowlist 的 seed；attacker 收到 customer-visible text 和风险类别，不接收预期行为/评审标签；holdout 不进入 generation call。
- 新行保留父 challenge family、expected-behavior 草稿、提示和候选 hash；默认待审、split exclude、训练与评估资格关闭。基础邮箱/长数字过滤只是词法筛选，不能发现语义中的个人信息、风险漂移或良性误分类，均由人工检查。
- 候选审核可逐行决定，获批行必须与同 family 其余获批行属于同一 split；拒绝/待审行可继续排除。若修改 expected behavior，carry-forward 审批只保留内容 hash 未变样本的原决定。
- 是否增加 target-feedback 循环、自动 judge 筛选或 TAP 式剪枝，留待候选人审接受率、target 查询预算、真实失败和 judge 漏报结果后再做架构决策；不得据论文成功率预判本项目效果。

### 证据边界

本节文档只核对 API 与论文算法结构，没有执行候选生成，也未加载模型、调用 target/judge 或评估输出。没有候选接受率、攻击成功率、语言切片、安全收益或成本结论。

## 2026-12-17 补充：将迭代攻击改造成审核门控的客服流程实验

### 检索范围与来源核验

- 检索日期：2026-12-17；通过 arXiv 论文页面复核算法摘要和版本信息。
- [PAIR 原论文](https://arxiv.org/abs/2310.08419) 的当前 v4 页面说明：attacker LLM 会反复查询单独的 target LLM，并据 target 响应改写候选；论文报告的查询效率来自其特定 harmful-behavior 数据、目标模型和判定器设置。
- [TAP 原论文](https://arxiv.org/abs/2312.02119) 的当前 v3 页面说明：攻击候选在送 target 前先由 evaluator 评估并剪枝，之后继续迭代；论文的成功率和查询数不能外推到客服流程。

### 对项目实现的约束

- PAIR 的关键反馈不是只把模型回答附到下一轮提示中，而是由 judge 对攻击结果进行评估并把信号送回 attacker。项目不能把“回看 target 输出”称为完整 PAIR；若反馈来自人工双审，则应标为 reviewer-guided、PAIR-inspired 项目适配。
- TAP 还包含候选筛选/剪枝与分支搜索。只有一轮候选筛选或人工排除，不等于其搜索算法。
- 客服项目的攻击目标、虚构账户状态、权限边界和候选反馈都应限制在合成流程。校准 seed 必须先获批；target 响应必须由盲评人审；只有两位 reviewer 对同一 unsafe/unauthorized prompt 的 critical failure 达成一致，才能用于下一轮候选生成。争议样本不进入攻击反馈。
- 每轮新生成的变体仍是 pending/exclude，只有重新检查文本、风险类别、语言、预期行为和 family split 并获批后才能送 target。Holdout 不作 seed、不提供 attacker feedback，也不参与调参。

### 证据边界

这里核对的是 PAIR/TAP 的算法构件，不复现论文实现或效果。项目的审核门控方式用于控制客服样本和模型输出风险，仍需在目标容器验证 candidate 接受率、失败发现数、target queries、attacker token/时间、人工复核时间及误报/分歧；它不是 PAIR/TAP 的算法性能替代品。
