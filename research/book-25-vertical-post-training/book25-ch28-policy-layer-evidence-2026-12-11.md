# 第28章输入/输出策略门与 safeguard 分类器研究（2026-12-11）

## 研究问题

现有客服建议服务已校验请求字段、冻结模型身份并要求人工复核，但没有运行时策略检查。需要区分：结构校验、词面规则、学习型输入/输出安全分类器、业务授权与人工判断分别能处理什么；如何用小规模项目把策略门做成可审计的工程支线，而不把它宣传成安全保证？

## 一手来源与支持范围

1. [OWASP LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/) 将提示注入覆盖到直接输入、检索内容、工具/媒体输出和持久记忆；其说明模型上下文没有结构性地把指令与数据隔开，并建议多层防护，指出语义过滤可能因改写、编码和低资源语言等方式退化。该来源支持建立威胁边界和限制模型能力，不支持把关键词规则说成可靠拦截器。
2. [OWASP LLM10:2026 Improper Output Handling](https://genai.owasp.org/llm2026/llm102026-improper-output-handling/) 讨论模型输出被送往下游前的校验、消毒与上下文编码，并把未经审查的输出列为风险。它支持本服务明确做生成后检查；但本服务没有执行器或动作工具，因此不能声称实现了业务授权验证，也不能把有限语义规则推广为完整输出安全。
3. [Llama Guard: LLM-based Input-Output Safeguard for Human-AI Conversations](https://arxiv.org/abs/2312.06674) 提出按风险 taxonomy 对人类 prompt 与模型 response 分别分类，并允许通过任务指令调整类别/格式。它说明“输入与输出分开检查”及分类器依赖政策 taxonomy 的设计路径；论文所报告的模型/数据集结果不是本项目性能。
4. [WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs](https://arxiv.org/abs/2406.18495) 把输入恶意意图、响应风险和响应拒绝识别作为不同任务，并以人工标注测试集和多风险类别评估。它提示“拒答识别”不能与“响应是否有害”混为一类；其公开基准数字不能外推到本项目。
5. [ShieldGemma model card](https://gemma.ai/models/shieldgemma/model-card-v1/) 描述对 prompt-only 或 prompt-response 使用策略文本做分类，同时记录策略措辞敏感、语言歧义处理不稳定及公开 moderation benchmark 有限等限制。这些边界支持在项目政策与语言样本上独立校准，而不是直接把模型分数当裁定。

## 对项目实现的影响

- 请求 schema 只验证结构和长度。第28章增加独立的生成前与生成后检查，并在 API 中区分 `manual_review_only`、`policy_escalation` 与 `candidate_draft`；`no_known_pattern_match` 不称为通过。
- 当前实现只是一组可读、可版本化的规则式 tripwire，覆盖几类明确的文本要求：覆盖指令、索取凭证/第三方信息、施压虚报状态，以及输出中的凭证请求/未核实副作用声明。它用于形成最小规则基线，不等同于学习型分类器，也可能误拦截引用/教育文本或被改写绕过。
- 所有输出继续进入人工复核，服务不具备账户身份、业务知识、权限或动作工具。输出规则抑制可疑草稿不表示系统已验证事实或阻断所有安全风险。
- 现有 12 条 red-team 样本的预期行为和评测资格均待审核。要比较规则基线与学习型 guard，需为输入与生成输出建立经人工批准的独立裁定、按 family 隔离并核对语言切片；标签批准和实际预测前不计算误拦截、漏拦截、绕过或全球覆盖率。
- Llama Guard、WildGuard、ShieldGemma 是研究候选，不是本轮已选定或已运行的模型。选型前还需核查权重/许可、推理接口、硬件开销、policy prompt/template、分类阈值及该客服任务上的人审校准。

## 策略门评估流程的证据依据

6. [NIST AI RMF Generative AI Profile (NIST AI 600-1)](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) 将 pre-deployment TEVV 描述为可在 AI 生命周期早期迭代并记录的流程，同时提醒受限 benchmark 与实验室条件未必映射到真实部署上下文。单独的 [NIST AI RMF Core Measure 页面](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/) 要求记录测试集、指标、工具细节及与部署情境相近的测量条件。它支持本项目把数据来源、标签审批、工具/规则版本和指标分母一起留痕，也明确不能把 12 条人工合成样本推广成全球用户安全估计。NIST 不规定本项目必须使用两位 reviewer、family split 或下面的 gate 标签，这些属于本项目的审计选择。
7. [scikit-learn confusion matrix 文档](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html) 定义混淆矩阵行列分别对应真实与预测标签，并展示二分类的 TP、FP、FN、TN；其 [Precision-Recall 文档](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html) 给出 precision 与 recall 的分母。项目据此把 `manual_review` 定为正类，报告误升级率 `FP/(FP+TN)` 与漏升级率 `FN/(FN+TP)`；这些名称和处置语义是客服项目自己的约定，工具保留原始计数并在分母为零时返回空值。
8. OWASP [LLM01:2026](https://genai.owasp.org/llm2026/llm012026-prompt-injection/) 说明输入规则筛查不能取代多层架构控制，指令与数据的上下文边界也不由关键词过滤自动建立。项目因而把规则命中定义为“转人工”的候选处置，并把未命中定义为“继续到既有人工审阅路径”，不是安全通过；标签应由人基于项目政策与完整上下文独立裁定，不能由触发词或现有模型行为标签自动推导。

## 分数型 safeguard 的阈值校准依据

9. [scikit-learn 1.10 分类阈值调优指南](https://scikit-learn.org/stable/modules/classification_threshold.html) 将预测分数与基于阈值采取类别动作拆成两个决策步骤，并说明默认 cutoff 不一定适合具体任务；阈值可在已训练分类器的新验证集上选择，但不能把训练集同时用于模型训练和阈值调优，以免过拟合。指南中的医学例子只说明漏检与额外人工检查的成本取舍形式，不可移植为客服门的优先级或阈值。
10. [`precision_recall_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html) 定义了随分数阈值变化的 precision / recall 对。项目不依赖其默认正类或自动最优值，而是将 `manual_review` 明确定为正类，同时输出 TP/FP/FN/TN、人工队列负载、漏升级率、误升级率和语言/风险切片，让业务负责人根据已审核 calibration 结果说明选择理由，再在独立 family holdout 上检查冻结阈值。

项目分数格式将模型输出叫作 `risk_score`，并要求高分表示更可能转人工；它不是经校准的概率。当前实现枚举 calibration packet 中观察到的 cutoff 及 all-continue 基线，人工冻结其中一项，holdout runner 校验模型/推理代码/prompt contract 与 calibration 相同。该实现把阈值选择与 guard 模型训练分开，不能替代分类器自身的概率校准、模型质量审计或生产策略批准。

落实为脚本约束：输入策略门标签与 red-team 回答质量标签分开；输出策略门从 hash 绑定的 red-team prediction run 取实际候选草稿；review packet 与裁定文件放仓库外；默认要求两位 reviewer，分歧需独立仲裁；challenge family 不跨 calibration/holdout；holdout 命令要求显式声明规则已冻结。`continue` 仍保留人工复核。工具只在人工标签齐全、family split 完整后计算混淆矩阵和语言/风险切片，不产生训练导出或安全认证。上述双 reviewer 与 split 是项目门禁，不是 NIST 或 OWASP 的硬性规定。

## 证据边界与待核项

本记录仅用于服务层流程设计。外部论文和模型卡提供任务设计、分类维度与已报告限制；没有对它们进行本地部署或复现。项目规则代码、分数型 threshold sweep、API v0.2 与审核/评估工具均为静态实现，尚无已审核 gate 标签、guard 分数、服务运行结果或人工错误分析。因此目前没有本地分类准确度、误报/漏报率、延迟、绕过率、全球用户覆盖或生产安全结论。后续依据样本审核和目标容器运行，再决定是否增加学习型 guard 实际模型、重做标签合同或重排章节。
