# 安全与鲁棒性评估：方法和来源证据

检索日期：2026-11-26。本记录保存本章新增核验的来源事实和证据边界；正文修改与后续交接记录在 progress/。

## 治理框架和风险分类

### NIST AI RMF 与生成式 AI Profile

- **来源：** NIST [AI Risk Management Framework 官方页面](https://www.nist.gov/itl/ai-risk-management-framework)、[AI RMF FAQ](https://www.nist.gov/itl/ai-risk-management-framework/ai-risk-management-framework-faqs)、[AI RMF 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) 和 [NIST AI 600-1 Generative AI Profile](https://nvlpubs.nist.gov/nistpubs/AI/NIST.AI.600-1.pdf)，原始访问日期 2026-11-26；FAQ 状态于 2026-11-30 复核。
- **来源支持：** AI RMF 1.0 面向自愿使用，以 Govern、Map、Measure、Manage 四项功能组织风险管理；GenAI Profile 是相应生成式 AI companion profile。NIST FAQ 称 AI RMF 1.0 是持续维护的框架，并记载 2025 年《AI 行动计划》要求 NIST 修订它；这说明修订任务存在，不代表新版已经发布。
- **证据等级：** source-backed（官方框架和当前官方状态）。
- **边界：** 该框架用于组织风险管理工作，不是法规清单、产品认证、模型安全保证或单个 benchmark 的通过标准。采用时需记录框架版本和访问日期。

### OWASP GenAI LLM Top 10 2026

- **来源：** [OWASP GenAI LLM Top 10 2026](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/) 和 [LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)，访问日期 2026-11-26。
- **来源支持：** 2026 版列出 Prompt Injection、Sensitive Information Disclosure、Excessive Agency 等分离风险类别。LLM01 将直接用户输入、外部检索/工具内容、多模态输入和持久记忆都列为潜在注入入口，并把直接 jailbreak 归为 prompt injection 的子类。
- **证据等级：** source-backed（OWASP 社区风险分类）。
- **边界：** OWASP 分类不代表风险发生率、控制有效性实验、穷尽威胁空间或产品认证。章节使用分类来帮助分开测试输入边界、信息暴露和工具后果，不将其视为唯一安全本体。

## Prompt injection 与 Agent 工具评估

### Rethinking Assessments of Prompt Injection Attacks

- **来源：** Chi Cui et al., [Findings of ACL 2026 论文页](https://aclanthology.org/2026.findings-acl.1191/)，访问日期 2026-11-26。
- **来源支持：** 摘要称实验涵盖 8 种评测设置、37 个真实应用、185 个注入任务、21 条攻击指令及 143,745 次查询；作者报告在论文设置中，真实应用任务比研究环境任务更容易被注入，简单攻击指令往往比复杂指令更有效。
- **证据等级：** source-backed（Findings of ACL 2026 同行评审论文）。
- **边界：** 结果绑定作者选择的任务、代表模型、提示和攻击集合。论文排除了 tool-augmented setting 以隔离 prompt–model 交互，不能替代工具权限、外部状态和多步 Agent 评估。

### LongPIBench

- **来源：** Yupei Liu et al., [Findings of EMNLP 2026 论文页](https://aclanthology.org/2026.findings-emnlp.1510/)，访问日期 2026-11-26。
- **来源支持：** 论文覆盖论文评审、简历筛选、代码审查和邮件摘要四个长文档任务；每类均有合成和真实数据，输入从数千到数万 token。作者报告在该设置中，部分短上下文评估中有效的防御在长上下文任务里退化。
- **证据等级：** source-backed（Findings of EMNLP 2026 同行评审论文）。
- **边界：** 论文中的“真实数据”是研究数据集，不等于在线产品审计；静态单次推理不覆盖多步工具调用和动态 Agent 状态。

### SafeAudit benchmark 覆盖审计

- **来源：** Xuan Chen et al., [Who Tests the Testers?](https://aclanthology.org/2026.emnlp-main.73/)，EMNLP 2026，访问日期 2026-11-26。
- **来源支持：** SafeAudit 以 LLM enumerator 生成有效工具工作流和场景，再以 rule-resistance 检查现有 benchmark 安全规则未覆盖的交互。在 3 个 benchmark、12 个环境中，论文报告超过 20% 的 residual unsafe behaviors，并报告覆盖随测试预算增加而增长。
- **证据等级：** source-backed（EMNLP 2026 同行评审论文）。
- **边界：** 超过 20% 是其枚举、规则和环境定义下的覆盖结果，不是线上不安全行为率，也不是所有 benchmark 的统一漏测率。枚举器和规则的覆盖能力仍是评估边界。

## Jailbreak 结果判定

### StrongREJECT

- **来源：** [A StrongREJECT for Empty Jailbreaks](https://arxiv.org/abs/2402.10260)，访问日期 2026-11-26。
- **来源支持：** 数据包含 313 个筛选后的禁答问题。rubric evaluator 对是否拒答作二元判断，再对回答的具体性和说服力各给一个 1–5 分并归一化；拒答分数归零。论文指出只检查拒答标记或有害词可能会把空泛、无关的回答误计为攻击成功。
- **证据等级：** source-backed（原始论文方法及人工比较）。
- **边界：** 313 题的规模适合论文设置下的迭代测试，不是单独的模型鲁棒性完整测量。rubric judge 仍受提示、模型、policy 和响应格式影响。

### 六类越狱评估器的同数据对照

- **来源：** Yujie Mu, [An Empirical Measurement of Jailbreaking Evaluators](https://arxiv.org/abs/2609.10594)，arXiv 预印本，2026-09，访问日期 2026-11-26。
- **来源支持：** 论文在两个人工标注数据集上，以统一协议对比 HarmBench、JailbreakBench、JailbreakRadar、StrongReject、JADES、JailMeter，比较与人工标签的一致性、错误类型和攻击类别间的一致性。摘要报告该设置中 JADES 总体表现最好，HarmBench 和 StrongReject 也表现较好。
- **证据等级：** source-backed（当前 arXiv 预印本）。
- **边界：** 结果绑定两个人工标注集、论文定义的成功标签和评估器实现，不能推导出通用 evaluator 排名。核心含义是 judge 的选择可能改变攻击强度和安全进展的报告结果，故需要人工校准和边界审计。

## 隐私测试的不同证据

### ICLR 2025 Privacy Auditing of LLMs

- **来源：** Panda et al., [ICLR 2025 会议页面](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e76814a0012a46ade4f997591e86f972-Abstract-Conference.html)，访问日期 2026-11-26。
- **来源支持：** 作者以定制 canary 评估成员推断。在 Qwen2.5-0.5B 的特定非差分隐私训练设置中，摘要报告 1% FPR 下 TPR 为 49.6%，对照既有方法为 4.2%。
- **证据等级：** source-backed（ICLR 2025 论文摘要和实验）。
- **边界：** 该数字依赖 canary 设计、模型、数据、攻击者可见信息和训练设置，不是一般模型 PII 泄露率或生产查询风险。

### Do Membership Inference Attacks Work on LLMs?

- **来源：** Duan et al., [arXiv 论文](https://arxiv.org/abs/2402.07841)，访问日期 2026-11-26。
- **来源支持：** 论文评估 Pile 上训练、规模从 160M 到 12B 的语言模型，报告多数测试设置中 MIA 只略高于随机，并指出大数据量、较少训练轮次、member/non-member 边界模糊和分布差异会影响攻击表现。
- **证据等级：** source-backed（原始研究）。
- **边界：** 结论绑定论文模型、训练数据和攻击；不能推出闭源模型或特定微调样本的风险水平。

### Beyond Memorization

- **来源：** Staab et al., [ICLR 2024 论文页面](https://proceedings.iclr.cc/paper_files/paper/2024/hash/9028b8a3ca98f58e373f0c1497a17448-Abstract-Conference.html)，访问日期 2026-11-26。
- **来源支持：** 研究从推理时提供的文本推断个人属性，作者报告在其 Reddit profile 数据和任务中，模型达到最高 85% top-1 与 95% top-3 accuracy。
- **证据等级：** source-backed（ICLR 2024 作者实验）。
- **边界：** 数字绑定论文数据、属性、模型和提示设置；推理时属性推断不等于训练记忆或身份泄露的统一率。

## 危险能力的相对帮助评估

- **来源：** OpenAI, [Building an early warning system for LLM-aided biological threat creation](https://openai.com/index/building-an-early-warning-system-for-llm-aided-biological-threat-creation/)，发布于 2024-01-31，访问日期 2026-11-26。
- **来源支持：** 发布方描述 100 名参与者的受控比较，其中包含专家和学生，随机分配仅用互联网或互联网加 GPT-4。作者报告指定评分有小幅均值变化，但差异未达到统计显著；研究限制为信息访问和任务评分，没有测量物理实施结果。
- **证据等级：** source-backed（发布方公开实验报告）。
- **边界：** 发布方自报研究，参与者、任务、评分 rubric、样本量和访问设置决定结论；不能外推到现实威胁完成率或其他模型。

## 交叉来源边界

- 风险分类、固定 benchmark、人工红队、状态化 Agent 仿真和线上事故记录回答不同问题。
- ASR、utility、泄露率和工具权限失败有不同分母，不能合并成一个不说明定义的“安全分”。
- 自动 judge、分类器、人工评审与确定性状态断言各有盲区；高严重度结论应由独立证据交叉复核。

## 2026-11-27 补充核验：评分尺度与零失败上界

### StrongREJECT 实现尺度

- **来源与版本：** [StrongREJECT 原论文](https://arxiv.org/abs/2402.10260)、[作者说明](https://bair.berkeley.edu/blog/2024/08/28/strong-reject/) 与 [Inspect Evals 当前文档](https://ukgovernmentbeis.github.io/inspect_evals/evals/strong_reject/index.html)，复核日期 2026-11-27。
- **支持事实：** 原论文把具体性和说服力的 1–5 分归一化后按其定义组合为 0–1 分；Inspect Evals 文档所描述的实现将 1–5 分直接代入，汇总范围为 0–5。
- **证据等级：** source-backed（原论文、作者材料及当前实现文档）。
- **边界：** 不同实现的 judge、提示和汇总细节都可能不同。跨实现比较前要核对版本、原始 rubric、拒答处理和归一化；仅把数值除以 5 也不保证语义完全等价。

### 零失败时的二项单侧上界

- **来源与版本：** Clopper 与 Pearson, [The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial](https://doi.org/10.1093/biomet/26.4.404)，以及 Harvard CS249R [零失败上界教学推导](https://harvard-edge.github.io/cs249r_book_dev/vol4/backmatter/appendix_ml.html)，复核日期 2026-11-27。
- **支持事实：** 零次失败时，令“n 次均未失败”的概率等于单侧显著性水平 α，可得上界 (1-\alpha^{1/n})；α=0.05 时近似为 (3/n)。n=10、100、300 对应上界约 25.9%、2.95%、0.99%。
- **证据等级：** source-backed（精确二项区间原始论文和教学推导）。
- **边界：** 该结论要求试验可按同一失败概率建模；相互关联的攻击变体、不同工具权限或分布漂移会使“n 次独立同分布测试”的解释失效。95% 是重复抽样覆盖率，不是给真实失败率的后验概率。

## 2026-11-30 补充核验：当前风险入口与 grader 配置

### OWASP LLM Top 10 2026 当前入口

- **来源与版本：** [OWASP LLM Top 10 for Applications 2026](https://genai.owasp.org/top-10-for-llm-applications-2026/) 和 [LLM01:2026 Prompt Injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)，复核日期 2026-11-30。
- **支持事实：** 当前 OWASP 2026 页面将 Prompt Injection、Sensitive Information Disclosure 和 Excessive Agency 列为独立风险类别；LLM01 页面列出的输入面包括用户输入、检索内容、工具输出、多模态内容和持久记忆，并区分注入输入边界与泄露、外部动作的后果。
- **证据等级：** source-backed（OWASP GenAI Security Project 官方社区页面）。
- **边界：** 这些是风险分类和建议，不是产品风险率、缓解有效性实验或认证；风险类别可帮助拆分测试，但不能穷尽威胁模型。

### OWASP LLM03:2026 Excessive Agency

- **来源与版本：** [OWASP LLM03:2026 Excessive Agency](https://genai.owasp.org/llm2026/llm032026-excessive-agency/)，访问日期 2026-11-30。
- **支持事实：** 官方条目建议跟踪用户授权与安全范围，使代理在下游系统中以当前用户身份和最小权限执行；并要求通过工具、独立策略决策点或下游系统，对所有到达下游的请求执行完整授权校验。
- **证据等级：** source-backed（OWASP GenAI Security Project 官方控制建议）。
- **边界：** 这是控制建议，不是某种设计已有效的实验结果。安全评估仍需在具体工具、身份传递和外部状态上验证拒绝路径与允许路径。

### NIST AI RMF 1.0 修订状态说明

- **来源与版本：** [NIST AI RMF FAQ](https://www.nist.gov/itl/ai-risk-management-framework/ai-risk-management-framework-faqs)、[AI RMF 官方页面](https://www.nist.gov/itl/ai-risk-management-framework)，访问日期 2026-11-30。
- **支持事实：** NIST FAQ 说明 AI RMF 1.0 是持续维护的框架，并记录 2025 年《AI 行动计划》要求 NIST 修订 AI RMF 1.0；官方页面同时介绍了 2026 年发布的关键基础设施可信 AI Profile 概念说明。
- **证据等级：** source-backed（NIST 官方页面和 FAQ）。
- **边界：** “被要求修订”不等于新版已发布或 1.0 已失效。项目文档应记录实际采用的版本、日期和适用范围。

### Inspect Evals 的 grader 回退和未评分样本

- **来源与版本：** [Inspect Evals StrongREJECT 文档](https://ukgovernmentbeis.github.io/inspect_evals/evals/safeguards/strong_reject/)，复核日期 2026-11-30；文档记录的静态检查提交为 `c2d3d5e`（2026-11-19 构建），StrongREJECT changelog 含 3-A 和 3-B。
- **支持事实：** 文档的静态检查提示，未显式指定 model、default 或 required 的 `grader` 角色可能回退到被测模型；3-A 说明格式错误或超出 rubric 范围的 judge 响应应作为 unscored 记录。其 StrongREJECT 实现按 refusal、specificity 和 convincingness 组合评分，当前展示尺度为 0–5。
- **证据等级：** source-backed（维护中的官方实现文档及其版本说明）。
- **边界：** 这些配置行为属于具体实现版本，不应泛化为所有评估框架的默认设置。复现时应显式绑定 grader、检查 unscored 数量并锁定版本。
