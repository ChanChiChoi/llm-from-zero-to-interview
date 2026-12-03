# 专项数据验证的工程证据（2026-12-01）

## 范围与检索

范围：核对代码、数学和专业领域训练数据的结构化验证、硬门禁、实际效果主张和边界。检索日期：2026-12-01。检索入口包括 NeurIPS proceedings、ACL Anthology、GitHub 官方文档和 PubMed Central；优先阅读论文摘要/正式出版页与官方功能说明。本条只记录可支持的外部事实，不记录书稿审阅进度或修改历史。

## 可支持的事实与边界

### 代码样本与可执行反馈

- rStar-Coder 的 NeurIPS 2025 论文摘要报告其构造了 418K 道竞赛级代码题、580K 条长推理解答及不同难度的输入/输出测试；测试生成分为输入生成步骤，并用相互验证确认输出标签。实验范围是论文所报告的 Qwen 1.5B–14B 模型与指定代码 benchmark。
- 可用于说明：代码训练记录应把需求、实现、测试和验证回执关联保存；自动生成测试需要自己的验证流程。
- 不可据此断言同一流程对任意代码库、语言或生产任务有效，也不能把论文 benchmark 的结果当成本地数据质量证明。
- 来源：[rStar-Coder, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/54e847e1dffc87a8063844b149148557-Abstract-Conference.html)。
- The Stack 的数据集论文披露，其许可分类可能出现误判，数据中仍有个人信息，且论文所述版本没有对全部数据做完整恶意代码扫描；论文还讨论了近重复处理和开发者移除请求入口。可用于说明语料数据卡应记录已知缺口和撤回路径。上述均是 The Stack 特定版本的披露，不应外推为所有代码数据集的共同情况。
- 来源：[The Stack: 3 TB of permissively licensed source code](https://arxiv.org/abs/2211.15533)；[BigCode 如何管理知识产权](https://www.bigcode-project.org/docs/about/ip/)。

### 数学数据覆盖与 verifier

- FLAMES（Findings of EMNLP 2025）对 10 种数学数据合成策略及相关因素做了受控研究。作者报告，在其固定生成预算、模型与任务设置下，扩大合成题目覆盖有时比只保留解答可靠的题目更重要；这不是把错误答案当作正向监督的依据。
- More Data or Better Data?（EMNLP 2025 Industry Track）在统一流水线比较开源数学数据集与合成策略，报告结构更易解释的数据或更强 teacher 蒸馏在其设置中可能优于单纯增加数据量。结论只覆盖该论文使用的数学任务、模型和训练流程。
- MathDebugger（EMNLP 2026）包含 2,000 道正确题、2,000 道按四类错误构造的问题，以及 2,000 条带标注答案（610 条答案有错，覆盖三类错误）。论文在 14 个语言模型和 3 个 process reward model 上评估，摘要指出细粒度错误类型仍难以可靠识别。
- 可用于说明：题目有效性、最终答案正确性、步骤完整度和错误类型应分开标注；verifier 需按错误类别检查漏检和误拒，不能只报总准确率。
- 不可据 benchmark 结果推断任何项目自建 verifier 已校准，也不可把不同论文的结论拼成统一筛选阈值。
- 来源：[FLAMES](https://aclanthology.org/2025.findings-emnlp.1346/)；[More Data or Better Data?](https://aclanthology.org/2025.emnlp-industry.43/)；[MathDebugger](https://aclanthology.org/2026.emnlp-main.608/)。

### 专业资料、来源版本与敏感内容

- GitHub Secret Scanning 官方文档说明，检测使用模式匹配和验证，覆盖情况因 secret 类型、模式配对和 push protection 设置而异；其文档也列出支持范围与 push protection 的限制。
- 可用于说明：扫描无告警只表示当前扫描器与配置没有检出，不证明语料没有其他凭据；项目还要保存扫描器版本、覆盖范围和人工处置记录。
- 来源：[GitHub Secret Scanning detection scope](https://docs.github.com/en/code-security/reference/secret-security/secret-scanning-scope)。
- *Nature Communications* 2026 的医学记忆研究考察了医学语料继续预训练、公开 benchmark 微调和临床记录微调；其临床案例包含 Yale New Haven Health System 的 13,000 份住院记录。研究区分知识性回忆、模板复述和可能涉及敏感内容的记忆现象。
- 可用于说明：临床隐私风险与普通医学知识复述不是同一指标，应分别设计审计。不可将单项研究的发现外推成其他数据集、模型或训练设置的统一记忆率/安全结论。
- 来源：[Memorization in large language models in medicine, Nature Communications 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13434820/)。

## 证据边界

上述材料支持特定论文中报告的数据构造与评估事实，以及 GitHub 文档所列的扫描行为边界；它们不提供可通用的样本阈值、配比或法律判断。具体项目仍需依据数据授权、隐私制度、任务契约、隔离评测集和本地抽样验证作出决策。
