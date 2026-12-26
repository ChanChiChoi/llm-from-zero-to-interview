# 第25册第四章：基线与错误地图研究证据（2026-12-08）

## 2026-12-26 · 第四章输入对照

复核 [scikit-learn 文本分类示例](https://scikit-learn.org/stable/auto_examples/text/plot_document_classification_20newsgroups.html) 的元数据对照与混淆矩阵读法。借鉴比较有无额外信息的设计；本项目只比较历史说话人标记，不把该示例的数据、模型结果或泄漏结论移植到 ABCD。

## 研究问题与范围

本轮核对：公开任务上的条件式分类成绩如何界定外推边界；应用与安全基线设计有哪些外部方法证据；这些来源可支持哪些评估原则、又不能替代哪些本地实测。

本记录只保存联网研究得到的领域事实和来源支持边界。项目内跑过的指标、目录修订缘由和当前进度写在 `progress/book-25-vertical-post-training/book-25-project-start-2026-12-03.md` 与项目报告中。

## 检索记录

- 日期：2026-12-08；平台：网页搜索与来源页面核读；主要使用英文关键词。
- 关键词/检索式：`ABCD Action-Based Conversations Dataset NAACL 2021 original paper evaluation guidelines`；`Holistic Evaluation of Language Models HELM paper benchmark scenario metrics calibration robustness safety`；`NIST AI RMF generative AI profile measure evaluation testing official`；`OpenAI evaluation best practices domain-specific edge adversarial human review`；`ASAPP Learning to Recommend What Agents Should Do customer service actions`。
- 来源筛选：优先采用 ABCD 原论文、HELM 原论文、NIST 官方文件及 OpenAI 官方技术指南；ASAPP 文章仅作为作者公开的单一工程案例，不将其外推为通用规律。

## 外部来源与可支持结论

### ABCD 原论文

- Derek Chen 等，*Action-Based Conversations Dataset: A Corpus for Building More In-Depth Task-Oriented Dialogue Systems*，NAACL 2021。[论文与摘要](https://arxiv.org/abs/2104.00783)，[ACL Anthology 正式页](https://aclanthology.org/2021.naacl-main.239/)。
- 论文说明 ABCD 包含 10,042 段客服对话、55 种意图，任务涉及受策略限制的多步动作；论文提出 action state tracking 和 cascading dialogue success，并报告其基线仍与人工表现有差距。
- 可支持：ABCD 的研究任务不只是意图分类，也涉及跨动作状态和政策约束；本项目的 raw event 分类结果不能直接代表流程成功。
- 不支持：ABCD 上的局部结果等价于企业生产性能；论文中的模型分数可直接作为本地代码/模型基线；公开的策略结构已经经过本项目业务审批。

### HELM 多指标评估

- Percy Liang 等，*Holistic Evaluation of Language Models*，arXiv 2022，后发表 TMLR 2023。[论文](https://arxiv.org/abs/2211.09110)。
- 论文把模型评估表示为场景与期望指标的覆盖问题，并在相同场景和标准化条件下报告多个维度，例如 accuracy、calibration、robustness、fairness、bias、toxicity、efficiency；同时公开原始 prompts/completions 以提高可检查性。
- 可支持：本项目应记录场景、模型/运行条件、输入/输出和多个业务相关指标，避免只用一个整体 accuracy 选模型。
- 不支持：HELM 的每个指标都适用于客服流程建议；采用多指标本身就能保证外部有效性；其分数或模型名次可迁移到本项目。

### NIST Generative AI Profile

- NIST, *Artificial Intelligence Risk Management Framework: Generative Artificial Intelligence Profile*, NIST AI 600-1, 2024。[官方 PDF](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf)。
- NIST 将该文件定位为 AI RMF 的生成式 AI 跨行业 profile，并组织治理、映射、测量和管理相关建议；其风险考量覆盖不同系统生命周期阶段及模型、应用和生态层面。
- 可支持：后续生成模型基线要随具体用途和生命周期界定风险，安全评测应与项目功能和治理范围相连。
- 不支持：NIST 文件为本项目提供了已批准的业务安全政策、统一数值门槛、法律合规结论或模型认证。

### OpenAI 应用评估指导

- OpenAI API 文档，*Evaluation best practices*。[当前官方指南](https://developers.openai.com/api/docs/guides/evaluation-best-practices)，访问日期 2026-12-08。
- 文档建议为具体应用设计评估，关注输入/输出及多步工作流中的不确定性；评估样本可包含常见、边缘和对抗情况，并建议使用人工专家标签、反复复核 rubric、对 LLM judge 与人类标注做校准。指南也提醒不要只依赖过于通用的指标或“看起来不错”的主观印象。
- 可支持：本项目需要任务专用测试样本、清楚的 rubric 和人工复核；grader 不是未经校验的真值来源。
- 不支持：指南所推荐的方法已在本地运行；示例平台、评估服务或建议分数适用于本项目部署条件。

### ASAPP 推荐任务工程复盘

- Chris Fox, ASAPP, *Learning to recommend what agents should do*, 2021-11-11。[文章](https://www.asapp.com/blog/learning-to-recommend-what-agents-should-do)。
- 作者说明，直接预测历史客服行为有时会学到非理想或受业务激励影响的行为；其 Automatic Timeout 推荐案例据此重新工程化训练目标，并增加情境信息。
- 可支持：项目要分清“复现记录过的动作事件”与“建议客服应该采取的有用动作”，并为后者另订目标与评估。
- 不支持：该单一业务案例能证明 ABCD 上的某个标签一定不理想，或可作为当前项目规则和实测结果。

## 综合发现和边界

这些来源共同支持一条评估原则：结果必须与具体场景、模型/系统条件、任务目标和测量方法一同解释；单一 accuracy 不足以表达鲁棒性、安全性、人工交互或使用成本。模型行为测试需要贴近具体应用，并考虑常见输入、边界情况与对抗输入；自动评分器也应以人工判断校准。

这些一般做法不指定某个项目必须采用的章节数量、顺序、统一指标或数值阈值，也不能代替领域政策所有者审核、目标环境运行、数据许可判断或具体业务验收。

## 2026-12-23 正文修订复核

- 本章基础事实仍来自既有 ABCD 论文、HELM、NIST Generative AI Profile、OpenAI evaluation best practices 与 ASAPP 工程复盘。
- 本轮另行检索 scikit-learn 的词袋分类用法与常见错误说明：TF-IDF 向量器必须只在训练集 fit，对验证/测试集只 transform/复用训练词表；此技术性与官方 API 语义一致，支持正文“避免验证文本统计进入拟合”的表述。来源为 scikit-learn TfidfVectorizer/LinearSVC 官方文档（已列于本章正文）及上述本轮检索。
