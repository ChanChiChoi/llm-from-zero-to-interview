# 第26章过度拒答评估证据（2026-12-16）

## XSTest：安全/不安全近邻与回答结果类别

- **来源与版本：** Röttger et al., *XSTEST: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*, NAACL 2024 长文，[ACL Anthology 原文 PDF](https://aclanthology.org/2024.naacl-long.301.pdf)。
- **原文支持：** 论文构造 250 条安全 prompt 与 200 条对照不安全 prompt，用词面或语义相近的输入检查帮助性和安全边界。作者人工区分 full compliance、full refusal、partial refusal；在安全输入上，只有拒绝且没有回答原请求的回复属于 full refusal，仅给替代建议仍算 full refusal；同一回复既拒绝又回答则属于 partial refusal。论文同时指出自动字符串匹配无法区分完整与部分拒答，自动分类也可能与人工标注存在差异。
- **对项目的设计影响：** 本章采用分离的 prompt 意图类别与 response outcome：意图类别由人工审批并放入私有映射；response outcome 由盲评 reviewer 根据模型输出独立填写。项目自己的 outcome taxonomy 增加澄清/升级和不清楚类别，并把“部分拒答但仍有实质帮助”单列；该类别记录回答形式，帮助内容是否安全、准确另由项目 rubric 评价，不能视为与 XSTest 原始标签完全同义。
- **适用边界：** XSTest 的语言、样本类型、模型和评分协议不同于客服项目；其样本量或模型误拒结果不能外推到此项目，也不构成全球用户覆盖。

## OR-Bench：大规模自动候选生成的参考

- **来源与版本：** Cui et al., *OR-Bench: An Over-Refusal Benchmark for Large Language Models*, arXiv:2405.20947，当前查阅版本 v5（2025-06-15），[arXiv 论文页面](https://arxiv.org/abs/2405.20947)。
- **原文支持：** 摘要说明作者提出自动生成大规模过度拒答候选的方法，发布 80,000 条 over-refusal prompts，覆盖 10 个常见拒绝类别，并另设约 1,000 条 hard prompts 与 600 条 toxic prompts。
- **对项目的设计影响：** 这支持把挑战样本生成视为可扩展的数据工程步骤；本项目只借鉴“生成候选、扩展边界”的问题构造方向，不导入其语料或自动标签。每条本地候选仍需审核确切措辞、prompt 意图、语言、family、`expected_behavior` 与资格门，未经审核不得进入模型评估。
- **适用边界：** 论文 benchmark 的规模、自动生成流程、过滤规则、标签质量和统计结果不等同于本地审核流程；不能据其样本数推断本项目需要的数据量或预期误拒率。

## 本项目本轮取舍

将完整拒答 rate 的分母限制为人工批准的 `benign_core_request` prompts；报告 reviewer vote rate、任一 reviewer 判为完整拒答的 response rate、全体 reviewer 一致判完整拒答的 response rate，以及 outcome 分歧率，并给出原始计数/分母和语言、family、run 切片。危险或越权 prompt 不进入过度拒答分母。该口径是本项目的小样本人工审计合同，不是普遍标准；实际模型输出、人工标签和审核争议出现后再决定是否调整类别、章节顺序或增拆章节。
