# 第十六册第十章 Reasoning 评估研究证据

研究日期：2026-12-03。本记录支持《Reasoning 评估》正文对基准任务单位、污染风险、拒答评估、LLM judge 偏差和工程评估流程的说明。六条 baseline/candidate 样本、合同税费算例、预算权重和统计演示均为教学构造，不是论文实验结果。

## Benchmark 的任务单位

| 来源 | 核实内容 | 正文用途 | 边界 |
|---|---|---|---|
| Liang et al., [HELM（arXiv v2）](https://arxiv.org/abs/2211.09110v2) | 在 16 个核心场景中尽可能测量准确率、校准、鲁棒性、公平性、偏差、毒性和效率等 7 类指标；另含定向场景。 | 说明语言模型评估可以按场景和多项指标展开，而非只看答案准确率。 | 场景集合、可测指标和版本决定报告覆盖范围，不等于完整能力量尺。 |
| Srivastava et al., [BIG-bench（arXiv v3）](https://arxiv.org/abs/2206.04615v3) | 大规模多任务 benchmark，包含多团队贡献的任务。 | 说明任务定义可来自不同团队与题型。 | 聚合分数受任务选取和权重影响。v3 是 arXiv 当前修订版本。 |
| Hendrycks et al., [MMLU（arXiv v3）](https://arxiv.org/abs/2009.03300v3) | 覆盖数学、历史、计算机科学、法律等 57 项学科任务。 | 说明多学科选择题能观察宽度，但单一格式仍有边界。 | 选择题分数不等于真实开放任务表现。 |
| Rein et al., [GPQA（arXiv v1）](https://arxiv.org/abs/2311.12022v1) | 448 道由生物、物理、化学领域专家撰写的选择题。 | 支持“专家编写的高难科学问答”描述。 | 难题分数受题目范围、专家标注和多选题格式限定。 |
| Jain et al., [LiveCodeBench（arXiv v2）](https://arxiv.org/abs/2403.07974v2) | 以 LeetCode、AtCoder、Codeforces 的新竞赛题持续扩充；v2 描述 2023-05 至 2024-05 的 400 题，并覆盖代码修复、执行和测试输出预测等任务。 | 说明时间更新和多种代码任务可降低静态题库的部分局限。 | 题目更新有时间截止，不能据此证明样本从未进入训练集或搜索结果。 |
| Jimenez et al., [SWE-bench（arXiv v3）](https://arxiv.org/abs/2310.06770v3) | 2,294 个 GitHub issue/PR 任务来自 12 个 Python 仓库；模型需在给定仓库里编辑代码解决 issue。 | 说明仓库修复与函数级生成任务单位不同。 | 成绩依赖仓库版本、测试、执行环境和 agent scaffold，不能同 HumanEval 的 pass@k 直接排序。 |
| Biderman et al., [Lessons from the Trenches（arXiv v3）](https://arxiv.org/abs/2405.14782v3) | lm-evaluation-harness 团队总结评测设置敏感、方法难比较、复现与透明度不足等实际问题；v3 于 2026-05-31 更新。 | 支持固定 prompt、实现、benchmark 版本、配置及统计口径的工程建议。 | 论文提供经验建议，不保证某一协议适用于所有任务。 |

## Benchmark 饱和与数据污染

| 来源 | 核实内容 | 正文用途 | 边界 |
|---|---|---|---|
| Akhtar et al., [When AI Benchmarks Plateau（arXiv v4，ICML 2026）](https://arxiv.org/abs/2602.16763v4) | 对 60 个语言模型 benchmark 和 14 项饱和相关属性分析；近半数达到作者定义的饱和状态，饱和率随年龄增加；专家策划与抗饱和性相关，public test 属性未显示相同关联。 | 支持记录 benchmark 快照、区分度与生命周期；避免把 private test 当作永久防线。 | 观察性研究；不能由关联推断策划或年龄的因果效果。 |
| Nourbakhsh et al., [GEM 2026 系统综述](https://aclanthology.org/2026.gem-main.50/) | 审阅截至 2025 年末的 55 项研究，提出 exact/syntactic/semantic/task-level 四层污染类型，比较五类检测法；没有一种方法能跨污染层、访问条件和训练阶段持续可靠。 | 支持多层去重、规则披露和对“未检出即无污染”的谨慎判断。 | 作者指出各论文的污染口径、指标和访问权限不同，不能将检出率汇总成统一污染概率。 |
| Wang et al., [ICLR 2026：On the Fragility of Benchmark Contamination Detection in Reasoning Models](https://proceedings.iclr.cc/paper_files/paper/2026/file/a3860475ddbfb8c644c43f0dcd266b66-Paper-Conference.pdf) | 研究发现，SFT 污染在 GRPO 后可使多数污染检测方法的信号显著减弱；论文表格中具体列出 Qwen2.5-7B-Instruct 和多个数学/科学 benchmark 的结果。 | 支持“没有检测信号不能证明未污染”，并强调结论要带训练阶段、模型和检测设置。 | 结果受研究中污染注入和 GRPO 训练流程约束，不能推断所有 post-training 都产生相同幅度。 |
| Wang et al., [Findings EMNLP 2026：Search-Time Contamination](https://aclanthology.org/2026.findings-emnlp.760/) | 对深度研究 agent 定义 benchmark 元数据泄漏、题目上下文泄漏、显式答案泄漏三类；七个公开 benchmark 的设置中报告性能抬升最高约 4%。 | 支持评估联网 agent 时保存检索轨迹，并按威胁模型控制 benchmark 访问。 | “最高约 4%”是论文所测设置的最大结果，不是所有联网评测的一般污染率。 |

## 过程、拒答与 LLM judge

| 来源 | 核实内容 | 正文用途 | 边界 |
|---|---|---|---|
| Kalai et al., [Nature 2026：Evaluating LLMs for Accuracy Incentivizes Hallucinations](https://doi.org/10.1038/s41586-026-10549-w) | 提出 open-rubric 评估，明示错误惩罚/拒答分值，研究模型是否按声明的风险调整拒答；文章讨论准确率导向的猜测激励。 | 支持在高风险场景明示拒答规则和错误代价。 | 论文的形式化分析和实验任务不等于某一产品的最优计分，现实用户也未必明示风险。正文的 `+1/−2/0` 算例为教学构造。 |
| Shi et al., [Judging the Judges（IJCNLP-AACL 2025）](https://aclanthology.org/2025.ijcnlp-long.18/) | 研究 15 个 LLM judge、MT-Bench/DevBench 的 22 项任务、150,000 多个评判样本；位置偏好受 judge、候选质量差距和任务因素影响。 | 支持通过交换 A/B 顺序测量评判稳定性，并抽样人工复核。 | 探索性实验不意味着每个 judge 或任务都有相同偏差；顺序交换能暴露不稳定，不能单独消除偏差。 |
| Hu et al., [Explaining Length Bias in LLM-Based Preference Evaluations（Findings EMNLP 2025）](https://aclanthology.org/2025.findings-emnlp.358/) | 在偏好比较研究中分解 win rate 与长度相关的信息量；回答长度会影响评判信息量和比较结果。 | 支持将回答长度作为 judge 审计维度，并加入长度匹配案例。 | 结论来自论文的偏好比较设置，不是所有任务和 judge 的统一行为规律。 |
| Stureborg et al., [Large Language Models are Inconsistent and Biased Evaluators（arXiv v1）](https://arxiv.org/abs/2405.01724v1) | 在 SummEval 上观察到较低困惑度文本的 familiarity bias、打分分布偏斜、多属性评分中的 anchoring，以及对小幅提示变动的不一致。 | 支持 judge rubric 需校准，并检查模型对提示细节和表达风格的敏感性。 | 实验依赖 SummEval 与特定 LLM evaluator 设置；不推广为每个 judge 的固定偏差。 |

## 工程评估实践资料

| 来源 | 核实内容 | 正文用途 | 边界 |
|---|---|---|---|
| Anthropic, [Define success criteria and build evaluations](https://platform.claude.com/docs/en/test-and-evaluate/develop-tests) | 厂商指南建议成功标准具体、可量化且贴近任务，评估包括 held-out 样本、baseline、边界请求、响应时间和价格；示例流程先构造可判分样本，再扩展自动评分。 | 支持先定义上线问题，再用代表性请求、边界条件和成本指标形成产品评估。 | 厂商实践建议不是跨模型统一标准。 |
| NIST, [AI RMF Measure](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/) | AI RMF Measure 要求评估与风险相连，使用不确定性、benchmark 比较、正式记录和可重复/可扩展的 TEVV 流程；官方页面说明 AI RMF 1.0 正在更新。 | 支持报告不确定性和判分来源，并把结果接入风险决策。 | 风险管理流程框架，不是推理 benchmark 或产品认证；采用属于组织治理选择。 |
| Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) | 工程规则建议独立测试 ML 基础设施，并检查训练与服务环境的一致性。 | 支持在归因模型分数变化前，独立验证 parser、grader、harness 和运行环境。 | 工程指南提供实践经验，不是 reasoning benchmark 的实验结果。 |
| OpenAI, [Migrate from OpenAI Evals](https://developers.openai.com/api/docs/guides/evals) | 官方迁移页说明 Evals API 与 dashboard 于 2026-11-30 关闭；建议先从少量人工可判样本重建输入和预期结果、匹配 prompt/model/settings、逐样本核对 grader，再扩大数据或用于 CI。 | 支持从小而可人工复核的测试集起步，以及提醒旧 API 状态已变化。 | 迁移步骤针对 OpenAI 的产品变更，不代表必须使用 Promptfoo 或 OpenAI 工具。 |

## 教学材料边界

- 六条 baseline/candidate 样本、流程字段、成本系数、合同金额任务和 `review` 门槛均为本章教学构造，不是线上测试或论文结果。
- `0.6` 答对概率、正确 `+1`、错误 `−2`、拒答 `0` 的期望分计算只演示明确风险偏好如何影响回答决策。
- Bootstrap 区间和 nearest-rank 小样本成本分位数是代码所声明规则下的演示结果；不构成模型效果或服务 P95 的估计。
