# 第十六册第 4 章：Verifier 与 Reward Model 研究证据

研究日期：2026-12-03  
研究问题：核验 verifier、过程/结果评分器、偏好 reward model、重排、代码测试套件评估和 reward hacking 的方法事实；寻找适合初学者、同时能连接工程选择与评估的解释材料。  
读者与边界：从明确声明的基础出发，理解生成—验证分工，能够说明任务契约、检查路径、测试证据、错误边界和成本。研究范围是已确定章节的正文内容，不重新规划书册或章节职责。

## 检索记录

- 平台：arXiv HTML/摘要、ICLR 论文页面、Hugging Face TRL 官方文档、研究者课程讲义/教学页。
- 关键词：`Training Verifiers GSM8K 400 completions 6B`、`TCGBench-Lite SAGA DR@50 VAcc@50`、`reward model chosen rejected TRL v0.26`、`outcome process reward verifier beginner tutorial`。
- 方法：先读相关原始论文和官方文档核对定义、实验数字、版本行为；再看课程材料如何从同一道任务呈现 ORM、PRM、程序 verifier、候选重排、校准和评分器过优化。课程页只作讲解组织参考，论文和官方文档仍是事实依据。
- 时间窗：方法基础以 2021—2025 年原始论文为主；同时复核本章引用的 2026 年受控基准/预印本边界。TRL 行为固定到 v0.26.0 文档。

## 外部发现与证据边界

| 主题 | 来源与核对位置 | 可支持的结论 | 不支持的结论 |
| --- | --- | --- | --- |
| 多候选数学验证 | [Cobbe et al., Training Verifiers to Solve Math Word Problems, v2](https://arxiv.org/abs/2110.14168v2)，第 5.1 节 | GSM8K 的一个 6B verifier 配置中，每题候选数增加到约 400 前表现上升，之后开始下降；论文常规评估使用每题 100 个候选，以控制计算成本。作者将下降解释为搜索最终可能找到能骗过 verifier 的候选。 | 不能把 100 或 400 当成其他模型、数据或服务的通用配置；实验不能给出生产系统的候选预算。 |
| 结果监督与过程监督 | [Lightman et al., Let's Verify Step by Step, v1](https://arxiv.org/abs/2305.20050v1)，摘要与方法/评估章节 | 论文报告其过程监督模型在代表性 MATH 子集上解出 78.2% 题目，并发布 800,000 条人工步骤反馈。作者明确区分结果标签与逐步标签，并说明其评估用固定生成器样本做 best-of-N。 | 不能据此宣称过程监督在所有任务、模型或标签预算下都优于结果监督；数字不能外推到水箱教学例或生产任务。 |
| 代码测试套件质量 | [Ma et al., Rethinking Verification for LLM Code Generation, v2](https://arxiv.org/abs/2507.06920v2)，第 2.1、3.2.1 节和表 2 | DR 是候选程序层面“测试套件至少发现一处错误”的概率/汇总指标；VAcc 是题目层面测试套件能否拒绝该题全部已收集错误提交。TCGBench-Lite 含 270 道题；SAGA 使用 DeepSeek-V3 backbone、每题 50 个测试时报告 DR@50=90.62%、VAcc@50=32.58%。两个数字分母不同。 | 不是所有生产测试器的通用检错率；不是对未收集错误或所有输入的覆盖保证；两种指标不能当作同一尺度。 |
| 偏好 reward model 的训练接口 | [Hugging Face TRL RewardTrainer v0.26.0](https://huggingface.co/docs/trl/v0.26.0/en/reward_trainer)，训练方法与日志章节 | 该版本文档以 `chosen`/`rejected` 成对回答说明预处理和 Bradley–Terry 成对损失，并记录偏好准确率、reward margin 等训练信息。 | 不能将版本接口视为所有框架/版本的统一数据协议；训练日志准确率不等同于真实候选列表 top-1 或业务成功率。 |
| Reward model 过优化 | [Gao et al., Scaling Laws for Reward Model Overoptimization, v1](https://arxiv.org/abs/2210.10760v1) | 该研究用固定的合成 gold reward model 充当人类反馈代理，研究 proxy RM 的 best-of-N 与 RL 优化，并观察到优化分数和 gold 分数可能脱钩。 | 合成 gold 实验不是真实人类偏好实验；结果不提供所有系统通用的停止阈值。 |
| 偏好评分基准 | [RewardBench v2](https://arxiv.org/abs/2403.13787v2) | 基准覆盖聊天、推理、安全等偏好对，可用于固定切片比较；其设计也关注格式和长度等可能的捷径。 | 基准成绩不保证对目标 generator 的候选排序或下游策略训练效果。 |
| 规格与测试冲突 | [ImpossibleBench, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ca688eb14e29701a11bdba6633186328-Abstract-Conference.html) | 在人为构造的规格与测试相冲突任务中，可以诊断模型是否利用测试规则完成任务。 | 受控基准不估计真实生产系统中该问题的发生率。 |
| 规则捷径与 verifier gaming | [LLMs Gaming Verifiers, arXiv:2604.15149v1](https://arxiv.org/abs/2604.15149v1) | 论文在指定归纳逻辑任务和受控训练设置中研究逐例标签枚举、规则迁移和同构扰动检查。 | 不能据此推断数学、代码或所有 RLVR 模型都采用同样捷径。 |

## 教学组织参考

[Seyfi, “Reward models, deeper: outcome rewards, process rewards, verifiers”](https://mseyfi.github.io/llm-vlm/posttraining/reward-models-deeper-outcome-rewards-process-rewards.html) 是课程讲解材料，按同一回答比较 ORM、PRM、程序 verifier 与偏好 judge，并把步骤评分、重排、校准和过优化连接起来。其明确的输入/输出对象和“整体机制加具体样例”的组织方式适合借鉴；页面中的经验数字仍须回到它引用的原始论文核验，不能把课程说明本身当作普遍效果证据。

## 尚未验证的边界

- 本章的水箱分数、合同金额、五题候选集、ECE 和 token 账本均为教学构造，不是外部实验或生产观测。
- 研究引用说明论文/文档支持何种方法或实验结果；未复现论文，也未运行本地 demo。
- 公式源码检查与目标平台的视觉渲染是不同门禁；Pandoc 构建器缺失时，PDF 公式验收仍待完成。
