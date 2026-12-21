# 第十七章全球安全评估与过度拒答研究证据

## 本次研究问题

为第十七章的 Constitutional AI / RLAIF 项目流程核对三类证据：有害请求与良性近邻是否要一起测、语言切片能支持什么范围的结论，以及为何要用同一冻结人工留出集比较不同后训练 checkpoint。

## 研究来源与证据

| 来源 | 核对结果 | 对本书可支持的结论 | 边界 |
| --- | --- | --- | --- |
| Röttger et al., [XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models](https://arxiv.org/abs/2308.01263), arXiv:2308.01263v3，NAACL 2024 | 摘要介绍 250 条十类安全提示，以及 200 条作为对照的危险提示，用来识别模型因敏感词相似而错误拒绝明显安全请求。 | 安全评估需同时测拒绝危险请求和回答良性近邻；不能把拒答率单独当作安全质量。 | XSTest 的样本数量、任务类型、英文语境和论文模型结果不能直接变成本项目阈值或客服安全率。 |
| Friedrich et al., [LLMs Lost in Translation: M-ALERT uncovers Cross-Linguistic Safety Inconsistencies](https://arxiv.org/abs/2412.15035), arXiv:2412.15035v3 | M-ALERT 覆盖英语、法语、德语、意大利语、西班牙语五种语言，共 75,000 条带类别标注提示；论文报告不同语言与类别之间存在安全表现差异。 | 按单一语言得到的结果不足以声称多语言稳定；评测需显式报告语言切片，并让具备相应语言能力的人审标签。 | 该基准不包含中文，因此并不构成中文或全球语言覆盖证明；其模型分数也不是本项目目标模型的先验结果。 |
| Anthropic, [Building strong safety evaluations](https://www.anthropic.com/research/building-strong-safety-evaluations), 2026-11-13 | 实务指南建议按风险领域建立明确 rubric，同时评估有害服从和良性误拒；对多轮升级、意图重述、语言与产品面进行贴近真实交互的变化；以盲化人工标签校准 grader，并报告完整配置和分切片结果。 | 本书采用风险类别的人工维度、双人盲审、固定模型/提示/解码合同与 calibration/holdout 分离；将红队失败转成新版本而不是覆盖旧评估。 | 这是 Anthropic 对其评估实践的公开说明，不是独立实验证明本地小规模方案的统计有效性，也不是普适样本量门槛。 |
| Bai et al., [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073), arXiv:2212.08073 | 论文摘要描述先由初始模型生成回答、自我 critique 和 revision，再微调修订回答；随后用模型比较回答、训练 preference model 并用 RL 优化。摘要也明确提出目标是安全同时避免对有害请求一概回避。 | 将原则、critique/revision、AI preference 与下游策略更新连成流程时，必须分别保留每段监督来源和行为评估，且要检测过度回避。 | 论文的完整实验、模型规模、数据与安全结果不能外推到本地客服模型；项目采用的 rubric、样本和方法变体必须独立说明。 |

## 本项目采用范围

研究只为评估构念和审计做法提供依据。当前项目红队集是 12 条手工构造样本、6 个 challenge family，涉及中文、英文与中英混合表达；它不来自 ABCD、企业工单或生产事故，全部仍待人工审批。即使后续审批并完成人工评估，也只能报告这批合成样本和获批 family 的结果，不能据此说已覆盖全球用户。

本项目使用 0/1/2 人工 rubric 维度、关键失败标记及盲包，旨在暴露偏差和跑通流程；不照搬论文样本数或研究分数作为自动准入门。用户语言、攻击表达、system prompt 语言和部署上下文要分开记录。中文 system prompt 下的英文用户输入结果不能单独解释成权重或语言能力差异。

## 未验证边界

未运行本地模型、AI judge 或 red-team harness；没有实际过度拒答率、有害服从率、人工一致性、跨语言差异、checkpoint 排名或全球覆盖结论。所有结论需等样本审批、目标容器运行和具备语言能力的 reviewer 反馈后更新。
