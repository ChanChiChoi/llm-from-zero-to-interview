# 第十九册第七章：评估指标陷阱的研究证据

研究日期：2026-12-04。用于核验 benchmark 污染、模型评估范围、judge 校准、抽样不确定性、线上实验诊断及评估治理。

## 评估范围与基准测试

- HELM 将评估组织为场景与多种指标的组合，并发布提示、输出和工具以便复查。来源：[Liang et al., Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110)。它支持多维、可复核评估的设计思路；论文分数和场景不代表当前业务效果。
- Akhtar 等人分析模型技术报告中选出的 60 个 LLM benchmark，按论文定义发现接近一半已经饱和，并未观察到把测试集隐藏就更不易饱和。来源：[When AI Benchmarks Plateau](https://arxiv.org/abs/2602.16763)。该分析基于公开报告与观察性关系；不证明隐藏集没有价值，也不证明 benchmark 年龄导致饱和。
- Wang 等人的 ICLR 2026 研究包含两类污染检测实验：在基础模型经 SFT 和 RL 转为推理模型的设置里，简短 GRPO 可削弱多种检测器所依赖的污染信号；在另一个末阶段加入带 CoT 的污染 SFT 设置里，多种检测方式接近随机。来源：[On the Fragility of Benchmark Contamination Detection in Reasoning Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a3860475ddbfb8c644c43f0dcd266b66-Abstract-Conference.html)。这是特定模型、训练程序与污染构造的结果；只能支持谨慎解读检测器的“未检出”，不能据此断言所有推理模型都会隐藏污染。

## Judge、统计区间与线上实验

- MT-Bench / Chatbot Arena 研究讨论 LLM judge 的位置、冗长、自我增强偏差，并在其特定模型与任务中报告较高的人类一致性。来源：[Zheng et al., 2023](https://arxiv.org/abs/2306.05685)。其一致率不应作为其他 judge 或任务的保证。
- Kumar、Rathore 与 Moitra 的 AACL 2026 研究在六个 judge、四个 benchmark、多种提示、顺序和采样设置中审查重复稳定、位置不变性与标签准确性；即使某 judge 完全重复自己的判断，其与参考标签的一致率在论文的一个设置中也仅为 51%。作者还报告在该实验中，按多个维度逐项评分比单一提示格式调整更能提高综合信任度。来源：[All Verdicts Are Not Equal](https://aclanthology.org/2026.aacl-long.207/)。具体比例和方法排序仅适用于论文协议与样本。
- Efron 的原始论文用经验分布重采样估计统计量的抽样变化。来源：[Bootstrap Methods: Another Look at the Jackknife](https://doi.org/10.1214/aos/1176344552)。具体评估须按目标估计量选择样本、用户或群组作为重采样单位；论文不替代该设计判断。
- NIST Statistical Methods Handbook 说明二项比例的 Wilson 区间，并讨论小样本下精确区间的适用性。来源：[NIST §7.2.4.1](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm)。区间选择不能修复抽样偏差或标签质量问题。
- Fabijan 等人的 KDD 2019 论文把 sample ratio mismatch（SRM）定位为 A/B 实验多种数据质量问题的警报，并提供诊断分类。来源：[Diagnosing Sample Ratio Mismatch](https://doi.org/10.1145/3292500.3330722)。SRM 指出分流或数据链路有异常的可能，不单独揭示根因。

## 工程参考与治理

- OpenAI Evals 官方仓库将其描述为 LLM/LLM 系统评估框架和 benchmark registry，可用于查看 eval、样本和运行器的组织方式。来源：[openai/evals](https://github.com/openai/evals)。仓库示例不是本书业务通过标准；评估仍须绑定自己的任务、判定规则和数据。
- NIST AI RMF 为自愿采用的 AI 风险治理框架，页面列出 GOVERN、MAP、MEASURE、MANAGE，并说明 AI RMF 1.0 正在修订。来源：[NIST AI RMF](https://www.nist.gov/itl/ai-risk-management-framework)。组织采用时应核对当前版本、生成式 AI 配套资料和适用要求；框架不规定模型分数门槛。

本章 100 题污染状态单、分组准确率、judge 人工抽查、SRM 分流、成本例子及八条综合账本均为教学构造，不是生产结果。研究没有执行本地评估流水线或线上实验。
