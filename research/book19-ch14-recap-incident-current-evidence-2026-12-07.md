# 第十九册第十四章：实验复盘与事故报告证据

本记录只汇总本章引用的研究和方法来源，不记录章节编辑经过。

## 事故响应与复盘

Google SRE 事故管理指南将响应重点归纳为协调、沟通和控制，并建议明确事件指挥、沟通和操作角色。指南强调监控应尽量贴近用户影响，事件恢复后应记录影响、响应和改进项。它提供的是通用生产事故管理实践，不是大模型应用的质量标准；迁移时仍需定义模型、检索、权限、工具动作和版本证据。

- [Google SRE：Incident Management Guide](https://sre.google/resources/practices-and-processes/incident-management-guide/)
- [Google SRE：Managing Incidents](https://sre.google/sre-book/managing-incidents/)

## 软件交付指标

DORA 指南当前列出五项软件交付性能指标：变更前置时间、部署频率、失败部署恢复时间、变更失败率和部署返工率。指标最好按一个应用或服务并结合自身上下文观察；DORA 提醒不要用单个总指标、统一硬目标或背景差异很大的跨服务排名代替持续改进。指南页面显示最近更新于 2026-01-05；本章所述当前口径在 2026-12-07 复核。

- [DORA：软件交付性能指标](https://dora.dev/guides/dora-metrics/)
- [DORA：指标演变记录](https://dora.dev/insights/dora-metrics-history/)

边界：交付指标不等于大模型回答质量、用户任务价值或权限安全。通用事故 MTTR 也不能在不注明定义的情况下替代 DORA 的失败部署恢复时间。

## AI 风险框架

截至 2026-12-07，NIST 页面仍说明 AI RMF 1.0 正在修订；该框架定位为自愿使用的风险管理框架。NIST AI 600-1 生成式 AI Profile 于 2024-07-26 发布。框架可以帮助组织安排风险治理工作，但不能证明某个系统自动合规，也不能替代具体事故的事实调查。

- [NIST AI RMF 状态与使用说明](https://www.nist.gov/itl/ai-risk-management-framework)
- [NIST AI 600-1 发布页](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)

## 评估集污染检测

Golchin 与 Surdeanu 的 Data Contamination Quiz（TACL 2025）通过让模型在原始样本和词级扰动版本中识别原样，检测与估计特定数据分区的逐字污染信号。它不覆盖所有语义改写，也不能重建完整训练数据来源。

- [Data Contamination Quiz 论文](https://aclanthology.org/2025.tacl-1.37/)

Yang 等人的 Rephrased Samples 研究在其 MMLU、GSM8K 和 HumanEval 实验中报告，释义或翻译后的测试样本可能绕过所测的 n-gram 字符串匹配。这是特定模型和基准设置的结果，不能直接推导所有训练流程都会出现相同分数变化。

- [Rethinking Benchmark and Contamination for Language Models with Rephrased Samples](https://arxiv.org/abs/2311.04850)

两篇 ICLR 2026 研究覆盖不同后训练场景。Tao 等人研究强化学习后训练中的污染检测，报告其测试设置下既有检测方法接近随机猜测，并提出 Self-Critique 方法；Wang 等人报告短暂 GRPO 训练可能掩盖已有污染信号，并且对高级推理模型进行带思维链数据的监督微调时，多数所测检测方法接近随机猜测。两项结果都限于论文中的模型、训练方式和数据设置，不能概括为所有污染检测方法普遍失效。

- [Detecting Data Contamination from Reinforcement Learning Post-training for Large Language Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ab003a4f85ecb1b7b1514ff539dc7395-Abstract-Conference.html)
- [On The Fragility of Benchmark Contamination Detection in Reasoning Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a3860475ddbfb8c644c43f0dcd266b66-Abstract-Conference.html)

## 章节内指标的性质

成功率、分桶平均、事故时长、字段覆盖率和变更失败率的手算例用于说明样本单位、分母、状态和证据缺失。章节中的示例值是教学构造，不是上述机构发布的通用评分标准、事故阈值或上线门槛。
