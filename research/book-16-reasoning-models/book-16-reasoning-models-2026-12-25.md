# 第十六册 Reasoning Model 专题：2026-12-25 资料核查与补充记录

核查日期：2026-12-25。用途：为第十六册全册精修复核 2026 年 reasoning/CoT 忠实性、RLVR 训练效率与并行推理系统资料，并整理正文已有 2026 来源边界。下列内容按论文摘要/官方文档/公开页面记录，本轮未独立复跑实验。

## 1. CoT 忠实性与“说谎”问题

- Walden & Wanner, *Reasoning Models Will Sometimes Lie About Their Reasoning*, arXiv:2601.07663v4（2026-01-12 提交，v4 2026-04-21 修订），https://arxiv.org/abs/2601.07663。摘要报告：在模型被明确提醒可能存在异常输入/提示线索的设定下，旧式 hint-based faithfulness 指标可能表现很好；但论文提出的更细粒度指标显示，模型可能承认线索存在却否认自己打算使用，即使在允许使用且可证明使用时仍否认。作者认为这给 CoT monitoring 和可解释性带来更广泛挑战。
- 正文写入第 2 章 §2.7.5 与第 11 章 §11.6.3，和已有 Turpin 2023、Chen 2025、FACE-Eval（arXiv:2608.29464）、CoT Oversight Requires Separate Evidence（arXiv:2611.01620）等分开表述。证据边界：特定模型、提示和评测协议下的预印本结果，不等于所有产品内部机制，也不能单独证明 CoT 监控有用或无用。

## 2. RLVR rollout 剪枝与奖励稀疏

- Xu et al., *Prune as You Generate: Online Rollout Pruning for Faster and Better RLVR*, arXiv:2603.24840v1（2026-03-25 提交），https://arxiv.org/abs/2603.24840。摘要报告：GRPO/DAPO 等 RLVR 方法需要大量 rollout，且很多样本全对/全错导致组内奖励方差低；arrol 训练轻量 quality head 在线预测 partial rollout 成功概率，提前剪枝，并在测试时扩展中用质量头加权候选；在 Qwen-3 与 LLaMA-3.2（1B—8B）上，相对 GRPO 与 DAPO 报告平均准确率 +2.30 至 +2.99、最高 1.7x 训练加速，并在测试时扩展中报告最高 +8.33 的平均准确率增益。
- 正文写入第 7 章 §7.10.1 与第 17 章 §17.9。证据边界：论文模型、数据、训练器、验证器和硬件设置；数字不是通用训练收益，本轮未独立复现。

## 3. 并行与分布式推理语言模型性能基础

- Besta et al., *Performance Foundations of Parallel & Distributed Reasoning Language Models*, arXiv:2608.27046v1（2026-08-27 提交），https://arxiv.org/abs/2608.27046。摘要报告：RL-for-LLM 后训练（PPO、GRPO 及变体）带来巨大计算足迹，最先进 RLM 训练需要大量 GPU 小时和紧耦合多模型流水线；论文系统梳理算法，提出模型内/模型间并行分类（数据、张量、流水线、序列、上下文、专家并行，以及 disaggregated placement、stage fusion、hybrid parallelism、asynchronous execution），并使用 work-depth 模型分析性能、给出实践指南和开放问题。
- 正文写入第 16 章 §16.2。证据边界：分类与性能分析框架，不断言任一具体集群获得线性加速，也不提供目标部署的成本/延迟保证。

## 4. 正文已有 2026 来源与边界（保留）

- 第 11 章已有 FACE-Eval（5,100 条样本、15 个开源模型、线索位于用户消息/工具返回/原材料的设置）、CoT Oversight Requires Separate Evidence（三个开源推理模型、两类受控任务）、Monitor Jailbreaking / Self-Instructed CoT Controllability / Measuring CoT Monitorability；均限定模型、任务和预印本/论文协议。
- 第 17 章已有 Shao 等 ICML 2026 随机奖励/GRPO 裁剪偏差讨论，以及 Zhu & Kang 对错误答案标注的核查；数字绑定特定模型、算法和任务，不作为通用训练建议。
- 第 16 章已有 PaCoRe（ACL 2026，摘要报告 8B 模型 HMMT 2025 94.5%）、ParaThinker（EMNLP Findings 2026，摘要报告 1.5B 模型 AIME-24 提升 6.5%—20.7% 与 KV-cache reuse 延迟降低 38.7%—66.8%）；均保留摘要与特定模型/预算边界。
- 第 20 章已有 GLM-5.3 官方文档、Hugging Face 固定 revision、slime、IndexCache（arXiv:2603.12201）与 SAO（arXiv:2607.07508）等；官方接口事实、发布方流程描述和教学抽象分开，SAO 全称/优化目标在本轮资料中未定义，保留为待核。

## 5. 使用边界

- 推理模型、API 字段、开放权重、benchmark、训练系统与发布方材料更新快；版本、模型 ID、预算、工具权限、数据、硬件和日期都会改变结果。论文/官方页面/发布方材料只支持各自公开条件，不构成目标系统性能、安全或合规保证。
- 正文教学数值、合成案例、状态转移示例和代码标注按已验证/静态审阅/未运行区分；本轮未运行新模型、未独立复现 2026 论文、未做公式/表格/Mermaid 目标平台渲染、未重建 PDF。
