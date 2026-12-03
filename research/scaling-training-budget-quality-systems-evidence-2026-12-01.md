# Scaling 与训练论文的预算、质量和系统证据（2026-12-01）

## 参数、数据与训练计算

- Kaplan 等人的[Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)研究语言模型 cross-entropy loss 随参数、数据和训练计算变化的经验趋势；拟合与预测受原文模型、语料和训练范围限制。
- Hoffmann 等人的[Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)在给定训练计算预算下联合研究参数量与 token 数；论文训练 70M 至 16B 以上规模模型，以 Chinchilla 70B/更多训练数据与 280B Gopher 的相近计算预算作对照。该结论不是跨模型族和目标任务固定适用的参数/token 比例。
- Sardana 等人的[Beyond Chinchilla-Optimal](https://arxiv.org/abs/2401.00448)将推理需求加入模型/训练预算分析，并报告训练 47 个不同规模模型；其高推理请求量情景结果依赖论文的请求长度、质量目标、硬件利用率与成本假设。
- Snell 等人的[Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314)发现论文所研究的搜索/修订策略效果会随提示难度变化，并测试了按题目分配推理预算的方案；结论绑定作者的任务、模型和验证器。

## 数据质量、配比和合成数据

- [DoReMi](https://arxiv.org/abs/2305.10429)用小规模 proxy 模型估计预训练域权重，并在指定数据与模型设置下比较下游表现；不能外推成所有任务的默认配比算法。
- ICLR 2025 的[Data Mixing Laws](https://proceedings.iclr.cc/paper_files/paper/2025/hash/cc84bfabe6389d8883fc2071c848f62a-Abstract-Conference.html)报告在 RedPajama 的 1B 模型、100B token 设置中，预测混合配比优化达到与默认混合多训练 48% steps 相近的结果；该比例与目标 loss、语料和训练设置绑定。
- NeurIPS 2025 的[Scaling Laws for Optimal Data Mixtures](https://proceedings.neurips.cc/paper_files/paper/2025/hash/bc1d640f841f752c689aae20b31198c1-Abstract-Conference.html)在语言、多模态和视觉模型设置中研究域权重与 loss 预测；最优配比仍依赖目标域、规模和预算。
- EMNLP 2025 的[Demystifying Synthetic Data in LLM Pre-training](https://aclanthology.org/2025.emnlp-main.544/)报告超过 1,000 个模型变体和 100,000 GPU 小时的统一研究，并发现特定大数据预算下，约三分之一改写数据与自然网页混合达到相同验证 loss 的速度提高 5–10 倍；改写数据单独训练无同等收益，教材式生成数据在一些设置下导致下游退化。数字绑定其语料、生成方法、模型和训练预算。
- ICLR 2026 的[Scaling Laws Revisited](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d0c80a0c294a16190c8904b9809c5fba-Abstract-Conference.html)引入显式数据质量参数，并在可控噪声/覆盖率任务中测试质量变量和 loss 的关系。其质量 estimator 是论文定义的操作化指标，不是任意语料的通用质量分。
- 2026 年 10 月的[Rewriting Scaling Laws for Synthetic Data](https://arxiv.org/abs/2610.31867v1)是预印本，将改写文本生成的计算纳入模型，并分别研究 compute-limited 和 data-limited 假设；估计的最优改写比例随预算变化。结论绑定 seed corpus、rewriter、预算模型和目标 loss，使用项目应明确是否计入外部 rewriter 训练成本。

## 稳定性与分布式训练

- [The Role of Quantization in Loss Spikes](https://arxiv.org/abs/2610.38277)研究长程训练中的迟发 loss spike，并提出 LM head 输出/有限精度误差为其中一种机制；它是 2026 年预印本，不能作为所有训练 spike 的通用根因。
- [ZeRO](https://arxiv.org/abs/1910.02054)研究模型状态分片以降低每卡存储；状态分片会改变通信和重聚合路径，显存降低不代表端到端成本同比降低。
- [MegaScale](https://arxiv.org/abs/2402.15627)报告在 12,288 GPU 上训练 175B 模型的系统设计、MFU、通信重叠、straggler 处理和故障恢复；相关指标绑定作者集群、训练任务和测量边界，不能直接外推到其他系统。

## 使用边界

本章把这些论文用于说明预算变量、实验设计与证据边界，不把各论文的数字合并成跨模型的统一 scaling 规律。真实项目应同时核对目标任务、数据、训练计算、系统利用率和部署需求；教学场景和预算点不构成训练配方。

