# 第七册污染检测与可信评估研究证据

首次核验日期：2026-11-26；相关一手论文页面复核：2026-11-30。记录支持第五章方法机制、工程做法和结论边界的来源。论文结果均绑定原研究的数据、模型、协议和可访问接口。

## 工程检测流程

### Benchmark n-gram 去重

- 来源：[EleutherAI lm-evaluation-harness decontamination 文档](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/decontamination.md)，访问版本为仓库 `main`，2026-11-26 查阅。
- 实现要点：按任务配置将评估样本转为 n-gram；扫描训练语料 n-gram；命中后可另行生成排除相关样本的 clean benchmark 指标。文档指出其实现对新 task 默认不启用，task 需提供 decontamination query 和启用配置。文档给出传统做法 8–13 gram，并为该 harness 说明使用 13-gram 的简化设置。
- 边界：n-gram overlap 是词面重合代理；字段选择、分词、长度与任务结构会影响命中；排除命中后的分数不能证明没有改写、答案或模板泄漏。文档中对 The Pile 的耗时属于其特定硬件/流程经验，不作为通用成本估算。

### MinHash/LSH 的工程流程

- 来源：[Hugging Face/BigCode MinHash walkthrough](https://github.com/huggingface/blog/blob/main/dedup.md)，访问版本为仓库 `main`，2026-11-26 查阅。
- 实现要点：先 shingling 与 MinHash 签名，再用 LSH 产生候选桶，之后校验候选相似度并决定保留/移除；文章明确提到候选关系和 Jaccard 相似度的非传递性，并建议结合目标数据检查结果。
- 边界：该说明主要讨论大规模训练语料去重，不能把其对训练效果的实践经验直接外推为 benchmark 污染判断规则。

### datasketch 版本行为

- 来源：[datasketch 文档](https://ekzhu.com/datasketch/)，当前显示版本 2.0.0，2026-11-26 查阅。
- 文档说明：MinHash 默认 permutation scheme 在 2.0.0 变更；旧 sketch/hash 值与新方案不兼容，需重建持久化签名/LSH 索引或显式采用 legacy 方案。
- 工程含义：检测结果需绑定库版本、签名参数与索引版本；升级算法实现后，旧索引不能默认为等价。

## 训练重合、行为信号和泛化差距

### 训练语料去重

- 来源：[Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)，ACL 2022。
- 研究涉及近重复检测、训练数据去重及其对记忆/评估重合问题的影响。
- 边界：论文方法和观察基于其训练语料与模型实验；去重结果并不定义企业 benchmark 的通用阈值，也不能证明某个闭源模型用过或没用过某条样本。

### Oren 等人的黑盒顺序检验

- 来源：[Proving Test Set Contamination in Black-Box Language Models](https://proceedings.iclr.cc/paper_files/paper/2024/hash/46e624c244cff669223d488defd4e835-Abstract-Conference.html)，ICLR 2024。
- 方法机制：利用可交换 benchmark 在无特定顺序暴露时，各排列应具有相同分布这一假设，比较 canonical 顺序与随机打乱顺序的序列概率；论文给出相应假设下的 false-positive guarantee。
- 边界：它检测的是与公开排列有关的一种特定暴露信号，需要可用的序列 log-probability；普通文本生成 API 不一定具备该接口。不能外推为所有题面、答案和训练阶段污染检测器。

### ConStat

- 来源：[ConStat: Performance-Based Contamination Detection in Large Language Models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/a7f89793b9e6f8c6568dbbb6ff727b9b-Abstract-Conference.html)，NeurIPS 2024。
- 方法机制：作者将污染视为 benchmark 上无法推广的性能优势，比较主 benchmark 与参考 benchmark（包括同任务、改写或合成样本）并使用参考模型建立性能关系。
- 边界：估计依赖参考模型、样本质量、难度和 runner；它检测的是不能迁移的分数优势，不直接证明训练文件里出现了某题。

### PaCoST

- 来源：[PaCoST: Paired Confidence Significance Testing for Benchmark Contamination Detection in Large Language Models](https://aclanthology.org/2024.findings-emnlp.97/)，Findings of EMNLP 2024。
- 方法机制：为原样本构造分布匹配的 counterpart，比较模型对原始 benchmark 和 counterpart 的置信度，并作配对统计检验。
- 边界：依赖改写语义/难度保持及置信度信号可用；显著差异不定位训练信息来源，自报 confidence 也不等于准确概率。

### 基准水印

- 来源：[Detecting Benchmark Contamination Through Watermarking](https://arxiv.org/abs/2502.17259)，2025；[Meta 研究说明](https://ai.meta.com/research/publications/detecting-benchmark-contamination-through-watermarking/)，2025-02-24。
- 研究设置：在发布前用带水印的模型改写 benchmark，再通过受控训练后的残留信号检测；Meta 页面报告从头训练 1B 模型、10B tokens，并在 ARC-Easy/ARC-Challenge/MMLU 上研究。ARC-Easy 的例子为受控设置中性能提升约 5% 时 p-value 为 (10^{-3})。
- 边界：属于前瞻发布治理；数字绑定受控实验，不代表任意规模、数据处理链或模型都能检测。

### AntiLeakBench

- 来源：[AntiLeakBench: Preventing Data Contamination by Automatically Constructing Benchmarks with Updated Real-World Knowledge](https://aclanthology.org/2025.acl-long.901/)，ACL 2025；ACL Anthology 页面于 2026-11-30 复核。
- 方法机制：从时间更新的现实知识中构造问题和支持材料，以面向模型知识 cutoff 的更新事实降低旧知识复用风险。
- 边界：论文关注 QA 和自动化构造；新事实是否进入模型后训练、RAG 或评估反馈仍须单独核查，自动构题也需验证来源和问题质量。

### 检测假设综述

- 来源：[Does Data Contamination Detection Work (Well) for LLMs? A Survey and Evaluation on Detection Assumptions](https://aclanthology.org/2025.findings-naacl.291/)，Findings of NAACL 2025；ACL Anthology 页面于 2026-11-30 复核。
- 研究范围：综述 50 篇论文、归纳 8 类假设，并对其中三类成员推断假设作案例分析；论文报告所选预训练数据案例中相关 MIA 接近随机猜测，且分布漂移会影响方法表现。
- 边界：结论限于该综述的筛选和实验案例，不代表成员推断在所有模型和数据上都无效。

### Data Contamination Quiz（DCQ）

- 来源：[Data Contamination Quiz: A Tool to Detect and Estimate Contamination in Large Language Models](https://aclanthology.org/2025.tacl-1.37/)，TACL 2025；ACL Anthology 页面于 2026-11-30 复核。
- 方法机制：把原题与词级扰动版本制成多选识别题，并用位置偏差测量/调整来估计所选分区中的逐字暴露信号；论文目标是降低对训练文本和模型权重的依赖。
- 边界：检测协议面向原文措辞记忆，不覆盖所有概念、答案或解法暴露；位置、扰动质量和模型适配都会影响识别结果。

### RL 后训练污染信号

- 来源：[Detecting Data Contamination from Reinforcement Learning Post-training for Large Language Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ab003a4f85ecb1b7b1514ff539dc7395-Abstract-Conference.html)，ICLR 2026。
- 方法机制：Self-Critique 利用 RL 训练后输出熵/推理路径的变化；RL-MIA 用于构造相关实验。论文摘要报告其在所测模型和污染任务上相对基线最高约 30% AUC 提升。
- 边界：数字绑定其模拟污染、模型和任务；不能推广为闭源模型 API 可用的统一检测器。

- 来源：[On The Fragility of Benchmark Contamination Detection in Reasoning Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a3860475ddbfb8c644c43f0dcd266b66-Abstract-Conference.html)，ICLR 2026；官方会议页面于 2026-11-30 复核。
- 研究提示：在论文所测污染和训练条件中，短程 GRPO 可遮蔽多数检测方法依赖的信号；某些 CoT 污染设置中的检测表现接近随机。
- 边界：结论针对论文中的训练方式和任务，不等于所有 RL 或推理模型都会隐藏污染信号。

- 来源：[LaRA: Layer-wise Representation Analysis for Detecting Data Contamination in RL Post-Training](https://aclanthology.org/2026.findings-emnlp.690/)，Findings of EMNLP 2026。
- 方法机制：分析受控扰动下逐层表示的敏感性、方向变化和局部刚性，并聚合层级指标。
- 边界：实验依赖可访问的模型内部表示与研究设定，不适用于只提供文本生成接口的闭源 API。

### Preference leakage

- 来源：[Preference Leakage: A Contamination Problem in LLM-as-a-Judge](https://openreview.net/forum?id=grIvSXVJ65)，ICLR 2026。
- 研究范围：分析合成数据生成器和 judge 之间的同一模型、继承关系及同家族关系，并在论文多个模型/benchmark 设置中报告相关学生模型偏好现象。
- 边界：支持把数据生成器、学生模型与 judge 的血缘关系纳入审计；不证明所有同家族 judge 都必然偏向某个模型。

## 方法选择结论

不同检测器分别依赖数据快照、模型概率、模型置信度、可构造参考题、发布前数据控制或内部表示访问。它们输出的也分别是文本重合、某类行为信号、无法迁移的成绩差或水印残留。项目报告应保留方法、样本、阈值、接口与分母，不把这些输出合并成一个无定义的“污染率”。
