# 去重、污染检测与记忆探针：来源证据（2026-11-30）

本文只记录本次精修核对的研究事实、来源版本和证据边界，不记录章节修改进度。

## 重复数据、筛选质量与训练预算

- **来源**：[Datasets, Documents, and Repetitions: The Practicalities of Unequal Data Quality](https://papers.neurips.cc/paper_files/paper/2025/hash/2aba6ec20299931d46ddeefd5ddcb442-Abstract-Conference.html)，NeurIPS 2025 正式论文与 PDF。
- **论文报告**：在其预训练数据和计算预算中，调整训练配方后，把强过滤数据重复最多十轮，能够胜过约十倍规模的较宽松数据只训练一轮。作者还在 DCLM-baseline 子集上比较不同文档重采样策略：7B 模型、138B token、22 项任务的 CORE 平均分分别为 duplicate-aware sampling 34.1、先全局去重再抽样 41.7、均匀抽样 44.4、保留重复次数至少 7 的文档后再去重 45.8。DCLM-baseline 是从 RefinedWeb 按 FastText 质量分筛选的前 10% 文档。
- **边界**：过滤比例、训练配方、模型、数据集和评测都绑定论文设置。文档重复次数可能同时反映内容频率和质量筛选偏好；分数不能推成“高频内容普遍更好”或“重复训练普遍优于扩大数据”。

## 文档内部的子文段重复与保留策略

- **来源**：[Scalable Frequency- and Length-Aware Subdocument Deduplication for Large Language Model Pretraining](https://arxiv.org/abs/2608.03089)，arXiv:2608.03089v1，2026-08-04 预印本；已核对 HTML 全文。
- **论文做法**：以自然边界切分子文段，做规范化精确哈希和分布式全局频次统计，再把重复发现与副本保留分开。保留预算同时考虑重复频次和片段长度：更多保留低频或较短片段，更强压缩高频或较长片段。作者抽查中，高频重复较多是网页模板、导航、版权、广告等；低频重复中则包含自然段落、引用和版本共享文本。
- **论文结果**：FineWeb-Edu 八项评测平均分为联合策略 52.90、Suffix-Array 基线 52.79、Keep-One 52.14；含代码网页五项平均分为联合策略 41.40、无额外子文档去重 37.98。训练使用 Hy-MT2-30B-A3B，36,000 步、约 294.9B token。
- **边界**：单篇 arXiv 预印本，结果绑定所用数据、模型、分段参数、tokenizer 和 benchmark。该方法支持“保留策略值得和检测器分开设计”，不提供通用的分段或频率阈值。

## 公开重复与误差审计

- **来源**：[Documenting Large Webtext Corpora: A Case Study on the Colossal Clean Crawled Corpus](https://arxiv.org/abs/2104.08758)，arXiv:2104.08758v2，2021-09-30。已核对本章需引用的 C4 过滤发现。
- **论文发现**：C4 的某条禁用词表规则对部分少数群体相关文本造成不成比例的排除，作者讨论了非裔美国英语和 LGBTQ+ 相关文本。
- **边界**：只描述该 C4 版本及其具体规则，不推出所有词表过滤都有相同影响。

## Benchmark 污染探针

- **DCQ**：[Data Contamination Quiz](https://aclanthology.org/2025.tacl-1.37/)，TACL 2025。用原始样本、三个词级扰动版本及“以上皆非”选项构成选择题，考察模型是否偏向原始措辞。该结果是措辞暴露线索，受扰动质量、选项位置和策略影响，不证明训练来源。
- **MIA**：[Does Data Contamination Detection Work (Well) for LLMs?](https://aclanthology.org/2025.findings-naacl.291/)，Findings of NAACL 2025。综述 50 篇研究，测试三类样本级成员推断假设；在论文采用的预训练数据条件下，检测结果可接近随机猜测，成员和非成员分布漂移也会削弱方法。不能据此否定所有成员推断方法。
- **Self-Critique**：[Detecting Data Contamination from Reinforcement Learning Post-training for Large Language Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ab003a4f85ecb1b7b1514ff539dc7395-Abstract-Conference.html)，ICLR 2026。论文基于 RL 后训练后输出熵分布趋于集中这一观察，提出检测策略坍缩信号；在受控的 RL-MIA 与多个模型任务中，报告 AUC 相对基线最高提升 30%。这是论文设置下的分类能力提升，不是自然语料污染率。
- **检测脆弱性**：[On the Fragility of Benchmark Contamination Detection in Reasoning Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a3860475ddbfb8c644c43f0dcd266b66-Abstract-Conference.html)，ICLR 2026。论文报告短暂 GRPO 可能隐藏 SFT 阶段已有的污染检测信号；对最终阶段 CoT 污染，若缺少非成员对照，检测方法可接近随机。边界限于该文实验场景，不说明所有训练和检测路线都会如此。
- **LaRA**：[Layer-wise Representation Analysis for Detecting Data Contamination in RL Post-Training](https://aclanthology.org/2026.findings-emnlp.690/)，Findings of EMNLP 2026。使用受控改写分析 RL 模型逐层表示的变化；论文数据构造涉及三个开源推理模型、每模型 30 个成员数学题和 30 个 AIME 2026 非成员题。需要内部表示访问，纯文本 API 无法直接复现；实验数字只说明对应的受控设置。

## Benchmark 刷新策略

- **来源**：[The Emperor’s New Clothes in Benchmarking? A Rigorous Examination of Mitigation Strategies for LLM Benchmark Data Contamination](https://proceedings.mlr.press/v267/sun25t.html)，ICML 2025，PMLR 正式页面。
- **论文报告**：在 10 个模型、5 个 benchmark、20 类更新策略和两种污染场景中，研究以题目级结果保真度和污染抵抗力评估题目改写/生成。没有一种保持原题语义的策略能在所有基准上显著提高污染抵抗力；改变语义的策略会牺牲结果保真度。
- **边界**：这不意味着 benchmark 更新无用；它说明刷新题目时必须同时测量测量一致性和抗污染能力，不能把题面变化本身视为可靠性证明。
