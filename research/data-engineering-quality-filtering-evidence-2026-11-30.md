# 数据清洗、过滤与质量评分：来源证据（2026-11-30）

本文只记录本次章节精修核对的研究事实、来源版本和适用边界，不记录章节修改进度。

## 分类器质量过滤（CQF）

- **来源**：[Removing Noise, not Finding Gold: Quality Filtering for Large-Scale Pretraining](https://arxiv.org/abs/2510.00866v4)，arXiv:2510.00866v4，2026 年版本。已核对论文 HTML 全文。
- **论文设置**：将 RedPajama-V2（论文记为 32T tokens）作为候选集，使用小型“高质量”参考集训练分类器并按分数筛选。主比较用 350M 参数模型评估下游 ARC-Easy 等任务，并对多个参考集和选择比例做比较。
- **可支持的结论**：较激进的分类器筛选在论文设置下通常改善部分下游任务表现；但在参考集上的语言建模损失不一定同步改善。论文也展示不同参考集会给筛选结果带来任务偏好，因此“更像参考集”不等于对所有任务都更好。
- **边界**：模型、语料、参考集、训练预算与任务均来自论文实验。不能据此推出通用质量分、通用阈值，或某个参考集在所有下游目标上都占优。

## 多语言质量标注（JQL）

- **来源**：[Judging Quality Across Languages: A Multilingual Approach to Pretraining Data Filtering with Language Models](https://aclanthology.org/2025.emnlp-main.449/)，EMNLP 2025，ACL Anthology 正式论文页与摘要。
- **论文报告**：将大语言模型的标注能力蒸馏为基于预训练多语言表示的轻量标注器；摘要报告 35 种语言的评估，并称其方法相对 FineWeb2 等启发式过滤提高了下游训练质量和数据留存率。
- **边界**：35 种语言的评估覆盖不能解释为每种语言都有同等规模的数据、训练消融或模型质量保证。工程部署仍需在目标语言切片上检查标签协议、分数排序、保留率和人工误差。

## 质量与毒性过滤的取舍

- **来源**：[A Pretrainer’s Guide to Training Data: Measuring the Effects of Data Age, Domain Coverage, Quality, & Toxicity](https://aclanthology.org/2024.naacl-long.179/)，NAACL 2024，ACL Anthology 正式论文页与 PDF。
- **论文报告**：研究比较 28 个从头预训练的 1.5B 模型，改变数据时间、质量/毒性过滤和领域组成。质量与毒性过滤对标准基准表现和有毒生成风险存在取舍；毒性过滤降低有毒生成，但论文测得毒性识别能力也会下降，部分其他任务表现随设置变化。
- **边界**：结论绑定其 C4/Pile 数据、过滤器、1.5B 模型和英文评测；毒性生成代理指标不等于完整的安全行为或拒答能力。

## 规则过滤的群体影响示例

- **来源**：[Documenting Large Webtext Corpora: A Case Study on the Colossal Clean Crawled Corpus](https://arxiv.org/abs/2104.08758)，arXiv:2104.08758v2，2021-09-30。
- **论文报告**：作者分析 C4 的组成和过滤影响，指出当时按禁用词表删除文档的过滤器对部分少数群体相关文本造成不成比例的排除，论文举例讨论非裔美国英语文本和 LGBTQ+ 相关文本。
- **边界**：这是对特定 C4 版本、特定词表和单一数据集的分析。它支持对规则过滤开展分群抽样和误删审计，不支持“所有词表都会产生同样偏差”的概括。

## 工具文档能证明什么

- **Dolma Toolkit**：[Ai2 官方文档](https://docs.allenai.org/training_data/dolma/index.html)将常见处理描述为 tag、可选 dedupe、mix/filter、tokenize 等阶段，列出预置标注器和可扩展组件。这说明该工具支持怎样组织管线，不证明所有项目都应采用同一顺序或同一过滤配方。
- **Presidio**：[官方文本匿名化文档](https://presidio.dataprivacystack.org/text_anonymization/)描述 Analyzer 检测和 Anonymizer 处理的组合方式，支持多种 recognizer 与 anonymization operator。工具文档不构成检测完整性的保证；“未命中”不能推出样本中没有个人信息。
