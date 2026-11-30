# 数据工程总览：来源证据

检索与复核日期：2026-11-27。

## 数据质量、规模与训练预算

- **Chinchilla / Training Compute-Optimal Large Language Models：** Hoffmann 等，arXiv:2203.15556。[论文摘要](https://arxiv.org/abs/2203.15556)。实际阅读摘要。论文在其 70M 至 16B+ 参数、5B 至 500B token 的实验范围内研究给定计算预算下的模型大小与 token 数，报告 compute-optimal 设置应共同扩展二者。正文把它用于说明参数量和 token 预算要共同设计，并明确其训练计算式是粗略估算，不是任意架构的精确配方。
- **Textbooks Are All You Need / phi-1：** Gunasekar 等，arXiv:2306.11644 v2。[论文摘要](https://arxiv.org/abs/2306.11644)。摘要报告 phi-1 为 1.3B 参数，使用 web 选取的“textbook quality”数据及 GPT-3.5 生成的教材/练习，并在 HumanEval、MBPP 上给出其特定设定的结果。正文将其作为代码任务数据设计案例，不外推为普遍预训练方案。
- **Demystifying Synthetic Data in LLM Pre-training：** Kang 等，EMNLP 2025，[ACL Anthology 正式页面](https://aclanthology.org/2025.emnlp-main.544/)。实际阅读摘要。研究使用统一 protocol 比较自然网页、改写文本、教材式合成文本及混合数据；报告合成数据的收益依模型规模、训练数据预算和下游域而异。正文以此强调比例不能跨设置照搬。
- **Data Mixing Laws：** Ye 等，ICLR 2025，[正式会议页](https://proceedings.iclr.cc/paper_files/paper/2025/hash/cc84bfabe6389d8883fc2071c848f62a-Abstract-Conference.html)。摘要支持用小规模混合训练拟合不同配比与验证表现的关系；论文报告 RedPajama 的 1B 参数、100B token 实验中，优化混合达到默认配比多训练 48% 步数时的相近表现。正文保留任务和训练条件限制，不将结果写为普遍生产收益。
- **Demystifying Data Organization for Enhanced LLM Training：** Dai 等，ACL 2026，[ACL Anthology 正式论文页](https://aclanthology.org/2026.acl-long.1262/)。实际阅读摘要和正式元数据。论文研究使用预计算样本分数组织预训练和 SFT 样本，并提出 STR、SAW 数据排序方法；正文只取“数据出现顺序也值得作为受控变量测试”的工程启发，不把其策略当成通用最优序列。

## 来源说明与血缘边界

- **Dataset Cards：** Hugging Face [官方 Dataset Cards 文档](https://huggingface.co/docs/hub/main/datasets-cards)。实际阅读当前页面。文档说明 README 卡片可描述数据集内容、偏差和公开元数据（如 license、语言、大小），便于用户理解和发现数据；正文将卡片界定为公开说明，不替代内部样本级 manifest、权限判断和 lineage。
- **Position: The Data Provenance–Parametric Divide in Large Language Models：** Elangovan 等，ICML 2026，[PMLR 正式论文页](https://proceedings.mlr.press/v306/elangovan26a.html)。实际阅读摘要。该文是立场论文，主张参数表示和流畅生成文本不能可靠充当事实来源凭证，并提出可引用性要求。正文引用其为“区分生成内容与来源证据”的研究主张，不将其表述为统一采用的审计标准或经验定律。
- **Provable Training Data Identification for Large Language Models：** Liu 等，ICML 2026，[PMLR 正式论文页](https://proceedings.mlr.press/v306/liu26ft.html)。实际阅读摘要。论文提出在所列参考数据、统计过程与错误发现率假设下进行集合级训练数据识别。正文据此提醒：识别研究可提供带不确定性的候选证据，但不能代替采集和处理时保存的完整来源链。

## 本章组织边界

本轮将上述材料用于复核公式适用条件、配比结果的迁移边界和 provenance 证据强度。未将各论文的算法细节扩展成总览章新小节，以免总览变成论文综述；采集、质量过滤、去重、配比、归因、版本等方法仍由本册后续章节主讲。


## 2026-11-30 来源复核

本轮按正文实际引用重新打开了下列一手来源；本节只补记可由公开页面直接支持的事实与边界，不记录章节审阅进度。

- [GPT-3 原论文摘要](https://arxiv.org/abs/2005.14165)：说明 175B 参数模型在提示中给出任务示例、无需参数更新即可进行 few-shot 评测。正文只用它说明规模与上下文示例的研究背景，不把它外推成数据采集配方。
- [Chinchilla 原论文摘要](https://arxiv.org/abs/2203.15556)：作者在其 70M 至 16B 以上参数、5B 至 500B token 的实验范围内比较模型大小与训练 token，报告给定计算预算下两者应共同扩展。正文强调范围限制，不采用跨架构通用比例。
- [Textbooks Are All You Need（phi-1）](https://arxiv.org/abs/2306.11644)：摘要列出 1.3B 参数模型、筛选的网页教材数据和合成教材/练习数据，并报告特定代码基准结果。正文仅将其作为任务匹配数据案例，不推导“所有语料都应教材化”。
- [Demystifying Synthetic Data in LLM Pre-training](https://aclanthology.org/2025.emnlp-main.544/)：正式 Anthology 页面核对论文身份和摘要；研究比较自然、改写、教材式生成与混合数据，结论需结合论文模型规模、预算和目标任务。
- [Data Mixing Laws](https://proceedings.iclr.cc/paper_files/paper/2025/hash/cc84bfabe6389d8883fc2071c848f62a-Abstract-Conference.html)：ICLR 正式页面确认 RedPajama、1B 参数、100B token 条件下的配比比较，以及“相当于默认配比多训练 48% 步数”的作者报告；该数字只属于论文设置。
- [Demystifying Data Organization for Enhanced LLM Training](https://aclanthology.org/2026.acl-long.1262/)：ACL Anthology 正式论文页确认其研究样本级评分驱动的数据组织/排序方法，支持把样本顺序作为实验变量；不支持复制其方法即得到通用最优顺序。
- [Hugging Face Dataset Cards 文档](https://huggingface.co/docs/hub/main/datasets-cards)：当前文档说明数据卡片可介绍数据内容、偏差、许可、语言和规模，便于发现与理解。它是公开数据集说明，不自动提供组织内部逐样本血缘、授权验证或删除执行证据。
