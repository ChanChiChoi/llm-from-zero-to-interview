# 合成数据基础方法与质量验证证据

检索日期：2026-12-01。此记录为第九册第七章正文重写核验的来源证据补充。仅记录来源能够支持的结论及适用边界；没有复现实验或运行论文代码。

## Self-Instruct：生成、过滤后再微调

- **来源：** Wang et al., “Self-Instruct: Aligning Language Models with Self-Generated Instructions,” ACL 2023，[arXiv 正式页面](https://arxiv.org/abs/2212.10560)。
- **阅读范围：** arXiv 摘要与论文元数据。
- **来源支持：** 论文的方法使用语言模型生成 instruction、input 和 output，再过滤无效或相似样本用于微调。作者报告，在其 GPT-3 设置下，Super-NaturalInstructions 上取得相对原模型 33 个百分点的绝对提升；另有针对新任务的人工评测。
- **边界：** 数字对应论文的 GPT-3、数据构造和评测设置，不代表任意 generator、student 或任务可复现相同提升。

## Evol-Instruct：逐步扩展指令约束

- **来源：** Xu et al., “WizardLM: Empowering Large Pre-trained Language Models to Follow Complex Instructions,” ICLR 2024，[arXiv 正式页面](https://arxiv.org/abs/2304.12244)。
- **阅读范围：** arXiv 摘要和版本元数据。
- **来源支持：** 作者从初始指令出发，逐步改写生成不同复杂度的指令，并使用这些数据微调 LLaMA；摘要报告了特定测试集上的人工评价和 GPT-4 自动评价结果。
- **边界：** 论文实验不能证明增加文字约束一定带来更高任务难度或训练收益；正文将“任务必须可完成且可验证”作为工程验收原则，而非论文的普遍定理。

## phi-1：教材风格数据及合成练习

- **来源：** Gunasekar et al., “Textbooks Are All You Need,” [arXiv 正式页面](https://arxiv.org/abs/2306.11644)。
- **阅读范围：** 摘要和训练配置概述。
- **来源支持：** 论文介绍 phi-1，一个 1.3B 参数代码模型，使用 6B tokens 的筛选网页数据和 1B tokens 的 GPT-3.5 合成教材与练习；摘要报告 HumanEval pass@1 为 50.6%、MBPP 为 55.5%。
- **边界：** 这是特定模型、代码任务和数据/训练配方的结果，不能外推为通用合成数据比例。

## 解释作为附加监督：Distilling Step-by-Step

- **来源：** Hsieh et al., “Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes,” [arXiv 正式页面](https://arxiv.org/abs/2305.02301)。
- **阅读范围：** 摘要中的方法描述、模型规模和实验结论。
- **来源支持：** 工作把 LLM 生成的 rationale 作为附加监督信号，并在四个 NLP 基准上报告了特定任务与模型条件下的结果；摘要介绍一个 770M T5 模型在某项基准使用 80% 数据时超过 few-shot PaLM 540B。
- **边界：** 这支持解释可作为某些任务的额外标签进行研究，不证明自然语言解释是忠实推理过程，也不证明该方法适用于任意数据集。

## 工具数据质量：Quality Matters

- **来源：** Iskander et al., “Quality Matters: Evaluating Synthetic Data for Tool-Using LLMs,” EMNLP 2024，[ACL Anthology 正式论文页](https://aclanthology.org/2024.emnlp-main.285/)。
- **阅读范围：** 正式摘要和 ACL 元数据。
- **来源支持：** 作者提出人工定义的正确性标准及基于上下文的模型评估，在两个工具使用基准上比较数据质量，并报告高质量数据训练的模型可以优于使用更多未验证数据训练的模型。
- **边界：** 结果绑定论文采用的两个基准、数据生成方式、评估器和训练条件；不直接给出其他项目的最优生成占比或过滤阈值。

## 软目标蒸馏：Distilling the Knowledge in a Neural Network

- **来源：** Hinton, Vinyals, and Dean, “Distilling the Knowledge in a Neural Network,” NIPS Deep Learning and Representation Learning Workshop 2015，[Google Research 论文页](https://research.google/pubs/distilling-the-knowledge-in-a-neural-network/)；[arXiv 页面](https://arxiv.org/abs/1503.02531)。
- **阅读范围：** Google Research 论文页和作者论文的摘要/开篇说明。
- **来源支持：** 论文将经典蒸馏描述为用复杂 teacher 产生的软目标训练较小 student；teacher 对多个候选的概率分布能提供比单个硬标签更细的监督信号。论文还讨论了温度和转移集。
- **边界：** 这是分类模型与当时实验设置下的经典蒸馏形式。LLM 的响应级监督、开放式生成和工具轨迹需要另行定义标签及验证方法，不能直接把分类蒸馏的实验结论外推过去。

## 递归生成与数据退化：Collapse or Thrive?

- **来源：** Kazdan et al., “Collapse or Thrive? Perils and Promises of Synthetic Data in a Self-Generating World,” [arXiv 正式页面](https://arxiv.org/abs/2410.16713)。
- **阅读范围：** arXiv 摘要中的任务设置及三类数据工作流结果。
- **来源支持：** 作者在多变量高斯估计、核密度估计和语言模型微调等设置中比较数据替换、累积等流程。摘要报告：连续用后续合成数据替换原数据的工作流在所研究设置中出现 model collapse；累积加入合成数据的流程在其设置中保持稳定。
- **边界：** 这些实验不支持“所有合成数据都会退化”或“累积混合一定稳定”的普遍结论。不同任务、生成器、筛选规则和采样策略仍需单独评估。

## 使用记录

以上来源支持章节中关于“生成后需要验证”“解释不等同于可验证正确性”“论文数字必须绑定其任务和训练设置”“监控合成反馈循环”等有限判断。AutoSynthData、AgoraBench、SCoRe、SynAE 和 teacher 行为特征传递的来源与范围记录见[合成数据与蒸馏专题证据](synthetic-data-distillation-practical-evidence-2026.md)。
