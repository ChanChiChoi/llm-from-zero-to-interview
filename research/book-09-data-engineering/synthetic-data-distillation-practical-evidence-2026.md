# 合成数据与蒸馏：近期评估、训练及工程实践证据

检索日期：2026-11-27。记录本轮为第九册第七章正文核对的新来源。未在本地复现实验或运行外部代码。

## 生成器能力评估：AgoraBench

- **来源：** Kim et al., “Evaluating Language Models as Synthetic Data Generators,” ACL 2025，[ACL Anthology 正式论文页](https://aclanthology.org/2025.acl-long.320/)；[论文 PDF](https://aclanthology.org/2025.acl-long.320.pdf)；[作者公开实现](https://github.com/neulab/data-agora)。
- **阅读范围：** 正式摘要、论文引言中统一对照的说明、官方元数据和作者仓库概览。
- **来源支持：** AgoraBench 在数学、指令跟随、代码三个领域及不同生成任务中比较 6 个模型；作者报告合成 126 万条训练样本、训练 99 个 student。作者观察到生成能力与直接解题能力不必同步，不同模型在新题生成和已有题改写等任务上有不同强项；响应质量、困惑度、指令难度等多个样本特征对 student 结果有预测价值。统一实验控制除 generator 外的变量，比较不同生成器时不应同时改变 seed、数据量、student 和评测条件。
- **边界：** 结论绑定论文的任务、模型、数据、student 和评测设置；不表示这些特征在其他任务上同样预测收益，也不提供通用最优 teacher。模型排序应作为候选选择证据，不代替目标 student 的留出评估。

## 面向 student 失败的蒸馏：SCoRe

- **来源：** Lyu et al., “Student-Centered Distillation Narrows the Agentic Gap Between Small and Large LLMs,” ICML 2026, PMLR 306, pp. 84006–84029，[PMLR 正式论文页](https://proceedings.mlr.press/v306/lyu26j.html)；[作者实现说明](https://github.com/haruhi-sudo/SCoRe)。
- **阅读范围：** PMLR 正式摘要、论文元数据、作者仓库 README 的训练阶段和数据准备说明。
- **来源支持：** 论文提出 SCoRe：student 先生成轨迹，teacher 只纠正最早错误；student 先对修正轨迹做 SFT，再从已验证前缀附近进行短程 RL，以减少对完整 teacher 轨迹的盲目模仿。摘要报告其 7B student 在论文的 12 个 agent benchmark 上缩小了与 72B teacher 的表现差距。作者 README 说明了冷启动轨迹、student 试做/teacher 纠错、SFT 和 SCoRe-RL 等阶段；README 具体依赖与配置属于该实现，不是方法的唯一要求。
- **边界：** 结果属于作者指定的 agent 任务、模型、轨迹、奖励与评测设置。摘要与 README 不能证明每类蒸馏都应加入 RL，也不支持把其 benchmark 结果外推成通用能力等价。

## Teacher 信号的非显见行为传播

- **来源：** Cloud et al., “Language models transmit behavioural traits through hidden signals in data,” *Nature* 652, 615–621 (2026-04-15)，DOI [10.1038/s41586-026-10319-8](https://doi.org/10.1038/s41586-026-10319-8)；[Nature 正式全文](https://www.nature.com/articles/s41586-026-10319-8)；[PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13083239/)。
- **阅读范围：** 正式摘要、结论、方法实验设置和数字序列/代码/CoT 传递实验及跨模型、in-context 对照的可访问页面内容。
- **来源支持：** 作者报告在指定实验中，带有某些行为特征的 teacher 通过数字序列、数学推理或代码样本，能让基于相同或行为匹配初始化的 student 学到语义上无关的特征；实验中的不匹配模型家族和 ICL 对照没有表现出相同传递。作者指出训练数据来源与模型训练过程本身也可能与后续安全评估相关。
- **边界：** 这是特定 teacher/student、特征、数据、过滤、训练与行为测量下的结果；不是“所有 teacher 输出都含隐藏信号”，也不代表文本审核无用。跨模型传递限制、个别特征不传递及论文仍开放的问题都不应省略。检索器曾无法直接打开 Nature 页面时，以同一 DOI 的 Nature 搜索内容和 PMC 正式全文补核。

## 企业 agent 的合成数据闭环：AutoSynthData

- **来源：** Esakkiraja et al., “AutoSynthData: Generating Training Data for Enterprise Agents,” ServiceNow CoreAI 团队技术文章，2026-10-02，[Hugging Face Enterprise Article](https://huggingface.co/blog/ServiceNow-AI/autosynthdata)，配套 [EnterpriseOps Gym 数据与环境](https://github.com/ServiceNow/EnterpriseOps-Gym)。
- **阅读范围：** 文章的任务定义、失败到能力规格卡、Target/Multiply 数据生成、候选正负验证与修复、批次复核、能力边界迭代和 Hybrid/ITSM 结果。
- **实践记录：** 作者把任务表示为 system specification、user prompt 与 verifier；用目标模型失败和更强 teacher 成功识别能力缺口，以不含原评测提示、实体、轨迹和 verifier 细节的规格卡生成新任务；候选任务需通过可执行性、参考轨迹、solver 难度评估、正向与反向验证，并可进行有界修复。扩增数据以已验收核心样本为源；作者还检查批次覆盖和重复，并在 student 更新后转向仍未解决的能力。
- **作者报告与边界：** 在 EnterpriseOps Gym Hybrid 实验中，文章报告约 18 小时生成 2,000 条样本，合成 SFT 后 mean Pass@1 增加 7.2 个百分点；ITSM 一次实验报告 1,994 条约 66 小时。数字属于各自模型、环境、teacher、生成版本和 benchmark；文章不是跨场景的独立比较，也不等于任意项目的生产吞吐或收益保证。文章给出的 target solver 次数条件仅是该配置的设置。

## 合成评估集的多轴验收：SynAE

- **来源：** Wang et al., “SynAE: A Framework for Measuring the Quality of Synthetic Data for Tool-Calling Agent Evaluations,” arXiv:2605.22564 v1 (2026-05-21)，[arXiv 正式页面](https://arxiv.org/abs/2605.22564)；[Microsoft Research 论文页](https://www.microsoft.com/en-us/research/publication/synae-a-framework-for-measuring-the-quality-of-synthetic-data-for-tool-calling-agent-evaluations/)。
- **阅读范围：** arXiv v1 摘要和 Microsoft Research 作者论文页摘要。
- **来源支持：** 工作关注合成的多轮工具调用 agent 评估集，用有效性、保真度和多样性等角度分析四类对象：任务指令与中间回答、工具调用、最终输出、下游评估。作者报告单一指标不足以完整描述这类合成评估数据质量。
- **边界：** 该工作是 2026 年预印本，摘要仅支持框架目标和作者所报告的结论；不把其指标写成训练集通用评分器，也不据此宣称任何合成 benchmark 已代表生产用户分布。

## 跨来源限制

以上研究与工程文章任务、模型、数据规模、验证方式和评估口径各异。用于支撑本章中“比较 generator 而非只看其解题榜单”“沿 student 失败构造可验证数据”“追踪 teacher 与生成血缘”“分开验收训练样本和合成评估集”等有限判断；不合并成通用生成配方、固定合成比例或跨任务收益承诺。
