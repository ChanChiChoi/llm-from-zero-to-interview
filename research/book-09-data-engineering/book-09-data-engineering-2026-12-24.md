# 第九册数据工程：2026-12-24 补充核查

核查日期：2026-12-24。用途：为第九册本轮精修汇总 2026 年数据配比、质量过滤、去重/污染、领域与多模态数据、数据价值及版本治理的公开资料；以下按来源类型（会议/期刊正式论文、预印本、官方文档/标准、机构或厂商材料）记录条件与边界。本轮 WebSearch 接口返回 503，未新增未经核对的新数字；正文沿用的 2026 年资料均在前序章节精修中引用，本轮核对它们所在的章节、引用日期/版本与限制，并做结构统一和面试题补充。

## 1. 数据配比、排序与训练数据识别

- **Demystifying Data Organization（ACL 2026）**：研究样本排序/组织策略；结果绑定 author 模型、语料和训练设置。正文第 1 章用于区分比例与顺序，不写成通用训练配方。https://aclanthology.org/2026.acl-long.1262/
- **FastMix（ICLR 2026）**：用单个 proxy 联合优化模型参数与来源权重，并按验证反馈更新；论文预训练/SFT 结果不构成通用训练成本保证。第 5 章用于说明在线配比方法。https://proceedings.iclr.cc/paper_files/paper/2026/hash/01d845baaa31b1043e5f280592d57dc4-Abstract-Conference.html
- **Rethinking Data Mixture for LLMs（EACL 2026 Findings）**：综述离线启发式、算法优化、函数拟合与在线/min-max、online mixing law 等方法族；分类用于建立地图，不代表同一数据/预算上的直接比较。https://aclanthology.org/2026.findings-eacl.15/
- **Scaling Laws for Mixture Pretraining Under Data Constraints（arXiv 2605.12715）**：预印本，在特定多池/有限数据设置观察重复暴露与混合池；最优重复因子只适用于其模型、数据、预算和验证目标，不能当作通用 epoch 上限。第 5 章引用。
- **Position: The Data Provenance–Parametric Divide in Large Language Models（ICML 2026）**：立场论文，主张生成输出与来源证据分开；不是普遍适用的认证/审计标准。https://proceedings.mlr.press/v306/elangovan26a.html
- **Provable Training Data Identification for Large Language Models（ICML 2026）**：对集合级训练样本识别与错误发现率控制进行研究；不恢复完整数据血缘。https://proceedings.mlr.press/v306/liu26ft.html

## 2. 质量过滤、去重与污染检测

- **Removing Noise, not Finding Gold: Quality Filtering for Large-Scale Pretraining（arXiv 2510.00866v4）**：2026 年预印本，在 RedPajama-V2 / 350M 模型上比较 CQF 的参考集与筛选比例；下游任务改善不保证参考集语言建模同步改善。第 3 章引用。
- **跨语言质量分类器两项预印本**：Toward Cross-Lingual Quality Classifiers for Multilingual Pretraining Data Selection（arXiv 2604.20549v1）与 Adapting English Quality Classifiers for Multilingual LLM Pretraining Data Selection（arXiv 2610.11585v1）；测试语种/模型有限，部分增益接近种子波动，绝对阈值不可直接迁移。第 3 章引用。
- **Scalable Frequency- and Length-Aware Subdocument Deduplication for LLM Pretraining（arXiv 2608.03089）**：2026-08 预印本，按自然边界切分子文段、统计频次并按长度/频次分配保留份数；实验数字绑定 Hy-MT2-30B-A3B、36,000 步、约 294.9B token 和作者的 benchmark。第 4 章引用。
- **Detecting Data Contamination from Reinforcement Learning Post-training（ICLR 2026）与 On the Fragility of Benchmark Contamination Detection in Reasoning Models（ICLR 2026）**：研究 RL 后训练探针和推理模型对污染检测的规避/掩盖；数字与结论绑定其构造训练方式、模型和任务。第 4 章引用。https://proceedings.iclr.cc/paper_files/paper/2026/hash/ab003a4f85ecb1b7b1514ff539dc7395-Abstract-Conference.html ; https://proceedings.iclr.cc/paper_files/paper/2026/hash/a3860475ddbfb8c644c43f0dcd266b66-Abstract-Conference.html
- **LaRA: Layer-wise Representation Analysis for Detecting Data Contamination in RL Post-Training（Findings of EMNLP 2026）**：逐层表示信号研究；比较绑定三种开源模型、数学题和受控污染样本。https://aclanthology.org/2026.findings-emnlp.690/
- 既有 DCQ（TACL 2025）与 MIA 综述（NAACL 2025）继续作为方法边界参考，不当作线上自然污染率。

## 3. 领域数据、合成数据与多模态媒体

- **MathDebugger（EMNLP 2026）**：把题目成立性、答案正确性和错误类型分开标注，评估过程奖励/错误判断；基准不证明项目 verifier 已可靠。https://aclanthology.org/2026.emnlp-main.608/
- **医学语料记忆研究（Nature Communications，2026）**：比较医学语料继续预训练、公开 benchmark 微调与临床记录微调的记忆风险，含单一医疗系统约 13,000 份住院记录的案例；不能给出其他项目的统一记忆率或安全结论。https://pmc.ncbi.nlm.nih.gov/articles/PMC13434820/
- **AutoSynthData（ServiceNow/Hugging Face，2026）**：企业工具任务从 student 失败到任务生成、环境验证与训练的闭环；数字只适用于其 EnterpriseOps Gym / 模型配置。见第 7 章资料节。
- **HAVEN（arXiv 2605.19223v1，2026 预印本）**：帧、镜头、完整视频层级组织与摘要/时间推理/grounding 评估；不是所有视频任务的标准格式。https://arxiv.org/abs/2605.19223v1
- **Kairos（arXiv 2609.08755v1，2026 预印本）**：长视频空间/时间/动态细粒度标注数据集；用于说明持续事件和时间上下文，不代表生产统一标准。第 9 章引用。

## 4. 治理、诊断与文档

- **DebugLM（EMNLP 2026）**：学习式训练来源标签与测试时处理的研究方向；模型生成标签不等同于数据平台的血缘/事件记录，不能替代发布门禁。https://aclanthology.org/2026.emnlp-main.182/
- **Croissant 1.1**、W3C PROV、OpenLineage、Datasheets for Datasets、Model Cards、NIST AI RMF、GDPR Art.17 入口继续作为数据/模型文档、来源描述与删除流程参考；均为框架/原文入口，不证明本地版本已经合规或完整。来源链接见第 11 章资料节。
- **偏好/安全/多模态章节的 2026 引用**（如 AutoSynthData、HAVEN、Kairos、偏好分歧/位置偏差/FalseReject）沿用对应章节与 research 记录；正文只保留与其任务设置、分母和证据等级一致的部分。

## 5. 使用边界

以上论文/预印本/机构材料只支持各自数据、模型、训练预算、评测协议与统计条件下的结论；本轮没有独立复现其数字，也没有把基准分或厂商自报当作目标系统保证。数据库、许可证、隐私与删除问题仍需按实际来源、用途、法域和责任人判断。
