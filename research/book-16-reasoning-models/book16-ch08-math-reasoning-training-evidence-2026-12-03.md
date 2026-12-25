# 第十六册第八章：数学推理训练证据

- 核验日期：2026-12-03。
- 范围：数学训练样本的答案/步骤/来源标签、合成数据质量、PRM 评分与切分评估；面向初学者的实践解释，不把单一论文结果写成通用配方。
- 检索：web；检索词包括 `site:github.com/openai/prm800k PRM800K ratings -1 0 +1 annotator instructions`、`site:aclanthology.org/2025.findings-emnlp.1346 FLAMES fixed data generation budget problem coverage reliable solutions`、`site:aclanthology.org/2026.emnlp-main.608 MathDebugger correct questions erroneous questions error types process reward models`。直接打开并核对以下原始页面/论文；教学支架另参照 `写作规范/02-章节编写与正文教学.md` 和 `写作规范/参考资料/示例/大模型知识点锚点类型示例.md`。

## 来源与可支持主张

| 来源 | 本次核对内容 | 可支持主张与边界 |
| --- | --- | --- |
| Cobbe et al., [Training Verifiers to Solve Math Word Problems / GSM8K, arXiv v2](https://arxiv.org/abs/2110.14168v2) | arXiv 摘要与论文版本信息 | 介绍 GSM8K 的数据规模与研究设置；论文在其数据、模型和候选采样设置中发现 verifier 重排能提升结果。不能推出任意任务上 verifier 都有效。 |
| Lightman et al., [Let's Verify Step by Step, arXiv v1](https://arxiv.org/abs/2305.20050v1) | arXiv 摘要与公开数据仓库 | 过程监督与结果监督在作者的 MATH 设置中的比较；论文称过程监督模型在其代表性测试子集上达到 78%，并发布 800,000 个步骤级人工反馈标签。数字限于该论文的模型、split 和评测集。 |
| OpenAI, [PRM800K README](https://github.com/openai/prm800k/blob/main/README.md) | 公开 JSONL 样本及标签字段、答案 grading、split 说明；页面截至核验日显示仓库已归档只读 | 每行是一条完整解答，可有多个步骤标签；记录包括来源题、模型解答、步骤候选和人类标签、标注时间/标注者、generation 与质控信息。标签含 `-1/0/+1`，其中 `0` 表示不构成错误但没有推进；Phase 2 可在首次错误后停止标注。README 明示答案 grading 可能误拒或误收答案；其 MATH split 是非标准 split（使用了部分原 test 题作 train，剩余 500 题作 held-out eval）。这是一个数据设计实例，不是统一 schema 或推荐所有项目复制的 split。 |
| Seegmiller et al., [FLAMES, Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.1346/) | ACL Anthology 论文摘要与 PDF 搜索片段 | 固定生成预算下，论文报告保持更广问题覆盖比只保留可靠解答更有利；其实验比较了 12 个 data agents、6 种质量控制策略及特定生成模型和数据。这个结果不能解释为未经核验解答可直接作为 SFT 正向示范。 |
| Liang et al., [MathDebugger, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.608/) | ACL Anthology 论文摘要 | benchmark 有 2,000 条正确题目、2,000 条错误题目（四类细分错误）和 2,000 条答案（其中 610 条有错）；每条同时标正确性与错误类型。论文测了 14 个 LLM 和 3 个 PRM，报告细粒度错误分类仍困难。结论限于该文本基准及所测系统。 |
| Dontsov et al., [Out of Distribution, Out of Luck: Process Rewards Misguide Reasoning Models, EACL 2026](https://aclanthology.org/2026.eacl-short.31/) | ACL Anthology 论文摘要 | 论文在 7 个 LLM 上报告 PRM 对 instruct 数学模型有帮助，但对推理模型未改善且有时降低表现；这是其模型、任务和设置中的失败案例，支持按目标模型/输出风格验证 PRM，不支持 PRM 普遍有害。摘要还报告其对 Qwen2.5-Math-PRM 的特征分析中 80% 特征响应格式痕迹；正文不将此局部分析推广为所有 PRM 的结论。 |
| Sharma, [Scoring-Location Sensitivity in Process Reward Models, MathNLP 2026](https://aclanthology.org/2026.mathnlp-main.19/) | ACL Anthology 论文摘要 | 在其 800 道所选 ProcessBench 题目及两种评分位置策略中，三种 PRM 的最早错误判断有 10.4%–14.5% 不一致；另一个预先冻结的 400 题面板有 10.0%–14.3% 不一致。作者明确说明这是受控敏感性测量，不是自然分段器的发生率估计。支撑报告标记、分隔符、读分位置、映射与阈值的实践建议。 |

## 写作采用决定

- 水箱题作为数学训练主锚点：A 是答案和步骤均可用的正向示范；B 只有答案；C 终局答案正确但第一步算错。通过同一题连接样本 schema、SFT/PRM、数据筛选与迁移评估。
- `rating` 采用便于教学的字段呈现 `-1/0/+1`，并明确它不是对所有 PRM 训练的固定规范；二元交叉熵例子只用于“明确正确/明确错误”的简化子集，不把 `0` 自动并入错误类。
- 用 PRM800K 的公开记录展示真实标注需要保留的边界：中性/无进展标签、首次错误后的停止、标注质控、答案解析器误判和非标准 split。引用其 split 仅作审计提醒，不推荐复用它作为默认方案。
- 用 FLAMES 对“题目覆盖率”和“未经核验解答的正向监督”做区分；用 MathDebugger 支持问题/答案/错误类型需分开审计。
- 在 PRM 章节补入 2026 年的目标模型适配与评分位置敏感性证据；只描述具体研究设置，不把数字外推为行业平均水平。
- 现有来源支持实验数据、开源记录和模型评测，没有足够证据给出通用生产收益率或成本下降数字；正文按机制分析成本，并要求项目级评测。
