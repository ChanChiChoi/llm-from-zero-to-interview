# 第七册第三章 Human Eval 实战补充证据

核验日期：2026-11-30 UTC。检索平台：网页搜索与来源页面。检索范围：人工评审与 LLM judge 的校准、偏好结果的人群差异、Bradley--Terry 排名稳健性，以及 OpenAI Evals 产品状态。先读取既有记录 research/book-07-evaluation-experiments/book07-human-eval-evidence-2026-11-26.md，本记录只补充本轮新增核验的材料，不重复其经典评估研究。

## 面向工程流程的评估实践

- **来源：** OpenAI, [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices)，官方 API 指南，2026-11-30 核对。
- **阅读范围：** “How to read evals” 与 “Design your eval process”。
- **来源支持：** 指南建议针对具体任务设计评估、让测试贴近真实任务分布、在开发过程中保留日志、在适用时自动评分，并用人工反馈校准自动评分；流程包括明确目标、收集数据、定义指标、运行对比并持续迭代。
- **证据边界：** 这是厂商工程指南，支持其公开建议，不是证明某一评估流程对所有任务都最优的对照实验。

- **来源：** OpenAI, [API deprecations](https://developers.openai.com/api/docs/deprecations)，官方弃用表，2026-11-30 核对。
- **阅读范围：** “Feature and endpoint deprecations”。
- **来源支持：** 页面将 Evals dashboard、API 和 eval workflow graders 列为只读，给出的 shutdown date 为 2026-11-30，并推荐迁移到 Promptfoo。
- **证据边界：** 这是会随产品变动的状态信息，只能代表核验时官方页面所列状态；不能据此推断 fine-tuning graders 或其他 Evals 相关功能具有相同状态。

## LLM judge 校准与 rubric

- **来源：** Anthropic, [Building strong safety evaluations](https://www.anthropic.com/research/building-strong-safety-evaluations)，Engineering，2026-11-13 发布，2026-11-30 核对。
- **阅读范围：** “Carefully calibrate your grader” 中关于任务说明、原子判据、长度与位置偏差、静默失败、人工标签校准的建议。
- **来源支持：** 该指南建议先让人工在看不到 grader 结论时独立标注样本，再比较人工与 grader 的一致情况和人工之间的一致情况；若专家之间都难以判断，应重新审视测量目标；若人工一致而 grader 不一致，应检查 rubric。指南还建议将 rubric 写得清晰、具体、尽量原子化，并测试候选顺序和长度是否影响评分。
- **证据边界：** 文章针对安全评测，属于 Anthropic 的公开工程实践建议。它支持校准步骤与检查方向，不提供适用于任意业务任务的统一一致率门槛或效果保证。

## 用户偏好的人群差异

- **来源：** Petrova et al., [Unpacking Human Preference for LLMs: Demographically Aware Evaluation with the HUMAINE Framework](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9c1bcfe6edf7e47d83d2e99492d851e4-Abstract-Conference.html)，ICLR 2026 官方论文摘要。
- **阅读范围：** 官方摘要。
- **来源支持：** 摘要报告研究收集了美国和英国 $23{,}404$ 位参与者的多轮自然对话数据，覆盖 $22$ 个群体、$28$ 个模型和五个人本维度；作者报告年龄是主要偏好分歧轴之一。Trust、Ethics、Safety 维度的 tie rate 为 $65\%$，Overall Winner 的 tie rate 为 $10\%$。
- **证据边界：** 结论绑定论文中的美英参与者、模型、任务和量表，不代表全球客户，也不说明高 tie rate 等同于模型安全。

## Bradley--Terry 偏好排名敏感性

- **来源：** Huang et al., [Dropping Just a Handful of Preferences Can Change Top Large Language Model Rankings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/92d777fb721936613b6444b07c4ffc18-Abstract-Conference.html)，ICLR 2026 官方论文摘要。
- **阅读范围：** 官方摘要。
- **来源支持：** 作者提出针对 Bradley--Terry 类排名的 worst-case preference deletion 敏感性分析，并报告在 Chatbot Arena 等平台数据上，删除极小比例偏好记录（示例为 $0.003\%$）即可改变榜首；该方法用于定位对排序影响最大的记录。
- **证据边界：** 这是最坏情况删点敏感性，不是随机抽样置信区间；它不证明被定位的票错误、低质量或受到操纵。它适合提出人工审查线索，不能替代数据质量评估。
