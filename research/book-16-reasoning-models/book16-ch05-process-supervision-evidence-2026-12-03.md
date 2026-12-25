# 第十六册第5章：过程监督研究证据

检索日期：2026-12-03

本记录只收录本章修订所需的新知识和来源证据。章节修改范围、状态与验收信息记录在对应 `progress/` 文件。

## 主要技术证据

### PRM800K：人工步骤标签

- 来源：Lightman et al., [Let's Verify Step by Step（arXiv v1）](https://arxiv.org/abs/2305.20050v1)；OpenAI [PRM800K 固定提交 `7ecc794` 的 README](https://github.com/openai/prm800k/blob/7ecc794703b2877f63226f2477a49b34f9b25163/README.md)。原始论文和官方数据仓库。
- 证据：论文报告 800,000 条步骤标签，分布在约 75,000 条解答、12,000 道 MATH 题；仓库说明一条 JSONL 记录对应一条完整解答，可含多步标签，并公开原始标签和标注说明。论文的标注类别为 positive、negative、neutral；neutral 用于有歧义或技术上成立但不适宜简单判正/负的步骤。仓库样例分别展示 `+1`、`0`、`-1`，并允许标注员标记无法判断；论文说明第二阶段只标到第一处错误为止。仓库页面显示于 2026-05-29 归档为只读。
- 使用边界：这些规模和协议只描述该 MATH 数据集及其研究设置。不能外推到其他领域，也不能把 neutral 强制折叠成通用的 0/1 标签。论文报告的效果应连同其候选生成器、数据和评估设置理解。

### Math-Shepherd：自动续写估计步骤价值

- 来源：Wang et al., [Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations（arXiv v3）](https://arxiv.org/abs/2312.08935)。原始论文。
- 证据：方法从一个中间步骤继续采样多个后续推理，以最终答案是否正确估计该步骤的潜在价值；论文区分“至少一次续写得到正确答案”的硬标签与正确续写比例的软估计。作者报告完成模型的能力会影响标签质量，自动标签存在噪声，生成续写需要额外计算资源；较强的完成模型可能修复错误前缀，较弱的完成模型可能无法完成正确前缀。
- 使用边界：该标签测量“从当前前缀出发，完成模型能否得到正确答案”，不等价于人类判断该步骤本身是否正确。论文中的 Mistral/GSM8K/MATH 结果只适用于其模型、数据和训练设置，不能写成普遍收益。

### ProcessBench：最早错误定位

- 来源：Zheng et al., [ProcessBench: Identifying Process Errors in Mathematical Reasoning（arXiv v4，ACL 2025）](https://arxiv.org/abs/2412.06559)。原始论文。
- 证据：基准包含 3,400 条主要来自竞赛和奥赛数学的人工标注样本；模型要指出最早出错步骤，或判断过程无误。论文报告多种已有 PRM 在更难数学题上的泛化仍有局限。
- 使用边界：这是数学步骤错误定位基准，不是通用企业推理质量、训练数据正确性或端到端收益的替代指标。

### PRMBench：细粒度步骤错误判断

- 来源：Song et al., [PRMBench: A Fine-grained and Challenging Benchmark for Process-Level Reward Models（arXiv v5，ACL 2025）](https://arxiv.org/abs/2501.03124)。原始论文。
- 证据：摘要报告 6,216 道题、83,456 个步骤级标签，评估 simplicity、soundness、sensitivity 等维度的细粒度错误检测能力。
- 使用边界：它与 ProcessBench 的样本、标签设计和指标不同，两者分数不能直接视作同一能力。其定位是过程模型评估，不能单独证明生产收益。

### MathDebugger：合成问答数据审计

- 来源：Liang et al., [MathDebugger: A Benchmark for Type-Aware Error Detection in Synthetic Math Data（EMNLP 2026）](https://aclanthology.org/2026.emnlp-main.608/)。ACL Anthology 收录的论文与 PDF。
- 证据：基准包含 2,000 道正确问题、2,000 道错误问题，以及 2,000 份答案标注，其中 610 份答案有错误；问题与答案还按细粒度错误类型标注。论文明确把这一任务定位为合成数学训练数据的问题/答案审计，并与步骤评估区分。
- 使用边界：MathDebugger 不等价于 PRM 步骤打分基准，不单独测量过程监督带来的下游收益。

## 教学组织参考

- 来源：Seyfi, [Reward Models, Deeper: Outcome Rewards, Process Rewards, Verifiers（LLM and VLM Course）](https://mseyfi.github.io/llm-vlm/posttraining/reward-models-deeper-outcome-rewards-process-rewards.html)。课程讲义。
- 借鉴内容：用同一问题对照 ORM 和 PRM，再把候选轨迹的局部分数接到整体排序、搜索、校准、reward hacking 和面试追问；课程还提供交互式例子与练习。
- 使用边界：该页面用于参考教学路径，不作为 PRM800K、基准规模或模型效果数字的证据；技术事实回到对应原始论文和官方数据仓库核验。
