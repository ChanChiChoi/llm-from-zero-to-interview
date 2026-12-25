# 第十六册第7章推理时计算扩展：研究证据

研究日期：2026-12-03  
读者任务：能把一次模型请求拆成候选生成、验证、搜索、工具调用和停止决策；在同一任务与预算口径下比较最终质量、延迟和单位成功成本。  
检索范围：推理时计算的逐题分配、重复采样、验证器选择、pass@k、PRM 引导搜索和公开实现经验。对正文数值主张优先使用论文固定版本，对实验工作流补充作者团队的公开实践说明。

## 核心来源与支持边界

| 来源 | 本章采用的发现 | 支持范围与限制 |
| --- | --- | --- |
| Snell et al., [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters, arXiv:2408.03314v1](https://arxiv.org/abs/2408.03314v1) | 在论文指定数学任务、模型和过程验证设置中，策略效果随题目难度变化；作者报告逐题 compute-optimal 分配相对 Best-of-N 基线可取得超过 4 倍的预算效率。 | 只支持原实验中的任务、模型、难度分组和计算口径；不推出相同路由规则适用于代码、合同或线上延迟目标。 |
| Brown et al., [Large Language Monkeys: Scaling Inference Compute with Repeated Sampling, arXiv:2407.21787v3](https://arxiv.org/abs/2407.21787v3) | 在 SWE-bench Lite 的一个实验设置中，DeepSeek-Coder-V2-Instruct 从每题 1 个样本增加到 250 个样本时，解决比例从 15.9% 到 56%；论文也区分候选覆盖和选择能力，并观察到没有自动 oracle 时投票及 reward model 选择会遇到瓶颈。 | 所报结果限于该模型、benchmark、样本生成协议和测试 oracle；覆盖率不是实际系统必然交付率。 |
| Hariri et al., [Test-Time Scaling in Reasoning LLMs: Inference Regimes, Evaluation, and Reproducibility, arXiv:2608.04001v2](https://arxiv.org/abs/2608.04001v2) | 将推理计算描述为单轨迹延长、完成候选后聚合、未完成前缀搜索三类位置，并强调协议和预算口径会影响跨研究比较。 | 分类用于解释计算发生位置，可组合，不是互斥算法清单或效果排序。 |
| Zhai et al., [Adaptive Test-Time Compute Allocation for Reasoning LLMs via Constrained Policy Optimization, arXiv:2604.14853v1](https://arxiv.org/abs/2604.14853v1) | 将逐题分配建模为准确率最大化并受平均计算预算约束；在 MATH、GSM8K 和指定模型上报告与固定/启发式预算的匹配预算实验。 | 实验域是指定数据集和模型；不能证明同一 allocator 可迁移到代码、合同、成本函数或 SLA。 |
| Hugging Face H4, [Scaling Test-Time Compute with Open Models](https://huggingface.co/spaces/HuggingFaceH4/blogpost-scaling-test-time-compute) | 作者团队说明了固定模型、过程奖励模型和 MATH-500 后，逐档改变每题生成预算与搜索策略，并用 5 个随机种子观察波动；公开配置包括 Llama 3.2 1B、8B PRM 和每题 1—256 次生成。其流程把候选步骤送入 PRM，按搜索策略扩展，终止后再对完整候选排序。 | 属于作者公开实验说明，不是独立复现或生产案例；模型、PRM、任务和预算仅支持该实验。页面位于可变 Space，引用时不视为稳定 API。 |
| Chen et al., [Evaluating Large Language Models Trained on Code, arXiv:2107.03374v2](https://arxiv.org/abs/2107.03374v2) | 给出 HumanEval pass@k 的无偏估计，用候选中通过测试的样本数估算抽取 k 个样本至少命中一个通过解的概率。 | 该指标描述候选覆盖并依赖代码测试 oracle；不等价于实际选择器准确率。 |
| Cobbe et al., [Training Verifiers to Solve Math Word Problems, arXiv:2110.14168v2](https://arxiv.org/abs/2110.14168v2) | 展示 GSM8K 上先生成多条解答、再由训练 verifier 选候选的实验路线。 | 论文中的模型、训练数据、候选和任务设置限制了可推广范围；不能假设 verifier 在新任务中仍能正确排序。 |
| Wang et al., [Self-Consistency Improves Chain of Thought Reasoning in Language Models, arXiv:2203.11171v4](https://arxiv.org/abs/2203.11171v4) | 支持通过多条推理路径的终局聚合改善论文中特定任务的结果。 | 不说明开放式主观任务必然存在可用多数答案；候选相关性和答案归一化需单独评估。 |
| Yao et al., [Tree of Thoughts: Deliberate Problem Solving with Large Language Models, arXiv:2305.10601v2](https://arxiv.org/abs/2305.10601v2) | 支持将中间 thought 作为搜索节点并使用生成、评估和搜索组织额外推理计算。 | 论文实验任务与提示限制效果外推；算法与成本细节由第六章讲解，本章只引用其预算位置。 |

## 本章教学与工程决定

- 用同一份四里程碑合同贯穿预算、验证和路由：4 项、每项 25,000 元，3 项已有验收记录，1 项待验收；助手只能准备人工复核材料，`payment_authorized=false`。这是教学构造，页码和金额不是实际合同证据。
- 用代码任务说明候选覆盖与选择准确率不同，用合同任务说明额外预算还受证据、版本、权限和人工复核约束。
- 公式先由手算例子提出问题，再用于概括关系。预算向量、成本、质量曲线、覆盖概率、边际收益、路由和停止条件都明确变量所代表的请求动作或资源。
- 评测比较固定模型、数据、候选生成和验证器；每个预算点报告候选覆盖、最终选择、延迟、成本及 hard slice。并行和串行策略不能只用 token 数互相比照。
- 本章 Python demo 维持原有固定教学数据和代码；本轮未执行代码。正文中的预测输出与 2026-11-12 的历史验证记录保留为历史状态，不视为本轮复验。

## 未验证边界

- 本章自建质量曲线、成本权重、六条 toy 请求和合同数值均为教学数据，不是模型或生产系统测量结果。
- 各论文结论只能在其模型、数据、采样/搜索协议、verifier 和预算定义内成立；迁移到目标业务必须重新评测。
- 本轮静态核对 Markdown 结构、公式源码、链接和示例前后一致性；PDF 公式视觉效果仍需由本地 PDF 工具链验收。
