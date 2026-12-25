# 第十六册第6章搜索与 Tree-of-Thought：研究证据

研究日期：2026-12-03  
读者任务：理解多路径搜索如何表示状态、扩展和筛选候选，能沿一次搜索循环复走状态变化，并判断剪枝、环境反馈和额外计算的工程取舍。  
检索范围：本章涉及的 ToT、beam/prefix 搜索、MCTS/UCT、语言代理环境反馈、课程讲解和作者公开实现。关键词包括 `Tree of Thoughts BFS beam cost`、`Language Agent Tree Search environment reversion cost`、`UCT Monte-Carlo planning`、`MCTS lecture selection expansion simulation backpropagation`。

## 核心来源与支持边界

| 来源 | 本章采用的发现 | 支持范围与限制 |
| --- | --- | --- |
| Yao et al., [Tree of Thoughts: Deliberate Problem Solving with Large Language Models, arXiv:2305.10601v2](https://arxiv.org/html/2305.10601v2) | ToT 将连贯的中间 thought 组织为节点，可组合生成、评估、BFS/DFS、回溯和有限 frontier。原论文 Game of 24 设置中，GPT-4 CoT 为 4%，ToT、beam 宽度 5 为 74%；论文成本表报告该设置每例约 5.5k completion tokens、1.4k prompt tokens、$0.74。文中指出结果和成本依赖任务、提示、模型与搜索设置，也提到 ToT 可能比 CoT 消耗约 5—100 倍生成 token。 | 只支持原论文任务与实验配置。数字用于说明质量—成本需一起观察，不作为对其他模型或任务的预期。 |
| Yao et al., [作者公开 ToT 实现](https://github.com/princeton-nlp/tree-of-thought-llm) | 仓库公开提示、轨迹和任务代码，可核对论文实验怎样组织 thought 生成和选择。 | 代码仓库和配置不是通用生产方案，也不代表当前模型服务的接口或效果。 |
| Zhou et al., [Language Agent Tree Search, arXiv:2310.04406v3](https://arxiv.org/html/2310.04406v3) | LATS 将语言模型的动作生成、状态评价、环境观察和 MCTS 风格搜索串起来；状态包括输入、动作与观察序列。论文明确指出计算成本高于 ReAct/Reflexion 等简单提示，并假设环境能够恢复到较早状态。HotPotQA 的特定比较中，LATS 在 `k=10` 时成功搜索平均扩展 28.42 个节点，ToT 为 33.97 个，RAP 为 31.53 个。 | 节点统计及方法比较受论文任务、模型、候选数、harness 与成功条件限制；不能推广到所有检索或生产代理。环境回放/恢复是可执行搜索的前置条件，真实不可逆动作需要隔离或事务化。 |
| Zhou et al., [作者公开 LATS 实现](https://github.com/andyz245/LanguageAgentTreeSearch) | 官方仓库分别组织 HotPotQA、编程与 WebShop 实验，参数暴露了生成候选数、状态评价次数和迭代轨迹数等成本控制点。 | 仓库 `main` 是可变版本；只作实现结构与预算旋钮的案例，不作固定版本 API 合同或生产效果证据。 |
| Kocsis & Szepesvári, [Bandit Based Monte-Carlo Planning, ECML 2006](https://doi.org/10.1007/11871842_29) | UCT 将 bandit 上置信界用于大状态空间 MDP 的 Monte Carlo planning；论文的理论结论带有有限时域或折扣 MDP 等问题条件。 | 不能因语言评分代入了类似的 UCT 公式，就继承原论文的统计保证；价值噪声、动作成本、环境回放等都要单独处理。 |
| Berkeley CS188, [Monte Carlo Tree Search lecture, Spring 2025](https://inst.eecs.berkeley.edu/~cs188/archive/sp25/assets/lectures/cs188-sp25-lec25.pdf) | 课程图示把反复循环拆为 Selection、Expansion、Simulation、Backpropagation，并区分树策略和默认 rollout 策略。 | 作为教学结构参考，不能替代原始算法论文；课程也指出经典教学环境与真实环境在观测、动作、随机性和反馈成本上有差异。 |
| Hariri et al., [Test-Time Scaling in Reasoning LLMs: Inference Regimes, Evaluation, and Reproducibility, arXiv:2608.04001v2](https://arxiv.org/html/2608.04001v2) | 区分单轨迹 sequential scaling、完成候选后聚合的 leaf-level scaling，以及在候选未完成时按部分状态扩展/剪枝的 prefix-level scaling；实际方法可组合。 | 这是 2026 年的研究分类，适合命名预算施加位置；不是互斥的算法目录，也不是对每类策略效果的通用证明。 |
| Hart, Nilsson & Raphael, [A Formal Basis for the Heuristic Determination of Minimum Cost Paths](https://doi.org/10.1109/TSSC.1968.300136) | A* 按已付路径代价与剩余代价估计的合计量排序；最优性依赖原算法的代价与启发式条件。 | 语言模型过程分数若不是剩余成本估计，不能直接继承 A* 最优性。 |

## 本章教学与工程决定

- 水壶状态用来逐步说明状态、动作、转移、目标检查和搜索路径；它是确定性教学例子。
- 四里程碑合同案例沿用当前第4、5章正文的同一输入：每项 25,000 元、4 项中 3 项有验收记录、已验收金额 75,000 元；证据在第 2、5—8 页，输出是人工复核建议，`payment_authorized=false`。这是合成案例，页码和数字不代表真实合同。
- 为了讲清机制，ToT 段落使用宽度优先的教学伪代码，明确 ToT 是 thought 组织框架，具体 frontier 选择策略可不同；MCTS 段落走完一次 UCT 选择、扩展、模拟和回传，并明确解释最终独立检查。
- 搜索效果不能只报告 accuracy。必须分开比较正确候选生成、路径被剪、终局误选，并同时报告 token、工具调用、墙钟延迟、复核和风险口径。
- 本章 Python demo 使用预置候选，展示固定候选排序与 UCT 式分数；它不实现完整 MCTS。代码未改动、未运行，正文既有验证记录只作为历史记录。

## 未验证边界

- 本章 demo 不调用真实模型或真实工具，其准确率、token 数和成本全部是构造数据。
- 公式源码和本文链接可静态检查；本轮没有可用 Pandoc，PDF 构建与目标 PDF 公式视觉验收仍须环境恢复后执行。
- 搜索方法在具体业务中的性能和单位成功成本必须在目标模型、工具、环境快照及预算下重新测量。
