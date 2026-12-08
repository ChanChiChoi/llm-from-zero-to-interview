# 第十六册第九章：代码推理与执行反馈研究证据

研究日期：2026-12-03。本文记录本章正文所用的公开研究事实、版本和支持边界；教学构造（`count_positive`、合同金额案例和成本演算）不是论文实验结果。

## 基准与候选生成

| 来源 | 已核实事实 | 可支持的正文主张 | 边界 |
|---|---|---|---|
| Chen et al., *Evaluating Large Language Models Trained on Code*, [arXiv v2](https://arxiv.org/abs/2107.03374v2) | HumanEval 有 164 道人工编写的 Python 函数题，平均每题 7.7 个单元测试；论文给出无偏 pass@k 估计。其执行环境使用 gVisor，并用 eBPF 防火墙限制出入网络。 | 函数级功能评估、候选池指标与不可信代码隔离可以分开讨论；测试通过是针对测试集的观察。 | 数据集规模、候选预算、模型和隔离实现均属于论文设置，不代表仓库工程或生产能力。 |
| Hendrycks et al., *Measuring Coding Challenge Competence With APPS*, [arXiv v3](https://arxiv.org/abs/2105.09938v3) | APPS 包含 10,000 道自然语言描述的 Python 编程题，任务难度从单行解到算法挑战。 | 说明从受限函数题扩展到更广的题面生成任务。 | 基准难度和测试质量跨度较大，不等同企业软件维护。 |
| Austin et al., *Program Synthesis with Large Language Models*, [arXiv v1](https://arxiv.org/abs/2108.07732v1) | MBPP 含 974 道面向入门程序员的任务，目标是从自然语言描述合成短 Python 程序。 | 说明短程序、入门题型是独立任务单位。 | 不能由其分数推断仓库级修复、部署或安全水平。 |
| Jimenez et al., *SWE-bench*, [arXiv v3](https://arxiv.org/abs/2310.06770v3) | 基准包含 12 个 Python 仓库中的 2,294 个真实 GitHub issue/PR 任务；任务要求在给定代码库中改动以解决 issue。 | 说明仓库任务的上下文、测试和改动范围区别于单函数合成。 | 成绩依赖数据版本、测试、环境和 agent scaffold，不能直接与函数级基准拼榜。 |
| Li et al., *Competition-Level Code Generation with AlphaCode*, [arXiv v1](https://arxiv.org/abs/2203.07814v1) | 论文描述大规模采样后按程序行为过滤候选，并强调训练数据与采样架构也是系统组成部分。 | 说明生成覆盖与后续过滤是不同环节。 | 竞赛任务、候选预算和评估流程不能直接当作仓库修复方案。 |

## 执行反馈、过程奖励与自我修复

| 来源 | 已核实事实 | 可支持的正文主张 | 边界 |
|---|---|---|---|
| Le et al., *CodeRL*, [arXiv v3](https://arxiv.org/abs/2207.01780v3) | 提出代码生成 actor 与预测程序功能正确性的 critic，并在推理时结合样例单元测试反馈和 critic 分数重新采样。 | 执行测试可以接入训练信号和候选细化。 | 属于该工作、模型和基准中的方法，不能据此声称通用生产效果。 |
| Chen et al., *Teaching Large Language Models to Self-Debug*, [arXiv v2](https://arxiv.org/abs/2304.05128v2) | 研究模型用 few-shot 示例检查执行结果并解释程序；论文在 Spider、TransCoder 和 MBPP 等任务上报告特定结果。 | 说明执行观察与解释可进入迭代修复。 | 论文设置不等价于有仓库写权限的 agent，也不证明模型自述根因是真实原因。 |
| Li et al., *CodePRM*, [Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.428/) | 收集思维步骤、相应代码片段和执行反馈，并以关联代码通过率的标签训练 PRM；推理时使用 Generate-Verify-Refine 管线。 | 说明步骤级代码反馈可以结合可执行结果。 | 步骤标签依赖代码片段、测试和执行反馈；不能证明文字轨迹完整表示模型内部推理。 |
| Wang et al., *StepCodeReasoner*, [PMLR 306 / ICML 2026](https://proceedings.mlr.press/v306/wang26gn.html) | 在代码中插入结构化打印式执行轨迹锚点，监督中间运行状态，并提出轨迹间、轨迹内两种粒度的 DG-GRPO。 | 说明具体执行状态可以作为中间监督对象。 | 正文只概述方法，不把作者报告的榜单成绩推广成跨任务保证。 |

## 性能反馈与形式规格

| 来源 | 已核实事实 | 可支持的正文主张 | 边界 |
|---|---|---|---|
| Jing et al., *RLPF: Reinforcement Learning from Performance Feedback for Code Generation*, [arXiv v1](https://arxiv.org/abs/2607.27271v1) | 该预印本以 Qwen3-32B 在 PerfCodeBench 的 306 个 family-disjoint 测试任务上评估；correct-and-runnable 从 11.1% 到 54.6%，CGRE 从 8.1% 到 38.6%；作者报告向 EffiBench-X 有 modest transfer。失败样本按执行进度排序，正确样本按任务基线与专家参考之间的相对效率排序。 | 代码反馈可分成“先到达正确、再优化性能”两段；相对性能指标避免直接跨任务比较原始秒数。 | 数据、模型、硬件、训练设置和任务都受论文配方约束；迁移结果有限，不能承诺一般收益。 |
| Ma et al., *SWE-Proof*, [arXiv v3，2026-11-23](https://arxiv.org/abs/2609.21190v3) | BenchProofer 从 SWE-bench Verified 构建 500 个形式验证任务。作者在 Claude Opus 4.8 的评估中报告，近三分之一测试通过补丁仍可找到反例；正确形式规格下解决率从 85% 到 95%；自动生成规格 56% 通过审计。论文把规格忠实性列为核心困难。 | 测试与形式规格提供不同强度的证据；证明程序满足规格仍取决于规格是否表达用户意图。 | 以上数字属于论文的模型、任务构造和证明环境；不能把形式证明简化为符合自然语言需求的保证。v3 已替代 v2 的旧摘要数字。 |

## 执行环境与静态检查

| 来源 | 已核实事实 | 可支持的正文主张 | 边界 |
|---|---|---|---|
| Docker, [Engine security](https://docs.docker.com/engine/security/) | 文档把内核 namespaces/cgroups、daemon 攻击面、容器配置和内核加固列为主要安全面；daemon 默认需要 root 权限，且暴露 Docker socket 或共享宿主机目录会带来高权限风险。 | 容器配置、挂载和 daemon 接口本身需要审计；容器不应被称为自动安全的任意代码执行器。 | 文档描述 Docker 的安全机制，不替代具体部署的威胁建模与隔离验证。 |
| Docker, [Seccomp security profiles](https://docs.docker.com/engine/security/seccomp/) | seccomp 是 Linux 内核系统调用限制机制；Docker 默认 profile 以 allowlist 方式限制部分系统调用。 | 系统调用限制可作为执行隔离的一层。 | seccomp 不是完整的文件、网络、资源和进程隔离方案。 |
| Python, [3.12 `ast` documentation](https://docs.python.org/3.12/library/ast.html) | `ast.parse` 可把 Python 源码解析成抽象语法树，节点可供程序遍历与转换。 | AST 可用于语法与静态规则筛查。 | “AST 解析不是沙箱”是由其文档职责与操作系统执行隔离之间的边界推得，不能以 AST 检查替代运行隔离。 |

## 教学构造与适用边界

- `count_positive(nums)`、公开样例遗漏零值、隐藏用例发现 `>= 0` 边界错误，均为本章人工构造的教学例子，不是基准结果。
- 四里程碑合同金额案例沿用本册前文已设定的教学数据；$3\times25{,}000=75{,}000$ 元只演示状态筛选、证据引用与算术，不是实际合同或付款记录。
- 候选成本、并行延迟、奖励权重和小样本 bootstrap 数字均为算术教学例子，不应解读为线上测量或通用配置。
- 对“安全状态先做硬门禁、再对合格候选排序”的说明属于工程设计建议，用于避免线性奖励抵消越权事件；具体门禁须由目标系统的风险模型决定。
