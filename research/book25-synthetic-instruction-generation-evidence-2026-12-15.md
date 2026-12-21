# 第25册合成指令生成：Self-Instruct 与 Evol-Instruct 证据

## 研究问题与范围

本记录核对两类从少量指令种子扩充后训练样本的方法：Self-Instruct 的迭代任务生成，以及 WizardLM 的 Evol-Instruct 指令演化。目标是为客服流程项目设计可运行、可审核的数据候选支线；不复现论文规模实验，也不据论文结果预测本项目收益。

检索与阅读日期：2026-12-15。主要来源为原始论文及其正式会议版本。

## Self-Instruct

Wang 等人的 Self-Instruct 从少量人工种子任务开始，迭代生成新任务指令，再为指令生成输入/输出实例，对任务类型作区分，最后过滤低质量或相似记录；保留的数据再用于监督微调原始模型。论文中的实验种子集为 175 个任务，生成并过滤后报告 52,445 条指令和 82,439 条实例。论文将生成数据的任务有效性、输入适切性和输出正确性分开抽样评审：随机取 200 条指令、每条取一个实例，由一位作者标注；有效指令为 92%，输入适切为 79%，输出正确且可接受为 58%，三部分都有效为 54%。这些比例仅描述论文所用 GPT-3、抽样和评审设置，不能作为其他模型或本项目的质量预期。

原论文的去重/过滤包括与现有指令的 ROUGE-L 相似度阈值、特定关键词排除、实例完全重复及同一输入对应不同输出的检查，以及长度和输出重复输入等启发式。具体阈值属于论文实现选择；项目应记录自己的筛查合同，不能把 0.7 直接当成普适阈值。论文也指出该方法依赖模型已有能力，罕见使用场景可能更脆弱。

来源：

- Yizhong Wang et al., [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://aclanthology.org/2023.acl-long.754/), ACL 2023。方法、过滤和人工质量抽查见论文第 2.2、3.3 与第 8 节；原始论文结果不代表本项目实测。
- 论文 PDF：[ACL Anthology PDF](https://aclanthology.org/2023.acl-long.754.pdf)。

## Evol-Instruct

Xu 等人的 WizardLM 论文将 Evol-Instruct 组织为 Instruction Evolver 与 Instruction Eliminator。演化分为两类：in-depth 对原指令增加约束、深化任务、具体化要求、增加推理步骤或复杂化输入；in-breadth 则由原指令启发，生成同领域但更长尾的新任务。论文流程会为演化后的指令生成响应，再检查演化是否失败；论文举出的失败线索包括没有新增信息、难以产生有效响应、只剩无意义内容、或把改写提示词中的控制文字泄漏进结果。作者还强调逐步增加难度，避免把样本改得不合理或过度复杂。

这些组件说明“生成更难的题”还需要失败淘汰和可回答性检查；它们不证明自动评审足以替代业务审核。论文公开的基准/模型比较绑定其模型、数据和评测条件，不能外推到客服流程项目。

来源：

- Can Xu et al., [WizardLM: Empowering Large Language Models to Follow Complex Instructions](https://proceedings.iclr.cc/paper_files/paper/2024/hash/82eec786fdfbbfa53450c5feb7d1ac92-Abstract-Conference.html), ICLR 2024。演化器、操作类别、逐步升级和淘汰流程见正式论文第 3 节；评估限制见结论部分。
- [ICLR 2024 正式论文 PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/82eec786fdfbbfa53450c5feb7d1ac92-Paper-Conference.pdf)。

## 证据边界与适用条件

- Self-Instruct 的抽样审核把 instruction、input、output 分开判断，且该论文报告的三类有效比例明显不同。这支持在新项目里把任务成立性、输入适切性和输出正确性分开检查；论文比例本身不能当作新项目质量门槛。
- Self-Instruct 的 ROUGE-L 阈值、关键词过滤和启发式检查，以及 Evol-Instruct 的改写长度和失败判据，都是原论文实现的一部分，不是跨领域的通用标准。新数据需要据自身任务、文本和标签另行校准筛选规则。
- Evol-Instruct 把逐步增加难度与失败淘汰配套使用；因此只统计“生成了多少条更长、更复杂的指令”不足以衡量数据质量。可回答性、约束一致性和答案可核验性需要单独检查。
- 两项工作的模型、种子、过滤规则、人工审核者和评测任务都绑定各自实验。把方法迁移到另一垂域时，应称为方法启发或工程适配，而不是原论文复现；生成质量、训练收益和资源成本都需在新任务上重新测量。
