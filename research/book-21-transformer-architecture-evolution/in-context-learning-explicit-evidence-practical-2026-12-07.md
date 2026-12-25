# ICL 与显式上下文检索：行为证据和评测边界

检索日期：2026-12-07

## 核心证据

| 主题 | 一手来源及证据等级 | 可支持的结论与边界 |
| --- | --- | --- |
| ICL 的 few-shot 设置 | Brown 等，GPT-3（NeurIPS 2020）：[arXiv](https://arxiv.org/abs/2005.14165)。原始研究论文，证据等级高 | GPT-3 以文本提供任务和示例，实验时未做梯度更新；各任务表现不同，也未证明所有任务都能靠少量示例掌握 |
| 示例标签、输入分布和格式 | Min 等，EMNLP 2022：[arXiv](https://arxiv.org/abs/2202.12837)。原始实证论文，证据等级高 | 若干分类/多选任务中的标签替换实验表明，格式、标签空间和输入分布也影响结果；不能据此声称任意映射的标签不重要 |
| RAG 的基本组成 | Lewis 等，NeurIPS 2020：[论文](https://arxiv.org/abs/2005.11401)。原始方法论文，证据等级高 | 论文模型结合生成器与外部非参数知识索引/检索器；具体产品系统可采用其他实现与训练方式 |
| attention 权重是否足以解释预测 | Jain 与 Wallace，NAACL 2019：[ACL Anthology](https://aclanthology.org/N19-1357/)；Wiegreffe 与 Pinter，EMNLP-IJCNLP 2019：[ACL Anthology](https://aclanthology.org/D19-1002/)。同行评审论文，证据等级高 | 两篇论文对结论、实验假设和“解释”定义存在讨论；不宜归纳成 attention 图一概无效，也不应把权重直接当作忠实解释 |
| ICL 的候选机制 | Olsson 等，[In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)；Xie 等，[Implicit Bayesian Inference](https://arxiv.org/abs/2111.02080)；Akyürek 等，[What Learning Algorithm Is In-Context Learning?](https://arxiv.org/abs/2211.15661) | 分别研究 pattern-copying 电路、HMM 混合理论和受控线性回归任务；支持局部机制假说，不构成自然语言大模型 ICL 的单一通用解释 |
| 示例排列敏感性 | Lu 等，ACL 2022：[ACL Anthology](https://aclanthology.org/2022.acl-long.556/)。同行评审实证论文，证据等级高 | 在论文所测 few-shot 分类任务中，顺序会影响结果；应在目标模型、提示和任务上复测 |
| 长上下文中的证据位置 | Liu 等，TACL 2024，[Lost in the Middle](https://arxiv.org/abs/2307.03172)。同行评审实证论文，证据等级高 | 多文档问答和键值检索设置显示位置变化可能导致性能变化；不代表所有模型、任务或版本有相同曲线 |

## 工程化评测要点

要检验模型是否使用了当前 prompt 的临时规则，应在模型、模板、查询、解码设置和其他示例固定时，只替换目标映射或证据，并检查结构化输出是否随之变化。该实验检验行为依赖，不识别内部机制。

RAG 故障排查需将检索候选质量与生成时的证据使用分开；长上下文测试则应改变相关证据的位置，同时报告目标任务表现和失败样例。attention 权重可作为内部诊断信号之一，但不能单独充当正确使用证据的验收指标。

## 未验证边界

- 论文里的任务与模型结果不能直接推断目标企业模型、目标 prompt 或当前模型版本的表现。
- 合成故障码映射用于解释实验控制变量，不替代真实 runbook、权限和冲突处理的业务评测。
- ICL 的内部机制仍有多种解释；章节将其作为范围有限的候选机制，而不是确定结论。
- 本记录不对具体线上 RAG 召回率、延迟或成本给出数值承诺。
