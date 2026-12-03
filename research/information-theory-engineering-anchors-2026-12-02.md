# 信息论工程讲解的研究锚点（2026-12-02）

本记录用于第十三册第三章的正文精修。仅记录本次联网核验得到的研究事实、来源版本和适用边界。

## 证据记录

| 主题 | 来源与版本 | 证据等级 | 可支持的表述 | 未验证边界 |
| --- | --- | --- | --- | --- |
| 对比预测与 InfoNCE | van den Oord、Li、Vinyals，CPC，arXiv:1807.03748，2018 | A：原始论文 | CPC 用对比预测目标区分正样本与负样本；论文在其采样与建模假设下给出 InfoNCE 与互信息下界的联系 | 下界不意味着任意数据、负样本和 batch 下都能准确估计真实互信息；假负样本和采样设计会影响训练目标 |
| 互信息变分界 | Poole et al., *On Variational Bounds of Mutual Information*，PMLR 97，2019 | A：同行评审论文 | 不同变分界在偏差、方差和可优化性方面有不同取舍；高互信息情形下某些下界会变得不紧 | 论文对特定估计器和假设的分析不能直接换成任意线上 MI 指标的精度保证 |
| RAG 自动评估 | Es et al., RAGAS，arXiv:2309.15217，2023 | A：原始论文 | 原论文将 context relevance、faithfulness 和 answer relevance 作为不同评估维度，并在其 WikiEval 设置中比较自动评估与人工判断 | 这些维度不是条件互信息的直接估计，也不替代目标语料上的事实核验；论文中的一致性结果不能泛化到任意任务 |
| LLM 表示压缩 | Conklin et al., *Learning is Forgetting: LLM Training As Lossy Compression*，ICLR 2026 会议版及 arXiv:2604.07569 | A：同行评审会议论文 | 论文报告了其 soft quantization/随机参考方向估计下的表示熵轨迹，以及在所测开放权重模型和基准上的相关性 | 估计对象依赖采样语料、上下文回退和估计器；作者说明估计值不是模型真实潜在分布熵。跨模型相关性不是因果结论，拿该指标筛选目标任务模型属于需单独验证的工程外推 |
| 信息论基础 | Shannon, *A Mathematical Theory of Communication*；Stanford EE376A 课程 | A：原始论文/大学课程 | 自信息、熵、互信息和通信理论定义及基本性质 | 不直接验证现代 tokenizer、具体模型、RAG 产品或安全策略的效果 |
| 偏好优化背景 | Ouyang et al., InstructGPT，arXiv:2203.02155；Rafailov et al., DPO，NeurIPS 2023 论文版 | A：原始论文/同行评审论文 | 支持各自论文所描述的 RLHF 流程、reference policy 和偏好目标推导 | 不证明 reward 等于真实业务价值，也不意味着所有 DPO/偏好训练实现共享相同的 KL 口径 |

## 核验入口

- [CPC 原论文](https://arxiv.org/abs/1807.03748)
- [Poole et al.，PMLR 论文页](https://proceedings.mlr.press/v97/poole19a.html)
- [RAGAS 原论文](https://arxiv.org/abs/2309.15217)
- [Conklin et al.，ICLR 2026 会议版](https://openreview.net/pdf?id=0sCyk9Tr5J)；[arXiv 版本](https://arxiv.org/abs/2604.07569)
- [Shannon 论文](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf)
- [Stanford EE376A](https://web.stanford.edu/class/ee376a/)
- [InstructGPT 原论文](https://arxiv.org/abs/2203.02155)
- [DPO NeurIPS 2023 论文页](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html)

核验日期：2026-12-02。正文中的数字情境是教学构造，不是来源论文的实测结果。
