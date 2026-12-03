# 低秩适配工程讲解的研究证据（2026-12-02）

用于第十三册第五章精修。重点是区分原始方法定义、作者在特定设置下的实验结果、预印本的当前版本状态，以及可推广到工程决策的边界。

## 证据记录

| 主题 | 来源与版本 | 等级 | 可支持的结论 | 未验证边界 |
| --- | --- | --- | --- | --- |
| LoRA | Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, arXiv:2106.09685 | A：原始论文 | 冻结基础权重，并以低秩因子化表示训练增量；论文在特定模型、任务与配置下测量参数和显存收益 | 不保证所需任务更新低秩，也不保证所有目标模块、rank 或数据均达到全量微调质量 |
| QLoRA | Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, arXiv:2305.14314 | A：原始论文 | 冻结的量化基础模型参与前向/反向，梯度用于更新 LoRA adapter；论文提出 NF4、Double Quantization 与 paged optimizer 等组合 | 论文报告的 65B/48GB 和任务质量结果绑定其硬件、量化格式、模型、数据和实现，不等于任意 4-bit 后端的内存/质量保证 |
| rsLoRA | Kalajdzievski, *A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA*, arXiv:2312.03732 | A：原始研究论文 | 在论文假设下分析 `alpha/sqrt(r)` 相较 `alpha/r` 的 rank scaling，并给出相应实验证据 | 不是每个 rank、模型、初始化和任务上的默认最优缩放 |
| DoRA | Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation*, ICML 2024 论文版 / arXiv:2402.09353 | A：同行评审原论文 | 把权重幅度与方向分开参数化，并以低秩更新处理方向变化；论文报告了其 LLaMA、LLaVA、VL-BART 等设置的实验 | 质量、显存和推理开销结论不能直接泛化到不同实现、量化后端和生产模型 |
| LoRA-$alpha$ | Zhang et al., *The Hidden Power of Scaling Factor in LoRA Optimization*, arXiv:2606.12883v1，2026-06-11 | C：预印本 v1 | 作者在其超参搜索和 Signal-Drift 分析下报告 alpha 与学习率作用不同、alpha 的拟合关系近似随 rank 平方根变化 | arXiv 提交记录截至核验日只列 v1；理论、初始化、优化器、模型、代理评估集和实验任务均限制结论。平方根拟合不是通用配方或发布依据 |
| LoRA rank 与学习率迁移 | Chen, Villar & Hayou, *Learning Rate Scaling across LoRA Ranks and Transfer to Full Finetuning*, ICML 2026, PMLR 306:17039–17084 | A：同行评审会议论文 | 论文的 $μ$A 分析指出最优学习率随 rank 的行为取决于初始化和 LoRA scaling，并报告从 LoRA 到全量微调的迁移实验 | 它与 LoRA-$alpha$ 的问题设定和优化假设不同；不能把一篇论文的 scaling law 当成另一篇结论的直接否证或普遍规则 |

## 核验入口

- [LoRA 原论文](https://arxiv.org/abs/2106.09685)
- [QLoRA 原论文](https://arxiv.org/abs/2305.14314)
- [rsLoRA 原论文](https://arxiv.org/abs/2312.03732)
- [DoRA 原论文及版本信息](https://arxiv.org/abs/2402.09353)
- [LoRA-$alpha$ arXiv v1 提交记录](https://arxiv.org/abs/2606.12883v1)
- [LoRA rank 与学习率迁移，ICML 2026 论文页](https://proceedings.mlr.press/v306/chen26ei.html)
- [NumPy SVD API](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html)
- [PyTorch SVD API](https://docs.pytorch.org/docs/stable/generated/torch.linalg.svd.html)
- [scikit-learn PCA API](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
- [Hugging Face PEFT LoRA 指南](https://huggingface.co/docs/peft/en/developer_guides/lora)

核验日期：2026-12-02。论文中的模型分数、显存数值和超参关系属于作者实验结果；本章教学矩阵、问答案例与参数预算示例均为构造数据。
