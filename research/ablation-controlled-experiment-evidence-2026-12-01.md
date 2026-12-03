# 消融与受控实验的设计证据（2026-12-01）

## 变量、调参与实验设计

- [Google Deep Learning Tuning Playbook: A scientific approach to improving model performance](https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/scientific)：按实验目标将超参区分为待研究因素、为公平比较需要优化的 nuisance 参数和当前固定项；指南指出固定项会限制结论范围，并以已有可运行训练流水线及可进行调参为使用前提。属于工程实践指南，不是模型收益的实证保证。
- [NIST randomized block designs](https://www.itl.nist.gov/div898/handbook/pri/section3/pri332.htm)：区组让主要处理因素在可控干扰条件下比较，剩余干扰因素再随机化；NIST 的概括原则是“block what you can, randomize what you cannot”。用于解释分时段/节点的实验安排时属于工程映射，不代表 NIST 研究了 GPU 或 LLM 服务。
- [NIST full factorial designs](https://itl.nist.gov/div898/handbook/pri/section3/pri333.htm)：k 个二水平因素的全因子设计包含 2^k 组处理组合。因素增多时成本迅速增加，设计选择应匹配要估计的效应。
- [NIST confounding/aliasing in fractional factorial designs](https://www.itl.nist.gov/div898/handbook/pri/section3/pri3343.htm)：分数因子设计的效应可能与交互项混杂；设计解释依赖 alias structure 和效应稀疏等假设。
- [NIST foldover designs](https://www.itl.nist.gov/div898/handbook/pri/section3/pri338.htm)：增加一部分处理组合可提高设计分辨率或拆分某些 alias pattern。适合解释筛选后再补实验，不能据此声称少量运行必然识别所有作用。

## 机器学习结果的波动

- Hagmann、Meier 与 Riezler 的 [Towards Inferential Reproducibility of Machine Learning Research](https://arxiv.org/abs/2302.04054v7)：将训练运行、超参以及数据属性视为可能改变评估的变异来源，并展示线性混合效应模型、广义似然比检验和方差分量分析。方法与结论绑定其模型评估研究设置，不是所有大模型实验的统一统计流程。
- [PyTorch 2.15 Reproducibility notes](https://docs.pytorch.org/docs/2.15/notes/randomness.html)：固定 seed 的可复现行为受到软件版本、平台、硬件和运算确定性边界限制。它是特定框架版本的运行行为说明，不是统计分析指南。

## 研究设计案例与报告入口

- Lightman 等人的 [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)：论文明确指出大规模 outcome-supervised 与 process-supervised reward model 使用的数据集不直接可比；作者在小规模实验里使用较大 PRM 生成监督，形成相同训练数据下比较监督形式的 surrogate ablation，以降低昂贵人工标注的成本。论文同时指出 surrogate 信号是替代设置，结论限于其 MATH 任务、生成器、评估和 best-of-N 协议。
- [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist)：要求作者说明实验复现路径、设置、统计误差条的来源和计算，以及计算资源。它是 NeurIPS 作者检查清单，可作为报告检查入口，不应写成所有组织的强制规范。

