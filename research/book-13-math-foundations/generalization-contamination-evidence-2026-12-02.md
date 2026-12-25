# 泛化评估与基准污染证据（2026-12-02）

本文件只记录本次精修新增核对的研究事实、来源版本和适用边界。

## 软污染与语义重复

- **来源与版本：** Spiesberger 等，*Soft Contamination Means Benchmarks Test Shallow Generalization*，arXiv:2602.12413 v2，2026-11-07 更新。[摘要与版本记录](https://arxiv.org/abs/2602.12413v2)
- **证据：** 作者报告在所检查的公开 Olmo 3 语料中，对 100% 的 MBPP 测试题和 76% 的 CodeForces 测试题找到了语义重复候选；控制实验中，训练于 benchmark 语义重复题可使同一 benchmark 的未见题准确率最多提高 22 个百分点，实际污染率下约提高 10–11 个百分点，且这种提升大多不迁移到概念相近的其他 benchmark。
- **证据等级：** arXiv 预印本；来源为论文当前 v2 页面和摘要。
- **适用边界：** 结果依赖 Olmo 3 的所选开放数据、候选检索和人工语义重复判定。76%/100% 的分母是 benchmark 测试题，不是训练 token 或全部语料；不代表其他模型、语料或项目的污染率。近邻相似度仅用于提出候选，不能单独证明语义重复。

## 推理模型中的污染检测信号

- **来源与版本：** Wang 等，*On The Fragility of Benchmark Contamination Detection in Reasoning Models*，ICLR 2026 录用论文；实验正文采用 arXiv:2510.02386 v2。[ICLR 页面](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a3860475ddbfb8c644c43f0dcd266b66-Abstract-Conference.html)；[arXiv v2 正文](https://arxiv.org/abs/2510.02386v2)。
- **证据：** 在论文所设 SFT 污染后进行 GRPO 的实验中，多个污染检测器的 AUROC 下降。以 Qwen2.5-7B-Instruct 为底座的实验最多训练 156 步，若干 reference-free 检测方法降至接近随机猜测；论文也报告对更先进推理模型进行带 CoT 的最终阶段 SFT 污染时，许多检测方法表现接近随机。
- **证据等级：** 同行评审会议论文；实验细节根据论文 v2 正文与表格核对。
- **适用边界：** 不代表所有模型、训练阶段或 RL 算法都会使检测器失效。检测未命中不能推出不存在污染；结论仍须结合数据血缘、动态评测集和训练记录。

## 污染下的分数与排名

- **来源与版本：** Xiao 与 Cheng，*Contamination Inflates Scores but Rarely Reorders Large Language Model Leaderboards*，arXiv:2609.02899 v1。[预印本](https://arxiv.org/abs/2609.02899)
- **证据：** 论文比较 47 个公开模型及 74 个污染量已知的微调模型，在 ARC、GSM8K、HellaSwag、MMLU 四个 benchmark 上报告常规排名与改写控制评估排名的相关为 0.997。
- **证据等级：** arXiv 预印本。
- **适用边界：** 仅说明该研究样本中的四个 benchmark 排名关系；不能推广为公开榜单普遍可靠，也不能据此忽略绝对分数被抬高的风险。
