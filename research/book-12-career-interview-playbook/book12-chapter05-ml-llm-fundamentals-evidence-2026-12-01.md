# 第十二册第5章：ML 与 LLM 基础证据记录

## 研究范围

复核正文中会影响学习和面试结论的 API 约定、计算量估算、位置编码解释、scaling 结论及近期 tokenizer 研究。教学算例由正文作者构造，只用于演示代入和执行顺序，不代表公开模型或团队实测。

## 证据与适用边界

1. **PyTorch 2.15 交叉熵 API**：官方文档规定输入为未归一化 logits，目标可为类别索引或概率分布；`ignore_index` 适用于类别索引目标，`label_smoothing` 和 `reduction` 会改变目标分布或归约结果。API 语义应按目标安装版本核对。[官方 `cross_entropy` 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.cross_entropy.html)
2. **PyTorch 2.15 KL API**：`F.kl_div` 的 `input` 是 log-probability；默认 `log_target=False` 时 `target` 是 probability；`batchmean` 将元素和除以第一个张量维度，语言模型使用时不能直接视为按有效 token 求均值。[官方 `kl_div` 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.kl_div.html)
3. **训练 FLOPs 约估**：GPT-3 论文附录在其分析模型上忽略 attention（当时估计不足总计算的 10%），按前向乘加成本并用约 3 倍计入反向，形成约 6 FLOPs/参数/token 的粗估。该系数受架构、序列长度、FLOP 计数口径、重计算和系统开销影响，不能视为硬件实测或普适常数。[GPT-3 论文及计算量附录](https://arxiv.org/abs/2005.14165)
4. **RoPE**：原论文使用旋转矩阵编码绝对位置，并在 self-attention 中引入显式相对位置依赖。正文的二维点积算例是教学化单频例子；实际维度配对、频率和位置外推要遵守模型 checkpoint 与实现约定。[RoFormer v5](https://arxiv.org/abs/2104.09864v5)
5. **Chinchilla**：论文在其训练模型和预算范围内提出参数与训练 token 大致同比扩展的计算最优趋势，并训练了 70B 参数、1.4T token 的 Chinchilla 与 Gopher 比较。结论依赖论文中的模型族、数据、目标和 compute 预算，不能写成所有任务的固定配比。[论文 v1](https://arxiv.org/html/2203.15556v1)
6. **2026 tokenizer 预印本**：论文共训练 123 个语言模型、比较 54 个 tokenizer；主要比较使用 1.27B 参数 nanochat d24 模型、约 9.2B token 预算和 31 个训练语言。摘要报告各 tokenizer 的逐语言 BPB 波动与模型训练数据占比负相关（Spearman $\rho=-0.52$）。作者的限制包括单一架构、主要指标为 BPB、多数 tokenizer 一次运行，以及 31 种训练语言的范围；这些结果不能推出普遍的下游能力或因果结论。[arXiv:2610.12144v1 摘要](https://arxiv.org/abs/2610.12144v1)；[论文全文与限制](https://arxiv.org/html/2610.12144v1)
7. **Adam**：原论文将 Adam 描述为依据梯度一阶与二阶矩估计进行自适应更新。正文的数值是按论文更新规则手算的教学例子，不是推荐超参数。[Adam 原论文](https://arxiv.org/abs/1412.6980)
8. **Pre-Norm/Post-Norm**：Xiong 等人从初始化梯度分析两种归一化位置，并在其任务上报告移除 warmup 的 Pre-LN 实验结果。该证据支持特定初始化和实验配方下的优化差异，不是跨任务的结构排名。[论文](https://arxiv.org/abs/2002.04745)

PyTorch 文档于 2026-12-01 复核；论文按固定版本引用。正文中的手算数字是示例输入或公式代入，不是对论文、模型或生产集群的复现。
