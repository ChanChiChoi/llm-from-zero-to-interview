# Residual、Norm 位置与训练稳定性：正文教学证据

> 本文只整理本次章节讲解所用的知识、教学材料和证据边界；不记录章节修改进度。

## 可追溯来源与可支持的说法

| 来源 | 来源类型 | 可支持的正文内容 | 证据边界 |
| --- | --- | --- | --- |
| [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) | CVPR 2016 论文 | 残差映射将输入与学习到的变化相加；在原论文的深层视觉网络中研究退化问题 | 不能把图像 ResNet 的实验结果直接当成 Transformer 训练稳定性的证明 |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | NeurIPS 2017 论文 | 原始 Transformer 子层的残差与归一化安排；模型架构背景 | 对应原论文中的 encoder-decoder Transformer 与训练设置 |
| [Layer Normalization](https://arxiv.org/abs/1607.06450) | 2016 论文 | LayerNorm 在单个训练样本的神经元活动上计算统计量，并应用自适应缩放和偏移；与依赖 batch 统计的 BatchNorm 区别 | Transformer 中“按每个 token 沿 hidden 维”是对张量轴的架构解释，需结合该模型的归一化维度理解 |
| [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) | NeurIPS 2019 论文 | RMSNorm 不做均值中心化，按 RMS 缩放；论文在其测试任务和实现上报告效果及运行时间 | 论文的运行时间收益不是所有硬件、张量形状、融合策略和服务负载下的保证 |
| [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) | ICML 2020 论文 | Pre-LN/Post-LN 的梯度位置分析，以及 IWSLT14、WMT14、BERT 相关实验；部分设置下 Pre-LN 初始化梯度更平稳，且可在不使用 warmup 时达到可比结果 | 不能推断所有现代 LLM 都无需 warmup；依赖论文的模型、初始化、任务、优化器与训练条件 |
| [Understanding the Difficulty of Training Transformers](https://aclanthology.org/2020.emnlp-main.463/) | EMNLP 2020 论文 | 除梯度幅度外，残差分支依赖可能放大参数扰动；Admin 以自适应初始化控制早期残差分支依赖 | 这是论文提出并在其模型/任务设置中检验的机制，不是对所有训练故障的通用诊断或修复 |
| [NormFormer](https://arxiv.org/abs/2110.09456) | ICLR 2022 论文 | Pre-LN 模型中仍可能存在层间梯度幅度差异；论文使用额外归一化和 head-wise scaling 等改动 | 改动效果绑定论文模型规模、预训练任务、实现与评估；额外操作是否提高目标硬件吞吐需实测 |
| [DeepNet: Scaling Transformers to 1,000 Layers](https://arxiv.org/abs/2203.00555) | 2022 论文 | DeepNorm 与相应参数初始化一起调节残差更新；作者展示极深机器翻译 Transformer | 论文的深度与质量结果不能靠单独复制缩放公式移植到其他架构或 decoder-only 训练 |
| [Peri-LN: Revisiting Normalization Layer in the Transformer Architecture](https://proceedings.mlr.press/v267/kim25u.html) | ICML 2025 论文 | 将归一化放在子层周围的策略称为 Peri-LN，并研究不同位置对激活方差与梯度传播的影响；报告最多 3.2B 参数模型的实验 | 论文结论仍受其模型、训练配方和评测范围限制，不证明 Peri-LN 对所有生产模型最优 |
| [Stability of Transformers under Layer Normalization, v2](https://arxiv.org/abs/2510.09904v2) | 2026 年预印本 | 研究 norm placement 对前向隐藏状态和反向梯度稳定性的影响，并讨论残差步幅 | 理论界依赖论文假设，实验仅验证对应设置；预印本不能当作跨模型的默认架构结论 |
| [Megatron Core 0.20.1 training metrics API](https://docs.nvidia.com/megatron-core/developer-guide/0.20.1/apidocs/core/core.telemetry.training_metrics.html) | 固定版本官方工程文档 | 展示该版本可记录 loss、learning rate、global grad norm、skipped iterations 等训练指标 | 指标名称和采集实现属于指定版本；gradient norm、skip 计数不能单独定位故障根因 |

## 教学顺序的选择

先用一个 token 的向量贯穿注意力分支、残差加法、FFN 分支和下一层，让“残差流”成为可追踪的数据路径；再用二元素向量分别计算 LayerNorm 与 RMSNorm。看到操作后再引入公式，以减少读者一开始面对符号的负担。之后通过文本流程图比较 Pre-LN/Post-LN，最后把局部梯度路径、论文证据和训练日志诊断连接起来。

这里的向量追踪是对数据流的教学简化，不把向量坐标解释为可读语义。异常排查以观测先后顺序为锚点：定位 step/loss，再看学习率、梯度和实际更新，然后按层查状态，最后核对混合精度、数据与并行日志。没有给通用阈值，因为现有来源没有支持跨模型统一的阈值。
