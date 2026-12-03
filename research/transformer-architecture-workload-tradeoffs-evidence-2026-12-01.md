# Transformer 与架构论文的工作负载及资源证据（2026-12-01）

## Transformer、attention 与硬件数据搬运

- Vaswani 等人的[Attention Is All You Need](https://arxiv.org/abs/1706.03762)提出不依赖 recurrent/convolutional 主干的 Transformer 序列到序列结构，并在原论文的翻译实验中评估。该历史结果不能直接推广成所有任务、所有 decoder-only 模型或所有硬件上的优势。
- Dao 等人的[FlashAttention](https://arxiv.org/abs/2205.14135)提出 IO-aware exact attention，通过分块减少 GPU HBM 与片上 SRAM 之间的读写。它优化 attention 的数据搬运和中间结果物化，不把 dense attention 的 token-pair 计算变成线性复杂度。

## 位置机制、KV 缓存与状态压缩

- Su 等人的[RoFormer / RoPE](https://arxiv.org/abs/2104.09864)以旋转方式编码位置信息并在 attention 中引入相对位置关系；Press 等人的[ALiBi](https://arxiv.org/abs/2108.12409)在 attention 分数中加入线性距离偏置。二者论文结果均受模型、任务和训练长度限制，不能把最大接口长度当作通用长上下文能力证据。
- Ainslie 等人的[GQA](https://arxiv.org/abs/2305.13245)以中间数量的 KV heads 在 MHA 和 MQA 间折中，并报告其 uptraining 设置中质量接近 MHA、速度接近 MQA。结果绑定论文 checkpoint、训练转换、模型和测量协议。
- [DeepSeek-V2](https://arxiv.org/abs/2405.04434v5)组合 MLA 与 DeepSeekMoE。其报告的 KV cache 减少 93.3% 是 DeepSeek-V2 与 DeepSeek 67B 的系统级对比；论文另含 MLA/MHA 消融，不能把整体差值全归因于 MLA。
- 本章 32 层、8K、BF16 的 MHA/GQA/MLA 字节数是基于明确教学假设的手算账本，用于展示缓存如何随层数、token 数、表示宽度和精度改变；不代表论文模型或服务的实际峰值显存。

## 稀疏路由、状态模型和混合结构

- [Switch Transformers](https://arxiv.org/abs/2101.03961)研究稀疏激活专家，论文同时讨论路由、通信和训练稳定性；active parameters 不能单独代表真实 FLOPs、集群驻留内存或线上时延。
- [Mamba](https://arxiv.org/abs/2312.00752v2)提出输入依赖的状态选择机制和面向硬件的扫描计算；原论文评估覆盖特定语言、音频和基因组任务，不能推出所有长上下文和随机检索任务上的普遍优势。
- [Mamba-2 / SSD](https://arxiv.org/abs/2405.21060)把一类结构化状态空间计算与分块矩阵计算联系起来；其对偶性针对明确定义的结构子类。
- [Mamba-3](https://arxiv.org/abs/2603.15569)报告新的离散化、复状态和 MIMO 设计在作者模型与检索、状态跟踪、语言任务中的结果。该预印本的结果是研究线索，不构成生产架构的一般排名。
- [Jamba](https://arxiv.org/abs/2403.19887v2)是 Transformer/Mamba 层间混合并在部分层使用 MoE 的模型案例；论文中的层比例和硬件结果不构成通用配置。
- [Native Sparse Attention](https://arxiv.org/abs/2502.11089v2)提出粗粒度压缩、细粒度选择和局部精确访问的层级稀疏方法；稀疏选择收益要和训练支持、选择开销、目标硬件及任务质量共同核对。

## 证据使用边界

以上来源主要是原始论文或正式研究记录。本章把论文用于解释机制、构造验证问题和限定证据，不把不同论文的 benchmark 横向合并成模型家族的统一排名。架构取舍仍需在目标数据、模型、runtime、硬件、请求分布与服务 SLO 下单独验证。

