# Attention 计算与显存：复杂度、在线 softmax 和工程验证

检索日期：2026-12-07

## 核心证据

| 主张 | 来源与证据 | 适用边界 |
| --- | --- | --- |
| FlashAttention 将精确 attention 与 GPU 内存层次结合，通过 tiling 减少 HBM 和片上 SRAM 之间的读写 | Dao 等，NeurIPS 2022 原论文：[论文摘要](https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html)，[arXiv 全文](https://arxiv.org/abs/2205.14135)。一手论文，证据等级高 | IO 改善不等于消除了 dense attention 的全部 query-key 交互；论文实验中的速度收益取决于基线、形状和 GPU，本文不把特定速度倍数推广成通用结果 |
| 在线 softmax 可以逐块更新归一化量，避免先完整生成所有 logits 再单独归一化 | Milakov 与 Gimelshein，2018：[Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)。作者原始技术论文，证据等级高 | 该论文讨论 softmax 的在线归一化；与 attention 输出向量合并的整体算法还需结合 FlashAttention 论文理解 |
| 注意力实现是否有二次额外内存，取决于算法；精确 attention 可以避免保存完整二次矩阵 | Rabe 与 Staats：[Self-attention Does Not Need O(n²) Memory](https://arxiv.org/abs/2112.05682)。作者原始论文，证据等级高 | 额外内存边界不意味着计算量也自动变为线性；本文分别核算位置对、FLOPs 和中间张量 |
| PyTorch SDPA 根据设备、输入约束和可用后端调度实现 | [PyTorch scaled_dot_product_attention 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)，官方 API 文档，检索于 2026-12-07 | 文档为滚动更新版本；实际后端应在部署环境确认，API 名称不能证明已经调用某一特定 kernel |
| 局部/全局稀疏连接、低秩序列投影分别改变可见连接或 attention 表示 | Beltagy 等，[Longformer](https://arxiv.org/abs/2004.05150)；Wang 等，[Linformer](https://arxiv.org/abs/2006.04768)。两篇均为原始方法论文，证据等级高 | 复杂度和效果受窗口、投影 rank、任务、实现和评测设置约束；不据论文提出普适的速度或质量承诺 |

## 计算口径

给定 dense attention 的张量形状，位置交互数为 $B H_q T_q T_k$。若按一次乘加 2 FLOPs 计算，$QK^\top$ 与 $PV$ 合计约为 $4B H_q T_qT_kd_h$ FLOPs。此估算没有纳入投影、softmax、MLP、反向传播和 kernel 执行效率。

在 $B=1$、$H_q=32$、$T_q=T_k=32768$ 时，位置对数为 $34{,}359{,}738{,}368$。BF16 单矩阵占用约为 $64$ GiB（按 $1\ \mathrm{GiB}=2^{30}$ bytes）；若 score 与 probability 都被物化，二者合计约 $128$ GiB。这个估算只代表相应中间矩阵 payload，不代表采用分块实现后的 attention 峰值或整模型显存。

在线分块状态可按每个 query 行记录当前最大分数 $m$、指数归一化总量 $\ell$ 和加权 value 总和 $u$。新 tile 改变最大值时，旧统计按 $\exp(m-m')$ 重标定，再与新 tile 权重相加。最终输出是 $u/\ell$。示例合并应保留各块的权重总量，不能对局部加权平均做不加权平均。

## 未验证边界

- 32K 案例是形状和 dtype 的纸面估算，不是 GPU 测时或峰值显存实测。
- causal mask 的理论可见 pair 约为 full attention 的一半；实际少算量取决于 kernel 能否跳过对应 tile。
- FlashAttention 的前后向实现、支持形状和 backend 会随软件、设备与版本变化；章节不声明某个环境必然选择指定后端。
- 稀疏、低秩和 kernel feature-map 路线改变的对象不同，实际质量需由任务测试确认。
