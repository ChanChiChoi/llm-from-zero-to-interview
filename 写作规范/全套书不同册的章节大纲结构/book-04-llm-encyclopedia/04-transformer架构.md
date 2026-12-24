# 第 4 章：Transformer 架构

**正文对应：** [04-transformer架构.md](../../../book-04-llm-encyclopedia/chapters/04-transformer架构.md)

按信息流查注意力、mask、位置机制、KV cache、稀疏/线性/IO 优化、Block、结构形态、长上下文与 MoE；区分数学连接、缓存状态、kernel 和系统成本。

## 章内结构

- 阅读边界
- 4.1 Transformer 解决了什么问题
  - 从递归到全局信息路由
  - 一个 block 的信息流
  - 为什么适合规模化
  - 从输入到 loss
  - 架构问题的三种层次
- 4.2 Token Embedding 与位置表示
  - Embedding 是查表，不是数值编码
  - Weight tying
  - 为什么需要位置
  - 正弦位置编码
  - RoPE
  - RoPE scaling 与外推
  - ALiBi
  - 位置表示的工程开销
- 4.3 Self-Attention：Q、K、V 如何完成信息路由
  - 直觉
  - Scaled Dot-Product Attention
  - 为什么除以 $\sqrt{d_{h}}$
  - Attention weight
  - Attention sink
  - 计算与存储复杂度
  - 一个可手算的 attention 例子
- 4.4 Causal Mask、Padding Mask 与信息边界
  - Causal mask
  - Padding mask
  - 左 padding 与右 padding
  - 全屏蔽行
  - mask 的反事实测试
  - 纯 Python 生成一个 causal mask
  - 缓存 query 要按绝对位置对齐
- 4.5 MHA、MQA、GQA 与 MLA：改变 K/V 的共享关系
  - Multi-Head Attention
  - Multi-Query Attention
  - Grouped-Query Attention
  - KV cache 的内存估算
  - MLA 与低维 latent cache
  - 选择 attention 形式的变量
- 4.6 KV Cache、Prefill 与 Decode
  - 为什么缓存有效
  - 两个阶段
  - cache 与全量重算对齐
  - cache 生命周期
  - 一个 cache 内存估算函数
- 4.7 Full、Local、Sparse、Linear 与 FlashAttention
  - Full attention
  - Local 或 sliding-window attention
  - Sparse attention
  - Learned sparse attention：DSA 一类的动态选择
  - Linear attention
  - FlashAttention
  - Prefill 与 attention 优化的关系
- 4.8 Transformer Block：attention、FFN、Norm 和 residual 的组合
  - Pre-LN 与 Post-LN
  - FFN 的作用
  - 残差尺度
  - Decoder block 各步的形状变化
- 4.9 三种 Transformer 形态与 Cross-Attention
  - Decoder-only
  - Encoder-only
  - Encoder-decoder
  - Cross-attention 的公式
  - 混合架构的判断
- 4.10 长上下文：窗口、位置和有效利用
  - 能接收与能使用
  - Position extrapolation
  - Lost in the middle
  - 长上下文的分层评估
- 4.11 递归状态、Delta 变体与 NoPE 设计
  - 为什么出现递归状态
  - Delta rule 与 gated update
  - KDA、Gated DeltaNet 与混合注意力
  - NoPE 的含义
  - 证据边界
- 4.12 Mixture-of-Experts：总参数与每 token 激活参数
  - 稀疏路由
  - Router 与负载均衡
  - MoE 的误读
- 4.13 复杂度、验证与资料边界
  - 一张成本对照表
  - 组件级验证
  - 形状与参数数量
  - 资料与证据边界
- 本章回顾

## 面试题要求

本章末尾附 8 道面试题，覆盖机制/定义、公式或 shape、易混点、场景取舍、失败诊断与证据边界，并给回答要点。
