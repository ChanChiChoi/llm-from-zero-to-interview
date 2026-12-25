# FFN、SwiGLU 与 MoE FFN 的入门讲法和工程证据

检索与核验日期：2026-12-07。本文记录章节中架构机制、教学路径和工程边界所依赖的外部材料；修改状态写在 progress/ 对应章节记录中。

## Position-wise FFN：每个位置分别计算，共用该层参数

- **来源**：[Attention Is All You Need](https://arxiv.org/html/1706.03762v7)，Vaswani 等，2017，§3.3。
- **支持事实**：encoder 与 decoder 各 block 中的 FFN 对每个位置分别、以相同的层内参数应用两次线性变换，中间使用 ReLU；原模型的 $d_{\text{model}}=512$、$d_{ff}=2048$。
- **讲解用途**：先用 token 序列的张量形状展示“位置轴不变、中间通道变宽再变回”，之后再推参数量，避免读者把 FFN 误解为 token 间的信息交换模块。
- **边界**：原始 Transformer 配置不是现代模型固定宽度或激活函数规范。

## GLU/SwiGLU：门控支路和参数口径

- **来源**：[GLU Variants Improve Transformer](https://arxiv.org/html/2002.05202v1)，Noam Shazeer，2020，§§2–3。
- **支持事实**：GLU 变体将两条线性表示逐元素相乘，再投影回模型宽度；SwiGLU 用 Swish/SiLU 型激活形成 gate。论文比较 T5 的 FFN 变体时，基线 $d_{ff}=3072$，三矩阵 GLU 变体使用 $d_{ff}=2048$ 以匹配参数和操作量。在 C4 span-filling 的 held-out log-perplexity 上，GEGLU/SwiGLU 表现较好；下游微调结果有噪声。
- **边界**：结果绑定 T5、C4、训练与评测配方，不证明所有 decoder-only LLM 必然受益。
- **讲解用途**：以一个玩具通道的候选值×门控值示意，再转回真实逐通道计算；在参数比较时先固定同宽度说明 3DM 与 2DM，再计算等参数宽度。

## 公开模型配置：采用结构不等于单独证明收益

- **来源**：[PaLM](https://arxiv.org/html/2204.02311)，§2；[LLaMA](https://arxiv.org/html/2302.13971)，§2.2。
- **支持事实**：PaLM 报告 SwiGLU 在 MLP 中间激活中的使用和三组矩阵；LLaMA 报告把原 ReLU 换为 SwiGLU，并采用 PaLM 常用 $4d$ 的约 $2/3$ 中间宽度。
- **边界**：两个模型同时包含多项架构、训练和数据选择，单靠整模型评测不能因果归因给 SwiGLU。

## MoE FFN：沿一个 token 追踪选择和输出

- **课程讲义**：[Stanford MS&E 319 Lecture 4: Mixtures of Experts](https://web.stanford.edu/class/msande319/lectures/lecture-4-notes.pdf)，2026-10-01，§§1–1.2、图 1。
- **讲义支持**：Transformer 中 MoE 通常替换 MLP；router 选择少量 MLP experts 并组合输出；不同层的 token 可使用不同 experts；其内部专业化不必对应“数学、历史”等主题。
- **讲解用途**：讲义先从固定 dense 参数重复作用于所有输入的问题引入，再定义 token 选 expert 的路径。本章进一步以“打分/选择→分发→expert 计算→合并并放回 token 位置”的执行轨迹和一行玩具 token 例子承载机制。
- **边界**：该讲义面向已有深度学习、数学和算法前置的课程读者，不能视作本书小白读者学习效果的实证。

## Mixtral：路由和 expert 函数均有公开披露

- **来源**：[Mixtral of Experts](https://arxiv.org/html/2401.04088v1)，Jiang 等，2024，§§2.1、3。
- **支持事实**：Mixtral 每层含 8 个 feed-forward experts，每个 token 选 2 个并组合输出；作者说明每个 expert 使用 SwiGLU。论文也描述 expert parallel 下 token 可送往对应 GPU、expert 输出回到 token 的原位置，并提到负载均衡问题。
- **边界**：47B total/13B active 是该模型作者报告值；它不能推出任意 MoE 的参数比、硬件驻留方式、吞吐或延迟。

## Expert Parallel：模型参数和 token 路由要分开看

- **来源**：[DeepSpeed Mixture of Experts tutorial](https://www.deepspeed.ai/tutorials/mixture-of-experts/)，访问日期 2026-12-07；页面会更新。
- **支持事实**：教程描述 expert-parallel process group 可在多个 rank 上分布一层的 experts；MoE 不只增加专家参数，还涉及 router、专家分组和 parallelism 的配置。
- **边界**：该教程页面包含历史 API 与旧版本说明；本章只引用其“专家可分布到 expert-parallel ranks”的通用概念，不将代码/API 或性能数字作为当前默认实现。

## DeepSeekMoE：细粒度与共享专家是作者的设计目标

- **来源**：[DeepSeekMoE](https://aclanthology.org/2024.acl-long.70/)，ACL 2024 摘要与元数据。
- **支持事实**：作者提出更细粒度切分 routed experts，以及另设 shared experts 两个策略；本章只陈述这两种设计，不推广其 benchmark 数字。
- **边界**：摘要支持的是作者报告的模型与对照条件；不证明专家一定形成可读的主题标签，也不支持跨硬件的成本结论。

## PyTorch Linear 张量形状

- **来源**：[PyTorch 2.9 Linear documentation](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Linear.html)，访问日期 2026-12-07。
- **支持事实**：Linear 接收 `(*, H_in)` 张量，输出 `(*, H_out)`，保持除最后一维以外的维度；用于核对书中 `[B,T,D] -> [B,T,M]` 的形状说明。
- **边界**：固定版本算子文档支持接口与 shape 语义，不是本章代码运行验证。

## 未验证边界

- 参数数字是公式推导或教学口径，未运行训练或服务 benchmark。
- SwiGLU 示例在本章只作静态代码讲解，未执行。
- 未测量任何目标模型/推理框架中的 MoE dispatch、all-to-all、端到端延迟或 GPU 利用率。
