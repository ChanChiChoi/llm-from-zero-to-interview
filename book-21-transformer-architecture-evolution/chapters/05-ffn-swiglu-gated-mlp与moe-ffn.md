# 第 5 章：FFN、SwiGLU、Gated MLP 与 MoE FFN

## 5.1 注意力之后，token 表示还要经过什么变换

一条客服消息写着：“订单被重复扣费了，怎么退款？”进入 Transformer 后，会被切成若干 token。Attention 让每个位置读取上下文；读完后，每个位置还会经过另一段网络，对自己的通道表示做变换。这里先跟踪其中一个位置的向量 $x$，不把它误当成带有固定词义的“退款神经元”。

这段逐位置执行的网络叫前馈网络（feed-forward network，FFN），也常叫 MLP。可以先记住两种不同的工作：

- attention 让一个位置读取其他位置的信息；
- FFN 在每个位置上加工当前已有的表示。

本章沿同一条路径回答三个问题：标准 FFN 怎样处理一个 token；SwiGLU 怎样在 FFN 内部增加通道门控；MoE 怎样在多个 FFN experts 中为不同 token 选计算路径。它们改变的是不同层面，最后再用参数账和服务执行过程来区分。

## 5.2 Dense FFN：每个位置共用参数，分别计算

先看最普通的 dense FFN。假设一句话被表示成 3 个向量，每个向量宽 4。FFN 会把每个向量扩展到宽 8、做一次非线性变换，再压回宽 4：

$$
[1,3,4]\rightarrow[1,3,8]\rightarrow[1,3,4]
$$

第一个维度表示 batch，第二个表示序列位置，最后一个表示通道宽度。虽然这里有 3 个位置，但每个位置都用同一组投影矩阵，只是分别把自己的向量送进去。FFN 不会在这一步把第 1 个位置和第 2 个位置直接混在一起；位置之间的读取已由 attention 完成。

如果只看单个位置，输入宽度为 $D$，中间宽度为 $M$，标准两层 FFN 的过程可以写成：

$$
h=\phi(xW_1+b_1),\qquad y=hW_2+b_2
$$

$W_1$ 把向量从 $D$ 维扩到 $M$ 维，$\phi$ 是逐元素非线性函数，$W_2$ 再把它变回 $D$ 维。原始 Transformer 用 ReLU，并将这两层以相同参数逐位置应用（[Attention Is All You Need，第 3.3 节](https://arxiv.org/html/1706.03762v7)）。

## 5.3 用参数量看中间层为什么会变宽

为什么先把宽度从 $D$ 扩到 $M$，最后又压回 $D$？中间层给每个位置提供了更宽的通道表示，让网络能在较宽空间里做非线性变换，再把结果交给后续层。实际效果由训练得到的参数决定；“中间更宽”本身不意味着每个通道对应一个可读的人类概念。

用矩阵尺寸就能估算成本。若暂时忽略偏置，第一层有 $D\times M$ 个参数，第二层有 $M\times D$ 个参数，因此：

$$
P_{\mathrm{dense}}\approx 2DM
$$

原始 Transformer 使用 $D=512$、$M=2048$，也就是中间宽度为 $4D$。这个数是该论文的配置，不是现代模型必须遵守的比例。一次矩阵乘法约需每个权重一次乘法和一次加法，因此两次投影对每个 token 的主要计算量约为 $4DM$ FLOPs；激活、偏置和实际 kernel 开销尚未计入。

这笔账先帮助比较 FFN 的宽度与参数，不直接给出完整 Transformer 的训练速度或服务延迟。

## 5.4 GLU：让一条通道表示调节另一条

标准 FFN 在中间表示上应用激活函数。门控线性单元（gated linear unit，GLU）多做一步：同一个输入生成两条通道表示，一条提供候选值，另一条产生门控值，最后按通道相乘。

看一个只为解释机制的玩具通道：候选值是 2，门控值是 0.1，相乘后得到 0.2，这个候选通道对后续输出的影响就较小。若门控值接近 1，候选值大体保留；若门控值为负，结果会改变符号。实际门控值由输入和训练参数计算，不是人工写死的开关，也不是 0 到 1 之间的布尔选择。

GLU 的关键是“两个投影相乘”。把候选分支记为 $u$、门控分支记为 $g$，逐元素乘法记为 $\odot$，最后再投回模型宽度：

$$
u=xW_u+b_u,\qquad
g=\phi(xW_g+b_g),\qquad
h=u\odot g,\qquad
y=hW_d+b_d
$$

GLU 原始形式用 sigmoid 作为门控函数；GLU 变体会替换它。SwiGLU 使用 SiLU/Swish 作为门控分支的激活函数。它不是单纯把 ReLU 替换成 SiLU，而是增加了一条投影支路和一次逐通道相乘（[Shazeer，2020](https://arxiv.org/abs/2002.05202)）。

## 5.5 SwiGLU 的三组投影

继续跟踪同一个向量 $x$。SwiGLU 先用一组参数产生门控值，再用另一组参数产生候选值；两组结果逐元素相乘后，由第三组参数投回模型宽度：

$$
g=\mathrm{SiLU}(xW_g),\qquad
u=xW_u,\qquad
y=(g\odot u)W_d
$$

$W_g$ 和 $W_u$ 都把宽度从 $D$ 扩到 $M$，$W_d$ 再从 $M$ 映射回 $D$。SiLU 定义为 $x\sigma(x)$，其中 $\sigma$ 是 sigmoid。许多模型的 SwiGLU 实现省略偏置，但要以具体配置为准。

这个结构的直觉是：网络不只生成一份扩展表示，还能根据同一个输入调整各个通道的贡献。它可能帮助模型学习更合适的 FFN 变换，但是否改善目标模型，要看训练和评测，不能仅从公式推出。

## 5.6 参数匹配时，不要固定相同的中间宽度

现在比较两层 dense FFN 和 SwiGLU。dense FFN 有两组 $D\times M$ 矩阵，约 $2DM$ 个矩阵参数；SwiGLU 有 gate、up、down 三组，约 $3DM$ 个矩阵参数。

因此，如果两者都把中间宽度设为同一个 $M$，SwiGLU 的矩阵参数约多一半。若要比较近似相同的参数量，就应把 SwiGLU 的中间宽度调小，而不是固定 $M$ 后直接比较：

$$
3D M_{\mathrm{SwiGLU}}\approx 2D(4D),\qquad
M_{\mathrm{SwiGLU}}\approx\frac{8}{3}D
$$

以 $D=4096$ 为例，dense FFN 取 $M=16384$ 时约有 134,217,728 个矩阵参数；SwiGLU 取 $M=11008$ 时约有 135,266,304 个，约为前者的 1.008 倍。这里匹配的是矩阵参数量，不是模型质量、训练成本或推理延迟。

## 5.7 SwiGLU 的实验证据能说明到哪里

[Shazeer 的 GLU 变体研究](https://arxiv.org/abs/2002.05202)在 T5 序列到序列模型中比较 ReGLU、GEGLU、SwiGLU 等 FFN 变体，并缩小门控版本的中间宽度以匹配参数量和计算量。作者在 C4 span-filling 目标的 held-out log-perplexity 上报告 GEGLU 和 SwiGLU 表现较好；下游微调结果则有噪声。这个证据支持“门控变体在该实验设置下表现较好”，不支持“所有 decoder-only 模型都必然从 SwiGLU 获益”。

| 资料 | 公开内容 | 能支持到哪里 |
| --- | --- | --- |
| [Shazeer，2020](https://arxiv.org/abs/2002.05202) | T5 序列到序列设置中，用等参数、等计算方式比较多种 GLU 变体 | 只说明论文模型、C4 span-filling 目标与对应评测中的结果；微调结果有噪声 |
| [PaLM，2022](https://arxiv.org/abs/2204.02311) | 报告采用 SwiGLU 和三组矩阵的 MLP | PaLM 同时做了多项架构改动，不能将整模型表现归因于 SwiGLU |
| [LLaMA，2023](https://arxiv.org/abs/2302.13971) | 报告使用 SwiGLU，并把中间宽度设为常见 $4D$ 的约 $2/3$ | 这是模型的配置选择，不是所有模型等质量、等延迟的证明 |

## 5.8 用短代码对应 SwiGLU 的张量形状

上一节说明了三组投影的作用。下面用 PyTorch 写出同一个过程。假设输入张量为 $[B,T,D]$：gate 和 up 两条投影都变成 $[B,T,M]$，逐元素相乘后，down projection 返回 $[B,T,D]$。

**代码状态：静态审阅，未运行。** 这是一个依赖 PyTorch 的 FFN 子层片段，不是可独立运行的训练脚本；它不包含 attention、残差或归一化。

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)
~~~

这段代码可以和公式逐项对照：gate_proj 对应 $W_g$，up_proj 对应 $W_u$，down_proj 对应 $W_d$，乘法对应 $\odot$。PyTorch 的 Linear 层会处理输入最后一维，所以 $B$ 和 $T$ 两个维度保留。代码中的张量对应关系是要点；它本身不代表一个完整训练或推理服务实现（[PyTorch 2.9 Linear 文档](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Linear.html)）。

## 5.9 MoE：每个 token 只经过一部分 FFN experts

Dense FFN 是每个 token 都走同一条参数路径。若模型想增加可选择的 FFN 参数，但又不让每个 token 都计算全部 FFN，可以准备多个 FFN experts，再由 router 根据 token 当前的隐藏表示选择其中几个。这就是稀疏混合专家（Mixture of Experts，MoE）放在 FFN 子层时的基本想法。

继续看那条客服消息。Attention 处理后，每个位置都有自己的隐藏向量。router 读其中一个向量，对候选 experts 打分；假设 top-2 选出 E1 和 E3。下面的编号只是示意，不表示 E1 一定学会“退款”，E3 一定学会“账单”。expert id 不会自动变成人类命名的领域类别。

一次 token 路径可以按四个动作追踪：

1. **打分和选择：** router 根据当前 token 的隐藏向量选择 top-k experts，并产生相应组合权重。
2. **分发：** 将这个 token 的表示送到被选中的 experts。多个 token 若选中同一 expert，可以在实现中聚到该 expert 的计算批次。
3. **计算：** 被选中的 experts 分别运行各自的 FFN；这个 FFN 可以是 SwiGLU。没有被选中的 experts 不处理该 token。
4. **合并并放回：** 按模型定义组合各 expert 输出，并放回原 token 的位置，交给 Transformer block 后续部分。

| token（示意） | router 选出的 experts | 这个 token 的 FFN 输出 |
| --- | --- | --- |
| $x_1$ | E1、E3 | $w_1(x_1)F_1(x_1)+w_3(x_1)F_3(x_1)$ |
| $x_2$ | E2、E4 | $w_2(x_2)F_2(x_2)+w_4(x_2)F_4(x_2)$ |

这里的路由关系和权重是教学示意，不对应某个已训练模型。两条路径说明：不同 token 可以选不同 experts；同一 token 的候选 expert 输出再按权重组合。实际模型由 router 和 checkpoint 决定。

对单个 token，MoE 的输出常写成：

$$
y_i=\sum_{e\in\mathcal{S}(x_i)}w_e(x_i)F_e(x_i),\qquad
|\mathcal{S}(x_i)|=k
$$

$\mathcal{S}(x_i)$ 是选中集合，$F_e$ 是 expert 输出，$w_e$ 是组合权重。不同架构可能采用不同的打分、归一化和溢出处理方法；本章先建立 token 的计算路径，具体路由策略留在[第 21 章](./21-MoE路线Switch-GShard-Mixtral-DeepSeek.md)展开。

## 5.10 总参数与每 token 使用参数是两本账

用一个小账本区分 MoE 的参数口径。假设一个 MoE 层有 8 个 routed experts，每个 expert 有 10M 个矩阵参数，router 有 1M 个参数，每个 token 选 top-2。这里暂时忽略 attention、其他层和偏置：

| 账本 | 参数量 | 表示什么 |
| --- | ---: | --- |
| 所有 experts | $8\times10\mathrm{M}=80\mathrm{M}$ | 模型包含的专家参数 |
| 一个 token 选中的 experts | $2\times10\mathrm{M}=20\mathrm{M}$ | 该 token 实际经过的 expert 参数 |
| router | $1\mathrm{M}$ | 选择路径所需的参数 |

这个例子里，MoE 层总参数约 81M，每 token 经历的参数约 21M。真实模型还包含 attention、embedding、共享层和其他参数；不同资料对 router/shared 参数是否计入 active 数量也可能使用不同口径，读模型卡时要看定义。

一般地，若有 $E$ 个等大小 routed experts，每个有 $P_e$ 个参数，router 有 $P_r$ 个参数，其他总会参与的共享部分有 $P_{\mathrm{shared}}$ 个参数，则：

$$
P_{\mathrm{total}}=P_{\mathrm{shared}}+EP_e+P_r
$$

每个 token 选 $k$ 个 experts 时，单 token 使用的参数可近似写为：

$$
P_{\mathrm{active}}(x)=P_{\mathrm{shared}}+kP_e+P_r
$$

如果 experts 大小不同，就把 $kP_e$ 换成当前被选中 experts 的参数量之和。Active 参数是模型结构与路由的统计口径，不会自动等于 FLOPs、显存用量或延迟。

[Mixtral 8x7B 论文](https://arxiv.org/abs/2401.04088)报告每层有 8 个 FFN experts、每个 token 选择 2 个，并给出约 47B 的 total 参数和约 13B 的 active 参数。不能用 $2/8$ 直接算出整模型 active/total 比，因为 attention 和其他共享参数也在账本里。

从部署角度看，MoE 也没有让未选中的 expert 权重凭空消失。模型 checkpoint 包含整套专家参数；服务要按部署方案让它们可访问，可能把不同 experts 分布到多张 GPU，也可能使用其他存储或切分方式。跨 GPU 时，被选中的 token 表示需要到达对应 expert 所在设备，结果还要回到原 token 路径；因此通信、权重放置和设备负载是额外成本，需按具体 serving 实现评估。MoE 的全模型成本比较由[第 22 章](./22-Dense与MoE训练服务trade-off.md)展开。

## 5.11 SwiGLU 与 MoE 是两条不同的架构轴

现在可以把三个名词放回各自位置：

- **Dense FFN**：一个 FFN 以同一组参数处理每个位置。
- **SwiGLU**：改变一个 FFN 内部的通道变换方式，使用 gate、up、down 三组投影。
- **MoE**：在多个 FFN experts 之间，按 token 选择少量计算路径。

因此，一个 MoE expert 自己可以用 SwiGLU；Mixtral 论文就报告其 experts 使用 SwiGLU。SwiGLU 改的是 expert 内部怎样计算，MoE 改的是当前 token 会调用哪些 experts。

若 experts 分布在多张 GPU 上，路由还会变成一次实际的数据移动：token 表示被送往专家所在设备，expert 计算后再把结果送回原位置。Mixtral 论文将这一路径与 Expert Parallelism 联系起来；DeepSpeed 的 MoE 教程也把 expert-parallel group 中分布 experts 作为一种实现方式。具体通信和负载代价取决于拓扑、路由和 batch，因此这里只把它作为成本入口，细节见本册第 21、22 章与第五册的训练内容（[Mixtral](https://arxiv.org/html/2401.04088v1)，[DeepSpeed MoE 教程](https://www.deepspeed.ai/tutorials/mixture-of-experts/)）。

| 代表路线 | 原始材料披露的设计 | 阅读结果时要保留的条件 |
| --- | --- | --- |
| [GShard](https://arxiv.org/abs/2006.16668) | Transformer 的 position-wise FFN 可替换为 MoE 路径，并结合自动分片 | 作者结果绑定其多语言翻译、模型和 TPU 设置 |
| [Switch Transformer](https://www.jmlr.org/papers/v23/21-0998.html) | 研究 top-1 路由以简化稀疏选择 | top-1 并不自动保证所有环境更快，仍受通信、容量与实现影响 |
| [Mixtral](https://arxiv.org/abs/2401.04088) | 每层 8 个 FFN experts、每 token 选 2 个，expert 是 SwiGLU FFN | 47B/13B 是作者的模型统计，不等于通用质量、显存或延迟比例 |
| [DeepSeekMoE](https://aclanthology.org/2024.acl-long.70/) | 研究更细粒度的 routed experts 与 shared experts | 结构设计不等于专家必然形成可读的领域分工 |

不要看到路由表里某个 expert 常处理一种输入，就直接称它是该领域专家。要证明专业化，需要明确分析方法、数据和任务；router 选择频率只是线索，不能替代因果分析或控制实验。

## 5.12 自测与本章小结

遇到一个模型配置，可以按顺序问：

1. 这个 block 用 dense FFN 还是 MoE？
2. 若是 gated MLP，里面有几组投影，中间宽度是否与参数比较口径相符？
3. 若是 MoE，每个 token 选几个 experts？模型报告的 total 和 active 参数各包括哪些部分？
4. 专家权重怎样放置，token 路由是否跨设备？报告的性能是在什么 batch、硬件和服务实现下测得？

**面试回答示例：**

> Transformer 的 FFN 对各 token 位置分别应用同一组参数，把通道表示扩宽、变换后再映射回模型宽度。SwiGLU 在 FFN 内增加 gate 和 up 两条投影，通过逐通道相乘调节中间表示，所以同宽度下参数比两矩阵 FFN 多，比较时要匹配参数或计算口径。MoE 则在多个 FFN experts 中按 token 选一部分执行。它可以增加整个模型包含的参数，同时让单个 token 只经过其中一部分；但模型还要存放或分布整套专家权重，路由通信和设备负载也会产生成本。因此我会分开看 total 参数、active 参数、权重部署、FLOPs 和目标负载下的延迟。

**练习：**

1. 对输入形状 $[B,T,D]$，写出 dense FFN 和 SwiGLU 的中间张量形状，并指出两个 token 是否共用投影参数。
2. 取 $D=4096$，计算 dense $M=4D$ 与 SwiGLU $M=11008$ 的矩阵参数量。说明它们匹配了什么、没有匹配什么。
3. 用客服消息作为例子，解释 GLU 的通道门控与 MoE 的 expert 路由分别发生在哪个层面。
4. 阅读 Mixtral 论文，解释 47B total 与 13B active 描述什么，并列出 active 参数无法单独回答的两项服务成本。
5. 查一个公开 MoE 模型的推理实现，追踪 selected token 如何发给 expert、输出如何回到原位置；记录所用代码版本和硬件，不把旧教程的性能数字当作当前系统的保证。

本章从 dense FFN 的逐位置通道变换讲起，解释 SwiGLU 如何在 FFN 内增加通道门控，再沿单个 token 的打分、选择、分发、expert 计算和结果合并讲解 MoE。第六章接着说明 attention 与 FFN 的输出如何通过 residual stream 进入更深层网络，以及归一化对训练稳定性的作用，见[第 6 章](./06-residual-layernorm-rmsnorm-prenorm与训练稳定性.md)。

## 本章面试题

**Q1：注意力之后 token 表示还要经过什么？**
回答要点：通常经过带有残差和归一化的前馈网络：每个位置独立做线性变换、非线性激活和通道混合，最后回到 hidden 维。FFN 增加非线性表达与容量，不是跨 token 的信息路由。

**Q2：Dense FFN 的计算和参数有什么特点？**
回答要点：两层线性（或更多）与激活，每个位置使用同一套参数；参数量随 hidden×intermediate 增长。所有 token 都经过全部参数，计算规则简单、并行度高，但容量使用没有按 token 条件化。

**Q3：GLU 与 SwiGLU 是什么？**
回答要点：GLU 用一条投影产生门控信号，逐元素乘到另一条表示上；SwiGLU 采用 Swish/SiLU 激活作为门控，常见三组线性（gate、up、down）。门控让模型按输入调节通道，但增加参数和计算。

**Q4：参数匹配时为什么不能固定中间宽度？**
回答要点：加入 gate 投影后总参数量增加，若还沿用原 intermediate size，FLN 参数会比普通两层 FFN 多。公平比较通常调整 width 使参数量接近，再比较质量和吞吐；不匹配会把容量差异当成结构收益。

**Q5：SwiGLU 的实验证据能说明到哪里？**
回答要点：原论文在特定模型、数据和任务上报告 loss/质量改善；它不能保证其他规模、数据或硬件同样受益。门控还会增加 kernel 与内存流量，实际部署需要测完整训练/推理曲线。

**Q6：MoE FFN 与 Dense FFN 的根本区别是什么？**
回答要点：MoE 在前馈层设置多个专家，router 对每个 token 选择少量专家（top-k），在单次前向中只激活部分参数；总参数可很大但每 token 计算受控。router、负载均衡和通信成为新成本。

**Q7：总参数和每 token 活跃参数有什么区别？**
回答要点：总参数是模型存储的全部权重；每 token 活跃参数是前向时沿其路由路径实际参与的权重（再加共享部分）。存储、显存、训练通信和单 token 计算由不同口径决定，不能混用。

**Q8：MoE 的 router 可能带来哪些问题？**
回答要点：会出现负载不均、某些专家过载或饿死、路由崩塌、训练不稳定的问题；需要 load balancing loss、容量因子或调度策略。专家数量多还会增加通信和部署复杂度。

**Q9：SwiGLU 和 MoE 是替代关系吗？**
回答要点：不是。SwiGLU 是前馈单元的激活/门控形式，MoE 是前馈层的多专家条件路由；一个模型可以同时在专家内使用 SwiGLU。它们改变的是不同结构轴，可组合。

**Q10：怎样设计一个 SwiGLU/MoE 的实现核对实验？**
回答要点：先检查张量 shape（gate/up/down、专家维度）、参数计数与激活函数，确认门控是逐元素乘而非拼接；再固定数据、预算和精度比较 loss、吞吐、显存与负载均衡，替换开关做消融并记录版本。
