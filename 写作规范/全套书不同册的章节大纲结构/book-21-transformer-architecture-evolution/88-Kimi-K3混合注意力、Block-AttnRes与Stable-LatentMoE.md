# 第 88 章 Kimi K3：混合注意力、Block AttnRes 与 Stable LatentMoE

本章以 Kimi K3 报告 v2 和固定配置 revision 为模型级证据，围绕序列、深度、通道三个信息流轴解释混合注意力、Block AttnRes 与 Stable LatentMoE 怎样协同。读者应能描述每条路径保存或选择的对象，核算主要结构参数，并区分架构披露、训练结果和 serving/Agent 评测。研究入口见[Kimi K3 架构来源记录](../../../research/model-update-2026-09/kimi-k3-source-notes.md)。

## 88.1 Kimi K3 的结构账本：三条信息流的分工

本节建立全章共同坐标：KDA 与 Gated MLA 沿 token 序列处理状态；Block AttnRes 沿层深度选择同一 token 的历史表示；Stable LatentMoE 沿通道维度划分共享与稀疏专家计算。用配置字段固定 K3 的层数、宽度、注意力组成、专家池和上下文长度，再把模型结构与权重驻留、系统吞吐、Agent 评测主张分开，避免把不同资源账本和证据来源混为一谈。

### 88.1.1 序列、深度与通道三个轴

说明序列混合、深度残差与通道 FFN 分别保存或选择什么对象；区分固定形状递归 state、随 token 位置增长的 KV latent、block-level 深度表示和 per-token routed experts。将其计算作用与代价成对组织，明确三轴可互补但不能互相替代。

### 88.1.2 把报告参数映射到固定模型配置

依据 K3 技术报告表格和固定 Hugging Face config revision，列出 93 层、69 KDA/24 full-attention 层、hidden size 7168、96 heads、896 routed experts、top-16、两个 shared experts、latent MoE width 3584、expert intermediate width 3072 及最大 1,048,576-token 配置。保留报告表格的精确参数口径 2.78T total/104.2B activated，并解释摘要中 2.8T/104B 是约数；配置证明结构字段而非权重已下载或本地推理已验收。

### 88.1.3 把架构披露与系统主张分开

建立模型配置、报告实验、实现入口和独立运行结果之间的证据界限。Activated parameters、resident weights、KV/recurrent state、通信缓冲区与 workspace 分账；context 长度与任务检索质量分开。将 serving、kernel、工具宿主和 harness 结果留给对应书册。

## 88.2 混合注意力：KDA 状态与 Gated MLA 全局读取

本节围绕 K3 的 3:1 KDA/Gated MLA 排布解释递归序列状态与逐位置全局读取为何互补。应覆盖 23 组四层节奏、末尾附加 MLA、69/24 总层数；KDA 的逐通道衰减与 delta correction；K3 bounded log-decay 与 Kimi Linear 负 Softplus 的版本差别及其 chunk-tile 数值/执行理由；Gated MLA 的 latent cache、NoPE、input-dependent full-rank output gate。KDA 一般推导与 MLA cache 细节由相邻章节主讲，本章呈现 K3 组合和配置。

### 88.2.1 93 层中的 KDA 与 Gated MLA 排布

说明每三层 KDA 接一层 Gated MLA，重复 23 次后再增加末尾 Gated MLA；由此得到 69 个 KDA 层和 24 个 full-attention 层。指出每个 attention layer 后接 Stable LatentMoE，解释递归路径和全局路径的层间职责，而不将 3:1 写成通用最佳比例。

### 88.2.2 KDA 怎样衰减并纠正递归状态

用状态矩阵、key、value、query、逐通道 retention factor 与 write strength 说明一次递推：旧状态按通道衰减；当前 key 读出预测 value；预测误差沿 key 定向写回；query 读取更新后的状态。大纲要求正文给出可复走的数值状态变化，同时标明教学值不是 K3 参数或训练日志；完整 KDA 前置推导链接第 61 章。

### 88.2.3 下界衰减怎样连接到 16-token tile

核验 K3 将负 Softplus 改为 g_min=-5 的 scaled sigmoid，得到 log-decay 下界和 retention 下界；说明报告如何据 16-token tile 的累计范围避免过大倒数重缩放，并让 causal diagonal 与 off-diagonal tiles 统一使用 dense Tensor Core 矩阵乘法。区分该设计理由与普遍 wall-clock 加速保证，指出 16-token tile 是报告中的数值/计算分块口径，不是最长记忆窗口。

### 88.2.4 Gated MLA 提供全局读取，输出门调节读回通道

说明 MLA 对每个历史位置保留低维 KV latent，依旧提供全局 token-to-token 内容交互；cache 随上下文长度增长但每位置 payload 较紧凑。K3 的 NoPE 限定为 MLA query/key 不加显式位置变换，不能解释为没有顺序信息；交错 KDA 提供位置敏感、近期性相关的混合。区分 MLA attention 输出门和 KDA recurrent output gate 的作用对象，避免写成 cache 路径选择。

## 88.3 Block AttnRes：沿深度选择 K3 历史表示

本节把 AttnRes 定义为沿网络深度而非 token 轴读取同一个 token 的表示。先与固定残差累加比较，再说明 Block AttnRes 如何将块内层输出求和、保留块级来源与当前块 partial。结合 93 层/8 blocks/12-layer size/partial final block/embedding source 的 K3 数量口径，追踪一条 token 进入块、更新 partial、形成摘要的过程，并解释由逐层来源转为块级来源时的内存通信收益和细粒度信息代价。

### 88.3.1 从固定残差和到深度方向读取

区分普通 residual 的连续累加与 AttnRes 的可选择读取；交代 per-layer pseudo-query、经 RMSNorm 的来源评分和 softmax 加权。说明 query 参数按读取位置学习，权重会随 token 的历史表示而变。第 75 章与原论文承接完整方法和受控实验，本节只建立理解 Block AttnRes 所需的机制。

### 88.3.2 K3 的八个层块与九个深度来源

按报告 v2 与固定 config 解释 93 层分为 8 个 block、块宽配置为 12；算出 7 个完整块和 9 层的 partial final block。embedding 作为单独来源，故共有 8 个块摘要加 embedding，即 9 个来源。明确 block 数、block size 和含 embedding 来源数不是同一概念，也不与原 AttnRes 论文/Kimi Linear 的其他计数口径混用。

### 88.3.3 跟踪一个 token 穿过当前块

以位于第三块的第 25 层和第 26 层说明来源集合变化：块首层读取 embedding 与已完成块；块内后续层增加当前 partial；层输出进入 partial sum；块完成后 partial 成为后续块可读摘要。说明最终输出聚合块表示，同时指出同一块内部的独立层结果不再作为逐层永久来源。

## 88.4 Stable LatentMoE：在 latent 空间路由专家

本节解释 K3 的 MoE 为什么同时改变 routed expert 的表示宽度、路由偏置和分支幅值控制。用 full-width shared path 与 lower-projected routed path 展开一个 token 的通道流，区分 7168 主干宽度、3584 routed latent width 和 3072 专家中间宽度；讲清 896/top-16/2-shared 的配置。然后拆开 Top-k dispatch 与 mixture weighting，解释 QB 的批次 margin/quantile 更新及下一步生效规则，并说明 RMSNorm 与 SiTU-GLU分别针对什么数值问题。不能把稀疏激活直接推导成实际速度收益或全局稳定保证。

### 88.4.1 两条分工不同的专家路径

说明两个 shared experts 对每个 token 始终在 full width 上计算；routed path 先将 hidden 表示投影到 3584 latent width，选中专家在低宽表示上计算，聚合后经 RMSNorm 与 up-projection 回到 7168。将专家中间宽度 3072 与上述两种表示宽度分开；指出下/上投影降低 routed expert 的宽度成本，也增加投影与路由代价。

### 88.4.2 路由选择和 mixture weight 是两个决定

定义 sigmoid router raw score、加 expert-specific bias 后的 Top-16 选择，以及选中后由 raw scores 归一化的 mixture weight。解释 bias 管 dispatch，不进入输出权重；top-16 routed choices 也不包括两个始终参与的 shared experts。区分选择集合、加权合成与专家语义，避免把专家人工命名为预先固定的能力模块。

### 88.4.3 Quantile Balancing 怎样按批次边界校准 bias

定义 m tokens、n experts、top-k 下目标平均负载 q=mk/n；说明当前 bias 下 Top-(k+1) 的第 k+1 个分数如何成为每 token cutoff，再用各专家相对 cutoff 的 score margins 取目标 quantile 得到新 bias并中心化。说明当前批次使用旧 bias、更新在下一训练步生效、推理冻结 bias。以报告 Figure 5 的 8 tokens/4 experts/top-1、负载 (4,3,1,0) 到 (2,2,2,2) 教学图展示目标计数，同时注明原图未提供路由分数矩阵，不能伪造实际 bias；大规模 histogram all-reduce 是近似全局 quantile 的实现说明。

### 88.4.4 归一化和软饱和控制 routed 分支幅值

说明 routed aggregation 后的 RMSNorm降低不同专家混合导致的尺度敏感性；SiTU-GLU 以 scaled tanh 对 gate/up 分支做软饱和，K3 报告的常数为 beta1=4、beta2=25，单个激活乘积有绝对上界 100。此上界只针对激活单元，不保证整条网络或任何硬件/精度下训练稳定；与 QB 的负载均衡职责分开。

## 88.5 Native Vision：视觉特征进入共享主干

本节只建立 K3 的原生视觉信息路径：MoonViT-V2 编码图像/视频，经轻量 MLP projector 投入共享 embedding，再进入同一主干。报告披露 27 层、约 401M 参数和 patch size 14，并称语言与视觉从预训练开始联合优化；不扩展成视觉 patch、视频采样、空间编码、图像预处理或 serving 教程，相关多模态细节由第十五册承接。

### 88.5.1 从图像和视频到共同表示

解释 encoder、projector 与 shared backbone 的职责和数据边界；指出 projector 对齐表示空间，视觉 token 与文本 token 后续共享主干，而非转交给独立语言模型。区分报告参数披露与服务端输入预处理/吞吐结论。

### 88.5.2 视觉结构披露的范围

归纳报告关于 joint training 与交错视觉/文本 token 的模型披露，列出本章不负责展开的视觉 patch、帧采样、分辨率和多模态训练细节，并链接第十五册。不得用视觉 benchmark 或视觉 encoder 参数量推导未披露的预处理规则和生产效率。

## 88.6 从公开报告能得出什么结论

本节将架构字段、训练路线、整体 scaling 主张和任务评测分层。说明 1M context 需要长度课程、长文本数据和匹配任务训练，字段长度不等于长距离检索保证；约 2.5× overall scaling efficiency 是报告对架构/数据/训练组合的归因，不是单一模块消融。最后明确 serving、推测解码、Agent 状态与 benchmark 的跨书去向，并给出读者按结构路径复述和核验报告主张的任务。

### 88.6.1 一百万 token 是长度支持，不是任务保证

依据报告与配置区分 context 上限和任务能力证据。说明报告的 8K、64K、256K 到 1M 渐进扩展、长文本/视频数据清洗与任务构造；强调长度本身不会带来长距离能力。评价需绑定任务、信息分布、干扰、评分与采样条件，不能把 NoPE、KDA 或层比单项当成 1M 质量因果解释。

### 88.6.2 约 2.5 倍 scaling efficiency 不能归因给单一组件

保留报告的整体比较措辞和组合因果范围；区分架构、数据、训练、预算、模型规模与评估条件。说明单组件归因需要匹配控制实验；activated parameters 不等于显存、延迟或系统吞吐，成本仍须按权重、KV/recurrent state、通信和 workspace 分开核算。

### 88.6.3 用一张架构账本复核模型主张

给出配置、报告实验、实现/系统和独立评测四层提问，回链 KDA/AttnRes/LatentMoE 的本册基础章节，以及第十七册 Agent 发布评测和第二十四册 speculative decoding/serving。以三个结构练习收束：追踪混合注意力状态、走查 Block AttnRes 局部来源、把 1M 或 scaling 主张拆成配置/证据/待测项。旧稿中的运行时内容不宣称已迁移，覆盖情况交由跨册复审。

