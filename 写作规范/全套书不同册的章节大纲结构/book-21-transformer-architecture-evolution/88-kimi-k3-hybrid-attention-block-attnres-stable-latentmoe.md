# 第 88 章：Kimi K3：混合注意力、Block AttnRes 与 Stable LatentMoE 章节大纲

## 本章中心思想

本章把 Kimi K3 看作一套沿三个方向安排信息流的混合专家（Mixture of Experts，MoE）架构：沿 token 序列，Kimi Delta Attention（KDA）的递归状态和门控多头潜变量注意力（Gated MLA）的逐 token 全局读取交替工作；沿网络深度，注意力残差（Attention Residuals，AttnRes）为同一个 token…

## 小节中心思想与知识范围

## 88.1 Kimi K3 的结构账本：三条信息流的分工

中心思想：读模型架构时，先问信息沿哪个维度移动。KDA 更新的是同一注意力头在 token 序列上的递归状态；Gated MLA 按位置保存压缩后的 KV latent，供之后的 token 全局读取。

### 88.1.1 序列、深度与通道三个轴

中心思想：读模型架构时，先问信息沿哪个维度移动。KDA 更新的是同一注意力头在 token 序列上的递归状态；Gated MLA 按位置保存压缩后的 KV latent，供之后的 token 全局读取。

### 88.1.2 把报告参数映射到固定模型配置

中心思想：技术报告的比较表给出 K3 约 2.78T 总参数、104.2B activated parameters、93 层、7168 hidden dimension 和 96 个 attention heads；摘要中将参数量约写为 2.8T 与 104B。

### 88.1.3 把架构披露与系统主张分开

中心思想：“有 16 个 routed experts 被选中”是路由结构；“请求能以某个吞吐运行”还取决于权重布局、专家并行、通信、缓存、调度与硬件。“支持 1M context”是长度配置和训练路线披露；它不保证任意任务都能从百万 token 中准确找回信息。

## 88.2 混合注意力：KDA 状态与 Gated MLA 全局读取

中心思想：K3 主干以每 3 层 KDA 后接 1 层 Gated MLA 的节奏重复 23 次，得到 69 个 KDA 层和 23 个周期性 MLA 层；末尾再加 1 个 Gated MLA，因此总计 93 层和 24 个 full-attention 层。

### 88.2.1 93 层中的 KDA 与 Gated MLA 排布

中心思想：K3 主干以每 3 层 KDA 后接 1 层 Gated MLA 的节奏重复 23 次，得到 69 个 KDA 层和 23 个周期性 MLA 层；末尾再加 1 个 Gated MLA，因此总计 93 层和 24 个 full-attention 层。

### 88.2.2 KDA 怎样衰减并纠正递归状态

中心思想：先看单个注意力头。它的状态矩阵把 key 特征与 value 特征联系起来。新 token 到来时，KDA 先按 key 通道衰减旧状态，再用当前 key 检查旧状态对当前 value 的预测误差，最后沿当前 key 写入一份修正。

### 88.2.3 下界衰减怎样连接到 16-token tile

中心思想：若 log-decay 可以任意趋向负无穷，连续衰减的倒数可能很大；chunkwise 并行计算要把 token 对之间的累积衰减展开，这会扩大中间值的动态范围。

### 88.2.4 Gated MLA 提供全局读取，输出门调节读回通道

中心思想：Gated MLA 为每个历史位置保存低维 KV latent，再从这些位置做全局 attention；这与 KDA 的固定形状递归状态不同。NoPE 表示 K3 的 MLA query/key 不加显式位置编码，并不表示模型完全没有顺序信息：因果可见范围仍由 mask 决定，交错的 KDA 提供位置敏感、近期性相关的序列混合。

## 88.3 Block AttnRes：沿深度选择 K3 历史表示

中心思想：普通残差把这一层的新变换加到已有表示上，后续层沿着一个累积状态继续计算。AttnRes 则沿网络深度读取同一 token 的较早表示：每个读取位置使用学习得到的 pseudo-query，对可用来源打分，再把表示加权汇合。

### 88.3.1 从固定残差和到深度方向读取

中心思想：普通残差把这一层的新变换加到已有表示上，后续层沿着一个累积状态继续计算。AttnRes 则沿网络深度读取同一 token 的较早表示：每个读取位置使用学习得到的 pseudo-query，对可用来源打分，再把表示加权汇合。

### 88.3.2 K3 的八个层块与九个深度来源

中心思想：若把 93 层的每一个输出都长期保存，后续读取就要面对逐层增长的历史表示，并增加内存和跨 pipeline stage 的通信。Block AttnRes 将相邻层输出求和，作为下一块可读的摘要。

### 88.3.3 跟踪一个 token 穿过当前块

中心思想：以第 25 层的 token 表示为例。第 25 层位于第三个 12 层块。它是该块第一层，只能从 embedding 和前两个已完成块的摘要中选择输入。第 25 层产生的新表示进入第三块的 partial sum；第 26 层读取时，候选集合便多出这个当前块 partial。

## 88.4 Stable LatentMoE：在 latent 空间路由专家

中心思想：MoE 的 router 不是先给专家贴上“数学”“语法”等人工标签；它根据 token 表示选择少数专家，专业分工由训练形成。K3 把两类工作路径拆开：两个 shared experts 对每个 token 都在 full hidden width 上计算；routed experts 只处理路由选中的 token，而且先进入较窄的 latent 表示。

### 88.4.1 两条分工不同的专家路径

中心思想：MoE 的 router 不是先给专家贴上“数学”“语法”等人工标签；它根据 token 表示选择少数专家，专业分工由训练形成。K3 把两类工作路径拆开：两个 shared experts 对每个 token 都在 full hidden width 上计算；routed experts 只处理路由选中的 token，而且先进入较窄的 latent 表示。

### 88.4.2 路由选择和 mixture weight 是两个决定

中心思想：对 token $i$ 和 expert $j$，router 先产生分数 $s_{i,j}$。当前 expert bias $b_j$ 加在分数上，只用于选择 Top-$k$；选中后，组合专家输出的权重仍用原始 router 分数归一化：

### 88.4.3 Quantile Balancing 怎样按批次边界校准 bias

中心思想：大量专家下，若常用固定步长根据“过载/欠载”增减 bias，步长太小会调得慢，太大又可能让负载来回摆动。Quantile Balancing（QB）直接从这批 token 的路由分数边界估计每个专家所需的 bias。

### 88.4.4 归一化和软饱和控制 routed 分支幅值

中心思想：routed 分支经过下投影、带门控的专家 FFN 和上投影，多个矩阵运算串在一起；不同专家输出和 mixture weight 组合后，聚合幅值也可能变化。K3 在 routed 聚合后、上投影前加入 RMSNorm，降低不同路由组合带来的尺度变化。

## 88.5 Native Vision：视觉特征进入共享主干

中心思想：K3 报告把视觉输入路径描述为 MoonViT-V2 编码图像与视频帧，再由轻量 MLP projector 将视觉特征映射到共享 embedding 空间，之后和文本一起进入同一主干。

### 88.5.1 从图像和视频到共同表示

中心思想：K3 报告把视觉输入路径描述为 MoonViT-V2 编码图像与视频帧，再由轻量 MLP projector 将视觉特征映射到共享 embedding 空间，之后和文本一起进入同一主干。

### 88.5.2 视觉结构披露的范围

中心思想：报告称视觉和语言从预训练开始联合优化，视觉与文本 token 在共享主干中交错处理。对本章而言，读者需要掌握的是视觉输入怎样汇入共享信息流；视觉 patch、视频采样、空间位置编码、分辨率和多模态训练细节由第十五册多模态模型章节主讲。

## 88.6 从公开报告能得出什么结论

中心思想：K3 固定 config 的最大位置字段为 1,048,576，报告也将模型描述为支持最多 1M-token context。但长度上限只说明模型和训练路线面向这一范围，不能回答模型能否在任意位置稳定检索、比较或综合信息。

### 88.6.1 一百万 token 是长度支持，不是任务保证

中心思想：K3 固定 config 的最大位置字段为 1,048,576，报告也将模型描述为支持最多 1M-token context。但长度上限只说明模型和训练路线面向这一范围，不能回答模型能否在任意位置稳定检索、比较或综合信息。

### 88.6.2 约 2.5 倍 scaling efficiency 不能归因给单一组件

中心思想：K3 报告相对 Kimi K2 给出约 2.5× overall scaling efficiency 提升，并把它联系到架构、数据和训练改进的组合。这是报告方给出的整体 scaling 结论，不是 KDA、AttnRes、Stable LatentMoE 或 QB 某一项的单因素消融。

### 88.6.3 用一张架构账本复核模型主张

中心思想：复核一个模型报告时，可把结论拆成三问：配置能确认什么结构字段；报告披露的训练与实验在什么条件下支持某项能力；哪些吞吐、部署、工具和任务成功主张还依赖实现或 harness。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
