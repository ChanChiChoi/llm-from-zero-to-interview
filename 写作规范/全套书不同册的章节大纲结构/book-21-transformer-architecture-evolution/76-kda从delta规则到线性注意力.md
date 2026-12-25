# 第 76 章：Kimi Delta Attention：从可更新记忆到线性注意力 章节大纲

## 本章中心思想

Kimi Linear 的关键设计不是单独把全注意力换成递归状态。它让大多数 token-mixing 层使用 KDA，再周期性插入全局 MLA；每个 token-mixing layer 后还接 MoE channel-mixing layer。

## 小节中心思想与知识范围

## 76.1 先把 Kimi Linear 拆成三条结构轴

中心思想：Kimi Linear v2 报告的模型设置为 48B 总参数、每 token 3B activated parameters。论文脚注说明 activated-parameter 统计不包含 embedding；因此比较模型时应先确认参数计数口径。

### 76.1.1 48B 总参数和 3B 激活参数描述不同的模型规模

中心思想：Kimi Linear v2 报告的模型设置为 48B 总参数、每 token 3B activated parameters。论文脚注说明 activated-parameter 统计不包含 embedding；因此比较模型时应先确认参数计数口径。

### 76.1.2 每个 block 先做 token mixing，再做 MoE channel mixing

中心思想：论文 Figure 3 把一个 block 画成两步：先由 KDA 或 MLA 混合 token 信息，再由 MoE 做 channel mixing。Kimi Linear 在 token-mixing 层之间重复下面的周期：

### 76.1.3 KDA、MLA 与 NoPE 改变的对象不同

中心思想：KDA 把较早 token 的 key-value 关联递归并入每层自己的有限状态；它不为每个旧 token 保留独立的可读地址。全局 MLA 仍按前缀位置执行 attention，但以每 token latent 表示缓存历史，具体 latent 路径见第 63 章。

## 76.2 一条远程事实怎样经过四层周期

中心思想：设较早的前缀中出现“服务版本为 v2.1”，接近序列末尾的问题要求输出这个精确版本号。沿一组四个 token-mixing layers 追踪，可以看出混合架构提供了哪些路径，也能看出仅有路径还不足以保证答案正确。

### 76.2.1 三个 KDA 层分别更新自己的递归状态

中心思想：token 经过第一个 KDA 层时，该层读取并更新自己的递归状态；后续两个 KDA 层也分别维护各自的状态。于是每一层都能把对后续预测有用的历史特征向前传递，但这些 state 并非一个共享的、保留原 token 地址的全模型摘要。

### 76.2.2 全局 MLA 层提供按位置读取前缀的入口

中心思想：进入周期中的 MLA 层后，当前位置的 query 可以与 causal mask 允许的历史表示做全局 attention。该层按 token 保留 MLA latent cache，因此模型仍有位置级的全局读取路径。

### 76.2.3 后续状态继续处理全局读取产生的表示

中心思想：全局 MLA 输出先经过同一 block 的 MoE channel mixer，然后传给下一个 token-mixing layer。下一个 KDA 层继续把当前表示写入自身递归状态；它没有因此获得 MLA 每个 cache slot 的独立地址。

## 76.3 为什么选择每三层 KDA 接一层全局 MLA

中心思想：纯递归状态能以固定形状处理不断增长的前缀，却必须把历史压进有限状态；全局 MLA 保留按位置读取的入口，但需要随 token 保存 latent。混合设计试图平衡这两种成本和能力。

### 76.3.1 有限状态路径会遇到精确复制和检索压力

中心思想：如果任务只需累计趋势或持续更新某种状态，递归表示可能够用；如果问题要求逐字复制、区分相似实体的字段，或从很远的位置取回确切字符串，有限状态必须在压缩和保留之间作取舍。

### 76.3.2 比例消融在被测设置中选择了 3:1

中心思想：论文 Table 1 比较不同 KDA:MLA 比例的训练和验证困惑度，数字越低越好：

### 76.3.3 3:1 是模型选择，不是 KDA 的定义

中心思想：递归方程定义 KDA 的状态如何变化；3:1 说明 Kimi Linear 如何布置不同 token-mixing layers；消融结果则说明作者为何在该实验中挑选这一布置。

## 76.4 1.4T token 对照支持哪些质量判断

中心思想：论文的 1.4T 对照是阅读 Kimi Linear 架构效果时较有用的一组证据：它让 MLA、GDN-H 与 Kimi Linear 在同一模型规模和训练设置下比较。

### 76.4.1 三种 token mixer 使用相同模型规模和训练设置

中心思想：论文 §5.4 报告三类模型使用相同 architecture、parameter count 和 training setup。主预训练使用 4,096-token context、共同的 K2 预训练语料与 1.4T training tokens，采用 MuonClip、WSD 学习率计划、$1.1\times10^{-3}$ 学习率和 32M-token global…

### 76.4.2 MMLU-Pro 与 RULER 展示两个不同长度切片

中心思想：MMLU-Pro@4k 取自论文预训练结果，RULER@128k 和长上下文平均取自长上下文比较；三种模型都属于 1.4T 对照。Kimi Linear 在这两个代表切片和长上下文平均上领先，但 Table 5 也有反例：它的 LongBench V2 为 35.0，低于 MLA 的 36.1；Frames 为 58.8，低于 MLA 的 60.5。

### 76.4.3 SFT 分数需与预训练阶段分开阅读

中心思想：论文 Table 4 汇报相同 SFT recipe 下的 instruction-tuned 结果。部分指标领先并不意味着全部指标都领先：例如 LiveBench (Pass@1) 上 Kimi Linear 为 45.2，低于 GDN-H 的 46.4；EvalPlus 上 Kimi Linear 为 61.0，低于 MLA 的 62.6 与 GDN-H 的 62.5。

## 76.5 5.7T 发布 checkpoint 回答的是另一类问题

中心思想：1.4T 结果用于同设置的模型比较；最终发布 checkpoint 则继续训练到 5.7T tokens，并支持最多 1M context。比较这两类结果时，除了结构，还改变了训练量与 checkpoint 阶段。

### 76.5.1 1M context 是 checkpoint 支持和特定评测，不是所有任务的保证

中心思想：论文说明最终 Kimi Linear checkpoint 使用 5.7T tokens 训练，并支持最长 1M tokens。Appendix D 的 instruction-tuned Kimi Linear 在 RULER@1M 得分为 94.8。

### 76.5.2 与 Moonlight 的 5.7T 比较不是同总参数消融

中心思想：Appendix D 的 Kimi Linear Base 与 Moonlight Base 都使用 5.7T training tokens，二者 activated parameters 都为 3B；但 Kimi Linear 的 total parameters 是 48B，Moonlight 为 16B。

### 76.5.3 1M RULER 指标不能替代匹配的全注意力基线

中心思想：Instruction 结果还存在上下文范围差异：论文说明 Moonlight-Instruct 没有评测超过 8K context 的任务，因此 Kimi Linear 的 RULER@1M 没有同表的长上下文 Moonlight 基线。

## 76.6 分开核算 cache、prefill 与 decode 效率

中心思想：若只按 token-mixing 层数比较，四层周期中有三层 KDA、一层全局 MLA。相对于四层都使用全局 attention 的同层数结构，Kimi Linear 只有约四分之一层保留逐 token 的 MLA latent cache。

### 76.6.1 3:1 层表解释 KV cache 主张，但不等于总显存比例

中心思想：若只按 token-mixing 层数比较，四层周期中有三层 KDA、一层全局 MLA。相对于四层都使用全局 attention 的同层数结构，Kimi Linear 只有约四分之一层保留逐 token 的 MLA latent cache。

### 76.6.2 Figure 7 区分 prefill latency 和单 token decode

中心思想：论文 Figure 7 使用 Kimi Linear 48B setting，比较模型具有相同层数和 attention heads，图注注明 batch size 为 1。

### 76.6.3 Figure 1 的 6.3× TPOT 依赖另一种 batch 口径

中心思想：论文 Figure 1(b) 在 1M 场景报告 6.3× TPOT（1.84 ms 对 11.48 ms），并将其与较低内存占用后可以使用更大 batch 联系起来。

## 76.7 用证据而不是层比回答“混合架构是否更好”

中心思想：阅读新的 hybrid 模型时，可以先把问题拆成三栏：一栏记录历史表示和可访问路径；一栏记录质量评测的模型阶段、长度与任务；一栏记录 cache、prefill、decode、batch 和硬件条件。

### 76.7.1 设计评测时按信息访问需求和上下文长度分桶

中心思想：如果目标是精确复制，应测量目标位置与干扰项的距离、字符串/字段是否完全匹配、错误位置是否被召回；如果目标是长生成，则要分开记录输入长度、输出长度、batch、TPOT 和缓存字节。

### 76.7.2 只有匹配模型和执行条件才能比较质量与速度

中心思想：再用相同模型规模、数据、training tokens、后训练阶段和 kernel 逐项控制变化。若模型一次同时改变 KDA、MLA、NoPE、层比和训练配方，结论应落在整套配置上。

### 76.7.3 Kimi Linear 是一个具体实现案例，不是架构配比处方

中心思想：本章讨论 Kimi Linear 一个特定版本。想追问 KDA 的状态递推，回到第 61 章；想看全局 MLA latent cache，读第 63 章；NoPE 的位置边界见第 64 章；混合路径横向比较见第 65 章；Kimi K3 的模型结构和版本差异见第 88 章。

## 本章面试题

中心思想：本节提供架构机制、公式/手算、版本配置解读、对比设计、失败定位与证据边界题目，并给回答要点。
