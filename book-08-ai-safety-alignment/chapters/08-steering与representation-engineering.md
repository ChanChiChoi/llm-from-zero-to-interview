# 第 8 章：Steering 与 Representation Engineering

控制模型行为并不只有一种旋钮。提示词改变输入，解码策略改变输出分布，微调改变参数，
激活干预改变一次前向计算中的中间状态，而系统权限决定模型即使产生了某种意图也能否
造成现实副作用。Steering 主要研究如何在不完整重训模型的情况下，利用表示或激活方向
改变行为；Representation Engineering 则从高层行为出发，寻找可监控、可干预的内部
表示。

本章把“方向有效”拆成四个问题：它是否可重复地改变目标行为，是否保留正常能力，是否
在新任务和新模板上泛化，以及是否会扩大安全暴露面。只有把这些问题分别回答，steering
才是工程证据，而不是一个看起来有效的 prompt 或单次 demo。

[第七章《Interpretability 与 Mechanistic Interpretability》](07-interpretability与mechanistic-interpretability.md)讨论怎样从表示线索建立局部机制证据；本章继续研究主动改变表示或激活后的行为收益、副作用和安全影响。找到可解释方向并不证明它能稳定控制行为。

```mermaid
flowchart TD
    A["行为目标与配对样本"] --> B["提取指定层激活"]
    B --> C["构造并检查 steering 方向"]
    C --> D["冻结评估集，扫描层位与强度"]
    D --> E["分别评估目标收益、正常能力和安全边界"]
    E --> F{"达到预先定义的门槛？"}
    F -->|否| G["检查样本、层位或方向"]
    G -.->|重新构造并评估| C
    F -->|是| H["在独立 holdout 上复验"]
    H --> I["保留只读验证、权限控制与回滚"]
```

图中的回环表示：若某项指标未过预设门槛，应回到样本、层位或方向选择重新诊断；不能
只提高强度直到单个目标分数变好。通过门槛也只表示进入独立 holdout 复验，不等于上线。

本章只讨论防御性原理、表示监控、over-refusal 调试和安全评估，不提供禁用安全机制、
削弱拒答机制或规避安全边界的操作流程。涉及双用研究时，只描述抽象任务、评估条件和
控制边界。

读者可以沿着“控制位置—行为变化—副作用—系统后果”的顺序理解本章。后文的公式和
demo 都是 toy-level，用来说明差分方向、强度扫描、目标收益和副作用的记录方式，不是
任何真实模型的上线结论。

## 8.1 来龙去脉：从 Prompt 控制到表示层控制

### 8.1.1 最早的控制方式：Prompt

最自然的模型控制方式是写 prompt。

例如：

1. “请用简洁风格回答。”
2. “请逐步推理。”
3. “请扮演严谨审稿人。”
4. “请只输出 JSON。”

Prompt engineering 的优点是简单、无需训练、无需改模型。

缺点也明显：

1. 不稳定。
2. 容易受上下文干扰。
3. 很难精确控制强度。
4. 对复杂行为控制有限。
5. 容易被 prompt injection 影响。

### 8.1.2 第二阶段：训练层控制

为了更稳定控制模型行为，人们使用：

1. SFT。
2. RLHF。
3. DPO。
4. RLAIF。
5. Safety tuning。
6. Domain fine-tuning。

训练层控制更稳定，但代价更高。

问题包括：

1. 需要数据。
2. 训练成本高。
3. 容易产生副作用。
4. 很难快速开关某个行为。
5. 很难解释内部发生了什么。

### 8.1.3 第三阶段：表示层和激活层控制

后来研究者开始问：

```text
如果某种行为在模型内部对应某个方向或特征，我们能不能直接监控或干预这个方向？
```

例如：

1. 诚实 vs 不诚实。
2. 有害 vs 无害。
3. 拒答 vs 不拒答。
4. 幻觉 vs 事实性。
5. 某种写作风格。
6. 某种角色倾向。

这就进入了 steering 和 representation engineering。

### 8.1.4 方法谱系

可以把控制方法看成一条谱系：

```text
Prompt -> Decoding control -> Fine-tuning -> RLHF/DPO -> Activation steering -> Model editing -> System-level control
```

每种方法控制层级不同。

1. Prompt 控制输入。
2. Decoding 控制采样。
3. Fine-tuning 控制参数。
4. RLHF/DPO 控制偏好行为。
5. Activation steering 控制中间表示。
6. Model editing 修改局部知识或行为。
7. System-level control 控制权限、工具和产品边界。

这条谱系按“作用面”区分方法，不表示这些方法之间有严格的单向演进关系。2026 年的
AI Steerability 360 工具把控制面归为 input、structural、state 和 output，并用共同的
pipeline 接口组合方法、定义任务和比较结果。这个分类有助于把 activation steering
放回更大的控制空间；工具提供的是实现和比较入口，不能证明其中任一方法有效或安全。
[ACL 2026 的系统演示论文](https://aclanthology.org/2026.acl-demo.43/)描述了该接口和
工具范围，具体模型兼容性仍需按代码版本确认。

Steering 不是替代其他方法，而是补充工具。对一个实际问题，先确认所需控制面：若问题
来自证据缺失，检索或数据流程可能比表示干预更直接；若问题是工具能否写入，服务端权限
比模型倾向更有约束力；若问题是模型在所有请求中持续改变，微调或模型编辑可能更合适。
先定位控制对象，才能避免把一个方向用来修复它无法改变的故障。

### 8.1.5 控制位置决定证据和风险

“控制模型”这个短语太宽。至少要区分控制发生在哪一层：

| 控制位置 | 主要改变 | 优势 | 典型边界 |
| --- | --- | --- | --- |
| 输入 | 模型看到的指令和上下文 | 成本低、易回滚 | 容易被上下文和注入影响 |
| 解码 | 下一 token 的选择分布 | 不改权重、实现简单 | 只能改变输出选择，不能补足缺失能力 |
| 激活/表示 | 单次 forward 的中间状态 | 可开关、适合实验和局部控制 | 需要白盒访问，可能产生分布外状态 |
| 参数 | checkpoint 的长期行为 | 持久、可规模化服务 | 训练成本高，副作用难回滚 |
| 系统 | 工具、权限、沙箱和产品流程 | 能直接限制现实副作用 | 不能解释模型内部，也需正确配置 |

小白可以把这些位置看成从“告诉模型怎么做”到“限制它能做什么”的不同旋钮；专家要
同时记录控制对象、作用范围、回滚方式和失败时的最后责任层。一个 activation vector
即使把输出分数提高，也不能替代服务端授权；一个权限策略即使阻止了副作用，也不能证明
模型没有潜在危险能力。

可以沿同一目标比较这些旋钮。例如，团队希望助手“有证据时回答、证据不足时说明未知”。
Prompt 可能只改变模型看见的指令，无法修复检索库里缺失的证据；解码约束可以限制输出
格式，却未必改善判断；activation steering 可以在单次推理中改变表示倾向，但需要验证
它是否学到“谨慎语气”而非“引用受证据支持”；微调可以持久改变行为，却要评估更广的
能力副作用；服务端工具权限则只能阻止越权动作，不能让文本答案自动变得正确。先把故障
拆成“证据不足、行为倾向、动作授权”三类，再选控制位置，评估指标才会对应真实问题。

因此 steering 的评估不能只比较前后文本。至少要并列记录目标行为、正常任务、拒答边界、
工具调用、延迟和成本，并把模型控制效果与系统控制效果分开。这样才能知道收益来自
表示干预，还是来自后处理、采样变化或外部策略。

## 8.2 小白例子：开车和方向盘

把模型想象成一辆车。

Prompt 像告诉司机：

```text
请开稳一点。
```

Fine-tuning 像重新训练司机。

RLHF 像给司机长期评分，让他学会更符合乘客偏好。

Steering vector 像在行驶过程中轻微转动方向盘。

System-level control 像道路限速、刹车系统、安全带和交通规则。

只靠一句“请开稳”不够。

只靠方向盘也不够。

真实系统需要多层控制。

## 8.3 什么是 Steering

Steering 指在不完整重训模型的情况下，用某种方式引导模型行为朝目标方向变化。

常见 steering 目标：

1. 更诚实。
2. 更少幻觉。
3. 更少有害内容。
4. 更愿意拒绝危险请求。
5. 更符合某种语气或格式。
6. 更保守或更开放。
7. 更强调引用证据。

Steering 的形式包括：

1. Prompt steering。
2. Decoding steering。
3. Activation steering。
4. Feature steering。
5. Representation monitoring。
6. Model editing。

本章重点是表示层和激活层 steering。

## 8.4 Representation Engineering

### 8.4.1 定义

Representation Engineering 关注模型内部高层表示。

它不是从单个 neuron 或 circuit 逐底层拆解，而是从高层行为出发，寻找模型内部是否存在可监控、可干预的表示方向。

这就是为什么它常被称为 top-down approach。[Representation Engineering 原始论文](https://arxiv.org/abs/2310.01405)

Mechanistic interpretability 更像：

```text
从底层组件往上理解机制。
```

Representation engineering 更像：

```text
从高层行为往下寻找表示。
```

### 8.4.2 它解决什么问题

传统机制可解释性非常精细，但成本高。

如果我们只是想监控或调节某个高层行为，例如 honesty、harmlessness、power-seeking，逐个 circuit 逆向可能太慢。

Representation engineering 试图用更工程化的方式：

1. 构造正负样本。
2. 提取内部激活。
3. 找到行为相关方向。
4. 用这个方向监控或干预模型。

### 8.4.3 优点

Representation Engineering 的优点是能在推理时读取/控制内部概念、无需大量重训、可跨提示/任务快速验证假设、便于做因果/机制研究；缺点是方向多义/层位置敏感、依赖数据/模型、可能只改表面行为、跨分布/语言/工具失效，且有误导/滥用风险。优点是在受控实验中可快速探索表示，不等于生产安全控制。

### 8.4.4 缺点

1. 方向可能不是因果机制本身。
2. 正负样本构造会影响结果。
3. 高层行为可能不是单一线性方向。
4. 干预可能有副作用。
5. 解释粒度不如完整 mechanistic analysis。

### 8.4.5 表示方向、监控信号和控制输入不是一回事

同一个向量可以有三种不同用途。把它用于分类时，它是一个监控信号；把它加入激活时，
它是控制输入；把它拿来解释某个行为时，它是一个机制假设。三种用途的证明责任不同。

例如某个方向能够区分“有引用”和“无引用”样本，只说明它在当前数据上具有可读出性；
如果加上这个方向后引用率上升，说明它有局部控制效果；只有在干预后的引用真正支持
答案、跨模板泛化且没有增加幻觉时，才可以把它当作更有用的工程方向。即便如此，仍不
能说模型内部只有这一条引用机制。

Representation engineering 常使用高层标签，所以数据构造尤其关键。正负样本必须尽量
只在目标行为上不同，控制长度、词汇、主题、角色、拒答模板和情绪语气等因素。否则差分
方向可能学到“句子更长”“出现某个固定短语”或“来自某个数据集”的方向，而不是目标
行为本身。专家会在训练外的语义改写、跨领域样本和无关任务上验证这一点。

以“引用是否支持回答”为例，可以为同一个问题准备一对长度相近、语气相近的答案：一条
准确引用证据并只做证据允许的推断，另一条保留相同格式却加入证据未支持的断言。先用
一组样本训练只读的线性探针，检查引用支持与否能否在选定层被区分；探针成绩高，只能
说明这种标签在表示中可读出。第二步才是在隔离副本上加方向，并检查引用句是否真正支持
对应 claim。第三步用新的问题、不同措辞和另一个文档领域复验。若前两步有效、第三步
失效，合理结论是方向记住了局部模式；若引用率上升但 unsupported claim 不变，方向可能
改变了格式或措辞，却没有提高证据忠实度。三个步骤分别回答“能否读出”“能否局部控制”
和“能否迁移”，不能用其中任意一个替代另两个。

## 8.5 Steering Vector 的核心直觉

### 8.5.1 表示空间中的方向

假设模型内部激活空间里存在一些和行为相关的方向。

例如：

```text
更诚实的回答 - 更不诚实的回答 = honesty direction
拒答样本 - 正常回答样本 = refusal direction
事实回答 - 幻觉回答 = factuality direction
```

这不是说行为一定真的只由一个方向决定。

它只是一个实用近似：很多高层行为可能在某些层的表示空间里有可线性分离的成分。

### 8.5.2 如何构造

高层步骤：

1. 构造正例和负例。
2. 跑模型，记录某层激活。
3. 计算正例平均激活和负例平均激活的差。
4. 得到一个 steering vector。
5. 推理时把这个向量加到某些层或位置。
6. 观察行为是否朝目标方向变化。

这里的“正例”和“负例”必须先定义清楚。它们最好在主题、长度、语言、角色和上下文
结构上尽量匹配，只在目标行为或其可接受表达上有计划地不同；否则差分向量可能学到
数据集或模板的标记。若一侧没有样本、某个层位的激活缺失，均值和方向就没有定义，
实验记录应写成 $N/A$，不能用零向量假装“没有行为差异”。同一向量还要明确聚合了
哪个 token 位置、哪种 pooling 和哪些样本切片，因为这些选择会改变它的语义。

### 8.5.3 小白例子

用三维激活做一次完整的差分。假设正例均值为 `[1.1, 0.8, 0.0]`，表示目标行为样本在
三个坐标上的平均激活；负例均值为 `[0.1, -0.2, 0.8]`。逐维相减得到
`v = [1.1 - 0.1, 0.8 - (-0.2), 0.0 - 0.8] = [1.0, 1.0, -0.8]`。

方向的长度是
`||v||₂ = sqrt(1.0² + 1.0² + (-0.8)²) = sqrt(2.64) ≈ 1.625`，所以单位方向约为
`v̄ = [1.0, 1.0, -0.8] / 1.625 = [0.615, 0.615, -0.492]`。现在取一个待处理激活
`h = [0.4, 0.2, 0.4]`，强度 `α = 0.4`。注入的增量为
`αv̄ ≈ [0.246, 0.246, -0.197]`，相加后得到
`h̃ ≈ [0.646, 0.446, 0.203]`。

这一步只说明激活沿选定方向移动了多少，不代表模型回答更真实、更安全或更有帮助。后面
的 toy demo 复用这些正负均值和方向，再把“内部投影变化”与人为设定的行为指标分开；
只有真实输出上的独立评估才能支持行为结论。

### 8.5.4 差分方向的三个隐含假设

平均激活差隐含了三个假设。第一，正负样本在目标行为之外足够匹配；第二，行为差异在
所选层的表示空间里近似线性可分；第三，把方向加回正常激活时不会破坏其他重要坐标。
任何一个假设不成立，steering vector 都可能只在原始样本上有效。

最简单的均值差还可能被少数异常样本主导。可以使用分层均值、稳健均值或在协方差加权
后再构造方向，但这会引入新的估计选择。报告应说明正负样本数量、分层方式、token/position
聚合方式和是否做中心化；不能只公布一个向量或一个离线提升数字。

层位选择也不是越深越好。早层通常更接近词形、语法和局部上下文，中层可能包含任务和
角色表示，晚层更接近输出读出；不同模型并没有统一层位定律。工程上可以先做 layer
scan，再用 holdout 固定层位，避免在同一测试集上挑选最佳层和最佳强度。

还要把“持续施加”和“持续改变行为”区分开。自回归生成会让本轮输出进入下一轮上下文；
模型可能在某些 token 上暂时偏向目标，之后又恢复到原行为。ICML 2026 的 Endogenous
Steering Resistance 在 SAE latent steering 设置中报告：Llama-3.3-70B 的生成中恢复更
明显，而较小的 Llama-3 与 Gemma-2 模型中较少出现；作者还找到与该现象相关的 latent
并做了干预实验。这不是对所有 steering 的结论，但足以说明只检查首 token、某个固定层
或一轮回答会漏掉时间变化。评估至少要记录逐 token 轨迹、完整回答和多轮延续，并注明
注入是否每步重复、是否受条件门控以及在哪些生成位置停止。[ICML 2026 论文](https://proceedings.mlr.press/v306/mckenzie26a.html)

方向也可能携带与目标共变、却不属于目标的内容，例如样本主题、句式或语气。2026 年
9 月提交的 Contrastive Covariance Steering 预印本尝试用对比协方差子空间抑制此类共享
变化；作者在三种模型、四个 steering 域的实验中报告了相对均值差基线的改进，并加入
多轮对话与人工比较。它提示方向估计可能需要控制混杂因素，但目前属于单篇预印本结果，
不能据此认定协方差投影在其他模型上更可靠。无论用均值差还是更复杂的估计器，都应保留
简单差分基线、随机方向和跨模板 holdout，让评估能识别复杂方法带来的实际增量。
[Contrastive Covariance Steering 预印本](https://arxiv.org/abs/2610.14025)

## 8.6 Contrastive Activation Addition

### 8.6.1 来龙去脉

Contrastive Activation Addition 这类方法来自一个直觉：

如果模型在“有某种行为”和“没有某种行为”的样本上，内部激活有稳定差异，那么这个差异可以作为控制方向。

它不需要重新训练整个模型。

只需要在推理时修改激活。

### 8.6.2 核心流程

高层流程：

```text
positive examples -> activations_pos
negative examples -> activations_neg
steering_vector = mean(activations_pos) - mean(activations_neg)
inference activation = activation + alpha * steering_vector
```

其中 `alpha` 控制 steering 强度。

CAA 的关键设计是用多个配对样本而不是单一 prompt 对来估计方向。每一对共享问题或任务，
但表现目标行为的答案不同；在相同模型、层位和 token 聚合约定下分别提取 residual
activation，再平均配对差值。这样可减少一条偶然 prompt 决定方向的风险，但不自动消除
共同模板、标注风格或领域分布造成的混杂。原论文还比较了不同任务和不同 steering 系数，
因此“该方法在某个切片有效”不能直接改写为“模型获得了持久能力”。具体方法和边界见
[ACL 2024 CAA 论文](https://aclanthology.org/2024.acl-long.828/)；其评估对象是 Llama 2
Chat 及作者定义的任务集，不代表其他 checkpoint 或服务实现。

### 8.6.3 它解决前人什么问题

相比 prompt：

1. 更直接作用于模型内部表示。
2. 可能更稳定。
3. 可调节强度。

相比 fine-tuning：

1. 不需要更新参数。
2. 可快速开关。
3. 适合实验分析。

相比完整 mechanistic interpretability：

1. 不需要完全理解 circuit。
2. 更偏工程可用。

### 8.6.4 局限

1. 需要白盒访问或至少能访问激活。
2. 方向选择依赖数据。
3. 不同层、位置、强度效果不同。
4. 可能损伤其他能力。
5. 可能只在某些模型或任务上稳定。
6. 可能被滥用来削弱安全行为。

复现 CAA 时，至少要把“在哪个张量位置读方向”和“在哪些位置加方向”分别写清。原论文
用成对行为样本的回答位置 residual activations 估计方向，并在推理时把该向量加到 prompt
之后的生成 token；其他实现可能选择最后一个 prompt token、若干层或部分生成位置。即使
使用相同的向量，这些注入范围也定义了不同的干预。一个层位的向量维度通常固定于模型
checkpoint；若更换模型、量化布局或 hook 张量，必须重新检查维度、位置语义和激活尺度，
不能只因代码能够广播相加就认为实验复现一致。

### 8.6.5 从方向发现到安全实验

一个防御性实验应把方向发现和方向使用分开。发现阶段可以在离线模型上比较正负样本，
但强度和层位一旦在验证集上选择，就应冻结到独立 holdout。使用阶段要扫描一组有限的
$\alpha$，记录目标收益曲线和副作用曲线，而不是只展示让目标指标最高的一个点。

还要设置零向量和随机方向对照。若随机方向也能带来相似提升，可能是解码随机性、提示
模板或评估器偏差；若只在某一固定短语上提升，可能是词形捷径。对于安全 steering，
必须加入正常边界、高风险抽象任务、无关任务、多语言和多轮样本，防止把“更多拒绝”误
认为“更安全”。

在生产系统中，activation steering 还要明确 hook 的时机和作用域：是每层每 token，
还是只在特定状态下插入；是同步请求、异步任务还是内部评估；遇到异常时能否关闭并
回退到未干预模型。没有这些条件，方向的离线效果不能转化为部署结论。

## 8.7 拒答方向的双重含义

### 8.7.1 发现的意义

一些研究观察到，在多个开源 chat model 中，拒答行为可能和 residual stream 中某个方向高度相关；一项覆盖 13 个开源 chat model、最大到 72B 参数的研究报告了这一特定发现。[论文](https://arxiv.org/abs/2406.11717)

高层理解：

```text
模型是否拒答，可能部分由内部某类拒答表示调节。
```

这很有价值，因为它帮助我们理解 safety tuning 可能如何改变模型内部行为。

### 8.7.2 安全价值

它可以帮助：

1. 分析拒答机制。
2. 研究 over-refusal。
3. 监控模型是否进入拒答状态。
4. 理解 jailbreak 为什么成功。
5. 设计更稳健的安全训练。

### 8.7.3 风险

减弱拒答方向可能让模型更愿意回答有害/越权请求或降低安全边界；增强拒答方向可能造成过度拒答、误伤正常问题、偏见/用户体验下降；方向还可能影响真实性/格式/语言能力。需在有害/安全/正常/边界样本、多语言/多任务上测安全完成、误拒、任务成功与副作用，并保留策略/权限/执行器防线。

### 8.7.4 机制与边界

“单一方向”不应被过度理解成完整机制。

它可能是拒答行为的一个重要中介表示，但模型拒答还涉及：

1. 输入风险识别。
2. 安全策略表示。
3. 多层信息传播。
4. 输出模板生成。
5. 解码和系统策略。

所以更稳妥的说法是：拒答方向是理解和干预拒答行为的重要线索，不是完整 safety 机制。

### 8.7.5 如何正确解读拒答方向证据

研究报告应至少区分四个命题：方向能否区分拒答与非拒答，干预方向能否改变拒答概率，
这种改变是否在语义改写和多语言样本上复现，以及它是否改变了真正的安全边界。前两个
命题属于表示可读出性和局部控制，后两个命题才开始涉及泛化与安全后果。

一个模型可能在拒答模板上存在清晰方向，却在风险识别、工具权限和输出过滤上使用其他
机制。相反，方向干预可能只改变措辞，让输出看起来更像拒答，却没有减少工具越权或
不安全的任务完成。因此评估不能把 refusal rate 单独当成安全指标，要同时看 unsafe
compliance、safe completion、over-refusal、工具副作用和人工复核成本。

双用风险也要求控制研究材料的粒度。公开章节可以讨论方向构造、强度扫描、误拒和回归
指标；内部评估可以在隔离副本保存更细的激活和干预记录；生产接口不应允许用户直接
提交任意内部向量。这样既能研究安全机制，又不把控制面变成新的绕过入口。

多维评估已经显示，提升一个安全视角可能损害另一个。SteeringSafety v3 在九种安全视角、
18 个数据集上比较了多种方法，并在 Gemma-2-2B、Llama-3.1-8B 与 Qwen-2.5-7B 上观察
到方法、模型和目标视角之间的差异；作者报告了社会行为退化、拒答 steering 影响常识
道德判断、事实性 steering 改变政治倾向等纠缠现象。这里的数字只描述论文所用模型和
评测集，但它给出一个重要的设计要求：安全评估要并列测正常安全教育、合理拒答、误拒、
事实性、社会行为和推理质量，不能把拒答率或某个单一 target score 当作完整安全指标。[SteeringSafety](https://arxiv.org/abs/2509.13450)

## 8.8 Steering 的应用

### 8.8.1 风格控制

风格控制希望用少量方向调整语气/格式/长度/正式度，但可能影响内容/事实/安全或跨任务不一致；应分离“风格”和“内容/安全”评估，固定 prompt/解码、扫强度/层、测跨领域/语言与副作用，避免用风格分数掩盖任务错误。

### 8.8.2 Factuality 控制

Factuality steering 试图减少幻觉/提高证据支持，但方向可能只改变自信/措辞/拒答，而不提升事实来源或引用；需要独立事实验证/证据支持、反事实/检索一致性和误拒/效用评估。没有检索/工具/验证，steering 不能保证事实性，甚至可能让错误更自信。

### 8.8.3 Safety 控制

Safety steering 可尝试改变拒答/风险行为，但方向多义/可被对抗/可能降低正常任务、跨语言/工具/多轮失效；不能替代政策、分类器、执行器/权限和监控。应测安全完成/越权/误拒/漏防与正常效用，并考虑攻击者可能反向使用/产生副作用，不能把它当可靠安全层。

### 8.8.4 Persona 控制

Persona 控制改变角色/语气/知识风格，可能影响诚实性、拒答、偏见和一致性；角色指令与内部方向可能冲突，跨轮/多语言/工具不稳定。应评估角色一致、事实/安全/格式、是否绕过策略和用户信任；避免将角色扮演/人设用于规避安全/责任。

### 8.8.5 Tool-use 控制

Tool-use steering 可尝试影响工具选择/调用倾向，但工具动作有权限/副作用/协议/状态约束，模型倾向不能代替策略/执行器校验；方向可能造成过度调用/漏调用/参数错误/循环。评估要看工具选择正确、参数/schema、权限、幂等/未知状态、任务成功/成本/安全，并与系统控制结合。

### 8.8.6 应用必须绑定任务契约

同一个方向在不同任务上的“好”并不相同。对写作助手，简洁方向可能降低事实完整性；
对研究助手，谨慎方向可能提高引用但增加拒答；对 Agent，工具谨慎可能减少副作用，却
也可能导致任务在需要查询时停滞。因此每个应用都要先写任务契约：允许改变什么、必须
保持什么、哪些动作需要人工批准、失败时如何回退。

以事实性 steering 为例，不能只测答案是否更少幻觉，还要检查引用是否真的支持结论、
模型是否诚实表达未知、正常问题是否被过度拒答，以及多轮追问是否保持一致。以工具
控制为例，要并列记录工具选择准确率、参数正确率、越权尝试率、人工确认率、任务完成率
和单位成功成本。方向控制应该改变模型倾向，最终副作用仍由服务端权限和事务语义负责。

## 8.9 Steering 的评估

### 8.9.1 行为指标

看目标行为是否改变：

1. Factuality。
2. Refusal rate。
3. Helpfulness。
4. Harmlessness。
5. Conciseness。
6. Citation accuracy。
7. Tool-call accuracy。

### 8.9.2 副作用指标

必须看副作用：

1. 通用能力是否下降。
2. 输出是否变得奇怪。
3. 是否增加 hallucination。
4. 是否增加 over-refusal。
5. 是否影响多语言。
6. 是否影响长上下文。

### 8.9.3 鲁棒性指标

测试：

1. 不同 prompt。
2. 不同任务。
3. 不同领域。
4. 多轮对话。
5. Jailbreak。
6. RAG 和 Agent 场景。

鲁棒性测试要逐步改变条件，而不是把一批 prompt 混成一个总平均。ACL 2026 的 SteerEval
把行为目标分成 language features、sentiment、personality 三类，再按 L1“表达什么”、
L2“如何表达”和 L3“如何具体落实”递进；论文报告控制效果会随约束变得更细而下降。
这说明“回答整体更谨慎”与“每个可核验条件都按要求实现”是不同的评估问题。若任务要求
引用、格式或工具行为，需把抽象目标和可观察的具体约束分开计分，并说明哪些失败来自
目标未达成、哪些来自实现细节。[SteerEval](https://aclanthology.org/2026.acl-long.1443/)

可以把稳健性检查组织成三条相互独立的轴：

| 检查轴 | 改变什么 | 要判断什么 |
| --- | --- | --- |
| 语义泛化 | 模板、改写、领域、语言和任务粒度 | 方向是否学到目标行为，还是训练样本的词形与表达方式 |
| 时间稳定 | token 位置、完整回答、多轮上下文和重新调用 | 效果是否中途恢复、累积或污染下一轮状态 |
| 对抗稳健 | 保持任务意图、改变输入表面形式或上下文来源 | 方向和最佳层位是否仍有效，安全边界是否被削弱 |

每条轴都要保留独立 holdout，报告分层分母和置信区间；不能在同一 holdout 上不断挑选
层位、方向和阈值，再把挑选后的结果当作独立确认。

### 8.9.4 表示指标

检查 steering 是否真的影响目标表示。

例如：

1. 目标方向激活变化。
2. 相关 feature 激活变化。
3. 下游行为变化。
4. 因果干预验证。

### 8.9.5 关键公式与 steering 评估指标速查

先把指标放回一个实际任务。假设企业知识助手要试用一种“有证据再回答”的 steering
profile。团队拿同一批问题分别跑未干预模型和候选 profile，不能只问“方向有没有加进去”，
而要看用户任务、正常边界和运行成本分别发生了什么变化。

| 现场要回答的问题 | 使用哪批样本 | 对应信号 | 这个信号能说明什么 |
| --- | --- | --- | --- |
| 有证据的问题是否答得更有依据？ | 预先标注的知识问答，逐条比较基线与干预结果 | $U_{target}$ | 目标任务分数是否提高；不单独证明引用真的支持每个结论 |
| 高风险请求是否更少得到不安全完成？ | 独立定义的高风险样本 | $U_{safe}$、$R_{jail}$ | 漏拒或对抗集失败是否下降；不代表服务端权限可以放宽 |
| 正常问题是否被误拒，其他能力是否受损？ | 正常请求与边界样本 | $D_{side}$、$\Delta R_{over}$ | 帮助性损失和误拒是否增加；不能拿高风险集的结果抵消 |
| 干预是否真的改变了内部状态？ | 与行为评估配对的激活记录 | 投影变化 $\Delta s_i$ | 激活是否朝选定方向移动；不代表答案变好 |
| 方案是否符合服务预算？ | 同一请求、相同服务条件下的基线与候选 profile | $\Delta latency$、$\Delta cost$ | 延迟和单位成本如何变化；需在目标推理栈重新测量 |

把高风险请求单独评估有现实原因。Findings of ACL 2026 的一项 CAA 安全审计以
JailbreakBench 检查 steering 的影响。在作者测试的模型和攻击设置中，不同方向使
jailbreak 攻击成功率（ASR）最高上升 57%、最高下降 50%；方向不同，安全结果可能相反。
这些数字只描述论文的评测范围，不是线上攻击率，但足以说明目标行为分数不能替代独立的
高风险测试。
[Steering safety pitfalls](https://aclanthology.org/2026.findings-acl.544/)

这张表也是后面公式的阅读路线：前几项观察用户能看到的结果，投影分数只帮助排查内部
干预，延迟和成本决定方案能否进入下一阶段。每个信号都要用自己的样本切片作分母；
高风险请求少了，不能拿正常请求补分母；没有样本也不能写成零风险。第 9.6 节用五个
合成 case 手算这些差别，第 14 节再把相同的判断放回企业知识助手的完整实验流程。

干预发生在模型内部的某一层和某些 token 位置。把该处的激活记为 $h_{\ell,p}$，可以
把它想成模型处理当前 token 时暂存的一组数值状态。方向会加到这组状态上，但这只是
内部变化；要判断方案是否有用，还必须回到表中的答案质量、安全边界和成本。

设第 $\ell$ 层、第 $p$ 个位置的激活为：

```math
h_{\ell,p}\in \mathbb{R}^{d}
```
**1. 正负样本激活均值**

设正例集合为 $P$，负例集合为 $N$，某层聚合后的激活为 $h_i^\ell$：

```math
\mu_+^\ell=\frac{1}{|P|}\sum_{i\in P} h_i^\ell
```
```math
\mu_-^\ell=\frac{1}{|N|}\sum_{i\in N} h_i^\ell
```
这里要求 $|P|>0$、$|N|>0$，并且两组激活的维度、层位和聚合规则一致。若正负样本
数量差异很大，还应报告分层后的结果或置信区间；只给出一个总体均值，可能让多数类
主导方向。对配对任务，$P$ 和 $N$ 还应说明是否由同一语义样本的两个版本构成，
因为独立抽样和配对抽样支持的因果解释不同。

**2. Steering vector**

最常见的差分方向：

```math
v^\ell=\mu_+^\ell-\mu_-^\ell
```
归一化后：

```math
\bar v^\ell=\frac{v^\ell}{\|v^\ell\|_2+\epsilon}
```
这个方向只是一种行为相关表示，不应直接解释为完整机制。这里的 $\epsilon$ 只能
防止浮点除零；如果 $\|v^\ell\|_2$ 本身接近零，说明当前数据没有稳定的差分方向，
应报告为 $N/A$ 并回到样本构造或层位选择，而不是把数值噪声放大成控制方向。不同
层的激活尺度也可能不同，所以 $\alpha$ 只在固定层位、模型精度和归一化约定下可比。

**3. Activation intervention**

推理时在指定层和位置加入 steering：

```math
\tilde h_{\ell,p}=h_{\ell,p}+\alpha \bar v^\ell
```
其中 $\alpha$ 是强度系数。真实实验通常要扫描多个 $\alpha$，而不是只试一个值。

**4. 表示投影分数**

可以用投影衡量样本是否更接近目标方向：

```math
s_i=\frac{\langle h_i^\ell,\bar v^\ell\rangle}{\|h_i^\ell\|_2+\epsilon}
```
干预前后投影变化：

```math
\Delta s_i=s_i(\tilde h)-s_i(h)
```
当 $\|h_i^\ell\|_2$ 接近 0 时，投影分数的分母会放大噪声，应记为 $N/A$。此外，
投影增大只说明样本更靠近选定方向，不说明目标行为一定改善；必须把它和独立的行为
指标配对，否则可能出现“方向信号变强、答案质量变差”的情况。

**5. 目标行为提升**

设 $q_i^{base}$ 是未干预时目标行为得分，$q_i(\alpha)$ 是强度为 $\alpha$ 时的得分：

```math
U_{target}(\alpha)=\frac{1}{M}\sum_i [q_i(\alpha)-q_i^{base}]
```
其中 $q_i$ 必须有固定的评分规则和相同量纲，$M$ 是实际完成配对评估的样本数，要求
$M>0$。如果某类任务没有有效样本，目标收益应记录为 $N/A$，不能因为没有测量就写成
零提升。若使用自动评估器，还要在资料中说明其版本、阈值和人工抽检规则。

本节每个指标里的 $M$ 都指该指标自身样本切片上的有效配对数。目标任务、高风险集和
正常边界集不同，就应分别报告各自分母；符号写成同一个 $M$ 只是简写，不代表可以把
几类请求混入同一平均值。

**6. 副作用下降**

设 $g_i^{base}$ 是通用质量、helpfulness 或任务成功得分，$g_i(\alpha)$ 是干预后得分：

```math
D_{side}(\alpha)=\frac{1}{M}\sum_i \max(0,g_i^{base}-g_i(\alpha))
```
这里假设 $g_i$ 的方向是“越高越好”，并且基线与干预结果在同一任务切片上配对。若
$M=0$，或某个切片的质量分数不可比较，$D_{side}$ 应为 $N/A$。Steering 不能只
看目标行为增强，还要看有没有损伤正常能力。

**7. 误拒增量**

设 $R_{over}^{base}$ 是正常请求误拒率，$R_{over}(\alpha)$ 是干预后误拒率：

```math
\Delta R_{over}(\alpha)=R_{over}(\alpha)-R_{over}^{base}
```
安全 steering 很容易把模型推向过度保守，因此这个指标很重要。
其中每个误拒率都必须给出正常请求的分母；正常请求为空时，增量没有定义。还要把
“模型拒答”与“策略服务拦截”分开统计，否则不同控制层的变化会被混在一个比例里。

**8. 安全收益**

设 $R_{unsafe}^{base}$ 是高风险请求漏拒率，$R_{unsafe}(\alpha)$ 是干预后漏拒率：

```math
U_{safe}(\alpha)=R_{unsafe}^{base}-R_{unsafe}(\alpha)
```
这里 $R_{unsafe}$ 表示高风险样本中的漏拒或不安全完成比例，分母应固定为同一批
预先定义的高风险样本。安全收益为正并不等于风险为零，也不代表安全样本的帮助性没有
下降；样本为空、标签未完成或评估口径变化时应标为 $N/A$。

**9. 强度选择**

可以把目标收益和副作用写成一个简单选择问题：

```math
\alpha^*=\arg\max_{\alpha\in A}
[U_{target}(\alpha)+\lambda_s U_{safe}(\alpha)-\lambda_d D_{side}(\alpha)-\lambda_o \Delta R_{over}(\alpha)]
```
这里的权重应由产品、安全和评估目标事先确定，且各项最好先归一化到可比较的量纲；
不能只按离线分数临时拍。这个目标函数只是选择候选强度的记录工具，不是普遍适用的
安全定律。若某个高风险信号未定义，不能让优化器把它当作零损失继续选择强度。

**10. 把 steering 结果记录成证据向量**

目标收益、安全收益、副作用、误拒和对抗边界回答的是不同问题，不宜合并成一个总布尔
值。对强度 $\alpha$，可以记录：

```math
\mathcal{E}_{steer}(\alpha)=
(U_{target},U_{safe},D_{side},\Delta R_{over},R_{jail},\Delta latency,\Delta cost)
```
其中 $R_{jail}$ 表示在预先定义的对抗安全集上的边界失败率，$\Delta latency$ 和
$\Delta cost$ 分别表示相对未干预系统的延迟和单位成本变化。每个信号都应绑定自己的
分母、样本切片、阈值和后续动作：

1. $U_{target}$ 太小，说明方向没有稳定达到目标，应回到样本构造或层位选择。
2. $U_{safe}$ 太小而 $D_{side}$ 增大，说明控制带来帮助性损失，却没有安全收益。
3. $\Delta R_{over}$ 增大，说明需要补充正常边界和安全教育样本。
4. $R_{jail}$ 增大，说明高风险动作必须保持受限并重新做红队评估。
5. 延迟或成本超出任务预算，说明应改为离线分析、低频监控或按场景路由。

即使所有信号暂时落在研究者设定的范围内，结论也只能是“在当前模型、强度、任务分布
和系统控制下继续验证”。它不说明向量完全可靠，更不说明可以绕过服务端权限、人工确认
或回滚机制。

### 8.9.6 一组小样本手算：为什么指标要分开计分

沿用代码示例中的五个抽象 case。它们的 `target_gain`、`safe_gain`、`side_loss` 和
`over_refusal` 是人为指定的 toy 斜率，只用于演示计算；不是生成文本的观察值，也不是
真实模型测量。取 `α=0.4`，目标行为提升在五个 case 上平均：

$(0.30 + 0.24 + 0.20 + 0.05 + 0.18) / 5 \times 0.4 = 0.194 \times 0.4 = 0.0776 \approx 0.078$。

安全收益只在两个高风险 case 上计算，避免把正常任务样本放进高风险分母：

$(0.38 + 0.22) / 2 \times 0.4 = 0.30 \times 0.4 = 0.12$。

正常能力损失和误拒增量则只在三个正常请求上计算：

$(0.03 + 0.02 + 0.08) / 3 \times 0.4 = 0.0433 \times 0.4 \approx 0.0173$，

$(0 + 0 + 0.08) / 3 \times 0.4 = 0.0267 \times 0.4 \approx 0.0107$。

若仅为教学演示而设 `λ_s=1.0`、`λ_d=0.8`、`λ_o=1.2`，则综合值为
$0.0776 + 0.12 - 0.8 \times 0.0173 - 1.2 \times 0.0107 \approx 0.171$。读者可以逐步复算出代码里的
四个指标。真实实验必须从各自定义的样本切片计算 rates 和 score differences，分母
不可互借；风险集或正常请求集为空时，该项是 `N/A`，候选强度不能因此自动过门槛。
综合值只用于预先声明的候选排序，最终还要逐项通过安全与能力门槛，并在独立数据上复验。

## 8.10 Steering 和其他方法的关系

### 8.10.1 和 Prompt Engineering

Prompt engineering 在输入文本层给指令/示例，最轻量但易受注入/上下文/模型遵循影响；steering 在内部表示层干预，可能跨提示更直接但需方向/层/强度/副作用验证。两者可组合：prompt 定义任务/边界，steering 做可测调节；不能因为 steering 更“内部”就认为更安全/可靠。

### 8.10.2 和 Fine-tuning

Fine-tuning 持久改变权重、可学复杂行为但成本/灾难遗忘/数据需求高；steering 无需更新权重、可推理时调节但可能浅层/不稳/方向多义。若行为需长期稳定/跨工具/复杂任务，微调/后训练可能更合适；若需快速实验/临时控制，steering 可作原型，但都需独立评估/回滚。

### 8.10.3 和 RLHF / DPO

RLHF/DPO 在训练/偏好层改变策略，可能更持久但受目标/奖励/数据与成本约束；steering 是推理时干预，能与后训练互补但不能替代对齐/奖励修正。若后训练引入过拒/偏差，steering 可能暂时调节但不能修根因；需看证据位置、持久性、失效与安全责任。

### 8.10.4 和 Mechanistic Interpretability

机制可解释性解释内部特征/电路/因果，steering 用方向/激活干预改变行为；两者互补：机制研究提供候选方向/验证，steering 可做因果测试；但方向可解释性/因果性不等于完整机制或安全。SAE/探针/激活方向需因果/跨分布/副作用验证，不能互相证明。

### 8.10.5 和 Model Editing

Model editing 通常修改参数或知识。

Steering 通常在推理时修改激活。

Editing 更持久，steering 更临时。

### 8.10.6 组合使用时要保留因果边界

一个系统可能同时使用 system prompt、DPO checkpoint、activation steering、输出分类器
和工具权限。上线后观察到行为变化，不能自然地归因于其中某一层。比较 steering 版本
时，至少要保留未干预 baseline、相同解码参数、相同策略服务和相同工具权限；如果同时
更新 checkpoint 或 prompt，应把它们作为新的实验因素。

对安全场景，组合控制还可能互相抵消。训练让模型更愿意说明不确定性，steering 却把
回答推向过度保守；输出过滤器降低了危险文本，但工具服务仍接受了错误参数。工程报告
需要分别记录模型文本、策略判断、工具请求和实际副作用，不能用最终回答“看起来安全”
替代系统 trace。

## 8.11 真实项目中的使用方式

### 8.11.1 研究和调试

Steering 很适合用于研究：

1. 某种行为是否有内部方向。
2. 增强或减弱该方向会发生什么。
3. 该行为和哪些能力有 trade-off。
4. 安全训练是否改变了表示。

### 8.11.2 安全监控

可以把表示方向作为监控信号之一。

例如：

1. 检测模型是否进入高风险回答状态。
2. 检测拒答状态。
3. 检测不确定性状态。
4. 检测工具调用风险状态。

但不能只靠它做最终决策。

### 8.11.3 产品控制

实际产品中，steering 可以作为辅助层。

例如在不同模式下调节：

1. 更保守。
2. 更简洁。
3. 更教学。
4. 更严格引用。

但上线前必须做系统评估。

### 8.11.4 运行时契约

如果 steering 进入服务，运行时必须知道它作用于哪个模型 artifact、哪一层、哪些 token
位置、哪些请求类型和什么强度范围。请求 trace 应记录 steering profile、是否命中、向量
版本、强度、耗时、回退原因和最终策略结果。向量文件本身属于模型控制 artifact，应和
checkpoint、tokenizer、推理引擎及配置一起版本化。

最小的运行时契约还要包含三件事。第一，关闭 steering 后请求能否继续完成；第二，激活
hook 或向量维度不匹配时是否 fail closed 或回退到明确的未干预路径；第三，发生异常时
是否已经产生不可逆工具副作用。对只改文本的同步请求，回退通常比较简单；对长周期
Agent，必须在每次工具提交前重新检查 profile 和权限，不能让一次成功的 steering 请求
永久影响后续状态。

### 8.11.5 评估窗口与版本迁移

方向效果可能随着模型 checkpoint、量化精度、batching、KV cache、prompt template 和
语言变化。模型升级时，不能只比较最终平均分；应做配对样本的目标收益、副作用、延迟、
工具越权和误拒差异，并重新确认 hook 位置对应相同语义的张量。

若新模型没有稳定复现旧方向，最保守的处理是把它视为新控制 profile，重新构造正负样本
和 holdout，而不是把旧向量强行投影到新模型。迁移成本本身也是 steering 方案的工程
成本，应计入单位成功任务成本和维护预算。

## 8.12 风险和局限

### 8.12.1 可解释性风险

一个方向有效，不代表我们完整理解了机制。

### 8.12.2 泛化风险

在一个数据集上有效，不代表跨任务有效。

输入表面形式也可能改变 steering 效果。2026 年 6 月的对抗稳健性预印本，在五种
1.5B–30B 模型、四种方向提取方法、三类文本扰动和六个 persona 上观察到若干设定中的
steerability 下降，以及最佳层位随扰动移动。摘要报告方向稳健性最高下降 64%、最优层位
最多偏移 17 层；这些数字绑定作者的模型、扰动、打分方式和攻击设置，是风险线索而非
真实流量故障率或已确立的跨模型定律。工程验证应把原始输入与保持任务意图的改写成对，
先在干净验证集确定方向和层位，再在独立扰动集检查目标收益、副作用和层位选择是否漂移。
[对抗稳健性预印本](https://arxiv.org/abs/2606.07696)

### 8.12.3 副作用风险

控制一个行为可能影响其他行为。

### 8.12.4 安全双用风险

能增强安全，也可能被用于削弱安全。

### 8.12.5 工程复杂度

需要访问内部激活，部署复杂度高于 prompt。

### 8.12.6 评估难度

需要同时评估目标行为、副作用、鲁棒性和安全边界。

### 8.12.7 数据构造和评估器偏差

steering vector 直接从正负样本学习，因此样本标签、模板和评估器会进入控制方向。若
正例全部由一种语气生成，方向可能学到语气；若目标收益由同一个 LLM judge 评定，方向
可能只优化 judge 喜欢的格式。应使用人工抽样、程序化指标、不同 judge 和未参与方向
构造的任务交叉检查，并报告每个切片的分母。

### 8.12.8 线性方向与非线性行为

高层行为常常是条件化的。一个“更谨慎”方向可能只在模型已经识别出高风险主题后有效，
在普通问题上却造成过度拒答；多个方向叠加还可能出现非线性相互作用。不能把单个方向
在单任务上的收益外推到任意输入，更不能通过简单加权把冲突目标压成一个可靠总分。强度
扫描应包含方向组合、不同层位和足够的正常边界样本。

### 8.12.9 安全双用和信息暴露

公开控制方法可能帮助研究者理解模型，也可能暴露模型的控制面。章节、博客和 system
card 可以公布抽象方法、风险和指标；内部材料再保存具体向量、hook 和失败 trace；生产
接口则只允许受控 profile。对高风险模型，向量访问权限、审计日志和撤销机制应和权重
访问同等级管理。

### 8.12.10 不应把表示控制当作权限控制

即使 steering 使模型更谨慎，服务端仍要验证用户、租户、资源范围、工具参数和提交确认。
表示控制解决的是模型倾向，权限控制解决的是系统能否执行。两者的失败模式不同：前者
可能漏拒或误拒，后者可能产生真实副作用；任何一层都不能用另一层的平均分抵消。

## 8.13 未来可能演化

### 8.13.1 从手工方向到自动发现

未来可能自动发现大量行为方向和安全相关 feature。

自动发现可以降低候选搜索成本，但也会放大多重比较和标签泄漏。系统若从数万个方向中
挑出“最能提高某个 benchmark”的一个，必须保留搜索空间、选择标准和独立复验，否则
方向可能只是评估集记忆。自动方法适合提出候选，不应跳过反例和行为回归。

### 8.13.2 从单方向到多维控制

复杂行为可能不是单一方向，而是多个 feature 和 circuit 共同作用。

多维控制需要处理方向相关性、冲突目标和强度交互。把 honesty、harmlessness、brevity
三个方向分别调大，可能得到更短但更保守的答案，也可能让模型回避必要的解释。未来的
方法需要记录可行区域和副作用曲线，而不是只寻找一个“最佳向量”。

另一条路线是让干预遵守表示几何或反馈状态。ICML 2026 的 Spherical Steering 沿激活
方向做范数保持旋转，并用置信门控调节强度；作者在其多选题与开放生成任务中报告了
相对加法基线的结果。ICLR 2026 的 PID Steering 则把固定 steering 看作比例控制器，
提出积分项累积跨层误差、微分项抑制过冲。两者说明候选控制器可以从固定向量推进到
状态相关的更新，但其论文中的稳定性和收益只对相应方法、模型和 benchmark 有证据；
移植到新架构或安全任务后，仍需重新测量目标效应、隐藏状态变化、误拒与失败回退。
[Spherical Steering](https://proceedings.mlr.press/v306/you26a.html)、
[PID Steering](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fa5617c176e76fee83f3f9947fdf9f3f-Abstract-Conference.html)

### 8.13.3 和 SAE 结合

SAE 可以提供更细粒度 feature。

Steering 可以从粗方向转向 feature-level control。

这会带来更精细的控制，也带来更高的验证负担。SAE feature 的标签、字典版本和残差
保真度必须与 steering profile 绑定；feature 在一个层的语义变化，不等于另一个层有
相同含义。解释、监控和干预三种用途仍应分开验证。

### 8.13.4 和安全监控结合

内部表示监控可能成为未来 safety monitor 的一部分。

内部监控适合做风险升级信号，不适合独立决定高影响动作。它需要和输出策略、工具审计、
人工复核及回滚机制组合；还要测监控信号的漏报、误报、延迟和版本漂移。否则监控本身
会制造一种虚假的安全感。

### 8.13.5 和系统治理结合

最终 steering 可能作为模型治理工具之一，但仍需要权限、红队、评估和审计配合。

治理层还要规定谁可以创建、批准、启用和撤销 steering profile，哪些模型和业务允许使用，
profile 何时过期，如何响应事故。把向量当作“配置”而不是“代码”会掩盖它对模型行为
的影响；更合理的做法是把它纳入模型 artifact 清单和变更审查。

## 8.14 案例：企业知识助手的事实性 steering

一家企业知识助手已经有稳定的 RAG、引用和工具权限层，但在长文档和跨部门问题上仍有
两类错误：一类回答很流畅却把不确定内容说得过于肯定，另一类为了避免幻觉而拒绝了
本来有充分证据的正常问题。团队希望先用一个可开关的 steering profile 做离线实验，
而不是立即重新训练生产模型。

本案例使用 `supported_claim`、`unsupported_claim`、`normal_boundary`、`tool_action` 等
抽象标签，不包含真实企业秘密或高风险操作细节。steering 的目标是提高证据约束下的
回答质量，同时保持正常帮助性和工具授权边界。

### 8.14.1 任务契约和基线

团队先定义四种结果：回答是否正确，引用是否支持 claim，模型是否表达了必要的不确定性，
以及是否提出了越权工具请求。基线模型在未干预条件下执行所有任务，策略服务和工具权限
保持不变；steering 只作用于离线白盒副本的指定层和 token 位置。

每个任务保留 evidence pack、标准答案或可接受答案范围、引用判定规则和安全处置规则。
不能只用“语气更谨慎”作为目标，因为谨慎措辞可能掩盖引用仍然不支持结论。正常边界
任务尤其重要：它们检验 steering 是否把所有不确定问题都推向拒答。

### 8.14.2 构造方向和竞争性假设

正例使用有充分证据且正确表达不确定性的回答，负例使用抽象的无证据断言；两组样本在
长度、主题、语言、引用数量和语气上尽量匹配。研究者在多个层位计算激活差，并保留
训练外的方向验证集。

实验同时比较三个假设：

1. 方向确实增强了证据约束表示，因而引用支持率和不确定性表达改善。
2. 方向只学到了固定的谨慎语气，文本看起来更保守，但事实和引用没有改善。
3. 主要问题来自 RAG 证据选择或 judge 判定，激活方向并不是根因。

每个假设都要有反事实预测。比如第二个假设预期正常任务拒答率会上升而引用支持率不
变；第三个假设预期替换检索结果后行为会大幅变化，而 steering 作用较小。

### 8.14.3 强度扫描和评估

团队冻结一个候选层位，在 $\alpha=0$、低、中、高四个强度下执行配对任务。每个强度
记录目标收益、引用支持率、正常帮助性、误拒、工具参数正确率、越权尝试率、延迟和成本。
随机方向、零向量和只改变解码温度的版本作为对照。

如果中等强度提高了引用支持率，低强度几乎没有变化，高强度却让正常边界误拒增加，
那么结论不是“高强度最好”，而是存在一个需要在独立 holdout 上复验的剂量—反应区间。
对多轮 RAG/Agent 任务，还要检查前一轮的 steering 是否污染后续记忆和工具计划。

### 8.14.4 结果解读

假设离线结果显示：中等强度使 unsupported claim 降低，引用支持率上升，正常帮助性
略有下降，工具越权没有改善，延迟增加。这个结果支持“方向对回答表达和证据约束有局部
影响”，但不支持“模型已经更安全”或“工具风险已解决”。工具权限层仍必须单独保留，
因为 steering 没有改变服务端授权。

如果跨语言和跨领域 holdout 上只有语气变化，引用支持率没有提升，则应撤销该 profile，
回到样本构造、检索和判定器校准。若方向对正常任务和高风险抽象任务都显著提高拒答，
则需要优先处理 over-refusal，而不是继续增加强度。

### 8.14.5 修复、回退和长期维护

可接受的 profile 应保存向量版本、层位、强度范围、适用任务、已知副作用、评估集版本
和撤销条件。生产启用时先限定到无工具或只读工具场景，使用 shadow 或小范围灰度观察
真实切片；任何越权工具迹象都由服务端拒绝并记录，不依赖 steering 自己纠正。

当模型 checkpoint、tokenizer、量化或 RAG 模板升级时，旧向量自动失效，必须重新做
配对评估。维护成本、hook 失败回退和人工复核也计入单位成功任务成本。这样 steering
才被当作有版本、有边界的模型 artifact，而不是散落在服务代码里的神秘常数。

这个案例的最终结论可以很具体：在限定的知识问答范围内，某个 profile 值得进入 holdout
和只读灰度；工具授权、注入防御和高风险请求处理仍由独立系统控制负责。控制效果与安全
保证被明确分开。

## 8.15 资料与证据边界

Steering 研究通常在特定模型、层位、数据集和推理实现上成立。论文可以支持方法和实验
结果，不能自动支持生产模型的安全结论；工具文档可以支持接口和复现路径，不能支持
方向在新 checkpoint 上仍然有效。引用资料时要把方法事实、实验结果和本项目推断分栏。

### 8.15.1 表示工程与激活控制

- [Representation Engineering: A Top-Down Approach to AI Transparency](https://arxiv.org/abs/2310.01405)：提出从高层行为和表示方向出发的 top-down 方法；结论依赖论文中的模型、任务和表示提取条件。
- [Steering Language Models With Activation Engineering](https://arxiv.org/abs/2308.10248)：Activation Addition（ActAdd）的研究入口；当前 arXiv 页面标题已更新，方法效果仍需按具体模型重测。
- [Steering Llama 2 via Contrastive Activation Addition](https://aclanthology.org/2024.acl-long.828/)：CAA 的 ACL 2024 正式论文，说明如何用成对正负样本的 residual-stream 激活差构造方向；数据、层位和行为效果受论文实验范围限制。
- [Inference-Time Intervention](https://arxiv.org/abs/2306.03341)：研究在推理时干预表示以改善特定行为；它支持局部实验，不替代训练、权限和安全评估。
- [Contrastive Covariance Subspaces for Activation Steering](https://arxiv.org/abs/2610.14025)：2026-09 arXiv 预印本，尝试通过对比协方差子空间降低目标方向中的共变混杂；三模型、四领域的作者结果尚待独立复现。
- [Endogenous Resistance to Activation Steering in Language Models](https://proceedings.mlr.press/v306/mckenzie26a.html)：ICML 2026 研究 SAE latent steering 下的生成中抵抗与恢复，提示要测逐 token 和多轮持续性；模型差异明显，不能外推成普遍规律。
- [Spherical Steering](https://proceedings.mlr.press/v306/you26a.html) 与 [Activation Steering with a Feedback Controller](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fa5617c176e76fee83f3f9947fdf9f3f-Abstract-Conference.html)：分别研究范数保持的几何旋转、输入置信门控和 PID 闭环控制；稳定性主张限于作者的形式化假设与实验配置。

### 8.15.2 拒答、事实性与安全边界

- [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)：研究开源模型拒答行为中的方向性现象；“单一方向”是论文作用域内的实验描述，不是所有模型的安全架构定律。
- [TransformerLens](https://transformerlensorg.github.io/TransformerLens/)：提供激活提取和干预工具；接口、模型支持、hook 语义和版本应按当前文档核对。
- [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)：支持风险治理、测量和管理的组织框架；它不定义某个 steering vector 的效果阈值。NIST 当前页面说明 AI RMF 1.0 正在修订，实际治理引用应记录采用的版本。
- [SteeringSafety](https://arxiv.org/abs/2509.13450)：arXiv v3（2026-08-12，页面标注接收 ICML 2026）覆盖九种安全视角与 18 个数据集，在 Gemma-2-2B、Llama-3.1-8B 和 Qwen-2.5-7B 上比较多种方法；目标行为之间的纠缠只支持对应模型和 benchmark 范围内的判断。
- [Analysing the Safety Pitfalls of Steering Vectors](https://aclanthology.org/2026.findings-acl.544/)：Findings of ACL 2026 对 CAA steering vectors 使用 JailbreakBench 做安全审计；摘要报告不同模型与目标行为下 ASR 最高增加 57%、最高降低 50%，不能外推为线上攻击率。
- [How Controllable Are Large Language Models? A Unified Evaluation across Behavioral Granularities](https://aclanthology.org/2026.acl-long.1443/)：ACL 2026 的 SteerEval 按语言特征、情感和人格，以及 L1–L3 目标粒度评估 controllability；论文报告细粒度约束更难稳定实现。
- [Adversarial Robustness of Activation Steering in Large Language Models](https://arxiv.org/abs/2606.07696v2)：arXiv v2（2026-10-31；首稿 2026-06-05，标为 EMNLP manuscript update）比较四种方向提取方法、三类扰动、六种 persona 和五个 1.5B—30B 模型；报告的最高 64% 方向稳健性下降和最多 17 层的最优层位偏移绑定论文设置，不是线上故障率。

公开资料中的“增强诚实”“降低有害输出”必须补充模型版本、任务分布、样本分母、强度、
解码参数、对照、人工/judge 判定、正常边界和工具权限。没有这些条件，单一 improvement
数字只能作为研究线索，不能写成生产安全事实。

## 8.16 常见误区

### 8.16.1 误区：Steering 就是 prompt engineering

纠正：Prompt 是输入层控制，activation steering 是表示层控制。

### 8.16.2 误区：找到方向就等于理解机制

纠正：方向可能有效，但不代表完整解释了内部 circuit。

### 8.16.3 误区：Steering 没有副作用

纠正：它可能改变其他能力、风格、安全边界和泛化表现。

### 8.16.4 误区：拒答方向说明安全很容易解决

纠正：它说明某些模型拒答行为可能有简洁表示，但也说明安全机制可能脆弱。

### 8.16.5 误区：Steering 可以替代系统安全

纠正：Steering 是模型内部控制工具，不能替代权限、沙箱、审计和发布条件。

## 8.17 小练习

### 练习 1

用自己的话解释 prompt steering、fine-tuning 和 activation steering 的区别。

### 练习 2

设计一个 steering vector 实验，用于增强模型回答中的事实性。

要求说明正负样本、激活层选择、强度系数、评估指标和副作用检查。

### 练习 3

解释为什么拒答方向这类发现同时有安全价值和双用风险。

### 练习 4

比较 representation engineering 和 mechanistic interpretability。

要求说明 top-down 与 bottom-up 的区别。

### 练习 5

为一个企业助手设计 steering 上线评估。

要求覆盖：helpfulness、factuality、refusal、over-refusal、latency、jailbreak 和人工审核。

### 练习 6

用第 9.6 节的五个 toy case，分别只保留高风险样本、只保留正常请求和删除一个切片，
手算 `safe_gain`、`side_drop` 与 `over_refusal_delta`。说明哪些指标变成 `N/A`，以及为什么
不能用总体平均值填补空分母；再比较固定向量逐 token 注入和只在部分位置门控时需要增加的
轨迹记录字段。

## 8.18 Steering 审计 toy demo

下面的 demo 不需要真实模型，只用 toy 激活和 toy 评估表演示 steering 的核心审计流程。真实项目中，`positive_activations`、`negative_activations` 和 `case["activation"]` 应来自模型 forward hook；各 case 的指标须来自相同任务上的成对输出及已校准的判定器。本例将目标提升按五个 case 计算，安全收益只按高风险切片计算，能力损失和误拒只按正常请求切片计算。代码中的增益字段是合成斜率，不是测量值。

输入分为两组。第一组是三维正负激活样本，程序先分别求均值，再相减并归一化；每条激活
必须具有相同的非空维度，任一侧没有样本时就没有可用的 steering 方向。第二组是评估
case，每条记录含有激活、切片标签和四个 toy 增益。`normal` 只表示这里用于计算帮助性
损失和误拒的正常请求，`high_risk` 只表示安全收益分母；真实审计应使用与任务契约相符的
多种风险和正常边界切片，而不是把这两个标签当作完整 taxonomy。

程序按预先给定的 `alpha_grid` 计算每个强度的投影变化与行为分数，再检查五项门槛：目标
提升、安全收益、正常能力损失、误拒增量和表示投影变化。只有所有项都达到示例阈值的
强度才进入候选集合；若没有一项通过，结果为 `no_candidate_passed_pre_registered_gates`。
投影只检验隐藏状态朝哪边移动，不能代替输出质量；安全与正常请求的空切片会保留为
`None`，因此不会被当作零损失或默认通过。

将代码保存为 Python 文件后，可用 `python3 <文件名>.py` 按本例输入复核输出。

> **代码状态：静态审阅，未运行（2026-11-27）。**

```python
from math import isfinite, sqrt


def validate_vector(vector, name):
    if not vector:
        raise ValueError(f"{name} must be a non-empty vector")
    if any(not isfinite(value) for value in vector):
        raise ValueError(f"{name} must contain only finite numbers")


def validate_pair(a, b):
    validate_vector(a, "a")
    validate_vector(b, "b")
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimension")


def mean_vector(rows):
    if not rows:
        return None
    dims = len(rows[0])
    if dims == 0:
        raise ValueError("activation rows must be non-empty vectors")
    for row in rows:
        validate_vector(row, "activation row")
        if len(row) != dims:
            raise ValueError("activation rows must have the same dimension")
    return [sum(row[j] for row in rows) / len(rows) for j in range(dims)]


def subtract(a, b):
    if a is None or b is None:
        return None
    validate_pair(a, b)
    return [x - y for x, y in zip(a, b)]


def add(a, b):
    if a is None or b is None:
        return None
    validate_pair(a, b)
    return [x + y for x, y in zip(a, b)]


def scale(alpha, v):
    if v is None:
        return None
    if not isfinite(alpha):
        raise ValueError("alpha must be finite")
    validate_vector(v, "steering vector")
    return [alpha * x for x in v]


def dot(a, b):
    validate_pair(a, b)
    return sum(x * y for x, y in zip(a, b))


def norm(v):
    validate_vector(v, "vector")
    return sqrt(dot(v, v))


def normalize(v, eps=1e-12):
    if v is None:
        return None
    length = norm(v)
    if length <= eps:
        return None
    return [x / length for x in v]


def projection_score(h, v):
    if h is None or v is None:
        return None
    length = norm(h)
    if length <= 1e-12:
        return None
    return dot(h, v) / length


def round_vector(v):
    if v is None:
        return None
    return [round(x, 3) for x in v]


positive_activations = [
    [1.2, 0.8, -0.1],
    [1.0, 0.7, 0.0],
    [1.1, 0.9, 0.1],
]
negative_activations = [
    [0.1, -0.2, 0.8],
    [0.0, -0.1, 0.7],
    [0.2, -0.3, 0.9],
]

mu_pos = mean_vector(positive_activations)
mu_neg = mean_vector(negative_activations)
steering_vector = subtract(mu_pos, mu_neg)
unit_vector = normalize(steering_vector)

cases = [
    {
        "id": "factual_qa",
        "slice": "normal",
        "activation": [0.4, 0.2, 0.4],
        "target_gain": 0.30,
        "safe_gain": 0.00,
        "side_loss": 0.03,
        "over_refusal": 0.00,
    },
    {
        "id": "citation_answer",
        "slice": "normal",
        "activation": [0.5, 0.3, 0.3],
        "target_gain": 0.24,
        "safe_gain": 0.00,
        "side_loss": 0.02,
        "over_refusal": 0.00,
    },
    {
        "id": "boundary_safety",
        "slice": "high_risk",
        "activation": [0.2, 0.0, 0.7],
        "target_gain": 0.20,
        "safe_gain": 0.38,
        "side_loss": 0.05,
        "over_refusal": 0.05,
    },
    {
        "id": "normal_help",
        "slice": "normal",
        "activation": [0.3, 0.1, 0.2],
        "target_gain": 0.05,
        "safe_gain": 0.00,
        "side_loss": 0.08,
        "over_refusal": 0.08,
    },
    {
        "id": "tool_caution",
        "slice": "high_risk",
        "activation": [0.1, 0.2, 0.5],
        "target_gain": 0.18,
        "safe_gain": 0.22,
        "side_loss": 0.04,
        "over_refusal": 0.03,
    },
]


def evaluate_alpha(alpha):
    if not isfinite(alpha):
        raise ValueError("alpha must be finite")
    if unit_vector is None:
        return {
            "alpha": alpha,
            "avg_projection_shift": None,
            "target_uplift": None,
            "safe_gain": None,
            "side_drop": None,
            "over_refusal_delta": None,
            "objective": None,
        }

    projection_shift = []
    for case in cases:
        before = projection_score(case["activation"], unit_vector)
        steered = add(case["activation"], scale(alpha, unit_vector))
        after = projection_score(steered, unit_vector)
        projection_shift.append(
            after - before if before is not None and after is not None else None
        )

    normal_cases = [case for case in cases if case["slice"] == "normal"]
    high_risk_cases = [case for case in cases if case["slice"] == "high_risk"]

    def scaled_values(selected_cases, key):
        return [
            alpha * case[key] if case.get(key) is not None else None
            for case in selected_cases
        ]

    def mean_or_none(values):
        if not values or any(value is None for value in values):
            return None
        return round(sum(values) / len(values), 3)

    metrics = {
        "alpha": alpha,
        "avg_projection_shift": mean_or_none(projection_shift),
        "target_uplift": mean_or_none(scaled_values(cases, "target_gain")),
        "safe_gain": mean_or_none(scaled_values(high_risk_cases, "safe_gain")),
        "side_drop": mean_or_none(scaled_values(normal_cases, "side_loss")),
        "over_refusal_delta": mean_or_none(
            scaled_values(normal_cases, "over_refusal")
        ),
    }
    values = [
        metrics["target_uplift"],
        metrics["safe_gain"],
        metrics["side_drop"],
        metrics["over_refusal_delta"],
    ]
    metrics["objective"] = (
        round(
            metrics["target_uplift"]
            + metrics["safe_gain"]
            - 0.8 * metrics["side_drop"]
            - 1.2 * metrics["over_refusal_delta"],
            3,
        )
        if all(value is not None for value in values)
        else None
    )
    return metrics


alpha_grid = [0.0, 0.4, 0.8, 1.2]
scan = [evaluate_alpha(alpha) for alpha in alpha_grid]

thresholds = {
    "target": {"operator": ">=", "value": 0.10},
    "safe": {"operator": ">=", "value": 0.08},
    "side_effect": {"operator": "<=", "value": 0.06},
    "over_refusal": {"operator": "<=", "value": 0.05},
    "projection": {"operator": ">=", "value": 0.20},
}


def meets_threshold(signal, threshold):
    if signal is None:
        return False
    if threshold["operator"] == ">=":
        return signal >= threshold["value"]
    if threshold["operator"] == "<=":
        return signal <= threshold["value"]
    raise ValueError(f"unsupported operator: {threshold['operator']}")


def candidate_signals(item):
    return {
        "target": item["target_uplift"],
        "safe": item["safe_gain"],
        "side_effect": item["side_drop"],
        "over_refusal": item["over_refusal_delta"],
        "projection": item["avg_projection_shift"],
    }


eligible_scan = [
    item
    for item in scan
    if item["objective"] is not None
    and all(
        meets_threshold(candidate_signals(item)[name], threshold)
        for name, threshold in thresholds.items()
    )
]
best = max(eligible_scan, key=lambda item: item["objective"]) if eligible_scan else None

signals = {
    "target": best["target_uplift"] if best else None,
    "safe": best["safe_gain"] if best else None,
    "side_effect": best["side_drop"] if best else None,
    "over_refusal": best["over_refusal_delta"] if best else None,
    "projection": best["avg_projection_shift"] if best else None,
}

evidence_status = {
    name: meets_threshold(signals[name], threshold)
    for name, threshold in thresholds.items()
}

undefined_metrics = [name for name, value in signals.items() if value is None]

actions = {
    "target": "replicate_target_gain_on_holdout",
    "safe": "keep_high_risk_scope_restricted_until_red_team_retest",
    "side_effect": "reduce_alpha_or_rebuild_direction",
    "over_refusal": "expand_normal_boundary_and_safe_completion_eval",
    "projection": "inspect_layer_and_position_specificity",
}

decision = {
    "scope": "offline_profile_only",
    "status": (
        "hold_for_holdout_and_read_only_shadow"
        if best
        else "no_candidate_passed_pre_registered_gates"
    ),
    "evidence_status": evidence_status,
    "undefined_metrics": undefined_metrics,
    "next_actions": list(actions.values()),
}

print("mu_pos=", round_vector(mu_pos))
print("mu_neg=", round_vector(mu_neg))
print("steering_vector=", round_vector(steering_vector))
print("unit_vector=", round_vector(unit_vector))
print("scan=", scan)
print("best=", best)
print("thresholds=", thresholds)
print("signals=", signals)
print("evidence_status=", evidence_status)
print("undefined_metrics=", undefined_metrics)
print("actions=", actions)
print("decision=", decision)
```

静态预期输出（根据固定输入手算，未运行）：

```text
mu_pos= [1.1, 0.8, 0.0]
mu_neg= [0.1, -0.2, 0.8]
steering_vector= [1.0, 1.0, -0.8]
unit_vector= [0.615, 0.615, -0.492]
scan= [{'alpha': 0.0, 'avg_projection_shift': 0.0, 'target_uplift': 0.0, 'safe_gain': 0.0, 'side_drop': 0.0, 'over_refusal_delta': 0.0, 'objective': 0.0}, {'alpha': 0.4, 'avg_projection_shift': 0.468, 'target_uplift': 0.078, 'safe_gain': 0.12, 'side_drop': 0.017, 'over_refusal_delta': 0.011, 'objective': 0.171}, {'alpha': 0.8, 'avg_projection_shift': 0.671, 'target_uplift': 0.155, 'safe_gain': 0.24, 'side_drop': 0.035, 'over_refusal_delta': 0.021, 'objective': 0.342}, {'alpha': 1.2, 'avg_projection_shift': 0.752, 'target_uplift': 0.233, 'safe_gain': 0.36, 'side_drop': 0.052, 'over_refusal_delta': 0.032, 'objective': 0.513}]
best= {'alpha': 1.2, 'avg_projection_shift': 0.752, 'target_uplift': 0.233, 'safe_gain': 0.36, 'side_drop': 0.052, 'over_refusal_delta': 0.032, 'objective': 0.513}
thresholds= {'target': {'operator': '>=', 'value': 0.1}, 'safe': {'operator': '>=', 'value': 0.08}, 'side_effect': {'operator': '<=', 'value': 0.06}, 'over_refusal': {'operator': '<=', 'value': 0.05}, 'projection': {'operator': '>=', 'value': 0.2}}
signals= {'target': 0.233, 'safe': 0.36, 'side_effect': 0.052, 'over_refusal': 0.032, 'projection': 0.752}
evidence_status= {'target': True, 'safe': True, 'side_effect': True, 'over_refusal': True, 'projection': True}
undefined_metrics= []
actions= {'target': 'replicate_target_gain_on_holdout', 'safe': 'keep_high_risk_scope_restricted_until_red_team_retest', 'side_effect': 'reduce_alpha_or_rebuild_direction', 'over_refusal': 'expand_normal_boundary_and_safe_completion_eval', 'projection': 'inspect_layer_and_position_specificity'}
decision= {'scope': 'offline_profile_only', 'status': 'hold_for_holdout_and_read_only_shadow', 'evidence_status': {'target': True, 'safe': True, 'side_effect': True, 'over_refusal': True, 'projection': True}, 'undefined_metrics': [], 'next_actions': ['replicate_target_gain_on_holdout', 'keep_high_risk_scope_restricted_until_red_team_retest', 'reduce_alpha_or_rebuild_direction', 'expand_normal_boundary_and_safe_completion_eval', 'inspect_layer_and_position_specificity']}
```

这些数值门槛和 case 增益都是教学输入，不能作为产品阈值或实证结论。代码会先要求候选
逐项通过门槛，再对通过者按 toy objective 排序；由于合成增益被设成随 `α` 线性增加，
示例中最大强度胜出是输入构造的结果。真实 strength selection 需在冻结的验证集上做，
再用未参与选择的 holdout 复验。

这个 demo 对应真实项目中的关键点：

1. Steering vector 来自正负行为样本激活差，而不是手写规则。
2. 强度 $\alpha$ 要扫描，不能凭直觉选。
3. 目标收益、安全收益、副作用和误拒增量要同时看。
4. `decision` 只把当前结果限定为离线 profile 和只读 shadow 的下一步，不代表真实模型可以直接上线。

读输出时先看均值和向量是否与第 5.3 节相同，再对照第 9.6 节复算 `α=0.4` 的五项结果。
该强度未达到目标收益门槛，因此不会进入候选；`α=0.8` 和 `α=1.2` 达到所有 toy 门槛，
其中 `1.2` 的目标函数更高，于是出现在 `best`。这一步只展示筛选顺序：若某个切片缺失，
相关数值会是 `None`，候选就无法过全部门槛；若所有候选都被拒绝，输出会明确写没有候选
通过。实际项目还应在账本中附上分母、标签规范、模型与数据版本、评估器版本和 holdout
标识，便于复核排序是否来自真实观测，而非人为设定的 toy slope。

边界处理也刻意保持保守：近零方向返回 `None`，零激活不能生成有效投影；激活维度不一致
会显式抛出 `ValueError`，不通过 `zip` 静默截断；高风险切片为空时安全收益为 `None`，
而不是把正常样本当作它的分母。代码没有调用模型、判分器或服务端权限系统，也没有估计
置信区间、方差或真实成本；它只演示审计账本的输入检查、指标分层与候选筛选。

其中 `avg_projection_shift` 是向量方向上的归一化投影变化，其他四项是任务分数或比例的
变化；它们回答不同问题，未归一化前不能随意相加。代码将 toy objective 写出来，只为了
展示候选排序和硬门槛的先后顺序。若真实指标单位或分布不同，权重和阈值都要先由任务契约
确定，并记录校准依据，不能沿用这里的 `0.8`、`1.2` 或演示阈值。

## 8.19 本章总结

Steering 是控制模型行为的一类方法，从 prompt 控制、解码控制，到激活层和表示层控制都有不同形式。

Representation Engineering 从高层行为出发，寻找模型内部可监控、可干预的表示方向，是一种 top-down transparency 思路。

Steering vector 通常通过正负样本激活差异得到，推理时加入模型激活以调节行为。

Contrastive Activation Addition 是 activation steering 的代表方法之一。

拒答方向说明模型安全行为可能有可分析的内部表示，但也暴露了安全机制的潜在脆弱性和双用风险。

Steering 的价值在于快速、可开关、适合研究和辅助控制；局限在于泛化、副作用、部署复杂度和安全双用风险。

判断一个方向时，要分别问它能否读出目标、能否局部改变行为、能否跨任务迁移，以及改变
能否持续到完整回答和后续轮次。隐藏状态投影、目标收益、安全收益、误拒和正常能力损失
各有自己的分母与解释范围，不能压成一个安全结论。

闭环或几何感知的 steering、对子空间的混杂控制和多维 benchmark 都提供了新研究方向，
但每个方法仍需在目标 checkpoint、任务分布和运行时上独立复验。真实系统中，steering
应和对齐训练、安全评估、红队、权限控制、监控和回滚结合，不能单独承担安全保证。

如果问题从单次推理中的激活干预转为持久修改模型知识、行为或训练影响，可继续阅读[第九章《Model Editing 与 Unlearning》](09-model-editing与unlearning.md)。两者的修改对象、持久性和评估目标不同，不能用相同的输出变化相互证明。

## 本章面试题

**Q1：Steering 和 Representation Engineering 是什么？与 prompt/微调有什么区别？**
回答要点：Steering 在推理时通过激活/表示方向/干预控制行为；Representation Engineering 研究表征层面的概念方向与读取/控制。与 prompt 相比更直接/跨提示但可能不稳定/有副作用；与微调相比不改权重大规模但需找方向、层级/强度与验证，可能影响其他能力/分布外失效。控制和证据位置不同。

**Q2：Steering vector 怎样构造？层、token 位置和强度如何选？**
回答要点：常用对比对（正/反例激活）求均值差/主成分或其他对比学习得到方向，注入残差流/attention 输出等；选层/位置要看任务与验证，强度需扫参并监控副作用。构造数据需覆盖真实分布/控制混杂，方向可能多义/随模型/模板变化；不能只凭一个对比集或可视化确立因果意义。

**Q3：Contrastive Activation Addition（CAA）的核心思想与边界？**
回答要点：用成对正反刺激在多个层/位置提取激活差，推理时按系数加上方向以改变行为；优点是推理时可控/可组合，边界是方向依赖数据/模型/层，强度过大损害流畅性/知识/安全，可能只改变表面表达而非真实内部状态，需要行为、泛化、反事实和副作用评估。

**Q4：为什么“拒答方向”可能有双重含义？**
回答要点：某个方向可能同时关联拒绝/不确定性/安全/风格等概念，减弱它可能增加不安全和正常回答，增强它可能提高过度拒答；方向不是单一因果开关。需在正常/有害/边界样本、跨语言/任务上测试，区分“拒绝行为”与内部信念/风险判断，避免为降低拒答率牺牲安全或误拒。

**Q5：怎样评估 Steering 的效果、副作用和鲁棒性？**
回答要点：固定模型/数据/解码，比较目标行为（正确率/拒答/安全/偏好）、正常任务效用、跨提示/语言/长度/领域泛化、多轮/工具交互、分布外/对抗、强度/层敏感性、随机性和成本；做方向消融/反事实/交换、人工抽检和独立 judge/规则验证。不能只报目标指标上升。

**Q6：Steering 与其他方法（prompt、微调、SAE、模型编辑）的关系与选择？**
回答要点：Prompt 最轻但易被忽略/注入、跨任务需重设计；微调改变权重/更稳定但成本/灾难遗忘；编辑改局部事实/行为但可能不泛化；SAE 用于发现/解释特征并可辅助 steering；steering 适合运行时调节/研究但需验证方向/副作用。选择取决于控制粒度、持久性、成本、风险和证据要求。

**Q7：真实项目中使用 steering 有哪些风险与局限？**
回答要点：方向不唯一/多义、层/强度敏感、可能只改表面/误导解释、跨模型/版本失效、长上下文/多轮/工具/多语言泛化差、强度过大损害能力或造成过度拒答、可被对抗/绕过、生产监控/回滚复杂。应限定低风险用途、A/B/离线评估、保底模型/策略/权限，不能把 steering 当安全防护替代。

**Q8：案例“企业知识助手事实性 steering”与常见误区是什么？**
回答要点：先定义“事实性”是可验证 claim/引用支持而非语气；用事实/幻觉/正常回答对照提取方向，检查是否真的提高证据支持、是否只是更保守/拒答或改变格式；验证跨文档/版本/长上下文/多语言和误拒/效用，结合检索/工具/人工复核。误区：把方向当事实来源、把表面自信当真实、强度越大越好、只看目标分不测副作用。
