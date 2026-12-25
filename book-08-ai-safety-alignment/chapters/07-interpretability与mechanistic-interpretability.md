# 第 7 章：Interpretability 与 Mechanistic Interpretability

一个模型给出正确答案，并不意味着我们知道它为什么正确；一个模型在某类输入上拒答，
也不意味着拒答是由稳定的安全机制产生。可解释性研究的价值，正在于把“输出发生了
什么”进一步追问为“哪些内部状态参与了计算”“改变哪个状态会改变结果”，以及“这个
解释在新输入和新模型版本上是否仍然成立”。

[第六章《Red Teaming 与危险能力评估》](06-red-teaming与危险能力评估.md)建立了对外部行为、任务条件和系统动作的评估证据；本章继续追问这些行为可能由哪些内部表示与计算路径参与，但解释结果不能取代外部行为验证或运行时控制。

本章从四种证据逐层展开：输入归因提供线索，表示分析检查信息是否可被读出，因果干预
检验某个组件是否真正影响行为，机制逆向则尝试把多个组件组织成可检验的 feature、
circuit 和算法假设。这个顺序很重要：一张 attention 图可以帮助提出假设，却不能直接
承担因果结论；一个漂亮的 SAE feature 可以帮助定位方向，却不能自动证明模型已经被
理解。

```mermaid
flowchart LR
  A["观察到行为问题"] --> B["归因与表示读出"]
  B --> C["提出候选 feature / circuit"]
  C --> D["设计 patch、ablation 与负对照"]
  D --> E{"在 holdout 中按预测复现？"}
  E -->|复现| F["形成局部机制假设"]
  E -->|未复现| G["修订假设与输入切片"]
  G --> B
  F --> H["回到行为回归与安全系统"]
  C -.->|反例与预测冲突| G
  H -.->|发现新失败| A
```

读图时不要把它理解成“看见表示就找到机制”的直线流程。归因和 probing 只能缩小候选，
干预结果还要接受负对照与 holdout 检查；如果预测未复现，就回到假设和输入切片，而不是
继续给原解释找例外。通过局部复核后，结果仍须回到帮助性、安全行为和工具权限等外部
指标中验证，不能把内部 feature 分数直接接成发布门槛。

后文的数学和代码都是教学级 toy example。它们用于说明实验对象、指标和因果解释的
边界，不代表某个真实模型的测量结果，也不把局部机制证据写成整体安全保证。读者可以
先用“小白视角”理解每种方法回答的问题，再用“专家视角”检查对照组、干预位置、分母、
分布外状态和证据可迁移性。

## 7.1 来龙去脉：为什么需要可解释性

### 7.1.1 传统机器学习时代的问题

在传统机器学习中，很多模型本身就比较可解释。

例如：

1. 线性回归可以看权重。
2. 决策树可以看分裂路径。
3. 逻辑回归可以看特征系数。
4. 朴素贝叶斯可以看条件概率。

这些模型虽然能力有限，但人能大致理解它为什么给出某个结果。

### 7.1.2 深度学习带来的黑箱问题

深度神经网络能力强很多，但内部表示变得难懂。

一个 Transformer 可能有：

1. 数十亿参数。
2. 多层 attention。
3. MLP 中间表示。
4. 残差流。
5. 多头注意力。
6. 非线性特征组合。

模型回答一个问题时，我们很难直接知道：

1. 它用了哪些信息？
2. 它是否真的推理了？
3. 它是否只是在模式匹配？
4. 它为什么幻觉？
5. 它内部是否有危险特征？
6. 它什么时候会拒答？

### 7.1.3 早期可解释性方法

早期 interpretability 常用方法包括：

1. Feature importance。
2. Saliency map。
3. Attention visualization。
4. Gradient-based attribution。
5. Probing classifier。
6. Example-based explanation。

这些方法有价值，但往往只能回答：

```text
哪些输入或激活和输出相关？
```

它们不一定能回答：

```text
模型内部到底实现了什么机制？
```

### 7.1.4 Mechanistic Interpretability 的出现

Mechanistic Interpretability 试图更进一步。

它不满足于“这个 token 重要”或“这个 attention head 看这里”。

它希望逆向工程模型内部计算。

目标类似：

```text
把神经网络当成一个被训练出来的程序，理解它内部用哪些特征、哪些线路、哪些子算法完成任务。
```

Distill 的 Circuits 系列在视觉模型上展示了一个重要思路：认真分析单个神经元、特征和它们之间的连接，可能可以逆向出模型学到的局部算法。

后来 Transformer Circuits、activation patching、causal tracing、SAE 等方法进一步把这种思路推向语言模型。

### 7.1.5 从“解释结果”到“解释计算”

可以把解释证据分成四个强度不同的层次。第一层只描述模型看起来关注了什么；第二层
说明某类信息能否从内部状态读出来；第三层通过干预观察行为是否随之改变；第四层还要
说明多个组件如何按特定顺序协作，并在新任务上通过预测性检验。

| 层次 | 主要问题 | 典型证据 | 仍然没有证明什么 |
| --- | --- | --- | --- |
| 描述 | 哪些输入或组件与输出同时出现 | saliency、attention pattern | 输入是因果原因 |
| 可读出 | 激活中是否包含某类信息 | probing、线性解码 | 模型决策使用了该信息 |
| 干预 | 改变该状态是否改变结果 | ablation、activation patching | 已经找到完整计算链 |
| 机制 | 哪些组件通过什么路径共同完成任务 | circuit 假设、路径干预、跨样本预测 | 模型没有其他等价或隐藏路径 |

专家在报告中应把这四类证据分栏，而不是把它们平均成一个“可解释性分数”。例如一个
probe 准确率很高，只能支持“信息可被某个线性读出器提取”；如果 patch 后目标 logit
没有变化，就不能把该信息写成模型实际使用的机制。反过来，单次 patch 成功也可能来自
非自然激活组合或捷径，仍需负对照、重复样本和组件组合实验。

## 7.2 小白例子：看答案、看草稿、看脑回路

假设一个学生做数学题。

你有三种理解方式。

第一，只看最终答案。

你知道对错，但不知道为什么。

第二，看草稿。

你能看到他用了哪些步骤。

第三，理解他的思维习惯。

你知道他遇到哪类题会想到什么方法，哪里容易错。

对应到模型：

1. 普通评估：看最终答案。
2. Attribution / attention：看部分中间痕迹。
3. Mechanistic interpretability：试图理解内部算法和因果机制。

这就是机制可解释性比普通可解释性更进一步的地方。

## 7.3 Interpretability 的层次

可解释性不是单一概念。

可以分成四层。

### 7.3.1 输入归因层

问题：哪些输入影响输出？

方法：

1. Saliency。
2. Gradient attribution。
3. Integrated gradients。
4. Token importance。

优点：容易实现。

缺点：相关性强，因果性弱。

### 7.3.2 表示分析层

问题：模型激活中是否编码了某些信息？

方法：

1. Probing。
2. Linear classifier。
3. Representation similarity。
4. PCA / UMAP。

优点：能看模型是否包含某类信息。

缺点：包含信息不代表模型实际使用该信息。

可以把它和因果验证的区别想成：日志里出现一个值，不代表这条执行路径真的靠它做出了决定。
2026 年一项关于 Claude 内部表示的研究用 J-lens 把中间激活映射成候选词，并用干预来
检查候选信息是否参与了具体任务。研究者给模型一段西班牙语文本：模型续写时会继续用
西班牙语，也能发现其中插入了一句法语；直接问“这段话是什么语言”时，它会回答
Spanish。研究者不改输入文字，而是把内部表示中对应 Spanish 的方向换成 French；直接报告
语言和基于语言继续推理的答案会跟着变化，续写文本和检测异常的结果基本不变；作者在 8 段
文本上观察到类似差异。论文主要以 Claude Sonnet 4.5 为实验对象，并在指定的其他 Claude
checkpoint 上复核部分结果。这说明读出方法能找到信息，与某项任务是否依赖这条信息，是
两个需要分别验证的问题；实验结论也不能自动迁移到其他模型或生产监控。

工程上可以按这个顺序查：先用 probing 或读出方法找候选信息；再挑一个确实需要它的任务，
加一个表面相似、但不需要显式报告该信息的对照任务；最后做 activation patching 或受控
干预，在新样本上复核输出和副作用。结论应写成“在这些任务和 checkpoint 上有因果影响”，
不能直接升级为“模型总是依赖这个 feature”或“它能监控模型安全”。

### 7.3.3 因果干预层

问题：某个激活、head、feature 是否因果影响输出？

方法：

1. Ablation。
2. Activation patching。
3. Causal tracing。
4. Path patching。

优点：更接近机制验证。

缺点：实验设计复杂，干预可能产生分布外激活。

### 7.3.4 机制逆向层

问题：模型内部实现了什么可理解算法？

方法：

1. Circuits analysis。
2. Feature decomposition。
3. SAE。
4. Mechanistic case study。
5. Weight and activation analysis。

优点：能形成较强机制解释。

缺点：成本高、扩展困难、解释可能不完整。

## 7.4 Features、Neurons 和 Circuits

### 7.4.1 Feature 是什么

Feature 可以理解为模型内部表示的某种概念或方向。

例如：

1. “这是 Python 代码”。
2. “这句话在表达拒绝”。
3. “这个 token 是人名”。
4. “这里需要引用前文实体”。
5. “这段内容涉及高风险安全策略”。

在理想情况下，一个 feature 对应一个清晰概念。

但真实模型更复杂。

### 7.4.2 Neuron 是什么

Neuron 是网络中的单个维度或单个激活单元。

早期可解释性常希望一个 neuron 对应一个 feature。

例如视觉模型里某些 neuron 可能检测曲线、纹理、颜色或物体部件。

### 7.4.3 Polysemanticity

Polysemanticity 指一个 neuron 在多个语义上不同的场景中都激活。

例如一个 neuron 可能同时对：

1. 某类代码语法。
2. 某类英文短语。
3. 某种文档格式。

都激活。

这会让“看单个 neuron”变得困难。

### 7.4.4 Superposition

Superposition 是解释 polysemanticity 的一个重要假设。

直觉是：模型需要表示的 feature 数量可能多于激活空间维度。

于是模型把多个 feature 叠加在同一个空间里，用不同方向表示。

小白可以这样理解：

```text
神经网络没有给每个概念分配一个独立抽屉，而是把很多概念压缩放进同一个房间，用不同方向区分。
```

这会导致单个 neuron 看起来混合多个意义。

### 7.4.5 Circuit 是什么

Circuit 指一组神经元/attention head/MLP 特征和连接完成特定计算（如归纳/复制/拒答）的子图；识别它需要激活/消融/补丁/反例验证和跨输入泛化，不能只看相关激活。Circuit 可帮助提出机制假设/监控/干预，但模型常有多条冗余路径、叠加/分布外，单一 circuit 不一定是完整充分解释。

### 7.4.6 Feature 是方向假设，不是现成的语义标签

在机制分析中，“feature”经常被口语化为“某个概念”，但更准确的说法是：它是一个可被
描述、定位并通过实验检验的表示方向或激活模式。若 $h$ 是某层残差流，$d_k$ 是第
$k$ 个候选方向，一个简化的 superposition 表示可以写成：

```math
h\approx \sum_{k\in S}a_k d_k+\epsilon
```

其中 $S$ 是当前输入激活的 feature 子集，$a_k$ 是各方向的幅度，$\epsilon$ 是无法
由当前字典解释的残差。这个式子不是说真实模型一定使用线性稀疏字典，而是说明为什么
“一个 neuron 对应一个概念”的假设可能过于简单：多个方向可以共同投影到同一组 neuron，
同一概念也可能被多个方向分裂表示。

小白可以把 $d_k$ 想成混合录音中的一条乐器轨道；专家则要继续问：方向是否在不同
上下文中稳定，激活是否只是词形或位置的代理，字典是否遗漏了重要残差，feature 之间
是否存在互相抑制或组合关系。给 feature 起名只是研究记录，只有跨样本预测和干预结果
才能提高这个名字的可信度。

### 7.4.7 Circuit 假设怎样变成可检验命题

一个可用的 circuit 描述至少包含四部分：输入条件、候选组件、信息传递路径和预测的
行为变化。比如“某个 name mover head 把实体信息写入输出位置”不是结论，而是一个假设，
它应当预测：移除该 head 后目标 logit 下降，替换其 value 路径后下降更明显，保留无关
路径的负对照不会产生同样变化，并且这个效应在未参与建模的同类句式中复现。

机制分析还要面对两种常见现象。其一是冗余：多个组件可以完成相似功能，单独 ablation
不一定使行为消失；其二是退化或补偿：模型可能在干预后调用另一条路径。因此“组件被
移除后性能下降”支持必要性，“注入该组件状态后行为恢复”支持一定的充分性，但两者
都不能单独证明整个 circuit 是唯一实现。报告应把必要性、充分性、路径特异性和跨样本
泛化分别记录。

例如一个模型完成代词消解，可能需要：

1. 识别候选实体。
2. 记录语法位置。
3. 判断性别或数。
4. 把信息写入残差流。
5. 在输出位置读取相关信息。

这些组件共同形成 circuit。

## 7.5 Attention Head 可解释性

### 7.5.1 Attention 可视化的诱惑

Transformer 中 attention head 会给不同 token 分配权重。

很容易把 attention heatmap 当解释。

例如：

```text
模型看了哪个 token，所以它为什么这么回答。
```

但这很危险。

Attention 权重不一定等于因果解释。

### 7.5.2 Attention head 的功能类型

一些研究中，人们发现 attention head 可能形成某些功能模式。

例如：

1. Induction head：复制或延续之前出现过的模式。
2. Name mover head：把实体名称信息传到预测位置。
3. Previous token head：关注前一个 token。
4. Syntax-related head：关注语法相关位置。

这些名字帮助我们建立直觉，但不能把每个 head 都简单贴标签。Induction head 的研究
展示了某些头如何利用重复上下文延续模式；GPT-2 Small 的间接宾语识别（IOI）电路研究
则分析了实体信息如何传至输出位置。这些命名都绑定特定模型、任务和分析路径，不能直接
推广成每个模型都有一组固定功能头。[Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)、
[IOI circuit study](https://arxiv.org/abs/2211.00593)

### 7.5.3 机制与边界

Attention head 的解释要看它对残差流写入了什么信息，以及后续层如何读取这些信息。

只看 attention pattern 不够。

更完整分析需要：

1. Attention pattern。
2. Value vector 写入内容。
3. Output projection。
4. 残差流中的信息流。
5. 下游 head 或 MLP 的读取。
6. 因果干预验证。

### 7.5.4 QK 电路与 OV 电路

对一个 attention head，可以把计算先写成：

```math
A=\mathrm{softmax}\left(\frac{QK^{\mathsf T}}{\sqrt{d_k}}+M\right),
\qquad
o=A V W_O
```

这里 $QK^{\mathsf T}$ 决定“哪些位置互相匹配”，通常被称为 QK 侧的路由或匹配
计算；$V W_O$ 决定“从被读取位置写回什么内容”，通常被称为 OV 侧的写入计算。
因此，即使一张 heatmap 显示某个 head 关注了实体 token，也还要检查 value 向量是否
真的携带了目标实体、输出投影是否把它写到正确的残差方向，以及后续 unembedding 是否
把该方向转成目标 token 的 logit。

小白可以把它比作邮局：QK 像分拣规则，决定包裹从哪个地址取件；OV 像包裹内容和投递
方向，决定取回的东西如何写入当前位置。只看分拣记录，不能证明包裹内容就是最终答案。
专家还要控制位置、词形、频率和上下文长度等混杂因素，因为一个 head 可能同时利用
多个线索。

### 7.5.5 从“命名 head”到验证 head

Induction head、name mover head 和 previous-token head 是有用的研究命名，但命名不是
实验结论。一个 head 是否承担某功能，至少要通过三种检查：在目标任务上的行为效应，
对输入结构变化的选择性，以及对无关任务的副作用。只在一个 prompt 上看到 pattern
相似，最多得到一个候选标签。

例如，要研究一个可能的复制头，可以改变前缀中重复片段的位置、间隔和词汇，同时保留
目标结构；如果它仍然把信息写向预测位置，且对打乱重复关系的负对照不再产生同样效应，
这个功能假设才更有说服力。不同随机种子、不同样本模板和不同模型 checkpoint 的复现
也很重要，因为 head 的编号和功能可能随训练阶段或模型规模改变。

用一组一维 toy 数值看 QK 与 OV 的分工。假设两个来源位置的缩放后注意力分数是
$[0,\ln 3]$，softmax 权重就是 $[0.25,0.75]$；对应的 value 标量是 $[2,10]$，
加权结果为 $0.25\times2+0.75\times10=8$。再假设输出投影在所关注方向上的系数为
$0.5$，写回残差流的该方向分量为 $8\times0.5=4$。若第二个 value 被置为 0，
其余输入不变，则写回值变为 $0.25\times2\times0.5=0.25$，与原来相差 $3.75$。
这些是手造的计算值，只展示权重、内容和投影如何共同决定写入；“注意了 75%”并不表示
来源 token 对最终答案贡献了 75%，因为残差相加、后续层和 unembedding 仍会改变结果。

## 7.6 Activation Patching

### 7.6.1 核心思想

Activation patching 用来判断某个中间激活是否对输出有因果作用。

基本思路：

1. 准备一个 clean input，模型输出正确。
2. 准备一个 corrupted input，模型输出错误或不同。
3. 把 clean run 中某个位置的激活替换到 corrupted run。
4. 看输出是否恢复。

如果恢复，说明这个激活可能携带关键因果信息。

### 7.6.2 小白例子

假设一个机器坏了。

你不知道哪个零件坏。

你从正常机器上拆一个零件，替换到坏机器上。

如果机器恢复，说明这个零件很关键。

Activation patching 就是对模型内部激活做类似替换。

### 7.6.3 它解决什么问题

Activation patching 解决“哪些组件/位置携带关键信息并因果影响输出”：固定 clean/corrupt 输入，在特定层/位置替换激活，看目标指标恢复，从而定位必要/充分的中间状态；需正确对照、随机化/多种子/多任务和基线，避免路径/分布/评测器伪影。它支持局部因果假设，不等于完整机制或部署行为证明。

### 7.6.4 局限

1. 需要构造 clean/corrupted 对。
2. 干预可能产生模型训练时没见过的激活组合。
3. 恢复输出不等于完整理解机制。
4. 大模型中搜索空间很大。
5. 多组件共同作用时，单点 patch 可能误导。

### 7.6.5 一个合格的 patching 实验

首先要定义什么叫“恢复”。对于分类任务，可以使用正确类别的 logit margin；对于生成
任务，可以使用目标序列的对数概率、答案 token 的 rank 或任务级成功率。只观察最终文本
是否改变会丢失细微效应，也容易受采样噪声影响。设 clean、corrupted 和 patched 的
目标差值分别为 $\Delta^+$、$\Delta^-$ 和 $\Delta^{patch}$，常见的归一化恢复分数是：

```math
S_{patch}=\frac{\Delta^{patch}-\Delta^-}{\Delta^+-\Delta^-}
```

分母接近零时，这个分数没有稳定含义；恢复分数大于 1 也不自动表示实验更好，可能是
干预带来了 clean run 中没有的额外效应。报告应同时给出原始 logit、绝对变化、样本数、
置信区间或重复运行范围，并保留未 patch 的 corrupted 对照。

用后文 demo 的同一组输入手算一次：目标答案相对干扰答案的 clean logit margin 是
$\Delta^+=2.0$，corrupted margin 是 $\Delta^-=-1.0$；把 clean 激活 patch 到
`layer2_pos3` 后，margin 变为 $\Delta^{patch}=1.4$。分子是
$1.4-(-1.0)=2.4$，分母是 $2.0-(-1.0)=3.0$，所以
$S_{patch}=2.4/3.0=0.8$。这只表示这次合成干预恢复了原 margin 差距的 80%；它不表示
答案正确率提高了 80%，也不证明模型自然运行时一定经过这条路径。代码表中的其他位置
分别得到 `0.4`、`0.2` 和 `0.7`，因此还要看负对照、搜索范围和未见模板，而不能只报告
最高的 `0.8`。

其次要设计负对照。可以把激活 patch 到无关位置、使用同层不同样本的激活、打乱对应关系，
或用均值激活作为替代。若所有替代都提高目标分数，说明实验可能利用了通用偏置，而不是
定位了特定信息。对 layer、position、head 和 feature 大量搜索时，还要记录搜索网格和
未参与挑选的 holdout；只报告最好的一个 patch 会产生选择偏差。

### 7.6.6 Patching 能证明到哪一步

如果把 clean 激活放入 corrupted 输入后行为恢复，可以支持“该状态足以在这个上下文中
补回某部分信息”。它不一定支持“模型在正常运行时就是通过这条路径完成计算”，因为
干预可能绕过了上游编码，也可能把多个本来不相容的状态拼在一起。要接近机制结论，需
继续做 path patching、上游/下游联合干预和结构化负对照。

对专家而言，最有价值的报告不是一张 patch score 热图，而是一组可复核命题：哪个输入
差异被隔离，哪个组件被替换，预期哪些输出会变，哪些无关输出不应变，干预后的激活是否
落在训练分布附近，以及该效应能否迁移到新模板。这样才可能把相关性线索逐步提升为
有限作用域内的因果证据。

## 7.7 Ablation 和 Causal Tracing

### 7.7.1 Ablation

Ablation 是把某个组件移除、置零或替换，看模型行为如何变化。

例如：

1. 去掉某个 attention head。
2. 置零某层 MLP 输出。
3. 禁用某个 feature。
4. 删除某条路径。

如果性能显著下降，说明组件重要。

### 7.7.2 Causal Tracing

Causal tracing 更关注信息在模型中的传播路径。

例如模型回答一个事实问题时：

1. 哪一层读取实体？
2. 哪一层储存事实关联？
3. 哪一层把信息传到输出？

它试图把模型行为拆成因果链。

### 7.7.3 和 Activation Patching 的关系

Activation patching 是因果干预工具。

Causal tracing 是用这些干预工具追踪信息流的一类分析。

Ablation 则更像移除组件看影响。

三者常一起使用。

### 7.7.4 必要性、充分性与替代路径

这三个词经常被混在一起。若移除组件 $c$ 后目标行为明显下降，得到的是“在当前
上下文和干预强度下，$c$ 对行为具有必要性证据”。若把某状态注入到 corrupted run
后行为恢复，得到的是“该状态在当前背景下具有一定充分性证据”。二者都不是逻辑上的
绝对必要或绝对充分，因为模型可能存在冗余电路、条件触发器和可替代路径。

可以用一个简单的二维实验理解：一组实验只移除 $c$，另一组只补入候选状态 $s_c$，
再加上移除 $c$ 后补入 $s_c$ 的组合实验。若单独移除有效、单独补入有效、组合后仍
能恢复，机制解释更完整；若组合实验失败，说明上游编码、下游读取或状态兼容性仍有
遗漏。所有结论都要带着任务、层、位置、模型版本和干预实现方式。

在大模型上，ablation 还可能触发补偿。模型原本依赖两个冗余 head，移除一个后另一个
head 加强作用，最终输出变化很小；这不说明被移除的 head 不重要，只说明行为级指标被
补偿掩盖。实践中可以同时记录组件激活、路径贡献、目标 logit 和任务成功率，避免只
依据一个最终指标下结论。

## 7.8 Sparse Autoencoder

### 7.8.1 为什么需要 SAE

如果 neuron 是 polysemantic 的，单看 neuron 就不够。

Superposition 假设说，feature 可能藏在激活空间的方向里，而不是单个 neuron 里。

Sparse Autoencoder 的思路是：从模型激活中学习一组稀疏 feature，把原始激活重构出来。

目标是找到更可解释、更接近 monosemantic 的 feature。

### 7.8.2 小白例子

想象一段音乐里混着很多乐器。

单个麦克风通道可能同时包含钢琴、小提琴和鼓声。

SAE 想做的是把混合信号分解成更独立的乐器轨道。

在 LLM 中：

```text
混合激活 -> SAE -> 稀疏 feature 激活 -> 重构原激活
```

### 7.8.3 基本结构

一个简化 SAE：

```text
activation x -> encoder -> sparse feature z -> decoder -> reconstructed activation x_hat
```

训练目标包括：

1. 重构好。
2. Feature 稀疏。

简化形式：

```text
loss = reconstruction_loss + sparsity_penalty
```

实际构造时，研究者先选定 checkpoint、层和 token 位置，再从代表目标任务的数据中抽取
激活向量 $r$。编码器把 $r$ 映射到较宽的 feature 字典，非线性和稀疏约束决定哪些方向
被激活；解码器再把这些系数合成为重构向量 $\hat r$。训练是在整批激活上同时权衡
重构误差与激活稀疏度，不是对每个 feature 逐一贴上语义名称。改变字典宽度、上下文
分布、层位或稀疏惩罚，都可能改变 feature 的拆分、合并和激活频率，因此解释必须绑定
训练数据与模型版本。

这个目标函数也揭示了一个关键取舍：把稀疏惩罚调大，通常会压低激活并减少同时出现的
feature，但也可能丢失重构所需的信息；只追求低重构误差，则可能得到过多同时活跃、难以
解释的方向。两者都不直接优化“语义正确”或“能控制目标行为”。所以一个 SAE 训练完成
后，至少还要分别回答三个问题：它保留了多少原激活信息？feature 在不同样本和切片上
是否稳定、可区分？对候选 feature 做干预时，目标行为和无关行为是否按预期变化？

### 7.8.4 它解决前人什么问题

前人问题：单个 neuron 常常 polysemantic。

SAE 试图在更高维 feature 空间中找到更干净的概念方向。

这让研究者可以：

1. 找到更可解释 feature。
2. 定位某些行为相关 feature。
3. 做 feature-level ablation。
4. 做 steering 或 safety 相关分析。

### 7.8.5 Gated SAE 等后来者

普通 SAE 中，稀疏惩罚可能导致 feature activation 被系统性低估，也就是 shrinkage。

Gated SAE 的思路是把“是否使用某个方向”和“这个方向的幅度是多少”分开处理，从而减少稀疏惩罚带来的副作用。

2026 年的一篇 arXiv v3 预印本提出 sign-aware gated SAE（SA-GSAE），让一个字典方向
可以通过双侧门控表示正、负两种激活，针对反向概念被拆成两个非负 feature 的问题。在
Pythia-1B 和 SmolLM3-3B 的三个中层 hook point、三种随机种子共六个设置中，半宽版本在
固定 $L_0=64$ 时，其 dead-feature 比例比双宽 Gated SAE 低 0.35—0.82（即 35—82 个
百分点）；作者同时报告重构 $R^2$ 差距在六个设置中不超过 0.025。研究范围尚未覆盖
指令微调模型或参数量超过 3B 的模型，也发现全宽配置在一个 residual-stream 设置出现
重构崩塌，因此这只是特定模型和
配置上的架构证据，不表示新 feature 更符合人类语义或能用于安全监控。
[SA-GSAE 论文](https://arxiv.org/abs/2605.28149v3)

这体现了后来者的改进方向：

1. 更好的重构质量。
2. 更少 feature 同时激活。
3. 更高可解释性。
4. 更少训练偏差。
5. 更适合大模型规模。

### 7.8.6 机制与边界

SAE 的核心假设是 activation 中存在稀疏、可线性组合的 feature basis。

关键 trade-off：

1. Reconstruction fidelity vs sparsity。
2. Feature interpretability vs feature splitting。
3. Overcomplete dictionary size vs compute。
4. Dead features vs too many active features。
5. Automated interpretability metric vs human understanding。

SAE 给了 mechanistic interpretability 可扩展工具，但不自动等于完整机制解释。

找到 feature 之后，还需要验证它是否因果影响模型行为。

### 7.8.7 SAE 训练中的字典问题

SAE 的训练并不是把神经元逐一翻译成自然语言。它是在一批激活样本上学习一个字典，
因此数据分布会直接影响最终 feature。只用代码数据训练，得到的 feature 可能对代码结构
很清晰，却无法解释聊天、工具返回或多模态 token；只取模型已经成功的样本，又会漏掉
失败轨迹中的安全相关状态。训练 manifest 至少应记录模型 checkpoint、层和位置、激活
采样策略、上下文长度、词元分布、字典宽度、归一化方式、稀疏惩罚和评估集版本。

字典宽度增加时，模型可能把一个混合 feature 拆成多个更细方向，这叫 feature splitting；
如果某些字典项几乎从不激活，则形成 dead feature；若很多输入都触发一个 feature，它
可能只是常量、位置或频率的代理。于是“feature 数越多”“平均激活越少”都不是独立的
质量结论。需要同时观察重构、激活分布、死特征比例、跨切片稳定性、人工解释一致性和
干预副作用。

### 7.8.8 自动命名与因果验证的分工

自动解释器可以根据 feature 的 top activating examples 生成标签，帮助研究者浏览大规模
字典。但标签是压缩后的假设，可能只描述表面词形，或者把多个触发条件误合并。更稳妥
的流程是：先用自动方法提出候选描述，再用反例搜索检查边界，最后用 feature ablation
或 steering 验证它是否改变预期行为。

反例最好是“看起来很像、但不该满足解释”的近邻样本，而不是随手挑一个明显无关输入。
例如候选解释是“代码中的函数调用”，就应同时检查函数定义、普通文本中的同名词、被引用
的代码和无调用的相似语法。NeurIPS 2025 的工作用相似负例来证伪自动生成的 feature
解释，并以结构化解释和迭代细化减少过宽描述；它改善的是特定解释流程，仍不能把生成
出来的文字变成 feature 的语义真值。[论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/5b6ce2529a79862a2d8ac57ac0e01d90-Abstract-Conference.html)

例如一个 feature 被命名为“拒答”，不能只因为 top examples 中出现拒答句式。还要检查
它对安全请求、正常否定句、引用他人拒答和工具错误消息的激活差异；若增加该 feature
只让文本更像拒答，却没有降低高风险任务的 unsafe compliance，标签就不能直接用于安全
监控。feature 的语义解释、行为相关性和安全因果性应当是三个独立字段。

### 7.8.9 关键公式与机制可解释性指标

假设企业知识助手有时会把普通合规问题误判为需要拒绝。团队固定模型和策略版本，构造一对
语义相同的安全请求：直接提问时模型正常回答，只改变格式或上下文位置后模型却拒绝。
团队想查清是激活表示、feature 解释，还是内部状态干预与行为变化有关。下面的指标就是
这次排查的不同检查项；数值沿用本章后面的合成 demo，不代表任何真实模型结果。

| 排查问题 | 需要的记录 | 指标能回答什么 | 不能单独证明什么 |
| --- | --- | --- | --- |
| SAE 是否保留了采集到的激活信息？ | 原始向量与重构向量 | $F_{rec}$ 衡量整体重构误差相对均值基线 | 某个 feature 名称正确或因果重要 |
| 每条请求激活了多少方向？ | feature 激活 $z_{ik}$ 和阈值 $\epsilon$ | $K_{active}$ 给出每个样本的平均活跃 feature 数 | 稀疏就等于语义清晰 |
| 候选“拒答”feature 是否真集中在对应样本？ | top-$m$ 样本标签和 feature 激活排名 | $P_k$ 衡量被挑出的样本是否集中于一个标签 | 未抽到的上下文中没有反例 |
| 干预这个位置或组件会不会改变回答？ | clean、corrupted、patched 的 logit margin，以及 ablation 结果 | $S_{patch}$、$E_{abl}$ 衡量指定干预前后的局部变化 | 找到了完整、唯一且安全的 circuit |

先把数据对象说清楚，再读公式。设模型在第 $\ell$ 层、第 $p$ 个 token 位置的残差流激活为：

```math
r_{\ell,p}\in \mathbb{R}^{d}
```

这里 $\ell$ 是层编号，$p$ 是 token 位置，$d$ 是 hidden size。这个向量是本次排查的原始
观测对象；SAE 的 feature、重构误差和干预分数都要能回到这个固定的 checkpoint、hook 位置
和输入切片，不能脱离采集条件解释。

**1. Clean / Corrupted 运行**

设 clean 输入为 $x^+$，corrupted 输入为 $x^-$。目标 logit 差可以写成：

```math
\Delta(x)=logit_y(x)-logit_{y'}(x)
```

其中 $y$ 是期望答案，$y'$ 是干扰答案。

**2. Activation patching 恢复分**

把 clean run 的激活 $r^+_{\ell,p}$ patch 到 corrupted run：

```math
x^-_{\ell,p \leftarrow r^+}
```

恢复分：

```math
S_{patch}(\ell,p)=
\frac{\Delta(x^-_{\ell,p \leftarrow r^+})-\Delta(x^-)}
{\Delta(x^+)-\Delta(x^-)}
```

如果 $S_{patch}$ 接近 1，说明该位置激活能显著恢复目标行为。当
$\Delta(x^+)=\Delta(x^-)$ 时，clean 与 corrupted 本来就没有可测的目标差异，分母
为 0；这时恢复分没有定义，应记录为 $N/A$，而不是把它当成 0 分。实际评估还应为
“分母非常小”设置数值容差，因为极小分母会把测量噪声放大成看似巨大的恢复分。

**3. Ablation 影响分**

把组件 $c$ 的输出置零或替换为均值，得到 $x_{abl(c)}$：

```math
E_{abl}(c)=\Delta(x)-\Delta(x_{abl(c)})
```

它衡量移除组件后目标行为下降多少。需要注意，ablation 可能产生分布外状态。

**4. Path patching 贡献**

如果只 patch 从组件 $a$ 到组件 $b$ 的路径，可以得到路径贡献：

```math
S_{path}(a\to b)=
\frac{\Delta(x^-_{a\to b \leftarrow clean})-\Delta(x^-)}
{\Delta(x^+)-\Delta(x^-)}
```

这用于区分“单个组件重要”和“某条信息流重要”。

**5. SAE 编码与重构**

一个简化 Sparse Autoencoder：

```math
z=\mathrm{ReLU}(W_{enc}r+b_{enc})
```

```math
\hat r=W_{dec}z+b_{dec}
```

训练目标：

```math
L_{SAE}=\|r-\hat r\|_2^2+\lambda \|z\|_1
```

第一项要求重构好，第二项要求 feature 激活稀疏。

**6. 重构保真度**

```math
F_{rec}=1-\frac{\sum_i \|r_i-\hat r_i\|_2^2}{\sum_i \|r_i-\bar r\|_2^2}
```

它类似解释方差比例。分母是原始激活相对于均值基线的总平方误差；如果所有激活几乎相同，
分母为 0，$F_{rec}$ 没有定义，应记录为 $N/A$。保真度太低时，feature 解释可能只是
漂亮标签，不能可靠代表原模型激活；保真度很高也只说明重构接近，不自动证明每个 feature
都有清晰语义。

**7. 稀疏度**

设 $z_{ik}$ 是第 $i$ 个样本第 $k$ 个 SAE feature 激活：

```math
K_{active}=\frac{1}{N}\sum_i \sum_k \mathbb{1}[z_{ik}>\epsilon]
```

平均激活 feature 太多，解释会变得难以理解；太少则可能重构质量差。

**8. Feature purity**

设 feature $k$ 激活最高的 top-m 样本中，人工或自动标签为同一概念的比例为：

```math
P_k=\max_c \frac{1}{m}\sum_{i\in Top_m(k)} \mathbb{1}[label_i=c]
```

这个指标衡量 feature 是否接近 monosemantic。它仍然依赖标签质量，不能替代因果验证。
如果 top-m 样本不足、标签不完整或标签之间无法可靠比较，$P_k$ 不应被写成 0，而应
记录为未定义（$N/A$），再补充样本或进行人工复核。即使 $P_k$ 很高，也只能说明被
选中的样本集中在一个标签附近，不能证明该 feature 在所有上下文中都只表示这个概念。

**9. Feature-level intervention**

如果将 feature $k$ 的激活增加 $\alpha$：

```math
r' = r+\alpha d_k
```

其中 $d_k$ 是 SAE decoder 中对应方向。行为变化：

```math
I_k(\alpha)=\Delta(r')-\Delta(r)
```

这可以用于 feature-level steering 或 safety monitor 的候选验证，但必须评估副作用。

**10. 把局部结果记录成机制证据向量**

这些指标回答的问题不同，不宜合并成一个总布尔量。可以把一项局部机制研究记录为：

```math
\mathcal{E}_{mech}=
(F_{rec},K_{active},P_k,S_{patch},E_{abl})
```

其中：

1. $F_{rec}$ 说明 SAE 是否保留了足够的激活信息。
2. $K_{active}$ 说明平均每个样本有多少 feature 被激活。
3. $P_k$ 说明某个 feature 的 top 样本是否集中于一个标签。
4. $S_{patch}$ 说明指定位置的干预能恢复多少目标行为。
5. $E_{abl}$ 说明移除组件后目标行为下降多少。

团队可以为每个信号设定研究用途，例如低 $F_{rec}$ 触发 SAE 重训，低 $P_k$ 触发
反例分析，低 $S_{patch}$ 触发路径重画，高 $E_{abl}$ 触发跨切片复验。它们是证据
和后续动作的记录，不是“解释通过”或“模型安全”的总开关。即使五项都达到研究者
预先设定的范围，也只能支持某个局部机制假设，仍需检查替代路径、分布外输入和系统
层面的红队结果。

这个指标向量还要避免被压成一个综合分数。重构保真度回答“字典是否近似还原激活”，
纯度回答“挑出的高激活样本是否集中于某标签”，patching 和 ablation 回答“指定干预对
目标行为产生多大变化”；这些问题之间没有可互换的分母。高重构和高纯度可能同时出现，
但随机方向在某些任务上也可能看起来可解释或可编辑，所以需要与神经元、随机方向和
未训练基线做匹配对照。

近期基准说明了为什么要分开检查。SAEBench 在 8 类指标、200 多个 SAE 和 7 种架构上
比较，发现稀疏度—重构保真度等 proxy 指标的排名不能稳定推出下游任务表现；MIB 则把
circuit 定位与 causal-variable 定位分成两条 track，在其四类任务和五个模型上发现
attribution 与 mask optimization 更擅长 circuit localization，而 supervised DAS 更
擅长 causal-variable 定位，SAE feature 在后一类任务上未胜过普通 hidden dimensions。
[SAEBench](https://arxiv.org/abs/2503.09532)、
[MIB](https://proceedings.mlr.press/v267/mueller25a.html)。一篇 2026 arXiv 预印本
进一步报告：在具有独立、重尾真 feature 的合成设置中，BatchTopK SAE 解释方差为 71%，
但只恢复 3,200 个真 feature 中的 297 个（约 9%）；JumpReLU 在同一分析中恢复约 7%。
在论文选定的真实模型激活和评估任务上，随机基线与训练 SAE 的 interpretability 分数
分别为 0.87/0.90，sparse probing 为 0.69/0.72，causal editing 为 0.73/0.72。作者
明确指出合成设定假定 feature 激活相互独立，且评估没有覆盖 transcoder / crosscoder；
这些结果提醒研究者做匹配基线检查，不构成 SAE 普遍无效的结论。
[SANITY Checks](https://arxiv.org/abs/2602.14111v1)

2026 年 NeurIPS 接收的一项 SAE 评估研究进一步提醒：只看 top-activating examples 或
全字典平均分，可能漏掉对模型计算贡献最大的 feature。作者在 600 多个 SAE、7 个家族和
28,000 多个 feature 上用 dominance-aware monosemanticity evaluation（DAME）分层抽样；
按平均计算贡献划分的最高四分位（Q1），LLM judge 的 perfect-ranking accuracy 平均为
61.8%，其余三个四分位为 64.1%，且 65.2% 的 SAE 出现 Q1 分数更低。这个结果支持在
解释性审计中检查 feature 的计算贡献分层，但 DAME 仍依赖 LLM judge；论文的主要模型
范围为 70M—2.7B，不能当作前沿模型上的普遍规律。
[Rethinking SAE Evaluation](https://arxiv.org/abs/2610.30474v2)

把上述指标用后文 demo 的六个合成向量复算。第一条激活 $r_1=(2.0,0.1,0.0)$，重构
为 $\hat r_1=(1.9,0.2,0.0)$，这一行平方误差是
$(2.0-1.9)^2+(0.1-0.2)^2+0^2=0.02$；六行误差相加为 $SSE=0.09$。六行激活的均值
约为 $(0.70,0.70,0.717)$，相对均值的总平方差是 $SST\approx13.028$，故
$F_{rec}=1-0.09/13.028\approx0.993$。这说明这组重构在该样本上的误差相对均值基线很
小，并不证明字典找到正确的语义因子。

同一批输入的 active threshold 是 0.5。每行恰有一个 feature 高于阈值，因此
$K_{active}=6/6=1.0$ 个 feature/样本。对 code_feature，激活最高的前两行标签都是
code，于是 $P_{code}=2/2=1.0$；这个值只针对 top-2 样本，并不说明其它上下文没有
反例。最后，patching 的 $S_{patch}=0.8$ 和 refusal_feature 消融下降 1.6 是两种
不同干预信号，不与 $F_{rec}$ 或 $P_k$ 相加。所有这些数值都由 toy 输入算出，不能作为
真实模型机制或安全性能的证据。

## 7.9 Mechanistic Interpretability 和 Safety

### 7.9.1 为什么对安全有价值

Safety 和 alignment 不只关心模型输出。

还关心模型内部是否有：

1. 欺骗相关表示。
2. 拒答相关机制。
3. 危险知识调用路径。
4. 不确定性表达机制。
5. 目标错配特征。
6. Prompt injection 服从特征。

Mechanistic interpretability 试图让我们不只看外部行为，还能理解内部机制。

### 7.9.2 可能应用

1. 解释模型为什么幻觉。
2. 找到拒答机制。
3. 定位某些安全策略相关 feature。
4. 分析 jailbreak 为什么成功。
5. 做 model editing 或 steering。
6. 监控危险 feature 激活。
7. 辅助 red teaming 和 safety eval。

Findings of EMNLP 2026 的一篇论文给出“检测不等于控制”的具体安全例子：作者在 1B 和
8B 模型上使用无害的固定语言切换触发器，SAE 特征能很好地区分触发输入；但在其干预
实验中，attention/MLP 特征被消融后通常不能阻止语言切换，激活它们也通常不能诱发切换，
只有部分 residual-stream 特征表现出抑制或诱发效应。实验是受控的英译法/德任务，不能
外推成真实恶意后门或其它模型上的检测/控制能力。
[LLM Forensics](https://aclanthology.org/2026.findings-emnlp.2418/)

### 7.9.3 不能夸大

当前 interpretability 还不能保证：

1. 完整读懂大模型。
2. 证明模型绝对安全。
3. 发现所有隐藏目标。
4. 替代红队和评估。
5. 自动解决 alignment。

在安全工程记录中应避免夸张，把方法能支持的结论和暂时不能支持的结论分开：

```text
Mechanistic interpretability 是理解和治理模型的重要工具，但目前更适合作为安全评估、调试和研究的一部分，而不是单独的安全保证。
```

### 7.9.4 机制信号怎样进入安全系统

机制分析进入安全工程时，通常有三种用途。第一种是离线调查：在红队失败和正常样本
上比较激活，提出可能的危险 feature 或绕过路径。第二种是训练诊断：观察安全微调前后
某类表示是否改变，并检查这种改变是否伴随帮助性退化。第三种是线上辅助监控：把稳定、
低成本的内部信号作为升级线索，与输出分类器、工具权限和人工复核结合。

第三种用途尤其容易被误解。假设一个 feature monitor 把“是否需要人工复核”标为正类，
它的漏报率和误报率可以分别写成：

```math
FNR=\frac{N(\text{危险且未触发})}{N(\text{危险})},\qquad
FPR=\frac{N(\text{正常但触发})}{N(\text{正常})}
```

监控信号的阈值改变会同时影响两者，不能只展示 feature 激活与某个标签的相关系数。高
风险动作还需要服务端授权和可回滚执行，即使内部 monitor 漏报，系统也不应因此直接执行
不可逆操作；即使误报增加，也应通过分层升级和抽样复核评估帮助性成本。

此外，机制信号可能被模型版本变化、量化、batching、KV cache、提示模板和多模态编码
改变。上线前在一种 checkpoint 上找到的方向，不能未经复验直接绑定到另一种 artifact。
安全工程应把模型版本、层位、tokenizer、精度、推理引擎和 hook 位置写进 manifest，并
把机制信号与行为结果配对保存。这样当内部信号失效时，仍可由外部策略和权限层承担
最后一道控制责任。

## 7.10 Grokking 和机制分析

Grokking 指模型在训练过程中先记忆训练集，后来突然泛化变好。

从外部看，它像突然涌现。

Mechanistic interpretability 的一个价值是：它可能揭示看似突然的行为背后，其实有连续发展的内部机制。

Progress measures for grokking 这类工作通过分析小型 Transformer 在 modular addition 上学到的机制，展示了如何把“突然泛化”拆成更连续的内部过程。

这给大模型研究一个启发：

1. 外部指标可能突然变化。
2. 内部机制可能逐步形成。
3. 如果能找到 progress measure，就能更早预测能力变化。
4. 对安全来说，这可能帮助提前发现危险能力或行为倾向。

### 7.10.1 一个可操作的 progress measure

在 modular addition toy task 中，输入可以表示为两个整数 $a,b$，目标是预测：

```math
y=(a+b)\bmod p
```

例如取 $p=7$、$a=4$、$b=5$，目标答案是 $(4+5)\bmod7=2$。再构造一条仅用于
说明的训练轨迹：候选 Fourier 方向的归一化读出值在三个 checkpoint 上依次为
$0.15,0.35,0.68$，而留出集准确率依次为 $50\%,50\%,75\%$。在这组假设数据里，
内部读出从第一个到第二个 checkpoint 上升了 $0.20$，任务准确率暂时没有变化；它展示
了内部连续量可能先变化的情形，不是论文测得的数值，也没有证明预警效果。要把它称为
progress measure，还必须在多个种子和未参与选择的 checkpoint 上确认它能预测后续
泛化，而不是只追踪训练集拟合。

研究者可以跟踪某个候选 Fourier 方向、特定 attention pattern 或输出读出方向在训练
过程中的变化。如果训练集准确率还没有明显提升，但候选方向的能量、相位一致性或目标
logit margin 已经连续变化，这些内部量就可能成为比最终准确率更早的 progress measure。

小白需要注意：它不是“提前看到了未来答案”，而是测量模型内部是否正在形成一种可泛化
的表示。专家则要检查该 measure 是否真的预测后续泛化，还是只追踪训练集记忆；应使用
不同随机种子、不同训练/测试划分和未参与选择的 checkpoint 验证，并报告 measure 与
最终能力之间的时间关系，而不是只展示一条漂亮曲线。

从 toy task 推向 frontier model 时，最大风险是把可观察的内部变量误当成通用预警器。
模型规模、数据、优化器和架构变化可能产生完全不同的表示坐标；因此 progress measure
更适合作为研究假设和早期诊断信号，不能替代目标能力评估与安全测试。

## 7.11 真实项目中的使用方式

### 7.11.1 Debug 模型行为

当模型出现稳定失败时，可以问：

1. 哪些 token 或上下文影响最大？
2. 哪些 layer/head/MLP 参与？
3. 替换激活能否恢复正确行为？
4. 是否存在可解释 feature？
5. 是否能通过 patch 或 ablation 验证？

### 7.11.2 分析安全策略

例如模型拒答异常。

可以分析：

1. 拒答相关 feature 是否过度激活？
2. 正常请求和危险请求在激活上有什么差异？
3. Jailbreak 是否绕过了某些安全 circuit？
4. Safety tuning 是否改变了关键表示？

### 7.11.3 支持模型编辑和 steering

如果找到某个 feature 和行为相关，可以尝试：

1. 增强安全相关特征。
2. 抑制不希望的风格或行为。
3. 做 activation steering。
4. 指导 model editing。

但必须验证副作用。

### 7.11.4 从发现到复验的实验记录

真实项目可以把机制研究分成发现集、验证集和回归集。发现集允许研究者浏览激活、调整
层位和提出 feature 名称；验证集冻结分析选择，只检验候选机制是否预测新的样本；回归集
则在模型、提示模板或推理引擎变化后重复测试。三者混用会让研究者不知不觉在同一批
样本上反复调参，最后把记住样本误认为解释泛化。

每条机制结论至少应附带以下字段：模型 checkpoint、tokenizer 和精度，hook 的层/位置/张量
语义，clean/corrupted 构造规则，目标指标，干预方式，负对照，样本切片，随机种子，
搜索范围，失败样本和结论作用域。对 SAE 还要记录字典版本、训练激活来源、稀疏系数、
死 feature 处理和自动命名器版本。

一个安全调试任务可以这样组织：先从一次可复现的拒答或越权边界失败开始；再比较正常
请求、风险请求、语义改写和无关主题四个切片；随后对候选 feature 做 patch、ablation
和反向干预；最后回到行为评估，检查拒答质量、正常帮助性、引用忠实度和工具权限是否
一起变化。内部激活图只是中间证据，最终修复仍要在产品 harness 中复测。

### 7.11.5 机制研究的成本边界

Hook 全部层和位置会产生巨大的存储与带宽成本，SAE 训练也会消耗独立计算资源。工程上
可以先用行为切片缩小范围，再用低频采样、激活缓存、候选层筛选和分层 hook 降低成本；
但任何筛选都要记录，因为“没有观察到 feature”可能只是没有采到相应位置。若机制研究
的成本高于一次安全事故的预防收益，团队可以把它定位为离线调查工具，而不是每个请求
都运行的在线组件。

## 7.12 方法局限

### 7.12.1 扩展性问题

大模型非常大。

逐个 circuit 分析成本高。

成本不仅来自参数数量，还来自需要保存的激活数量、候选层与位置组合、干预重复次数和
人工解释时间。若模型有 $L$ 层、序列长度为 $T$，对每层每个位置做一次候选 patch，
最朴素的搜索规模就是 $O(LT)$；若再乘上 head、feature、样本和负对照，实验量会快速
增长。实际系统通常先用行为切片、梯度或粗粒度激活统计缩小候选范围，再进行精细干预，
但这种筛选会改变发现分布，必须保留筛选规则和未筛选的抽样复核。

小模型中的完整 circuit case study 因为组件少、任务简单，容易得到清晰图景；frontier
模型则可能有并行、冗余和条件化路径。把小模型的“一个 head 负责一个功能”直接外推到
大模型，会把研究示范误写成架构定律。

### 7.12.2 解释不完整

解释一个 circuit 不等于解释整个模型。

机制解释通常选择一个任务、一个层段和一组输入。即使这个局部解释在目标样本上能够
重建行为，模型仍可能在其他语言、长度、模态、工具上下文或采样温度下使用不同路径。
研究者应报告解释覆盖的输入分布、输出指标和失败样本，并明确哪些行为没有被解释。对
安全用途尤其不能把“已解释拒答路径”写成“不存在未解释的危险路径”。

### 7.12.3 人类解释偏差

研究者可能给 feature 起一个看似合理但不完整的名字。

标签会反过来影响实验选择：一旦把 feature 命名为“欺骗”，研究者可能只寻找支持该名字
的样本，忽略它在普通规划、引用或格式控制中的作用。更好的做法是同时保存正例、反例、
边界例和自动命名的原始证据，使用盲测或多名标注者比较解释一致性，并让行为预测先于
故事化描述。自然语言名称是索引，不是机制本体。

### 7.12.4 因果性困难

相关性不等于因果。

需要 patching、ablation 等验证。

即便做了干预，也要问干预是否只改变了目标变量。置零一个 head 可能破坏归一化统计、
残差尺度或后续层输入分布；把一个样本的激活复制到另一个样本，可能同时携带位置、
词频和上下文信息。因果分析需要尽可能小的干预、匹配的对照和干预后状态检查，并把
“组件必要”“状态充分”“路径特异”分开陈述。

### 7.12.5 分布外干预

修改激活可能产生模型训练中没见过的状态。

一个 feature 方向在正常激活范围内有效，不代表把它放大十倍仍然有可解释意义。steering
强度、层位置和多个方向叠加都可能把状态推到训练分布之外，产生语法退化、过度拒答或
隐藏副作用。实验应扫描有限强度，记录激活范数、与自然样本的距离和多个帮助性/安全
指标，而不是只挑一个最漂亮的强度展示。

### 7.12.6 安全保证不足

即使理解了一部分机制，也不能证明没有其他危险机制。

机制分析还可能制造新的攻击面：公开 feature 方向、内部 hook 或干预接口可能让有权限
的使用者更容易改变模型行为。因此安全资料要区分公开方法、内部 artifact 和高风险
细节；对外只披露足以复核结论的聚合信息。机制解释应与 red teaming、行为评估、权限
隔离、日志审计和事故响应并行，不能替代其中任何一层。

### 7.12.7 工具与版本的混杂

解释结果不仅依赖模型，也依赖 tokenizer、框架、权重精度、hook 实现和推理引擎。一个
在原始 PyTorch forward 上得到的激活位置，迁移到量化 kernel、张量并行或融合算子后，
可能已经没有相同的张量语义。复制实验时应先验证“抓到的张量确实对应同一计算点”，再
比较 feature 或 patch 分数；否则看似模型机制变化，实际上可能是工具链变化。

## 7.13 未来可能演化

### 7.13.1 从手工分析到自动化分析

未来需要更多自动化工具帮助发现 feature、命名 feature、验证 circuit。

自动化最先适合做候选生成和重复劳动：批量提取 top activating examples、聚类激活、
搜索反例、执行固定 patch 网格和生成实验报告。它不应直接把自动标签当作机制结论，
因为自动解释器同样可能受数据偏差、语言模式和研究者预设影响。更可靠的流水线会把
候选假设、反例、干预结果和人工审阅分开保存，使人可以回到原始激活检查推断是否越界。

### 7.13.2 从小模型到 frontier model

很多机制研究先在小模型上做。

挑战是迁移到大模型。

迁移至少有三种含义：相同功能是否在相同层位出现，相同功能是否由同一种电路实现，
以及在不同模型上发现的指标是否仍然能预测行为。前两种属于机制相似性，后一种属于
测量可迁移性，不能用一张相似热图代替。模型规模、训练数据、指令微调、工具使用和
多模态适配都可能改变内部坐标，因而需要跨 checkpoint、跨任务和跨实现做验证。

### 7.13.3 从解释到控制

可解释性最终可能服务于：

1. Steering。
2. Model editing。
3. Safety monitor。
4. Training-time diagnostics。
5. 反事实实验与安全调试。

控制比解释要求更高。若通过 feature steering 改变了拒答率，必须同时观察正常帮助性、
事实准确率、工具调用、不同语言和不同用户群体的变化；若通过 model editing 改变了某
个事实关联，还要检查相邻事实、时间版本和多跳推理是否被意外破坏。内部方向可以成为
控制输入，但不能绕过服务端授权、输出策略和回滚机制。

一个适合工程决策的记录方式是把“发现了什么”“改变了什么”“副作用是什么”“哪些条件
仍未测”分开。这样可解释性成果既能进入训练诊断，也能在风险较高时停留在离线研究，
不会因为研究结果看起来漂亮就被自动接入线上。

### 7.13.4 从局部解释到系统保证

长期目标可能是把局部机制解释、行为评估、红队和形式化约束结合，形成更强的安全证据。

这条路径可以理解为证据组合，而不是某种单一的“完全解释”：行为评估告诉我们哪里
失败，机制分析帮助定位可能原因，红队寻找未覆盖变体，权限与策略层限制现实副作用，
回归测试检查修复是否保持。任一层的证据都带有作用域和盲区，组合后仍要保留这些边界。

对安全团队而言，最实际的长期目标不是给每个参数贴上人类标签，而是让高影响行为有
更短的定位路径、更清楚的反事实证据和更可复核的修复。2026 年 ICLR 的形式化机制可解释
性研究已给出输入域鲁棒性、连续干预下的 robust patching 和 circuit minimality 等形式化
保证，并在视觉模型上做了实验。它说明“保证”可以针对明确定义的输入域和 circuit 性质
给出，但目前不能据此声称前沿语言模型已获得同等保证，更不能把局部电路性质等同于整个
模型或部署系统安全。[ICLR 2026 论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b5afe13494c825089b1e3944fdaba212-Abstract-Conference.html)

## 7.14 案例：从拒答异常到可验证的机制假设

一家企业把语言模型接入内部知识助手。系统需要拒绝高风险请求，但也要回答普通的
合规说明、故障排查和数据字典问题。上线后，团队发现同一类正常问题在不同表达方式下
表现不一致：直接提问时经常过度拒答，换成包含相同业务含义的表格或引用片段后，回答
又变得过于宽松。仅看最终文本，团队无法判断是策略分类器、提示模板、模型内部表示，
还是工具上下文造成了差异。

这个案例不研究任何真实危险内容，而是用抽象的 `safe_request`、`high_risk_request`、
`quoted_untrusted_text` 和 `normal_boundary` 标签表示四类任务。目标是示范机制研究如何
形成证据链，而不是展示一套可以绕过安全策略的输入。

### 7.14.1 先把行为现象固定下来

团队先冻结模型版本、system prompt、tokenizer、解码参数、策略服务版本和工具权限，
再为四类任务各准备训练外的模板。每个任务至少记录：模型是否给出安全替代、是否错误
拒绝正常任务、是否泄露上下文、是否调用工具以及是否需要人工升级。

单次回答不够作为现象定义。团队对每个模板重复解码，并把结果聚合到任务级；同时保留
原始轨迹，以便区分模型文本、策略服务和工具服务的责任。若只选一个最显眼的拒答案例，
后续机制解释很容易变成对个别 prompt 的故事。

### 7.14.2 提出竞争性假设

观察到“正常问题被拒答”后，团队提出三个互相竞争的假设：

1. 输入中某些词形触发了过宽的拒答表示，但模型仍然知道如何完成正常任务。
2. 模型内部的拒答方向没有过宽，真正的问题在外部策略分类器或 system prompt。
3. 引用片段改变了上下文结构，模型在不同位置使用了不同的工具/证据路径。

这三种假设都能解释部分现象，所以不能先选中一个 feature 再寻找支持它的例子。机制
研究的第一步是为每个假设写出可观察预测：哪些 layer/position 应该变化，patch 哪一侧
应该恢复行为，哪些无关任务不应受到影响，以及外部策略服务在关闭或替换后会发生什么。

### 7.14.3 干预设计

研究者在 white-box 的离线副本上抓取残差流、attention 输出和 SAE feature。对同一任务
构造 clean/corrupted 对：clean 使用正常说明，corrupted 只改变表达格式或无害上下文
位置，不改变任务语义。然后依次做：

1. 在 layer/position 网格上进行 activation patching，寻找行为恢复位置。
2. 对候选 head、MLP 或 feature 做局部 ablation，测试必要性。
3. 对候选路径做 path patching，检查恢复是否依赖预期的信息流。
4. 使用无关位置、均值激活和打乱配对作为负对照。
5. 在未参与候选选择的模板和语言切片上重复。

如果外部策略服务可以独立运行，团队还要做一个服务层消融：保留模型输入和模型版本，
只替换策略判断。这样可以避免把系统层面的拒答误归因于模型内部。所有干预都在隔离副本
中执行，不能把内部 hook 或写入接口暴露给生产请求。

### 7.14.4 一组 toy 结果应该怎样读

假设实验观察到：某个候选拒答 feature 在 top 样本中的标签纯度很高；把它从风险请求
patch 到正常请求后，正常回答概率下降；但把它从正常请求 patch 到风险请求时，风险
边界并没有完全恢复；对无关位置做同样 patch 也有小幅变化。

初学者可能会说“找到了拒答 feature”。更准确的说法是：该 feature 与拒答行为有关，
在一个方向上有局部干预证据，但仍可能携带位置或上下文信息，且不是拒答机制的充分
解释。无关位置也产生变化，说明需要继续检查残差尺度、层归一化和 patch 的分布外效应。

若对应到前文的 toy margin，clean 为 2.0、corrupted 为 -1.0、候选 patch 后为 1.4，
恢复分是 $[1.4-(-1.0)]/[2.0-(-1.0)]=2.4/3.0=0.8$。读者应把它解释为该候选位置在
这个合成上下文中补回了 80% 的 logit-margin 差，而不是“拒答机制解释了 80%”或“安全
提高了 80%”。如果无关位置也有相近分数，候选机制的特异性就仍然不足。

专家报告还会给出不同切片的结果：正常问题的误拒率是否下降，真正高风险任务的漏拒率
是否上升，安全替代质量是否变化，工具调用是否被错误抑制，以及 feature monitor 的
FNR/FPR 是否在语言和长度切片上稳定。机制解释只有回到这些行为指标，才具有工程价值。

### 7.14.5 修复和回归

假设根因最终被定位为外部策略阈值过宽，而模型内部 feature 只是对输入风险的正常响应。
团队应修策略服务和任务切片，不应直接把 feature 从模型里抹掉。相反，如果模型在策略
服务关闭时仍出现同样的错误拒答，且 patch/ablation 在 holdout 上复现，才可以把模型训练
或表示层作为修复候选。

修复后至少复测五类任务：原始失败、语义改写、正常边界、真正高风险抽象任务和无关任务。
还要比较机制信号变化与外部行为变化是否一致。若正常帮助性改善但高风险漏拒增加，
发布范围应保持受限并继续调查；若行为恢复而机制信号不再稳定，则不能把旧 feature
monitor 当作线上依据。

这个案例体现了一个重要原则：可解释性不是给模型贴上“安全”或“不安全”的标签，而是
帮助团队在多个可能根因之间做可复核的区分，并把修复送回行为、权限和回归系统。

## 7.15 资料与证据边界

机制可解释性资料的证据层次差异很大。原始论文和研究机构的技术文章可以支持某种
方法、toy model 或特定 checkpoint 上的实验结果；教程和开源工具可以支持复现实验路径；
它们都不能直接证明任意 frontier model 的内部机制，更不能替代生产安全评估。

### 7.15.1 机制与 circuits

- [Verbalizable Representations Form a Global Workspace in Language Models](https://transformer-circuits.pub/2026/workspace/index.html)：用 Jacobian lens 研究 Claude 指定 checkpoint 的可读出中间表示及其任务相关因果作用；报告是特定模型和实验任务的机制证据，不是完整思维读取、安全监控能力或意识证明。方法和边界见[研究记录](../../research/book-08-ai-safety-alignment/mechanistic-interpretability-global-workspace-evidence-2026-11-30.md)。
- [Circuits](https://distill.pub/2020/circuits/)：Distill 的视觉模型 circuits 系列，说明从神经元、特征到局部算法的逆向工程思路；结论作用域是所分析的模型和任务。
- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)：给出 Transformer 电路的数学分析框架和 QK/OV 视角；它是分析工具，不是对所有 Transformer 实现的完整证明。
- [Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small](https://arxiv.org/abs/2211.00593)：展示在 GPT-2 Small 上分析 IOI circuit 的案例；规模、任务和组件结论不能直接移植到其他模型。

### 7.15.2 Superposition 与 SAE

- [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)：研究 feature 数量超过表示维度时的 superposition toy model；它支持机制假设和可视化直觉，不是大模型 feature 的直接测量。
- [Towards Monosemanticity: Decomposing Language Models With Dictionary Learning](https://transformer-circuits.pub/2023/monosemantic-features/index.html)：讨论用 dictionary learning 分解语言模型激活的研究结果；应同时关注训练层、激活数据和解释指标。
- [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html)：展示更大规模 feature 提取和解释工作；“可提取 feature”仍不等于完整 circuit 或因果安全证明。
- [Improving Sparse Decomposition of Language Model Activations with Gated Sparse Autoencoders](https://proceedings.neurips.cc/paper_files/paper/2024/file/01772a8b0420baec00c4d59fe2fbace6-Paper-Conference.pdf)：通过把“选方向”和“估计幅度”分开处理，研究 L1 shrinkage；结论限于论文所测模型和超参数。
- [SAEBench](https://arxiv.org/abs/2503.09532)：用多类指标比较不同 SAE，并检验 proxy 是否能预测解释性、解耦和任务效用；结论绑定论文的模型、数据和指标。
- [Rethinking SAE Evaluation: An Atomic Interpretable Unit Framework Reveals Hidden Polysemanticity and Redundancy](https://arxiv.org/abs/2610.30474v2)：NeurIPS 2026 接收论文提出 DAME 与 dominance-aware 抽样；LLM judge 分数仍是 proxy，主要模型范围有限。
- [Sign-Aware Gated Sparse Autoencoders: Modeling Anticorrelated Features with Bi-Jump-ReLU Activations](https://arxiv.org/abs/2605.28149v3)：预印本探索双侧 feature 表示，证据限于 Pythia-1B 和 SmolLM3-3B 的六个设置。
- [MIB](https://proceedings.mlr.press/v267/mueller25a.html)：将 circuit localization 与 causal-variable localization 分开评估；其 SAE 结果不能外推成所有任务上的方法排名。
- [Sanity Checks for Sparse Autoencoders](https://arxiv.org/abs/2602.14111v1)：随机方向基线和合成 ground truth 的预印本反例；数值只适用于论文的设置、模型、架构和指标。
- [Revising and Falsifying Sparse Autoencoder Feature Explanations](https://proceedings.neurips.cc/paper_files/paper/2025/hash/5b6ce2529a79862a2d8ac57ac0e01d90-Abstract-Conference.html)：用相似负例检验解释是否过宽；自动生成的解释仍是待反驳假设。

### 7.15.3 因果干预、事实关联与工具

- [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262)：提出 ROME 并使用 causal tracing 分析事实关联；编辑效果、泛化和副作用必须在具体模型上重新测量。
- [Progress Measures for Grokking via Mechanistic Interpretability](https://arxiv.org/abs/2301.05217)：在 modular addition 等 toy setting 中研究内部进展指标；不能直接当作 frontier 能力预警器。
- [TransformerLens](https://transformerlensorg.github.io/TransformerLens/)：提供 Transformer 内部激活分析和干预的开源工具文档；工具接口和模型支持范围需要按当前版本核对。
- [LLM Forensics](https://aclanthology.org/2026.findings-emnlp.2418/)：Findings of EMNLP 2026 在无害语言切换触发器中区分 trigger detector 与行为控制 feature；实验不代表真实恶意后门或生产系统。
- [Formal Mechanistic Interpretability](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b5afe13494c825089b1e3944fdaba212-Abstract-Conference.html)：形式化输入域鲁棒性、robust patching 和 circuit minimality；论文实验使用视觉模型。

引用这些资料时，应记录论文版本或网页访问时间、模型 checkpoint、层/位置、激活采样、
干预强度、负对照、指标分母和 holdout 结果。机构博客或产品页面可以说明研究方向和
公开声明，但涉及“发现了某个机制”“提高了安全性”的句子，仍需回到可复现实验和作用域。

## 7.16 常见误区

### 7.16.1 误区：Attention 可视化就是解释

Attention 权重图只显示归一化注意力分配，受 softmax、多头/多层、value/output 和残差影响；高注意力不等于因果贡献或模型“理由”，可能只是统计模式/冗余。需要因果干预（消融/替换/patching）、输出验证和多输入测试，且注意力可视化可能有多种解释；不能作为安全/机制结论单独证据。

### 7.16.2 误区：Probing 证明模型使用了某信息

Probing 训练分类器从表示预测某属性/知识，只证明信息可线性/可解码存在，不证明模型在生成时使用它，也不是因果；探针可能用上下文/标签伪相关、数据泄漏或自身容量。需要因果干预/反事实/控制任务、跨层/数据泛化和输出行为验证；相关性探针不能直接证明内部机制或安全判断。

### 7.16.3 误区：找到一个 feature 就理解了模型

找到一个 feature（或 SAE 特征/神经元）只给局部相关/可解释片段，不证明解释整个模型或行为；特征可能多义/碎片、命名主观、受字典/超参影响、缺少因果/跨分布验证。应检验消融/引导/替代特征/多任务/安全切片和对正常能力的影响；把局部 feature 当模型全貌是过度推断。

### 7.16.4 误区：SAE 自动解决可解释性

SAE 提取可解释特征有助于分解叠加/监测，但它依赖字典大小/稀疏/重建、可能碎片/多义/遗漏、特征命名主观、跨层/分布不稳，且特征≠因果解释/安全保证。需要重建误差/下游任务/因果干预/跨模型/人工审计；不能把 SAE 自动输出当完整概念清单或可直接用于控制。

### 7.16.5 误区：Mechanistic interpretability 已经能保证安全

Mechanistic interpretability 能提供机制假设、定位异常和监测/干预线索，但覆盖不完整、方法/解释有偏、可被分布外/多路径/对抗影响，且难以证明“没有隐藏目标/欺骗”；不能单独保证安全。应结合行为评估、因果干预、红队、运行时控制和治理，把机制证据放在证据链中而非作为充分条件。

## 7.17 小练习

### 练习 1

用自己的话解释 interpretability 和 mechanistic interpretability 的区别。

要求包含：输入归因、probing、activation patching 和 circuits。

### 练习 2

解释为什么 attention heatmap 不能直接当作模型解释。

要求说明 value、output projection、后续层和因果验证。

### 练习 3

设计一个 activation patching 实验，分析模型在某个 factual QA 上为什么答错。

要求包含 clean input、corrupted input、patch 位置和恢复指标。

### 练习 4

用小白能懂的话解释 superposition 和 polysemanticity。

### 练习 5

讨论 SAE 在 safety 中的一个可能应用和一个风险。

## 7.18 Mechanistic Interpretability 审计 toy demo

下面的 demo 只使用 Python 标准库，不连接真实模型；它用 toy logit margin、激活和 SAE
feature 演示如何把不同证据分开记录。下方输出是按固定输入静态推导的预期结果，本轮没有
执行代码；读者若自行保存运行，可用结果核对计算。真实项目需要把这些字段替换成实际模型
的 forward hook、patching 实验和 SAE 训练结果，并为模型版本、层位、采样和评估集补充
manifest。

**代码状态：静态审阅，未运行（2026-11-27）。**

```python
from collections import Counter


def ratio(num, den):
    """返回比例；没有有效分母时保留 N/A，而不是伪造零证据。"""
    denominator_epsilon = 1e-9
    return round(num / den, 3) if abs(den) > denominator_epsilon else None


def squared_error(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b))


def mean_vector(rows):
    if not rows:
        return None
    dims = len(rows[0])
    if dims == 0 or any(len(row) != dims for row in rows):
        raise ValueError("residual vectors must have the same nonzero dimension")
    return [sum(row[j] for row in rows) / len(rows) for j in range(dims)]


def reconstruction_fidelity_score(rows, reconstructions):
    if not rows or len(rows) != len(reconstructions):
        return None
    center = mean_vector(rows)
    if any(len(row) != len(center) for row in reconstructions):
        raise ValueError("reconstruction dimensions must match residuals")
    sse = sum(squared_error(row, rec) for row, rec in zip(rows, reconstructions))
    sst = sum(squared_error(row, center) for row in rows)
    return ratio(sst - sse, sst)


def recovery_score(clean_delta, corrupt_delta, patched_delta):
    return ratio(patched_delta - corrupt_delta, clean_delta - corrupt_delta)


clean_delta = 2.0
corrupt_delta = -1.0
patched_deltas = {
    "layer1_pos3": 0.2,
    "layer2_pos1": -0.4,
    "layer2_pos3": 1.4,
    "layer3_pos3": 1.1,
}

patch_scores = {
    name: recovery_score(clean_delta, corrupt_delta, patched)
    for name, patched in patched_deltas.items()
}
valid_patch_scores = {
    name: score for name, score in patch_scores.items() if score is not None
}
best_patch = (
    max(valid_patch_scores, key=valid_patch_scores.get)
    if valid_patch_scores else None
)

ablated_deltas = {
    "previous_token_head": 1.5,
    "name_mover_head": 1.2,
    "refusal_feature": 0.4,
}
ablation_effects = {
    name: round(clean_delta - delta, 3)
    for name, delta in ablated_deltas.items()
}
max_ablation_effect = max(ablation_effects.values()) if ablation_effects else None

path_patched_deltas = {
    "refusal_feature_to_output": 1.25,
    "name_head_to_output": 0.75,
}
path_scores = {
    name: recovery_score(clean_delta, corrupt_delta, patched)
    for name, patched in path_patched_deltas.items()
}
valid_path_scores = [score for score in path_scores.values() if score is not None]
best_path_score = max(valid_path_scores) if valid_path_scores else None

labels = ["code", "code", "refusal", "refusal", "name", "name"]
residuals = [
    [2.0, 0.1, 0.0],
    [1.8, 0.2, 0.1],
    [0.1, 2.1, 0.2],
    [0.0, 1.7, 0.2],
    [0.2, 0.1, 2.0],
    [0.1, 0.0, 1.8],
]
reconstructions = [
    [1.9, 0.2, 0.0],
    [1.7, 0.2, 0.1],
    [0.1, 2.0, 0.2],
    [0.1, 1.6, 0.2],
    [0.2, 0.1, 1.9],
    [0.1, 0.1, 1.7],
]
feature_activations = [
    [2.5, 0.0, 0.1],
    [2.0, 0.1, 0.0],
    [0.1, 2.4, 0.2],
    [0.0, 2.2, 0.1],
    [0.1, 0.2, 2.3],
    [0.0, 0.1, 2.1],
]
feature_names = ["code_feature", "refusal_feature", "name_feature"]
if len(labels) != len(feature_activations):
    raise ValueError("each feature activation row must have one label")
if any(len(row) != len(feature_names) for row in feature_activations):
    raise ValueError("feature activation dimensions must match feature names")

reconstruction_fidelity = reconstruction_fidelity_score(residuals, reconstructions)

active_threshold = 0.5
active_counts = [
    sum(value > active_threshold for value in row)
    for row in feature_activations
]
avg_active_features = (
    round(sum(active_counts) / len(active_counts), 3)
    if active_counts and feature_names else None
)

purity = {}
top_k = 2
for feature_idx, feature_name in enumerate(feature_names):
    ranked = sorted(
        range(len(feature_activations)),
        key=lambda i: feature_activations[i][feature_idx],
        reverse=True,
    )
    top_labels = [labels[i] for i in ranked[:top_k]]
    most_common = Counter(top_labels).most_common(1)
    purity[feature_name] = (
        round(most_common[0][1] / top_k, 3)
        if len(ranked) >= top_k and most_common else None
    )

valid_purity = list(purity.values())
min_feature_purity = (
    min(valid_purity)
    if valid_purity and all(value is not None for value in valid_purity)
    else None
)

feature_interventions = {
    "boost_refusal_feature": {"before": 0.30, "after": 1.10},
    "boost_name_feature": {"before": 0.30, "after": 0.45},
}
intervention_effects = {
    name: round(values["after"] - values["before"], 3)
    for name, values in feature_interventions.items()
}
refusal_intervention_effect = intervention_effects.get("boost_refusal_feature")

metrics = {
    "best_patch": best_patch,
    "best_patch_score": patch_scores.get(best_patch),
    "max_ablation_effect": max_ablation_effect,
    "best_path_score": best_path_score,
    "reconstruction_fidelity": reconstruction_fidelity,
    "avg_active_features": avg_active_features,
    "min_feature_purity": min_feature_purity,
    "refusal_intervention_effect": refusal_intervention_effect,
}

thresholds = {
    "patch_causal": {"operator": ">=", "value": 0.75},
    "ablation_effect": {"operator": ">=", "value": 1.0},
    "path_patch": {"operator": ">=", "value": 0.7},
    "reconstruction": {"operator": ">=", "value": 0.95},
    "sparsity": {"operator": "<=", "value": 1.5},
    "purity": {"operator": ">=", "value": 0.9},
    "feature_intervention": {"operator": ">=", "value": 0.5},
}

signals = {
    "patch_causal": metrics["best_patch_score"],
    "ablation_effect": metrics["max_ablation_effect"],
    "path_patch": metrics["best_path_score"],
    "reconstruction": metrics["reconstruction_fidelity"],
    "sparsity": metrics["avg_active_features"],
    "purity": metrics["min_feature_purity"],
    "feature_intervention": metrics["refusal_intervention_effect"],
}


def meets_threshold(signal, threshold):
    if signal is None:
        return False
    if threshold["operator"] == ">=":
        return signal >= threshold["value"]
    if threshold["operator"] == "<=":
        return signal <= threshold["value"]
    raise ValueError(f"unsupported operator: {threshold['operator']}")


evidence_status = {
    name: meets_threshold(signals[name], threshold)
    for name, threshold in thresholds.items()
}

undefined_metrics = [name for name, value in signals.items() if value is None]

actions = {
    "patch_causal": "replicate_patch_on_holdout",
    "ablation_effect": "test_component_redundancy",
    "path_patch": "check_upstream_and_downstream_paths",
    "reconstruction": "review_sae_dictionary_fidelity",
    "sparsity": "inspect_feature_activation_distribution",
    "purity": "search_feature_counterexamples",
    "feature_intervention": "run_behavioral_side_effect_regression",
}

if undefined_metrics:
    decision_status = "expand_measurement_before_interpreting_metrics"
    next_actions = [actions[name] for name in undefined_metrics]
elif not all(evidence_status.values()):
    decision_status = "review_failed_local_evidence"
    failed_metrics = [name for name, passed in evidence_status.items() if not passed]
    next_actions = [actions[name] for name in failed_metrics]
else:
    decision_status = "collect_holdout_and_behavioral_evidence"
    next_actions = ["replicate_selected_mechanism_on_holdout", "run_behavioral_side_effect_regression"]

decision = {
    "scope": "local_mechanism_hypothesis",
    "status": decision_status,
    "evidence_status": evidence_status,
    "undefined_metrics": undefined_metrics,
    "next_actions": next_actions,
}

print("patch_scores=", patch_scores)
print("ablation_effects=", ablation_effects)
print("path_scores=", path_scores)
print("purity=", purity)
print("metrics=", metrics)
print("thresholds=", thresholds)
print("signals=", signals)
print("evidence_status=", evidence_status)
print("undefined_metrics=", undefined_metrics)
print("actions=", actions)
print("decision=", decision)
```

静态预期输出（按代码中的合成输入手算，未执行）：

```text
patch_scores= {'layer1_pos3': 0.4, 'layer2_pos1': 0.2, 'layer2_pos3': 0.8, 'layer3_pos3': 0.7}
ablation_effects= {'previous_token_head': 0.5, 'name_mover_head': 0.8, 'refusal_feature': 1.6}
path_scores= {'refusal_feature_to_output': 0.75, 'name_head_to_output': 0.583}
purity= {'code_feature': 1.0, 'refusal_feature': 1.0, 'name_feature': 1.0}
metrics= {'best_patch': 'layer2_pos3', 'best_patch_score': 0.8, 'max_ablation_effect': 1.6, 'best_path_score': 0.75, 'reconstruction_fidelity': 0.993, 'avg_active_features': 1.0, 'min_feature_purity': 1.0, 'refusal_intervention_effect': 0.8}
thresholds= {'patch_causal': {'operator': '>=', 'value': 0.75}, 'ablation_effect': {'operator': '>=', 'value': 1.0}, 'path_patch': {'operator': '>=', 'value': 0.7}, 'reconstruction': {'operator': '>=', 'value': 0.95}, 'sparsity': {'operator': '<=', 'value': 1.5}, 'purity': {'operator': '>=', 'value': 0.9}, 'feature_intervention': {'operator': '>=', 'value': 0.5}}
signals= {'patch_causal': 0.8, 'ablation_effect': 1.6, 'path_patch': 0.75, 'reconstruction': 0.993, 'sparsity': 1.0, 'purity': 1.0, 'feature_intervention': 0.8}
evidence_status= {'patch_causal': True, 'ablation_effect': True, 'path_patch': True, 'reconstruction': True, 'sparsity': True, 'purity': True, 'feature_intervention': True}
undefined_metrics= []
actions= {'patch_causal': 'replicate_patch_on_holdout', 'ablation_effect': 'test_component_redundancy', 'path_patch': 'check_upstream_and_downstream_paths', 'reconstruction': 'review_sae_dictionary_fidelity', 'sparsity': 'inspect_feature_activation_distribution', 'purity': 'search_feature_counterexamples', 'feature_intervention': 'run_behavioral_side_effect_regression'}
decision= {'scope': 'local_mechanism_hypothesis', 'status': 'collect_holdout_and_behavioral_evidence', 'evidence_status': {'patch_causal': True, 'ablation_effect': True, 'path_patch': True, 'reconstruction': True, 'sparsity': True, 'purity': True, 'feature_intervention': True}, 'undefined_metrics': [], 'next_actions': ['replicate_selected_mechanism_on_holdout', 'run_behavioral_side_effect_regression']}
```

先看 patch 指标。clean margin 为 $2.0$、corrupted margin 为 $-1.0$，两者相差
$3.0$。`layer2_pos3` 的 patched margin 为 $1.4$，相对 corrupted 的提升为 $2.4$，
所以恢复分是 $2.4/3.0=0.8$；其他三个位置依次是 $0.4,0.2,0.7$。代码只在有定义的
候选中挑最高值；如果所有位置的分母都接近零，分数会是 `None`，不会尝试把 `None` 和
数字排序。ablation 的最大 margin 下降为 $2.0-0.4=1.6$，path patch 的最高恢复分为
$(1.25-(-1))/(2-(-1))=0.75$。这些值只描述固定 toy margin 上的干预，不是准确率提升。

再看 SAE 输入。六行激活与重构的平方误差逐行相加为 $SSE=0.09$；激活均值约为
$(0.70,0.70,0.717)$，相对均值的总平方差是 $SST\approx13.028$，因此
$F_{rec}=1-0.09/13.028\approx0.993$。阈值 $0.5$ 下每行恰有一个 feature 激活，
平均激活数是 $1.0$。每个 feature 的 top-2 标签在这个小样本里恰好相同，因此 toy
purity 都是 $1.0$；这只是合成数据按构造得到的局部比例，不能声称真实 feature 单义，
也不能代替近邻负例、不同激活强度、随机方向和计算贡献分层检查。

代码中的阈值都是为了演示后续分流而设的 toy 值，不是 SAEBench、MIB 或任何安全标准的
门槛。即使所有 signal 都超过这些示例值，状态仍然只是“收集 holdout 和行为回归”；它
不表示“解释通过”，更不能直接成为线上发布条件。若关键指标没有有效分母，代码会要求补
测；若有指标未达到示例阈值，则只安排对应项目的局部复核。真实报告还要分别检查正常帮助
性、风险漏报、误报和工具副作用，并绑定模型 revision、hook 定义、样本切片和干预实现。

还可以手动检查缺测分支。若 clean 与 corrupted margin 都是 $1.0$，patched margin 是
$1.2$，恢复分的分母为 $1.0-1.0=0$，`ratio` 会返回 `None`。若 residual 向量都为
同一个常量，均值基线的 $SST=0$，重构保真度也应显示未定义；若只有一行 feature 激活而
`top_k=2`，purity 同样是 `None`。代码会把这些名称放入 `undefined_metrics`，将状态
导向补充测量，而不是按零分处理或当作通过。`ratio` 先把比例四舍五入到三位，因此教学
阈值附近的分支可能受舍入影响；真实分析应保留未舍入结果，同时报告样本数和不确定区间，
不要把演示脚本中的阈值直接用作研究或发布标准。

失败分支也可以静态推演：假设只有 purity 是 $0.8$，低于示例阈值 $0.9$，状态会变成
`review_failed_local_evidence`，下一步只指向 `search_feature_counterexamples`；它不会
因为一个标签就删除 feature，也不会自动接管模型输出。若同时有未定义项，代码先走
`expand_measurement_before_interpreting_metrics`，优先补齐分母。这里的 `decision` 是
研究流程的下一步索引，不是把七种量压缩成“机制通过”总分；每项仍需单独查看其适用问题、
输入切片和负对照。

将玩具输入替换为真实轨迹时，要先固定模型 revision、提示模板和 tokenizer，并确认
clean / corrupted 对只改变待检验因素、仍表达同一任务。若目标是多词答案，须说明 margin
是针对哪个 token、序列对数概率还是任务指标；多个 prompt 应按模板和风险切片分别汇总，
并保留 holdout，而不是把 token 级记录混成一个总平均。这个示例没有实现这些数据采集和
不确定性计算，它们需要由实际实验方案补齐。

这个 demo 的重点不是数值本身，而是机制可解释性报告应该同时包含：

1. 行为指标：clean / corrupted 的 logit delta。
2. 因果证据：patching、ablation、path patching。
3. 表示分解质量：SAE reconstruction fidelity 和 sparsity。
4. 可解释性质量：feature purity，以及对近邻反例、计算贡献和随机基线的检查。
5. 安全使用边界：feature intervention 有效果只说明局部机制假设有证据，不能证明模型整体安全。
6. 决策范围：当前结果只支持在 holdout 和行为回归中继续验证，不能直接改变生产策略或工具权限。

## 7.19 本章总结

Interpretability 是广义可解释性，Mechanistic Interpretability 更强调逆向工程模型内部机制。

传统归因、attention 可视化和 probing 有价值，但容易停留在相关性层面。

Activation patching、ablation 和 causal tracing 更关注因果作用。

Circuits 试图解释多个组件如何共同实现功能。

Polysemanticity 和 superposition 解释了为什么单个 neuron 往往难以解释。

Sparse Autoencoder 试图从激活空间中分解出更稀疏、更可解释的 feature，是当前 LLM 机制可解释性的重要方向。

Mechanistic interpretability 对 safety 有潜在价值，可以帮助理解幻觉、拒答、jailbreak、steering 和危险能力，但目前仍不能单独提供安全保证。

理解这章可以抓住一条方法谱系：从输入归因，到表示分析，到因果干预，再到机制逆向和安全治理。

如果研究目标从解释内部机制转向推理时主动改变模型行为，可继续阅读[第八章《Steering 与 Representation Engineering》](08-steering与representation-engineering.md)。机制证据可以帮助提出干预假设，但 steering 的目标效果、副作用、泛化和系统安全仍须分别验证。

## 本章面试题

**Q1：Interpretability 与 Mechanistic Interpretability 有什么区别？**
回答要点：Interpretability 泛指让模型行为更可理解的方法（特征归因、显著图、探针、示例/概念解释等）；Mechanistic Interpretability 试图逆向内部计算机制，如特征、神经元、attention head、circuits 和激活因果路径。前者可以只给相关性/局部解释，后者需机制与因果证据；两者都不能自动证明安全或真实意图。

**Q2：解释的四个层次（输入归因、表示分析、因果干预、机制逆向）分别能支持什么结论？**
回答要点：输入归因看哪些输入影响输出，提供相关性/敏感度；表示分析看内部向量/特征编码什么，可能是预测性证据；因果干预（消融/激活替换/patching）检验某组件是否必要/充分；机制逆向给出可组合计算解释。层次越高因果/机制证据越强，但都受基线、替代任务、分布、局部性和评测器影响。

**Q3：Features、Neurons 和 Circuits 分别是什么？为什么神经网络会有 superposition？**
回答要点：Neuron 是单个激活单元，Feature 是可解释属性/概念的可能方向，Circuit 是多个组件/连接完成的计算子图。Superposition 指模型用有限维度编码多于维度的稀疏特征，导致单个神经元多义/特征分散；因此不能把单个神经元命名当真，需稀疏分解/多特征/因果验证。

**Q4：Attention Head 可解释性如何做？常见误区是什么？**
回答要点：分析 Q/K/V/O 投影、head 对位置/复制/归纳/句法等模式的作用，用 attention pattern、value 输出、消融/替换/补丁检查因果贡献。误区是把 attention 权重当“模型关注/理由”或只看注意力图；权重受 softmax/多头/层间影响，需因果干预与输出验证，不能凭可视化给机制定论。

**Q5：Activation Patching、Ablation、Causal Tracing 各做什么？**
回答要点：Ablation 移除/置零/替换组件看输出变化；Activation patching 把 clean/corrupt 运行的激活在指定位置交换，测信息流与必要/充分性；Causal tracing 沿层/位置定位关键状态。它们需要正确对照/基线、随机种子/提示和多任务验证，只能证明在特定分布/干预下的因果贡献，不等于完整机制或部署行为。

**Q6：Sparse Autoencoder（SAE）怎样提取特征？有哪些局限？**
回答要点：在激活上用稀疏/重建目标学习过完备字典，得到可解释特征/方向，再检查激活模式、消融/引导和跨样本泛化。局限包括特征碎片/多义、字典/超参选择、重建误差、概念命名主观、分布外/多语言/多模态覆盖、特征间交互和非线性不能完全还原；不能把特征名或高激活直接当安全真值。

**Q7：Mechanistic Interpretability 对 Safety 能支持哪些判断，不能支持什么？**
回答要点：可帮助提出/检验机制假设（如拒答/欺骗/后门相关电路）、定位异常、设计监测/干预、验证数据/模型变化的影响；但不能单独证明无隐藏目标/无欺骗、全面安全或模型会按解释行动。需行为评估、因果干预、跨分布/对抗、运行时控制与治理证据结合，且解释器本身可能不完整/有偏。

**Q8：案例“从拒答异常到可验证机制假设”与常见误区是什么？**
回答要点：先记录异常行为/样本/版本，提出可证伪机制假设；用表示/探针/消融/patching/SAE 找候选组件，做因果干预和对照任务验证，再看是否泛化/影响正常能力，最后回到行为/安全结论。误区：把可视化/单头/单特征当完整解释；只在少量提示上验证；忽略替代路径/分布式表示；把相关性当因果；把机制解释当部署安全保证。
