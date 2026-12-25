# 第 5 章：从概率到模型行为：ML 与 LLM 的基础

大模型的许多现象，最后都可以追溯到几类基础问题：模型在表示什么概率，训练目标究竟奖励了什么，优化器如何改变参数，架构把什么信息放在一起，数据和 tokenizer 如何改变学习难度，以及评估是否真的测到了想测的能力。

这些问题在面试中常常以一句很短的话出现：“交叉熵是什么？”“为什么 attention 要除以平方根？”“大模型参数这么多，为什么不会完全过拟合？”如果只背定义，回答会在追问第一层就断掉；如果只背论文，又容易把一个特定实验的结论说成普遍规律。本章把它们重新放回一条连续的因果链：

~~~text
字符串
    -> tokenizer
    -> token 序列
    -> 条件概率
    -> Transformer 表示
    -> next-token loss
    -> 优化器更新
    -> 泛化、记忆和生成行为
    -> SFT 与偏好学习改变行为
~~~

初学者可以先把每一节理解成一个问题的完整答案：它解决什么问题，公式每个符号是什么意思，代码或例子如何体现它，什么时候会失效。专家则应继续问：这个结论依赖什么数据分布、tokenizer、优化预算和评估协议，观察到的变化能否归因于它，是否有更便宜或更可靠的替代方案。

第 4 章已经讨论如何把这些概念写成可靠的张量程序，本章重点是理解程序背后的数学和建模假设。第 6 章将进一步讨论数据管道、并行训练、故障恢复和成本，本章不会把那些系统实现压缩成清单。

## 5.1 先建立一张可解释的基础地图

### 5.1.1 六个主题其实是一个系统

概率回答“模型试图描述什么”；优化回答“参数怎样朝目标移动”；泛化回答“训练数据上的规律能否迁移到未见样本”；Transformer 回答“上下文怎样被表示和混合”；训练目标回答“预训练和后训练分别要求模型做什么”；tokenizer 回答“原始文本怎样被切成模型实际看到的单位”。

它们不能互相替代。例如，知道交叉熵的公式，不代表知道 labels 应该如何 shift；知道 Transformer 的结构，不代表知道右侧 padding 时为何不能无条件取最后一列 logits；知道 perplexity 下降，不代表知道两个不同 tokenizer 下的数值是否可比。

### 5.1.2 同一概念要经过三个层次

理解一个基础概念至少要经过三层。

第一层是直觉：它解决了什么问题。如果没有这一层，公式会变成符号记忆。

第二层是机制：它如何计算，输入和输出是什么，公式中的每个变量如何对应到模型。没有这一层，概念无法落到代码。

第三层是边界：它依赖什么假设，什么现象不能由它单独解释，如何设计实验区分可能原因。没有这一层，容易把相关性说成因果性。

例如，“交叉熵越低越好”只在同一个 tokenizer、同一套标签、同一个 reduction 和相近的数据分布下才有有限意义。它不能单独证明事实性、帮助性或安全性提升。

### 5.1.3 一张基础概念账本

| 概念 | 它描述的对象 | 不能直接推出的结论 |
| --- | --- | --- |
| token NLL | 真实目标 token 的平均负对数概率 | 任务成功、事实正确或用户满意 |
| perplexity | 在特定 tokenization 下的指数化平均 NLL | 跨 tokenizer 的绝对能力排序 |
| validation loss | 对保留分布的拟合程度 | 线上长尾和安全行为 |
| benchmark 分数 | 一个评估协议下的任务结果 | 所有场景的泛化 |
| attention 权重 | 某次前向中的加权系数 | 该 head 的完整语义解释 |
| 参数规模 | 模型可训练参数的数量 | 活跃计算、质量或成本一定更高 |
| tokenizer 压缩率 | 文本被表示成 token 的长度关系 | 对所有语言和任务公平 |

这张账本的用途不是限制表达，而是提醒读者把指标放回测量对象。面试中的基础问题，往往正是在考察这种边界意识。

## 5.2 概率链式法则：语言模型到底在建模什么

### 5.2.1 从一个序列开始

将文本经过 tokenizer 后得到长度为 $T$ 的 token 序列。先看一条只含三个 token 的教学序列：

| 预测步 | 已有上下文 | 要预测的 token | 模型给出的条件概率 |
| --- | --- | --- | ---: |
| 1 | 无先前 token | 我 | 0.5 |
| 2 | 我 | 喜欢 | 0.8 |
| 3 | 我、喜欢 | 模型 | 0.25 |

模型给这三个位置的条件概率相乘，整条序列的概率就是 $0.5×0.8×0.25=0.1$。这里的三个数是构造出来的条件概率，用来展示“整句概率怎样从每一步拼起来”，不是某个模型的测量结果。

记 `x_{1:T}` 为从第 1 个到第 T 个 token，`x_{<t}` 为位置 t 之前的 token，`theta` 为模型参数。概率链式法则把联合概率拆成每个 token 在已有上下文下的条件概率：

~~~text
x_1, x_2, ..., x_T
~~~

自回归语言模型建模的是整个序列出现的概率。概率链式法则把联合概率分解为：

~~~math
P_\theta(x_{1:T})
=
\prod_{t=1}^{T}
P_\theta(x_t \mid x_{<t})
~~~

上面这个分解不是某个神奇的神经网络技巧，而是任意联合分布都成立的概率恒等式；语言模型选择从左到右，是为了让训练目标和生成过程使用同一个条件概率接口。

当模型给每个位置一个词表分布时，生成可以重复执行：

1. 读取当前上下文 x_{<t}；
2. 计算下一个 token 的分布；
3. 选择或采样 x_t；
4. 把 x_t 加入上下文，进入下一轮。

训练使用真实历史 token，称为 teacher forcing；推理使用模型自己刚刚生成的 token。两者的条件分布接口相同，但历史来源不同，这正是训练和生成之间产生差异的重要原因。

### 5.2.2 为什么只预测下一个 token 也能学习复杂能力

next-token prediction 的监督信号看起来很局部：每次只问“下一个 token 是什么”。然而一个正确的下一个 token 往往依赖很长的上下文。要预测代码中的闭合括号，需要保持结构；要预测代词，需要追踪指代；要预测一段证明或函数的后续，需要学习前文建立的约束。

因此，“模型只是在续写”并不等于“模型没有内部结构”。模型会学习哪些结构，取决于数据是否包含它们、模型容量是否足够、训练是否覆盖相关上下文，以及评估是否能区分机械记忆和新组合。

反过来，next-token 目标也没有直接要求模型验证事实、遵守安全规范或在不确定时拒答。只要某种续写在训练分布中具有较高概率，它就可能被模型偏好。这为后文讨论幻觉、SFT 和偏好学习埋下原因。

### 5.2.3 条件概率的三个边界

第一，概率是相对于 tokenizer 和上下文定义的。相同字符串换一个 tokenizer，序列长度和每个条件事件都会改变。

第二，模型的概率不是现实世界的真值概率。它是参数化模型对训练和推理分布的估计，受数据重复、来源偏差、模型校准和提示方式影响。

第三，高概率不代表高价值。一个流畅但错误的答案可能比一个谨慎的拒答更符合训练中的续写模式。需要事实检索、工具校验、外部评估或后训练目标来补足这些要求。

## 5.3 最大似然、NLL 与交叉熵

### 5.3.1 从最大化概率到最小化损失

给定包含 `N>0` 条训练序列的训练集 `D = {x^(1), ..., x^(N)}`，最大似然估计希望选择参数 theta，使观测到的完整训练序列概率最大。标准自回归目标会预测序列中定义好的目标 token；作为条件上下文的起始 token 不算预测目标，padding 也不参与目标函数。指令微调有时会把 prompt token 从 loss 中 mask 掉，只训练回答部分；这时优化的是所选位置上的条件目标，不能把它与整条序列的联合似然混称。

先看两个目标 token 的小例子：模型分别给真实 token 的条件概率 0.5 和 0.25，整段目标的概率是 $0.5×0.25=0.125$。若直接最大化这个乘积，样本变长后数值会越来越小；取负对数后则变成两项相加，便于优化，也让每个目标位置都能提供清楚的训练信号。

~~~math
\theta^\star
=
\arg\max_\theta
\sum_{n=1}^{N}
\log P_\theta(x^{(n)})
~~~

使用对数是因为概率连乘会非常小，而 log 可以把乘法变成加法，便于数值计算和梯度优化。将目标取负，并对样本数取平均，就得到按序列求和的负对数似然：

~~~math
\mathcal{L}_{\mathrm{NLL}}
=
-
\frac{1}{N}
\sum_{n=1}^{N}
\log P_\theta(x^{(n)})
~~~

展开序列概率后，负对数似然会变成逐个目标位置的负对数概率之和。记 `M` 为当前目标中的有效位置集合；它排除 padding、被 mask 的 prompt token 和其他无效位置。若 `M` 覆盖完整序列的预测位置，逐 token 求和就等于完整序列 NLL；若只保留回答位置，它表示回答条件目标。下面的 token-level loss 把所有有效位置放在同一个分母中：

~~~math
\mathcal{L}_{\mathrm{token}}
=
-
\frac{1}{|M|}
\sum_{(n,t)\in M}
\log P_\theta
\left(
x_t^{(n)} \mid x_{<t}^{(n)}
\right)
~~~

`M` 已在上文定义为有效目标位置集合，因此 padding、被忽略的 prompt token 或其他无效位置不进入分母。这个 token-level 公式要求 `|M|>0`；若评估批次没有任何有效目标，应报告“无有效 token”，不能把平均 loss 伪装成 0。对同一组有效目标位置，按序列求和再除以 `N` 与全局 token mean 的分子相同、分母不同，只相差固定比例；若把数据项单独作为目标，它们有相同的最优点，但数值和梯度尺度不同。与正则项联合优化时，归一化会改变数据项相对正则项的权重；优化器和学习率调度也可能改变训练轨迹。若两种 reduction 使用了不同的目标位置，它们优化的目标本身就不同。若希望每条序列而非每个 token 权重相同，则先在每条序列内部按有效 token 求均值，再对非空序列平均。下面假设 N 条样本都含至少一个有效目标：

~~~math
\mathcal{L}_{\mathrm{seq}}
=
\frac{1}{N}
\sum_{n=1}^{N}
\left[
-\frac{1}{|M_n|}
\sum_{t:(n,t)\in M_n}
\log P_\theta(x_t^{(n)}\mid x_{<t}^{(n)})
\right]
~~~

这里 M_n 是第 n 条序列的有效目标位置；没有有效目标的序列应跳过或按任务定义处理，不能除以零。



例如有两条样本，分别含 2 和 8 个有效目标 token，每条样本内部的平均 loss 分别为 1 和 3。全局 token mean 是 (2×1+8×3)/(2+8)=2.6；sequence mean 是 (1+3)/2=2。若按每条序列的 NLL 总和再除以 N，则结果为 (2×1+8×3)/2=13，它与全局 token mean 只有固定比例差异，不等于 sequence mean。这里的输入是为解释归一化而构造的；报告 loss 时必须说明 reduction 和有效目标集合。

### 5.3.2 one-hot 交叉熵为什么等于 NLL

对于一个词表大小为 $V$ 的分类问题，真实标签分布 $p$ 是 one-hot，模型分布记作 $q_\theta$。例如词表只有 A、B、C，真实标签是 B，模型给出的 B 概率是 0.7。one-hot 标签只在 B 上取 1，所以这一步的交叉熵就是 $-\log(0.7)$，也就是模型对真实类别的 NLL。把这个例子推广到整个词表，交叉熵写成：

~~~math
H(p,q_\theta)
=
-
\sum_{i=1}^{V}
p_i\log q_{\theta,i}
~~~

如果真实类别是 y，p_y=1、其余 p_i=0，于是：

~~~math
H(p,q_\theta)
=
-\log q_{\theta,y}
~~~

这正是该位置的 NLL。对所有有效 token 求平均，就得到常见的 causal LM loss。PyTorch 2.15 的 `cross_entropy` 接收未归一化 logits 与类别索引或概率目标；索引目标可以通过 `ignore_index` 排除无效位置，`reduction` 和 `label_smoothing` 会改变具体归约或目标分布。它内部实现稳定的 log-softmax 与 NLL 计算，不是一个与概率训练完全不同的目标。[PyTorch 2.15 `cross_entropy` 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.cross_entropy.html)

### 5.3.3 为什么不用 accuracy 直接训练

accuracy 只关心最大概率类别是否正确。模型给正确答案 0.51 和 0.99，accuracy 都记作 1；模型给错误答案 0.99，则它是一个高度自信的错误，但 accuracy 只记作 0。accuracy 也不能直接提供适合梯度下降的平滑信号。

交叉熵则会连续地奖励正确类别概率上升，并对自信地错施加更大的惩罚。它适合训练，但不代表它是完整的质量指标。生成任务还需要格式、事实性、帮助性、安全性、长度和成本等其他评估。

### 5.3.4 label smoothing 会改变解释

如果真实分布不再是严格 one-hot，而是把一小部分概率质量分给其他类别，交叉熵不再只等于 -log q_y。这可以减轻模型对单一标签的过度自信，但也会改变 loss 的绝对值和梯度。比较使用与未使用 label smoothing 的实验时，不能把 loss 下降直接解释为模型能力提升。

同样，padding mask、assistant-only loss、按 token 还是按序列平均，都会改变 loss 的测量对象。任何报告中的 loss 都应同时说明 tokenizer、有效 token 定义和 reduction。

### 5.3.5 一个数值例子：同一组预测如何产生 NLL、交叉熵和 PPL

把抽象符号落到数字上。设词表为 `{A, B, C, D}`，一条样本有三个有效目标位置。模型在三个位置给出的概率如下，粗体表示真实目标 token：

| 位置 | A | B | C | D | 真实目标 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | **0.50** | 0.20 | 0.20 | 0.10 | A |
| 2 | 0.10 | 0.25 | **0.25** | 0.40 | C |
| 3 | 0.25 | **0.125** | 0.50 | 0.125 | B |

每一行的交叉熵，在 one-hot 标签下就是该行真实目标概率的负对数。使用自然对数时，三个位置的 NLL 近似为：

~~~math
\ell_1=-\log(0.50)\approx0.6931,
\qquad
\ell_2=-\log(0.25)\approx1.3863,
\qquad
\ell_3=-\log(0.125)\approx2.0794
~~~

平均 token loss 是：

~~~math
\mathcal{L}_{\mathrm{token}}
=
\frac{\ell_1+\ell_2+\ell_3}{3}
\approx1.3863
~~~

于是 perplexity 为：

~~~math
\mathrm{PPL}
=
\exp(1.3863)
\approx4.000
~~~

这里的 4 不是说词表只有四个 token，也不是说模型真的每一步都在四个候选之间均匀选择。它只是这三个真实目标概率的平均负对数所对应的指数化结果。第三个位置的真实概率最低，因此它对平均 loss 的贡献最大；把正确 token 的概率从 0.125 提高到 0.25，会让该位置的 NLL 减少 `log 2`，但不会让其他位置的错误同时消失。

这个例子也能说明 mask 为什么属于指标定义的一部分。若另有一个 padding 位置，它的 label 不应加入 `M`。假设错误实现把它当作第四个有效位置，并且模型在该位置给 PAD 的概率只有 0.01，那么平均 loss 会变成：

~~~math
\mathcal{L}_{\mathrm{wrong}}
=
\frac{0.6931+1.3863+2.0794-\log(0.01)}{4}
\approx2.1910
~~~

这个数变大并不表示模型突然变差，而是评估者把本来不属于任务的目标混进了分母。反过来，如果两个实验使用不同的有效 token 集合，即使都报告“平均交叉熵”，它们也不是同一个测量对象。

数值例子不替代定义，却能暴露两个常见混淆：NLL 看真实类别的概率，PPL 是平均 NLL 的指数化。下一节会用一组相同的分布继续检查 KL 的方向。实际训练中还要核对 reduction、label smoothing、temperature 和 probability/log-probability 的接口约定。

## 5.4 熵、交叉熵与 KL：方向决定行为

### 5.4.1 三个量的定义

先用两种可能结果做对照。真实或教师分布 $p=(0.75,0.25)$，模型分布 $q=(0.50,0.50)$。按自然对数计算，$p$ 自己的熵约为 0.5623，模型分布对 $p$ 的交叉熵约为 0.6931，所以 $D_{\mathrm{KL}}(p\Vert q)$ 约为 0.1308。交换方向后约为 0.1438，数值已经不同。这个例子先提醒我们：算 KL 时必须说清楚谁是参照分布、谁是被比较的分布；下面再给三个量的通用定义。

对同一个离散支持集上的分布 `p` 和 `q`，并采用 `0 log 0 = 0` 的约定，熵、交叉熵以及 KL 散度分别为：

~~~math
H(p)
=
-
\sum_x p(x)\log p(x)
~~~

~~~math
H(p,q)
=
-
\sum_x p(x)\log q(x)
~~~

~~~math
D_{\mathrm{KL}}(p\Vert q)
=
\sum_x p(x)
\log\frac{p(x)}{q(x)}
~~~

它们满足：

~~~math
H(p,q)
=
H(p)
+
D_{\mathrm{KL}}(p\Vert q)
~~~

当 `p` 固定时，`H(p)` 是常数，所以最小化交叉熵等价于最小化 `D_KL(p || q)`。若存在 `p(x)>0` 但 `q(x)=0`，交叉熵和该方向的 KL 在理想数学定义下为无穷大；实际浮点实现需要使用稳定的 log 概率和明确的平滑策略。KL 不是对称距离，也不满足一般距离的所有性质；写成哪个方向，不是排版选择。

### 5.4.2 两个方向的直觉

D_KL(p || q) 使用 p 的样本区域来惩罚 q 没有覆盖真实分布的地方。在监督学习里，p 常常是标签分布，因此它要求模型给真实类别足够概率。

D_KL(q || p) 则从 q 自己采样的区域出发，惩罚模型把概率放到 p 不支持的地方。在简化的多峰分布近似中，这两种方向常呈现“覆盖多个模式”与“集中到某些模式”的差异；这是特定优化设定下的直觉，不是对所有网络、数据和训练过程的保证。不能脱离优化方向讨论“KL 更好”。

### 5.4.3 KL 在大模型中的三个用途

在知识蒸馏中，教师分布可以提供比 one-hot 标签更丰富的软目标；学生模型通常要在温度和 KL 方向明确的前提下逼近教师。

在偏好优化或 RLHF 中，reference model 常用于约束 policy 不要偏离原始能力分布过远。KL 惩罚的权重越大，策略越保守；权重越小，策略可能更充分地追逐 reward，也更容易出现偏移和 reward hacking。

在分布比较中，KL 可以描述两个离散分布的差异，但对长尾、零概率和估计误差敏感。真实系统中常需平滑、截断或改用其他距离，并报告估计方法。

### 5.4.4 稳定实现和输入约定

PyTorch 2.15 的 `F.kl_div(input, target)` 约定 `input` 是 log-probability；默认 `log_target=False` 时，`target` 是 probability，只有设为 `True` 时才传入 log-probability。默认 `reduction="mean"` 会除以输出元素总数，并不等于数学定义下的 KL；`"batchmean"` 是先求和再除以张量第一个维度的大小。若输入是 `[batch, time, vocab]` 的语言模型张量，`batchmean` 仍不是按有效 token 平均，需先沿词表维求和，再用有效 token mask 归一化。把普通 probability 误传给 `input`，数值上可能不报错，却会得到错误目标。[PyTorch 2.15 `kl_div` 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.kl_div.html)

## 5.5 Perplexity：一个有条件的语言模型指标

### 5.5.1 从平均 NLL 得到 perplexity

在 §5.3.5 的三个目标 token 例子中，平均 NLL 约为 1.3863。把它取指数，得到 $\exp(1.3863)\approx4$。所以 PPL 是“平均 NLL 取指数”的摘要；一般形式如下：

如果存在至少一个有效目标 token，且平均 token NLL 使用自然对数，perplexity 定义为：

~~~math
\mathrm{PPL}
=
\exp\left(
\mathcal{L}_{\mathrm{token}}
\right)
~~~

当平均 NLL 为 log 2，PPL 为 2；它可以被直观理解为模型在每一步面对的“等效选择数”。这个直觉只在固定词表、固定 tokenizer 和同一评估协议下有效。

若没有有效目标 token，PPL 未定义，不能把它写成 1 或 0。PPL 也不是在说模型真的只会在 V 个 token 中均匀选择。真实分布通常高度不均匀，PPL 是交叉熵的指数化摘要，而不是一个直接可观察的候选数。

### 5.5.2 为什么跨 tokenizer 比较会失真

一个 tokenizer 可能把同一段中文切成较多 token，另一个 tokenizer 可能把常见词或代码片段合并成较少 token。每个 token 的预测事件不同，平均 NLL 的分母也不同。即使两个模型对字符级内容的预测能力相近，PPL 也可能因为分词方式不同而差异很大。

要比较不同 tokenizer，至少要报告：

1. tokenizer 和词表版本；
2. 评估文本完全相同；
3. 是否按 token、字符、字节或词重新归一化；
4. special token、截断和 padding 规则；
5. 评估集是否存在训练污染。

### 5.5.3 低 PPL 不等于好助手

PPL 测量的是对真实文本 token 的概率，不直接测：

- 回答是否遵循用户意图；
- 引用是否支持结论；
- 数学结果是否正确；
- 工具调用是否安全；
- 不确定时是否诚实拒答；
- 长上下文中是否找到关键证据。

后训练可能让模型更适合对话，却改变通用文本分布上的 PPL。正确做法不是把 PPL 和所有任务混成一个总分，而是明确它在评估矩阵中负责哪一格。

## 5.6 优化：参数为什么会朝某个方向移动

### 5.6.1 梯度下降的局部近似

先看一个只含单个参数的例子：$L(w)=(w-3)^2$，当前 $w=1$，所以 loss 是 4，梯度是 -4。学习率取 0.1 时，沿梯度反方向走一步，$w$ 变为 1.4，loss 降到 2.56。这个小例子展示了更新方向的作用；它只说明在这个局部位置和步长下结果变好，不代表每种步长、每个网络都保证如此。

梯度下降把这个动作写成通用更新式：

~~~math
\theta_{k+1}
=
\theta_k
-
\eta
\nabla_\theta\mathcal{L}(\theta_k)
~~~

为什么取负号？设 loss 是参数 theta 的函数 `L(theta)`，令 `Delta` 表示一次参数扰动。在参数附近做一阶泰勒展开：

~~~math
\mathcal{L}(\theta+\Delta)
\approx
\mathcal{L}(\theta)
+
\nabla_\theta\mathcal{L}(\theta)^\mathsf{T}\Delta
~~~

令 $\eta>0$ 为学习率，并取 `Delta` 为负的学习率乘以当前梯度，一阶项就朝 loss 下降的方向移动。这解释了最基本的更新方向，但不保证每一步都让真实 loss 下降。学习率过大时，高阶项可能主导；batch 梯度只是总体数据梯度的估计；非凸网络还有平坦区、鞍点和多个等价或近似等价解。

### 5.6.2 学习率不是越小越安全

学习率过大可能造成震荡、梯度爆炸或 loss spike；过小则会让训练在预算内没有走到有效区域。warmup 让初期更新从较小幅度开始，常用于大 batch、参数随机初始化和混合精度训练，但它不是所有发散问题的通用药物。

后期 decay 的作用是减小更新步长，使模型在已有较好区域内细化。cosine、linear、constant-with-warmup 等 schedule 的选择要和总步数、token 预算、继续训练还是从头训练的场景一起看。改变 schedule 后，不能只比较某一个 step 的 loss。

### 5.6.3 梯度、更新量和参数量要分开

一个参数的梯度很大，不一定意味着参数更新很大；Adam 会按一阶和二阶统计调整步长。一个模型参数量很大，也不等于每步有同样的有效更新；混合精度、稀疏激活、冻结参数和梯度累积都会改变资源和更新行为。

训练监控中常见的量包括：

- gradient norm：当前梯度整体大小；
- parameter norm：参数整体大小；
- update norm：本步参数变化大小；
- update-to-weight ratio：更新相对于参数的比例。

这些量联合起来，比只看 loss 更容易识别学习率异常、某层梯度消失或某个模块没有参与训练。

## 5.7 SGD、Adam 与 AdamW

### 5.7.1 SGD 的基线

设一个参数当前为 $\theta=1$，本步梯度 $g=2$，学习率 $\eta=0.1$。SGD 直接沿梯度反方向移动，更新后 $\theta=1-0.1×2=0.8$。实际模型中每个参数都有自己的梯度，但动作相同：按当前梯度乘学习率，再从参数中减去。

给定第 k 步的梯度 $g_k$，带学习率 $\eta$ 的 SGD 更新为：

~~~math
\theta_{k+1}
=
\theta_k-\eta g_k
~~~

mini-batch 让 g_k 成为一小批样本上的随机估计。batch 越小，估计噪声通常越大；这种噪声可能帮助探索，也可能增加训练波动。SGD 的简单性使它成为理解其他优化器的基线。

### 5.7.2 Adam 的自适应统计

先看 Adam 的第一步。若梯度是 `[2, -1]`，取 `beta_1=0.9`、`beta_2=0.999`，从零开始的两组移动统计分别是 `m_1=[0.2,-0.1]` 和 `v_1=[0.004,0.001]`。偏差修正后回到 `[2,-1]` 与 `[4,1]`；除以二阶统计的平方根后，归一化梯度约为 `[1,-1]`，参数更新会从参数中减去它。也就是说，Adam 平滑梯度方向，并按历史梯度尺度调整各参数的步幅。这个一阶算例忽略了极小的 epsilon，下面再写通用计算过程。

Adam 为第 `t\geq1` 步的梯度 `g_t` 维护一阶矩 m 和二阶矩 v；`0\leq\beta_1,\beta_2<1` 是两个衰减系数：

~~~math
m_t
=
\beta_1m_{t-1}
+
(1-\beta_1)g_t
~~~

~~~math
v_t
=
\beta_2v_{t-1}
+
(1-\beta_2)g_t^2
~~~

由于 m 和 v 从零开始，需要偏差修正。`epsilon` 是防止除零的数值稳定项：

~~~math
\widehat m_t=\frac{m_t}{1-\beta_1^t},
\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t}
~~~

当 `epsilon>0` 时，参数更新近似为：

~~~math
\theta_{t+1}
=
\theta_t
-
\eta
\frac{\widehat m_t}
{\sqrt{\widehat v_t}+\epsilon}
~~~

Adam 的直觉是：梯度长期方向由 m 平滑，梯度尺度由 v 调整。[Adam 原论文](https://arxiv.org/abs/1412.6980)给出该一阶矩与二阶矩方法。它不等于自动找到最优学习率；beta、epsilon、weight decay、schedule 和有效 batch 仍然需要实验。

### 5.7.3 AdamW 为什么要解耦 weight decay

如果把 L2 正则直接加到梯度中，Adam 的自适应缩放会同时作用于正则项，使不同参数的实际衰减受到梯度统计影响。先看单参数的一步更新：设 `theta_0=1`、`g_1=2`、`beta_1=0.9`、`beta_2=0.999`、`eta=0.1`、`epsilon=10^{-8}`。于是 `m_1=0.2`、`v_1=0.004`，偏差修正后 `mhat_1=2`、`vhat_1=4`，Adam 的梯度更新约为 `0.1×2/2=0.1`，参数先降至约 `0.9`。若再用 `lambda=0.01` 做 AdamW 解耦衰减，衰减因子是 `1-0.1×0.01=0.999`，最终参数约为 `0.999-0.1=0.899`。这说明 weight decay 从当前参数值额外扣掉一小部分，不是把它混进 Adam 的梯度统计里。这个单步算例忽略极小的 epsilon，不代表训练配方。

令 `lambda` 为 weight decay 系数，AdamW 将衰减作为单独的参数操作；这一解耦的提出与分析见 [AdamW 原论文](https://arxiv.org/abs/1711.05101)。通用更新式为：

~~~math
\theta_{t+1}
=
(1-\eta\lambda)\theta_t
-
\eta
\frac{\widehat m_t}
{\sqrt{\widehat v_t}+\epsilon}
~~~

这个公式是教学化写法，具体实现还会处理参数组、学习率 schedule、混合精度和 fused optimizer。



有些训练配方会把 bias、LayerNorm/RMSNorm 的 scale 等参数从 weight decay 参数组中排除；这不是 AdamW 数学定义强制的规则。具体哪些参数参与衰减取决于训练配方，应检查实际的参数分组配置。

## 5.8 Batch size、梯度累积和噪声

### 5.8.1 三种 batch size

训练中至少要区分：

- micro-batch：一次设备前向和反向实际处理的样本数；
- data-parallel batch：一次数据并行同步前每个副本处理的样本数；
- global batch：一次 optimizer 更新实际聚合的样本数或 token 数。

例如一次前向实际处理 2 条样本，数据并行有 4 个副本，每次更新前做 8 轮梯度累积；在样本等长、没有丢弃的简单场景中，一次更新聚合 $2×4×8=64$ 条样本。真实 LLM 训练通常还要数有效 token，因为序列长度不同，64 条样本不等于固定 token 数。

在 `B_micro>0`、`N_data>0`、`K_accum>0` 且简单的等长、无丢弃场景下：

~~~math
B_{\mathrm{global}}
=
B_{\mathrm{micro}}
\times
N_{\mathrm{data}}
\times
K_{\mathrm{accum}}
~~~

变长语言模型更应该以有效 token 数而不是样本数定义 global batch，否则一条长序列和一条短序列的贡献不同。

### 5.8.2 梯度累积近似而非无条件等价

当模型没有 batch-dependent 层、随机性能够正确控制、loss reduction 与全局 token 权重一致时，梯度累积可以近似大 batch 的梯度。实际中仍有几类差异：

1. 每个 micro-batch 的 padding 比例不同；
2. dropout 每次前向使用不同随机掩码；
3. 混合精度的舍入发生在不同归约路径；
4. 梯度裁剪可能按 micro-step 或 accumulation cycle 执行；
5. optimizer 和 scheduler 只在 global step 更新。

因此“梯度累积等于大 batch”必须附带条件。尤其在 token-level loss 中，简单地平均每个 micro-batch loss，可能让短 batch 与长 batch 的权重不正确。



例如，第一个 micro-batch 有 2 个有效 token，平均 loss 为 1；第二个有 8 个有效 token，平均 loss 为 3。直接平均两个均值会得到 `(1+3)/2=2`，而按有效 token 聚合应为 `(2×1+8×3)/(2+8)=2.6`。后者才等于把 10 个 token 放在一起求平均；分布式训练还要把每个 worker 的有效 token 数纳入同一分母。

### 5.8.3 batch 增大后的收益会饱和

更大的 batch 通常减少每个样本梯度估计的随机噪声，但吞吐、显存、通信和泛化之间存在折衷。可以用梯度噪声尺度作为一种分析工具，但它不是一个跨模型、跨任务的固定常数。工程上应结合 step time、tokens/sec、validation loss 和单位能力成本测量临界区。

扩大 batch 时同步改变学习率，也不能只依据线性缩放规则。优化器状态、warmup token 数、数据顺序、序列长度和训练总 token 都可能使线性规则失效。

## 5.9 泛化、记忆与过拟合

### 5.9.1 训练误差和泛化误差

训练集上的低 loss 说明模型提高了对训练分布的拟合；泛化关心的是从同一目标分布中抽取、但训练时没有见过的样本。若训练分布与真实使用分布不同，validation loss 也只能提供有限证据。

过拟合的表现不只是一条 validation loss 曲线：

- 固定 benchmark 提升，但新来源样本不提升；
- 训练样本或罕见字符串能够逐字复现；
- 训练格式被学得很牢，任务内容却没有改善；
- 某个安全集合上拒答率变好，但正常请求的误拒明显上升。

小规模 SFT 或 DPO 特别容易在风格、模板和偏好数据上过拟合。预训练规模大并不让后训练自动免疫过拟合。

### 5.9.2 大模型为何既能记忆又能泛化

记忆和泛化不是互斥标签。重复样本、罕见序列、代码和个人信息更容易留下可复现痕迹；抽象规律、常见语法和组合模式则可能被迁移到新样本。模型还可能在同一任务中对熟悉片段依赖记忆、对新组合使用泛化。

判断二者需要设计对照：

1. 去重前后比较训练和 held-out 结果；
2. 对同一知识做词面改写、实体替换和结构变换；
3. 测试罕见字符串的逐字复现与语义保持；
4. 检查 benchmark 是否和训练数据或近邻网页重叠；
5. 在不同来源、时间和语言切片上报告结果。

“模型理解了”或“模型只是记住了”都不是只凭一条生成样例就能成立的结论。

### 5.9.3 Bias-variance 在大模型中的用法

先看一个固定输入，真实规律的值是 10。用三个独立训练样本集训练出的模型分别预测 8、9、10；它们的平均预测是 9，因此这组模型存在大小为 1 的系统偏差，预测围绕平均值的方差约为 $2/3$。如果标签本身还含有独立噪声，单靠换训练集也无法消除那部分误差。这个小算例把三类来源分开，下面的分解式把它们推广到平方误差的期望。

教学上，固定输入 x 时的平方误差可以拆成偏差、方差和不可约噪声。令 `\hat f_D(x)` 是在训练集 D 上得到的预测，真实标签为 `y=f(x)+epsilon`；假设 `epsilon` 的条件均值为 0、方差为 `sigma_epsilon^2`，并且噪声与训练集抽样独立；再令 `D'` 表示独立重复抽取的训练集，则：

~~~math
\mathbb{E}_{D,y}
\left[
\left(y-\hat f_D(x)\right)^2
\right]
=
\underbrace{
\left(
\mathbb{E}_D[\hat f_D(x)]-f(x)
\right)^2
}_{\text{bias}^2}
+
\underbrace{
\mathbb{E}_D
\left[
\left(
\hat f_D(x)-\mathbb{E}_{D'}[\hat f_{D'}(x)]
\right)^2
\right]
}_{\text{variance}}
+
\underbrace{\sigma_\epsilon^2}_{\text{noise}}
~~~

这个分解帮助建立直觉，但深度网络的非线性、分布外任务和优化路径使它不能直接给出每个 LLM 的精确数值归因。`epsilon` 的方差记为 `sigma_epsilon^2`。

在实践中，可以把它转化为实验问题：增加模型容量是否改善训练和 held-out；增加数据是否减少不同切片之间的波动；改变 seed 是否显著改变结果；加入正则化、早停或数据多样性是否减少敏感性。每个结论都需要相应的对照，而不是套一句“模型大所以方差小”。

## 5.10 Transformer：把上下文变成可计算的表示

### 5.10.1 从 RNN 和 CNN 的限制出发

RNN 逐步更新状态，天然保留顺序，但训练时存在串行依赖，长距离信息需要经过许多步传播。CNN 通过局部卷积并行处理，短距离模式高效，但扩大感受野往往需要更多层或更大的卷积范围。

Self-attention 让每个 query 直接和一组 key 比较，再从 value 中取信息。任意两个位置之间可以用一次 attention 交互，训练时不同位置可以并行计算。代价是标准 attention 的 score 矩阵随序列长度平方增长。

这不是说 Transformer 在所有场景都绝对优于 RNN 或状态空间模型。它是在长距离交互、并行训练、硬件矩阵乘法和可扩展优化之间取得了一个强折衷；这段历史比较对应 Transformer 原论文报告的模型设计与机器翻译实验，不能据此宣称它在所有任务上都更优。[Transformer 原论文](https://arxiv.org/abs/1706.03762)

### 5.10.2 Q、K、V 的三个角色

query 可以理解为当前位置提出的检索条件，key 是每个位置可被匹配的索引，value 是匹配后真正被聚合的内容。这个类比有助于理解，但不能把 attention 当成一个保证正确的数据库检索器：权重是模型内部计算的连续数值，可能关注错误位置，也可能把多个证据混合。

先手算一个 query 如何读取两个位置。令 `q=[1,0]`，两个 key 为 `k_1=[1,0]`、`k_2=[0,1]`，对应的 value 为 `v_1=[1,0]`、`v_2=[0,2]`。query 与两个 key 的点积分别是 1 和 0；除以 `sqrt(2)` 后是 `[0.707,0]`；softmax 得到约 `[0.670,0.330]`。最后按这两个权重混合 value，输出约为 `[0.670,0.660]`。如果 mask 把第二个 key 屏蔽，权重就变为 `[1,0]`，输出为 `[1,0]`。这次执行先展示了 attention 在做什么：为可见位置分配权重，再把它们携带的 value 混合起来。

真实模型会先把每个位置的 hidden 表示 `X` 投影成 query、key 和 value：

~~~math
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
~~~

把刚才的逐步操作同时应用到多个 query，就得到 scaled dot-product attention：

~~~math
\mathrm{Attn}(Q,K,V)
=
\mathrm{softmax}
\left(
\frac{QK^\mathsf{T}}{\sqrt d}+A
\right)V
~~~

Q 的形状通常为 $[B,H,T,d]$，K/V 的长度可为 $S$，score 的形状是 $[B,H,T,S]$。$A$ 可以是加性 bias 或由布尔 mask 转换来的屏蔽项。softmax 沿 key 轴 $S$ 归一化，因为每个 query 要在可访问的 key 集合上分配权重。

这种缩放点积结构来自 [Transformer 原论文](https://arxiv.org/abs/1706.03762)；上面的数值输入只用于手算机制，不代表任何模型的实际权重。

### 5.10.3 为什么除以 sqrt(d)

先看缩放想解决什么问题。假设有两个 key，一个原始分数为 1，另一个为 0，softmax 后第一个权重约为 0.731；若维度增大让分数变成 4 和 0，权重会变成约 0.982，注意力几乎只押在一个位置。把这组分数除以 $\sqrt{4}=2$ 后，权重约为 0.881，仍然偏向高分 key，但没有那么尖。这个数字例子用的是构造分数，只说明 softmax 对尺度敏感。

为什么点积会随维度变大？假设 $q_i$ 和 $k_i$ 的分量独立、均值为 0、方差为 1，则点积：

~~~math
q^\mathsf{T}k
=
\sum_{i=1}^{d}q_i k_i
~~~

其方差随 $d$ 近似增长。$d$ 越大，未经缩放的 score 绝对值通常越大，softmax 更容易集中到单个位置，梯度变得不平衡。除以 $\sqrt{d}$ 让 score 的尺度大致回到稳定范围。

这是基于初始化和独立性假设的尺度解释，不是对训练后所有 hidden 的严格统计定理。实际 score 还受归一化、RoPE、低精度、权重尺度和 mask 影响。

### 5.10.4 causal mask 与 padding mask

因果 mask 控制信息流的时间方向：位置 t 不能读取大于 t 的 key。padding mask 控制 batch 对齐产生的无效位置：有效 query 不能把 padding 当成真实上下文。它们可以合并为一个广播到 score 的 mask，但来源、语义和测试方式不同。

如果不加 causal mask，训练时位置 t 可能直接看到真实的 x_{t+1}，loss 变得异常低；推理时却没有真实未来 token，训练和推理条件不一致。若只缺 padding mask，模型会把填充符号当作上下文，短序列的表示和 loss 可能被污染。

## 5.11 Multi-Head、GQA 和 MQA：表达能力与推理成本

### 5.11.1 多头的作用不是给每个 head 编一个故事

Multi-Head Attention 将 D 维表示分成 H 个 head，每个 head 使用 d = D/H 的子空间计算关系，再把结果合并。不同 head 可以学习不同的交互模式，但“某个 head 必然负责语法、另一个必然负责指代”只是待验证的解释，不是架构定义。

更多 head 会改变 head_dim、投影布局、内存访问和并行粒度。head 数应与模型配置、硬件对齐和训练结果共同决定，而不是只因为“头越多越细”就增加。

### 5.11.2 GQA/MQA 为什么能节省 decode 资源

在 decode 阶段，历史 K/V 会被每个新 token 重复读取。标准 MHA 为每个 query head 保存一组 K/V；GQA 让一组 query head 共享 K/V，MQA 让所有 query head 共享 K/V。先估一个缓存：32 层、每条序列 4096 个 token、8 个 K/V head、每个 head 宽 128、batch 为 1、每个 BF16 元素占 2 字节时，K 和 V 合计约占 512 MiB。若其他条件不变，把 K/V head 从 8 降到 4，这部分容量约减半；这个计算只看缓存张量，不代表端到端延迟也减半。

将刚才的计算写成通用估算，若每个元素占 $b$ 字节，KV cache 的字节数近似为：

~~~math
M_{\mathrm{KV}}
\approx
2 \cdot L \cdot B \cdot T \cdot H_{\mathrm{kv}} \cdot d \cdot b
~~~

其中 $L$ 是层数、$B$ 是同时缓存的序列数、$T$ 是缓存长度、$H_{\mathrm{kv}}$ 是每层 K/V head 数、$d$ 是每个 head 的宽度、$b$ 是每个元素的字节数。公式只数 K 和 V 两份张量；它不含对齐、临时缓冲和分配器元数据。$H_{\mathrm{kv}}$ 减少会直接降低 cache 容量和带宽压力，但共享 K/V 也改变了模型的表示自由度。质量、吞吐和显存需要在同一个 checkpoint 或可比实验中一起观察。原始 GQA 研究提出了介于 MHA 与 MQA 之间的 K/V head 数，并在其 uptraining 实验中报告了质量与速度折衷；这不是所有 checkpoint 和 kernel 的性能保证。[GQA 原论文 v3](https://arxiv.org/abs/2305.13245v3)



这说明“参数量”和“推理成本”不是一个轴。GQA 不一定显著减少所有投影参数，却可能显著减少 decode 的 cache 读写；MoE 的 active parameters 也不等于 cache head 数。

## 5.12 位置编码：顺序信息如何进入注意力

### 5.12.1 没有位置时，attention 接近置换等变

在不使用位置相关参数或因果 mask 的纯 self-attention 中，交换输入 token 的顺序会同步交换输出位置，这种性质称为置换等变；它没有为顺序提供语义。decoder 的 causal mask 本身也注入了部分顺序约束，但不能替代完整的位置表示。因此“狗咬人”和“人咬狗”仍可能缺少足够的顺序区分。

绝对位置 embedding 直接为位置提供向量；相对位置方法把距离或方向加入 token 间的分数；RoPE 旋转 q/k；ALiBi 直接给不同距离添加线性 bias。它们都是位置归纳偏置，但外推、cache 和实现方式不同。RoPE 的相对角度机制见 RoFormer 原论文；ALiBi 以距离线性惩罚注意力分数，其长度外推结果来自特定训练长度、模型和 WikiText-103 实验，不能推广为普遍保证。[RoFormer](https://arxiv.org/abs/2104.09864)；[ALiBi 原论文 v2](https://arxiv.org/abs/2108.12409v2)

### 5.12.2 RoPE 的相对位置直觉

RoPE 在二维子空间中对 q 和 k 按位置旋转。先看一次具体变化：未旋转时令 `q=k=[1,0]`，两者点积是 1；把 q 放在位置 0、k 放在位置 1，并设这一对维度的角度差为 `π/2`，旋转后分别是 `[1,0]` 和 `[0,1]`，点积变成 0。位置差因此影响了两者的匹配分数。真实 RoPE 会把多对维度分配给不同频率，这个单频例子只演示相对角度如何进入内积。

对位置 $i$ 的角度 $\theta_i$，二维旋转矩阵为：

~~~math
R(\theta_i)
=
\begin{bmatrix}
\cos\theta_i&-\sin\theta_i\\
\sin\theta_i&\cos\theta_i
\end{bmatrix}
~~~

旋转后的 $q_i$ 和 $k_j$ 的内积包含 $\theta_i-\theta_j$，因此相对距离可以进入注意力分数。具体实现还要约定维度配对方式、频率 base、`position_ids` 的 dtype 和 cache 中历史位置的处理。机制定义见 [RoFormer 原论文](https://arxiv.org/abs/2104.09864)。

RoPE 能否外推到更长序列，不能只看一个配置字段。训练长度、频率缩放、checkpoint 训练约定、attention kernel、长文数据和评估任务共同决定有效能力。接口能够接受更长索引，只证明程序路径可用，不证明模型在长上下文中仍能检索和推理。

### 5.12.3 Pre-Norm 和 Post-Norm 的差异

残差连接把子层输出加回输入。读计算顺序时，可以先记两条路径：Pre-Norm 是“先归一化，再过子层，最后加回原输入”；Post-Norm 是“先过子层，再与原输入相加，最后归一化”。两种结构的区别是归一化放在残差分支之前还是之后。

对应的计算式为：

~~~math
x_{l+1}
=
x_l+
F_l(\mathrm{Norm}(x_l))
~~~

Post-Norm 则把归一化放在残差相加之后：

~~~math
x_{l+1}
=
\mathrm{Norm}
\left(
x_l+F_l(x_l)
\right)
~~~

Xiong 等人分析了初始化时两种布局的梯度行为：他们的理论显示，在其设定下 Post-Norm 靠近输出层的梯度较大，而 Pre-Norm 梯度更平稳；论文实验也显示，若移除 warmup，Pre-Norm 在所测任务中可以达到与基线相近的结果。[LayerNorm 架构分析](https://arxiv.org/abs/2002.04745)这支持“Pre-Norm 在一些深层训练配方中更易优化”，不证明它在所有模型和任务上都优于 Post-Norm。

## 5.13 LayerNorm、RMSNorm 与 MLP

### 5.13.1 归一化解决的是尺度问题

先用 `x=[1,3]` 手算两种方式。令 `gamma=[1,1]`、`beta=[0,0]`，暂令 `epsilon=0` 方便计算。LayerNorm 先减去均值 2，再除以标准差 1，得到 `[-1,1]`；RMSNorm 用均方根 `sqrt((1²+3²)/2)=sqrt5≈2.236` 缩放，得到 `[0.447,1.342]`。所以 LayerNorm 把这两个数的均值移到 0，RMSNorm 保留了原来的正向，只控制整体尺度。

对最后一维 hidden 向量 $x$，LayerNorm 先计算均值和方差：

~~~math
\mu=\frac{1}{D}\sum_{i=1}^{D}x_i,
\qquad
\sigma^2=\frac{1}{D}\sum_{i=1}^{D}(x_i-\mu)^2
~~~

归一化后再使用可学习的 gamma 和 beta：

~~~math
\mathrm{LN}(x)
=
\gamma\odot
\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
+
\beta
~~~

RMSNorm 只计算均方根：

~~~math
\mathrm{RMSNorm}(x)
=
\gamma\odot
\frac{x}{\sqrt{\frac{1}{D}\sum_{i=1}^{D}x_i^2+\epsilon}}
~~~

LayerNorm 移除均值并缩放方差，RMSNorm 保留均值方向但控制整体 RMS。真实实现会使用正 epsilon 和可学习缩放；epsilon、归一化轴、参数 dtype 和归一化所在位置都可能影响结果。RMSNorm 的动机与实验收益应限定在其论文所测模型和任务，不能保证所有配置都更快。[RMSNorm 原论文](https://arxiv.org/abs/1910.07467)

### 5.13.2 MLP 负责逐位置的非线性变换

Attention 在 token 之间搬运信息，MLP 对每个位置独立地做非线性特征变换。一个简单的两层 MLP 是：

~~~math
\mathrm{MLP}(x)
=
W_2\phi(W_1x+b_1)+b_2
~~~

它不直接混合不同 token，但可以把 attention 聚合来的表示投影到更高维的中间空间，再压回 hidden 维。MLP 往往占据 Transformer 的大量参数，因此不能把它当作 attention 旁边的“小附件”。

### 5.13.3 SwiGLU 的门控路径

先把输入暂时当作标量 `x=1`，省略偏置并令两条投影权重都为 1，输出投影权重也为 1。门控支路给出 `SiLU(1)≈0.731`，另一条支路给出 1；相乘后约为 0.731。若普通 MLP 只有一条线性支路，它不会经过这道由输入控制的门。这个简化例子只说明“门控支路调制另一支路”，真实模型使用向量和矩阵投影。

SwiGLU 的通用结构是：

~~~math
\mathrm{SwiGLU}(x)
=
W_{\mathrm{down}}
\left[
\mathrm{SiLU}(W_{\mathrm{gate}}x)
\odot
(W_{\mathrm{up}}x)
\right]
~~~

一条支路产生门控，另一条支路产生被调制的值。门控结构增加了表达能力和参数/计算取舍；中间维度应由具体模型配置决定，不能一律写成 hidden size 的四倍。

## 5.14 三类 Transformer 架构

### 5.14.1 Encoder-only

Encoder-only 模型通常允许一个位置同时看左右上下文，适合表示学习、分类、序列标注和检索。BERT 的 masked language modeling 训练目标随机遮盖部分 token，让模型利用双向上下文恢复它们；这是该论文提出的预训练设置，不代表所有 encoder-only 模型都采用同一目标。[BERT 原论文](https://arxiv.org/abs/1810.04805)

它并非不能生成任何文本，而是其预训练目标和输出接口不是天然的左到右生成。把 BERT 和 GPT 的差异简化成“一个理解、一个生成”也不够准确；更准确的说法是，训练目标、attention 可见性和使用方式不同。

### 5.14.2 Decoder-only

Decoder-only 模型使用 causal mask 和 next-token prediction。给定上下文，模型不断预测后续 token，因此对话、代码补全和开放式生成都可以共享一个接口。GPT 系列的早期工作展示了无监督预训练表示如何迁移到语言理解任务，后续 decoder-only 模型在规模、数据和训练配方上继续扩展；原论文的实验范围不能代表今天所有 decoder-only 训练配方。[GPT 原论文](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)

它的代价是每个 query 在训练中受 causal 可见性限制，推理时需要处理逐 token decode、KV cache 和停止条件。

### 5.14.3 Encoder-decoder

Encoder-decoder 把输入序列先编码成表示，decoder 再通过 cross-attention 条件生成输出，适合翻译、摘要和许多输入到输出任务。T5 将多种 NLP 任务统一为 text-to-text 形式，展示了这种接口的灵活性；它的结果绑定论文中的模型、任务和训练设置。[T5 原论文](https://arxiv.org/abs/1910.10683)

三类架构没有脱离任务和预算的绝对排名。选择时要看输入输出关系、是否需要双向表示、生成长度、部署路径、checkpoint 生态和数据目标。

## 5.15 Tokenization：模型实际看到的不是字符

### 5.15.1 三种粒度的取舍

Word-level tokenization 词表直观，但词表会很大，未登录词和形态变化处理困难。Character-level 词表很小，几乎没有未知词，但序列变长，长距离建模和计算成本更高。Subword 方法试图在词表大小和序列长度之间取得折衷。

BPE 从较小的符号单元开始，反复合并训练语料中高频的相邻符号；WordPiece 使用相似的子词思想但目标和训练细节不同；SentencePiece 可以直接从原始句子训练子词模型，而不要求先按空格切成词；其论文以英日机器翻译验证了这一接口。[SentencePiece 原论文](https://arxiv.org/abs/1808.06226) WordPiece 的子词方案在 GNMT 论文中用于稀有词处理，具体训练规则与 BPE 不应合并成一个算法名。[GNMT 原论文](https://arxiv.org/abs/1609.08144)

这些名称不能互换成“都是分词”。词表训练规则、特殊 token、空格处理、Unicode 规范化和编码边界都会影响最终 token 序列。

### 5.15.2 tokenizer 的 token 密度

先拿两段长度相同的输入比较：A 有 64 字节、切成 32 个 token；B 也有 64 字节、切成 48 个 token。A 每字节需要 0.5 个 token，B 每字节需要 0.75 个。若上下文窗口有 1,024 个 token，忽略边界符号和长度波动，A 约可容纳 2,048 字节，B 约可容纳 1,365 字节。这是构造例子，不代表某个语言或 tokenizer 的实测结果。

把这类比较写成指标时，对一批包含至少一个字符或字节的文本，设 token 总数为 `N_token`，字符数或字节数为 `N_char_or_byte`，可定义平均 token 密度：

~~~math
\rho_{\mathrm{tok}}
=
\frac{\text{token 数}}
{\text{字符数或字节数}}
~~~

分母必须明确且 `N_char_or_byte>0`；如果文本批次为空，token 密度未定义。`rho_tok` 越大，表示同样文本需要更多 token；但这个比率受语言、代码、数字、URL、规范化和样本长度影响，不能用一个短句代表整种语言。

更多 token 会带来至少三种成本：

1. 相同上下文窗口承载的字符内容减少；
2. 训练和推理 token 数增加；
3. attention 与 KV cache 的序列维度变长。

tokenizer 也会改变监督粒度。一个词被拆成多个 token 后，模型可以在子词层面学习形态和拼写，但错误会沿多个位置累积；代码中的缩进、标点和空格若切分不合理，会影响补全行为。

### 5.15.3 tokenizer 与多语言、公平和安全

不同语言的 token 密度差异会让相同内容的训练成本和上下文占用不同。已有 tokenizer 比较在特定的语言、文本和词表上观察到明显编码长度差异。[Petrov 等人的 tokenizer 研究](https://arxiv.org/abs/2305.15425) 一项 2026 年预印本共训练 123 个语言模型、比较 54 个 tokenizer；主比较使用约 1.27B 参数的 decoder-only 模型和约 9.2B token 预算，在 31 个训练语言的 FLORES+ bits-per-byte（BPB）上发现，tokenizer 间的 BPB 波动与语言模型训练数据占比负相关（Spearman rho=-0.52）。论文说明主比较中的多数 tokenizer 只有一次运行；相同 token 预算不代表看到相同字节数，且训练数据占比与书写系统在该语言样本中混杂。结果只说明该设置下逐语言语言建模指标对 tokenizer 敏感，不证明因果或下游任务能力差异。[Meister 等人 2026 年预印本](https://arxiv.org/abs/2610.12144v1) 这些结果不提供可外推的统一倍率，具体模型仍要按语言、字节长度、token 长度和下游任务分别测量。

安全上，Unicode 同形字符、零宽字符、特殊控制符和异常规范化可能让人类看到的字符串与 tokenizer 看到的 token 序列不同。安全过滤、日志审计和模型输入应尽量在规范化规则明确的前提下进行，不能只按界面上的字符判断。

### 5.15.4 词表大小不是越大越好

更大词表可能降低常见文本的 token 数，但会增加 embedding、lm head、softmax 和分布式通信的参数与内存。更小词表则可能导致序列变长。最佳点取决于语言混合、代码比例、硬件、上下文和训练预算。

词表版本还是模型 checkpoint 的一部分。更换 tokenizer 后，token id 的语义、embedding 行、special token 和训练统计都可能不再兼容；不能把 tokenizer 当作推理前随手替换的预处理脚本。

## 5.16 特殊 token、padding 和模板

### 5.16.1 特殊 token 是协议字段

BOS 表示序列开始，EOS 表示生成可以结束，PAD 用于 batch 对齐，UNK 表示词表无法直接表示的输入；对话模型还可能使用 system、user、assistant 或轮次分隔 token。具体语义由 tokenizer 和训练模板决定，名字相同不保证行为相同。

EOS 没有学好，生成可能无限延长；PAD 进入 loss，会鼓励模型预测填充；模板版本不一致，会让训练时的角色边界和推理时不同；special token 被用户输入伪造，还可能混淆数据管道和安全策略。

### 5.16.2 右侧 padding 的最后一列陷阱

假设两条序列右侧 padding 到相同长度：

~~~text
[A, B, C, PAD]
[D, E, F, G]
~~~

直接取 logits[:, -1, :] 时，第一条序列取到的是 PAD 位置的输出，而不是 C 之后应生成的位置。批量生成通常使用左侧 padding，或者根据每条序列的 attention mask 找到最后一个有效位置。这个细节和模型是否支持 padding、position_ids 如何生成、cache 如何追加都有关系。

### 5.16.3 assistant-only loss 不是唯一正确的目标

SFT 常把 user/system token 的 labels 设为 -100，只对 assistant response 计算损失，因为目标是学习回答而不是复述输入。但完整序列 loss 也可能用于继续预训练或特定对话配方。真正重要的是：目标 token 的集合必须与训练目的匹配，并在评估中保持同样的模板和 mask 约定。

## 5.17 预训练、继续预训练、SFT 与偏好学习

### 5.17.1 预训练学习基础分布

预训练用大规模文本、代码、数学或多模态序列优化 next-token 或相应的生成目标。它提供词法、语法、事实关联、代码结构和大量模式，但不会自动把模型变成一个遵守指令的助手。

训练数据的来源混合决定模型接触到哪些分布。网页、书籍、论文、代码、数学、对话和多语言数据各自提供不同信号，也各自带来重复、版权、隐私、质量、污染和安全问题。模型规模不能完全弥补缺失或错误的数据。

### 5.17.2 继续预训练改变领域分布

继续预训练用领域数据继续优化相同或相近的语言模型目标。它适合让模型熟悉医学、法律、代码库或企业术语，但也可能造成灾难性遗忘、领域偏置和过拟合。

判断继续预训练是否值得，不应只看领域验证 loss。要同时测通用能力、目标领域任务、格式遵循、安全和事实性，并记录领域数据混合比例、训练 token 和基线模型。

### 5.17.3 SFT 学的是示范条件下的行为

监督微调使用输入和高质量目标回答，让模型提高目标回答的条件概率。它能改变回答格式、任务遵循、角色边界和风格，但效果依赖示范数据的正确性、多样性、模板和 loss mask。

SFT 不是把所有事实“写进模型”的唯一机制，也不是事实更新的可靠替代。需要频繁更新的知识通常应由检索、工具或继续训练等机制承担，具体取舍取决于新鲜度、延迟、隐私和部署条件。

### 5.17.4 偏好学习塑造选择，而不是凭空创造能力

RLHF、RLAIF 和 DPO 都可能使用偏好或比较信号，但不是同一种算法。以 InstructGPT 的实验流程为例，作者先用示范做 SFT，再对输出排序训练 reward model，最后用 PPO 做 RLHF；该论文在其 prompt 分布和人工评估中观察到指令遵循、真实性等方面的变化，并明确指出模型仍会犯错。[InstructGPT 原论文](https://arxiv.org/abs/2203.02155) DPO 则在其 Bradley–Terry 等偏好建模假设下，直接用偏好对优化带 reference 的策略，不需要单独拟合 reward model；这不表示所有偏好学习都没有 reward model，也不保证超出论文数据和设置的结果。[DPO 原论文 v3](https://arxiv.org/abs/2305.18290v3)

一个偏好样本可以具体写成 (prompt, chosen, rejected)：同一问题下，标注者选择证据充分的回答而不是臆造引用的回答。训练数据只表达这两个候选之间的相对选择，不会自动验证 chosen 中的每个事实；因此仍要检查事实性、安全、拒答质量和不同长度偏差。

## 5.18 幻觉：为什么高概率续写可能是错误的

### 5.18.1 训练目标与事实验证不是同一件事

语言模型训练的直接目标是提高训练分布中真实后续 token 的概率。它没有在每一步都访问现实世界，也没有一个普遍可靠的真值数据库。面对知识缺口、矛盾来源或问题前提错误时，模型仍可能生成语法流畅的续写。

幻觉可能来自：

- 训练数据中的错误、过时信息和互相矛盾；
- 参数记忆与当前问题不匹配；
- 提示要求模型必须回答；
- 采样使低概率分支进入后续上下文；
- 长上下文中关键证据没有被有效利用；
- 工具、检索或引用链路返回了错误信息。

这不是一句“模型不知道所以胡说”就能完整解释的现象。要定位原因，需要记录上下文、检索证据、工具结果、生成参数和答案中可验证的 claim。

### 5.18.2 降低幻觉需要改变信息链

降低幻觉可以从多个层次入手：

1. 改善训练和后训练数据，增加不确定性表达和拒答示范；
2. 使用检索或工具提供外部证据；
3. 对答案进行 claim 级校验和引用；
4. 使用结构化输出限制协议错误；
5. 对高风险动作增加人工或规则核验；
6. 在评估中分别测无证据回答、证据支持、拒答和工具错误恢复。

temperature 调低可能减少随机性，却不能修复错误的参数知识或错误的检索结果。把“更确定”误认为“更真实”，正是解码指标和事实性指标混淆的例子。

## 5.19 Scaling：模型、数据与计算预算

### 5.19.1 三个尺度不能分开看

扩大模型参数、训练 token 或计算预算，可能带来能力提升，但它们不是三个互相独立的旋钮。固定参数增加 token，可能让模型受益；固定 token 增加参数，可能让模型受益；如果只扩大一项而严重失衡，新增预算的收益会下降。

Scaling law 是在特定模型族、数据、训练配方和评估条件下拟合出的经验关系。下面用固定其余条件、只改变模型规模的一条构造曲线，先看它表达的趋势：

先用一个完全构造的拟合结果看“收益逐渐变小”是什么意思。假设参数量以十亿为单位，记 `n=N/(10^9)`，某个固定训练设置拟合出 $L(n)=1+n^{-0.5}$：参数量从 1B 增至 4B，拟合 loss 从 2 降至 1.5；再增至 16B，loss 降至 1.25。参数每次扩大四倍，超过渐近值 1 的部分减半，但后一次带来的绝对改善只有前一次的一半。所有数值只是演示代入步骤，不是论文测量，也不表示 benchmark 会按同样比例变化。

把模型规模这一条切面写成通用形式：

~~~math
L(N)
\approx
L_{\infty}+A N^{-\alpha}
~~~

N 是参数量，L_infty、A 和 alpha 由实验拟合。数据规模与计算量也各自可拟合经验曲线，但系数、指数和适用区间不同；不能把几个单变量拟合直接相加，当作一个对任意 N、D、C 都成立的统一公式。Kaplan 等人的结果研究了语言模型交叉熵随规模、数据和训练计算的经验幂律，并指出在固定预算下的配置会影响可达到的 loss；这些趋势不是所有任务和架构的物理定律，也不能直接给出新模型的 benchmark 分数。[Scaling Laws 原论文](https://arxiv.org/abs/2001.08361)

### 5.19.2 训练 FLOPs 只能做量级估算

先估一个具体任务：训练 10 亿参数模型、处理 100 亿 token，若按每个参数-token 组合约 6 次浮点运算粗估，训练计算量约为 $6×10^{19}$ FLOPs。假设系统持续达到 $10^{14}$ FLOPs/s，理想时间约 6.94 天；有效利用率只有 30% 时，粗略墙钟时间约 23.1 天。这组假设只是展示量级，不能当作某个集群的实测。下面把估算写成通用形式。

对 dense decoder-only Transformer，令 $N$ 为参数量、$D$ 为训练 token 数，常见教学近似是：

~~~math
C_{\mathrm{train}}
\approx
kND
~~~

k 依架构与计数约定而变。对 dense Transformer，一个常见粗估取 $k\approx6$：GPT-3 论文的附录按每个活跃参数每 token 的前向乘加成本估算，再用约 3 倍计入反向传播，并在其所分析模型中忽略占比较小的 attention 计算。[GPT-3 计算量估算](https://arxiv.org/abs/2005.14165) 长序列注意力、embedding、重计算、通信、padding、评估、checkpoint、数据读取和低利用率会改变实际成本。FLOP 与乘加的计数口径也须一致，MoE 则要区分总参数和每个 token 激活的参数。

参数、token、持续吞吐和利用率都是教学假设；更高的峰值 FLOPs 也不保证更高的有效 tokens/sec，仍要测量 MFU、通信比例、序列利用率和故障重跑成本。

### 5.19.3 Chinchilla 式计算最优的含义

在给定计算预算下，参数和 token 的配比存在一个近似最优区域。Chinchilla 研究在其模型范围内发现，计算最优时参数量与训练 token 数大致同比扩展；作者训练的 70B 模型使用 1.4T token，并与同预算的 Gopher 比较。这个结果针对其模型、数据和训练设置，不能简化成适用于所有场景的固定 token/parameter 法则，也不能机械外推到后训练或推理场景。[Chinchilla 原论文](https://arxiv.org/abs/2203.15556v1)

当模型服务于知识密集任务时，数据新鲜度、质量和去重可能比 token 总数更重要；当服务于复杂推理时，后训练和 test-time compute 也会改变最优预算。预算问题必须写清优化对象：预训练 loss、某个能力、单位成功任务成本，还是上线收入。

实际拟合还要检查数据量、训练 token、学习率日程、模型架构、tokenizer 和评估分布是否保持可比。模型规模曲线通常是控制其他因素后的切面；若同时更换语料、训练步数或评估集，曲线变化就混合了多个原因。拟合点附近的插值可作为预算规划线索，远距离外推则可能遇到数据重复、优化不足、分布变化或架构改变。最终决策仍需在目标设置下做受控训练和评估，分别报告 loss、下游任务、训练成本及推理成本，不能只凭一条曲线宣称某个规模必然更优。

## 5.20 从基础概念到一条可验证的推理链

### 5.20.1 一个 token 的完整路径

考虑一句输入文本。它先经过 tokenizer，得到 token id；embedding 把 id 映射成向量；位置机制注入顺序；每层 attention 让 token 读取可见上下文，MLP 做逐位置的非线性变换；lm head 把最终 hidden 映射到词表 logits；softmax 给出下一个 token 的条件分布；训练时真实 token 进入交叉熵，推理时被选择或采样的 token 进入下一轮。

图中先沿共享的前向链把文本变成 logits，再分成训练和推理两条路径：训练路径将预测与真实下一个 token 对照并更新参数；推理路径选择 token、追加到上下文后再次前向。图用于定位数据流，实际推理可以通过 KV cache 复用历史状态。

~~~mermaid
flowchart TD
    A["原始文本"] --> B["Tokenizer：token ID"]
    B --> C["Embedding 与位置机制"]
    P["模型参数 θ"] --> D["Transformer"]
    C --> D
    D --> E["词表 logits"]
    E --> F{"训练或推理？"}
    F -->|训练| G["真实下一个 token"]
    E --> H["交叉熵"]
    G --> H
    H --> I["梯度与优化器更新"]
    I --> P
    F -->|推理| J["选择或采样 token"]
    J --> K["追加到上下文或 KV cache"]
    K --> C
~~~

这条路径上的每个接口都有自己的失败方式：

| 阶段 | 关键问题 | 典型错误 |
| --- | --- | --- |
| tokenizer | 文本如何切分 | 特殊 token、Unicode、长度统计不一致 |
| embedding | id 如何查表 | 越界、dtype 或词表版本不匹配 |
| position | 顺序如何编码 | cache position 重启、长序列外推失效 |
| attention | 哪些信息可见 | mask 方向、padding、score 尺度 |
| MLP/norm | 表示如何变换 | 归一化轴、epsilon、权重配置 |
| lm head | hidden 如何变成 logits | tied weight、词表形状、dtype |
| loss/decoding | 如何训练或生成 | shift、prompt mask、概率与 log 概率混用 |

### 5.20.2 训练现象要回到最小机制

如果 validation loss 上升，可能是过拟合、分布变化、数据污染检查错误或学习率问题；如果生成幻觉，可能是知识缺口、证据链错误、采样、长上下文利用或 SFT 偏好造成；如果多语言成本异常，可能来自 tokenizer 压缩率而不是模型本身更“笨”。

好的基础分析会先提出可区分的假设，再选择最小实验。例如：

1. 固定模型和解码参数，只替换检索证据，判断幻觉是否来自外部上下文；
2. 固定数据和模型，比较不同 tokenizer 的 token 数与字符级评估；
3. 固定训练 token，改变参数量，观察 scaling 趋势；
4. 固定评估样本，检查训练数据近邻，判断 benchmark 分数是否被污染；
5. 固定 prompt，比较全量和 cache 前向 logits，定位位置或 mask 错误。

## 5.21 从定义到模型分析

### 5.21.1 先确定测量对象，再写公式

一个基础概念要进入模型分析，第一步不是背出名称，而是确定它作用于什么对象：token 分布、参数、hidden 轴、attention score 还是评估样本。对象确定后，公式才有明确的输入和输出；变量定义清楚后，读者才能把公式与代码中的 tensor、mask 或统计量对应起来。

例如，KL 的解释必须交代 p 是谁、q 是谁以及方向；batch size 必须区分 micro-batch、global batch 和有效 token；perplexity 必须同时说明 tokenizer 和 log base。少掉其中任何一个条件，数字就可能失去可比性。

### 5.21.2 反事实能暴露机制边界

一个能支撑推理的例子，不只展示正确结论，还应说明改变一个条件后结论如何变化。下面这些反事实分别对应不同的机制边界：

- 把 causal mask 去掉，训练会泄漏未来；
- 把 padding 从 loss 中移除，平均 loss 会改变；
- 把 temperature 增大，分布更平但错误知识不会消失；
- 把 tokenizer 换掉，PPL 和上下文占用不能直接比较；
- 把 validation 集反复用于调参，验证结果也会被过拟合；
- 把 reference 从 DPO 中移除，目标就不再是相对偏好约束。

反事实之所以有价值，是因为它把“知道定义”推进到“知道哪个条件在起作用”。

### 5.21.3 证据等级决定措辞强度

论文定义、官方 API 语义、某个公开模型卡、团队实测和个人推断拥有不同证据等级。书面分析应让措辞与证据匹配：数学对象可以说“定义为”，API 行为可以说“文档规定”，论文结果可以说“该实验报告”，单个项目结果可以说“在这个设置下观察到”，尚未完成的因果解释则应明确标为“待验证假设”。

Transformer 原论文的复杂度不能直接当成所有现代 attention kernel 的实测吞吐，某个 benchmark 上的 PPL 或准确率也不能直接当成通用能力。严谨表达不是回避结论，而是把结论的适用范围、比较契约和还需补充的证据说清楚。

### 5.21.4 面试追问树：验证集 PPL 降低能说明什么

面试官问：“新 checkpoint 的验证集 PPL 从 12 降到 10，模型是不是更好了？”先把数字落到平均 token NLL：$\ln 12\approx2.485$，$\ln 10\approx2.303$，差约 0.182 nat/token。若评估协议一致，这说明新模型在这批目标 token 上给出了更高的平均概率；它还不能单独证明对话、事实性或安全性更好。

沿着下面的追问树回答，能把“一个指标”逐层落到测量契约、原因判断和工程决策：

| 面试官追问 | 先回答什么 | 继续核对什么 |
| --- | --- | --- |
| 这两个 PPL 能直接比较吗？ | 先确认 tokenizer、评估文本、模板、截断规则、有效目标 mask、log 底和 reduction 一致。 | 若 tokenizer 或有效目标不同，先用同一比较契约重算，不能按数值直接排序。 |
| 下降来自哪项改动？ | 说明训练数据、步数、学习率、模型结构和随机种子分别改了什么。 | 一次只改一项做对照；多项同时改变时，只能说整体方案相关，不能把收益归给某个组件。 |
| 它能代表线上回答变好吗？ | 不能直接代表；PPL 测的是给定文本中真实目标 token 的概率。 | 补目标任务、事实性、安全、格式遵循和长上下文切片，并检查评估集污染。 |
| 是否值得发布？ | 把能力变化与推理成本一起看。 | 对照 TTFT、生成吞吐、峰值显存、单位成功任务成本和回滚条件，再按产品目标决策。 |

一个简洁而完整的现场回答可以是：“PPL 从 12 到 10，对应平均 token NLL 从约 2.485 降到 2.303。如果 tokenizer、评估样本、目标 mask 和归约口径一致，我会说新 checkpoint 在该验证分布上的 token 拟合更好。接着我会用单变量对照定位收益来源，并检查目标任务、安全和长上下文评估；只有这些指标满足发布门槛，且延迟、显存和单位成功成本可接受，才建议上线。”

## 5.22 学习练习：把碎片连成模型

### 练习一：从序列概率推到 loss

选一个含 BOS 的长度为 5 的 token 序列，写出联合概率的链式分解，标出 BOS 如何提供首个预测上下文、输入与右移 labels 如何对齐，以及末尾 logits 为什么没有下一 token 目标。再加入一个 padding 位置，说明有效目标集合与分母如何变化。

### 练习二：画一层 decoder

在纸上标出 hidden、q/k/v、score、mask、softmax、value 聚合、MLP、残差和 norm 的形状。然后解释把 H_kv 从 H 改小后，哪些参数和哪一部分 cache 会变化。

### 练习三：做一次 tokenizer 对照

选择相同的中文、英文、代码、数字和 URL 样本，使用两个 tokenizer 统计字符数、字节数和 token 数。不要只比较平均值，还要按语言和内容类型分桶，记录特殊 token 和 Unicode 规范化差异。

### 练习四：设计一个泛化实验

构造训练近邻、词面改写、实体替换和真正新结构四类测试。比较模型能否复现字符串、保持答案规则和迁移到新组合，并写出哪些证据支持“记忆”、哪些证据支持“泛化”。

### 练习五：解释一个幻觉

记录一次模型错误回答的完整输入、检索证据、工具结果、生成参数和答案 claim。分别提出数据、检索、上下文、解码和后训练假设，再设计能区分它们的最小对照。

### 练习六：建立基础概念账本

为交叉熵、PPL、attention 权重、validation loss 和 benchmark 分数分别填写“测量对象、分母或归一化、可比较条件、不能推出的结论”。这张账本应当能直接指导一次实验报告，而不是只服务于面试记忆。

### 练习七：把指标结论展开成追问树

从一次训练或评估中挑一个结果，写出根问题、至少三层追问、一个可手算的小例子、一个区分因果解释的对照，以及上线前要看的成本指标。每个答案都标明它是定义、文档约定、论文结果、项目实测还是待验证假设，再用两分钟口头讲清楚。

## 5.23 资料与证据边界

本章使用不同类型的公开资料支持不同层次的论述。

1. PyTorch 2.15 Cross Entropy：[https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.cross_entropy.html](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.cross_entropy.html)
2. PyTorch 2.15 KL Divergence：[https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.kl_div.html](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.kl_div.html)
3. PyTorch 2.15 Embedding：[https://docs.pytorch.org/docs/2.15/generated/torch.nn.Embedding.html](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Embedding.html)
4. Attention Is All You Need：[https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
5. Improving Language Understanding by Generative Pre-Training：[https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
6. BERT: Pre-training of Deep Bidirectional Transformers：[https://arxiv.org/abs/1810.04805](https://arxiv.org/abs/1810.04805)
7. Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer：[https://arxiv.org/abs/1910.10683](https://arxiv.org/abs/1910.10683)
8. Decoupled Weight Decay Regularization：[https://arxiv.org/abs/1711.05101](https://arxiv.org/abs/1711.05101)
9. RoFormer: Enhanced Transformer with Rotary Position Embedding：[https://arxiv.org/abs/2104.09864](https://arxiv.org/abs/2104.09864)
10. SentencePiece: A simple and language independent subword tokenizer：[https://arxiv.org/abs/1808.06226](https://arxiv.org/abs/1808.06226)
11. Neural Machine Translation of Rare Words with Subword Units：[https://aclanthology.org/P16-1162/](https://aclanthology.org/P16-1162/)
12. Training language models to follow instructions with human feedback：[https://arxiv.org/abs/2203.02155](https://arxiv.org/abs/2203.02155)
13. Scaling Laws for Neural Language Models：[https://arxiv.org/abs/2001.08361](https://arxiv.org/abs/2001.08361)
14. Training Compute-Optimal Large Language Models：[https://arxiv.org/abs/2203.15556](https://arxiv.org/abs/2203.15556)
15. SentencePiece 官方实现：[https://github.com/google/sentencepiece](https://github.com/google/sentencepiece)
16. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints：[https://arxiv.org/abs/2305.13245v3](https://arxiv.org/abs/2305.13245v3)
17. Root Mean Square Layer Normalization：[https://arxiv.org/abs/1910.07467](https://arxiv.org/abs/1910.07467)
18. Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation：[https://arxiv.org/abs/2108.12409v2](https://arxiv.org/abs/2108.12409v2)
19. Direct Preference Optimization: Your Language Model is Secretly a Reward Model：[https://arxiv.org/abs/2305.18290v3](https://arxiv.org/abs/2305.18290v3)
20. Language Model Tokenizers Introduce Unfairness Between Languages：[https://arxiv.org/abs/2305.15425](https://arxiv.org/abs/2305.15425)
21. Language-Specific Effects of Tokenizer Choice in Multilingual Language Models（2026 年预印本）：[https://arxiv.org/abs/2610.12144v1](https://arxiv.org/abs/2610.12144v1)
22. Google's Neural Machine Translation System：[https://arxiv.org/abs/1609.08144](https://arxiv.org/abs/1609.08144)
23. Language Models are Few-Shot Learners（GPT-3 训练计算量估算）：[https://arxiv.org/abs/2005.14165](https://arxiv.org/abs/2005.14165)
24. Adam: A Method for Stochastic Optimization：[https://arxiv.org/abs/1412.6980](https://arxiv.org/abs/1412.6980)
25. On Layer Normalization in the Transformer Architecture：[https://arxiv.org/abs/2002.04745](https://arxiv.org/abs/2002.04745)

PyTorch 2.15 文档于 2026-12-01 复核，用于支持 API 输入约定；原始论文用于支持 Transformer、GPT、BERT、T5、Adam、AdamW、Pre-Norm、RoPE、子词 tokenizer、InstructGPT、training FLOPs 粗估和 scaling law 的定义或实验结论。文中的概率等式和优化公式是标准教学推导，代码与示例用于解释，不是对某个 checkpoint 或岗位要求的实测承诺。

论文中的 benchmark 和 scaling 结果都依赖具体数据、模型、训练预算和评估协议。尤其是“模型更大”“token 更多”“PPL 更低”“偏好分更高”这些表述，只有在比较契约一致时才有意义。关于当前模型的能力，应回到模型卡、官方评估和可复现实验，而不能从架构名词直接推断。

## 5.24 结语：基础不是答案模板，而是可追溯的解释

理解 ML 与 LLM 基础，最终要能够沿着一条链解释模型行为：

~~~text
tokenizer 决定观察单位
    -> 概率链式法则定义序列目标
    -> 交叉熵把目标变成可优化损失
    -> 优化器改变参数和表示
    -> Transformer 混合并变换上下文
    -> 数据与训练预算影响泛化和记忆
    -> SFT/偏好学习改变回答行为
    -> 评估协议决定我们看见什么
~~~

初学者应先能说清每个概念解决什么问题，再把公式的符号、代码的 shape 和一个具体例子对上。专家则要主动指出 tokenizer、数据分布、训练阶段、精度、评估切片和成本等条件，区分原始论文事实、教学公式、工程经验和待验证假设。

当你能解释一个 loss 为什么下降、一个 PPL 何时可比、一个 attention 为什么看到了某个位置、一个 tokenizer 为什么让某种语言更昂贵，以及一个后训练目标可能带来什么副作用，基础知识才真正进入了工程判断。下一章将把这条判断链放入大规模训练系统，继续讨论数据、并行、稳定性、checkpoint 和成本。

## 本章面试题

**Q1：语言模型在建模什么？链式法则、NLL/交叉熵怎样联系？**
回答要点：自回归语言模型把序列概率分解为条件概率乘积 ∏p(x_t|x_<t)，用网络输出每个位置词表分布；训练最大化似然等价最小化负对数似然 NLL，对 one-hot 标签即交叉熵 CE=-log p(target)。损失对有效 token 求平均（忽略 padding/mask），分母/移位要正确；NLL 大小依赖 tokenizer/数据/模型，不能跨不同 tokenizer 直接比较；PPL=exp(平均 NLL) 只在同 tokenizer/数据下有参照意义。

**Q2：熵、交叉熵、KL 散度、PPL 的区别和方向是什么？**
回答要点：熵 H(p) 是分布自身平均信息量/不确定性；交叉熵 H(p,q) 用 q 编码 p 的样本的平均负对数概率；KL(p||q)=H(p,q)-H(p) 衡量 q 偏离 p 的额外代价，非对称、非负、不为距离。训练最小化 CE（p 固定时等价 KL），蒸馏用教师分布 q 的 CE/KL 时要清楚方向/温度/掩码；PPL=exp(平均 CE/NLL)，受 tokenizer/数据/上下文影响。常见误区：KL 对称/当距离、CE 低就事实正确、不同 tokenizer 下 PPL 直接比。

**Q3：SGD、Adam、AdamW、学习率、batch/grad accumulation 的作用与问题？**
回答要点：SGD 用 batch 梯度更新，噪声受 batch/数据影响；Adam 用一/二阶动量自适应步长，对超参/稀疏梯度敏感但可能泛化/权重衰减不同；AdamW 把 weight decay 与梯度解耦，避免 L2 被自适应缩放。学习率/warmup/decay、batch size、梯度累积影响有效 batch/噪声/step 数；梯度累积需 loss 除以累积步/正确 token 分母，不能改变优化语义/BN/dropout 等（若有）。大 batch 可提高吞吐但需调 lr/收敛/显存，梯度裁剪/精度/稳定性要验证。

**Q4：Transformer 的基本计算路径？Multi-Head、GQA/MQA 的表达与成本取舍是什么？**
回答要点：token embedding+位置→每层 LN+attention（Q/K/V 投影、缩放点积、causal mask、softmax、输出投影、残差）+FFN/MLP（LN、升维/激活/降维、残差）→输出头。Multi-head 并行多个子空间增强表达但 KV/计算大；MQA 所有头共享一组 KV、GQA 分组共享 KV，降低 KV 显存/带宽/参数但可能影响表达/质量，需训练/评估验证。训练用并行矩阵、推理用 KV cache；LayerNorm/RMSNorm、Pre/Post-norm、激活/FFN 和位置方案都会影响稳定性/表达与训练动态。

**Q5：位置编码为什么需要？绝对位置、RoPE、插值/外推各解决什么？**
回答要点：attention 本身对顺序/距离不敏感，位置编码让模型区分 token 顺序与相对位置；绝对/学习位置简单但长上下文外推有限，RoPE 通过旋转 Q/K 表达相对位置、便于扩展，但长上下文仍受训练长度/数据/注意力和位置缩放影响。位置插值/YaRN/LongRoPE 等通过缩放频率/插值扩展位置范围，可能影响短程精度/高频信息；评估要同时看短/长任务、检索/多证据、位置泛化和 KV 成本，不能只报“支持长度”。

**Q6：Tokenizer、特殊 token、padding、chat template 在训练/推理中为何容易出错？**
回答要点：tokenizer 把文本切成 token id，词表/大小写/空白/Unicode/数字切分影响长度和语义；特殊 token（BOS/EOS/PAD/角色/工具/图像占位）决定边界与 mask，chat template 将 system/user/assistant 转成带角色标记的序列，训练只在 assistant 部分算损失。常见错误：tokenizer 不匹配/特殊 token 被截断、padding 参与 attention/loss、模板训练/推理不一致、EOS/停止规则不同、按字符算长度；要保存 tokenizer/模板版本、检查特殊 token id/attention mask/标签 shift，评估真实 token 数与截断。

**Q7：预训练、继续预训练、SFT、偏好学习的目标/数据有什么不同？幻觉为何发生？**
回答要点：预训练用大规模未标注文本做 next-token，学语言/知识/模式；继续预训练在领域/长上下文/新语料继续自监督；SFT 用指令-回答示范（只对回答算损失）教任务/格式/行为；偏好学习（RLHF/DPO/KTO 等）用候选比较/偏好信号优化相对行为，受数据/奖励代理/参考策略/评估影响。幻觉来自数据缺失/冲突/长尾、概率性生成/语言先验、上下文未使用、训练/评估错配等；不能仅靠低温/参数量解决，需检索/工具/引用/拒答/验证与不确定表达。

**Q8：Scaling law 和模型对比实验各能说明什么？面试中如何保持推理/证据边界？**
回答要点：Scaling law 是在特定模型族/数据/训练 recipe/计算口径下的经验关系（参数/数据/token/算力/损失），可用于趋势/预算假设但不能自动外推到不同数据/架构/任务/后训练；比较实验要固定数据/模型/预算/评估协议/种子，区分训练损失、下游能力、推理成本。定义、公式、机制、实验/数据、适用条件和反例要分开说；对公开结果标注模型/数据/评测/参数/预算，不把相关性/单次结果当因果或通用结论；能推导/手算一个边界例子比背结论更重要。
