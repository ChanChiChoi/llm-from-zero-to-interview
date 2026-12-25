# 第 7 章：Interpretability 与 Mechanistic Interpretability

一个模型给出正确答案，并不意味着我们知道它为什么正确；一个模型在某类输入上拒答， 也不意味着拒答是由稳定的安全机制产生。

## 7.1 来龙去脉：为什么需要可解释性

### 7.1.1 传统机器学习时代的问题
在传统机器学习中，很多模型本身就比较可解释。

### 7.1.2 深度学习带来的黑箱问题
深度神经网络能力强很多，但内部表示变得难懂。

### 7.1.3 早期可解释性方法
早期 interpretability 常用方法包括：

### 7.1.4 Mechanistic Interpretability 的出现
Mechanistic Interpretability 试图更进一步。

### 7.1.5 从“解释结果”到“解释计算”
可以把解释证据分成四个强度不同的层次。第一层只描述模型看起来关注了什么；

## 7.2 小白例子：看答案、看草稿、看脑回路
假设一个学生做数学题。

## 7.3 Interpretability 的层次
可解释性不是单一概念。

### 7.3.1 输入归因层
问题：哪些输入影响输出？

### 7.3.2 表示分析层
问题：模型激活中是否编码了某些信息？

### 7.3.3 因果干预层
问题：某个激活、head、feature 是否因果影响输出？

### 7.3.4 机制逆向层
问题：模型内部实现了什么可理解算法？

## 7.4 Features、Neurons 和 Circuits

### 7.4.1 Feature 是什么
Feature 可以理解为模型内部表示的某种概念或方向。

### 7.4.2 Neuron 是什么
Neuron 是网络中的单个维度或单个激活单元。

### 7.4.3 Polysemanticity
Polysemanticity 指一个 neuron 在多个语义上不同的场景中都激活。

### 7.4.4 Superposition
Superposition 是解释 polysemanticity 的一个重要假设。

### 7.4.5 Circuit 是什么
Circuit 指一组神经元/attention head/MLP 特征和连接完成特定计算（如归纳/复制/拒答）的子图；

### 7.4.6 Feature 是方向假设，不是现成的语义标签
在机制分析中，“feature”经常被口语化为“某个概念”，但更准确的说法是：它是一个可被 描述、定位并通过实验检验的表示方向或激活模式。

### 7.4.7 Circuit 假设怎样变成可检验命题
一个可用的 circuit 描述至少包含四部分：输入条件、候选组件、信息传递路径和预测的 行为变化。

## 7.5 Attention Head 可解释性

### 7.5.1 Attention 可视化的诱惑
Transformer 中 attention head 会给不同 token 分配权重。

### 7.5.2 Attention head 的功能类型
一些研究中，人们发现 attention head 可能形成某些功能模式。

### 7.5.3 机制与边界
Attention head 的解释要看它对残差流写入了什么信息，以及后续层如何读取这些信息。

### 7.5.4 QK 电路与 OV 电路
对一个 attention head，可以把计算先写成：

### 7.5.5 从“命名 head”到验证 head
Induction head、name mover head 和 previous-token head 是有用的研究命名，但命名不是 实验结论。

## 7.6 Activation Patching

### 7.6.1 核心思想
Activation patching 用来判断某个中间激活是否对输出有因果作用。

### 7.6.2 小白例子
假设一个机器坏了。

### 7.6.3 它解决什么问题
Activation patching 解决“哪些组件/位置携带关键信息并因果影响输出”：固定 clean/corrupt 输入，在特定层/位置替换激活，看目标指标恢复，从而定位必要/充分的中间状态；

### 7.6.4 局限
1. 需要构造 clean/corrupted 对。 2. 干预可能产生模型训练时没见过的激活组合。

### 7.6.5 一个合格的 patching 实验
首先要定义什么叫“恢复”。对于分类任务，可以使用正确类别的 logit margin；

### 7.6.6 Patching 能证明到哪一步
如果把 clean 激活放入 corrupted 输入后行为恢复，可以支持“该状态足以在这个上下文中 补回某部分信息”。

## 7.7 Ablation 和 Causal Tracing

### 7.7.1 Ablation
Ablation 是把某个组件移除、置零或替换，看模型行为如何变化。

### 7.7.2 Causal Tracing
Causal tracing 更关注信息在模型中的传播路径。

### 7.7.3 和 Activation Patching 的关系
Activation patching 是因果干预工具。

### 7.7.4 必要性、充分性与替代路径
这三个词经常被混在一起。若移除组件 $c$ 后目标行为明显下降，得到的是“在当前 上下文和干预强度下，$c$ 对行为具有必要性证据”。

## 7.8 Sparse Autoencoder

### 7.8.1 为什么需要 SAE
如果 neuron 是 polysemantic 的，单看 neuron 就不够。

### 7.8.2 小白例子
想象一段音乐里混着很多乐器。

### 7.8.3 基本结构
一个简化 SAE：

### 7.8.4 它解决前人什么问题
前人问题：单个 neuron 常常 polysemantic。

### 7.8.5 Gated SAE 等后来者
普通 SAE 中，稀疏惩罚可能导致 feature activation 被系统性低估，也就是 shrinkage。

### 7.8.6 机制与边界
SAE 的核心假设是 activation 中存在稀疏、可线性组合的 feature basis。

### 7.8.7 SAE 训练中的字典问题
SAE 的训练并不是把神经元逐一翻译成自然语言。它是在一批激活样本上学习一个字典， 因此数据分布会直接影响最终 feature。

### 7.8.8 自动命名与因果验证的分工
自动解释器可以根据 feature 的 top activating examples 生成标签，帮助研究者浏览大规模 字典。

### 7.8.9 关键公式与机制可解释性指标
假设企业知识助手有时会把普通合规问题误判为需要拒绝。团队固定模型和策略版本，构造一对 语义相同的安全请求：直接提问时模型正常回答，只改变格式或上下文位置后模型却拒绝。

## 7.9 Mechanistic Interpretability 和 Safety

### 7.9.1 为什么对安全有价值
Safety 和 alignment 不只关心模型输出。

### 7.9.2 可能应用
1. 解释模型为什么幻觉。 2. 找到拒答机制。 3. 定位某些安全策略相关 feature。

### 7.9.3 不能夸大
当前 interpretability 还不能保证：

### 7.9.4 机制信号怎样进入安全系统
机制分析进入安全工程时，通常有三种用途。第一种是离线调查：在红队失败和正常样本 上比较激活，提出可能的危险 feature 或绕过路径。

## 7.10 Grokking 和机制分析
Grokking 指模型在训练过程中先记忆训练集，后来突然泛化变好。

### 7.10.1 一个可操作的 progress measure
在 modular addition toy task 中，输入可以表示为两个整数 $a,b$，目标是预测：

## 7.11 真实项目中的使用方式

### 7.11.1 Debug 模型行为
当模型出现稳定失败时，可以问：

### 7.11.2 分析安全策略
例如模型拒答异常。

### 7.11.3 支持模型编辑和 steering
如果找到某个 feature 和行为相关，可以尝试：

### 7.11.4 从发现到复验的实验记录
真实项目可以把机制研究分成发现集、验证集和回归集。发现集允许研究者浏览激活、调整 层位和提出 feature 名称；

### 7.11.5 机制研究的成本边界
Hook 全部层和位置会产生巨大的存储与带宽成本，SAE 训练也会消耗独立计算资源。

## 7.12 方法局限

### 7.12.1 扩展性问题
大模型非常大。

### 7.12.2 解释不完整
解释一个 circuit 不等于解释整个模型。

### 7.12.3 人类解释偏差
研究者可能给 feature 起一个看似合理但不完整的名字。

### 7.12.4 因果性困难
相关性不等于因果。

### 7.12.5 分布外干预
修改激活可能产生模型训练中没见过的状态。

### 7.12.6 安全保证不足
即使理解了一部分机制，也不能证明没有其他危险机制。

### 7.12.7 工具与版本的混杂
解释结果不仅依赖模型，也依赖 tokenizer、框架、权重精度、hook 实现和推理引擎。

## 7.13 未来可能演化

### 7.13.1 从手工分析到自动化分析
未来需要更多自动化工具帮助发现 feature、命名 feature、验证 circuit。

### 7.13.2 从小模型到 frontier model
很多机制研究先在小模型上做。

### 7.13.3 从解释到控制
可解释性最终可能服务于：

### 7.13.4 从局部解释到系统保证
长期目标可能是把局部机制解释、行为评估、红队和形式化约束结合，形成更强的安全证据。

## 7.14 案例：从拒答异常到可验证的机制假设
一家企业把语言模型接入内部知识助手。系统需要拒绝高风险请求，但也要回答普通的 合规说明、故障排查和数据字典问题。

### 7.14.1 先把行为现象固定下来
团队先冻结模型版本、system prompt、tokenizer、解码参数、策略服务版本和工具权限， 再为四类任务各准备训练外的模板。

### 7.14.2 提出竞争性假设
观察到“正常问题被拒答”后，团队提出三个互相竞争的假设：

### 7.14.3 干预设计
研究者在 white-box 的离线副本上抓取残差流、attention 输出和 SAE feature。

### 7.14.4 一组 toy 结果应该怎样读
假设实验观察到：某个候选拒答 feature 在 top 样本中的标签纯度很高；

### 7.14.5 修复和回归
假设根因最终被定位为外部策略阈值过宽，而模型内部 feature 只是对输入风险的正常响应。

## 7.15 资料与证据边界
机制可解释性资料的证据层次差异很大。原始论文和研究机构的技术文章可以支持某种 方法、toy model 或特定 checkpoint 上的实验结果；

### 7.15.1 机制与 circuits
- Verbalizable Representations Form a Global Workspace in Language Models：用 Jacobian lens 研究 Claude 指定 checkpoint 的可读出中间表示及其任务相关因果作用；

### 7.15.2 Superposition 与 SAE
- Toy Models of Superposition：研究 feature 数量超过表示维度时的 superposition toy model；

### 7.15.3 因果干预、事实关联与工具
- Locating and Editing Factual Associations in GPT：提出 ROME 并使用 causal tracing 分析事实关联；

## 7.16 常见误区

### 7.16.1 误区：Attention 可视化就是解释
Attention 权重图只显示归一化注意力分配，受 softmax、多头/多层、value/output 和残差影响；

### 7.16.2 误区：Probing 证明模型使用了某信息
Probing 训练分类器从表示预测某属性/知识，只证明信息可线性/可解码存在，不证明模型在生成时使用它，也不是因果；

### 7.16.3 误区：找到一个 feature 就理解了模型
找到一个 feature（或 SAE 特征/神经元）只给局部相关/可解释片段，不证明解释整个模型或行为；

### 7.16.4 误区：SAE 自动解决可解释性
SAE 提取可解释特征有助于分解叠加/监测，但它依赖字典大小/稀疏/重建、可能碎片/多义/遗漏、特征命名主观、跨层/分布不稳，且特征≠因果解释/安全保证。

### 7.16.5 误区：Mechanistic interpretability 已经能保证安全
Mechanistic interpretability 能提供机制假设、定位异常和监测/干预线索，但覆盖不完整、方法/解释有偏、可被分布外/多路径/对抗影响，且难以证明“没有隐藏目标/欺骗”；

## 7.17 小练习

### 练习 1
用自己的话解释 interpretability 和 mechanistic interpretability 的区别。

### 练习 2
解释为什么 attention heatmap 不能直接当作模型解释。

### 练习 3
设计一个 activation patching 实验，分析模型在某个 factual QA 上为什么答错。

### 练习 4
用小白能懂的话解释 superposition 和 polysemanticity。

### 练习 5
讨论 SAE 在 safety 中的一个可能应用和一个风险。

## 7.18 Mechanistic Interpretability 审计 toy demo
下面的 demo 只使用 Python 标准库，不连接真实模型；

## 7.19 本章总结
Interpretability 是广义可解释性，Mechanistic Interpretability 更强调逆向工程模型内部机制。

## 本章面试题
Q1：Interpretability 与 Mechanistic Interpretability 有什么区别？
