# 第 4 章 Coding Interview：把模型语义写成可靠程序

大模型算法岗的 coding 面试，表面上是在共享编辑器里写几段 Python 或 PyTorch，实际上是在观察一件更难的事：你能不能把一个含糊的模型想法，翻译成输入输出明确、形状自洽、数值稳定、可以验证的程序。

## 4.1 Coding 面试考的不是代码长度

### 4.1.1 同一个错误会同时伤害语义和工程
考虑一个语言模型训练函数。输入 logits 的形状是 [B, T, V]，其中 B 是 batch size，T 是序列长度，V 是词表大小。

### 4.1.2 四个问题组成一份最小契约
一个模型小模块至少应在开始编码前回答四个问题。

### 4.1.3 现场表达应当跟随程序的因果顺序
在现场实现时，最有价值的说明通常不是背诵 API，而是把决策与原因连起来。

## 4.2 先学会读张量：shape 是代码中的名词

### 4.2.1 用字母给每个轴命名
大模型代码中的数字通常没有独立意义。32 可能是 batch size，也可能是 head 数；

### 4.2.2 rank、dtype 和 device 是同一份接口
一个张量的 shape 只描述了大小，不描述它能否参与计算。

### 4.2.3 reshape、view、transpose 和 permute 的区别
view 只是在已有存储上重新解释形状。它要求底层 stride 能够支持这种解释，所以 transpose 或 permute 后直接 view 可能报错。

### 4.2.4 expand 和 repeat 不是同一个操作
expand 通过 stride 为零的视图广播一个尺寸为 1 的轴，通常不复制数据；

### 4.2.5 gather 表达“每行取一个类别”
给定 logprobs [B, T, V] 和 labels [B, T]，想取每个位置对应标签的 log probability，正确的索引张量要增加最后一维：

## 4.3 Python：先把数据处理写成可追溯的程序

### 4.3.1 字符长度不是 token 长度
训练数据清洗常常从 JSONL 开始。一个初学者版本只统计 len(text)，这对快速发现空样本有用，但它统计的是 Python 字符数，不是 tokenizer token 数。

### 4.3.2 数据结构题要把抽象结构连回模型系统
哈希表、堆、队列和排序不是与大模型无关的基础题。它们分别对应 token 统计、Top-K 候选、生成队列、检索结果合并和 batch 调度。

### 4.3.3 生成器和流式处理解决的是峰值内存
读取大文件时，list comprehension 会一次性保留全部记录；

## 4.4 自回归语言模型损失：先对齐，再求概率

### 4.4.1 一位错位为何决定了训练目标
给出序列：

### 4.4.2 padding、prompt 和无效目标不是同一个概念
padding token 在 batch 对齐时出现，它通常不应贡献 loss；

### 4.4.3 一个带边界检查的实现
下面的实现假定 labels 是与输入序列等长的原始 token 序列，-100 表示不计入损失。

### 4.4.4 loss 能下降，不代表目标正确
一个常见故障是 loss 下降得很快，生成却出现重复、复制输入或对模板变化极其敏感。

## 4.5 Mask：先规定语义，再规定形状
上一节的 loss mask 决定哪些目标 token 参与监督；

### 4.5.1 causal mask 的含义
先看长度为 3 的序列 A, B, C。每个位置可以使用自己和之前的 token，不能读取后面的 token：

### 4.5.2 key mask 和 query mask 的职责不同
假设一个 batch 中有两条长度不同的序列，短序列末尾用 padding 补齐。

### 4.5.3 手写 attention：适合解释，不一定适合部署
先只追踪一个 query。令 head dimension $d=2$，query $q=[1,0]$；

### 4.5.4 使用 PyTorch 的融合算子
PyTorch 2.15 的 scaleddotproductattention 文档将该 API 标为 beta，并说明后端会按输入和设备选择。

## 4.6 Multi-Head Attention：从线性投影到轴的合并

### 4.6.1 为什么要拆成多个 head
一个 hidden 表示可以通过不同的 query、key、value 投影，在不同子空间中寻找关系。

### 4.6.2 一个最小但完整的实现
下面的类依赖前文定义的 manualattention；

### 4.6.3 GQA 和 MQA 改变的是 K/V 的头数
标准多头注意力（MHA）使用相同数量的 query head 和 key/value（K/V）head。

## 4.7 位置编码与增量解码：位置是 cache 契约的一部分

### 4.7.1 位置编码不是一个可以随意替换的装饰
attention 本身只比较 token 表示，不知道 token 的先后顺序。

### 4.7.2 RoPE 的几何直觉
先看第一个二维子空间（频率索引 $j=0$）：取位置 $i=1$、head dimension $d{\mathrm{head}}=2$、RoPE base 为 $10000$。

### 4.7.3 位置外推不能只改一个常数
把 maxpositionembeddings 改大，或把 RoPE base 改成另一个数，并不自动等价于支持更长上下文。

## 4.8 采样：从 logits 到下一个 token
前面的 attention 与位置计算形成每个位置的 logits；

### 4.8.1 logits、probability 和 log probability
模型输出 logits $[B,V]$。例如 $[2,1,0]$ 表示三个候选 token 的相对分数，还不是概率；

### 4.8.2 一个边界明确的 top-k/top-p 实现
实现 top-k 时使用 topk 返回的索引，而不是用“低于第 k 大值就屏蔽”的阈值，可以保证在并列 logits 时最多保留 k 个 token。

### 4.8.3 greedy、temperature 和随机种子
greedy 选择最大 logit，对重复和确定性调试很有用，但不等于质量一定最高。

### 4.8.4 生成循环的状态比一个采样函数复杂
真正的生成过程还要维护已生成序列、attention mask、KV cache、结束状态和最大长度。

## 4.9 从 token log probability 到 DPO loss

### 4.9.1 序列 log probability 必须只统计目标 token
假设 prompt 后要生成两个 token。第一个 token 的条件概率是 $0.8$；

### 4.9.2 DPO 比较的是相对 reference 的偏好
DPO 需要比较同一个 prompt 下的一条偏好回答（chosen）和一条较差回答（rejected），并扣除参考模型（reference）原本就存在的偏好。

### 4.9.3 prompt mask 是偏好数据的关键
如果 chosen 和 rejected 共享同一个 prompt，比较 prompt 部分的 log probability在理想情况下会抵消；

## 4.10 归一化和 MLP：简单模块也有精确边界
采样与 DPO 从输出分布讨论“模型给 token 多大分数”；

### 4.10.1 LayerNorm 和 RMSNorm 处理的对象不同
用向量 $x=[1,3]$、缩放参数 $\gamma=[1,1]$、偏置 $\beta=[0,0]$ 做近似计算，并暂时忽略很小的 $\epsilon$。

### 4.10.2 SwiGLU 不只是把 GELU 换成 SiLU
先看一个可手算的小配置：输入 $x=[1,2]$，三个线性投影都设成二维单位矩阵。

## 4.11 Debug：把“这里错了”变成可验证的定位过程
前面已经给出可手算的目标与一组最小模块；真实面试还会追问实现为何异常。

### 4.11.1 先分类症状
读训练或推理代码时，可以先把现象归入几类：

### 4.11.2 一个有问题的训练步骤
下面保留一个故意不完整的反例，只用于识别省略的接口假设，不应作为训练实现运行：

### 4.11.3 用不变量而不是 print 海量张量
有效的 debug 输出应当围绕不变量：

### 4.11.4 最小复现要保留触发条件
一个好的最小复现不是把完整训练工程复制到另一个目录，而是保留导致错误的最小状态：

## 4.12 数值稳定性：正确的公式仍可能得到错误的浮点数

### 4.12.1 softmax 的稳定形式
取 logits $[1000,999,998]$。

### 4.12.2 mask 的最小值不是逻辑修复
常见代码会把屏蔽位置填成 -1e9。这个数在 float32 中看起来足够小，但在 float16、bfloat16 或不同算子中未必是合适的表示。

### 4.12.3 NaN 排查要保留第一个异常点
loss NaN 可能在很早的 logits、attention score 或梯度中产生，直到 reduction 后才被看见。

### 4.12.4 混合精度改变的是数值路径，不是模型目标
autocast 可以让适合低精度的算子使用 fp16 或 bfloat16，同时让部分敏感操作保持更高精度。

## 4.13 内存和复杂度：把一行 matmul 放回资源账本

### 4.13.1 attention 为什么随序列长度变贵
先看分数矩阵会怎样变大。固定 batch、head 数和 headdim，把序列长度从 $T=1024$ 增到 $T=2048$，矩阵的行数和列数都扩大两倍，score 元素数因此变成 $4$ 倍。

### 4.13.2 KV cache 的估算
先用一组数字估算一次完整缓存：batch 大小 $B=1$，模型有 $L=24$ 层，每条序列缓存 $T=2048$ 个 token，每层有 $H{\mathrm{kv}}=8$ 个 K/V head，每个 head 宽度 $d=128$，每个元素占 $b=2$ 字节。

### 4.13.3 不同的节省方式解决不同瓶颈
- view/expand 主要避免不必要的数据复制，但不会减少算子真正需要访问的逻辑元素。

### 4.13.4 向量化 token accuracy
下面是一个典型的逐 token 统计。labels 为 -100 的位置不参与分母：

## 4.14 训练与评估模式：状态改变必须显式发生

### 4.14.1 train、eval、no_grad 的三个层次
model.train() 和 model.eval() 是模块行为的切换，典型影响包括 dropout 和 batch normalization。

### 4.14.2 梯度累积的缩放
如果每次设备只能容纳 microbatch，而目标 effective batch 更大，可以累积若干次梯度：

## 4.15 评估小模块：正确性要有参考答案
调试和优化都需要可比较的正确性基线。测试不必一开始就跑大模型；

### 4.15.1 先测形状和不变量
模型小模块的第一层测试不需要大数据，可以覆盖：

### 4.15.2 用小尺寸 reference 检查优化实现
对 attention，可以用 manualattention 作为小尺寸 reference，再和融合算子比较：

### 4.15.3 属性测试比单个示例更有力量
一个 top-k 测试可以检查“返回的概率支持集不超过 k”；

### 4.15.4 极小数据的手算测试
在损失测试中，可以构造一个只有两个有效目标的 batch，手动计算两个负对数概率的平均值，再与实现比较。

## 4.16 一个完整的 attention debug 案例
假设某个 decoder 在全量前向时输出正常，改成 KV cache 后，生成前几个 token 一致，长度变长后逐渐分叉。

## 4.17 代码质量：清楚地表达取舍

### 4.17.1 正确版本和优化版本要分层
在现场写 attention 时，先写一个显式的 score、mask、softmax、加权求和版本，便于检查形状和语义。

### 4.17.2 变量名应当携带语义
qlen、kvlen、headdim、completionmask、referencelogps 比 x1、x2、mask 更有价值。

### 4.17.3 错误信息也属于程序接口
与其让一个后续 matmul 抛出“尺寸不匹配”，不如在模块入口说明 q、k、v 的预期维度和实际维度。

## 4.18 练习：把一个小模块写完整

### 4.18.1 练习一：实现 masked mean
给定 values [B, T, D] 和 mask [B, T]，只对有效 token 求平均。

### 4.18.2 练习二：实现 token budget 的截断
截断对 prompt、completion 和监督标签的影响不同。

### 4.18.3 练习三：对比全量与 cache
构造一个小 decoder，在相同权重下分别执行：

## 4.19 如何安排准备：从手写到解释
准备 coding 面试不应只有刷题数量，也不应每天机械抄一段 attention。

## 4.20 资料与证据边界
本章的 API 语义和工程建议分别来自不同等级的资料，不能混成一个“权威结论”。

## 4.21 结语：能运行只是起点
大模型 coding 的核心能力，可以浓缩成一条完整的程序链：

## 本章面试题
8 道题，每题含问题与回答要点；覆盖岗位/材料证据、技术推导与反例、行为/表达和计划决策边界。
