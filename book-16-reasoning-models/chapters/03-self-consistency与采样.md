# 第 3 章：Self-Consistency 与采样

[上一章讨论了 CoT 如何提供中间状态](02-chain-of-thought.md)。本章继续问一个更具体的问题：如果一次 CoT 可能在某一步出错，能不能对同一道题生成多条不同路径，再利用它们之间的共识降低偶然错误？

Self-consistency 的答案是：在一定条件下可以。它先用随机采样生成多个候选，再抽取并归一化每条候选的最终答案，最后通过多数投票、加权投票或外部 verifier 选择结果。

这个方法看起来像“多做几遍题”，实际上包含多个容易被忽略的系统问题：

1. 采样参数决定候选分布，而不是只决定文字风格。
2. 多条路径可能高度相关，表面不同但共享同一个错误。
3. 答案抽取和等价形式归一化会改变投票结果。
4. pass@k 只说明候选集合里可能存在正确答案，不说明系统能选中它。
5. 候选数量增加会增加 token、延迟、队列压力和验证成本。
6. 即使整体平均有所提升，简单题、困难题或高风险切片仍可能回退。

先用水箱题手算“生成—抽取—投票”，再把同一套流程放进合同付款助手，检查证据、失败和成本。读完这一章，你应该能向面试官解释：为什么多采样可能帮忙、什么时候多数票会一起错，以及如何证明线上交付真的变好了。

## 3.0 本章导读与资料边界

### 3.0.1 本章的资料与证据边界

Self-consistency 的核心方法来自 [Wang 等人的原始论文](https://arxiv.org/abs/2203.11171v4)：对同一问题采样多条推理路径，再聚合最终答案。论文在当时的 UL2、GPT-3、LaMDA 和 PaLM 等模型、指定算术与常识基准上报告了收益；主要实验使用每题 40 条候选并重复运行。它证明的是那些模型和评测协议中的结果，不是“所有模型多采样都会更准”。pass@k 的评估口径来自 [HumanEval 代码生成研究](https://arxiv.org/html/2107.03374v2)。

temperature、top-k 和 top-p 的算法含义参考采样论文与 [Transformers 官方生成文档](https://huggingface.co/docs/transformers/main_classes/text_generation)（访问日期：2026-12-03）。Transformers 将 greedy 和 sampling 分成不同生成路径；使用该框架时，需启用 `do_sample=True` 才会按概率抽样。具体默认值、参数支持范围和处理顺序会随框架、版本及服务接口变化；复现实验要记录实际生效的完整配置，而不能只报 temperature。

论文结果是在特定模型、数据集、采样参数和答案解析协议下获得的。不能把一个论文中的最佳 k、temperature 或准确率直接搬到另一个模型和业务上。官方框架文档可以说明参数如何截断或重排 token 分布，但不能说明某个模型在真实任务上一定更可靠。

2026 年一篇 arXiv 预印本在 GPQA Diamond 的 198 道题和 Qwen2.5-7B、Llama-3-8B 两个小模型上观察到：64 条候选做多数投票后，单题准确率在多数题目上下降，虽然总体平均准确率略有上升。[论文](https://arxiv.org/abs/2608.11403) 的结果受模型、基准和实验协议限制；这里借它提醒读者看题型切片和单题变化，不把它推广成“多数投票通常有害”。

本章中的代码是教学构造。它用预先写好的候选、分数和 token 数模拟采样结果，用于解释聚合和成本，不代表真实模型的概率校准或线上性能。

### 3.0.2 先看一个投票例子

沿用上一章的水箱题：每分钟进水 5 升、流出 3 升，水量净增加 20 升，需要多久？先算净流入是 5−3=2 升/分钟，再算 20÷2=10 分钟。系统从同一个模型得到四条候选：

~~~text
路径 1：步骤正确，答案 10 分钟
路径 2：步骤正确，答案十分钟
路径 3：中间计算错，答案 12 分钟
路径 4：步骤正确，答案 10.0 分钟
~~~

| 路径 | 候选末尾的答案 | 归一化结果 |
| --- | --- | --- |
| 1 | 10 分钟 | 10 分钟 |
| 2 | 十分钟 | 10 分钟 |
| 3 | 12 分钟 | 12 分钟 |
| 4 | 10.0 分钟 | 10 分钟 |

如果题目约定单位为分钟，四条候选归一化后是 10、10、12、10，多数投票会选 10。这里真正投票的是答案字段，不是整段解释；抽取器和单位归一化做错，票数也会跟着错。10 得了 3 票，说明它在这组候选里最常见，不等于模型找到了三份相互独立的证据。

如果四条路径都把每分钟进水 5 升误当成净流入，四条都会算成 20÷5=4 分钟。投票再稳定也修复不了这个共同误读。合同付款助手也会遇到同类问题：四次都把“计划完成”看成“验收完成”，得到同一个金额仍然是错的。

## 3.1 Self-Consistency 的完整对象

### 3.1.1 小白视角：多次尝试再归纳

人解决难题时可能先写出几种解法，再比较结果。模型版也是这个顺序：

1. 对同一个输入生成多个候选。
2. 从每个候选中抽取最终答案。
3. 把等价答案合并。
4. 统计频次或分数。
5. 交付聚合后的结果。

例如水箱题可以先生成 4 份候选，抽取四个“最终用时”，再把“十分钟”和“10 分钟”统一成同一个答案后投票。模型没有因此重新训练；系统只是把一次请求换成了多次生成与一次聚合。[Wang 等人](https://arxiv.org/abs/2203.11171v4)在当时的模型和算术、常识基准上报告了提升，不能据此推断其他模型、任务和预算都会获益。

### 3.1.2 专家视角：候选集合

工程上，每个候选最好像一条可审计的记录。合同付款助手处理一笔付款时，可以保存：模型原文、抽取的金额、证据页码、验证分数和 token 数。比如合同约定 4 个里程碑、每个 2.5 万元，但验收记录只确认 3 个完成；应付金额是 7.5 万元，不是按计划总额算出的 10 万元。助手必须找到“已验收 3 项”这条证据，不只是会不会算乘法。

把第 i 个问题的候选记为一组记录后，可以用下面的符号表示：

~~~math
\mathcal{C}_i=
\left\{(z_{ij},\hat y_{ij},s_{ij},T_{ij})\right\}_{j=1}^{K_i}
~~~

其中：

- z_ij 是第 j 条推理轨迹；
- y_hat_ij 是从轨迹中抽取的最终答案；
- s_ij 是可选的 verifier、规则或模型分数；
- T_ij 是该候选使用的 token 或等价计算量。

聚合器接收的是候选集合，不只是答案字符串。上线排查时，至少要能回看原文、抽取值、归一化值和失败原因；否则看到“多数选了 10 万元”，却无法判断是多数候选都读错了验收记录，还是 parser 把金额抽错。

### 3.1.3 多路径不是多模型

同一个模型、同一个 prompt、不同随机数，可能走出不同 token 路径；但它们仍共享模型参数、知识缺陷、系统提示和输入材料。付款助手每次都看同一页合同，因此重复采样不会凭空增加合同证据。换 prompt、工具或模型可能带来互补信息，但也会增加变量和成本，必须单独验证。

如果需要真正互补的候选，可以改变提示、解法顺序、工具、模型或搜索策略，但每种变化都会增加实验变量和系统成本。

## 3.2 从 logits 到候选：随机性如何产生

### 3.2.1 Greedy decoding

还是看水箱题。当模型准备补全“20 ÷ 2 =”时，它会给词表中的下一个 token 分配分数。Greedy decoding 每一步都拿分数最高的 token；如果模型和输入完全相同，通常会重复同一路径，因此适合做稳定基线，不适合作为制造多条候选的办法。

用符号写就是：

~~~math
v^*=\arg\max_{v\in\mathcal{V}}l_v
~~~

这里的 \(l_v\) 是 token \(v\) 的分数，\(\mathcal{V}\) 是所有可能 token。greedy 只决定当前一步；前一步选出的 token 会成为后一步的上下文，因此一次早期选择也可能改变后续整条回答。

### 3.2.2 Temperature

temperature 是抽样前调整 token 分布的旋钮，不是“让模型多想几步”的开关。比如当模型对“10”明显比“12”更有把握时，低温度会让这种偏好更集中；高温度会给较低分 token 更多机会，让后续路径更容易分岔，但也可能把回答带离正确步骤。

数学上，温度 \(\tau\) 把每个 token 的分数缩放后再归一化：

~~~math
p_v(\tau)=
\frac{\exp(l_v/\tau)}
{\sum_{u\in\mathcal{V}}\exp(l_u/\tau)}
~~~

这里要求词表非空、logits 是有限数，而且 \(\tau>0\)。\(\tau=0\) 不能代入这个公式；具体服务可能拒绝它，也可能另设特殊行为，所以应查当前接口并记录实际配置。\(l_v\) 是 token 的原始分数，\(p_v\) 是调整后的概率：

- tau 较小，概率更集中在高分 token，候选通常更相似；
- tau 较大，低分 token 有更多机会，候选可能更分散；
- tau 过大时，推理可能从合理路径发散。

这些是分布变化的方向，不代表某个温度在目标任务上一定最好。temperature 改变的是下一 token 怎么抽，不会自动补上缺失的事实或检查计算。

### 3.2.3 Top-k

假设当前一步词表很大，模型只愿意考虑最有可能的前 40 个 token。Top-k 就是每一步都先截到最高分的 k 个 token，再从留下的 token 抽样；它限制的是“下一步有哪些 token 能被抽到”，不是“整条答案要生成几个候选”。

形式化地，保留的集合是：

~~~math
\mathcal{V}_k=
\left\{v:\;v\text{ 属于 logits 最高的 }k\text{ 个 token}\right\}
~~~

这里的 k 是正整数，不超过词表大小。k 过小会过早删掉可用选项；k 过大则让更多低概率 token 留在池子里。实际生成还要启用抽样；如果走 greedy 路径，调 top-k 不会因此自动得到多条随机答案。

### 3.2.4 Top-p 或 nucleus sampling

Top-p 也会先截掉低概率 token，但它不固定留下多少个。模型对“10”很确定时，可能只留少数 token；模型在某一步犹豫时，留下的集合会更大。这有点像按现场候选概率决定名单长度，阈值固定，名单大小随上下文变。

具体做法是按概率从高到低排列，取累计概率第一次达到 \(p\) 的最短名单：

~~~math
\mathcal{N}_p=
\left\{v_{(1)},\ldots,v_{(m)}\right\},
\qquad
\sum_{j=1}^{m}p_{(j)}\ge p
~~~

这里的概率来自合法的非空分布，且 \(0<p\le 1\)。当分布很集中时，名单短；分布比较平时，名单长。该规则只说明候选 token 如何截断，不说明多条路径最后会不会给出互补答案。

[Holtzman 等人的 nucleus sampling 研究](https://arxiv.org/abs/1904.09751v2)以开放式文本生成中的重复退化和不可靠长尾为问题动机，并在其 GPT-2/WebText 设置下评估截断采样；这些结果说明解码选择会影响该类生成文本，不证明 top-p 能普遍提升数学或代码推理正确率。

### 3.2.5 参数的组合关系

实际的生成调用会组合多个设置，但先后顺序和边界处理由具体 runtime 决定。[Transformers 当前生成文档](https://huggingface.co/docs/transformers/main_classes/text_generation)还列出 min-p、typical-p、top-h、epsilon/eta 等过滤参数；这些方法的阈值含义不同，不能只按名字互换。min-p 的提出论文报告了特定任务上的收益，后续复核对其普遍优势提出了不同结论，所以这里把它列作可比较的参数，不写成默认更优方案。[原始研究](https://arxiv.org/abs/2407.01082v8)；[复核论文](https://arxiv.org/abs/2506.13681v2)。复现实验至少要记录：

1. 模型版本和 tokenizer。
2. temperature。
3. top-k、top-p 和是否启用各自的截断。
4. 最大新 token 数和停止 token。
5. 随机种子、批处理方式和并发方式。

只记录“temperature=0.7”而不记录其他参数，通常不足以复现候选分布。

## 3.3 多样性不是越高越好

### 3.3.1 答案多样性

水箱题的四份回答可能分别写成“10 分钟”“十分钟”“10.0 分钟”和“12 分钟”。如果按原始字符串数，有 4 种写法；按任务规则归一化后只有 2 个答案。此时答案多样性是 2/4，也就是四条候选中有一半落在不同答案上。

把答案归一化函数记为 \(\nu\)。如果评估集有 \(N\) 道题，第 \(i\) 题有 \(K_i\) 条可解析候选，可以把这个比例在各题上求平均：

~~~math
D_{\mathrm{ans}}=
\frac{1}{N}\sum_{i=1}^{N}
\frac{\left|\left\{\nu(\hat y_{ij})\right\}_{j=1}^{K_i}\right|}{K_i}
~~~

这个指标要求 \(N>0\)，而且每道题至少有一条可解析候选。解析失败应单独报告，不能偷偷塞进分母或当成一个新答案。多样性太低，候选可能只是在重复同一答案；多样性太高，也可能是格式或推理已经发散。它是排查线索，不是正确率。

### 3.3.2 轨迹多样性和答案多样性不同

水箱题里，一条轨迹先算净流入，另一条把 20 升逐分钟列出来，文字不同但都得到 10 分钟；相反，两条几乎相同的轨迹可能都误把进水速度当成净流入。答案多样性适合判断投票票型，轨迹差异适合进一步查解法是否互补。两者都不能单独证明路径彼此独立。

可以额外统计：

- 不同答案的比例；
- 中间关键变量的差异；
- 步骤顺序的差异；
- 工具调用的差异；
- 轨迹之间的 token 或 embedding 相似度。

没有一种相似度能完整代表“独立思考”。指标应与任务结构结合。

### 3.3.3 相关错误

合同助手的四个候选都读同一份验收记录。如果它们共同把“计划完成 4 项”当成“验收完成 4 项”，就算每次计算金额的文字都不同，也可能一起给出错误结果。造成相关性的不是相同措辞，而是候选共享了错误前提。

把这个共享前提记成 \(q\)，多条答案就应放在给定该前提的条件下看：

~~~math
p(\hat y_{i1},\ldots,\hat y_{iK}\mid q)
~~~

如果所有候选都共享 \(q\)，增加 \(K\) 可能只是反复生成同一类错误。Self-consistency 的收益不仅取决于候选数量，还取决于单次候选质量、答案分布以及错误是否容易一起出现。

### 3.3.4 理想独立模型下的多数概率

先做一个理想化手算：单条候选正确概率假设为 0.6，且每条候选互相独立。生成 3 条时，至少 2 条正确的概率是 0.6×0.6×0.4×3 + 0.6×0.6×0.6 = 0.648；比只生成 1 条的 0.6 高。这个前提很强，只用来说明“独立的偶然错误”为什么可能被投票抵消。

一般地，若候选数 \(K\) 是奇数，单条候选正确率为 \(p\)，理想模型下多数正确的概率是：

~~~math
P_{\mathrm{maj}}=
\sum_{j=(K+1)/2}^{K}
\binom{K}{j}p^j(1-p)^{K-j}
~~~

当 \(p>0.5\) 时，这个独立模型里的多数票随候选数增加而更可能正确；当 \(p<0.5\) 时，多采样反而会让错误多数更稳定。真实候选共享模型和输入，通常不能当作独立硬币，所以这个公式不能直接预测线上表现。

### 3.3.5 候选质量的混合分布

采样可能同时产生容易题的高置信候选和难题的低质量候选。整体平均多样性会掩盖某个关键切片的候选崩溃。因此应按题型、难度、输入长度和是否需要工具分层统计。

候选池往往不是同一种质量的独立样本：模型可能大部分时候给出可靠答案，少量时候进入错误模式，或者不同难度混合后呈现多峰分布。分析时应记录每个候选的答案等价类、失败类型和评分分布，而不是只看平均正确率。若高质量候选只占少数，投票可能被低质量多数覆盖，此时加权选择或独立验证器更值得研究。

## 3.4 答案抽取与等价类归一化

### 3.4.1 为什么抽取会改变实验结论

Self-consistency 不直接对整段自然语言投票，而是对抽取后的答案投票。如果抽取器把中间数字当成最终答案，或者把等价答案分成不同字符串，投票结果就会偏离模型实际候选。

推荐使用明确的输出协议：

~~~text
推理：
净流入速度为 2 升/分钟。
时间为 20 / 2 = 10 分钟。

最终答案：10 分钟
~~~

协议的作用是降低解析歧义，不是提高模型知识。

### 3.4.2 抽取器的失败类型

常见失败包括：

1. 输出没有最终答案标记。
2. 过程里出现多个数字。
3. 同时给出条件答案和无条件答案。
4. 单位在正文，数字在末行。
5. 分数、百分比和小数混用。
6. 中文数字、阿拉伯数字和 LaTeX 混用。
7. 多选题同时写出选项字母和解释。

每种失败都应有独立计数。不能把所有解析失败都归因于采样策略。

### 3.4.3 数值和单位归一化

水箱题里的“10 分钟”和“600 秒”只有在任务允许单位换算时才等价；“10 分钟”和“10 升”不能合并。归一化先根据任务规则处理数值和单位，再比较结果。下面四种写法在这个题目里表示同一个数：

~~~text
42
42.0
答案是 42
四十二
~~~

但“42 秒”和“42 分钟”绝不应被简单合并。归一化必须把数值、单位、精度和题目约束一起考虑。

若答案允许近似值，可以解析数值，再按任务规定的容差比较：

~~~math
\mathrm{Match}(a,b)=
\mathbb{1}\left[|a-b|\le \epsilon_{\mathrm{abs}}
\lor
\frac{|a-b|}{\max(1,|b|)}\le\epsilon_{\mathrm{rel}}\right]
~~~

epsilon_abs 是绝对误差阈值，epsilon_rel 是相对误差阈值。不同任务的阈值不能随意复用。

### 3.4.4 答案等价类

归一化可以先把“十分钟”“10 分钟”和“10.0 分钟”映射到一个答案类别。更一般地，把所有任务语义等价的答案归在一起：

~~~math
[a]=\left\{b:\;b\text{ 与 }a\text{ 在任务语义下等价}\right\}
~~~

投票应该在等价类上进行，而不是在原始字符串上进行。等价关系必须由任务规则、符号系统或人工协议定义；不能把模型的相似度分数直接当成数学等价。

## 3.5 聚合方法

### 3.5.1 Majority vote

水箱四条候选归一化后是 10、10、12、10，逐个计数，10 有 3 票，12 有 1 票，所以多数投票选择 10。系统只统计答案频次，不会检查每条计算过程。

把“选票数最多”写成公式是：

~~~math
\hat y_i^{\mathrm{maj}}
=
\arg\max_{a}
\sum_{j=1}^{K_i}
\mathbb{1}\left[\nu(\hat y_{ij})=a\right]
~~~

候选集合必须非空，即 \(K_i>0\)。如果最高票数并列，结果不是唯一答案，要用下一节定义的平票策略。多数投票便宜、实现简单；它不检查步骤，也可能在少数正确、多数错误时失败。

本文沿用 self-consistency 文献中常见的用法，把 majority vote 定义为选择最高频答案；它可以只是相对多数，不要求某个答案严格超过总票数的一半。比如 4 条候选里某个答案拿 2 票、其他答案各 1 票，系统仍会选它；这表示它比其他答案更常见，不表示它获得了绝对多数。

### 3.5.2 平票处理

比如 4 条候选中 10 分钟和 12 分钟各有 2 票，系统没有唯一赢家，必须预先定义下一步：

- 增加一个候选；
- 交给 verifier；
- 选择分数更高的答案；
- 返回不确定状态；
- 使用固定但可审计的 tie-break。

随机选择会使结果难以复现；默认选第一个答案会引入候选顺序偏差。

### 3.5.3 Weighted vote

有些系统不只数票，还参考程序测试、字段规则或 verifier 分数。后文 `distractor_math` 例子中，111 得 3 票但分数合计为 1.12；12 只有 2 票，分数合计为 1.79。加权投票会选 12，但前提是分数来自可靠且可比较的评分规则。

一种实现方式是把同一答案的候选分数加起来：

~~~math
\hat y_i^{\mathrm{w}}
=
\arg\max_a
\sum_{j=1}^{K_i}
s_{ij}\,
\mathbb{1}\left[\nu(\hat y_{ij})=a\right]
~~~

s_ij 可以来自程序测试、规则检查、verifier 或经过校准的置信度。未经校准的 log probability 可能偏好短答案、常见措辞或高频格式，不应直接视为正确概率。
s_ij 至少应为有限数；若把它解释为置信度，通常还要约定非负或 \([0,1]\) 范围。分数范围不是加权公式自动提供的，而是评分器协议的一部分。候选集合为空或所有候选分数都无效时，加权结果应返回不可用，而不是人为补一个零分答案。

### 3.5.4 Verifier rerank

也可以让 verifier 逐条检查候选内容或外部测试，再选分数最高的一条。代码任务中可以运行测试；付款任务中可以核对证据页码和金额。选择逻辑可以写成：

~~~math
j^*=\arg\max_{j\in\{1,\ldots,K_i\}}s_{ij},
\qquad
\hat y_i=\hat y_{ij^*}
~~~

多数投票只看答案频次；rerank 还看候选内容或外部测试。它可能救回少数正确候选，也可能被 verifier 偏差带偏，所以仍需单独评估。

### 3.5.5 聚合器也需要评估

不能只评估候选生成模型。应单独测：

[第十章 Reasoning 评估](10-reasoning评估.md)负责更完整的任务、切片和不确定性设计；本节强调聚合器自身的错误需要与候选生成错误分开测。

1. 抽取器是否读对答案。
2. 归一化器是否合并等价形式。
3. 投票器是否处理平票。
4. weighted vote 是否使用了校准分数。
5. verifier 是否覆盖关键边界。

聚合器的错误可能让一个本来有正确候选的系统最终交付错误结果。

## 3.6 Pass@k 与最终选择准确率

### 3.6.1 Pass@k 测量什么

设代码生成任务为同一道题准备了 5 份候选，其中 2 份通过测试。如果从这 5 份里随机抽 2 份，抽到至少一份通过测试的概率是 0.7。这个数字描述候选池里“有好答案可选”的机会，不代表线上程序知道哪两份通过。

一般记候选总数为 \(n\)，其中通过任务测试的有 \(c\) 个。随机抽取 \(k\) 个且不放回，至少取到一个正确候选的估计是：

~~~math
\mathrm{pass@}k
=
1-\frac{\binom{n-c}{k}}{\binom{n}{k}}
~~~

直观算法是“1 减去 k 个全都失败的概率”。5 份候选里有 3 份失败，随机抽 2 份都失败的组合占 3/10，所以 pass@2 = 1−3/10=0.7。HumanEval 论文给出该无放回估计，并指出直接经验频率会有偏差。它是离线候选池的指标；服务还需要 parser、测试器或 verifier 把正确候选找出来。

这个式子要求 \(n\) 是正整数、\(0\le c\le n\)、k 是正整数且 \(k\le n\)。当 \(c=0\) 时结果为 0；当 n-c 小于 k 时，分子组合数为 0，估计值为 1。它测量的是候选集合的潜力：只要知道哪些候选正确，就能判断集合里是否包含解。线上选择阶段通常并不知道 c，因此不能在生成时用真实 c 代替 parser、测试器或 verifier。

### 3.6.2 Pass@k 不等于系统成功率

线上系统通常不知道 c，也不知道哪个候选正确。它还必须依赖答案 parser、投票器、verifier 或测试器选择候选。因此要区分候选集合指标和实际交付指标：

| 指标 | 回答的问题 | 需要什么判定 | 不能单独说明什么 |
| --- | --- | --- | --- |
| pass@k | 候选集合中是否至少有一个正确答案 | 候选正确性标记；通常离线由测试器或参考答案给出 | 线上选择器能否找到该候选 |
| majority accuracy | 最高频归一化答案是否正确 | parser、归一化规则和投票平票策略 | 候选中是否还存在正确答案却被漏选 |
| rerank accuracy | verifier 是否选中正确候选 | 候选评分与选择规则 | 评分是否校准、候选生成成本是否合算 |
| execution success | 代码或工具动作是否满足外部约束 | 执行环境、测试、权限和成功事件定义 | 测试未覆盖输入上的普遍正确性 |

如果 pass@10 很高但 rerank 很差，系统仍然不能可靠交付。

### 3.6.3 pass@1 与单次准确率

对每道题只生成一个候选时，pass@1 与单次候选正确率在任务定义一致的情况下接近；当 n 大于 1 时，pass@1 的估计可以表示候选集合中正确比例，但它仍不是最终聚合准确率。

### 3.6.4 评估脚本的边界

代码任务中，测试集覆盖不足会让 pass@k 高估真实正确率；数学任务中，答案解析器可能把格式错误掩盖；开放任务中，是否“正确”本身可能依赖人工协议。任何 pass@k 数字都必须与测试集、解析器和允许工具一起报告。

## 3.7 成本、延迟与候选数量

### 3.7.1 Token 成本

水箱题里 4 条候选分别用了 58、54、46、61 个 token，光生成就用了 219 个 token。这个数还没算重复输入、答案解析、验证器调用和服务固定开销，所以它是资源账本的一项，不等于货币账单。

对评估集中的请求，把每条候选 token 加起来，可以得到生成量的简单统计：

~~~math
C_{\mathrm{sample}}
=
\sum_{i=1}^{N}\sum_{j=1}^{K_i}T_{ij}
~~~

真实成本还包括输入重复、模型调用固定开销、验证器、工具执行、缓存、GPU 时间和失败重试。

[第七章推理时计算扩展](07-test-time-compute-scaling.md)会比较策略的质量—预算曲线；本章先把候选采样、选择和验证的账目拆开，避免将 token 数直接当作货币或端到端成本。

### 3.7.2 延迟不一定线性

在串行调用中，K 个候选可能使首个结果等待时间近似增加 K 倍；在批处理或并行调用中，总 wall-clock 延迟可能接近最长候选，但 GPU 峰值显存、队列和吞吐压力会增加。

因此要同时记录：

- 单请求总 token；
- 首 token 延迟；
- 最终结果延迟；
- P95/P99；
- 并发下的队列等待；
- 验证器和工具的额外时间。

### 3.7.3 单位成功成本

假设同一批请求共消耗 1000 个 token，最终有 4 个请求通过业务成功判定，可先记作“250 token / 成功请求”。这个单位方便对照方案；若系统还调用 verifier、计算器或搜索服务，也要把这些成本按同一口径计入。

一般地，在固定评估窗口内可用总成本除以成功请求数：

~~~math
C_{\mathrm{correct}}
=
\frac{\sum_{i=1}^{N}C_i}
{\sum_{i=1}^{N}\mathbb{1}[\mathrm{Success}_i=1]}
~~~

这里的 \(C_i\) 应是同一成本单位下的非负请求成本，且成功样本数必须大于 0；如果评估窗口一次都没有成功，单位成功成本是未定义的，不应记录成 0。若要比较不同方案，还要固定评估窗口和成功判定。 如果采样让准确率提高，但单位成功成本变成数倍，是否值得取决于业务中一次错误的代价。

### 3.7.4 候选数量的边际收益

如果把候选数从 4 加到 5，准确率只提高一点，而 token 与验证成本继续增加，就要评估这一个候选是否值得。把用 \(K\) 个候选时的准确率记为 \(A(K)\)，前后差值就是：

~~~math
\Delta_K=A(K+1)-A(K)
~~~

当 Delta_K 接近 0，而成本和延迟继续上升时，应停止增加候选。更重要的是在困难切片上单独计算 Delta_K，因为总体平均可能掩盖高风险样本没有改善。

## 3.8 早停与自适应采样

### 3.8.1 固定 K 的问题

固定 K 对所有问题使用相同计算量，简单题浪费预算，难题可能仍然不够。它还会让服务成本随流量直接放大。

固定候选数 K 对简单题浪费预算，对困难题又可能不够。更好的策略是先设最低 K 和最高 K，在候选共识、验证器结果或新证据触发时提前停止，在无进展或验证失败时有限增采样。评估要同时报告平均调用数、尾延迟和不同难度切片的成功率，避免只比较一个固定 K 的峰值。

### 3.8.2 根据共识早停

如果前几条候选已有明显领先，可以考虑少生成一些。但在合同付款任务里，4 个候选都引用了同一条错误验收记录时，票数领先没有意义。安全的早停至少要同时看答案冲突、证据是否通过独立检查，以及这类规则在留出集上是否校准。

只把领先答案和第二名的票数差记作一个简单信号：

~~~math
\Delta_{\mathrm{vote}}=n_1-n_2
~~~

票差大不代表正确概率高。候选高度相关时，共识可能是共同错误；高风险题还应要求独立 verifier 或工具检查。上面的 GPQA Diamond 预印本也报告，便宜的一致率门槛未能挽回该实验中的多数投票回退，因此早停策略不能只凭直觉上线。

### 3.8.3 验证失败触发增采样

一种常见策略是先生成少量候选，再按失败类型采取不同动作：答案格式不合规时修正 parser 或输出协议；候选彼此冲突时可以增加候选；合同缺少验收证据时应检索原文或请求补充，而不是让模型继续猜。只有把 `valid` 写成可观测的规则，才可以决定何时多采样：

~~~math
K_i=
\begin{cases}
K_{\mathrm{base}}, & \mathrm{valid}(C_i)=1\\
K_{\mathrm{base}}+\Delta K, & \mathrm{valid}(C_i)=0
\end{cases}
~~~

valid 需要由可观测规则定义，不能只使用模型自报的“我已经检查过”。

### 3.8.4 自适应采样的风险

如果系统只在看起来容易的请求上停止，难题样本可能被过早结束；如果模型的置信度不校准，动态策略会把预算分给错误的请求。自适应策略必须在留出的任务切片上评估，而不是根据离线平均分数直接上线。更完整的按难度和反馈分配预算由[第十八章 Adaptive Thinking 与动态预算](18-adaptive-thinking与动态预算.md)展开。

## 3.9 什么时候 self-consistency 有效

### 3.9.1 更适合的任务

self-consistency 更适合：

1. 最终答案可以稳定抽取和归一化。
2. 存在多条合理解法。
3. 单次生成有偶然错误。
4. 单条候选已经明显高于任务的无信息基线，并且错误路径有机会互补；这只是适用线索，不保证聚合有效。
5. 额外延迟和成本可以接受。

数学应用题、逻辑题、结构化选择题和可执行代码候选通常符合这些条件。

### 3.9.2 不适合的任务

以下任务中，盲目投票往往收益有限：

- 开放式创意写作，答案没有唯一等价类；
- 模型对题意有系统性误解；
- 事实需要外部最新数据；
- 候选答案无法可靠解析；
- 低延迟强约束服务；
- 高风险任务没有独立 verifier。

这类任务可能更需要检索、工具、人工评估或明确的拒答，而不是更多随机采样。

这不是说 self-consistency 在所有困难题上都无效。前述 2026 年预印本在 198 道 GPQA Diamond 题上，用 Qwen2.5-7B 与 Llama-3-8B 的 64 条候选做投票，观察到多数题目的单题准确率下降，但总体平均只小幅上升。它提示工程验收要同时看总平均、领域切片和单题回退；结论仅适用于该实验范围，不能外推为所有模型的规律。[论文](https://arxiv.org/abs/2608.11403)

### 3.9.3 少数正确和多数错误

如果正确候选只有一个，错误候选有四个，多数投票很可能选错。此时应让候选接受程序测试、事实比对或过程检查。self-consistency 不是替代 verifier 的理由。

## 3.10 Self-Consistency 与 verifier 的组合

### 3.10.1 组合流程

一个更完整的流程是：

1. 生成多个候选。
2. 解析答案和关键中间字段。
3. 运行规则或工具检查。
4. 用 verifier 过滤明显错误。
5. 对剩余候选投票或重排。
6. 输出答案、证据和不确定状态。

### 3.10.2 先过滤还是先投票

数学题可以先用格式和算术规则过滤；代码题可以先运行测试；文档问答可以先检查引用是否命中原文。先过滤能减少错误候选对投票的影响，但 verifier 运行本身有成本，也可能误删少数正确候选。不同 outcome/process verifier 的训练目标与边界见[第四章](04-verifier与reward-model.md)，节点级评分和搜索结合见[第六章](06-search与tree-of-thought.md)。

### 3.10.3 分数校准

若 verifier 给候选打分，不能只看它把谁排在第一，还要检查分数是否对应真实成功率。例如某类候选平均得分 0.8，长期看是否约有 8/10 通过独立测试？如果分数常常很高但实际没通过，不能把它当作可信置信度来早停或路由。

一种常用的整体校准误差是 Brier score：

~~~math
\mathrm{Brier}
=
\frac{1}{N}\sum_{i=1}^{N}(s_i-o_i)^2
~~~

这里要求 \(N>0\)、\(s_i\in[0,1]\)，并且 \(o_i\) 是 0 或 1。比如预测成功概率 0.8，实际失败，单条误差平方是 0.64；预测 0.8 且通过，误差平方是 0.04。分数越能反映实际成功情况，平均误差越低。评分器即使排序不错，概率校准很差，也可能导致错误的动态预算决策。

### 3.10.4 verifier 的反作用

verifier 偏好格式整齐的候选时，weighted vote 可能选择漂亮但错误的路径；测试集覆盖不足时，代码候选可能针对测试过拟合；答案解析器有漏洞时，采样器可能学会利用格式。验证器应使用隐藏切片、反事实输入和独立实现进行检查。

## 3.11 失败模式与诊断

先看最终结果错在流程哪一步，再决定改什么：

| 看到的现象 | 优先检查 | 常见处理 |
| --- | --- | --- |
| 所有候选都错 | 是否共同误读题意、缺少事实或外部证据 | 补检索/工具、澄清输入或拒答；不要只增加 K |
| 候选里有正确答案，最终仍选错 | parser、答案归一化、投票和平票规则、verifier | 保存候选池并逐层复算选择过程 |
| 正确回答被算成解析失败 | 最终答案协议、单位和格式规则 | 修 parser 或结构化输出，再重跑固定样本 |
| 平均分上升但重要业务切片下降 | 难度、领域、长输入和高风险切片 | 报分层结果；为回退切片加独立检查或停止使用采样 |

### 3.11.1 所有候选都错

原因可能是知识缺失、题意误读、数据污染或任务本身缺少信息。增加 K 只能重复错误，应该改用检索、工具、澄清问题或拒答。

所有候选都错通常不是投票规则的问题，而是候选池没有覆盖正确解。先看 pass@k、候选等价类和失败集合是否集中，再判断是模型知识不足、题目条件缺失、工具不可用还是解码被过早限制。此时增加 K 或调整平票规则收益有限，应改数据、提示、工具或模型，并保留失败样本用于下一轮训练。

### 3.11.2 多数投票错，少数候选对

这是投票器的问题，不一定是生成器的问题。应记录候选集合中是否有正确解，并比较 verifier 是否能够救回少数候选。

多数候选错误而少数候选正确时，多数投票会稳定选错。原因可能是相关错误、共同偏差或某个错误模式更容易生成。系统应记录被投票压掉的正确候选及其验证器分数，研究加权投票、先过滤再投票或独立 verifier 是否能挽救。若少数正确只是偶然，不能据此把每次少数意见都当正确答案。

### 3.11.3 答案抽取错

正确轨迹可能被 parser 读成错误答案。应保存原始响应、抽取片段、归一化结果和解析错误类型。

答案抽取器把正确推理变成错误统计，是实验中最常见的假失败之一。应分别在原始答案、归一化答案和人工复核三层统计准确率，报告解析成功率、解析冲突和无法解析样本。抽取器改动后要重跑固定候选集，否则看起来的提升可能只是解析规则变了。

### 3.11.4 标准化过度

把不同单位、不同条件或不同精度的答案合并，会制造假共识。归一化规则必须绑定任务 schema。

标准化过度会把本不相同的答案合并，例如把不同单位、不同舍入、不同实体或正负号都归一成同一类。每条归一化规则都应保留原始值与规范化理由，对边界样例做人工抽查，并报告合并前后的准确率差异。数学等价、字符串相等和业务等价是不同关系，不能用一个简单正则全部替代。

### 3.11.5 多样性过低

低 temperature、过小 top-k 或过于严格的 prompt 可能让所有候选相同。此时增加 K 主要增加重复成本。

多样性过低时，多个候选其实是同一路径的重复采样：相同提示、相同温度或相同模型偏差会产出高度相似答案。可以检查答案等价类数量、AST 或证据路径重复率、失败集合重叠度，并通过提高采样温度、改变种子、使用不同示例或不同工具路径增加多样性。但多样性必须配合验证器，否则只是引入更多噪声。

### 3.11.6 多样性过高

temperature 过高或 top-p 过大可能引入大量语义无关、格式错误和不可验证候选。此时多数票会被噪声稀释。

多样性过高会让候选分散在大量互不一致的答案上，投票没有稳定多数，验证器也难以覆盖。此时应先检查温度、top-p、提示约束和任务是否过于开放，再考虑降低随机性或增加结构化输出与外部 verifier。多样性与质量要同时报告，不能把答案种类多直接当成推理能力强。

### 3.11.7 verifier 选错

少数正确候选可能得分低，错误候选可能利用评分器偏差得分高。需要独立验证器、人工抽样和隐藏测试。

验证器选错可能来自分数校准差、训练分布偏窄、只偏好某种格式或被候选欺骗。应保留验证器分数、独立测试结果和最终选择，计算选择遗憾，即候选池中存在正确解却未被选中的比例，并用隐藏测试集和对抗负例校准。若验证器不可靠，增加候选数只会放大错误选择。

### 3.11.8 成本失控

候选数量、输出长度和验证调用互相放大。应把总成本拆成生成、解析、验证、工具和重试，而不是只记录模型 token。

成本失控通常不是单次调用贵，而是候选数、重试、工具调用和验证轮数在困难样本上叠加。系统应设置总预算向量、单请求硬上限和停止条件，记录每个候选的边际成本与收益；当候选收益饱和或验证器持续无进展时停止。报告单位成功成本和 p95 延迟，比只报平均 token 更能暴露问题。

## 3.12 评估 self-consistency 实验

### 3.12.1 基线必须清楚

至少比较：

1. greedy direct；
2. greedy CoT；
3. sampling 单候选；
4. majority vote；
5. weighted vote 或 verifier rerank；
6. 工具增强版本。

否则无法知道提升来自采样、CoT、验证器还是工具。

### 3.12.2 同一预算下比较

如果一个方案使用 16 条候选，另一个只使用 1 条，直接比较准确率会高估多采样收益。应报告：

- 固定候选数的质量；
- 固定 token 预算的质量；
- 固定延迟预算的质量；
- 单位成功成本；
- 不同切片上的失败类型。

### 3.12.3 数据污染与题目重复

self-consistency 可能放大记忆。若所有候选都复述训练语料中的同一个答案，投票并不能证明模型重新推导了结果。应使用变式题、时间切分、隐藏测试和近重复检测。

### 3.12.4 统计不确定性

采样实验本身有随机性。应重复不同随机种子，报告均值、区间和每个预算点的结果。只挑表现最好的 seed 或 k 会造成选择偏差。

小样本上的两三个百分点差异可能只是抽样波动。应报告样本数、成功数、置信区间，并对同一批题目做配对比较或重复随机种子实验。若候选生成有随机性，还要区分题目难度方差与解码方差，不能只跑一次就断言某个聚合策略更好。

## 3.13 一个综合案例：代码候选的选择

假设模型需要实现一个数组去重函数。系统可以生成四个候选：

~~~text
候选 A：代码简短，但没有处理空数组。
候选 B：代码较长，通过公开样例。
候选 C：使用集合，但输出顺序错误。
候选 D：通过公开和隐藏测试。
~~~

如果只做 majority vote，A、B、C 可能因为格式或常见写法得到较多支持；如果运行测试，D 可以被识别。这个例子说明代码任务中程序化 verifier 往往比语言风格投票更合适。

但测试器也要检查：

1. 空输入；
2. 重复元素；
3. 负数和大整数；
4. 顺序契约；
5. 时间和空间限制；
6. 隐藏边界。

pass@4 高，只说明 D 存在；交付成功还要求测试器能够找到 D。

## 3.14 最小可运行实验：采样、投票与加权选择

下面的 demo 用五道 toy reasoning 题模拟：

1. greedy：单次答案；
2. majority：归一化后的多数投票；
3. weighted：按 verifier 或规则分数加权；
4. pass@2：候选集合至少包含一个正确答案的估计；
5. 候选多样性和 token 成本。

其中 distractor_math 专门构造“多数错误、少数正确”的情况，用于观察 weighted 选择是否能救回正确候选。

读代码时可按三层走：`normalize_answer` 负责把题目允许的答案格式合并；`majority_vote` 和 `weighted_vote` 负责选候选；最后的 `report` 把准确率、候选覆盖、答案多样性和 token 总量放在一起。它没有连接真实模型，也没有验证评分器是否校准，数据里的分数和 token 数都是教学输入。

为了让定义域在代码中可见，下面的审计函数会拒绝空题集、重复题目 ID、空答案、不在 \([0,1]\) 内的 verifier 分数、bool 或非有限分数、负 token、非法 k 和空候选集合。这里的分数按受控示例中的置信度口径限制在 \([0,1]\)，不是通用 reward model 的分数合同。答案归一化器只服务于这个 toy 数据集：它把示例中的单位文本约化为数值，不能替代真实任务中按题目 schema 处理单位、精度和条件的 parser。

~~~python
from collections import Counter, defaultdict
from math import comb
import math
import re


problems = [
    {
        "id": "water_tank",
        "gold": "10",
        "greedy": "12",
        "candidates": [
            {"answer": "10 minutes", "score": 0.86, "tokens": 58},
            {"answer": "10", "score": 0.78, "tokens": 54},
            {"answer": "12", "score": 0.42, "tokens": 46},
            {"answer": "10.0", "score": 0.81, "tokens": 61},
        ],
    },
    {
        "id": "distractor_math",
        "gold": "12",
        "greedy": "99",
        "candidates": [
            {"answer": "111", "score": 0.35, "tokens": 52},
            {"answer": "111", "score": 0.40, "tokens": 49},
            {"answer": "12", "score": 0.91, "tokens": 57},
            {"answer": "111", "score": 0.37, "tokens": 50},
            {"answer": "12 units", "score": 0.88, "tokens": 59},
        ],
    },
    {
        "id": "code_loop",
        "gold": "pass",
        "greedy": "fail",
        "candidates": [
            {"answer": "fail", "score": 0.20, "tokens": 42},
            {"answer": "pass", "score": 0.83, "tokens": 64},
            {"answer": "pass", "score": 0.79, "tokens": 68},
            {"answer": "pass", "score": 0.77, "tokens": 63},
        ],
    },
    {
        "id": "logic_grid",
        "gold": "blue",
        "greedy": "red",
        "candidates": [
            {"answer": "blue", "score": 0.72, "tokens": 47},
            {"answer": "green", "score": 0.41, "tokens": 43},
            {"answer": "blue", "score": 0.74, "tokens": 45},
            {"answer": "red", "score": 0.30, "tokens": 44},
        ],
    },
    {
        "id": "capital_lookup",
        "gold": "tokyo",
        "greedy": "Tokyo",
        "candidates": [
            {"answer": "tokyo", "score": 0.82, "tokens": 20},
            {"answer": "kyoto", "score": 0.25, "tokens": 35},
            {"answer": "Tokyo.", "score": 0.81, "tokens": 22},
            {"answer": "tokyo city", "score": 0.76, "tokens": 24},
        ],
    },
]

NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def normalize_answer(answer):
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("answer must be a non-empty string")
    text = answer.strip().lower()
    if text in {"pass", "fail", "blue", "green", "red", "tokyo", "kyoto"}:
        return text
    if text.endswith("."):
        text = text[:-1]
    if text == "tokyo city":
        return "tokyo"
    numbers = NUMBER_RE.findall(text)
    if numbers:
        value = float(numbers[-1])
        if not math.isfinite(value):
            raise ValueError("numeric answer must be finite")
        if value.is_integer():
            return str(int(value))
        return f"{value:.6g}"
    return text


def majority_vote(answers):
    if not isinstance(answers, list) or not answers:
        raise ValueError("answers must be a non-empty list")
    if any(not isinstance(answer, str) or not answer for answer in answers):
        raise ValueError("answers must contain non-empty strings")
    counts = Counter(answers)
    max_count = max(counts.values())
    winners = {answer for answer, count in counts.items() if count == max_count}
    # A fixed lexical tie-break keeps the toy result independent of input order.
    return min(winners)


def validate_candidate(candidate):
    required = {"answer", "score", "tokens"}
    if not isinstance(candidate, dict) or set(candidate) != required:
        raise ValueError("candidate schema must be answer, score and tokens")
    normalize_answer(candidate["answer"])
    score = candidate["score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise TypeError("score must be numeric")
    if isinstance(score, float) and not math.isfinite(score):
        raise ValueError("score must be finite")
    if score < 0 or score > 1:
        raise ValueError("score must be in [0, 1]")
    tokens = candidate["tokens"]
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError("tokens must be a non-negative integer")


def validate_problems(items):
    if not isinstance(items, list) or not items:
        raise ValueError("problems must be a non-empty list")
    seen_ids = set()
    for item in items:
        required = {"id", "gold", "greedy", "candidates"}
        if not isinstance(item, dict) or set(item) != required:
            raise ValueError("problem schema is invalid")
        if not isinstance(item["id"], str) or not item["id"] or item["id"] in seen_ids:
            raise ValueError("problem ids must be unique non-empty strings")
        seen_ids.add(item["id"])
        normalize_answer(item["gold"])
        normalize_answer(item["greedy"])
        candidates = item["candidates"]
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("each problem needs non-empty candidates")
        for candidate in candidates:
            validate_candidate(candidate)


def weighted_vote(candidates):
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("candidates must be a non-empty list")
    for candidate in candidates:
        validate_candidate(candidate)
    scores = defaultdict(float)
    for candidate in candidates:
        scores[normalize_answer(candidate["answer"])] += candidate["score"]
    return max(scores.items(), key=lambda item: (item[1], item[0]))[0]


def pass_at_k(n, c, k):
    values = (n, c, k)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise TypeError("n, c and k must be integers")
    if n <= 0 or c < 0 or c > n or k <= 0 or k > n:
        raise ValueError("pass_at_k requires n > 0, 0 <= c <= n and 0 < k <= n")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


validate_problems(problems)
rows = []
for item in problems:
    gold = normalize_answer(item["gold"])
    normalized = [
        normalize_answer(candidate["answer"])
        for candidate in item["candidates"]
    ]
    n = len(normalized)
    c = sum(answer == gold for answer in normalized)
    rows.append(
        {
            "id": item["id"],
            "greedy": normalize_answer(item["greedy"]),
            "majority": majority_vote(normalized),
            "weighted": weighted_vote(item["candidates"]),
            "correct_candidates": c,
            "unique_answers": len(set(normalized)),
            "tokens": sum(candidate["tokens"] for candidate in item["candidates"]),
            "pass_at_2": round(pass_at_k(n, c, 2), 3),
        }
    )

greedy_accuracy = sum(
    row["greedy"] == normalize_answer(item["gold"])
    for row, item in zip(rows, problems)
) / len(problems)
majority_accuracy = sum(
    row["majority"] == normalize_answer(item["gold"])
    for row, item in zip(rows, problems)
) / len(problems)
weighted_accuracy = sum(
    row["weighted"] == normalize_answer(item["gold"])
    for row, item in zip(rows, problems)
) / len(problems)
pass_at_1_est = sum(
    row["correct_candidates"] / len(item["candidates"])
    for row, item in zip(rows, problems)
) / len(problems)
pass_at_2_est = sum(row["pass_at_2"] for row in rows) / len(rows)
total_tokens = sum(row["tokens"] for row in rows)
total_candidates = sum(len(item["candidates"]) for item in problems)
avg_unique_ratio = sum(
    row["unique_answers"] / len(item["candidates"])
    for row, item in zip(rows, problems)
) / len(rows)
majority_failures = [
    row["id"]
    for row, item in zip(rows, problems)
    if row["majority"] != normalize_answer(item["gold"])
]
weighted_rescues = [
    row["id"]
    for row, item in zip(rows, problems)
    if row["majority"] != normalize_answer(item["gold"])
    and row["weighted"] == normalize_answer(item["gold"])
]

majority_correct_count = sum(
    row["majority"] == normalize_answer(item["gold"])
    for row, item in zip(rows, problems)
)

report = {
    "greedy_accuracy": round(greedy_accuracy, 3),
    "majority_accuracy": round(majority_accuracy, 3),
    "weighted_accuracy": round(weighted_accuracy, 3),
    "pass_at_1_est": round(pass_at_1_est, 3),
    "pass_at_2_est": round(pass_at_2_est, 3),
    "avg_unique_answer_ratio": round(avg_unique_ratio, 3),
    "total_candidates": total_candidates,
    "total_tokens": total_tokens,
    "tokens_per_majority_correct": (
        round(total_tokens / majority_correct_count, 3)
        if majority_correct_count
        else None
    ),
    "majority_failures": majority_failures,
    "weighted_rescues": weighted_rescues,
    "per_problem": rows,
}

assert report["greedy_accuracy"] == 0.2
assert report["majority_accuracy"] == 0.8
assert report["weighted_accuracy"] == 1.0
assert report["pass_at_2_est"] == 0.907
assert report["total_tokens"] == 1003

for key, value in report.items():
    print(f"{key}={value}")
~~~

> 代码状态：已验证（2026-11-12，Python 3.12.9，标准库）。

预期输出：

~~~text
greedy_accuracy=0.2
majority_accuracy=0.8
weighted_accuracy=1.0
pass_at_1_est=0.63
pass_at_2_est=0.907
avg_unique_answer_ratio=0.53
total_candidates=21
total_tokens=1003
tokens_per_majority_correct=250.75
majority_failures=['distractor_math']
weighted_rescues=['distractor_math']
per_problem=[{'id': 'water_tank', 'greedy': '12', 'majority': '10', 'weighted': '10', 'correct_candidates': 3, 'unique_answers': 2, 'tokens': 219, 'pass_at_2': 1.0}, {'id': 'distractor_math', 'greedy': '99', 'majority': '111', 'weighted': '12', 'correct_candidates': 2, 'unique_answers': 2, 'tokens': 267, 'pass_at_2': 0.7}, {'id': 'code_loop', 'greedy': 'fail', 'majority': 'pass', 'weighted': 'pass', 'correct_candidates': 3, 'unique_answers': 2, 'tokens': 237, 'pass_at_2': 1.0}, {'id': 'logic_grid', 'greedy': 'red', 'majority': 'blue', 'weighted': 'blue', 'correct_candidates': 2, 'unique_answers': 3, 'tokens': 179, 'pass_at_2': 0.833}, {'id': 'capital_lookup', 'greedy': 'tokyo', 'majority': 'tokyo', 'weighted': 'tokyo', 'correct_candidates': 3, 'unique_answers': 2, 'tokens': 101, 'pass_at_2': 1.0}]
~~~

这个实验应这样解读：

1. majority_accuracy 高于 greedy_accuracy，说明这组构造样本中的多路径聚合降低了一次生成的偶然错误。
2. distractor_math 的 majority vote 选错，但 weighted vote 选对，说明 pass@k 高不等于自动聚合后一定正确。
3. pass_at_2_est 高于 pass_at_1_est，说明增加候选数提高了候选集合包含正确答案的概率。
4. avg_unique_answer_ratio 不能太低，否则多次采样主要是在重复同一答案。
5. tokens_per_majority_correct=250.75 表示 1003 个候选 token 除以 4 道 majority-vote 成功题；它不是货币成本，必须与准确率和其他延迟/验证资源一起看。

可以手算第二个样本：111 有 3 票，12 有 2 票，所以最高频投票选择 111；它们的 verifier 分数和分别为 0.35+0.40+0.37=1.12、0.91+0.88=1.79，加权投票因此选择 12。该题有 5 个候选、2 个正确，按前文无放回公式计算 pass@2 为 0.7；合计 token 为 52+49+57+50+59=267。这个样例把最高频结果、评分器结果、候选集合命中率和生成资源放在同一组输入中比较。

## 3.15 怎样设计 self-consistency 实验

### 3.15.1 固定比较协议

比较 greedy、采样和聚合时，固定模型版本、tokenizer、输入题目、最大输出、答案 parser、采样参数记录格式和测试切分。否则提升可能来自答案处理，而不是采样。

### 3.15.2 逐步增加候选数量

至少测试 K=1、2、4、8、16 等预算点，绘制准确率、pass@k、候选多样性、延迟和成本曲线。只报告最佳 K 会隐藏边际收益递减和高成本。

逐步增加候选数量可以画出成功率随 K 的曲线，观察边际收益何时饱和。每个 K 点应使用相同题目集、相同采样配置和多个随机种子，同时记录总 token、工具调用和尾延迟。只有曲线在目标预算内持续上升，扩大候选才有工程意义；否则只是把成本推高。

### 3.15.3 分层观察

按题型、难度、输入长度、答案空间大小、是否需要工具和是否存在干扰条件分层。一个总体提升可能只来自容易题，而困难或高风险切片没有变化。

分层观察要覆盖不同任务类型、难度、答案形式、输入长度和风险等级，并说明每层样本量。简单题可能很早饱和，困难题可能到较大 K 才出现收益；若只报总体曲线，会误以为所有请求都值得增加候选。对高风险或工具类任务，还要单独看安全失败和副作用。

### 3.15.4 记录候选轨迹

保存每个候选的原文、抽取结果、归一化结果、分数、token、随机种子和失败原因。只保存最后投票结果，无法诊断多数错误、解析错误和 verifier 错误。

候选轨迹要保存可复核的 ID、提示与模型版本、采样参数、原始答案、归一化答案、验证器分数、工具事件、选中理由和最终交付状态。不能只留下最终答案，否则无法区分是生成不行、抽取不行还是选择不行。保存时还要遵守隐私和访问控制，避免把完整敏感上下文长期落盘。

### 3.15.5 对照独立验证器

在代码任务中运行隐藏测试；在数学任务中使用独立计算器或符号检查；在文档问答中检查引用片段。比较 majority 和 verifier 的互相救援，才能知道采样和验证各自贡献。

面试时可以按这个顺序回答“你会不会给助手加 self-consistency”：先说目标任务和成功标准；再给 greedy/单候选基线；然后说明采样参数和候选数怎样固定；接着解释 parser、归一化、投票和 verifier 各自检查什么；最后报告同预算下的准确率、关键切片、P95 延迟和每个成功请求的总成本，并说明证据不足或高风险时如何拒答。这样的回答能让面试官看到完整闭环，而不是只听到“多生成几次取多数”。

## 3.16 安全与可靠性

### 3.16.1 多采样可能放大危险候选

对普通问题，多采样增加的是正确和错误解法；对安全敏感问题，多采样也可能增加危险计划、越权动作或规避策略的覆盖率。不能把“多数投票”当作安全过滤器。

多采样会提高某个危险或越权候选出现的概率，尤其是模型在少数路径上愿意绕过规则时。安全上不能只对最终答案做一次过滤，而要对每个可能进入工具执行的候选做权限和风险检查。高风险任务应限制候选可触发的动作，必要时转人工确认；更多候选不能成为更多权限的理由。

### 3.16.2 工具动作不能只投票

如果候选包含删除文件、转账或发送消息等工具动作，系统不能因为多数候选都建议该动作就自动执行。必须进行权限检查、参数校验、人工确认和可撤销控制。

工具动作不能靠多数投票决定是否执行。多个候选一致只说明模型倾向相同，不证明用户授权、参数正确或外部状态可安全修改。系统应把生成建议与执行授权分开：投票只用于选择候选取舍，动作执行走独立策略、幂等键、参数校验和确认流程，并记录是否已经产生副作用。

### 3.16.3 解释和候选保留

候选轨迹可能包含用户隐私和未验证的危险细节。日志应按权限保存，用户界面应展示证据和必要说明，而不是默认把所有采样结果暴露出来。

保留解释和候选时，应区分用户可见摘要、内部调试记录和敏感原始轨迹。用户只需要足以理解结论的证据、引用和未完成事项；内部日志则按权限保存错误码、工具结果和验证器分数。不要把完整 CoT 默认展示或永久保存，尤其当它可能包含个人信息、系统规则或危险操作细节。

### 3.16.4 失败状态要能表达

当候选分歧很大、parser 失败、verifier 互相矛盾或所有候选都不满足约束时，系统应该返回不确定或请求补充信息，而不是强行选一个答案。

系统必须能表达候选失败的具体状态：没有生成候选、全部候选错误、答案抽取失败、验证器不可用、部分候选未知、权限拒绝、超时或预算耗尽。用一个空字符串或错误答案统一表示，会让下游无法决定是重试、换模型、请求澄清还是转人工。失败状态应进入指标、日志和路由决策。

## 3.17 常见误区

### 误区一：采样次数越多越好

如果候选共享同一个错误，更多样本只会增加错误共识和成本。

### 误区二：temperature 越高越有创造力

高温度增加随机性，也增加格式错误和无关路径。推理任务需要合理的候选多样性，而不是无约束噪声。

### 误区三：不同答案字符串就是不同解法

42、42.0 和答案是 42 可能是同一个答案；不同文字也可能依赖同一个错误前提。必须同时分析答案等价类和关键步骤。

### 误区四：pass@k 就是线上成功率

pass@k 不包含候选识别能力。没有可靠 parser 或 verifier，正确候选可能永远不会被交付。

### 误区五：加权投票天然比多数投票强

加权投票依赖分数质量。未经校准的评分器可能把形式、长度或常见表达当成正确性。

### 误区六：自适应早停只会节省成本

错误的难度估计会让难题过早停止；过于依赖模型置信度会把共享错误误判成高确定性。

## 3.18 小练习

### 练习一：计算多数概率

假设单条候选正确率为 0.6，路径近似独立，计算 K=1、3、5 时多数正确的理想化概率，并说明相关错误会如何改变结果。

### 练习二：实现答案归一化

写一个函数处理整数、小数、百分比、单位和中文数字，列出不能自动合并的边界样例。

### 练习三：比较 pass@k 与选择准确率

构造五道题，每题生成四个候选，记录正确候选数量、pass@2、majority 和 verifier 选择结果。

### 练习四：设计早停策略

要求系统先生成两个候选，只有答案冲突或验证失败时才继续采样。比较固定 K 和早停策略的平均 token、P95 延迟与高难度切片准确率。

### 练习五：构造 verifier rescue

构造一个多数答案错误、少数答案正确的代码题，设计隐藏测试，让 verifier 选中少数正确候选。

### 练习六：实验资料阅读

阅读 Self-Consistency 和 HumanEval 原始资料，记录它们如何定义候选、正确性、采样数量和评估指标，以及这些定义不能证明什么。

## 3.19 本章总结

Self-consistency 是一种以多路径采样换取候选多样性的推理时计算方法。它的成功需要同时满足：单条候选有一定正确率，错误不完全相关，答案能稳定抽取和归一化，聚合器能够选出好候选，额外成本仍然可接受。

本章的关键关系是：

1. greedy 提供稳定性，但通常没有 self-consistency 所需的路径多样性。
2. temperature、top-k 和 top-p 改变 token 分布，不等于直接改变推理能力。
3. 答案多样性、轨迹多样性和错误独立性不是同一个指标。
4. 多数投票简单，但可能在多数错误时失败。
5. weighted vote 和 verifier rerank 可以利用候选质量分数，但受评分器偏差影响。
6. pass@k 衡量候选集合中是否存在正确答案，不等于最终交付成功率。
7. 候选数量增加会带来 token、延迟、验证和队列成本，必须观察边际收益。
8. 自适应采样和早停需要校准，并要保留不确定状态。
9. 高风险工具动作不能靠投票自动执行。

下一章进入 [Verifier 与 Reward Model](04-verifier与reward-model.md)，讨论如何判断候选是否满足任务约束，以及为什么一个评分器也可能被模型利用。

## 3.20 资料索引

以下链接优先保留原始论文和官方实现文档。复现实验时应记录模型版本、tokenizer、采样参数、随机种子、候选数量、答案解析器和测试集。

1. Wang et al., [“Self-Consistency Improves Chain of Thought Reasoning in Language Models”](https://arxiv.org/abs/2203.11171v4), ICLR 2023。
2. Wei et al., [“Chain-of-Thought Prompting Elicits Reasoning in Large Language Models”](https://arxiv.org/abs/2201.11903v6), 2022。
3. Chen et al., [“Evaluating Large Language Models Trained on Code”](https://arxiv.org/html/2107.03374v2), NeurIPS 2021。HumanEval 是该研究所用的代码生成 benchmark 之一。
4. Holtzman et al., [“The Curious Case of Neural Text Degeneration”](https://arxiv.org/abs/1904.09751v2), ICLR 2020。本文仅用其 nucleus-sampling 方法和指定开放式文本生成实验作背景。
5. Hugging Face, [Transformers Generation API](https://huggingface.co/docs/transformers/main_classes/text_generation)（官方接口文档，访问日期：2026-12-03；不同发布版和模型配置可能改变默认值）。
6. Nguyen et al., [“Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs”](https://arxiv.org/abs/2407.01082v8), ICLR 2025。
7. Schaeffer et al., [“Min-p, Max Exaggeration: A Critical Analysis of Min-p Sampling in Language Models”](https://arxiv.org/abs/2506.13681v2), 2025。
8. Bahuguna, [“When Self-Consistency Backfires: Majority Vote Hurts the Majority of Hard Science Problems for Small LLMs”](https://arxiv.org/abs/2608.11403v3), arXiv preprint, revised 2026-10-21。文中只用其 GPQA Diamond、Qwen2.5-7B 与 Llama-3-8B 结果说明分层评估必要，不作通用结论。

论文结果受各自模型、任务、采样和解析条件限制；Transformers 条目只说明访问时公开的生成接口，不推导其他 runtime 的效果。代码和输出是预先构造的教学数据，不代表真实模型、API 或线上服务。

## 本章面试题

**Q1：Self-Consistency 为什么可能比单次采样更准确？**
回答要点：它假设同一题的不同候选不会完全犯同一个错误，因此聚合多个候选可以降低偶然错误。答案需要可比较、可归一化，候选要有多样性且错误不能高度相关。若候选都基于同一错误知识或模板，投票只会把错误稳定下来。

**Q2：temperature、top-k 和 top-p 分别如何影响候选？**
回答要点：temperature 平滑或锐化概率分布，高温度增加随机性；top-k 只保留概率最高的 k 个 token；top-p 保留累计概率达到阈值的候选集。它们改变生成多样性，但不直接等于推理深度或质量；参数过高会引入噪声，过低会减少候选覆盖，需结合任务和验证器调整。

**Q3：为什么答案抽取和归一化是 Self-Consistency 的独立步骤？**
回答要点：候选可能包含推理文字、单位、格式和等价表达，必须先把最终答案抽取出来并映射到可比较的类别。抽取器会漏答、错答或把中间值当答案；归一化过度又会合并不同答案。需要分别统计解析成功率、冲突和归一化后的准确率，并做人工抽查。

**Q4：多数投票、加权投票和 verifier 重排怎么选？**
回答要点：多数投票简单且不依赖评分器，适合答案类别清楚、错误相关性低的任务；加权投票按候选质量或置信度加权，但权重需要校准；verifier 重排能利用模式和测试信息，适合选择质量比投票更关键的任务。三者可以组合，但都要报告候选覆盖和选择遗憾。

**Q5：pass@k 和最终选择准确率有什么区别？**
回答要点：pass@k 衡量从 k 个候选中至少抽到一个正确解的概率，反映候选池覆盖；最终选择准确率衡量系统实际交付答案的正确率，还依赖选择器。高 pass@k 只说明有正确候选，不说明系统能找到它；低 pass@k 则说明无论选择器多好都缺少正确解。

**Q6：候选数量、延迟和成本之间怎样权衡？**
回答要点：token 成本随候选数增长，延迟还受并行、批处理、工具调用和排队影响，不一定线性。应绘制候选数 K 与成功率、单位成功成本、p95 延迟的曲线，设置早停和最大 K。简单题提前停止，困难题在验证失败或缺乏共识时有限增采样。

**Q7：Self-Consistency 的常见失败模式有哪些？**
回答要点：所有候选都错、多数错误少数正确、答案抽取错、归一化过度、多样性过低或过高、verifier 选错以及成本失控。每种失败对应不同修复：补数据或工具、加权/验证器、修 parser、调采样或预算；不要把所有问题都归因于温度。

**Q8：为什么工具动作不能只靠投票决定？**
回答要点：多个候选一致只说明模型生成倾向相同，不证明用户授权、参数正确或外部状态安全。生成建议和动作执行必须分离：投票选择候选，执行器独立检查权限、参数、幂等和确认，并记录副作用。高风险动作还要人工审核，不能因为候选多就自动执行。
