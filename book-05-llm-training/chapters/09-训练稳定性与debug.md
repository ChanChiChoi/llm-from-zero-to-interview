# 第 9 章：训练稳定性与调试

## 9.0 稳定训练不是一条光滑的 loss 曲线

训练稳定时，loss 的长期趋势通常下降，但单步仍会波动。某个 batch 可能让 loss 暂时升高，浮点运算可能产生 Inf，某个 rank 可能在 collective 前退出，checkpoint 恢复后 scheduler 也可能跳到错误阶段。

真正难的地方在于：日志里看到的往往是最后一个症状，而不是最早发生的错误。一个错误的 label mask 可能先改变有效 token 分母，再改变梯度，随后表现为 loss spike，最后才变成模型能力下降。如果一看到 spike 就降低学习率，可能只是在改变症状，仍然没有修复目标数据。

训练稳定性调试可以沿着这条因果链展开：

~~~text
数据与 token
  -> input/label/mask
  -> forward 与 loss
  -> backward 与 gradient
  -> optimizer/scheduler
  -> dtype 与数值状态
  -> distributed collective
  -> checkpoint 与恢复
~~~

初学者可以先记住一个原则：先找“第一次异常出现在哪里”，再决定改什么。专家还要追问：

1. 这个指标的分母是什么？
2. 异常发生在 micro-step 还是 optimizer step？
3. 第一个坏值是输入、logits、loss、gradient、parameter 还是 optimizer state？
4. 异常是所有 rank 共有，还是某个 rank 私有？
5. 修复后是否只让 loss 好看了，还是验证质量、吞吐和恢复连续性也没有回归？

本章建立一套可以复现、比较和回滚的 debug 方法。它不是“把所有超参数都调一遍”的清单，而是把每一次修改对应到一个可检验的假设。

## 9.1 健康基线：先知道什么是正常

### 9.1.1 基线不能只有一条 loss 曲线

例如，loss 为 2.0 这个数值本身不能说明训练是否健康；还要知道它来自哪些数据、按什么分母计算，以及是否符合当前阶段的基线。

一个可用的健康基线至少包括：

~~~text
train loss and validation loss
effective label tokens
learning rate and scheduler step
raw and clipped grad norm
relative parameter update
loss scale and skipped updates
tokens/sec and step time
per-rank loss and collective position
peak memory
checkpoint write/read result
~~~

train loss 和 validation loss 应按有效 token 口径汇总；grad norm 要区分裁剪前和裁剪后；learning rate 要绑定 optimizer step；tokens/sec 要说明是单 rank、单机还是全局。相同名称的指标，如果计算口径不同，不能放在同一张图上直接比较。

### 9.1.2 用训练账本定义一个 step

每个 optimizer step 可以记录：

~~~math
h_{t}=
(
L_{\mathrm{train},t},
L_{\mathrm{val},t},
G_{t},
\eta_{t},
S_{t},
T_{t},
R_{t},
U_{t},
\Delta_{\mathrm{rank},t}
)
~~~

其中：

- $L_{\mathrm{train},t}$ 和 $L_{\mathrm{val},t}$ 是训练与验证 loss；
- $G_{t}$ 是全局梯度范数；
- $\eta_{t}$ 是当前学习率；
- $S_{t}$ 是 loss scale；
- $T_{t}$ 是真实参与监督的有效 label token 数；
- $R_{t}$ 是吞吐；
- $U_{t}$ 是 GPU 利用率或类似系统信号；
- $\Delta_{\mathrm{rank},t}$ 是需要进一步解释的 rank 间差异。

把 $T_{t}$ 放进日志很重要。两个 batch 的平均 loss 可能相同，但一个只有几百个有效 token，另一个有几万个有效 token，它们对参数更新的统计可靠性不同。

### 9.1.3 基线应保存配置

基线不仅是数值，还包括：

~~~text
model and tokenizer version
data manifest and mixture
random seeds
micro-batch and accumulation
parallel topology
parameter/gradient/optimizer dtypes
kernel and framework versions
evaluation script version
checkpoint policy
~~~

没有这些上下文，后续的“恢复”“加速”或“更稳定”都可能只是比较了不同实验。

## 9.2 第一次异常：把时间轴作为主索引

### 9.2.1 有效 token loss 的分母

令第 $t$ 个 batch 展平后有 $n_{t}$ 个 token 槽位， $m_{j}$ 表示第 $j$ 个位置是否参与监督，则：

~~~math
T_{t}
=
\sum_{j=1}^{n_{t}}m_{j}
~~~

~~~math
L_{t}
=
-\frac{1}{T_{t}}
\sum_{j=1}^{n_{t}}
m_{j}
\log p_{\theta}(y_{j}\mid x_{1,\ldots,j-1})
~~~

当 $T_{t}=0$ 时，这个平均值没有定义。工程上应记录并跳过空监督 batch，不能把它默认为 `loss=0`，因为这会伪造一条正常曲线。

这里 $m_{j}\in\{0,1\}$， $n_{t}$ 是非负整数；只有 $T_{t}>0$ 时才可以把未归一化 token loss 除以它。若某个 rank 的局部 $T_{t}$ 为 0，但全局仍有有效 token，需要按全局未归一化 loss 和 token count 聚合，不能先把该 rank 的局部 mean 虚构为 0。

例如，四个 token 位置的单 token loss 是 [0.2, 0.8, 1.4, 9.0]，监督 mask 是 [1, 0, 1, 0]。只有第 1、3 个位置参与训练，所以 $T_{t}=1+1=2$，batch loss 为 $(0.2+1.4)/2=0.8$。第 4 个位置虽然 loss 高达 9.0，却被 mask 排除；若误把四个位置全平均，会得到 2.85，曲线就不再表示“每个有效目标 token 的平均损失”。这些数是教学输入，loss 单位按 nat 计。

### 9.2.2 异常指示量

可以用一个指示量把不同信号投影到 step 轴：

先把当前 loss 相对健康窗口的倍数记为 $r_{t}$，把参与比较且数据与聚合口径可比的 rank loss spread 记为 $\Delta_{\mathrm{rank},t}$；二者的具体定义分别在 9.4.2 和 9.10.3 给出。若 spike 窗口没有有限且大于零的基线，或 rank loss 含非有限值、rank 数据不可比，相应指标记为不可用，不得把“不可用”当作“未异常”，并从本步最大值计算中略去。

~~~math
a_{t}
=
\max
\left\{
\mathbf{1}[\neg\mathrm{isfinite}(L_{t})],
\mathbf{1}[\neg\mathrm{isfinite}(G_{t})],
\mathbf{1}[T_{t}=0],
\mathbf{1}[\mathrm{defined}(r_{t})\land r_{t}\ge\tau_{\mathrm{spike}}],
\mathbf{1}[\mathrm{defined}(\Delta_{\mathrm{rank},t})\land\Delta_{\mathrm{rank},t}>\tau_{\mathrm{rank}}]
\right\}
~~~

第一个候选异常 step 是：

~~~math
t^\*
=
\min\{t\mid a_{t}=1\}
~~~

$a_{t}=1$ 只表示需要保存现场和继续分析，不表示根因已经确定。rank loss 不同，可能只是各 rank 处理了不同难度的数据；只有在有效 token、数据 shard 和聚合方式可比时，差异才更支持同步问题。

看一个阈值命中的例子：某 step 的 loss 和梯度范数都有限， $T_{t}=64$，当前 spike 比值 $r_{t}=2.4$、项目阈值 $\tau_{\mathrm{spike}}=2.0$；rank loss spread 为 0.1、阈值为 0.5。五个候选条件依次得到 [0, 0, 0, 1, 0]，所以 $a_{t}=1$。它告诉我们“这个 step 要留现场”，却没有告诉我们是 batch、更新还是恢复状态造成了异常；后面仍要按时间轴核对证据。

### 9.2.3 四个阶段的有限性检查

一次更新应分别检查：

~~~text
forward output and loss
backward gradients
unscaled and clipped gradients
updated parameters and optimizer state
~~~

forward 已经出现 NaN，优先看输入、mask、logits 和算子；forward 有限而 backward 变坏，优先看反向 kernel、loss scaling 和梯度路径；只有 optimizer step 后变坏，才把学习率、weight decay、optimizer state 和恢复状态放在首位。

## 9.3 从异常曲线建立证据链

### 9.3.1 时间、层级和反事实

看到异常时先保留现场：

| 问题 | 证据 |
| --- | --- |
| 第一个异常何时出现 | global step、micro-step、optimizer step、phase |
| 哪一层先异常 | batch、forward、backward、optimizer、collective |
| 哪个 rank 先异常 | per-rank loss、finite flag、collective position |
| 能否复现 | 固定 batch、checkpoint、seed、最小配置 |
| 修复是否完整 | 同口径 loss、质量、吞吐和恢复对照 |

每次修改都应对应一个假设。例如：

- 降低 peak lr：检验更新步长过大；
- 替换异常 batch：检验样本触发了错误；
- 切换 BF16：检验 FP16 动态范围；
- 单卡重放：检验问题是否依赖 collective；
- 从上一个 checkpoint 恢复：检验参数是否已被污染。

如果同时修改数据、学习率、batch、精度和并行策略，即使训练恢复，也无法知道是哪一个变量起作用。

### 9.3.2 异常组合

| loss | grad norm | 有效 token/rank 状态 | 先验证什么 |
| --- | --- | --- | --- |
| 有限但突然升高 | 正常 | batch 来源或难度变化 | 数据分布、模板、评估口径 |
| 升高且同步变大 | 变大 | token 数正常 | 学习率、warmup、label 或更新步长 |
| NaN/Inf | NaN/Inf | 单个 rank 先出现 | forward/backward 溢出、坏输入 |
| 训练正常、验证恶化 | 正常 | validation 固定 | 过拟合、评估模式、污染 |
| loss 正常、吞吐下降 | 正常 | rank 等待或利用率低 | dataloader、通信、kernel 回退 |
| 一个 rank 异常 | 该 rank 异常 | 其他 rank 等待 | rank 私有 batch、OOM、控制流分叉 |

这些组合是候选原因排序，不是自动诊断规则。每一行都应转成一个最小反事实实验。

## 9.4 Loss spike：有限的异常也需要解释

### 9.4.1 spike 和 NaN 不是同一件事

有限的短时 spike 可能来自困难 batch 或数据分布切换；NaN/Inf 说明至少有一个数值已经失去有限性。训练集 spike 和验证集 spike 也需要分开看：

- 只有训练集 spike：可能是某个 batch、监督区域或更新步长；
- 训练和验证一起跳变：可能是参数更新、恢复状态或全局数据切换；
- 只有验证集恶化：可能是评估实现、分布变化或过拟合。

### 9.4.2 基于窗口的候选检测

先固定 loss 的统计口径，再用最近 k 个有限且口径可比的历史 step 计算候选基线：

~~~math
b_{t}
=
\mathrm{median}(L_{t-k},\ldots,L_{t-1}),
\qquad
r_{t}
=
\frac{
L_{t}
}{
b_{t}
}
~~~

当 $r_{t}\ge\tau_{\mathrm{spike}}$ 时，可以把它标为候选 spike。2 到 3 倍可以作为某个项目的告警起点，但不是跨模型的标准；窗口长度、loss 方差、有效 token 数和数据混合都会改变解释。

baseline 恰为 0 时，应把 spike 比值标为 `not_applicable` 并改用绝对 loss、梯度和数据证据，而不是在分母加一个极小数制造任意大的“告警”。 $\tau_{\mathrm{spike}}$ 也应为正的、预先记录的项目阈值。

例如，三个健康 step 的 loss 是 2.40、2.18、2.05，中位数 $b_{t}=2.18$；当前 step 的 loss 是 5.80，于是 $r_{t}=5.80/2.18\approx2.66$。若项目预先设定阈值为 2.0，这一步会被标成候选 spike。这个比例只负责把 step 排到复查队列前面；要判断原因，还得检查同一步的梯度、有效 token、batch 内容和 optimizer 状态。第 9.12 节沿用这组数，把它与其他诊断信号接在一起。

这里的三个历史 step 是用于说明计算的健康样本。第 9.12 节的玩具代码只过滤非有限值，再取最近三个有限观测；它不会因为某个历史 step 曾触发候选阈值，就自动把该 step 从后续窗口剔除。生产系统若采用“健康窗口”作为基线，还需明确定义怎样确认并排除异常点；单靠有限性检查不能推出健康。

### 9.4.3 三组对照

数据对照：保存 spike batch 的 sample id、来源、长度、token 分布、特殊 token 和 label mask；在健康 checkpoint 上重放。如果旧参数对这批数据也高 loss，问题更像样本、模板或标签；只有新参数高 loss，数据可能只是触发器。

异常也可能藏在 checkpoint 的 embedding 行里。NVIDIA NeMo AutoModel 0.7.0 的排障文档记录：少数输入 embedding 行可能是零、近零或非有限值；训练在对应 token ID 出现前看似正常，该 token 出现后却可能产生极大的 embedding gradient，并主导全局梯度范数。若异常只随特定 token 出现，应同时检查 token ID、对应 embedding 行和 checkpoint；该文档只把 embedding 行修复用于确认过的 checkpoint 缺陷，并不把它当成坏数据、数值精度或 optimizer state 问题的通用修复。[NVIDIA NeMo AutoModel 0.7.0 troubleshooting](https://docs.nvidia.com/nemo/automodel/v0.7/model-coverage/troubleshooting)。

状态对照：把 spike 前后的 grad norm、learning rate、warmup、loss scale、optimizer step 和恢复时间放在同一时间轴。loss 和 grad norm 同时升高，更支持更新或监督信号异常；loss 升高但其他状态平稳，要优先检查 batch 难度和聚合口径。

验证对照：固定 validation batch 和评估脚本，确认是训练信号变化还是评估路径变化。修复后要同时观察下一段训练、validation、目标能力和吞吐。

### 9.4.4 修复动作的边界

如果 decode 确认是错误模板、乱码或 label 错位，应修数据管线；只跳过单个 batch 不能修复同源样本。如果 spike 与 scheduler 或 checkpoint 恢复同步出现，应先检查 optimizer/scheduler state。clipping 可以限制一次异常更新，但不能修复错误分母或坏数据。参数已被 NaN 污染时，应从污染前 checkpoint 恢复。

### 9.4.5 代表研究如何解释和处理 loss spike

大模型训练中的 spike 不只有“学习率太大”一种解释。不同研究追踪的是不同机制，适用的参数规模、优化器和诊断量也不同。它们提供的是可以检验的假设，不是看到 spike 后直接套用的通用处方。

二阶矩的“滞后”可以先用一个单坐标例子看清。设 $\beta_{2}=0.9$，更新前 $v_{t-1}=1$。梯度先降到 $g_{t}=0.1$，则 $v_{t}=0.9\times1+0.1\times0.1^2=0.901$；下一步梯度回到 $g_{t+1}=1$，则 $v_{t+1}=0.9\times0.901+0.1\times1^2=0.9109$。梯度幅值增了 10 倍，二阶矩的平方根却只从约 0.949 增到约 0.954，因此只看 $g/\sqrt{v}$ 这个简化量，会从约 0.105 升到约 1.048。这个计算只隔离未偏差修正的二阶矩，忽略一阶矩、 $\epsilon$ 和完整 AdamW 更新；它帮助理解预条件器为何可能跟不上变化，不证明真实模型的 spike 必由此产生。

| 研究路线 | 机制解释与证据 | 处理思路 | 适用边界 |
| --- | --- | --- | --- |
| [Adam instability（Molybog 等）](https://arxiv.org/abs/2304.09871) | Molybog 等分析梯度估计随时间的相关结构，指出它可能让 Adam 更新范数放大、更新方向与下降方向变弱相关；研究覆盖 7B、30B、65B、546B，其中较小模型未出现同样的爆炸式 loss divergence | 先核对层内更新分布和矩估计；作者讨论了降低学习率、调小 $\epsilon$、减小 batch 或调整 $\beta_{1}/\beta_{2}$ 等路线 | 降学习率会延长训练；调小 $\epsilon$ 与低精度数值风险冲突；减小 batch 损失数据并行效率；改变矩估计常数也会改变正常阶段的历史响应。该理论不能证明所有 spike 都由 Adam 单独造成 |
| [Adaptive Preconditioners Trigger Loss Spikes in Adam（Bai 等，v2）](https://arxiv.org/abs/2506.04805v2) | Adam 的二阶矩满足 $v_{t}=\beta_{2}v_{t-1}+(1-\beta_{2})g_{t}^2$。Bai 等观察到梯度骤降时， $v_{t}$ 可能按自身衰减而暂时跟不上随后上升的梯度；预条件后的曲率因此可能持续越过稳定阈值 | 检查逐层梯度、 $v_{t}$、更新量和 spike 时序是否吻合；需要时用 Hessian-vector product 近似梯度方向曲率；对照改变 $\beta_{2}$ 的固定 checkpoint 重放 | 论文用约 10M 参数、8 层合成推理 Transformer（900k 序列、batch 2048）观察到 7 次 spike；另在 SlimPajama 上训练 187M LLaMA 结构模型、用 100B tokens 报告多次 spike；测试了 $\beta_{2}=0.999,0.9,0.85$，较低值在这些设置中缓解 spike。理论分析依赖简化目标，高维非凸结论仍来自实验 |
| [SPAM（v2）](https://arxiv.org/abs/2501.06842v2) | SPAM 用 Adam 二阶矩构造在线坐标级异常代理，按阈值重缩放梯度；另以固定间隔重置一阶和二阶状态，重置后加入短 warmup | 先验证 spike 是否伴随梯度峰值与动量污染，再评估重置间隔、阈值、warmup、质量和运行成本 | 论文分析用的 GSS 是同一梯度坐标跨训练步的回顾性比值，训练时的 $g_{i}^2/V_{i}$ 是在线代理，二者阈值不能互换；重置会丢弃优化器历史。PPL 和训练 token 配置见下文，结果绑定论文配方 |
| [GradientStabilizer（ICML 2026）](https://proceedings.mlr.press/v306/huang26bb.html) | 该方法保持梯度方向，利用运行统计稳定梯度幅值；论文报告了 LLM FP16 预训练和 FP4 量化感知训练中的稳定性与学习率范围改善 | 作为更新幅值控制方案，与 clipping、学习率调整和原始优化器做同口径对照 | 稳定幅值无法证明梯度方向正确，也不能代替目标任务质量、吞吐和成本评估 |
| [Global norm clipping（Pascanu 等，工程基线）](https://arxiv.org/abs/1211.5063) | 当整个梯度向量的范数超过阈值时，统一缩小梯度，方向不变 | 先按历史健康 step 的范数分布选择候选阈值，再统计裁剪率、裁剪前后更新量和目标质量 | 全局范数可能掩盖单层或单坐标异常；阈值过低会持续缩小正常更新；裁剪不能清理已经累积进 Adam 矩的历史异常，也不能修复数据或 loss 的错误 |
| [逐张量自适应裁剪（AdaGC，ICML 2026）](https://arxiv.org/abs/2502.11034v3) | 每个参数张量按历史裁剪梯度范数的 EMA 设置动态上界，论文默认前 100 步用全局裁剪 warmup | 比较逐张量裁剪率、更新量、通信归约范围和同口径目标质量；不要只观察全局范数 | 论文实现为计算逐张量范数在 TP 组内 all-reduce；该归约范围和模型并行布局相关，不能视作任意 DP/TP/PP 配置下都等价于全局裁剪 |

AdaGC 论文 v3 将 spike score 定义为：loss 时间序列中偏离此前 1,000 个观测值的滚动均值至少 10 个标准差的点所占比例。作者在 Llama-2 7B（9,000 steps）、Mixtral 8×1B（36,000 steps）和 ERNIE 10B-A1.4B（21,000 steps）上报告的 AdaGC score 均为 0；对应 GlobalGC 表列值分别为 0.0333%、0.0144% 和 0.0100%。[AdaGC v3 表 5](https://arxiv.org/abs/2502.11034v3)

Mixtral 一项存在原文表内的算术不一致：表列 52 次 spike/36,000 steps，却给出 0.0144%；按“spike 次数 ÷ steps × 100%”重算为 0.1444%。因此这里保留表列值并标明差异，不把它当作复算后的精确比例。这些数值绑定论文的训练设置。该 score 衡量的是论文定义的逐点 loss 异常，不能与本节的窗口 loss ratio 直接比较；“0”表示没有观测点达到其判据，不代表训练中不存在其他异常。论文摘要还报告了相对 GlobalGC 的下游准确率变化，但这些结果同样受相应 benchmark 和配置限制。[ICML 2026 正式版](https://proceedings.mlr.press/v306/wang26dg.html)。

SPAM 还暴露了阈值方案的典型取舍。论文在 C4 的常规预训练设置用 $\Delta T=500$、重置后 warmup 150 步、在线阈值 $\theta=5000$；消融在 LLaMA-130M 上发现，把间隔从 2500 缩短到 500 时验证困惑度改善，继续缩短则开始退化；阈值太小会把有效梯度也压掉。它说明参数应联合验证，不能把论文里的 500/150/5000 当作通用默认值。

论文主表报告的 C4 预训练困惑度为：LLaMA-60M 上 Adam 34.09、SPAM 30.46；LLaMA-1B 上分别为 16.13 和 14.66。60M 参数模型的训练 token 数在论文内部不一致：主表列 1.1B，附录 D 表 7 列 1.3B。因此这些困惑度只能按论文作者报告引用，不能把 token 预算写成已统一的比较条件。

这里还要区分两种 GSS 口径：论文分析时的回顾性指标，是某一坐标当前梯度绝对值除以该坐标跨训练步的历史均值；真实训练不可能预先保留完整历史，于是 SPAM 用 Adam 二阶矩构造在线代理 $g_{i}^2/V_{i}$，再按 $\mathrm{sign}(g_{i})\sqrt{\theta V_{i}}$ 限幅。代理用于近似识别，不是原 GSS 的代数等价式；实验阈值只对论文实现的代理有意义。若实现遇到 $V_{i}=0$，该比值未定义，必须由实现明确处理零状态并记录，不能用任意小 $\epsilon$ 把它伪造成一个有效 spike 分数。

先把固定学习率普通梯度下降的一步条件单独写清楚，再与 Bai 等人的 Adam 分析区分。沿实际更新路径积分得到的加权平均 Hessian $\bar H_{t}$ 给出普通梯度下降的精确一步条件：

~~~math
\bar H_{t}
=
2\int_{0}^1(1-s)\nabla^2L(\theta_{t}-s\eta g_{t})\,\mathrm{d}s,
\qquad
\lambda_{\mathrm{grad}}(\bar H_{t})
=
\frac{g_{t}^{\mathsf T}\bar H_{t}g_{t}}{\lVert g_{t}\rVert_{2}^2}
~~~

当 $g_{t}$ 有限且 $\lVert g_{t}\rVert_{2}>0$ 时，普通梯度下降的损失变化可精确写成 $L(\theta_{t+1})-L(\theta_t)=-\eta\lVert g_t\rVert_2^2+\tfrac{1}{2}\eta^2 g_t^{\mathsf T}\bar H_tg_t$；因此这一步 loss 增加当且仅当 $\lambda_{\mathrm{grad}}(\bar H_{t})>2/\eta$。这是对普通梯度下降的路径积分恒等式，不是 Bai 等人对真实 LLM 训练提供的直接观测量。

Bai 等人的论文从局部二次近似分析 Adam，并把二阶矩对角预条件和动量修正纳入预条件 Hessian $\widehat H_t$：

~~~math
\widehat H_t=
\frac{1}{1-\beta_1^t}\frac{1-\beta_1}{1+\beta_1}
\operatorname{diag}\left(\frac{1}{\sqrt{\widehat v_t}+\epsilon}\right)H_t,
\qquad
\lambda_{\mathrm{grad}}(\widehat H_t)=
\frac{g_t^{\mathsf T}\widehat H_tg_t}{\lVert g_t\rVert_2^2}
~~~

论文把当前梯度方向曲率 $\lambda_{\mathrm{grad}}(\widehat H_t)$ 与 $2/\eta$ 比较，在其分析和实验设置中预测 loss spike；这不是普通梯度下降的严格路径条件，也不是跨模型保证成立的预警阈值。估计该量需要 Hessian-vector product 或其他二阶近似，不能从普通训练日志直接读出。实际诊断时，应先用梯度、二阶矩、更新量和 spike 时序检验机制假设，再决定是否值得承担这项额外计算。

普通梯度下降的固定二次函数提供一个可复算直觉： $f(x)=\tfrac12hx^2$，一步后 $x_{t+1}=(1-\eta h)x_{t}$，损失比为 $f(x_{t+1})/f(x_{t})=(1-\eta h)^2$。若 $\eta=0.001$、 $h=2400$，则 $\eta h=2.4$，参数变成 $-1.4x_{t}$，这一步损失约为原来的 $1.96$ 倍。这里 $h$ 是常数曲率，方向曲率条件恰好退化为 $h>2/\eta$；它只解释阈值直觉，不是 Adam 训练中 spike 大小或时刻的预测值。

SPAM 的论文报告在单张 H100 上测量 100 次迭代，LLaMA-60M 平均每步由 Adam 的 0.3666 秒增至 SPAM 的 0.3814 秒，约多 4%；这个测量说明检测与筛选有开销，不能直接外推到其他实现或硬件。对照方案时应逐项改变而非一次性混改：数据重放验证样本假设；单独改 $\beta_{2}$ 检验二阶矩响应；global clipping、AdaGC、SPAM 和 GradientStabilizer 分别对照整体范数、张量历史阈值、逐坐标代理与运行统计幅值控制；逐层 RMS 若持续随深度偏移，再把 Pre-LN/DeepNorm/Peri-LN 作为下一轮架构实验。所有比较都要固定 checkpoint、batch 顺序、token 预算与评估口径，并记录吞吐和目标能力。

来源：[Adam instability](https://arxiv.org/abs/2304.09871)、[Adaptive Preconditioners Trigger Loss Spikes in Adam](https://arxiv.org/abs/2506.04805v2)、[SPAM](https://arxiv.org/abs/2501.06842v2)、[GradientStabilizer](https://proceedings.mlr.press/v306/huang26bb.html)。

## 9.5 NaN、Inf 和第一个坏张量

### 9.5.1 常见原因

1. FP16/FP8 overflow。
2. 学习率过大或 warmup 太短。
3. 梯度爆炸。
4. attention logits、softmax 或 norm 数值异常。
5. 输入含非法值。
6. 自定义 loss 中除以 0。
7. 分布式 reduce 前某个 rank 已经非有限。

最终 `loss=nan` 只说明错误传播到了 loss，不说明错误起源就在 loss。

### 9.5.2 保留第一个坏值

调试时记录：

~~~text
first non-finite step
first non-finite phase
tensor name and layer
rank
dtype and shape
batch/sample id
loss scale
learning rate
~~~

PyTorch 2.15 的 `torch.autograd.detect_anomaly(check_nan=True)` 会在反向计算生成 NaN 时抛错，并尝试给出对应 forward 操作的 traceback；它会显著拖慢计算，适合缩小后的复现，不应常驻生产训练。它不会替你定位 forward 中最早出现的非有限张量，也不以 `check_nan` 检查 Inf。`clip_grad_norm_(..., error_if_nonfinite=True)` 则在总梯度范数为 NaN 或 Inf 时抛错，但不能指出第一个坏张量。两者分别提供反向 traceback 与全局范数边界检查，都不能替代逐层有限性检查和根因修复。[PyTorch 2.15 autograd 文档](https://docs.pytorch.org/docs/2.15/autograd.html)；[PyTorch 2.15 `clip_grad_norm_` 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.clip_grad_norm_.html)。

### 9.5.3 累积窗口中的异常

若异常发生在 gradient accumulation 的中间，已累积的梯度不能与下一个窗口继续拼接（不同步数/有效 token/损坏窗口会污染更新）。通常应丢弃整个 accumulation window，记录丢弃的窗口/有效 token 数、异常样本/rank 原因，并回退到最近健康 checkpoint/重放该批；同时检查 loss 归一化、梯度裁剪/精度/数据是否导致异常。跳过单个 micro-batch 但保留剩余梯度只在明确协议且记录下才可接受。

## 9.6 梯度爆炸与梯度过小

### 9.6.1 全局梯度范数

所有可训练参数梯度组成的全局范数为：

~~~math
G_{t}
=
\sqrt{\sum_{i}\lVert g_{t,i}\rVert_{2}^2}
~~~

给定阈值 $c>0$，且参与统计的梯度都有限时，global norm clipping 为：

~~~math
g'_{t}
=
\begin{cases}
\frac{c}{G_{t}}g_{t},&G_{t}>c,\\
g_{t},&G_{t}\le c
\end{cases}
~~~

它只在 $G_{t}>c$ 时缩短梯度，不改变梯度方向； $G_{t}=0$ 时直接走原梯度分支，不计算 $c/G_{t}$。clipping 的统计应包括裁剪前范数、裁剪后范数和触发比例。

例如，一个 toy 梯度向量为 $g=(6,8)$，所以 $G=\sqrt{6^2+8^2}=10$。阈值设为 $c=5$ 时，缩放系数是 $c/G=0.5$，裁剪后得到 $g'=(3,4)$，范数恰为 5，方向没有改变。若阈值设为 12，这个向量就不需要缩小。这里的数只演示公式；真实训练还要确认所有 rank 对应同一组全局梯度，而不是各自只裁剪本地分片。

### 9.6.2 相对参数更新量

梯度大不一定等于参数更新大。记录：

~~~math
u_{t}
=
\frac{
\lVert\theta_{t+1}-\theta_{t}\rVert_{2}
}{
\lVert\theta_{t}\rVert_{2}
}
~~~

设当前参数 $\theta=(3,4)$，参数范数为 5；一次更新量为 $\Delta\theta=(-0.03,0.04)$，其范数为 0.05。因此相对更新量 $u=0.05/5=0.01$，也就是参数整体尺度的 1%。这个数可以和梯度范数一起看：梯度很大但相对更新仍小，可能是优化器预条件或参数尺度在起作用；更新比例突然变大，则值得检查学习率和 optimizer state。

$G_{t}$ 大但 $u_{t}$ 正常，可能是参数尺度或 optimizer 预条件器的作用； $G_{t}$ 正常但 $u_{t}$ 突然升高，要检查学习率、optimizer state、参数分组和 weight decay。

这个相对量要求 $\theta_{t}$ 的范数严格大于 0，且两次参数都是有限值。零初始化的小张量、尚未初始化的 adapter 或被置零的参数组不应靠 $\epsilon$ 伪装成“相对更新极大”；此时应另报绝对更新范数和参数组状态。

### 9.6.3 梯度消失与零梯度

loss 不下降、grad norm 很小、参数更新很小，可能来自：

- learning rate 太小；
- loss mask 忽略了大部分 token；
- 参数没有参与 forward；
- 参数没有加入 optimizer；
- FP16 underflow；
- 某个 MoE expert 很少收到 token。

要区分“很小”和“完全为零”。分层梯度、有效 label 数、参数 group 元数据和局部 FP32 对照比一个总 grad norm 更有信息。

### 9.6.4 梯度累积的最终梯度

若第 b 个 micro-batch 有 $T_{b}$ 个有效 token、按 token 汇总的梯度为 $G_{b}$，一次 update 的目标应近似为：

~~~math
g_{\mathrm{update}}
=
\frac{
\sum_{b=1}^{A}G_{b}
}{
\sum_{b=1}^{A}T_{b}
}
~~~

直接平均每个 micro-batch 的 mean gradient，隐含每个 $T_{b}$ 相同。debug 要记录 accumulation boundary、每个 $T_{b}$、累计梯度和 clipping 时机。

可以用一个标量坐标手算分母差异。假设第一个 micro-batch 有 $T_{1}=100$ 个有效 token，未归一化梯度和 $G_{1}=200$；第二个有 $T_{2}=300$，梯度和 $G_{2}=300$。正确的 token mean 为 $(200+300)/(100+300)=1.25$。两个局部 mean 分别是 $2$ 和 $1$，若直接等权平均会得到 $1.5$，比目标梯度大 $20\%$。这个例子只展示分母问题；实际向量梯度要先按各自有效 token 数加权累加，再在整个 accumulation window 上归一化，最后才按策略做 global clipping。

### 9.6.5 深层信号传播也会影响训练稳定性

有些不稳定不是某一步的 batch 或精度故障，而是深层网络中的信号传播从初始化开始就不均衡。此时只在末端调学习率，可能掩盖而非消除问题。至少应对照每层激活 RMS、梯度 RMS、残差流 RMS 和相对参数更新量，并沿深度画出变化，而非只看全局范数。

Pre-LN/Post-LN 的残差计算路径和 DeepNorm 的缩放形式见[第四章的架构说明](04-模型架构与初始化.md)。本节聚焦它们与训练稳定性观测的联系，并补充 Peri-LN 的研究位置。

| 方案 | 试图解决的问题 | 论文证据 | 限制 |
| --- | --- | --- | --- |
| Pre-LN | Post-LN 在初始化时靠近输出层的期望参数梯度可能较大；把 LayerNorm 放到子层输入侧，可改善梯度传播并降低对 warmup 的依赖 | Xiong 等用 mean-field 分析并在机器翻译、BERT 设置中验证 | 不保证任意 decoder-only 模型都能移除 warmup；还要看具体深度、初始化、优化器和任务 |
| DeepNorm / DeepNet | 通过残差分支与初始化的深度相关缩放，控制很深 Transformer 的更新幅值 | DeepNet 报告扩展到 1,000 层，并比较 200 层 3.2B 与 48 层 12B 的多语翻译结果 | 证据来自论文定义的架构、初始化和翻译实验；不能把缩放系数摘出来用于任意现成 checkpoint |
| Peri-LN | 调整归一化相对注意力和 MLP 子层的位置，以平衡深层网络中的激活与梯度变化 | 论文报告在最高 3.2B 参数的实验中获得更平衡的方差和较稳的梯度 | 与 Pre-LN、DeepNorm 的训练设置并非完全相同；若迁移架构，需重新验证收敛、质量和推理行为 |

这类架构选择通常要在模型初始化和训练 recipe 阶段决定，不能当作训练中途的普通 debug 开关。若已有模型出现随层数单调放大的梯度或激活，先确认记录口径、残差分支和归一化实现，再判断是否需要在下一轮实验中比较架构。来源：[On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html)、[DeepNet](https://arxiv.org/abs/2203.00555)、[Peri-LN](https://proceedings.mlr.press/v267/kim25u.html)。

## 9.7 数据、token 和 loss mask

### 9.7.1 常见数据异常

~~~text
empty sample
extreme length
garbled text
missing special token
wrong role template
shifted or truncated answer
duplicate or leaked sample
invalid numeric value
~~~

只看 tensor shape 通常发现不了这些问题。异常 batch 应能追溯到 sample id、source、原文和 tokenized 版本。

### 9.7.2 有效监督比例

对 SFT 或对话训练，attention mask 为 $a_{j}$，label mask 为 $m_{j}$：

~~~math
T_{\mathrm{attn}}
=
\sum_{j} a_{j},
\qquad
T_{\mathrm{label}}
=
\sum_{j} m_{j}
~~~

~~~math
q_{\mathrm{label}}
=
\frac{T_{\mathrm{label}}}
{T_{\mathrm{attn}}}
~~~

$T_{\mathrm{label}}=0$ 表示没有监督目标，应显式处理； $q_{\mathrm{label}}$ 很低不一定是错误，但需要结合任务和长度分布解释。

$q_{\mathrm{label}}$ 的定义要求 $T_{\mathrm{attn}}>0$，且 label mask 是 attention mask 的子集；空样本或所有 attention 都被 mask 时该比例未定义。若 label 位落在 $a_{j}=0$ 的位置，问题不是“比例偏低”，而是数据格式或 mask 协议已经不一致。

例如，一个教学 batch 有 $T_{\mathrm{attn}}=1024$ 个可见 token，而 $T_{\mathrm{label}}=10$，则 $q_{\mathrm{label}}=10/1024\approx0.98\%$。这个数值本身不能判定错误：长 prompt、极短回答或特殊目标都可能产生较低比例。若任务预期回答约 200 个 token，下一步应 decode assistant/user span 并核对 label mask；若十个有效标签落在 user prompt、回答区全部被忽略，则有具体证据支持模板或 mask 错误。修正后还要核对有效 token 分母和对应 loss numerator，不能只比较平均 loss 是否变小。

### 9.7.3 逐样本 decode

异常 batch 至少保存：

~~~text
sample id and source
input length
decoded input
decoded labels where label != ignore_index
attention_mask sum
label_mask sum
role and special-token spans
packing document boundaries
~~~

例如，模型学会复读 user prompt，可能不是优化器不稳定，而是 user token 错误地参与了 loss；回答全部为空，可能是截断只保留了 prompt；packed 文档互相泄漏，可能是 document boundary 没有进入 attention 规则。

### 9.7.4 按来源和长度切片

总体均值会掩盖一个坏 source/长度/语言/任务；至少按来源、长度桶、语言、任务、合成/人工、rank/去重后曝光统计 loss、有效 label 比例、长度分布、非有限值、spike 频率、梯度/吞吐。用同一批样本/事件关联到坏数据源/模板/长度/rank，再决定修数据/过滤/分桶采样；只看全局曲线往往无法区分数据混入、mask 错、序列异常和优化问题。

## 9.8 学习率、优化器和 scheduler

AdamW 的简化更新为：

~~~math
\theta_{t+1}
=
\theta_{t}
-
\eta_{t}
\frac{\hat m_{t}}
{\sqrt{\hat v_{t}}+\epsilon}
-
\eta_{t}\lambda\theta_{t}
~~~

因此 loss spike 不能只看配置里的 peak lr，还要看：

- 当前 optimizer step；
- 偏置修正后的动量和二阶矩；
- weight decay；
- effective token batch；
- scheduler 是否按 optimizer step 前进；
- checkpoint 恢复后 state 是否连续。

这条简化式使用 $0\le\beta_{1},\beta_{2}<1$、 $\epsilon>0$、 $\eta_{t}\ge0$，并把标准 AdamW 的 decoupled decay 写成单步参数更新项。实际框架的 $\epsilon$ 位置、foreach/fused kernel 和参数组排除规则仍需以其实现为准；NaN 的 m/v 或无效 learning rate 不会由该公式自行恢复。

### 9.8.1 学习率过大

若 loss、grad norm 和相对更新量同时升高，且异常靠近 warmup 结束或 scheduler 切换，优先做：

1. 保持数据和 optimizer 不变，降低 peak lr；
2. 保持 peak lr 不变，延长 warmup；
3. 记录 clipping ratio；
4. 比较达到同一质量所需的 token 与时间。

这三步是不同实验，不能同时改完再归因。

### 9.8.2 学习率过小

loss 降得慢、参数更新很小可能是 LR 过小，也可能是 loss mask/optimizer 参数组/梯度裁剪/冻结/数据错误或有效梯度为零。先比较有效 token/样本、梯度范数、相对参数更新量、clip fraction 与同配置不同 LR 的短跑；若梯度正常但更新小/下降慢，LR/warmup/schedule 是候选；若梯度为零/异常，则查数据/mask/冻结/通信/精度，不能只把 LR 调大。

### 9.8.3 optimizer state 恢复错误

只恢复模型权重而不恢复 optimizer、scheduler 或 scaler，会改变下一步训练轨迹。恢复后打印：

~~~text
global optimizer step
consumed tokens
group learning rates
optimizer state step
loss scale
data cursor
~~~

如果只加载权重是有意的新实验，应明确把它称为新的微调或继续训练起点，而不是无缝恢复。

## 9.9 混合精度溢出

### 9.9.1 FP16、BF16 和 FP8

FP16 动态范围小、更易 overflow/underflow，需要 loss scaling/溢出检测；BF16 指数范围大但尾数少，精度/舍入误差更明显；FP8 还需 scale/amax/格式选择/hardware kernel，敏感层/累加/状态需高精度。数值问题不能只按 dtype 归因：看 scale 更新/跳过、激活/权重/梯度最大绝对值、softmax/log/LN eps、裁剪/优化器状态和算子/kernel；做精度回退/固定输入对照并检查任务质量/吞吐。

### 9.9.2 Loss scaling

FP16 loss scaling 为：

~~~math
\tilde L_{t}=S_{t}L_{t},
\qquad
\tilde g_{t}=S_{t}g_{t},
\qquad
g_{t}=\frac{\tilde g_{t}}{S_{t}}
~~~

它能降低小梯度 underflow 概率，却不能修复错误 loss，也不能防止缩放后的值 overflow。要记录：

~~~text
current scale
scale growth/backoff
skipped optimizer steps
overflow count
first bad rank
batch and length
~~~

### 9.9.3 unscale 后再 clipping

典型顺序是：

~~~text
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
clip_grad_norm_(parameters, max_norm, error_if_nonfinite=True)
scaler.step(optimizer)
scaler.update()
~~~

在 unscale 前 clipping，阈值对应的是 scaled gradient。BF16 通常不需要 FP16 式动态 loss scaling，但仍要检查有限性、累积精度和异常 kernel。

例如，未缩放梯度为 $(6,8)$，loss scale 为 8，裁剪阈值为 5。先 unscale 得到 $(6,8)$，其范数为 10，正确裁剪后是 $(3,4)$；若先把缩放后的 $(48,64)$ 按阈值 5 裁剪，再除以 8，结果会变成 $(0.375,0.5)$，比正确结果小 8 倍。这样可以从日志中看出：若 unscale 前后范数的比例不等于 loss scale，或裁剪阈值作用在缩放梯度上，更新就会错。

使用 FSDP 时，应调用 FSDP 提供的 `clip_grad_norm_`，让裁剪范数正确计入分片梯度；不要假设对本地参数分片直接求范数就等价于全局范数。[PyTorch 2.15 FSDP 文档](https://docs.pytorch.org/docs/2.15/fsdp.html)。

这些检查要沿同一更新边界串起来：保存 loss numerator 与有效 token 分母，记录 unscale 前后的范数，再对齐裁剪结果、optimizer state 和参数相对更新量。若梯度有限但更新异常，应继续检查 Adam 矩、参数组学习率和 decay；若 unscale 后已非有限，则优先回看 forward、loss scale 与触发 overflow 的 batch。只保留最终 total norm 会丢掉这个先后关系，也无法区分少数层的异常与整批梯度同步放大。

## 9.10 分布式同步错误

### 9.10.1 控制流与数值差异

控制流错误通常表现为 hang：

- rank 提前异常或 OOM；
- collective 调用顺序不同；
- dataloader 长度不同；
- PP send/recv micro-batch id 不匹配。

数据/数值差异通常先表现为曲线不同：

- rank batch 重叠或遗漏；
- 有效 token 分母不同；
- mask/loss reduction 不一致；
- 某个 rank 先出现 NaN。

随机种子不同会导致本地随机路径不同，但不自动等于通信错误；是否要求逐位一致要由训练目标和实现决定。

DDP 的构造、forward 和输出反向传播都可能是跨 rank 同步点；各进程的参数注册顺序也必须一致。若 rank 走了不同控制流或不同步调用 collective，可能 hang 或造成同步错误。排查时把每个 rank 的 micro-step、forward/backward 边界、collective 序号和首个异常时间一起记录。[PyTorch 2.15 DistributedDataParallel 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)。

若使用 DDP 的 `no_sync()` 做梯度累积，context 内的梯度先留在本地，退出后第一次 forward-backward 才同步；forward 也必须放在 context 内，否则同步仍会发生。排查时应把预期同步 step、实际 collective 序号和累积窗口一起记下，避免把有意延后的 all-reduce 当作 rank 卡住。[PyTorch 2.15 `no_sync()` 文档](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)。

### 9.10.2 逐级缩小

先单卡重放固定 batch，再单机多卡，最后多机。每个 rank 记录：

~~~text
global step
micro-step
batch id
valid tokens
local loss
grad norm
current collective
last completed collective
finite flags
~~~

若一个 rank 先 NaN，其他 rank 的 hang 可能只是等待 collective；必须找出第一个坏 rank，而不是只看主进程最后一行。

PyTorch 2.15 文档还提供 `TORCH_DIST_NAN_CHECK=1`：它会在任意 backend 的 `torch.distributed` collective 输入缓冲区（发送侧）检查 NaN，由 backend-agnostic 的 ProcessGroup hooks 驱动。它能帮助确认非有限值是否已进入 collective，但只检查 NaN，不替代 Inf 检查，也不会指出 NaN 最初由哪个 forward/backward 算子产生；若 collective 顺序不一致或 rank 已提前退出，它也不能单独解释 hang。应把它与 rank 本地 finite flag、第一坏张量记录和 collective 序号并用。[PyTorch 2.15 debugging environment variables](https://docs.pytorch.org/docs/2.15/debugging_environment_variables.html)。

例如，rank 2 在 step 80 的 backward 后出现 NaN，rank 0 随后停在 all-reduce。若发送 buffer 已含 NaN，这个开关能提示 collective 边界上的值；若坏值还留在本地、尚未进入 collective，它不能替代各 rank 的阶段检查。接着比较每个 rank 的最后完成 collective、当前序号、数据游标和退出状态：只有 rank 2 未到达下一次调用而其他 rank 已等待时，才支持“单 rank 先失败导致等待”的假设；若各 rank 都仍运行但 collective 序号不同，应优先核对分支条件与调用顺序。不能把所有 hang 都归为 NaN。

### 9.10.3 全局加权 loss

第 r 个 rank 有 $T_{t,r}$ 个有效 token、local mean loss 为 $L_{t,r}$，全局 loss 应为：

~~~math
T_{t}=\sum_{r} T_{t,r},
\qquad
L_{t}=
\frac{\sum_{r} T_{t,r}L_{t,r}}{T_{t}}
~~~

rank 间 spread：

~~~math
\Delta_{\mathrm{rank},t}
=
\max_{r} L_{t,r}-\min_{r} L_{t,r}
~~~

spread 必须结合不同数据难度和有效 token 解释，不能单独设一个跨任务固定阈值。

全局 loss 要求所有 $T_{t,r}$ 为非负计数且 $T_{t}>0$； $\Delta_{\mathrm{rank}}$ 还要求参与比较的 $L_{t,r}$ 都有限、数据分片和 reduction 口径可比。某个 rank 的 loss 为 NaN 时，首先记录有限性失败和 collective 位置，不能继续把 spread 当作普通的数值差异。

两 rank 的小例子能看出为什么不能直接平均 local mean：rank 0 有 2 个有效 token、平均 loss 为 3；rank 1 有 6 个有效 token、平均 loss 为 1。它们的未归一化 loss 分别是 $2\times3=6$ 和 $6\times1=6$，所以全局 loss 为 $(6+6)/(2+6)=1.5$。若把两个 rank 的均值等权平均，会得到 2.0，因为它错误地让只有 2 个 token 的 rank 和有 6 个 token 的 rank 权重相同。这个分母问题与 9.6.4 的梯度累积相同，只是这里按 rank 汇总 loss。

## 9.11 Checkpoint 恢复与连续性

### 9.11.1 完整状态

可恢复训练通常需要：

~~~math
C_{\mathrm{resume}}
=
\{
\mathrm{model},
\mathrm{optimizer},
\mathrm{scheduler},
\mathrm{scaler},
\mathrm{rng},
\mathrm{data},
\mathrm{distributed},
\mathrm{tokenizer},
\mathrm{config},
\mathrm{step}
\}
~~~

只加载 model weights 只能说明权重可用于推理，不能说明训练轨迹连续。

### 9.11.2 连续性对照

在小模型或固定 batch 上：

1. 连续运行到 step 20；
2. 在 step 10 保存所有状态；
3. 从 step 10 恢复并再运行 10 步；
4. 比较第 11 步之后的输入、学习率、loss、梯度和参数。

硬件或 kernel 不同可能无法逐位一致，但差异应被量化。至少要比较有效 token、loss 窗口、参数范数、scheduler 和 checkpoint step。

例如，一个教学配置每个 optimizer step 消耗 480,000 个有效 label token；连续运行到 step 500 时累计应为 $500\times480{,}000=240{,}000{,}000$ 个有效 token。若恢复后 model 和 optimizer 都显示 step 500，但 data cursor 相当于 245M token，就有 5M token 的重放或跳过偏差。按 step 调度的 learning rate 可能表面连续，按 token 调度的进度却已经错位；因此要分别对照 optimizer step、真实有效 token 和 data cursor，不能只看一个 global step。

数据加载器还有“已发出”和“已消费”的边界。多 worker 预取时，sampler 可能已经派发后续样本，但这些样本未必进入已完成的 optimizer step；若 checkpoint 保存的是派发位置而不是已提交的消费位置，恢复时就可能跳过尚未训练的样本。实现应把已提交 cursor 和 worker 的临时队列位置分开，并在一个 accumulation window 成功更新后推进提交点；这是应用的数据协议，不能由模型权重或 checkpoint 文件格式自动推断。

### 9.11.3 checkpoint 完整性

分布式 checkpoint 应先写临时目录，完成 shard、manifest、大小和 checksum 校验后再发布版本指针。manifest 至少包含：

~~~text
tensor name
global shape
dtype
shard offsets
file name
checksum
world size and topology
creation step
~~~

“目录能打开”是文件可读性证据；“恢复后曲线连续”是行为证据，两者不能混为一谈。

PyTorch Distributed Checkpoint 提供分布式状态保存与加载接口，但“写到临时目录、检查 shard 和 manifest、校验 checksum 后切换版本指针”的原子发布流程属于应用层设计，不能仅凭调用保存 API 就推断已具备事务式提交。[PyTorch 2.15 Distributed Checkpoint 文档](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html)。

## 9.12 最小可运行训练诊断示例

下面的示例只用 Python 标准库。它把 step 日志、batch 元信息、rank loss 和 checkpoint 字段对齐，检测候选 spike、非有限值、梯度异常、候选异常 batch、rank 差异和恢复缺项。它不模拟真实 autograd 或通信，也不把阈值命中直接判成根因；它只展示证据如何落到同一条时间轴上。

> **代码状态：静态审阅，未运行（2026-11-02）。**

~~~python
import math
from statistics import median


history = [
    {"step": 1, "loss": 2.40, "grad_norm": 0.8},
    {"step": 2, "loss": 2.18, "grad_norm": 0.9},
    {"step": 3, "loss": 2.05, "grad_norm": 1.0},
    {"step": 4, "loss": 5.80, "grad_norm": 7.5},
    {"step": 5, "loss": 2.02, "grad_norm": 1.1},
    {"step": 6, "loss": float("nan"), "grad_norm": float("inf")},
]

batches = {
    1: {"id": "batch_001", "max_len": 2048, "valid_ratio": 0.82, "invalid": False},
    2: {"id": "batch_002", "max_len": 2048, "valid_ratio": 0.80, "invalid": False},
    3: {"id": "batch_003", "max_len": 2048, "valid_ratio": 0.79, "invalid": False},
    4: {"id": "batch_004_candidate", "max_len": 8192, "valid_ratio": 0.03, "invalid": False},
    5: {"id": "batch_005", "max_len": 2048, "valid_ratio": 0.78, "invalid": False},
    6: {"id": "batch_006_invalid", "max_len": 2048, "valid_ratio": 0.81, "invalid": True},
}

rank_losses = {4: [5.8, 5.7, 5.9, 5.8], 6: [2.1, float("nan"), 2.0, 2.1]}
checkpoint = {
    "step": 3,
    "fields": {
        "model": True,
        "optimizer": True,
        "scheduler": False,
        "scaler": False,
        "rng": False,
        "data_position": False,
    },
}

sequence_limit = 4096
valid_ratio_min = 0.2
grad_threshold = 5.0
spike_ratio = 2.0
rank_spread_threshold = 0.5


def finite(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def nonnegative_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def ratio(name, value):
    if not finite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite ratio in [0, 1]")
    return float(value)


def validate_history(records):
    if not isinstance(records, list) or not records:
        raise ValueError("history must be a nonempty list")
    previous_step = 0
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("each history record must be a mapping")
        step = positive_int("step", record.get("step"))
        if step <= previous_step:
            raise ValueError("history steps must be strictly increasing")
        for name in ("loss", "grad_norm"):
            value = record.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            if name == "grad_norm" and finite(value) and value < 0.0:
                raise ValueError("grad_norm must be nonnegative")
        previous_step = step


def validate_batch(batch):
    if not isinstance(batch, dict) or not isinstance(batch.get("id"), str):
        raise ValueError("batch must include a string id")
    positive_int("max_len", batch.get("max_len"))
    ratio("valid_ratio", batch.get("valid_ratio"))
    if not isinstance(batch.get("invalid"), bool):
        raise ValueError("invalid must be a boolean")


def validate_rank_losses(losses):
    if not isinstance(losses, list) or len(losses) < 2:
        raise ValueError("rank losses must include at least two ranks")
    for value in losses:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("rank losses must be numeric")


validate_history(history)
if not isinstance(batches, dict) or not batches:
    raise ValueError("batches must be a nonempty mapping")
for step in batches:
    positive_int("batch step", step)
history_steps = {record["step"] for record in history}
if set(batches) != history_steps:
    raise ValueError("batch steps must match history steps exactly")
if not isinstance(rank_losses, dict) or not rank_losses:
    raise ValueError("rank_losses must be a nonempty mapping")
for step in rank_losses:
    positive_int("rank loss step", step)
    if step not in history_steps:
        raise ValueError("rank loss step must exist in history")
for batch in batches.values():
    validate_batch(batch)
for losses in rank_losses.values():
    validate_rank_losses(losses)
if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("fields"), dict):
    raise ValueError("checkpoint must include a fields mapping")
nonnegative_int("checkpoint step", checkpoint.get("step"))
if checkpoint["step"] > max(history_steps):
    raise ValueError("checkpoint step must not exceed the latest history step")
if any(not isinstance(name, str) for name in checkpoint["fields"]):
    raise ValueError("checkpoint field names must be strings")
if any(not isinstance(present, bool) for present in checkpoint["fields"].values()):
    raise ValueError("checkpoint field values must be booleans")
required_checkpoint_fields = {
    "model", "optimizer", "scheduler", "scaler", "rng", "data_position"
}
sequence_limit = positive_int("sequence_limit", sequence_limit)
valid_ratio_min = ratio("valid_ratio_min", valid_ratio_min)
if not finite(grad_threshold) or grad_threshold <= 0.0:
    raise ValueError("grad_threshold must be positive")
if not finite(spike_ratio) or spike_ratio <= 1.0:
    raise ValueError("spike_ratio must be greater than 1")
if not finite(rank_spread_threshold) or rank_spread_threshold <= 0.0:
    raise ValueError("rank_spread_threshold must be positive")


spikes = []
nonfinite = []
grad_explosions = []
candidate_batches = []
rank_mismatches = []

for index, record in enumerate(history):
    step = record["step"]
    loss = record["loss"]
    grad_norm = record["grad_norm"]

    if not finite(loss) or not finite(grad_norm):
        nonfinite.append(step)

    previous = [
        item["loss"]
        for item in history[:index]
        if finite(item["loss"])
    ]
    if previous and finite(loss):
        baseline = median(previous[-3:])
        if baseline > 0.0 and loss / baseline >= spike_ratio:
            spikes.append((step, round(loss / baseline, 2)))

    if finite(grad_norm) and grad_norm > grad_threshold:
        grad_explosions.append((step, grad_norm))

    batch = batches[step]
    reasons = []
    if batch["max_len"] > sequence_limit:
        reasons.append("too_long")
    if batch["valid_ratio"] < valid_ratio_min:
        reasons.append("low_valid_ratio")
    if batch["invalid"]:
        reasons.append("invalid_value")
    if reasons:
        candidate_batches.append((step, batch["id"], reasons))

for step, losses in rank_losses.items():
    finite_values = [value for value in losses if finite(value)]
    has_nonfinite = len(finite_values) != len(losses)
    spread = max(finite_values) - min(finite_values) if finite_values else float("inf")
    if has_nonfinite or spread > rank_spread_threshold:
        rank_mismatches.append(
            (step, has_nonfinite, round(spread, 3) if finite(spread) else "inf")
        )

missing_checkpoint = sorted(
    required_checkpoint_fields
    - {name for name, present in checkpoint["fields"].items() if present}
)
healthy_steps = [
    item["step"]
    for item in history
    if item["step"] not in nonfinite
    and item["step"] not in [step for step, _ in spikes]
]
last_healthy_step_before_nonfinite = max(
    (step for step in healthy_steps if step < min(nonfinite or [10 ** 9])),
    default=None,
)
rollback_checkpoint_step = (
    checkpoint["step"]
    if not missing_checkpoint
    and (
        checkpoint["step"] in healthy_steps
        or checkpoint["step"] == 0
    )
    and checkpoint["step"] <= (last_healthy_step_before_nonfinite or 0)
    else None
)

recommendations = []
if candidate_batches:
    recommendations.append("inspect_candidate_batches")
if grad_explosions:
    recommendations.append("inspect_update_and_optimizer_state")
if nonfinite:
    recommendations.append("inspect_dtype_and_loss_scaling")
if missing_checkpoint:
    recommendations.append("repair_checkpoint_continuity")
if rank_mismatches:
    recommendations.append("compare_rank_batches_and_collectives")

diagnostics = {
    "spike_detected": spikes == [(4, 2.66)],
    "nonfinite_detected": nonfinite == [6],
    "grad_explosion_detected": grad_explosions == [(4, 7.5)],
    "candidate_batches_detected": [step for step, _, _ in candidate_batches] == [4, 6],
    "rank_mismatch_detected": rank_mismatches == [(6, True, 0.1)],
    "checkpoint_gap_detected": missing_checkpoint == [
        "data_position", "rng", "scaler", "scheduler"
    ],
    "healthy_step_is_not_rollback": (
        last_healthy_step_before_nonfinite == 5
        and rollback_checkpoint_step is None
    ),
}

print("spikes=", spikes)
print("nonfinite=", nonfinite)
print("grad_explosions=", grad_explosions)
print("candidate_batches=", candidate_batches)
print("rank_mismatches=", rank_mismatches)
print("missing_checkpoint=", missing_checkpoint)
print("last_healthy_step_before_nonfinite=", last_healthy_step_before_nonfinite)
print("rollback_checkpoint_step=", rollback_checkpoint_step)
print("recommendations=", recommendations)
print("diagnostics=", diagnostics)

assert all(diagnostics.values())
print("training debug toy: ok")
~~~

预期输出包含：step 4 的 loss 比前三个健康 step 的中位数高约 2.66 倍；step 6 出现非有限值；step 4 梯度范数超过示例阈值；step 4 和 step 6 的 batch 都进入候选列表；step 6 rank 间有一个非有限 loss；checkpoint 缺少 scheduler、scaler、RNG 和数据位置。step 5 是异常前最后一个健康训练 step，但示例 checkpoint 不完整，因此 `rollback_checkpoint_step` 为 `None`。这两者不是一个概念：回滚必须指向可完整恢复的 checkpoint，不能仅由健康训练日志推导。

示例的阈值和 batch 都是教学构造。真实项目要把 decode 文本、有效 token、数据来源、dtype、loss scale、rank、collective 位置和 checkpoint id 一并保存；示例只负责展示这些字段如何被组合成候选诊断。

可以把样例输入逐步代入，避免把输出标签误当成根因。step 4 前最近三个有限 loss 是 2.40、2.18、2.05，中位数为 2.18；5.80/2.18≈2.66，所以超过示例的 2 倍 spike 阈值。该步 grad norm 为 7.5，也超过 5.0；batch 长度 8192 超过 4096，valid ratio 0.03 低于 0.2。四条证据让 step 4 成为优先复查对象，却不能单凭它们断言是长样本、低监督率或优化器造成 spike。

step 6 的 loss 是 NaN、grad norm 是 Inf，因此进入 nonfinite 列表。其 rank loss 中一个为 NaN；代码只用剩余有限值计算 2.1、2.0、2.1 的 0.1 spread，同时用 has_nonfinite 标记该 rank 组异常。这个 spread 不是全 rank 都有限时的普通差值，定位时应先检查非有限 rank 和 collective 位置。最后，checkpoint 虽位于 step 3，却缺少 scheduler、scaler、RNG 和 data position；step 5 是异常前最后一个健康 step，不等于存在可完整恢复到 step 5 的 checkpoint，因此示例拒绝给出 rollback step。

这个例子固定了字段间的对应关系：历史日志用 step 索引，batch 元信息必须覆盖同一组 step，rank loss 可以包含非有限数但须保留有限性标记，checkpoint 字段用于判断训练状态是否连续。推荐动作只指出下一次应收集哪类证据；要确认根因仍需固定 checkpoint 重放、decode 异常 batch，并逐项改变一个实验变量。代码不模拟 autograd、collective、真实 optimizer update 或 checkpoint 文件，也不依据 toy 阈值自动跳过 batch 或执行回滚。

若排查发现 step 3 是最近一个完整 checkpoint、step 5 只是最后健康日志，就应把两者分别保存为“可恢复状态”和“训练观测”。可以从更早且完整的 checkpoint 正常续训；若只能从 step 3 的模型权重重启并清空 optimizer 或 scheduler，则那是一个显式的新实验分支，必须记录丢弃了哪些状态、重放了哪些 token，不能标为无缝 resume。保留原失败现场，后续比较才不会把状态重置效果误归因到数据或梯度修复。

## 9.13 把排查结果写成可复盘记录

一次高质量 debug 至少包含：

| 维度 | 记录内容 | 作用 |
| --- | --- | --- |
| 现象 | spike、NaN、OOM、hang、吞吐下降 | 明确要解释什么 |
| 时间 | 第一个异常 step、micro-step、phase | 找到先后关系 |
| 输入状态 | batch、decode、mask、lr、grad、scale、rank | 判断哪一层先异常 |
| 反事实 | 健康 checkpoint、单卡、小模型、替换 batch | 排除候选原因 |
| 变更回归 | 修复前后 loss、质量、吞吐、恢复 | 确认不是只改变症状 |

“把 lr 调小后恢复了”不是完整结论。完整结论应该说明：在哪个 step 发现什么证据，哪一个假设被哪一个对照支持，修复改变了什么，以及修复后是否保持了训练目标和质量口径。

一条可复盘记录可以先写成：“假设 H：step 640 的 loss spike 由 rank 2 的 assistant label mask 为空触发；预测：rank 2 的有效 label token 为零、其余 rank 正常；对照：固定 step 620 checkpoint 和相同 batch 顺序，逐 rank decode 并记录 loss numerator/token denominator；判据：mask 修正后 numerator、分母和同口径 validation 一致，且只修 mask、不改 LR；回归：继续固定 token 预算，比较训练/验证 loss、目标能力、吞吐与恢复连续性。”若预测没有出现，就回到候选列表，而不是把修复后变好的曲线当作假设成立的证明。

复盘验收还要把根因修复与风险缓解分开。临时降低学习率或缩短序列若让 spike 消失，只能说明新设置改变了症状；要支持根因判断，还应检查预测信号是否消失、同一异常 batch 重放是否稳定、同一有效 token 与目标切片上的质量是否过门槛，以及 checkpoint restore drill 是否保持状态和游标连续。记录代码 revision、data manifest、配置和运行命令，才能重放相同证据链。若质量或吞吐回退超过门槛，应回滚该实验分支，而不是再叠加一种干预。

## 9.14 资料边界与延伸阅读

本章把框架文档用于确认 API 行为，把原始论文用于确认机制，把 toy 示例用于固定日志和诊断口径。它们不能替代目标模型、数据、硬件和分布式配置的实测。

| 资料类型 | 能支持的结论 | 不能自动支持的结论 |
| --- | --- | --- |
| PyTorch 2.15 autograd 文档 | anomaly detection 的调试接口 | 所有 NaN 的根因 |
| PyTorch 2.15 clipping / FSDP 文档 | 非有限全局范数检查、FSDP 分片梯度裁剪接口 | 通用 clipping threshold 或目标系统性能 |
| PyTorch 2.15 AMP 文档 | autocast、unscale、scaler 行为 | 任意模型的数值稳定性 |
| PyTorch 2.15 DDP 文档 | 同步点、参数注册顺序与 rank 协作约束 | 目标集群的通信性能 |
| PyTorch 2.15 debugging environment variables | collective 发送缓冲区 NaN 检查的接口和范围 | 第一个坏张量、Inf 检查或 collective 顺序根因 |
| PyTorch 2.15 Distributed Checkpoint 文档 | 分布式保存加载接口 | 应用层原子发布、恢复后模型质量连续 |
| Adam 稳定性与 spike 论文 | 特定优化器机制假设、实验观测和缓解方案 | 所有模型 spike 的唯一根因 |
| 归一化与深层 Transformer 论文 | 论文架构和初始化条件下的信号传播证据 | 对现成 checkpoint 的安全热切换 |
| 混合精度论文 | loss scaling 与 master weight 的方法 | 任意 FP8/FP16 recipe |

推荐阅读：

- [PyTorch autograd anomaly detection](https://docs.pytorch.org/docs/2.15/autograd.html)
- [PyTorch `clip_grad_norm_`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.clip_grad_norm_.html)
- [PyTorch automatic mixed precision](https://docs.pytorch.org/docs/2.15/amp.html)
- [PyTorch DistributedDataParallel](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html)
- [PyTorch FSDP](https://docs.pytorch.org/docs/2.15/fsdp.html)
- [PyTorch debugging environment variables](https://docs.pytorch.org/docs/2.15/debugging_environment_variables.html)
- [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html)
- [On the difficulty of training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063)
- [Mixed Precision Training](https://arxiv.org/abs/1710.03740)
- [A Theory on Adam Instability in Large-Scale Machine Learning](https://arxiv.org/abs/2304.09871)
- [Adaptive Preconditioners Trigger Loss Spikes in Adam (v2)](https://arxiv.org/abs/2506.04805v2)
- [SPAM: Spike-Aware Adam with Momentum Reset for Stable LLM Training (v2)](https://arxiv.org/abs/2501.06842v2)
- [GradientStabilizer: Fix the Norm, Not the Gradient](https://proceedings.mlr.press/v306/huang26bb.html)
- [On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html)
- [DeepNet: Scaling Transformers to 1,000 Layers](https://arxiv.org/abs/2203.00555)
- [Peri-LN: Revisiting Normalization Layer in Transformer Architecture](https://proceedings.mlr.press/v267/kim25u.html)

阈值、warmup 长度、是否跳过异常样本、是否回滚以及恢复后要求逐位一致还是统计一致，都属于目标系统的实验配置。资料可以说明机制和接口，不能替项目做这些选择。

## 9.15 章节练习：把现象变成证据

### 练习一：建立基线

为一次 1000 step 的训练设计日志字段，要求同时支持 loss、有效 token、grad norm、学习率、loss scale、吞吐、rank 差异和 checkpoint 恢复分析。说明每个字段的分母和 step 口径。

### 练习二：定位第一个坏张量

设计一个小模型实验，分别制造 forward NaN、backward NaN 和 optimizer step NaN。写出每种情况下应保存的 tensor、phase、dtype、shape 和 batch 信息。

### 练习三：loss spike 反事实

给定一个 spike batch、一个健康 batch 和 spike 前 checkpoint，设计三次重放来区分数据问题、学习率问题和恢复状态问题。

### 练习四：mask 审计

构造一个多轮对话，分别制造 user token 参与 loss、assistant token 被全部 mask、padding 参与 loss 和 label shift 错位。decode 每种情况的有效 label，并预测 loss 与模型行为。

### 练习五：变长梯度累积

两个 micro-batch 的有效 token 数分别为 100 和 300。对某个标量参数坐标，它们的未归一化梯度和分别为 100 和 900。比较 token-level 累积与简单 batch mean：先分别算出两个局部均值，再等权平均；再把梯度和相加后除以总 token 数。两种结果相差多少？说明全局范数裁剪应放在累积和 token 归一化的哪一步，并解释为什么这里用标量坐标而不是“梯度范数”相加。

### 练习六：分布式 hang

设计一个两 rank toy collective，其中 rank 1 在第 3 个 micro-step 跳过 all-reduce。记录每个 rank 的 collective 序号，说明主进程日志为什么不能直接告诉你根因。

### 练习七：恢复连续性

让 toy optimizer 连续运行 20 step，在第 10 步保存 model、optimizer、scheduler、scaler、RNG 和 data cursor。比较连续运行与恢复运行的第 11 步 loss、学习率、参数和有效 token。

### 练习八：区分两种 Adam loss spike 假设

对照 Molybog 等人的 Adam instability 分析与 Bai 等人的 adaptive-preconditioner decoupling 分析。分别画出你预计会变化的梯度、更新范数、一二阶矩和曲率观测；设计一次固定 checkpoint 重放，指出哪些量需要 Hessian-vector product，哪些量可常规记录，并写出两个研究各自没有证明什么。

### 练习九：比较 spike 缓解方案

为同一个异常前 checkpoint 设计 global norm clipping、降低 $\beta_{2}$、SPAM 和 GradientStabilizer 四组对照。列出每种方案修改的状态或梯度量、额外超参数、可能丢失的信息、运行开销和质量回归指标。解释为什么“loss 恢复”单独不足以选方案。

### 练习十：从层间信号判断是否是架构问题

为 Post-LN、Pre-LN、DeepNorm 和 Peri-LN 画出每层 activation RMS、gradient RMS 与 update/parameter ratio 的采集表。说明哪些比较必须从头初始化训练，哪些曲线现象仍可能由数据或 loss mask 造成，并为下一轮架构实验定义质量、吞吐和稳定性门槛。

## 9.16 本章小结

训练 debug 的第一原则是定位第一次异常，而不是先修改最显眼的超参数。健康基线应包含有效 token、loss 分母、梯度、更新量、学习率、数值状态、rank 状态、吞吐和 checkpoint 行为。

Loss spike 需要和 batch、mask、grad norm、学习率、warmup 和恢复状态对照；NaN/Inf 需要找到第一个坏张量；梯度爆炸和过小要结合全局/分层范数、相对更新量、有效监督和参数分组；数据问题要通过 decode、来源切片和 label mask 审计还原；混合精度问题要看 dtype、loss scale、unscale、kernel 和跳过的 update。

分布式异常要区分 collective 控制流和 rank 数据/数值差异，checkpoint 问题要区分文件可读性与恢复后轨迹连续性。一次可靠的修复必须能够被最小复现、反事实对照和同口径回归验证。

下一章进入[checkpoint 评估与实验管理](10-checkpoint评估与实验管理.md)，继续说明如何从训练过程中选择版本、组织实验和保存可以被复核的模型证据。

## 本章面试题

**Q1：稳定训练为什么不能只看一条光滑 loss 曲线？健康基线应包含哪些监控？**
回答要点：健康基线是正常训练的多维分布：有效 token/长度/数据混合、loss/验证分桶、grad norm/参数/激活统计、LR/scheduler、grad clip 比例、吞吐/显存/通信/重试、数据加载/随机性、checkpoint/恢复。光滑 loss 仍可能有数据泄漏、梯度抵消、数值异常或能力退化；应先定义“正常范围/分位/相关性”，才能识别偏离。

**Q2：Loss spike 与 NaN/Inf 的诊断有什么不同？为什么二者不能混为一谈？**
回答要点：spike 是有限但突升的 loss/梯度（可能由脏 batch、LR、精度/裁剪切、数据/标签、并行或恢复造成），仍可回退/复现；NaN/Inf 是数值已失效（溢出/除零/softmax/log/LN/精度/坏张量/通信），需要定位首个坏 rank/算子/张量。处理 spike 先找源头并验证修复，NaN 要按计算图/精度/数据/通信回放定位，跳步/重启不解决根因。

**Q3：如何定位第一个坏张量/第一个 NaN？为什么不能只从最后一个 loss 开始？**
回答要点：在 forward/backward/optimizer 各阶段检查 finite、范围、isnan/isinf、最大/最小值，记录 rank/step/module；按时间线找第一个出现异常的 step/rank/tensor，保存坏 batch/input/权重/梯度并回放。NaN 会经加/乘传播到 loss，最终 loss 只是终点；隔层/钩子/统计可缩小到具体层/算子，必要时降低精度/禁用融合/开启调试模式比较。

**Q4：梯度爆炸/消失与 LR/warmup/初始化/精度怎样相互作用？**
回答要点：梯度范数可反映爆炸/消失：深层链式乘、初始化尺度、norm/残差、loss scale、误差累积；LR 过大/缺 warmup 会放大早期更新，FP16 溢出/underflow、裁剪阈值影响有效步长。诊断看逐层 grad norm/参数更新比例、激活/权重范数、clip fraction 与不同初始化/LR/精度对照；裁剪/warmup 是缓冲不是根因修复。

**Q5：数据、tokenizer、mask 和随机性会造成哪些“看起来像优化问题”的故障？**
回答要点：数据重复/标签错位/坏样本、tokenizer/模板/特殊 token/EOS 变化、padding/truncation、label mask 错/全 -100、packing 跨文档、随机种子/数据顺序/dataloader worker/分布式采样重复或遗漏，都可让 loss 突变/验证不一致/生成异常。排查要固定数据版本/恢复最小 batch、核对输入→labels→mask 解码与 dataloader/各 rank 样本 ID。

**Q6：分布式同步错误、rank 差异和通信问题怎样形成训练事故？**
回答要点：不同 rank batch/损失/随机状态不一致会让梯度偏离；NCCL/网络/拓扑/GPU 故障可导致 hang/timeout/straggler/部分 rank 提前退出；all-reduce/FSDP/TP/PP 迟到或数据加载阻塞产生等待/吞吐降。按 rank 记录 step time/最后集合操作/错误码/loss/样本 ID/显存/网络，对坏 rank/节点隔离，重放/重分片/恢复 checkpoint。

**Q7：Checkpoint 恢复后曲线跳变或行为异常，应该核对哪些状态？**
回答要点：不只模型权重：optimizer state（动量/二阶矩/步数）、scheduler/LR、RNG/数据顺序、dataloader/epoch/step、grad scaler/loss scale、并行分片/reshard、精度/dtype、tokenizer/模板/配置、代码版本。逐项对比保存/加载前后并做同 batch 短步回放；缺失状态会让更新轨迹不连续，不要误判为模型/学习率问题。

**Q8：一次训练异常复盘应怎样写成可核查的证据链与修复方案？**
回答要点：记录时间线（首个异常 step/rank/指标）、影响范围（轮次/数据/任务/成本）、证据（日志、坏 batch、梯度/权重/激活、checkpoint、配置/版本、通信/网络）、根因假设与反事实验证、临时止损/回滚、永久修复（数据/代码/监控/断言/测试）和预防（恢复演练/告警/回归）。把“观察到的现象”“推断”和“未验证风险”分开，并跟踪修复后的短跑/长跑验证。