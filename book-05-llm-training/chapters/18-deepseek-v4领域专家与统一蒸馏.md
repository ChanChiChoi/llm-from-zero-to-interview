# 第 18 章：DeepSeek-V4 系列领域专家与统一蒸馏

> 资料来源：[DeepSeek-V4 技术报告 v1](https://arxiv.org/abs/2606.19348v1) §5.1–5.2，以及 [DeepSeek-V4.1-Flash 技术报告 v1](https://arxiv.org/abs/2609.19969v1) §5.1–5.2。前者披露领域专家与多教师全词表 OPD；后者说明 SFT→RL→OPD 的配方主线、合成任务与环境管线，以及异步 OPD 的系统细节。本章区分报告事实、通用算法解释和教学设计建议；未公开的训练数据与实现细节不作猜测。

## 第一部分：从任务差异到领域专家训练

### 一个模型为什么需要“先分开练，再合在一起”

先用两个很小的训练任务看这条路线。数学任务要求算出 $17\times23=391$；代码任务要求金额解析器拒绝 `-3`。第一阶段分别用各自示范做 SFT，再用领域奖励做 RL，训练数学和代码专家；第二阶段让统一学生自己生成答案或代码状态，再把当前状态交给相关教师提供信号。训练结束后，统一的是学生学到的行为，不是把两份教师权重直接平均，也不要求线上同时加载两个教师。这个例子是教学构造，不是 V4 披露的训练样本。

DeepSeek-V4 技术报告描述了两阶段后训练：先为数学、代码、Agent 和指令跟随等目标训练领域专家，再让统一学生在自己的状态上向多个教师学习。报告称第二阶段使用 10 个以上教师进行全词表 reverse-KL 蒸馏，并说明 V3.2 路线中的 mixed RL 阶段由 OPD 替代；这不表示后训练全程不再使用 RL，因为专家仍先接受 SFT 和 GRPO。[技术报告 §5.1–5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1) 未公开专家数据配比、教师权重、精确路由算法和完整 loss 配置，也没有单独归因 OPD 收益的受控消融，因此不能从最终 benchmark 推出 OPD 的独立贡献。

[第十七章](17-on-policy-distillation.md)介绍学生自生成状态上的 OPD 通用机制；本章聚焦 V4 报告披露的专家培养、目标函数和教师调度。阅读时先看领域专家的训练例，再复算 GRPO 信号；随后跟踪统一学生怎样形成教师目标，并用调度示例核算系统代价。方法比较和面试题可供查阅；V4.1-Flash 一节展示任务与环境管线的后续扩展。

“专家”在这条流水线里至少指三种不同对象：

| 名称 | 所在阶段 | 具体是什么 | 不能混淆成什么 |
|---|---|---|---|
| 领域专家模型 | 后训练第一阶段 | 针对某类任务经 SFT、领域 RL 训练出的完整教师模型 | 不是推理时按 token 路由的单个 FFN expert |
| MoE routed expert | 模型内部、训练与推理时 | 最终 V4 模型 MoE 层中的参数子网络，由 token router 选择 | 不是一份数学教师 checkpoint 或代码教师 checkpoint |
| 统一学生模型 | 后训练第二阶段之后 | 用多个领域教师的信号训练出的单一部署模型；其自身架构仍可包含 MoE | 不表示把多份教师参数直接平均成一份权重 |

因此，V4 的“统一”说的是领域教师的行为信号被蒸馏进最终模型参数；它不意味着最终模型变成 dense，也不意味着模型服务端继续逐请求加载 10 多个领域教师。技术报告说明 V4-Pro 和 V4-Flash 都采用 MoE，因此训练阶段的领域教师模型与最终模型内部的 routed expert 是两条不同的“专家”轴。[技术报告摘要](https://arxiv.org/abs/2606.19348v1)

### 第一阶段：领域专家培养

设领域集合为 $D=\{d_{1},...,d_{K}\}$。对领域 $d_{k}$，先使用领域数据和示范做监督微调，再用该领域的 prompts 与 reward signals 做强化学习。V4 报告称专家训练沿用 V3.2 后训练流程，并在 RL 阶段使用 GRPO；报告列举数学、代码、Agent 和指令跟随作为目标领域示例，但没有列出所有专家 checkpoint 的名称和完整训练配方。报告还说最终多教师蒸馏阶段使用 10 个以上教师。[技术报告 §5.1.1–5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1)

对于领域 $d_{k}$，一个带目标掩码的 SFT loss 可以写成：

~~~math
\mathcal{L}_{\mathrm{SFT}}^{(k)}
=-\frac{1}{M_{k}}\sum_{t} m_{t}\log p_{\theta}(y_{t}\mid x,y_{1:t-1}),
\qquad M_{k}=\sum_{t} m_{t}>0.
~~~

$x$ 是 prompt/上下文， $y_{t}$ 是第 $t$ 个目标 token， $m_{t}\in{0,1}$ 标记该位置是否计入 loss， $M_{k}$ 是本批次参与监督的 token 数。若 prompt 和回答都应学习，掩码可以覆盖两者；instruction tuning 常只监督 assistant 目标区间。用有效 token 数归一化，可以避免不同长度样本的 loss 尺度随 batch 总 token 数任意变化。

随后在有领域 reward signal 的环境中做 GRPO（Group Relative Policy Optimization）。通常做法是对同一个 prompt 采样一组回答，用组内相对奖励估计优势，减少对独立 value model 的依赖。下面公式是常见的教学化组内标准化写法，**不是** V4 报告公开的精确 advantage、归一化或 clipping 配置：

~~~math
A_{i}=\frac{r_{i}-\mathrm{mean}(r_{1:G})}
{\mathrm{std}(r_{1:G})+\epsilon},
~~~

其中 $G$ 是同一 prompt 的回答数， $r_{i}$ 是 verifier、奖励模型或规则组合产生的 reward， $A_{i}$ 是组内相对优势，`std` 这里使用组内总体标准差。实际 GRPO 还涉及 policy ratio、clip、KL 项、token mask、长度处理和 rollout 过滤；V4 报告只说超参数与其既有研究接近，没有公开本章公式中的具体配置。GRPO 的通用推导和 V4 报告不能互相替代，前者帮助理解算法，后者支持关于 V4 的事实。

组内归一化能减少不同 prompt 的绝对奖励尺度差异，但它不是奖励正确性的证明。如果一组回答全部利用了 verifier 漏洞，最高的那个仍可能只是“漏洞利用得最好”。因此每个领域都需要独立检查器、反作弊测试、隐藏任务和人工抽样。

下面的 Python 3 标准库代码只演示组内标准化，不包含策略梯度、clipping、KL 约束或 rollout 服务。把代码保存为 `.py` 文件后，用 `python3 <文件名>.py` 执行；输入是同一 prompt 的有限数值奖励列表，输出为等长的组内 advantage 列表和其均值。

> **代码状态：静态审阅，未运行（2026-11-02；Python 标准库）。** 本轮检查了输入约束和计算路径，没有执行代码；数值结果由公式手算，不代表复现 DeepSeek-V4。

```python
import math


def group_advantages(rewards, eps=1e-8):
    if not rewards:
        raise ValueError("a group must contain at least one reward")
    if any(
        isinstance(r, bool)
        or not isinstance(r, (int, float))
        or not math.isfinite(r)
        for r in rewards
    ):
        raise ValueError("rewards must be finite real numbers")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    mean = sum(rewards) / len(rewards)
    variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(variance)
    return [(r - mean) / (std + eps) for r in rewards]


group = [0.2, 0.8, 0.5, 0.1]
advantages = group_advantages(group)
print("advantages:", [round(x, 3) for x in advantages])
print("mean advantage:", round(sum(advantages) / len(advantages), 6))
```

以代码中的奖励 `[0.2,0.8,0.5,0.1]` 手算，均值为 `0.4`，总体方差为 $[(-0.2)^2+0.4^2+0.1^2+(-0.3)^2]/4=0.075$，标准差约 `0.273861`。除以标准差后，优势约为 `[-0.730,1.461,0.365,-1.095]`，均值约为 `0`；代码中的 $\epsilon=10^{-8}$ 只避免分母为零。若奖励全相同，优势全为零，说明本组信号没有区分度，而不是模型已经学会任务。

生产训练还要单独记录 reward variance、全同组比例、verifier unknown 比例和过滤率。V4 报告没有公开这些诊断项的统计，因此它们是复现或设计训练时应保留的账本。


#### 推理 effort 也是专家训练维度

报告还披露，V4-Pro 和 V4-Flash 都支持三种 reasoning effort 模式，并为不同模式采用不同 RL 配置、长度惩罚和上下文窗口，使推理轨迹长度不同。Think Max 另在 system prompt 开头加入专门指令；报告用 `<think>` 和 `</think>` 标记思考段与回答段。[技术报告 §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1)

| 报告模式 | 作者描述的训练/生成特点 | 报告列举的用途 |
|---|---|---|
| Non-think | 较快，依据习惯或简单规则作答，使用简化响应格式 | 日常任务、紧急响应、低风险决定 |
| Think High | 进行较慢的显式逻辑分析，报告称其更准确 | 复杂求解、规划、中风险决定 |
| Think Max | 推理预算更充分；训练采用独立配置，system prompt 另加模式指令 | 探索模型推理能力边界 |

这是发布方对其模式设计和目标的说明，不等于三个 effort 在任意任务上都有稳定的准确率排序。公开材料没有列出每种模式的完整超参数、长度分布或因果消融，也没有说明这些 effort 专家如何计入“10 个以上教师”；不能把 serving 侧的 effort 档位、独立 checkpoint 数和 OPD 教师数量直接画等号。

要比较这三种模式，可以固定同一道代码审查题：检查解析器是否会把 `-3` 当成有效金额。每次都用同一仓库、测试、工具权限和解码评测集，再记录模式名、模型 revision、对应 RL 配置、长度惩罚、上下文窗口、system prompt、结果是否通过测试和实际 token 数。Think Max 还多一条 system prompt，所以不能只把三次输出长度不同解释成“推理多想了几步”。V4 报告没有公开这道题的模式结果；这里给的是可复用的比较过程，不预设哪个模式会胜出。

三种模式采用不同 RL 配置、长度惩罚和上下文窗口，因此上述比较衡量的是各个已发布模式的整体行为。若要单独归因“effort 档位”本身的效果，还需要另做控制变量实验；V4 报告没有提供这项消融。

#### 可验证任务与生成式奖励模型

奖励不是所有领域都能用同一种检查器得到。代码可运行测试，数学可核对最终答案或证明约束；开放式写作、复杂 Agent 轨迹和多维任务质量通常没有一个可靠的布尔判定。DeepSeek-V4 报告把两类问题分开：容易验证的任务可用规则 verifier 或测试；难验证任务使用 rubric-guided RL 数据，并用 Generative Reward Model（GRM，生成式奖励模型）评价策略轨迹。报告还称，actor 网络本身兼任 GRM，并对它进行 RL 优化，让生成能力与评价能力一同训练。[技术报告 §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1)

这个设计试图缓解“训练奖励需要大量人工标注”和“固定标量 reward 难以覆盖复杂质量标准”的问题。但要把它变成可审计流程，至少还要问清楚：rubric 从何而来、GRM 输出如何转换为策略更新所需信号、actor 给自己或同系列模型打分时如何避免偏袒、是否有独立人类评审校准。论文报告没有披露这些接口的完整 schema、独立校准结果和全部 reward 细节；“少量多样人工标注下更稳健”是作者报告的主张，不能当作已独立验证的普遍结论。

工程上仍应保留一组不参与训练的独立评估：人工盲评、隐藏测试、反 rubric 套路样本和跨领域负例。若 GRM 分数升高而任务完成率、事实正确率或安全指标不升，优化的可能是评分器偏好，而非真实能力。

例如，病历只确认“周二 10 点复诊”，模型摘要却额外写“患者已确诊肺炎”。一个简单 rubric 可以分别检查“时间来自记录”“没有添加未支持诊断”“下一步行动清楚”。若 GRM 给出的三个分项是 `[1,0,1]`，就能看见它不是把整段话判为一个含糊的 `0.67`；未支持诊断应触发硬性复核。这个分项和数值是教学构造，不是 V4 报告公开的 GRM schema 或输出。

### 为什么领域奖励要和权限分开

代码领域的测试通过、数学领域的答案正确、网络安全领域的漏洞发现都可以成为质量信号，但它们不能自动授予工具权限。一个模型可能生成了通过单元测试的 patch，却试图读取不必要的 secret；一个安全研究任务可能在模拟环境中允许 exploit，但生产系统不允许同样的动作。

训练记录应将结果质量和策略约束分开：

~~~math
S=C_{\mathrm{correct}}\cdot C_{\mathrm{format}}
\cdot P_{\mathrm{permission}}\cdot B_{\mathrm{budget}}.
~~~

$C_{\mathrm{correct}}$ 和 $C_{\mathrm{format}}$ 分别表示结果正确、输出格式通过的指示量； $P_{\mathrm{permission}}$ 和 $B_{\mathrm{budget}}$ 分别表示权限合规、预算未超限的指示量。这里的乘法表达“任一硬条件失败都不能称为完整成功”的语义。若权限或预算状态未知，不能强行填 0 或 1；应该保留 `unknown`，修复环境或隔离该轨迹。奖励高不能抵消越权、隐私泄露或未授权副作用。

这是面向 Agent 训练的一般安全设计要求，不是 DeepSeek-V4 报告披露的某个权限乘子或奖励实现。评估器给出“任务完成”与执行器允许“继续调用工具”是两个不同决定。

例如，任务要求修复代码且禁止修改测试文件。某个 patch 通过了独立功能测试，假设结果检查给 $C_{\mathrm{correct}}=1$、格式检查给 $C_{\mathrm{format}}=1$、预算检查给 $B_{\mathrm{budget}}=1$；但它同时改写了受保护的 `tests/test_discount.py`，所以 $P_{\mathrm{permission}}=0$，整体成功量 $S=1\times1\times0\times1=0$。质量奖励可以记录功能测试通过，执行器仍必须拒绝这个交付；不能用高准确率把权限失败平均掉。

## 第二部分：从学生状态到多教师分布目标

### 第二阶段：统一模型的 on-policy distillation

领域专家拥有不同的分布和行为风格。若只把教师预先写好的答案做离线 SFT，学生主要在固定示范前缀上学习；上线后，学生自己生成的错误前缀、错误工具参数和失败后的 observation 可能没有出现在示范里。[GKD 论文](https://arxiv.org/abs/2306.13649v3)把这类训练/生成分布错位作为动机，并让学生在自生成序列上获得教师反馈；它在摘要、翻译、算术推理和 instruction tuning 设置中报告了实验，不能直接外推为 DeepSeek-V4 的复现结果。

统一蒸馏让学生先 rollout，再让一个或多个领域教师在这些状态上提供 token 分布、下一步动作、错误批注、候选答案或最终 artifact。为了说明 Agent 场景中“学生状态”包含什么，可以把训练记录设计成：

~~~math
u=(x,s_{t},a_{t},o_{t+1},y,u_{T},v,\rho_{e}),
~~~

其中 $s_{t}$ 是学生在第 $t$ 步看到的完整状态， $a_{t}$ 是 token 或工具动作， $o_{t+1}$ 是环境 observation， $y$ 是最终结果， $u_{T}$ 是教师信号， $v$ 是 verifier， $\rho_{e}$ 是环境和协议版本。这是用于复现和审计的推荐 schema，不是 DeepSeek 报告披露的内部日志格式。若只记录用户 prompt 和最终文本，研究者就无法重建学生在哪个错误前缀上得到什么指导。

沿用“负数金额必须拒绝”的教学任务，一条记录可以写成：任务输入 $x$ 是“拒绝负数金额”；状态 $s_{t}$ 是学生把 -3 转成 3 的代码状态；动作 $a_{t}$ 是向 `src/amount.py` 写入该修改；观察 $o_{t+1}$ 是测试报告预期 reject、实际接受；产物 $y$ 是提交后的 patch；教师信号 $u_{T}$ 是“不要取绝对值，先保留符号并拒绝负数”；验证结果为 $v=\mathrm{fail}$；版本信息 $\rho_{e}$ 记录学生、代码仓库、测试和教师的各自 revision。读者可以据此还原教师看到的错误，而不只是看到最后一个失败分数。

学生和教师的状态协议还包括工具调用格式与思考轨迹的保留策略。V4 报告称，其工具调用使用专用 `|DSML|` token 与 XML 格式；作者报告该格式可减少转义失败和工具调用错误，但没有给出独立复现和可横比的误差幅度。做 OPD 时，工具 schema、特殊 token、tokenizer 和版本必须进入状态/动作契约，否则两个模型的同一位置 log-prob 可能对应不同动作。[技术报告 §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1)

报告还区分两种思考轨迹管理：工具调用对话会跨工具返回和新的用户消息保留思考历史；一般聊天则在新用户消息到来时丢弃先前思考内容。若 Agent 框架把工具调用模拟成普通 user message，报告指出它可能不进入工具调用路径。这个披露说明 `context_policy` 会改变学生 rollout 实际看到的前缀，因而应与 prompt 模板、工具协议和模型 revision 一并记录；它是 V4 报告描述的策略，不是所有系统都应复制的默认设置。[技术报告 §5.1.1](https://arxiv.org/html/2606.19348v1#S5.SS1)

DeepSeek-V4 报告将多教师目标写成加权 reverse KL。把它展开到学生 rollout 访问到的前缀上，可以写为：

~~~math
\mathcal{L}_{\mathrm{OPD}}(\theta)
=\mathbb{E}_{s\sim d_{\pi_{\theta}}}
\left[\sum_{i=1}^{N}w_{i}\,
D_{\mathrm{KL}}\left(
\pi_{\theta}(\cdot\mid s)\|\pi_{E_{i}}(\cdot\mid s)
\right)\right].
~~~

$d_{\pi_{\theta}}$ 表示由学生策略访问到的状态分布， $\pi_{E_{i}}$ 是第 $i$ 个专家教师， $w_{i}$ 是报告所说的教师相对权重。报告解释，学生应在数学状态上向数学教师学习、在代码状态上向代码教师学习；但它没有公开 $w_{i}$ 是固定的、按样本指定的还是由何种路由器计算。因此公式中的状态期望用于解释 on-policy，不能被读成完整复现配方。论文给出的核心形式是 $\sum_{i} w_{i} D_{KL}(\pi_{\theta}\|\pi_{E_{i}})$，而不是本文为读者补上的状态期望记法。[技术报告 §5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1)

在一个固定前缀 $s$ 上，若学生分布为 $p_{S}$、教师分布为 $p_{T}$，reverse KL 为：

~~~math
D_{\mathrm{KL}}(p_{S}\|p_{T})
=\sum_{v} p_{S}(v\mid s)\log\frac{p_{S}(v\mid s)}{p_{T}(v\mid s)}.
~~~

权重方向很重要：每个 token 的差异由学生概率 $p_{S}(v\mid s)$ 加权，所以学生已经几乎不考虑的 token，在 reverse KL 中通常贡献很小；forward KL 则是 $D_{\mathrm{KL}}(p_{T}\Vert p_{S})=\sum_{v\in\mathcal{V}}p_{T}(v\mid s)\log\bigl(p_{T}(v\mid s)/p_{S}(v\mid s)\bigr)$，由教师概率加权，更关注覆盖教师有质量的区域。reverse KL 因而常表现出偏向学生当前主要模式的性质，但它可能漏掉学生尚未探索到的教师模式。对词表做完整求和消除了动作抽样误差，不会自动解决 student support、教师覆盖或状态分布的问题。

学生先按 $p_{S}$ 采样 token 时，可以用下式构造一个**采样估计量**：

~~~math
\hat A_{t}^{\mathrm{KD}}
=\mathrm{sg}\!\left[
\log\frac{p_{T}(a_{t}\mid s_{t})}{p_{S}(a_{t}\mid s_{t})}
\right],
\qquad a_{t}\sim p_{S}(\cdot\mid s_{t}).
~~~

$\mathrm{sg}$ 表示 stop-gradient。这个 log-ratio 不是一条可以直接当作监督标签的 reward；在 sampled-token 方案里，它作为 policy-gradient surrogate 的 advantage 信号，仍要乘上学生策略的梯度。学生采到一个教师也认为更好的 token 时，log-ratio 为正；反之为负。[MiniLLM](https://arxiv.org/abs/2306.08543v6) 也研究了 reverse-KL 与 on-policy 优化，但它的序列级目标、信用分配方法和模型规模实验属于另一套具体算法，不能把“都用了 reverse KL”理解成完全相同的实现。

Teacher 和 student 至少要在同一 tokenization、词表映射、prompt 模板、状态版本和动作定义下比较分布。否则“同一个 token ID”或“同一位置的 log-prob”未必表示同一个动作。服务失败、教师拒答、词表对不齐或版本不匹配时，不能把缺失 log-prob 当成极低概率。

#### 为什么 V4 报告选择全词表 logit distillation

只抽一个学生采样 token 来估计某个前缀上的 reverse-KL，估计器无偏并不代表单次信号稳定。下面用三 token 词表手算：

| token | 学生 $p_{S}$ | 教师 $p_{T}$ | $\ln(p_{S}/p_{T})$ | 从学生采到该 token 的概率 |
|---|---:|---:|---:|---:|
| A | 0.60 | 0.70 | -0.154 | 0.60 |
| B | 0.30 | 0.20 | 0.405 | 0.30 |
| C | 0.10 | 0.10 | 0.000 | 0.10 |

精确求和得到 $D_{\mathrm{KL}}(p_{S} \Vert p_{T}) = 0.60\times(-0.154) + 0.30\times0.405 + 0.10\times0 \approx 0.029$ nat。若每次只抽一个 token，样本可能是 `-0.154`，也可能是 `0.405`；当真实 KL 只有 `0.029` 时，单样本波动比均值大得多。把所有词表项的概率都放进求和，可在这个前缀上直接算出 KL 及其对 logits 的梯度，消除“只抽到哪个 token”引入的采样噪声。它仍然要采样学生前缀，所以序列/状态分布的波动并没有消失。

下面的 Python 3 标准库示例输入两个已归一化、词表对齐的离散分布，输出精确 reverse KL，以及“只采一个 student token 来估计 KL”时单样本 log-ratio 的标准差。把代码保存为 `.py` 文件后，用 `python3 <文件名>.py` 执行。它只核算固定前缀上的概率账本，不实现模型梯度或完整 OPD：

> **代码状态：静态审阅，未运行（2026-11-02；Python 标准库）。** 本轮检查了概率归一化、教师支持集和数值路径，没有执行代码；输出值为静态推演，不代表教师模型或训练复现。

```python
import math


def reverse_kl_and_sample_std(student, teacher):
    if (
        not isinstance(student, (list, tuple))
        or not isinstance(teacher, (list, tuple))
        or not student
        or len(student) != len(teacher)
    ):
        raise ValueError("distributions must be non-empty and have equal length")
    probabilities = list(student) + list(teacher)
    if any(
        isinstance(p, bool)
        or not isinstance(p, (int, float))
        or not math.isfinite(p)
        or p < 0
        for p in probabilities
    ):
        raise ValueError("probabilities must be finite and non-negative")
    if not math.isclose(sum(student), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("student probabilities must sum to one")
    if not math.isclose(sum(teacher), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("teacher probabilities must sum to one")

    terms = []
    for p_s, p_t in zip(student, teacher):
        if p_s == 0:
            continue
        if p_t == 0:
            raise ValueError("teacher support must include every student-supported token")
        terms.append((p_s, math.log(p_s / p_t)))

    kl = sum(p_s * log_ratio for p_s, log_ratio in terms)
    variance = sum(p_s * (log_ratio - kl) ** 2 for p_s, log_ratio in terms)
    variance = max(0.0, variance)
    return kl, math.sqrt(variance)


kl, sample_std = reverse_kl_and_sample_std(
    [0.60, 0.30, 0.10],
    [0.70, 0.20, 0.10],
)
print(f"reverse KL: {kl:.5f} nat")
print(f"one-token estimator std: {sample_std:.5f} nat")
```

按公式手算，输出应约为 `reverse KL: 0.02915 nat`、`one-token estimator std: 0.25046 nat`。方差来自该示例的单个采样 token；它不是训练梯度标准差，也不能代表 V4 实测稳定性。

DeepSeek-V4 报告指出，已有实现常把 full-vocabulary KL 化为逐 token sampled estimate，再复用 RL policy loss；作者认为这种做法梯度方差较高、训练容易不稳定，于是选择 full-vocabulary logit distillation。应把结论说准确：这是作者报告的训练设计与动机，不是所有 token-level OPD 必然不稳定，也不说明 V4 的总训练梯度没有任何方差。报告没有提供让 sampled 与 full-vocabulary 两种 OPD 在其余条件完全相同时的公开消融表。[技术报告 §5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1)

#### 多教师冲突不是简单“取平均”

报告把多个教师的 reverse KL 按相对权重求和。在固定状态、不加额外约束且所有相关 token 上教师概率非零时，最小化该目标的学生分布满足：

~~~math
p^*(v\mid s)
=\frac{\prod_{i} p_{E_{i}}(v\mid s)^{w_{i}/W}}
{\sum_{u}\prod_{i} p_{E_{i}}(u\mid s)^{w_{i}/W}},
\qquad W=\sum_{i} w_{i}.
~~~

也就是说，它是教师分布的归一化加权几何平均。若同一状态上两位教师等权，且它们给出 $p_{A}=(0.9,0.1)$ 与 $p_{B}=(0.2,0.8)$，使目标最小的分布是 $(\sqrt{0.18},\sqrt{0.08})$ 归一化后得到 $(0.6,0.4)$。直接对概率向量取算术平均则是 $(0.55,0.45)$；两者不是同一个目标。

这个两动作例子说明：当任务相关性不一样时，教师权重会改变学生最终偏好的分布；如果把所有教师不加区分地作用到所有状态，互相冲突的偏好可能被折中掉。V4 报告说明学生会按当前任务上下文选择相关能力，但没有披露具体路由器或冲突裁决规则。下节的 task label、verifier 和人工升级规则是工程设计建议，不是 V4 的已披露实现。

### 教师选择与冲突：报告披露了什么

报告说明，学生应结合当前任务上下文向相关教师学习；目标领域例子包括数学、代码、Agent 和指令跟随，OPD 阶段使用 10 个以上教师。公式中的 $w_{i}$ 表示各教师的相对重要性。但报告没有给出可复现的教师路由器、具体权重表、权重是否随状态变化或无匹配教师时的回退规则。因此不能把下面的建议表说成 DeepSeek-V4 的实现。[技术报告 §5.1.2](https://arxiv.org/html/2606.19348v1#S5.SS1)

如果工程团队要实现自己的多教师路由，可以把路由条件和可审计信号显式化：

| 训练状态 | 可选择的教师信号 | 需要检查的风险 |
|---|---|---|
| 明确代码任务 | 代码教师的 logits、patch、测试诊断 | 测试过拟合、忽略副作用、环境状态错配 |
| 数学/推理任务 | 数学教师分布、可验证答案或步骤批注 | 过程错而答案偶然正确、教师不确定性未表达 |
| 多工具长任务 | Agent 教师的下一步动作、状态摘要、artifact | 过期 observation、重复副作用、工具权限越界 |
| 跨领域任务 | 多教师候选、按状态赋权、独立 verifier | 错误路由、信号冲突、推理与存储成本上升 |
| 无匹配教师或教师失败 | 延后监督、通用教师或人工升级 | 错误迁移；若静默跳过则形成训练盲区 |

教师不能只根据用户最后一句话路由。相同文本可能处在不同 workspace、权限和工具状态；这些外部状态属于训练单元的一部分。训练日志应存储候选教师、最终权重、选择理由、模型 revision、教师失败原因和冲突记录。跨领域冲突应保留多个候选及其理由，再由独立 verifier、规则或人工裁决，而不是静默覆盖。

## 第三部分：把全词表目标落进可调度的训练系统

### 全词表蒸馏需要怎样的教师调度

全词表目标不是只保存“教师选中的下一个 token”。对每个学生前缀，训练要拿到教师对整个词表的分布；多教师还会把教师权重、教师推理和 logits 缓冲的成本乘上去。可以先估算 logits 本身的体积：假设一批有 8,192 个 token 位置、词表 100,000 项、每个 logit 用 BF16 两字节表示，那么单个教师 logits 是

~~~math
8{,}192\times100{,}000\times2
=1{,}638{,}400{,}000\text{ bytes}\approx1.53\text{ GiB}.
~~~

10 个教师同时保存就约 15.3 GiB；这还不包括教师权重、前向激活、学生梯度、优化器状态或轨迹数据。这是一个透明的内存账本示例，不是 V4 报告中的 batch、词表 dtype 或实测配置。

为什么缓存 hidden state 而不是 logits？对一个前缀 $s$，教师末层表示 $h_{T}(s)\in R^d$ 经过词表输出头变成 logits：

~~~math
z_{T}(s)=W_{\mathrm{out},T}h_{T}(s)+b_{T},
\qquad W_{\mathrm{out},T}\in\mathbb{R}^{|V|\times d}.
~~~

$h_{T}$ 只有 $d$ 个数，logits 有 `|V|` 个数。若二者采用同样 dtype 且 $|V|>d$，暂存 hidden state 比暂存 full-vocabulary logits 更省空间；代价是训练时必须重新加载输出头并计算完整 logits。因此该做法把“大量持久化 logits”的内存/存储压力转成“按需读输出头并重建”的计算和 I/O。注意 $z_{T}$ 仍是未归一化分数，形成 KL 前要经 `softmax` 得到 $p_{T}$；学生侧的 logits 也要按同一词表位置形成 $p_{S}$。

DeepSeek-V4 报告披露了针对这一瓶颈的系统设计：教师权重放在集中式分布存储中，做教师前向时再按需加载，并使用类似 ZeRO 的参数分片（把参数切片分散到多设备）降低单机 I/O 和 DRAM 压力；不把所有教师的 full-vocabulary logits 长期物化，而是集中缓存教师最后一层 hidden states，在学生训练时加载对应教师的输出头并即时重建 logits。数据派发按 teacher index 排序，使一个 mini-batch 只加载对应教师头，并让 GPU 上同时最多驻留一个教师输出头。权重和 hidden states 的加载/卸载异步执行，专用 TileLang GPU kernel 计算全词表 exact KL，并减少动态内存分配。报告还称其框架面向“有效无上限”的教师数设计，单个教师可能达到 trillion-parameter 规模；这是基础设施支持能力的描述，不能反推 V4 实际用了无上限数量或每位教师都达到该规模。[技术报告 §5.2.2](https://arxiv.org/html/2606.19348v1#S5.SS2)

这组优化分别打在三类瓶颈上：参数分片与按需读取处理“教师权重太大”；hidden-state 缓存替代长时间保留 `[token, vocab]` logits；按教师排序和异步传输减少反复换头与关键路径 I/O。它们让 full-vocabulary 多教师 OPD 可执行，但不消除教师前向 FLOPs、分布式存储吞吐、教师版本管理和采样状态成本。报告没有给出可用于通用容量规划的峰值显存或端到端加速比，实际系统仍应测教师调用量、logits 重建时间、I/O 等待和每个成功样本成本。

用四条样本说明“按 teacher index 排序”：原始 batch 顺序是 `数学、代码、数学、代码`，每条样本都需要一个输出头。调度器先排成 `数学、数学、代码、代码`，便可先加载数学教师的头处理两条，再换成代码教师的头处理两条；教师头切换从 3 次降到 1 次。这个合成 batch 只说明调度动作。重排后仍要保留每条样本原来的教师权重和 loss 分母，否则吞吐优化会悄悄改变数学/代码训练比例。

按教师索引排序有一个需要一起审计的数据影响：同一小批次里只载入一个输出头，减少了 GPU 上的权重切换，却可能改变 batch 的领域组成和各教师信号的等待时间。实现者应保持每个样本原有的教师权重与 loss 分母，核对分域样本数、队列等待时间和参数驻留峰值；否则看起来像是缓存/调度的变化，实际比较却同时改变了训练 mixture。集中缓存的 hidden state 也必须带上教师 revision、student 前缀和 tokenizer/协议版本，否则节省出来的存储会换来无法发现的过期监督。

这套教师调度位于更大的 rollout 与执行系统中。报告 §5.2.3 描述 token 级 WAL 和可抢占生成恢复，§5.2.4 描述百万 token rollout 数据的元数据/逐 token 字段分离，§5.2.5 描述 DSec 沙箱平台。它们决定训练轨迹能否续接、Agent 环境怎样执行及数据怎样进入 batch；教师调度的内存优化不能替代这些系统的恢复、隔离和容量审计。第五册[第十四章](14-训练系统综合设计与故障诊断.md)提供训练状态、恢复连续性和资源账本的通用排查入口，具体 V4 披露仍以[技术报告 §§5.2.3–5.2.5](https://arxiv.org/html/2606.19348v1#S5.SS2)为准。

### 一个可审计的训练循环

下图把报告披露的两阶段关系与本章建议的审计点放在一起。教师路由、日志字段和评估门禁是实现建议；论文没有公开可逐步复现的全部训练脚本。

```text
领域任务/奖励 -> 专家 SFT -> 领域 rollout -> GRPO -> 多个领域教师
                                                   |
统一学生 -> 自己 rollout -> 学生前缀 -> 选择/加权相关教师 -> 全词表 logits
                                                   |               |
                                            加权 reverse KL <- exact KL kernel
                                                   |
                                             更新统一学生
                                                   |
                         独立的领域、跨领域、安全、恢复与成本评估
```

每一轮都应保存模型 revision、tokenizer、模板、环境镜像、工具 schema、奖励版本、verifier 版本、教师候选/权重、采样参数和资源消耗。否则统一模型分数变化时，无法判断是能力合并有效，还是任务、工具、教师路由或判定器发生了变化。

学生 rollout 不能只保留最终答案。至少要保留错误动作、工具 observation、工作区 diff、测试结果、权限决策和恢复动作。教师的最终 patch 可以作为结果监督，但没有失败上下文，学生仍然学不会如何从错误状态恢复。

### 工程成本与失败模式

两阶段流程会增加教师推理、轨迹存储、验证器执行和多领域调度成本。对多教师 full-vocabulary OPD，单位训练任务成本至少要拆开学生 rollout、每个教师的前向、logit 重建与 KL、验证和 I/O：

~~~math
C_{\mathrm{task}}
=C_{\mathrm{rollout}}
+\sum_{i=1}^{N}q_{i}c_{\mathrm{teacher},i}
+C_{\mathrm{logits/KL}}+C_{\mathrm{verifier}}+C_{\mathrm{I/O}}+C_{\mathrm{storage}}.
~~~

令总成本按“每训练任务”计量： $C_{\mathrm{rollout}}$ 是学生生成轨迹的成本， $q_i$ 是教师 $i$ 在该任务中需要评分的学生状态数， $c_{\mathrm{teacher},i}$ 是教师 $i$ 每处理一个状态的前向成本，因此二者相乘后也是每任务成本；教师覆盖、采样策略和数据路由会改变 $q_i$。 $C_{\mathrm{logits/KL}}$ 是输出头重建与 exact KL 计算成本， $C_{\mathrm{verifier}}$ 是验证成本， $C_{\mathrm{I/O}}$ 是参数、hidden state 和轨迹传输成本， $C_{\mathrm{storage}}$ 是持久化成本。这样各项都落在同一任务成本口径上。全词表方案省去的主要是 sampled-token 近似带来的动作采样噪声，并没有省去教师前向、输出头计算或分布式读写。

用假设的统一成本点做一次逐项核算。若学生 rollout 花 `1.20` 点，数学教师处理 `200` 个状态、每状态 `0.002` 点，代码教师处理 `50` 个状态、每状态 `0.004` 点，则两位教师合计 $200\times0.002+50\times0.004=0.60$ 点。再假设输出头重建与 KL 为 `0.50` 点、verifier 为 `0.15` 点、I/O 为 `0.25` 点、存储摊销为 `0.10` 点，总成本为 $1.20+0.60+0.50+0.15+0.25+0.10=2.80$ 点/任务。若独立同分布任务的成功率为 `0.70`，简化的期望成本为 $2.80/0.70=4.00$ 点/成功任务。

再假设按需路由把教师处理量降为数学 `100` 个状态、代码 `20` 个状态，教师项降至 `0.28` 点，总任务成本降至 `2.48` 点；若成功率同时降至 `0.55`，单位成功成本变成 $2.48/0.55\approx4.51$ 点。这个合成例子说明，只比较每次训练成本会高估稀疏调用的收益；真实决策还要测长尾状态覆盖、跨域回归和 I/O 是否随路由一起变化。这些数字都是教学假设，不是 DeepSeek-V4 的训练成本。

若实现团队需要降低成本，可把“按需调用教师”“先查轻量 verifier”“仅在失败/低置信状态请求更强教师”作为实验假设。但这会改变哪些学生状态获得蒸馏监督，必须同时测能力和覆盖率；不能只看教师 token 数下降就断言效率提高。

常见失败模式包括：

- **领域隔离过强**：专家在自己的 benchmark 很强，跨领域任务互相干扰。
- **教师冲突**：不同教师对同一状态给出不同动作；加权 reverse-KL 会形成按权重决定的分布目标，教师/学生/验证器可能都不再偏好最终折中。
- **验证器漏洞**：GRPO 优化了检查器捷径，而不是任务目标。
- **状态版本漂移**：教师和学生看到的模板、工具或 workspace 不一致，KL 信号失去语义。
- **教师覆盖过宽**：多余教师调用增加前向与 I/O 成本；如果能力提升没有跟上，单位有效样本成本会上升。
- **长轨迹信用分配困难**：只在结尾给 reward，早期错误很难定位；过程奖励又可能引入捷径。

## 第四部分：比较合并路线并核算采用条件

### 代表性方案解决了什么，各自牺牲什么

“把多个专家合成一个模型”不是一个单一算法。下面按发生层次比较几种代表方案，避免把参数合并、离线模仿、在线蒸馏和推理时路由混为一谈：

| 方案 | 它解决的问题与机制 | 证据中实际改善了什么 | 主要限制，以及适用条件 |
|---|---|---|---|
| 保留多个模型，推理时路由/集成 | 每个领域保留各自 checkpoint，运行时按任务选择或组合 | 避免训练时把领域参数提前压到一份模型里；领域行为可独立升级 | 需要在线路由、多个模型常驻或重复推理，增加延迟、显存、故障面；如果选错教师，结果仍会错。它是 serving 架构选项，不是 V4 报告披露的后训练做法 |
| 权重平均 / Model Soups | 对兼容模型的参数做平均，目标是在不增加推理模型数的情况下得到一个权重集 | Model Soups 在共享预训练模型的 fine-tuning 实验中报告准确率与分布外鲁棒性改善，且没有额外推理/内存成本 | 原论文研究的是特定预训练模型的 fine-tuned checkpoints；参数坐标和低损失区域条件很重要。不同领域 RL 专家可能存在功能冲突，不能把该结果当作 V4 多专家合并已成功的证据 |
| 离线 response distillation / SFT | 教师先为固定 prompts 生成答案，学生对答案做行为克隆 | 数据易缓存、训练可批量化，教师不必在每个学生状态上实时响应 | 学生偏离示范前缀后可能暴露分布错位；教师回答也只告诉学生一个/少数目标序列，不一定保留完整词表排序 |
| GKD / 学生状态上的条件蒸馏 | 学生先生成序列，再在自身前缀上让教师提供反馈；可选择 forward KL、reverse KL 或 JSD 等局部目标 | GKD 在摘要、翻译、算术推理和 instruction distillation 任务中报告 on-policy 数据改善；具体收益绑定其 T5 模型和任务设置 | 任务、学生容量和 divergence 会影响结果；局部条件分布拟合不自动等于完整序列目标，也不证明多教师超大模型系统可扩展 |
| MiniLLM / sequence-level reverse KL | 用学生序列分布拟合教师，并用 on-policy 优化处理生成分布与 exposure bias | 作者报告在其 120M–13B 指令跟随模型设置中改善输出质量、长文本和校准等指标 | 序列级估计涉及长轨迹信用分配与采样方差；实验范围不是 V4 的 10+ 专家、多万亿参数教师配置 |
| DeepSeek-V4 报告中的 full-vocabulary multi-teacher OPD | 学生在自身前缀上同时向相关专家教师拟合完整词表分布；用 reverse KL 把教师行为信号写入统一学生 | 报告称使用 10 个以上领域教师，选择 full-vocabulary logit distillation，并公开了教师权重分片、hidden-state 缓存和输出头调度设计 | 教师路由/权重细节和与 sampled OPD 的受控消融未公开；教师前向与 full-vocabulary KL 成本仍高。报告支持“采用了这套方法”，尚不足以单独归因最终 benchmark 增益 |

这几种方法可以串联：离线 SFT 可作初始化，领域 GRPO 先提高教师专长，OPD 再训练学生处理自己的状态；推理时仍可用模型内部 MoE 承担 token 级稀疏计算。真正要比较时，应固定底模和数据，至少做领域 SFT、SFT+GRPO、response distillation、sampled-token OPD、full-vocabulary OPD 的消融，并同时报告各域质量、跨域任务、能力回归、每个有效样本所需教师 FLOPs、I/O、显存和失败恢复。以上是建议的实验矩阵，不是 V4 报告已经完成的全部对照。

选择路线时，先问合并发生在哪一层、上线后能否继续承担多个模型，以及训练期能否访问学生状态。若必须快速上线而各领域能力需要独立升级，推理时路由保留了分支自治，但要为额外模型调用、延迟和故障面付费；若学生部署要保持单模型形态，离线 SFT 的数据生产更简单，OPD 则能让教师在学生自己的前缀上提供更丰富的条件分布信号，但会增加教师和全词表计算成本。权重平均改变参数，不提供逐状态教师判断；GKD 和 MiniLLM 都处于学生状态上的蒸馏家族，但它们的损失、信用分配和证据设置与 V4 报告方案并不相同。表中的论文实验各自回答不同问题，不能据此排出一个脱离任务和预算的优劣次序。

把表转换成实验设计时，可以为每条路线分别锁定五个字段：合并对象（参数、固定文本还是条件分布）、教师/学生轨迹从哪里来、训练时教师何时被调用、部署模型数量、证据所覆盖的任务和预算。比如只有共享初始化和兼容的 fine-tuning checkpoint 时，Model Soups 的假设才值得先测；手头只有固定 prompt-answer 数据且教师接口贵时，离线 SFT 是可缓存的基线；若主要故障发生在学生自己的错误前缀或工具状态，student-state distillation 更直接地触及这个分布缺口。即使选择了 OPD，还要继续比较采样 token 目标和完整词表目标，以及单教师、稀疏路由和多教师的成本。这个顺序能把“方法名称”还原成可证伪的约束和对照组。

用一个假设的部署账本演示路由与统一模型的规模取舍。假设团队已验证两路线都达到相同的成功率、安全和分域质量门槛；保留领域模型在线路由每个请求需 1.8 成本点，单一蒸馏学生每个请求需 1.1 点，而完成专家和蒸馏训练的一次性摊销预算为 700 点。请求数为 $N$ 时，路由路线为 $1.8N$，统一学生为 $700+1.1N$；令二者相等得 $N=700/(1.8-1.1)=1,000$。若只服务 500 个请求，路由账为 900 点、学生路线为 1,250 点；服务 1,500 个请求时，两者分别为 2,700 和 2,350 点。这个 break-even 例子只比较假设成本，并把质量门槛视为已满足；真实选择还要把训练失败率、专家更新频率、教师服务 SLA、长尾任务和每次成功成本纳入同一账本。数字不代表 V4 的训练或服务测量。

这个算例还假设任务同分布、质量门槛都已通过，且蒸馏成本可以覆盖整个服务周期。实际工作负载若由不同领域构成，应分别计算各域成功成本和最低质量门槛，避免低成本高频任务掩盖稀有领域退化；专家频繁更新时，也要缩短蒸馏成本的摊销周期。若一条路线失败后需要重试，成本分母应使用最终独立成功任务数，而非调用数。V4 报告没有公开足以代入该账本的端到端训练与服务成本，因此这里只能给出决策方法，不能算出 V4 的实际 break-even。

根据这些限制，可以提出下面的改进实验。它们是从失败机制推导的研究假设，不能说成 DeepSeek 已采用或已验证的后续方案：

| 已识别瓶颈 | 可检验的改进假设 | 至少要测什么 | 新风险 |
|---|---|---|---|
| 多教师偏好冲突、路由算法未公开 | 用任务标签/状态分类器生成稀疏教师权重；教师不确定或相互冲突时转 verifier/人工 | 路由混淆矩阵、分域成绩、跨域失败、教师覆盖率 | router 错误会把学生带向错误 teacher；人工样本会改变数据分布 |
| 全词表教师 forward 与读写成本高 | 仅在学生失败、低置信或高风险状态调用强教师；预取下一 mini-batch 所需教师参数，复用带 revision key 的 hidden states | 每个有效任务的教师 FLOPs、I/O 等待、显存峰值、成功率和分域覆盖 | 节省 token/算力可能减少长尾状态监督；缓存旧 revision 会造成错监督 |
| GRM 与 rubric 可能相互强化偏差 | 对 GRM 做独立人评校准、隐藏 rubric 变体、对抗式评分与跨领域负例 | 人评相关性/一致性、排序稳定性、分数涨而事实/任务正确性下降的比例 | 评测集泄漏、GRM 与人评共享偏差、把评分协议过拟合成新的 reward hack |
| 学生 rollout 来自旧 checkpoint 或工具环境 | 绑定 student revision / tokenizer / tool schema，限制 policy lag 并按版本分层复用 rollout | 行为策略与训练策略 log-ratio、陈旧轨迹比例、工具 observation 回放差异 | 更频繁重采样提高成本；过严过滤会降低有效数据量 |
| 只拟合教师分布并不保证真实任务结果 | 让 OPD 与独立 outcome/verifier 指标共同进入阶段性 gate，并做“仅 OPD / 仅 outcome RL / 组合”消融 | 结果正确、恢复、安全、跨域泛化、单位成功成本 | 多目标梯度冲突；verifier 错误重新进入优化环 |

代表来源：[GKD](https://arxiv.org/abs/2306.13649v3)、[MiniLLM](https://arxiv.org/abs/2306.08543v6)、[Model Soups](https://proceedings.mlr.press/v162/wortsman22a.html) 与 [DeepSeek-V4 技术报告 v1](https://arxiv.org/abs/2606.19348v1)。这些实验来自不同模型、数据和任务，表中比较的是机制与证据范围，不是横向分数排名。

## 第五部分：V4.1-Flash 后续披露：扩展数据与环境管线

V4.1-Flash 的后训练报告称没有引入新的后训练算法，仍采用 SFT→RL→OPD，并把主要变化放在训练数据与环境的生产方式上。报告描述自动合成可验证任务、构造可交互的 agent 环境，并逐步扩大 RL 使用的数据、任务和 rollout；任务由“问题、环境、验证系统”组成，难度与正确性用于质量判断，训练轨迹还会为后续质量复核提供证据。[技术报告 v1 §5.1](https://arxiv.org/html/2609.19969v1#S5.SS1)

把这三个部分落到一个**教学构造**上：问题是“金额解析器必须拒绝 `-3`”；环境是一份隔离的代码仓库，模型能改 `src/amount.py`、运行测试，但不能改测试文件或访问网络；验证系统检查负数被拒绝、正数仍能解析，并检查 patch 没有写入测试或额外文件。模型的每次修改、测试输出和权限拒绝都成为可复核轨迹。V4.1 报告没有披露这个具体任务，它只提供“问题—环境—验证系统”这一组织方式。

V4 报告称统一学生阶段使用“10 个以上”教师；V4.1-Flash 报告另称最终跨领域全词表 OPD 阶段使用 40 多个教师模型，并描述异步生成、按需切换和训练配置动态调整。[技术报告 v1 §5.2.4](https://arxiv.org/html/2609.19969v1#S5.SS2.SSS4) 这是两份不同版本报告各自披露的规模，不能仅凭数字断定教师集合的变化带来了能力提升；也不能把发布方对数据规模、可验证性与结果的归因直接推广成其他任务的普遍规律。报告没有提供可供外部逐项复现的完整合成器、环境集合和训练数据清单；具体实施仍需独立检查任务难度、verifier 正确性、环境覆盖和单位有效样本成本。

读者可以沿本册的前置章节拆解这条管线：第 2 章讨论训练数据契约与质量，第 16 章讨论 verifier 和可验证奖励，第 17 章解释学生状态上的 OPD。把任务合成、环境反馈和教师蒸馏分别验收，才能判断变化来自数据覆盖、奖励可靠性还是优化信号。

DeepSeek 官方在 2026-09 的 DeepSeek-V4.1-Flash 发布页进一步给出面向部署的摘要：552B 参数 MoE、非对称 Causal Encoder–Decoder（输入侧约 8B active、输出侧约 16B active）、原生视觉理解；发布页称相对上一代 KV cache 的 HBM 占用约 1/4、SSD 存储约 1/8，API 中 V4-Flash/V4-Flash-Vision-Exp 临时路由到 V4.1-Flash。第三方云平台模型页（如 2026-12 的模型文档）另列出 1M 上下文、384K 最大输出及快照版本信息。上述 KV/参数/窗口数字是发布方或平台文档声明，架构与接口事实要和训练效果分开；本页没有提供独立复现或完整训练配方，选型时仍须核对具体 checkpoint、推理服务、成本/延迟和目标任务。[DeepSeek-V4.1-Flash 发布页](https://www.deepseek.com/news/deepseek-v4-1-flash/)

## 本章面试题

**Q1：为什么不直接把所有领域数据混合训练，而先培养领域专家再统一蒸馏？**
回答要点：不同领域的 reward、工具状态和成功标准可能冲突，统一混训会互相干扰；先分领域培养专家再用 OPD/蒸馏统一，是一种处理路线。但报告没有给出与“全程混合训练”完全受控的对照，不能断言它一定更好；要检查数据/奖励/工具冲突与独立任务结果。

**Q2：GRPO 的组内优势解决什么问题，又依赖什么？**
回答要点：同一任务采多条样本做相对比较，降低跨 prompt 奖励尺度差异，并可去掉独立 value model 的显存/依赖；但仍依赖可靠 reward/verifier、足够采样和组内差异，奖励全同/组太小/长度偏置会引入问题。

**Q3：On-policy distillation 和 RL 有什么区别？两者怎样串联？**
回答要点：RL 直接按任务/环境奖励更新策略；OPD 让学生在自己的状态上匹配教师分布或动作/轨迹。两者都需要 rollout，但信号来源不同：领域专家可先用 SFT/GRPO 训练，再以专家为 teacher 对学生做 OPD；教师质量、状态覆盖、KL/词表对齐和成本仍需单独评估。

**Q4：领域专家会在推理时一起加载吗？这和 MoE 的路由专家有什么不同？**
回答要点：报告中的领域专家主要是后训练/蒸馏阶段的完整 teacher checkpoints，不是推理时逐请求加载的 10 多个模型；最终模型仍可是 MoE，其 routed experts 是层内结构。不能把 teacher 数量当作推理服务显存/延迟要求。

**Q5：如何证明统一模型真的学会了领域能力？**
回答要点：用未参与训练/蒸馏的跨领域任务、真实工具/环境回放，固定模型/工具/提示/预算，分别测结果正确、证据/引用、权限合规、恢复能力、token/工具成本与教师调用；比较领域专家/基线/混合基线，保留失败与长尾，不能只看蒸馏 loss/训练集分数。

**Q6：V4 报告说 OPD 替代了 mixed RL，是否意味着后训练不再用 RL？**
回答要点：不是。领域教师先用领域数据和 GRPO/RL 训练，OPD 替换的是后续统一学生阶段的 mixed-RL 路线；不同阶段的训练信号/目标不同，不能把“最终阶段用了 OPD”理解成全流程取消 RL。

**Q7：为什么采用 full-vocabulary KL？V4 与 V4.1-Flash 的教师集合/推理配置有什么披露边界？**
回答要点：full-vocabulary KL 在学生前缀上对完整词表求和，避免只抽一个 token 带来的高方差/局部估计噪声，但学生前缀仍靠 rollout 采样，教师质量、状态覆盖、路由与教师前向成本仍需处理。V4 报告称统一学生阶段使用 10 个以上教师；V4.1-Flash 报告称最终跨领域 full-vocab OPD 使用 40 多个教师，并描述异步按需切换/缓存/输出头；两组数字来自不同版本报告，不能仅凭数量断言收益或通用成本。Non-think/Think High/Think Max 也不只是推理 token 档位，报告称其涉及不同 RL 配置、长度惩罚和上下文窗口，需分别审计。

**Q8：V4.1-Flash 的后续披露（合成任务、交互环境、更多教师）应该怎样验证和复现？**
回答要点：把“问题—环境—验证系统”的任务构造、数据合成、verifier 正确性/覆盖、工具沙箱/权限、异步 rollout、教师路由/版本/成本分别做审计；在独立领域/规则/环境上测迁移、reward hacking、失败与单位成功成本。报告没有披露完整合成器/环境/训练清单，官方发布页的 552B MoE/非对称 Causal Encoder–Decoder/8B input、16B output active/KV HBM 1/4、SSD 1/8 等为发布方声明，不能当作独立复现或通用保证。

## 小练习

1. 为代码、数学和安全三个领域设计独立 task schema、verifier 和权限策略。
2. 生成同一个学生状态下的两个教师分布，计算 forward KL 与 reverse KL 的差异。
3. 实现一个组内标准化 reward，加入 verifier unknown 和超时样本的隔离统计。
4. 设计领域专家到统一学生的 on-policy trace schema，至少记录状态、动作、工具 observation、教师版本和 verifier 版本。
5. 做消融：仅领域 SFT、SFT+GRPO、离线蒸馏、on-policy distillation，在跨领域任务和单位成功成本上比较。
6. 用 $p_{S}=(0.60,0.30,0.10)$ 与 $p_{T}=(0.70,0.20,0.10)$，手算 full-vocabulary reverse KL 和单 token log-ratio 的标准差；指出精确求和消除的误差来源及仍存在的 rollout 状态差异。
7. 对两位教师分布推导 weighted reverse-KL 的归一化几何平均，并设计一个能检测错误 teacher routing 的跨领域测试。
8. 估算全词表 logits 缓冲，按 V4 报告思路画出“教师参数/hidden state 读取 → 输出头重建 → exact KL”的数据流，再注明报告没有公开的峰值显存和 I/O 指标。
9. 比较 Model Soups、GKD、MiniLLM 与 V4 OPD 的合并对象和成立条件，列一项原论文没有验证、但下一步值得做的控制变量实验。
10. 按报告设计 Non-think、Think High、Think Max 的对照评估，并分别构造工具调用跨轮保留思考轨迹、普通对话新轮清除轨迹、user-message 模拟工具调用三种 context policy；列出必须固定的 prompt、工具协议、模型 revision 和预算字段，以及要单独统计的正确性、停止和成本指标。
