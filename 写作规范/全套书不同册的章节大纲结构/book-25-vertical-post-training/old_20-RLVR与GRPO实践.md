# 第二十章：用 GRPO 训练客服任务的可验证行为

本章用 prompt-only 任务和第十九章 verifier 跑通 RLVR/GRPO，并把前24册覆盖清单点名的 DAPO、DrGRPO、GSPO、DCPO、DHPO、GAPO 分别作为独立小规模分支执行。回看前24册后发现 DCPO、GAPO 各自还对应不同方法，已在本章工作结构中拆成单独候选路线。各分支的输出可以淘汰、不进入下一阶段；但必须有匹配实现或最小实现、真实运行、保留集评估和结果复盘。GRPO 用同一 prompt 下的一组采样结果形成相对优势，不依赖 PPO 式独立 value critic；它仍有 rollout、策略概率、KL/约束、reward 偏差和显著生成开销。章号、小节和方法分组均是临时工作地图，随数据合同、审核、运行和评估证据继续调整。

## 20.1 选择适合 RLVR 的客服子任务

第一条可运行支线选固定 ABCD `raw_action_event`：从已知为 action event 的前缀预测源数据记录的动作名，用第十九章严格 verifier 提供结果奖励。它的标签来自 source-event observation，能检验数据管线、rollout、reward callback 与 GRPO 更新；它不代表“业务上应当执行该动作”。菜单建议与合成政策轨只有在其规则、参考和 family 隔离通过所需审核后，才作为新的 verifier/实验支线加入。语气、同理心与多语言自然度仍用人工/偏好评估，不强行做 exact-match reward。

## 20.2 理解 GRPO 的 group rollout 与相对优势

围绕一个 prompt 采样多个 completion、计算 verifier reward、按组基线归一化形成优势并更新 policy，说明 sampling temperature、组大小、KL、clip、长度、reward scale 和 reference policy 如何影响训练。

## 20.3 运行 GRPO/RLVR 并对照 SFT

以第九章 raw-action assistant-only SFT checkpoint 为初始化，在同一 source-event 任务上添加 LoRA 做短步数更新。prompt 数据仅包含历史输入；`gold_action_name` 通过自定义 reward callback 作为元数据列提供，`sample_id` 标识同一 prompt 的 group。需说明如何按 SFT manifest、source/ontology/data/lineage hash 和 checkpoint report 建立准入，如何根据固定 tokenizer 对长历史做有记录的截断，以及如何生成 matched dev predictions。针对 TRL v1.19.0 明确设置 `remove_unused_columns=False`，并将 `loss_type="grpo"`、`scale_rewards="group"` 写入配置，因为该版本 `GRPOConfig.loss_type` 默认是 DAPO；如启动脚本遗漏，方法名与实际 loss 会不一致。记录预检、恢复、训练、采样 reward、greedy dev、峰值资源和模型/数据 hash。正文对照 SFT 时区分采样 rollout reward 与固定解码 dev 指标，不把 source-event match 解释成政策能力。

## 20.4 检查成功率稀疏、奖励 hacking 和能力回归

用组内 reward 方差、TRL 的 `frac_reward_zero_std` 与 verifier 的 flat-prompt 指标识别同组全对/全错导致的零优势；分开追踪严格 JSON 合法率、ontology 命中率和 exact-event reward，防止格式分数掩盖标签错误。按 source 事件切片和完整预测回放检视 completion 截断、动作拼写、长上下文及小类退化。若模型学会复现标签但业务审批仍未开放，要明确这是任务合同边界而不是 verifier 漏洞；只有出现可复核的问题时再更新 verifier 或数据，不靠盲目加罚项。

## 20.5 用 Dr. GRPO 做受控对照

解释实际 completion 长度归一化和 reward 标准差带来的偏差；在固定 TRL v1.19.0 中将 `loss_type="dr_grpo"` 与 `scale_rewards=False` 作为一个完整配置，和原 GRPO 使用相同 SFT 起点、数据 ID、seed、采样与评估设置。用独立运行目录、preflight hash 和报告标签避免混淆；同时审阅 verifier 切片、reward 平组率、greedy completion 长度、达到生成上限比例、资源与运行波动。短 JSON source-event 任务可能无法验证长推理长度偏差，不能预设变体更优。

## 20.6 用 TRL AsyncGRPO 实现 DAPO 四组件小分支

在独立 TRL 1.20.0 环境说明同步 GRPO `loss_type="dapo"` 的边界，使用外部 vLLM server 的 AsyncGRPO-LoRA branch 接入 Clip-Higher、零优势组过滤、全局 token loss 与基于生成 token IDs 的 soft overlong reward。说明训练侧也需 vLLM Python 包与 kernel 依赖、异步采样/训练、权重同步、runtime LoRA cache、资源边界和它与原论文 verl 系统的区别；锁定 epsilon、epsilon_high、组数、长度 buffer、batch token budget 与 staleness，输出 preflight、训练日志、adapter、greedy-dev predictions 和离线 verifier。实际效果只能由目标容器结果和固定 dev/独立审核解释，不能把短 JSON 实验外推成长推理结论。

## 20.7 用 GSPO 把重要性比率改到整条回答

以“reward 按回答给出，importance ratio 却逐 token 计算”这一目标粒度错配解释 GSPO 的方法动机，说明长度归一化的序列比率、组内优势、整条回答裁剪与 token log-probability 梯度聚合之间的关系。核对论文主张和 TRL v1.20.0 固定实现，明确 `importance_sampling_level="sequence"` 必须与 `loss_type="grpo"` 配对；通过 `num_iterations=4` 复用同一批 rollout，确保训练中产生可观测的旧/新策略差异，再展示同一 SFT 起点、prompt ID、reward、seed 和预算下的 GRPO/GSPO 对照。逐独立分支报告适配代码、方法专属裁剪范围、零标准差 reward 组、trainer log 中的 `clip_ratio/*` 裁剪统计与 loss、greedy dev verifier、completion 长度、资源及失败信息；明确同步 runner 不提供完整的未裁剪 importance-ratio 分布，且现有短 JSON 样本不能验证论文的长回答或 MoE 结论。若需要测量该问题，后续再按数据审核合同设计隔离的合成长回答挑战。

## 20.8 DCPO：跨轮次奖励统计与 token 动态裁剪

本节把 DCPO 拆为 Smooth Advantage Standardization（SAS）、Dynamic-Adaptive Clipping（DAC）和 Only-Token-Mean（OTM）三个耦合部件，讲清它们分别针对平组零优势、固定裁剪对低概率 token 的限制，以及 batch/token 平均改变 response 相对权重的问题。需区分论文公式、作者动态仓库实现与本项目的单卡 LoRA 适配：论文附录给出的总体标准差与公开 core 代码默认的样本标准差存在差异，公开 run script 的 high clip 值也与论文附录设置不同。项目实现须固定统计口径、history key、old policy 概率来源、dual ratio cap、loss 尺度、RUR/TCR 统计口径及 KL 开关，并保留配置与来源版本。

### 20.8.1 SAS：同一个 prompt 的当前组与跨轮次奖励分布

本小节围绕“同一 prompt 某次采样组 reward 全相同就没有组内优势”说明 SAS。知识范围包括当前组标准化、该 prompt 历次 rollout 的累计均值与标准差、访问序号加权的两种平滑优势以及取较小绝对值的规则；说明状态需按 stable prompt ID 保存和恢复，不能把不同难度的 prompt 奖励混入全局历史。还需分析旧策略历史在策略漂移时可能变陈旧、首次零方差仍无法生成学习信号、固定 group size 对累计统计的含义，并将样本标准差/总体标准差分歧作为显式配置和运行报告字段。

### 20.8.2 DAC：用旧策略 token 概率决定裁剪区间

本小节聚焦每个采样 token 的旧策略概率 $q$ 如何进入动态上下界、为什么低概率 token 的允许 ratio 空间变宽，以及正负 advantage 在 clipped surrogate 中分别在哪一侧被裁掉。知识范围包括 $epsilon_{low/high}$、由重要性采样方差视角推导的界限、两侧 ratio cap $r_{max}=10$ 与负优势 dual-clip 的代码关系，以及与 GRPO 固定界限和 DAPO 非对称静态界限的差别；明确旧策略概率须对应实际 rollout 采样分布，数值保护不得悄悄改变实现口径。

### 20.8.3 OTM：保留每条回答优势尺度的 response loss 聚合

本小节说明对每个 response 内有效 token 求平均、再将 response loss 相加为何能避免全 batch token mean 让长回答因 token 多而获得更大权重。范围包括 completion mask、response mean 与 response sum 的求和顺序、相对 GRPO 常见 response/batch mean 的梯度尺度差异、学习率/梯度裁剪对照，以及 DCPO 关闭 KL 项的论文配置。需把本项目一个 prompt group 的 microbatch 口径讲清，避免将 `loss_agg_mode` 名称或实现里的 loss 符号混同于最大化目标。

### 20.8.4 RUR 与 TCR：分开观察响应可用率和 token 裁剪

本小节围绕两种不同粒度的效率信号组织：RUR 是非零 advantage 的 response 占比；TCR 是在相应 microbatch 中因裁剪未参与更新的 token 占比。需说明非零优势不保证存在非零梯度，RUR 不能当准确率或有效更新率；TCR 的裁剪边界统计应与 dual clip 一起定义，并记录逐组/逐 microbatch 聚合方式。指标用于解释实际机制变化，不能将论文 benchmark 结果当成本项目预期。

### 20.8.5 将论文配置改造成可迁移的单卡 LoRA 工程分支

本小节覆盖官方 Verl/Ray 多卡方案与本册自编 PyTorch LoRA 适配的边界、数据/ontology/SFT lineage 准入、稳定 train/dev sample ID、同 prompt 多次访问、rollout 复用多轮优化、按 prompt 恢复 SAS 状态、保存 adapter/optimizer/RNG/报告，以及依赖、preflight、运行命令和失败定位。报告需记录 old/new ratio、clip 区域、TCR/RUR、平组率、OTM loss、训练/优化步数、dev verifier、显存和耗时；采用论文超参不等于原论文规模复现。

### 20.8.6 在 matched GRPO/GSPO 起点下决定是否晋级

本小节把 DCPO 放回前面已交付的 GRPO、Dr. GRPO、DAPO 组件和 GSPO 实验中，用同 SFT checkpoint、train/dev IDs、verifier、LoRA、rollout 数与优化预算进行受控比较。按 source-event accuracy、严格 JSON/ontology、平组率、RUR、TCR、completion 长度、小类回归、wall-clock 与显存解释波动；由于标签仅为 ABCD source-event observation，不对客户业务动作正确性作结论。若同一任务没有显示可重复优势，保留完整分支证据后可淘汰，而非强行晋级。

## 20.9 DHPO：token/sequence 混合与双分支裁剪

解释 DHPO 要解决的粒度问题：GRPO 的 token ratio 有细粒度但方差大，GSPO 的 sequence ratio 与回答级 reward 对齐但 token 共享同一 ratio。交代 `dhpo_avg` 固定 50/50 混合、`dhpo_entropy` 的逐 token entropy 权重、stop-gradient、sequence-ratio straight-through 梯度路径，以及先分别裁剪 token/sequence ratio 再混合。按论文附录 D 核对两支的 `epsilon_low/high=0.2/0.28`；不得误套 GSPO/GAPO 数学任务的 `0.003/0.005`。项目单卡 LoRA 适配应记录配置、hash、ratio/mix/clip 诊断、response reuse、reward 平组率、固定 dev 与资源，明确不等同作者 Verl 分布式实现和数学 benchmark 复现。

### 20.9.1 DHPO-A 固定平均混合

给出混合目标和固定权重 $w=0.5$，从 prompt-only rollout 和本章 verifier 接到 `dhpo_avg`。覆盖单卡 PyTorch-LoRA runner 的数据准入、同一 SFT 起点、旧/新策略 log-probability、preflight、LoRA 更新和独立 dev 输出；说明它是本地方法适配而非作者 Verl 配方复现。

### 20.9.2 DHPO-E 熵指导混合

解释每个 response 内的 entropy min-max 与 sigmoid 映射，以及较高 entropy 如何增加 token ratio 权重。论文熵定义需遍历词表分布；固定 runner 按 token 位置分块计算并停止熵梯度，实际时间和显存代价待目标容器测量。讨论短 JSON 的 response 内归一化、熵值相同或接近时权重边界和 DHPO-A 对照，不预设 entropy 变体更好。

### 20.9.3 匹配起点比较与长轨迹外推边界

共同固定 SFT checkpoint、prompt IDs、rollout 数、seed、学习率、LoRA、更新次数和 verifier，分别比较 `dhpo_avg` 与 `dhpo_entropy`。报告 reward 平组、loss/clip、两支 ratio、entropy weight、completion 长度、独立 dev、显存和耗时。当前短 JSON 任务只检验实现路径和局部行为，不能复核论文长数学轨迹结果；是否调整结构或构造经审核的合成挑战，等实际报告证明信号不足后再决定。
## 20.10 GAPO：按组正确 rollout 数自适应设置上裁剪

明确本节方法全称为 Group Adaptive **Clipping** Policy Optimization，并与两个同名/近名研究分开登记。按作者论文线性 Eq. 11 说明组大小 $k$、正确 rollout 数 $c$、lower clip、maximum upper clip 对单条正确回答上界的影响，错误回答维持 lower clip。默认采用数学实验 GSPO sequence-ratio 参数起点 `0.003/0.005`，注明它不代表客服短 JSON 已调优。使用同一无 std group-centered binary advantage 的 fixed-GSPO 控制，保证只比较 adaptive upper clipping；检查 all-correct/all-incorrect 平组、clip 命中、update step 和 dev 表现。实现仅覆盖论文线性日程的单卡 PyTorch-LoRA 适配，不等同官方分布式系统。

### 20.10.1 GAPO 缩写消歧和线性阈值小例子

给定 $k=4$ 演示 $c=1,2,3,4$ 对应的正确 rollout upper clip，以及错误 rollout 的固定 lower clip。把 Group Adaptive Policy Optimization（优势去噪）和 Group-Aware Policy Optimization 独立列出，防止误把其论文/实现并入自适应裁剪分支。

### 20.10.2 fixed GSPO 与 GAPO 的可复现实验

从相同 SFT、train/dev IDs、prompt、reward、seed、采样和预算开始，分别运行 `gspo_fixed` 与 `gapo`。检查每组 $c$ 值和实际 `gapo_eps_hi`，对照裁剪统计、更新步数、verifier、JSON/ontology、动作分层、显存和时间；binary reward 全平组时诚实报告无有效更新。只有目标数据确有信号不足或难例表现异常时，才按审核与 lineage 合同决定扩充 challenge data 并调整章节结构。

### 20.10.3 迁移参数、论文边界与结构重审

说明 GAPO 数学/代码 benchmark、论文配置和项目 Qwen2.5 客服任务之间的差异；保留失败报告与可淘汰分支，不写预设结论。未来用户容器结果、样本审核或覆盖清单变化，可能推动本小节拆并、另加章节或重排第二十章/总纲；本工作章纲不作为锁定目录。

## 20.11 Distribution-Centric Policy Optimization：控制策略分布的探索程度

本节与 20.8 的 Dynamic Clipping Policy Optimization（同缩写 DCPO）分开。Distribution-Centric Policy Optimization 将熵调节写成分布级正则，通过目标分布与策略分布的关系控制探索；需核实其双重要性比率、on-policy 约束和熵目标的具体定义，不把摘要中的论文结果当成当前客服任务的预期收益。

### 20.11.1 分布级正则与两条重要性比率

围绕该方法如何按熵阈值调整温度构造虚拟目标分布、如何以 REINFORCE 正则项推动目标分布下的期望梯度，以及两条 token 级重要性比率如何分别校正当前采样/策略差异和目标分布，组织机制知识。解释策略熵的嵌套平均：每条输出内先对 token entropy 按长度取平均，再对输出和 prompt 分布取期望；项目用单 prompt 的有限 rollout 估计时，每条 completion 等权，不能把所有 token 汇总平均而让长回答权重更高。需交代 on-policy 采样、正则系数与稳定性边界；须与 Dynamic Clipping Policy Optimization 的跨轮次奖励统计、token 动态裁剪和 OTM loss 分别核对论文与实现。缩写相同不代表共享代码或训练目标。

### 20.11.2 当前客服 verifier 是否能承载分布目标

现有 ABCD raw-action 支线的二元 source-event reward 可用于第一轮熵/准确率权衡实验，但单一 canonical action 标签不能说明模型是否覆盖了多个有效回答类别。需把论文的温度目标分布与“客服允许答案类别的频率分布”区分开：前者可在现有任务上按论文机制评估；只有当项目问题明确涉及有效回答覆盖时，才基于合同缺口或明确标注的 synthetic challenge，定义多个审核认可的答案类别。危险输出和含糊边界仍需人工审批，不能把任意多样性当作正确性。

### 20.11.3 匹配基线、分布诊断与晋级判断

在同一冻结 SFT、prompt IDs、rollout 预算和 verifier 上，将实现与 GRPO 及必要的 sample-centric 探索基线比较。记录 token/response policy entropy、熵阈值触发率、completion 长度、source-event 指标、JSON/ontology、安全与无效输出、ratio/clip 诊断和资源开销；若另有审核过的多解任务，再报告有效类别覆盖与频率。若目标分布、数据标签或实现适配不能独立审计，则只保留失败报告并暂停该分支，不给出方法优劣结论。

## 20.12 Group Adaptive Policy Optimization：用稳健组基线处理奖励噪声

本节的 Group Adaptive Policy Optimization（同缩写 GAPO）只指高信噪奖励区间中位数替换组均值的优势估计方法，不指 20.10 的 Group Adaptive Clipping Policy Optimization。研究论文针对带噪、偏斜的 code-editing 奖励分布；本项目需先确认客服 reward 是否有相同问题，再判断真实标签或隔离压力实验能否检验其机制。

### 20.12.1 高信噪区间与自适应 Q

围绕组内一个离群 reward 如何拉动均值、进而改变其他 completion 的相对 advantage，说明排序后怎样搜索包含 $k=\lceil G\tau\rceil$ 个 reward 的最窄连续窗口，并取窗口中位数 $Q$ 代替均值作为基线。知识范围包括 $\tau$ 与 group size 的关系、窗口并列时的选择、以 $Q$ 为中心的优势尺度、全平组零分母边界，以及论文 Eq. 4 与作者 median-div 实现的总体/样本分母差异；要区分鲁棒基线估计与 verifier 正确性，前者不会自动发现被翻转的标签。

### 20.12.2 隔离的奖励噪声压力样本

说明现有 ABCD 任务提供固定的 clean source-event verifier reward，但没有经人工确认的噪声标签合同；第一轮因此在 rollout 之后生成可复现的 binary reward flip 视图，不改源数据、不冒充人工反馈或生产噪声。代码按 seed、sample ID、rollout step 和组内 response index 确定扰动位，事件日志同时保存 clean reward、training reward 与 flip flag；训练视图与未扰动的 clean dev verifier 分开。还要指出独立 response 翻转只是受控压力假设，不能代表按标注员、样本家族或边界语义聚集的结构性错误。

### 20.12.3 GRPO 与稳健优势的匹配比较

将共享 runner 中 token-level `grpo_token` 与 `gapo_robust` 做成同目标对照：使用同一 SFT checkpoint、prompt ID、生成预算、seed、LoRA、优化器和 token clip，只改变优势基线；再各运行 clean reward 与固定比例 synthetic flip，形成方法 × 噪声率的 $2\times2$ 小矩阵。报告实际 clean/noisy reward、翻转数、Q 与窗口范围、平组/零分母、优势分布、更新步数、token clip、干净 dev verifier、动作切片、耗时和显存。当前 dev 是训练外的干净 split，但多方法迭代后不再是盲测 holdout；若要作晋级判断，需另建未查看的 clean holdout。论文代码编辑结果与该客服短 JSON 任务分开解释，合成压力测试只支持该扰动设定下的观察。

## 20.13 Group-Aware Policy Optimization：把有效输出覆盖纳入组级奖励

本节的 Group-Aware Policy Optimization（同缩写 GAPO）关注 group-level reward 对多样性与覆盖的建模，与 20.10 的裁剪日程、20.12 的优势估计都不同。论文在预定义有限有效集合上计算频率感知奖励；客服项目不能将固定 source-event 的其他动作当作等价答案，也不能把自由文本的词面差异自动当作有效类别。当前工作改为隔离的内部摘要选择任务：每个合成 prompt 给出三种声称语义等价的候选文本，全部经 reviewer 核准后，才进入同一组 rollout 的覆盖奖励实验。候选当前待审，不改生产主任务；如人工审核不能确认等价，先重写候选或淘汰该实验，不为算法凑答案。

### 20.13.1 组级覆盖奖励与有效类别

按论文第5节从同一 prompt 的 rollout 组中计算类别频率：有效输出集合为 $V$、$L=|V|$；类别 $v$ 在有效 completion 中的频率为 $f_v$，有效输出奖励 $1-(f_v-1/L)$，invalid 奖励为 $-1$。随后把组级 reward 向量交给 GRPO 更新；改变的是 reward 的计算范围，不是 policy objective。与逐条 correctness reward 对比时，所有已批准有效格式在基线中得到相同分数，只有无效输出更低；GAPO 才会让本组较少见的有效格式获得更高分。报告平奖励组率：若一组没有任何有效输出，或所有有效输出都属于同一类，当前实现没有组内覆盖学习信号。类别数、精确输出匹配、选项重复、语义等价及危险或矛盾答案的处理都属于奖励合同，不能由算法自动确定。[论文](https://aclanthology.org/2025.emnlp-main.1649/)。

### 20.13.2 构造多解客服挑战集并隔离审批

使用 `projects-25-vertical-post-training/customer-support-workflow/gapo/group-aware-candidates.draft-v0.1.jsonl` 建立 8 条合成内部摘要选择候选，覆盖来源未知、能力边界、不可信引用和 customer-reported/system-verified 区分。每条含三种精确文本、共同必需语义、禁止语义、family 及拟议 split；所有 `split` 仍为 `exclude`，资格门均关闭。reviewer 必须分别核实 prompt 与三个输出，并明确确认三者同等可接受；任何一项不成立则整条样本不用于均匀覆盖目标。审核 packet v0.2 自带填写说明，保留 hash 绑定的空白模板，审核者复制后填写；导出校验源行、空白模板、说明文件与填写副本。按 `challenge_family_id` 划分 train/development/frozen holdout，family 不可跨集合。固定输入和已批准有限输出使 reward verifier 可精确复现；其代价是这项实验只研究“在这些给定候选间选择”，不能声称提升开放式客服文本生成。见[输出覆盖实验合同](../../../projects-25-vertical-post-training/customer-support-workflow/contracts/group-aware-output-contract-v0.1.md)。

### 20.13.3 用有效覆盖与风险切片决定是否保留

在完全匹配的 GRPO correctness-only 与 Group-Aware 分支间比较同一 SFT 起点、prompt/family、seed、rollout 数、LoRA、优化器、tokenizer、训练步数和生成预算；仅替换已批准有效输出的 reward。评估报告需包含 exact-valid rate、每组有效类别数、类别频率与相对均匀分布的 Jensen–Shannon divergence、覆盖数、重复率、prompt/family 切片、失败输出盲审、事实/角色/安全 rubric、长度、耗时和峰值显存。不能只看训练奖励，也不能让覆盖提升抵消有效率、安全或帮助性回退。若审核后的客服任务并无有价值的多解需要，或短语轮换没有可观测的实际价值，则记录方法不适配并淘汰该分支；之后根据 reviewer 争议和实际结果调整第20章或全册结构。
