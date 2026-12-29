# 第十六章：实践离线偏好优化变体：IPO、KTO、ORPO、SimPO 与 SLiC-HF

本章只处理已有反馈上离线更新策略的偏好优化方法。它承接第十五章 DPO，逐项实践 IPO、KTO、ORPO、SimPO 与 SLiC-HF：从方法为何出现、监督信号是什么、实现依赖什么，到数据准入、脚本、命令、评估、错误归因和迭代。当前这份章纲是工作地图，后续若数据格式、实现边界或实跑结果暴露新问题，可以继续拆并或调整。

原版第十六章曾把 RLOO 和 REINFORCE++ 也放在偏好学习章内。核对 trainer 数据合同后，现暂将它们移到第十四章，与 PPO 的 prompt-only 在线 rollout 并列；如后续项目证据改变这个组织方式，再按 progress 记录复审。当前正文覆盖 16.1 数据合同、IPO、KTO、ORPO、SimPO，并新增 SLiC-HF-direct 自定义训练入口；其 chosen-as-$y_{ref}$ 是显式项目适配。数据仍未获批，方法代码均未在目标容器运行。

## 16.1 先审训练信号，再选 trainer

本节建立离线偏好分支共同的数据准入规则，再区分 pairwise ranking 与 absolute label 的语义差异。数据形态必须先满足目标函数的监督假设，不能让 trainer 自动转换掩盖标签含义。

### 16.1.1 Pairwise、unpaired 与 prompt-only 信号的边界

分别整理 preference 的 prompt/chosen/rejected、unpaired preference 的 prompt/completion/label 和在线算法使用的 prompt-only。记录每条 completion 的来源、候选模型、评审人、rubric、标签理由、样本 family 和 split；不要把 preference pair 拆分后误称为独立绝对好坏标签，也不要将 prompt-only rollout 池送入离线偏好 trainer。

### 16.1.2 血缘、家族切分与数据准入

所有分支锁定共同的模型起点、tokenizer、chat template、prompt family 和留出评估；把 reference model、SFT 目标、pairwise 或 absolute-label 来源写入 run manifest。Pairwise `human_preference` 与经 judge calibration、逐条人工批准的 `ai_preference` 分开导出、分开训练和评估，不混合反馈来源。同一 pair 不能同时进入训练和评估，手写 pilot 或未批准模型候选不能当正式监督。若当前数据不满足某方法合同，先补审核样本，再继续训练。

## 16.2 IPO：检查平方目标、长度归一化和过拟合

本节沿 IPO 的偏好间隔目标，解释它与 DPO 的项目实现差异，并验证长度处理如何影响同一批客服 completion 的更新。

### 16.2.1 从偏好过拟合问题理解 IPO 的目标

说明 IPO 对 DPO 偏好目标的修改动机和适用假设，追踪 chosen/rejected 的策略与参考 log-prob 差、目标间隔和平方损失。指出目标值、beta 和偏好分布共同决定优化信号，不能将论文讨论中的过拟合边界说成项目已经观察到的失败。

### 16.2.2 核对固定 Trainer 的长度归一化

TRL v1.19.0 DPOTrainer 提供 ipo loss type；其实现对 completion log-prob 按有效 token 求平均，再将相对分数对齐到 1/(2 beta) 使用平方误差。正文须绑到该固定实现，检查 prompt/completion mask 与长度分母，不能把实现选择说成任何 IPO 版本都相同。

### 16.2.3 复用 DPO 数据与训练入口

说明 IPO 分支复用 `train_dpo.py` 的 DPOTrainer、SFT 起点、偏好 manifest、LoRA reference adapter 与 token 长度预检；固定 `requirements-dpo.txt` 和当前目标容器所需的预检/短训命令。运行报告记录 loss type、beta 目标间隔、数据与 adapter lineage、环境、资源及产物 hash，并要求 IPO/DPO 对照固定数据 family、起点、模板、长度和预算。

### 16.2.4 把训练指标连回行为检查

区分 pairwise trainer validation 与客服行为评估：chosen/rejected 的 log-prob、隐式 reward、margin 和 pairwise accuracy 用于诊断偏好目标拟合，不能替代对事实、权限、帮助性、安全和人设的检查。用冻结 dev prompts、相同解码参数与盲化 rubric 比较 IPO 和 DPO，按政策/知识版本、隐私身份、注入、良性边界、回答长度及过度拒绝切片。若训练指标改善而行为变差，按标签、mask、reference 或 beta 问题做错误归因，再尝试一项有依据的改进。

## 16.3 KTO：用绝对可取性标签训练并审查标签基准

KTO 的主要工程难点是把“相对更好”与“绝对可接受”分开。本节先建立可审查的绝对标签来源，再核对 trainer 实际要求和样本质量。

### 16.3.1 定义 desirable/undesirable 的客服准则

解释 KTO 使用单条 completion 的 desirable/undesirable 信号，而非必须有同 prompt 配对排序的背景。项目已形成 `preferences/kto-rubric-v0.1.md` 工作稿：逐条判断最低可接受线，保留 `uncertain`，记录 reviewer、信心、原因码、理由与 family；pairwise chosen/rejected 不等价于绝对好坏。当前四对候选都是 pending 的手写合成 pilot，不能作为已审核训练信号。

### 16.3.2 处理 pairwise 自动拆分的语义风险

TRL 允许把成对数据自动拆开；KTO 原论文称把 winner/loser 直接映射为 desirable/undesirable 是为实验方便采用的朴素假设。因此项目实现不调用自动拆分作为标签来源，而是要求对每条回答独立绝对标注。若两者可能都好或都差，应保留各自判断、uncertain 或争议状态，不把相对选择强行改成二元标签。说明相对与绝对监督的语义边界、当前样本设计和排除规则。

### 16.3.3 核对 KTOTrainer 约束并实跑

项目入口 `prepare_kto_feedback.py` 产生 A/B 互补盲审包、private key 与审批模板；`audit` 按候选/rubric/hash、prompt 来源、标签一致性、reviewer 身份、confidence、reason code 和准入状态导出 canonical unpaired data；`split` 按 family 隔离并拒绝类别缺失或 prompt 泄漏。训练入口 `train_kto.py` 固定 TRL v1.19.0，使用 sequence completion log-prob sum、batch 内错配 completion 估计 KL、sequential sampling，并区别 per-device batch 与 gradient accumulation；全参分支显式加载 reference 副本，LoRA 分支在 full response SFT 上加新 adapter 并以冻结 SFT policy 作为 reference。记录 KTO loss、隐式 reward、KL、显存、吞吐和人工行为盲评。目标容器短跑、有效性与资源边界仍待真实日志。

### 16.3.4 确认小样本 batch 和 reference 的工程边界

固定 TRL 文档要求使用 KL 估计时 per-device train batch 大于 1、顺序采样，并建议每步至少 4；梯度累积扩大 optimizer effective batch，却不增加同一步的错配样本数。报告 train 和 eval 的末批大小、类别比例、family 数、参考策略和显存。小 pilot 可执行不等于足以判断效果；数据规模不足时把“需要新增审核 family”写成项目发现。

## 16.4 ORPO：运行单阶段 SFT 加 odds-ratio preference 分支

本节把 ORPO 的 chosen-response 监督生成损失与 odds-ratio 偏好损失连到客服候选对，并区分从通用 Instruct 模型的单阶段分支与从 SFT checkpoint 的受控比较分支。reference-free 只说明不另载 reference model；数据审批、模板和实现边界仍需逐项核对。

### 16.4.1 推导 chosen NLL 与 chosen/rejected odds 的联合目标

说明 ORPO 把 chosen 的监督生成项和 chosen/rejected 几何平均 token 概率转换出的 log-odds 比较合在一个目标中；明确 beta 在固定实现中缩放 odds 项，不能按 DPO beta 的含义解释。用一条客服偏好对识别每个项从哪里取信号，并区分论文目标和 trainer 的损失归约/label mask。

### 16.4.2 选择通用 Instruct 起点或 SFT 起点

从固定通用 Instruct 模型开始时，chosen NLL 与偏好项同时进入一轮 ORPO 更新；从 `assistant_behavioral_response` SFT checkpoint 开始，则能与 DPO/IPO 共用策略起点做局部比较，但不能把它称作直接从通用模型的一阶段路径。两种结果须标清起点，避免将方法差异和起点差异混为一谈。

### 16.4.3 固定 Trainer 的 loss mask、截断和 LoRA 接口

按 TRL v1.19.0 experimental 源码核对导入路径、数据格式、chosen NLL 的整条格式化输入监督、odds 项只读 completion 的平均 log-prob、超长 completion 截断和空 completion 过滤。分别说明从通用模型创建新 PEFT adapter 与从已有 SFT LoRA adapter 继续训练的接口差别；runner 的 preflight 应拒绝无提示截断风险，不把 API 尚未在目标容器执行说成验证通过。

### 16.4.4 从已审核偏好数据做 preflight 和小分支

以第十三章 `assistant_behavioral_response` pairwise split 为输入，显式选择 `human_preference` 或经第十七章校准/批准的 `ai_preference`，校验 manifest source、逐行审核状态、family 泄漏、候选 lineage、模板 token 边界与序列长度；提供全参、从通用模型新建 LoRA、从 SFT full/LoRA checkpoint 继续的命令选择。记录环境版本、反馈来源、模型起点、beta、learning rate、训练步数、梯度累积、资源、失败报告与产物 lineage。

### 16.4.5 用同一 dev 盲评决定是否保留 ORPO 分支

区分 trainer 的 chosen NLL、log-odds、margin 与 preference accuracy 诊断和独立客服行为评价；在同一 dev prompts、解码条件和 rubric 下对照 SFT、DPO/IPO、ORPO。检查正确性、证据、权限、隐私、安全替代、帮助性、人设和通用能力回归，冻结选择后才打开 holdout；将实际失败转成后续审核样本或配置改进问题。

## 16.5 SimPO：实现目标奖励间隔，不把相似 loss 名称当作等价算法

本节先说清 SimPO 的 implicit reward 和 target margin，再将固定版本的 Trainer 实现与论文算法逐项核对，避免按配置名误报覆盖。

### 16.5.1 平均序列 log-prob 与目标 margin

说明 SimPO 用平均序列 log-prob 作为隐式奖励、不需要独立 reference model，并在 pairwise preference objective 中加入目标奖励 margin。分析长度归一化、margin 与 chosen/rejected 分差分别控制什么；不要把省去 reference model说成不需要明确偏好数据或初始化模型。

### 16.5.2 验证实现等价性和 margin 梯度

TRL v1.19.0 sigmoid_norm loss 对 policy-reference log-ratio 按 completion 长度归一化，但仍保留 reference 项，也没有 SimPO target margin。项目选择写最小自定义 Trainer，按固定 chat template 和 completion mask 算当前策略平均 token log-prob，再核对 beta、gamma/beta 比例、长度分母和 margin；手算样例/梯度及目标容器运行仍待静态交付后的实际验证。

### 16.5.3 检查偏好、长度与回归

按 completion 长度、回答类型、拒答与良性边界、family 观察 chosen/rejected 隐式奖励间隔和 target-margin 达成率，并做人工盲评、安全和通用能力回归。显式选择并记录 `human_preference` 或经 calibration 和逐条人工批准的 `ai_preference`，不混源训练或共用一个结果解释。若模型靠拉长 chosen 或压短 rejected 获得更大 margin，应回到 mask、length normalization、数据质量和生成策略定位原因。当前 runner、预检、独立 dev 人审命令已写，需在目标容器确认后依据实际失败结果复审本节与全章比较协议。

## 16.6 SLiC-HF：用似然间隔校准直接偏好或模型候选排序

本节把 SLiC-HF 放进客服项目的离线偏好链路，区分直接使用现成人类偏好对与先采样再排序的两种数据路线，并明确目标函数中的交叉熵锚点不是额外 reference policy。项目当前选择 SLiC-HF-direct，先用已审批的同 prompt preference pairs；sample-and-rank 留作偏好 ranker / RM 及候选池成熟后的扩展。该方法使用可微的序列 log-likelihood hinge 加参考回答 NLL，不要与 DPOTrainer 的 reference-normalized `hinge` loss 混称。项目暂用 chosen completion 作为 $y_{ref}$，属于适配而非作者配方复现；目标和权重需通过独立开发集及长度切片检查。

### 16.6.1 direct 与 sample-and-rank 使用不同候选来源

解释 SLiC-HF-direct 如何将偏好服务/人工审核产生的 $y^+$、$y^-$ 直接用于校准，不需要额外 ranker；sample-and-rank 则从 SFT 模型对同一输入生成多个候选，再用 reward model 或 pairwise ranker 选正负样本。对客服项目分别说明数据来源、off-policy 分布差异、样本审核要求、候选生成成本和方法边界；本轮不把手写合成偏好伪称为模型 sample-and-rank。

### 16.6.2 复核 hinge 与 NLL 锚点的实现口径

以序列完成 token 的 log-prob 总和定义似然差，并加入 margin hinge 与 $y_{ref}$ 的交叉熵项。解释 margin、$\lambda$、completion mask、序列长度和目标回答来源如何改变梯度；论文中的 $y_{ref}$ 可来自 SFT targets 或最佳采样候选。本项目因 pair 文件无逐 prompt 的 SFT reference，当前取审核后的 chosen 作为锚点，报告标记为 `slic_hf_direct_chosen_anchor`，并检查正则是否重复放大 chosen 监督、长短回答差异以及 lambda 灵敏度。TRL v1.19.0 DPO `hinge` 使用相对参考策略的 log-ratio，不能替代 SLiC-HF 的完整目标。

### 16.6.3 从同一 SFT 起点做短跑与独立行为评价

固定 `human_preference` 或经过校准和逐条批准的 `ai_preference` 来源，分开准备并按 family 隔离 train/validation。固定起点、SFT adapter/full、样本、模板、预算和反馈来源，使用局部 Trainer 的 preflight 与 sequence length 审计；记录 margin、regularization weight、chosen/rejected 序列 log-prob、hinge、chosen NLL、token 长度、资源和产物 hash。比较同起点 DPO、IPO、SimPO 与 positive-only SFT 参考分支时，不因 calibration loss 下降就晋级；检查回答长度是否持续增加、事实/权限/安全/帮助性、人设和通用能力回归，并用长度切片与盲评选择 checkpoint。direct off-policy 有明显分布差异时，再判断是否补造审核样本或进入 sample-and-rank。

## 16.7 先划定可比组，再比较五种方法

共用盲评 rubric、开发/留出边界与运行记录，但按监督信号、模型起点和 reference 依赖划分比较组，避免把“同一个数据集文件”误当成完全公平的对照。

### 16.7.1 对齐同起点对照与方法原生分支

在 SFT 起点上可对齐 DPO、IPO、ORPO-SFT、SimPO 与 SLiC-HF-direct 的策略、pairwise split、tokenizer、chat template、预算和评估 prompts；从通用 Instruct 直接运行的 ORPO 是单阶段目标演练，单列报告，不能与 SFT-start 组混合解释。KTO 使用绝对标签数据时也单独标明其监督差异。所有组用相同 dev/holdout 规则与盲评 rubric，保留逐方法 run manifest。

### 16.7.2 单独审计标签、reference 与 PEFT 依赖

为 IPO、ORPO、SimPO 和 SLiC-HF 准备合格 pairwise preference；KTO 另需独立审核的绝对 desirable/undesirable label。逐项记录 reference model 是否需要、chosen NLL 和 completion mask、起始 checkpoint、adapter 新建/续训方式、额外标注、数据转换、batch KL 估计、显存和固定实现版本；标签合同或起点不同就限制结论，不伪造成同种监督或同起点实验。

### 16.7.3 运行、复核与做一次改进

每项方法都运行真实小型分支，保存命令、环境、日志、checkpoint hash、评估样本与成本。检查训练信号、策略输出、人工比较、安全、过度拒绝、长度和能力回归；按一类实际失败尝试一次定向数据、目标或配置改进，并比较前后变化。

## 16.8 记录选择、淘汰与尚待补出的数据问题

本节将实测结果转换成项目决定，同时让负面结果继续成为后续样本和目录修订的输入。

### 16.8.1 按行为质量和工程代价作出分支判断

按偏好、正确性、标签可信度、reference/内存成本、长度敏感性、安全风险、过度拒绝、跨 family 泛化和人工评价汇总证据。分支可真实淘汰，但相应术语不能从实操台账删除，也不能用模型自评分替代外部评价。

### 16.8.2 用失败证据补数据并重审后续结构

若缺少符合算法假设的样本，说明要新增何种客服 challenge、知识或安全标签，先审核数据再训练。根据真实数据和运行问题判断是改本章小节、拆分章节、并入其他章还是新增章节；当前五种算法的组合和章节数量都不是固定标准。

## 本章研究边界

- TRL v1.19.0 的[数据格式文档](https://huggingface.co/docs/trl/v1.19.0/dataset_formats)区分 preference、unpaired preference 和 prompt-only，并列出各 trainer 的预期数据类型。
- KTO 的单条绝对标签含义、pairwise 自动转换和转换前的绝对好坏检查见[TRL v1.19.0 KTO 文档](https://huggingface.co/docs/trl/v1.19.0/kto_trainer)；自动转换方便不代表所有项目 pair 都满足语义。
- IPO 目标与理论边界见[原论文](https://proceedings.mlr.press/v238/gheshlaghi-azar24a/gheshlaghi-azar24a.pdf)，固定版本 loss 细节见[TRL v1.19.0 DPOTrainer 源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/dpo_trainer.py)。
- ORPO 背景见[EMNLP 2024 论文](https://aclanthology.org/2024.emnlp-main.626/)；TRL 1.19.0 接口可从[固定版本 experimental 源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/experimental/orpo/orpo_trainer.py)核对。
- SimPO 定义见[NeurIPS 2024 论文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract.html)。论文报告不等于客服项目效果，TRL 中相近命名的 loss 也不自动等于完整 SimPO。
- SLiC-HF 的 direct/sample-and-rank 数据路径、margin hinge 与交叉熵锚点见[原论文](https://arxiv.org/abs/2305.10425)；固定版 DPO `hinge` 参数见[TRL v1.19.0 DPO 文档](https://huggingface.co/docs/trl/v1.19.0/dpo_trainer)，二者的 reference/log-ratio 与 regularization 口径不同。超参范围的近期例子见[ICLR 2026 logits-SAM 论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9c1c47189241c250b50cbc371384b3a1-Abstract-Conference.html)，不能当作客服项目推荐值。
