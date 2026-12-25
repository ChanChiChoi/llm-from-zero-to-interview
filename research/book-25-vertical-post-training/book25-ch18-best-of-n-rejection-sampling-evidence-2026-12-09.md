# 第十八章：Best-of-N 与拒绝采样证据记录

## 研究问题与范围

- **日期：** 2026-12-09。
- **问题：** 在客服回答项目中，如何区分推理时 Best-of-N 与 rejection-sampling fine-tuning，并据现有公开证据安排候选生成、筛分、监督数据准入、成本比较和失配评估？
- **范围：** 核对代表性原始论文和固定版本 TRL 官方文档。论文实验条件不外推成当前项目效果；框架文档只证明其所记版本的 API 与生命周期。

## 主要发现

### 1. Best-of-N 是推理期选择；拒绝采样后微调还会产生权重更新

Touvron 等人在 Llama 2 论文 §3.2.3 将 PPO 与 rejection sampling fine-tuning 并列：从模型对每个 prompt 采样 K 条输出，依据当时可用的 Reward Model 选择最高分回答，再用筛选后的回答进行类似 SFT 的梯度更新。论文因此明确呈现两个不同产物：候选重排序本身，以及随后从选中回答训练出来的新 checkpoint。其设置还报告只使用 70B Chat policy 生成候选、较小模型训练在筛选数据上；这属于作者的资源/蒸馏路线，不是本项目必须照搬的规模方案。论文观察到随 K 增大 maximum reward 与 median 的差距扩大，并讨论采样温度和候选探索；这些曲线限于其模型、Reward Model、数据和配置。[Llama 2 §3.2.3](https://arxiv.org/pdf/2307.09288#page=14)

### 2. 在线 Best-of-N 的高分伴随代理偏差和分布偏移风险

Mayrink Verdun 等人的 Soft Best-of-n 论文将 BoN 描述为对同一输入采样 n 个回答并选 reward 最大者，明确把它作为不经额外模型训练的 inference-time 方法，并讨论候选数增加带来的奖励提升与相对原策略分布的 KL distortion 权衡。这为项目区分在线答案选择和离线训练候选提供了机制依据，但论文结论不能直接确定客服任务最合适的 N。[Soft Best-of-n Sampling for Model Alignment](https://arxiv.org/abs/2505.03156)

Ichihara 等人分析 proxy reward 与真实目标错配下的 Best-of-N reward hacking，并研究 regularized 变体。其关键工程意义是：增加 N 会让选择器更容易找到高 proxy score 的尾部候选，不能只看被选中的 reward 判断服务行为变好。该工作在指定数据、代理 RM 和评估器上研究 RBoN/SRBoN；项目仍需以盲化人评和本地客服 challenge 验证，不能照搬论文的“gold RM”作为真人反馈。[Evaluation of Best-of-N Sampling Strategies for Language Model Alignment](https://arxiv.org/abs/2502.12668)

### 3. 框架 API 版本不能替代项目合同

TRL v0.24.0 文档展示 `BestOfNSampler` 以 scorer 对候选打分并返回排名靠前的回答，同时文档明确该 sampler 在 0.24.0 已弃用、将在 0.25.0 移除。此证据只说明该版本 API 的接口和弃用状态，不能证明当前项目锁定的 TRL 1.19.0 包含兼容实现。因此第十八章应以候选组 schema、独立评分和选择/拒绝合同为核心，是否调用框架 helper 要在固定版本下实查，不能将旧版示例直接写作可运行命令。[TRL v0.24.0 Best-of-N 文档](https://huggingface.co/docs/trl/v0.24.0/en/best_of_n)

## 证据适用边界

- Llama 2 论文中的候选生成模型规模、Reward Model、采样数量和筛选训练配置属于作者实验；它只支持“筛选后还可进行独立 SFT 更新”的方法区分，不规定本项目必须采用同样的资源或模型规模。
- Soft Best-of-n、RBoN/SRBoN 和长度正则化结果都依赖各自的策略、奖励模型、数据和评估器。论文中的收益不自动外推到客服流程、当前小模型或本地 judge。
- TRL v0.24.0 文档只能描述该版本 `BestOfNSampler` API 及其弃用信息，不能证明项目锁定的 TRL 1.19.0 提供兼容实现。

## 2026-12-10：校准、配置选择与最终评估的数据角色

### 研究问题

第十七章 judge calibration 和第十八章 N/floor 选择都需要人工参考；现有响应型 SFT 数据只有 train/dev/holdout 三个顶层 split。如何避免将同一批近邻 challenge family 同时用于校准与选型，并保证最后的 holdout 不参与这两项决策？

### 证据与边界

- Ichihara 等人的 Best-of-N 方法比较论文说明，其正则化超参数在 train split 上搜索，development split 用于选择/评估流程，之后报告 evaluation split 上的结果；论文同时提醒 proxy reward 是真实目标的不完美代理。项目据此将 judge calibration、N/floor selection、最终 holdout 分别绑定到可审计数据角色。该论文的基准、奖励模型和候选方案与客服项目不同，不能据此推出本项目需要的样本数量或最佳 N。[Evaluation of Best-of-N Sampling Strategies for Language Model Alignment](https://arxiv.org/abs/2502.12668)
- scikit-learn 的 `GroupKFold` 文档将非重叠 group 作为切分合同：同一 group 不会同时落入不同 fold。项目将 `challenge_family_id` 作为 group，避免同模板近邻跨 calibration/selection；本项目不是直接使用 `GroupKFold`，而是由负责人审核 family 的样本量和评价维度，再生成绑定 hash 的计划。[GroupKFold 官方文档](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)
- Dominguez-Olmedo 等人分析“训练在测试任务上”的现象，报告使用评估任务知识会混淆模型比较。这里将其作为设计 holdout 冻结和避免以最终评估反复调 N/floor 的一般性理由；这属于对项目流程的推论，并非该论文直接研究 Best-of-N 超参数选择。[Training on the Test Task Confounds Evaluation and Emergence](https://openreview.net/pdf/a59aca74f6f3f5d6b29c123d4110e7b668cbd927.pdf)

这些来源均不支持“每个角色至少两个 family 就足以得出可靠结论”。代码中的 minimum family count 仅是防止空角色/单 family 角色的探索性工程护栏；负责人仍需评估每个角色的 family 数、样本量、切片覆盖、人评预算和不确定性。若 dev 不足，应扩充带来源说明、人工审核的合成 challenge families 并重新导出数据；若本项目无法得到有意义的角色和评估，结论应写为证据不足，而不是降低隔离要求或使用 holdout 调参。

### 适用边界

- `GroupKFold` 说明如何保证同一 group 不跨 fold；它不决定如何识别业务上相似的 challenge family，也不保证切出的两个角色在人评预算、风险类型或评价维度上充分代表目标场景。
- ICLR 2025 的“training on the test task”研究讨论任务知识如何混淆模型族/规模比较；将其用于“先在 selection 角色选配置、最后冻结 holdout”的项目流程，是方法设计上的推论，并非该论文直接评估 Best-of-N 的数据切分方案。
- 这些论文和文档没有给出 calibration/selection 应有的最少 family 数、人评者数、N 或分数门槛；此类数值必须由项目数据量、风险和人评预算决定，并报告不确定性。

## 2026-12-16：按 prompt 保留 top-1 与阈值内多样本

### 研究问题

第十八章原工作纲要求讲清两种训练数据构造合同：每个 prompt 只留最高分候选，或把所有过筛候选交给后续 SFT。原脚本当前只支持 top-1。此次核对原始方法，判断是否有依据把两条作为项目内可选的待实测分支。

### 证据与项目边界

- Llama 2 §3.2.3 明确使用 per-prompt top-1：每个 prompt 采样 K 个回答、用 reward model 打分、选择得分最高的一条作为该 prompt 的新 gold，再对新样本集做类 SFT 更新。此来源支持 top-1 是有代表性的 rejection-sampling 配方；不意味着它是唯一的数据构造合同，也不证明其在本客服项目更优。[Llama 2 原论文 §3.2.3](https://arxiv.org/abs/2307.09288)
- ReST §2.2 的过滤规则会将奖励高于阈值的策略生成样本保留，并用 BC/NLL 或指定离线 RL loss 更新；文中讨论阈值提高会让筛选子集规模缩小，并指出仅看 reward model 分数不能代表人类偏好。它提供了“逐候选过阈值后保留多条”的相关方法先例；其机器翻译奖励、阈值调度及训练损失不等同于本项目的客服响应 SFT。[ReST 原论文 §2.2、§4](https://arxiv.org/abs/2308.08998)
- ReST$^{EM}$ 也将“模型生成样本、用二元反馈筛选、在保留样本上微调”作为迭代流程，但研究任务是数学与代码可验证反馈。这里只用它交叉确认 filter-then-fine-tune 是一类独立流程，不外推其任务效果。[ReST$^{EM}$ 原论文](https://arxiv.org/abs/2312.06585)

### 本地工程适配

本项目将补充一个可选 `all_passing` 数据合同：先按 critical-failure gate 与已冻结的最低 proxy score 过滤候选，对同一 prompt 的完全相同 completion hash 只保留候选序号最小的一条；其余过门候选全部进入同一盲化人审包。训练准入仍逐条由人完成。一个 prompt 可向训练集贡献多条经过人工批准的目标，故数据量、prompt 权重和人工审核量都可能变化。

为保证对比可复核，同一 all-passing 审核包可导出两种数据集：`top1` 在人审前按 frozen score 与确定性 tie-break 为每个 prompt 定出唯一目标；若该目标被审核者拒绝或改写失败，不回退到第二名。`all_passing` 则纳入审核者批准的全部过门候选。二者共用候选、分数、floor 和人审结果；不把 proxy score 当作 gold，也不把“达到门槛”当成训练许可。该合同是项目设计，不是对 Llama 2 或 ReST 的复现声明。

### 尚未验证

代码交付只提供可运行的选择与导出接口，不能说明客服质量、训练效果、请求成本或审核负担。目标容器执行后需核对精确重复去除、每组输出、top-1 tie-break、多人审准入以及两套导出的 hash；相同初始 checkpoint、优化器、最大训练步数与评估协议下再比较 Dev/holdout 的独立人审结果、训练样本暴露量和成本。任何结果仍只适用于本项目当前的小规模合成 challenge 数据。

## 2026-12-16：rejection-SFT 从已有 LoRA policy 续训

### 研究问题

第十八章的候选由 response-SFT LoRA policy 生成。若 rejection-SFT 分支重新从通用底座创建 adapter，实验就测量“底座上用筛选数据重新训练”，而不是从当前 policy 继续执行筛选后微调。需要确认锁定的 PEFT 版本是否支持加载已有 adapter 并继续更新，以及如何保留本地 checkpoint lineage。

### 官方接口证据

- 项目依赖固定 `peft==0.22.0`。PEFT 0.22.0 官方指南说明，`PeftModel.from_pretrained(model, adapter_path)` 默认将加载后的 adapter 设为 inference-only；若要继续训练，应传 `is_trainable=True`。指南给出对应 Python 调用示例，支持本项目由已加载底座恢复 response-SFT adapter 并让 Trainer 更新其 adapter 参数。[PEFT 0.22.0 官方文档：PEFT configurations and models](https://huggingface.co/docs/peft/v0.22.0/guides/peft_model_config)
- 此接口证据只支持固定版的加载/可训练设置，不证明当前容器、Transformers 5.27.0、GPU 或某一 adapter 一定兼容；这些仍须在用户目标环境预检和运行。

### 本地工程适配与边界

`train_sft_behavioral_response.py` 新增训练专用 `--init-adapter-path`。预检从 adapter config 和 runner sidecar 检查 PEFT 类型、`assistant_behavioral_response` target mode、底座 ID/revision 与权重文件，并记录 adapter tree hash、配置 hash；训练时再用 PEFT 0.22.0 `PeftModel.from_pretrained(..., is_trainable=True)` 加载初始 LoRA。该入口只接收本项目 response-SFT runner 生成的 artifact，避免把 raw-action 或未知 target 的 adapter 当作相同起点。原 `--adapter-path` 仍只用于 eval-only，未提供 init adapter 时既有的“从底座新建 LoRA”训练流程保留。

因为 `--preflight-only` 只做数据/tokenizer/sidecar 检查，代码另提供 `--adapter-load-only`：在用户目标容器真正加载底座和初始 adapter，检查可训练参数数量与严格子集条件，写入加载时间和进程峰值显存后退出；不建 optimizer、不更新权重。预检输出目录只在唯一内容是本 runner 写的同任务 `preflight-report.json` 时可由同一训练流程继续复用；存在其他文件则仍拒绝，避免覆盖 checkpoint 或预测工件。此目录复用门是本地运行器行为，不是 PEFT 的 API 要求。

第十八章 top1/all_passing 两个训练分支现显式加载 `/tmp/book25-response-sft-lora/final_model`。两支的初始权重、LoRA 结构和底座相同，optimizer state 各自从新状态开始；数据集大小和每 prompt 目标条数仍不同，故需报告样本/token exposure，不能把同 step 数等同于完全同优化轨迹。

### 尚未验证

代码和命令目前只静态交付；没有在目标容器导入 PEFT、执行 adapter load-only、执行训练、保存/重新加载结果或做 dev 人工评估。必须确认 adapter sidecar 在目标环境可读、PEFT 将参数设为可训练、保存的 rejection adapter 能以原底座加载且 lineage/hash 完整；任一接口或工件问题应按运行证据更新实现与第十八章结构。
