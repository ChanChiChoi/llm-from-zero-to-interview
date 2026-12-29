# 第十八章：从候选采样到筛选后训练

本章把两个容易混为一谈的项目路线分开：Best-of-N 在推理时对同一 prompt 生成多个回答、打分并返回一个候选，模型权重不因此更新；rejection sampling 则先从当前 policy 采集多条回答，经规则、Reward Model、AI judge 或人工检查筛选后，可能将合格回答组成新的监督数据并运行 SFT。读者需要在同一客服响应任务中明确候选池、选择器、拒绝门槛、人工审核、成本核算和独立评估，并根据结果决定采用在线选择、离线重采样训练，还是不增加筛选环节。

## 18.1 候选池与 family 角色合同

本节围绕“每一份候选和评估标签究竟来自哪个 family、能用于什么决策”建立可追溯合同，再固定 candidate pool 的 prompt、policy 与 N 预算。项目中的 `challenge_family_id` 是切分单位：同一业务模板或共享关键事实的一组相似样本必须留在同一角色，不能靠把同一 family 的行分到 calibration 和 selection 来制造虚假的独立性。候选组及其分数、批准、盲审、SFT 出口都要绑定源数据 hash 和角色。

### 18.1.1 用 dev family plan 隔离 judge calibration 与 N selection

第十七章 direct judge 的人工 calibration 与本章 Best-of-N 的 N/门槛选择必须使用互斥的 dev families；holdout 单独冻结，仅在方案冻结后做最终一次评估。family plan 绑定响应型 SFT manifest、dev 数据 hash、完整 family inventory、角色分配与审核者。计划生成器先提供可修改模板，项目负责人检查每个 family 的样本数和评价维度分布，再批准 `calibration` / `selection` 分配；如果 family 数不足以满足设定的探索性下限，应按项目设定补充并人工审核新的合成 challenge families，然后重新导出响应型 SFT 数据。这个下限是项目流程护栏，不是统计充分性的证明。

### 18.1.2 固定 candidate pool 的输入、policy 与预算

围绕可复现的候选组，说明输入可见字段、策略模型与 revision、候选数 N、temperature/top-p、停止规则、最大长度、随机种子及候选去重口径。选择器比较使用 selection-role 的同一份 N=8 候选池，再分别取前 1、2、4、8 条；拒绝采样训练另从 train 生成独立候选池。候选池保存每条回答的内容 hash、生成配置和来源血缘，区分 selection/evaluation 与后续训练数据，避免从 dev selection family 导出 SFT 样本。

## 18.2 在线 Best-of-N：生成、硬过滤、打分与返回

把 Best-of-N 定义为推理时从同一候选池选择代理分数最高的回答，不更新模型权重。selection-role families 必须与第十七章 judge calibration families 来自同一经批准 family plan 且互不重叠；对照纯采样、确定性业务 verifier、经人工校准的 Reward Model/LLM judge 等选择器。区分“违反硬约束即淘汰”的 gate 与“在可接受回答中排序”的软分数，说明并列处理、无合格候选时的 abstain/人工接管，以及生成和评分调用造成的时延、吞吐与成本变化。高分只表示选择器的偏好，不是业务事实正确或安全证明。

## 18.3 离线拒绝采样：从候选池形成待审核 SFT 目标

说明 rejection sampling fine-tuning 怎样只从 train families 按 prompt 采样 K 条、用固定版本的 verifier/reward scorer 选择或过滤回答，再将未淘汰候选整理为监督训练数据。它使用单独绑定审批的 train candidate pool，按照 selection families 上预先冻结的 N 与分数门槛选样；不把 selection/dev 或 holdout 候选回流训练。实作比较两种数据合同：`top1` 对每个 prompt 依 frozen score 和固定 tie-break 选一条；`all_passing` 保留通过硬门槛与分数下限的全部候选，并按 prompt/completion hash 去除精确重复。两条分支共用一个盲化审核包和逐候选决定，导出时可由同一审核结果构造两份训练集；top1 候选若被拒绝，不回退到下一名。两条 SFT 训练分支都从候选生成所用的同一个 response-SFT LoRA adapter 继续更新，而非各自回到通用底座重建 LoRA；固定版 PEFT `is_trainable=True` 续训入口及 adapter hash/底座 lineage 要进入 preflight 和 run report。预检后用 adapter-load-only 检查目标容器 loader 和参数可训练性，不执行更新；正式训练可复用目录中唯一的本 runner 预检报告，但目录中有 checkpoint、预测或其他文件时仍须拒绝覆盖。记录通过候选数、精确重复数、未通过数、无合格候选组数、每个 prompt 的目标条数、人工审核工作量及所有模型/评分器版本。最高 proxy score 不能自动成为正确 target，训练资格需经过盲化人工审核和 source/split/family lineage 检查。对照时报告样本/提示权重与目标条数的变化，并在相同初始 checkpoint、optimizer update 预算和评估协议下比较。

## 18.4 冻结选择、对照训练与最终 holdout

selection families 上的同池 N/floor 对照在 18.2 完成；train-only rejection-SFT 数据构造和权重更新在 18.3 完成。本节冻结方案后只用 holdout 做最终核验。拒绝采样后的 SFT、直接 SFT 和 Best-of-N 都用同一任务 rubric 做独立行为评估。明确哪些对照只改变推理时筛选、哪些还更新权重；分别核算候选生成 token、judge/verifier 调用、人工审核、训练、服务时延与峰值资源。报告行为质量、严重错误、帮助性、过度拒答和流程/角色约束，不以训练 reward 或 judge 分数替代独立人工评估。

## 18.5 筛选器失配、reward hacking 与候选多样性

分析候选数量增加后 proxy score 的极值为何可能与实际质量脱节；检查筛选器偏爱冗长/模板化措辞、礼貌掩盖无依据陈述、错误策略获得高分、少数语言或困难 family 被系统性拒绝、重复候选占用预算等问题。将 judge 与人工盲评按 family、语言、风险和回答长度切片，并复核 critical failure 漏检；必要时调整 rubric、硬约束或候选预算，再用冻结集验证。长度惩罚或 reward 正则化只能作为待比较方法，不能先验认定有效。

## 18.6 根据质量与成本决定是否保留筛选步骤

用同一候选组和评估口径确定质量增益是否抵得过 N 倍生成成本、选择器误差和额外延迟；选择在线服务、离线造数后训练、两者组合或完全不筛选都可以成为本项目结论。逐项交接所选策略、被淘汰分支、可复核产物和下一章输入；本章结构会依据真实运行的接口限制、审核负担和评估失败形态继续调整。
