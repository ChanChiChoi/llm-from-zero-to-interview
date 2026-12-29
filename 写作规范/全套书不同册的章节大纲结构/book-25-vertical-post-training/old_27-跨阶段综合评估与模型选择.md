# 第二十七章：在同一项目评估栈中选择阶段结果

## 章节定位

本章把前序方法分支产生的候选 checkpoint 放进可审计的项目选型流程。它不把各任务分数合成一个排行榜；先说明不同输出目标的评估合同，建立可直接比较的候选组，再记录无法横向比较的补充证据、硬门、质量/成本取舍和人工决定。当前仓库已有同条件 SFT 报告比较器与独立红队盲评链，但还没有共享的跨方法评估 schema；本章增加 selection record 模板和结构审计器，不自动推荐胜者。

## 读者与前置

读者已经完成或正在准备至少两个方法分支，并能读取其数据 manifest、模型 revision/checkpoint 身份、run report 和 dev 评估。此前尚未运行的技术分支不能假定已有效果数据；读者可先按本章结构填 `pending` 记录，收到用户机器结果后再补证据。

## 中心思想

模型选择不是把不同指标压成一个数。仅当候选共享任务目标、样本/split、prompt/template、生成条件、evaluator/rubric 和指标定义时，才作直接比较。其余证据分栏保留。先在 calibration/dev 定义并冻结决策，再查看 holdout。分支可淘汰，但覆盖台账不能因此关闭对应方法。

## 章节结构

### 27.1 先确认哪些候选真正可比

- 用项目里的 `compare_sft_runs.py` 说明严格比较合同：同 target mode、任务边界、base/revision、数据与 eval hash、loss scope、序列与生成设置；不一致时工具拒绝并列。
- 用第26章 `run_redteam_eval.py` 说明另一种具体合同：同批准 split 和推理条件下比较 Base/SFT/DPO 预测，合并盲评并按语言/family 汇总。
- 建立 evaluation contract 及 hash；raw-action、response、偏好 rubric 与红队是不同组，不强行对齐指标。

### 27.2 把质量、风险和成本分栏记录

- 任务成功、结构合法、知识/人设、帮助性/偏好、安全/过拒、通用回归和资源，各自保留适用指标、分子/分母、样本与 family 数、逐组切片和证据引用。
- 区分不可妥协的硬门与可权衡的质量/成本项；阈值在看结果前按批准合同定义。本项目尚无获批统一数值阈值，不能临时编造。
- 说明小样本与合成 challenge 的推断边界；评估器、盲评和裁判分歧需复核原始案例。

### 27.3 使用评估账本核对证据，而非替人做选择

- 交付仓库外填写的 `checkpoint-selection-record`：候选身份/parent、模型 revision、adapter/checkpoint hash、任务模式、evaluation contract、运行报告 hash、metrics、gates、成本和人工理由。
- 使用 `audit_checkpoint_selection_record.py` 校验必填血缘、可比合同组、必需 gate、候选集冻结 hash 与 holdout 时序；输出 `ready_for_human_decision` 只代表结构齐备，不能自动排名。
- 用真实项目命令展示同合同 SFT 报告比较；安全、人设等响应任务沿用相应人工盲评包，不混用不同任务分数。

### 27.4 在兼容的 SFT 检查点上尝试 Model Soups

- 连接第5册已出现、但本册术语底册漏记的 Model Soups：它把同一初始化、同一任务下多个微调完整权重按 uniform 或 calibration-guided greedy 组合为一个模型；这是参数组合，不是新 loss、LoRA adapter merge、推理 ensemble 或知识蒸馏。
- 使用第9章全参数 SFT 在完全相同任务、数据、loss scope、训练合同和底座 revision 下，仅变更随机 seed 产生多个完整 checkpoint。先报告单体候选，再通过 `merge_model_soups.py` 建 uniform soup；greedy 方案按 calibration 排序，每次用同一脚本对“当前已选集合 + 新候选”重建 soup。
- 检查训练报告、父 checkpoint hash、基座/Tokenizer/样本 lineage、张量键/shape/dtype；不接受不同架构、独立初始化、LoRA 因子、量化权重或 DPO/RL 分支混合。按项目可用的 calibration、独立 dev 和冻结 holdout 分离组成选择与最终报告，避免重复用选择数据夸大结果。
- 写清目标环境的 PyTorch CUDA 安装与源运行版本匹配，固定安装 `requirements-model-soups.txt` 中的 Safetensors 版本；报告依赖/runner hash、运行时版本和父工件 lineage。解释输出 shard 大小不是内存上限，记录张量平均时的 CPU RAM 和合并耗时，并说明异常清理 staging 目录的行为。
- 与最优单体 checkpoint 在相同任务行为、通用回归、安全/过拒和资源合同下评估。记录平均精度、磁盘/内存/合并时间与失败；参数平均可部署为单模型，但多个训练候选的成本仍须计入，效果不预设。

### 27.5 在兼容的专长 LoRA adapter 上比较线性、TIES 与 DARE 组合

- 区分同任务多 seed 的 Model Soups 和多专长 LoRA adapter 组合。前24册未检出 Task Arithmetic、TIES-Merging、DARE；它们是查漏后新增的覆盖项，不改写成旧册已有术语。
- 先说明完整权重 task-vector 的共同底座和 delta 假设、TIES 的 Trim / Elect Sign / Disjoint Merge、DARE 的随机丢弃与缩放；再准确标注项目实现使用 PEFT v0.22.0 的 adapter-factor API。
- 以 `linear` 为组合基线，按兼容要求检查源 adapter 训练报告、base revision、Tokenizer、LoRA rank/target modules、artifact hash 和评估 split；再运行 `ties`、`dare_linear`、`dare_ties`。本项目的 PEFT adapter 结果不能称为完整 $BA$ delta 上的论文级 TIES/DARE。
- 在获批 response manifest 上，用 `slice_response_sft_train_families.py` 输出只含 family ID/计数的训练专长选择模板；人工根据完整样本与独立版本化任务合同挑选完整 train family，登记实际合同文件路径/hash、合同审核门、reviewer 和选择理由。selector 必须核对合同文件存在且 hash 相同，但不判断语义或组织审批效力。两个专长 train family 必须互斥，并从同一个父 manifest 原样继承完整 dev/holdout；验证父 hash、审批门、split family 隔离及派生 manifest 血缘后，才分别训练源 LoRA。当前模板输入仍待人工审核/导出；不根据 family 名或样本措辞自动推断类别。
- paired audit 同时报逐候选的维度均值、关键失败/偏好、family 切片、澄清与分歧；增加全 reviewer exact-agreement 比例及比较数、关键失败一致率及比较数、偏好分歧率及完整评分分母。明确这些是未做机会校正的描述性计数，不是标签正确性或安全性证明；Cohen's kappa 等 chance-corrected 一致性统计是否需要，留待一致性成为独立问题且标注尺度/缺失规则确定后再研究，不预设通用阈值。
- 逐个核对源专长任务、组合后的混合行为、安全/通用回归和部署成本；DARE 至少比较不同 seed。当前 response challenge 是一个 24 条/12 family 的统一行为合同，没有独立 knowledge/persona category 字段；先在同一完整 dev manifest 上比较并按 family 汇总，只有后续审批形成独立任务子集/合同后才拆分评估。复用响应 SFT eval-only loader 重新加载每个 merge adapter，对共同完整 dev split 生成预测；用 hash/合同校验器创建逐样本随机 A/B 包，经至少两位独立 reviewer 评分并审计分歧。不得将 loss 或自动报告当作行为结果。
- 没有两份获批并实跑的 adapter 时只保留命令与待办状态，不报告收益。不同专长各自使用匹配 dev 合同；如果盲审负担、适用任务增多或安全回归出现独立流程，再重审本节边界及章节组织。
- full-weight Task Arithmetic/TIES/DARE 是否另做，要由真实完整 checkpoint、RAM/磁盘约束或 adapter 结果暴露的项目问题决定；如成为独立工作流，可拆节或增章，不受当前结构限制。

### 27.6 冻结开发集决策，再开启保留集

- 先登记单体、soup 和 adapter-merge 候选与合同，使用 calibration/dev 复核评估器并分析错误；写下组成选择理由和未选候选的去向。
- selection 冻结后才读取 holdout，且仅评估获选候选；持出集揭示重大退化时回退并启动新的未见评测家族。
- 区分选择模型的证据和方法覆盖台账：分支可不晋级，但方法实操/失败复盘不能省略。

### 27.7 复核覆盖台账，并用真实结果触发下一轮结构调整

- 交叉核对每种承诺方法是否有准备、运行、评估、复盘证据；当前缺用户运行结果就标待续，不写推荐结论。
- 用跨方法共同错误、过度拒答、judge 人评分歧、异机兼容失败或 soup 退化/无收益等实际证据决定扩样、修合同、补实验或重排/拆并/增章。
- 记录下一步需要用户回传的 checkpoint/revision、manifest、逐项 dev 和人工盲审、资源日志及冻结记录。

## 当前证据与动态边界

正文目前基于实际存在的评估账本、SFT 比较器、完整权重 soup runner 和 LoRA adapter 组合 runner 组织，但尚未输出目标机器上的跨候选结果。全书目录、章内目录和本章各节均为工作地图；收到样本审核、checkpoint/adapter 运行或异机结果后，依新暴露的项目问题调整。方法覆盖承诺保持独立，不因章目变化而减少。研究依据见[第27章评估与选型证据](../../../research/book-25-vertical-post-training/book25-ch27-model-selection-evidence-2026-12-10.md)、[Model Soups 研究记录](../../../research/book-25-vertical-post-training/book25-ch27-model-soups-evidence-2026-12-16.md)及[Task-vector 与 LoRA adapter 合并记录](../../../research/book-25-vertical-post-training/book25-ch27-task-vector-merging-evidence-2026-12-17.md)。
