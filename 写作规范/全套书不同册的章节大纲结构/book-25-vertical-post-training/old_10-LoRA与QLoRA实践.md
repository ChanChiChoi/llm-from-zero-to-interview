# 第十章：在同一训练任务里比较参数高效微调方法

本章在 raw-action SFT 目标上比较全参数、LoRA、DoRA、QLoRA、IA3、Prompt Tuning、Prefix Tuning 与经典 bottleneck Adapter；另为偏好/RLHF 兼容的自然语言 response SFT 保留 LoRA adapter 分支。Prompt/Prefix 使用当前 PEFT 环境，经典 bottleneck Adapter 使用独立 Transformers 4.57.6 环境。跨目标和跨环境分支各自评估，不伪装成同合同排名。章节边界、章内目录和是否拆章都依据依赖/模型兼容、训练、评估与正文规模继续修订。

## 10.1 SFT 目标与参数更新方式的区别

说明 SFT 是监督目标，PEFT/Adapter 是参数更新方式。交代全参数 SFT、LoRA 低秩增量、DoRA 幅度/方向拆分、QLoRA 量化底座、IA3 激活缩放、Prompt Tuning 输入 soft prompt、Prefix Tuning 分层 KV prefix 和经典 bottleneck Adapter 的插层模块。区分 `adapter` 作为泛称与 bottleneck Adapter 作为具体结构；比较 trainable parameters 不等于零激活/反向传播成本，并说明各 checkpoint 如何加载。

## 10.2 LoRA：rank、target modules 与公平对照

从冻结底座与低秩矩阵的组合说明 rank、alpha、dropout、初始化和训练参数统计。先比较 Qwen 的 q/v 与 `all-linear` 注入范围，再进行 rank/学习率小网格；固定其余变量，不把数据或 token-mask 差异误认为 LoRA 收益。

## 10.3 DoRA：在同一 SFT 目标下解耦权重幅度与方向

说明 DoRA 以冻结预训练权重初始化幅度向量与方向矩阵，用 LoRA 式低秩更新方向并独立学习幅度；涵盖归一化权重表达、初始化等价、与普通 LoRA 的参数化差别、论文适用范围，以及 PEFT `use_dora` 接口。实操对齐 LoRA 的底座、数据、target modules、rank 与训练预算，记录训练/未合并推理开销、层支持、adapter 类型同为 LORA 时的变体识别和合并部署边界；QDoRA 是否补入取决于实际项目需求。

## 10.4 QLoRA：4-bit 底座、数值类型和显存预算

实际配置 NF4、double quant、计算精度、`prepare_model_for_kbit_training` 和 LoRA target modules。说明 V100/容器兼容的预检边界，区分参数存储、激活、优化器状态和碎片带来的显存。Paged optimizer 作为独立成本选项，首轮与 LoRA 用相同优化器隔离量化因素。

## 10.5 IA3：一个非 LoRA PEFT adapter 分支

基于 IA3 原始方法说明学习向量缩放激活的思路，使用 PEFT 的 Qwen2 模块映射实现并实测参数量、训练输出与加载。明确它是非 LoRA PEFT 方法，不将 IA3 误称为经典 bottleneck Adapter；经典 bottleneck Adapter 另设隔离环境和独立实操节。

## 10.6 训练、评估、保存和断点续训

给出六种 PEFT 方法的依赖、数据预检、完整 dev 重评、训练报告、加载和 checkpoint 恢复命令；完整 dev 逐条预测与代码/数据/模型工件 hash 必须保留。报告模型 revision、loss scope、target/soft-prompt 配置、PEFT 版本、可训练参数、训练时间、峰值显存、JSON 有效率、exact accuracy 与 macro-F1。相同 PEFT 环境内默认严格核对优化预算与运行时；Prefix 因不支持 gradient checkpointing，只有统一该设置时才列严格对照，否则用显式质量参考模式。经典 Adapter 使用 AdapterHub 独立版本/依赖，以相同项目数据和评测报告作为质量/成本参考，不宣称跨 Transformers 版本是控制变量实验。

## 10.7 Adapter 加载、权重合并和分支晋级

检查 LoRA 系 adapter 配置、DoRA `use_dora` 标志、底座标识/revision、target modules 与训练清单。分别评估动态加载和可合并权重；对 DoRA 比较未合并与合并推理，对 QLoRA 说明合并到原始全精度底座不等价于量化底座推理。Prompt/Prefix soft-prompt artifact 与原始底座配对加载，不调用 `merge_and_unload`；经典 bottleneck Adapter 使用 AdapterHub 保存、加载和 Trainer checkpoint，不复用 PEFT 合并脚本。报告必须区分可合并权重、soft-prompt 参数和插层 adapter 模块。

## 10.8 在 assistant response SFT 上训练 PPO 兼容的 LoRA

复用第九章已审核的 `assistant_behavioral_response` 数据与 Qwen2.5-0.5B-Instruct revision，比较 full 与 LoRA 同目标训练。严格核对训练样本选择、训练/生成合同、运行环境、代码与依赖来源；以同题匿名 A/B dev rubric 包比较回答维度、关键失败和偏好分歧，不自动选胜者。holdout 只在模型选择冻结后用于最终检查。通过 LoRA adapter/run report 的 target mode、base ID/revision、manifest 和 artifact hash，后续才能接到 PPO；raw-action 更新方法的结果不能替代该自然语言目标。数据仍待审核且没有目标容器结果，后续章节边界继续按运行证据修订。

## 10.9 Prompt Tuning 与 Prefix Tuning

同一 raw-action SFT 数据和 PEFT 0.22.0 环境中比较两种 soft prompt。Prompt Tuning 使用 `PromptTuningConfig`、20 virtual tokens、`SAMPLE_VOCAB` 初始化；Prefix Tuning 使用 `PrefixTuningConfig`、20 virtual tokens、projection FFN。记录输入 soft prompt 与逐层 KV prefix 的注入/保存差异、可训练参数、训练曲线、完整 dev 指标与错误样本。Prefix Tuning 禁用 gradient checkpointing；先做 PEFT config/model injection、forward/backward、保存/加载和生成的目标容器验收，再谈质量结果。soft prompt 不用本章 merge runner。

## 10.10 经典 bottleneck Adapter 与依赖隔离

使用 AdapterHub `adapters==1.3.0`、Transformers 4.57.6、Qwen2.5 Adapter 插件和 `BnConfig` 训练经典瓶颈 Adapter。与主 PEFT 环境隔离依赖，不混装 Transformers 5.27.0。复用 raw-action 数据合同、assistant-only labels、完整 dev generation、报告和 artifact lineage；保存 AdapterTrainer checkpoint，独立验证加载。先预检依赖、tokenizer 和数据，再跑真实模型注入与短训练。与 PEFT 结果只作质量/成本参考；首次前向、优化、checkpoint/reload 失败都作为实际攻关点更新正文。若依赖隔离/保存加载过程扩展成独立链路，再决定是否拆成新章。

## 实操完成条件

- LoRA、DoRA、QLoRA、IA3、Prompt Tuning、Prefix Tuning 与经典 bottleneck Adapter 均有目标容器真实训练、adapter 加载、独立完整 dev 评估和错误复盘；失败分支也保留定位与替代尝试。
- LoRA target modules 至少完成 q/v 与 `all-linear` 对照；DoRA 与 LoRA 使用同一 raw-action 数据和训练合同作受控比较；QLoRA 明确 4-bit 配置；IA3、Prompt/Prefix 与经典 Adapter 都要在同一 raw-action 任务合同下形成独立结果。
- Prompt/Prefix 记录 virtual token 数、初始化和 KV cache/gradient checkpointing 兼容；bottleneck Adapter 记录隔离环境版本、断点、保存和加载状态。
- 为 PPO 兼容策略在 assistant_behavioral_response 上训练并复评 LoRA adapter，与同一 response 数据的 full SFT 以盲化 rubric 比较；固定 holdout 只在选型冻结后打开。
- 完成 LoRA/DoRA/QLoRA/IA3 合并路径验证，并独立加载 Prompt/Prefix 与 bottleneck Adapter；不同 adapter 类型不得误走同一 merge API。
- 以上方法运行前，若用户容器、模型 revision、数据 manifest 或章内未预见的工程问题改变实验合同，按证据修订本节和相关章节；本目录不构成冻结验收标准。
