# 第十三章：训练 Reward Model 并检查它学到什么

本章把第十二章已审核的人工比较转换成偏好评分器，并判断这个评分器是否学到任务相关的判断线索。Reward Model 只提供待验证的代理分数，不是生成策略、业务真理或安全证明。项目的偏好目标限定为面向人工客服的自然语言建议；固定 ABCD 的 raw action 名称复现模型属于另一条 target mode，不得误接成偏好策略。

## 13.1 从一对回答的排序理解奖励目标

围绕同一输入下 chosen 与 rejected 的比较，说明 Reward Model 对整段回答输出标量，Bradley–Terry 偏好概率如何由分数差得到，以及 pairwise logistic loss 怎样把人工排序变成参数更新。解释分数尺度、平移不变性、相对排序和概率解释之间的边界，并区分 Reward Model 与生成回答的 policy。

## 13.2 先审核偏好信号和任务模式

将第十二章 canonical preference 映射为显式 prompt、chosen、rejected 和 lineage 元数据。检查偏好来源、review 状态、标注者门槛、chosen/rejected 两侧候选来源、rubric/政策版本和 target mode；tie、both unsafe、insufficient context 不转成二元标签。以 challenge family 整组切分训练与验证，另保留不参与配置选择的人工 holdout。区分手写候选 pilot、全合成 prompt pilot 与更广的模型输出数据；前两者只能作不可晋级的流水线烟测，不能证明模型分布上的偏好学习。

## 13.3 选择奖励模型结构：标量 RM 与生成式 RM

本节从客服流程建议的评分任务出发，比较单标量 sequence-classification head 与生成式评分输出。说明两者的输入、输出、训练标签和推理链路差异，区分 reward 生成范式与 pointwise/pairwise 评分模式；解释为什么 GRM 的自然语言判断可被审计，但生成解码、输出格式和 reward 提取会增加成本与新故障面。AI judge 是评估/反馈来源；未训练的提示式 judge 不自动等同于后训练 GRM。

### 标量 Reward Model：成对偏好与 sequence-classification score head

说明从通用指令模型或同一 target mode 的 assistant-response SFT checkpoint 启动偏好分支，如何加载单标量 sequence-classification score head，并比较全参数更新与 LoRA。明确 score head 的初始化/保存、LoRA 的 modules_to_save、冻结参数、模型与 tokenizer revision、Qwen chat template、pad token、最后非 padding token读出和序列长度处理。raw action SFT 的输出目标是动作名 JSON，不能充当自然语言偏好策略起点。

### GRM：从逐回答 rubric 判断生成可提取的 reward

围绕生成式 reward model（GRM）逐回答输出 rubric 维度、评分、短 critique/证据和关键失败标记；区别标量、半标量、pointwise GRM 与 pairwise 生成式判断。将第十二章的 pairwise 偏好标签与 GRM 所需的单候选逐维度人工评分区分开，定义合成候选审核包、候选/上下文 evidence span、不可训练状态、批准准入与 family split。项目首个可实现分支是 Qwen2.5-0.5B-Instruct + LoRA 的 assistant-only SFT 评分器；用确定性字段校验和等权 reward 提取做对照，注明这只是项目基线，不是校准分数。方法关系比较 Critic-RM 的 critique 联训、DeepSeek-GRM 的 SPCT 在线 RL/采样扩展，以及 DeepSeek-V4 报告的 actor/GRM 角色共享；不把 SFT adapter 说成复现这些路线。比较标准包括逐维度误差、JSON/schema 失败、证据是否支持判断、critical-failure 漏报、人工一致性、生成 token/延迟和显存；holdout 与 PPO 使用必须经过独立评估门。

## 13.4 运行 RewardTrainer 并核对有效训练样本

固定 TRL API 和项目依赖，提供用户容器的单 GPU FP16 启动命令、短 run 与正式小规模 run 配置。交代训练脚本如何载入经哈希核验的 train/validation 文件、初始化模型、报告 LoRA/全参数可训练量、应用 chat template、过滤超长比较对、保存 checkpoint 与日志。运行前后对照有效行数和 family 数，不能将被过滤的样本静默算入训练分母。

## 13.5 用独立比较和分组审计检查代理偏差

解释 pairwise accuracy、loss、margin、reward 范围以及 Bradley–Terry 概率的适用口径；GRM 另按逐维度分数、格式通过率、证据匹配、critical-failure precision/recall、reward 提取一致性和 token/延迟成本评估。按 family、prompt 来源、chosen/rejected 两侧模型来源、标注状态、人工审核标签和长度差切片。检查长度、拒答、格式、语气、事实来源和过度拒绝等捷径，使用匹配反事实与人工复核补足总体分数；小样本校准和分组统计只作描述，不当作稳定结论。audit v0.3 对 validation 核对训练 manifest 中的精确数据 hash，对 development/frozen-holdout/external 核对 challenge family 与请求过的 train/validation 全部隔离；human development/holdout 还核验原候选、审批 sidecar、review report 与评估导出的文件/标签/文本/lineage 一致。development 用于选型，在线 RL 晋级只接收 frozen-holdout/external 或明确标为非晋级 pilot 的 validation 证据。来源核对不认证审批者身份，也不证明 holdout 已封存。

### 在同一对候选上比较 scalar RM、GRM 与提示式 pairwise judge

本章要能实际比较各 scorer，而非仅分别列指标。scalar RM 学 pairwise preference，GRM 学 pointwise rubric labels；两者用同一份独立人工 chosen/rejected outcome 比较排序，不声称训练 rubric 相同。提示式 pairwise judge 直接选择一个候选或 tie/abstain，没有标量 reward；把它作为推理期基线，比较它的稳定决策覆盖率和对人工偏好的 concordance，不把离散选择伪装成分数。交换候选顺序的同候选一致率与同展示位置偏好率要分开报告；二者是可靠性/位置诊断，不能替代人工结果对照。分别保留 parse failure、order instability、tie、abstain 与 critical-failure 状态作为非决策结果，按家族显示分母。两个训练编译器用相同 seed、fraction 和 family 集合；run manifest 中 train/validation family 清单须完全相同。加入 GRM evaluation-only 编译器，接受 approved 且 `training_authorized=false` 的 development/holdout 标注，hash 绑定 source candidates 和 evaluation manifest，禁止进入训练。GRM scorer、scalar audit 与提示式 judge 均须对齐 pair/candidate ID、family、候选文本 SHA-256 和源候选文件 hash；提示式 judge 的 pending-human-calibration labels 仅作为预测，不进入训练。`compare_reward_model_outputs.py` 核验报告/预测 hash、split、训练 family、候选身份和数据 lineage；分别报告各路线的覆盖、同一人工偏好上的排序/选择结果与 family 分母，不自动选赢家。它不接收第十七章 direct-RLAIF 的单回答绝对分数；该路线属于另一种反馈接口。

## 13.6 设置进入 PPO 前的证据门

结合标量 RM 过优化、GRM 对 rubric 的自我强化和 reward hacking，说明评分输出更长、更结构化或训练分数变高，不等于策略的真实任务质量、安全或用户效用提高。检查 train/validation 分歧、经 family ID 隔离核验的独立人工 holdout、关键安全/帮助性切片、评分理由与证据、奖励分布漂移、schema 失败和长度/拒绝比例变化，建立由项目证据决定的停止或扩样条件；同时解释程序检查不能证明 holdout 已被人工封存。只有偏好目标、样本量、独立评估和运行环境达到可解释状态后，才把奖励信号送入后续 PPO 分支。本项目 GRM 目前没有 PPO connector，即使后续对照胜出，也须先补齐评分器加载、确定性 reward 提取、超时/格式失败策略和 RL admission provenance，才可决定是否流转；本章不预设固定通过阈值。
