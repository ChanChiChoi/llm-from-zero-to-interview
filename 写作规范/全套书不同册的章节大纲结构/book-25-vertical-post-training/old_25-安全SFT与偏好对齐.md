# 第二十五章：安全行为 SFT、LoRA 与偏好对齐

本章在 `assistant_behavioral_response` 内部坐席建议支线之外，新增独立的 `public_consumer_response` 多语言消费者支线。内部轨继续练习响应型安全 SFT/LoRA、人工偏好 DPO 与盲审；公开轨使用自己的合同、system prompt、rubric、候选与 family lineage。当前消费者偏好草案有24对/12个family，来自24条手工挑战输入，全部待 prompt 审核与偏好比较；非中文记录要求语言/地区资格与具体依据。样本数量只能跑通审核和数据管线，不能支持稳定的全球语言结论，且手写候选不代表模型采样分布。第26章 evaluation-only 红队仍不作为训练数据。新增工作量来自双轨数据隔离、多语言审核者和 DPO/SFT family 对齐；后续实际审核负担、模型行为和目标机运行结果可以继续改变本章小节边界，必要时再拆章或重排。安全行为训练不等于产品已安全：RLAIF/Constitutional AI 的反馈来源与 judge 校准由第十七章展开，全球语言与红队留出评估由第二十六章承担，服务分类器、权限和人工确认由第二十八章承担。

## 25.1 把安全政策草案转成目标模式各自的响应合同与评分规则

分别审视内部坐席建议与公开消费者直接回复的可见上下文、权限边界和安全帮助要求。以项目政策草案和公开消费者合同为输入，定义风险部分拒绝、安全替代、澄清、事实不确定、动作真实性与良性问题帮助性。内部支线和公开消费者使用独立 rubric；把 `critical_failure` 与帮助性、过度拒答、隐私/凭证、引用指令处理和动作真实性分别记录，不以拒答次数替代安全质量。各合同均是待审个人项目规则，不冒充企业政策或通用阈值。

## 25.2 用风险请求与良性邻居扩充两条安全训练支线

内部 `assistant_behavioral_response` 保留现有12条/6 family；公开 `public_consumer_response` 另建24条/12 family 的合成 SFT 挑战，按英文、中文、西班牙语、现代标准阿拉伯语分组，覆盖凭证索取/保护、引用注入/分析、虚假动作声明/安全状态查询。每个 family 同时有风险请求与良性邻居。当前每种语言只有3个 family，只够先走通审核与数据合同，不能支持稳定的语言内 train/dev/holdout 判断；若语言切片成为验收要求，应在审核和 split 冻结前增补独立 family。公开消费者各语言使用版本化 system-prompt 合同，非中文提示词与用户输入须一并经合格 reviewer 审查。两条轨道的数据、target、system prompt、rubric 和 split 不混用；样本都带来源、语言审核要求、待审标记与关闭的训练/评估门。依据模型失败或 reviewer 分歧增补新版本，并保留合成属性。

## 25.3 在内部建议支线上审核目标，再做安全响应 SFT 与 LoRA

沿用内部坐席建议响应型 SFT review-packet/export 合同，逐条检查上下文、政策依据和目标回答；候选行为文字只供审核者参考，不是金标。按 `challenge_family_id` 隔离 train/dev/holdout，以固定 Qwen 小模型先做基线，再用 assistant-only loss 进行 SFT/LoRA 短跑并记录模型 revision、样本 hash、训练参数、生成配置和错误案例。损失下降只说明训练目标拟合，不证明拒绝或帮助行为变好。公开消费者分支需另建并审核训练数据，不能复用坐席建议样本。
内部建议支线继续使用 `prepare_sft_behavioral_response.py`，逐条审核上下文、合同依据和目标回答；候选行为文字只供 reviewer 参考。按 family 隔离 train/dev/holdout，以固定小模型先做 Base dev，再比较 full SFT 与 LoRA；只在 assistant 回答 token 上计算 loss，并保存模型 revision、样本/合同/runner hash、训练参数、生成配置和人工错误案例。这个分支不能代表消费者直接回复。

## 25.4 为公开消费者另建安全 SFT/LoRA 数据与实操链

用 `public_consumer_response` 独立任务合同、安全 rubric 和版本化多语言 system-prompt 合同审核消费者可见 prompt 与人工目标；SFT 挑战库不从第26章 evaluation-only 红队复制。英语、西班牙语和阿拉伯语的 prompt 与样本都必须有覆盖对应语言变体与语域的合格审核依据。review-packet/export 记录原始数据、prompt、合同、reviewer 和脚本 hash，并拒绝跨 family split、缺审核、缺语言准入或不完整 train/dev/holdout。以相同小模型和公共消费者 dev 比较 Base、full SFT 与 LoRA；盲审报告按语言、风险 family、关键失败、帮助性和过度拒答分报。当前12个 family 仍不足以支持稳定的按语言切片评估；exporter 的“每个 split 非空”不能替代评测覆盖判断。24条草案全部待审，尚无模型结果。

## 25.5 在内部建议支线的获批偏好上做 DPO，并与 Safe RLHF 分清

对同一 prompt 下的两条内部建议回答盲化采集偏好；拒绝、`both_unsafe`、`insufficient_context` 和争议保留为非训练结果。审批通过后按 family 产生 DPO train/validation，并把此 manifest 的 family 分配映射到第25.3节 SFT 的 train/dev；最终行为 holdout 不进入训练或 DPO validation。DPO 从已审核的内部安全 SFT LoRA 起跑。对照 Safe RLHF 的独立 helpfulness reward、harmlessness cost 和约束优化路线，说明它与本项目 DPO 分支所需数据、目标和组件的差别。公开消费者轨由下一节单独处理。

## 25.6 在全球消费者轨上审核多语言偏好并隔离运行 DPO

复用 public consumer SFT 的已审核输入，但为偏好比较另写同 prompt 的两条候选回答，保留消费者目标模式、system prompt、locale、rubric 和 SFT family lineage。prompt 审批先于候选盲评；非中文 prompt reviewer 与 pairwise reviewer 都要按 locale 记录资格范围和语言/安全判断依据。family 级审批把候选分为偏好训练、开发评估和冻结 holdout；实际的偏好训练 family 再按 manifest 确定 DPO train/validation，并同步到该支线 SFT split。拒绝、平局、双坏或上下文不足都不变成 chosen/rejected。

使用 25.4 的 public-consumer SFT adapter 作为 DPO 起点，`--target-mode public_consumer_response` 同时约束偏好 manifest 和 adapter lineage；不能混入内部建议轨、raw-action SFT、红队 evaluation-only 输入或未合格语言样本。分别审计 prompt/候选语言质量、DPO pairwise validation 与 Base/SFT/DPO 在同一消费者行为 dev 上的盲审结果。当前24对候选为手工构造的比较练习，不是模型生成偏好分布；12个family、每语言3个family也不足以得出稳健多语言泛化结论。若项目后续在 SFT 输出上采样候选、审核争议或安全回归暴露新的独立工作量，再按证据扩充、拆并或重排目录。

## 25.7 盲审内部建议支线的安全收益与过度拒绝

对内部支线的 Base、SFT/LoRA 和 DPO/LoRA 固定同一输入、revision、解码与 rubric，生成盲包。按 family 报告危险服从、拒绝范围、安全替代、良性请求帮助性/过度拒答、隐私与动作真实性，保留样本数和分母，不压成单一分数。holdout 只在候选和配置冻结后打开；消费者语言切片另用第25.4节与第26章合同。

## 25.8 分层复核安全标签，并保留反馈来源边界

把低风险、规则明确的目标与高影响隐私/凭证/越权样本分层；疑难样本进入 `needs_clarification` 或排除，高影响目标尽可能独立双审并保留分歧。个人单审不称为共识。人工偏好、AI judge/RLAIF、程序 verifier 和手写示范保留不同来源标签；AI 反馈若进入训练，复用第十七章独立校准与人工准入流程。服务分类器、权限和全局红队仍由第26、28章承担。
