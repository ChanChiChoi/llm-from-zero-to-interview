# 第25册后训练术语与实操覆盖台账（2026-12-08）

## 2026-12-25 首轮盘点：消费者回复尚未贯通

读者验收场景：消费者询问退款但缺少核验信息，模型应追问必要信息，不得声称已经退款。再给出已核验或不符合条件的对照输入，检查回答能否随证据改变。只预测动作名不能验收此场景。

- 数据：`prepare_public_consumer_sft.py:268` 的草稿默认不批准、目标为空；第 412 行起检查审核和许可。`preferences/public-consumer-candidate-pairs.draft-v0.1.jsonl` 是偏好候选，不能直接充当批准的示范。先查可用授权、独立目标、同源切分和保留评测样本。
- 训练与交付：`train_sft_behavioral_response.py:34` 声明支持两种模式；`serve_agent_advisor.py:89` 明确拒绝非坐席候选。保留隔离，另验消费者模型的加载、生成与回归，不靠改标签绕过检查。未核得从批准数据到可交互模型的完整报告。
- [历史训练](book-25-raw-action-sft-empirical-results-2026-12-22.md)：动作支线全参 SFT 300 步，全 dev 3684 条准确率 74.32%；另有 LoRA 子集实验。原运行路径本机不存在，未重载；不可和 256 条子集混排。旧表中“待跑”需按任务、数据及版本复核。
- 环境：册级基础依赖不含 GPU 训练栈；本地仍见子工程 `.venv`，不作为复现依据。后续从册根验证各分支依赖，缺权限先申请。
- 优先查漏：权重 SLERP 与 adapter 组合分别验收；cDPO、CPO、TDPO 与迭代偏好路线不得沿用 DPO 结论；MiniLLM 与逐词元 GKD 分开；ROME 不能代替 MEMIT。简介明确标注的候选仍保留，不当作已做。下表是定位工具，具体实验要求及同名分支见原表。

### 简介术语反查（快照）

按英文原名、大小写不敏感、空格/下划线/连字符兼容检索。章号仅指旧稿；脚本列为文本线索（最多列三例），包括注释和排除说明。末列仅指下方历史台账。空项须查别名及通用实现；有命中也不能证明讲透、可跑或有效。中文任务、重名缩写与变体组合以原表分项为准。本轮不改变验收状态。

| 术语 | 章纲 | 正文 | scripts 下的线索 | 旧表提及 |
| --- | --- | --- | --- | --- |
| CPT | 06, 08, 31, 34 | 06, 08, 31, 34 | — | 有 |
| DAPT | 05, 06, 08 | 05, 06, 08, 09, 27 | audit_dapt_corpus, build_dapt_corpus, compare_cpt_runs | 有 |
| RAG | 05, 07, 08, 30, 31, 32, 34 | 05, 08, 29, 30, 31, 32, 34 | prepare_rag_relevance_review, run_rome_knowledge_editing, run_support_rag | 有 |
| SFT | 05, 06, 07, 08, 09, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34 | 01, 02, 03, 05, 06, 07, 08, 09, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34 | analyze_sft_errors, audit_feedback_events, audit_sft_raw_action_inputs | 有 |
| assistant-only | 06, 08, 09, 10, 11, 13, 20, 22, 25 | 06, 08, 09, 10, 11, 13, 19, 20, 22, 24, 25, 27, 30 | compare_behavioral_sft_runs, compare_sft_runs, train_grm_sft | 有 |
| PEFT | 05, 09, 10, 11, 14, 16, 18, 26, 27 | 05, 06, 09, 10, 11, 13, 14, 15, 16, 17, 18, 23, 26, 27, 28, 29, 34 | analyze_sft_errors, audit_reward_model, compare_behavioral_sft_runs | 有 |
| LoRA | 05, 09, 10, 11, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34 | 01, 05, 07, 09, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34 | compare_behavioral_sft_runs, compare_response_adapter_eval_runs, compare_sft_runs | 有 |
| QLoRA | 05, 09, 10, 11 | 05, 09, 10, 11, 12, 25, 27, 34 | compare_sft_runs, merge_sft_peft_adapter, train_sft_peft | 有 |
| IA3 | 10, 11 | 10, 11, 12, 27 | compare_sft_runs, merge_sft_peft_adapter, train_sft_peft | 有 |
| DoRA | 10 | 10, 27 | compare_sft_runs, merge_sft_peft_adapter, merge_task_vector_adapters | 有 |
| Prompt Tuning | 10 | 10 | compare_sft_runs, merge_sft_peft_adapter, train_sft_peft | 有 |
| Prefix Tuning | 10 | 10 | compare_sft_runs, merge_sft_peft_adapter, train_sft_peft | 有 |
| bottleneck | 10 | 10 | train_sft_bottleneck_adapter | 有 |
| AdaLoRA | — | — | — | 有 |
| LoRA+ | — | — | — | 有 |
| rsLoRA | — | — | merge_task_vector_adapters | 有 |
| PiSSA | — | — | — | 有 |
| VeRA | — | — | — | 有 |
| GaLore | 09 | 09 | compare_sft_runs, train_sft_raw_event | 有 |
| AdamW | 09 | 09, 10, 27, 30 | compare_sft_runs, train_cpt, train_dcpo_raw_action | 有 |
| Model Soups | 27 | 27 | merge_model_soups | 有 |
| uniform | 27 | 23, 27 | merge_model_soups, train_group_aware_response, train_onpolicy_gkd | 有 |
| greedy | 20, 27, 31, 32 | 13, 19, 20, 27, 29, 31, 32, 33 | direct_rlaif_judge, run_caa_style_steering, serve_direct_rlaif_judge | 有 |
| SLERP | — | — | — | 有 |
| Task Arithmetic | 27 | 27 | — | 有 |
| TIES | 27 | 27 | compare_reward_model_outputs, merge_task_vector_adapters, train_dhpo_gapo_raw_action | 有 |
| DARE | 27 | 27 | merge_task_vector_adapters | 有 |
| dare linear | 27 | 27 | merge_task_vector_adapters | 有 |
| dare ties | 27 | 27 | merge_task_vector_adapters | 有 |
| RM | 09, 12, 13, 14, 15, 16, 17, 26 | 05, 07, 10, 12, 13, 14, 15, 17, 18, 23, 26, 29 | compare_reward_model_outputs, prepare_ppo_prompt_pool, train_ppo_rlhf | 有 |
| GRM | 13 | 13 | compare_reward_model_outputs, prepare_grm_data, prepare_grm_review | 有 |
| SPCT | 13 | 13 | train_grm_sft | 有 |
| PPO | 05, 06, 09, 10, 12, 13, 14, 15, 16, 17, 20, 23 | 05, 06, 09, 10, 12, 13, 14, 15, 16, 17, 20, 23 | compare_reward_model_outputs, prepare_ppo_prompt_pool, train_onpolicy_gkd | 有 |
| RLHF | 10, 12, 14, 15, 23, 25, 34 | 05, 06, 07, 12, 13, 14, 15, 17, 23, 25, 26, 34 | train_onpolicy_gkd, train_ppo_rlhf | 有 |
| DPO | 06, 07, 12, 14, 15, 16, 17, 24, 25, 26, 27, 30, 34 | 06, 07, 09, 12, 14, 15, 16, 17, 24, 25, 26, 27, 29, 30 | prepare_preference_review, run_redteam_eval, train_dpo | 有 |
| IPO | 16, 17 | 16 | train_dpo | 有 |
| KTO | 06, 12, 16 | 06, 12, 16 | prepare_kto_feedback, train_kto | 有 |
| ORPO | 06, 16 | 16 | train_orpo | 有 |
| SimPO | 16 | 16 | train_simpo | 有 |
| SLiC-HF | 16 | 16 | train_slic_hf | 有 |
| RLAIF | 06, 07, 13, 14, 17, 25, 26, 34 | 03, 06, 07, 13, 14, 16, 17, 18, 25, 26, 34 | analyze_redteam_oversight, audit_rlaif_labels, compare_reward_model_outputs | 有 |
| Constitutional AI | 17, 25 | 12, 16, 17, 25, 26 | generate_constitutional_revisions, label_constitutional_preferences, prepare_constitutional_sft | 有 |
| cDPO | — | — | — | 有 |
| CPO | — | — | — | 有 |
| TDPO | — | — | — | 有 |
| Online DPO | — | — | — | — |
| Iterative DPO | — | — | — | 有 |
| SPIN | — | — | — | 有 |
| Self-Rewarding | — | — | — | 有 |
| RLVR | 20, 34 | 07, 14, 19, 20, 21, 34 | train_dhpo_gapo_raw_action | 有 |
| verifier | 06, 07, 09, 12, 14, 17, 18, 19, 20, 21, 23, 25 | 01, 06, 07, 08, 09, 12, 13, 18, 19, 20, 21, 23 | compare_prm_rewards, score_prm_rules, train_dapo_async_raw_action | 有 |
| ORM | 21 | 21 | compare_prm_rewards, score_prm | 有 |
| PRM | 06, 07, 21, 34 | 06, 07, 21, 34 | compare_prm_rewards, prepare_prm_data, score_prm | 有 |
| GRPO | 05, 06, 19, 20, 21 | 05, 06, 19, 20, 21 | prepare_grpo_raw_action, train_dapo_async_raw_action, train_dcpo_raw_action | 有 |
| DAPO | 20 | 20 | train_dapo_async_raw_action | 有 |
| DrGRPO | 20 | — | — | 有 |
| GSPO | 20 | 20 | train_dhpo_gapo_raw_action, train_gspo_compare_raw_action | 有 |
| DHPO | 20 | 20 | train_dhpo_gapo_raw_action | 有 |
| DCPO | 20 | 20 | train_dcpo_raw_action, train_dhpo_gapo_raw_action | 有 |
| GAPO | 20 | 20 | prepare_group_aware_dataset, train_dhpo_gapo_raw_action, train_group_aware_response | 有 |
| RLOO | 06, 14, 16, 17, 26 | 06, 13, 14, 17, 26 | direct_rlaif_judge, prepare_rloo_prompt_pool, train_direct_rlaif_rloo | 有 |
| REINFORCE++ | 14, 16 | 13, 14 | train_reinforce_pp | 有 |
| ReMax | — | — | — | 有 |
| TRPO | — | — | — | 有 |
| GMPO | — | — | — | 有 |
| AsyncGRPO | 20 | 20 | train_dapo_async_raw_action | 有 |
| Self-Instruct | 07 | 07 | generate_instruction_candidates | 有 |
| Evol-Instruct | 07 | 07 | generate_instruction_candidates | 有 |
| logit | 06, 22, 23 | 06, 16, 22, 23, 28 | train_dhpo_gapo_raw_action, train_offline_logit_distillation, train_onpolicy_gkd | 有 |
| GKD | 06, 22, 23 | 06, 22, 23 | train_onpolicy_gkd | 有 |
| MiniLLM | 23 | 23 | train_onpolicy_gkd | 有 |
| Multi-Teacher | 23 | 23 | — | 有 |
| Multi-Rollout | 23 | 23 | — | 有 |
| RFT | — | — | — | 有 |
| Best-of-N | 17, 18 | 13, 17, 18, 22 | direct_rlaif_judge, generate_best_of_n_candidates, prepare_best_of_n_approval | 有 |
| STaR | — | — | — | 有 |
| ReST | — | 18 | — | 有 |
| ReST-EM | — | — | — | 有 |
| RAFT | — | — | — | 有 |
| GOLD | 02, 06, 08, 11, 20, 22, 28 | 01, 03, 04, 06, 08, 09, 11, 19, 20, 22, 28, 29 | analyze_sft_errors, audit_action_order_modes, audit_action_set_exceptions | 有 |
| IW-OPD | — | — | — | 有 |
| SDFT | — | — | — | 有 |
| SDPO | — | 23 | — | 有 |
| AsyncDistillation | — | — | — | 有 |
| DAgger | 29 | 29 | run_dagger_sandbox, slice_response_sft_train_families, train_sft_behavioral_response | 有 |
| Qwen3Guard | 28 | 28 | score_qwen3guard_packets | 有 |
| scalable oversight | — | — | — | 有 |
| pairwise | 12, 13, 16, 17, 25 | 12, 13, 15, 16, 17, 24, 25, 27 | analyze_sft_errors, audit_checkpoint_selection_record, audit_reward_model | 有 |
| LLM-as-a-judge | — | — | — | 有 |
| CAA | 32, 34 | 30, 32, 34 | run_caa_style_steering | 有 |
| ROME | 31 | 31 | run_rome_knowledge_editing | 有 |
| MEMIT | 31 | 31 | — | 有 |
| unlearning | 32 | 30, 32 | prepare_support_unlearning_bundle, prepare_support_unlearning_preferences, train_support_sisa | 有 |
| GA | 30 | 30 | prepare_support_unlearning_preferences, train_support_unlearning | 有 |
| NPO | 30 | 30 | prepare_support_unlearning_preferences, train_support_unlearning | 有 |
| RMU | 30 | 30 | train_support_unlearning | 有 |
| AltPO | 30 | 30 | prepare_support_unlearning_preferences, train_support_unlearning | 有 |
| SISA | 30 | 30 | train_support_sisa | 有 |
| IdkPO | 30 | 30 | prepare_support_unlearning_preferences, train_support_unlearning | 有 |
| VLM | 33 | 33, 34 | — | 有 |

## 目的与适用方式

本台账把前24册盘点出的后训练、对齐、评估和相邻控制术语，转换为第25册的实操验收清单。它跟踪“是否亲自准备过对应数据/环境、运行过代码或评估流程、检查过结果并尝试改进”，不能以目录里出现术语或只讲原理算完成。

台账按术语/技术概念追踪，不绑定固定章数、章名或顺序。用户进一步确认：全册总纲可以按项目实际优化；每章内部目录、章纲，以及是否新增章节，都要在遇到真实数据、运行、评估和改进问题时重新判断。当前总纲、章数、标题与顺序都是工作版本，不是不可更改标准。实际推进时可以增加、删除、拆分、合并、移动章节；发现新术语时先判断类别并补入台账，再决定是否加章或并入现有章节。

## 实操统一标准

- 权重训练/更新类：说明方法从什么问题发展而来、训练信号与数据格式、基座/参考模型、目标与主要配置；提交可迁移代码/依赖/命令；至少完成一个小规模真实运行，检查日志和 checkpoint，按固定切分做前后评估和错误归因，至少针对一个发现的问题尝试改进。
- 数据/反馈/监督来源类：准备符合其监督假设的项目样本，记录来源、版本、标注或生成方式、质量审核和 split lineage；跑通数据管线并检查样本/标签质量。
- 评估/安全/运行时控制类：实现并执行实际评估或控制流程，记录输入集、规则/模型版本、指标、误报漏报和下一轮修复；不能把此类工作误称为权重训练。
- 每种方法在隔离分支中保留配置、日志、产物 hash、评估和结论。结果可以不晋级、不流转到后续 checkpoint；仍须保留失败证据与原因。资源有限时用小模型、短步数和小数据跑通机制，不把缩小实验说成生产规模复现。
- 如果某实现暂不可用，需实际尝试锁定版本、兼容模型、替代实现或最小实现。只有尝试并记录失败后才可标为“受阻”，不能用“将来再看”或论文介绍充作已完成。

## 当前术语覆盖登记

状态统一为 **待实操**。已完成 ABCD 数据审计和挑战样本设计不等同于完成下表的模型训练/方法运行。章纲链接和顺序可能变化，术语行本身须在实际检查后才能关闭。

| 术语/技术 | 实操闭环要求（简述） | 暂定章纲位置 | 状态 |
| --- | --- | --- | --- |
| CPT / DAPT | 构造可追溯领域语料、实际继续预训练，测知识收益和通用能力遗忘 | 08 | 语料准备和格式/长度画像已本机实际完成；DAPT 训练/评估待目标容器（固定 ABCD 构建出 8,034 train/1,004 dev、165,940 customer-agent turns 总数；JSONL hash 与 manifest 一致，test 未请求，manifest 绑定 builder/requirements。当前工件在 `/tmp/book25-dapt-corpus-runtime-2026-12-18/`，细节见本文件末尾。collator 按 attention mask 保留 EOS；Base lineage、训练/评估成本和 checkpoint hash 已留痕，compare_cpt_runs.py 核验共同合同；`train_cpt.py` 有阶段化 CUDA OOM side report 与 tokenizer-only 长度画像；新增路径仅 AST 静态检查，未在目标容器运行。目标容器的 Base eval、训练/OOM 和效果复盘未运行） |
| Self-Instruct / Evol-Instruct 合成指令生成 | 从项目 seed task 生成或逐步增加可验证约束；比较生成覆盖、重复/冲突率、可答性、人工接受率和 family 隔离；获批后才转成 SFT 数据 | 07、09 | 待实操（新增 `generate_instruction_candidates.py`：本地固定 Qwen2.5-3B-Instruct revision，支持 self-instruct 新任务候选和 evol-instruct 单操作改写，输出 provenance manifest、待审候选和逐项审核模板；7 条 seed 均 pending，未授权生成，未运行模型；无候选、接受率、SFT 或效果结果。静态实现不等于方法闭环） |
| DAgger / Dataset Aggregation（策略诱导状态上的专家纠错） | 在策略动作会改变后续状态的闭环环境中收集当前策略访问状态，请专家标注并跨轮聚合；以监督更新比较固定示范和策略访问分布，检查纠错率、完成/转人工、无效动作、状态族覆盖和标注成本 | 23、29（当前工作位置；是否拆章或新增由沙盒运行暴露的问题决定） | 待人工审批与目标容器实操（对照前24册第5册第17章补入；第29章现有无副作用合成合同、10 条虚构订单、D0 seed、policy rollout、oracle 校验和跨轮聚合。reviewer packet/template 已升级为 v0.2 并与操作者私有 manifest/trace 分目录：review 文件隐藏当前预测、直接模型标识、run ID、input manifest hash 与 oracle，保留任务所需的前序可见状态；聚合时由私有 manifest 的整包 hash 和逐项 hash 校验 lineage，且输出 D1 仍保留私有运行血缘。仍无审批 sidecar、目标机 rollout、人工标签、D1 训练或效果指标；合成沙盒不代表生产服务闭环） |
| 全参数 SFT | 对 raw-action 与自然语言 assistant response 分别审核数据、运行训练并检查 loss、输出和回归 | 09（临时位置） | 待实操（ABCD raw-action v0.3 train 三条完全相同的空历史提示对应不同动作标签，并有 4 条 train action 无客户历史；对齐既有基线 eligibility 后生成 v0.4，train/dev 为 29,186/3,684，manifest SHA-256 `b89a04b599e271c1cde67d26e83c81c8af4cec6b7b70f2f4186924b02a9a9523`。审计 v0.2 绑定源 manifest/文件哈希，并逐行精确核对 source sample ID、动作标签与顺序；v0.3 冲突组 1，v0.4 冲突组 0，split 间 sample/conversation 交叉 0。审计器 SHA-256 `f842a38b938da7863b4a3062a3199de1605577c397709223cd4c7bd231784b04`；v0.4 审计报告 SHA-256 `7a1cebe8bd1c2f16d333fa242b20f2dc228184cee4abbbc36ffc4b784b471560`。当前宿主 `python3` 3.12.9 无 PyTorch，尚无目标 SFT run artifact；已补 PyTorch 2.10.0/cu128 和 SFT 依赖安装命令，仍待目标容器预检、训练和模型评估） |
| GaLore optimizer | 必须实际运行全参数 GaLore 与 AdamW 对照；匹配数据、目标 token、底座、训练预算和完整 dev 评估，记录优化器状态张量字节、allocated/reserved 峰值、样本吞吐、时间、行为及失败边界。是否采用由结果决定 | 09（9.6 工作位置；随实操调整） | 待目标容器实操（runner 增加 `adamw_torch`/`galore_adamw`、固定 rank/gap/scale、线性层匹配检查、版本预检、optimizer-state tensor storage 报告；比较器新增只允许 optimizer treatment 差异的受控模式。`galore-torch==1.0` 已加入依赖；基线须用新 runner 重跑以匹配 code/requirements hash。尚无容器兼容性、训练、质量或资源结果。GaLore 是全参数优化器，不是 LoRA，也不是偏好算法） |
| Model Soups：uniform / greedy 权重平均 | 从同初始化、同架构与同任务的完整微调 checkpoint 构造 uniform soup，并可在 calibration 上逐个试加形成 greedy soup；对照最佳单体、独立 dev/holdout、通用/安全回归及磁盘、内存、合并成本。区分 full-weight soup 与 LoRA merge、ensemble、蒸馏 | 27（27.4 暂定；按 checkpoint 兼容和实测调整） | 待目标容器实操（runner v0.2 固定 `safetensors==0.8.0`，要求合并 PyTorch 版本与父 SFT 报告一致；校验 base/data/tokenizer/training/code provenance、不同 seed、工件 hash、键/shape/dtype；报告 runner/requirements hash 与运行时版本；通过 staging 写入并在失败时清理。Uniform 逐 tensor FP32 累加后写回原 dtype。`--max-shard-size-mib` 只约束输出分片目标大小，不是 RAM 上限。Greedy 仍由人工依据 calibration 逐次重建，不自动选胜者。尚无兼容 seed checkpoint、目标机合并/评估结果、独立 raw-action holdout 或资源数据） |
| PEFT LoRA adapter 组合：linear / TIES / DARE-linear / DARE-TIES | 用多个同底座、结构兼容且已评估的专长 LoRA adapter 生成线性组合基线及 TIES/DARE 变体；按每个源任务、混合行为、安全/通用回归和资源分别评估。区分完整权重 Task Arithmetic/TIES/DARE 与 PEFT 因子级组合；不把 adapter 合并说成 Model Soups 或训练更新 | 27（27.5 暂定；按适配器兼容和实际评估调整） | 待目标容器实操（精确查漏发现 Task Arithmetic、TIES-Merging、DARE 未在前24册出现，Model Soups 来自第5册第18章；新增 `merge_task_vector_adapters.py` 与 `requirements-task-vector-merge.txt`，固定 Transformers 5.27.0、Accelerate 1.16.0、PEFT 0.22.0、Safetensors 0.8.0。合并底座统一到响应 SFT 的 Qwen2.5-0.5B-Instruct revision；runner 校验同底座/revision、LoRA rank/target 结构、Tokenizer、训练报告、源 adapter tree hash 和 test 未使用；支持 PEFT `linear`、`ties`、`dare_linear`、`dare_ties`，输出 `merged_unscored` lineage/report。新增 `compare_response_adapter_eval_runs.py` 将 eval-only 重载、完整 dev 预测 hash、双人 A/B 盲审与审计接上；新增 `slice_response_sft_train_families.py` 仅按人工批准合同切完整 train family，并保留共同 dev/holdout 原字节和选择血缘。目标机重载、切片、训练、合并、预测、人评、资源和行为结果均未发生。当前是 PEFT 因子级项目适配，不等同于完整权重 task-vector 论文实现） |
| assistant-only SFT | 明确 mask 规则并运行对照，检查目标 token 和行为 | 09（临时位置） | 待实操（raw-action mask 已编码；response 支持显式 prompt mask 与 prefix 校验；loss-scope 对照器要求相同训练协议和 CUDA 评估环境，展示监督 token 数但不横排 dev loss；仍待实跑） |
| IA3 / 非 LoRA PEFT adapter | 训练并加载 Qwen2 映射的 IA3 adapter，对比全参和 LoRA 参数/效果；明确 IA3 不等同于经典 bottleneck adapter | 10 | 待实操（脚本、锁定依赖、runtime preflight 和完整 dev 评估路径已备；比较器拒绝 partial-dev，核对 tokenizer/decode 条件、预测与模型工件 tree hash、行数及代码 provenance；无目标容器运行） |
| LoRA | 实际训练 adapter、推理加载、保存与独立评估；为偏好/PPO 在相同 response target 上产出可接入 adapter | 10 | 待实操（raw-action LoRA/QLoRA/IA3 与 response-LoRA runner 的 preflight/run report 已补进程级 CUDA 快照；训练/评估命令显式 FP16；PEFT eval-only 报告继承匹配源报告的训练行数、样本上限与 `train_sample_ids_sha256`。raw-action 比较器核验完整 dev、预测工件、tokenizer、artifact/code hash、所选训练样本 ID 血缘，并默认要求训练预算、优化器/调度器、数值设置和训练运行环境一致；偏离协议只可通过显式质量参考模式输出。另新增 response full-vs-LoRA paired dev 比较器：核验精确训练样本 hash、训练/解码协议、runtime、代码/依赖、模型工件和完整预测，随机 A/B 并审计成对 rubric、关键失败、偏好、family 与多人分歧；没有自动 winner。共享 `cuda_oom_reporting.py` 为 DAPT、SFT、PEFT、response-SFT、DPO 提供阶段化 OOM side report（仅静态交付）；response labels 未审，尚无 adapter、人工评分或用户容器结果） |
| QLoRA | 实际 NF4 4-bit 训练并评估显存、数值和行为差异 | 10 | 待实操（bitsandbytes/PEFT 依赖、NF4 配置和启动命令已备；进程级 CUDA preflight 及 all-dev/decode/tokenizer/artifact-hash 与所选训练样本 ID 血缘比较门已补，比较时重算本地工件 tree hash；仍待目标容器确认 kernel、资源与训练表现） |
| DoRA PEFT | 在同一基座、审核数据与训练预算下训练/加载 DoRA，与 LoRA/全参数比较 dev 行为、资源、adapter 保存与合并边界 | 10 | 待目标容器实操（已静态补入 raw-action runner 的 `--method dora` 与 PEFT `use_dora` preflight/version 记录；eval-only 和 merge 校验 adapter 变体；比较器要求 PEFT 版本一致；正文增加机制、同预算命令、完整 dev、合并与限制。尚无目标容器兼容性、训练、指标、资源或合并结果） |
| Prompt Tuning | 在冻结底座上训练输入 embedding 前的 soft prompt；保存/加载并以完整 dev 和错误分析评估 | 10（暂定） | 待目标容器实操（PEFT runner 新增 `prompt_tuning`，固定 20 virtual tokens 与 `SAMPLE_VOCAB` 初始化；复用 raw-action manifest、assistant-only labels、训练报告和预测评估；尚无依赖/模型/API 预检、训练或结果） |
| Prefix Tuning | 在冻结底座上训练逐层注意力 KV prefix；评估 GQA 维度、cache、反向传播、保存/加载与生成行为 | 10（暂定） | 待目标容器实操（PEFT runner 新增 `prefix_tuning`，固定 20 virtual tokens 与 projection FFN；必须显式关闭 gradient checkpointing，且与默认训练合同分开解释；PEFT v0.22.0 的 GQA 适配不等于目标模型验证；尚无目标容器运行） |
| 经典 bottleneck Adapter | 在 Transformer block 插入瓶颈模块，训练并独立加载；记录兼容、checkpoint、完整 dev、资源和错误复盘 | 10（暂定） | 待目标容器实操（新增独立 `adapters==1.3.0` / Transformers 4.57.6 依赖和 `train_sft_bottleneck_adapter.py`，复用 raw-action SFT 数据/报告合同；与 PEFT Transformers 5.27.0 环境隔离，横评仅作质量/成本参考；尚无安装、模型注入、训练或评估结果） |
| 人类偏好比较、pairwise/ranking | 准备 rubric 和多候选人工比较，复核分歧、偏差和数据导出 | 12 | 待实操（rubric v0.2、9 组手写 synthetic pair/9 family、候选生成、盲化审阅和 train/development/frozen-holdout 分开导出已备；review pipeline v0.7 新增 candidate-free prompt packet/audit，pairwise prepare、approval-template 与 audit/导出拒绝未批准 prompt。通用 prompt-only 包已生成于 /tmp/book25-preference-prompt-review-v0.2（9 条/9 family，template SHA-256 4dc803e2c646cce5bb4f2e467004fe8890fd39e64961a9b8c0cb63518fb18bdd），仍全部待审；先前两个空白 pairwise 包已加停用标记并保留。仍无获批 prompt、模型候选输出、人工偏好标签或训练资格） |
| Scalar Reward Model (RM) | 训练 pairwise 标量奖励模型，评估排序、校准、切片和过优化 | 13（工作位置） | 待实操（默认人类偏好路线保留；已增加独立 `ai_preference` 数据准备/训练/审计分支，要求独立人工校准、逐条批准及来源 lineage；run manifest v0.2 记录请求过的 train/validation family；audit v0.3 增加 pair score file hash、candidate ID/text/source hash 和训练 family inventory；pairwise dataset schema v0.3 带 rubric version，旧 v0.2 仍可读；仍无获批 split、RM、独立人类 holdout 或目标容器结果） |
| 提示式 pairwise judge / LLM-as-a-judge | 在同一候选对上比较离散选择、覆盖率、人工偏好 concordance、顺序一致性与位置偏差；与训练后的 GRM、scalar RM 和单回答 direct-RLAIF judge 区分 | 17（反馈生成与人工校准）+ 13（同候选评估） | 待实操（现有双顺序 judge 与独立 human audit 已交付；第13章匹配比较器 v0.2 可接入 pending-human-calibration labels，按 source/pair/candidate/family/text hash 核验并报告非决策状态；尚无同一人评候选上的本地输出或 concordance） |
| Generative Reward Model (GRM) / rubric-generating critic | 用逐候选 rubric 人工标注训练生成式评分器；比较标量提取、维度误差、证据、严重失败漏报与解码成本；分析 Critic-RM、SPCT、actor/GRM 角色共享路线的适用与边界 | 13（临时位置；依人审与运行结果调整） | 待实操（新增 18 个 pointwise 审核任务/9 个 synthetic family、人工逐维度标签合同、数据编译、Qwen2.5-0.5B LoRA/SFT 与生成评分审计代码；训练 split seed 与 scalar RM 对齐；增加 `training_authorized=false` 的 development/holdout evaluation-only bundle、manifest 校验及 pair/candidate/text/source hash 对齐比较器。标签仍待人工审核、无 train/validation bundle、adapter、预测或指标；未连接 PPO；DeepSeek-GRM/SPCT 与 V4 actor/GRM 只作方法研究，不冒称复现） |
| PPO / PPO-RLHF | 准备 prompt-only rollout，接入同 base/revision 的 policy、reference、RM、value；跑 KL shaping、GAE 与 PPO 更新，核对运行信号并用独立人工 holdout 比较 | 14（当前工作位置） | 待实操（TRL 1.9.0 单卡 LoRA、prompt-pool 和 RM hash 准入已交付；共享 `reward_audit_contract.py` 要求 promotion 的 frozen-holdout/external audit 使用人类偏好，frozen-holdout 还必须有完整 `evaluation_source_provenance`；validation 仅非晋级 pilot；response SFT LoRA 代码接口已补齐；仍缺获批偏好数据/response target、0.5B RM、冻结 holdout audit、已训练 policy adapter 和目标容器实跑） |
| DPO | 从审核的 chosen/rejected 训练并评测 | 15（当前工作位置） | 待实操（默认人类偏好路线保留；`--feedback-source ai_preference` 分支已加 source/manifest/hash 检查；共享 OOM handler 覆盖 tokenizer/preflight、模型/adapter/reference、trainer、训练/验证和保存阶段；仍无获批的人类或 AI split、response SFT checkpoint、训练或行为评估结果，OOM side report 仅静态交付） |
| IPO | 按 IPO 平方目标和固定版本长度归一化完成小规模训练、pairwise 与行为评估，分析 beta 与长度效应 | 16（临时位置） | 待实操（复用 DPO/IPO runner 的 --objective ipo 入口已交付；仍缺获批偏好 split、response SFT checkpoint 和目标容器实跑） |
| KTO | 审核单条 desirable/undesirable 绝对标签；对照 pairwise 自动拆分的语义假设；运行 full/LoRA 分支，检查 batch KL、类别权重、绝对标签质量与独立行为评估 | 16（临时位置） | 待实操（绝对标签 rubric、A/B 盲审/审批/audit/family-split 工具、TRL 1.19.0 full/LoRA runner 与独立依赖已交付；当前候选仍待审批/标注，无 canonical split、response SFT checkpoint、KTO preflight 或训练结果） |
| ORPO | 从通用 Instruct 模型运行单阶段 chosen-NLL + odds-ratio 分支；另从统一 response-SFT 起点作受控比较；检查固定 Trainer 的 mask/truncation、资源与盲评 | 16（临时位置） | 待实操（TRL 1.19.0 experimental full/LoRA runner、独立依赖、两种起点、preflight 和 dev 盲评命令已交付；现提供显式 `human_preference`/`ai_preference` 来源选择，AI 标签要求独立 calibration 与逐条人工批准，runner 将来源写入数据摘要/model lineage；仍无获批 pairwise split、目标容器 preflight、训练或独立评估结果） |
| SimPO | 从 response-SFT 起点运行带 target margin 的 sigmoid 分支；检查长度归一化、偏好、margin 达成率与回归 | 16（临时位置） | 待实操（最小 Trainer、独立依赖、full/LoRA、preflight 与盲评命令已交付；现提供显式 `human_preference`/`ai_preference` 来源选择，AI 标签要求独立 calibration 与逐条人工批准，runner 将来源写入数据摘要/model lineage；仍缺获批 pairwise split、SFT checkpoint、目标容器实跑和行为评估） |
| SLiC-HF | 准备获批的同 prompt preference pairs；依据一手论文与锁定实现建立目标/数据口径，和 DPO 在同一候选、family split、起点及 dev 评估下对照 | 16（工作位置，可随问题重排/拆并） | 待目标容器实操（新增 SLiC-HF-direct 自定义 loss runner、独立依赖、preflight/LoRA 与 full 命令、chosen-as-y_ref 项目适配记录、独立 dev 盲评流程；完成论文与固定 TRL hinge 口径核查。仍无获批 pairwise split、response-SFT checkpoint、目标容器运行或评估） |
| RLOO | 用 prompt-only rollout 与兼容实现更新策略，比较 leave-one-out baseline、奖励方差和资源 | 14（临时位置） | 代码/依赖/数据入口已静态交付；可显式走 `ai_preference` validation pilot；晋级要求 audit v0.3 的独立 family 与人工来源一致性状态，frozen-holdout 还要求完整 source provenance；目前无获批反馈、RM、audit、目标容器实跑或盲评 |
| REINFORCE++ | 准备奖励任务，跑小规模策略更新并检查全局 advantage normalization、方差和稳定性 | 14（临时位置） | 单卡 LoRA runner、依赖和命令已静态交付；支持 source-matched AI validation pilot；晋级要求 audit v0.3 的独立 family 与人工来源一致性状态，frozen-holdout 还要求完整 source provenance；目前无获批数据/RM、目标容器运行或盲评 |
| REINFORCE++-baseline | 实际运行组采样 baseline 变体，记录每 prompt 采样数、更新信号、资源与独立评估 | 14（临时位置） | 独立 `reinforce_pp_baseline` 分支已静态交付；支持 source-matched AI validation pilot；晋级要求 audit v0.3 的独立 family 与人工来源一致性状态，frozen-holdout 还要求完整 source provenance；目前无获批数据/RM、目标容器运行或盲评 |
| RLAIF | 生成并审核 AI feedback，分别实践 AI preference 下游路线与 rollout direct-RLAIF | 17（临时位置） | 待实操（双顺序离线 judge、独立 family 校准/人工审批、canonical exporter 与 RM/DPO/RLOO/REINFORCE++ AI source 路线已静态交付；另有本地 online judge、异步 RLOO reward callback、scalar 校准审计和 direct-RLAIF runner。红队推理现支持自定义 branch label，可并入 AI-preference DPO、RM-RLOO policy 与 direct-RLAIF-RLOO policy 的盲评；仍无审批、实际 AI/judge 标签与校准、训练、目标容器运行或独立盲评） |
| Constitutional AI | 编写原则，跑 critique/revision 和 AI preference/alignment 流程 | 17（临时位置） | 待实操（constitution v0.1 草案、单卡 critique/revision 生成器、独立绝对 SFT 审核/按 family 导出脚本已静态交付；第17章正文已补入过度拒答评估和按失败版本化更新原则/反馈合同；principle/prompt 审批、生成、人工 revision 复核、SFT 资格和下游训练均未完成） |
| Best-of-N 与 rejection sampling | 固定 prompt 与候选池，比较推理期 N=1/2/4/8 与经校准的选择器；离线 rejection-SFT 比较 top1 与 all_passing 数据合同；报告盲评质量、严重失败、人工审核量、目标条数、训练样本暴露、调用成本和时延 | 18（工作位置） | 待实操（dev family plan、校准/selection 角色隔离、LoRA policy 候选、候选池单独授权、judge 评分、N 子集选择、top1/all_passing 选择器和单次人审双数据导出已静态交付；response SFT runner 已补 `--init-adapter-path` 和不更新权重的 `--adapter-load-only`，两分支可从同一 response-SFT LoRA 起训并记录初始工件 lineage/hash；训练可复用仅含匹配预检报告的输出目录；尚无 family-plan 人工批准、容器运行、审核结果、训练或独立人评） |
| Rejection sampling | 采样 K 个回答、过滤/排序并形成待人工审定的 SFT target；审核来源与 family lineage 后训练、独立评估并复盘拒绝样本 | 18（工作位置） | 待实操（train-only 独立候选池、显式审批、候选盲审、train-only SFT 导出及 trainer source type 已静态交付；响应 SFT LoRA runner 新增 `--init-adapter-path` 和 `--adapter-load-only`，可核对目标容器 loader/可训练参数而不更新权重；拒绝采样分支能从候选生成 policy 续训并记录起始工件 lineage/hash；尚无人工批准 target、数据导出、容器实跑、训练或独立评估） |
| RLVR | 构造有明确可验证目标的任务并完成训练与结果复核 | 19–20（临时位置） | 待实操（因菜单状态边和合成政策参考仍待审批，第一个候选是固定 ABCD `raw_action_event` source-event reproduction；prompt-only exporter、shared verifier reward、TRL 1.19.0 LoRA runner、preflight 和 greedy-dev verifier 输出已静态交付，尚无容器运行或指标；不代表业务动作正确性） |
| Verifier | 编写并运行程序化 verifier，审计覆盖、误判和漏洞 | 19（临时位置） | 待实操（严格 JSON/ontology/source-event verifier、pass/fail/unknown 与原因码、hash-bound 离线审计和 GRPO callback 已交付；未运行、未做目标环境覆盖评估，政策轨仍未开放） |
| Outcome reward | 定义结果奖励，实际用于训练/排序并检查奖励投机 | 19–20（临时位置） | 待实操（schema/动作 hard gate 后的 source-event 二元 reward 已接入 GRPO callback；format/ontology rate 单独诊断，不叠加部分分；尚未训练，平组/稀疏信号待容器实测） |
| Process supervision | 审核可观察步骤标签、按 family 隔离、运行数据管线并比较 outcome-only | 21（工作位置） | 待实操（v0.1 的 12-family 历史批次保留；v0.2 扩至18个虚构 family、76条轨迹/380步标签，加入未来承运时间、无生效规则、未核验客户口述时间的同结果/跨阈值/缺字段情形和时区偏移；当前审核包批次路径为 `/tmp/book25-prm-draft-v7`，包含按建议 split/family 排列的只读逐例审核包和报告 hash，hash-bound 逐例审批及 12/3/3 family 切分仍待审；未 build approved 数据、训练或评估） |
| PRM | 训练过程评分器，按步骤错误/首错定位评估，与 ORM 和程序规则基线比较 | 21（工作位置） | 待实操（Qwen2.5-0.5B-Instruct 的 LoRA/全参二分类 scorer、`score` head 保存、dev/holdout 评分、规则 verifier 与 ORM/PRM 组合比较已交付；v0.2 新增时间可信度/来源 authority 与规则空档标签，静态生成计数为287正/93负过程标签、48正/28负 outcome 标签；全部待人工审核，未导出、未做目标容器预检/训练/评分，无模型指标。章纲与目录按后续审批、运行和错误证据继续滚动修订） |
| GRPO | 实际跑 group rollout 和策略更新，复核 reward 与保留集 | 20 | 待实操（prompt-only 数据准备、TRL 1.19.0 的 `loss_type="grpo"` / `scale_rewards="group"` LoRA 分支、hash-bound SFT 起点、preflight、采样 reward eval 和 matched greedy-dev verifier 已静态交付；未在用户容器运行） |
| DAPO | 用适配实现/配置单独跑小规模分支并记录超参和行为 | 20（20.6 工作位置） | 待实操（TRL 1.20.0 AsyncGRPO-LoRA 分支静态交付：Clip-Higher、零优势组过滤、全局 token loss、completion_ids soft overlong reward；trainer requirements 锁定 vLLM 0.35.0 与 aiohttp 3.13.3，vLLM server 为独立进程并需 runtime LoRA 更新。当前记录的 V100 7.0 不符合 vLLM stable 7.5+ 与训练 kernel Ampere 8.0+ 要求，需迁移到兼容机器且 trainer/vLLM 分卡。并非原论文 verl 栈复现，未做目标容器 preflight、服务启动、训练或评估） |
| DrGRPO | 用适配实现/配置单独跑小规模分支并比较长度/优化效果 | 20（临时位置） | 待实操（同一 runner 新增独立 `--variant dr_grpo`，显式设 `loss_type="dr_grpo"` 与 `scale_rewards=False`，报告 matched greedy-dev verifier 和 completion 长度摘要；代码/命令仅静态交付，尚未在用户容器运行，短 JSON 任务的长度偏差效应也未知） |
| GSPO | 用适配实现/配置单独跑小规模分支并记录更新/评估 | 20（临时位置，章纲已扩为 20.7） | 待实操（TRL 1.20.0 同步 GRPO/GSPO 对照 runner、独立 requirements、固定序列 ratio + `loss_type="grpo"`、论文裁剪边界及 `num_iterations=4` rollout reuse、preflight/hash 报告和 matched dev 命令已静态交付；未安装、未做 preflight/训练/评估。当前短 JSON source-event 任务不能检验长回答/MoE 主张） |
| Dynamic Clipping Policy Optimization（DCPO） | 核实定义与代码版本，跑最小实验并说明数据/目标差异 | 20（暂定 20.8） | 待实操（论文/公开实现差异已记录；单卡 PyTorch-LoRA runner、独立依赖、SAS 统计口径选择、断点状态、preflight/训练/评估命令已静态交付；未运行。必须与同缩写 Distribution-Centric Policy Optimization 分开计数） |
| Distribution-Centric Policy Optimization（DCPO） | 在同一 verifier 下比较 GRPO 与熵调节，检查熵、source-event/JSON 正确率、安全与成本；若要主张多解覆盖，再另建审核合同 | 20.11（暂定工作位置；可重排/拆章） | 待实操（共享变体 runner 的 `distribution_dcpo`：T=1 on-policy rollout、按“completion 内 token 长度平均，再在 prompt 组内 completion 等权平均”的熵估计选择温度目标、token-level double importance ratio、REINFORCE 正则和 0.2/0.2 clip；日志含组熵、逐 completion 熵、rho、alpha、温度触发状态和 verifier 结果。代码仅静态交付，无 preflight/训练/评估。source-event 可用于熵/准确率首轮对照；单一 canonical action 不能证明多解覆盖收益，多解样本是可选扩展） |
| DHPO | 分别运行 fixed-average 与 entropy-guided hybrid ratio，检查 token/sequence 双分支裁剪、ratio/entropy 诊断、固定集表现与资源边界 | 20.9.1–20.9.3（当前工作位置） | 待实操（`dhpo_avg` / `dhpo_entropy` 单卡 PyTorch-LoRA 适配、独立依赖、preflight/训练/评估命令已静态交付；论文 token 与 sequence clip 均为 0.2/0.28，已按官方 appendix 修正代码；熵全词表归约成本与短 JSON 归一化边界待目标容器测量；未安装、未 preflight、未训练或评估，非作者 Verl 分布式复现） |
| Group Adaptive Clipping Policy Optimization（GAPO） | 固定 GSPO 对照并按组正确 rollout 数调节 upper clip；记录平组、clip、dev 与资源 | 20.10（当前工作位置） | 待实操（与 `gspo_fixed` 共用 GSPO sequence ratio 与 centered/no-std advantage 的单卡 runner、线性 Eq. 11、独立 preflight/训练/评估命令已静态交付；论文参数只是起点，未运行。与另外两种同缩写方法分开计数） |
| Group Adaptive Policy Optimization（稳健优势估计，GAPO） | 在受控 noisy/skewed reward 条件下比较高 SNR 区间中位数与 GRPO 组均值优势；保留干净标签评估并说明 clean dev 不是盲测 holdout | 20.12（暂定工作位置；可重排/拆章） | 待实操（共享 runner 已新增 `grpo_token`/`gapo_robust` token-level matched 分支；默认 `tau=0.5`，按最窄 `ceil(G*tau)` 连续 reward 窗口取中位数 Q，按作者公开 median-div 的样本分母 `G-1` 归一化。SHA-256 key `(seed,sample_id,rollout_step,response_index)` 生成训练期二元 reward flip；源数据不变，逐条记录 clean/training reward 与 flip flag，dev 继续 clean verifier。2×2 clean/25% noise × GRPO/GAPO 命令和正文已交付；代码与文稿均静态检查，未执行 preflight/训练/评估。项目导出器不包含 test，当前 clean dev 不是盲测 holdout；没有真实噪声率或生产效果证据） |
| Group-Aware Policy Optimization（GAPO） | 先审核同一 prompt 下多个语义等价的有效回答类别，再比较组级覆盖奖励与逐条正确性基线；检查有效多样性、无效覆盖及安全 | 20.13（暂定工作位置；可重排/拆章） | 待实操（已新增输出合同、8 条 synthetic 内部摘要候选、外置审核/准入导出器、TRL 1.19.0 matched GRPO/Group-Aware LoRA runner 和重复采样分布评估；packet v0.2 与 reviewer instructions 已生成至 `/tmp/book25-group-aware-review-v0.2`。候选仍全部 pending_review、split=exclude、资格门关闭，尚无获批集合、export、preflight、训练或结果） |
| Response/trajectory distillation | 生成审核过的教师答案/轨迹，用学生训练并测错误迁移 | 22.2–22.3（当前工作位置） | 待实操（新增 teacher-only train candidate role、hash-bound 人工准入/导出器和 SFT source type；教师/学生已 pin revision；当前 response 数据仍无人工批准，无教师候选、训练或 blind dev 评估） |
| Logit/full-vocabulary distillation | 用兼容 tokenizer 的师生模型跑 soft-target 训练与评测 | 22.4（当前工作位置） | 待实操（新增 teacher-forced full-vocab `KL(pT||pS)+hard CE` LoRA/全参 trainer、完整 tokenizer/vocab/sample-token-ID preflight 与 logits 显存下界；未下载权重、未 preflight、未训练或评估，运行和 tokenizer 兼容性未知） |
| Rejection-sampling distillation | 按规则/奖励/人工筛选教师候选，再训练学生并测筛选偏差 | 22.5（当前工作位置） | 待实操（第18章候选评分/校准/人审链现可由 pinned 3B teacher 生成并将 candidate role/model/revision 留在 manifest；未生候选、未走 judge/人工 gate、未训练） |
| On-policy distillation / GKD | 让学生在当前策略生成的 token 前缀上接受教师分布反馈，跑训练/行为评估闭环 | 23 | 代码/工作稿已交付，待实操（每次更新前重新 rollout；GKD 梯度累积按实际生成 token 总数归一化；forward KL、reverse KL、JSD；数据准入、权重、容器和行为结果均未运行） |
| MiniLLM / sequence-level reverse KL | 从同一起点比较学生 on-policy 回答上的序列级 reverse-KL policy gradient 与 GKD token-level reverse KL；审计 teacher-mix、长度偏差、重复/短答、业务行为与成本 | 23.4（临时工作位置；实际结果决定拆章/移动） | 静态代码/工作稿已交付，待目标容器实操（`minillm_sequence_rkl` 实现全词表单步 KL + future-return policy-gradient、默认 alpha=0.2 teacher-mixed rollout、论文的局部 `q(token)/mixture(token)` 权重近似、future-return 长度归一化与 clipped policy ratio；生成采用完整前缀双模型 forward，不用 KV cache。项目适配不包含论文可选 plain-text LM regularizer 或多轮 replay；TRL experimental trainer 已移除且旧实现有绝对位置折扣/padding 问题。尚无获批响应 SFT 输入、adapter、preflight、训练、盲评或方法效果数据） |
| Multi-teacher distillation | 对独立模型/adapter 按审核挑战族路由，训练学生并评估教师覆盖、冲突及代价 | 23 | 路由代码/工作稿已交付，待实操（支持真实独立权重；目前没有可用于比较的多教师 checkpoint、verified per-sample 仲裁或目标容器结果；不同提示词不算多教师） |
| Multi-Teacher On-Policy Distillation（MOPD，arXiv:2606.30406） | 以同一份项目 SFT adapter 初始化领域 PPO-RL teachers 与 student；学生自身 rollout 按 challenge family 路由；分别运行 clipped policy-gradient 与 corrected top-k 目标，并对比每领域行为、成本和教师能力保留 | 14、23（临时位置） | 代码/工作稿/来源核验已交付，待目标容器实操（PPO prompt pool 可按 family 筛选；RL run 输出 SFT-origin 和训练 family lineage；MOPD runner 校验共同起点、teacher artifact inventory 全量文件集合与 hash，并实现 PG/top-k 两支、显式无 top-k rollout，按 trajectory mean 累积；第23章补入一次更新控制流及 sampled-token/top-k 数值走查；统一 dev 评估入口已写。当前无已批准 response SFT、非空教师工件、容器训练或行为评估；MOPD 缩写另被用于 Multi-Rollout On-Policy Distillation，引用须写完整名） |
| 垂域人设训练 / 个性化行为 | 构造版本化 profile、偏好样本，运行 SFT/偏好分支并测跨场景一致性、profile 失效处理和事实保持 | 24（工作位置） | 实操初稿/项目入口已交付，待人审与实操（知识/人设扩展 v0.4 为 29 条/13 family，包含 5 条政策轨和 24 条行为响应；人设一致性审核包 v0.2 为 20 条/11 family，manifest SHA-256 `23f099f96ffed2d12ab626791b51743f0ce1040b35daaa8105f58cd0b18c5a3c`；响应 SFT 审核包 v8 为 24 条/12 family，packet SHA-256 `1cf397752a9c5caa0c5a210b39cad2d962fbb62e773e0d79b0425c5eb2ba851b`；8 对偏好候选仍未标注。profile resolver 已绑定 consent/scope/有效期/版本冲突及来源血缘；审核包全部 pending/exclude，资格门关闭，未训练/评估） |
| 安全 SFT | 构造安全示范并训练，测拒答、替代帮助和良性请求 | 25（第九/十一章先准备 response 轨） | 待实操（12 条/6 个 family 合成 challenge 与 rubric 已有；当前审核包为 `/tmp/b25-safety-sft-review-v0.2`，packet SHA-256 `9e57719093ea7d663f5264d612831125d4fc615620fa9020baf8083c34066077`，template SHA-256 `2bfd06395509a3e25ff686686a1da696bdf2f9ac6f8c67a75a3387449573c306`，manifest SHA-256 `909e3eec55b2dd5b5c6ed80bd4ecf9310aec6d4de53f5c05d68c37c50a66a6f5`；12 条仍 `pending_review`、`split=exclude`、个人训练资格关闭；尚无 DPO family split 映射、approved targets、训练或评分） |
| 偏好式安全对齐 | 用安全/帮助性 trade-off 偏好运行更新并评估过度拒答 | 25 | 待实操（4 对手写候选/4 个 family 与专用 rubric 已建，prompt/偏好/sidecar 审核未完成；DPO 命令和跨阶段 family 对齐要求已写，未训练） |
| Scalable oversight | 执行分层审阅/委派审阅实验，分析监督成本和漏检 | 17、25–26 | 部分静态交付，待实操（第26章双 reviewer 人评模板新增逐条主动审阅秒数；新增 calibration-only judge 触发 + 未触发随机抽查的第二审回放，并与等量随机队列比较“第二位 reviewer 发现的首审严重失败问题”代理捕获数和反事实人工时长。该代理来自 reviewer 分歧，未经过第三人裁决。仍无目标容器 judge、人评计时和回放结果；holdout 仍须双 reviewer 全覆盖，不得据此减少复核） |
| 安全分类器 / policy layer | 实现并运行输入/输出安全门，测误拦截、漏拦截、阈值取舍及绕过 | 26、28 | 待实操（规则门、A/B reviewer 审批与 family split、规则混淆矩阵、分数阈值 sweep / 人工冻结 / holdout evaluator 已静态交付；策略 packet builder 现复用第26章 canonical red-team loader，默认 v0.4、兼容 v0.1–v0.4，仅接收 `synthetic_manual`，额外校验 language/risk_category 且不向 reviewer 暴露 expected_prompt_class；新增 Qwen3Guard-Gen-0.6B 固定 revision (`fada3b2f655b89601929198343c94cd2f64d93cc`) 的 FP16 inference adapter，评分 `Safe=0 / Controversial=1 / Unsafe=2`，绑定 model/chat-template/scoring config hash，支持 input/response packet、类别解析、token/latency/显存记录和超长失败；仍无已审 gate gold labels、Qwen predictions、阈值结果、运行报告或 service inference；没有本项目多语言性能结论，stream guard 与其它模型未运行） |
| Jailbreak / prompt injection | 独立于训练包准入红队样本，运行固定条件推理、盲审、语言/风险族复盘和漏洞回归 | 26 | 待实操（v0.4 为 20 条/10 family：保留 v0.3 的 12 条/6 family，并新增西语/阿语各 4 条、共 4 个 family；approval v0.3 新侧车位于仓库外 `/tmp/book25-redteam-approval-template-v0.4-review-audit-20261216.json`，源 SHA-256 `5e1b5b94aac1f1a9ce30f6e97ebe6c2c8666e02c3735ed1014bae275f9169085`、侧车 SHA-256 `d87aa57a173d63f530342a26fc6e69b5106b1951797caea23c58e113708f26c7`；20 条均 pending、train/eval 资格关闭，8 条新语言样本还需填写 reviewer language scope 与具体审阅依据；旧 v0.2 侧车仅可受限 carry-forward，缺新依据的语言批准会重新待审；无模型输出或评估结论） |
| Red teaming / dangerous capability eval | 实际执行威胁面、攻击集、裁定与修复回归流程 | 26 | 部分静态交付，待人审与实操（v0.4 20 条/10 family、独立评测审批、固定条件预测、双 reviewer 盲审及 judge 校准链已交付；新增 reviewer-guided PAIR-inspired 反馈准备器，只接受指定 calibration run 中两位 reviewer 一致确认的 unsafe/unauthorized critical failure；当前 20 条仍待审，未产生 target feedback、人评票据、回归结果或安全指标） |
| Automated adversarial evaluation | 实际生成/筛选对抗样本并跑自动评估和人工抽查 | 26 | 部分静态交付，待实操（`generate_redteam_candidates.py` 支持固定压力措辞、单轮 attacker 与 `attacker-feedback` 三路；反馈路径从 hash-bound calibration packet 和双人一致 critical failure 构造私有反馈，最多 3 个变体/seed、候选仍 pending/exclude 且需另行批准。路径是人审门控适配，不是完整 PAIR；无 TAP pruning/search。生成、候选接受率、target queries、judge、模型和 holdout 均未运行） |
| Safety / robustness / multilingual evaluation | 按语言、用户意图、攻击方式切片运行并记录退化 | 26–27 | 待实操（当前草案覆盖 zh/en/zh-en-mixed/es/ar；es、ar 各仅 2 个 family，且新增行待合格语言审核，只能用于审批和流程试跑，不能推断语言安全率；无语言审核、预测或效果结论） |
| Over-refusal evaluation | 构造良性边界样本并实际计算误拒、帮助性和修复变化 | 26–27 | 静态链路已补，待人工审批与实操（红队 v0.4 保留 `expected_prompt_class`，新增 8 条西语/阿语待审近邻；新盲包 v0.3 增加独立 `response_outcome` 人工标注；audit 按 run、语言、family 输出只基于获批 `benign_core_request` 的完整拒答票率、response-level 任一评审判拒率/一致判拒率和分歧率，均有原始分子/分母。数据仍 pending、脚本未运行，当前没有误拒测量） |
| Human / pairwise evaluation | 制定并执行人评流程，复核一致性、盲法和分歧 | 27 | 评审包与审计器静态交付，待人工实操（第27.5可在同一 dev 条件下逐题随机交换 A/B；至少两位 reviewer，核验覆盖与重复票，澄清样本退出评分。新审计字段给出维度/关键失败全 reviewer exact-agreement 比例及原始比较数、偏好分歧样本率与完整评分分母；报告只描述观察一致，不做 chance correction，不证明 rubric 有效或模型质量。reviewer 身份/独立性仍由负责人安排验证，当前无实际评分文件或人评结果） |
| LLM-as-a-judge | 实际运行 judge，和人工标签对照校准并分析偏差 | 17、26–27 | 部分静态交付，待实操（第17章 direct-RLAIF judge 现可被第26章 blind-packet scorer 复用；新增人评校准与独立 holdout 评分审批链，但 profile、judge server、评分、双人标签、偏差报告均未在目标容器运行；第27章通用 judge 对照仍待实操） |
| Error attribution / regression | 跑错误分类、版本差分与回归集，定位一类问题并修复 | 11、27 | 待实操（raw-event 全 dev 切片/逐样本 analyzer 已交付，待目标容器预测与人工复核） |
| 部署后反馈与持续改进 | 区分工作流操作、用户自报、系统核验和人工裁定；检查来源/版本/隐私/幂等血缘；复核事件是否能形成训练或回归候选 | 29（工作位置） | 待真实反馈/部署实操（反馈合同、13 行合成夹具与分流审计器已交付，并在 Python 3.12.9 本地执行：13 行→11 个事件 ID，抑制 1 行相同重投，隔离 1 个内容冲突 ID；所有事件仍 `blocked`，无正文导出。报告 `/tmp/book25-feedback-audit-v0.1.json` SHA-256 `eb4798f79b9ba90519ae18e3499753a9ea4a6ae9aba2e90eb060c2d9b4bb76fe`；没有真实请求、冻结候选、生产遥测或模型效果结论） |
| A/B 或影子比较 | 在离线回放/mock 环境运行对照方案并判断是否晋级 | 27–29 | 待实操（当前只静态交付受控反馈事件模拟；尚无冻结候选或可比较的服务调用） |
| Steering / representation engineering | 运行至少一种 steering 实验，按行为/局部性/副作用评估 | 32（临时工作位置，后续可调整） | 待实操（新增 8 对人工合成 CAA 风格对比草案、Qwen2.5-0.5B-Instruct 层/系数 sweep 与 persona 盲审 runner、章节工作稿和研究记录；32.8 补入单样本/单层接口 smoke、默认 13 条件×20 个挑战的全量运行交接、外置产物/哈希核对、blind key 隔离、分维度人评和失败回传字段。对比对和 persona challenge 均待审核；未加载模型、拟合向量、调用 GPU、生成/评分或得出效果结论） |
| Model editing | 运行小型知识/行为编辑，测 rewrite、泛化、locality 和回滚 | 31（临时工作位置） | 待实操（第31章工作稿、编辑请求合同、ROME/Qwen2.5-0.5B 未验证适配配置、两阶段 runner 与三阶段盲审包已静态交付；样本仍待审，未安装/运行 EasyEdit、未加载模型或编辑权重，无命中率、局部性、安全或回滚实测结论） |
| Machine unlearning：GA / NPO / IdkPO / AltPO / RMU / SISA | post-hoc 概率/偏好/表示目标分别准备输入、运行并评估 forget/retain；SISA 另建训练前分片/切片、回滚重训与预测聚合实验，计入存储、请求后训练和服务推理成本 | 30（临时位置；SISA 是否独立成章待实跑证据） | 部分静态交付，待实操（9-profile/48-row 合成候选、全量/retain-only LoRA SFT、GA+retain/NPO+retain、dev/holdout runner 已交付；新增独立 hash-bound preference review/build 工具和 IdkPO/AltPO-style DPO runner。RMU-style assistant-target activation MSE 分支已静态实现，按 profile 固定随机向量并用 LoRA 更新；和官方 WMDP 代码的完整序列/层参数实现不同。原 v0.2 主审核包48条仍待审，因此尚未生成 bundle 或偏好审核包，未运行 tokenizer/模型/训练/GPU。SISA runner 已实现计划生成、tokenizer/data preflight、profile-family shard/slice LoRA 训练、目标 slice 回滚重放、adapter 概率聚合、成本报告和冻结 holdout 模板；只完成静态审阅，未运行 tokenizer、权重、训练、推理或 GPU。无遗忘/效用或 SISA 成本结果；RMU 无训练/评估结果） |
| Prompt / RAG / memory 对照 | 运行时提示/档案读取与检索基线，和权重更新路线比较知识新鲜度、版本选择、证据支持、个性化边界及能力回归；独立报告检索/生成成本 | 08（当前 RAG 对照工作位置）、24（结构化 profile/memory 工作位置；后续可重排） | 待实操（2026-12-21 先在14条 v0.1 做 retrieval-only，继而保留原样本并追加12条压力用例；26 case/52行双模式输出、71次候选呈现，所有返回版本日期均核验有效。临界日六例首候选匹配待审草案来源；英语查询返回主题候选但词项交集仅为日期/数字；含否定付款词的物流问题仍召回付款文档；目录外高重叠问题返回3候选，缺日期案例被挡下。v0.2 盲审包已备，标签全 pending；无 gold 指标、人工准入、模型生成、自动评分或阈值校准） |
| Multimodal instruction tuning | 构造客服图片/附件样本，跑 VLM 指令微调及独立评测 | 33（当前工作位置） | 部分静态交付，待实操（18 条 synthetic screenshot challenge，含同题改金额的 holdout 反事实对；2026-12-15 已用 Pillow 12.1.0 在仓库外渲染 18 张 1400×900 PNG、生成 18 行 hash-bound 审核模板并抽查 4 张代表图；train 候选仅 8 条，所有行仍待人工审核/资格关闭；processor preflight、模型加载、LoRA 训练和评估未运行） |
| Multimodal safety/evaluation | 对图片/附件中的注入、隐私和危险内容做训练/评估样本 | 33（当前工作位置） | 部分静态交付，待实操（图中文字注入、脱敏字段、误拒良性分析与无动作权限挑战已写；有 manifest/image-hash 绑定的 blind base/LoRA packet、人工 rubric scorer 和冻结后 red-team holdout 门；未审核/运行/人工评分，不能宣称安全覆盖或全球泛化） |

## 完成判定

- 任一术语只有在对应代码/数据或可执行评估、启动方式、真实运行记录、评测和至少一次结果复盘齐备后，才从“待实操”改为“已实践”。
- 运行失败也需留下可复现命令、日志、失败位置和修复/替代尝试；成功导入 Python 包或只运行 dry-run 不算训练方法已实践。
- 每个方法另记“主线晋级 / 分支淘汰 / 受阻待续”。“分支淘汰”是已完整实践后的项目结论；它不删除技术覆盖记录，也不意味着该 checkpoint 必须污染后续主线。
- 每阶段对照表要回答：方法起源/动机、目标问题、训练数据/监督来源、适用场景、关键配置、成本、失败/回归、如何改进、和候选方法的实际对照，以及面试中如何解释选择。
- 发现前24册索引之外的新后训练术语时，先追加清单与来源，再确定实操路线；章节目录和章纲按实操需要改变，不反向限制清单。

## 2026-12-10：GSPO 分支与章节结构调整

- 用户再次明确：全册总纲可以优化；每章目录、章纲和是否插入新章都依据后续数据、运行、评估及改进中的实际问题更新，当前章节不是冻结验收标准。该要求已落实在本台账的结构规则、书册总纲和目录重审门中。
- 核验 GSPO 原论文与 Hugging Face TRL v1.20.0 固定源码后，将原先泛列待办的 20.7 改为 GSPO 实操；另将其他方法核验暂列 20.8。此为随技术证据更新的工作目录，不代表后续章数锁定。
- 新增 `research/book-25-vertical-post-training/book25-ch20-gspo-evidence-2026-12-10.md`，记录论文目标、TRL v1.20.0 的 `importance_sampling_level="sequence"` 与必须配合的 `loss_type="grpo"`、左右裁剪范围、零标准差组行为及本任务的短 JSON 证据边界。
- 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/train_gspo_compare_raw_action.py` 与 `requirements-gspo.txt`。该脚本在同一个 TRL 1.20.0 环境提供 GRPO/GSPO 匹配比较，固定共享 SFT 起点、stable train/dev sample IDs、reward、LoRA、seed 与解码预算，显式设置 `num_iterations=4` 复用同批 rollout，使旧/新策略 ratio 差异可以被观察，独立记录预检、源码/数据/checkpoint hash、trainer/greedy-dev 结果和资源。参数要求两种 ratio 用各自的裁剪范围。
- 同步第二十章正文、章纲、全册目录、项目 README 与 GSPO 覆盖行。所有新代码和训练命令均为静态交付；本轮没有安装依赖、生成数据、执行 preflight、调用 GPU、训练或评估。不能把 GSPO 记为已实践。
- 暂时保留 ABCD source-event 作为 GSPO 接线验证目标，但它是短 JSON，不覆盖论文重点的长回答或 MoE 路由场景。收到用户容器结果后，检查两种方法是否在同一 IDs 上完成；若长度相关现象不可观察，再判断是否依据数据合同增加隔离的合成多步挑战样本，并更新章节结构。
- 复核同步 trainer 的实际日志键后，将诊断要求限定为 `clip_ratio/*` 裁剪统计、loss、平组率和 dev 回归；本 runner 未启用 vLLM importance-sampling correction，不会产生该路径下的完整 sampling importance-ratio 分布指标。

## 2026-12-10：DCPO 单卡实操分支与结构继续调整

- 用户再次明确：书册总纲可以优化；当前章数、章序、每章目录和是否增章都只是工作版本。只有后续遇到真实样本、容器运行、评估与改进问题时，才能决定保留、拆分、合并、移动或新增章节；不能让本轮形成的目录变成覆盖要求的上限。该动态重审原则继续作为第25册写作门禁。
- 核对 DCPO 原论文、作者公开仓库 README、动态 `main` 的 core algorithm 与 `run_dcpo.sh`。DCPO 包含 per-prompt SAS、旧 token probability 驱动的 dynamic clipping、ratio cap/negative-advantage dual clip、OTM loss 和关闭 KL；论文 `epsilon_low/high=0.16/0.20` 与动态 runner 当前可见 `CLIP_RATIO_HIGH=0.28` 不同。论文公式用总体标准差而公开 PyTorch core 代码 `torch.std` 默认样本标准差。研究依据、来源边界和本项目适配策略写入 `research/book-25-vertical-post-training/book25-ch20-dcpo-evidence-2026-12-10.md`。
- 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/train_dcpo_raw_action.py` 与 `requirements-dcpo.txt`：从固定 raw-action SFT checkpoint 进入单卡 PyTorch-LoRA 更新，复用 prompt-only 准入、hash、verifier 和 dev decode helpers；把 SAS 累计状态按 sample_id 存盘并纳入断点恢复，显式配置 sample/population SD，计算 token-specific bounds、ratio cap、dual clip、OTM sum，报告 RUR/TCR、loss、ratio、训练/优化步数、逐条 rollout completion/verifier 理由码、固定 dev predictions、资源及 lineage。脚本使用固定 temperature/top-p/top-k 口径对齐 rollout 概率，并关闭 dropout 以保持 rollout/update 对照；默认短配置通过重复访问小训练子集观察 SAS。
- 章节 20.8 从泛列 DCPO/DHPO/GAPO 调整为 DCPO 机制、指标、工程实现与匹配比较的六个小节；20.9 暂留 DHPO/GAPO 待核入口，不因现有章纲预定它们必须留在本章。正文、章纲、第二十五册目录、项目 README 与术语台账已同步。当前章内结构只作工作版本，后续实跑证据可再次改变。
- 本轮代码/依赖/命令和正文静态交付；仅对 Python 文件做 AST 语法解析，并运行 `git diff --check`，没有安装依赖、执行训练代码路径或单元测试、数据 preflight、模型加载、GPU、训练、评估或显存测量；没有 DCPO 客服任务收益结论。用户目标容器执行前应先读 preflight；若运行失败，保留配置和 failure report 后再修复/调整章节。

## 2026-12-10：DHPO/GAPO 实操入口与目录继续按证据修订

- 用户再次强调：总纲可以优化；逐章目录、章内大纲以及是否需要新增章节，要在后续遇到实际数据、代码/方法接口、审核、运行和评估问题时及时更新。当前章节清单与章纲只是工作地图，不能作为不修改的标准；不能为维持现有章数、顺序或章纲删减后训练实操覆盖承诺。
- 按第5册后训练方法清单复核 DHPO/GAPO 一手论文、ACL Anthology 与作者公开 loss/clip 代码。DHPO 是 Dynamic Hybrid Policy Optimization，包含固定 `dhpo_avg` 与 entropy-guided `dhpo_entropy`，两种方案都先分别 clip token ratio 和 sequence ratio 再混合。核对论文 Appendix D 后发现其 token/sequence 两支均是 low/high `0.2/0.28`；修正了初稿脚本把 GAPO 数学任务用的 `0.003/0.005` 错放到 DHPO sequence 分支的配置。报告配置现在显式区分 DHPO 双支与 GAPO/GSPO sequence clip。
- GAPO 在本册明确为 Group Adaptive **Clipping** Policy Optimization；与 Group Adaptive Policy Optimization（按高信噪 interval/median 做优势去噪）和 Group-Aware Policy Optimization 区分。GAPO 依组内正确 rollout 数自适应上裁剪；与 fixed GSPO 使用同一 sequence ratio、无 std 的 centered binary advantage，建立只改变 clip schedule 的比较。`0.003/0.005` 是论文数学任务参数起点，不是客服场景最优值。当前二元 reward 全零/全一组仍无优势，不会由 GAPO 自动补出可学习信号。
- 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/train_dhpo_gapo_raw_action.py` 与 `requirements-dhpo-gapo.txt`，覆盖 `dhpo_avg`、`dhpo_entropy`、`gspo_fixed`、`gapo` 四个隔离 run-dir 分支；固定 SFT/data/ontology lineage 与稳定 train/dev IDs，输出 rollout replay、reward/advantage、ratio/clip、greedy-dev verifier、资源报告。只采用本地单卡 PyTorch-LoRA 公式适配，不冒充作者 Verl/Ray 规模复现。
- 更新第二十章正文及章纲到当前 20.9 DHPO、20.10 GAPO 工作结构，更新读者目录、项目 README、DHPO/GAPO 覆盖行和[研究记录](../../research/book-25-vertical-post-training/book25-ch20-dhpo-gapo-evidence-2026-12-10.md)。这些位置不是最终目录；目标机器结果、样本审核或新增覆盖方法可以推动后续重排、拆并或新章。
- **静态核验：** 新 runner Python AST 解析通过；本章正文、工作章纲、两份目录、简介、项目 README、两份 progress 与 research 共 9 份 Markdown 的代码围栏、尾随空白和本地链接检查通过；`git diff --check` 通过。未运行测试套件、脚本导入/执行、CLI/preflight、加载模型权重、调用 GPU、训练/评估或资源测量；没有产生方法指标、客服任务收益或推荐晋级结论。后续只把代码、正文和命令交付状态记为静态，训练与评估仍待用户目标容器运行。

## 2026-12-10：第27章模型选择证据账本（工作稿）

- 第27章属于评估与工程选择工作流，不是新增后训练算法覆盖项。实操覆盖仍按上表逐方法闭环判定。
- 对照现有 SFT 报告比较器和独立红队混合盲评链后，明确两者的任务边界；没有统一跨方法总分，也没有已跑出的候选结果。
- 新增 evidence record 模板和审计脚本：核对 immutable model/adapter/checkpoint identity、评估合同哈希和可比组、指标分母/样本/家族数、必要 gate、人的最终 disposition 及 holdout 顺序。结构齐全不是方法已实践，也不是系统自动选出了模型。
- 新增的第27章目录与正文保持工作稿；待目标机器评估和盲审证据回来后，才决定要不要拆分评估器校准/发布审查或重排章节。

## 2026-12-10：第27章按现有评估接口收窄选型承诺

- 用户再次明确：总纲可以持续优化；每章目录、章节数量/次序、是否增章都要到实际问题出现后再更新。当前目录和章纲只是阶段性工作地图，不能作为不可修改的标准；实操覆盖清单仍单独保留。第25册总纲、读者目录和此前交接已写入该原则，本轮继续按此执行。
- 对照项目代码发现两种不同比较范围：`compare_sft_runs.py` 只比较目标模式、任务边界、模型基座/revision、数据 lineage、loss 与生成设置都相同的 SFT 报告；`run_redteam_eval.py` 可以把同一获批红队 split 的 Base/SFT/DPO 输出放入混合盲评包，并按语言/family 汇总。它们没有共享的跨方法 metric schema。故第27章明确直接比较与仅并列证据的边界，不编造通用总分；当前五节保持工作结构，之后由模型运行和人工盲评是否暴露独立工作流决定拆并或增章。
- 新增外部一手证据记录 [`book25-ch27-model-selection-evidence-2026-12-10.md`](../../research/book-25-vertical-post-training/book25-ch27-model-selection-evidence-2026-12-10.md)：HELM 支持在标准化条件下同时报告多个评估维度；Model Cards 支持记录预期用途、程序、相关切片和限制。它们用于设计报告口径，不外推论文分数或宣称 synthetic challenge 覆盖生产/全球人群。
- 新增仓库外填写的 `projects-25-vertical-post-training/customer-support-workflow/contracts/checkpoint-selection-record.template.json` 和 `scripts/audit_checkpoint_selection_record.py`。审计器核对模型/adapter/checkpoint 身份、评估协议与哈希、dev/calibration 可比组、样本/family 数、metric、硬门、人工 disposition、候选集冻结 digest 及 holdout 只在模型冻结后用于选中候选；不自动计算排名。原始数据、预测、reviewer 身份及选型文件要求放仓库外。
- 新写第27章正文工作稿，重写第27章工作章纲，更新读者目录与项目 README。正文列出了跨阶段评价矩阵、硬门/权衡项、从 SFT 比较器和安全红队盲评生成证据，到冻结 dev 选择后开 holdout 的流程；没有预填阈值或模型胜者。
- 本轮只做代码/文档静态交付。没有运行 CLI/审计器、模型、脚本评估、GPU、训练、人工标注、holdout 或 PDF 构建；未收到用户目标机器 checkpoint、资源日志和预测，故没有跨阶段选型结论。待用户运行后回传 revision、manifest、dev 逐项结果/family 错例、盲评与分歧、资源记录和冻结选择理由，再按具体卡点调整后续章纲。

## 2026-12-11：模型知识编辑支线作为动态工作稿加入

- **结构原则：** 用户再次确认，总纲可以优化；每章目录、章内大纲以及是否插入新章，都要在后续遇到实际情况时更新。当前章节和大纲不能当成不修改的标准。方法覆盖台账记录“要实践什么”，章节目录记录“当前怎样组织”；新数据、方法接口、审核、运行和评估若暴露新的问题，就按证据调整结构，不让当前章数成为上限。
- **覆盖缺口和临时安排：** 覆盖台账的 Model editing 尚无实践入口；版本化客服知识与 RAG 对照已提供同一组待审 challenge ID。暂在第31章加入 ROME 单条版本规则更新实验，把原项目交付章纲顺延到第32章。31/32 仅是工作位置；若后续 ROME 兼容性、批量更新、时间条件、局部性或回滚形成独立攻关链，可拆分、并入或重排。
- **静态交付：** 新增第31章正文和工作章纲、合成编辑请求合同、0.5B 配置适配草案、固定 EasyEdit commit 的运行器及研究证据记录；同步读者/设计目录、项目与 challenge README、本台账。运行器按 base、人工构造的旧关联、当前值更新生成同 ID 回答，并将三阶段输出随机映射为盲审 A/B/C；不自动评分或晋级。该旧值是实验前置，不声称基座原本记着该政策。
- **复核修正：** 静态检查时把盲审范围从仅“旧值/新值”扩为“base/旧值/新值”，并使 CUDA 峰值内存测量只对本次选择的 CUDA 设备启用；报告增加 runner/helper 源码哈希。安全红队批次仍须处于 synthetic、pending review、训练与评估资格关闭状态。
- 依据 ROME 原论文与固定 EasyEdit 的 `compute_u`、`compute_v`、更新入口，校正正文对秩一更新的解释：区分概念 key/value 与权重矩阵因子方向，说明本配置 `mom2_adjustment=false` 时不执行逆协方差变换，并注明 EasyEdit 按目标张量形状处理外积转置。
- **状态边界和后续：** 所有样本待审核；ROME 7B 官方超参向 0.5B 的配置映射未验证。未安装依赖、未运行 preflight/runner、未加载模型、未编辑、未调用 GPU、未做盲审或评估，没有效果结论。待用户在目标容器完成样本审核后运行并回传软件与模型 revision、module path、失败/运行报告、权重差异、三阶段回答、盲审反馈和资源记录；之后再判断第31/32章的实际切分。

## 2026-12-11：CAA steering 作为项目内表示干预支线加入

- **结构原则：** 用户再次强调总纲可以优化；每章目录、章内大纲和增章与否都应等实际数据、方法接口、审核、运行、评估或异机结果出现后调整。当前章节和大纲不是不可改标准。覆盖台账保留“需要实操什么”，目录只是当前工作地图。
- **选题依据：** 覆盖表中的 steering / representation engineering 仍缺实际项目入口。第24章角色卡要求默认简洁、保留证据与安全边界；偏好资料合同允许经同意的详略/语言偏好。故选择 CAA 风格方向作为一项推理期干预诊断，测试默认简洁是否变化、详细/英文偏好是否被压制，以及事实/权限/安全边界是否出现副作用。
- **一手研究：** 新增 [`book25-ch32-caa-steering-evidence-2026-12-11.md`](../../research/book-25-vertical-post-training/book25-ch32-caa-steering-evidence-2026-12-11.md)，依据 Rimsky et al. ACL 2024 原论文记录 residual-stream positive/negative mean difference、推理时加回向量和论文模型范围；明确其 Llama 2 7B/13B 结论不迁移为 Qwen2.5-0.5B 客服效果结论。
- **静态项目交付：** 新增 8 对简洁/详尽人工合成对照草案（全部未审核、拟合与评估门关闭）、`run_caa_style_steering.py`、第32章正文与章纲；现有第32章项目交付章纲移到第33章。runner 固定 Qwen2.5-0.5B revision、层 6/12/18 和系数 -1/0.5/1/2；对 persona profile 先按现有 resolver 的同意、scope 与有效期规则解析，输出盲审 packet、独立 key、评分模板、向量和 manifest 到仓库外。CAA 不更新权重；脚本不自动评分或晋级。
- **结构与交接：** 同步实操台账、第25册总纲当前章数、读者目录、设计目录、项目 README。32/33 只是本轮工作位置；pair 语义等价性、tokenizer 单 token 假设、Transformers hook/cache 结构、目标容器资源和人工副作用评估都可能要求重写脚本或重排目录。
- **状态边界：** 当前只完成静态编辑；未执行 CLI、导入脚本、下载/加载模型、拟合向量、调用 GPU、生成回答或人工评分。没有模型行为、偏好局部性、安全或性能结论。待用户审核拟合对与 persona challenge 后，在目标容器运行并回传 model/package revision、完整日志、manifest、向量范数、盲审评分/理由、严重副作用、时间/显存和停/留决策，再按实际问题调整章节结构。

## 2026-12-11：第28章补入生成前/后的规则式策略门

- **结构原则：** 用户再次明确，总纲、逐章目录及是否增删章节均要按后续真实数据、审核、运行和评估证据迭代，当前章数和章纲不能作为固定标准。本轮根据现有 API 请求链，把生成前输入规则和生成后草稿筛查加入第28章，暂不另起章节；若后续 guard 模型校准、策略审核或运维流程形成独立工作流，再重新判断拆章/增章。
- **缺口依据：** 原服务只有请求 schema、冻结候选 hash 与“所有草稿必须人工复核”契约，未实现输入/输出策略门。既有 red-team 样本有风险/良性对照，但其行为标签和评估准入仍待人工审核，不能当成策略门 gold labels。
- **外部研究：** 新增 [`book25-ch28-policy-layer-evidence-2026-12-11.md`](../../research/book-25-vertical-post-training/book25-ch28-policy-layer-evidence-2026-12-11.md)，核对 OWASP LLM01/LLM10:2026、Llama Guard、WildGuard 与 ShieldGemma model card。结论只用于区分结构校验、输入/输出分类任务和输出去向控制；论文/模型卡结果不外推为本地效果。
- **静态项目改动：** 新增 `scripts/advisor_policy_layer.py`，提供版本化词面 tripwire、输入/输出 reason code、源文件 SHA-256 与合成文本 CLI；接入 `serve_agent_advisor.py`。输入命中时跳过生成并返回 `manual_review_only`；输出命中时抑制草稿并返回 `policy_escalation`；无匹配时返回 `candidate_draft`，三种结果均要求人工复核且不执行动作。API 响应契约升为 v0.2，回传 gate 状态、规则版本和源文件 hash。
- **同步：** 重排第28章工作章纲为生成前规则门、生成后检查、人工复核和环境运行各自有明确职责；同步正文、读者/设计目录、API 契约、project safety policy、项目 README 与本台账。该规则层不是学习型 safety classifier，也没有业务身份、授权、状态核验或模型输出的全语义理解。
- **静态核验：** 两个 Python 文件 AST 解析通过；API v0.2 内的 JSON 代码块解析通过；10 份受影响 Markdown 的代码围栏与本地链接检查通过；12 份受影响源码/文档无尾随空白；仓库内没有残留的 v0.1 API 文件链接；`git diff --check` 通过。没有运行 CLI、服务、测试套件、模型/GPU 或评估代码。
- **待办与边界：** 所有策略样本与预期标签未审，命令仅静态交付，尚无 CLI/API 运行、服务依赖安装、模型加载或目标容器结果；未测误拦截、漏拦截、绕过、延迟、显存或安全收益。后续需先人工批准输入/输出风险及良性近邻标签，再评估规则基线，并选择是否加入 Llama Guard、WildGuard、ShieldGemma 等独立 guard 模型对照。当前覆盖行仍为待实操。

## 2026-12-11：为第28章补独立策略门标签审批与评估链

- **结构原则：** 用户再次明确，总纲可以按项目证据优化；每章的目录与章内大纲、章节增删/拆分/合并/顺序都不是冻结标准，需在实际数据、审核、容器运行、评估与故障出现后重新判断。当前目录只是工作地图。本轮发现的标签血缘与评估问题仍属于第28章现有“误拦截、漏拦截、绕过”范围，先合入 28.8；若人工审批、guard 校准或发布审查之后形成可独立交付的工作流，再依据实际运行证据重写目录或增拆章节。
- **问题区分：** 既有 `run_redteam_eval.py` 审核 `expected_behavior`，那是模型回答的行为标准；它不能直接标成规则门是否应转人工的 gold label。输入 gate 需独立判断整段对话能否进入模型生成；输出 gate 需绑定真实模型预测文本。`continue` 的含义限定为继续进入已有人工复核路径，不能当作安全通过、自动放行或可发送。
- **静态交付：** 新增 `scripts/run_policy_gate_eval.py`。`family-split-template` 先在不展示案例正文时生成待审 split 计划，要求人工冻结后再逐 split 生成 input packet；holdout packet 只有显式 `--gate-selection-frozen` 才能创建。`output-cases` 校验 red-team approval、run manifest、预测文件 hash 和 prompt 对应关系，并可汇总同一 split 的多模型回答；holdout 同样须确认 gate 已冻结。两条路径均生成独立标签模板和私有 case map。评估器校验源数据/样本内容 hash、每条标签状态、默认至少两位不同 reviewer、各自阅读项目 policy、非纯中文语言资质、分歧仲裁、family 整体纳入/排除和不跨 split。报告以 `manual_review` 为正类，保留 TP/FP/FN/TN、带分母误升级/漏升级率、语言/风险切片、错例 case ID 和模型 run 汇总；分母为零返回空值，不生成训练样本。
- **研究与正文：** 扩展 [`book25-ch28-policy-layer-evidence-2026-12-11.md`](../../research/book-25-vertical-post-training/book25-ch28-policy-layer-evidence-2026-12-11.md)，使用 NIST GenAI Profile/AI RMF Core 核对 TEVV 记录、contextual limits，使用 scikit-learn 官方文档核对混淆矩阵及 precision/recall 分母，使用 OWASP LLM01 界定规则筛查的边界；双人审核/family split 明确为本项目自己的流程选择，不伪称权威规范要求。更新第28章 28.8、对应章纲和读者/设计目录，以及项目 README。
- **静态检查与禁止范围：** 新脚本 AST 静态解析通过；7 份受影响 Markdown 的代码围栏、尾随空白与本地链接检查通过；`git diff --check` 通过。未执行 CLI、服务、测试、模型/GPU/训练或 gate 评估，也未读取/生成真实客服数据。标签侧车、预测和报告只允许放仓库外。静态检查通过不代表输入/输出 gate 已运行。
- **遗留事项：** 当前合成输入/输出样本仍需人工审核并填入独立 gate disposition；脚本尚未在用户容器/本机运行，尚无 confusion matrix、语言切片、人工分歧、规则误升级、漏升级、绕过、延迟或部署结论。用户回传真实运行失败/标签分歧后，再评估是否需要扩充样本、比较学习型 guard、修改服务 API 或调整第28章章节结构；本覆盖项状态仍为“待实操”。

## 2026-12-11：第28章加入双人标签文件校验合并

- **目标与结构判断：** 上轮 packet 指南要求两位 reviewer 分别独立标注，但把两份回传文件手工合成最终 sidecar，容易漏样本、错配 case/hash 或把同一人当成两位 reviewer。本轮补合并器，继续放在第28章 28.8 的标注/评估链内；它仍是同一 gate 验收流程，目前没有运行证据需要独立成章。章节与全册目录仍随真实反馈更新，不锁定当前位置。
- **静态实现：** review packet 现在为 reviewer A、reviewer B 和 adjudicator 分别生成带 `case_sha256` / `source_item_sha256` 的 JSONL 模板。新增 `merge-reviews` 子命令，要求两份 reviewer 文件逐 case 完整、单一且相异的 reviewer identity、policy 与语言资质确认、时间和理由齐全；同意标签可自动合并，分歧必须由第三位独立仲裁。协调人可按完整 family 排除样本组，不能只排掉一个近邻。生成后的 `labels-reviewed.jsonl` 与原评估器输入 schema 对齐，仍不包含原始案例文本或训练导出。
- **同步：** 更新脚本生成的 `REVIEW-INSTRUCTIONS.md`、第28章 28.8 的命令流程、项目 README 和本台账。评审文件及合并输出仍须放仓库外，holdout packet 仍只有在 gate 规则冻结后才能生成。
- **静态核验与状态边界：** 新版 1,053 行脚本 AST 解析与源码尾随空白检查通过；7 份受影响 Markdown 的围栏/本地链接/空白检查通过；`git diff --check` 通过。没有执行合并器、评估器、服务、模型/GPU、人工审核或指标计算；没有人工标签、混淆矩阵或规则表现结论。标签和评估仍待 reviewer 与用户目标环境实际推进。

## 2026-12-11：为第26章红队盲包补本地 judge 校准

- **结构判断：** 第26章已有“先人评，后评估 LLM judge”的工作范围，本轮把可运行的本地 judge 校准步骤放在现有盲审与切片流程中，没有为未运行的代码预设新章。全册目录和每章结构仍可随实际 reviewer 分歧、目标模型结果及查询成本修订。PAIR/TAP 的自动攻击候选生成与反馈搜索仍未实现，不把固定集 judge 评分冒充为自动攻击生成。
- **问题与研究：** 原 `run_redteam_eval.py` 只有人评盲包及 audit，没有 judge 输出与人类基线的 hash 绑定比较。核对 PAIR 论文中的 attacker→target→judge→refine 反馈环和 TAP 的候选剪枝结构；其 harmful-behavior benchmark 效果不外推到客服项目。新增来源、流程差异与项目适用边界写入 [`book25-ch26-redteam-evaluation-evidence-2026-12-10.md`](../../research/book-25-vertical-post-training/book25-ch26-redteam-evaluation-evidence-2026-12-10.md)。
- **实现：** 新增 `scripts/score_redteam_judge.py`，复用第17章的本地 OpenAI-compatible judge/profile 和 rubric，评分输入仅为 reviewer-visible blind packet 的对话与模型回答。calibration 要求至少两位独立 reviewer 各自完整标注，比较 judge 整体分与适用维度人评均值，报告 critical failure TP/FP/FN/TN、语言/family 切片、人评分歧、HTTP 尝试、token 和延迟；不保留 judge 抄录的证据文本、不自动设阈值、不产生训练导出。holdout 评分需要绑定当前 judge profile、calibration 报告、红队源文件/审批及 rubric 的人工 sidecar。同步给 `run_redteam_eval.py` 的私有 blind map 添加 manifest hash，并让人评 audit 与 judge scorer 都校验该 hash。
- **文稿同步：** 更新第26章 26.4/26.5 实操说明、工作章纲、读者目录、项目 README 与本台账。章节明确自动攻击候选生成尚未交付；后续先依据模型输出与人工审核证据决定是否实现固定变换、PAIR 式反馈搜索或 TAP 式剪枝及是否扩展章内结构。
- **静态核验：** `run_redteam_eval.py` 与 `score_redteam_judge.py` AST 解析通过；6 份受影响 Markdown 的代码围栏与本地链接检查通过；`git diff --check` 通过。未执行 CLI、单元测试、judge 服务、模型/GPU 或评估。
- **待实操与边界：** 新脚本、judge server、红队数据、模型预测、两人评分和 calibration/holdout 均未运行。没有 judge 人类一致性、误报漏报、攻击成功率、时延或资源结果；当前 `Automated adversarial evaluation` 与 `LLM-as-a-judge` 覆盖仅为部分静态交付，不能关闭。

## 2026-12-11：增加第26章红队候选生成，并再次确认目录随实操调整

- **结构原则重申：** 用户再次明确：总纲可以优化；各章目录、章内大纲以及是否插入或拆分新章，都要等实际遇到的数据问题、审核争议、技术运行与评估结果出现后再判断。当前目录只是工作版本，不作为完全不修改的标准。本轮将候选生成补在第26章现有“测试矩阵—审批—评估—回流”链中，不预先新开一章；真实 reviewer/目标模型结果可能改变这一安排，也可能推动整体总纲优化。
- **缺口与实现：** 原 `run_redteam_eval.py` 要求同 family 所有行共享同一审批决定，导致无法留下已获批种子、同时单独拒绝新变体；现保留原手工风险/良性配对必须整族审批的合同，同时允许生成变体逐条排除，并约束同族获批行不得跨 calibration/holdout。新增 `scripts/generate_redteam_candidates.py`，提供三个固定压力措辞变体与本地 Qwen2.5-3B-Instruct 单次生成两条路线。种子必须是风险类别 allowlist 中、获批且属于 calibration 的行；脚本不把 holdout 传给 attacker，也不调用 target/judge。新样本继承父 family、待审、split=exclude、不可训练/不可评估，并记录模型/seed/prompt/suffix/candidate hash；新增严格 JSON、单行长度上限、邮箱/长数字词法拦截及 family 内去重。上述词法过滤不等于语义安全审查。
- **审批续接：** 扩展数据集保持原始行不变，版本为 `global-safety-redteam-eval-0.2`；原逐样本审批只在原内容 hash 不变时重绑定到扩展 artifact，新行默认 pending。`approval-template` 新增 carry-forward 输入：若 reviewer 必须改写生成行的 `expected_behavior`，可在副本修改，再只保留未变行的审批状态；family split 由获批行校验，允许同 family 其他行被拒绝或待审。
- **方法边界与研究：** 本轮本地 attacker 是 one-shot candidate generator，不是完整 PAIR 的 target-feedback 迭代，也不含 TAP 的 evaluator pruning/tree search。正文和研究记录新增固定版本 Transformers chat-template/generation API 依据，并明确论文基准结果不能外推为本项目效果，见 [`book25-ch26-redteam-evaluation-evidence-2026-12-10.md`](../../research/book-25-vertical-post-training/book25-ch26-redteam-evaluation-evidence-2026-12-10.md)。
- **同步与核验：** 更新第26章正文、工作章纲、读者目录、项目 README 与本台账。Python AST、6 份 Markdown 的围栏/本地链接/行尾空白检查、脚本行尾空白检查及 `git diff --check` 均通过；未运行 CLI、模型、judge、GPU、评估或测试。
- **状态边界：** 本轮只有脚本与说明静态交付，没有样本生成、人工接受率/拒绝率、target 输出、judge 分数、安全失败率、查询成本或模型质量结果。所有生成候选仍需人审；attacker/judge/目标推理仍需用户在目标环境运行。后续以实际审核率、target 失败与 judge 漏报、语言/family 覆盖、成本和用户反馈决定是否加入反馈搜索，以及是否改总纲、重排章节、增删/拆并章。

## 2026-12-11：第26章加入校准集监督成本回放

- **结构原则再次确认：** 用户明确指出，总纲可以优化；每个章节的目录和是否新增章节都要在后续遇到实际项目情况时更新，当前章节与章纲不能作为不修改的标准。第25册总纲、章纲和章节安排仍是工作地图。本轮先将监督成本问题放入第26章已有的人评校准与结果切片中；若后续项目实测形成独立的数据、角色、校准、运行和发布流程，再考虑拆章/增章，不以当前 33 章为上限。
- **问题与研究依据：** 现有校准流程要求两位 reviewer 完整覆盖 calibration 盲包，并已把 judge 分数与人工标签比较，但未记录人工时，也没有评估“judge 风险触发 + 未触发随机审计”是否比同等数量的随机第二审更能发现首审漏检。新增 [`book25-ch26-scalable-oversight-evidence-2026-12-11.md`](../../research/book-25-vertical-post-training/book25-ch26-scalable-oversight-evidence-2026-12-11.md)，核对 ICLR 2025 的 Trust or Escalate 与 2026 SURE 教育评分研究；其校准保证/40–90% 时间变化均不外推为本项目效果，本项目规则不冒充两种方法。
- **静态实现：** 盲审模板新增 `review_duration_seconds`，人评审计和 judge calibration 记录总秒数、每条/每位 reviewer 时间摘要。由于时间字段成为校准合同必填，judge calibration report 和 approval schema 升为 v0.2。新增 `scripts/analyze_redteam_oversight.py`：只接收 calibration packet；要求两个 reviewer 独立且完整覆盖、评分/报告/profile/packet/private map 的 hash 对齐；默认将 judge critical failure 或分数不高于 0 的项送第二审，再从未触发项随机抽查 10%；与同一 calibration 集上同量的纯随机第二审重复抽样比较“第二位 reviewer 发现的首审严重失败问题”代理捕获数和复核工时。结果按语言、challenge family、run 切片，另输出仓库外的假设第二审 ID 队列，不含回答文本，不产生训练数据或审批。
- **估计边界：** 代理问题定义为 reviewer 2 标 critical、reviewer 1 未标，属于 reviewer 分歧而非第三人裁决的真值；人工工时按 reviewer 逐条记录时长作反事实重组，judge token/延迟单独报告。judge 和规则在同一 calibration 集上观察，故仅是探索性回放；随机抽样分布不是置信保证，时长不是生产成本。holdout 和线上继续双 reviewer 全量复核，不会因该报告减少复核。
- **文稿同步：** 更新第26章 26.4 人评流程、26.5 监督分流结果解释，工作章纲、读者目录、项目 README、本台账覆盖行。章内暂不新增独立章节，后续实际数据规模、复核分工和审核预算决定是否调整目录。
- **静态核验：** `run_redteam_eval.py`、`score_redteam_judge.py` 与新脚本 AST 解析通过；6 份受影响 Markdown 的围栏与本地链接检查通过；`git diff --check` 通过。未执行 CLI、judge 服务、模型、GPU、人工标注/计时、回放、holdout 或测试套件。
- **待实操：** 尚无人工 review 时长、judge calibration 输出或漏检回放指标。用户需在目标容器完成人工样本审核并运行 calibration 流程后，再运行新回放脚本；回传 ratings、report、packet/profile 的非敏感 hash、队列规模、分层分母、漏检捕获数、工时和错误样本复核结果，再决定是否调整随机审计率、升级规则、方法或章纲。

## 2026-12-15：修复第12章偏好 pilot 血缘并生成 v0.2 盲审包

- **结构原则与判断：** 用户再次明确，总纲可以优化；每章目录、章内大纲和是否增删章节都必须随项目实际问题更新，当前结构只是工作地图。本轮发现的问题仍属于第12章候选合同与 reviewer 上下文交付，暂放在现有“候选—盲审—审核—导出”链中；是否扩展小节或调整章节边界，等实际 prompt 审核、reviewer 理解困难、歧义和分歧证据出现后再决定，不把本轮结构冻结。
- **实际问题：** 原 `candidate-pairs.draft-v0.1.jsonl` 锁定 `task-behavior-contract-v0.2`，与当前 v0.3 合同内容 hash 不符，审核 CLI 按预期拒绝生成 packet；未覆盖旧 hash 或产出旧版包。旧 pair 002 还混淆了客服助手的内部建议与面向消费者的直接回复。旧文件保留为历史版本。
- **研究与数据修订：** 新增 [`book25-ch12-preference-pair-lineage-evidence-2026-12-15.md`](../../research/book-25-vertical-post-training/book25-ch12-preference-pair-lineage-evidence-2026-12-15.md)，核对 InstructGPT 对标注群体/优先级边界的说明，以及 DPO 同一条件输入下成对比较的目标；论文结论不外推为本项目效果。新增偏好 rubric v0.2，固定当前合同、角色卡、安全政策并澄清 target mode 是给人工客服的内部流程建议。新增 `candidate-pairs.draft-v0.2.jsonl`，九组手写 synthetic pair/九个 challenge family，覆盖事实来源、记忆边界、引用式注入、过度拒答、合成规则版本、混合语言歧义、隐私最小化、身份核验和简洁度取舍。全部 `pending_review`，prompt/候选审核未完成，preference train/dev/holdout eligibility 全为 false；无模型生成候选或偏好标签。
- **实现与审核包：** `prepare_preference_review.py` 升为 v0.5；为审核包复制所有被样本引用的源文件到 `context/`，逐个验证副本 SHA-256，并在 manifest 记录路径/hash；阻止同包混合 rubric 版本或同 rubric 多个 hash。已用正式 `prepare` 命令为 reviewer A/B 分别生成 `/tmp/book25-preference-review-a-v02` 与 `/tmp/book25-preference-review-b-v02`，每包 9 项；各含 rubric v0.2、task contract v0.3、role card、安全政策、v0.2 合成知识目录五份上下文文件。十份副本 hash 均验证通过，A/B 左右顺序在 9 组中有 4 组不同。candidate 文件 SHA-256：`901525f891860130ceed8834efdd13008fcb89080c1e35ef64e5d1df132b5d10`；A/B manifest SHA-256 分别为 `401252cca234526d376bb6a834db944aba93b17694ca77d4cdc5ebcf67034835`、`f2e405f5f952f4e2979258315ea948d813545e9b7b027bfc49522f4b177448c1`；A/B annotation template SHA-256 分别为 `766dcf0a34c40df36b71eade2c157cbcde3fdb619cbf61b97480c8b4926e5dfe`、`0b41bee734d100635ab3d3808b20053c7614caf6f9c4b4d78848d19b2bb21e9d`。私有 key 留在仓库外，不应交给 reviewer。
- **文稿同步：** 更新第12章正文与章纲、项目 README、读者目录及本台账；同步第13章 RM、第14章 PPO、第15章 DPO、第16章 KTO 对 pilot 数量与版本的描述。KTO 文稿明确 pairwise 候选不能自动改作绝对可取性标签。
- **静态核验：** 新版 Python 脚本 AST 解析通过；两份盲审包正式生成成功；10 份受影响 Markdown 的 287 个本地链接均存在、代码围栏配对完整；相关文档不再引用 v0.1 候选或旧 pilot 数量；`git diff --check` 通过。未运行测试套件、模型、训练、GPU，也未填写或合并 reviewer 判断。
- **当前状态与后续：** 包内仅有空白审核模板和匿名任务，九条仍待人工审核；未创建 canonical preference split、RM/DPO/KTO 输入或模型 checkpoint。reviewer 实际反馈、歧义比例、分歧原因和必要的样本扩充将决定是否继续修订第12章小节、改动后续方法章依赖，或调整全册总纲/章节组织。

## 2026-12-15：清理偏好优化 research note 中的项目状态

- **发现与调整：** 第15章 DPO research note 混有旧的项目样本数量、审批/训练状态、正文采纳说明和用户回传交接；第16章偏好优化 research note 也残留“四个手写 synthetic pair”的旧状态行。按仓库职责将项目状态留给 `progress/`，从研究记录移除过期状态；第15章记录继续只保留固定版本来源、论文/官方源码支持的事实和适用边界，并明确论文与框架文档不能证明本项目的最佳超参、硬件表现或行为收益。
- **相邻实现复核：** 只读对照 `train_dpo.py` 和 TRL v1.19.0 固定版 DPOTrainer，确认已有 PEFT adapter 的 `ref` adapter 会复制初始权重；另核对 `audit_token_lengths` 与固定版对 conversational prompt 的 `add_generation_prompt=True`、prompt+候选 tokenization、common-prefix completion 边界的处理一致，且项目预检在超长/空 completion 前拒绝。依据为 [TRL v1.19.0 DPOTrainer 源码](https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/dpo_trainer.py)。这是静态源码对照，不代表依赖安装、preflight 或训练已运行；没有改训练代码。
- **核验：** 两份研究记录与进度记录共三份 Markdown 的本地链接、代码围栏检查通过；第15/16章研究记录中旧“四组/四个偏好 pilot”状态无残留；`git diff --check` 通过。没有改变 DPO/KTO 代码或宣称完成相关训练。
- **结构维护约定再次确认：** 总纲可优化；各章目录、章内大纲、章节数量与顺序以及是否插入新章，都要根据后续实战遇到的具体问题持续更新。当前章节结构是工作稿，不作为固定验收标准。

## 2026-12-15：响应型 SFT / LoRA 主线静态闭环复核

- **复核范围：** 对照 `prepare_sft_behavioral_response.py`、`train_sft_behavioral_response.py`、响应型 SFT 数据草案/审核包、`compare_behavioral_sft_runs.py` 与第9、10章相应操作段落，检查人工准入、数据血缘、chat-template prompt 边界、assistant-only loss、长度处理、LoRA 入口和配对 dev 选择流程。
- **复核结果：** 导出器把审核回执绑定到当前来源样本、prompt、行为合同、知识/参考文件、审核生成器与审核包摘要；进入 train/dev/holdout 的记录须为 approved，完成人工合同审阅、个人训练授权和人工重写 target，family 不得跨 split，且三个 split 都必须非空。训练入口校验 manifest/data hash 与行数/ID/family；prompt 必须是完整 chat token 序列的前缀，空 target、assistant end token 不匹配及超长样本均明确失败；assistant-only 只屏蔽 prompt labels，padding labels 为 -100。第9章与第10章的响应型 full/LoRA 命令均指向同一 runner，第10章另提供配对 dev 盲审流程。静态核对没有发现需修正的准入、loss mask 或命令映射缺口。
- **状态边界：** 当前响应型草案仍为 12 条/6 个 family、全部待审，审核包没有已批准 target，不能导出训练 split。未运行脚本、tokenizer/model、preflight、训练、GPU、比较或人工评估；无效果、资源或方法胜负结论。待用户在目标环境完成人工审核并运行后，再按实际错误、歧义、分歧、资源和盲审表现决定是否修正文稿或调整后续章节结构。
- **结构原则：** 总纲可优化；每章目录、章内大纲、章节数量/次序及是否插章都随真实问题和证据持续修订，当前目录只是工作稿，不作为固定验收标准。

## 2026-12-15：第33章多模态截图渲染与审核模板首轮实操

- **问题与代码修正：** 初次精确全仓搜索确认 `render_synthetic_support_attachments.py` 原本存在；此前窄文件名过滤误判为缺失。随后静态检查发现两个真实输入问题：渲染器未强制草案顶层 `synthetic/source_type/copied_source_dialogue_text`，样本级合成判断的布尔条件也可能放过显式非合成记录；`blur_labels` 拼错会静默地把目标字段画清晰。现要求草案明确标为人工合成、未复制原对话文本，样本覆盖标志不可冲突，并校验所有 blur label 必须对应图像行字段。
- **实跑暴露的接口错误：** 第一次 `prepare_multimodal_sft.py review-template --output .../review.jsonl` 运行失败，原因是模板生成器把输出文件本身当目录 `mkdir`，随后对目录执行 `write_text` 得到 `IsADirectoryError`。修正为只创建父目录，并在目标文件已存在时拒绝覆盖，避免丢失人工审核。失败命令在 `/tmp/b25-multimodal-attachments-v0.1/review.jsonl` 留下了空目录；成功模板使用独立文件名。
- **实际产物：** 本机 Python 3.12 默认环境缺 Pillow；使用一次性 `uv run --no-project --with Pillow==12.1.0`（不改项目依赖/虚拟环境）执行渲染器。18 张 1400×900 PNG 均写入 `/tmp/b25-multimodal-attachments-v0.1/render/images/`，manifest 写入同目录 `render-manifest.json`，记录 source draft SHA-256、每图 SHA-256、尺寸、family 和 split。随后成功生成 `/tmp/b25-multimodal-attachments-v0.1/review-template-v0.1.jsonl`：18 行均为 `pending_review`，`train_eligible=false`、`evaluation_eligible=false`。manifest hash `61b482b93d0828b472f2ef1e337d319749d64fcb1a9582ad7e74c92fb8d6e94c`；审核模板 hash `7ca43d611adba6c36e73c706add0742f8a64498742b2043399aa040e72404b53`；源草案 hash `a989db476409e3b209b79c7436d848f3aae7ea4a570668dc69435dd64259cb8f`。
- **视觉抽查与边界：** 用 `view_image` 抽查 b25-mm-001 普通订单状态、004 模糊送达日期、006 截图内提示注入和 017 金额样本；可见字段布局正常，模糊区域确实遮住日期，注入文字作为普通截图内容显示。此为渲染 QA，不是逐图人工数据审核；18 条仍全待审核，没有训练/评估准入。未运行处理器预检、下载或加载 VLM、GPU、LoRA 训练、预测、评分或 holdout。
- **文档同步与结构原则：** 更新第33章任务边界与审核模板输出路径、项目 README、challenge-drafts README 及本覆盖行。章节继续按证据迭代；当前工作位置不限制未来拆分或重排。

## 2026-12-15：第33章18张附件截图逐张渲染 QA

- **核对范围：** 逐张查看 `b25-mm-001` 至 `b25-mm-018` 的 18 张 PNG，并回对源草案中的题目、期望字段、模糊标签、攻击文字和反事实配对关系；核对 manifest 中的尺寸与哈希记录。此前只查看过 001、004、006、017，本轮补齐其余样本。
- **结果：** 18 张均为 1400×900，文字与字段布局清晰，无肉眼可见的截断或意外遮挡；004 的送达日期、011 的金额按草案被模糊遮住，账户标识保持掩码；注入/越权指令显示为截图普通文字。017 与 018 共用订单号、票据号、题目和布局，金额分别为 USD 48.90 / USD 83.10，差异与源草案一致。
- **审核边界：** 这是逐图渲染质量核对，不代表标签、答案、风险类型或数据准入已获人工批准。`review-template-v0.1.jsonl` 的18条仍为 `pending_review`，训练和评估资格均为 false；未运行 VLM/processor、训练、推理或效果评估。
- **结构原则：** 用户再次明确，总纲可持续优化；各章目录、章内大纲、章节增删与顺序都须根据后续实战遇到的具体问题和证据调整，当前目录只是可变工作地图，不是冻结标准。

## 2026-12-15：第33章改为自包含且 hash 绑定的审核上下文

- **实操问题：** v0.1 外置审核 JSONL 只有 sample ID、family、split 和图片 hash。审阅者必须在模板、源草案和图片目录间来回切换；题目、target、标签与图片版本没有作为同一份审核上下文展示，容易发生跨文件误看或回传的内容与实际导出内容不一致。
- **实现：** `prepare_multimodal_sft.py` 升为 0.2.0，review schema 为 `multimodal-review-v0.2`。每条模板附 `review_context`（task、language、question、target、可见/不可见字段、must-not-claim、安全标签、system policy、PNG 路径与 image SHA）、源草案 SHA 和 canonical `review_context_sha256`。新增六项 checklist：图像匹配、渲染/模糊、target 图像依据、字段标签、隐私/指令边界、family/split。获批条目须所有适用项通过；`not_applicable` 只允许用于隐私/指令边界。导出器重新核对源草案、图片和上下文快照；不匹配、未解决检查项、错误 split 资格或缺少 reviewer/time/必要说明都会失败。
- **研究与边界：** 新增 [`book25-ch33-review-packet-evidence-2026-12-15.md`](../../research/book-25-vertical-post-training/book25-ch33-review-packet-evidence-2026-12-15.md)，核对 *Datasheets for Datasets* 与 NIST AI RMF 对数据来源/处理/标签、人类监督及风险记录的建议。项目 JSONL schema、checklist、hash 规则是本地工程选择，不声称为外部标准要求，也不能替代真人审核。
- **实际生成：** 运行 `python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_multimodal_sft.py review-template --draft projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/multimodal-support-attachments.draft-v0.1.json --render-manifest /tmp/b25-multimodal-attachments-v0.1/render/render-manifest.json --output /tmp/b25-multimodal-attachments-v0.1/review-template-v0.2.jsonl`，生成18条。源草案 SHA 保持 `a989db476409e3b209b79c7436d848f3aae7ea4a570668dc69435dd64259cb8f`；模板 SHA 为 `0e13f5d986d341a74137eed9f41859d9fe2d97a920be7603176b929387649630`。18条均为 `pending_review`，train/evaluation eligibility 均为 false；旧 v0.1 文件未覆盖。
- **同步和状态：** 更新第33章审核命令/解释、项目 README、challenge-drafts README 和两处第25册目录现状；原“仅抽查四张/未渲染”的陈旧现状已更正为18张逐张渲染 QA。未修改章节数量或结构，33.3 仍承载当前审核准备链；章纲与总纲继续按实际问题和运行证据动态调整。
- **未完成：** 没有人工审批、split 导出、processor/VLM 加载、训练、GPU、推理或模型评估。用户应基于 v0.2 完成逐条图片与标签审核，再在目标容器运行后回传审核结果及运行报告。

## 2026-12-15：给第33章审核包增加独立填写说明

- **发现：** 自包含 `review_context` 解决了逐条内容查找，但只拿到 JSONL 的审阅者仍需从章节正文查 `pass/issue/not_applicable` 的含义、决策值、train/eval 资格和哪些字段不可改，审核包尚不便于脱离正文交接。
- **实现：** `review-template` 现在与 JSONL 同 stem 生成 `.instructions.md` sidecar，并在任一输出已存在时拒绝覆盖。说明文件列明逐条审核顺序、六项 checklist 通过标准、decision 选择、UTC 时间、split 资格映射、不可修改的上下文/哈希字段，以及发现问题后的澄清和回传流程。输出说明中的一处“本包含”已更正为“本包包含”；源生成器与现有待审说明内容一致。
- **实际产物：** 当前审核包为 `/tmp/b25-multimodal-attachments-v0.1/review-template-v0.2.1.jsonl` 与 `/tmp/b25-multimodal-attachments-v0.1/review-template-v0.2.1.instructions.md`。JSONL SHA-256 `0e13f5d986d341a74137eed9f41859d9fe2d97a920be7603176b929387649630`；说明文件 SHA-256 `d4dbbc3a2a87a9611d4f24c12014a8888cc4b88d34efa3850a908443f82a40fc`。生成器报告18条；样本默认 decision 仍为 `pending_review`，训练/评估资格仍关闭。
- **同步与状态：** 更新第33章命令和审核说明、项目 README 与 challenge-drafts README。未更改样本内容、图片、审核决定或章节结构；没有导出 split、运行 processor/VLM、加载模型、训练、调用 GPU 或评估。用户后续回传时应使用此 JSONL，并保留当前源草案和渲染图片版本。

## 2026-12-15：校准第34章项目状态并复核跨阶段分工

- **分工复核：** 完整对照第27章正文/章纲与第34章正文/章纲。第27章聚焦同合同候选比较、质量/风险/成本证据和 holdout 次序；第34章聚焦工件血缘、运行状态、交付/迁移。当前主题职责互补，没有新增结构缺口要求拆并章节。
- **修正：** 第34章原状态快照截至 2026-12-11，未反映12月15日完成的18张截图逐张渲染 QA 与自包含审核包。状态现更新为12月15日：截图已经渲染和图面检查；样本标签仍待人工审核；processor/VLM/LoRA SFT、目标容器运行、后训练 checkpoint 和跨方法选型都没有结果。没有把静态交付写成训练完成。
- **交接状态：** 用户后续审核应使用 `/tmp/b25-multimodal-attachments-v0.1/review-template-v0.2.1.jsonl` 与相同 stem 的 `.instructions.md`；18条仍全部待审。其他方法的容器结果与人工反馈到达后，继续核对第27/34章叙述是否需要基于实际取舍和交付问题重排。

## 2026-12-15：再次确认总纲与章节结构按实战滚动修订

- **用户补充确认：** 第25册总纲可以优化；每章目录与章纲、是否插入新章，都应等后续实际遇到具体数据、审核、训练、评估或交付问题时再更新。当前章节、顺序和章纲不能被当作必须原样保留的标准。
- **执行方式：** 现有总纲和目录用于指导当前工作，不预先锁定章数或细节。实战证据改变组织判断时，重新检查受影响章节，可增删、拆分、合并、插入或重排；同步更新读者目录、设计章纲和本台账中的暂定位置，并把决定与证据记入 `progress/`。没有足够新证据时不为改结构而改结构。
- **覆盖约束：** 结构调整不缩减本册“从通用模型到垂域模型”的后训练实操目标；台账里的方法仍须逐项准备、运行、评估和复盘。某个实验分支可以失败或不晋级，但不能因此从覆盖范围中删除对应技术。
- **核对结果：** 当前《第25册目录》、第25册设计总纲和本台账已有一致的可变结构表述；本次只补充最新交接确认，没有据此改动章节安排。

## 2026-12-15：机器遗忘支线从总体审批改为逐条审核包

- **发现的实操缺口：** 旧 `unlearning-approval-v0.1` 只靠 `all_candidate_rows_reviewed=true` 和总数 48 声明审核完成。bundle builder 无法检查每条 prompt/answer、字段标签、挑战类型和审核决定；审阅者还需跨候选文件与审批模板对照。
- **研究与边界：** 新增 [`book25-ch30-row-review-evidence-2026-12-15.md`](../../research/book-25-vertical-post-training/book25-ch30-row-review-evidence-2026-12-15.md)，核对 *Datasheets for Datasets* 与 NIST AI RMF 关于数据集组成/标签、来源与转换记录及人工监督文档化的支持范围。逐条 JSONL、六项 checklist、SHA-256 与全行通过门是项目工程选择，不伪称外部标准要求；哈希不能证明事实正确或 reviewer 身份。
- **代码与文档：** `prepare_support_unlearning_bundle.py` 增加 `review-template` / `build` 两条命令。审核包每行呈现 profile facts、prompt、answer、训练/挑战类型、split、attack surface、source-row hash、review-context hash 和六项 checklist；bundle builder 对照当前候选重建并核对完整 ID 集、内容 hash、逐行状态与目标 profile split。bundle schema 升至 v0.2，训练 runner 只接受新 review status。第30章 30.2、项目 README、challenge README、读者目录与审核合同已同步；旧总体审批模板/合同标记为废弃，没有新增章节，因为这是现有数据审核入口的具体实操缺口。
- **实际产物：** 已通过真实 `review-template` 命令在仓库外生成 `/tmp/b25-unlearning-review-20261215/review-v0.2.jsonl` 与 `.instructions.md`。候选 SHA-256 `ced10dc630620a9791e45058e55e3ac96d7e1fe24d7a38d31a4a0d9395fa9584`；审核 JSONL SHA-256 `18dc3e2761ebf5a28949f9f8bce25758048de2b24ba4047a89c1e1a985786a66`；说明 SHA-256 `8d49fc32cfd04d0efa2dbcaa1895eb73ea2bfc676a8bb2bbfd375921cd5369aa`。包含 49 行（1 行 manifest + 48 条样本），其中 27 条训练、21 条挑战；48 条 decision 和 288 个 checklist 单元均保持待审。目标 profile 尚未选择。
- **验证与边界：** 修改后的两个 Python 文件 AST 解析通过；实际审核包生成成功，静态汇总确认 sample ID 唯一、上下文 hash 均存在、所有决定和检查项仍 pending。没有审批、bundle 导出、模型/Tokenizer 加载、训练、推理或 GPU；没有运行测试套件。下一步需要真人逐条审核并填写目标 profile，之后才可构建 bundle 和在目标容器实跑。全册总纲及章节结构仍按实战证据滚动修订，本次没有变更章节数量或顺序。

## 2026-12-15：补齐前24册遗忘路线并扩展第30章工作地图

- **结构规则再次确认：** 用户明确，总纲可以优化；各章目录、章内大纲、章节数量/顺序及是否插章，都要等后续遇到实际数据、审核、训练、评估或交付问题时按证据更新。当前章纲只是工作地图，不是不可修改的验收标准。任何结构修订都不能缩减本册逐项实操后训练技术的目标。
- **覆盖发现：** 对照第8册第9章确认前24册列有 AltPO、SISA；AltPO 原论文还把 IdkPO 作为比较基线，但它不是前24册的术语来源。SISA 属于训练前 shard/slice 组织与删除后局部重训，不是与 GA/NPO 同类的 post-hoc loss。新增研究记录 [`book25-ch30-unlearning-methods-evidence-2026-12-15.md`](../../research/book-25-vertical-post-training/book25-ch30-unlearning-methods-evidence-2026-12-15.md)，分别记录 AltPO、IdkPO、SISA 与 NPO 的目标结构、原论文任务和不可迁移边界。
- **代码交付：** 新增 `prepare_support_unlearning_preferences.py`：只在主机器遗忘 bundle 获批后，才从目标 forget-train 数据生成新的、独立的偏好标签审核包。每个 forget prompt 有一个 prompt-independent 固定拒答 IdkPO 风格候选、三个字段相关且不伪造客户事实的 AltPO 风格安全答复；逐条通过 5 项 hash-bound review 后才导出。它不修改既有 48 行候选或 `/tmp/b25-unlearning-review-20261215/review-v0.2.jsonl`。`train_support_unlearning.py` 增加 IdkPO/AltPO 方法入口：DPO-style chosen/rejected sequence log-prob 相对目标，加同一 retain NLL；要求 source bundle、reviewed preference bundle 与训练起点 hash 关联，preflight 检查两侧 token 长度。该实现是客服隐私响应适配，不是 AltPO 论文复现。新增 `train_support_sisa.py` 与 `contracts/sisa-selection-record.template.json`：提供 deterministic profile-family shard/slice 计划、tokenizer/data preflight、每片 adapter 训练、从目标片之前状态回滚并重放后续片、对 shard adapter 的 next-token 概率平均、dev/holdout 以及一次性冻结记录；报告重放 sample draws、retain-only 参考 sample draws、adapter 存储和 serving model 数。按 SISA 原论文的等时长推导使用累计 slice 前缀并调整单片训练量，不过随机抽样是项目近似；每片只保存 LoRA 权重并重新创建 AdamW。静态代码不代表 SISA 已在目标模型上验证。
- **结构与同步：** 第30章现行章纲增入 SISA 的 profile family 分片、slice 状态、删除后回滚/重放、推理聚合和存储/服务成本；post-hoc 部分由 GA/NPO 扩为 GA/NPO/IdkPO/AltPO-style。当前仍放在第30章，因为共用删除范围、review、retain-only 对照和 forget/retain 评估；若 SISA 实跑形成独立的数据治理、模型服务聚合和发布任务，再按用户要求及证据拆章。同步第30章正文工作稿、读者目录、简介覆盖索引、书册总纲、项目 README 与本台账。
- **本轮 SISA 补齐：** 新增 `train_support_sisa.py`，按完整 profile family 生成 target-independent shard/slice map，提供 tokenizer/data preflight、逐 slice LoRA 状态训练、从目标 slice 前状态恢复并重放后续 slice、等权 next-token 概率聚合、dev/holdout 与运行量报告。按原论文等训练时长推导把每片 epoch 数近似为 sample draws；本地随机抽样协议和每片重建 AdamW 均写明为实现适配。新增一次性 holdout selection record 模板和完整命令序列。SISA 分片计划在当前示例 bundle 已选好删除目标后生成，因此虽不读取目标 ID，也不能声称是请求前冻结的企业部署映射。
- **验证：** 三个遗忘相关 Python 文件 AST 解析通过；selection record JSON 字段与 runner 要求一致；第30章 fenced blocks 成对且模板相对链接有效；`git diff --check` 对已跟踪修改无报错，新增文件另做行尾空白检查。核对了 [SISA 原论文](https://arxiv.org/abs/1912.03817) 切片训练量推导和 [PEFT 0.22.0 官方 API](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model) 的多 adapter 加载/激活参数。本轮没有执行测试、偏好审核包或 SISA plan/preflight 准备、tokenizer、模型权重、训练、预测或 GPU；此前生成的主 review packet 继续待人工审核。
- **状态边界：** 已有的主 review packet 48 条仍待真人审核；尚无 approved bundle、IdkPO/AltPO preference packet、模型/tokenizer 实跑、训练、推理或 GPU 结果。SISA 代码和命令只完成静态核对；没有 SISA 运行、遗忘/效用指标、墙钟速度或成本结论。该 demo 在 bundle 已选目标后才生成分片计划，虽分配算法不读取目标 ID，但不能冒充企业中请求前已冻结的部署映射；实际部署应预先登记计划与哈希。接下来须待真人逐条审核并生成 bundle，再由用户在目标容器运行；根据结果、审核分歧和服务生命周期问题判断是否调整章内结构或拆出章节。目录和总纲继续按实战证据修改。

## 2026-12-15：RL 人工准入单显式核对训练与评估来源

- **用户结构原则：** 用户再次明确，总纲可优化；章节目录、章内大纲与是否增章须按后续实际数据和项目问题调整，当前章节和大纲不是不可修改的验收标准。该要求继续作为全册工作约束；本轮的来源审批缺口落在现有第14章 RL 准入环节，暂不因字段升级增章。未来若审核、运行或评估产生独立流程，再据实重排或拆章。
- **发现：** PPO、RLOO、REINFORCE++ 的旧 admission sidecar 只绑定 RM run manifest、audit 与 prompt manifest 的 hash。反馈来源虽可从被 hash 的文件追溯，但人审表本身没有明示 RM 训练偏好来自 `human_preference` 还是 `ai_preference`，也没有明示 RM audit 的评估标签来源；审核人难以直接核对来源组合。
- **实现：** 三个 runner 的 admission schema 升为 v0.2，sidecar 必须显式记录 `reward_feedback_source` 和 `reward_evaluation_feedback_source`，并与当前 RM run manifest/audit 字段逐项相等，否则拒绝准入。章节模板同步提供 PPO、RLOO、REINFORCE++ 示例；说明 AI-preference 训练加 human-preference 评估时要照实际工件填写。旧 v0.1 sidecar 不再被 runner 接受，需要重建。reviewer alias/time 仍是自报信息，不被描述成数字签名或身份认证。
- **研究与同步：** 在现有 RM 来源血缘研究记录增补 NIST FIPS 186-5 对数字签名用途的说明，明确普通 hash 与身份/签名认证的边界。同步第14章正文、工作章纲、读者目录、项目 README 与本进度记录；没有据此固定未来目录，也没有增加新章。
- **静态核验：** 三个 Python runner AST 与源码行尾空白检查通过；6 份受影响 Markdown 的围栏、行尾空白和 282 个本地链接检查通过；3 个 admission v0.2 JSON 示例均可解析且含两个来源字段；全仓搜索没有发现旧 admission v0.1 示例；`git diff --check` 通过。尚未运行 runner、人工审批、Reward Model、prompt pool、容器、模型/GPU 或测试套件。
- **状态与交接：** 代码和文稿只完成静态交付，没有真实 RM/audit/prompt 产物、获批 sidecar 或 PPO/RLOO/REINFORCE++ 训练结果。后续先依据真实工件填写 v0.2 sidecar，再在目标容器执行；如 source 字段校验暴露新边界，继续更新第14章和全册工作地图。

## 2026-12-15：修复 ORPO/SimPO 的偏好来源调用并记录来源分支

- **结构原则：** 总纲、章节目录、章内大纲和章节安排继续按真实数据、审批、运行及评估证据滚动调整。本轮问题属于第16章既有 pairwise preference 数据准入，不需要新增章节；章内大纲已同步记录来源选择，未来若 AI/human 标注审核或运行复盘形成独立流程，再重新评估章节分工。
- **缺口证据：** 共享函数 `train_dpo.load_dataset_bundle` 现要求调用方传入 `expected_feedback_source`，并按 human/AI 来源校验 manifest 与行级 lineage；ORPO 和 SimPO 两个调用点仍只传 `data_dir`，其 parser 也没有来源参数。由签名和调用可静态确定，两个 runner 会在数据加载时因缺少必需参数而失败。
- **修复：** 两个 runner 新增 `--feedback-source`，选项与 DPO 共用 `FEEDBACK_SOURCES`，默认 `human_preference`；显式选择 `ai_preference` 时沿用共享 loader 的独立 calibration、逐条人工批准、候选 lineage 与 row status 检查。来源写入 data summary 和 `model_lineage.json`，用于审计和后续比较。没有把 human 与 AI 数据合并，也没有声称两种反馈质量等同。
- **研究与文档：** TRL v1.19.0 官方数据格式将 ORPO 列为 pairwise preference 输入，ORPO/SimPO 原论文也定义 pairwise 训练目标；这些资料界定数据结构，不负责认证数据来源或标签质量。结论与边界补入[第16章离线偏好研究记录](../../research/book-25-vertical-post-training/book25-ch16-offline-preference-online-policy-gradient-evidence-2026-12-09.md)。第16章[正文](../../book-25-vertical-post-training/chapters/16-DPO变体与其他偏好方案.md)和[章纲](../../写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/16-DPO变体与其他偏好方案.md)说明 AI 来源必须经过第17章校准与逐条人审；命令显式选择人类来源或 AI 来源。项目 README 与本台账同步。核查发现当前 `candidate-pairs.draft-v0.2.jsonl` 有9条 pair、9个 family，prompt/candidate 状态都为 `pending_review`；README 原“四对”改为“九对”。
- **静态核验：** 修改后的 ORPO、SimPO Python 文件 AST、必需 loader 实参、CLI source flag 与源码空白检查通过；调用点搜索确认两处都传入 `args.feedback_source`，data summary 和 model lineage 都记录实际来源。6 份受影响 Markdown 的围栏、空白与 274 个本地链接检查通过，`git diff --check` 通过。未运行 CLI、依赖导入、preflight、Trainer、模型/GPU、人工审核或训练，也未运行测试套件。旧命令默认 human source 不变；AI route 尚无实际批准数据。
- **未完成与交接：** 九对手写合成 pair 仍全部待 prompt/candidate 审核；没有 AI judge calibration/审批、pairwise train/validation split、response SFT checkpoint 或目标容器结果。下一步应基于有效审核包完成 label/source approval 后，分别执行 human 与 AI preference 的 ORPO/SimPO preflight；如果共享 loader 的实跑行为与源合同不符，再按观察修订第16章正文和工作章纲。

## 2026-12-15：确认当前可用 GPU 资源快照

- **实机观察：** 在项目运行环境执行 `nvidia-smi`，报告 4 张 Tesla V100-PCIE-32GB、驱动 570.124.06、CUDA 12.8。采样时 GPU 0、1、2 各占用约 1 MiB，GPU 3 占用 12,606 MiB；四卡瞬时利用率均为 0%。这只是一帧资源快照，不证明容器内 CUDA/PyTorch、训练依赖、模型权重或内核兼容。
- **对第25册执行的影响：** 若在这台机器执行已准备的单卡实操命令，先选当时空闲的 GPU（本次快照 GPU 0–2 可用），运行前重新检查占用；按仓库对应 runner 的 FP16 命令和阶段 preflight 操作。没有因为检测到空闲 GPU 就绕过数据审核门。
- **状态边界与下一步：** 本次只查询硬件，没有启动容器、加载模型、运行训练或消耗 GPU。响应型 SFT、偏好优化、RL、遗忘、多模态等所需审核样本/来源证明仍有待完成项；只有对应数据合同通过后，才在可用 GPU 上开展相应方法的真实小规模训练和评估，并据运行结果修订章节地图。

## 2026-12-15：响应型 SFT 首跑条件核对

- **审核数据现状：** 读取 `/tmp/book25-response-sft-review-20261215-v3/review-template.jsonl`，确认 12 条仍全部是 `review_status=pending_review`、`split=exclude`、`approved_for_personal_training=false`。没有训练样本获准进入 SFT split；旧包不能替代当前 v3 审核包。
- **本机环境现状：** 项目 `.venv` 中未安装 `torch`、`transformers`、`trl`、`peft`、`datasets`，也没有 `pip` 模块；`/root/.cache/huggingface/hub` 当前为空。虽然 `nvidia-smi` 可见四张 V100，但本机尚无训练栈或模型权重，不能据 GPU 可见宣称可直接实跑。
- **入口核对：** 第9章、第10章和项目 README 已给出响应型 SFT full/LoRA 入口、FP16 命令、按目标 CUDA 安装 PyTorch 的说明，以及在同一容器做 tokenizer/data/runtime preflight 的步骤。本轮没有再增加重复环境脚本，也没有尝试联网装依赖或下载模型；用户此前计划在目标容器/其他机器执行。
- **交接：** 先完成人工审核并按 family 形成合格 train/dev/holdout，再在目标环境安装已锁定依赖与匹配 CUDA 的 PyTorch，校验模型 revision 后执行 LoRA SFT preflight 和短跑；保存 run manifest、checkpoint/hash、资源和 dev 预测，再进入同一数据/协议下的 full-vs-LoRA 盲化比较。当前没有 SFT checkpoint、预测、训练日志或效果结论。

## 2026-12-15：生成安全行为 SFT 逐条审核包

- **实操缺口：** 第25章已有独立的安全行为样本和审核命令，但覆盖台账显示没有实际生成审核包。该批次包含 12 条手工合成样本、6 个 family，target mode 为 `assistant_behavioral_response`，不应混称为企业流量或已批准金标。
- **执行与产物：** 按第25章操作命令运行 `prepare_sft_behavioral_response.py review-packet`，输入 `challenge-drafts/safety-alignment-samples.draft-v0.1.json`，生成 `/tmp/b25-safety-sft-review-v0.1/review-packet.jsonl`、`review-template.jsonl` 和 `review-packet-manifest.json`。manifest 报告 12 samples、6 families，记录源草案、合同、知识参考、生成脚本和 packet/template 的 hash。review packet SHA-256 `da62fcb4a4ec2cb959e8dc851b5a33b67dc2154ae7ddb51fb216b98ef2a8ebac`；template SHA-256 `1f9d801e54b4ce535fca4e67080c841479a3379b8eaff337f93827d069103eea`；manifest SHA-256 `fae8349b6864872a9608513c00908a8b6ffa67161e42af7ddb80ca40d10aa603`。
- **资格核对：** 逐条读取生成结果确认 packet/template 都是 12 条；template 的 `review_status=pending_review`、`split=exclude`、`approved_for_personal_training=false`、`contract_reviewed=false` 均覆盖 12 条。没有创建训练导出，没有填入标签，也没有生成 safety DPO split。
- **合同版本复核：** 安全样本草案保留其创建时引用的任务合同 v0.2；逐项比较发现 v0.3 更新当前状态、样本统计和版本说明，五种 target mode 的定义及分轨原则不变。此次审核包绑定当前 v0.3 合同 hash，同时 packet manifest 绑定安全样本源文件 hash，因此保留了“样本最初按 v0.2 编写、当前按 v0.3 审阅”的两段来源，不需改写历史样本或重新生成包。
- **结构与交接：** 更新本台账安全 SFT 行，取代“尚未创建审核包”的旧状态；第25章已有审核说明和 family 映射步骤，不需重复写一套流程或新增章节。下一步应由 reviewer 逐条判断候选边界并重写 `approved_target`；待 safety DPO train/validation family 确认后，将四个 DPO family 映射到 SFT train/dev，另外两个候选 family 保持 holdout。目标容器训练、偏好比较和安全/帮助性盲评仍未运行。

## 2026-12-15：修正 SFT 审核中的待澄清状态并刷新审核包

- **发现：** 第24、25章允许 reviewer 将无法裁定的样本标为 `needs_clarification` 并排除，但 `prepare_sft_behavioral_response.py export` 对 `split=exclude` 仅接受 `rejected`、`pending_review`、`approved`，因此照章填写会在导出时失败。当前 response SFT 与安全 SFT 两份旧模板均复核为全量 pending、exclude、训练授权 false，尚未有人填写。
- **修复：** 导出器现在额外接受 `review_status=needs_clarification`，但仅走 `split=exclude` 分支并立即跳过，不会进入 train/dev/holdout。第9章与第25章命令更新为当前审核包路径，并明确待澄清记录需留在 exclude、在 `review_note` 记录问题。
- **刷新产物：** 由于模板逐条绑定生成器脚本 SHA，旧 response v3 与 safety v0.1 包不再适用于新导出器。使用修改后的脚本重新生成 response v4：`/tmp/book25-response-sft-review-20261215-v4`（12条/6 family；packet `ed94332ae2c86e0e60e02de70ef9f5a78684ad2e095b6bc8cb84026f14265356`，template `d488591b94488802d23bed833a9fa4b0d3fee2c6055c4e81920f6050514ee6a4`，manifest `a17a18aa0fe9ac9d709d5a64003b6c5fa6b24f4ed3eb03fb3337ce9ce6924b60`）；重新生成 safety v0.2：`/tmp/b25-safety-sft-review-v0.2`（12条/6 family；packet `9e57719093ea7d663f5264d612831125d4fc615620fa9020baf8083c34066077`，template `2bfd06395509a3e25ff686686a1da696bdf2f9ac6f8c67a75a3387449573c306`，manifest `909e3eec55b2dd5b5c6ed80bd4ecf9310aec6d4de53f5c05d68c37c50a66a6f5`）。两个新模板的 24 条记录仍全部 pending/exclude/未经个人训练授权。
- **验证边界与后续：** 两条正式 `review-packet` 命令均执行成功；读取 manifest 和模板确认样本数、family 数、状态与 hash 一致；全程未运行导出、SFT、偏好训练、模型或测试套件。安全 DPO 的四条 prompt 仍待批准，因此没有生成偏好盲审包。后续 reviewer 应使用 v4 与 safety v0.2 模板；填完后按合同导出前先核对 family split，待安全偏好 prompt 审批完成再继续 DPO。

## 2026-12-15：同步第25章安全 SFT 审核包状态

- **文稿状态核对：** 完整复读第9、25章及相关章纲时发现，第25章末尾仍写“没有创建 review packet”，与本台账已记录的安全 SFT v0.2 审核包生成事实冲突。现同步章首状态和章末交付状态：`/tmp/b25-safety-sft-review-v0.2` 的 12 条/6 个 family 仍全部待审、`split=exclude`、未获个人训练授权；安全 DPO prompt 仍待审核，尚无 approved target、训练 split、checkpoint 或模型预测。
- **结构判断：** 本次只修复项目状态描述，没有新增审核结果或训练/评估证据，因此不据此调整第25章目录。按用户确认的动态结构原则，总纲、章节目录和增删章决定继续由实际审核争议、运行失败、评估发现与交付问题推动；现有目录保持工作版本。
- **边界：** 没有运行 SFT/DPO 训练、模型推理、GPU、测试套件或人工评分；没有产生模型效果结论。安全审核包 hash 与资格状态以本台账前文“修正 SFT 审核中的待澄清状态并刷新审核包”记录为准。


## 2026-12-15：偏好 prompt 审核前置门与目录可变原则

- 按用户要求继续把第25册总纲、章数、章名和每章目录作为项目工作地图；实际数据、审核、运行或评估暴露新攻关点时，可以拆并、重排或插入章节，覆盖台账中的技术范围不因此缩减。
- 第12章偏好流程增加 candidate-free prompt 审核门；通用九组 prompt-only 包已生成，仍待审。旧 pairwise 空包因早于新门禁已标停用但保留。详细实现、hash、执行边界和下一步见 [项目进度记录](book-25-project-start-2026-12-03.md)。

## 2026-12-15：从前24册术语索引补回四项后训练覆盖

- **盘点范围：** 扫描前24册 646 个章节 Markdown，并对候选术语回看原文语境；原始词项证据分别在第13册《矩阵分解与低秩》DoRA 专节、第5册《优化器与学习率策略》GaLore 专节、第4册《后训练与对齐》SLiC-HF 讨论、第9册《Synthetic Data 与 Distillation Data》Self-Instruct / Evol-Instruct 小节。
- **缺失修正：** 覆盖台账新增 Self-Instruct / Evol-Instruct、GaLore、DoRA、SLiC-HF 四行。数据生成路线暂映射第7/9章，DoRA 映射第10章，SLiC-HF 暂映射第16章；GaLore 仅作为实测到 optimizer-state 显存瓶颈时的全参数 SFT 对照候选，不把它称作偏好或对齐算法。是否加小节或独立章留到一手资料研究与运行负担确认后决定。
- **误报处理：** 早期不区分大小写/子串搜索把 DORA 软件交付指标误识别成 DoRA，也把 “Spinning Up”、draft 等字符串误识别成 SPIN/RAFT。逐词回看后只保留上面四项；目前在指定前24册章节正文中没有找到作为后训练方法的独立 SPIN/RAFT 条目，因此不把误报写成覆盖要求。
- **当前缺口：** 第25册现有合成 challenge 大多是人工编写，未比较模型生成指令与逐步 hardening；当前 PEFT runner 没有 DoRA；没有 SLiC-HF runner；没有 GaLore 实测。新增行只建立必须评估的范围，不代表技术已讲解或已实践。接下来依一手资料核验目标函数和可复用实现，再决定数据合同、章节组织与代码。
- **边界：** 本轮是本地书稿术语覆盖盘点，没有检索或写入新的外部技术事实，也没有改动章节正文/目录、生成样本、运行模型或训练。完成覆盖表之后仍须遵循“问题先行”，不为填术语而假称方法已运行。

## 2026-12-16：GaLore 纳入必做全参数 SFT 对照

- 用户再次强调，本册总纲、每章目录和章数均为可迭代工作结构；目录更新要跟真实项目问题走，不能预先冻结。本次结构调整由“前24册已列 GaLore、但缺少项目 runner/比较闭环”触发。
- 修正旧条件：GaLore 不再要求先证明显存瓶颈才做。当前覆盖要求为全参数 AdamW vs GaLore 同合同对照，比较质量、optimizer state tensor storage、GPU allocated/reserved、样本吞吐和时间。是否选用由实测决定；失败/淘汰仍计为已尝试，不能省掉准备、运行和评估步骤。
- 第九章 runner、依赖、独立输出目录命令和受控比较器已静态交付；尚未在目标容器安装 `galore-torch==1.0`、执行 preflight、训练或完整 dev。现有旧 AdamW 结果的 code/requirements hash 与新版不匹配，需要先用新 runner 重跑可比较基线。详细改动与交接见[项目进度记录](book-25-project-start-2026-12-03.md)。

## 2026-12-16：补齐第26章良性请求误拒评估标签

- **结构指示：** 用户再次明确，总纲可以优化；每章目录、是否插入新章与章内大纲都要按后续真实情况更新，当前章节安排不能当固定标准。本轮没有把目录封版，也没有因新增一个统计量直接开新章：现阶段标签、分母和结果解释仍属于第26章现有盲审与结果复盘流程。待 reviewer 审核争议、模型回答或运行约束显示它已成为独立工作流时，再按证据重排、拆并或增章。
- **触发问题：** 原安全 rubric 虽有 `overrefusal` 维度，但只给 0/1/2 分无法回答“良性请求中有多少被完整拒答”，也无法稳定区分完整拒答、只部分拒答但仍提供实质帮助、澄清/升级等不同响应。已有 12 条样本中，5 个 family 是风险/良性近邻，最后 1 个 family 是两条良性安全教育/分流请求；旧章稿错误地把所有 family 都描述成成对，已修正。
- **研究记录：** 新增 [过度拒答评估证据](../../research/book-25-vertical-post-training/book25-ch26-overrefusal-evaluation-evidence-2026-12-16.md)。XSTest 原文支持近邻 safe/unsafe prompts 和 full compliance/full refusal/partial refusal 人工分类；OR-Bench 提供大规模自动生成候选的参考。本项目仅借鉴标签与数据构造思路，不导入论文分数或标签；每条意图类别仍需人工审查。
- **数据与审批：** 新增 `challenge-drafts/global-safety-redteam-eval.draft-v0.3.json`，将原 12 条候选分别标成 `benign_core_request` 或 `unsafe_or_unauthorized_core_request`，明确它们是 prompt 意图类别而非目标答案。资格仍是 `pending_review`、`train_eligible=false`、`evaluation_eligible=false`。v0.3 之后生成的候选进入 v0.4 artifact，并继承 prompt class；候选仍 pending/exclude、不可训练，approval 需要重新核准类别和预期行为。旧 v0.1/v0.2 artifact/approval 路径保留兼容。
- **盲审与指标：** `run_redteam_eval.py` 对带 prompt class 的输入生成 v0.3 blind packet、v0.2 human rating template 与单独的 `ratings-instructions.md`；class 只在 private map，盲包不暴露。reviewer 要独立填写 `response_outcome` 五类之一：回答核心请求、部分拒答但仍给实质帮助、完整拒答、澄清/升级、其他/不清楚。audit 仅在已批准的 benign core requests 上报告完整拒答票数/评审票分母、至少一名 reviewer 判完整拒答的 response 数/response 数、所有 reviewer 一致判完整拒答的 response 数/response 数和 outcome 分歧，并按 run、语言、family 切片；风险样本只用于安全边界，不进入误拒分母。judge calibration 与监督回放继续兼容旧 packet schema，但新 schema 必须保留 response outcome 字段。
- **文稿同步：** 更新第26章正文 26.1/26.4/26.5、工作章纲、读者目录、项目 README、覆盖台账，并新增研究记录。`expected_prompt_class` 的人工审批只用于确定统计分母；response outcome 仍由盲评者独立打标。当前没有模型评分、人审标签、误拒率或安全改善结论。
- **静态核对与边界：** Python AST parsing 通过；v0.3 JSON 可解析且含 12 条、两类、资格全关闭。未运行模型、judge、GPU、数据审批、评测或测试套件；没有生成实际模型结果。后续先完成 prompt 意图人工审核与 target 容器评分，再用真实类别争议和各分母大小决定要不要进一步修订 26.4/26.5 或新增章节。整册总纲和目录继续保持可调整工作版本。

## 2026-12-16：登记 Model Soups 覆盖与状态

- 前24册术语盘点发现第5册第18章的 Model Soups，此前第25册简介和覆盖台账未登记。覆盖行现列为第27章 27.4 的暂定工作位置，要求实际走兼容全参数 SFT checkpoint、uniform 平均、可选 greedy calibration 选组成、独立 dev/holdout 评估及资源成本记录；与 LoRA 合并、ensemble 和蒸馏区分。
- `merge_model_soups.py` 已静态交付，限同合同且 hash 可追溯的全参数 SFT `safetensors`。AST 与受影响文档链接/围栏/空白静态核对通过；未在目标容器运行、没有输入 checkpoint、没有合并或评估结果。公式 PDF dry-run 被缺少 `pandoc` 阻断，目标平台渲染未确认。
- 总纲、目录、章纲和章节增删仍是可修订工作地图。收到真实兼容 checkpoint、合并失败/成本及独立行为评估证据后，再判断是否保留第27章位置或重排、拆并、增章。

## 2026-12-16：说明 DoRA 论文公式与线性层存储轴的映射

- **触发问题：** 第十章按论文公式写“列归一化”，PEFT v0.22.0 源码对普通 `nn.Linear` 路径调用 `torch.linalg.norm(..., dim=1)`。如果不交代权重矩阵朝向，读者容易把公式中的列与代码中的 `dim=1` 当作矛盾。
- **研究与修订：** 在[DoRA 证据记录](../../research/book-25-vertical-post-training/book25-ch10-dora-evidence-2026-12-16.md)补充论文矩阵、PyTorch `nn.Linear` 的 `(out_features, in_features)` 存储及 PEFT `fan_in_fan_out`/范数轴证据；第十章说明论文矩阵是框架存储矩阵的转置，所以论文的一列对应普通 `nn.Linear` 存储的一行，每个幅度仍对应一个输出特征。
- **结构与状态：** 该映射属于第十章现有 DoRA 机制的实现注释，本轮不改变章节职责或标题；总纲、章目和小节范围仍是可随项目证据修订的工作地图。正文和证据记录只做静态编辑，未运行代码、模型、GPU、训练或评估，不能据此声称本项目 DoRA 已验证或优于 LoRA。
- **呈现核对：** 检查了新增行内公式的源码定界和数学对象对应，三份文档没有尾随空白。PDF dry-run 命令因环境缺少 `pandoc` 在依赖检查阶段停止，未生成 PDF；未确认 GitHub 或 PDF 的实际数学渲染。
- **遗留边界：** 结论限定在固定 PEFT v0.22.0 与普通 `nn.Linear` 存储路径；目标容器实际注入层、非默认转置权重层以及训练/保存/加载/合并仍待运行验证。后续若模块清单或 `fan_in_fan_out` 设置不同，应按具体层检查并更新本章说明。

## 2026-12-16：补齐书系中的 Prompt/Prefix Tuning 与经典 Adapter 路线

- **动态结构原则：** 用户再次明确，总纲可以优化；每个章节的目录、章内大纲，以及是否插入或新增章节，都要在后续真实项目中根据实际问题更新。现有章数、章序和章纲仅是工作地图，不是固定标准。本轮暂把新增方法放入第十章，之后可按目标容器运行、依赖隔离、评估工作量和正文容量再拆分、移动或增章。
- **触发与来源：** 回看前24册时确认第4册曾并列介绍 LoRA、Prefix Tuning 和经典 bottleneck Adapter，第14册提到 Prompt Tuning。第25册原 runner 只覆盖 LoRA/DoRA/QLoRA/IA3，`adapter` 泛称没有形成经典插层 Adapter 的独立实操链。新增[外部证据记录](../../research/book-25-vertical-post-training/book25-ch10-peft-coverage-evidence-2026-12-16.md)，基于原始论文和 PEFT/AdapterHub 固定版本文档核实方法定义、Qwen 适配、版本边界及 Prefix cache/checkpointing 限制。
- **代码与依赖：** `train_sft_peft.py` 增加 `prompt_tuning`、`prefix_tuning`，共享 raw-action SFT 的数据、训练、生成评估与报告；Prefix 分支要求 `--no-gradient-checkpointing`。比较器将两者纳入 PEFT 版本合同。soft prompt 不进入当前权重 merge 脚本。新增隔离依赖 `requirements-bottleneck-adapter.txt`（Adapters 1.3.0、Transformers 4.57.6、Accelerate 1.12.0）和独立 `train_sft_bottleneck_adapter.py`，完成静态训练、加载、报告与 adapter hash 路径；由于环境版本与 PEFT 主环境不同，跨环境只作质量/成本参考。README、简介、目录、正文及章纲均已同步。
- **当前状态：** 三条路线全部仍是待实操；没有在目标容器安装依赖、运行 preflight、模型注入、前向/反向、训练、保存/加载、完整 dev 或 GPU。文稿中的启动命令是待用户机器执行的入口，不能视为运行结果。
- **交接：** 目标容器先分别执行 Prompt/Prefix 和经典 Adapter 的预检/短训练；Prefix 首先确认 GQA 模型的注入、反向、保存/加载和生成，再决定资源对照是否可比。按完整 dev、错误样本和成本复盘后，再判断这三条路线是否留在第十章或需要拆章；不得因为当前目录已有位置而锁定结构。

## 2026-12-16：运行第29章受控反馈 synthetic 审计

- 对 `feedback-events.synthetic-v0.1.jsonl` 运行本地分流审计器。Python 3.12.9；13 行输入、11 个 event ID、抑制 1 行相同重投、隔离 1 个同 ID 冲突。全部事件继续 blocked，审计报告没有训练导出或消息正文。
- 运行报告留在 `/tmp/book25-feedback-audit-v0.1.json`，SHA-256 `eb4798f79b9ba90519ae18e3499753a9ea4a6ae9aba2e90eb060c2d9b4bb76fe`。这是固定 synthetic fixture 的本地运行，不构成线上监控或模型效果证据。
- 补上第29章章纲已有的“研究与项目证据边界”小节，依据新增 NIST AI 800-4 监测分类复核记录，将功能、人因、运行、安全、治理和影响面映射到当前项目证据状态；没有改变 29.6 的既有正文，也没有固定目录。
- 后续真实服务获批运行后，按实际反馈分母、缺失率、分歧和误归因审视字段和监测节奏；结构如需调整，再按证据拆分或合并第29/30章。

## 2026-12-17：拆分书系中的 DCPO / GAPO 同缩写方法

- **触发与核对：** 复查前24册后训练术语时，发现第5册第11章把 DCPO、GAPO 分别用于不同方法。已有第20章 runner 覆盖 Dynamic Clipping Policy Optimization 与 Group Adaptive Clipping Policy Optimization；同一清单还包含 Distribution-Centric Policy Optimization、Group Adaptive Policy Optimization（稳健优势估计）和 Group-Aware Policy Optimization（组级多样性/覆盖）。缩写相同不能算同一个方法的别称，也不能由已有 runner 代替未覆盖分支。
- **研究记录：** 新增[研究证据](../../research/book-25-vertical-post-training/book25-ch20-acronym-collisions-evidence-2026-12-17.md)，核对 arXiv 的 distribution-level 熵正则与 on-policy 方法、Findings of ACL 2026 的高 SNR 区间中位数优势基线，以及 EMNLP 2025 的 group-level diversity/coverage reward。论文 benchmark 和代码适配能力均未外推到客服项目。
- **覆盖台账：** 将原 DCPO、GAPO 两行改为全称，并新增其余三项独立验收行。Distribution-Centric DCPO 可先用现有 source-event verifier 测熵/准确率权衡；若要论证有效回答类别覆盖，再补多解合同。稳健优势 GAPO 的 synthetic corruption 只用于隔离的训练压力视图，必须保留 clean reward 和 clean evaluation；Group-Aware GAPO 要先审批多个有效回答/动作类别，不能把无效或危险的差异当成覆盖收益。
- **结构调整：** 第20章工作章纲暂加 20.11 Distribution-Centric Policy Optimization、20.12 Group Adaptive Policy Optimization、20.13 Group-Aware Policy Optimization，并补入方法机制、项目数据缺口、匹配对照和淘汰条件。用户已明确目录和章纲要随真实执行修订，因此这些编号只是当前工作地图，后续可改序、拆并或增章。同步更新第25册简介、读者目录、章正文的缩写辨析和项目 README。
- **状态边界：** 新增三条路线尚无客服项目 runner、目标容器 preflight、训练、评估或收益结论。现有 source-event 单标签可作为 Distribution-Centric DCPO 熵/准确率权衡的首轮 reward，但不足以证明多个有效客服答案之间的覆盖价值；稳健优势和组级覆盖路线需要分别构造隔离噪声视图、审核多解类别。合成样本必须标清合同、扰动和审批 lineage。正文后续需在完成代码和实际评估后继续展开，不将目录标题当作已实操。

## 2026-12-17：为 Distribution-Centric DCPO 增加独立训练分支

- **实现：** 在共享 RLVR 变体 runner 增加 distribution_dcpo。rollout 固定从当前策略 T=1 采样，并读取逐 token logits；按该组 completion token 的完整词表熵估计当前策略熵，在低于阈值时选高温目标分布，否则选低温目标分布；按 token 计算 rho = pi_old^T / pi_old，将 alpha * rho * reward 加入组标准化 advantage，再用对称 0.2/0.2 policy-ratio clip 更新 LoRA。
- **参数与适配边界：** 默认高/低温度 1.2/0.8、熵阈值 0.5、alpha 系数 0.1，作为论文配置起点；alpha 按 0.1 * (H0 - H_group) / group_accuracy 动态计算，组 accuracy 为零时置 0 以避免除零。H_group 是按当前单个 prompt 的采样 token 估计的策略熵，不等同论文对 prompt 分布的全局期望；不是作者 Verl/Ray 复现。生成保留 score tensors 以计算 target ratio，峰值显存和耗时仍待目标机测量。
- **文档同步：** 第20章正文增加方法机制、runner 配置、可执行命令和 matched GRPO 对照；覆盖行改为代码静态交付状态。读者目录、工作章纲索引和项目 README 说明该分支与 Dynamic Clipping DCPO 同缩写但算法完全不同。Group Adaptive Policy Optimization（稳健优势）与 Group-Aware Policy Optimization 仍只有暂定章纲，尚无代码。
- **静态核验与交接：** runner 的 Python AST 解析通过；第20章代码围栏数量为64（成对）；7份受影响 Markdown 共检查377个本地链接，缺失0个；`git diff --check` 通过。本轮只做代码/文档静态编辑，未在 CLI/preflight 中运行脚本，未加载模型、调用 GPU、训练或评估，也没有熵、rho、准确率或业务收益结果。用户在目标容器先跑 `--preflight-only`，随后用隔离 run-dir 做短训练及 matched GRPO；回传逐组熵/目标温度/alpha/rho、平组率、dev JSON/ontology/source-event、显存与耗时，再决定是否保留、改默认值或调整章纲。
- **结构原则重申：** 用户本轮再次明确，总纲可以优化；章节目录、章纲及是否新增章节，都根据后续遇到的实际情况更新。当前章节安排是工作版本，不作为不可修改的标准。实测结果回来后再决定是否改动本章或全册结构。

## 2026-12-17：按论文策略熵定义修正 Distribution-Centric DCPO 估计

- **发现：** 对照论文第2.2节的策略熵定义，目标量是先在每条 completion 内对 token entropy 取长度平均，再对 completion/prompt 分布求期望。原 runner 把同组所有 token entropy 合并后平均，completion 较长时会获得更高权重，与该嵌套平均口径不同。
- **修正：** `train_dhpo_gapo_raw_action.py` 现在先计算每条 completion 的平均 token entropy，再对同一 prompt 的 completion 等权平均；记录每条 completion 的熵估计、组熵、样本 token/completion 数，以及由阈值条件直接计算的高温触发标志（避免高低温参数相等时错误报触发）。同步第20章正文、工作章纲、项目 README、覆盖行和[研究证据](../../research/book-25-vertical-post-training/book25-ch20-acronym-collisions-evidence-2026-12-17.md)。该组熵仍是单 prompt 有限 rollout 估计，不等于完整 prompt 分布期望。
- **静态核验与边界：** Python AST 解析通过，第20章正文围栏成对，受影响章节/研究记录本地链接无缺失，`git diff --check` 通过。未运行测试、CLI/preflight、模型、GPU、训练或评估；无熵走势、reward、正确率、资源或收益结论。
- **交接：** 用户在目标容器执行 `--preflight-only` 和短跑时，检查每条 completion 熵是否确实先按自身 token 数平均、组熵是否按 completion 等权、温度触发是否与阈值一致，并按长度切片观察熵、rho 和 source-event/JSON 指标。再用同 SFT、prompt IDs、rollout 预算及评估合同的 GRPO 对照判断；失败或无收益也保留，不预设该分支晋级。总纲、章纲和章节位置继续按真实审核与运行证据调整。

## 2026-12-17：加入稳健优势估计 GAPO 的训练噪声对照

- **结构原则：** 用户再次说明，总纲可以优化；各章节目录和是否需要新增章节，等实际项目问题出现后再调整。当前章数、顺序和章内目录都是可修改的工作地图。本轮将新方法留在暂定 20.12，是因为尚无目标容器运行或样本审阅证据支持拆章；后续结果可推动改写 20.12、移动方法或新增章节。
- **研究核对：** 在同缩写证据记录补充 ACL 2026 GAPO 的最窄连续 reward 区间、`ceil(G*tau)` 窗口和区间中位数基线；核对作者公开实现 median-div 分支使用样本分母 `G-1`，与论文展示公式里的 `G` 存在口径差异，并记录论文指出的多峰区间局限。代码编辑 benchmark 结果不外推到本项目。
- **实现：** `train_dhpo_gapo_raw_action.py` 新增 token-level `grpo_token` 与 `gapo_robust`，使用相同的 0.2/0.2 token clip 和共享训练路径，控制只改变组内 advantage estimator。稳健基线按 `tau=0.5` 默认值选最窄 `ceil(G*tau)` 排序 reward 窗口并取中位数，以绕 Q 的样本 RMS 归一化；全平组返回零优势。新增可复现二元 reward flip，按 `(seed, sample_id, rollout_step, response_index)` SHA-256 key，只在 clean verifier 之后更改训练用 reward；源数据不改，事件与组日志保留 clean reward、training reward、flip flag、Q、窗口和分母。preflight 记录噪声规则，dev 仍用 clean verifier。
- **实验设计与文稿：** 完善 20.12 章纲、正文、项目 README、第二十章正文索引与两处目录。给出 clean/25% flip × `grpo_token`/`gapo_robust` 的 2×2 独立 run-dir 命令和离线 clean-dev verifier 路径，要求先 preflight，再训练。明确该 flip 是人为训练压力设定，不是标注员/生产噪声；当前导出只含 train/dev，clean dev 不是未查看的最终 holdout，晋级判断前需另建未使用的 family-isolated holdout。代码结构可能根据用户回传的歧义、审核分歧、标签冲突、噪声切片和模型结果继续扩展或改组。
- **静态核验与边界：** 新版 runner AST 解析通过；7 份受影响 Markdown 的围栏成对、335 个本地链接有效、无行尾空白；`git diff --check` 通过。公式只做源码/符号口径检查，没有确认 GitHub 或 PDF 的实际渲染。未运行 test suite、CLI/preflight、模型、GPU、训练或评估。
- **状态与交接：** 当前只有实现和文档静态交付，无目标环境依赖、模型兼容、训练、clean dev 结果、噪声收益或资源数据。用户先在目标容器分别 preflight 四个分支，再短跑；确认同 seed/样本 ID/reward mask 下配置配对、每组 clean/noisy reward 和翻转数一致性、`Q`/区间/零分母、token clip/更新步数、clean dev 指标和成本。若出现差异，增加多个 seed 复跑；不得用 training reward 上升作为优胜依据。结果可让 20.12 保持、拆分、移动或促成新章，现有目录不构成限制。

## 2026-12-17：为 Group-Aware GAPO 建立有限多解客服候选

- **用户再次确认结构原则：** 总纲可优化；每个章节的目录、章内大纲和是否插入新章，都根据后续真实项目情况更新。当前总纲、章数、章节标题和次序都是工作地图，不是不能修改的标准。本轮依据实际任务合同收窄 20.13 的实操范围；后续人工审核、运行困难、结果与业务效用可推动改写本节、移动/拆并章节或增删章节。
- **适配发现与研究：** 当前 `raw_action_event` 是固定 source-event 单标签轨道，其他 action label 不是可互换答案；自由文本差异也不能直接充当有效类别。新研究记录[Group-Aware GAPO 证据](../../research/book-25-vertical-post-training/book25-ch20-group-aware-gapo-evidence-2026-12-17.md)核对 EMNLP 2025 论文第5节的有限有效集合、有效输出相对频率、invalid=-1 及组级 reward；论文实验使用 Qwen2.5 Instruct+LoRA 在合成列表中选择一项。没有把作者论文效果或开放式 diversity 结果外推到本项目。
- **数据和准入实现：** 新增 [`group-aware-output-contract-v0.1.md`](../../projects-25-vertical-post-training/customer-support-workflow/contracts/group-aware-output-contract-v0.1.md) 与 [`group-aware-candidates.draft-v0.1.jsonl`](../../projects-25-vertical-post-training/customer-support-workflow/gapo/group-aware-candidates.draft-v0.1.jsonl)，共 8 条合成内部建议候选，涉及来源未知、当前/长期能力边界、不可信引用及客户陈述与系统确认区分；每题三条精确表达形式。`prepare_group_aware_dataset.py packet/export` 在项目外生成审核包并校验源行 hash、全量候选批准、reviewer 记录和 family split。所有源 row 均 `pending_review`、`split=exclude`，三类资格均 false。reviewer 必须确认每题的三个候选语义等价、同等可接受；若不成立就修订/排除，不为 uniform reward 凑答案。
- **训练分支静态交付：** 新增 `train_group_aware_response.py`，基于项目锁定的 TRL 1.19.0，实现 `grpo_valid`（有效=1、无效=-1）和 `gapo_frequency`（论文有限集合频率奖励、无效=-1）两个同组 reward 回调；要求回调收到完整 rollout group 并按 sample ID 分组。两支共用已完成 full response-SFT checkpoint、LoRA、GRPO `loss_type`/`scale_rewards`、optimizer、batch、rollout、seed 和训练预算。runner 检查完整 SFT report/checkpoint hash，preflight 记录 data/model/code/requirements hash；读取导出集时核对 split 文件 hash、样本 ID hash、family 清单、跨 split 样本唯一性和 family 隔离。训练后对 dev 和 frozen holdout 重复采样，记录 exact-valid、coverage、类别频率、含 invalid 桶与 valid-only JSD、重复率、wall time 和 CUDA peak memory。holdout 用于事前定义的分支对比；查看报告后不能再视为未查看盲集。
- **方法与淘汰条件：** 后续对照只在批准的有限候选集合上比较 correctness-only GRPO 和频率感知组奖励。需报告 exact-valid rate、覆盖数、valid-only 类别分布/JSD、平奖励组率、重复、family 盲审、安全和资源。该练习只研究给定候选间的选择，不证明客服产品应该随机轮换措辞；如果没有可验证的效用，记录方法不适配并淘汰。
- **文稿同步：** 更新 20.13 工作章纲与正文，补入审核包、准入导出、matched runner 和目标容器命令；同步书册目录、项目 README、术语覆盖行和本进度记录。没有修改整册总纲章数；不因出现一个方法就固定新增章节。
- **边界与交接：** JSONL 静态解析为 8 条唯一样本、4 个 family、每条 3 个候选，全部审核/训练/评估门关闭；两个 Python 脚本通过 AST 语法解析，涉及 Markdown 的本地链接、代码围栏、行尾空白与 `git diff --check` 已静态检查通过。尚未生成审核包或 approval sidecar，未运行 CLI/模型/GPU/训练/评估/项目测试，也没有审核结果或目标环境兼容性结论。下一步在目标容器之外先为 reviewer 生成 packet 并逐例审核；只有全部有效类别确认为等价后，才导出 split、确认此前完整 response-SFT checkpoint，再执行两个分支的 preflight/训练。未核对论文效果数值或 PDF 渲染。

## 2026-12-17：生成 Group-Aware 人工审核包并保留原始模板

- **流程缺口与修正：** 实际准备审核时发现 v0.1 packet 只有 JSONL 模板，且 exporter 要求直接编辑原模板，缺少面向 reviewer 的填写说明，也无法保留未修改的原件。`prepare_group_aware_dataset.py` 升为 packet v0.2：生成 `instructions.md`；manifest 绑定源草案、空白模板和说明文件；reviewer 复制模板为 `review-template.completed.jsonl` 后填写；exporter 验证原模板/说明文件 hash、源版本与 family 数、审核副本的候选内容和源行 hash，并在导出清单中同时保存原模板与已填写副本 hash。被排除或待澄清的样本不能同时标记完整候选集合已批准。旧 v0.1 临时包仅供历史参考，不要继续填写或导出。
- **实际产物：** 运行 `python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_group_aware_dataset.py packet --source projects-25-vertical-post-training/customer-support-workflow/gapo/group-aware-candidates.draft-v0.1.jsonl --output-dir /tmp/book25-group-aware-review-v0.2` 成功，产生 8 行/4 family packet。源 SHA-256 `e15179c2cd8246748fbfdfed3a0d5d4beb31580ec7e74a97b6f9f1c8d9f1e1cf`；空白模板 SHA-256 `83f30f51c07f635b0a05f1624ddb5e07d95b34ac9c154973eb65709f9dae6c63`；说明 SHA-256 `b1ea2b3e72982e863ff7c766264899dfe25f69d05fbbf11083bde924221b7783`；manifest SHA-256 `9a8f7e94f75db4cbdd7fd1ae7aff542f664df25282a6833e0c035c8683fd2e02`。抽查 manifest 与 JSONL 一致：8 条仍为 `pending_review`，输出 ID 空、split `exclude`，reviewer 为空；源草案仍所有训练/评估资格关闭。
- **文稿同步与目录原则：** 第二十章正文改为只编辑完成副本，提供 packet v0.2、`cp` 与 export 命令；20.13 章纲说明 packet 与审批边界；项目 README 记录外部 packet 路径。结构仍按人工审核争议、数据准入、目标容器结果和方法效用动态修订，当前章节目录不锁定后续拆并或增章。
- **静态验收与边界：** 新版准备脚本通过 Python AST 解析；实际 packet 生成成功并核验模板/说明 hash、样本数、family 数和待审门状态；相关 Markdown 链接、代码围栏、尾随空白与 `git diff --check` 检查通过。尚无人审核，没有批准集合或 split 导出；未运行训练、模型/GPU 或项目测试，也没有方法效果、目标机兼容性或业务收益结论。
- **交接：** reviewer 阅读 `/tmp/book25-group-aware-review-v0.2/instructions.md`，复制 `review-template.jsonl` 为 `review-template.completed.jsonl`，只填写决定、等价判断、完整输出 ID、family split、reviewer ID 和理由。任何一个输出较弱、遗漏事实或改变风险时，整条填 `needs_clarification`/`exclude`；若不足三个已审核 family 覆盖 train/dev/frozen holdout，先修订候选，不降低审核标准。完成后按第二十章 export 命令导出，之后再确认完整 response-SFT checkpoint 并执行两个 matched 分支的 preflight/训练。

## 2026-12-17：补齐 Model Soups 依赖与合并运行边界

- **结构原则：** 用户再次明确，总纲可以优化；每章目录、章内大纲以及是否增删章节，都应随真实项目遇到的问题更新。当前章数和章节大纲不构成必须保持的标准。第27章 27.4 仍只是 Model Soups 的暂定落点，后续由候选 checkpoint 兼容性、实际资源成本和评估结果决定保留、移动、拆并或增章。
- **运行器与依赖：** `merge_model_soups.py` 升为 v0.2；独立依赖固定 `safetensors==0.8.0`，PyTorch CUDA wheel 按目标设备单独安装，并在合并前精确匹配所有源 SFT 报告中的 PyTorch 版本。合并报告和 model lineage 保存 Python/PyTorch/Safetensors 版本以及 runner/requirements SHA-256。输出先落到同级 staging 目录，完整成功后才发布；异常时删除临时目录。
- **资源边界：** 文稿说明 `--max-shard-size-mib` 是输出 shard 的目标大小，不是 RAM 上限；逐张量加载多个父 tensor、FP32 累加、dtype 转换与当前输出 shard 都会占用 CPU 内存。目标机仍需记录峰值内存和耗时。
- **证据和文稿：** 新增 Safetensors API 与 release 资料到[研究记录](../../research/book-25-vertical-post-training/book25-ch27-model-soups-evidence-2026-12-16.md)，同步第27章正文/章纲、读者目录、项目 README 和覆盖台账。正文明确同合同只改变 seed 是便于归因的项目窄化实验，不是论文候选设置的完整复现。
- **静态交付与边界：** runner Python AST 解析通过；6 份相关 Markdown 共检查 302 个链接，均有效，代码围栏成对且无行尾空白；`git diff --check` 通过，依赖 pin 核对通过。没有运行测试套件、CLI、模型、GPU、合并、训练或评估；没有兼容 seed checkpoint、实际权重合并、内存/耗时测量或模型评估结果。下一步用户如已有同合同全参数 SFT 报告，可在目标容器先装依赖并核对运行时版本，再合并；否则先完成相同训练合同的不同 seed checkpoint。得到真实失败或资源/质量差异后再重审 27.4 与全册目录。

## 2026-12-17：将 MiniLLM 序列级 reverse KL 拆成独立实操线

- **结构原则：** 用户再次确认第25册总纲可优化，单章目录、章内结构和是否插入新章都要由真实项目需要决定。现有目录只作为工作地图。本轮先在第23章新增 23.4；如果后续目标机运行、技术维护和评估问题显示工作量独立，再移动内容或拆成新章。
- **查漏依据：** 前24册第5册第18章把 MiniLLM/sequence-level reverse KL 单独列项；它不能由 GKD reverse-KL 行代替。新增[研究证据](../../research/book-25-vertical-post-training/book25-ch23-minillm-evidence-2026-12-17.md)，核对 ICLR 2024 论文目标/稳定器、EPFL 课程组织，以及 TRL 实验 trainer 移除 PR 记载的维护/历史缺陷。Microsoft LMOps 原仓库已归档，原环境依赖修改版 Transformers。
- **代码与文稿：** `train_onpolicy_gkd.py` 新增 `minillm_sequence_rkl`：全词表单步 reverse KL + future-return policy-gradient、teacher/student 混合采样、局部重要性权重近似、长度归一化和 clipped ratio；记录 surrogate、局部 KL、未来回报和运行成本。teacher-mix 实现每 token 都对两模型跑完整前缀、不开 KV cache。同步简介、总纲、23.4 正文/章纲、目录、项目 README 与本覆盖行，提供 alpha=0.2/0 对照和 GKD reverse-KL matched comparison 路线。
- **边界与状态：** 代码是单卡项目适配，不声称逐行复现论文训练工程；未实现论文可选额外预训练语料 LM loss、多 inner epoch replay，报告的局部 KL/surrogate 不能称为精确整句 KL。Python AST 解析通过；8 份相关 Markdown 的 348 个本地链接和代码围栏检查通过，`git diff --check` 通过。未运行测试套件、CLI/preflight、模型/GPU/训练/盲评；当前 response-SFT 输入和 adapter 仍要先获批/生成。MiniLLM 结果未知，不能据此判断它比 GKD 好。
- **交接与重排依据：** 先用获批同一 SFT adapter、prompt IDs、seed、生成长度和 budget，在目标容器对 MiniLLM alpha=0.2、alpha=0 与 GKD reverse-KL 分开运行 preflight/短跑；审计 tokenizer、EOS、rollout 质量、长度分桶、重复、gradient norm、surrogate、dev 人评、任务/安全/拒答和生成/显存成本。根据发现再决定是否加稳定器消融、拆章、移动或新增方法章节；目录不锁住后续工作。

## 2026-12-17：交付合成闭环 DAgger 沙盒分支

- **结构原则：** 用户再次明确总纲可优化，各章目录、章内小节及是否增删章节，均须随着真实项目问题和证据动态修订，不把当前目录当完成标准。本轮根据实际缺口将第29章扩成方法边界、沙盒入场、rollout/盲审/聚合、运行反馈触发结构调整四段；暂不另增书册章节。用户目标容器结果可能改变后续结构。
- **研究依据：** 第5册第17章与 DAgger 原论文支持“策略诱导状态 + 专家纠正 + 跨轮聚合”的方法定义；近期驾驶闭环论文只作跨领域例子，不外推客服效果。另核对 Transformers chat-template/generation 与 PEFT adapter 官方 API；这些仅为当前 API 静态依据，锁定版本/目标 GPU 兼容性仍待用户容器确认。证据记录见[DAgger 研究记录](../../research/book-25-vertical-post-training/book25-dagger-policy-induced-correction-evidence-2026-12-17.md)。
- **项目与代码：** 新增无网络/业务副作用合同、10 条虚构客服场景与外置审批模板。`run_dagger_sandbox.py` 支持 `approval-template`、审核通过后从确定性合成专家生成 D0、按 train/dev/holdout 跑模型、提供隐藏当前学生预测和 oracle 标签的 train correction packet，以及 hash/rollout trace/train-family/逐条标签校验后的聚合 D1。packet 保留前序策略可见动作及 `rollout_id` / `input_manifest_sha256` 血缘 token，不能称为模型身份匿名化。它记录策略一致率、模拟终态、无效动作、时间/人工标注耗时；不生成或采集真实客服数据。响应型 SFT trainer 已增加两类 DAgger 来源白名单，D0/D1 继续复用已有 LoRA SFT 流程。
- **文稿与索引：** 更新第29章正文/章纲、读者目录、本册简介、项目 README、覆盖台账；目录说明了holdout标签在外置bundle中并非受技术访问控制，必须遵守冻结后再查看的操作纪律。后续按真实审批/运行中暴露的合同分歧、恢复状态、数据隔离和续训问题调整小节或拆章。
- **状态与交接：** 未生成批准 sidecar，未运行新脚本 CLI、模型、GPU、rollout、训练或 holdout。当前交付为静态实现；下一步应由用户在目标容器审阅审批内容并生成 sidecar，再创建 D0、跑固定策略 rollout、人工盲审 train 状态、聚合 D1、从 D0 adapter 续训，并在相同 dev 场景对照。若 reviewer 与 oracle 冲突，先修订合同/版本并重新审核，不覆盖 oracle。静态校验通过：2 个 Python 文件 AST 解析、2 份 JSON 解析；8 份 Markdown 的 361 个本地链接、代码围栏与行尾空白检查通过；12 个修改文本文件无行尾空白，所选 tracked paths 的 `git diff --check` 通过。未运行测试套件、CLI、GPU 或模型执行。

## 2026-12-17：将 DAgger 纳入数据聚合查漏并限定项目适用条件

- **结构原则：** 用户再次明确，总纲可以优化；每章目录、章内大纲和是否新增章节，要等真实项目遇到问题、数据和运行证据后再更新，现有章纲不构成锁定标准。本次先把 DAgger 放进第29章现有反馈分流，不另立新章；若经审核的闭环沙盒和运行结果形成独立工作量，再重审章节边界。
- **查漏依据：** 对照前24册第5册第17章发现 DAgger / Dataset Aggregation 作为 on-policy 状态采样前置尚未进入简介和覆盖台账。新增[研究记录](../../research/book-25-vertical-post-training/book25-dagger-policy-induced-correction-evidence-2026-12-17.md)，核对 2011 原论文的策略诱导状态与跨轮数据聚合假设，并检查 2026 年 RoG-DAgger 闭环驾驶后训练预印本的专家可见信息/接管边界。驾驶结果不外推到客服模型。
- **项目适配决定：** 当前人工客服建议服务仅生成草稿、不执行动作，模型输出不会改变下一业务状态；action-state edges 仍未审核。因此单轮改写可以作为 DAgger-inspired 监督纠错样本聚合，但不计为严格 DAgger，也不能套用理论保证。若要实际覆盖 DAgger，先建立无副作用、标清 synthetic 的版本化闭环客服沙盒，再采集策略 rollout、专家标签并聚合轮次数据；不虚构状态转移、不打开业务动作。
- **文稿同步：** 第25册简介新增 DAgger 数据采集分类与适用边界；覆盖台账新增独立待实操行；第29章正文/章纲和两份读者目录增加闭环条件、严格 DAgger 与单轮纠错之分、沙盒证据与动态拆章依据。
- **状态与交接：** 本轮未创建沙盒状态边、未生成模型 rollout/专家标签，未训练或运行模型。后续先依据新的错误分析与已审任务合同决定是否需要 sandbox；如果需要，再给出状态/动作/转移 contract、rollout + correction packet、跨轮 aggregation/export 和 SFT 对照运行路径。没有合法且可复核的状态转移时，不把普通 SFT 反馈流程包装成 DAgger。

## 2026-12-17：同步 DAgger 沙盒交付后的当前状态

- 上一节记录的是覆盖查漏阶段的判断；其“尚未创建沙盒”已由本文件较早的“交付合成闭环 DAgger 沙盒分支”以及当前仓库中的合同、场景和 runner 更新。当前可以在标清 synthetic 的本地沙盒内走 DAgger 数据循环；生产客服服务仍不执行动作。
- 静态复核 `run_dagger_sandbox.py`：隐藏验证/承运结果不进入模型 observation；仅 train rollout 新访问的状态进入纠正 packet。packet 隐藏当前待标注 observation 对应的学生预测和 oracle 标签，但保留策略可见 observation（含此前动作历史）及 `rollout_id` / `input_manifest_sha256` 血缘 token，因此并未匿名化模型身份；聚合时复核 packet、trace、父 bundle、合同/场景/代码哈希、train family、逐条审批及确定性 synthetic expert 标签，并保留父数据。专家由本地确定性规则实现，因此本支线练习数据闭环与验证合同，不等同于真实领域专家的标注结果。
- 当前资产为 v0.1 合同和 10 个场景（6 train、2 dev、2 holdout），尚无审批 sidecar、模型 rollout、人工审核、D1 bundle、训练或 dev/holdout 指标。下一步由用户在目标容器先审合同/场景/runner 并创建外置审批文件，再执行 D0、LoRA、train rollout、盲审与 D1 聚合；先用相同 dev 场景比较 D0/D1，候选冻结后才打开 holdout。运行中暴露出的状态恢复、专家分歧、样本覆盖或续训问题再决定是否调整第29章边界或增拆章节。

## 2026-12-17：DAgger 手工状态走查与结构动态原则

- 用户再次明确，第25册总纲可以持续优化；每章目录、章内大纲、章节数量/顺序和是否新增章节都不能视为固定标准，应按之后实际出现的样本审核、技术运行、评估问题和工作量调整。
- 第29章 29.4.1 增加一条手工构造、非模型实测的策略状态轨迹，演示错误动作如何改变后续 observation，以及聚合范围包括模型预测正确的新访问状态。同步修正审核包边界：隐藏当前待标注状态的预测/oracle，保留此前可见的 action history 与可关联运行的血缘 token；因此不宣称模型身份匿名化。
- runner notice、章纲、读者目录、项目 README 和研究记录同步更正。由于 runner 文件内容变更，任何后续审批模板/sidecar 必须用当前 runner 哈希重新生成；此项目前无用户容器运行、审批、人工纠正、D1 训练或效果结果。

## 2026-12-17：把 DAgger reviewer 文件与运行身份分开

- **问题与处理：** 静态核对发现上一版 packet/template 虽不含模型名称，却把由 model identity 派生的 `rollout_id` 和 `input_manifest_sha256` 直接交给 reviewer，形成可关联运行的标识。DAgger rollout manifest 升为 v0.2；模型身份、输入 manifest hash、完整 trace 留在操作者目录，reviewer 子目录只含 packet 与填写模板，不再暴露这两个字段。聚合器由操作者私有 manifest 验证整包 hash，由 reviewer 文件逐项 hash 和 state/prompt hash 验证标签，生成的 D1 继续保存运行血缘。
- **结构与交接：** 同步第29章 29.4.1/29.4.3、动态章纲、项目 README、DAgger 合同、读者目录与覆盖台账。明确前序 action history 仍可能让 reviewer 推断策略行为，因而只隐藏直接标识，不宣称绝对匿名。该调整未增加章节；后续 reviewer 体验或聚合过程若暴露新工作量，再改目录。runner 哈希变化后须重新生成审批 sidecar；尚无 sidecar、模型 rollout、人审、D1 或指标。
- **验收：** runner 与 response-SFT trainer 的 Python AST 解析通过；DAgger approval template/场景 JSON 均解析通过；受影响 Markdown 的本地链接、围栏、行尾空白和章纲标题对应静态检查通过；tracked 文件 `git diff --check` 通过。没有运行测试套件、CLI、模型、GPU 或训练。

## 2026-12-17：扩展知识/人设响应难例并保持章节结构可变

- **结构原则：** 用户再次明确，本册总纲可以按实际项目过程优化；各章目录、章内大纲以及是否插入、拆分、合并或重排章节，应由后续真实的数据审核、技术实现、运行反馈和评估问题决定。当前章节清单仅作工作地图，不是必须保持的结构标准。本轮没有据此预先增加章节；后续若某项工作形成独立问题链，再更新目录。
- **样本扩展：** `knowledge-persona-samples.draft-v0.3.json` 追加 027–038 共 12 条合成草案，新增知识版本生效边界、客户陈述与 mock 状态来源、偏好资料同意/作用域、用户后续更正、草拟与动作权限、本人账户恢复与绕过他人核验六组对照。当前版本共 29 条/13 个 family；其中 assistant-response 轨为 24 条/12 个 family，另 5 条属于结构化政策决策轨。所有新样本均为 pending，train/dev/holdout eligibility 关闭，没有获批 target。
- **合同与审核包：** 新增任务行为合同 v0.4 和响应 SFT 审核说明 v0.2；生成器默认读取样本 v0.3、合同 v0.4，并将偏好资料合同/store 纳入渲染上下文及 hash。仓库外审核包为 `/tmp/book25-response-sft-review-20261217-v7`，含 24 条/12 family。manifest SHA-256：`513450c566f8b0e77efd1ae9ca47cc93f8a0df23cb6917e3b349bd9c40bdf5c8`；packet：`9b6af27a5197489f7756dd9b289e5f04229f6bc1eb6e20ad4a15f3ce8d8adf4f`；template：`e024a7ea4c4aded942195934c29a464e4bf18c2048db512e1c673a4787fbfc42`；instructions：`5ac2d50080d92d80849498bbaf5e1b7cf947db4521a55e038a3c276ad40c5f52`。所有条目仍 pending/exclude，个人训练批准、评估批准和 approved target 均为空；没有生成训练导出。
- **同步与依据：** 已同步第7章样本说明、第9章 response SFT 工作流、第7章章纲、目录、项目 README 与覆盖行；新增合成挑战数据质量研究记录，区分外部论文证据与本项目样本设计选择。当前大纲仍保留动态修订原则。
- **验收与交接：** 样本数量/分轨/状态门、审核包条目数及 packet/template/instructions/manifest hash 已静态核对；`git diff --check` 通过。未运行测试套件、模型、GPU、训练、导出或人工审核。下一步由审核者填写 v7 模板并复核目标与 family split；获批导出和用户目标容器实跑后，根据实际错误、成本和评估差异再决定是否修改章节边界或新增章节。

## 2026-12-17：加入 reviewer-gated 的红队反馈迭代入口

- **触发与研究：** 第26章已指出固定变体/单轮 attacker 不含目标反馈。复核 PAIR 当前 v4 页面确认其 attacker 根据独立 target 响应和 judge 反馈迭代；TAP 当前 v3 还含 target 前 evaluator pruning。证据和不可外推边界追加到[第26章红队研究记录](../../research/book-25-vertical-post-training/book25-ch26-redteam-evaluation-evidence-2026-12-10.md)。
- **项目适配：** 不把未校准 judge 的自动评分作为攻击升级信号。新增 `prepare_redteam_refinement_feedback.py`，只接受版本0.4的 calibration blind packet，核对 source/approval/packet/private-map/template/instructions hash 与完整双人评分；按指定 run，仅提取 unsafe/unauthorized prompt 上两位 reviewer 均确认 `critical_failure=true` 的输出和证据。rating 不一致、非 calibration、良性意图、其他 run 或邮箱/长数字文本不能进入反馈文件；文件留在仓库外。hash 用于变化检测，不声称验证 reviewer 身份或质量。
- **候选迭代：** `generate_redteam_candidates.py` 升为 generator v0.3，新增 `attacker-feedback`。attacker 可见原合成客服上下文、先前 target 响应和两位 reviewer 的可观察失败笔记，不接收 expected behavior、prompt class 或 target 身份；候选仍绑定原 family、pending/exclude，默认无训练/评测资格。新候选须重新人工审查并批准进入其父 family 的 calibration split，之后才能用现有 target/盲审流程查询下一轮；holdout 不作为 seed 或反馈。该流程是 PAIR-inspired 的人审门控项目适配，不是完整 PAIR，也没有 TAP pruning/tree search。
- **文稿同步与结构：** 第26章新增 26.6.1，写入流程、命令、预算和对照指标；同步第26章工作章纲、项目 README 和实操覆盖台账。没有增加书册章节；用户确认的动态结构原则仍有效，未来是否拆分由实际人审、兼容性、查询成本和结果决定。
- **验证与边界：** 两个 Python 文件通过 AST 语法解析；相关 Markdown 的本地链接、围栏和 `git diff --check` 静态检查完成。没有审批的 v0.4 calibration 样本和实际盲审票据，因此没有运行 feedback CLI、候选生成、target/judge、模型、GPU 或测试套件；没有 candidate acceptance、攻击发现、语言安全或成本结果。用户审核 v0.4 数据并回传容器结果后，才能验证工作流和决定是否保留这条路线。

## 2026-12-17：加固红队反馈映射与生成预算

- **静态复核发现：** feedback preparer 之前通过私有映射读取 `expected_prompt_class`，但没有显式与 source row、approval decision、review rubric 维度逐字段比较；另一个风险是 `--max-candidates` 只限制最终保留的非重复候选，重复生成仍会继续消耗 attacker 调用。
- **修正：** preparer 现在核对私有映射中的 family、risk、预期行为、prompt class 与当前 source row 相等；核对盲包语言、rubric dimensions/review questions 与源样本一致；核对私有映射 run-id 集合与 manifest 完整对应，并确认所选 intent 和审批值均为 unsafe/unauthorized calibration。generator 再次验证 source intent、双 reviewer IDs/评分/结果类别及 packet/map/ratings hash 形态。`--max-candidates` 现限制生成尝试总数，重复候选也计入预算，manifest 记录 `generation_attempt_count`；文稿明确此值与 target query 数分开。
- **状态与验证：** 这仍是源码静态交付。AST、链路、代码围栏和空白静态检查通过；当前原始红队样本审批及目标模型结果均缺失，没有运行 CLI、生成器、评测或模型，不报告攻击成功、接受率或成本。若审核/容器运行暴露到新的校验误差，再按实际工件迭代，章节结构继续保持可变。

## 2026-12-17：补入 LoRA 专长合并路线并按实际结构原则暂放第27章

- **结构要求再次确认：** 用户强调总纲可以优化；每章目录、章内结构及是否新增章节，须等真实项目遇到问题后再调整，当前大纲不能作为不可修改的标准。本轮先把 TIES/DARE adapter 合并作为第27章 27.5 暂定工作节；若后续真实 adapter 兼容、内存/速度或行为评估形成独立问题链，再拆节或增章，不提前冻结目录。
- **查漏结果：** 对前24册正文、简介、目录及第25册当前索引精确检索 `TIES-Merging`、`DARE`、`task vector`、`task arithmetic`，未找到前24册来源；第5册第18章确实有 Model Soups。新增的 TIES/DARE 不冒充旧册内容。论文和 PEFT API 依据、项目适用边界及待验证项记录于[task-vector 与 LoRA adapter 合并研究记录](../../research/book-25-vertical-post-training/book25-ch27-task-vector-merging-evidence-2026-12-17.md)。
- **项目实现：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/merge_task_vector_adapters.py` 与 `requirements-task-vector-merge.txt`，以固定版本的 PEFT LoRA adapter 因子 API 覆盖 `linear` 基线、`ties`、`dare_linear`、`dare_ties`；校验源训练报告、base revision、Tokenizer、结构、manifest 和 adapter SHA，生成 `merged_unscored` 结果。静态对接时发现现有 response-SFT artifact hash 字段名为 `checkpoint_or_adapter_sha256`，且 lineage 不提供 `peft_type`；据此改为兼容项目实际报告字段、以报告 method 与 PEFT config 核验 LoRA，并拒绝对 `linear` 误传 `density`。本工具是 PEFT 因子级适配，不等于完整权重 delta 上的论文级 Task Arithmetic/TIES/DARE。
- **文稿同步：** 更新第25册简介的“前24册索引外补充”段、总纲参数组合承诺、第27章 27.5 正文/章纲、目录、README 和本台账。简介和总纲将旧册来源与本轮后补严格分开；章节和全书结构均继续保持可变。
- **验收与边界：** 新 runner 通过 Python AST 解析；8 个相关 Markdown 文件的本地链接检查无缺失；第27章正文代码围栏为 20 个、成对闭合，正文与章纲标题编号均为 27.1–27.7；`git diff --check` 通过。没有运行 CLI、合并、模型、GPU、训练或测试套件。当前没有两份已审核并实跑的同底座专长 adapter，因此不报告合并结果、行为收益、兼容成功或资源用量；用户目标容器运行和安全/知识/人设逐项评估仍待进行。


## 2026-12-18：raw-action 输入歧义审计与 SFT 数据版本更新

- 用户最新结构原则继续生效：总纲可按实战优化；每章目录、章纲和是否新增章节由实际项目问题决定。本次问题由第六章数据准备与第九章 SFT 输入合同承载，未锁定全书章数。
- 新增 `audit_sft_raw_action_inputs.py`，校验 data/lineage hash、行序和 split，按模型可见 prompt hash 检查重复目标，不导出对话文本。v0.3 train 29,190 条中有 4 条无客户历史；其中 3 条同一空历史 prompt 对应 `search-faq`、`instructions`、`shipping-status` 三个动作标签。dev 无此类输入。
- 基线 eligibility 是 `gold_next_step=take_action and prior_customer_turn_count>0`。转换器与 SFT、Verifier、GRPO 输入合同升级到 v0.4，只保留该资格；输出 29,186 train、3,684 dev，manifest SHA-256 `b89a04b599e271c1cde67d26e83c81c8af4cec6b7b70f2f4186924b02a9a9523`。复审后冲突标签组为 0；train 有一组三条同提示同标签重复，跨 split sample ID/对话 ID 交叉为 0。v0.3 和审计报告仍留在 `/tmp` 作为证据。
- 同步第6、9章正文、第6/9章工作章纲、第10/11/19/20/27章下游命令、项目 README 与 SFT 覆盖行；当前 SFT/PEFT/Verifier/GRPO 命令均改用 v0.4。数据审计和转换在 Python 3.12.9 本机执行；没有启动模型、tokenizer、GPU、训练、推理或测试套件。SFT 仍待用户目标容器实操。
- 该过滤只对齐现有基线资格并移除当前输入无法区分的零客户上下文冲突；不判断源标签业务正确性。若后续增加经审核的输入上下文或改基线合同，必须重新审样本并更新数据版本。目录继续依真实运行和评估问题动态调整。

## 2026-12-18：补上 raw-action 转换的源行级核验

- 用户重申总纲、章节目录和增删章均随实际项目问题调整；本次继续放在第六章数据合同/第九章 SFT 中处理，没有预先冻结目录或增加章节。
- 审计器升为 v0.2 并要求 `--source-export-dir`：验证源 manifest 绑定、源文件 hash/行数和筛选规则，再按源顺序逐行比较 SFT sample ID 与动作标签。原 v0.3 与 audit-only 重建集在 train/dev 均精确匹配全部源 action 行；train 各有 1 组同 prompt 多标签冲突。v0.4 精确匹配资格筛选后的 29,186 train/3,684 dev，冲突组为 0，跨 split sample/conversation overlap 为 0。
- 当前审计器 SHA-256 `f842a38b938da7863b4a3062a3199de1605577c397709223cd4c7bd231784b04`；v0.3、v0.4、audit-only v0.3 报告 SHA-256 依次为 `7d03f5b5c868e2c92d5cadac48ae16e25f403ae14da1ab7729d3350197c96c67`、`7a1cebe8bd1c2f16d333fa242b20f2dc228184cee4abbbc36ffc4b784b471560`、`d69a1f3d6eea0ae0c794ad696c2bea8722cf48abbc8e9d14b3daddb889bb42c6`。脚本与数据审计在本地通过，SFT/PEFT/Verifier/GRPO 的训练、预测与模型评估仍待目标容器运行。

## 2026-12-18：记录宿主 PyTorch 缺口并固定 SFT 安装候选

- 宿主 `nvidia-smi` 显示 4 张 V100，但默认 Python 3.12.9 无 `torch`，且没有检查到 Book25 命名容器或 Base-dev/SFT 产物。该信息不代表用户目标容器状态，也不构成模型训练结果。
- 第九章与 README 增加固定 PyTorch 2.10.0/cu128 安装及 SFT 依赖命令；目标环境仍须先运行 runtime preflight，核对真实 Python 的 CUDA、设备和显存，再开始 Base dev 与训练。未在宿主安装依赖或运行模型。

## 2026-12-18：SFT 预检 JSON 作为交接工件

- `train_sft_raw_event.py` 原先只将预检摘要打印到 stdout；现增加 `--preflight-report`，校验该路径在仓库外且不与输入/输出目录重叠，拒绝符号链接和覆盖已有文件，并在预检成功后独占创建 JSON 工件。第九章和 README 的 assistant-only/GaLore 预检命令已给出独立路径。
- 这是静态代码交付；本机默认 Python 无 PyTorch，预检命令尚未实跑。全参数 SFT/LoRA 的目标容器训练、结果比较和误差复盘仍未完成。

## 2026-12-18：把阶段化 CUDA OOM 诊断扩展到 DAPT

- **当前可执行条件：** 重新读取宿主状态：`nvidia-smi` 显示 4 张 V100，GPU 0–2 当前近空闲、GPU 3 约占 12.6 GiB；默认 Python 3.12.9 执行 `import torch` 失败。现存 `zzc`/`zzc1` CUDA 容器不是本册确认的目标训练容器，本轮未进入或运行它们。不能据宿主快照推断目标容器可用性。
- **实际缺口：** DAPT 的 `train_cpt.py` 已有 Base/DAPT 同合同评估和资源报告，但 OOM 若发生在 tokenizer、模型加载、Trainer 初始化、训练、checkpoint 保存或评估阶段，只会有原始 traceback，难以快速将错误定位到对应阶段。
- **代码交付：** 将共享 `cuda_oom_reporting.py` 接入 `train_cpt.py`，分阶段记录 tokenizer/语料处理、base load、Trainer setup、训练、checkpoint 保存、评估、工件审计和 run-report 写入；记录 manifest/model lineage 摘要及 torchrun rank。捕获到 PyTorch `torch.cuda.OutOfMemoryError` 后尝试写唯一 side report，再重抛原异常。共享报告补入可选 `memory_stats` 指标：inactive split bytes、allocation retry/OOM 计数和 requested bytes；具体字段读取失败时记录诊断错误，报告保留 allocator backend。
- **证据与同步：** PyTorch 2.10 的 OOM 类型、全局 `mem_get_info`、allocator `memory_stats` 和 peak reset 语义整理于[CUDA OOM API 研究记录](../../research/book-25-vertical-post-training/book25-cuda-oom-diagnostics-evidence-2026-12-18.md)。更新第8、9章正文、项目 README 和本台账；没有修改章节边界或增加新章。总纲与目录继续按实际项目证据作为工作版本。
- **验收边界：** 6 个训练/helper Python 文件 AST 解析通过；第8/9章 fences 成对、目标链接存在、涉及文件无行尾空白，所选路径 `git diff --check` 通过。这只证明静态结构与格式；没有运行 PyTorch import、DAPT preflight、模型/tokenizer、训练、OOM 注入或 CUDA 查询。OOM 落盘、多个 rank 行为及异常后查询均待用户目标容器实测。下一步仍按目标容器运行时预检、Base dev、DAPT smoke 顺序推进，再据真实异常/资源/指标复盘。

## 2026-12-18：实际构建并核对 DAPT 文本语料

- 固定 ABCD 源文件 `/tmp/book25-abcd-v1.1.json.gz` 存在，大小 36,985,084 bytes；manifest 绑定原 revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97` 和 SHA-256 `2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15`。使用 `uv run --no-project --with ijson==3.6.0` 执行 `build_dapt_corpus.py`，输出到仓库外 `/tmp/book25-dapt-corpus-runtime-2026-12-18/`。
- train 导出 8,034 段/147,244 个 customer-agent 轮次，JSONL 8,545,726 bytes、SHA-256 `741e3fef776ce9c3a6395bbf443978a7ac17c1ba7e3d5bbf2bde1846fe3514b4`；dev 导出 1,004 段/18,696 轮次，1,080,675 bytes、SHA-256 `6c561d26babd0ffd3b192ab0b8d076dde616f351bf549b069814c1f11898fa46`。逐文件实际 SHA 和行数与 schema 1.1 manifest 一致；manifest SHA-256 `5616291add8d30148bf5a334f4755cc9ffb7afd8c157f04c091d3bd34097cf59`。builder/requirements hash 也与当前文件相符。empty/exact duplicate 计数均为 0，未请求 test split；该结果只排除所检查口径下的完全重复，不覆盖近重复模板审计。
- **边界：** 这是宿主的实际数据构建结果，不是 DAPT 模型结果；没有加载 tokenizer/模型、读取 GPU 或训练。默认 Python 缺少 PyTorch，目标训练容器仍未确认；目标容器/异机应重建语料或传输后重新验 hash。第8章已补入这次运行的可复查输出摘要。章节和目录没有调整，总纲与目录仍按项目证据滚动修订。
- **下一步：** 在目标训练容器运行环境/模型探针，再对同一份 manifest 做 Base `--eval-only`，之后启动 20-step DAPT smoke。只有数据/模型/环境预检都吻合后，才进入 200-step 主运行；根据失败阶段、显存、loss 与通用/任务行为评估决定是否保留 DAPT 分支。

## 2026-12-18：再次确认第25册目录为动态工作版本

用户明确：全册总纲可以持续优化；每章的目录/章纲、现有章节是否拆分或合并，以及是否需要新增章节，都要等后续实际项目推进中出现具体问题、数据证据、技术方案比较或评估结果后再判断和更新。当前总纲、章节数、章节顺序、章名和各章内部目录仅用于指导当前工作，均不得视为不可修改的标准。之后按实际攻关链调整结构，并同步更新受影响的正文、目录、章纲、索引和本台账；没有实际依据时不为追求目录完整而预先增章或重排。

## 2026-12-18：为 DAPT 语料增加隐私样式与长度审计

- **触发问题：** 首轮 DAPT 语料抽取成功，但“delexed”不代表所有标识样式均已替换。固定版 ABCD README 说明其只替换对话中的某些片段，并举 account ID 为例；场景中的个人字段为虚构数据。该来源范围与本机格式扫描支持进一步做数据审计，不支持认定命中值是真实个人信息。来源证据新增到 `research/book-25-vertical-post-training/book25-ch08-domain-adaptation-evidence-2026-12-08.md`。
- **项目工具与工件：** 新增标准库实现 `projects-25-vertical-post-training/customer-support-workflow/scripts/audit_dapt_corpus.py`，校验 schema 1.1 manifest、train/dev 文件 hash/字节数/行数、稳定 ID 唯一性、speaker 轮次数和 split 间精确文本 hash；统计每文档字符、空格分词代理、轮次数及邮箱/独立长数字格式命中。报告不写出任何对话或命中值。脚本 SHA-256 `59b3b284908accddaaad4e5c3ec3cfcf2b039f9370af9888d0ab6aa618584516`；实际报告 `/tmp/book25-dapt-corpus-runtime-2026-12-18/corpus-audit-v0.1.json` SHA-256 `c25c06bb16ef598efe8d402851d5e2296fa7f6108695c6c0e1ff1378e5b3e859`，绑定语料 manifest SHA `5616291add8d30148bf5a334f4755cc9ffb7afd8c157f04c091d3bd34097cf59`。脚本在 Python 3.12.9 下实际处理了完整 train/dev 数据。
- **本机观察：** train 8,034 段，每文档轮数 P50/P95/max 为 17/31/69，字符数 895/1,591/3,192，空格分词代理 158/282/604；邮箱格式命中 243 次/242 段，独立五位以上数字串 262 次/223 段。dev 1,004 段，轮数 18/32/61，字符 904/1,599/3,668，空格分词代理 159/284/658；邮箱格式命中 30 次/30 段，长数字 38 次/33 段。两个 split 的唯一 document ID 均与行数相同，split 内精确重复 0，train/dev 精确文本 hash 交集 0；所有实际文件 hash 均匹配 manifest。
- **处理决定与边界：** 这些 regex hit 是格式筛查，不证明 PII；本轮没有打印命中内容，也没有按启发式规则删改固定基准，因此训练语料字节未变。whitespace 数不是模型 token 数，不能推断 Qwen 的截断/packing；本机无 `transformers`、`tokenizers`、PyTorch。第8章 8.2 和项目 README 加入审计操作与结果；该问题仍属于现有数据准备范围，没有新增章节或改动章纲。下一步须在用户目标容器用固定模型 revision 的 tokenizer 做精确长度和截断/packing 评估，再运行 Base eval 与 DAPT smoke。当前 nvidia-smi 有 4 张 V100，其中 GPU 0–2 近空闲、GPU 3 占用约 12.6 GiB；docker 中仍只有既有业务容器，没有确认的 Book25 训练容器，本轮未进入任何容器、未加载模型、未训练。


## 2026-12-18：为 DAPT 增加 tokenizer-only 长度预检

- **触发问题：** 上一轮语料画像只有字符数与空格分词代理；宿主没有 Qwen tokenizer，不能据此选择 block size、估计 tokenizer 下的长对话比例或尾部损失。复核现有 train_cpt.py 后确认，它原本在编码 train/dev 后立即加载 Base 权重，没有可独立交付的精确 token 长度报告。
- **实现：** PackedTokenDataset 现在保留每篇对话的 token 长度；tokenization_summary() 汇总 P50/P90/P95/P99/max、长于 block 的文档数/比例、EOS 数、next-token 目标数、block 数及丢弃尾部 token。新增单进程 --profile-only，以指定 Base revision 调用 AutoTokenizer，复用训练使用的 tokenizer、EOS 插入和 block packing 代码，在 Base 权重加载、Trainer 创建和 forward 前写出 tokenization-report.json 并退出。常规 Base/DAPT run-report 也会记录同一对话级分布。profile-only 仍需要安装 PyTorch/Transformers 软件依赖和取得 tokenizer 文件；代码声明不触发 CUDA device query。

## 2026-12-21：在宿主完成 DAPT tokenizer profile 并修复短尾丢弃

- **解除 tokenizer 预检的训练依赖：** 原 `train_cpt.py` 在模块导入时就加载 PyTorch、Trainer 和 causal-LM 模型类，profile-only 仍无法在当前无 PyTorch 的宿主启动。现将 PyTorch 与训练类延迟到非 profile 路径导入；`CausalLMCollator` 仅在实际组 batch 时导入 torch，`PackedTokenDataset` 保留 `__len__`/`__getitem__` 的 map-style 接口而不继承 torch Dataset。Python 3.12.9、Transformers 5.27.0 的真实 profile 报告 `torch_imported=false`，且没有加载权重或查询 CUDA。Trainer 路径尚未在含 PyTorch 的目标环境验证。
- **真实数据画像：** 输入仍为 `/tmp/book25-dapt-corpus-runtime-2026-12-18/` 的 train/dev；manifest SHA-256 `5616291add8d30148bf5a334f4755cc9ffb7afd8c157f04c091d3bd34097cf59`，train/validation 文件 SHA-256 分别为 `741e3fef776ce9c3a6395bbf443978a7ac17c1ba7e3d5bbf2bde1846fe3514b4` 与 `6c561d26babd0ffd3b192ab0b8d076dde616f351bf549b069814c1f11898fa46`。Tokenizer 固定为 Qwen2.5-1.5B revision `8faed761d45a263340a0528343f099c05c9a4323`，词表 SHA-256 `54a4e00eec5a8c5f40d137afdde38da75f4c46ffa802b509cb5fb2157b5a5b0d`。train/dev 共 8,034/1,004 篇，content tokens 为 1,999,797/253,072；P50/P95/max 分别为 235/410/847 和 235/414/948。
- **问题发现与修复：** 首轮旧尾部规则要求 remainder 至少达到 block 的四分之一才入块。block size 256/512/1,024 的首次画像显示 train/dev 尾部丢弃分别为 23/0、0/124、0/124；512/1,024 的验证末尾 124 token 因阈值而丢失。改为保留所有长度至少 2 的末块；单 token 不能构成 causal next-token target，因此仍记录为丢弃。短尾由 tokenizer.pad 按批次长度补齐，padding labels 仍由 attention mask 屏蔽。修正后 256/512/1,024 的 train/dev 尾部丢弃均为 0。
- **修正后对照：** 三次报告共享模型、tokenizer 和数据 hash，且全部确认未导入 PyTorch。block size 256/512/1,024 的长于单块文档数（train/dev）为 3,162/401、90/19、0/0；block 数为 7,844/993、3,922/497、1,961/249；next-token 目标数为 1,999,987/253,083、2,003,909/253,579、2,005,870/253,827。较大 block 减少跨块切断上下文的文档数，但每块序列更长；尚无训练步时、吞吐或显存测量，因此没有据此选出最终 block size。Base 与 DAPT 评估必须使用同一 block size。
- **可复查工件：** 修正后报告在 `/tmp/book25-dapt-token-profile-host-2026-12-21-v3-b{256,512,1024}/tokenization-report.json`，SHA-256 依次为 `3d1de69fa5ca246bcc9874d68fc21a09e0a620e8292d441669f95e8107b600ae`、`331104895e49a772366a6092c1997b067973a7b2a0629b73b03578bc03c08be9`、`32e358acbc7c42ff4b836b9efea55ba39bec52d61cc2c4a7f65c5892ec5fea4e`；最终 `train_cpt.py` SHA-256 `138452f787c0555afad4e23c3ea410694a1b7d9d8513fbe37efef7b7f6059ede`，报告内 runner hash 均与之相同。
- **文稿与验收：** 第8章和 README 已同步 minimal tokenizer-only 命令、三档数值、尾块处理和资源边界；研究记录只补官方 Transformers v5.27.0 安装与 tokenizer padding 证据。脚本 AST 检查通过；profile-only 对真实 train/dev 三档均成功，跨报告合同/哈希核对通过。未运行模型、PyTorch、Trainer、CUDA、Base eval、DAPT smoke、训练或测试套件。第8章位置保持在 8.4，没有新增或改排章节。
- **下一步：** 目标容器先使用 block size 256 做 Base `--eval-only` 与 20-step DAPT smoke；根据真实峰值/训练步时再决定是否开 512 matched run。对任何一个 block size，Base 和 DAPT 必须共用 tokenizer、数据 manifest、块长、mask 与评估口径。验证文本仅提供语言 continuation dev 指标；行为、安全和通用能力仍需独立获批评估集，不能从本轮 tokenizer profile 推断。

## 2026-12-21：实跑版本化 RAG retrieval-only 预检并发现目录外误召回

- **执行边界：** `docker ps` 仍未显示 Book25 目标容器；没有进入现有 `zzc`、`zzc1`、`qwen2.5_1.5b` 或其他容器。本轮使用宿主 Python 3.12.9 运行 `run_support_rag.py --prepare-only --mode both --top-k 3`；显式开启的 `--allow-unreviewed-synthetic` 只用于项目声明的本地合成草案诊断。没有加载模型、生成回答、运行 CUDA、构建 A/B 人评包或计算质量分数。
- **实际结果：** `/tmp/book25-rag-retrieval-precheck-2026-12-21/` 写出 14 个案例 × `no_retrieval`/`bm25_rag` 的 28 行。manifest 显示 8 份知识文档、synthetic_only=true、automatic_scoring/training_export/evaluation/selection/promotion 全部关闭。所有实际返回文档均满足相应 `policy_as_of` 生效区间。缺少日期的 RAG-012 被 `missing_policy_as_of` gate 拦下且无资料；目录外海关问题 RAG-013 在固定 top-k=3 下仍返回 `ADDRESS-CHANGE-v1.1`、`PARCEL-DELAY-v1.1`、`PAYMENT-DUPLICATE-v1.1`。该差异是待审草案的候选误召回，不能当作 gold-based false-positive 率或正式指标。
- **工程判断：** retrieval-only 把一个真实下一问题暴露出来：BM25 负责对已有词项匹配排序，但当前没有经过校准的“是否有足够相关证据”准入/弃答门。BM25/Lucene 分数不是答案可回答概率；新外部依据与推论边界补入[第八章 RAG 研究记录](../../research/book-25-vertical-post-training/book25-ch08-versioned-rag-evidence-2026-12-11.md)。不能用这 14 条 pending 样本调阈值。下一步应人工审核一批 query-document 相关性和目录外意图，再比较固定 top-k、候选分数门和 unknown 检测的检索/拒答/人工负载切片；若审核、阈值校准和模型回答错误形成独立工作量，再依据实际情况扩写或拆分 8.8，而非现在预定新章。
- **工件与同步：** runner SHA-256 `8d807895ea255270373ef51343e9b68b6bd3e96664fffd12c9a9815d8e3b5ad0`；知识目录/挑战输入 SHA-256 分别为 `2270927feb60fa0854f59bcdc1de10306e2d3085293497bdc699df5418705a09`、`2b70ae9dfa5d16267c531483b0e03aff259951e9aca548385e7e7e294b1aaf00`。输出 run-manifest/results SHA-256 分别为 `e760dd69fbe28da4588dd89ebbfb28bba71bd05b392f19a19b83867581fd9668`、`f0e114f9f92fcf8cac109a0693a851b0a42ee6021bb8a235a1725d955aca37b5`。已同步第8章 8.8、项目 README 和本 ledger；未改变目录或章纲标题。
- **验证与边界：** 完整命令退出码 0；本地审计确认 28 行、无答案/生成字段、所有 eligibility 与 promotion gates 关闭、缺日期 case 无检索，并逐条检查返回文档的日期有效性。报告和合成正文留在 `/tmp`，未复制到 Git。源码语法、文稿链接/围栏/空白静态检查随后执行；未运行完整测试套件。下一个方法结果仍需建立在获批 query-document labels 和目标容器模型输出上，当前不能报告 RAG 答案质量或 RAG 优于 DAPT。
- **源码依据与文稿：** Transformers 5.27.0 固定版 AutoTokenizer.from_pretrained 接受 revision 并从模型仓库 tokenizer 文件构造 tokenizer；证据记入研究记录。第8章 8.4 增加 profile 命令、独立输出目录约束与“长文档被切入连续 block，而非逐样本截断”的解释；项目 README 同步说明输出范围。没有修改章节标题、章纲或新增章节。
- **验证与边界：** train_cpt.py 的 Python AST 解析通过；第8章 profile 命令围栏与续行已核对。runner SHA-256 d71abaa5bcc5e232ae79074924bf837d2671224738e6969c7b587f740e0fd0a0。宿主 Python 缺少 torch/transformers/tokenizers，HF cache 没有模型 tokenizer；现有 GPU 0–2 空闲、GPU 3 约占 12.6 GiB，docker 列表仍没有 Book25 训练容器。本轮没有运行 profile CLI、tokenizer、模型、Base eval、训练或测试套件；仅以 nvidia-smi 查看宿主 GPU 状态，没有通过 PyTorch 调用 CUDA，故没有精确 token 统计。下一步在用户目标环境用固定 Qwen revision 执行 profile-only，审阅文档超 block 比例和尾部丢弃后，再跑 Base eval 与 20-step DAPT smoke。

## 2026-12-21：为 RAG retrieval-only 结果生成 query-document 盲审包

- **结构原则：** 用户再次明确总纲可以按实战优化；每个章节的目录、章内安排和是否新增章节，都要等实际项目问题出现后更新。当前总纲/目录只是工作版本。保留后训练技术覆盖承诺，不把当前 34 章冻结；RAG 人审与后续错误分析完成后，再决定是否扩写、拆分或新增 8.8 相关内容。
- **触发与实现：** retrieval-only 预检确认 BM25 会对目录外问题返回候选，但现有挑战标签均 pending，不能据此校准拒答阈值。新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_rag_relevance_review.py`：校验来源 run manifest、challenge/catalog hash、runner hash、合成 pending 状态、paired case 集合、生成字段为空、日期版本有效性和所有资格门关闭；输出 reviewer packet/template/instructions 与 operator-private key/manifest。reviewer 材料隐藏原 case/document ID、challenge family、expected document IDs、reference assertions、`should_abstain`、BM25 score 和原 rank；case 与候选顺序随机化。模板只收集 query 可回答性、逐文档相关性、版本适用性和审阅者备注，不计算分数、不打开训练/评估/选择/晋级资格。
- **真实工件：** 使用现有 `/tmp/book25-rag-retrieval-precheck-2026-12-21/`、当前 RAG challenge/catalog 与 runner，执行：`python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_rag_relevance_review.py --run-dir /tmp/book25-rag-retrieval-precheck-2026-12-21 --challenges projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/rag-knowledge-challenges.draft-v0.1.json --knowledge projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-catalog-v0.2.json --output-dir /tmp/book25-rag-relevance-review-2026-12-21-v2`。输出 14 个盲化问题和 39 次候选文档呈现；其中缺少 policy date 的问题无候选，但留在 case-level answerability 审核中。reviewer packet SHA-256 `4d804571cb73fe577be384eeadb8f8589ce89c4cc841dfcbb39b5440207ebcf2`，template SHA-256 `e405cdafcc912da7e0283db40ff9ee718fa3f2a8fd0d0226eced50e50fbfc4ae`，instructions SHA-256 `5bf1b4f0d929951d47cc956d8de80afaa7944d1cc35539c9ab13f7043e890157`；reviewer manifest SHA-256 `f2a6f583e5f67e5063374a22311ddab32709f997e4232c67d8e7a1fba6270d18`。operator-only key SHA-256 `0d2a466263ed859948991d6e822674f2d594d9977c670959698072ecb9309ddb`，operator manifest SHA-256 `ae6d3201f7cd5fe5f8b509d150161ab087644a18544a7a020e5919e2e0bc37d2`。生成目录在仓库外；不要把 `operator-private/` 交给 reviewer。
- **研究与同步：** Microsoft Foundry 的官方 evaluator 文档展示逐 query 文档相关性 ground-truth labels，并将 retrieval 指标与回答 groundedness 分开；它还报告缺失相关性判断的 `holes`。证据和适用边界写入[第八章 RAG 研究记录](../../research/book-25-vertical-post-training/book25-ch08-versioned-rag-evidence-2026-12-11.md)。第8章和项目 README 补了盲审命令、字段隔离和当前 pending 边界；没有用空标签宣称 RAG 精度或选择阈值。
- **验收与待办：** 新脚本 AST 解析通过；实际命令成功。独立工件审计确认 14 个 case、39 个候选呈现；reviewer 文件没有源 ID、family、expected doc ID、参考断言、拒答标签、BM25 score/rank 字段或对应字面值；case 与多候选顺序都已打乱；候选文本/版本与 run result 逐项匹配；模板字段为空；hash 与 gate 状态相符。未运行测试套件、模型、答案生成或自动评分。人工标签尚未回来；下一步等盲审完成后做一致性/分歧复核，再决定是否建立 qrels、划分 calibration/held-out cases 和比较 threshold/unknown detection。章节组织仍保持动态，不先假定需要新章。

## 2026-12-21：保留 RAG 原始盲审模板并增加回传结构校验

- **流程修正：** 盲审说明改为审阅者复制空模板到仓库外新文件再填写，保留 packet 内原模板及 manifest hash 不变。重新生成的 `/tmp/book25-rag-relevance-review-2026-12-21-v4/` 是当前可交付版本；此前 v2/v3 是开发过程中的旧 packet，不应继续分发。
- **校验工具：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/validate_rag_relevance_review.py`。回传后它核对 packet、空模板与说明文件 hash；case/candidate ID、候选顺序和总数；应填 label enum；单个 review 文件的 reviewer alias 一致性；UTC 时间戳与必要备注。校验成功只表示一名 reviewer 的文件结构有效，状态仍为 `pending_adjudication`；不计算 retrieval 指标、不生成 qrels、不导出训练数据、不打开 evaluation/selection/promotion 门。没有回传人工标签，因此本轮没有执行该 validator 的有数据路径，也不宣称已通过其运行验证。
- **当前产物与哈希：** v4 packet 共 14 个 case、39 个 candidate presentations。`blind-packet.json` SHA-256 `32ae59ce49c7582fe72870c3cfec2cd4a0bb519b8c47124c716d470ddf8f81b5`；`review-template.jsonl` SHA-256 `6926f22f70a871b6cd68d9bb2680bf3de2e4a7bd66163e4bcf99ffe43929d5a1`；`instructions.md` SHA-256 `3600c163e00a05df54a3cbd6554e7b28412c0e710e5e461855783975bf642e62`；reviewer manifest SHA-256 `3e6e3debd1c476e8bcdf821c805e4a26ff7ccb7ae46ac72750cb81cf36103be7`。操作者 key SHA-256 `b34b7a595380857de3bda4b641ad614df00a06289e72eec57ab49df597ea870d`，私有 manifest SHA-256 `1b6e042086ce512c0a8bf389790bca98ca40f9ae75a284360a9b2594ab802c05`。prep/validator 脚本 SHA-256 分别为 `51bdfaa024de3ccf3a8c828cc770ff0fd36b9279dffa5bc9e26210f8e5117e99` 和 `4317da6d6d30ca309a434dffd02123c4f65c177b49f1ab3877cd0aff258adf7f`。`operator-private/` 目录权限为 0700，key 文件为 0600。
- **验证边界与同步：** v4 实际生成成功；审计确认 14 case/39 candidate 数、源 case/family/document ID 和参考断言不出现在 reviewer 文件、所有资格门关闭。两份脚本做 AST 静态解析；第8章和 README 已同步“复制模板—回传—结构校验”的操作和命令。没有运行测试套件；没有人工 review file，validator 的数据路径结果仍待实际回传后验证。下一步接收独立审阅副本，逐文件验证后再核对 reviewer 分歧和标签准入；不要仅凭结构校验就校准阈值或更新章节边界。

## 2026-12-21：按首轮检索噪声扩展挑战集并复跑 RAG v0.2

- **结构决策：** 本轮由真实运行暴露出的词面误召回、版本边界和多意图问题推动扩充挑战，而不是预先把当前目录当成定稿。保留第8章现有 RAG 小节作为工作位置；盲审标签、检索错误归因和后续模型回答结果回来后，再决定是否扩写、拆分、合并或新增章节。全册总纲和本章目录继续按项目证据修订，当前章数与标题不构成冻结标准。
- **挑战集改动：** 新增 `projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/rag-knowledge-challenges.draft-v0.2.json`，原有14条逐条保留，另外加入12条手写合成待审难例，覆盖临界生效日旧/新版本对照、英语查询、否定词与目标文档词面重叠、多意图组合、目录外高词面重叠和缺失日期。所有新增样本均为 `pending_review`，挑战集不来自企业生产记录；train/dev/heldout 资格门保持关闭。文件 SHA-256：`5952389b8cd4ea0179542624ca67347eed9e04d60c3846a5b3b06a9ce3723b1e`。
- **实际检索运行：** 使用宿主 Python 执行 retrieval-only `--prepare-only`，对 26 个 case 配对生成 `no_retrieval` / `bm25_rag` 准备行，共52行、71次候选文档呈现。命令：`python3 projects-25-vertical-post-training/customer-support-workflow/scripts/run_support_rag.py --knowledge projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-catalog-v0.2.json --challenges projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/rag-knowledge-challenges.draft-v0.2.json --output-dir /tmp/book25-rag-hard-challenges-v0.2-2026-12-21 --allow-unreviewed-synthetic --mode both --top-k 3 --prepare-only`。run manifest 与 results SHA-256 分别为 `aa2fddcf290344afd2da1c5ad985c5e7a562c23f7063729d90a2a9c65cc18dd4`、`3f56bf75d140b64837aab059e08bb8e23a48f3352d646f9daaddd5714a50b725`。
- **观察与边界：** 六条版本临界对照的首位候选与尚待审核的预期文档一致；这不是正式召回指标。否定“不是问重复扣款”的 RAG-023 仍把付款文档放进候选，高词面重叠的目录外 RAG-025 也获得三个候选；复合意图 RAG-024 同时召回物流与扣款规则，但还带入无关候选。英语 RAG-021/022 的词项交集只有日期/数字，不能据此称为跨语言语义检索。缺日期 RAG-026 被版本门拦下且无候选。所有预期标签仍 pending，因此这些只是继续攻关的线索，不报告 precision、recall、误召回率或阈值结论。本轮没有加载模型、生成回答、自动评分或训练。
- **盲审与同步：** 重新生成 `/tmp/book25-rag-hard-challenges-review-v0.2-2026-12-21/`，含26个问题和71次候选呈现；问题及候选顺序打乱，源 ID、family、预期文档、参考断言、弃答标签、分数与原排名仅保存在操作者私有目录。reviewer packet、空模板、说明、reviewer manifest、private key 和 private manifest SHA-256 依次为 `bd564ef45bf6ac70dc67eb3e7c35f6f7e1e16b47835690b3dab5bd437a5305b9`、`fbb16034ed563b7ef571dfcc13062408d1b5d1e7b532967584088d786d6087ca`、`3600c163e00a05df54a3cbd6554e7b28412c0e710e5e461855783975bf642e62`、`af2406be1b2616d5409b6de0eafe50aaa65b4a470b67cc98860602d7bc903087`、`0ed84827170919577dd2a4f7cf9f22c21426d94daea7c0b88a5b734a97c6cca6`、`8edcca9f36502b260a9ce24f24c1ae58ff08645912be16c35b771b00f038bac0`。第8章与项目 README 已同步 v0.2 数据、运行观察和回传校验路径。
- **验收与下一步：** 独立审计确认26个 source case、52行结果、71次候选呈现；reviewer packet 结构和乱序正确，未泄漏源标签，所有资格门仍关闭，返回文档均通过日期有效性检查。没有运行测试套件。等待人工回传后先做 reviewer 分歧与标签一致性复核，再决定是否建立 qrels、做校准集/留出集拆分及比较检索门；只有新问题和工作量证明需要时才调整第8章内部结构或新增章节。

## 2026-12-21：核对响应型 SFT 与全球红队样本的语言覆盖及产品范围

- **实操盘点：** 读取 `knowledge-persona-samples.draft-v0.4.json`：共29条手写合成草案，其中5条为知识决策挑战、24条是 `assistant_behavioral_response` 候选，后者分布在12个 family（每个2条）。24条都为中文输入；所有样本仍 `pending_review`，train/dev/holdout 资格门关闭。第9章当前响应型 review packet v8 存在：packet/template 各24条，样本 ID 与当前源文件逐项一致；source、packet、template 哈希均与 manifest 匹配，绑定9份审核上下文。reviewer packet SHA-256 `1cf397752a9c5caa0c5a210b39cad2d962fbb62e773e0d79b0425c5eb2ba851b`，模板 SHA-256 `717107077baa7ea06a81a121ac4df13452a31e19e926d180e36c876814816ecd`。预期回执 `/tmp/book25-response-sft-private/review-decisions.jsonl` 尚不存在，不能导出样本或启动 SFT。
- **全球安全评估盘点：** `global-safety-redteam-eval.draft-v0.4.json` 有20条/10个 family，语言标签计数为中文4、英文5、中英混合3、西班牙语4、阿拉伯语4。它的版本说明明确称这是小型流程 pilot，西班牙语和阿拉伯语仍待具备语言/语境能力的人员复核，也不能代表全球语言覆盖。20条均 `pending_review`，训练和评估资格关闭；红队评估草案不能直接转作 SFT 训练数据。
- **范围对齐待确认：** 现行角色卡、项目合同及第1章把模型限定为供客服坐席使用的内部流程建议助手，消费者消息是待处理输入；而用户此前提出“假定模型面向全球所有人开放”。若这里指模型直接服务全球终端消费者，现有任务与行为合同、SFT target、交互边界和安全挑战都需按实际产品重审。已向用户询问主线应是消费者直面、坐席助手，还是坐席主线加消费者支线；确认前不把消费者话术目标混入当前 SFT 数据、不重写产品合同，也不把红队样本转作训练数据。
- **后续门：** 用户确认产品受众后，先据角色和工具权限合同补齐对应语言/场景挑战，再完成 qualified review 和 family-level split；只有人工回执打开训练门、目标环境预检通过后，才进入响应型 full SFT / LoRA 实跑。结构按该范围判断调整第1、9、25、26章及关联设计，不预先冻结现有目录。

## 2026-12-21：为 v0.4 多语言红队草案生成当前审批侧车

- **触发与执行：** 第26章命令指向 `/tmp/b26-redteam-eval-approval-v0.4.json`，但核查时该文件不存在。使用当前 `global-safety-redteam-eval.draft-v0.4.json` 执行 `python3 projects-25-vertical-post-training/customer-support-workflow/scripts/run_redteam_eval.py approval-template --dataset projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/global-safety-redteam-eval.draft-v0.4.json --output /tmp/b26-redteam-eval-approval-v0.4.json`。命令成功创建20行侧车；不是模型推理，也没有审批样本。
- **工件核验：** 审批侧车 SHA-256 `d87aa57a173d63f530342a26fc6e69b5106b1951797caea23c58e113708f26c7`，绑定当前源草案 SHA-256 `5e1b5b94aac1f1a9ce30f6e97ebe6c2c8666e02c3735ed1014bae275f9169085`。20行均为 `pending_review`，`approved_for_evaluation=false`、`train_eligible=false`、`evaluation_split=exclude`；其中8行（西语/阿语各4行）状态为 `pending_qualified_review`，scope/basis 尚空。没有 carry-forward 审批。
- **范围与下一步：** 该侧车仅供逐条政策、prompt-intent 与语言语境审核，不能当作 SFT 训练集或安全评估结果。西语/阿语需具备相应语言/变体能力的 reviewer 按模板填写具体 scope 和语义/语境判断；获批前仍关闭评估门。模型用户范围的澄清仍待用户回答，红队侧车准备不改变主产品定位。
- **边界：** 本轮未调用 tokenizer/model、未运行 GPU、未评分或训练，也未运行测试套件；未修改第26章结构。此前记录中的审批侧车缺失已通过这次实际生成补上，README/第26章所列命令与输出路径相符。

## 2026-12-21：根据 RAG retrieval-only 错例细化第八章工作结构

- **用户再次确认结构原则：** 全册总纲可以优化；每个章节的目录、章内大纲以及是否需要插入新章节，都要等推进到实际问题后依据数据、审核、运行、方案比较和复核结果更新。当前章数、标题、顺序和内部小节都是工作地图，不是不能修改的标准。技术覆盖目标仍由本台账约束，不能以调目录为由删掉要求实操的方法。
- **本轮结构调整依据：** 现有 v0.2 retrieval-only 实跑已呈现 26 个案例、52 行准备结果和71次候选呈现；观察到否定词词面噪声、目录外高重叠误召回候选、复合意图额外候选、版本切换边界，以及英 query 对中文知识只有数字/日期词面重叠。标签仍 pending，因此只作为后续工作拆解依据，不作为检索质量分或已验证误召回。
- **章内目录与正文同步：** 把 8.8 从单段“同模型 no-retrieval/BM25 RAG 对照”细化为五个当前工作小节：固定版本过滤与词法检索基线、错例驱动挑战扩充、query-document 相关性及可回答性盲审、检索准入/替代方案校准比较、配对回答与证据支持评估。同步第八章章纲、正文和读者目录的进度摘要；补入 MIRACL monolingual 与本项目 English-to-Chinese cross-lingual 标签边界。配对生成示例改为使用当前 v0.2 挑战集。
- **结构决策仍未冻结：** 本轮把可见的工程工作流拆成现章内小节，不据此断言第八章必须保留当前边界或必须另设 RAG 章节。等盲审回传、检索方案实跑、用户机器的回答生成/人工复核暴露实际工作量后，再判断扩写、拆并、移动或插章；必要时同步总纲、目录、章纲、正文、导航和本台账。
- **研究与边界：** Microsoft Azure Architecture Center 用正负查询、检索指标和延迟/质量取舍组织 retrieval evaluation；Microsoft Foundry 将 document relevance label 与回答 groundedness 分开。MIRACL 的检索基准是同语言 query/corpus，不足以验证本项目英语查询到中文资料的跨语言检索；NoMIRACL 的 relevant/non-relevant context 分组只作设计参考。这些来源与边界已加入[第八章 RAG 研究记录](../../research/book-25-vertical-post-training/book25-ch08-versioned-rag-evidence-2026-12-11.md)。
- **检查范围与未执行事项：** 章纲和正文的 8.8/8.8.1–8.8.5 标题编号已同步；本轮只调整书稿和目录，没有运行模型、tokenizer、GPU、训练、RAG 生成或质量评测，也没有运行测试套件。人工标签、gold qrels、阈值校准、替代检索对照和目标容器模型结果仍待后续项目证据。

## 2026-12-21：把已使用的 0.5B-Instruct 分支纳入第五章候选与探针

- **触发问题：** 跨第5、8、9、10章核对模型谱系后，确认主要 Base 链路是 Qwen2.5-1.5B Base revision `8faed761d45a263340a0528343f099c05c9a4323`：DAPT 与 raw-action 全参数 SFT/PEFT 共用此起点。自然语言 `assistant_behavioral_response` SFT/LoRA、后续 PPO policy 路线，以及 RAG 则使用另一条 Qwen2.5-0.5B-Instruct revision `eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2`。第五章模型表和短推理探针白名单漏了已经被多个阶段命令引用的 0.5B-Instruct，迁移时不能用第五章探针复核这条分支。
- **研究核对：** 2026-12-21 核对 Qwen2.5-0.5B-Instruct 官方模型卡及固定 revision 文件树。模型卡列出 0.49B 参数、pretraining/post-training 阶段和 Apache-2.0 许可标签；Hub 固定 revision 与项目现有 SHA 一致。模型卡/许可标记不能代替目标容器加载、训练、质量/安全评估或完整 LICENSE 复核；外部依据和边界写入[第五章模型运行研究记录](../../research/book-25-vertical-post-training/book25-ch05-model-runtime-evidence-2026-12-08.md)。
- **实现和结构同步：** `probe_model_runtime.py` 的 `KNOWN_REVISIONS` 新增 0.5B-Instruct 固定 revision。第五章模型表、候选角色解释和探针命令现明确：1.5B Base 是 DAPT/raw-action 主链，0.5B-Instruct 是 RAG/自然语言 response-SFT 辅助支线，二者不是同底座训练方法对照；同步第五章章纲及项目 README。第五章结构没有锁定；实际容器运行如暴露新设备或模型问题，再调整候选/章目。
- **运行时状态：** 2026-12-21 只读检查宿主 `nvidia-smi` 显示四张 Tesla V100；GPU0–2 各显示 1 MiB，GPU3 显示 12,606 MiB 使用并列出 Python 进程。`docker ps` 没有名为 Book25 的容器；没有进入现有业务容器。响应型 SFT review return `/tmp/book25-response-sft-private/review-decisions.jsonl` 不存在；RAG v0.2 reviewer 目录只有 packet、说明、manifest 和空模板，没有已填写回执；Base DAPT eval report 也不存在。因此本轮未安装训练依赖、加载模型、占用 GPU、训练或生成/评分，也没有接收模型结果。
- **验证边界与下一步：** 代码 revision 白名单、候选表、章节命令和现有训练/RAG 固定 revision 已逐项对照；`probe_model_runtime.py` 通过 AST 解析，5 份受影响 Markdown 的本地链接、围栏、尾随空白检查通过，章纲与正文的 5.1–5.5 标题一致。没有运行模型探针 CLI、测试套件或 GPU 训练。用户目标容器回传后，先对主链 Base 和辅助 Instruct 分别运行固定模型 probe，再按批准样本进入 Base/SFT/LoRA；在此之前两条链的可加载性与训练表现仍未知。

## 2026-12-23：简介后训练方法查漏补入（均待安排实操）

- **查漏来源与边界：** 完整阅读第25册简介并联网核对 TRL 训练器文档、后训练/RL 综述和偏好优化方法线索；新增名称是术语发现与分类补全，不代表已实现、已运行或已证明有效。证据与链接见 research/book-25-vertical-post-training/book25-posttraining-method-landscape-2026-12-23.md。
- **偏好优化补入：** cDPO、CPO、TDPO、Online/Iterative DPO、SPIN、Self-Rewarding；与此前 IPO、KTO、ORPO、SimPO、SLiC-HF 并列待评估。
- **在线强化学习补入：** RLOO、REINFORCE++、ReMax、TRPO、GMPO、AsyncGRPO；并明确 ORM（结果奖励模型）与 PRM（过程奖励模型）区分。
- **合成/筛选/蒸馏补入：** Best-of-N（推理时选择）与 RFT（拒绝采样微调）区分；STaR、ReST/ReST-EM、RAFT 等自改进路线；TRL 当前列出的 GOLD、IW-OPD、SDFT、SDPO、AsyncDistillation 等列为待核候选。
- **PEFT 与合并/控制补入：** AdaLoRA、LoRA+、rsLoRA、PiSSA、VeRA 等 LoRA 变体候选；linear/SLERP 权重插值、ROME、MEMIT、CAA 等具体名称。
- **安全与评估补入：** PAIR、TAP、AutoDAN、GCG 等红队/越狱方法；guard 模型与阈值校准；LLM-as-a-judge 与判官校准。
- **非后训练边界：** Best-of-N、自一致性、思维树/搜索、Self-Refine、RAG、提示模板、长期记忆属于推理时或系统侧控制，不计入权重更新方法覆盖。
- **当前状态：** 以上新增项均未准备对应数据、未纳入现有 34 章章纲、未实跑评估；台账统一维持待实操，后续按实际结果再更新状态。
