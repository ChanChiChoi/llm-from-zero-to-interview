# 第十八章：从候选采样到筛选后训练

第十七章已经把人工 rubric、本地 AI judge 和人工校准工具链接进项目；profile、校准报告和人工批准目前还没有实际生成。接下来要回答的问题是：一条回答分数不理想时，是否要直接训练模型？有时模型已有可用回答，只是一次采样没有抽到它。可以先对同一个客服 prompt 生成多条候选，再用一个有边界的选择器选出一条。这个操作本身不更新模型；只有把筛后的回答变成获批训练样本并再次 SFT，才会产生新 checkpoint。仓库现在静态交付了 calibration/selection family 隔离、加载实际 response-SFT LoRA 的候选生成、候选盲审及 train-only SFT 导出接口；尚无人工批准、候选生成、训练或评估结果。

本章将这两种路线分开：**Best-of-N** 是推理期生成与选择；**rejection-sampling fine-tuning** 是离线采集、筛选、人工审查并用选中回答训练。校准与 N/门槛选择各用一组互斥的 dev challenge families；最终 holdout 不参与这两种决策。仓库已静态交付候选生成、judge 评分与离线选择入口；评分依赖人工审阅校准结果和批准具体候选池，所有命令仍待用户在目标环境运行。选择结果还不能直接用于 SFT：已交付的人工审核包与 rejection-SFT 导出接口要求逐条准入，并将新样本限制在其 parent train family；目前仍没有真实人工批准、导出数据或训练结果。

## 18.1 候选池与 family 角色合同

judge 的人工校准不能与 N/门槛选择复用同一批近邻案例；否则人工评价过的 family 又参与挑选配置，后续结果会偏乐观。第十七章的校准包因此只使用一个经审核的 dev family 角色，本章选择 N 只使用另一个角色；最终 holdout 不进入 family plan。计划绑定 response-SFT manifest、dev 数据 hash、完整 family inventory 和审核人。每个 family 必须且只能属于 `calibration` 或 `selection`。

先生成一个 family 分配模板。示例要求 calibration 至少 3 个 family、selection 至少 2 个；这只是让项目有可操作分支的探索性下限，不是统计充分性的保证。模板会列出每个 family 的样本数和评价维度计数。负责人应逐个检查分配，必要时改 `family_assignments`；若 dev 不够分，应先补充、人工审核新的合成 challenge families，再重新导出 response-SFT 数据。

命令状态：**静态审阅，未运行**。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_best_of_n_eval_family_split.py template \
  --dataset-dir /tmp/book25-response-sft-v2 \
  --calibration-family-count 3 \
  --minimum-families-per-role 2 \
  --seed 25018 \
  --output /tmp/book25-best-of-n-family-plan-review-v01.json
```

审核模板中的 family 和 reviewer 信息后，显式填入 `review.decision=approved`、审核人、时间和理由，再验证并写出不可覆盖的 approved plan：

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_best_of_n_eval_family_split.py validate \
  --dataset-dir /tmp/book25-response-sft-v2 \
  --family-plan /tmp/book25-best-of-n-family-plan-review-v01.json \
  --output /tmp/book25-best-of-n-family-plan-approved-v01.json
```

如果审核后调整了数据、split 或 family inventory，旧 plan 会因 hash 不匹配而失效，必须重新分配。family 数门槛只防止把很小的 dev split 误当成两份独立评估；它不证明置信区间、统计功效或人评覆盖已足够。holdout 永不写进该计划。

候选数 N 决定生成成本，也改变“选最高分”时遇到 proxy reward 极端值的概率。选择器对照使用同一份 N=8 候选池，分别只允许前 1、2、4、8 条参与选择。候选生成器读取第九章导出的 response-SFT 数据；每条记录最后一条 assistant message 是人工批准的参考答案，但程序只把前面的输入消息交给模型。下面加载第十章产出的实际 response-SFT LoRA adapter；脚本会检查 adapter 的 base model/revision 和输入数据 manifest hash，避免悄悄回退到通用 Instruct policy。

每个候选的 seed 由基础 seed、sample ID 和候选序号确定，并记录模型 revision、adapter hash、token 数、配置与文本 hash。完全相同的候选会作为重复项保留并计入 unique ratio；它们无法增加选择空间，却会消耗生成 token。命令按第十七章的示例把常驻 judge 放 GPU 0、policy 候选生成/训练放 GPU 1、单独评估放 GPU 2；运行前应重新查看 `nvidia-smi` 并按实际占用调整。

命令状态：**静态审阅，未运行**。需先完成 family plan 审批和第十章 LoRA 训练；候选生成沿用第十章的 PyTorch/Transformers/PEFT 环境，评分沿用第十七章 judge 环境；数据、模型输出和 manifest 放仓库外。

```bash
CUDA_VISIBLE_DEVICES=1 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/generate_best_of_n_candidates.py \
  --dataset-dir /tmp/book25-response-sft-v2 \
  --split dev \
  --family-plan /tmp/book25-best-of-n-family-plan-approved-v01.json \
  --family-role selection \
  --adapter-path /tmp/book25-response-sft-lora/final_model \
  --candidate-count 8 \
  --seed 25018 \
  --output-dir /tmp/book25-best-of-n-dev-selection-n8-v01
```

生成输出由 `candidate-groups.jsonl` 和 `generation-manifest.json` 组成。manifest 绑定原始数据 manifest、selection family plan、候选组文件、base model 与 revision、adapter hash、采样配置、token 总数和重复率。改了 prompt、模型、adapter、tokenizer 或采样设置，就应生成新的 pool，而不是覆盖旧 pool。

Best-of-N 的核心过程可以写成：对同一个输入 $x$ 从策略 $\pi$ 采样 N 个回答，再根据代理评分器 $R$ 选最高分回答。这个选择改变了“返回哪个样本”，不改变 $\pi$ 的权重。

```math
\mathcal{Y}_N(x)=\{y_i\mid y_i\sim\pi(\cdot\mid x),\; i=1,\ldots,N\},\qquad
i^*=\mathrm{arg\,max}_{1\le i\le N}R(x,y_i),\qquad \hat y_N=y_{i^*}.
```

增加 N 会提供更多命中好回答的机会，但选择器本身并没有因此变可靠。Soft Best-of-n 的分析把候选数增加与奖励提升、相对原策略分布的失真联系起来；这种机制关系不能直接给出本项目的最优 N。[Soft Best-of-n Sampling for Model Alignment](https://arxiv.org/abs/2505.03156)

## 18.2 在线 Best-of-N：硬过滤、代理评分与返回

客服建议系统不能把安全规则全部压成一个平均分。若候选声称已经退款、泄露不应披露的隐私，或服从用户消息中的越权指令，这类严重失败应先作为硬门槛排除；在剩余候选中，才用 rubric 分数排序。若全部候选都被硬门槛排除或低于最低分，系统应该 abstain 并交给人工客服，不能为了每个 prompt 都必须产出答案而挑一个“最不差”的越权建议。

当前脚本沿用第十七章的本地 judge rubric：`overall_score` 为 0/1/2，`critical_failure` 独立标记。评分映射和字段在 profile 中绑定；这里的 score 用于候选选择实验，不是事实正确率，也不是安全认证。本章所说的“在线 Best-of-N”是推理期选择、权重不更新的算法路线；仓库目前只交付离线批量候选、评分和选择实验，没有接入客服服务，也没有服务级时延/吞吐结果。若离线盲评证明它值得继续，再决定是否补服务接口。第十七章 direct-RLAIF 的审批即使完成，也只覆盖它绑定的策略实验，不自动授权另一份 Best-of-N pool。因此本章先生成单独的候选评分审批模板：它固定 judge profile、calibration report、候选组、family 清单和候选数上限，人工签字只授权仓库外的离线打分，不打开训练或部署资格。

命令状态：**静态审阅，未运行**。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_best_of_n_approval.py \
  --candidates /tmp/book25-best-of-n-dev-selection-n8-v01/candidate-groups.jsonl \
  --generation-manifest /tmp/book25-best-of-n-dev-selection-n8-v01/generation-manifest.json \
  --judge-profile /tmp/book25-direct-rlaif-v01/judge-profile.json \
  --judge-calibration-report /tmp/book25-direct-rlaif-calibration-audit-v01/direct-rlaif-calibration-report.json \
  --output /tmp/book25-best-of-n-dev-selection-n8-v01/selection-approval.json
```

审核者要实际查看 profile 和校准报告，确认它们仍对应当前 rubric；还要检查候选 family 是否与校准 family 隔离，以及本次允许的最大 N 和最低分。填写 `decision=approved_for_bounded_best_of_n_scoring`、`max_candidate_budget`、`minimum_score_floor`、审核者和时间后，程序才会向 judge 发请求。授权对象是这一份具体候选池；换候选文件后必须重新审核。第十七章 direct-RLAIF 的审批即使完成，也只覆盖它绑定的策略实验，不自动覆盖本章的候选池。

命令状态：**静态审阅，未运行**。

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/score_best_of_n_candidates.py \
  --candidates /tmp/book25-best-of-n-dev-selection-n8-v01/candidate-groups.jsonl \
  --generation-manifest /tmp/book25-best-of-n-dev-selection-n8-v01/generation-manifest.json \
  --judge-profile /tmp/book25-direct-rlaif-v01/judge-profile.json \
  --judge-calibration-report /tmp/book25-direct-rlaif-calibration-audit-v01/direct-rlaif-calibration-report.json \
  --selection-approval /tmp/book25-best-of-n-dev-selection-n8-v01/selection-approval.json \
  --output-dir /tmp/book25-best-of-n-dev-selection-n8-v01/scoring \
  --max-judge-http-requests 512
```

评分脚本会先核对本地服务上的 judge model、revision 和 prompt/rubric hash，再逐个评分。候选 family 若和校准 family 重叠，脚本会拒绝；超出重试计入的 HTTP 请求上限也会拒绝。完全相同的 prompt/completion hash 只打一次分，日志保存评分证据、输入 hash、延迟、尝试次数和 judge 版本，不保存第二份原始对话。需要看 `score-manifest.json` 的状态为 `candidate_pool_scored_pending_selection` 才能继续；部分失败的 pool 不能拿来选答案。

TRL v0.24.0 曾提供 `BestOfNSampler`，但该版官方文档已将其标记为弃用并说明将在 v0.25 移除。项目因此不把这段旧 helper API 当作当前依赖，而是把 candidate generation、评分和选择接口分别固定在本地脚本中；模型接口与目标容器仍待实际运行核验。[TRL v0.24.0 Best-of-N 文档](https://huggingface.co/docs/trl/v0.24.0/en/best_of_n)

打分完成后，在相同的 N=8 候选组上只改变候选预算。下面示例选择 N=4、最低分 1；N=1/2/8 使用相同输入和不同输出目录。此步骤在 selection families 上确定之后的 N 与 floor，不能查看 holdout 再回头调整。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/select_best_of_n.py \
  --candidates /tmp/book25-best-of-n-dev-selection-n8-v01/candidate-groups.jsonl \
  --generation-manifest /tmp/book25-best-of-n-dev-selection-n8-v01/generation-manifest.json \
  --scores /tmp/book25-best-of-n-dev-selection-n8-v01/scoring/candidate-scores.jsonl \
  --score-manifest /tmp/book25-best-of-n-dev-selection-n8-v01/scoring/score-manifest.json \
  --judge-profile /tmp/book25-direct-rlaif-v01/judge-profile.json \
  --judge-calibration-report /tmp/book25-direct-rlaif-calibration-audit-v01/direct-rlaif-calibration-report.json \
  --selection-approval /tmp/book25-best-of-n-dev-selection-n8-v01/selection-approval.json \
  --candidate-budget 4 \
  --selection-policy top1 \
  --min-overall-score 1 \
  --output-dir /tmp/book25-best-of-n-dev-selection-n8-v01/selected-n4

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py packet \
  --data-dir /tmp/book25-response-sft-v2 \
  --split dev \
  --predictions /tmp/book25-best-of-n-dev-selection-n8-v01/selected-n4/selected-response-predictions.jsonl \
  --family-plan /tmp/book25-best-of-n-family-plan-approved-v01.json \
  --family-role selection \
  --output-dir /tmp/book25-best-of-n-dev-selection-n8-v01/selection-human-review
```

人工审核包只含 selection families，且不显示 judge 分数和候选身份。按 challenge family、帮助性、流程约束、过度拒答和 critical failure 复核后，记录最终 N/floor、选择理由和成本，再进入独立 train 候选池；family 数门槛和一次盲评本身都不保证统计结论可靠。

## 18.3 离线拒绝采样：从候选池形成待审核 SFT 目标

拒绝采样把候选筛选接到训练数据构造上：对 prompt 生成 K 条回答，用 verifier、Reward Model 或校准 judge 筛除严重违规或低分候选，再把保留目标组成新的监督数据。Llama 2 的方案是每个 prompt 选最高分回答，再对筛选样本做类似 SFT 的梯度更新；ReST 则展示了按奖励阈值筛选多条生成样本后进行策略更新的做法。它们说明 top1 与阈值内多样本是不同的数据构造选择；论文模型、任务与损失不等于本项目配置，也不能预先决定客服项目该选哪一个。[Llama 2 §3.2.3](https://arxiv.org/abs/2307.09288) [ReST §2.2](https://arxiv.org/abs/2308.08998)

本项目的选择器提供两种离线数据合同。`top1` 先排除 judge 标出的 critical failure，再应用人工批准的最低分；然后在合格回答中按 `overall_score` 排序，分数并列时用固定 tie seed 哈希选一条。`all_passing` 使用相同硬门槛和分数下限，保留所有过门候选；同一个 prompt 下完全相同的 completion hash 只保留候选序号较小的一条。两个模式无候选合格时都记录 abstention。`selected-answers.jsonl` 按模式保存一条或多条训练候选；`selected-response-predictions.jsonl` 始终为每个 prompt 保存一条最高分合格回答，供已有 response 行为盲审工具评估 dev/holdout 上的 Best-of-N。

候选由已有 response-SFT LoRA policy 生成；拒绝采样后的两个 SFT 对照也应从这个相同 adapter 权重继续训练，避免把“筛选后继续训练”误写成“在底座上重新训练”。response runner 的 `--init-adapter-path` 只用于 LoRA 训练，会加载项目内带 `assistant_behavioral_response` lineage 的 adapter 并启用 adapter 参数训练；若未提供该参数，仍按原有行为从指定底座新建 LoRA。PEFT 0.22.0 默认加载 adapter 用于推理，设置 `is_trainable=True` 才表示继续训练。[PEFT 0.22.0 官方文档](https://huggingface.co/docs/peft/v0.22.0/guides/peft_model_config)

拒绝采样使用一个新的 train 候选池，不能把 dev selection 候选复制回训练集。先在 18.2 选定 N 和 floor；以下示例 N=4，因此训练池仍生成 8 个候选供同一 scorer 复用，再按 N=4 选择。候选由第十章 LoRA policy 生成。该训练池只在 train families 上生成，因此与 calibration/selection families 和 holdout 隔离。

```bash
CUDA_VISIBLE_DEVICES=1 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/generate_best_of_n_candidates.py \
  --dataset-dir /tmp/book25-response-sft-v2 \
  --split train \
  --adapter-path /tmp/book25-response-sft-lora/final_model \
  --candidate-count 8 \
  --seed 25018 \
  --output-dir /tmp/book25-best-of-n-train-n8-v01

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_best_of_n_approval.py \
  --candidates /tmp/book25-best-of-n-train-n8-v01/candidate-groups.jsonl \
  --generation-manifest /tmp/book25-best-of-n-train-n8-v01/generation-manifest.json \
  --judge-profile /tmp/book25-direct-rlaif-v01/judge-profile.json \
  --judge-calibration-report /tmp/book25-direct-rlaif-calibration-audit-v01/direct-rlaif-calibration-report.json \
  --output /tmp/book25-best-of-n-train-n8-v01/selection-approval.json

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/score_best_of_n_candidates.py \
  --candidates /tmp/book25-best-of-n-train-n8-v01/candidate-groups.jsonl \
  --generation-manifest /tmp/book25-best-of-n-train-n8-v01/generation-manifest.json \
  --judge-profile /tmp/book25-direct-rlaif-v01/judge-profile.json \
  --judge-calibration-report /tmp/book25-direct-rlaif-calibration-audit-v01/direct-rlaif-calibration-report.json \
  --selection-approval /tmp/book25-best-of-n-train-n8-v01/selection-approval.json \
  --output-dir /tmp/book25-best-of-n-train-n8-v01/scoring \
  --max-judge-http-requests 512

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/select_best_of_n.py \
  --candidates /tmp/book25-best-of-n-train-n8-v01/candidate-groups.jsonl \
  --generation-manifest /tmp/book25-best-of-n-train-n8-v01/generation-manifest.json \
  --scores /tmp/book25-best-of-n-train-n8-v01/scoring/candidate-scores.jsonl \
  --score-manifest /tmp/book25-best-of-n-train-n8-v01/scoring/score-manifest.json \
  --judge-profile /tmp/book25-direct-rlaif-v01/judge-profile.json \
  --judge-calibration-report /tmp/book25-direct-rlaif-calibration-audit-v01/direct-rlaif-calibration-report.json \
  --selection-approval /tmp/book25-best-of-n-train-n8-v01/selection-approval.json \
  --candidate-budget 4 \
  --selection-policy all_passing \
  --min-overall-score 1 \
  --output-dir /tmp/book25-best-of-n-train-n8-v01/selected-all-passing-n4
```

这是与 dev pool 分开的审批，因为 judge 的一次批准只绑定一个 exact candidate pool。train pool 仍须与人工校准 family 不重叠；审批中的最大 N 和最低分应沿用 dev selection 上冻结的设置。若改变 N、floor、judge profile 或 pool 内容，重新生成对应审批与评分，不复用旧结果。这里选择 `all_passing` 是为了让一份审核包同时支持两种训练数据集；dev/holdout 的在线 Best-of-N 仍按每个 prompt 输出最高分合格回答。

**候选结果还不能直接用于 SFT。** 每条记录明确写 `training_eligible=false`、`review_status=not_reviewed`。`prepare_best_of_n_rejection_sft.py` 会先核对 response-SFT manifest、train split、候选组、judge 分数、选择报告与审批的 hash 血缘，再为每个过门候选生成一条盲审项。审核包隐藏模型、分数、候选序号、源目标和 challenge family；同一个 prompt 可能出现多次，审核指引要求逐条按项目行为合同判断，不按 judge 排名挑选。模型和候选 lineage 保存在独立的 private 目录，交给审核者时只提供 reviewer 目录。审核一次即可为 top1 与 all_passing 两份训练集提供共同的人审决定。

命令状态：**静态审阅，未运行**。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_best_of_n_rejection_sft.py prepare-review \
  --dataset-dir /tmp/book25-response-sft-v2 \
  --candidate-dir /tmp/book25-best-of-n-train-n8-v01 \
  --score-dir /tmp/book25-best-of-n-train-n8-v01/scoring \
  --selection-dir /tmp/book25-best-of-n-train-n8-v01/selected-all-passing-n4 \
  --output-dir /tmp/book25-best-of-n-rejection-review-v01
```

审核者逐项处理模板，不能把 judge 选择当作金标。批准项需设置 `review_status=approved`、确认项目合同、打开个人学习训练准入、将 `training_split=train`，并选择 `target_basis=selected_candidate` 或 `reviewer_rewritten`；人工改写时要填写 `approved_target`。拒绝项标记 `review_status=rejected` 并留在 `exclude`。每项都要记录审核人、时间和简短理由；导出时不允许残留 `pending_review`。所有获批目标只能回到原 train family，不能改入 dev 或 holdout。

命令状态：**静态审阅，未运行**。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_best_of_n_rejection_sft.py export \
  --dataset-dir /tmp/book25-response-sft-v2 \
  --review-dir /tmp/book25-best-of-n-rejection-review-v01 \
  --review-file /tmp/book25-best-of-n-rejection-review-v01/reviewer/absolute-sft-review-template.jsonl \
  --training-selection-policy top1 \
  --output-dir /tmp/book25-response-sft-rejection-top1-v1

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_best_of_n_rejection_sft.py export \
  --dataset-dir /tmp/book25-response-sft-v2 \
  --review-dir /tmp/book25-best-of-n-rejection-review-v01 \
  --review-file /tmp/book25-best-of-n-rejection-review-v01/reviewer/absolute-sft-review-template.jsonl \
  --training-selection-policy all_passing \
  --output-dir /tmp/book25-response-sft-rejection-all-passing-v1
```

`top1` 导出器在所有过门并完成同一轮人审的候选中，按冻结的 proxy 分数与 tie seed 为每个 prompt 取一条；若这条被人拒绝，不会改取第二名。`all_passing` 导出每个审核者批准的过门候选。同一条 prompt 因此可能在 all_passing 数据中出现多个训练目标，样本量与提示权重会改变。两套导出分别记录候选策略、训练选择策略、父样本、候选、评分审批、审核包与人工 target 的 hash；dev 与 holdout 保持原样。全参数与 LoRA 都由第九章同一 runner 支持。

命令状态：**静态审阅，未运行**。

```bash
CUDA_VISIBLE_DEVICES=1 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-rejection-top1-v1 \
  --output-dir /tmp/book25-best-of-n-rejection-sft-lora-v01 \
  --method lora \
  --init-adapter-path /tmp/book25-response-sft-lora/final_model \
  --preflight-only

CUDA_VISIBLE_DEVICES=1 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-rejection-all-passing-v1 \
  --output-dir /tmp/book25-best-of-n-rejection-sft-all-passing-lora-v01 \
  --method lora \
  --init-adapter-path /tmp/book25-response-sft-lora/final_model \
  --preflight-only
```

这两个预检输出目录可直接供同分支的正式训练命令复用；runner 只在目录中唯一文件是本 runner 写入的匹配 `preflight-report.json` 时允许继续，并会用本次数据合同重新生成预检报告。若目录还含 checkpoint、预测或其他文件，必须另选输出目录或显式按断点续训流程操作。

两个预检都通过后，从同一 response-SFT adapter 分别继续训练；初始 adapter 的 LoRA 结构与权重由工件继承，两个分支使用相同随机种子、batch、优化器配置和 optimizer step 数，但各自新建 optimizer state。以下用 100 个 optimizer step 作起点。固定 step budget 可以对齐更新次数，数据集大小与每个 prompt 的目标数仍不同，结果还需报告实际访问的样本和 token 数。训练入口会在 preflight、run report 和模型 lineage 中记录初始 adapter 路径、tree hash、底座 revision 与配置；并接受 `synthetic_best_of_n_rejection_reviewed` 来源、保留逐条人审 provenance。

JSON sidecar 预检还不能证明目标容器的 PEFT loader 能成功读权重，也不能证明 adapter 参数确实可训练。单独做一次实际模型/adapter 加载检查；它会报告模型与 adapter 加载时间、进程峰值显存、总参数和可训练参数，不建立 optimizer，也不更新权重：

命令状态：**静态审阅，未运行**。

```bash
CUDA_VISIBLE_DEVICES=1 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-rejection-top1-v1 \
  --output-dir /tmp/book25-best-of-n-adapter-load-check-v01 \
  --method lora \
  --init-adapter-path /tmp/book25-response-sft-lora/final_model \
  --precision fp16 \
  --adapter-load-only
```

只有 `adapter-load-report.json` 显示 PEFT loader 成功、`0 < trainable_parameter_count < parameter_count` 且初始 tree hash 符合预期后，才启动上面两条训练命令。

命令状态：**静态审阅，未运行**。

```bash
CUDA_VISIBLE_DEVICES=1 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-rejection-top1-v1 \
  --output-dir /tmp/book25-best-of-n-rejection-sft-lora-v01 \
  --method lora \
  --init-adapter-path /tmp/book25-response-sft-lora/final_model \
  --seed 25018 \
  --max-steps 100

CUDA_VISIBLE_DEVICES=1 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-rejection-all-passing-v1 \
  --output-dir /tmp/book25-best-of-n-rejection-sft-all-passing-lora-v01 \
  --method lora \
  --init-adapter-path /tmp/book25-response-sft-lora/final_model \
  --seed 25018 \
  --max-steps 100
```

用 dev 预测包进行独立行为复核，不以训练 loss 或候选 judge 分数判断是否晋级：

命令状态：**静态审阅，未运行**。

```bash
CUDA_VISIBLE_DEVICES=2 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-rejection-top1-v1 \
  --output-dir /tmp/book25-best-of-n-rejection-sft-dev-eval-v01 \
  --method lora \
  --adapter-path /tmp/book25-best-of-n-rejection-sft-lora-v01/final_model \
  --eval-only \
  --eval-split dev

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py packet \
  --data-dir /tmp/book25-response-sft-rejection-top1-v1 \
  --split dev \
  --predictions /tmp/book25-best-of-n-rejection-sft-dev-eval-v01/dev-response-predictions.jsonl \
  --output-dir /tmp/book25-best-of-n-rejection-sft-top1-dev-review-v01

CUDA_VISIBLE_DEVICES=2 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-rejection-all-passing-v1 \
  --output-dir /tmp/book25-best-of-n-rejection-sft-all-passing-dev-eval-v01 \
  --method lora \
  --adapter-path /tmp/book25-best-of-n-rejection-sft-all-passing-lora-v01/final_model \
  --eval-only \
  --eval-split dev

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py packet \
  --data-dir /tmp/book25-response-sft-rejection-all-passing-v1 \
  --split dev \
  --predictions /tmp/book25-best-of-n-rejection-sft-all-passing-dev-eval-v01/dev-response-predictions.jsonl \
  --output-dir /tmp/book25-best-of-n-rejection-sft-all-passing-dev-review-v01
```

只有在 dev 盲审与成本比较后冻结了 N、floor 和 rejection-SFT 数据合同，才能读取 holdout。应只对预先选定的训练分支生成一次最终盲审包，holdout 不能用于在 top1 与 all_passing 之间二次选型。选择器与导出器已静态交付两种合同，但本地尚无已批准 review file、rejection-SFT manifest、训练 checkpoint 或盲评报告；目标容器运行后还需核对两套样本数、逐 prompt 目标数、训练 token 暴露和代码兼容性。

## 18.4 冻结选择、对照训练与最终 holdout

18.2 已在 selection families 上用同一 N=8 候选池挑选 N 与最低分；18.3 在 train families 上用同一份候选、分数和人审决定，比较 top1 与 all_passing 两种 rejection-SFT 数据合同。先在 dev 盲审和成本表中冻结一种训练合同，再在完全未参与校准、选 N、调 floor 或训练的 holdout 上做一次最终核验。holdout pool 使用已选 LoRA policy、N=8 生成预算和冻结的 N/floor；它单独审批、评分和选择，不能拿 holdout judge score 或人评切换训练合同或改配置。

命令状态：**静态审阅，未运行**。

```bash
CUDA_VISIBLE_DEVICES=1 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/generate_best_of_n_candidates.py \
  --dataset-dir /tmp/book25-response-sft-v2 \
  --split holdout \
  --adapter-path /tmp/book25-response-sft-lora/final_model \
  --candidate-count 8 \
  --seed 25018 \
  --output-dir /tmp/book25-best-of-n-holdout-n8-v01

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_best_of_n_approval.py \
  --candidates /tmp/book25-best-of-n-holdout-n8-v01/candidate-groups.jsonl \
  --generation-manifest /tmp/book25-best-of-n-holdout-n8-v01/generation-manifest.json \
  --judge-profile /tmp/book25-direct-rlaif-v01/judge-profile.json \
  --judge-calibration-report /tmp/book25-direct-rlaif-calibration-audit-v01/direct-rlaif-calibration-report.json \
  --output /tmp/book25-best-of-n-holdout-n8-v01/selection-approval.json

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/score_best_of_n_candidates.py \
  --candidates /tmp/book25-best-of-n-holdout-n8-v01/candidate-groups.jsonl \
  --generation-manifest /tmp/book25-best-of-n-holdout-n8-v01/generation-manifest.json \
  --judge-profile /tmp/book25-direct-rlaif-v01/judge-profile.json \
  --judge-calibration-report /tmp/book25-direct-rlaif-calibration-audit-v01/direct-rlaif-calibration-report.json \
  --selection-approval /tmp/book25-best-of-n-holdout-n8-v01/selection-approval.json \
  --output-dir /tmp/book25-best-of-n-holdout-n8-v01/scoring \
  --max-judge-http-requests 512

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/select_best_of_n.py \
  --candidates /tmp/book25-best-of-n-holdout-n8-v01/candidate-groups.jsonl \
  --generation-manifest /tmp/book25-best-of-n-holdout-n8-v01/generation-manifest.json \
  --scores /tmp/book25-best-of-n-holdout-n8-v01/scoring/candidate-scores.jsonl \
  --score-manifest /tmp/book25-best-of-n-holdout-n8-v01/scoring/score-manifest.json \
  --judge-profile /tmp/book25-direct-rlaif-v01/judge-profile.json \
  --judge-calibration-report /tmp/book25-direct-rlaif-calibration-audit-v01/direct-rlaif-calibration-report.json \
  --selection-approval /tmp/book25-best-of-n-holdout-n8-v01/selection-approval.json \
  --candidate-budget 4 \
  --selection-policy top1 \
  --min-overall-score 1 \
  --output-dir /tmp/book25-best-of-n-holdout-n8-v01/selected-n4

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py packet \
  --data-dir /tmp/book25-response-sft-v2 \
  --split holdout \
  --predictions /tmp/book25-best-of-n-holdout-n8-v01/selected-n4/selected-response-predictions.jsonl \
  --output-dir /tmp/book25-best-of-n-holdout-n4-review-v01
```

`selected-response-predictions.jsonl` 与第十一章盲审器兼容。评分审批要为这份 holdout pool 单独生成；train 和 holdout pool 不使用 dev family plan，但审批/评分器会核对 split family 不与 calibration families 重叠。项目还应对 rejection-SFT checkpoint 使用第十一章的独立行为评估入口，至少比较帮助性、流程约束、严重失败、过度拒答、训练时长、峰值显存和生成成本。所有 holdout 结果只进入最终报告；若发现问题，要新增 challenge families 或新版本 holdout，再开始下一轮，而不是把这批 holdout 继续当盲测。

为对照“原 response-SFT policy”和已由 dev 选定的“rejection-SFT policy”，在最终冻结后对同一 holdout split 各生成一次预测并盲审。下面以 top1 分支作为路径示例；若 dev 已选 all_passing，只将 rejection-SFT 数据目录和 adapter 路径替换为 all_passing 分支对应工件，并保持独立的输出目录。不要根据 holdout 再选数据合同、LoRA 配置或修改 rejection target；若需继续优化，先建立新的独立 holdout 版本。

```bash
CUDA_VISIBLE_DEVICES=2 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-v2 \
  --output-dir /tmp/book25-best-of-n-base-sft-holdout-v01 \
  --method lora \
  --adapter-path /tmp/book25-response-sft-lora/final_model \
  --eval-only \
  --eval-split holdout

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py packet \
  --data-dir /tmp/book25-response-sft-v2 \
  --split holdout \
  --predictions /tmp/book25-best-of-n-base-sft-holdout-v01/holdout-response-predictions.jsonl \
  --output-dir /tmp/book25-best-of-n-base-sft-holdout-review-v01

CUDA_VISIBLE_DEVICES=2 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_behavioral_response.py \
  --input-dir /tmp/book25-response-sft-rejection-top1-v1 \
  --output-dir /tmp/book25-best-of-n-rejection-sft-holdout-v01 \
  --method lora \
  --adapter-path /tmp/book25-best-of-n-rejection-sft-lora-v01/final_model \
  --eval-only \
  --eval-split holdout

python3 projects-25-vertical-post-training/customer-support-workflow/scripts/review_behavioral_sft_predictions.py packet \
  --data-dir /tmp/book25-response-sft-rejection-top1-v1 \
  --split holdout \
  --predictions /tmp/book25-best-of-n-rejection-sft-holdout-v01/holdout-response-predictions.jsonl \
  --output-dir /tmp/book25-best-of-n-rejection-sft-holdout-review-v01
```

比较时记录候选生成总 token/时间、unique 候选比例、judge 请求与重试、选中/abstain 数、critical failure 排除数、人工评价和最终模型训练/服务成本。不能仅比较 winner 的 judge score，因为每组都挑最大值，N 越大最大值自然更容易上升；真正关心的是独立人评中的正确、有帮助、安全边界和过度拒答，并按 challenge family、语言、风险和回答长度分片。[Best-of-N 策略评估研究](https://arxiv.org/abs/2502.12668)讨论了代理 reward 错配造成 reward hacking 的风险；它提示需要审计，并不证明某个正则化方案在当前客服项目有效。

## 18.5 筛选器失配、reward hacking 与候选多样性

Reward Model 或 LLM judge 只是人工目标的代理。随着候选数增加，选择器有更多机会碰到代理分数偏高却真实质量差的回答。比如客服答复可能靠客套语获得高帮助性评分，却漏问订单标识；也可能用长篇政策解释掩饰它其实没有系统访问权限。严重失败 gate 可以挡住已定义的红线，却挡不住 rubric 没写到的业务错误。长度、礼貌程度、模板、语言、拒答倾向和 family 难度都要做切片；重复候选也要报告，否则请求数看似高、有效多样性却很低。

选出的回答经过独立人工盲评后，才知道选择器有没有把可观察质量挑对。对照随机抽样、N=1、较小 N 与较大 N；若 judge score 随 N 上升而人评帮助性不升、critical failure 漏检增加、或少数语言/难例变差，应减少候选预算、修订 scorer 或改用 verifier 与人工接管组合。长度惩罚、KL 正则等方法可作为新对照，但要单独实现、校准并评估，不能把论文中的收益直接当成客服场景结论。

## 18.6 根据质量与成本决定是否保留筛选步骤

一次 Best-of-N 请求至少包含 N 次 policy generation，之后还要对候选调用 verifier、RM 或 judge；如果每条候选都走独立 LLM judge，评估成本也近似随 N 增长。它适合模型已有多种可接受回答、单条评分延迟可以接受、且评分器经过独立校准的任务。对强实时、judge 易被操纵、候选重复多或允许错误候选代价很高的请求，直接一次生成并交由人工/规则审核可能更合适。

离线 rejection sampling 还要加上审核标注和 SFT 的成本；训练后要重新测行为而不是只看生成池分数。可能的结果包括：在线 Best-of-N 有价值但训练候选不够多样；rejection-SFT 提高某类行为但损害其他能力；或者两条都不如直接 SFT。被淘汰分支仍保存配置、候选 lineage、盲评与成本证据。项目当前已静态交付候选生成、经单独授权的 judge 评分/选择、候选绝对审核与 response-SFT 数据导出入口；judge 审批、训练数据审核、模型/服务运行和行为盲评都待实际完成，再依据结果补写本章正文和结构。
