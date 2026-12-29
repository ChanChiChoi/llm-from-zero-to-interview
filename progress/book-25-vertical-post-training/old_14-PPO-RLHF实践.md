# 第十四章：用奖励驱动在线策略更新：PPO、RLOO 与 REINFORCE++

本章把第十二章经审核的人工偏好和第十三章训练的 Reward Model 接入在线策略更新。当前已交付 PPO、RLOO、REINFORCE++ 与 REINFORCE++-baseline 的数据入口或复用方式、隔离依赖、训练脚本及启动步骤；真实人审准入、目标容器实跑和项目行为评估均未完成。交付目标是跑通 prompt-only rollout、奖励/参考策略 KL、策略更新和独立人工比较。某条路线实测后被淘汰，也算完成该方法实践。

目前没有可用的人类偏好训练集、0.5B Reward Model、冻结 holdout 审计或 PPO/RLOO 输出。因此本章提供的是代码、依赖和运行步骤，不记录任何实验结果。第九至十一章原有 raw_action_event 动作 JSON 仍不兼容本章自然语言客服响应。本轮新增了 `assistant_behavioral_response` SFT 数据审核/导出、全参数与 LoRA 训练入口；样本仍待人工审核、训练未运行。LoRA 分支在满足目标模式、底座 revision 和 report hash 后可作为在线策略起点，但目前还没有可接入的已训练 adapter。

## 14.1 从固定偏好对转向在线采样

偏好比较给出的监督是“同一请求下，回答 A 比回答 B 更符合 rubric”。第十三章的 Reward Model 把这个相对比较拟合成对完整 prompt/response 的单标量打分 \(r_\phi(x,y)\)。它不是客服事实库，也不是独立的安全判定器，只近似当前标注者和 rubric 的选择。

PPO 将这一分数用于新生成的回答。一次生成和更新大致经过下列对象：

| 对象 | 本章职责 | 项目输入边界 |
| --- | --- | --- |
| Policy \(\pi_\theta\) | 根据请求采样回答，并接受 PPO 更新 | 同目标模式的项目 SFT；缺失时可用单独标注的通用 Instruct 支线 |
| Reference \(\pi_{\mathrm{ref}}\) | 约束新策略远离初始策略 | LoRA 下由禁用 policy adapter 得到；不另存完整参考模型 |
| Reward Model \(r_\phi\) | 对 prompt 与新回答评分 | 必须与 policy 的模型、revision、tokenizer、模板及目标模式匹配 |
| Value model \(V_\psi\) | 估计生成序列中各 token 状态的价值，供 GAE 计算 | 本章用同一 base 的新 value head，冻结 backbone，只训练 score head；这是待实测的内存折中 |

一个 rollout batch 中，policy 对 prompt 采样回答；程序计算 policy 和 reference 对回答 token 的 log-prob 差，形成近似 KL 惩罚；Reward Model 在回答末端给出标量分数。PPO 再由 value 和 GAE 估算 advantage/return，RLOO 则用同一 prompt 下其他采样结果的奖励构造 leave-one-out baseline。两者的更新信号都要检查代理奖励是否对应项目目标。

PPO 的 clipping 目标源于控制策略单次更新幅度，让同一批采样可用于多个 minibatch 优化；它不能保证任务指标不退化。原论文实验是机器人控制、Atari 等 benchmark，不是客服对齐实验。[PPO 原论文](https://arxiv.org/abs/1707.06347)

这就是离线偏好优化与在线策略更新的工程分岔：DPO 直接在离线 chosen/rejected 上更新 policy；PPO/RLOO 则需要兼容的 RM、prompt 池、新回答 rollout 和参考策略 KL。PPO 另需 value/critic 与 GAE；RLOO 不训练 PPO 式 critic。两种路线都须在同一项目评估合同下比较，不能把 reward 分数或训练 loss 当作胜负依据。

## 14.2 检查策略、参考、奖励与价值模型的准入

第十三章默认从 Qwen2.5-3B-Instruct 训练 RM，而本章先选固定 revision 的 Qwen2.5-0.5B-Instruct，以降低三个 backbone 在一张卡上同时驻留的起步负担。模型卡列出约 0.5B 参数和 Apache-2.0 许可，但这不能证明目标容器兼容、显存足够或客服质量达标。[Qwen2.5-0.5B-Instruct 模型卡](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

所以要用第十二章的同一批已审核偏好，单独训练 0.5B RM：第十三章脚本支持传入模型 ID 和 revision，但当前默认值仍是 3B。RM 和 policy 的 ID、revision、目标模式、tokenizer 模板必须一致；不能将 3B RM 接到 0.5B policy，也不能把 raw_action_event SFT 当自然语言响应 policy。

进入可晋级 PPO/RLOO 实验前，以下证据必须齐全：

- RM run manifest 显示训练完成、target mode 为 assistant_behavioral_response、promotion_eligible 为 true，且最终 adapter/模型文件 hash 与 manifest 相符。
- RM audit 使用 frozen-holdout 或 external 人工偏好数据，不是训练/调参用 validation；audit v0.3 必须证明 holdout family 与 RM 请求过的 train/validation family 不相交，并核验人工评估数据与候选、审批 sidecar、review report 的来源一致性。其 target mode、base model/revision、模型配置 hash 和 chat-template hash 与将要运行的 PPO 相符。
- PPO、RLOO、REINFORCE++ 共用 `reward_audit_contract.py` 检查评估反馈来源。晋级用的 frozen-holdout/external 必须来自 `human_preference`；本地审核导出的 frozen-holdout 还必须带完整 `evaluation_source_provenance`，包含候选、审批 sidecar、review report/evidence 的 hash、pair 数、reviewer 门槛和 `heldout_eval` 资格。AI preference audit 只能留在显式非晋级 validation pilot。对 external 数据，脚本要求人类偏好来源但不假装验证本地 review sidecar 血缘，数据来源与资格仍需人工审查并写入准入记录。
- prompt pool 只从该 RM 的 train split 提取 prompt，不包含 chosen/rejected，也不使用 validation 或 holdout 请求；prompt pool manifest 与 RM 的训练文件和数据 manifest hash 对应。
- 人工在仓库外填写准入 sidecar，将本次 RM run manifest、holdout audit 和 PPO prompt manifest 的 SHA-256 固定到同一个决定中。PPO 脚本要求三种 hash 全部匹配。
- 固定一张可用 GPU 和目标容器的真实显存余量。不能以宿主机显卡型号、模型文件大小或可导入 Python 包替代一次 rollout 和峰值显存记录。

如果只有通用 Instruct，可先把 policy-origin 标为 external_general_instruct，完成一条方法试跑，但不能称为“项目 SFT → 在线 RL”。现在已有自然语言响应型 SFT 的 LoRA 代码入口；等审核数据、训练和同一 holdout rubric 通过后，可把其 run-report.json 与 adapter 交给本章做项目策略支线。本章仍会检查 target mode 和 base revision；当前 raw-action SFT 会在启动前被拒绝。

## 14.3 从 Reward train split 准备 prompt-only 数据

在线 rollout 输入是请求 prompt，而不是人工偏好中的 chosen/rejected。为避免答案泄漏或把评估数据回灌训练，转换脚本只接受第十三章 train.jsonl，并验证它与 reward-dataset-manifest.json 的 hash 相符。PPO 入口将 prompt 预编码成 token IDs；RLOO 入口保留 TRL 所需的 conversational `prompt` 消息，由 Trainer 用 policy tokenizer 在运行时编码。

第十三章的依赖环境固定 TRL 1.19.0；在该环境中用相同审核后的偏好输入准备数据，再把 model ID/revision 指向 0.5B。不要在这一步切换成 PPO 的 TRL 1.9.0 环境：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_reward_model_data.py \
  --canonical-input /tmp/book25-preferences-train-v02.jsonl \
  --output-dir /tmp/book25-reward-data-05b-v01 \
  --validation-fraction 0.2 \
  --seed ch13-family-split-05b-v01 \
  --min-annotators 1

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_reward_model.py \
  --train-data /tmp/book25-reward-data-05b-v01/train.jsonl \
  --validation-data /tmp/book25-reward-data-05b-v01/validation.jsonl \
  --dataset-manifest /tmp/book25-reward-data-05b-v01/reward-dataset-manifest.json \
  --output-dir /tmp/book25-rm-05b-lora-v01 \
  --model-id Qwen/Qwen2.5-0.5B-Instruct \
  --model-revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --mode lora --max-length 2048 --max-steps 40 \
  --batch-size 1 --eval-batch-size 1 --gradient-accumulation-steps 8 \
  --learning-rate 0.0001
~~~

以上 RM 命令只有在 canonical preference 已获批并符合前置准入后才运行；仓库里现有九组 rubric pilot 和九条待审 prompt 不满足条件。Reward Model 训练和冻结 holdout audit 的完整解释仍以[第十三章](old_13-Reward-Model训练与审计.md)为准。

冻结 holdout 必须是从未进入 RM train/validation、也未用于选择 LoRA rank、学习率、长度或停止步数的独立人工偏好集。development 数据可以用于这些方法选择，但不能被称为 holdout，也不能用于 PPO/RLOO/REINFORCE++ 晋级准入。若 frozen holdout 已在仓库外按第十二章协议审核并整理为 evaluation-only 格式，再运行审计：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/audit_reward_model.py \
  --reward-model /tmp/book25-rm-05b-lora-v01/final \
  --data /tmp/book25-preferences-heldout-eval-v02.jsonl \
  --evaluation-split frozen-holdout \
  --source-candidates /tmp/book25-model-candidates-v02/model-candidate-pairs.jsonl \
  --approval-sidecar /tmp/book25-model-candidates-v02/approval-sidecar.json \
  --review-report /tmp/book25-preference-audit-approved.json \
  --output /tmp/book25-rm-05b-frozen-holdout-audit-v03.json
~~~

本审计命令只读取 holdout，不把它转入 PPO prompt pool。RM audit 会比较评估 JSONL 与 review report 登记的导出 hash、pair 数及 family 数，并逐例重验来源候选、审批资格、review summary、chosen/rejected 文本和完整 lineage。它能发现所交工件之间的断链或不一致；它不认证 reviewer 身份，也不能证明 holdout 在选型期间确实未被查看。人工准入 sidecar 需绑定这次 audit 文件的 hash。

现在切换到独立 PPO 环境。PyTorch 仍由用户按目标容器 CUDA 版本单独安装，再安装本章依赖：

~~~bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-ppo.txt
python3 -c "import torch, trl, transformers; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), trl.__version__, transformers.__version__)"
~~~

准备 rollout prompt 池时只读 train split，并把产物放在仓库外：

~~~bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_ppo_prompt_pool.py \
  --train-data /tmp/book25-reward-data-05b-v01/train.jsonl \
  --dataset-manifest /tmp/book25-reward-data-05b-v01/reward-dataset-manifest.json \
  --model-id Qwen/Qwen2.5-0.5B-Instruct \
  --model-revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --max-input-tokens 1024 \
  --output-dir /tmp/book25-ppo-prompts-05b-v01
~~~

脚本去重相同 prompt，保留 challenge family 集合，并生成只有 token IDs 的 train-prompts.jsonl 与哈希 manifest。它不会保存 prompt 原文到 manifest。默认使用完整 train split，至少覆盖两个独立 challenge family；如果显式传入 `--challenge-families FAMILY_A,FAMILY_B`，则只导出这些已存在的训练 family，允许单领域 prompt pool，但仍要求有足够的不同 prompt 满足 PPO batch。这个可选筛选用于给第23章的多教师 on-policy 蒸馏准备独立领域 RL 教师：每个教师各有 prompt pool 和输出目录，不能只改教师 ID。空集、过短或过长 prompt 会明确失败，需回到样本合同处理，不应静默截断。全合成/手写 pilot 只有显式加 `--allow-pilot` 才能生成，产物被标成不可晋级。

### 14.3.1 为多教师蒸馏保留领域训练池

当后续实验要训练多个领域 RL teacher 时，为每个 teacher 使用相同的策略模型、revision、响应型 SFT adapter 和 RM 起点，只变化已批准的训练 `challenge_family_id` 集合与独立 run/output 目录。`prepare_ppo_prompt_pool.py --challenge-families ...` 将所选 family IDs、prompt JSONL hash 和来源 manifest hash 写入 pool manifest；PPO run report 与 `final_policy/model_lineage.json` 保留该 family 清单及共同 SFT adapter/checkpoint hash。这样第23章可拒绝底座不一致、SFT 起点不同或训练/路由领域不匹配的教师。该检查只保证报告中的工件血缘与 family 声明一致，不替人审 RM、奖励和样本，也不证明某教师真实具备所声明的专长。

## 14.4 固定 PPO 版本，创建 RM 人工准入记录

第十三章锁定 TRL 1.19.0 的 RewardTrainer；该版本文档没有 PPO 页面。TRL v1.9.0 有独立 PPO 文档与实验命名空间源码，所以本章建立隔离的 requirements-ppo.txt，锁 TRL 1.9.0，不混用两个环境。[TRL 1.19.0 PPO 文档入口](https://huggingface.co/docs/trl/v1.19.0/ppo_trainer) · [TRL 1.9.0 PPO 文档](https://huggingface.co/docs/trl/v1.9.0/en/ppo_trainer)

v1.9.0 的 PPOTrainer 接收 policy、ref_model、reward_model、value_model、train_dataset、eval_dataset 和 processing_class。使用 PEFT 时可将 ref_model 留空，TRL 在 reference 计算阶段禁用 policy adapter；非 PEFT 路线需额外加载策略副本。该版本仍会构造 eval dataloader，即使 eval_strategy 关闭；脚本把 train prompts 传入该接口只为满足构造，不会将其视作 eval 或 holdout。[TRL v1.9.0 PPOTrainer API 与源码](https://github.com/huggingface/trl/blob/v1.9.0/trl/experimental/ppo/ppo_trainer.py)

完成独立 holdout RM audit 后，把准入记录写到仓库外，例如 /tmp/book25-ppo-rm-admission-v02.json。hash 从本次真实产物计算，不要照抄占位文字；两个 feedback source 字段从对应 run manifest 和 audit 原样复制：

~~~json
{
  "schema_version": "ppo-rm-admission-v0.2",
  "decision": "approved_for_ppo_experiment",
  "reviewer_alias": "reviewer-a",
  "reviewed_at": "2026-12-09T00:00:00Z",
  "reward_model_run_manifest_sha256": "replace-with-real-sha256",
  "reward_model_audit_sha256": "replace-with-real-sha256",
  "ppo_prompt_manifest_sha256": "replace-with-real-sha256",
  "reward_feedback_source": "human_preference",
  "reward_evaluation_feedback_source": "human_preference",
  "scope": "small experimental PPO branch; no automatic model promotion"
}
~~~

这是一条由人审查的项目准入记录，不是程序替你判断 RM 好坏的阈值。审查者应阅读 holdout 的总体和切片结果、过度拒绝/安全/事实/长度行为、样本量和 family 数，再决定是否允许进入一个小 PPO 分支。sidecar 除工件 hash 外，还明确记下 RM 训练偏好来源和 audit 评估偏好来源；runner 会把它们与 run manifest 的 `feedback_source`、audit 的 `evaluation_feedback_source` 逐一比对。示例中的 `human_preference` 只适用于对应工件确实记载该值的情况，AI preference 训练配人工评估时应如实填写 `ai_preference` 与 `human_preference`。训练脚本会要求 audit v0.3 的 `challenge_families_disjoint` 状态；本地 frozen-holdout 还需完整的 `evaluation_source_provenance`，并绑定 audit 文件 hash。family 检查只能发现分组 ID 重叠，来源检查只能核对提交文件彼此一致，二者都不能证明 holdout 已在人为流程中封存，也不能代替判断 RM 是否有用。reviewer alias 和时间是自报字段，不是数字签名或身份认证；NIST 对数字签名的用途包括检测未授权修改和认证签名者身份，见 [FIPS 186-5](https://csrc.nist.gov/pubs/fips/186-5/final)。RM 分数升高不能作为批准理由。旧的 admission v0.1 不再被 runner 接受，需按本模板重建。

## 14.5 运行单卡 LoRA PPO 短实验

首跑刻意很小：2 条 prompt 一个 batch、8 episodes、1 个 PPO epoch、128 个新 token；total-episodes 必须整除 batch-size。TRL 源码对单样本 minibatch 的 advantage whitening 有边界问题，因此这里不将 batch 设为 1。短跑用于检查接口和方向，不代表充分训练或稳定结论。

通用 Instruct 起点命令如下。路径需替换成真实生成的外部产物：

~~~bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_ppo_rlhf.py \
  --prompts /tmp/book25-ppo-prompts-05b-v01/train-prompts.jsonl \
  --prompt-manifest /tmp/book25-ppo-prompts-05b-v01/ppo-prompt-pool-manifest.json \
  --reward-model-dir /tmp/book25-rm-05b-lora-v01/final \
  --reward-run-manifest /tmp/book25-rm-05b-lora-v01/run-manifest.json \
  --reward-audit /tmp/book25-rm-05b-frozen-holdout-audit-v03.json \
  --rm-admission /tmp/book25-ppo-rm-admission-v02.json \
  --policy-origin external_general_instruct \
  --policy-model-id Qwen/Qwen2.5-0.5B-Instruct \
  --policy-model-revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --total-episodes 8 --batch-size 2 --response-length 128 \
  --learning-rate 0.00001 --kl-coef 0.05 \
  --output-dir /tmp/book25-ppo-05b-general-v01
~~~

脚本强制单进程可见一张 CUDA 卡，核验包版本、Reward 模型工件 hash、RM 审计范围、policy/RM base revision、chat-template 和 prompt 数据血缘。第九章的响应型 LoRA 训练入口会输出满足 `target_mode`、`base_model_name_or_path` 和 `base_revision` 检查所需的 report 与 adapter 目录；数据获审且训练成功后，设置 `--policy-origin project_sft` 并传 `--policy-report` 与 `--policy-adapter-dir`。PPO 完成后，run manifest 还会记录该 SFT adapter hash、prompt family 清单以及最终 `final_policy/model_lineage.json` 的 hash-bound artifact inventory，供第23章核验多个领域教师是否共享同一个 SFT 起点。当前还没有可传入的训练产物；raw_action_event adapter 会被拒绝。

当前预计同驻 policy、Reward 和 value 三个约 0.5B backbone；FP16 原始权重约 3 GB，加上 policy/value head、激活、rollout、中间张量和优化器状态后会更高。PEFT 参考策略不复制第四份权重，但不意味着整个训练只需这 3 GB。V100 32GB 容量是否够用必须看实际峰值；如果 OOM，应先缩短 response、prompt 和 rollout batch，再记录调整前后，不要直接把失败改写成成功。

Value backbone 冻结、score head 可训练，以及 LoRA policy 的 all-linear 注入是这份脚本为小单卡分支选的配置。它们降低了优化器状态，但可能影响价值估计质量；先看 value loss、explained variance（若日志提供）和策略稳定性，再考虑训练更大的 value adapter 或改用不同 PPO 实现。

## 14.6 RLOO：按同一 prompt 的其他样本构造 leave-one-out baseline

RLOO 是在线 REINFORCE 路线。对同一个 prompt 采样 $G$ 个回答，RM 分别打分并结合参考策略 KL 形成每个回答的序列级奖励 $r_i$。第 $i$ 个回答的 baseline 是同组其余 $G-1$ 个奖励的平均值；这是 RLOO 原论文和固定 TRL 版本的核心采样合同。[RLOO 原论文](https://aclanthology.org/2024.acl-long.662/) · [TRL v1.19.0 RLOO 文档](https://huggingface.co/docs/trl/v1.19.0/en/rloo_trainer)

\[
b_i = \frac{1}{G-1}\sum_{j\ne i}r_j,\qquad A_i=r_i-b_i.
\]

因此 $G=2$ 时，每个回答的 advantage 就是自己与同 prompt 另一个回答的奖励差。这个 baseline 不训练 value/critic；如果一组回答得到相同奖励，组内优势为零，策略没有可用的相对偏好信号。组内差异也只反映当前 RM 和采样分布，不说明绝对质量达标。

### 14.6.1 建立 RLOO conversational prompt pool

RLOO v1.19.0 接收只有 `prompt` 列的标准或 conversational 数据。这里保留 role/content 消息结构，不把 prompt 预先改成 PPO 脚本用的 token ID。脚本校验获批偏好数据 train split 的 hash、行数、family、review 状态和 `assistant_behavioral_response` 目标模式；使用 policy tokenizer 统计长度并按实际 token 序列去重。导出的 JSONL 不含 chosen/rejected、validation 或 holdout。

```bash
python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_rloo_prompt_pool.py \
  --train-data /tmp/book25-reward-data-05b-v01/train.jsonl \
  --dataset-manifest /tmp/book25-reward-data-05b-v01/reward-dataset-manifest.json \
  --model-id Qwen/Qwen2.5-0.5B-Instruct \
  --model-revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --max-input-tokens 1024 \
  --output-dir /tmp/book25-rloo-prompts-05b-v01
```

全手写/合成 pilot 需显式传 `--allow-pilot`；产物 manifest 会保持 `promotion_eligible=false`。超长样本不会静默截断，应回到数据合同中缩短或拆分。

### 14.6.2 固定 RLOO API 与参考策略来源

RLOO 使用 `requirements-rloo.txt` 锁定 TRL 1.19.0，与旧 PPO 的 TRL 1.9.0 隔离。新 API 使用 `num_generations`、`beta`、`num_iterations` 和 `max_steps`，不要把旧实现的 `rloo_k`、`kl_coef` 或 episode 参数直接复制过来。短跑固定 `num_iterations=1`、`normalize_advantages=false`，便于先观察单步 on-policy RLOO 的组内奖励与 KL。

当从项目 SFT LoRA adapter 开始时，RLOOTrainer 会在同一个 PEFT model 中复制一个冻结 `ref` adapter；policy 继续训练 `default` adapter，reference 对应初始 SFT 行为，不额外复制完整 backbone。通用 Instruct 起步时，Trainer 在 base 上创建新 LoRA adapter，并以禁用该 adapter 的 base 行为作为 reference。二者是不同的策略起点，不能混成一个实验结果。[TRL v1.19.0 RLOO 源码](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/rloo_trainer.py)

### 14.6.3 审批奖励模型并运行极短更新

通过冻结 holdout audit 后，人工逐项查看 RM 的排序表现、分歧、过度拒绝、安全/事实/长度切片和 family 覆盖，再把本次 RM run manifest、audit 与 RLOO prompt manifest 的 hash 写入独立 sidecar：

```json
{
  "schema_version": "rloo-rm-admission-v0.2",
  "decision": "approved_for_rloo_experiment",
  "reviewer_alias": "reviewer-a",
  "reviewed_at": "2026-12-09T00:00:00Z",
  "reward_model_run_manifest_sha256": "replace-with-real-sha256",
  "reward_model_audit_sha256": "replace-with-real-sha256",
  "rloo_prompt_manifest_sha256": "replace-with-real-sha256",
  "reward_feedback_source": "human_preference",
  "reward_evaluation_feedback_source": "human_preference",
  "scope": "small experimental RLOO branch; no automatic model promotion"
}
```

每个 update 使用 batch size 2、`num_generations=2`，即每次对一个 prompt 采两个回答；`max_steps=2` 是两次策略更新，不是两条 completion。默认 `beta=0.05` 与 128 个新 token 只是接口/方向试跑值，需按真实 RM 尺度、生成长度和显存调整。

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-rloo.txt
python3 -c "import torch, trl, transformers; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), trl.__version__, transformers.__version__)"

CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_rloo.py \
  --prompts /tmp/book25-rloo-prompts-05b-v01/train-prompts.jsonl \
  --prompt-manifest /tmp/book25-rloo-prompts-05b-v01/rloo-prompt-pool-manifest.json \
  --reward-model-dir /tmp/book25-rm-05b-lora-v01/final \
  --reward-run-manifest /tmp/book25-rm-05b-lora-v01/run-manifest.json \
  --reward-audit /tmp/book25-rm-05b-frozen-holdout-audit-v03.json \
  --rm-admission /tmp/book25-rloo-rm-admission-v02.json \
  --policy-origin external_general_instruct \
  --policy-model-id Qwen/Qwen2.5-0.5B-Instruct \
  --policy-model-revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --max-steps 2 --per-device-train-batch-size 2 --num-generations 2 \
  --max-completion-length 128 --learning-rate 0.00001 --beta 0.05 \
  --output-dir /tmp/book25-rloo-05b-general-v01
```

若用第九章已审核的 assistant-response SFT LoRA 作为 policy 起点，RM、prompt pool 和人工准入参数不变，只切换策略来源并传入 SFT 报告与 adapter：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_rloo.py \
  --prompts /tmp/book25-rloo-prompts-05b-v01/train-prompts.jsonl \
  --prompt-manifest /tmp/book25-rloo-prompts-05b-v01/rloo-prompt-pool-manifest.json \
  --reward-model-dir /tmp/book25-rm-05b-lora-v01/final \
  --reward-run-manifest /tmp/book25-rm-05b-lora-v01/run-manifest.json \
  --reward-audit /tmp/book25-rm-05b-frozen-holdout-audit-v03.json \
  --rm-admission /tmp/book25-rloo-rm-admission-v02.json \
  --policy-origin project_sft \
  --policy-model-id Qwen/Qwen2.5-0.5B-Instruct \
  --policy-model-revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --policy-report /tmp/book25-response-sft-lora-v01/run-report.json \
  --policy-adapter-dir /tmp/book25-response-sft-lora-v01/final_model \
  --max-steps 2 --per-device-train-batch-size 2 --num-generations 2 \
  --max-completion-length 128 --learning-rate 0.00001 --beta 0.05 \
  --output-dir /tmp/book25-rloo-05b-project-sft-v01
```

raw_action_event adapter 会被拒绝。训练报告绑定 prompt/RM/audit/admission hash、策略来源与 SFT adapter hash、配置、日志、峰值显存和最终 adapter 文件 hash。脚本尚未在目标容器运行，TRL 的接口、reference adapter、显存和行为结论均待用户机器实证。

## 14.7 REINFORCE++ 与 REINFORCE++-baseline：比较全局归一化和组采样

两条分支都不训练 PPO critic，但都需要在线采样、Reward Model、当前/参考策略的 token log-prob，以及正确的 advantage 统计。第一个分叉是“每道题只取一条回答，靠全局 batch 的好坏差异给信号”；第二个分叉是“同一道题取多条回答，先看它们在本题内的相对表现，再用全局尺度稳定更新”。两者的采样量、prompt 多样性与 KL 实现都不同，不能只根据名字里的 baseline 推断它们和 RLOO 相同。

### 14.7.1 REINFORCE++：一条回答、逐 token KL shaping、全局归一化

原版 REINFORCE++ 的高效配置对每个 prompt 采一条回答。它不训练 value model，而是把终止位置的 RM 分数和每个生成 token 的 $k_1$ KL 惩罚组成 token reward，再从回答末尾向前累计：

$$
A_{i,t}=r_i-\beta\sum_{j=t}^{T_i}\left(\log\pi_{\mathrm{old}}(o_{i,j}\mid q_i,o_{i,1:j-1})-\log\pi_{\mathrm{ref}}(o_{i,j}\mid q_i,o_{i,1:j-1})\right).
$$

这里 $r_i$ 是整条回答的 RM 分数，$T_i$ 是有效生成 token 数。每个 token 都会看到自己以及其后 token 的 KL 惩罚；越早生成的 token，累计的未来惩罚通常越多。训练代码先把 $-\beta(\log\pi_{\mathrm{old}}-\log\pi_{\mathrm{ref}})$ 放入每个 action-token 的 reward，再把 $r_i$ 加到最后一个有效 token，反向求和得到上式的 return。这个过程是 reward-to-go：较早 token 对后续整条回答负责，末 token 只对末尾剩余 reward 负责。

用两个 token 的回答检查索引：假设 RM 分数 $r_i=1$，两个位置的 sampled-policy 与 reference log-prob 差分别是 $0.1$、$0.2$，并设 $\beta=0.1$。token reward 为 $-0.01$ 和 $0.98$，反向累计得到 $A_{i,1}=0.97$、$A_{i,2}=0.98$。这些还不是最终训练值；代码随后将本次 rollout batch 中所有有效回答 token 放在一起计算均值和标准差，再作 global advantage normalization。统计时用 action mask 排除 padding。

归一化后的 advantage 进入 clipped policy surrogate。对每个采样 token，当前策略概率与生成它的 old policy 概率之比为 $\rho_{i,t}=\pi_\theta(o_{i,t}\mid q_i,o_{i,1:t-1})/\pi_{\mathrm{old}}(o_{i,t}\mid q_i,o_{i,1:t-1})$；目标会比较未裁剪和裁剪后的 $\rho_{i,t}\hat A_{i,t}$，限制一次更新把概率推得过远。脚本每批生成后只进行两个很短的优化 epoch；第一次前向时 ratio 接近 1，之后才可能观察到 clipping。这里不训练 critic，省掉的是 value 网络及其训练状态，不是 Reward Model、reference、生成和策略更新本身。

REINFORCE++ 的全局均值和标准差由不同 prompt 的有效 token 共同计算，不按各 prompt 先分别除以组内标准差。全局样本越少，归一化统计越容易受一个 prompt 或一个异常长回答影响。论文讨论的训练 batch 远大于本项目的首轮小模型短跑；代码里的 4 条 completion 只够检查张量、KL 与更新管线，不能拿来证明论文所称的稳定性，也不能把归一化方法的理论分析写成客服效果保证。[REINFORCE++ 原论文 v9](https://arxiv.org/abs/2501.03262)

### 14.7.2 REINFORCE++-baseline：先做组均值 baseline，再全局归一化

baseline 变体每个 prompt 采 $G>1$ 条回答。设某 prompt 的 RM 分数是 $0.9$ 和 $0.5$，组均值为 $0.7$；两条回答的组内 advantage 分别为 $+0.2$ 和 $-0.2$。随后才使用整个 rollout batch 的统计量归一化，而不把每组的标准差除进 advantage。若四条 completion 分成两组，每条回答的序列级组内分数会广播到该回答所有有效生成 token；本项目参考实现依照有效 action-token 数计算全局统计，所以较长 completion 对全局 token 统计贡献更多。这是实现的计数口径，比较实验须原样记录。

这与 RLOO 的 baseline 不是同一个量。相同的 $0.9/0.5$ 两条样本中，RLOO 第一条用“其他回答”的 $0.5$ 做 baseline，advantage 是 $+0.4$；第二条用 $0.9$ 做 baseline，advantage 是 $-0.4$。REINFORCE++-baseline 则减去包括自身在内的组均值，得到 $\pm0.2$。二者后续可能都做全局统计，但输入 advantage 已不同，不能把 RLOO runner 改个 estimator 名就宣称跑了 baseline 版。

两种 REINFORCE++ 变体的 KL 处理也不同。baseline 版先用原始 RM 分数形成组内中心化 advantage；再在策略目标之外增加 $k_2$ KL loss：$\frac{1}{2}(\log\pi_\theta-\log\pi_{\mathrm{ref}})^2$，对有效采样 token 求平均并乘以 KL 系数。优化器最小化负的 clipped policy objective 加上该 KL loss。原版则把 sampled-policy/reference 的 $k_1$ log-prob 差放进逐 token reward，并由反向累计影响 advantage，不再额外加同一个 KL loss。配置或读日志时要先确定自己在看哪条路线。

baseline 能消去一部分 prompt 难度和评分偏移：若某问题的两条回答都高分，组内均值会把两者的绝对高分消去；若两者同分，则该组本轮没有相对学习信号。它也有明确成本：固定 completion 数时，组大小越大，覆盖的唯一 prompt 越少；固定唯一 prompt 数时，就要生成更多回答。比如总 rollout 为 4 条时，原版是 4 个 prompt 各采 1 条，baseline 版是 2 个 prompt 各采 2 条。若要两种方法各覆盖 4 个 prompt，则 baseline 需 8 条 completion。报告比较结果时要说明是对齐了 completion 预算还是 prompt 覆盖，不能把两个条件混成“公平对比”。

### 14.7.3 固定单卡参考实现并运行两个独立分支

为让读者能沿变量看清采样、reward-to-go、mask、全局归一化和 KL loss，本项目交付一个基于 Transformers、PEFT 和 PyTorch 的短小单卡策略梯度循环，不依赖 TRL 的 RLOOTrainer，也不声称复现 OpenRLHF 的 Ray/vLLM 分布式系统。脚本固定单卡 LoRA 更新；reference 与 policy 分开加载，SFT 起点会复制同一个初始 response-SFT adapter 作为冻结 reference。这样比 PEFT 内部多 adapter 的兼容行为更直接，但多驻留一个 0.5B reference backbone，显存代价必须由用户机器测量。当前实现按 prompt 逐条生成，并按每条真实 prompt 长度计算 token log-prob，避免把左侧 padding 位置误当成真实上下文位置；这让张量对应关系更直观，但不追求生成吞吐，实际耗时仍待目标容器测量。

两条命令共同读取已审核 RM train split 派生的 conversational prompt-only pool、同一 Reward Model 与冻结 holdout 审计。它们各自使用不同的 RM 人工准入 sidecar，sidecar 必须把 method、Reward Model run、audit、prompt manifest 的真实 hash 及两种 feedback source 绑定起来；runner 会比较来源字段与当前工件。以下环境安装、模型加载和训练代码均为**待目标容器验证**；无审批的 synthetic/hand-authored pilot 只能加 `--allow-pilot`，产物会被标为不可晋级。

先在目标容器安装独立依赖并选定实际可见的一张空闲卡：

```bash
python3 -m pip install -r projects-25-vertical-post-training/customer-support-workflow/requirements-reinforce-pp.txt
python3 -c "import torch, peft, transformers; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), peft.__version__, transformers.__version__)"
```

REINFORCE++ 原版每个 prompt 一条回答。此处总 rollout batch 为 4，跨 4 个 prompt；两步表示两个采样 batch，不是只生成两条回答。全局统计的样本仍很小，只用于接口和计算路径短跑：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_reinforce_pp.py \
  --method reinforce_pp \
  --prompts /tmp/book25-rloo-prompts-05b-v01/train-prompts.jsonl \
  --prompt-manifest /tmp/book25-rloo-prompts-05b-v01/rloo-prompt-pool-manifest.json \
  --reward-model-dir /tmp/book25-rm-05b-lora-v01/final \
  --reward-run-manifest /tmp/book25-rm-05b-lora-v01/run-manifest.json \
  --reward-audit /tmp/book25-rm-05b-frozen-holdout-audit-v03.json \
  --rm-admission /tmp/book25-reinforce-pp-rm-admission-v02.json \
  --policy-origin external_general_instruct \
  --policy-model-id Qwen/Qwen2.5-0.5B-Instruct \
  --policy-model-revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --max-steps 2 --rollout-batch-size 4 --group-size 1 \
  --optimization-epochs 2 --max-completion-length 128 --beta 0.05 \
  --learning-rate 0.00001 \
  --output-dir /tmp/book25-reinforce-pp-05b-general-v01
```

baseline 分支仍生成 4 条 completion，但将它们组织为两个 prompt、每个 prompt 两条回答。若想固定 4 个 prompt 做直接对照，将 `--rollout-batch-size` 改成 8，并接受生成与评分成本约翻倍：

```bash
CUDA_VISIBLE_DEVICES=0 python3 projects-25-vertical-post-training/customer-support-workflow/scripts/train_reinforce_pp.py \
  --method reinforce_pp_baseline \
  --prompts /tmp/book25-rloo-prompts-05b-v01/train-prompts.jsonl \
  --prompt-manifest /tmp/book25-rloo-prompts-05b-v01/rloo-prompt-pool-manifest.json \
  --reward-model-dir /tmp/book25-rm-05b-lora-v01/final \
  --reward-run-manifest /tmp/book25-rm-05b-lora-v01/run-manifest.json \
  --reward-audit /tmp/book25-rm-05b-frozen-holdout-audit-v03.json \
  --rm-admission /tmp/book25-reinforce-pp-baseline-rm-admission-v02.json \
  --policy-origin external_general_instruct \
  --policy-model-id Qwen/Qwen2.5-0.5B-Instruct \
  --policy-model-revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2 \
  --max-steps 2 --rollout-batch-size 4 --group-size 2 \
  --optimization-epochs 2 --max-completion-length 128 --beta 0.05 \
  --learning-rate 0.00001 \
  --output-dir /tmp/book25-reinforce-pp-baseline-05b-general-v01
```

两份 sidecar 均需在真实 RM holdout audit 与 prompt 合同通过人工审查后分别创建。例如 baseline 的格式如下；所有 hash 都从实际产物计算，不能复制占位内容。原版改为 `method: reinforce_pp` 和 `decision: approved_for_reinforce_pp_experiment`，文件另存：

```json
{
  "schema_version": "reinforce-pp-rm-admission-v0.2",
  "method": "reinforce_pp_baseline",
  "decision": "approved_for_reinforce_pp_baseline_experiment",
  "reviewer_alias": "reviewer-a",
  "reviewed_at": "2026-12-09T00:00:00Z",
  "reward_model_run_manifest_sha256": "replace-with-real-sha256",
  "reward_model_audit_sha256": "replace-with-real-sha256",
  "prompt_manifest_sha256": "replace-with-real-sha256",
  "reward_feedback_source": "human_preference",
  "reward_evaluation_feedback_source": "human_preference",
  "scope": "short REINFORCE++-baseline experiment; no automatic model promotion"
}
```

两条分支都可在第九章 response-SFT LoRA 运行完成后，以相同 SFT adapter 分别重跑。命令中将 `--policy-origin` 改为 `project_sft`，并追加 `--policy-report /tmp/book25-response-sft-lora-v01/run-report.json --policy-adapter-dir /tmp/book25-response-sft-lora-v01/final_model`；使用新的 output-dir 和 method-specific admission。这样可以回答“从通用 Instruct 开始做在线 RL”与“从项目 SFT 开始继续在线 RL”是否产生不同变化，不能把起点混在同一结果里。

脚本的 run manifest 记录 method、policy 起点、RM/audit/prompt/admission hash、全局归一化口径、reward、组内差异、sampled KL、token 长度、截断比例、clip fraction、loss、梯度范数、资源峰值和最终 adapter hash，不保存 prompt 或回答正文。若某批次的全局 advantage 标准差接近零，runner 会报错停止；应回看奖励是否区分回答、组内样本是否同分、batch 是否过小，再决定补充已审核难例或增加 rollout batch，而不是静默执行零更新。

目前尚无通过人审准入的 Reward Model / prompt split，也没有用户容器训练记录。因此这些代码和命令只完成静态交付，不能据此声称该方法在 Qwen 上已跑通或客服行为已提升。训练后还需在从未参与 RM 训练、调参或 rollout 的冻结 prompt 上做盲评，检查正确性、安全、过度拒绝、角色一致性、通用能力回归，并将人工行为结果与训练 RM 分数分开报告。

## 14.8 建立独立盲评比较，决定晋级还是淘汰

正式比较前先固定一个完全未参与 RM 训练、RM 选参或在线 rollout 调参的人工 holdout。对相同请求生成 SFT、DPO、PPO、RLOO、REINFORCE++ 和 REINFORCE++-baseline 响应，使用相同 tokenizer 模板、生成预算、时间窗口和匿名化流程；让审核者不知道候选属于哪个分支。比较任务正确性、证据/来源、流程合规、帮助性、角色一致性、安全边界、过度拒绝和响应长度，并记录样本数、family 数、分歧和成本。

需要同时回答两件事：RM 能否排序其未见过的人类偏好比较；四种在线 policy 的 blind 人工偏好和项目任务质量是否改善。前者不能替代后者。InstructGPT 研究也是以特定标注者群体的比较作为 reward 信号，并在留出的请求上做人工评价；论文没有宣称这代表普遍人类价值。[InstructGPT 论文](https://cdn.openai.com/papers/Training_language_models_to_follow_instructions_with_human_feedback.pdf)

目前没有合格 RM、项目 SFT、DPO、独立策略 holdout 或比较生成器，因此本节评测闭环仍未完成。后续获得这些输入后，应根据实际盲评流程决定是扩写本章，还是新增共享的后训练模型对比章节；不预先把当前章节目录当成固定标准。

## 14.9 从运行日志诊断奖励投机、策略退化与资源问题

PPO 输出目录有 `run-manifest.json`、TRL trainer 输出和 `final_policy`。逐项检查 `objective/rlhf_reward`、`objective/kl`、approx-KL、clip fraction、policy/value loss、熵、response 长度、EOS、空回答、格式和过度拒绝。reward 上升只表示 RM 分数变化，仍需独立行为评估。

RLOO 输出同样有 run manifest、trainer 日志、checkpoint 和最终 policy adapter。TRL 1.19.0 会记录 RM reward mean/std、`reward_std`、`frac_reward_zero_std`、KL、clip ratio、completion 长度/截断比例和 step time。先看同 prompt 组内奖励是否有变化、完成长度与截断是否异常，再结合盲评和安全/任务切片判断是否停止或修改下一轮。

REINFORCE++ runner 的 manifest 记录每个 rollout 的 RM 分布、组内中心化奖励差、有效 token 数、全局 advantage 均值/标准差、sampled k1 KL、baseline k2 loss（适用于 baseline 版）、clip fraction、梯度范数、耗时和显存。查看全局 advantage 标准差是否塌缩、response 长度是否令少数长样本过度影响全局 token 统计；baseline 分支还要看每组奖励是否相同。上述训练日志用于定位方法实际执行了什么，不作为最终客服质量指标。峰值显存、实际生成数、唯一 prompt 数和生成吞吐也要留档。

对四条在线策略分支，每轮只改变一个主要因素，保留输入 run/prompt/audit hash、policy 和 RM revision、随机 seed、完整配置、软件和 CUDA 版本、峰值显存、失败样例索引及人工审核结果。遇到可复现退化就停止、回滚并归档；不要把失败分支权重默认流转到后续方法。

## 14.10 形成阶段结论并决定下一步

PPO、RLOO、REINFORCE++ 和 REINFORCE++-baseline 分别记录已实践证据、晋级/淘汰/受阻状态与原因。失败不能标成技术无效，待准入也不能标成已实践。结果可以不进入后续 checkpoint，但每项方法仍要真实完成数据准备、运行、评价、问题分析和一次改进尝试。

是否继续 DPO 变体、RLAIF、RLVR 或安全样本更新，应按这些运行结果和新问题决定；本章和后续目录继续保持可修订。覆盖台账保留各方法自己的状态，直到目标容器实跑、输出检查、独立评估和错误复盘完成。

## 本章交付物与状态

- 章纲：[14-PPO-RLHF实践.md](../../写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/old_14-PPO-RLHF实践.md)
- 数据入口：[prepare_ppo_prompt_pool.py](../../projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_ppo_prompt_pool.py)
- 单卡训练入口：[train_ppo_rlhf.py](../../projects-25-vertical-post-training/customer-support-workflow/scripts/train_ppo_rlhf.py)
- 独立依赖：[requirements-ppo.txt](../../projects-25-vertical-post-training/customer-support-workflow/requirements-ppo.txt)
- RLOO 数据入口：[prepare_rloo_prompt_pool.py](../../projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_rloo_prompt_pool.py)
- RLOO 训练入口：[train_rloo.py](../../projects-25-vertical-post-training/customer-support-workflow/scripts/train_rloo.py)
- RLOO 独立依赖：[requirements-rloo.txt](../../projects-25-vertical-post-training/customer-support-workflow/requirements-rloo.txt)
- REINFORCE++ / baseline 单卡入口：[train_reinforce_pp.py](../../projects-25-vertical-post-training/customer-support-workflow/scripts/train_reinforce_pp.py)
- REINFORCE++ / baseline 独立依赖：[requirements-reinforce-pp.txt](../../projects-25-vertical-post-training/customer-support-workflow/requirements-reinforce-pp.txt)
- 官方资料整理：[第14章研究记录](../../research/book-25-vertical-post-training/book25-ch14-ppo-rlhf-evidence-2026-12-09.md)
- REINFORCE++ 定义和实现边界：[REINFORCE++ 研究记录](../../research/book-25-vertical-post-training/book25-ch14-reinforcepp-evidence-2026-12-09.md)

PPO、RLOO、REINFORCE++ 与 baseline 脚本均尚未在目标容器运行。目前没有数据准入、模型产物、reward/policy 更新结果或业务比较结论。
