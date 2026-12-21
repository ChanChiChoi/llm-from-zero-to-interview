# 第25册第14章 PPO/RLOO 研究记录（2026-12-09）

## 研究范围

核对 PPO-RLHF 与 RLOO 的方法链路、TRL 版本/API、PEFT 下参考策略实现、rollout/reward 计算、单卡小模型候选，以及方法结论边界。仅依据论文、官方模型卡和 Hugging Face 官方文档/源码。联网核对日期：2026-12-09。

## 关键发现

1. InstructGPT 的公开方法链路是示范数据做 SFT、模型输出由标注者比较、偏好数据训练 Reward Model，再将 RM 作为 reward function 用 PPO 更新 SFT policy。该论文明确把得到的偏好说成特定标注者/研究团队偏好，不等同于普遍人类价值；客服项目也必须保留项目 rubric、语言、角色与安全边界，不能把 RM 分数当业务真理。
2. PPO 原论文描述了策略采样和 surrogate objective 优化交替的通用方法，以及支持每批样本进行多个 minibatch 更新的 clipping 目标；论文实验在机器人控制和 Atari 等 benchmark 上，不能据此推断客服偏好或本项目收益。
3. TRL v1.19.0 的 ppo_trainer 版本文档页面明确不存在，并链接到 main。TRL v1.9.0 则提供 trl.experimental.ppo.PPOTrainer 与 PPOConfig。因此本章建立独立 requirements-ppo.txt，锁 trl==1.9.0 作为已查到源码/API 的复现实验版本，不称其为当前最新版本；用户环境仍须实跑确认。
4. v1.9.0 PPOTrainer 接收 policy、可选 reference、sequence reward model、value model、tokenizer、train/eval datasets。启用 PEFT config 且不传独立 ref_model 时，reference 通过在 rollout 计算时禁用 policy adapter 实现。该版本构造函数会创建 eval dataloader；若未提供 eval_dataset 会不适用，所以项目脚本将训练 prompts 同时作为构造兼容的 eval dataset 并将 eval_strategy 设为 no，且明确它不是 holdout 评估。
5. v1.9.0 源码按 policy/reference token log-prob 计算 KL shaping，在生成序列末端加入 Reward Model 的标量 score，再通过 value、GAE 和 clipped policy/value objectives 做更新。reward、KL、approx-KL、clip fraction、value/policy loss、输出长度/EOS 等都需要检查。只看 RM score 上升不能证明人工偏好或任务质量提高。
6. TRL 官方 Qwen PPO 示例分别加载 sequence-classification value/reward models，并演示 policy+reference 的普通模型或 PEFT reference 方式；PPOConfig 明确包含 total_episodes、response_length、kl_coef、kl_estimator、cliprange、vf_coef、gamma、lam 等配置。项目实现采用同一 policy base 的新建 value score head，冻结 value backbone，只更新 score head作为低显存工程支线；这是本项目方案，不是官方规定，也尚未实跑验证。
7. Qwen2.5-0.5B-Instruct 模型卡列出 Apache-2.0、约 0.5B 参数及 chat template。用于降低 PPO 多模型常驻时的起步资源压力，但实际显存还包括 value/policy 更新、激活、rollout 与优化器；容器预检和峰值记录是准入依据。默认 revision 固定为官方仓库初始 revision eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2。
8. 第13章现有 RM 默认 Qwen2.5-3B-Instruct，且当前没有人工偏好标签、RM checkpoint 或冻结 holdout audit。3B RM 不能加载到 0.5B policy；本章需在同一审核数据上单独训练 0.5B RM。当前第9–11章 SFT 是 raw_action_event 的动作 JSON，与第13章 assistant_behavioral_response 自然语言偏好目标不兼容；PPO 仅提供未来匹配 SFT 报告/adapter 的输入接口，不能误接 raw-action adapter。
9. TRL v1.19.0 的 RLOOTrainer 接收带 `prompt` 列的数据，支持标准文本或 conversational message 格式；组内 `num_generations` 个 completion 分别得到标量奖励，按其它 `G-1` 条 completion 的平均奖励构造 leave-one-out baseline。配置用 `beta` 控制 reference KL，用 `num_iterations` 控制每批 rollout 的更新次数；`normalize_advantages` 是独立的可选设置，默认关闭。固定项目支线选 `num_iterations=1`、`normalize_advantages=False`，以先观察同组奖励差异。
10. v1.19.0 RLOO 文档描述每条 completion 的最终序列奖励为 RM/奖励函数分数减去 `beta` 乘序列级 KL；该 KL 进入奖励 shaping，不对 KL 项直接反向传播。若组内奖励没有方差，该组的相对优势信号为零。文档提供的 reward、KL、`frac_reward_zero_std`、completion 长度/终止/截断、clip ratio 与 step time 指标适合作为训练诊断，不能替代人工行为评估。
11. 固定版本源码要求 conversational prompt 由 policy tokenizer 的 chat template 编码；sequence-classification Reward Model 对 prompt 与 completion 拼接后的 conversation 套用其 processing class/chat template，取 `logits[:, 0]` 作为标量 reward。因此项目 RLOO prompt pool 保留消息结构，不复用 PPO 的预编码 `input_ids` 文件。
12. v1.19.0 的 PEFT 行为取决于传给 Trainer 的模型对象：若传入带预训练 `default` adapter 的 `PeftModel`，Trainer 会新增 `ref` adapter 并复制初始 adapter 参数；若传入普通 base model 与新的 `peft_config`，参考行为来自禁用新增 adapter 后的 base。PEFT 与 `sync_ref_model=True` 不兼容。项目 SFT 分支应直接加载已审核 response-SFT adapter，不能先合并/卸载后再用同一语义描述 reference。
13. RLOO 的参数名和当前 prompt-only Trainer 属于 v1.19.0 API；与本章固定旧版 PPO 1.9.0 分属不同 Trainer 和依赖环境。项目代码分别锁定 `requirements-rloo.txt` 和 `requirements-ppo.txt`，不假定 PPO 配置可直接搬到 RLOO。

## 版本/API 决策

当前第13章 RewardTrainer 使用 TRL 1.19.0；PPO 与 RLOO 的运行入口和依赖清单分别锁定 TRL 1.9.0 与 1.19.0。PyTorch 不写死版本，由用户按目标 CUDA 镜像独立选择。

## 来源

- Ouyang et al., *Training language models to follow instructions with human feedback*, 2022: https://cdn.openai.com/papers/Training_language_models_to_follow_instructions_with_human_feedback.pdf
- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017: https://arxiv.org/abs/1707.06347
- Hugging Face TRL v1.19.0 PPO docs path: https://huggingface.co/docs/trl/v1.19.0/ppo_trainer
- Hugging Face TRL v1.9.0 PPO docs: https://huggingface.co/docs/trl/v1.9.0/en/ppo_trainer
- Hugging Face TRL v1.9.0 PPO implementation: https://github.com/huggingface/trl/blob/v1.9.0/trl/experimental/ppo/ppo_trainer.py
- Hugging Face TRL v1.9.0 PPO example: https://github.com/huggingface/trl/blob/v1.9.0/examples/scripts/ppo/ppo.py
- Hugging Face TRL v1.9.0 PPO config: https://github.com/huggingface/trl/blob/v1.9.0/trl/experimental/ppo/ppo_config.py
- Ahmadian et al., *Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs*, ACL 2024: https://aclanthology.org/2024.acl-long.662/
- Hugging Face TRL v1.19.0 RLOO Trainer docs: https://huggingface.co/docs/trl/v1.19.0/en/rloo_trainer
- Hugging Face TRL v1.19.0 RLOO implementation: https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/rloo_trainer.py
- Hugging Face TRL v1.19.0 RLOO implementation (raw source): https://raw.githubusercontent.com/huggingface/trl/v1.19.0/trl/trainer/rloo_trainer.py
- Hugging Face TRL v1.19.0 RLOO config: https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/rloo_config.py
- Qwen official model card: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- Pinned model revision: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/commit/eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2

## 未验证边界

- 没有 approved prompt pool、兼容 0.5B Reward Model、项目自然语言 SFT、RM 冻结 holdout、训练准入 sidecar 或 PPO 输出。
- TRL 1.9.0 与 Transformers 5.27.0 / PEFT 0.22.0 / CUDA PyTorch 组合尚未在目标容器导入或运行。
- 单卡 LoRA、冻结 value backbone、只训练 value score head、多模型权重驻留和显存预算均是待测工程假设。
- 没有 PPO/SFT/DPO 的同一盲测数据、人工偏好结果或模型晋级结论。
