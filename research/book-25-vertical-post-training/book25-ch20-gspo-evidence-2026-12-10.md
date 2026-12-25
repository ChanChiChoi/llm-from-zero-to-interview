# 第二十章：GSPO 方法与固定版本实现核验

**核验日期：2026-12-10**
**状态：source-backed；尚未本地安装、运行或训练**

## 研究问题

确认 GSPO 要解决的工程问题、序列级目标的实际含义，以及 TRL 固定版本中能否直接配置出可与 GRPO 做同版本对照的分支。当前项目锚点是 ABCD `raw_action_event`，输出为短 JSON 动作名。

## 方法定义与原论文主张

Zheng 等人在 2025 年提出 Group Sequence Policy Optimization（GSPO）。论文针对 GRPO/PPO 类方法逐 token 计算重要性比率，而奖励通常按整条回答评分的错配，提出对回答序列使用一个长度归一化的重要性比率，并在回答级别裁剪、评分和优化。记 prompt 为 $x$、回答为 $y_i$、回答 token 数为 $|y_i|$，论文定义的比率可写为：

$$
s_i(\theta)=\exp\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|}\left[\log\pi_\theta(y_{i,t}\mid x,y_{i,<t})-\log\pi_{\theta_{old}}(y_{i,t}\mid x,y_{i,<t})\right]\right)
$$

每个 prompt 的 $G$ 个回答仍按组内 reward 计算相对优势；同一回答的 token 共用该优势，并使用同一个序列比率和同一组裁剪边界。几何平均形式把长度影响归一化，论文指出 GSPO 与逐 token GRPO 的裁剪区间通常不能照搬，因为两种比率的尺度不同。[GSPO 论文 §4.1–4.2](https://arxiv.org/abs/2507.18071)

论文将稳定性和样本效率改善作为实验主张，特别讨论了 MoE 专家路由变化下逐 token 比率的波动，以及 GSPO 对 Routing Replay 依赖的减弱。论文报告了 Qwen3-30B-A3B 训练与 AIME、LiveCodeBench、CodeForces 等实验，并为 GSPO 设置 $3\times10^{-4}$ / $4\times10^{-4}$ 的左右裁剪范围；作者还为 GRPO 基线调节了单独的裁剪范围。上述结论是论文给定模型、任务和训练系统中的结果，不是本项目 3B 级客服短 JSON 任务的效果保证。[GSPO 论文 §5](https://arxiv.org/abs/2507.18071)

## TRL v1.20.0 接口核验

固定版 [`GRPOConfig`](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_config.py) 提供 `importance_sampling_level`，可选 `token` 或 `sequence`；`sequence` 对有效 completion token 的 log-probability ratio 求平均，产生每条回答一个比率。相应的 [`GRPOTrainer` 实现](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py)将该比率广播到回答 token。

损失配置也必须配对：`loss_type="grpo"` 先对每条回答的 token loss 按有效 completion 长度取平均，再对回答取均值，因此与序列级回答目标相符。TRL 源码明确提示：若在序列级比率下误用 `bnpo`、`dr_grpo`、`dapo` 或 `cispo`，这些损失会将 token 贡献求和，产生按回答长度加权的目标；要对应论文设置应选择 `loss_type="grpo"`。因此，本项目配置为：

- GSPO：`importance_sampling_level="sequence"`、`loss_type="grpo"`、`scale_rewards="group"`、`epsilon=0.0003`、`epsilon_high=0.0004`。
- 同版本 GRPO 对照：`importance_sampling_level="token"`、`loss_type="grpo"`、`scale_rewards="group"`；比较配置采用论文报告的 GRPO 左右边界 `0.2` / `0.27`。
- 两分支其余起点、prompt ID、reward callback、rollout、batch、seed、LoRA 和 greedy dev 评估配置保持一致。低/高裁剪边界随比率层级改变，是方法定义要求的一部分，不应误记为同一数值超参对照。

另一个会让对照失去辨别力的参数是 batch reuse。TRL v1.20.0 将 `num_iterations` 默认设为 1；固定 trainer 源码说明，当 `num_iterations == 1` 且 `steps_per_generation <= gradient_accumulation_steps` 时，旧策略 token log-probability 与当前策略概率相同，ratio 可按 1 处理。这样第一步是 on-policy 更新，GSPO 与 GRPO 的 importance-ratio 差异不会充分出现。项目脚本显式设 `num_iterations=4`、`steps_per_generation=gradient_accumulation_steps=4`，让同一 rollout batch 经四个更新 pass 复用，并在后续 pass 对齐新策略与旧 rollout。这个设置会增加 off-policy 漂移，应同时观察 `clip_ratio/*` 裁剪统计、loss 与 dev 回归；同步 runner 不会产出完整的未裁剪 importance-ratio 分布统计。该设置是为让方法差异可观测的短实验配置，不声称与论文训练系统等价。[TRL v1.20.0 配置定义](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_config.py)及[旧 log-probability 与缓存实现](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py)

TRL v1.20.0 对组内标准差为零的样本仍记录 `frac_reward_zero_std`，中心化后该组得到零优势；它不会像 DAPO 动态采样那样自动丢弃并补充这类组。该行为是实现和数据难度诊断的一部分，GSPO 对照不叠加 DAPO 过滤，以免同时改变采样分布。[TRL v1.20.0 固定 trainer 源码](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py)

同步 `GRPOTrainer` 在 `loss_type="grpo"` 下记录 `clip_ratio/low_mean`、`clip_ratio/high_mean`、`clip_ratio/region_mean`、`clip_ratio/low_min` 和 `clip_ratio/high_max`；这些指标描述裁剪发生情况，不是完整的未裁剪 importance-ratio 分布。本项目 runner 保存 `trainer.state.log_history`，因此可复核这些裁剪统计与 loss。TRL 的 `sampling/importance_sampling_ratio/*` 统计则位于启用 vLLM importance-sampling correction 的分支内；当前同步实验没有启用该路径，不应把它列作本次必有输出。[TRL v1.20.0 固定 trainer 源码](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py)

## 项目适用边界与实践决定

当前 `raw_action_event` 使用二元 exact-match reward，completion 是短 JSON。该任务可核验 prompt-only rollout、序列比率接线、奖励回调、LoRA 更新、匹配评估和资源报告，但不能验证论文关于长回答、高方差累积或 MoE 路由稳定性的主要场景。短输出未显示差异时，应记录为“当前任务未显示收益”，不推断 GSPO 无效；如后续需要直接考察长度问题，再按数据合同设计隔离的合成多步客服挑战、程序化验收和未见 family，而不是把 ABCD 的源标签改造成未经批准的政策 reward。

本项目采用独立同步分支和 `requirements-gspo.txt`，要求 Python 3.11+、PyTorch 2.6+（按目标 CUDA 单独安装），并锁定 TRL 1.20.0、Transformers 5.27.0、Accelerate 1.16.0、PEFT 0.22.0、Datasets 4.7.0。训练入口 `train_gspo_compare_raw_action.py` 同时提供 GSPO 与同版本 GRPO 两种配置，并从同一 SFT checkpoint 和稳定子集开始。该工具只是按 TRL 对接 GSPO 目标的项目实验，不是复现论文的大规模 Qwen3/MoE 系统；本机尚未完成依赖安装、preflight、训练或评估。

## 来源

1. Zheng et al., [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071), 2025。用于核对算法动机、目标、实验配置和作者主张。
2. Hugging Face TRL, [`grpo_config.py` at v1.20.0](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_config.py)。固定 revision 的配置接口和字段说明。
3. Hugging Face TRL, [`grpo_trainer.py` at v1.20.0](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/grpo_trainer.py)。固定 revision 的比率、损失归一化、零标准差组实现与诊断指标。
4. Hugging Face TRL, [`pyproject.toml` at v1.20.0](https://github.com/huggingface/trl/blob/v1.20.0/pyproject.toml)。固定 revision 的最低 Python 与包依赖边界。项目具体锁定值是为可复现分支设置的候选，仍须由目标容器 preflight 核对。
