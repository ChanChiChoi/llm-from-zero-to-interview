# RLHF、PPO、GAE 与 GRPO 数学口径（2026-12-02）

记录本次精修核对的原始方法、当前论文版本和适用边界。

## PPO 与 GAE

- **来源：** Schulman 等，*Proximal Policy Optimization Algorithms*，arXiv:1707.06347 v2（最后修订 2017-08-28）；Schulman 等，*High-Dimensional Continuous Control Using Generalized Advantage Estimation*，arXiv:1506.02438 v6（最后修订 2018-10-20）。[PPO v2](https://arxiv.org/abs/1707.06347v2)；[GAE v6](https://arxiv.org/abs/1506.02438v6)
- **证据：** PPO 原论文说明其方法交替进行环境采样与 surrogate objective 优化，支持对同一采样数据做多个 minibatch epoch；GAE 通过指数加权 TD 残差减少 policy-gradient 估计方差，同时引入偏差权衡。
- **证据等级：** 算法原始论文。
- **边界：** PPO clip 不是整个策略分布上的严格 KL 上界；GAE 的价值估计、奖励、终止和 mask 定义决定实际估计，控制任务上的经验不构成特定 LLM 的质量保证。

## GRPO 的组内标准化

- **来源与版本：** Shao 等，*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*，arXiv:2402.03300 v3（最后修订 2024-04-27）；DeepSeek-AI，*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*，arXiv:2501.12948 v2（最后修订 2026-01-04）。[DeepSeekMath v3 §4.1](https://arxiv.org/html/2402.03300v3)；[DeepSeek-R1 v2 §2.1](https://arxiv.org/html/2501.12948v2)
- **证据：** DeepSeekMath 对同一问题采样回答组，对奖励减去组均值并除以组标准差；结果监督时，把该回答归一化奖励作为该回答 token 的 advantage；过程监督另按各步骤奖励累计。DeepSeek-R1 v2 也将组相对优势表述为奖励按组均值和标准差标准化。
- **证据等级：** 方法原始论文及后续模型论文（均为 arXiv 版本）。
- **适用边界：** 论文描述的公式不自动规定所有开源训练器的标准差分母、稳定项、长度归约、token mask 和零方差处理。本章示例用总体标准差作手算约定，并把零方差显式处理为零优势；具体 trainer 应按代码版本核验。组内优势表示同题相对分数，不证明奖励模型绝对准确。
