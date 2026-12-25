# 第十四章 REINFORCE++ 与 baseline 变体证据（2026-12-09）

## 研究范围

- **问题：** 区分 REINFORCE++ 原版、REINFORCE++-baseline 与 RLOO，核对原论文的 advantage、KL 约束和采样定义，为本项目的小模型单卡实现确定明确边界。
- **读者任务：** 能指出每种方法的采样对象、baseline、归一化范围、KL 处理方式和训练数据要求；能解释本地短跑没有复现论文规模结果。
- **检索日期与范围：** 2026-12-09；检索 arXiv 原论文 v9、OpenRLHF 官方仓库训练入口和 advantage 计算源码。论文支持算法定义与作者报告的实验；仓库源码只支持所读实现版本的流程，不能证明本项目训练结果。
- **检索记录：** 英文关键词/入口包括 “REINFORCE++ LLM k1 k2 baseline global advantage normalization”、 “OpenRLHF reinforce_baseline experience_maker.py” 和 “OpenRLHF train_ppo_ray.py reinforce baseline”；通过 arXiv 与 OpenRLHF 官方 GitHub 仓库定位资料。核对论文第 3.1/3.2 节、式 (4)–(8)、Algorithm 1、附录 B.2，以及 `openrlhf/trainer/ppo_utils/experience_maker.py` 和 `openrlhf/cli/train_ppo_ray.py`。源码 `main` 为滚动分支，记录当日观察但不声称有不可变 commit。

## 主要证据

### 原论文：两种方法有不同的数据与更新合同

Jian Hu 等人的 REINFORCE++ 原论文 v9 将原版 REINFORCE++ 与 REINFORCE++ w/ Baseline 分开定义。原版的主要配置每个 prompt 采一条 completion（$k=1$），将 sampled policy 与 reference 的逐 token log-prob 差作为 $k_1$ KL shaping，扣入 token 级回报，再在全局训练 batch 上对有效 token 的 advantage 做均值/标准差归一化。方法保留 PPO surrogate 的 probability ratio 与 clipping，移除 critic。来源：[REINFORCE++ 原论文 v9](https://arxiv.org/abs/2501.03262)，第 3.1 节、式 (4)–(5) 和 Algorithm 1。

baseline 变体要求每个 prompt 多次采样（$k>1$）：每条 completion 的原始奖励减去该 prompt 组奖励均值，再在整个 batch 上归一化；论文另将 $k_2$ KL 估计器作为单独正则项加入 PPO surrogate。源码应把组均值 baseline 与 RLOO 的 leave-one-out baseline 分开：RLOO 对第 $i$ 条样本减去其余 $k-1$ 条的均值；REINFORCE++-baseline 减去包含第 $i$ 条在内的组均值。来源：[REINFORCE++ 原论文 v9](https://arxiv.org/abs/2501.03262)，第 3.2 节、式 (6)–(8)；[RLOO 原论文](https://aclanthology.org/2024.acl-long.662/)。

### 实现参考与论文内部边界

OpenRLHF 官方当前 `main` 分支的 `experience_maker.py` 把 `reinforce_baseline` 的组内奖励中心化与其他 critic-free estimator 分开，并在带 action mask 的有效 token 上做全局 advantage 均值/标准差归一化；它也把 RLOO 实现为 leave-one-out baseline。[OpenRLHF advantage 源码（当前 main，2026-12-09 查看）](https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/trainer/ppo_utils/experience_maker.py)。该分支不是不可变版本，因此本项目只把它作为实现对照，不将其称为本地锁定实现或复现凭证。

论文正文的 REINFORCE++ 式 (4) 将 $k_1$ KL 逐 token 加入回报并通过未来累计回报影响前面的 token；但附录 B.2 的一段 token-level advantage 描述称仅最终 token 使用归一化奖励。两段表述难以直接同时成立。当前项目教学实现按正文式 (4) 明确构造每 token KL-shaped reward、向前累计 return；这项选择会记录在 run manifest，不把附录措辞悄悄当成另一套算法。正式复现作者框架时，仍应固定具体 OpenRLHF release/commit 并与其源码逐行核对。

## 本地教学实现选择

- `reinforce_pp`：每条 prompt 采一条 completion；用 sequence RM 分数作为终止奖励，逐 token 减去 $\beta(\log\pi_{\mathrm{old}}-\log\pi_{\mathrm{ref}})$，反向累计形成 return；对 batch 中全部有效 completion token 做一次全局归一化。
- `reinforce_pp_baseline`：每条 prompt 按 `group_size` 采样；先以 group mean 对 RM score 中心化，将每条组内 advantage 广播到该 completion 的 action tokens，再对整个 rollout batch 的有效 action tokens 全局归一化；使用 $\frac{1}{2}(\log\pi_\theta-\log\pi_{\mathrm{ref}})^2$ 的单独 $k_2$ KL loss。
- 两者共用经 RM train split 派生的 hash-bound prompt-only pool，但需要各自的 RM admission sidecar 和独立 run manifest。输入与输出中的人类偏好、Reward Model holdout 审计、policy origin 和 artifact hash 均单独绑定。
- 代码使用一次 rollout 后对同一批轨迹进行少量 clipped surrogate optimization epochs；逐条生成并按真实 prompt 长度计算 token log-prob，以明确避开左 padding 的位置错位风险；它是用于教学和目标容器短跑的单卡参考循环，不是吞吐优化版本，也不是作者分布式训练系统的复刻。
- 小批量全局归一化只有接口演练价值；论文讨论和实验使用的有效 batch 远大于本项目首跑配置。不能以两步短跑或训练 RM 分数上升证明客服质量改善。
- PPO、RLOO、REINFORCE++、REINFORCE++-baseline 都依赖经审核奖励或明确可验证奖励。未批准的 synthetic pilot 只能执行 `pilot_only` 支线，不能生成可晋级模型。

## 未解决边界

- 论文对全局归一化的稳定性、偏差与泛化优势属于作者在其任务、模型、数据规模和配置下的分析/实验，不外推成一般定理结论或客服效果保证。
- OpenRLHF `main` 源码仍需锁定具体 release/commit，若后续本项目切换至 OpenRLHF 原生实现，应重新核对依赖、采样、reference、KL loss、LoRA 和资源合同。
- 当前小模型的采样奖励尺度、有效 batch、KL 系数和低方差发生率都没有本地实测值；由目标容器日志和独立行为评估决定是否改变章节组织或算法参数。
