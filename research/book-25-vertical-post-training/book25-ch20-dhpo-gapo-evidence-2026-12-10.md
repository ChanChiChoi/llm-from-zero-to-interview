# 第20章 DHPO 与 GAPO 研究证据（2026-12-10）

## 研究范围与命名

本轮追溯前24册第5册第11章列出的两个 RLVR 候选，核实论文、官方代码和本项目可运行边界。

- **DHPO**：Dynamic Hybrid Policy Optimization，Min et al.，Findings of ACL 2026，论文《Orchestrating Tokens and Sequences: Dynamic Hybrid Policy Optimization for RLVR》。
- **本轮实践的 GAPO**：Group Adaptive **Clipping** Policy Optimization，Jia et al.，EMNLP 2026 主会。不要与下列同名/近名方法混淆：
  - Group Adaptive Policy Optimization，在 Findings of ACL 2026 论文《GAPO: Robust Advantage Estimation for Real-World Code LLMs》中是按每个 prompt 选高 SNR reward interval/median 的 advantage 去噪法；它改优势估计，不是本轮的 adaptive clip。
  - Group-Aware Policy Optimization，另有 2025 EMNLP 工作，关注 group rewards/diversity。
- 主要一手来源是 ACL Anthology 论文、作者公开代码和代码中引用的固定基础版本。DHPO 论文/官方仓库说明以 Verl 0.5.0 为基础；GAPO 作者 README 要求 Verl commit `9bda8b9a` 和补丁。两个官方路径均不是本册现有的单卡 LoRA 运行环境。

## DHPO：token 与 sequence ratio 混合

GRPO 用逐 token importance ratio，保留局部 token 梯度，但与 response 级 reward 存在粒度差异，长输出可能累积高方差；GSPO 将 response token log-ratio 求均值后得到 length-normalized sequence ratio，改善尺度但对一个 response 内的 token 使用同一序列权重。DHPO 在 token 维度混合两个 ratio，并在混合前分别裁剪两条分支。

设 token ratio 为 `r_it`，sequence ratio 为 `s_it`，权重为 `w_it`：

```math
m_{it}=w_{it}r_{it}+(1-w_{it})s_{it}
```

官方论文/实现支持两个 mixing 分支：

1. `dhpo_avg`：`w=0.5`。
2. `dhpo_entropy`：用当前策略逐 token 熵做 response 内 min-max 归一化，再用 `sigmoid(norm - 0.5)` 变为权重；熵较高时更偏 token ratio。论文写 stop-gradient 熵；作者 shell recipe 显式设 `without_entropy_grad=True`。

两种变体都在混合前分别裁剪 token、sequence ratio。论文附录 D 对两支分别设置独立信任区间，且本实验中两个区间数值相同：token 和 sequence 的 low/high 都是 `0.2/0.28`。不要把 GAPO/GSPO 的数学实验使用的 `0.003/0.005` 错套到 DHPO 的 sequence 分支。作者 recipe 是 temperature/top-p=1、rollout group=16、prompt batch=512、response 上限4096、多节点 H100 的训练设置。本项目代码将同一段 rollout 复用 4 个小更新 epoch，保持每一算法分支单独运行、同数据/起点/ID/随机种子，并输出 token/sequence ratio、mix weight、clip、reward、dev verifier 与资源诊断。自编单卡 LoRA 代码是公式适配，不是原始 Verl 复现。

## GAPO：按组正确数分配 positive rollout 的上裁剪余量

本轮选定 Group Adaptive Clipping Policy Optimization。论文由 reverse-KL 单 prompt trust-region 推出理想 response ratio 随 advantage 增长，进而提出按组正确 rollout 数 `c` 动态改变 upper clip。若 group size 为 `k`、固定下界宽度 `eps_lo`、最多上界宽度 `eps_hi_max`，论文线性规则为：

```math
eps_{hi}(c)=eps_{lo}+(eps_{hi}^{max}-eps_{lo})\frac{k-c}{k-1}
```

因此一个组里稀有的正确 response 获得最大上调空间，正确 response 越多则上界越靠近下界；错误 response 仍使用固定下界。GAPO 只改 clipping threshold，不改 reward，也不负责生成原本不存在的正确轨迹。

论文的数学主实验使用 GSPO 的 sequence ratio，并按 `eps_lo/eps_hi_max=0.003/0.005`（Qwen2.5-Math-1.5B）或 `0.00007/0.0003`（DeepSeek-R1-Distill-Qwen-1.5B）；代码任务使用 token ratio 与 `0.2/0.28`。这里的 `0.003/0.005` 是 GAPO 数学实验设置，不是 DHPO sequence clip。论文不对 group advantage 除标准差，遵循 Dr. GRPO 的中心化 advantage。固定 GSPO control 和 GAPO 分支因此必须共用无 std 的 centered binary reward，否则对照会同时改变 advantage 和 clip。

作者公开 plugin 的 `gapo/clip.py` 除论文线性模式外也实现 harmonic 与 exact clip schedule；`gapo/loss.py` 的公开 loss 以 length-normalized sequence ratio 实现 response 级 GAPO。脚本当前只实现论文 Eq. 11 的线性规则、sequence-ratio 和论文数学设置 `0.003/0.005`，并在报告中明确这是参数起点而非对 Qwen2.5-3B-Instruct 客服任务的最优配置。作者 README 的较完整系统路径依赖 8×H200、vLLM、Ray、指定 Verl commit 及补丁；本册适配 runner 取其损失粒度和公式，而不复制分布式训练框架。

## 本项目映射和实测前限制

- 起点是相同的 raw-action assistant-only SFT checkpoint；prompt 不包含 `gold_action_name`，Verifier 输出固定 ABCD `raw_action_event` 二元 source-event reward。
- `gspo_fixed` 和 `gapo` 在同一 runner 内使用同一 GSPO sequence ratio、clip 下界/最大上界、无 std 的 group-centered advantage；唯一目标差异是 GAPO 的 per-response upper clip schedule。DHPO 两个分支共用标准化 group advantage、双 ratio 和 branch-specific clip，avg/entropy 之间只改变 mixing 权重。
- binary group `c=0` 或 `c=k` 时 advantage 全为零；GAPO 不会产生更新。它只重新分配正确 response 的 clipping headroom。是否需要扩充经审核的多步客服挑战样本，要等用户机器输出显示真实 reward 分布后决定；不能先造“看起来适合 GAPO”的标签再把它写成业务事实。
- 本任务的 completion 是短 JSON；它可以检查 ratio 与裁剪实现、组内正确率分层、short-response 行为变化和资源，但不能验证 DHPO/GAPO 论文针对长数学/代码轨迹的收益结论。
- runner 关闭 KL，采用 LoRA 与小批量工程适配。方法对照需要保留 optimizer step 数、response reuse、clip 区间和 advantage 口径；相同 rollout 数不代表梯度尺度完全相同。

## 一手来源

1. Min et al., [DHPO: Orchestrating Tokens and Sequences, arXiv v1](https://arxiv.org/html/2601.05607)；[Findings of ACL 2026 论文页](https://aclanthology.org/2026.findings-acl.1883/)；[官方实现](https://github.com/XMUDeepLIT/DHPO)；[官方核心 loss](https://raw.githubusercontent.com/XMUDeepLIT/DHPO/main/verl/trainer/ppo/core_algos.py)。
2. Jia et al., [Group Adaptive Clipping Policy Optimization, arXiv v1](https://arxiv.org/abs/2609.00444)；[EMNLP 2026 主会论文页](https://aclanthology.org/2026.emnlp-main.1882/)；[作者官方实现](https://github.com/Sheng-J/GAPO)；[线性/harmonic/exact clip 源码](https://raw.githubusercontent.com/Sheng-J/GAPO/main/gapo/clip.py)；[GSPO ratio loss 源码](https://raw.githubusercontent.com/Sheng-J/GAPO/main/gapo/loss.py)。
3. 不同的同名方法：[Group Adaptive Policy Optimization, Findings ACL 2026](https://aclanthology.org/2026.findings-acl.875/)；[Group-Aware Policy Optimization, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1649/)。

4. DHPO 裁剪范围依据论文 Appendix D：token 和 sequence 两支的 low/high 分别设为 `0.2/0.28`；GSPO 独立基线用 `3e-4/4e-4`。详见[arXiv Appendix D clipping ranges](https://arxiv.org/html/2601.05607)与[官方核心 loss](https://raw.githubusercontent.com/XMUDeepLIT/DHPO/main/verl/trainer/ppo/core_algos.py)。

## 本轮尚未验证

新增单卡脚本及正文目前只有静态代码、依赖和命令证据；没有安装依赖、执行 preflight、加载模型、调用 GPU、训练或评估。当前设备是否能在目标容器上运行 Transformers/PEFT 版本组合、实际显存/吞吐、entropy 计算成本、组内 reward 覆盖，以及这些分支对客服 source-event dev 的行为影响，都待用户回传运行结果。

## 2026-12-16：DHPO 两种混合与 entropy 实现边界

### 外部方法与实现证据

- Min et al. 的 ACL Findings 2026 论文把 averaged mixing（DHPO-A）与 entropy-guided mixing（DHPO-E）作为两种不同的混合策略，并在混合之前分别约束 token ratio 与 sequence ratio。其 entropy 按词表分布求和；作者解释高熵位置会获得更多 token-level ratio 权重。该论文在数学推理 benchmark 和 Qwen3 模型上报告结果，不支持推断客服短 JSON 会有同样收益。来源：[ACL Anthology 论文](https://aclanthology.org/2026.findings-acl.1883/)，特别是 entropy 定义与 mixing 机制段落。
- 作者仓库 README 标明实现基于 verl-0.5.0，分别提供 averaged 与 entropy-guided recipes。它支持把两种方法作为分开的运行配置来审查；作者 recipe 与本地单卡 LoRA 适配的系统规模和数据任务不同。来源：[DHPO 官方 README](https://github.com/XMUDeepLIT/DHPO/blob/main/README.md)。
- 作者公开 core implementation 先在每条 response 内对有效 token entropy 做 min-max 归一化，再计算 sigmoid(entropy_norm - 0.5)；当 response 内 entropy range 为零时，epsilon 下限保护使归一化值为 0，mixing weight 约为 0.38，并未退回固定 0.5。此描述限于当前公开实现路径，不代表论文对所有退化情形的唯一规定。来源：[DHPO core implementation](https://github.com/XMUDeepLIT/DHPO/blob/main/verl/trainer/ppo/core_algos.py)，特别是 entropy weight 构造段落；该 main 分支不是固定 revision。
- Manning 的《Build a Reasoning Model (From Scratch)》公开章节预览将 minimal code、训练行为监测和 practical implementation checklist 分成不同内容入口。它提供一个面向实践的章节组织实例，不证明拆分一定改善学习效果。来源：[Chapter 6 preview](https://www.manning.com/preview/build-a-reasoning-model-from-scratch/chapter-6)、[Chapter 7 outline](https://livebook.manning.com/learn/build-a-deepseek-model-from-scratch/chapter-7)。

### 不支持的结论

以上来源不提供本项目 Qwen2.5-3B-Instruct 客服任务上的熵计算耗时、额外显存、entropy weight 分布、dev 收益或样本规模适配结论；这些需要固定目标容器、相同 prompt/SFT 起点/预算下实测。组织样例也不构成普遍教学效果证据。
