# 第20章 DCPO 研究证据（2026-12-10）

## 研究范围

- 目标：核验 Dynamic Clipping Policy Optimization 的提出问题、Smooth Advantage Standardization（SAS）、Dynamic-Adaptive Clipping（DAC）、Only-Token-Mean（OTM）、指标定义和公开实现，再决定如何在 ABCD raw-action source-event 项目中做一个资源可控的独立方法分支。
- 版本：论文使用 arXiv v2（2025-09-08）；作者 GitHub 仓库和 raw source 按 `main` 动态版本查阅，访问日 2026-12-10。公开仓库未固定 SHA，因此本文不把 `main` 声称为不可变实现版本。
- 资料：原始论文及附录、作者公开仓库 README、`verl/trainer/ppo/core_algos.py` 和 `recipe/dcpo/run_dcpo.sh`。

## 已核对的机制

| 机制 | 来源支持的定义 | 项目实现决定与边界 |
| --- | --- | --- |
| SAS | 对同一 prompt 的当前组奖励和历次组奖励分别标准化；按当前访问序号构造两种平滑混合，选择绝对值较小者。目的是缓和某轮所有 reward 相同造成的零优势，以及小样本组优势波动。 | runner 按稳定 `sample_id` 保存每个 prompt 的历史轮数、均值和标准差；固定组大小，随 checkpoint 保存。当前数据若同一 prompt 只被访问一次，累计统计就不会显出价值，因此小样本配置会循环访问提示词。零方差首次访问仍是零优势。 |
| DAC | 令新旧 token probability ratio 为 `r=p/q`、旧策略所选 token 概率为 `q`，裁剪上下界分别依赖 `q` 与 `epsilon_low/high`。论文使用 `epsilon_low=0.16`、`epsilon_high=0.20`，并将正负优势的最大 ratio 设为 10。低旧概率 token 可以有更宽的相对变化空间。 | runner 对每个实际生成 token 单独取旧策略 `log p`，用 `q=exp(old_logp)` 算动态界限；固定采样温度为 1，top-p 为 1，使 rollout 分布与存储的 policy probability 口径对齐。源码中的 log-ratio 为防数值溢出截到 ±20，这是本 runner 明确记录的数值保护适配。 |
| OTM | 对每个 response 内的有效 token loss 求平均，再将 response loss 相加，不跨 response/batch 再取均值；避免统一 token 平均按输出长度重加权 response 优势。 | 每个 rollout step 使用一个 prompt 的 G 条生成结果；每条 response 用有效 completion token 数求均值，并对这些均值求和反向传播。此尺度不同于常见 GRPO 的 response/batch mean，学习率不能不经验证直接横向沿用。 |
| KL | 论文说明 DCPO 与 DAPO 一样，不将 KL divergence 纳入其目标函数。 | runner 关闭 reference KL；本项目另行跟踪固定 dev 回归，不能将关闭 KL 描述为通用安全建议。 |
| RUR | 论文定义为非零 advantage responses / generated responses。 | report 中名称为 `rur_nonzero_advantage`。这不是 accuracy，也不表示每条非零优势回答最终有非零梯度；动态裁剪可能仍截断其部分 token。 |
| TCR | 论文将每个 microbatch 的 clipped-token 数除以该 microbatch token 数，再跨 microbatch 平均。 | runner 记录 `tcr_any_clipping`，将正优势越过高界、负优势低于低界及负优势超出 ratio cap 的 token 计作裁剪分支，并按单个 prompt group 作为当前 microbatch。口径在 report 中分列 directional/dual clip；与论文图表对比前需用同一实现重算。 |

论文中 DAC 约束与界限为：

```math
0.5+0.5\sqrt{\max(1-4\epsilon_{low}/q,0)}\le r\le0.5+0.5\sqrt{1+4\epsilon_{high}/q}
```

公共代码实现对负优势另应用 `clip_ratio_c` dual-clip cap；当 `clip_ratio_c=10` 时避免负优势下 ratio 极大导致过强更新。目标函数在实现中按最小化 loss 的符号转换，需和源代码一起读，不能只照抄正向最大化公式。

## 公式与公开实现的差异

- 论文附录 A.7 对组内标准差写的是除以 G 的总体标准差；公开 `core_algos.py` 用 `torch.std` 默认设置计算当前组标准差，即样本标准差。该差异会改变优势尺度。项目 runner 暴露 `--sas-standard-deviation sample|population`：默认 `sample` 对齐查阅到的公开 core 实现；`population` 对齐论文附录的公式口径。运行报告应保留这一选择，比较时不能混用。
- 论文附录 A.9 报告 DCPO `(0.16, 0.20)`；作者动态 `main` 的 `run_dcpo.sh` 当前可见 `CLIP_RATIO_HIGH=0.28`。公开仓库没有随查阅记录绑定到特定 commit，且 shell 配置与论文表述不一致。本项目采用论文附录值，并把它标作“论文配置的单机自编 runner”，不称作者代码复现。若以后需要逐配置重现作者仓库，应先 pin commit 并追踪该环境最终合并/覆盖的配置值。
- 官方 run script 使用 `ADV_ESTIMATOR=dcpo`、`LOSS_MODE=dcpo`、`LOSS_AGG_MODE=only-token-mean`、`USE_KL_LOSS_ENABLE=False`、`CLIP_RATIO_C=10`、`CLIP_TYPE=dynamic`。README 将项目说明为扩展 Verl，示例默认 8 GPU；论文实验用 32 张 H20，rollout batch 512、mini-batch 32、每 prompt G=16，prompt/response token 上限 1024/3072，训练 400 steps。其数学推理数据、模型及资源条件都和本册客服 source-event 任务不同。

## 项目映射与证据边界

- 输入仍是 prompt-only ABCD `raw_action_event` 数据；`gold_action_name` 只被严格 verifier 读取，训练 prompt 不包含标签。Reward 为严格 JSON、ontology 成员和 source action name exact match 的门控结果。它只能训练固定源事件标签复现，不能代表业务动作合规、客户收益或安全。
- `projects-25-vertical-post-training/customer-support-workflow/scripts/train_dcpo_raw_action.py` 是自编单卡 PyTorch + LoRA 适配，独立于作者的 Ray/Verl 分布式 trainer。它复用仓库已经固定的数据准入、SFT lineage、prompt 截断、verifier 与 dev 生成工具；使用相同 SFT 起点、训练/dev ID hash 和可审计报告结构，输出独立 DCPO adapter 与 checkpoint。
- 参数起点：`G=4`、最多 64 个稳定训练 prompt 循环访问、100 个 rollout groups、每组 rollout 后复用 4 个优化 epoch、LoRA rank 16、学习率 `5e-6`。这些是本地小实验配置，不是论文推荐值或客服任务最优值。回传结果后按实际平组率、RUR、TCR、loss 尺度、dev 错误切片、显存与耗时重定配置。
- 在 V100 机器上，该自编路线不依赖作者仓库所用的 vLLM/多 GPU Ray 部署，仍需目标容器确认 Transformers/PEFT/torch 与模型 checkpoint 可用性；未运行模型前不承诺显存一定足够。代码和启动命令静态交付不等于训练实测。

## 一手来源

1. Yang et al., [DCPO: Dynamic Clipping Policy Optimization, arXiv v2](https://arxiv.org/html/2509.02333v2)：第 2 节界限推导，第 3 节 SAS 与 OTM，第 5.2–5.3 节 TCR/RUR 定义，附录 A.7–A.9 标准差、超参和训练规模。
2. 作者实现，[lime-RL/DCPO README](https://github.com/lime-RL/DCPO)：Verl 扩展、公开复现入口和默认多 GPU 说明。
3. 作者实现的 [DCPO core algorithms](https://raw.githubusercontent.com/lime-RL/DCPO/main/verl/trainer/ppo/core_algos.py)：累计组统计、SAS 组合、dynamic bounds、dual clipping。
4. 作者实现的 [DCPO run script](https://raw.githubusercontent.com/lime-RL/DCPO/main/recipe/dcpo/run_dcpo.sh)：算法、loss 聚合、KL 与 clip 配置。该文件位于动态 `main`，不构成固定版本合同。

## 未验证事项

本轮没有安装依赖、执行 preflight、加载模型、调用 GPU、训练或评估。自编 runner 尚无语法运行之外的动态证据；其 metric 与论文 TCR 汇总之间的兼容性、显存/吞吐、SAS 样本标准差选项的实测差异，以及客服任务上 DCPO 相对 GRPO/GSPO 的表现，都待用户目标容器结果。论文 benchmark 数字不转移为项目结论。
