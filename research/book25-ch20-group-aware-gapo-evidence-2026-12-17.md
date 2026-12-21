# 第20章：Group-Aware GAPO 一手证据与项目适配边界

## 来源与版本

- Anschel et al., [Group-Aware Reinforcement Learning for Output Diversity in Large Language Models](https://aclanthology.org/2025.emnlp-main.1649/), EMNLP 2025 主会论文；[ACL PDF](https://aclanthology.org/2025.emnlp-main.1649.pdf)。证据核对日期：2026-12-17。
- ACL 论文页将其描述为 GRPO 扩展，并说明作者代码“将公开”；当前页面未列出实现链接。本文后续若写本项目实现，应称为本地最小适配，不称为作者代码复现。
- Hugging Face TRL [v1.19.0 GRPO Trainer 文档](https://huggingface.co/docs/trl/v1.19.0/en/grpo_trainer)与固定版本 [`grpo_trainer.py`](https://github.com/huggingface/trl/blob/v1.19.0/trl/trainer/grpo_trainer.py)，核对日期：2026-12-17。

## 论文方法事实

- 论文第5节：GRPO 通常逐条给 completion reward；Group-Aware GAPO 将一组 rollout 作为整体计算 reward，使奖励可以依赖组级属性，如有效输出多样性与覆盖。改变的是 reward 计算范围，之后仍将得到的向量输入 GRPO 更新。
- 论文第5.2节预先定义有限有效集合 $V=\{v_1,\ldots,v_L\}$。对 rollout 组 $o=(o_1,\ldots,o_G)$，某有效类别的经验频率为该组出现该类的数量除以组内有效输出总数；无效回答不进入这个频率分母。对有效输出 $o_i$ 使用 $1-(f_{o_i}-1/L)$，无效输出使用 $-1$。因此在有效类别间相对少见的输出获得较高 reward，超代表类别获得较低 reward。
- 第5.1节列出 reward 兼容的 policy-gradient 条件：不显式依赖当前策略参数、reward 有限、奖励额外随机性独立于策略参数；当任务已有正确/错误排序时，reward shaping 应保留原排序。
- 第6节：作者使用 Qwen2.5 Instruct 系列和 LoRA，在长度为 4–12 项的随机列表上构建合成数据，让模型选一个列表项；另做开放式多样性实验。论文 benchmark 结果只说明作者的实验设置，不能推出客服摘要轮换的业务价值或本项目效果。
- 若一组有效输出全落在同一类别，类别频率相同，reward 向量也相同；若整组全无效，论文中的有效频率分母为零。项目合同需显式定义这两类组的处理与平奖励率日志，不能假定 GAPO 自动创造探索样本。
- 固定 TRL v1.19.0 文档确认 `GRPOTrainer` 支持传入自定义 reward callback；附加数据列需保留 `remove_unused_columns=False`，对话式 prompt 使用结构化 messages，`num_generations` 必须整除有效 batch，并可显式设置 `num_generations_eval`。项目 callback 按 `sample_id` 聚合同 prompt 的 completions，并拒绝不完整 group；这是本地适配合同，需在目标容器 preflight/运行后再确认版本兼容。

## 项目映射与未验证边界

- 固定 ABCD source-event 每例只有一个记录标签，不能把其他动作当作同等正确类别。普通自然语言行为 rubric 不会自动生成一个可精确计算频率的类别集合。
- 当前建立 8 条人工编写的合成内部摘要选择候选，每题给三条精确文本，覆盖来源未知、项目能力边界、不可信引用、customer-reported 与 system-verified 区分。样本分布提出 train 2 families、development 1 family、frozen holdout 1 family，但行级 `split` 仍是 `exclude`；每条 `eligibility` 均关闭，不能训练或评估。
- 将三种摘要布局作为 $V$ 是本项目刻意构造的有限选择任务，不是论文原任务的客服改写结论。每条样本需 reviewer 逐条核实事实、未知项、权限、安全和同等可接受性；任何一类存在语义差异都不能做均匀奖励。
- 该练习只评估在给定的已批准候选间选择/复述。它不能证明自由文本多样性提升、生产客服需要随机形式或错误率下降；若候选审核或盲测显示轮换没有实际收益，应保留不适配结论并淘汰分支。
- 本记录为论文事实与实验设计证据，不含候选审核结果、训练效果、资源数据或用户容器结果。
