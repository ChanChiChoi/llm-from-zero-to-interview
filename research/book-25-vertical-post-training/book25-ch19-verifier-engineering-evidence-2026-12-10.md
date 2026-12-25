# 第十九章 verifier 工程：来源、版本与证据范围

- 研究日期：2026-12-10
- lifecycle：active
- 证据状态：source-backed
- 项目运行状态：local implementation drafted, not executed

## 固定 source-event 轨道的边界

项目固定 ABCD revision [`6b8700ce67c6b37b062dd7a60abc76d7ef832a97`](https://github.com/asappresearch/abcd/tree/6b8700ce67c6b37b062dd7a60abc76d7ef832a97) 导出 `raw_action_event` 时，在决策前缀后读取数据记录的 action 目标；ABCD README 与固定版转换代码支持其事件字段/历史顺序的解释。它只能支持“复现 source event”的正确性参照，不直接给出客服在某个现实业务状态下“应该采取什么动作”的政策真值。

项目本地的 [任务/行为合同 v0.2](../../projects-25-vertical-post-training/customer-support-workflow/contracts/task-behavior-contract-v0.2.md) 将目标模式分开；当前十条 action-state edge 候选全部 `pending_business_review`，`approved_menu_recommendation` 执行门关闭。基于这一项目事实，将固定 source-event 轨道作为第一条可编码 verifier 练习，是本册组织选择，不是 ABCD 作者对该轨道的业务背书。challenge-policy 的 synthetic assumptions 仍必须保留政策版本和审核门。

## 相关技术证据

1. **TRL custom reward API。** [TRL v1.19.0 GRPO Trainer 文档](https://huggingface.co/docs/trl/v1.19.0/en/grpo_trainer#using-a-custom-reward-function)说明自定义 reward callable 可以接收 `prompts`、`completions`、completion token IDs、`trainer_state` 和数据集中的非 prompt 列；返回每条 completion 对应的分数。它也说明多 reward 函数可以求和/加权，并可对不适用样本返回 `None`。本项目可将 `gold_action_name` 作为模型 prompt 之外的数据列供 reward callback 使用；单任务中 target 缺失属于数据准入错误，因此 callback 选择 fail closed，而不使用 `None` 跳过错误行。
2. **重复 JSON 键。** [Python 3.12 `json` 文档](https://docs.python.org/3.12/library/json.html)说明 `object_pairs_hook` 会接收 object 解码后的有序 key/value pair，可用于自定义解码。当前 Python JSON decoder 默认可把重复键解成普通 dict，前值会丢失；工程实现通过该 hook 拒绝重复键，再检查顶层对象键集合、字段类型与动作集合。
3. **GRPO 源头。** [DeepSeekMath 原论文](https://arxiv.org/abs/2402.03300)提出 GRPO 作为 PPO 变体，并在数学任务实验中使用可程序判定的结果反馈。该来源只支持其论文所述任务、实验与算法设计，不能推导客服动作标签本身具有业务正确性，也不证明本项目可达到论文效果。

## 采纳到本项目的实现边界

- 当前 verifier 固定 `target_mode=raw_action_event`、source commit/hash、ontology hash、train/dev manifest/data/lineage hash。
- 当前 raw-action SFT runner 同时写出单独的 `verifier-predictions.jsonl`，每行只保留 sample ID 与原始 completion，不复制 gold；该格式可交给离线审计器复核。此代码输出未运行。
- 每条 completion 需要唯一 JSON object `{"action_name":"..."}`；JSON schema 合法率与 pinned ontology 成员率分开报告，两道门均通过后再与逐样本 source target 精确比对。报告绑定 completion contract/verifier 版本及 verifier 脚本 SHA-256。
- 状态使用 `pass/fail/unknown` 并输出原因码。无效预测对已知 gold 是 fail；缺失/不可信 gold 是 unknown，训练 callback 直接拒绝此类行；整体版本/hash 错误终止整次运行。
- reward 是经过格式与动作集合硬门之后的 source-event exact match 0/1。格式合法率独立用于诊断，不加部分奖励。组内方差/全平组指标只作为 GRPO 训练诊断，实际可用信号要由 rollout 结果确认。
- Verifier 和 GRPO callback 只静态交付；target 容器运行、生成行为、误判切片、GRPO reward 分布与训练效果均未验证。README/章节中的命令是执行入口，不是结果证据。

## 待复查

- 第一次用户环境运行时核验 prepared manifest 的实际格式、ontology 哈希、TRL 1.19.0 callback 的列传递与 completion 形状。
- 固定 dev predictions 是否与 reference 严格一一对应，invalid JSON、duplicate keys、extra fields、ontology 外 action 和错 action 分别如何计数。
- GRPO group 内奖励是否具有方差；若大多数组平，先重新判断该任务能否提供有效在线更新信号，不通过修改权重伪造改善。
- 若人工批准 synthetic policy/menu track，新增其专属规则来源、边界集、审核与 verifier，不复用当前 event reward。
