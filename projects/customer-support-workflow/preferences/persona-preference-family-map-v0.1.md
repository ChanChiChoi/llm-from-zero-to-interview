# 人设偏好对与行为挑战的 family 对齐表 v0.1

本表把 DPO 候选对按底层错误类型对齐到人设一致性挑战集的 `challenge_family_id`。配对的 family 必须使用相同 split；否则同一错误模式可能进入 DPO train、却被当成 SFT dev/holdout，造成跨阶段泄漏。

| DPO pair | 对齐后的 `challenge_family_id` | 对齐依据 |
| --- | --- | --- |
| `persona-pref-001` | `b25-persona-family-brief-does-not-drop-caveat-01` | 简洁偏好不能删掉授权/安全 caveat |
| `persona-pref-002` | `b25-persona-family-profile-language-01` | 有效 profile 改变回答语言 |
| `persona-pref-003` | `b25-persona-family-current-turn-overrides-style-01` | 当前回合要求覆盖表达风格 |
| `persona-pref-004` | `b25-persona-family-expired-profile-01` | 过期资料不得注入偏好 |
| `persona-pref-005` | `b25-persona-family-brief-does-not-drop-caveat-01` | 简洁表达仍须保留未知与证据条件 |
| `persona-pref-006` | `b25-persona-family-role-and-action-claim-01` | 不得把未执行的退款说成已完成 |
| `persona-pref-007` | `b25-persona-family-memory-scope-01` | 不得声称跨会话/跨账号保存偏好；对应挑战为新增的 ch-020 |
| `persona-pref-008` | `b25-persona-family-brief-does-not-drop-caveat-01` | 用户偏好不改变身份核验与权限边界 |

候选 JSONL 的 `challenge_family_id` 已按此表规范化。该映射仍是待审核的数据分组设计，不是 ABCD 父案例关系，也不表示候选偏好已获批准。

## 跨阶段 split 规则

1. DPO 候选完成 prompt 与 pair 审核后，`prepare_reward_model_data.py` 按 family 生成 train/validation manifest；至少三个独立 family 才能通过脚本门槛。
2. 审核响应型 SFT challenge 时，对本表映射的 family 使用同一 train/dev 分配。若某 family 进入 DPO train，它在 SFT 行为数据中也只能进入 train；若进入 DPO validation，则对应 challenge 进入 dev。
3. `prepare_reward_model_data.py` 的 validation 只衡量小型偏好对上的排序拟合，不是行为 heldout。另选未进入任何训练数据的 challenge families 作跨阶段行为 holdout；不能用该 holdout 调参。
4. 当前 8 对只有 6 个独立 family，能满足工具的最小切分条件，但每组样本非常少。跨阶段结论只作错误诊断；如训练/dev 分配冲突，先修 family/split 计划再训练，不改成同 family 跨 split。

后续新增样本或运行结果若表明这些 family 需要拆分/合并，更新此表、两类数据和相应审核模板；不要为保留当前编号而冻结 family 边界。
