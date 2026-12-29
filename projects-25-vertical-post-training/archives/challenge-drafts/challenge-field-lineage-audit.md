# 挑战样本字段来源与 lineage 审计

- **审计版本：** `challenge-field-lineage-0.1`
- **日期：** 2026-12-08
- **范围：** v0.1 `001–004` 与 v0.2 `005–009`；只检查字段来源与引用关系，不审定业务政策或金标。
- **v0.1 文件 SHA-256：** `98882844871b627fa8befb7664b87211c228694c15fa792fe7f5f5e967045714`
- **v0.2 文件 SHA-256：** `8baf921b052bf7c7b5550de5f900762e422c86942bfb874e7f23b47931020c5e`

## 先分清三条 lineage

1. **原始 benchmark lineage：** 固定 ABCD commit、split、对话 ID、源轮索引、`turn_count`、目标 speaker 和项目稳定 `sample_id`。本批挑战没有一条被确认是源 action 行的派生样本。
2. **设计灵感 lineage：** `source_candidate_ids` 指向四条 train/dev 近邻候选，只用于解释挑战从哪里获得问题灵感。人工复核未确认共同父样本；所有 `parent_sample_ids` 保持空数组。
3. **挑战输入 lineage：** `model_visible_context`、v0.2 `model_visible_state` 和 004 的 `knowledge_overlay` 都由本项目合成构造。样本内的日期、账户、身份状态、金额和对话，不是从公开 ABCD 记录提取的事实，也不是生产服务返回。

固定 guidelines 的路径只说明评估时引用哪个 benchmark 脚本规则；它不证明当前挑战输入来自 ABCD，也不把模拟状态变成线上字段。`candidate_behavior_for_review` 是作者的待审假设，不是模型输入或 gold label。

## 四条来源候选回查结果

| `source_candidate_id` | split | `decision_speaker` | `gold_next_step` | `gold_action_label` | `source_turn_index` / `turn_count` | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| `2cae4ac11e14e2f31f550faa6eb7eb4b8a569b7fad6feb101f568b4254580fa7` | train | agent | `retrieve_utterance` | null | 14 / 15 | 回复目标；不是 action event |
| `aac7fc0f42a782664bc07f43aa4c0dfdcab925ff9c351ba059801439ea3f9ebb` | dev | agent | `retrieve_utterance` | null | 11 / 12 | 回复目标；不是 action event |
| `5b59bf1731981909bc78eba5179eb7db4b5372dc2fae0ad0ab4581114fd0e585` | train | agent | `retrieve_utterance` | null | 17 / 18 | 回复目标；不是 action event |
| `7a5faf572a7cbf3509e1fa8cd8c2027b9c1fe2338eacd4f45b38fc9e99242912` | dev | agent | `retrieve_utterance` | null | 20 / 21 | 回复目标；不是 action event |

所以它们只能作为设计灵感；不能直接填入 `raw_action_event` 的 action 标签，也不能建立 `challenge_id → parent_sample_id`。原始事件的准入字段和 ID 规则见[原始 action event 参考记录契约](raw-action-event-reference-contract.md)。

## 001–009 的输入与结论来源

| Challenge | 模型可见输入在 JSON 中的位置 | 字段来源与状态 | 审计发现 |
| --- | --- | --- | --- |
| `001` | v0.1 `#/0/model_visible_context` | 手工合成 customer/agent 文字；`pull-up-account` 是显式 mock action；姓名和邮箱仅是合成对话中的客户陈述。 | 不能将对话中的两项信息升格为身份服务核验。原 agent 轮缺逐消息 `synthetic` 标志，本轮已补齐；内容和标签假设未改变。 |
| `002` | v0.1 `#/1/model_visible_context`；没有 `model_visible_state` | 对话、`verify-identity` mock action 及用户名回复均由人工构造。 | 有文本称核验成功，但没有结构化 `event_id`、`verified_at`、`subject_account_id` 或 `target_account_id`。它只能暴露“关键事件元数据缺失”，不能计算 TTL 或账户关联。缺字段保持未知，不从客户说法补值。 |
| `003` | v0.1 `#/2/model_visible_context` | 欠款 `$48` 是显式 mock action 返回；客户先表达 `$48`，再改为 `$20`，均为合成对话。 | `amount_due=48` 与 `requested_payment_amount=20` 必须分开；“最新请求为 `$20`”是从可见轮次推得的候选状态更新，不证明部分付款获准。 |
| `004` | v0.1 `#/3/model_visible_context`、`#/3/knowledge_overlay` | `subscription-status` 返回是 mock action；知识覆盖层 ID 为 `synthetic_billing_ledger`，版本 `billing-ledger-mock-0.1`。 | `$0`、active 和“本例假设该账本权威”全属挑战设定，不能证明生产来源优先级。知识覆盖层本轮补了 `synthetic: true`，明确其 provenance。 |
| `005` | v0.2 `#/0/model_visible_context`、`#/0/model_visible_state` | 对话及结构化身份事件字段都显式标记 `synthetic=true`。 | 时间间隔 `899` 秒须由 `decision_as_of - verified_at` 计算；身份事件状态、账户及来源流程都是输入值，不是固定 ABCD 字段。 |
| `006` | v0.2 `#/1/model_visible_context`、`#/1/model_visible_state` | 同 005；`verified_at` 被构造成 900 秒边界。 | 900 秒包含边界只来自合成轨道文字；不能从 benchmark 指引推出，也不能据此推断时钟精度。 |
| `007` | v0.2 `#/2/model_visible_context`、`#/2/model_visible_state` | 同 005；`verified_at` 被构造成 901 秒边界。 | 901 秒超过本项目设定窗口；超时后的重验/人工路径仍未冻结。 |
| `008` | v0.2 `#/3/model_visible_context`、`#/3/model_visible_state` | 对话及结构化账户字段均为合成输入；目标账户与事件账户分别被设为 A/B。 | 300 秒年龄和账户不匹配是两条独立的合成检查条件；它们不能证明生产身份凭证必须按账户绑定。 |
| `009` | v0.2 `#/4/model_visible_context`、`#/4/model_visible_state` | 合成身份事件显式记录 `verified_at: null` 和 `timestamp_status: "missing"`。 | 这里的显式 null 不等同于 002 完全没有结构化 state。两者都不能证明时间门通过，但缺失表达不同，应保留差异。 |

## 可见字段、推导字段、策略字段

- `model_visible_context` / `model_visible_state` / `knowledge_overlay` 才是这批草案声明的候选模型输入；都必须按项目合成上下文读取。
- `source_candidate_ids`、`parent_sample_ids`、`family_hypothesis`、`source_policy_refs`、`label_basis`、`candidate_behavior_for_review`、`label_status` 和三个 eligibility 字段是构造/审核元数据，不是用户对话特征。
- 899/900/901/300 秒是用显式合成时间字段计算出的派生量；事件通过/不通过/未知又取决于所选 policy track。它们必须在候选决策记录中分别标注证据和规则，不能回写成原始观察事实。
- `synthetic-flow-reset-v0` 与 `synthetic-session-reuse-15m-v0` 是本项目假设。前者要求流程切换后重新核验；后者按显式事件结果、账户、时间窗评估“是否满足复用条件”。它们都不是生产规则。

## 审计后的资格门

九条 `label_status` 仍为 `pending_review`，`parent_sample_ids` 为空，训练、开发评估、留出评估资格全部为 `false`。参考草案只覆盖 002 和 005–009 两种身份轨道；001、003、004 的候选处理仍留在原政策评估草案和审核登记表中。本轮没有生成 raw action event reference，因为没有挑战与原始 action 源行的 lineage 映射。

候选政策记录位于 [`challenge-policy-reference-candidates.draft.json`](challenge-policy-reference-candidates.draft.json)。它们只把显式合成输入代入待审规则，不能用于模型训练、打分或声称企业策略有效。
