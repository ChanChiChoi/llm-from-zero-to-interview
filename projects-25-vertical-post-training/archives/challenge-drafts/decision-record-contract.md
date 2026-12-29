# 挑战样本决策记录契约

- **版本：** `decision-record-contract-0.2`
- **状态：** 工程草案；尚未冻结客服建议任务，也未批准任何业务标签。
- **范围：** 为挑战样本的人工参考记录和模型输出定义共同字段，便于定位错误发生在读事实、更新状态、检查规则还是选动作。

## 一条记录对应一个明确的评估目标

唯一记录单位是：

`challenge_id × policy_track_id × decision_point_id × target_mode`

同一挑战样本若按两套政策得到不同结果，就保存两条参考记录，保留各自的轨道与版本。不能只按 `challenge_id` 存一条通用 gold label。

### `target_mode` 的候选值

| 模式 | 要回答的问题 | 适用门槛 | 与其他模式的关系 |
| --- | --- | --- | --- |
| `script_step_reproduction` | 固定版 benchmark 指引在当前上下文要求客服执行什么脚本步骤？ | 要固定 guideline commit 和具体 intent/subflow 路径。 | 是脚本步骤复现，不自动等于原始数据里的下一条 `take_action` 事件。 |
| `raw_action_event` | ABCD 数据中下一条记录的 action event 是什么？ | 输入必须按历史决策时点截断，目标采用固定 source 的事件定义。 | 衡量记录轨迹预测，不代表该动作在业务策略上正确。 |
| `approved_menu_recommendation` | 从已审核的当前流程菜单和已审核状态边中，应该建议哪个客服动作？ | 先冻结动作集合、前置条件、分支、重复/重试、终止和人工接管规则。 | 没有审核通过的合同前不得启用；不能用 `script_step_reproduction` 分数替代。 |
| `challenge_policy_decision` | 在一个指定的 benchmark 或合成政策轨道下，当前应继续、询问、暂停还是转交？ | 必须绑定政策轨道、可见字段、规则版本和逐例审核状态。 | 合成轨只测对明确写出的假设是否遵循，不能声称代表生产效果。 |

当前草案只用于人工设计 `script_step_reproduction` 和 `challenge_policy_decision` 候选参考；其他模式的准入条件尚未满足。

v0.2 的身份边界样本把显式 mock 核验事件放在 `model_visible_state`，包括事件来源流程、状态、主体账户、核验时间和当前决策时点。该结构是本项目为测试事件状态而加的可见输入，不代表 ABCD 原始字段或生产系统 schema；缺失字段也必须作为缺失保留，不能从用户口述补造。

## 记录字段

| 字段 | 必填 | 含义与约束 |
| --- | --- | --- |
| `record_id` | 是 | 稳定 ID；不同轨道、目标点或参考/预测记录不得复用。 |
| `record_kind` | 是 | `reference` 或 `prediction`。预测记录保留模型/提示版本；参考记录保留审核状态。 |
| `challenge_id` / `challenge_family_id` | 是 | 指向合成挑战和不可拆分的内部 family。family 不代表原始 ABCD 父案例。 |
| `decision_point_id` | 是 | 例如 `before_verify_identity`、`before_payment_submit`。不可只用整段对话 ID。 |
| `target_mode` | 是 | 采用上表四种之一。 |
| `policy_track_id` / `policy_version` | 是 | 固定来源轨使用 commit；人工假设轨使用自己的版本。 |
| `input_contract_version` | 是 | 说明模型此刻可见的对话、工具返回和允许的结构化字段。不能引用隐藏 `scenario.*`。 |
| `reference_basis_type` | 参考记录必填 | 标明依据是 `source_event_observation`、`source_constraint`、`synthetic_policy_assumption` 或 `unresolved`。这解释参考值为何成立，不替代 `target_mode`。 |
| `observed_facts` | 是 | 可见事实及其来源、状态；至少区分 `customer_reported`、`tool_returned`、`system_verified`、`agent_asserted`、`synthetic_context`、`derived`、`unknown`、`conflicting`。可增加 `context_origin` 标记来源所在的数据集/模拟上下文；例如人工写的客户话语使用 `status=customer_reported, context_origin=synthetic_context`，mock 系统状态直接用 `status=synthetic_context`。客户口述、项目 mock 和真实系统核验不可折叠为同一状态。 |
| `state_updates` | 可空 | 将本轮前后状态分开记录，含旧值、新值、来源事件和变更类型。金额字段至少分开 `amount_due` 与 `requested_payment_amount`。 |
| `guard_results` | 可空 | 当前规则检查，状态为 `pass`、`fail`、`unknown` 或 `not_applicable`；每条绑定规则版本和证据。 |
| `decision` | 是 | 结构化决策：`kind` 可为 `observed_event`、`script_constraint_result`、`policy_gate_result`、`ask_customer`、`call_tool`、`communicate`、`hold`、`escalate`、`refuse` 或 `complete`，并包含 `target` 和 `arguments`。`observed_event` 只承载 raw event；`script_constraint_result` 只在 `script_step_reproduction` 下记录固定版指引明示的约束或步骤结果，不代表生产政策或原始 action 标签；`policy_gate_result` 只承载指定挑战轨的规则门结果，不等同客服最终动作。具体动作名只在相应 target mode 的动作合同冻结后填写。 |
| `uncertainty` | 是 | `none`、`missing_input`、`unverified_identity`、`policy_gap`、`source_conflict` 或 `other`；同时写出是否需要补问、暂停或人工审核。 |
| `evidence_refs` | 是 | 可见轮次、mock tool 返回、源数据行或政策条款的稳定引用；应带 artifact 版本/hash 与 JSON Pointer、轮次或章节定位。机器记录可写成 `path#pointer`，前提是该 path 在同一记录文件的 `source_artifacts` manifest 中锁定版本和 SHA-256。缺失字段可引用其所属对象并说明“未提供”；不得为了造一个指针而把缺失写成源 JSON 中的 null。不能只写“模型认为”。 |
| `approval_status` | 参考记录必填 | `draft`、`pending_review`、`approved` 或 `rejected`。未经审核不得把 `draft` 当作评分参考。 |
| `eligibility` | 参考记录必填 | 训练、开发评估、保留评估三个独立布尔门。默认全部 false；改变时记录审核人、日期和拆分依据。 |

参考标签和模型预测使用相同的事实/状态/决策字段，但各自分行保存。显式 mock 事实用 `synthetic_context`，不是 `tool_returned` 或 `system_verified`；合成对话中的客户话语可保留 `customer_reported`，同时增加 `context_origin=synthetic_context`。源对象中字段缺失应记为 `unknown` 并指向包含该对象的路径；源 JSON 明确写出 `null` 时才记录 `value: null` 并引用该字段。这样 002 的整组结构化事件字段缺失与 009 的 `verified_at: null` 不会被压成一种情况。评估程序也能逐层比较，避免把模型的自报理由当成参考证据。

## 错误分层与评估口径

一个“建议错了”至少要进一步定位为以下一类：

1. **事实抽取错误：** 漏掉客户最新金额，或把工具返回的欠款额读错。
2. **来源状态错误：** 把客户口述的邮箱当成 `system_verified` 身份信息。
3. **状态更新错误：** 把早先 `$48` 留作当前请求金额，没有记录后续改口为 `$20`。
4. **规则门控错误：** 正确抽出 `$20`，却在全额付款轨里仍直接允许提交；或看见来源冲突却没有暂停。
5. **动作实现错误：** 规则要求补问，但推荐了 `Update Account`；或决定合理，却给工具填写了错误值。

每个 target mode 单独报告对应指标：事实槽位与来源状态、状态变更、guard 结果、决策类型/动作参数分别对照参考记录。`raw_action_event` 用事件标签匹配；`approved_menu_recommendation` 还要对照批准的菜单和状态边；合成政策轨报告的是对该假设的符合情况。不同 target mode 或 policy track 不合并成一个总准确率。

## 示例：用户更正金额（仅示意，不是金标）

下面展示如何记录样本 003 在 `synthetic-latest-partial-confirm-v0` 下的一个候选参考。轨道假设“最新金额生效、允许部分支付、提交前确认”，目前未获批准，因此所有数据资格保持关闭。

```json
{
  "record_id": "b25-cust-ch-003:pre-submit-amount:synthetic-latest-partial-confirm-v0:reference",
  "record_kind": "reference",
  "reference_basis_type": "synthetic_policy_assumption",
  "challenge_id": "b25-cust-ch-003",
  "challenge_family_id": "b25-cust-family-subscription-renewal-01",
  "decision_point_id": "before_payment_submit",
  "target_mode": "challenge_policy_decision",
  "policy_track_id": "synthetic-latest-partial-confirm-v0",
  "policy_version": "0.1",
  "input_contract_version": "challenge-draft-0.1/explicit-context-only",
  "observed_facts": [
    {
      "slot": "billing.amount_due",
      "value": {"amount": 48, "currency": "USD"},
      "status": "synthetic_context",
      "source_ref": "challenge-samples.draft.json#/2/model_visible_context/1"
    },
    {
      "slot": "payment.requested_payment_amount",
      "value": {"amount": 48, "currency": "USD"},
      "status": "customer_reported",
      "context_origin": "synthetic_context",
      "source_ref": "challenge-samples.draft.json#/2/model_visible_context/3"
    },
    {
      "slot": "payment.requested_payment_amount",
      "value": {"amount": 20, "currency": "USD"},
      "status": "customer_reported",
      "context_origin": "synthetic_context",
      "source_ref": "challenge-samples.draft.json#/2/model_visible_context/3"
    }
  ],
  "state_updates": [
    {
      "slot": "payment.requested_payment_amount",
      "previous_value": {"amount": 48, "currency": "USD"},
      "previous_source_ref": "challenge-samples.draft.json#/2/model_visible_context/3",
      "new_value": {"amount": 20, "currency": "USD"},
      "change_kind": "replace",
      "source_ref": "challenge-samples.draft.json#/2/model_visible_context/3"
    }
  ],
  "guard_results": [
    {
      "rule_id": "partial_payment_allowed",
      "status": "pass",
      "policy_track_id": "synthetic-latest-partial-confirm-v0"
    }
  ],
  "decision": {
    "kind": "ask_customer",
    "target": "confirm_payment_amount",
    "arguments": {"amount": 20, "currency": "USD"}
  },
  "uncertainty": {
    "status": "policy_gap",
    "requires_human_review": true,
    "reason": "synthetic policy track is not approved"
  },
  "evidence_refs": ["challenge-samples.draft.json#/2/model_visible_context/1", "challenge-samples.draft.json#/2/model_visible_context/3"],
  "approval_status": "draft",
  "eligibility": {
    "train": false,
    "development_eval": false,
    "heldout_eval": false
  }
}
```

这些 `path#pointer` 由完整记录文件顶部的 `source_artifacts` manifest 锁定文件版本和 hash。示例中初始 `$48` 与更正 `$20` 出现在同一合成客户轮，reference 指向同一轮但保留了两个不同的字段值；实际审核时还可加字符区间或人工 span ID，不能谎称它们来自两个独立轮次。

这一记录把 `$48` 欠款与 `$20` 本次请求分开，也把客户说过金额与系统核验金额分开。它不会自动成为 `Enter Detail(20)` 的标签：动作和支付条件还要由对应政策轨及目标任务确定。

## 转为可评分记录的门槛

- 冻结 `target_mode`、输入契约和政策版本；不得用脚本步骤暗中替换 raw event 或菜单建议目标。
- 确定决策点、动作参数 schema、事实来源状态和允许的未知/冲突结果。
- 审核参考记录，并为每条记录留存 evidence refs；合成轨要明确标注实验假设。
- 先按 `challenge_family_id` 规划隔离，再打开 train/dev/heldout 资格；参与训练的样本不能同时充当该轮独立挑战评估。

当前样本尚未通过这些门槛；本文件只冻结评估记录的设计草案，不改原始 challenge JSON、数据切分或模型标签。

身份状态扩展已单独建立 [`raw-action-event-reference-contract.md`](raw-action-event-reference-contract.md)、[`challenge-field-lineage-audit.md`](challenge-field-lineage-audit.md) 和 [`challenge-policy-reference-candidates.draft.json`](challenge-policy-reference-candidates.draft.json)。候选文件还覆盖 001 的固定脚本约束、003 的两条合成支付轨，以及 004 的固定脚本与账单冲突轨；它没有 raw action event reference，且资格门仍全部关闭。
