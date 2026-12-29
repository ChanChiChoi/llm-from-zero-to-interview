# 原始 action event 参考记录契约

- **版本：** `raw-action-event-reference-0.1`
- **状态：** 复现口径草案；本文件定义如何记录 ABCD 中已发生的 action 行，不代表客服策略或建议标签。
- **固定来源：** ABCD commit `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`，本地文件 `book25-abcd-v1.1.json.gz`，SHA-256 `2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15`。
- **当前迭代范围：** `train` 和 `dev`。本轮导出脚本故意不导出 `test`。

## 记录单位与目标字段

一条 `raw_action_event` reference 指向一个固定源文件中的目标轮，而不是一段对话或一个挑战家族。必须同时保留：

`source_commit × source_file_sha256 × split × convo_id × source_turn_index × turn_count × decision_speaker × sample_id`

本项目稳定 `sample_id` 按 `[source_commit, split, convo_id, source_turn_index, turn_count, speaker]` 的紧凑 JSON 字节计算 SHA-256。源指针为 `delexed[source_turn_index]`。原始目标行上的 `targets[1]` 表示 next-step，`targets[2]` 表示 action 名；这两个标签都属于离线 target 元数据，不属于同一行的模型输入。[固定版 README 的字段定义](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md#L194-L227)和[固定版转换源码的样本截断与追加顺序](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/process.py#L1390-L1501)支持这一数据结构解释。

项目导出器在处理目标轮时，先用此前积累的所有轮次生成 `text_only` / `role_tagged`，写出样本后才把当前轮加入后续历史。因此一个候选 action event 必须满足以下条件：

1. 目标源轮 `speaker == "action"`。
2. 该行 `targets[1] == "take_action"`。
3. `targets[2]` 是非空 action 名；否则记录为源数据/转换异常待查，不得补造标签。
4. 输入只包含 `source_turn_index` 之前的历史；当前目标 action 的文本、`targets[1]`、`targets[2]`、gold subflow 和未来轮次不得作为特征。
5. 原始事件记录模式按源事件匹配；不据此声称动作符合指引、菜单或生产策略。

`speaker == "agent"` 且 `targets[1] == "retrieve_utterance"` 的样本，即使它来自同一个近邻任务脚本，也不是 action event reference。反过来，固定 guideline 的脚本步骤也不是 raw event 标签。两种口径必须分开保存和报告。

## Reference 记录形状

当未来存在经过人工挑选的源 action 行时，可以按下面的结构新增 reference。当前不提供真实例子，因为本批挑战草案没有被确认为任何 ABCD 源 action 行的派生物。

```json
{
  "record_id": "<stable-id-for-source-row-and-target-mode>",
  "record_kind": "reference",
  "target_mode": "raw_action_event",
  "reference_basis_type": "source_event_observation",
  "source_ref": {
    "source_commit": "6b8700ce67c6b37b062dd7a60abc76d7ef832a97",
    "source_file_sha256": "2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15",
    "split": "train-or-dev",
    "convo_id": "<source-conversation-id>",
    "source_turn_index": 0,
    "turn_count": 0,
    "decision_speaker": "action",
    "sample_id": "<project-stable-sample-id>",
    "json_pointer": "<split>/<conversation-index>/delexed/<source-turn-index>"
  },
  "input_contract_version": "abcd-raw-prefix-v1",
  "observed_event": {
    "next_step": "take_action",
    "action_name": "<targets[2]>"
  },
  "approval_status": "pending_review",
  "eligibility": {
    "train": false,
    "development_eval": false,
    "heldout_eval": false
  }
}
```

样例中的 ID、轮次和 action 名都是占位符，不指向任何真实记录。若评估要测的是固定 guideline 脚本步骤，另建 `script_step_reproduction` reference；若评估要测批准菜单内的客服建议，必须另建 `approved_menu_recommendation` reference，并先冻结菜单、状态边、重试及人工接管条件。

## 近邻候选 ID 的实际用途

目前被挑战草案引用的四个 `source_candidate_ids`，经本地 train/dev 样本 manifest 回查，均为 `decision_speaker="agent"`、`gold_next_step="retrieve_utterance"`、`gold_action_label=null` 的回复行：

| 样本 ID | Split | 源轮索引 | `turn_count` | 已核实子流程 | 可支持的用途 |
| --- | --- | ---: | ---: | --- | --- |
| `2cae4ac11e14e2f31f550faa6eb7eb4b8a569b7fad6feb101f568b4254580fa7` | train | 14 | 15 | `recover_username` | 身份恢复案例设计灵感 |
| `aac7fc0f42a782664bc07f43aa4c0dfdcab925ff9c351ba059801439ea3f9ebb` | dev | 11 | 12 | `recover_username` | 身份恢复案例设计灵感 |
| `5b59bf1731981909bc78eba5179eb7db4b5372dc2fae0ad0ab4581114fd0e585` | train | 17 | 18 | `manage_pay_bill` | 续费案例设计灵感 |
| `7a5faf572a7cbf3509e1fa8cd8c2027b9c1fe2338eacd4f45b38fc9e99242912` | dev | 20 | 21 | `manage_pay_bill` | 续费案例设计灵感 |

这些 ID 不保存为 raw action target、不成为 `parent_sample_ids`，也不能替合成样本提供身份核验事件。挑战样本中没有一条已建立 `challenge_id → source action turn` 的来源映射，所以当前 raw action reference 集合为空；这表示“没有可确认的挑战来源引用”，不是源 benchmark 没有 action 行。

## 与其他记录分离

- **`raw_action_event`：** 观测固定 benchmark 的下一条 action 记录，匹配 `targets[2]`；衡量轨迹复现。
- **`script_step_reproduction`：** 复现固定版本 guideline 在当前脚本分支要求的步骤。
- **`challenge_policy_decision`：** 评价明确命名的本项目合成规则轨。事实来源可以是合成输入；政策判断必须保持待审。
- **`approved_menu_recommendation`：** 从审核通过的菜单/状态合同中选当前客服建议；当前动作状态边仍未通过业务审核。

四种记录不得合成一列通用 `gold_action_label`。所有 reference 在人工审核和 family 切分完成前维持待审，训练、开发评估和留出评估资格均为 false。
