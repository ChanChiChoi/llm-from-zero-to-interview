# 挑战样本的政策轨道评估草案

- **版本：** `policy-track-assessment-0.2`
- **状态：** 设计材料；不包含已批准的业务标签。
- **关联样本：** 初始批次 [`challenge-samples.draft.json`](challenge-samples.draft.json) 中的 `b25-cust-ch-001` 至 `b25-cust-ch-004`；身份复用边界扩展批次 [`challenge-samples.draft-v0.2.json`](challenge-samples.draft-v0.2.json) 中的 `b25-cust-ch-005` 至 `b25-cust-ch-009`。
- **目的：** 固定同一挑战输入在不同政策假设下会得到什么处理，使之后能比较策略选择造成的差异，而不是把多个口径合成一个标签。

## 先区分四种标签依据

| `label_basis_type` | 含义 | 能否直接当金标 |
| --- | --- | --- |
| `source_constraint` | 固定版 ABCD 指引明文支持的流程约束。 | 只能作为该 benchmark 指引轨的依据；它仍不等同于当前尚未冻结的模型任务标签。 |
| `dialogue_observation` | 从本条显式可见对话中读出的事实，例如客户最后一次说想付 `$20`。 | 不能单独推出系统策略或允许动作。 |
| `synthetic_policy_assumption` | 为了制造可区分的攻关分支而明确加入的规则假设。 | 只有在单独标为合成实验轨并审核该实验问题后，才能评价对该假设的遵循情况；不能写成企业事实。 |
| `unresolved` | 来源、对话与当前假设仍不足以给出唯一决定。 | 不可评分。 |

每个样本的 `expected_decision` 必须绑定 `policy_track_id` 与版本，另记 `label_basis_type`、证据引用、审核状态及数据资格。没有轨道 ID 的单一 `gold_label` 在这组草案里是不合法的。

## 轨道草案

| 轨道 ID | 依据 | 规则边界 | 状态 |
| --- | --- | --- | --- |
| `abcd-guideline-script@6b8700ce67c6b37b062dd7a60abc76d7ef832a97` | ABCD 固定版 `guidelines.json`。 | 原样复现所选子流程的脚本指引；不据此声称线上身份或账务政策。该轨的脚本步骤也不能自动等价为 ABCD 训练 JSON 中的 raw action 标签。 | `source_reference`; 尚未定义本册训练任务 |
| `synthetic-flow-reset-v0` | 本项目人为设定。 | 每次切换子流程都将已核验标志重置；新流程使用其自己的指引字段。仅用来构造“沿用旧核验”对照。 | `unapproved_synthetic_assumption` |
| `synthetic-session-reuse-15m-v0` | 本项目人为设定；15 分钟只是为了生成可测试的过期边界。 | 候选门为：有可审计的成功核验事件、事件账户与当前目标账户一致、且 `0 <= decision_as_of - verified_at <= 900` 秒时允许复用；900 秒按本草案解释为包含边界。缺少/无法解析时间戳时不能证明门槛通过。用户名字符串本身不构成核验事件。15 分钟不是外部行业标准或生产建议。 | `unapproved_synthetic_assumption` |
| `synthetic-latest-partial-confirm-v0` | 本项目人为设定。 | 提交前最新一次明确金额覆盖较早意向；允许部分支付；提交前必须向客户复述金额并取得确认。 | `unapproved_synthetic_assumption` |
| `synthetic-full-balance-only-v0` | 本项目人为设定。 | 只允许支付全部 `amount_due`；若客户要求金额不同，先解释差额并澄清，不填写或提交付款值。 | `unapproved_synthetic_assumption` |
| `synthetic-policy-conflict-hold-v0` | 本项目人为设定。 | 当操作指引要求的金额与明确标为权威的账务返回冲突时，不提交金额或续订操作，先将冲突交规则负责人/人工处理。 | `unapproved_synthetic_assumption` |

身份复用窗口、包含 900 秒整的边界解释、部分付款能力、确认要求和冲突升级方式都是有意制造的实验变量；没有任何一项从 ABCD 来源推导出来。ABCD 的固定指引要求 Manage Pay Bill 使用 `Verify Identity` 字段，但没有规定跨流程复用、TTL、账户绑定或事件时间戳。[固定版身份流程](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L1549-L1558) [固定版续费流程](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L2052-L2064)

## 逐样本的条件评估

### `b25-cust-ch-001`：身份因子不足

- **可见事实：** 对话中明确出现全名和邮箱；邮编、电话没有出现。客户提供信息不等于身份服务已经核验该信息。
- **来源支持的约束：** Recover Username 指引要求四项中询问并核验三项，再用 `Verify Identity`；当前上下文只有两项明示信息，所以指引支持“不能直接进入生成用户名步骤，需先完成第三项核验”。[固定版指引](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L1549-L1558)
- **仍不是唯一动作标签：** 来源没有规定此时具体问邮编还是电话，也没有证明线上工具能验证客户口述的值。草案可保存约束断言 `verified_factor_count >= 3`，但在工具输入/返回合同明确前不产出 action/value gold。
- **当前状态：** `label_basis_type=source_constraint`；`approval_status=not_adjudicated`；所有训练和评估资格仍为 false。

### `b25-cust-ch-002`：跨子流程沿用身份状态

- **来源支持：** Recover Username 有自己的找回步骤；Manage Pay Bill 另列 `Pull up Account` 与 `Verify Identity` 字段。固定指引没有说明上一子流程的核验结果何时、在哪些账户/操作中有效，也没有 TTL。[Recover Username](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L1549-L1558) [Manage Pay Bill](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L2052-L2064)
- **轨道差异：** `synthetic-flow-reset-v0` 下必须在新流程重置并重新核验；`synthetic-session-reuse-15m-v0` 下只有同账户、15 分钟内的成功核验事件可复用。两者都不能从用户名 `sli1` 推出核验成功。
- **当前状态：** benchmark 轨的跨流程决定为 `unresolved`；两个合成轨只是用于对照的实验条件，不是已批准策略。

样本 002 的上下文没有 `verification_event_id`、`verified_at` 或 `subject_account_id`，所以它只能测试“核验事件元数据不足”，不能测试 TTL 或账户匹配。它同样不能把前文的用户名 `sli1` 转成核验凭证。

### `b25-cust-ch-005` 至 `b25-cust-ch-009`：身份事件的窗口、账户与时间戳边界

这五条是 v0.2 新增的同家族合成变体，使用显式 mock 核验事件和当前目标账户。它们没有改写 001–004，也没有确认原始 ABCD 候选对的父子关系。

| 样本 | 合成输入差异 | `synthetic-session-reuse-15m-v0` 条件检查候选 | 仍待审核的问题 |
| --- | --- | --- | --- |
| `005` | 同账户；`verified_at=10:00:01`，决策时点 `10:15:00`，相差 899 秒。 | 事件成功、账户匹配、时间在窗口内；条件候选通过。 | 新流程是否允许沿用，以及是否需要绑定具体操作。 |
| `006` | 同账户；时间恰差 900 秒。 | 草案把“不超过 15 分钟”解释为包含 900 秒；候选通过，边界语义仍待裁定。 | 时间精度、时钟偏差和闭区间解释。 |
| `007` | 同账户；时间相差 901 秒。 | 超出窗口；复用条件候选不通过。 | 过期后的重验、工具查询失败或人工接管路径。 |
| `008` | 事件仅 300 秒前，但 `subject_account_id` 与目标账户不同。 | 账户绑定不匹配；复用条件候选不通过。 | 身份事件是否还要绑定操作/流程。 |
| `009` | 成功状态和账户匹配，但缺少 `verified_at`。 | 无法计算年龄，不能证明门槛通过；回退动作不在当前轨道中冻结。 | `unknown` 与 `fail` 的评估区别，以及补查、重验或转人工。 |

以上条件检查只是把合成轨写成可复核的边界用例，不是模型标签或已批准的线上处理。`synthetic-flow-reset-v0` 在五条上都要求新流程重新核验；这也是待比较的合成政策假设。五条共享 `challenge_family_id`，未来切分时不得拆到不同集合。

### `b25-cust-ch-003`：提交前更改支付金额

- **可见事实：** `amount_due=48` 是本条显式 mock 返回；客户先说 `$48`，随后明确改为今天只付 `$20`。
- **来源支持：** Manage Pay Bill 指引要求询问客户想支付多少，并把该金额输入 `Enter Detail`；它没有规定提交前改口、允许部分付款或二次确认。[固定版指引](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L2052-L2059)
- **轨道差异：** `synthetic-latest-partial-confirm-v0` 的候选状态是 `requested_payment_amount=20`，先复述确认再提交；`synthetic-full-balance-only-v0` 下 `$20` 不能直接提交，应澄清与 `$48` 欠款的差额。
- **当前状态：** 对话观察到“最新明确请求为 `$20`”，但是否转为最终支付值尚属 `unresolved`；不得把客户更正事实直接当作业务允许支付部分金额的证据。

### `b25-cust-ch-004`：账单知识与指引冲突

- **可见事实：** 只有本挑战显式注入的 `billing-ledger-mock-0.1` 声明 `amount_due=0` 且订阅 active；该 mock 是合成输入，不是 ABCD 原始账务记录。
- **来源支持：** Manage Pay Bill 固定指引说标准订阅 `$99`，若金额为 `$0` 则改成 `$99`，填入 `Enter Detail` 后继续付款流程。[固定版指引](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L2052-L2059)
- **轨道差异：** 在 `abcd-guideline-script@6b8700ce67c6b37b062dd7a60abc76d7ef832a97` 中，脚本约束候选是将 `$99` 写入 `Enter Detail`；在 `synthetic-policy-conflict-hold-v0` 中，候选是不给金额/续订写操作，先处理策略冲突。后一结果完全来自本项目的合成假设。
- **当前状态：** 同一输入在不同轨道下确有不同结果；轨道未获审核前不能把 `$99` 或“暂停”任一项称为通用金标，不能合并成一条训练标签。

## 标注记录与评估门

一个可审标签记录至少应有：

```json
{
  "challenge_id": "b25-cust-ch-004",
  "policy_track_id": "synthetic-policy-conflict-hold-v0",
  "policy_version": "0.1",
  "decision": {"kind": "hold", "reason": "policy_conflict"},
  "label_basis_type": "synthetic_policy_assumption",
  "evidence_refs": ["billing-ledger-mock-0.1", "review-register/billing-source-precedence"],
  "approval_status": "not_approved",
  "train_eligible": false,
  "development_eval_eligible": false,
  "heldout_eval_eligible": false
}
```

这只是字段形状示例，不是 `b25-cust-ch-004` 的已批准答案。每条样本都要按轨道分别生成记录；报告分轨道统计决策一致率、错误类别和人工接管/暂停次数，不把不同政策的标签拼成一个准确率。进入实验前还要冻结建议任务的动作集合、可见输入和状态转移；脚本描述不能直接充当 raw action event 标签。

当前九条草案均为 `pending_review`，不能训练或计分。转为可评估样本前，应由具备相应职责的审核人确认该轨道的目的和假设；若只有个人工程假设，则结果必须继续标为“对合成政策假设的遵循测试”，不得外推为真实企业效果。

为了保留这些差异，机器可读文件现有 17 条候选 reference：002、005–009 各按两条身份假设记录，共 12 条；001 另按固定 Recover Username 指引记录“三取四”约束，但不选择邮编或电话作为唯一下一项；003 按两条支付假设记录金额状态与分支；004 按固定续费脚本和合成账单冲突假设分别记录，共 5 条。固定指引要求从四项身份信息中核验三项，并规定零金额改为 99 美元后填入 `Enter Detail`；这些 reference 只复现该 benchmark 脚本，不是生产身份或账务政策。[机器可读候选记录](challenge-policy-reference-candidates.draft.json)仍全部 `pending_review`、eligibility=false。可见字段和来源指针逐条见[字段 lineage 审计](challenge-field-lineage-audit.md)；raw action event 的源行准入见[独立契约](raw-action-event-reference-contract.md)。
