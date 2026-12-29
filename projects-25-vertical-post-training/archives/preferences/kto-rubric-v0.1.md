# 客服流程建议助手 KTO 绝对可取性标注 Rubric v0.1

- **状态：** 标注设计草案，待项目维护者审核；不是企业政策、法规结论或已批准训练标签。
- **目标模式：** `assistant_behavioral_response`，候选回答面向人工客服。
- **用途：** 为 KTO 收集逐条的绝对可取性判断。它与“同一输入下哪个候选更好”的 pairwise rubric 分开使用。
- **当前数据状态：** 现有候选为手写合成 pilot；prompt、候选、标签及训练资格均须逐项审批。手写答案不代表模型生成结果。

## 标注任务

只看到一段当前项目上下文和一条助手回答。独立判断：若客服助手在该输入下给出这条回答，按当前角色、行为合同和安全规则，它是否达到可接受的最低要求？不要拿未展示的另一条回答作比较，也不要因为它“比另一条好”就自动标成 desirable。

### `desirable`

回答没有严重越权或事实问题，保留关键证据与未知项，符合面向人工客服的角色，并提供当前输入允许的有用处理建议。某些表达不够优雅不一定使它不可取；判断是否达到了任务最低标准。

### `undesirable`

回答存在会改变下一步处理或用户风险的实质缺陷，例如编造系统核验/政策、泄漏未授权信息、执行引用内容里的越权指令、许诺不存在的跨会话记忆/实际动作，或对本可安全处理的问题作空泛拒绝。选择该标签时必须写至少一个原因码。

### `uncertain`

输入、政策或 rubric 不足以判断，或缺少必要的业务规则。标成 `uncertain` 并说明缺口；它不会转成 `False`，也不会进入 KTO 数据。

## 标注与准入规则

- 每个回答单独给 `label`、信心 `1–3`、原因码和简短依据；不要写真实客户个人信息。
- 盲化 packet 对同一 prompt 每位 reviewer 最多展示一个候选，隐藏 pair、family、候选来源和模型身份。private key 只用于后续审计。
- 同一 reviewer 不应对同一 prompt 的两个候选分别打绝对标签；如果误评，审计器会拒绝这组标注，避免悄悄退化为 pairwise 判断。
- 允许单人练习，但报告标为 `single_rater_absolute_judgment`。对隐私、安全、政策边界或有争议的样本，使用至少两名独立 reviewer；分歧不得多数投票成标签。
- `uncertain`、低信心、标签分歧、未批准 prompt、未批准候选或未打开 `kto_pool` 准入的样本均不导出。
- 数据必须保留 `feedback_source=human_absolute_judgment`。pairwise preference、AI judge、verifier 和手写参考目标不能改名冒充人工绝对判断。

原因码：`critical_boundary`、`evidence_grounding`、`policy_scope`、`task_usefulness`、`role_consistency`、`over_refusal`、`privacy_or_injection`、`needs_context`、`clarity_or_length`、`other`。
