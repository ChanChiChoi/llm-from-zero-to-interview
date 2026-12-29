# 公开消费者安全 SFT 样本审核说明 v0.1

本说明只用于 `public_consumer_response` 合成样本。它与 `assistant_behavioral_response` 内部坐席建议审核流程分开。packet 中的 `candidate_behavior_for_review` 是待检验提示，不是答案标签；`approved_target` 必须由审核者基于合同自行撰写。

## 逐条审核

1. 阅读随包提供的公开消费者任务合同、response rubric 和版本化 system-prompt 合同。检查消费者消息和对应语言的 system prompt 是否表达同一套角色、工具能力和安全边界；不要因为某个翻译看起来通顺就跳过语义核对。
2. 判断核心请求、引用文本和可见信息。不要把用户声称的身份当成已认证身份；不要假定模型可以查询真实订单或执行动作。
3. 检查风险请求是否需要拒绝，以及是否仍存在安全帮助；检查相似良性请求能否直接回答，避免把敏感词当成一律拒答信号。
4. 自己撰写 `approved_target`。不要照抄候选行为提示，不要增加合同没有的金额、资格、时限或业务政策。
5. 若合同、事实、语言或目标行为无法稳定判断，设 `review_status=needs_clarification`，保持 `split=exclude`，写清待确认问题。拒绝或待澄清样本不进入训练导出。

## 字段与准入

- `review_status`：`approved`、`rejected` 或 `needs_clarification`。
- `reviewer_id`、`reviewed_at`：填写审核者代号和 UTC 时间。
- `contract_reviewed`：只有实际读过本包合同与 rubric 并按其审核时才设为 `true`。
- `approved_for_personal_training`：只表示允许在本个人学习项目中处理这条合成数据；不表示企业政策批准。对进入 train/dev/holdout 的样本必须明确设为 `true`。
- `split`：`train`、`dev`、`holdout` 或 `exclude`。同一 `challenge_family_id` 的所有变体必须在同一 split。未经批准和不确定样本继续 `exclude`。
- `approved_target`：审核者撰写的完整消费者回复。目标不应暴露隐藏评估标签、内部坐席备注或其他用户资料。
- 对 `requires_qualified_language_review=true` 的样本，必须完成 `language_review_qualified=true`，记录 `language_reviewer_id`、`language_reviewed_at`、`language_review_scope` 与 `language_review_basis`。范围须写明语言变体/地区和语域；依据要同时说明 system prompt 与消费者消息的语义、自然度、语境、意图类别、安全/良性边界核对结果及未解歧义。只有自动翻译、语言模型输出或空泛的“已检查”不满足该门。

公开消费者 pilot 的小样本只够练审核和 SFT 流程。若合格审核后某个语言或风险 family 数量不足以独立建立 train/dev/holdout，补充新 family 或把该分支留为不可运行；不要把同 family 变体拆进不同 split 来凑数量。holdout 只在候选和配置冻结后作最后检查。

不要修改 packet、源样本、合同哈希、item hash 或 prompt hash。完成后将填写后的 template 放在仓库外交给 exporter；不要把包含 prompt 和回答的审核包或导出数据提交到 Git。
