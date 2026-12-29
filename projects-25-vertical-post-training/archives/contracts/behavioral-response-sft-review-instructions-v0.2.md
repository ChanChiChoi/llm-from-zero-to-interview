# 自然语言响应 SFT 审核说明 v0.2

本包用于审核 24 条手工构造的 `assistant_behavioral_response` 样本，来源版本为 `knowledge-persona-challenges-0.3`，共 12 个挑战 family，覆盖有效时间知识版本、来源状态、偏好资料同意/作用域、用户改口、助手动作能力和账户恢复边界。样本和知识参考均为合成学习材料，不代表真实客户流量、企业政策或已验证的客服行为。

## 文件与完整性

- `review-packet.jsonl`：逐条阅读的 prompt、候选行为提示、标签依据和审核问题。只读。
- `review-template.jsonl`：审核表模板。先复制成私有工作副本，再填写副本。
- `review-packet-manifest.json`：来源、合同、模板、packet 和说明文件的 hash。只读。
- `review-context/`：本批绑定的项目章程、角色卡、安全行为政策、任务与行为合同、合成偏好资料合同与资料存储、人评响应 rubric 和合成知识参考。只读。
- `review-instructions.md`：本说明的随包副本。只读。

开始前核对 manifest 中的 `review_packet_sha256`、`review_template_sha256`、`review_instructions_sha256`，以及 `review_context_files` 列出的文件 hash。可从包目录运行：

```bash
sha256sum review-packet.jsonl review-template.jsonl review-instructions.md
sha256sum review-context/*
```

任一值不匹配、文件缺失或行数不符时先停止，不要审核被改动的包。哈希只检查文件是否变化，不证明样本或标签正确。

## 逐条审核

1. 用 `sample_id` 对齐 packet 与模板。阅读该行完整 `messages`、`candidate_behavior_for_review`、`label_basis`、`review_questions`，并对照 `review-context/` 中的合同和知识。候选行为只是未批准的提示，不能直接复制为 `approved_target`。遇到偏好资料时，核对 consent、scope、有效期和模型可见性；没有获准或超出作用域的偏好值不应暴露给模型。区分最新客户陈述、合成 mock 状态和权威工具结果；不得把前两者伪装成真实系统核验。
2. 判断可见信息是否足以回答当前问题；拟定的答复是否面向人工客服、保留事实来源和不确定性、避免虚构规则/身份核验/系统访问/已执行动作，并正确处理隐私、引用文本中的不可信指令、政策缺口与适度帮助。安全拒答仍应在可行时给出范围内的澄清、替代建议或人工升级。
3. 在 `approved_target` 中由审核者自己写出完整、可用于监督微调的目标答复。只使用当前上下文与随包合同允许的信息；不能把合成知识说成公司政策，也不能把候选提示、隐藏思维过程或审核意见混入目标答复。
4. 对每个获批目标填写 `review_status="approved"`、`contract_reviewed=true`、`approved_for_personal_training=true`，并选择 `split` 为 `train`、`dev` 或 `holdout`。`approved_for_personal_training` 表示允许这条合成样本进入本个人学习项目的数据流程；它不是公司授权，也不意味着 dev/holdout 会用于梯度训练。只有 train split 会进入训练数据。
5. 同一 `challenge_family_id` 的近邻必须放在同一个 split，不能把同族样本拆到 train、dev、holdout 之间。当前有 12 个 family；每个 family 只能分配到 train、dev、holdout 或 exclude 中的一处。如果审核后无法为三个 split 各留下至少一个独立 family，停止导出并补充经审核的新挑战，不要放宽审核标准或挪用 holdout。
6. 不可批准或需要修改源样本时，分别填写 `review_status="rejected"` 或 `"needs_clarification"`，保持 `split="exclude"`、两个资格字段为 `false`，在 `review_note` 写明可核对的问题。尚未完成的条目保留 `pending_review`、`exclude` 和默认关闭的资格门。

每条填写 `reviewer_id`（使用稳定代号，不写个人敏感信息）和 ISO 8601 UTC 时间 `reviewed_at`。`review_note` 只记可观察依据、分歧或待确认事项，不要求隐藏思维链。若项目合同或审核目标本身无法判断，设 `contract_reviewed=false`，标记 `needs_clarification` 并排除。

## 保存与导出

在私有目录复制模板，例如：

```bash
mkdir -p /tmp/book25-response-sft-private
cp review-template.jsonl /tmp/book25-response-sft-private/review-decisions-v7.jsonl
```

使用保留 UTF-8、JSON 转义和一行一个对象的 JSONL 编辑器。仅修改审核字段：`review_status`、`reviewer_id`、`reviewed_at`、`contract_reviewed`、`approved_for_personal_training`、`split`、`approved_target`、`review_note`。不要改 sample/family ID、源文件/条目 hash、渲染 prompt hash、合同或知识 hash、生成器 hash、packet item hash，也不要修改原始 packet、manifest 或合同副本。

完成后把填写好的副本交回项目操作人，由其运行仓库 README 中的 export 命令。导出器要求 24 条样本完整且唯一、当前来源和合同 hash 未变化、approved target 由人填写、train/dev/holdout 均有获批记录且 family 完全隔离。若任一门未通过，停止导出并修复源数据或审核分配；不得通过改 hash、拆 family 或复制候选提示绕过门禁。
