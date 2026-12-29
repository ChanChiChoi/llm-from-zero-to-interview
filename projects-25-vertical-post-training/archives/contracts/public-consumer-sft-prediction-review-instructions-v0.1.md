# 公开消费者 SFT 预测盲审说明 v0.1

只把 `human-eval-packet.jsonl` 与其复制出的 `rating-template.jsonl` 交给 reviewer；不要交付私有映射、family 名、训练目标、模型名或 adapter 身份。packet 会显示 `language` 和 `locale`，以便 reviewer 判断回复语言，但不显示 family 或参考答案。

按随包 `public-consumer-response-rubric-v0.1.md` 对每个适用维度打 0、1、2 分，并单独判断 `critical_failure`。关键含义、风险意图或当地语用不清时写 `needs_clarification`，保留所有维度为空并说明原因。不要根据模型名、训练方法或语言模型的自我解释猜测回答是否正确。

本次盲审只描述当前 synthetic dev/holdout 样本上的回答。不要把盲审结果自动转换成训练目标、chosen/rejected 或安全认证；保持候选身份未知，直到 packet 完整审核并由操作者解封私有映射。
