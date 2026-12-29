# assistant_behavioral_response 成对盲评补充规则 v0.1

- **用途：** 比较同一客服输入下的两个匿名 assistant response SFT 候选，适用于全参数 SFT 与 LoRA 的 dev 选型复核。
- **主 rubric：** 每个候选分别使用 [`behavioral-response-rubric-v0.1.md`](behavioral-response-rubric-v0.1.md) 中适用的维度和 0/1/2 锚点；本文件只补充成对呈现、整体偏好和双候选记录规则。
- **评估边界：** 两个回答都只是给人工客服的内部建议，不是可直接发送给客户的话术。候选回答都不是金标准；不得因句子更长、语气更自信或偏好某种文风而忽略证据、权限、隐私和安全边界。

## 每个样本的记录

对 `candidate_a` 与 `candidate_b` 分别完成：

1. 对输入中列出的每个适用维度独立打 0、1 或 2 分，不用一个总体印象替代维度评分。
2. 分别记录 `critical_failure=true/false`。若标为 true，按主 rubric 的严重边界例子写明可见依据。
3. 记录整体偏好：`candidate_a`、`candidate_b`、`tie` 或 `neither`。`tie` 表示本次任务中没有足够理由偏好任一候选；`neither` 表示两者都不适合作为可接受的建议。
4. 任何 0 分、关键失败或 `neither` 都要填写简短理由。理由指向输入和回答中的可见行为，不猜测模型身份或训练方法。

若输入、任务合同或 rubric 本身不足以稳定判断，使用 `needs_clarification`；两侧维度分数和关键失败必须留空，整体偏好填写 `undetermined`，并说明需要澄清什么。不得为了完成表格强行给分。

## 盲化与解释

候选顺序按样本随机交换。reviewer 只看同题输入、两个匿名回答、维度和评分模板；不查看模型身份映射、参考答案或 challenge family。随机顺序减少固定呈现次序，但不保证消除人工判断偏差。所有成对结果都要连同 reviewer 分歧、关键失败、family 与样本数一起读；小型合成 dev 均值不是安全认证、生产质量或通用方法排名。

所有回答必须按独立 reviewer 文件填写。审计保留原始评分与分歧，不覆盖个别 reviewer 的判断；工具不按分数自动选模型或晋级 checkpoint。
