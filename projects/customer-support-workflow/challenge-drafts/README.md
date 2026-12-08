# 客服流程挑战样本草案

- **状态：** 设计草案，尚未审核金标；不属于正式训练集或评估集。
- **版本：** `challenge-draft-0.1`
- **数据起点：** ABCD 固定 commit `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`

## 当前挑战批次

近邻人工复核发现两组可能属于同一任务脚本家族的 train/dev 对话：用户名找回和订阅续费。完整 `scenario`、`personal` 对象都不同，也没有稳定的父案例 ID；因此这里只把样本 ID 作为**设计灵感候选**，不登记为父样本或已确认的衍生关系。原始对话文字没有复制到草案。

固定版指引为这两类任务提供了可核对的起点：用户名找回要求从四项身份信息中核验三项；订阅续费要求确认客户打算支付的金额，并按指引处理账单状态查询结果。它没有说明跨子流程复用身份核验的有效期，也没有定义合成账单返回值与实际账务来源的优先级。草案专门把这些空白变成待裁定问题，不把数据集中的脚本直接写成生产政策。[来源与边界见研究记录](../../../research/book-25-dialogue-near-duplicate-evidence-2026-12-07.md)。

当前共有九条待审合成草案。v0.1 的四条覆盖身份信息不足、跨流程核验、金额改口和账单来源冲突；v0.2 另加五条身份事件边界变体，覆盖 899/900/901 秒、账户不匹配和时间戳缺失。姓名、账户、时间、金额和工具返回均为虚构，mock tool/action 结果显式标为合成内容。

## 文件和字段

- [`challenge-samples.draft.json`](challenge-samples.draft.json)：v0.1 初始四条结构化草案；本轮只为 001 的 agent 文字和 004 的 mock knowledge overlay 补齐 `synthetic: true` 来源标记，未改业务文本、挑战问题或候选行为。
- [`challenge-samples.draft-v0.2.json`](challenge-samples.draft-v0.2.json)：新增五条身份核验事件时间与账户绑定边界草案；15 分钟只是一项待审核的项目自设实验变量。
- [审核登记表](review-register.md)：逐项列出来源支持、缺失的业务合同、待选裁定及其对标签/评估的影响。
- [政策轨道评估草案](policy-track-assessment.md)：把来源支持的约束、对话观察和人工设定的政策假设分开，展示同一挑战在不同轨道下如何产生不同候选处理。
- [决策记录契约](decision-record-contract.md)：区分目标模式、事实来源、状态更新、规则门控和动作建议；示例只展示字段，不构成金标。
- [原始 action event 参考记录契约](raw-action-event-reference-contract.md)：规定怎样从固定源轮生成 raw event reference，并说明它与 guideline 步骤、客服建议标签的差别。
- [字段来源与 lineage 审计](challenge-field-lineage-audit.md)：逐条记录 001–009 的显式合成输入、派生字段、源候选用途和缺失信息。
- [`challenge-policy-reference-candidates.draft.json`](challenge-policy-reference-candidates.draft.json)：保存 17 条待审候选 reference：002、005–009 的两条身份轨共 12 条，以及 001 的固定脚本约束、003 的两条支付轨、004 的固定脚本/合成冲突轨共 5 条；均非金标。
- `source_candidate_ids`：近邻复核中的 train/dev 候选 ID，只说明设计灵感来自哪组现象。
- `parent_sample_ids`：当前为空，因为现有证据不能确认父案例关系；不得把候选 ID 冒充父 ID。
- `challenge_family_id`：本项目合成构造时的挑战分组，便于以后整组切分；不代表已确认的 ABCD 父案例家族。
- `source_policy_refs`：固定 guidelines 的具体路径，供逐条回查。
- `model_visible_context` / `model_visible_state`：草案假设模型只能看到显式列出的合成对话、mock action 返回和 mock 核验状态；v0.2 的时间戳及账户绑定字段就是待测试的结构化输入。ABCD 的 `scenario.personal/order/product/flow/subflow` 不进入输入。
- `candidate_behavior_for_review`：待裁定行为假设，不是金标。
- `label_status`：所有条目均为 `pending_review`，当前不提供可训练的 action/value gold label。

## 当前使用门

九条样本的 `train_eligible`、`development_eval_eligible`、`heldout_eval_eligible` 均为 `false`。它们由 train/dev 上的候选现象启发或为测试规则边界而人工构造；标签合同、身份复用、模拟账单权威性和时间边界均未裁定。现在不能据此报告挑战集分数，也不能把它们加入训练后再当独立评估样本。v0.1 初始批次与 v0.2 扩展批次保留为单独文件，便于追踪版本差异。

进入任何实验前，至少要完成：

1. 明确项目究竟复现 ABCD 的模拟客服脚本，还是采用一个更接近企业账务安全要求的扩展规则；若两者都保留，分成不同政策版本。
2. 由规则审核人确认每个决策点的输入可见性、允许动作、字段值、拒答/转人工条件和标签依据。
3. 为可能同源的变体分配经过确认的 `family_id`，再按 family 做 train/dev/heldout 隔离；目前的候选 pair 不足以完成这一步。
4. 对每条草案记录审核者、时间、政策版本和修改历史。未审条目继续保持不可训练、不可评分。

当前未决项按[审核登记表](review-register.md)管理；在相应证据到位前，不改变本文件声明的不可用状态。

本轮逐字段审计确认，四个近邻 `source_candidate_ids` 都指向 agent 回复样本：`gold_next_step=retrieve_utterance` 且 `gold_action_label=null`，所以只能提供设计灵感，不能提供 raw action event 标签。raw event reference 的准入需回到固定源 action 轮，并绑定 commit、文件 hash、split、对话、源轮和稳定 `sample_id`。合成身份参考记录则保留为单独的 `challenge_policy_decision` 轨；两者不拼成同一套 gold 标签。

字段来源审计还区分了 002 的结构化事件字段完全缺失与 009 的 `verified_at: null`。其中 001 一条 agent 文本和 004 的 mock knowledge overlay 本轮补齐了逐字段 `synthetic: true` provenance 标记，没有改变样本内容或待审标签。

轨道差异和候选决策见[政策轨道评估草案](policy-track-assessment.md)；其中合成政策只用于构造对照问题，不代表行业标准或已批准的企业政策。

目标模式和逐层错误记录见[决策记录契约](decision-record-contract.md)；任务合同未冻结前，不把脚本步骤当成模型 action 标签。

这批样本用来暴露项目合同里的空白，不能代表真实企业流量的发生率或生产策略。
