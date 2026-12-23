# 动作状态边候选清单

**版本：** ABCD revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`  
**用途：** 把固定任务指引中明确的条件、字段准备、动作引用和结束话术整理成待审核候选边，供后续实现/复核。  
**状态：** `source-backed candidate`；没有业务专家审批，也不是可直接执行的状态机。  
**边界：** 表中仅记录指引明确写出的关系。所有路径相对固定版 `data/guidelines.json`；`actions[i]` 为 JSON 数组的零基索引。

10 条候选关系现逐项进入[动作状态边审核登记表](action-state-edge-review-register.json)，记录关系类型、候选动作的菜单范围、来源摘要、顺序主张、待核问题及审核字段。登记状态全部为 `pending_business_review`，`executable` 均为 `false`；源文本证据没有被提升成业务批准或运行时策略。

## 候选关系

| Intent | 源路径 | 指引中的条件/上下文 | 候选状态关系 | 目标是否在直接菜单 | 待审核问题 |
| --- | --- | --- | --- | --- | --- |
| `refund_status` | `Product Defect.subflows.Refund Status.actions[3].subtext[0]` | 客户不接受退款状态 | `condition(status_rejected) → notify-team(company_team=manager)` | 是 | 经理升级后是否结束当前流程、是否允许继续其他操作，来源未说明。 |
| `refund_status` | `Product Defect.subflows.Refund Status.actions[3].subtext[1]` | 客户不接受支付方式 | `condition(payment_method_rejected) → update-order(change_option=change method)` | 否；KB-only nested action | 指引把它写在 Notify Internal Team 的子文本下，但没有要求先执行 `notify-team`；不能据数组/父节点推导该先后顺序。 |
| `manage_pay_bill` | `Subscription Inquiry.subflows.Manage Pay Bill.actions[2].subtext[0..2]` | 客户不知道要支付的金额 | `condition(amount_unknown) → subscription-status → normalize(amount=0 ? 99 : amount) → enter-details(amount)` | `subscription-status` 仅在嵌套说明中引用；`enter-details` 是直接菜单 | 此处的随机到期额是数据集任务设定。还需确认工具结果、值来源和后续支付动作是否要分成不同状态。 |
| `manage_extension` | `Subscription Inquiry.subflows.Manage Extension.actions[2..4]` | 会员等级与逾期天数决定是否可延期 | `eligible → update-account(extend subscription)`；`ineligible/escalate → enter-details(phone) → notify-team(manager)` | `notify-team` 是跨菜单/KB 引用；其余动作在直接菜单 | 来源明确了两个分支和动作顺序，但没有说明 manager 通知是否必需成功、失败如何回退。 |
| `promo_code_invalid` | `Purchase Dispute.subflows.Promo Code Invalid.actions[2].subtext[3]` | Oracle 判断为真实错误（Yes） | `oracle=yes → skip membership check → promo-code` | 是 | 这是“跳过中间步骤”的明确分支；需在状态机中记录 Oracle 结果从何处产生、何时失效。 |
| `promo_code_invalid` | `Purchase Dispute.subflows.Promo Code Invalid.actions[3]` | Oracle 判断客户有误（No） | `oracle=no → membership-level check`; `gold/silver/bronze → promo-code`; `guest → explain/no remedy` | `membership` 与 `promo-code` 都在直接菜单 | `explain/no remedy` 是沟通分支，不自动等同 `end_conversation` 标签。 |
| `status_credit_missing` | `Manage Account.subflows.Status Credit Missing.actions[2..4]` | Oracle 判断缺失记录是否准确 | `oracle=yes → promo-code`; `oracle=no → explain/account-interface guidance` | `promo-code` 在直接菜单；No 分支是 communication object | No 分支说明里提到让客户登出再登录，但没有引用 `Log Out/In` 动作按钮；不能仅按词面转成动作节点。 |
| `reset_2fa` | `Account Access.subflows.Reset Two-Factor Auth.actions[1..2]` | 客户没有邮箱时，改收 PIN 或安全问题答案；提交值后继续 | `credential_available → enter-details → send-link` | 是 | 分支描述了信息获取与动作先后；没有给出外部邮件发送结果、重发限制或终止/失败状态。 |
| `recover_username` | `Account Access.subflows.Recover Username.actions[2].subtext[2]` | 当前恢复用户名任务作为 `Validate Purchase` 或外部流程的一部分 | `caller_context(validate-purchase/external) → recover-username behavior` | 引用目标 `validate-purchase` 不在本 intent 的直接菜单/KB | 这是跨流程上下文引用，不是证据证明 `validate-purchase` 在 recover-username 的动作之后/之前，也不是无条件可推荐动作。 |
| `status_credit_missing` | `Manage Account.subflows.Status Credit Missing.instructions[1]` | 如果方案无效 | `no_resolution → apologize_and_close_conversation` | 没有显式 action button | 这是指引中的收尾话术。原始 turn target 没有 `end_conversation`；CDS 终止样本由转换器派生，不能把这句话误读成观测到的独立 action target。 |

来源可直接核对：[Refund Status](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L23-L30)、[Recover Username / Reset Two-Factor Auth](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L156-L180)、[Status Credit Missing](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L260-L268)、[Promo Code Invalid](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L349-L358)、[Manage Pay Bill / Manage Extension](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L477-L495)。

## 如何读这份清单

- `condition → action` 是从自然语言明确分支转写出的候选关系；它能说明来源写了该条件和动作，不能证明实际系统状态或数据中的 action event 一定按该关系执行。
- `action A → action B` 只在原文明确使用“then/once/skip”等顺序表达且对象是跨 action 步骤时才列出。落在一个 action 内部的取值顺序保留为字段步骤，不直接变成跨动作依赖。
- 嵌套 KB 操作、跨菜单引用、沟通话术和系统动作分别标注。引用文本不自动进入当前 intent 的无条件候选集合。
- 未列出的 55 个 intent 不代表没有条件或终止线索；这是一组高价值种子样本，完整扫描索引仍在 [`action-state-review-matrix.json`](action-state-review-matrix.json)。
- 后续人工裁决应为每条候选写入：`approved_by`、适用政策版本、运行前置状态、成功/失败结果、重试/idempotency、终止/接管去向。审核登记表保留这些字段；未完成前不进入推荐逻辑或策略合规评分。

集合外目标样本的 dev 复核见 [`action-event-scope-triage.md`](action-event-scope-triage.md)；完整动作菜单和事件范围统计见 [`intent-action-contract-audit.json`](intent-action-contract-audit.json)。
