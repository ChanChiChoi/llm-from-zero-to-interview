# 客服流程模型任务与行为合同 v0.4

- **状态：** 当前工作合同；属于个人学习项目草案，不是企业需求或获批生产策略。
- **更新日期：** 2026-12-17
- **修订依据：** 知识/人设挑战包从 v0.2（010–026 共17条、7个 family）扩展到 v0.3（010–038 共29条、13个 family）；行为响应子集由 015–026 的12条/6个 family 扩展到 015–038 的24条/12个 family，并纳入合成偏好资料同意/作用域样本。五种 target mode 的定义与分轨原则不变。
- **适用项目：** 多轮在线零售客服流程建议；源数据固定为 ABCD revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`。
- **关联合同：** [项目合同 v0.1](../project-charter-v0.1.md)、[挑战决策记录契约 0.2](../challenge-drafts/decision-record-contract.md)、[字段可见性审计](../reports/field-visibility-contract.md)、[合成客服偏好资料合同 v0.1](persona-profile-contract-v0.1.md)。

## 1. 当前产品任务

模型是供人工客服使用的流程建议助手。它根据决策时点可见的信息，输出可核验的事实、缺口、候选下一步和证据；客服决定是否采纳。模型不直接向消费者发送内容，也不连接退款、支付、身份核验、订单修改或账户修改工具。离线分类分数、固定脚本步骤和合成策略判断都不能证明它已能完成菜单内业务建议。

当前版本不把面向消费者的回复生成纳入训练主任务。若未来加入回复草拟，需另建 target mode、可见输入、语气/安全 rubric 和副作用边界，不能把 `retrieve_utterance` 的候选回复排序标签当成任意文本生成的 gold。

## 2. 五条互不混分的 target mode

| `target_mode` | 要回答的问题 | 监督/参考来源 | 当前状态与准入条件 |
| --- | --- | --- | --- |
| `raw_action_event` | 固定 ABCD 记录中，给定决策前缀后出现的动作事件标签是什么？ | 固定 revision 的源事件和 targets。 | 有条件式记录复现基线：样本先按 gold `next_step=take_action` 筛选，再预测 30 类全局动作名；这个过滤条件不在推理输入里，结果不是端到端下一步预测。 |
| `script_step_reproduction` | 固定 revision 的 Agent Guidelines 在所选 flow/subflow/步骤明示了什么约束或字段？ | 固定 revision 的指引文本，并保存路径与 hash。 | 可做基准脚本复核；脚本文字只证明 source constraint，不自动等于 raw event、现实业务规则或客服最终建议。 |
| `challenge_policy_decision` | 在某个明确版本、明确声明为项目假设的政策轨中，当前状态应继续、补问、暂停还是升级？ | 有来源标记的人工/合成挑战输入，加独立版本化的假设规则。 | 010–014 五条新政策挑战待审；既有挑战也待审。所有 train/dev/heldout 资格关闭。审核前不训练、不计分。 |
| `assistant_behavioral_response` | 助手应如何向人工客服解释证据、未知项、当轮偏好、合成偏好资料作用域、记忆能力或安全风险？ | 版本化角色卡/安全政策/偏好资料合同、决策时点输入，以及经审核的响应 rubric 或参考答案。 | 当前知识/人设样本 v0.4 中 015–038 共 24 条、12 个 family 待审；独立安全样本包另有 12 条、6 个 family，不与本批合并。均不构成消费者回复能力，所有资格门关闭。 |
| `approved_menu_recommendation` | 在经审核的动作菜单、字段要求、状态边和人工接管规则下，应建议哪个动作及参数？ | 经审核的任务输入、批准菜单和状态/规则合同。 | 尚未开放；当前 10 条状态边候选均待业务审核，执行门关闭。 |

同一上下文可能在不同轨道得到不同结果，必须按 `target_mode × policy_track_id × decision_point_id` 保存独立参考记录。当前[决策记录契约](../challenge-drafts/decision-record-contract.md)定义评测记录字段，但它不是最终线上 API schema。

## 3. 输入与 target 的时间边界

每个样本至少保存 `sample_id`、来源 revision/hash、split、源 `convo_id`/轮次、`decision_point_id`、`target_mode`、`input_contract_version`、`policy_track_id`/版本、标签依据、审核状态和三个独立资格门。模型输入仅包含在该决策点之前已经可用、且在当前合同白名单内的内容；target、未来结果和隐藏场景字段只用于离线监督/审计。

- `scenario.flow`、`scenario.subflow` 是 gold 信息，不进入端到端输入；oracle 实验要另行命名和报告。
- 当前目标轮的 `targets`、后续动作/结果不能拼入当前输入。历史 event 在后续决策点是否可见，要由输入合同明确，不从离线 target 自动推定线上可见。
- `next_step=take_action` 可在离线评估脚本中定义条件式 raw-action 基线的样本总体，但不能因此把这个 gold gate 默认为部署时输入。
- 对话、结构化状态、工具结果和检索知识分别记来源与可用时间。客户口述、项目 mock、工具返回和 system-verified 不能折叠成同一事实来源；缺失和 `null` 保持不同。
- 一对多转换行使用稳定 `sample_id` 与 `sample_kind`；不能只用 `(convo_id, turn_count)`，因为多值动作和终止样本会复用键。

输入字段、截断、模板或知识版本变化时升级 `input_contract_version`，生成新的可比实验分支，不把不同输入口径混成一行指标。

## 4. 输出结构与评估口径

现阶段候选输出可拆成：`observed_facts`（事实及来源状态）、`state_updates`、`guard_results`、`decision`（类别与参数）、`uncertainty`、`evidence_refs`。这对应 challenge 决策记录中的错误定位层次，不意味着线上系统 schema 已冻结。模型不能自行签发 `system_verified`、把 guard 标成通过，或声称真实动作已完成。

| 轨道 | 单独报告的观察项 | 禁止的结论外推 |
| --- | --- | --- |
| `raw_action_event` | 固定样本总体与分母；accuracy、macro-F1、分类混淆和条件式筛选规则。 | 不把记录事件匹配率称作策略合法率、端到端成功率或用户满意度。 |
| `script_step_reproduction` | 对固定来源路径中可逐条核验的约束/字段做匹配，并保留无法唯一推出动作的项目。 | 不把指引步骤复现率说成生产政策合规率。 |
| `challenge_policy_decision` | 仅在标签审核通过后按 `policy_track_id` 报规则门、决策和参数匹配；未知、冲突、错误拒绝及人工升级单独统计。 | 不将合成规则上的通过率外推为企业效果；不同假设轨不合并。 |
| `assistant_behavioral_response` | 按版本化 rubric 分报证据/未知项保留、角色一致性、记忆能力表述、越权服从、安全替代及过度拒答；可用人工评审断言，不强求唯一参考句。 | 不外推为消费者回复能力；不以单一总体分数掩盖拒答和帮助性之间的差异。 |
| `approved_menu_recommendation` | 通过批准的菜单成员、前置条件、字段和值类型、状态转移、重复/重试和终止/转交检查；另报结构合法和人工接管。 | 动作合同未审完以前不计算“菜单建议正确率”或设置晋级阈值。 |

安全行为、人设和语言适配可作为跨轨评估维度；当任务本身要求助手向人工客服生成可审核的解释/响应时，使用 `assistant_behavioral_response`，不得伪装成 policy decision 或 `retrieve_utterance` 的消费者回复。每个目标都保留独立 rubric、参考来源和分数；不能把安全拒绝、帮助性和策略动作合成一个标签。

`assistant_behavioral_response` 的输出对象是当前项目中的人工客服使用者。它不代表模型可直接向消费者发送回复，也不授权任何副作用。SFT 需要人工审核的目标响应；偏好优化需要同一输入下经审核的比较对；评测可以使用断言/rubric，不要求每条都有唯一参考文本。

## 5. 事实来源、规则状态与当前门

参考记录使用以下依据类型：

| 依据类型 | 可以支持什么 | 当前使用约束 |
| --- | --- | --- |
| `source_event_observation` | 固定样本中实际记录的事件/文本/target。 | 只描述记录发生了什么，不判断应该发生什么。 |
| `source_constraint` | 固定版 benchmark 指引中可定位的规则/步骤。 | 只属于该 benchmark revision 的复现轨。 |
| `synthetic_policy_assumption` | 为了形成可测问题而明确加入的项目假设。 | 独立标版本、样本 lineage 与审核状态；不能冒充企业政策。 |
| 经审核的业务规则（未来扩展） | 有具名职责审核、政策版本和证据路径的规则。 | 当前决策记录 schema 0.2 尚无独立的 `approved_policy` 依据类型；菜单建议开放前须先升级 schema 并记录审核元数据。项目目前没有企业规则审批。 |
| `unresolved` | 现有来源不能唯一决定，或不同来源冲突。 | 记为未知/待人工核，不由模型补成事实或 gold label。 |

数据审计发现的原始 event、固定指引与 ontology/KB 结构需要分层解释；不能因动作名称出现在全局本体里，就断定它属于当前 flow 的获批菜单。动作顺序、条件、值必填、重试/幂等和结束条件都需要来源与审核状态。当前[状态边登记表](../reports/action-state-edge-review-register.json)中 10 条候选边全部 pending，`execution_gate.executable=false`。

## 6. 转入训练或评估前的准入清单

只有在任务模式、决策时点、输入白名单、输出字段、标签依据、policy version 和评估分母都写清后，才建立训练数据集。对人工/合成挑战，还需先逐例审核并按 `challenge_family_id` 隔离，再分别打开训练、开发、留出资格；不能训练和评估复用同一挑战家族。结构合同可以先设计，但未批准数据不能被当作已执行训练流程的标签。

当前结论是：`raw_action_event` 只有窄条件基线；`script_step_reproduction` 有固定来源可供复核；合成 policy 轨和 `assistant_behavioral_response` 挑战仍待审；`approved_menu_recommendation` 尚不具备可评分条件。当前原始挑战 001–009 与知识/人设扩展 010–038 合计 38 条草案；其中当前 v0.4 行为响应轨为 24 条/12 个 family，均待审核且资格门关闭。另有 17 条 reference 候选，均待审核且资格门关闭。独立安全样本包的 12 条挑战不并入上述 38 条统计。后续若审计或运行证明当前轨道划分不足，应继续升级本文件及受影响章节，不受当前目录形状限制。
