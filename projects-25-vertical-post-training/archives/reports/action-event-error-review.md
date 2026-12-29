# Raw action-event 分类错例复盘

**数据版本：** ABCD commit `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`  
**评估切分：** dev；只看决策前历史，test 未参与本轮模型拟合、计分或选择。  
**任务口径：** 已知当前样本是 customer-context 的 `take_action` 行，预测 30 个全局 ontology action label 之一。

该模型复现的是数据中记录的动作名。它没有判断动作是否属于当前指引菜单、是否满足前置条件、是否应该重试，也没有生成动作值。以下少量样本用于发现错因线索，不估算各原因的总体比例；稳定 ID 便于从仓库外的本地样本中复查，报告不保存原始对话文本。

## 聚合错分

角色标记 TF-IDF + LinearSVC 在 3,684 条 dev action 行上，accuracy 为 83.33%，macro-F1 为 0.8030。高频方向如下：

| 真实记录动作 | 模型预测 | 数量 | 复核时要分辨的问题 |
| --- | --- | ---: | --- |
| `verify-identity` | `pull-up-account` | 24 | 查询账户与验证身份都可能出现在账户处理阶段；还需看流程状态及身份前置。 |
| `search-pricing` | `select-faq` | 16 | 找到价格信息与选择 FAQ 答案是相邻但不同的操作。 |
| `try-again` | `log-out-in` | 13 | 已记录的排障步骤与后续重试动作不能合并为同一标签。 |
| `log-out-in` | `try-again` | 13 | 同一对动作反向混淆，说明只复述全局动作名称不足以表达状态。 |
| `validate-purchase` | `pull-up-account` | 10 | 订单/身份相关步骤容易共享上下文，需要明确各动作的触发条件。 |

## 四条样本轨迹

下表的历史动作只来自决策点之前的结构化记录；这里不展示用户或客服原文。

| 样本 ID 前缀 | intent（离线元数据） | 历史动作 | 真实记录 → 预测 | 复核线索 |
| --- | --- | --- | --- | --- |
| `de9dea22` | `bad_price_competitor` | `try-again → enter-details → validate-purchase` | `verify-identity → pull-up-account` | 账户查询和身份确认处在相近流程阶段；模型的标签错分不等于流程合同允许跳过身份确认。 |
| `02f19b8a` | `membership` | `search-faq → search-membership` | `search-pricing → select-faq` | 搜索类别与选中答案有不同操作含义；这一条不能确认菜单边界或策略顺序。 |
| `698050f2` | `slow_speed` | `log-out-in` | `try-again → log-out-in` | 已完成的一次排障动作之后，记录了不同的下一动作；不能把“出现过的上一步”当作下一步标签。 |
| `a5461ece` | `reset_2fa` | `verify-identity → make-password → verify-identity → make-password` | `update-account → enter-details` | 长历史含重复动作且目标跨出当前子流程直接菜单；仅凭该行无法判定它是数据事件、子流程切换还是标签问题。 |

## 对下一步的影响

这些错分同时包含相邻操作、流程状态、动作范围和重复事件等不同问题。不能把它们合并成“需要更大的模型”：先由来源矩阵和逐条人工审核厘清候选状态边，再判断哪些错分能由文本分类解决，哪些必须由状态校验、指引检索或人工接管处理。

四条样本来自单次 dev 复核，不是随机抽样，也没有业务负责人对标签或推荐正确性作裁定。action 记录 exact match 只评价动作名称是否复现；菜单成员关系、条件合法性、值完整性和对话完成情况仍是独立评估项。动作来源及未决边界见[状态边候选登记](action-state-edge-candidates.md)、[菜单外事件分诊](action-event-scope-triage.md)和[动作状态复核矩阵](action-state-review-matrix.json)。
