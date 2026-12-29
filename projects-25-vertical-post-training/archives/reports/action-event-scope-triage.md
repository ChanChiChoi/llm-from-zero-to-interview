# 高发菜单外动作事件分诊（dev）

**固定数据版本：** ABCD revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`  
**范围：** 仅 customer-context dev 的 gold `take_action` 决策行；gold intent 只用于隔离子流程。  
**数据保护：** 报告只保存动作名、历史动作名和稳定样本 ID，不保存对话文本、值或个人信息。  
**状态：** 这是来源复核和人工分诊候选，不是业务专家裁定。

## 先看异常集中在哪些 intent

全体 3,684 条 gold action 决策中，462 行目标动作不在当前 intent 的 KB 集合。按这类目标行数排序，以下五个 intent 合计 142 行，占集合外目标行的 30.74%。统计单位是决策行，不是对话数。

| Gold intent | 菜单外目标行 | 占本 intent gold action 行 | 高频标签线索 |
| --- | ---: | ---: | --- |
| `pricing` | 35 | 32.41%（35/108） | `ask-the-oracle` 6，`membership` 5，`search-jeans` 5 |
| `policy` | 31 | 33.33%（31/93） | `pull-up-account` 8，`search-membership` 5，`search-timing` 4 |
| `manage` | 30 | 30.30%（30/99） | `verify-identity` 13，`record-reason` 6，`membership` 4 |
| `status_shipping_question` | 26 | 39.39%（26/66） | `search-faq` 8，`membership` 4，`search-membership` 4 |
| `reset_2fa` | 20 | 17.70%（20/113） | `verify-identity` 6，`make-password` 4 |

标签只表示观测到的 `targets[2]`。它们都来自固定版全局 ontology，但出现在当前 intent 的 KB 集合之外，不能据此自动判为错标签，也不能直接扩成推荐白名单。逐 intent、逐动作计数和样本索引见 [`intent-action-contract-audit.json`](intent-action-contract-audit.json) 的 `action_scope_exceptions.target_outside_kb`。

## 代表性轨迹与待核问题

下表的 `prior_action_names` 来自目标决策之前的结构化 action 轮；目标动作只作离线标签。直接菜单取自固定版 `guidelines.json` 与 `kb.json` 的逐项核对。

| Intent | 样本 ID | 历史动作 → 观测目标 | 固定版直接动作菜单 | 分诊问题 |
| --- | --- | --- | --- | --- |
| `pricing` | `205a45ad9e40d45fdac79cfc70cdfc9da222663879c0c79052977b08b5df150b` | `pull-up-account` → `ask-the-oracle` | `search-faq`, `search-pricing`, `select-faq` | 指引把免邮资格问题列作 Pricing FAQ 例子，但目标标签是该菜单外的查询动作。需核对这类查询是额外事件、隐含子流程，还是目标合同范围不同。 |
| `pricing` | `d3cacd2db0611c9a8ebd3620dec1174a792ad003bb969042559362e708e4fd86` | `search-faq` → `search-timing` → `search-policy` → `search-timing` | `search-faq`, `search-pricing`, `select-faq` | 一个 gold intent 的历史先后出现其他 FAQ 类别动作，且当前 target 在历史中已经出现。需区分多类别检索轨迹、循环/重试和样本目标口径。 |
| `policy` | `eb042bb6b994761565cb5126a198411feb28df0587b9d6e64298272895335b8f` | `pull-up-account`, `verify-identity` → `membership` | `search-faq`, `search-policy`, `select-faq` | 观测轨迹含身份查询与另一个 FAQ 类别动作；仅凭当前 intent 菜单无法解释它们之间的路由关系。 |
| `manage` | `a7cc17c58395b27af98a9ec63e0a6790080cbe8b721097a3a6bf806044571cf7` | `pull-up-account`, `record-reason`, `verify-identity` → `update-account` | `pull-up-account`, `shipping-status`, `validate-purchase`, `update-order` | 当前意图映射到 Manage Shipping，但目标是全局有效的 `update-account`。需核实任务动作与帐户地址变更/订单地址变更的业务边界。 |
| `status_shipping_question` | `c57c4336ec4f2b9da48451821ead98262f4cf1b8e469629c25914929b67a5f91` | `[]` → `search-faq` | `pull-up-account`, `ask-the-oracle`, `send-link` | FAQ 检索可能是共享前置操作，也可能表示另一个子流程；固定叶节点未把它列为直接动作。 |
| `reset_2fa` | `b95b3928bd5178364f4bfa06bf125219729ef29efc3cd0fab722d83a7a891ea7` | `pull-up-account`, `verify-identity`, `enter-details` → `make-password` | `pull-up-account`, `enter-details`, `send-link` | `make-password` 出现在 Recover Password 指引，而非 Reset Two-Factor Auth 菜单。需核实会话是否发生子流程切换，或 gold intent 是否只描述对话级场景。 |

官方指引支持菜单对照本身：`Pricing FAQ` 列出 FAQ 搜索、Pricing 类别和答案选择；`Policy FAQ` 列出 FAQ 搜索、Policy 类别和答案选择；`Manage Shipping` 列出账户查询、配送状态、购买校验和订单更新；`Reset Two-Factor Auth` 列出账户查询、字段输入和发送链接，而 `Make Password` 位于 `Recover Password` 子流程。[固定版 guidelines.json：Pricing FAQ](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L552-L559)、[Policy FAQ](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L579-L586)、[Manage Shipping](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L407-L414)、[Status Shipping Question](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L252-L258)、[Account Access](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L164-L180)。

这些样本揭示的是合同缺口：固定数据把一个 gold intent 与跨菜单 action event 放在同一条会话轨迹里。公开指引说明各叶节点有哪些动作、某些指引如何引用其他子流程；它没有解释本地 dev 的每条跨菜单事件究竟是共享查询、条件转流、重复操作、标签错配，还是动作日志和推荐菜单的口径差异。上表所有解释都保留为待核问题。

## 计数口径与项目决定

- 目标集合外按每个 dev action 决策行计一次；样本中同一对话可有多个决策行。
- 历史集合外计数是动作在后续决策前缀中的出现次数；同一条早期 raw action turn 可能进入多个后续前缀，因此不能把 915（全量）或 73（四个无序流程）称为唯一 raw action event 数。报告字段 `history_appearances_across_decision_rows` 明确记录该口径。
- `gold_subflow` 是 oracle 切片标签；上述不是端到端模型结果。test 未读取；未更改动作标签、菜单或 KB，也未把集合外动作自动加入允许集合。
- 下一轮策略审核先为跨菜单事件补上来源类别：当前菜单动作、指引内条件/跨流程引用、共享查询/验证事件、重复/已完成动作、来源未决。SME 裁定前，raw event 只用于记录匹配诊断；菜单建议必须把无法解释的事件转人工。

重建细节见 [`audit_intent_action_contracts.py`](../scripts/audit_intent_action_contracts.py) 及 [`intent-action-contract-audit.json`](intent-action-contract-audit.json)。
