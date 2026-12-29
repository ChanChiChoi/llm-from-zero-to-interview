# KB 动作顺序语义复核

**复核日期：** 2026-12-04  
**固定来源：** ABCD revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`  
**数据范围：** dev split 中有 customer 历史、gold `take_action` 且 gold subflow 属于显式任意排序指引的决策点。报告不保存对话正文，不读取 test。

## 复核问题

首轮动作参照把 `kb.json` 每个 intent 对应的数组当成必须遵守的线性顺序。复核固定版 `guidelines.json` 后发现，`credit_card`、`shopping_cart`、`search_results`、`slow_speed` 四个子流程的 `instructions[0]` 明确允许任意动作顺序或要求打乱顺序。它们各自仍有 KB 数组，但数组位置不能直接解释为下一动作的唯一合法选择。该差异说明我们此前把列表顺序用作严格前缀规则，是一种待验证的工程假设，不是已经核实的业务策略。

复现配置在 [`action-order-modes.json`](../configs/action-order-modes.json)，审计脚本为 [`audit_action_order_modes.py`](../scripts/audit_action_order_modes.py)，聚合结果在 [`action-order-mode-audit.json`](action-order-mode-audit.json)。

## Oracle 诊断结果

为隔离“动作顺序”这一变量，本次用 gold subflow 查到 KB 列表，只作 oracle 诊断；没有把该结果当端到端分数。把 4 个流程的动作列表视为允许集合，并要求目标动作尚未执行、此前动作不重复且都属于该集合，得到：

| 指引子流程 | gold 动作行 | 满足简单无序集合条件 | 严格前缀恰好预测观测动作 | 严格前缀拒绝，但目标动作仍在可用集合 | 严格前缀给出另一项，但目标动作也仍可用 | 未解决 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `credit_card` | 67 | 40 | 18 | 14 | 8 | 27 |
| `shopping_cart` | 70 | 49 | 31 | 9 | 9 | 21 |
| `search_results` | 64 | 50 | 5 | 25 | 20 | 14 |
| `slow_speed` | 82 | 70 | 5 | 39 | 26 | 12 |
| **合计** | **283** | **209** | **59** | **87** | **63** | **74** |

简单集合条件覆盖 209/283 行。对这 209 行，线性前缀参照只有 59 行与数据记录的下一动作完全相同；87 行会因为历史不是数组前缀而拒绝，63 行会输出另一项。后两类在该指引中不能仅凭“与观测动作不同”就判为策略违规：两项动作都可能是被允许的选择。该审计只判断动作是否落在剩余集合内，不排序候选，也不能评估哪项更适合当前对话。

其余 74 行按互斥优先级拆分为：目标动作不在该 intent 的 KB 集合 34 行；历史里出现该集合之外的动作 35 行；目标动作已在历史出现 3 行；历史有重复动作 2 行。它们暂记为**数据或任务口径待核**，不直接改标签，也不强行当作合法或不合法。

## 两条可复查记录

- `6a60128e66d2cc635017b14d538c0c4144259ab10e04e380ed433215a3c58b9e`：`search_results` 的历史 action 为空，观测目标是 `log-out-in`。KB 前缀取第一项 `try-again`；固定指引要求打乱动作顺序，因此当前目标仍属于可用动作集合。严格序列的 top-1 与人工记录不同，不足以证明建议不合规。
- `f9f842db233c4112cebafc60cc10395ef10eb564edd2ed034738c9a78da7938d`：`slow_speed` 的先前 action 是 `notify-team`，观测目标是 `log-out-in`。线性 KB 前缀规则将历史判为不匹配并转人工；固定指引明确允许任意顺序，说明此处的“失配”由列表顺序假设产生。此例没有被写成企业策略案例。

这些 ID 可在临时文件 `/tmp/book25-decision-samples/kb-action-dev-review.jsonl` 与 `dev.jsonl.gz` 中复核；临时文件含对话文本，未放入仓库。

## 工程决定

1. 将动作顺序语义作为独立、版本化的任务合同字段：至少区分来源明确的无序动作集合、来源明确的有序步骤、条件分支，以及尚未核清或来源冲突。
2. 对无序集合，输出可用动作集合与“推荐哪一个”分开建模。当前审计没有排序器，也没有足以判定选择优先级的业务目标。
3. 另外 51 个 intent 已逐项对照 instructions、actions、KB 与 dev 事件，但仍不因存在 KB 数组就默认它代表强制先后顺序；现有局部顺序/分支说明尚未收敛为可直接执行的完整合同。
4. 现有 55.65% 组合候选精度只表示与数据记录的动作标签 exact match，不能当成完整的策略合规率。现阶段没有获批的企业政策、SME 裁定或线上验收阈值。

本次是单人离线复核，没有专家裁定；test 未参与抽样或路线选择。下一步应复核剩余 intent 的动作顺序语义和未解决的 74 行，并继续核对动作值与终止状态。模型路线与 SFT 门暂不改变。

## 74 行集合例外：动作范围与重复状态复核

第二轮仍只看四个明确无序 flow 的 dev 行，以 gold intent 隔离动作集合问题。逐项把 `guidelines.json` 的 `actions[].button` 映射到 action label 后，四个 flow 的指引动作集合与各自 KB 集合完全相同。因而“目标 action 不在当前 flow 的 KB”在这四个样本里也表示它不在当前 flow 的指引菜单；它并不表示该标签在 ABCD 全局动作定义中不存在。

审计 283 行后，按目标优先、目标重复、历史重复、历史集合外的顺序，74 行互斥计数仍是 34/3/2/35。另用可能重叠的独立标志复核：34 行目标不在当前 flow 集合、49 行历史含集合外动作、4 行目标已在历史出现、2 行历史有重复动作；四类标志的并集是 74 行。49 行和 73 次历史前缀出现不是新增的互斥类别，不能与 34/3/2/35 相加。

按 flow 查看互斥优先级下的分布：

| 子流程 | 目标不在集合 | 历史在集合外 | 目标已出现 | 历史重复 | 未解决合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `credit_card` | 10 | 16 | 1 | 0 | 27 |
| `shopping_cart` | 12 | 8 | 1 | 0 | 21 |
| `search_results` | 8 | 4 | 1 | 1 | 14 |
| `slow_speed` | 4 | 7 | 0 | 1 | 12 |
| **合计** | **34** | **35** | **3** | **2** | **74** |

34 行集合外目标共涉及 10 个 action label。全部能在固定全局 ontology 找到，且每个标签都出现在至少一个其他 intent 的 KB 列表；按 ontology 类型计为 `faq_policy` 16 行、`interaction` 16 行、`kb_query` 2 行。出现最多的是 `pull-up-account`（14 行，见 ID `f448862e881a5ad48933cccb351697770c136f08cff9cb3c675984efe6898b57`）；其他例子包括 FAQ 查询、系统检索、身份核验和记录原因。手工回放原始目标事件文本时，这些标签分别对应账号查询、FAQ 查找、系统检索或写入结构化原因等事件。这说明单一的“take_action”标签流混有不同作用的记录动作；目前不能把集合外一律标成坏标签，也不能把全局 ontology 中存在就当作当前指引已允许。

49 行历史集合外动作在后续决策前缀中累计出现 73 次，分属 10 个 action label；其中 `pull-up-account` 28 次、`search-faq` 18 次、四类 `search-*` 合计 20 次。同一 raw action turn 可能被多个后续前缀重复计入，因此这些数字不是唯一源事件数。固定 ontology 将动作分成 `kb_query`、`interaction`、`faq_policy` 三类，但类型本身没有回答它在当前任务里是客服建议、前置查询、后台检索还是其他记录事件。审计脚本逐项检查目标和历史动作是否存在于 ontology，并核验本体、指引、KB 与数据 revision 的哈希；报告只存计数和匿名稳定 ID，不保存对话或事件文本。可由[集合例外审计脚本](../scripts/audit_action_set_exceptions.py)重建[JSON 报告](action-set-exception-audit.json)。

重复记录也不能用全局去重解决。样本 `8236557dd275bf5f3062d881a48d0f56ceb32f5d8f18e5b70b3ee4ff1704bdd0` 在未解决问题后再次记录 `log-out-in`；样本 `9373c9aadb02ce59b9c8087e96a976cd4cde5042a86b80b4e3694d6d5f051873` 的历史里已出现两次 `log-out-in`，之后目标是 `instructions`。这种重试轨迹不能证明所有 action 都可重复；例如带外部副作用的 `make-purchase` 需要单独确认重试语义、幂等性和重复执行风险。

## 任务合同修订

下一步先决定动作任务的标签边界，再继续做规则或模型比较：

1. 若预测**下一条原始 action event**，保留全局 action label、动作类型和值，评估目标是复现记录事件；这仍不是客服建议合规率。
2. 若预测**指引菜单中的客服建议**，目标空间应由当前已核对的 flow 菜单定义；`pull-up-account`、`search-faq` 等菜单外事件要明确归为前置/检索事件、另建事件层，或作为未决数据处理，不能静默丢弃。
3. 两条路线都需分别记录 action 的允许性、顺序/分支、必填值、重复/重试语义和结束条件；重复 action 需要按动作判断，不可用统一集合去重规则代替。

以上本地观察只来自 ABCD 固定公开数据和单人回放，没有业务专家裁定。动作值的有效分母、结束状态及事件与建议的边界仍未解决；模型选型与 SFT 门不变，仍需先冻结输入/目标合同。

## 全 55 个 intent 的动作合同扫描

随后把审阅范围扩到全部 55 个 intent。脚本校验固定 revision、55 项 intent→guideline crosswalk、每个 `actions[].button` 的手工按钮到 action label 映射、KB 与 ontology 覆盖，再用 dev 的 customer-context gold `take_action` 行作 gold-intent oracle 诊断。脚本只写计数、类型差异和稳定匿名 ID，不写对话或目标事件文本；test 未读取。可由[全 intent 动作合同审计脚本](../scripts/audit_intent_action_contracts.py)重建[聚合报告](intent-action-contract-audit.json)。

### 指引菜单和 KB 不是完全同一层清单

- 55 个 intent 中，53 个 `actions[].button` 经显式 crosswalk 得到的动作集合与对应 KB 集合完全相同。
- 另外两个 KB 动作没有作为直接按钮列出，但在该叶节点的条件/嵌套说明中被明确引用：`refund_status` 提到 `update-order`，`manage_pay_bill` 提到 `subscription-status`。这提示仅比较按钮列表会漏掉条件动作；不能自动把所有文字引用都并入当前菜单。
- 另有两个叶节点的说明引用了当前直接菜单与 KB 之外的动作：`recover_username` 引用 `validate-purchase`，`manage_extension` 引用 `notify-team`。这类交叉流程引用应与当前 flow 的直接候选分开建模。
- 指引的动作类型和 ontology 类型有 6 个对象不一致：3 个 `Promo Code` 对象在指引里标为 `interaction`，其对应 ontology action `promo-code` 属于 `kb_query`；3 个 `Enter Detail` 对象标为 `communication`，对应的 `enter-details` 属于 `interaction`。目前仅登记为 schema 对齐待核，不静默改写来源类型。

因此动作目录至少要有“直接按钮”“条件/嵌套指引引用”“跨流程引用”和 ontology label/type 四个来源字段；把它们压成一个平铺白名单，会丢掉菜单边界和调用条件。

### 另外 51 个 intent 的顺序模式仍未冻结

逐项检查后，只有四个 flow 的任务 instructions 明确声明动作任意排序。其余 51 个 intent 中，有 45 个叶节点的 instructions 或 action `text/subtext` 出现了顺序词，6 个没有此类词；但顺序词有时只描述同一个按钮里的字段收集、按钮点击、某条条件分支或会话收尾，不足以证明整条 action event 序列是唯一线性顺序。比如无序故障流程的 `Make Purchase` 仍要求先收集卡号、再收集有效期、最后点击该按钮；这是单个操作内部的步骤，不推翻不同故障处理按钮之间“任意顺序”的明示规则。

据此，当前只有四个 intent 的全局 `action_order_mode` 可设为 `unordered_action_set`；其余 51 个仍是 `unresolved`，不是“已确认有序”，也不是“已确认无序”。下一步需将每个动作的前置、条件分支、可跳过/可选状态、局部操作步骤和终止条件抽成来源可追踪的规则边，再由熟悉策略的人审核后冻结合同。论文对 ABCD 的一般描述涉及独特动作序列和顺序约束，固定任务指引则在四个 intent 上明确放宽动作间顺序；两者都应保留，不能用总体描述覆盖具体叶节点。[原论文](https://aclanthology.org/2021.naacl-main.239/)；[固定版 guidelines.json](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json)。

### 3,684 行 dev 事件暴露的范围与顺序差异

全部 55 个 intent 的 gold action 行共 3,684 行。把每个 intent 的 KB 成员暂作诊断集合，可观察到：

| dev 观察 | 行数/事件数 | 占 gold action 行 |
| --- | ---: | ---: |
| 目标 action 不在当前 intent 的 KB 集合 | 462 行 | 12.54% |
| 历史含集合外 action | 534 行；915 次历史前缀出现 | 14.50%（按行） |
| 目标 action 已在历史中出现 | 137 行 | 3.72% |
| 历史含重复 action | 167 行 | 4.53% |
| 至少命中上述一项 | 903 行 | 24.51% |

四类可能重叠，不能相加。它们仍只是“记录事件与当前 intent KB 成员关系”的观察，不能直接认定标签错误或策略违规。异常较集中的 intent 包括 `pricing`（35/108 个目标不在当前 KB）、`policy`（31/93）、`manage`（30/99）和 `status_shipping_question`（26/66），优先复核 raw event 是否包含跨流程前置查询、检索或上下文不完整导致的动作。

去掉目标/历史集合外、目标重复和历史重复的行后，有 2,781 行满足这项简单集合合同；严格按 KB 数组前缀取下一项，在其中 2,411 行与观测 target exact match（86.70%）。对顺序仍未冻结的 51 个 intent，分别为 2,572 行符合简单集合条件、2,352 行匹配数组下一项（91.45%）。这说明数组顺序能贴合相当一部分观测轨迹，但数据复现行为本身不是策略批准；其余差异仍可能来自可选步骤、条件分支、跨流程 event、重复/重试或标签口径。四个无序 intent 的局部对照仍见前文 283 行审计。

## 本轮决定与下一步

1. 保留四个来源明确的无序模式；其余 51 个不设默认固定顺序，当前全局模式仍未冻结。
2. 对 `actions[].button`、条件引用、跨流程引用、ontology 类型、原始 action event 分层，不把这些来源压成一个动作列表。
3. 值字段映射、终止样本和重复动作的 dev 统计已补齐；它们仍不是 tokenizer 精确分母或业务重试/幂等规则。
4. 下一步复核来源矩阵中的条件和顺序线索，按 intent 抽集合外事件回放，先决定 raw event 预测还是菜单内建议，再按该合同补齐人审的状态边。
5. 在这些合同明确前，不进入动作推荐模型或 SFT 选型。

## 值映射、终止和重复状态下钻（dev）

新增[来源可追踪动作复核矩阵](action-state-review-matrix.json)，覆盖直接 action 节点与指引中的方括号动作引用，并保留 `guidelines.json` 路径、菜单来源位置、指引类型、本体类型和值字段。矩阵不复制长段指引文本；`reference_edges` 只记“某处提到某动作”和词面条件/顺序线索，不把它解释成已裁定的前置关系或状态转移。所有动作节点的重试/幂等和终止状态仍标为 `not_adjudicated`。

dev 的 3,684 个 raw action event 中，2,523 个动作在 ontology 里声明了 value fields；固定 CDS 源码形态展开出 3,747 个候选值槽。静态检查发现 1,813 项与可枚举值吻合，2,112 项的前文含有对应非枚举实体标记；两类线索同时出现的有 424 项，至少命中一类的有 3,501 项，另有 246 项没有找到映射线索。以上计数没有运行 tokenizer，因而 `source_value_slot_candidates` 仍不是有效评估分母。固定版源码只有在 `value_id >= 0` 时将值算作有标签样本，CDS 训练损失忽略 `-1`，评估器的值准确率分母也只计 `value_label >= 0`；精确的 retained-label 数必须在选定 tokenizer 后重放映射流程。[值映射代码](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/process.py)、[训练损失](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/main.py)和[评估器](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/evaluate.py)分别给出处理路径。

终止判断也不是 raw target 里已有的业务标签：dev 1,004 段对话中 `end_conversation` raw target 为 0；固定 CDS 转换按每段对话末轮追加 1 行，故派生终止样本为 1,004。原始末轮 speaker 分布是 761 `agent`、227 `customer`、16 `action`。重复动作方面，95 段对话出现同标签的后续 action event，共 137 次；其中 22 次与前一条原始轮次相邻。高频重复标签包括 `verify-identity` 30 次、`validate-purchase` 12 次、`pull-up-account` 10 次。数据没有足够的结果状态字段区分重试、同名的不同业务步骤或重复执行；不能把这些次数转成幂等性或安全重试规则。详见[dev 值字段、终止与重复审计](action-value-terminal-repeat-audit.json)。
