# ABCD 首轮字段可见性与样本合同

- **版本：** 2026-12-03 / 数据 revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`
- **状态：** 固定 CDS 决策前缀与值标签分母已可复现；业务字段可见性和动作建议合同仍待核
- **范围：** 固定版官方 CDS 转换行为的工程审计，不代表企业客服系统的最终输入合同。

## 先确定一条规则：按决策时点截断

一个样本只允许使用该决策发生前系统已经拿到的信息。模型要预测的客服回复、动作和动作值是标签，不能先塞回上下文。实际服务也必须使用同一套截断函数，否则训练样本和线上请求看到的内容不同。

固定版 `CDSProcessor` 以 `delexed` 为历史来源：处理 agent/action 轮时，先用当前轮之前的历史构造样本，再把当前轮的 `speaker|text` 追加到下一时点的历史；结束样本使用整段对话。转换为模型输入时，特征构造会去掉每个历史项中的 speaker 前缀，再用分隔符拼接文本。因此官方模型特征没有显式保留 customer/agent/action 角色。action 轮追加的是原始 `delexed.text`，不是单独从 target 拼出的动作名或动作值；其文本可能与标签有词面重合，需单独审计。本节只描述固定 revision 的源码路径，本项目尚未运行官方预处理程序。

## 字段可见性表

| 字段 | 当前用途 | 首轮合同 | 依据与未结项 |
| --- | --- | --- | --- |
| `delexed` 中决策之前的 `speaker`/`text` | 对话历史 | 允许；只取目标 agent/action 之前的前缀。官方转换保留 turn 文本，但模型输入构造会移除 speaker 前缀；自定义模型若编码角色，应作为明确的输入方案 | 固定版 CDS 转换按此构造历史；固定版特征构造会拆掉 `speaker|`。结束样本取全段对话。 |
| 当前目标 agent/action 轮的文本 | 目标结果 | 不允许进入该行输入；保留作标签审计或之后的历史 | 官方转换先建样本，之后才追加该轮。 |
| 已发生 action 轮的 `delexed.text` | 已发生流程事件 | 可按历史顺序保留原轮文本；不额外把 target action/value 拼进历史。先审计该文本与 target 的词面重合 | 固定版 `CDSProcessor` 追加原始 action 轮的 `speaker|text`；特征转换会去掉 speaker 前缀。 |
| 已完成 action 的结构化事件日志 | 流程状态 | 项目自定义规则基线允许读取决策点之前已完成的 action 名称；离线由之前 action 轮的 `targets[2]` 重建，当前/未来 action 不进入状态。线上只有在服务端确实保留同等事件日志时才允许启用 | 该结构化历史并非官方 CDS 的文本特征。本地决策样本把 `prior_action_names` 单独存为规则状态，文本分类器不读取该字段。 |
| 已发生动作的 target 值 | 状态信息 | 不会作为单独 target 字段追加，但可能已出现在先前 action 轮文本中；当前只做词面重合筛查，不下泄漏结论 | 同一 action 轮的文本只会在当前样本生成后追加；之后的样本可能看到这段文本。是否包含值须逐项核验。 |
| `scenario.flow` / `scenario.subflow` | gold 流程/意图 | 禁止作为端到端输入；只用于标签核验和切片分析 | 场景字段是监督答案信息；官方 CDS 特征构造不把 scenario 拼进输入。 |
| `scenario.personal` / `order` / `product` | 场景元数据 | 暂不输入 | 还未逐字段确认这些内容在客服决策当时是否可见、以什么权限可见。 |
| `original` | 原始轮次文本 | 首轮不使用 | 固定版官方处理器使用 `delexed`。本地审计约 87% 的逐轮文本字符串与 `delexed` 不同；需先完成字段来源和可见性审查。 |
| `targets[0]` intent/subflow | 监督标签 | 只作标签；不得默认注入输入 | `--use-intent` 默认关闭；启用时会把 gold intent 拼入历史，只能单独报告 oracle 消融。 |
| `targets[1]` next-step | 监督标签 | 只作标签 | customer 轮的值为 null；agent/action 决策才进入这项任务。转换后的终止样本是另造的派生行。 |
| `targets[2:4]` action/value | 监督标签 | 当前目标 action/value 只作标签，不从 target 单独拼入当前输入；同时保留 raw action label、ontology 类型和当前子流程菜单关系，不能把它们混成一个“推荐动作”标签 | 多值动作在转换器循环展开，但 value position 没有被保留为特征标签；ontology 将 action 分成 `kb_query`、`interaction`、`faq_policy`；当前四个显式无序 flow 的菜单集合与 KB 集合相同，但 dev 有目标/历史 action 在当前集合之外，任务目标需先定。 |
| `candidates` 与 `targets[4]` | 回复候选集及 gold rank | 仅在回复排序子任务中使用候选集；rank 只作标签 | 固定版转换为 agent 决策样本传入候选集；候选版本和 100 项完整性单独审计。 |
| ontology / KB | 动作和值域、流程约束 | 只有固定 revision、说明实际提供时点后，才作为版本化知识输入或服务端校验规则 | `--use-kb` 在官方参数中默认关闭；数据审计不等于业务策略批准。 |

## 派生样本与唯一键

原始对话轮不是 CDS 训练行的一一映射。agent/action 决策会按任务生成样本；`verify-identity` 和 `validate-purchase` 的三个值按 `a/b/c` 循环拆成多行；每段对话还会增加一条结束样本。当前源码逻辑重建行数为 train/dev/test `122,969 / 15,512 / 15,368`，尚未本地执行官方 processor。

固定版源码在多值循环中计算了带位置的 `action_name`，但调用样本构造函数时仍传入原始 `targets`，因此位置没有进入 action 标签或样本特征。审计报表里的 `value_position` 是按源码循环顺序恢复出的项目元数据，不是官方 feature 中已经存在的字段。我们自己的导出必须生成独立 `sample_id`，并另外记录 `split`、`convo_id`、`turn_count`、`sample_kind`、源 target 位置和可恢复的 `value_position`；不能只用 `(convo_id, turn_count)`。

## 当前能确定什么、还不能确定什么

- 可确定：固定版 CDS 的输入历史边界、gold intent 的 oracle 开关、候选回复子任务入口、动作值按位置循环的实现，以及样本键可能碰撞。
- **项目自定义的 intent 路由标签已核对：** train/dev 中每个原始 turn 的 `targets[0]` 都有 55 类之一；同一对话内该标签保持一致，且属于该对话 `scenario.flow` 对应的 ontology 子流集合。train/dev 分别有 96/94 种 `scenario.subflow` 场景代码，其中有后缀变体和少量名称不一致，所以它不能直接替代 `targets[0]` 作为模型标签。在线路径只预测历史中的 `targets[0]`，不读取 scenario。
- 固定 revision 的 ontology 55 个 `(flow, intent)` 项已与 guidelines 中 55 个子流程指引叶节点建立显式 crosswalk，见 [`intent-guideline-map.json`](../configs/intent-guideline-map.json)。审核脚本验证 flow、标签和指引叶节点覆盖各一次；该映射只负责定位指引，不证明指引内容已获业务批准，也不等于下一动作建议正确。
- 首轮 intent→guideline 基线只使用至少出现过一条 customer 轮后的决策前缀：train 98,000/105,175 行、dev 12,373/13,284 行符合条件。空 customer 历史中的开场事件不训练、不评分，也不据多数类硬推一个流程。
- 固定 KB 中 55 个 intent 的 action 列表覆盖 train/dev 观察到的 30 种 action 标签。首轮将数组视为严格序列并实现前缀参照，但这只是工程假设。复核固定版 guidelines 后确认 `credit_card`、`shopping_cart`、`search_results`、`slow_speed` 四个 intent 明确允许任意排序；因此新增 [`action-order-modes.json`](../configs/action-order-modes.json)，将顺序语义作为单独版本化字段。随后逐项扫过其余 51 个 intent 的 instructions、action `text/subtext`、KB 与 dev 事件，但它们的全局 `action_order_mode` 仍未冻结：局部顺序词可能描述字段收集、单个按钮操作或条件分支，不等于完整固定序列。离线历史来自过去 action 行的 target 元数据，线上使用该输入仍需可审计的真实执行记录。
- dev 的 predicted-intent + KB 前缀参照在 3,684 个 gold `take_action` 决策上，候选覆盖率 77.82%，给出候选时动作标签 exact match 为 83.96%，对全部 action 决策的记录匹配率为 65.34%。与 role-tagged `next_step` 门串联后，候选 action exact-match precision 为 55.65%，对 gold action 的召回为 46.15%。这些分数比较模型建议与观测 target，不等于策略合法率；完整指标见[动作序列基线报告](kb-action-sequence-baseline.json)。
- 对四个明确无序 intent 的 283 个 dev gold action 行，gold-intent oracle 集合诊断有 209 行满足“目标动作仍可选、历史项均在动作集合内且不重复”的简单条件。在线性前缀参照下，209 行中 59 行命中观测目标，87 行拒绝但目标仍可选，63 行输出另一项但目标也仍可选；另 74 行涉及目标/历史动作在集合外或重复，待核。详见[动作顺序复核](kb-action-order-review.md)和[集合审计报告](action-order-mode-audit.json)。该诊断只检查集合成员关系，不评价选哪一个动作更合适。
- 对这 74 行的二轮复核中，34 行目标 action 不在当前子流程指引菜单/KB，另 49 行（可与目标例外重叠）历史中有集合外 action；这些历史动作在后续决策前缀中累计出现 73 次，同一 raw action turn 可能重复计入。目标已见与历史重复分别涉及 4 行和 2 行。34 个集合外目标都属于全局 ontology 且出现在其他 intent 的 KB 中。这更像是“raw event 流与当前 flow 菜单的范围尚未对齐”的合同问题；不直接改标签或按全局 ontology 自动放行。详见[集合例外报告](action-set-exception-audit.json)。
- 全部 55 个 intent 的目录核对中，53 个直接动作按钮集合与 KB 集合相同；另外两个 KB action 只在嵌套条件说明中被引用，另有两个叶节点引用了当前菜单和 KB 之外的跨流程动作。指引 action type 和 ontology 类型有 6 个对象不一致（3 个 `Promo Code`、3 个 `Enter Detail`），需保留来源字段并单独裁定。明细和固定来源 hash 见[全 intent 动作合同审计](intent-action-contract-audit.json)。
- 全部 3,684 个 customer-context dev gold action 行中，462 个目标不在当前 intent KB 集合；534 行历史含集合外 action，这些历史动作在后续决策前缀中累计出现 915 次，同一 raw action turn 可能重复计入；137 行目标已见、167 行历史重复；这些重叠异常的并集为 903 行。排除范围与重复异常后有 2,781 行满足简单集合条件，其中 2,411 行与数组下一项 exact match（86.70%）。这是数据记录轨迹诊断，不是策略合规率，也不能据此冻结另外 51 个 intent 的线性动作顺序。逐动作分布和代表样本见[高发菜单外动作分诊](action-event-scope-triage.md)。
- 新增[来源可追踪动作复核矩阵](action-state-review-matrix.json)，逐条保存 55 个 intent 的直接 action 节点、菜单数组位置、ontology 类型和值字段、指引动作引用来源路径。方括号引用和条件/顺序词都只作 review cue，不自动生成策略依赖边；重试/幂等和终止状态仍需人工裁定。
- dev 的值/状态审计覆盖 3,684 个 raw action event：2,523 个 action 声明了 value fields，固定 CDS 展开逻辑产生 3,747 个候选值槽。早先基于枚举和原文 marker 的 triage 统计 1,813 项枚举命中、2,112 项 marker 命中、424 项同时命中，合计 3,501 项至少有一条可能映射路径；这是候选线索，不是 tokenizer 结果。随后在固定的 `google-bert/bert-base-uncased` revision、`transformers==4.48.3`、`tokenizers==0.21.4` 下逐个回放 value mapper：train/dev/test 分别有 29,860/3,747/3,744 个候选值槽，其中 27,874/3,501/3,488 个实际得到 `value_label >= 0`，其余 1,986/246/256 个为 `-1`。这正是固定 evaluator 的 Value Accuracy 分母；非负只表示被映射成枚举类或上下文复制位置，不证明标签语义正确。train 的精确分母比静态“至少一条线索”少 18，dev/test 恰好相同。实现、模型 revision、词表 SHA 和逐动作聚合见[精确 tokenizer 审计](action-value-tokenizer-audit.json)。原始轮次没有 `end_conversation` target，固定转换按 1,004 段对话派生 1,004 条终止样本；95 段对话出现同标签 action 后续事件共 137 次，其中 22 次相邻。数据无法区分重试和其他同标签操作，不能推出幂等性。详见[值、终止与重复审计](action-value-terminal-repeat-audit.json)。
- 进入动作模型比较前，需决定预测下一条原始 action event，还是在当前已核实的指引菜单里选客服建议；并显式标注动作类型、当前菜单成员关系、重复/重试语义和状态历史。重复动作不能统一去重；菜单外事件也不能静默过滤。两条任务路线的分数不能直接互比。
- 不能确定：`personal/order/product` 每个字段在实际业务时点的可见性；原文文本是否应进入某个获批场景；action 轮文本与目标标签的词面重合是否构成实际信息泄漏；显式保留角色或加入结构化动作状态是否改善下游决策。准确的 mapper 分母已复现，但仍不能据此裁定值目标正确性。
- 结构 audit 中 train/dev/test 静态预筛曾分别记录 `1,968 / 246 / 256` 个无枚举或原文 marker 线索的候选槽。精确 tokenizer 回放将 train 未映射数修正为 1,986；差异来自 source mapper 的 token 长度过滤、去重和末尾上下文窗口。dev/test 未映射数与静态 triage 相同。两种报告都不构成坏标签裁定；后续项目需先选定任务合同和标签语义，再决定是否使用动作值目标。

本地新增的 action 文本检查按小写词元序列比对当前 action 轮文本和本轮 target，只输出计数，不保留原文。train/dev/test 中，分别有 `10,883/29,753`、`1,403/3,736`、`1,383/3,729` 个非空 value target 在同一 action 轮 `delexed.text` 中找到词元序列重合；同时，部分 action label 本身也能在轮文本中找到。它不是官方 tokenizer，也不等同于语义泄漏判断；同轮文本是在当前样本建好后才进入未来历史，因此这项结果提示“后续状态可能已在 action text 中编码”，不能直接称为当前 action 样本泄漏。常见枚举词也可能造成词面命中，需按字段类型和决策时点复核。分 split 的原始计数和方法说明见[审计报告](dataset-audit.json)。

下一步复核[动作状态边审核登记表](action-state-edge-review-register.json)中的条件、前置、失败和结束语义，并抽查集合外目标/历史较多的 intent；所有候选边当前均未获业务审核，不进入推荐逻辑。先冻结“复现记录事件”还是“菜单内建议”合同，再决定动作类型和值目标是否进入样本。端到端路径继续使用预测 intent，gold `scenario.flow/subflow` 只作为单独标记的 oracle 上限。当前分类器未校准，也没有获批的人工接管阈值；现有严格前缀假设不能直接用于自动建议。并行完成语义近重复审计，不据当前离线分数启动 SFT。

## 挑战草案的可见字段边界（2026-12-07）

四条合成草案只把列出的对话和明确标记的 mock action 返回视为该样本的候选输入。没有从 ABCD 的 `scenario.personal/order/product/flow/subflow` 偷取值，也没有把原始场景对象加入模型上下文。草案中的姓名、联系方式、用户名、金额和工具返回均为人工虚构内容；这些字段的存在不证明线上服务能够合法或及时读取相同信息。

身份核验是否能跨子流程沿用、核验状态是否带有效期，以及服务端何时提供姓名/邮编/电话/邮箱/账户号/订单号，都没有企业系统合同支撑。账单草案里的 `billing-ledger-mock-0.1` 只是受控模拟知识，不是实际账单接口。上述字段仍保持 `unverified`；在确认服务输入白名单和规则版本前，这些草案不能作为线上输入/动作目标的证明，也不能进入训练或评估。

逐字段待证据项、备选合同及其对标签的影响见[挑战草案审核登记表](../challenge-drafts/review-register.md)。当前需由系统 schema/权限说明、策略版本和具备职责的规则审核人补足；本项目没有据此推定任何字段已经在线可用。

## 固定来源

- [固定版 CDS 处理器 `utils/process.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/process.py)
- [固定版 tokenizer 加载 `utils/load.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/load.py)
- [固定版参数 `utils/arguments.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/arguments.py)
- [本地结构审计报告](dataset-audit.json)
