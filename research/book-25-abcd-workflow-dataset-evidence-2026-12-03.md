# 第 25 册候选项目数据：ABCD 多轮客服流程对话

- 检索日期：2026-12-03
- 研究范围：核验 Action-Based Conversations Dataset（ABCD）的任务覆盖、数据结构、来源描述和许可入口，为多轮客服流程建议项目提供证据。
- 证据类型：发布方仓库与 NAACL 论文。未在此记录项目执行进度、书稿修改状态或本地实验结果。

## 1. 数据集覆盖范围

- 官方仓库：<https://github.com/asappresearch/abcd>
- 论文与数据集摘要：<https://aclanthology.org/2021.naacl-main.239/>
- 论文 PDF：<https://aclanthology.org/2021.naacl-main.239.pdf>
- 论文支持：ABCD 有 10,042 段人际客服对话，平均每段约 22.1 轮；数据面向在线零售客户服务，包含 55 个用户意图/子流程，各自受操作指引和多步动作顺序约束。
- 论文描述其 Expert Live Chat 数据收集方式；客户依据场景提示与客服人员实时交谈。它比单句意图分类包含更多上下文与流程信息，但不是企业生产工单日志。
- 论文给出的动机和基准结果只支持“该任务仍有明显建模难点”，不证明本仓库课程项目上的任何具体模型收益。

## 2. 官方仓库提供的任务字段

- 固定 revision 的仓库 README：<https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md>
- 固定 revision 的 ontology：<https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/ontology.json>
- 数据文件：`data/abcd_v1.1.json.gz`；仓库说明解压后的对象包含 `train`、`dev`、`test`。每段对话含 `convo_id`、`scenario`、原始对话和去词汇化对话。
- 每轮目标包含五类监督：55 个 subflow 的意图分类；三选一的下一步选择（执行动作、检索回复或结束对话）；30 个动作选择；动作对应的值填充；从 100 个候选回复中排序选择。只有特定 turn 类型会用到候选回复排名。
- 固定 revision 的官方 [utils/process.py](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/process.py)进一步说明数据转换口径：`CDSProcessor.build_features` 处理完每段原始对话后，会追加一个终止样本；它复制最后一轮 `targets`，将 `targets[1]` 改为 `end_conversation`，将 `targets[4]` 设为 `-1`，并用完整对话历史作为终止样本上下文。因此，原始 JSON 逐轮 target 统计中没有该非空类别，与官方 CDS 转换后具有三类 next-step 目标并不矛盾。代码显示每段对话追加一个此类样本；基于本地 split 合计 10,042 段，转换后增加 10,042 个终止样本。该结论是固定版本源码阅读，不表示已运行或复现官方模型代码。
- 同一转换器把终止样本的 `turn_count` 设为原始末轮的 `turn_count`；官方 [utils/evaluate.py](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/evaluate.py)在 CDS cascaded evaluation 中按 `convo_id` 分组，再按 `turn_count` 排序并逐行评分。源码事实不表示这会导致官方评估错误；对下游按 `(convo_id, turn_count)` 建表可能产生重复键，是需要本地数据导出时自行处理的工程推论。
- 仓库另提供 `guidelines.json`、`kb.json`、`ontology.json`、`utterances.json`，描述代理指引、动作/意图映射、本体以及回复候选。
- 论文中的“231 个 slot”统计与 README 的“125 个 value filling 选项”是不同口径，不能当成同一个标签数。课程正文应从锁定版本的原始 schema 复核字段和取值。

## 3. 来源与许可边界

- 官方仓库 README 表明代码与数据存放在同一仓库，数据包含原始版和去词汇化版；README 将场景中的个人、订单和产品资料描述为虚构客户信息。
- 固定 revision 仓库提供 MIT `LICENSE` 文件：<https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/LICENSE>。README 未明确说明该许可是否覆盖数据文件、场景指引及其中派生材料，也没有单独的数据许可声明。
- 因此，MIT 文件可作为许可核验入口，但不能仅凭仓库标签断言数据及所有组成材料均可任意再分发或商用。落地前须在固定 revision 上检查仓库许可文件、数据随附说明和引用/使用条件；在范围确认前，不把数据副本打入书稿或项目发布包。
- “对话由真人参与”与“场景和个人字段为虚构”可以同时成立；不得将其写成某电商公司的真实生产日志，也不得把虚构字段当作企业脱敏流程已经验证。

## 4. 适合作为工程项目起点的原因与限制

- 可由同一数据贯穿单轮意图识别、多轮状态读取、下一步选择、动作/值结构输出、候选回复检索和整段流程成功评估，不必为了章节厚度横向拼接多个数据集。
- 数据提供流程指引与动作标注，能自然出现“用户要求”和“策略允许动作”冲突、前置校验缺失、长上下文信息追踪、槽值错误以及前序错误级联等工程问题。
- 局限：领域集中在在线零售客服，语料是特定收集设计下的人际对话，不代表所有行业；任务标签的官方定义、许可覆盖范围、切分隔离、文本中的占位/虚构身份字段及原始/去词汇化文本差异都必须在项目导入时审计。
- 项目应先以“给人工客服提供带依据的流程建议”为安全边界。模型不直接点击动作、不写入订单系统、不代替客服回复；需要把正确率、动作序列合规性、值填充、拒绝/转人工和端到端时延分别测量。

## 来源类型与可支持结论

| 来源 | 类型 | 支持 | 不支持 |
| --- | --- | --- | --- |
| ABCD NAACL 2021 论文 | 原始数据论文 | 数据设计、收集方法、任务动机、对话数/平均轮数和论文中的基准设定 | 本书项目上的复现实验、企业生产代表性、商业效果 |
| ASAPP 官方 GitHub 仓库与 README | 发布方代码/数据仓库 | 可获取的文件结构、数据字段、监督目标、配套指引文件、仓库当前许可入口 | 仓库 MIT 文件明确覆盖每一数据资产、数据可以再分发或商用、任何企业合规结论 |

## 5. 固定 revision 的 CDS/AST 样本构造细节

以下为固定 commit `6b8700ce67c6b37b062dd7a60abc76d7ef832a97` 的源码阅读结果，未运行官方训练或评估代码：

- [官方 `utils/process.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/process.py) 的 CDS 路径在原始 `agent` 轮上，用此前 `so_far` 历史建回复候选样本，然后才追加当前轮 `speaker|text`；在 `action` 轮上，用动作发生前的历史建动作和值样本，然后也追加当前 action 轮的原始 `delexed.text`。当前 target action/value 不会被单独拼入该历史。`convert_example` 随后移除每条历史项的 speaker 前缀，再把文本用分隔符拼接，因此模型特征未显式保留角色信息。对话结束时使用完整历史生成 `end_conversation` 派生行。该路径给出了目标时点的截断边界，但实际 action 文本是否含有与 target 重合的信息仍需另行审计。
- 对 `verify-identity` 与 `validate-purchase` 两种多值动作，CDS 转换器按 `a`、`b`、`c` 循环逐值创建多行监督样本；这些样本共用原始 `convo_id` 和 `turn_count`。源码在循环中计算了带位置的 `action_name`，但调用 `collect_one_example` 时仍传入原始 `targets`，该 `action_name` 没有进入特征构造；所以位置可以由循环顺序恢复，却没有作为独立的 action label/feature 保存在官方样本中。下游如需审计或关联不同槽位，必须自行生成 `sample_id`，并把可恢复的 `value_position` 存为项目元数据；仅加 `(convo_id, turn_count)` 仍会碰撞。
- `--use-intent` 参数在参数定义中注明为 oracle intent 模块。CDS 转换器把当前 target 的意图传给特征构造；启用该参数时，代码将该意图前缀拼入历史文本。该消融可用于衡量已知正确意图条件下的上限，但不能当作无 oracle 的端到端输入。固定 revision 的默认值是关闭该开关。
- 固定 revision 的 [`utils/load.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/load.py)从 ontology 的 non-enumerable 字段生成 `<field>` special tokens 并加入 tokenizer。`BaseProcessor.value_to_id` 对枚举类别做列表匹配，对非枚举字段则从历史文本的 token 中查找对应标记；无法映射时返回 `-1`。固定 revision 的 `main.py` 使用 `CrossEntropyLoss(ignore_index=-1)`，评估器以 value label 非负项作为值准确率分母。因此，数据值标签映射和有效分母会影响可报告的值任务指标。
- `BaseProcessor.value_to_id` 对实体标记的查找还依赖 tokenizer：它会从历史轮次提取 token、过滤重复/短 token，并保留受动作名长度影响的末尾上下文窗口。仅扫描原始文本中是否出现 `<field>` 不能复现该映射；需固定 tokenizer 后核实 `-1` 分母。
- `--use-kb` 使用 guidelines 派生的动作/值候选掩码；这说明官方基线里“模型预测 + 知识约束”是一个可比较的路线。它不代表当前项目已经核准这些规则可直接用于真实业务，也不构成本地效果结论。
- 固定 revision 的 `main.py` 每轮在 dev 评估并以 dev 分数选择 checkpoint；test 通过 `--do-eval` 单独执行。此处只说明官方训练代码的评估路径，不表示本项目复现了该流程。
- 官方 [ASAPP 任务说明博客](https://www.asapp.com/blog/action-based-conversations-dataset)将 AST 描述为已知当前发生动作时的状态追踪，将 CDS 描述为在上下文中预测下一事件类型及其后续内容（回复候选、动作/槽值或结束）。这支持把动作判断与回复候选选择分开验收，而不是用一个笼统的“客服准确率”。

## 7. 本轮继续核验：字段可见性与多值位置

- 固定版 `CDSProcessor` 的历史按 `delexed` 顺序累积。agent 和 action 样本均先用当前轮之前的前缀生成；之后才追加当前轮 `speaker|text`。`convert_example` 会剥掉 speaker 前缀，所以官方模型特征未明确编码 customer/agent/action 角色。处理器不从 target 单独拼入 action/value，但未来样本会看到上一 action 轮的原始 `delexed.text`；文本与标签有词面重合不等于当前样本泄漏。这个结论说明固定源码行为，不自动等价于本项目线上合同；角色保留或结构化状态是自定义输入方案，需同条件对照。
- 官方处理器使用 `delexed` 历史而非 `scenario` 或 `original` 文本构造输入。端到端输入仍应排除 gold `flow/subflow`；`personal/order/product` 的逐字段业务可见性未由数据字段名本身证明。
- 固定源码通过 `utterance.split('|')[1]` 删除历史项 speaker 前缀。固定版模型输入没有显式角色 token；使用 speaker 角色的上一角色规则属于额外结构特征，不能说成与官方 token 输入完全相同。项目需明确区分“文本-only”和“文本+角色”方案。
- 本地追加了 action 轮 text 与同轮 action/value target 的小写词元序列筛查，报告只保留 split 计数。该筛查不是官方 tokenizer、不是语义等价判断，也不能单独证明泄漏；当前样本在 action text 追加之前已构造，只有之后的样本可能看到该段历史。
- 多值 action 的位置变量未进入 `collect_one_example`，因此位置监督可能存在“标签是哪个值、但 feature 没有位置标识”的实现限制。该判断来自固定 revision 源码静态阅读，未运行官方模型；需要在复现时核对标签构造、上下文和指标行为。
- [`utils/process.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/process.py)、[`utils/load.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/load.py) 和 [`utils/arguments.py`](https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/utils/arguments.py)支持这些固定版本行为；它们不证明本地模型效果或企业系统应照搬该输入合同。

## 6. 参考来源补充

| 来源 | 类型 | 支持 | 不支持 |
| --- | --- | --- | --- |
| 固定 revision 的 `utils/process.py` 与 `utils/arguments.py` | 版本化官方源码 | 样本何时生成、上下文截断位置、多值动作展开、oracle-intent 开关与 KB 掩码路径 | 本地复现实验、所有版本行为或线上系统表现 |
| 固定 revision 的 `utils/load.py`、`main.py` 与 `utils/evaluate.py` | 版本化官方源码 | tokenizer 占位 token、不可映射值标签的 ignore-index 行为、dev checkpoint 选择与指标分母 | 本书项目上的效果、未经实际运行的 token 对齐结果 |
| ASAPP, “Task-oriented dialogue systems could be better” | 发布方技术博客 | ASAPP 对 AST/CDS 的任务定义、其语料设计说明 | 独立审稿验证、该项目的效果或生产代表性 |

## 2026-12-08 复核：固定 revision 的许可文本与可追溯数据清单

- **检索问题：** 固定 ABCD revision 的 README 和 LICENSE 分别对项目文件、数据资产和场景字段说了什么；本项目怎样把原始快照与派生材料分开追溯？
- **检索日期/词：** 2026-12-08；查询 `ASAPP ABCD pinned README data license`、直接打开固定 revision 的 `README.md` 和 `LICENSE`；并检索 DVC 官方 `.dvc` 文件说明、Harvard Kempner Institute 可复现计算手册的数据管理章节。
- 固定版 README 写明仓库同时放代码与数据，主 JSON 含 `train/dev/test`、`scenario`、`original`、`delexed`；还分别说明 `guidelines.json`、`kb.json`、`ontology.json` 和 `utterances.json` 的用途。README 把场景里的个人信息描述为 fictional customer data，但没有出现独立的 data license 章节。[固定版 README](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/README.md)
- 固定版 LICENSE 文本为 MIT，定义对象为 “Software” 并提及 software 与 associated documentation files；它没有逐项点名 `abcd_v1.1.json.gz`、`guidelines.json`、`kb.json`、`ontology.json`、`utterances.json` 或原始指引。[固定版 LICENSE](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/LICENSE)
- **证据边界：** README 无独立数据许可说明、LICENSE 未列数据清单，只能证明我们在该 revision 看到了上述文本。不能据此作出“数据必然不受 MIT 覆盖”或“数据肯定可自由再发布”的法律判断。本项目采用保守工程安排：记录核验边界、个人本地使用、原始数据和派生含对话材料不提交/分发；更广泛复用须向发布方核实资产适用条款。
- DVC 官方文档说明 `.dvc` 指针可在 Git 中记录 tracked artifact 的路径、哈希/大小；导入外部仓库时可记录来源 repo 和 `rev_lock`。这支持用轻量清单关联固定 commit 与文件字节，而不是将大型原始数据放进 Git。[DVC `.dvc` 文件](https://doc.dvc.org/user-guide/project-structure/dvc-files)
- Harvard Kempner Institute 手册建议把 raw data 保持不可变，与 derived data 分开，记录数据来源、版本、许可和处理步骤，并以 checksum 核验数据完整性。[可复现研究手册：数据版本与管理](https://handbook.eng.kempnerinstitute.harvard.edu/s2_swe_for_research/reproducible_research.html)
- **项目落地：** 主文件的 SHA-256 与字节数由本地数据审计报告保存；guidelines、KB、ontology 的固定文件哈希见已有 audit 报告。新增 `projects-25-vertical-post-training/customer-support-workflow/manifests/abcd-v1.1.json` 汇总主数据与辅助源资产、split 计数、test 已使用状态、文件许可边界和合成挑战数据的独立 lineage。它是本项目清单格式，不是 DVC pointer，也不自动校验本地文件；生成样本的 runtime manifest 和审计报告继续记录每次输入 hash。

## 2026-12-22 第二章正文修订复核

- 复核 DVC 官方入门页：DVC 将数据文件指针（如 .dvc 文件）与 Git 配合管理，把大文件放在缓存/远程存储，用哈希与路径追踪数据版本，本文只将其作为数据版本管理的一种可选实践，不把本地 JSON manifest 说成 DVC 协议。来源：[Get Started with DVC](https://dvc.org/doc/start) / [Data Versioning](https://dvc.org/doc/start/data-management/data-versioning)。
- 本章继续沿用 fix commit、主文件与辅助文件哈希、split 统计、CDS 派生口径、字段可见性审计、近邻筛查与许可边界等既有研究证据；新增内容为面向读者的讲解重组，不改变原始事实与适用边界。
