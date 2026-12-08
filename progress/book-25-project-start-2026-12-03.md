# 第二十五册方向重置与项目交接（含旧方案历史记录）

## 长期方向决定：2026-12-03（优先于下方旧方案）

- 用户要求：第 25 册必须完全基于实际项目、从实战角度写，不受当前书籍进度约束；允许重写第 25 册，不需要保留 BANKING77 方案或前四章进度。
- 用户指出：复杂数据集能暴露真实的工程攻关点；后续应根据数据审计、基线、难例与服务结果持续修订后续大纲和目录，不能一次锁定。未来恢复时要主动检查是否到达重审节点，并提醒自己按新证据修改目录。
- 用户补充：项目和书籍属于个人笔记与工程复现，不出版、不商用、不牟利。按此范围推进；仍如实记录数据来源和使用条件，但许可说明不作为选题阻断点，不把数据副本提交或随书分发。
- 用户提醒：真实企业项目的复杂度通常远高于整理过的公开/论文数据。ABCD 只能作为可复现起点，不能被当作企业复杂度的替身。第 25 册需有意识地构造并逐步加入企业式变量（字段不一致或缺失、标签分歧/重叠、规则和政策版本变化、长尾流程、上下文很长、流程外输入、线上人工反馈等），用它们暴露问题并测试解法；新增复杂度必须注明是模拟/构造，不能写成来自企业生产观察。
- 用户再次强调：真实企业项目的数据通常远比公开集或论文集规整度低、复杂度高。后续不能把 ABCD 上跑通等同于解决企业问题；它只作可控起点，企业式变量应按来源、知识版本和审核状态逐步模拟、评估，并触发目录复审。
- 选择 ABCD（Action-Based Conversations Dataset）作为启动数据集：对话更长，带客服流程指导、逐轮动作类标注和对话级结果，可连续引出上下文、动作前置、值填充、错误级联及难例复盘。它是特定在线零售场景的数据，不描述成企业生产日志。
- 用户明确允许两种主动扩展数据集、增加攻关点的方式，作为后续丰富知识面与深度的长期方向：
  1. **问题先行**：先有意识地设计带不同攻关点的样本，扩充原始数据，令当前流程暴露具体失败（如多意图歧义、隐含信息、缺字段、长上下文、用户改口、策略冲突、流程外请求）；再针对观测到的问题研究规则/状态机、检索、数据修订、提示、监督微调或混合方案。
  2. **知识先行**：先引入可追踪的垂域知识或角色/个人人设知识点（如会员/用户档案、商品或服务条款、术语、角色约束、个性化偏好），再设计符合 ABCD 在线零售客服设定的样本，检验模型能否识别、检索、记住或正确组合这些知识，并研究合适解决路径。
- 这两种路径都不是“假装原始数据天然包含这些难点”。每条新增样本必须记录来源类型（原始/人工构造/合成）、设计目的、父样本/知识版本、生成方式、标签依据和审核状态；合成样本必须人工复核关键标签与流程约束。
- 评估时分别报告原始固定 split、人工/合成 challenge set 和知识注入测试集。挑战样本可作为训练增强集时，另留未见过的挑战评估集；不得把测试集错例回流训练，也不得把合成集分数混报为真实流量效果。
- 书稿应把“问题先行”和“知识先行”都作为可选项目分支，在第 9 章集中设计与比较，按当时数据审计/基线结果安排章节重点；不能为了扩充篇幅预设哪一分支必定有效。
- 旧 BANKING77 工单分类项目、旧正文与运行结果保留为历史证据，不再是第 25 册主线；不得为了复用其代码或保留已写章节而限制新项目。
- 当前新版总纲为 v0.1 启动假设。重审门：数据审计后、首轮基线后、难例/方法对照后、服务试运行后。每次发现证据改变任务或路线时，修改总纲、目录和受影响的章纲，并在本 progress 文件记下触发证据、决定、影响章节与未结问题。

## 新主线的当前事实与交接

- 新项目入口：[多轮客服流程建议项目](../projects/customer-support-workflow/README.md)。研究证据：[ABCD 数据集来源与任务结构](../research/book-25-abcd-workflow-dataset-evidence-2026-12-03.md)。
- 官方仓库固定到 commit `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`。主数据文件大小 36,985,084 字节，SHA-256 `2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15`；解压 JSON 为 121,548,569 字节。数据存于 `/tmp/book25-abcd-v1.1.json.gz`，没有放入 Git。
- 2026-12-03 本地首轮结构审计：train/dev/test 对话数为 8,034/1,004/1,004；逐轮数为 176,434/22,380/22,169；平均轮数为 21.96/22.29/22.08，最长对话分别 75/65/56 轮；convo_id 在三个 split 间两两无交集。
- 每段对话字段含 `scenario`、`original`、`delexed`；scenario 有 `flow`、`subflow` 等 gold 字段，禁止未经可见性审查就作为输入。delexed 逐轮 targets 包含多任务监督；`retrieve_utterance` 轮有 100 个候选。可复用审计脚本已新增，首轮审计报告随项目保存。
- 数据转换口径已核实：锁定 JSON 的原始 `targets[1]` 非空值只有 `retrieve_utterance`、`take_action`；固定 revision 的官方 `utils/process.py` 在 CDS 转换时会为每段对话追加一个终止样本，复制末轮 targets 后设 `targets[1] = end_conversation`、`targets[4] = -1`，并使用完整对话作为上下文。因此原始 target 统计与转换后 README/ontology 的三类选项不矛盾；10,042 段对话对应 10,042 个派生终止样本。此结论来自固定 revision 源码阅读，尚未运行/复现官方训练代码。
- 后续审计与结构弱基线结果见下方各轮续记。最新已核实 `targets[0]` 的 55 类子流程标签、固定指引目录交叉表、子流程分类器和 KB 严格序列前缀参照；raw `next_step` 仍只作管道诊断。2026-12-04 又冻结一条有限实验合同：在 gold `take_action` 的 customer-context 行上，以 30 类全局 action name 做条件式记录复现；TF-IDF + LinearSVC 的 dev accuracy/macro-F1 为 83.33%/0.8030，角色标记与纯文本几乎持平。它不是端到端预测或菜单建议模型。菜单建议仍缺已审状态边和重试/终止合同；tokenizer 值映射、语义近重复、端到端 gate 串联、SFT 和服务仍未完成。旧银行项目结果不沿用。
- **最新交接（2026-12-07）：** train/dev 最长决策前缀归一化精确重复为 0；字符/词 n-gram 队列覆盖 11 个 dev 前缀，18 条检索记录合并为 12 个 train/dev 候选对，均已人工复核。10 对主要是 FAQ/答案、检索或排障话术复用；用户名找回与订阅续费两对像同任务脚本家族，但没有父案例 ID 可确认。新增来源 scenario 子对象精确哈希：完整 scenario 0/1,004、personal 54/1,004、order 0/1,004、product 886/1,004；不证明 split 泄漏或指标受影响。当前已有 v0.1 四条加 v0.2 五条合成挑战草案，均无金标且资格关闭；005–009 专门补齐 899/900/901 秒、账户不匹配和缺时间戳的边界，15 分钟是假设变量。挑战集评估、语义改写、业务状态边及客服建议任务合同仍未完成，SFT 不启动。下一步按决策记录契约分别写 raw-event 与 challenge-policy 参考记录，审计 001–009 的输入/事实/状态 lineage；之后再按失败证据决定语义近邻是否值得深入。不要用 test 选型。

## 本次跟进记录：企业复杂度提醒与标签转换审计

- 用户再次明确：企业项目数据通常远比公开集和论文数据集混乱、复杂。这个提醒作为第 25 册的长期约束保留：公开数据只提供可复现起点；后续通过可追溯的难例、字段变化、规则版本和角色/垂域知识逐项引入复杂度，先验证它制造了什么问题，再决定方法，并在每个决策门后重审目录。模拟案例不能冒充企业生产事实。
- 数据审计脚本现位于 `projects/customer-support-workflow/scripts/audit_dataset.py`，汇总报告在 `projects/customer-support-workflow/reports/dataset-audit.json`。脚本只输出结构统计，不打印对话文本或场景个人值；空 target 与 target 位置缺失分开统计，并记录每段对话末轮的 speaker。
- 锁定 JSON 的原始 `targets[1]` 逐轮计数：train 为 `retrieve_utterance` 75,985、`take_action` 29,190、null 71,259；dev 为 9,600、3,684、9,096；test 为 9,544、3,608、9,017。三个 split 的 null 均与 customer 轮数一致。原始文件里没有 `end_conversation` 非空 target。
- 官方转换代码解释了原始/派生口径：CDS 转换器每段对话追加终止训练样本，保留完整对话上下文，改写 next-step 和 utterance-rank 标签。该样本沿用原始末轮 `turn_count`。本地末轮 speaker 计数为 train/dev/test 的 agent 6,160/761/753 段；这些对话会同时产生末轮 agent 样本与终止样本，共享 `(convo_id, turn_count)`。官方评估按数组行评分、按对话和 turn_count 分组排序；这不表示官方实现有错，但我们自己的样本导出若只用这对字段作唯一键会碰撞，需增加 `sample_id` 或 `sample_kind`。后续任务合同要明确复现官方 CDS 还是采用自定义协议，并分别报告原始对话、原始轮和派生样本。
- 已在第 2 章、第 3 章正文及对应章纲中区分 raw target 与 CDS 派生终止样本；项目 README 和 research 记录补上官方固定 revision 的源码依据。README、BOOK_SERIES、ROADMAP 已切换到新主线；移除了旧 BANKING77 第 3、4 章正文副本，银行项目代码和历史记录仍留作历史材料。
- 已重跑数据审计脚本，固定文件字节数和 SHA-256 与此前记录一致。ABCD baseline、训练和服务均未运行；本次没有运行测试套件，也未改 `plan.md`。

## 本次继续记录：CDS 样本展开、值映射与结构弱基线

- 为完成“raw turn 与转换后 CDS 样本分开审计”，扩展 `projects/customer-support-workflow/scripts/audit_dataset.py`：增加标签类型/动作和值 arity、候选 rank 范围、turn_count 完整性、original/delexed 对齐、完整 delexed 对话精确重复、ontology 值域近似审计、源代码逻辑重建的 CDS 行数/键碰撞，以及 train→dev 的 `next_step` 多数类和上一角色启发式。报告不输出对话文本、scenario/target 值或对话文本哈希；ontology 固定到 commit `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`，SHA-256 `2e1c1d763518ba084ada7f7bc8b54f0b489c81da3b170875cf9340891e06524c`。
- 固定 revision 的 `CDSProcessor` 不只给每段对话加一条 terminal 行：普通 agent/action 决策各形成样本；`verify-identity` 和 `validate-purchase` 的三个 value 会按循环顺序扩成三行；终止样本用完整历史。源码逻辑重建的样本行数 train/dev/test 为 `122,969 / 15,512 / 15,368`，不是本地运行官方 processor 的结果。以 `(convo_id, turn_count)` 为键的重复组为 `11,222 / 1,389 / 1,384`；冲突来源包括多值动作的同 turn 三行和终止样本复用末轮键。位置没有进入官方 feature，项目表应使用独立 `sample_id`，并额外保存源轮、样本类型和可恢复的位置元数据。
- 当前 `--use-intent` 被固定版参数定义称为 oracle intent，默认关闭；源码把当前 gold intent 拼入历史，只可作为单独的 oracle 消融。固定版加载器还将非枚举实体标记加入 tokenizer；值标签走枚举匹配或历史实体复制，未映射值为 `-1`，训练损失和评估忽略这类值。静态文本扫描还不能复现 tokenizer/100-token 截断；train/dev/test 的值项有 `1,968 / 246 / 256` 项未匹配到枚举或允许 marker，视为待核而不是错误标签。
- 结构完整性：完整 delexed 对话在各 split 内和跨 split 没有精确重复；turn_count 无重复/非递增，空轮文本计数为 0；original/delexed 轮数和 speaker 序列一致，但约 87% 逐轮文本字面字符串不同。精确重复审计没有覆盖近重复和共享模板。
- `next_step` 的 train→dev 多数类 baseline 在 raw agent/action 事件一行一票口径是 `72.25% / 72.27%`；上一角色规则是 `66.27% / 66.43%`。按 CDS 多值动作展开、排除 terminal 行时，多数类结果是 `66.11% / 66.17%`，上一角色规则是 `61.36% / 61.55%`。这是数据结构脚本的固定弱基线，不是模型训练/完整 CDS 指标；未运行规则动作表、检索、TF-IDF、LLM 或 SFT。
- **test 访问说明**：探索审计在 test 上评估了 raw-event 上一角色固定启发式，结果 `66.18%`；后续结构报告也对 test 执行了汇总型 action 文本/target 词元重合筛查。没有据 test 选择方案或阈值。test 已不应称作完全盲测；后续候选比较仅用 train/dev，如需真正盲的最终挑战评估，另建来源标记完整的挑战留出集。
- 已据这些事实修订第 2–4 章正文、对应章纲、读者目录和项目 README；`research/book-25-abcd-workflow-dataset-evidence-2026-12-03.md` 追加了官方源码与 ASAPP 任务说明博客的支持范围。未改总纲和 `plan.md`：目前证据改变了数据/样本口径与第四章教学顺序，尚不足以冻结主任务或改变整册范围。
- 当前交接：固定 tokenizer mapper 的有效值分母已复放；raw train/dev 决策样本、action-name 分类基线、子流程识别/指引定位和 KB 序列参照均已有实际产物。十条候选状态边仍待业务审核，完整菜单建议任务和语义近重复/模板边界未冻结。

## 最新工程状态：2026-12-04

- 第六章正文与章纲已按当前真实产物重写，题为“把多轮对话变成可追溯的监督样本”。章节区分 105,175/13,284 条 raw train/dev 决策样本、源码重建的 122,969/15,512/15,368 条 CDS feature 行，以及 29,860/3,747/3,744 个候选值槽；说明 tokenizer replay 的有效分母 27,874/3,501/3,488 和 `-1` 忽略数 1,986/246/256。
- tokenizer 审计固定 `google-bert/bert-base-uncased` revision `86b5e0934494bd15c9632b12f734a8a67f723594`、Transformers 4.48.3、Tokenizers 0.21.4；这只是本项目的可复现 mapper 配置，上游 CDS 未固定该模型 revision。test 的统计仅作描述，不能称为盲测。
- 本轮同步第二章的旧分母口径、第三章章纲和第四/第五章章纲、两份目录及研究证据链接。挑战样本章节只定义隔离与 lineage 合同，尚未生成新样本。未改 `plan.md`。
- 下一步：先完成人工业务审核所需的来源边代表项和语义近重复/模板审计，再决定 raw event 复现与菜单建议哪个作为后续主路径；按结果重审第六至第九章。不得因为样本导出已完成就默认启动完整策略 SFT。

## 本次继续记录：字段可见性合同与多值位置缺失

- 逐段核对固定 revision 的 CDS 特征构造后，新增 [`projects/customer-support-workflow/reports/field-visibility-contract.md`](../projects/customer-support-workflow/reports/field-visibility-contract.md)：决策输入暂只取目标 agent/action 之前的 `delexed` 历史；gold `flow/subflow` 与当前目标结果只作标签/离线分析；`personal/order/product` 尚未逐字段核实可见时点，首轮禁用。固定版 CDS 在样本生成后追加当前 action 的原始 `delexed.text`；`convert_example` 再移除 speaker 前缀，官方特征没有明确角色 token。target action/value 不会单独拼入文本，但 action text 可能与本轮标签词面重合，是否代表未来历史中的有效状态要继续核验。
- 新发现一项固定版源码实现限制：`CDSProcessor` 对 `verify-identity`、`validate-purchase` 的多值循环计算了位置化 `action_name`，但调用 `collect_one_example` 时仍传原始 `targets`，该变量未进入样本 feature。因此位置可由循环顺序恢复，不能声称官方模型输入/标签明确编码了该槽位位置。项目自己的样本导出应使用 `sample_id`，另保存 `sample_kind`、源轮和可恢复的 `value_position`。这来自官方固定 commit 静态代码阅读，不是模型复现实验。
- 已修订数据审计脚本和 JSON 报告，显式记录“位置由审计按循环恢复、未保存在官方 feature”的边界，并增加 action 轮文本与同轮标签的词元序列重合筛查（只输出汇总；不是官方 tokenizer 或语义泄漏结论）；新增字段合同链接，并同步修改第 2–4 章、对应章纲、项目 README 与研究证据。章节引用直接指向固定 revision 的 `process.py`、`arguments.py`、`load.py`、`main.py`/`evaluate.py` 及本地汇总报告。
- `convert_example` 还会移除历史项中的 speaker 前缀，因此上一角色规则读到的是数据元信息，不是官方模型 token 输入。action 轮 text 与同轮 value target 的词元序列重合计数为 train/dev/test `10,883/29,753`、`1,403/3,736`、`1,383/3,729`；这只表示下一时点的原 action 文本可能带有值线索。当前 action 样本是在追加该文本前构造，且词面命中不等于语义泄漏，须核实决策时可用性。
- 值映射未精确重放：当前环境没有 `transformers`/tokenizer 依赖，官方映射还受 tokenizer token 过滤和动作相关的末尾上下文截断影响。静态扫描中未匹配的 `1,968 / 246 / 256` 仍是待核目标，不是坏标签结论。后续可在固定依赖的受控环境补齐 tokenizer，再计算有效分母；在此之前不把值准确率主任务冻结，也不进入第 5 章模型选型正文。
- 下一步：分析 train/dev 的语义近重复和模板交叉；之后选择并实现一条窄主任务（优先在 `next_step`、动作决策或回复候选之间依据可见字段与错误分布决定），补充可复现规则/轻量 baseline，再用结果重审目录。暂无足够证据重排全书；真实企业复杂度远高于 ABCD 公开集的用户约束继续有效。

---

## 旧方案历史记录：银行客服工单分流（已被上述决定取代）

- 日期：2026-12-03
- 用户要求：启动第 25 册，内容完全围绕实际项目，采用实战角度，不按学术综述组织。
- 原有交接：未找到第 25 册现有正文、总纲、大纲或专属 progress 交接；本轮按新书启动执行。
- 当前阶段：01 书册定位完成；02a 全册目录及 12 章详细大纲完成；02 已完成前四章初稿。项目数据下载/哈希校验/审计、固定验证切分、传统基线、主要错分汇总、意图目录生成和人工复核路由合同已实际运行。
- 研究入口：[第 25 册实战项目研究记录](../research/book-25-bank-routing-posttraining-evidence-2026-12-03.md)

## 项目选择与定位

选定“银行客服工单意图分流”作为一条主线：接收一条消息，预测白名单中的意图标签，由业务配置映射到人工队列；不确定、非法或越界输出交给人工复核。系统不处理账户数据，不给金融建议，不执行转账、退款或冻结，也不自动向客户回复。

复现数据选用 PolyAI 发布的 BANKING77。官方数据卡给出英语单域、13,083 条、77 个意图、10,003/3,080 train/test 和 CC BY 4.0；采集过程与部分局限未充分披露，因此项目明确标为公开工程练习，不冒称企业生产数据。Qwen3-0.6B 是小模型候选，不预设是最终选择；质量、显存、时延和成本都待同条件本地实测。

项目先建立多数类/规则、TF-IDF 线性分类和基础模型候选基线。只有基线留下业务上重要、且可能由监督训练改善的缺口，才进入 SFT/LoRA；若传统模型已达标，不训练也可以是正式交付结果。当前分类任务没有回答偏好或在线奖励，DPO、RL 和继续预训练不列为默认工序。

## 已创建内容

### 书册设计

- 写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/总纲.md
- 同目录目录.md 与 12 份章节大纲

### 实际书稿与项目入口

- book-25-vertical-post-training/简介.md
- book-25-vertical-post-training/目录.md
- book-25-vertical-post-training/chapters/01-项目目标与验收.md
- book-25-vertical-post-training/chapters/02-数据来源许可与版本.md
- book-25-vertical-post-training/chapters/03-意图目录与路由合同.md
- book-25-vertical-post-training/chapters/04-不训练基线与训练决策.md
- projects/bank-support-ticket-routing/README.md
- projects/bank-support-ticket-routing/src/bank_routing/data.py 与 baseline.py
- projects/bank-support-ticket-routing/src/bank_routing/catalog.py 与 routing.py
- projects/bank-support-ticket-routing/configs/intent-catalog.json 与 routing-policy.json
- projects/bank-support-ticket-routing/reports/baseline-validation.json 与 baseline-validation-per-class.csv

### 研究和记录

- research/book-25-bank-routing-posttraining-evidence-2026-12-03.md：仅保存外部发现的技术事实与来源证据。
- 本文件：保存定位、结构、执行状态和后续交接。

## 书系边界决定

- 第三册已有 Hugging Face SFT、LoRA/QLoRA、DPO 与评估实战；第 25 册的增量是固定业务系统的端到端交付，不重写独立算法实验。
- 第五册承担通用训练流程与后训练方法；本册只实现分流项目需要的 SFT 路径和决策。
- 第七册承担通用评估；本册聚焦本项目的发布判断。
- 第九册承担一般数据治理；本册覆盖当前数据源和企业接入入口。
- 第六册/第二十四册承担推理服务/引擎；本册只做受控业务 API。
- 第十八册等讲客服 Agent 和动作执行；本项目停止在意图分流、人工队列与复核。

## 待完成工作

1. 第三章已从 manifest 生成 77 类意图目录，当前目录版本为 `banking77-9d081458-intent-600f56a368bb`；每类的业务定义、近邻、负责人和审批仍待业务方填充。`routing-policy.json` 保持 draft，队列为空、自动路由关闭；当前示例对 `card_arrival` 返回 `manual_review / intent_definition_unapproved`。路由模块只返回决策，不连接真实工单系统。
2. 第四章已把验证错分汇总写入 `baseline-validation.json`。共 109 条错分，出现最多的一对为 `top_up_by_bank_transfer_charge → top_up_by_card_charge`，计 3/11 条该真实类别样本；抽查的三条验证文本均未明确说资金来自银行卡还是支付卡，需业务方确认类别边界。由于业务门槛和标签定义均未确认，当前决定暂不启动 SFT；基础模型候选还没有固定 revision/运行栈，未填入比较结果。
3. 本轮验证集结果：majority accuracy 0.0190 / macro-F1 0.0005；TF-IDF + LinearSVC accuracy 0.8910 / macro-F1 0.8914 / weighted-F1 0.8909。Python 3.12.9、scikit-learn 1.9.1；本地约 1.07 秒拟合时间和约 0.035 秒验证批次预测时间，不代表线上单请求延迟。官方测试集被数据完整性审计读取，但未参与训练、模型选择、阈值选择或模型指标计算。可复核报告位于项目 `reports/`。
4. 数据固定到 PolyAI `task-specific-datasets` commit `9d081458ff52e53cf7e848f414e6e9344e4e6696`，文件 SHA-256 与许可入口在 `projects/bank-support-ticket-routing/configs/banking77-source.json`。审计未发现精确文本重复或训练/验证、训练/测试交集；未检查语义近重复。
5. 仍需在后续章节完成模型/运行环境比较、监督样本准备、训练与恢复、业务门槛验证、项目级服务接口、灰度/回滚和企业数据接入；公开 benchmark 结果不作生产结论。
6. 已同步 README、BOOK_SERIES、ROADMAP 和 PROJECTS 项目索引；`plan.md` 保持书系总纲，不追加执行日志。后续随章节实施继续更新导航；全书完成后按模块 05 沿主路径验收。

## 本轮第三章代码记录

- 新增 `catalog.py`，从已校验 manifest 的 `official_train_raw.class_counts` 生成带完整源 revision 和内容哈希版本的 77 类目录；同源版本重生成时保留评审字段，不自动编造业务定义或队列。
- 新增 `routing.py`，校验请求 ID、模型 revision、意图白名单和审批/阈值策略；未知、未审批或低分情况默认返回人工复核。结果包含目录版本和路由配置 SHA-256；通过策略时也只返回 `queue_suggestion`，不产生外部副作用。
- 运行 `uv run --frozen --offline --cache-dir /tmp/uv-book25-cache python -m bank_routing.catalog`：77 类生成成功，77 类均待业务评审。
- 运行 `uv run --frozen --offline --cache-dir /tmp/uv-book25-cache python -m bank_routing.routing --request-id demo-request-001 --model-revision contract-demo-model --intent card_arrival`：返回 `manual_review`，原因 `intent_definition_unapproved`。验证范围只覆盖当前人工回退路径；没有已审批的映射/阈值可供自动建议路径运行。
- 数据流水线 manifest 文案已更正：测试集只用于数据完整性审计；baseline JSON 重新生成并记录同一边界。未运行测试套件。

## 第四章：基线错误与训练门

- 新增 `top_confusions()`，从固定验证集实际预测中统计“真实标签 → 预测标签”的错分计数、真实类分母和占总错分比例；聚合报告不保存客户文本。
- 运行 `uv run --frozen --offline --cache-dir /tmp/uv-book25-cache python -m bank_routing.baseline`，结果仍为多数类 accuracy 0.0190 / macro-F1 0.0005 / weighted-F1 0.0007，TF-IDF + LinearSVC accuracy 0.8910 / macro-F1 0.8914 / weighted-F1 0.8909；验证集错分 109 条。
- top confusion 是 `top_up_by_bank_transfer_charge → top_up_by_card_charge`，3 条/该类 11 条。额外按验证切分重跑同配置分类器并人工查看该错分样本，看到 `transfer` 费用语句没有稳定说明资金来自银行卡转账还是支付卡；这是公开数据切分上的观察，需业务方核类别边界，不能据此声称 SFT 能解决。
- 基础大模型尚无固定 revision、提示模板与运行栈，本章明确不填假设分数；业务验收阈值、标签 owner 和真实队列均未确认，故当前工程决策是暂不启动 SFT。
- 更新第四章正文、项目 README、书系目录、README/BOOK_SERIES/ROADMAP/PROJECTS 和本交接；未改 `plan.md`。

## 后续恢复入口

下次继续第 25 册时，先读 `写作规范/00-恢复速读版.md` 和本交接顶部的“最新方向决定”，不要从下方旧银行方案恢复。当前有效设计是 `写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/` 的 ABCD v0.1；项目入口是 `projects/customer-support-workflow/README.md`。首个 raw `next_step` 样本合同、TF-IDF 对照和按历史角色/上下文长度切片的聚合错误报告已落地；下一步人工复核代表错例、复核 tokenizer 值映射与语义近重复，并实现规则/状态机参照。完成这些证据后再判断第 5–9 章是否改序或缩小；未有证据前不进入基础大模型或 SFT。真实企业复杂度远高于公开集这一提醒是长期约束；每到数据、基线、难例和服务决策门都要回看目录，按证据修订。

## 本次继续记录：决策前缀样本与首个可学习基线

- **项目实现：** 新增 `projects/customer-support-workflow/scripts/build_decision_samples.py`，从固定 ABCD JSON 生成 raw agent/action 决策样本；每行一个原始事件，唯一 `sample_id` 按 source commit、split、convo_id、源轮次和 speaker 稳定计算。文本特征严格截止当前决策轮之前，分别导出无 speaker 的 `text_only` 和保留历史角色标记的 `role_tagged`。脚本只接受 train/dev，且拒绝将含对话内容的样本写入仓库路径。
- **样本复核：** 运行该脚本后 train/dev 为 105,175/13,284 行，`retrieve_utterance` 为 75,985/9,600，`take_action` 为 29,190/3,684，与此前 raw target 审计一致。agent 事件全部对应 `retrieve_utterance`，action 事件全部对应 `take_action`；target-event speaker 是发生后的结果元数据，不是模型输入。任务因此严格限定为从历史预测下一条记录为客服发言还是动作，不包含独立结束判断。导出 gzip JSONL 与 manifest 存在 `/tmp/book25-decision-samples/`，没有提交到 Git。
- **依赖环境：** 新增 `projects/customer-support-workflow/pyproject.toml` 与 `uv.lock`，固定 Python `>=3.12`、NumPy 2.5.5、scikit-learn 1.9.1；用 `uv lock --project projects/customer-support-workflow --offline --cache-dir /tmp/uv-book25-cache` 与 `uv sync --project projects/customer-support-workflow --frozen --offline --cache-dir /tmp/uv-book25-cache` 建立环境。项目 `.gitignore` 排除 `.venv/` 和样本/预测工件。
- **基线实验：** `baseline_next_step.py` 使用词级 1/2-gram TF-IDF（`min_df=2`、最多 200,000 特征、sublinear TF、float32）+ `LinearSVC(C=1.0, class_weight=None, max_iter=5000, random_state=0)`。向量器只在 train fit；在 dev 对比同一行与标签的 text-only 和 role-tagged 输入。环境为 Python 3.12.9 / scikit-learn 1.9.1。
- **实测结果：** train 多数类基线 dev accuracy/macro-F1 = `72.2674% / 0.419507`；text-only = `78.3499% / 0.736505`；role-tagged = `79.6748% / 0.750167`。role-tagged 对 `take_action` 的 precision/recall/F1 = `0.6273 / 0.6580 / 0.6423`，错分矩阵 true 行 / predicted 列为 `[[8160, 1440], [1260, 2424]]`。角色标记比 text-only 高 1.32 个百分点 accuracy、0.013662 macro-F1；只是一次固定 dev split、固定配置的局部观察，没有重复切分或显著性检验。
- **本地计时：** 最终报告这次运行的 text-only 向量 fit-transform 15.396s、分类器 fit 5.497s、dev transform+predict 2.046s；role-tagged 分别 15.704s、5.355s、2.131s。不同运行的向量化耗时略有波动；机器运行时间只作本地复现记录，不代表生产吞吐或单请求延迟。
- **结果边界：** 当前任务只预测 raw 事件里出现的 `retrieve_utterance` / `take_action`，没有包含 CDS 额外构造的 `end_conversation`，也没有评估动作/值、规则/检索、大模型或 SFT。上下文采用完整历史，未对齐官方 tokenizer/截断；test 未参与本次样本导出、拟合或比较，但它此前已用于固定 speaker 诊断，不能叫盲测。聚合报告在 `projects/customer-support-workflow/reports/next-step-text-baseline.json`，不含对话正文；dev ID 与预测另写在 `/tmp/book25-decision-samples/dev-predictions.jsonl`。
- **误差切片：** 用 train 中 `context_turn_count` 的四分位边界 `5/11/17` 分 dev；role-tagged 各组 accuracy/macro-F1 为 `88.28%/0.8197`、`77.34%/0.7589`、`74.89%/0.7016`、`77.56%/0.6990`。最长组 accuracy 较 12–17 轮组回升，但 macro-F1 仍低；长度相关但不是单调因果。按历史最后 speaker 的切片也写入基线报告。target-event speaker 和标签一一对应，所以只作标注映射完整性检查，不用它做性能切片，避免把输出元数据误当成输入特征。
- **目录重审：** 依据轻量模型与错误切片证据，修订第三、四章正文、04 章纲、书稿目录和设计目录的第四章说明。决定保留项目主线与第 5–9 章暂定顺序；当前结果只证明该窄标签可被文本基线部分学习，尚不足以支持基础大模型/SFT 选型或项目验收。第 5 章先处理人工错例复核及规则/状态机基线，后续结果再决定是否更改章节范围/顺序。
- **研究和验证：** 新增 `research/book-25-sklearn-text-baseline-evidence-2026-12-03.md`，记录 scikit-learn 1.9.1 官方 API 对 TF-IDF 拟合/变换边界与 `LinearSVC` 稀疏输入的支持范围。项目脚本已在固定 ABCD 数据与本地锁定环境中完成样本导出和两次 train→dev 运行；报告只含聚合指标与切片，不含对话正文。已运行 `py_compile`、Markdown 本地链接检查和 `git diff --check`；未运行测试套件、训练大模型或访问模型测试集。
- **下一步：** 人工抽样复核两类 dev 错误，确认词面、历史状态、标签/任务边界等根因；核查 tokenizer 值映射与 train/dev 模板近重复；实现确定性规则/状态机参照。只有这些结果确定主任务缺口后，才重审第 5–9 章后续结构及训练门。

## 本次继续记录：dev 错例复核与策略上下文重审（2026-12-04）

- **外部研究：** 新增 `research/book-25-next-step-policy-context-evidence-2026-12-04.md`。重读 ABCD 原论文、固定 revision 的 README/guidelines/KB，并查阅 ASAPP 工程师对客服下一步推荐目标设计的复盘。外部材料支持“客服下一步需要历史动作与 policy/guidelines 上下文”及“预测历史行为的代理目标可能偏离推荐用途”这两个一般工程观察；它们不证明本地标签错误，也不代表本项目实验。
- **可复现选样：** 新增 `projects/customer-support-workflow/scripts/sample_dev_errors.py`。按 role-tagged 错分方向 × train 确定的 4 个历史长度组（边界 5/11/17），每格按 `SHA256(sample_id)` 固定取 2 条，共 16 条。脚本只输出 ID 和元数据，并拒绝写入仓库路径；含对话文本的源样本留在 `/tmp`。
- **人工复核记录：** 新增 `projects/customer-support-workflow/reports/dev-error-review.md`，保存 16 个稳定 sample ID、抽样口径、逐例简要观察和边界，不含对话正文。复核未查看目标事件正文或 test；之后只用 `scenario.flow/subflow` 做离线流程归类，未用作输入。样本呈现两种值得验证的现象：用户刚补信息时动作/回复分界依赖当前流程；已有查询或排障动作后，需要区分“当前仍执行”与“已进入回复/收尾”。这只是单人小样本诊断，不能估计根因比例；没有 SME 审核，也未发现可确认的标签错误。没有做单样本 SVM 特征贡献分析，因此不把词面观察说成预测因果。
- **结构查表基线：** 新增 `scripts/baseline_speaker_transitions.py`，仅用 prior speaker 序列构造最长已见后缀查表，未见后缀回退至短状态；从 train 学习多数标签，在 dev 对 `K=1..8` 全量报告。脚本核对 train/dev 行数与 manifest 一致，并将固定来源 commit/hash 写进报告；训练/dev 为 105,175/13,284 行，test 未读取。accuracy 在 K=1/2/3/4/5/6/7/8 时为 72.2674%/72.2674%/72.2674%/72.5534%/72.9449%/73.1858%/73.1783%/73.1030%；macro-F1 为 0.419507/0.419507/0.419507/0.469992/0.524434/0.526360/0.533782/0.549463。K=8 有 7,460 个训练 suffix 状态，仍低于 role-tagged TF-IDF/SVM 的 dev macro-F1 0.750167。结果只是角色结构诊断，不读取文本、guideline、scenario 或当前 target，也不是业务状态机。可复现实现与全量分层指标在 `scripts/baseline_speaker_transitions.py` 和 `reports/speaker-transition-baseline.json`。
- **任务决定：** 当前 raw `retrieve_utterance`/`take_action` 二分类保留为**数据管道与局部记录转移诊断**，不再作为客服流程建议的候选主任务。依据是它排除了 `end_conversation`、不输入 guidelines/流程状态、不输出具体合法动作和值；错例仅支持把任务合同列为下一处攻关点，不支持直接换更大模型或 SFT。进入模型/运行栈选型前，先确定 policy-conditioned 输入/输出、如何端到端推断 subflow、终止事件协议、动作和值评估口径。gold `scenario.flow/subflow` 只可用作监督或单独标记的 oracle 上限，不能进入端到端输入。
- **目录复审结果：** 暂不重排第 5–9 章整体顺序；因错误证据改变了第五章的进入条件，更新第三章 3.4、第四章 4.2/4.5/4.6、第五章 5.1/5.2/5.5 的设计说明及两份目录摘要。第五章需先过任务/知识输入合同和规则/指引路线审查，再选模型。是否扩写 task contract 或改第六至第九章重点，等 policy-aware 规则/检索对照后再决策。
- **正文和项目资料：** 更新第三章、第四章正文，项目 README、第三/四/五章设计大纲、设计目录与读者目录；新增 review report、transition JSON、两个实验脚本及 research 证据。未改 `plan.md`，未将原始数据、guidelines、KB 或对话内容写入 Git。
- **下一步：** 回到第三章冻结对齐人工客服建议用途的 policy-conditioned 合同；审查固定版 guideline/KB 如何与允许的在线输入关联，区分端到端路径和 gold-subflow oracle 上限。随后实现明确标注输入条件的 policy-aware 规则/检索对照，再决定模型路线。值映射未匹配项和语义近重复审计仍待做；暂不启动 SFT，test 继续不用于选型。

## 本次继续记录：55 类子流程到固定指引目录的首轮链路（2026-12-04）

- **标签与场景字段审计：** 新增 `projects/customer-support-workflow/scripts/audit_policy_catalog.py`，只遍历 train/dev 分支核对 `targets[0]`、`scenario.flow`、ontology 和 guidelines。数据文件为单一 JSON 对象，解析时会载入完整文件；本审计只遍历 train/dev，未检查或评分 test 标签。train/dev 分别有 176,434/22,380 个原始轮次；每个对话内 `targets[0]` 均保持同一标签、覆盖 55 类，且标签属于该对话 flow 的 ontology 子流列表。
- **禁止把场景代码误作在线标签：** train/dev 的 `scenario.subflow` 各有 96/94 种生成场景代码，不能与 55 个 intent 字面等同。train 中 6,294/8,034 段对话场景代码与 target 标签完全相同，1,712 段是带后缀变体，28 段名称不同；dev 对应 789/1,004、214、1 段。线上 baseline 只从决策前缀预测 `targets[0]`，不读取 scenario。
- **指引 crosswalk：** 新增 `configs/intent-guideline-map.json`，显式连接固定 ontology 的 55 个 `(flow, intent)` 与固定 guidelines 的 55 个叶节点；新增 `reports/policy-catalog-audit.json` 记录来源哈希和覆盖检查。脚本核验每个 ontology 对、每个 guideline 叶节点都只出现一次。它只保证目录查表覆盖，不表示政策已获业务批准或模型已遵守策略。
- **开场行门控：** 扩展 `build_decision_samples.py` 记录 `prior_customer_turn_count` 和 `targets[0]`。train/dev 原始 agent/action 决策分别为 105,175/13,284 行；其中历史已有 customer 发言的行是 98,000/12,373。其余 7,175/911 行没有客户请求上下文，因此在本轮子流程训练/评分中排除，不让模型为开场白硬猜 intent。所有 train/dev 对话都仍至少有一个合格决策点。
- **实测基线：** 新增 `scripts/baseline_subflow_guideline.py`，在合格前缀上用同一词级 1/2-gram TF-IDF + `LinearSVC` 比较 text-only 和 role-tagged。text-only 的 dev 决策点 accuracy/macro-F1/top-3 为 `88.9922% / 0.864003 / 95.2881%`；每段对话首个合格决策点为 `77.1912% / 0.744552 / 84.6614%`。role-tagged 分别是 `88.9356% / 0.862045 / 95.2800%` 与 `77.3904% / 0.748637 / 84.4622%`。长对话贡献更多决策行，故正文同时报告首个合格决策点；本次没有稳定证据说明显式角色标记更好。top-3 衡量目标 intent/映射指引叶节点是否落在前三名，不评估指引文本质量或动作合法性。
- **错误与结论：** 主要 dev 子流混淆包括 `promo_code_invalid`↔`promo_code_out_of_date`、`status_due_amount`↔`status_due_date`、`out_of_stock_general`↔`out_of_stock_one_item`；这些错误会定位到不同 guideline，但还没有计算错误路由后的建议损失。当前确认“基于前缀识别 intent 并查到固定指引叶节点”可跑通；尚未确认下一动作、值、策略顺序、人工回退和结束状态正确。因此 55 类分数不能写成完整客服建议效果，也不触发 SFT 门。
- **目录复审与同步：** 修订第三章正文/章纲、第四章正文/章纲、第五章章纲及两份目录；第四章职责仍是基线复盘，raw `next_step` 保留为管道诊断，新增的子流程—指引路由作为候选组件。第 5–9 章整体顺序暂不改；下一章先比较 policy-aware 状态/动作规则、指引检索和无上下文/低把握回退，再判断模型路线。同步更新项目 README 与字段可见性合同，未改 `plan.md`。
- **后续待办：** 核对 guidelines/KB 中动作序列、前置条件与在线可见性；实现不输入 gold scenario 的预测 intent→动作状态规则参照，并把 gold-subflow 规则结果单列为 oracle。并行完成 tokenizer 值映射有效分母、语义近重复和模板审计。未运行 test、模型训练/SFT、服务、测试套件；未提交数据、guidelines、KB 或对话文本。

## 本次继续记录：KB 严格动作序列参照与失配门（2026-12-04）

- **来源交叉核对：** 扩展 `audit_policy_catalog.py`，核验固定 KB 的 55 个 intent key 与 crosswalk 一致；KB 的 30 种 action 名称与 train/dev 中观察到的 30 种 `targets[2]` 完整相同。报告新增 KB 文件哈希与 action 覆盖，test 标签未遍历/评分。
- **结构化历史合同：** 扩展 `build_decision_samples.py`，在决策样本中增加 `prior_action_names`（仅来自目标决策前已发生 action 轮的 `targets[2]`）和 `gold_action_label`（仅作监督/评估）。规则只读取前者，当前 action 标签不进入该行状态；未来上线需有真实的、可审计的已执行 action 事件日志。history text 分类器不读取这些字段。
- **规则实现：** 新增 `scripts/baseline_kb_action_sequence.py`。对每个 intent 读取 pinned KB 有序 action list；只有 prior actions 严格等于该列表的前缀才建议下一项，否则若序列已完成或历史不匹配则停止自动建议。分别报告 gold target0 的 oracle 参照、text-only/role-tagged intent 预测路线，并串联 role-tagged `next_step` 分类器。预测 intent/top1 是端到端入口；gold intent 单独标 oracle。
- **观测结果：** customer-context dev 有 12,373 个决策点，其中 gold `take_action` 3,684 行。预测 role-tagged intent 的 sequence-only 候选覆盖率为 77.8230%，有候选时动作名准确率 83.9554%，正确动作占全部 gold action 行 65.3366%。串联 role-tagged `next_step` 后，3,863 行被判动作、3,055 行给候选、808 行转人工；候选 precision `55.6465%`，gold action recall `46.1455%`，next-step type + action name exact `72.3349%`，而 next-step type 准确率是 `78.1864%`。其中 reply 只按 `retrieve_utterance` 类型计分，没有预测回复文本/候选 rank。
- **状态与错误：** predicted-role-tagged 路线在所有 eligible decision rows 上有 8,100 个 strict-prefix 可给候选、3,131 个历史 action 不匹配 KB 序列、1,142 个序列已走完。仅看 gold action 行，2,867 个候选、797 个前缀失配、20 个已完成。常见候选/实际动作对有 `try-again → log-out-in`、`search-faq → pull-up-account`、`pull-up-account → verify-identity`。目前不能区分 conditional branch、重复动作、日志/策略版本差异或标签错误，逐例要由策略依据审核，不自动改标签。
- **决定：** 保留 KB strict-prefix 作为保守参照和人工回退触发器，不作为自动建议规则。它经 next-step gate 后候选 precision 为 55.65%，低于接受门槛；raw `next_step` 继续只是局部类型预测。第 4 章现在有数据、分类、动作规则三个阶段；第 5 章进入条件修订为先复核分支/状态差异，之后再考虑模型或训练。第 5–9 章总序暂不改。
- **文稿/项目同步：** 更新字段合同、第三/四章正文、03/04/05 章纲、设计与读者目录、项目 README；报告在 `reports/kb-action-sequence-baseline.json`，无对话正文。新增 rule 脚本；样本正文及逐行错误台账留 `/tmp`。重新执行 policy catalog audit 与 train/dev 样本导出，并完成 KB action set 对照和 dev 规则评估。未更改 `plan.md`、未运行测试套件/LLM/SFT/服务。
- **下一步：** 人工复核 strict-prefix 失配的代表样本与指引文本，先分类为条件分支、重复/可重试步骤、策略/日志口径差异、数据标注待核或人工接管，再做规则状态表示；必要时设计有来源与审核记录的人工/合成分支样本。仍需精确重放 tokenizer 值映射、有效分母与 train/dev 语义近重复；test 不作候选选择。

## 本次继续记录：动作顺序语义复核与评分拆分（2026-12-04）

- **外部来源复核：** 再次核对固定 revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97` 的 README、`guidelines.json` 和 `kb.json`。四个 intent（`credit_card`、`shopping_cart`、`search_results`、`slow_speed`）的任务指引明确允许动作任意排序或要求打乱顺序，同时 KB 文件为它们列出数组顺序。README/论文摘要关于 55 个 intent 和动作序列的描述不能单独证明数组位置对每个 intent 都是强制步骤。对应外部证据追加到 `research/book-25-next-step-policy-context-evidence-2026-12-04.md`；限定为公开数据集任务指引事实，不外推成企业流程。
- **可复现配置和审计：** 新增 `projects/customer-support-workflow/configs/action-order-modes.json`，只登记这四个显式无序 intent 和指引来源位置；其余 51 个 intent 不自动归类成固定有序。新增 `scripts/audit_action_order_modes.py` 与 `reports/action-order-mode-audit.json`，仅读取 dev 的 customer-context gold action 行及 gold intent oracle，不读取 test，不保存文本。以 KB 动作列表作为候选集合，要求目标未执行、历史动作不重复且都来自该集合。
- **局部计数：** 四个 intent 共 283 条 dev gold action 行，209 条满足上述简单无序集合条件，74 条待核。209 条中 strict-prefix 规则有 59 条恰好命中观测动作，87 条拒绝但目标仍可选，63 条给出其他仍可选动作。74 条按互斥优先级分为：gold action 不在该 KB 集合 34 条、历史 action 在集合外 35 条、目标已执行 3 条、历史重复 2 条。该统计只说明严格数组前缀会与一部分无序任务目标不符，不说明其中替代动作质量或建议排序。
- **代表样本与人工判断：** 稳定 ID `6a60128e66d2cc635017b14d538c0c4144259ab10e04e380ed433215a3c58b9e` 展示 `search_results` 在空历史时记录 `log-out-in`，strict prefix 会给出 `try-again`；两者均属于指引动作集。ID `f9f842db233c4112cebafc60cc10395ef10eb564edd2ed034738c9a78da7938d` 展示 `slow_speed` 先发生 `notify-team` 再记录 `log-out-in`，strict-prefix 会因顺序不符转人工，而任务指引明确允许任意顺序。两例使用 gold intent 隔离动作顺序问题；没有 SME 裁定，不能说明生产流程或模型推荐质量。
- **修正旧口径：** `55.65%` 继续是候选 action 与数据中观测 `gold_action_label` 的 exact-match precision，不应写作策略合规率。此前 797 个预测 intent gold action 行 strict-prefix 不匹配是规则假设的输出，不等于 797 个条件分支或政策违规。旧基线状态名从 `history_not_policy_prefix` / `policy_sequence_complete` 改为 `history_not_kb_prefix` / `kb_sequence_complete`，避免把 KB 数组误称为已批准的政策状态机；同配置重跑后主要精度指标未变。
- **任务决定：** 将 `action_order_mode` 作为独立版本化合同字段，区分来源明确的固定顺序、无序集合、条件分支和未决/冲突。把“记录动作 exact match”“是否在允许集合内”与“具体动作排序”分别评估。四个无序流程的本地诊断只检查剩余集合成员关系，不提供排序建议；其他 51 个 intent 尚未审查。74 条待核样本不自动改标签。暂不启动模型/运行栈选型或 SFT，先完成动作语义与有效目标合同。
- **同步：** 更新项目 README、字段可见性合同、第三/四章正文、第三/四/五章大纲、书稿目录及设计目录；新增 `reports/kb-action-order-review.md` 保存聚合结果和稳定 ID，不保存原始文本。未改 `plan.md`。
- **验证：** 在锁定离线 uv 环境中实际运行新动作顺序审计和更新后的 strict-prefix baseline；测试 split 未被读取。新审计结果与人工复核数字一致；全套测试未运行。
- **下一步：** 继续逐项核对剩余 51 个 intent 的 instructions/actions/KB 顺序关系；抽查并分类 74 条集合外/重复历史；再补 action 值、终止状态和允许动作评估合同。随后才决定第 5 章选择规则、检索或模型对照的范围；tokenizer 值映射和语义近重复仍待做。

## 本次继续记录：无序流程集合外动作与重复历史复核（2026-12-04）

- **外部来源补查：** 核对固定 revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97` 的 `ontology.json`。本体把 action 分为 `kb_query`、`interaction`、`faq_policy` 并列出关联 value 字段；它描述全局标注结构，不定义每个 action 对当前子流程是否可推荐、何时发生或能否重试。该事实及边界已追加到 `research/book-25-next-step-policy-context-evidence-2026-12-04.md`。
- **菜单交叉核验：** 在四个明确无序 flow 中，把 `guidelines.json` 的按钮名通过显式人工 crosswalk 映射为 action label，并验证每个指引菜单成员集与固定 `kb.json` 集合完全一致。该 crosswalk 由新脚本固定并逐次校验；不是业务审批。
- **dev 诊断范围：** 仅读取四个无序 flow 中 customer-context gold `take_action` 行，使用 gold subflow oracle 隔离动作合同；共 283 行，test 未读。简单无序集合规则下 209 行有效、74 行有例外。互斥优先级分类仍为目标不在 flow set 34、目标已出现 3、历史重复 2、历史在集合外 35。独立且可能重叠的标志是目标不在 set 34 行、历史有 set 外动作 49 行、目标已出现 4 行、重复历史 2 行；并集 74。49 行包含 73 次集合外历史 action event。
- **具体错误形态：** 34 个集合外目标由 10 种 action label 构成，全部属于固定全局 ontology 且在其他 intent 的 KB 中出现；类型计数为 `faq_policy` 16、`interaction` 16、`kb_query` 2。历史集合外 73 次事件的类型计数为 `faq_policy` 41、`interaction` 31、`kb_query` 1。代表标签包括 `pull-up-account`、`search-faq`、`search-pricing` 与 `record-reason`；回放的目标事件文本显示它们对应账号查询、FAQ/系统检索或记录带值原因等不同事件。对重复事件只确认数据中存在重复和重试轨迹，不推导所有动作均可重复；`make-purchase` 等可能有副作用的标签需独立核对。
- **任务合同决定：** 把动作工作拆成两种待选目标：预测下一条 raw action event，或从当前 flow 已核实的指引菜单里推荐客服操作。前者评估记录匹配；后者要定义菜单外查询/检索事件如何处理。当前无 SME 结论，未改标签、未自动扩大白名单、未静默过滤，也未启动动作排序/SFT。后续章节模型选型等待该目标合同冻结。
- **项目产物：** 新增 `projects/customer-support-workflow/scripts/audit_action_set_exceptions.py` 和聚合 JSON `reports/action-set-exception-audit.json`（只保存计数、revision/hash 与匿名 ID，不保存对话或事件正文）；扩充 `reports/kb-action-order-review.md`、`reports/field-visibility-contract.md` 与项目 README；更新第三、四章正文，以及第三、四、五章设计大纲和读者目录；补固定本体来源说明。`plan.md` 未改。
- **验证：** 锁定离线 uv 环境实际运行新审计脚本；四个 guideline/KB 集合相等检查通过，283/209/74 与此前结果对齐；revision/文件哈希校验通过。`git diff --check` 通过；对 11 个受影响 Markdown 文件检查本地链接与代码围栏均通过。未运行通用测试套件。
- **下一步：** 先在第三章收敛 raw event 与指引菜单建议的目标选择；继续核对其余 51 个 intent 的动作顺序和菜单/事件范围、action value 有效分母、终止状态与重复/重试语义。再看是否需要规则、检索或模型对照；tokenizer 映射与 train/dev 语义近重复仍待完成。

## 本次继续记录：全 55 个 intent 的动作目录与事件范围扫描（2026-12-04）

- **外部研究补充：** 重读固定 revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97` 的 `guidelines.json` 与 ABCD 原论文。论文对全局任务的表述强调各 subflow 对应动作序列；叶节点 task instructions 对四个 troubleshooting flow 明确允许动作任意排序。进一步核对发现 action 对象的 `text/subtext` 还包含字段操作、局部顺序和条件分支；无序 flow 的 `Make Purchase` 仍要求在单个操作内部先收集卡号与有效期，再点按钮。这区分了“动作内部字段步骤”与“多个动作按钮之间的流程顺序”。相关来源和边界已追加到 `research/book-25-next-step-policy-context-evidence-2026-12-04.md`。
- **全量来源对齐：** 新增 `scripts/audit_intent_action_contracts.py`，固定 revision/hash 并核对 55 个 intent crosswalk、每个 `actions[].button` 的显式映射、KB、ontology 和 action-order config。55 个 intent 中，53 个直接按钮集合与 KB 集合完全相同；另外两个 KB 动作只在对应叶节点的嵌套/条件说明中被引用（`refund_status` 的 `update-order`、`manage_pay_bill` 的 `subscription-status`）。另有两个叶节点引用了当前直接菜单与 KB 之外的跨流程动作（`recover_username` → `validate-purchase`、`manage_extension` → `notify-team`）。这些引用按来源层分开记录，不自动扩成无条件菜单。
- **schema 差异：** 有 6 个 action 对象的指引 type 与 ontology action type 不同：3 个 `Promo Code` 在指引中标为 `interaction`、ontology 的 `promo-code` 属于 `kb_query`；3 个 `Enter Detail` 标为 `communication`、ontology 的 `enter-details` 属于 `interaction`。当前只保留为待核 source/schema 对齐问题，不改写来源类型。
- **顺序语义状态：** 四个明确任意排序 flow 保持 `unordered_action_set`。其余 51 个 intent 已做逐项来源初审，仍不设默认固定顺序：其中 45 个叶节点的 instructions/action `text/subtext` 出现顺序语言 marker，6 个没有；marker 可能描述单按钮输入步骤、动作内部交互、条件分支或结束话术，不是全局语义解析结果。因此 51 个 `action_order_mode` 保持 unresolved，后续需把完整动作依赖、可跳过分支和 terminal 条件抽成来源可追踪状态边并审核。
- **dev 事件范围：** 仅读 3,684 条 customer-context gold `take_action` dev 行，使用 gold intent 隔离 per-intent 范围；test 未读，报告不保存文本。以各 intent 的 KB 成员作诊断集合：462 行目标在集合外；534 行历史含集合外动作，共 915 次事件；137 行目标已出现；167 行历史重复；至少命中一项的并集 903 行（24.51%）。这些重叠标志不自动代表错标签或违规。排除范围/重复例外后，2,781 行满足简单集合合同，strict KB array next item 在 2,411 行与观测 target exact match（86.70%）；其余 51 个 intent 为 2,572 个简单有效行、2,352 个 exact match（91.45%）。这些是 raw event 记录与数组项一致程度，不是策略合规率或数组顺序强制性的证明。
- **产物与目录决定：** 新增 `reports/intent-action-contract-audit.json`，更新 `reports/kb-action-order-review.md` 与 `reports/field-visibility-contract.md`、项目 README、第三/四章正文、第三/四章纲要和两份目录摘要。第 5 章模型路线仍需等待 raw event 预测与菜单建议目标、动作范围、分支/重复/终止合同稳定；不启动动作推荐模型或 SFT。未改 `plan.md`，未导入对话文本或目标文本。
- **复现验证：** 用锁定离线环境实际运行 `audit_intent_action_contracts.py`；revision/hash、55 类覆盖、dev 行数、按钮映射与全量统计检查通过。脚本的语言 marker 仅作线索，源码指出其解释边界。接着运行 Markdown 链接/围栏检查和 `git diff --check`；未运行通用测试套件。
- **下一步：** 当前来源矩阵只是待人审的动作节点/引用索引，不是已批准状态机。先把需复核的条件/前置/终止关系转成显式状态边，抽查高频集合外事件；固定 tokenizer 后重放 action value 的真实有效分母；再冻结预测 raw event 还是菜单建议的任务合同。语义近重复仍待完成。

## 本次继续记录：动作来源矩阵、值映射和运行状态审计（2026-12-04）

- **官方实现核对：** 重新查看固定 ABCD revision 的 `utils/process.py`、`main.py` 与 `utils/evaluate.py`。值标签对枚举项查表，非枚举值依赖决策前 token 中的 `<field>` 标记；无效映射会成为 `-1`。官方训练以 `ignore_index=-1` 忽略；CDS 值准确率只统计 `value_label >= 0`。因此 raw target 数或数组 arity 都不是有效评估分母。多值动作位置虽在循环中计算 `action_name`，并未传入 CDS 样本标签。
- **来源矩阵：** 扩展 `audit_intent_action_contracts.py`，生成 `reports/action-state-review-matrix.json`。矩阵覆盖 55 个 intent、229 个直接动作节点和 213 条指引方括号动作引用，保留 menu-array source position、来源 JSON path、指引/本体类型、ontology value fields 及动作顺序模式。引用的 209 条落在直接菜单、2 条指向 KB-only nested action、2 条指向跨流程 action；边只代表 source reference，不表示前置/转移。所有节点的重试幂等与终止条件标成 `not_adjudicated`。
- **dev 值槽诊断：** 修复 `audit_dataset.py` 中未完成的 `audit_action_value_domains()` 及误放在文本重合函数返回后的不可达逻辑，并重新生成 `reports/dataset-audit.json`。按固定 CDS source expansion，dev 有 3,684 个 action event；2,523 个动作有 ontology value fields，对应 3,747 个候选值槽。其中 3,501 个至少有一条静态映射线索、424 个同时命中枚举与 entity marker、246 个没有线索；枚举命中 1,813，marker 命中 2,112，存在重叠。静态 triage 没有执行 tokenizer，所以 3,747 个候选槽不是最终 valid denominator。跨 split 聚合报告 train/dev/test 的 unmapped clue counts 为 1,968/246/256。此次结构性重新汇总包含 test split 的静态数据诊断；没有用 test 选模型或阈值，后续模型迭代仍只用 train/dev。
- **终止与重复事件：** dev 1,004 段对话的 raw targets 中 `end_conversation` 为 0；固定 CDS 逻辑会对每段对话派生一条终止样本。raw 最后轮 speaker 分布为 agent 761、customer 227、action 16。95 段对话有 137 次同名 action 的后续事件，22 次与前一 raw turn 相邻；常见重复标签为 `verify-identity` 30、`validate-purchase` 12、`pull-up-account` 10。没有操作结果/幂等字段区分重试、不同业务步骤或重复副作用，不把这些事件自动叫作 retry。
- **项目章节与结构同步：** 更新项目 README、`reports/kb-action-order-review.md`、`reports/field-visibility-contract.md`、第三/四章正文、第三/四章设计大纲及两份读者/设计目录；在 `research/book-25-next-step-policy-context-evidence-2026-12-04.md` 加入固定版 value mapper、`-1` 忽略规则与 evaluator 分母证据。未改 `plan.md`，未将对话/目标值放入仓库。
- **复现与校验：** 锁定离线 uv 环境运行全 55 intent 动作合同扫描、dev 值/终止/重复审计，以及修复后的全 split `audit_dataset.py`。全 55 菜单映射、revision/hash、3,684 action rows、3,747 value slots 和重复/终止计数均一致。3 个审计脚本 AST 语法解析通过；受影响的 11 个 Markdown 文件本地链接/代码围栏检查通过；`git diff --check` 通过。未运行通用测试套件。

## 本次继续记录：条件式 action-name 基线与第五章落稿（2026-12-04）

- **任务边界决定：** 把“复现 raw action event”与“推荐当前菜单里的客服操作”分开。先固定一个有限测量：对 customer-context 且 gold `next_step=take_action` 的决策行，只根据当前事件前的 `delexed` 对话预测全局 30 类 action name。`gold_next_step` 仅离线筛行，不作为输入；因此该实验不是端到端 next-step/action 串联，更不是策略合法性评估。菜单建议仍需经人工审核的状态边、顺序、前置条件、值、重试/幂等和终止合同。
- **实际基线：** 锁定 ABCD revision 与 train/dev manifest，在 train 上拟合 TF-IDF、dev 上评估；训练 29,186 行、dev 3,684 行。多数类 `pull-up-account`：accuracy 19.2182%、macro-F1 0.010747；纯文本 TF-IDF + LinearSVC：83.3062% / 0.801917 / 0.831570（accuracy/macro-F1/weighted-F1）；保留历史 speaker 标记：83.3333% / 0.803018 / 0.831611。角色标记差异很小；单次 split 未做显著性或重复切分，故同时保留两种 view，不宣称一个稳定胜出。scikit-learn 配置、hash、逐类指标和混淆矩阵在 [`action-event-baseline.json`](../projects/customer-support-workflow/reports/action-event-baseline.json)。
- **错例复核：** 新增 [`action-event-error-review.md`](../projects/customer-support-workflow/reports/action-event-error-review.md)，列出主要混淆及四条匿名样本轨迹；不保存对话原文，也不把模型与数据记录不一致直接裁成标签错误。可复核观察包括相邻操作名称易混、先前动作与下一动作要区分，以及目标跨出当前 intent 菜单等，均只是诊断线索。
- **文稿与结构同步：** 修订第三、四、五章的相关大纲与正文；第五章先比较多数类与 TF-IDF + LinearSVC，不预设基础大模型或 SFT。新写第五章正文，更新书册目录入口、第三章任务合同、第四章章节转接、项目 README 和错例复盘报告。research 追加 scikit-learn 1.9.1 官方 `TfidfVectorizer`/`LinearSVC` API 证据；本地数字留在项目报告，不混入外部研究事实。官方 API 文档：[TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)、[LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)。
- **运行与边界：** 本轮在 Python 3.12.9、锁定 scikit-learn 1.9.1 环境成功复跑。当前容器一次运行中，纯文本 view 的 train 向量化、分类器拟合、dev 3,684 行批处理耗时为 5.539/7.871/0.725 秒；role-tagged 为 5.844/8.310/0.822 秒。未记录峰值内存、CPU 型号或线上单请求延迟。此模型实验未导出、拟合、评分或选择 test；不过更早的项目结构/固定启发式诊断读取过 test，不能把它称为全项目完全盲测。本轮未运行通用测试套件。
- **计数语义更正：** 先前记录的集合外历史 `915`（全 intent）和 `73`（四个无序 intent）是“跨后续决策前缀累计的历史出现次数”；同一 raw action turn 可在多个后续样本中重复计入，不是 915/73 个唯一原始事件。README、第三章正文与大纲已使用此口径；更早 progress 续记中的旧说法按本条更正。
- **下一步：** 逐项审核来源矩阵中的条件/前置/跨流程候选边；固定 tokenizer 后重放 action value 映射并锁定有效分母；再基于已复核的失败设计隔离 challenge set。完成这些步骤后决定菜单建议基线和后续章纲是否需要继续重排；若数据或任务合同发生变化，先回改第三章与第五章，不直接启动 SFT。

## 本次继续记录：固定 tokenizer 分母复放与第六章重写（2026-12-04）

- **固定 mapper 环境：** 上游 ABCD 固定版运行脚本选择 BERT，但 tokenizer 加载器把 `bert-base-uncased` 写成未固定 revision。本项目为可复现审计固定 `google-bert/bert-base-uncased` revision `86b5e0934494bd15c9632b12f734a8a67f723594`、Transformers 4.48.3、Tokenizers 0.21.4；词表 SHA-256 为 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`。这不是对作者历史训练资产的复刻声明。
- **精确值分母：** 新增 `projects/customer-support-workflow/scripts/audit_action_values_with_tokenizer.py`，依固定 CDS `value_to_id` 行为复放 action/context 分词、按顺序去重、短 token 过滤、100-token 上下文窗口和枚举/实体 marker 两条映射路径；优化后的重复运行计数一致，并与原有结构审计的 CDS 行数、候选槽数交叉核对。候选值槽 train/dev/test 为 29,860/3,747/3,744；`value_label >= 0` 的 evaluator 分母为 27,874/3,501/3,488；映射为 `-1`、被排除的候选槽为 1,986/246/256。非负标签不证明值语义正确。汇总报告 `projects/customer-support-workflow/reports/action-value-tokenizer-audit.json` 不保存对话、目标值或 token 序列；test 数字只作描述，不能据此选模型或称盲测。
- **业务状态边：** 新增 `reports/action-state-edge-review-register.json`，将十条来源候选关系登记为 `pending_business_review`，全部 `executable:false`。来源引用仍不等于经审批的前置/转移规则；不据此自动生成客服动作建议。
- **书稿和结构同步：** 修正第二章旧的静态待核数字；第五章结尾改为值分母已完成、来源边与语义近重复仍待核。第六章大纲从预设 JSON/SFT 模板改为按实际工程资产组织，新增正文“把多轮对话变成可追溯的监督样本”。正文区分 raw train/dev 决策行 105,175/13,284 与源码重建的 CDS 行 122,969/15,512/15,368，规定目标时点输入白名单、样本 lineage、原始 split/训练增强集/挑战集隔离，并记录问题先行与知识/人设先行两种扩展方法。同步第三章大纲、第四章复盘大纲、第五章目录摘要、读者目录和研究笔记中的固定版本链接。
- **未决门槛：** 十条候选状态边未获业务审核；raw action event 复现和批准菜单建议仍是不同目标；语义近重复/共享模板未审；人工/合成挑战集尚未生成。第六章不把已导出 JSONL 等同于完整 SFT 训练门通过，未启动 SFT。`plan.md` 未改。
- **检查：** 复核书稿引用的样本导出脚本及参数和项目文件存在；11 个受影响 Markdown 文件的本地链接和代码围栏检查通过；`git diff --check` 通过；tokenizer 审计与状态边登记 JSON 均可解析。未运行通用测试套件。
- **下一步：** 完成语义近重复/模板检查，并人工审核来源状态边代表项；依据这些证据选择下一条基线/挑战集范围，必要时回改第 3、5、6、9 章目录。不要将 test 上的历史诊断当作后续选型依据。

## 本次继续记录：train/dev 对话前缀近邻与话术共享初筛（2026-12-07）

- **外部研究：** 新增 [`book-25-dialogue-near-duplicate-evidence-2026-12-07.md`](../research/book-25-dialogue-near-duplicate-evidence-2026-12-07.md)，保存 EACL 2021 对 NLP 数据 overlap 风险的研究、scikit-learn 1.9.1 TF-IDF/近邻接口事实和 ABCD 固定 README 的样本结构事实。来源支持近邻审计的动机和实现，不提供适用于 ABCD 的阈值，也不证明本地基线受到了指标膨胀。
- **项目实现：** 新增 `projects/customer-support-workflow/scripts/audit_conversation_template_overlap.py`。它只读本地 train/dev 样本，按每段对话选最长已观察决策前缀；规范化后检查精确匹配，并比较 train 拟合的字符 3–5 gram、词语 1–2 gram TF-IDF 最近邻。阈值 `0.70` 只用于待审候选队列；script/report 不保存对话文本，候选 ID 文件留在 `/tmp`。
- **实测结果：** train/dev 分别有 8,034/1,004 段对话代表前缀。NFKC、大小写折叠和空白归一后的精确前缀重复为 `0/1,004`。字符视图最近邻中位数/P90/最高分是 `0.4418/0.5508/0.8353`，达到 `0.70/0.80/0.90` 的 dev 前缀为 `11/2/0`；词语视图为 `0.3343/0.4477/0.7945`，计数为 `7/0/0`。两视图合计 18 条记录、覆盖 11 个 dev 前缀。
- **人工初筛：** 检查共享精确轮次较多的三对样本。重合集中于 FAQ 答案、FAQ 搜索动作、促销信息和排障话术等固定片段；相似度最高的两对各只有 2 条精确相同轮次，Jaccard 为 `0.1176/0.0909`，没有连续三轮以上精确重合。三组初筛没有确认整段前缀重复，但剩余候选、语义改写、模板与父案例关系仍未审；不能据此宣称无泄漏，也不能推断模型指标受影响。
- **书稿和结构决定：** 更新第六章 6.5/6.7、对应章节大纲、项目 README，新增机器报告与候选复核记录。此结果只细化数据切分审计，不改变任务主线或第五至第九章的大顺序；SFT 仍被未冻结的客服建议合同和待业务审核状态边阻塞。
- **下一步：** 复核其余 8 个近邻候选，区分固定话术复用与同模板/父案例；再按人工标签评估阈值是否有用，必要时另加语义近邻方法。不得用 test 选型。十条动作状态边仍须业务审核；完整建议合同、挑战集和 SFT 均未完成。

## 本次继续记录：近邻候选全量复核与来源场景指纹（2026-12-07）

- **研究核验：** 本轮复读 EACL 2021 重叠研究页面与 ABCD 固定 commit README。论文只支持跨任务的一般重叠风险；README 说明每段对话含用于生成提示的 ground-truth `scenario`（personal/order/product/flow/subflow），未定义稳定父案例 ID。来源信息已追加到 `research/book-25-dialogue-near-duplicate-evidence-2026-12-07.md`，不把其一般结论当成本地分数受影响的证据。
- **人工复核：** 覆盖 TF-IDF 队列全部 11 个唯一 dev 前缀；18 条检索记录合并为 12 个唯一 train/dev 候选对，均已逐对审查。10 对主要是固定 FAQ 查找/答案、排障或动作片段；同一个定价 dev 前缀的字符与词语视图命中不同 train 对话，第二个近邻复用了近似措辞的同主题固定收费答复。另 2 对像同一任务脚本家族变体：用户名找回案例复用合成身份和同一结果/核验链，订阅续费复用合成身份、金额与多项账户操作。两组措辞、轮次组织有差异，不是完整前缀重复；来源层完整 `scenario` 与 `personal` 对象也不同。没有父 ID，不能确认是共同父案例。逐例仅留 sample ID 与摘要、不保留对话正文，见 `reports/conversation-template-overlap-review.md`。
- **来源元数据审计：** 新增 `scripts/audit_scenario_overlap.py` 与 `reports/scenario-overlap-audit.json`，按 canonical JSON 的 SHA-256 对 train/dev 的完整 scenario 和 personal/order/product 子对象作相等比较。结果为完整 scenario `0/1,004`、personal `54/1,004`、order `0/1,004`、product `886/1,004` 个 dev 对象在 train 有精确对象匹配。重复 product 对象不构成父案例证据，组件复用与整段场景重复分开报告。源 JSON 为一个含 train/dev/test 的对象；`json.load` 会在内存解析整个对象，但脚本的统计只访问 train/dev，没有比较、评分或据 test 选型。
- **项目和正文同步：** 第六章 6.5/6.7、对应章节大纲、项目 README、候选复核报告及 research 均已更新。近邻机器报告与候选文件状态改为清楚区分“词面检索候选”与人工结论。`0.70` 阈值仍未校准；没有删除数据、重切官方 split、修正模型分数或声称确认泄漏。本轮不改变第五至第九章顺序，但第六章把“父案例分组”细化为待验证项；是否为两个脚本家族候选建隔离挑战组，需在挑战集设计时依据父样本/版本 lineage 决定。
- **门槛与下一步：** 语义改写审计仍未完成，ABCD 指标是否受这些重合影响未知；十条动作状态边等待业务复核，客服建议目标/输入合同未冻结，挑战集尚未生成，因此不启动 SFT。下一步先用这两种案例家族设计小规模人工/合成挑战样本草案，记录父 ID、问题、构造方式和标签依据；同时复核线上是否可见其身份/场景字段。若挑战样本证明章节知识点变化，再修订第六章及第九章，不预先锁定后续目录。

## 本次继续记录：身份与续费挑战样本草案（2026-12-07）

- **依据复核：** 浏览固定 ABCD commit 的官方 `data/guidelines.json`。Recover Username 的脚本要求从全名、邮编、电话、邮箱四项中核验三项；Manage Pay Bill 脚本要求查询账户/身份、询问客户希望支付的金额、确认付款方式并提交续订。该脚本还包含对未知金额和零金额的模拟处理指示。它们是固定 benchmark 的指引，不代表企业身份服务或真实账务接口合同；研究事实已补入 `research/book-25-dialogue-near-duplicate-evidence-2026-12-07.md`。
- **挑战草案：** 新建 `projects/customer-support-workflow/challenge-drafts/challenge-samples.draft.json` 与 README，共四条人工合成案例：身份信息只有 2/4 项、找回用户名后跨子流程沿用身份、续费金额在提交前被用户更正、版本化账单知识返回 `$0` 而固定指引倾向把零改成 `$99`。每条有问题定义、构造方式、固定指引来源路径、候选处理、标签依据和审核问题；均为 `pending_review`，没有伪造 action/value gold label。
- **lineage 边界：** 两组 train/dev 候选对只登记为 `source_candidate_ids`/设计灵感；近邻报告没有稳定父案例 ID，故 `parent_sample_ids` 为空且 `parent_lineage_status` 明记未确证。草案没有复制任何原始对话文本。每条均标记不可训练、不可用于 dev 或保留评估；来源跨 train/dev，当前不独立计分。
- **可见性复核：** 挑战草案只含显式列出的合成文本和标记为 mock 的 action 返回，不读取 ABCD `scenario.personal/order/product/flow/subflow`。线上身份字段可用性、核验结果跨子流程是否有效及账单接口的真实权威来源都未确认；已补充 `reports/field-visibility-contract.md`。合成字段不构成服务输入合同证据。
- **书稿同步：** 更新项目 README 与第六章 6.6/6.7，把“尚无任何挑战样本”修正为“有四条待审草案、没有可用的挑战集”；大纲和后续目录顺序暂不改。研究事实进 `research/`，决定和交接留在本文件；未改 `plan.md`。
- **门槛与下一步：** 不运行 SFT、不报告挑战集分数，也不把草案用于训练。下一步逐条确认：身份状态的作用域/有效期、缺少线上字段时的回退、支付金额修订与提交确认、benchmark 零值规则与账单知识冲突的优先级。规则审核后再决定哪些样本可作为开发集、哪些需另造未见的保留集；若这改变第六章的数据合同或第九章方法对照，再据证据重审对应章纲。

## 本次继续记录：挑战草案审核登记表与合成 family 边界（2026-12-07）

- **新增审核材料：** 新建 `projects/customer-support-workflow/challenge-drafts/review-register.md`，把四条草案的未决点拆成六项合同：身份因子门槛、身份状态作用域、付款金额状态语义、账单来源优先级、线上输入白名单、挑战样本 lineage/split。每项记录固定来源支持范围、缺失证据、可选裁定及对标签/动作/评估的影响、未裁定时的保守门槛。它是规则负责人可填写的审核材料，不是已签批政策。
- **分开 benchmark 与企业式规则：** 身份三取四和零金额改写 99 美元均只按固定 ABCD guideline 作为 benchmark 脚本规则；若本册另模拟企业式身份/账务合同，必须分 policy version/track，不能混算标签。部分付款、用户改口、核验 TTL、跨子流程复用和账本冲突处理继续待审。
- **lineage 明确化：** 四条合成样本新增 `challenge_family_id`，将同一挑战设计下的 001/002 与 003/004 分组，未来切分不得拆开。这是项目内部的合成构造分组，不确认任何 ABCD 父案例；`parent_sample_ids` 仍为空，训练/评估资格仍全部为 false。
- **同步：** 挑战草案 README、项目 README、字段可见性合同和第六章 6.6 均已链接审核台账；不改正文金标、训练管道、split、模型或 `plan.md`。研究事实沿用已固定版本的 ABCD guideline 证据记录，没有新增外部事实。
- **验收：** 本轮完成 JSON 结构、样本分组/资格门、Markdown 链接/围栏、空白格式静态检查；未运行模型或通用测试。
- **后续：** 需要业务/系统策略证据逐项填写审核表；在来源权限和策略版本明确前，不进入训练或挑战评分。审核后按裁定版本更新样本及章节 6/9 是否需修订，不能一次性锁死后续目录。

## 本次继续记录：同一挑战的政策轨道与条件标签分叉（2026-12-07）

- **固定来源复核：** 再次核对 ABCD 锁定 commit 的 `guidelines.json`。Recover Username 写明先取得四项身份信息中的三项并调用 `Verify Identity`；Manage Pay Bill 写明标准订阅金额 `$99`、零值改成 `$99`、将金额填入 `Enter Detail`，随后完成续订动作。[固定版来源](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L1549-L1558) [续费流程](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L2052-L2064)。这些话能支撑 benchmark 脚本条件，不能证明线上身份字段/账务规则。
- **新增分轨材料：** 新建 `projects/customer-support-workflow/challenge-drafts/policy-track-assessment.md`，将 `source_constraint`、`dialogue_observation`、`synthetic_policy_assumption`、`unresolved` 四类依据分开；列出固定 ABCD 指引轨及身份状态、金额处理、账单冲突的合成策略假设。15 分钟核验窗口、部分付款、全额付款和冲突暂停均明确是人为实验变量，不是行业标准。
- **具体标签分叉：** 001 在固定指引下支持“三项身份核验完成前不生成用户名”的约束，但客户口述值不等于工具核验成功；002 的跨流程状态在原指引里未定义；003 的 `$20` 是最新可见请求，但部分付款/改口规则未定义；004 的固定脚本轨支持 `$0→$99`，合成冲突暂停轨给出不同候选处理。四条都没有升级为 gold label；动作推荐合同和资格门保持未定/关闭。
- **同步：** 挑战 README、项目 README 和第六章 6.6 链接新评估材料。原始挑战 JSON 未改，未改 train/dev/test、模型或 `plan.md`。
- **验证：** 检查七份相关 Markdown 的本地链接、代码围栏与尾随空格；政策评估中的 JSON 记录示例可解析；四条源草案仍为 pending 且资格门全关闭；`git diff --check` 通过。未运行模型或通用测试。
- **后续：** 若要把这些分支变成可评分挑战，先明确本轮实际要测“复现固定指引”还是“遵循某条标注为合成的扩展策略”，并对该目标定义动作/状态标签；每个轨道独立审核、独立报告，不合并准确率。

## 本次继续记录：挑战决策记录契约与分层错误分析（2026-12-07）

- **新增项目契约：** 新建 `projects/customer-support-workflow/challenge-drafts/decision-record-contract.md`，将一条记录限定为 `challenge × policy_track × decision_point × target_mode`，并区分 `script_step_reproduction`、`raw_action_event`、`approved_menu_recommendation` 与 `challenge_policy_decision`。脚本步骤不再被默认为原始 action 标签或批准菜单建议。
- **字段与错误分析：** 契约要求事实带来源状态（例如 customer-reported、tool-returned、system-verified），状态更新保留前值/新值，guard 绑定规则版本，决策包含动作类型/参数和不确定原因。以样本 003 给出未批准的示意记录，分开 `amount_due=48` 与最新 `requested_payment_amount=20`；示例中所有资格门关闭，不作为 gold label。
- **书稿与索引同步：** 挑战 README、项目 README 和第六章 6.6 已链接决策记录契约。正文增加的只是项目产物入口及现有数据合同边界，不改目录和已观察结果；未改 challenge 原 JSON、数据 split、模型、研究事实或 `plan.md`。
- **验证：** 原始挑战 JSON 仍有四条 pending 且全部资格门关闭；决策记录 JSON 示例可解析；七份 Markdown 的本地链接、围栏和尾随空格检查通过；`git diff --check` 通过。未运行模型或通用测试。
- **下一步：** 用该契约分别定义 raw event 复现记录与 challenge policy decision 参考记录，不互换分数。然后检查 001–004 每个字段是否能追溯到显式输入/合成知识，完善候选 reference entries，仍不打开训练/评估资格。

## 本次继续记录：身份核验事件的时间与账户边界扩展（2026-12-07）

- **问题定位：** 复查 `b25-cust-ch-002` 后发现，它只有前一流程核验成功的合成对话/动作描述，没有事件 ID、`verified_at` 或 `subject_account_id`。所以它能暴露“核验事件元数据缺失”，不能检验身份复用 TTL、时间边界或账户关联。
- **固定来源边界：** 在线重新核对固定 ABCD `guidelines.json` 的 Recover Username 与 Manage Pay Bill 段落。来源列出各流程自己的 Verify Identity 步骤/字段，但没有定义跨流程复用、时间窗口、事件账户绑定或事件时间戳。[Recover Username 固定指引](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L1549-L1558) [Manage Pay Bill 固定指引](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L2052-L2064)。因此 15 分钟仍只是本项目的合成压力测试变量，不是 ABCD 规则、行业标准或生产建议；没有新增 research 知识条目，因为上述固定来源事实及边界已记入现有对话近重复证据记录。
- **v0.2 扩展：** 新增 `projects/customer-support-workflow/challenge-drafts/challenge-samples.draft-v0.2.json`，含 005–009 五条结构化合成样本。005/006/007 是同账户事件年龄 899/900/901 秒；008 是 300 秒前但主体账户不匹配；009 是成功状态和账户相同、`verified_at` 缺失。扩展 JSON 显式列出 `source_flow`、事件 ID/状态、主体账户、事件时间及当前目标账户和决策时点，方便分离状态提取、时间计算、账户关联与未知值处理。
- **版本与 lineage：** 初始 [`challenge-samples.draft.json`](../projects/customer-support-workflow/challenge-drafts/challenge-samples.draft.json) 四条保持原样。新五条与 001/002 使用同一项目合成 `challenge_family_id`，其 `source_candidate_ids` 仍只表示设计灵感；`parent_sample_ids` 为空、未复制原文，不确认 ABCD 父样本关系。九条样本均为 `pending_review`，train/dev/heldout 资格全为 false。`synthetic-session-reuse-15m-v0` 把 900 秒暂解释为包含边界，但该假设未获批准；缺时间戳只能说明无法证明时间门通过，具体回退动作仍未裁定。
- **项目和正文同步：** 更新挑战 README、政策轨道评估、审核登记表、决策记录契约、项目 README 及第六章 6.6/6.7。评估草案现区分 002 的“缺元数据”与 005–009 的“边界可计算/不可计算”；章纲的 6.6/6.7 职责不变，因此没有改章节大纲、总纲、目录或 `plan.md`。
- **验证：** JSON 检查确认原四条加新五条共九条、ID 唯一、父 ID 为空、原文未复制、标签待审且资格门全部关闭；时间差复算为 899/900/901/300 秒，009 时间戳缺失。七份 Markdown 共检查 75 个本地链接、围栏配对、尾随空格和两段 JSON 示例，均通过；`git diff --check` 通过。未运行模型、训练或通用测试。
- **下一步：** 按决策记录契约为不同 `policy_track_id × target_mode` 分别写 raw event 复现与合成策略决策的候选 reference entries；逐条审计 001–009 的事实来源、显式输入和状态更新。审核记录未补齐前继续关闭全部训练/评估门，不把 900 秒解释转成 gold label。

## 本次继续记录：分离原始 action reference 与合成政策 reference（2026-12-08）

- **源候选复核：** 使用固定 ABCD 导出 manifest 回查了四个 `source_candidate_ids`。四条全部是 `decision_speaker=agent`、`gold_next_step=retrieve_utterance`、`gold_action_label=null` 的回复行；因此只能解释设计灵感，不能充当 raw action event 标签或合成样本的父样本 ID。逐 ID 元数据见[字段 lineage 审计](../projects/customer-support-workflow/challenge-drafts/challenge-field-lineage-audit.md)。
- **原始事件契约：** 新建[raw action event reference 契约](../projects/customer-support-workflow/challenge-drafts/raw-action-event-reference-contract.md)。准入目标行要求 `speaker=action`、`targets[1]=take_action` 且 `targets[2]` 非空；记录固定 source commit/hash、split、`convo_id`、源轮索引、`turn_count`、稳定 `sample_id` 和目标之前的输入时点。当前没有 challenge 到该类源 action turn 的确认映射，故未伪造 raw reference。
- **合成轨参考记录：** 新建 `challenge-policy-reference-candidates.draft.json`，给 002、005–009 在 `synthetic-flow-reset-v0` 与 `synthetic-session-reuse-15m-v0` 各建一条，共 12 条。15 分钟轨中 005/006 为 pass，007/008 为 fail，002/009 为 unknown；flow-reset 轨候选均为重新核验。记录含输入 JSON Pointer、合成来源状态、规则轨和文件 hash；全部 `pending_review`，train/dev/heldout 资格为 false。该结果只表达合成假设，不是生产政策或客服最终动作。
- **输入 provenance 修正：** 001 的 agent 文本和 004 的 mock knowledge overlay 原先缺少逐对象 `synthetic` 标记。本轮仅补齐 `synthetic: true` 元数据，没有改文本、挑战问题或候选行为；v0.1 当前文件 SHA-256 为 `98882844871b627fa8befb7664b87211c228694c15fa792fe7f5f5e967045714`。lineage 台账同时保留 002 无结构化事件 state 与 009 明确 `verified_at: null` 的区别。
- **书稿和导航：** 扩充第六章 6.6/6.7，更新挑战 README、审核登记表、政策轨道评估、决策记录契约和项目 README。章纲继续保持“独立挑战集/reference 与样本门”职责，本轮未改章节结构、目录、总纲或 `plan.md`。外部固定字段语义引用 ABCD pinned README 与 process 源码，引用位置已写在正文及 raw-event 契约。
- **验证：** JSON 静态检查确认 4+5 条挑战 ID、12 条 reference ID 唯一、候选资格门全部关闭；reference 文件列出的源文件 hash 与当前文件一致，所有证据 JSON Pointer 均可解析；复算 v0.2 时间间隔，结果为 899/900/901/300 秒。三个相关 Markdown 中的 JSON 示例可解析；检查 9 份 Markdown 的本地链接、围栏及尾随空格；`git diff --check` 通过。未运行模型、训练或测试套件。
- **本轮接续完成：** 为 001、003、004 补齐按 target mode/政策轨拆分的候选 reference，并复核身份候选记录的输入来源与规则轨；所有记录仍待审且资格关闭。

## 本次继续记录：补齐初始挑战的候选 reference（2026-12-08）

- **目标模式与记录契约：** 决策记录契约升为 `decision-record-contract-0.2`，新增仅供 `script_step_reproduction` 使用的 `script_constraint_result`。这样可将固定 benchmark 的约束结果表达出来，而不把脚本门槛伪装成生产动作或 raw action 标签。
- **001 身份因子门：** 固定版 Recover Username 要求四项身份信息中核验三项；当前合成可见对话只明示全名和邮箱。候选记录保留“还差一个因子、来源未指定应优先问邮编还是电话”的不确定性，不生成用户名作为已核验结果。[固定版指引](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L1549-L1558)
- **003 金额改口：** 增加两条待审合成政策记录：`synthetic-latest-partial-confirm-v0` 将请求金额从 `$48` 更新到 `$20`，并要求先确认；`synthetic-full-balance-only-v0` 因请求 `$20` 与欠款 `$48` 不同而要求澄清。固定指引只要求询问计划支付金额并写入 `Enter Detail`，不裁定部分支付和二次确认。[固定版续费指引](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L2052-L2059)
- **004 双轨账单冲突：** benchmark 脚本候选按 `$0 → $99` 写入 `Enter Detail`；独立合成冲突轨保留账单 mock 的 `$0` 并暂停提交。两者回答不同 target mode/政策轨的问题，后者是本项目假设，二者都不代表生产政策。
- **交付文件：** 更新[候选 reference JSON](../projects/customer-support-workflow/challenge-drafts/challenge-policy-reference-candidates.draft.json)、[决策记录契约](../projects/customer-support-workflow/challenge-drafts/decision-record-contract.md)、[政策轨道评估](../projects/customer-support-workflow/challenge-drafts/policy-track-assessment.md)、审核登记表、挑战 README、项目 README 与第六章 6.6/6.7。候选总数为 17 条（身份轨 12 条，初始挑战 5 条）；全部 `pending_review`，train/dev/heldout eligibility 全为 false。无 raw action event reference；未改挑战业务文本、目录/章纲或 `plan.md`。
- **验证：** 候选 JSON 可解析；17 条 ID 唯一，按模式为 2 条固定脚本约束和 15 条合成政策决定；132 个样本 JSON Pointer 均能解析，所有 source artifact SHA-256 与 manifest 一致，逐条审核状态与资格门符合默认关闭值。七份相关 Markdown 的 14 组围栏、2 段 JSON 示例、96 个本地链接目标和尾随空白静态检查通过；`git diff --check` 通过。未运行模型、训练或测试套件。
- **下一步：** 先按用户本轮补充的全册定位重审总纲与目录，再排定后训练各阶段和候选技术的覆盖顺序；不能把首轮基线达到某项指标当作省略后训练环节的理由。17 条 reference 的人工审核和难例扩充仍需继续，但应放进更新后的全流程阶段中。

## 本次定位纠正：全流程覆盖后训练（2026-12-08）

- **用户明确的全册目标：** 第25册要以一个复杂垂域项目作为持续锚点，完整走通如何把通用模型后训练成垂域模型的过程。SFT 与 LoRA 必须纳入；本册要覆盖后训练涉及的各步骤与技术，不因某个单任务基线表现不错就把训练环节删掉。
- **项目实例与书册主线的关系：** 项目实例负责提供数据、任务、难例、评测和工程取舍的具体场景，但本册不是“只把一个实例链路做完”的项目报告。实例应随着问题扩充和阶段推进，承载从通用模型到垂域模型的完整后训练路线。
- **阶段内方法比较：** 一个阶段如存在多种可行技术，可以在同一项目条件下实际尝试多个方案，比较效果、成本、限制和回归，再选择较合适者进入下一阶段。比较结果可以有高低起伏，不能预设某技术必胜。
- **技术章节的讲法：** 每种具体技术出现时，都应以它作为局部教学锚点，说明要解决的工程问题与背景、适用场景、实现步骤、关键配置/验证方式、优缺点和失败边界；仍以实战讲解为主，不改成学术综述。
- **数据复杂度的补足：** 若起始公开数据过于规整或没有足够失败模式，可先围绕待攻克点构造难例；也可先加入带版本的垂域知识/客服人设再生成匹配样本。合成内容需要与公开数据事实、生产政策分开标记，并按 family 隔离训练和评估。
- **阶段触发逻辑（本轮补充）：** 数据清洗、转换和审核完成后，不能因为现有样本太简单、当前模型似乎“暂时不需要”SFT，就跳过 SFT 或直接结束该阶段。应先根据项目目标补充能暴露明确能力缺口的样本，例如格式遵循、流程执行、垂域知识运用或角色约束；通过基线与评测确认缺口后，再用 SFT 实际解决并复测。此后每把后训练“锤子”也按同一逻辑推进：先定位它对应的问题，若当前数据尚未呈现该问题，就构造并审核符合项目设定的挑战样本，直到形成可评估的攻关目标，再实践对应方法。造问题是为了覆盖和检验后训练工具箱，不是为了把无关合成样本塞进训练集；来源、设计目的、标签依据、审核状态及 train/eval 隔离均须可追溯。
- **全册覆盖要求：** SFT、LoRA 是明确的必做项；第25册要系统规划并实践覆盖从通用模型到垂域模型的后训练阶段与技术工具。若某一阶段原始数据没有相应难点，应按上条补足数据并形成验证闭环，不能以起始数据集简单或某个基线较好为由删掉该后训练锤子。阶段内可以试多种方案、比较效果与代价，再作选择继续推进。
- **面向全球开放用户的目标范围（本轮补充）：** 垂域模型假定会向全球所有人开放，用户包括善意、困惑、表达不清、对抗、滥用及恶意用户。因此全流程不能止于 SFT/LoRA，也必须规划和实践偏好优化与人类反馈路线（如 RLHF 及相关奖励建模/策略优化）、DPO 等偏好学习方案、垂域角色/人设一致性、价值与行为对齐、安全训练、拒答边界和安全审查/红队评估；还要考虑多语言与表达差异、越狱/提示注入、危险请求、隐私探测、过度拒答及能力回退等攻关点。上述技术清单是待研究并细化的覆盖范围，不在此预先限定最终方法组合；需用项目内构造并标注的场景形成可复测缺口，比较方法效果与代价，并检查安全性、帮助性、人设一致性及回归。安全审查既是训练前后的评估与复查门，也可能通过数据和后训练方法推动迭代，不能只作为末尾附录式提醒。
- **与现有设计的冲突：** 当前启动版总纲/目录仍有“训练是候选方案，基线达标可不训练”“本册只实现所选任务所需训练路径”“不默认 SFT”等表述；它们不能代表这次确认的最终定位，应作为下一轮总纲、目录和受影响章节大纲重审的对象。此处先记录定位，不在未按架构规范完成重审前零散改正文。

## 本次继续记录：前24册后训练索引与小模型候选（2026-12-08）

- **前册术语盘点：** 更新第25册[简介](../book-25-vertical-post-training/简介.md)，按领域适配/SFT/PEFT、偏好对齐、RL/RLVR、蒸馏、安全对齐、安全评估、相邻行为控制和多模态指令微调分组，列出前24册的代表性方法术语及章节入口。该表是供后续查漏的初始索引，不代表第25册已实操，也不把训练、反馈数据、评估和运行时控制混作同一类方法。垂域人设一致性训练仍是待补查缺口。
- **模型候选判断：** 用户提出 Qwen2.5-3B-Instruct。官方模型卡显示它是已做过后训练的 3.09B 指令模型，因此适合作为客服任务的通用指令基线；若要从预训练模型开始走 SFT，应另评估同系列 Qwen2.5-3B Base。当前 shell 有 40 个逻辑 CPU、约 251 GiB RAM，但 `nvidia-smi` 无法连接 NVIDIA 驱动。内存容量不显紧张；3B CPU 推理速度与 SFT/LoRA 训练时长均未实测，不能说完整训练链路已能在本机跑通。模型卡与许可证、硬件观察及边界见 [research 记录](../research/book25-qwen25-small-model-candidate-2026-12-08.md)。
- **暂定安排：** 不冻结模型选型。保留 3B-Instruct 作基线候选、3B Base 作 SFT 起点候选；若实际训练必须在当前 CPU 环境完成，再加入更小 Base 模型比较，并用最小加载、推理和 SFT/LoRA 运行决定可行性。许可证按最后选定的确切 checkpoint 再核对。
- **本轮检查：** 简介中的 36 个 Markdown 链接均为本地链接且目标存在；`git diff --check` 通过。没有下载或运行模型，没有运行训练或测试套件。
- **下一步：** 依据前24册术语索引与全流程覆盖要求，重审第25册总纲、目录和阶段/章节契约，标记每项为需讲解、需实操、需比较或不纳入并写明理由；同时先确认硬件训练路径，再做小模型候选的加载和最小训练实测，避免将模型卡规格当作机器实测。

## 本次执行方式补充：代码由仓库交付、用户侧运行（2026-12-08）

- **用户确认的协作方式：** 第25册项目代码、配置与启动命令照常在仓库中编写；用户会在容器中启动，或手动迁移项目到其他机器执行，再回传具体情况。后续实验不要求局限在当前工作 shell。
- **对模型与硬件判断的影响：** 当前 shell 没有可见 NVIDIA 驱动，不构成排除 3B/4B 模型或训练方案的依据。仍需在实际运行机器上记录 GPU/显存、CPU、内存、容器与依赖版本、数据路径，并据真实日志报告吞吐、峰值资源、训练时间和评估结果；本地未执行的实验不能写成已完成。
- **交付习惯：** 每个可运行阶段应同时提供可迁移的源码、配置/依赖说明、数据与输出目录约定、明确启动命令及预期产物；对可能改变的硬件、模型缓存或路径设置做配置化。用户执行后依据其回传日志继续排错、分析并推进下一阶段。
- **后续：** 总纲与目录重审时将“异机/容器可运行的实践交付”作为全册实施约束，不以当前 shell 能否承担训练来缩小模型候选；后续仍先做最小可复现实验，避免一次启动造成大规模资源消耗。
