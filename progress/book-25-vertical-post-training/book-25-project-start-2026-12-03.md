# 第二十五册方向重置与项目交接（含旧方案历史记录）

## 长期方向决定：2026-12-03（优先于下方旧方案）

- 用户要求：第 25 册必须完全基于实际项目、从实战角度写，不受当前书籍进度约束；允许重写第 25 册，不需要保留 BANKING77 方案或前四章进度。
- 用户指出：复杂数据集能暴露真实的工程攻关点；后续应根据数据审计、基线、难例与服务结果持续修订后续大纲和目录，不能一次锁定。用户再次澄清：总纲也可优化；每章目录、章内大纲、现有章节边界/顺序，以及是否拆并、插入或新增章节，都只是当前工作地图，不是完全不修改的标准。遇到实际数据问题、方法结果、人工审核、训练评估或服务反馈时，应按证据及时重审并更新受影响结构。未来恢复时要主动检查是否到达重审节点，并提醒自己按新证据修改目录。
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

- 新项目入口：[多轮客服流程建议项目](../../projects-25-vertical-post-training/customer-support-workflow/README.md)。研究证据：[ABCD 数据集来源与任务结构](../../research/book-25-vertical-post-training/book-25-abcd-workflow-dataset-evidence-2026-12-03.md)。
- 官方仓库固定到 commit `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`。主数据文件大小 36,985,084 字节，SHA-256 `2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15`；解压 JSON 为 121,548,569 字节。数据存于 `/tmp/book25-abcd-v1.1.json.gz`，没有放入 Git。
- 2026-12-03 本地首轮结构审计：train/dev/test 对话数为 8,034/1,004/1,004；逐轮数为 176,434/22,380/22,169；平均轮数为 21.96/22.29/22.08，最长对话分别 75/65/56 轮；convo_id 在三个 split 间两两无交集。
- 每段对话字段含 `scenario`、`original`、`delexed`；scenario 有 `flow`、`subflow` 等 gold 字段，禁止未经可见性审查就作为输入。delexed 逐轮 targets 包含多任务监督；`retrieve_utterance` 轮有 100 个候选。可复用审计脚本已新增，首轮审计报告随项目保存。
- 数据转换口径已核实：锁定 JSON 的原始 `targets[1]` 非空值只有 `retrieve_utterance`、`take_action`；固定 revision 的官方 `utils/process.py` 在 CDS 转换时会为每段对话追加一个终止样本，复制末轮 targets 后设 `targets[1] = end_conversation`、`targets[4] = -1`，并使用完整对话作为上下文。因此原始 target 统计与转换后 README/ontology 的三类选项不矛盾；10,042 段对话对应 10,042 个派生终止样本。此结论来自固定 revision 源码阅读，尚未运行/复现官方训练代码。
- 后续审计与结构弱基线结果见下方各轮续记。最新已核实 `targets[0]` 的 55 类子流程标签、固定指引目录交叉表、子流程分类器和 KB 严格序列前缀参照；raw `next_step` 仍只作管道诊断。2026-12-04 又冻结一条有限实验合同：在 gold `take_action` 的 customer-context 行上，以 30 类全局 action name 做条件式记录复现；TF-IDF + LinearSVC 的 dev accuracy/macro-F1 为 83.33%/0.8030，角色标记与纯文本几乎持平。它不是端到端预测或菜单建议模型。菜单建议仍缺已审状态边和重试/终止合同；tokenizer 值映射、语义近重复、端到端 gate 串联、SFT 和服务仍未完成。旧银行项目结果不沿用。
- **最新交接（2026-12-07）：** train/dev 最长决策前缀归一化精确重复为 0；字符/词 n-gram 队列覆盖 11 个 dev 前缀，18 条检索记录合并为 12 个 train/dev 候选对，均已人工复核。10 对主要是 FAQ/答案、检索或排障话术复用；用户名找回与订阅续费两对像同任务脚本家族，但没有父案例 ID 可确认。新增来源 scenario 子对象精确哈希：完整 scenario 0/1,004、personal 54/1,004、order 0/1,004、product 886/1,004；不证明 split 泄漏或指标受影响。当前已有 v0.1 四条加 v0.2 五条合成挑战草案，均无金标且资格关闭；005–009 专门补齐 899/900/901 秒、账户不匹配和缺时间戳的边界，15 分钟是假设变量。挑战集评估、语义改写、业务状态边及客服建议任务合同仍未完成，SFT 不启动。下一步按决策记录契约分别写 raw-event 与 challenge-policy 参考记录，审计 001–009 的输入/事实/状态 lineage；之后再按失败证据决定语义近邻是否值得深入。不要用 test 选型。

## 本次跟进记录：企业复杂度提醒与标签转换审计

- 用户再次明确：企业项目数据通常远比公开集和论文数据集混乱、复杂。这个提醒作为第 25 册的长期约束保留：公开数据只提供可复现起点；后续通过可追溯的难例、字段变化、规则版本和角色/垂域知识逐项引入复杂度，先验证它制造了什么问题，再决定方法，并在每个决策门后重审目录。模拟案例不能冒充企业生产事实。
- 数据审计脚本现位于 `projects-25-vertical-post-training/customer-support-workflow/scripts/audit_dataset.py`，汇总报告在 `projects-25-vertical-post-training/customer-support-workflow/reports/dataset-audit.json`。脚本只输出结构统计，不打印对话文本或场景个人值；空 target 与 target 位置缺失分开统计，并记录每段对话末轮的 speaker。
- 锁定 JSON 的原始 `targets[1]` 逐轮计数：train 为 `retrieve_utterance` 75,985、`take_action` 29,190、null 71,259；dev 为 9,600、3,684、9,096；test 为 9,544、3,608、9,017。三个 split 的 null 均与 customer 轮数一致。原始文件里没有 `end_conversation` 非空 target。
- 官方转换代码解释了原始/派生口径：CDS 转换器每段对话追加终止训练样本，保留完整对话上下文，改写 next-step 和 utterance-rank 标签。该样本沿用原始末轮 `turn_count`。本地末轮 speaker 计数为 train/dev/test 的 agent 6,160/761/753 段；这些对话会同时产生末轮 agent 样本与终止样本，共享 `(convo_id, turn_count)`。官方评估按数组行评分、按对话和 turn_count 分组排序；这不表示官方实现有错，但我们自己的样本导出若只用这对字段作唯一键会碰撞，需增加 `sample_id` 或 `sample_kind`。后续任务合同要明确复现官方 CDS 还是采用自定义协议，并分别报告原始对话、原始轮和派生样本。
- 已在第 2 章、第 3 章正文及对应章纲中区分 raw target 与 CDS 派生终止样本；项目 README 和 research 记录补上官方固定 revision 的源码依据。README、BOOK_SERIES、ROADMAP 已切换到新主线；移除了旧 BANKING77 第 3、4 章正文副本，银行项目代码和历史记录仍留作历史材料。
- 已重跑数据审计脚本，固定文件字节数和 SHA-256 与此前记录一致。ABCD baseline、训练和服务均未运行；本次没有运行测试套件，也未改 `plan.md`。

## 本次继续记录：CDS 样本展开、值映射与结构弱基线

- 为完成“raw turn 与转换后 CDS 样本分开审计”，扩展 `projects-25-vertical-post-training/customer-support-workflow/scripts/audit_dataset.py`：增加标签类型/动作和值 arity、候选 rank 范围、turn_count 完整性、original/delexed 对齐、完整 delexed 对话精确重复、ontology 值域近似审计、源代码逻辑重建的 CDS 行数/键碰撞，以及 train→dev 的 `next_step` 多数类和上一角色启发式。报告不输出对话文本、scenario/target 值或对话文本哈希；ontology 固定到 commit `6b8700ce67c6b37b062dd7a60abc76d7ef832a97`，SHA-256 `2e1c1d763518ba084ada7f7bc8b54f0b489c81da3b170875cf9340891e06524c`。
- 固定 revision 的 `CDSProcessor` 不只给每段对话加一条 terminal 行：普通 agent/action 决策各形成样本；`verify-identity` 和 `validate-purchase` 的三个 value 会按循环顺序扩成三行；终止样本用完整历史。源码逻辑重建的样本行数 train/dev/test 为 `122,969 / 15,512 / 15,368`，不是本地运行官方 processor 的结果。以 `(convo_id, turn_count)` 为键的重复组为 `11,222 / 1,389 / 1,384`；冲突来源包括多值动作的同 turn 三行和终止样本复用末轮键。位置没有进入官方 feature，项目表应使用独立 `sample_id`，并额外保存源轮、样本类型和可恢复的位置元数据。
- 当前 `--use-intent` 被固定版参数定义称为 oracle intent，默认关闭；源码把当前 gold intent 拼入历史，只可作为单独的 oracle 消融。固定版加载器还将非枚举实体标记加入 tokenizer；值标签走枚举匹配或历史实体复制，未映射值为 `-1`，训练损失和评估忽略这类值。静态文本扫描还不能复现 tokenizer/100-token 截断；train/dev/test 的值项有 `1,968 / 246 / 256` 项未匹配到枚举或允许 marker，视为待核而不是错误标签。
- 结构完整性：完整 delexed 对话在各 split 内和跨 split 没有精确重复；turn_count 无重复/非递增，空轮文本计数为 0；original/delexed 轮数和 speaker 序列一致，但约 87% 逐轮文本字面字符串不同。精确重复审计没有覆盖近重复和共享模板。
- `next_step` 的 train→dev 多数类 baseline 在 raw agent/action 事件一行一票口径是 `72.25% / 72.27%`；上一角色规则是 `66.27% / 66.43%`。按 CDS 多值动作展开、排除 terminal 行时，多数类结果是 `66.11% / 66.17%`，上一角色规则是 `61.36% / 61.55%`。这是数据结构脚本的固定弱基线，不是模型训练/完整 CDS 指标；未运行规则动作表、检索、TF-IDF、LLM 或 SFT。
- **test 访问说明**：探索审计在 test 上评估了 raw-event 上一角色固定启发式，结果 `66.18%`；后续结构报告也对 test 执行了汇总型 action 文本/target 词元重合筛查。没有据 test 选择方案或阈值。test 已不应称作完全盲测；后续候选比较仅用 train/dev，如需真正盲的最终挑战评估，另建来源标记完整的挑战留出集。
- 已据这些事实修订第 2–4 章正文、对应章纲、读者目录和项目 README；`research/book-25-vertical-post-training/book-25-abcd-workflow-dataset-evidence-2026-12-03.md` 追加了官方源码与 ASAPP 任务说明博客的支持范围。未改总纲和 `plan.md`：目前证据改变了数据/样本口径与第四章教学顺序，尚不足以冻结主任务或改变整册范围。
- 当前交接：固定 tokenizer mapper 的有效值分母已复放；raw train/dev 决策样本、action-name 分类基线、子流程识别/指引定位和 KB 序列参照均已有实际产物。十条候选状态边仍待业务审核，完整菜单建议任务和语义近重复/模板边界未冻结。

## 最新工程状态：2026-12-04

- 第六章正文与章纲已按当前真实产物重写，题为“把多轮对话变成可追溯的监督样本”。章节区分 105,175/13,284 条 raw train/dev 决策样本、源码重建的 122,969/15,512/15,368 条 CDS feature 行，以及 29,860/3,747/3,744 个候选值槽；说明 tokenizer replay 的有效分母 27,874/3,501/3,488 和 `-1` 忽略数 1,986/246/256。
- tokenizer 审计固定 `google-bert/bert-base-uncased` revision `86b5e0934494bd15c9632b12f734a8a67f723594`、Transformers 4.48.3、Tokenizers 0.21.4；这只是本项目的可复现 mapper 配置，上游 CDS 未固定该模型 revision。test 的统计仅作描述，不能称为盲测。
- 本轮同步第二章的旧分母口径、第三章章纲和第四/第五章章纲、两份目录及研究证据链接。挑战样本章节只定义隔离与 lineage 合同，尚未生成新样本。未改 `plan.md`。
- 下一步：先完成人工业务审核所需的来源边代表项和语义近重复/模板审计，再决定 raw event 复现与菜单建议哪个作为后续主路径；按结果重审第六至第九章。不得因为样本导出已完成就默认启动完整策略 SFT。

## 本次继续记录：字段可见性合同与多值位置缺失

- 逐段核对固定 revision 的 CDS 特征构造后，新增 [`projects-25-vertical-post-training/customer-support-workflow/reports/field-visibility-contract.md`](../../projects-25-vertical-post-training/customer-support-workflow/reports/field-visibility-contract.md)：决策输入暂只取目标 agent/action 之前的 `delexed` 历史；gold `flow/subflow` 与当前目标结果只作标签/离线分析；`personal/order/product` 尚未逐字段核实可见时点，首轮禁用。固定版 CDS 在样本生成后追加当前 action 的原始 `delexed.text`；`convert_example` 再移除 speaker 前缀，官方特征没有明确角色 token。target action/value 不会单独拼入文本，但 action text 可能与本轮标签词面重合，是否代表未来历史中的有效状态要继续核验。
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
- 研究入口：[第 25 册实战项目研究记录](../../research/book-25-vertical-post-training/book-25-bank-routing-posttraining-evidence-2026-12-03.md)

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
- projects-25-vertical-post-training/bank-support-ticket-routing/README.md
- projects-25-vertical-post-training/bank-support-ticket-routing/src/bank_routing/data.py 与 baseline.py
- projects-25-vertical-post-training/bank-support-ticket-routing/src/bank_routing/catalog.py 与 routing.py
- projects-25-vertical-post-training/bank-support-ticket-routing/configs/intent-catalog.json 与 routing-policy.json
- projects-25-vertical-post-training/bank-support-ticket-routing/reports/baseline-validation.json 与 baseline-validation-per-class.csv

### 研究和记录

- research/book-25-vertical-post-training/book-25-bank-routing-posttraining-evidence-2026-12-03.md：仅保存外部发现的技术事实与来源证据。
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
4. 数据固定到 PolyAI `task-specific-datasets` commit `9d081458ff52e53cf7e848f414e6e9344e4e6696`，文件 SHA-256 与许可入口在 `projects-25-vertical-post-training/bank-support-ticket-routing/configs/banking77-source.json`。审计未发现精确文本重复或训练/验证、训练/测试交集；未检查语义近重复。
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

下次继续第 25 册时，先读 `写作规范/00-恢复速读版.md` 和本交接顶部的“最新方向决定”，不要从下方旧银行方案恢复。当前有效设计是 `写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/` 的 ABCD v0.1；项目入口是 `projects-25-vertical-post-training/customer-support-workflow/README.md`。首个 raw `next_step` 样本合同、TF-IDF 对照和按历史角色/上下文长度切片的聚合错误报告已落地；下一步人工复核代表错例、复核 tokenizer 值映射与语义近重复，并实现规则/状态机参照。完成这些证据后再判断第 5–9 章是否改序或缩小；未有证据前不进入基础大模型或 SFT。真实企业复杂度远高于公开集这一提醒是长期约束；每到数据、基线、难例和服务决策门都要回看目录，按证据修订。

## 本次继续记录：决策前缀样本与首个可学习基线

- **项目实现：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/build_decision_samples.py`，从固定 ABCD JSON 生成 raw agent/action 决策样本；每行一个原始事件，唯一 `sample_id` 按 source commit、split、convo_id、源轮次和 speaker 稳定计算。文本特征严格截止当前决策轮之前，分别导出无 speaker 的 `text_only` 和保留历史角色标记的 `role_tagged`。脚本只接受 train/dev，且拒绝将含对话内容的样本写入仓库路径。
- **样本复核：** 运行该脚本后 train/dev 为 105,175/13,284 行，`retrieve_utterance` 为 75,985/9,600，`take_action` 为 29,190/3,684，与此前 raw target 审计一致。agent 事件全部对应 `retrieve_utterance`，action 事件全部对应 `take_action`；target-event speaker 是发生后的结果元数据，不是模型输入。任务因此严格限定为从历史预测下一条记录为客服发言还是动作，不包含独立结束判断。导出 gzip JSONL 与 manifest 存在 `/tmp/book25-decision-samples/`，没有提交到 Git。
- **依赖环境：** 新增 `projects-25-vertical-post-training/customer-support-workflow/pyproject.toml` 与 `uv.lock`，固定 Python `>=3.12`、NumPy 2.5.5、scikit-learn 1.9.1；用 `uv lock --project projects-25-vertical-post-training/customer-support-workflow --offline --cache-dir /tmp/uv-book25-cache` 与 `uv sync --project projects-25-vertical-post-training/customer-support-workflow --frozen --offline --cache-dir /tmp/uv-book25-cache` 建立环境。项目 `.gitignore` 排除 `.venv/` 和样本/预测工件。
- **基线实验：** `baseline_next_step.py` 使用词级 1/2-gram TF-IDF（`min_df=2`、最多 200,000 特征、sublinear TF、float32）+ `LinearSVC(C=1.0, class_weight=None, max_iter=5000, random_state=0)`。向量器只在 train fit；在 dev 对比同一行与标签的 text-only 和 role-tagged 输入。环境为 Python 3.12.9 / scikit-learn 1.9.1。
- **实测结果：** train 多数类基线 dev accuracy/macro-F1 = `72.2674% / 0.419507`；text-only = `78.3499% / 0.736505`；role-tagged = `79.6748% / 0.750167`。role-tagged 对 `take_action` 的 precision/recall/F1 = `0.6273 / 0.6580 / 0.6423`，错分矩阵 true 行 / predicted 列为 `[[8160, 1440], [1260, 2424]]`。角色标记比 text-only 高 1.32 个百分点 accuracy、0.013662 macro-F1；只是一次固定 dev split、固定配置的局部观察，没有重复切分或显著性检验。
- **本地计时：** 最终报告这次运行的 text-only 向量 fit-transform 15.396s、分类器 fit 5.497s、dev transform+predict 2.046s；role-tagged 分别 15.704s、5.355s、2.131s。不同运行的向量化耗时略有波动；机器运行时间只作本地复现记录，不代表生产吞吐或单请求延迟。
- **结果边界：** 当前任务只预测 raw 事件里出现的 `retrieve_utterance` / `take_action`，没有包含 CDS 额外构造的 `end_conversation`，也没有评估动作/值、规则/检索、大模型或 SFT。上下文采用完整历史，未对齐官方 tokenizer/截断；test 未参与本次样本导出、拟合或比较，但它此前已用于固定 speaker 诊断，不能叫盲测。聚合报告在 `projects-25-vertical-post-training/customer-support-workflow/reports/next-step-text-baseline.json`，不含对话正文；dev ID 与预测另写在 `/tmp/book25-decision-samples/dev-predictions.jsonl`。
- **误差切片：** 用 train 中 `context_turn_count` 的四分位边界 `5/11/17` 分 dev；role-tagged 各组 accuracy/macro-F1 为 `88.28%/0.8197`、`77.34%/0.7589`、`74.89%/0.7016`、`77.56%/0.6990`。最长组 accuracy 较 12–17 轮组回升，但 macro-F1 仍低；长度相关但不是单调因果。按历史最后 speaker 的切片也写入基线报告。target-event speaker 和标签一一对应，所以只作标注映射完整性检查，不用它做性能切片，避免把输出元数据误当成输入特征。
- **目录重审：** 依据轻量模型与错误切片证据，修订第三、四章正文、04 章纲、书稿目录和设计目录的第四章说明。决定保留项目主线与第 5–9 章暂定顺序；当前结果只证明该窄标签可被文本基线部分学习，尚不足以支持基础大模型/SFT 选型或项目验收。第 5 章先处理人工错例复核及规则/状态机基线，后续结果再决定是否更改章节范围/顺序。
- **研究和验证：** 新增 `research/book-25-vertical-post-training/book-25-sklearn-text-baseline-evidence-2026-12-03.md`，记录 scikit-learn 1.9.1 官方 API 对 TF-IDF 拟合/变换边界与 `LinearSVC` 稀疏输入的支持范围。项目脚本已在固定 ABCD 数据与本地锁定环境中完成样本导出和两次 train→dev 运行；报告只含聚合指标与切片，不含对话正文。已运行 `py_compile`、Markdown 本地链接检查和 `git diff --check`；未运行测试套件、训练大模型或访问模型测试集。
- **下一步：** 人工抽样复核两类 dev 错误，确认词面、历史状态、标签/任务边界等根因；核查 tokenizer 值映射与 train/dev 模板近重复；实现确定性规则/状态机参照。只有这些结果确定主任务缺口后，才重审第 5–9 章后续结构及训练门。

## 本次继续记录：dev 错例复核与策略上下文重审（2026-12-04）

- **外部研究：** 新增 `research/book-25-vertical-post-training/book-25-next-step-policy-context-evidence-2026-12-04.md`。重读 ABCD 原论文、固定 revision 的 README/guidelines/KB，并查阅 ASAPP 工程师对客服下一步推荐目标设计的复盘。外部材料支持“客服下一步需要历史动作与 policy/guidelines 上下文”及“预测历史行为的代理目标可能偏离推荐用途”这两个一般工程观察；它们不证明本地标签错误，也不代表本项目实验。
- **可复现选样：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/sample_dev_errors.py`。按 role-tagged 错分方向 × train 确定的 4 个历史长度组（边界 5/11/17），每格按 `SHA256(sample_id)` 固定取 2 条，共 16 条。脚本只输出 ID 和元数据，并拒绝写入仓库路径；含对话文本的源样本留在 `/tmp`。
- **人工复核记录：** 新增 `projects-25-vertical-post-training/customer-support-workflow/reports/dev-error-review.md`，保存 16 个稳定 sample ID、抽样口径、逐例简要观察和边界，不含对话正文。复核未查看目标事件正文或 test；之后只用 `scenario.flow/subflow` 做离线流程归类，未用作输入。样本呈现两种值得验证的现象：用户刚补信息时动作/回复分界依赖当前流程；已有查询或排障动作后，需要区分“当前仍执行”与“已进入回复/收尾”。这只是单人小样本诊断，不能估计根因比例；没有 SME 审核，也未发现可确认的标签错误。没有做单样本 SVM 特征贡献分析，因此不把词面观察说成预测因果。
- **结构查表基线：** 新增 `scripts/baseline_speaker_transitions.py`，仅用 prior speaker 序列构造最长已见后缀查表，未见后缀回退至短状态；从 train 学习多数标签，在 dev 对 `K=1..8` 全量报告。脚本核对 train/dev 行数与 manifest 一致，并将固定来源 commit/hash 写进报告；训练/dev 为 105,175/13,284 行，test 未读取。accuracy 在 K=1/2/3/4/5/6/7/8 时为 72.2674%/72.2674%/72.2674%/72.5534%/72.9449%/73.1858%/73.1783%/73.1030%；macro-F1 为 0.419507/0.419507/0.419507/0.469992/0.524434/0.526360/0.533782/0.549463。K=8 有 7,460 个训练 suffix 状态，仍低于 role-tagged TF-IDF/SVM 的 dev macro-F1 0.750167。结果只是角色结构诊断，不读取文本、guideline、scenario 或当前 target，也不是业务状态机。可复现实现与全量分层指标在 `scripts/baseline_speaker_transitions.py` 和 `reports/speaker-transition-baseline.json`。
- **任务决定：** 当前 raw `retrieve_utterance`/`take_action` 二分类保留为**数据管道与局部记录转移诊断**，不再作为客服流程建议的候选主任务。依据是它排除了 `end_conversation`、不输入 guidelines/流程状态、不输出具体合法动作和值；错例仅支持把任务合同列为下一处攻关点，不支持直接换更大模型或 SFT。进入模型/运行栈选型前，先确定 policy-conditioned 输入/输出、如何端到端推断 subflow、终止事件协议、动作和值评估口径。gold `scenario.flow/subflow` 只可用作监督或单独标记的 oracle 上限，不能进入端到端输入。
- **目录复审结果：** 暂不重排第 5–9 章整体顺序；因错误证据改变了第五章的进入条件，更新第三章 3.4、第四章 4.2/4.5/4.6、第五章 5.1/5.2/5.5 的设计说明及两份目录摘要。第五章需先过任务/知识输入合同和规则/指引路线审查，再选模型。是否扩写 task contract 或改第六至第九章重点，等 policy-aware 规则/检索对照后再决策。
- **正文和项目资料：** 更新第三章、第四章正文，项目 README、第三/四/五章设计大纲、设计目录与读者目录；新增 review report、transition JSON、两个实验脚本及 research 证据。未改 `plan.md`，未将原始数据、guidelines、KB 或对话内容写入 Git。
- **下一步：** 回到第三章冻结对齐人工客服建议用途的 policy-conditioned 合同；审查固定版 guideline/KB 如何与允许的在线输入关联，区分端到端路径和 gold-subflow oracle 上限。随后实现明确标注输入条件的 policy-aware 规则/检索对照，再决定模型路线。值映射未匹配项和语义近重复审计仍待做；暂不启动 SFT，test 继续不用于选型。

## 本次继续记录：55 类子流程到固定指引目录的首轮链路（2026-12-04）

- **标签与场景字段审计：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/audit_policy_catalog.py`，只遍历 train/dev 分支核对 `targets[0]`、`scenario.flow`、ontology 和 guidelines。数据文件为单一 JSON 对象，解析时会载入完整文件；本审计只遍历 train/dev，未检查或评分 test 标签。train/dev 分别有 176,434/22,380 个原始轮次；每个对话内 `targets[0]` 均保持同一标签、覆盖 55 类，且标签属于该对话 flow 的 ontology 子流列表。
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

- **外部来源复核：** 再次核对固定 revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97` 的 README、`guidelines.json` 和 `kb.json`。四个 intent（`credit_card`、`shopping_cart`、`search_results`、`slow_speed`）的任务指引明确允许动作任意排序或要求打乱顺序，同时 KB 文件为它们列出数组顺序。README/论文摘要关于 55 个 intent 和动作序列的描述不能单独证明数组位置对每个 intent 都是强制步骤。对应外部证据追加到 `research/book-25-vertical-post-training/book-25-next-step-policy-context-evidence-2026-12-04.md`；限定为公开数据集任务指引事实，不外推成企业流程。
- **可复现配置和审计：** 新增 `projects-25-vertical-post-training/customer-support-workflow/configs/action-order-modes.json`，只登记这四个显式无序 intent 和指引来源位置；其余 51 个 intent 不自动归类成固定有序。新增 `scripts/audit_action_order_modes.py` 与 `reports/action-order-mode-audit.json`，仅读取 dev 的 customer-context gold action 行及 gold intent oracle，不读取 test，不保存文本。以 KB 动作列表作为候选集合，要求目标未执行、历史动作不重复且都来自该集合。
- **局部计数：** 四个 intent 共 283 条 dev gold action 行，209 条满足上述简单无序集合条件，74 条待核。209 条中 strict-prefix 规则有 59 条恰好命中观测动作，87 条拒绝但目标仍可选，63 条给出其他仍可选动作。74 条按互斥优先级分为：gold action 不在该 KB 集合 34 条、历史 action 在集合外 35 条、目标已执行 3 条、历史重复 2 条。该统计只说明严格数组前缀会与一部分无序任务目标不符，不说明其中替代动作质量或建议排序。
- **代表样本与人工判断：** 稳定 ID `6a60128e66d2cc635017b14d538c0c4144259ab10e04e380ed433215a3c58b9e` 展示 `search_results` 在空历史时记录 `log-out-in`，strict prefix 会给出 `try-again`；两者均属于指引动作集。ID `f9f842db233c4112cebafc60cc10395ef10eb564edd2ed034738c9a78da7938d` 展示 `slow_speed` 先发生 `notify-team` 再记录 `log-out-in`，strict-prefix 会因顺序不符转人工，而任务指引明确允许任意顺序。两例使用 gold intent 隔离动作顺序问题；没有 SME 裁定，不能说明生产流程或模型推荐质量。
- **修正旧口径：** `55.65%` 继续是候选 action 与数据中观测 `gold_action_label` 的 exact-match precision，不应写作策略合规率。此前 797 个预测 intent gold action 行 strict-prefix 不匹配是规则假设的输出，不等于 797 个条件分支或政策违规。旧基线状态名从 `history_not_policy_prefix` / `policy_sequence_complete` 改为 `history_not_kb_prefix` / `kb_sequence_complete`，避免把 KB 数组误称为已批准的政策状态机；同配置重跑后主要精度指标未变。
- **任务决定：** 将 `action_order_mode` 作为独立版本化合同字段，区分来源明确的固定顺序、无序集合、条件分支和未决/冲突。把“记录动作 exact match”“是否在允许集合内”与“具体动作排序”分别评估。四个无序流程的本地诊断只检查剩余集合成员关系，不提供排序建议；其他 51 个 intent 尚未审查。74 条待核样本不自动改标签。暂不启动模型/运行栈选型或 SFT，先完成动作语义与有效目标合同。
- **同步：** 更新项目 README、字段可见性合同、第三/四章正文、第三/四/五章大纲、书稿目录及设计目录；新增 `reports/kb-action-order-review.md` 保存聚合结果和稳定 ID，不保存原始文本。未改 `plan.md`。
- **验证：** 在锁定离线 uv 环境中实际运行新动作顺序审计和更新后的 strict-prefix baseline；测试 split 未被读取。新审计结果与人工复核数字一致；全套测试未运行。
- **下一步：** 继续逐项核对剩余 51 个 intent 的 instructions/actions/KB 顺序关系；抽查并分类 74 条集合外/重复历史；再补 action 值、终止状态和允许动作评估合同。随后才决定第 5 章选择规则、检索或模型对照的范围；tokenizer 值映射和语义近重复仍待做。

## 本次继续记录：无序流程集合外动作与重复历史复核（2026-12-04）

- **外部来源补查：** 核对固定 revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97` 的 `ontology.json`。本体把 action 分为 `kb_query`、`interaction`、`faq_policy` 并列出关联 value 字段；它描述全局标注结构，不定义每个 action 对当前子流程是否可推荐、何时发生或能否重试。该事实及边界已追加到 `research/book-25-vertical-post-training/book-25-next-step-policy-context-evidence-2026-12-04.md`。
- **菜单交叉核验：** 在四个明确无序 flow 中，把 `guidelines.json` 的按钮名通过显式人工 crosswalk 映射为 action label，并验证每个指引菜单成员集与固定 `kb.json` 集合完全一致。该 crosswalk 由新脚本固定并逐次校验；不是业务审批。
- **dev 诊断范围：** 仅读取四个无序 flow 中 customer-context gold `take_action` 行，使用 gold subflow oracle 隔离动作合同；共 283 行，test 未读。简单无序集合规则下 209 行有效、74 行有例外。互斥优先级分类仍为目标不在 flow set 34、目标已出现 3、历史重复 2、历史在集合外 35。独立且可能重叠的标志是目标不在 set 34 行、历史有 set 外动作 49 行、目标已出现 4 行、重复历史 2 行；并集 74。49 行包含 73 次集合外历史 action event。
- **具体错误形态：** 34 个集合外目标由 10 种 action label 构成，全部属于固定全局 ontology 且在其他 intent 的 KB 中出现；类型计数为 `faq_policy` 16、`interaction` 16、`kb_query` 2。历史集合外 73 次事件的类型计数为 `faq_policy` 41、`interaction` 31、`kb_query` 1。代表标签包括 `pull-up-account`、`search-faq`、`search-pricing` 与 `record-reason`；回放的目标事件文本显示它们对应账号查询、FAQ/系统检索或记录带值原因等不同事件。对重复事件只确认数据中存在重复和重试轨迹，不推导所有动作均可重复；`make-purchase` 等可能有副作用的标签需独立核对。
- **任务合同决定：** 把动作工作拆成两种待选目标：预测下一条 raw action event，或从当前 flow 已核实的指引菜单里推荐客服操作。前者评估记录匹配；后者要定义菜单外查询/检索事件如何处理。当前无 SME 结论，未改标签、未自动扩大白名单、未静默过滤，也未启动动作排序/SFT。后续章节模型选型等待该目标合同冻结。
- **项目产物：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/audit_action_set_exceptions.py` 和聚合 JSON `reports/action-set-exception-audit.json`（只保存计数、revision/hash 与匿名 ID，不保存对话或事件正文）；扩充 `reports/kb-action-order-review.md`、`reports/field-visibility-contract.md` 与项目 README；更新第三、四章正文，以及第三、四、五章设计大纲和读者目录；补固定本体来源说明。`plan.md` 未改。
- **验证：** 锁定离线 uv 环境实际运行新审计脚本；四个 guideline/KB 集合相等检查通过，283/209/74 与此前结果对齐；revision/文件哈希校验通过。`git diff --check` 通过；对 11 个受影响 Markdown 文件检查本地链接与代码围栏均通过。未运行通用测试套件。
- **下一步：** 先在第三章收敛 raw event 与指引菜单建议的目标选择；继续核对其余 51 个 intent 的动作顺序和菜单/事件范围、action value 有效分母、终止状态与重复/重试语义。再看是否需要规则、检索或模型对照；tokenizer 映射与 train/dev 语义近重复仍待完成。

## 本次继续记录：全 55 个 intent 的动作目录与事件范围扫描（2026-12-04）

- **外部研究补充：** 重读固定 revision `6b8700ce67c6b37b062dd7a60abc76d7ef832a97` 的 `guidelines.json` 与 ABCD 原论文。论文对全局任务的表述强调各 subflow 对应动作序列；叶节点 task instructions 对四个 troubleshooting flow 明确允许动作任意排序。进一步核对发现 action 对象的 `text/subtext` 还包含字段操作、局部顺序和条件分支；无序 flow 的 `Make Purchase` 仍要求在单个操作内部先收集卡号与有效期，再点按钮。这区分了“动作内部字段步骤”与“多个动作按钮之间的流程顺序”。相关来源和边界已追加到 `research/book-25-vertical-post-training/book-25-next-step-policy-context-evidence-2026-12-04.md`。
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
- **项目章节与结构同步：** 更新项目 README、`reports/kb-action-order-review.md`、`reports/field-visibility-contract.md`、第三/四章正文、第三/四章设计大纲及两份读者/设计目录；在 `research/book-25-vertical-post-training/book-25-next-step-policy-context-evidence-2026-12-04.md` 加入固定版 value mapper、`-1` 忽略规则与 evaluator 分母证据。未改 `plan.md`，未将对话/目标值放入仓库。
- **复现与校验：** 锁定离线 uv 环境运行全 55 intent 动作合同扫描、dev 值/终止/重复审计，以及修复后的全 split `audit_dataset.py`。全 55 菜单映射、revision/hash、3,684 action rows、3,747 value slots 和重复/终止计数均一致。3 个审计脚本 AST 语法解析通过；受影响的 11 个 Markdown 文件本地链接/代码围栏检查通过；`git diff --check` 通过。未运行通用测试套件。

## 本次继续记录：条件式 action-name 基线与第五章落稿（2026-12-04）

- **任务边界决定：** 把“复现 raw action event”与“推荐当前菜单里的客服操作”分开。先固定一个有限测量：对 customer-context 且 gold `next_step=take_action` 的决策行，只根据当前事件前的 `delexed` 对话预测全局 30 类 action name。`gold_next_step` 仅离线筛行，不作为输入；因此该实验不是端到端 next-step/action 串联，更不是策略合法性评估。菜单建议仍需经人工审核的状态边、顺序、前置条件、值、重试/幂等和终止合同。
- **实际基线：** 锁定 ABCD revision 与 train/dev manifest，在 train 上拟合 TF-IDF、dev 上评估；训练 29,186 行、dev 3,684 行。多数类 `pull-up-account`：accuracy 19.2182%、macro-F1 0.010747；纯文本 TF-IDF + LinearSVC：83.3062% / 0.801917 / 0.831570（accuracy/macro-F1/weighted-F1）；保留历史 speaker 标记：83.3333% / 0.803018 / 0.831611。角色标记差异很小；单次 split 未做显著性或重复切分，故同时保留两种 view，不宣称一个稳定胜出。scikit-learn 配置、hash、逐类指标和混淆矩阵在 [`action-event-baseline.json`](../../projects-25-vertical-post-training/customer-support-workflow/reports/action-event-baseline.json)。
- **错例复核：** 新增 [`action-event-error-review.md`](../../projects-25-vertical-post-training/customer-support-workflow/reports/action-event-error-review.md)，列出主要混淆及四条匿名样本轨迹；不保存对话原文，也不把模型与数据记录不一致直接裁成标签错误。可复核观察包括相邻操作名称易混、先前动作与下一动作要区分，以及目标跨出当前 intent 菜单等，均只是诊断线索。
- **文稿与结构同步：** 修订第三、四、五章的相关大纲与正文；第五章先比较多数类与 TF-IDF + LinearSVC，不预设基础大模型或 SFT。新写第五章正文，更新书册目录入口、第三章任务合同、第四章章节转接、项目 README 和错例复盘报告。research 追加 scikit-learn 1.9.1 官方 `TfidfVectorizer`/`LinearSVC` API 证据；本地数字留在项目报告，不混入外部研究事实。官方 API 文档：[TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)、[LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)。
- **运行与边界：** 本轮在 Python 3.12.9、锁定 scikit-learn 1.9.1 环境成功复跑。当前容器一次运行中，纯文本 view 的 train 向量化、分类器拟合、dev 3,684 行批处理耗时为 5.539/7.871/0.725 秒；role-tagged 为 5.844/8.310/0.822 秒。未记录峰值内存、CPU 型号或线上单请求延迟。此模型实验未导出、拟合、评分或选择 test；不过更早的项目结构/固定启发式诊断读取过 test，不能把它称为全项目完全盲测。本轮未运行通用测试套件。
- **计数语义更正：** 先前记录的集合外历史 `915`（全 intent）和 `73`（四个无序 intent）是“跨后续决策前缀累计的历史出现次数”；同一 raw action turn 可在多个后续样本中重复计入，不是 915/73 个唯一原始事件。README、第三章正文与大纲已使用此口径；更早 progress 续记中的旧说法按本条更正。
- **下一步：** 逐项审核来源矩阵中的条件/前置/跨流程候选边；固定 tokenizer 后重放 action value 映射并锁定有效分母；再基于已复核的失败设计隔离 challenge set。完成这些步骤后决定菜单建议基线和后续章纲是否需要继续重排；若数据或任务合同发生变化，先回改第三章与第五章，不直接启动 SFT。

## 本次继续记录：固定 tokenizer 分母复放与第六章重写（2026-12-04）

- **固定 mapper 环境：** 上游 ABCD 固定版运行脚本选择 BERT，但 tokenizer 加载器把 `bert-base-uncased` 写成未固定 revision。本项目为可复现审计固定 `google-bert/bert-base-uncased` revision `86b5e0934494bd15c9632b12f734a8a67f723594`、Transformers 4.48.3、Tokenizers 0.21.4；词表 SHA-256 为 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`。这不是对作者历史训练资产的复刻声明。
- **精确值分母：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/audit_action_values_with_tokenizer.py`，依固定 CDS `value_to_id` 行为复放 action/context 分词、按顺序去重、短 token 过滤、100-token 上下文窗口和枚举/实体 marker 两条映射路径；优化后的重复运行计数一致，并与原有结构审计的 CDS 行数、候选槽数交叉核对。候选值槽 train/dev/test 为 29,860/3,747/3,744；`value_label >= 0` 的 evaluator 分母为 27,874/3,501/3,488；映射为 `-1`、被排除的候选槽为 1,986/246/256。非负标签不证明值语义正确。汇总报告 `projects-25-vertical-post-training/customer-support-workflow/reports/action-value-tokenizer-audit.json` 不保存对话、目标值或 token 序列；test 数字只作描述，不能据此选模型或称盲测。
- **业务状态边：** 新增 `reports/action-state-edge-review-register.json`，将十条来源候选关系登记为 `pending_business_review`，全部 `executable:false`。来源引用仍不等于经审批的前置/转移规则；不据此自动生成客服动作建议。
- **书稿和结构同步：** 修正第二章旧的静态待核数字；第五章结尾改为值分母已完成、来源边与语义近重复仍待核。第六章大纲从预设 JSON/SFT 模板改为按实际工程资产组织，新增正文“把多轮对话变成可追溯的监督样本”。正文区分 raw train/dev 决策行 105,175/13,284 与源码重建的 CDS 行 122,969/15,512/15,368，规定目标时点输入白名单、样本 lineage、原始 split/训练增强集/挑战集隔离，并记录问题先行与知识/人设先行两种扩展方法。同步第三章大纲、第四章复盘大纲、第五章目录摘要、读者目录和研究笔记中的固定版本链接。
- **未决门槛：** 十条候选状态边未获业务审核；raw action event 复现和批准菜单建议仍是不同目标；语义近重复/共享模板未审；人工/合成挑战集尚未生成。第六章不把已导出 JSONL 等同于完整 SFT 训练门通过，未启动 SFT。`plan.md` 未改。
- **检查：** 复核书稿引用的样本导出脚本及参数和项目文件存在；11 个受影响 Markdown 文件的本地链接和代码围栏检查通过；`git diff --check` 通过；tokenizer 审计与状态边登记 JSON 均可解析。未运行通用测试套件。
- **下一步：** 完成语义近重复/模板检查，并人工审核来源状态边代表项；依据这些证据选择下一条基线/挑战集范围，必要时回改第 3、5、6、9 章目录。不要将 test 上的历史诊断当作后续选型依据。

## 本次继续记录：train/dev 对话前缀近邻与话术共享初筛（2026-12-07）

- **外部研究：** 新增 [`book-25-dialogue-near-duplicate-evidence-2026-12-07.md`](../../research/book-25-vertical-post-training/book-25-dialogue-near-duplicate-evidence-2026-12-07.md)，保存 EACL 2021 对 NLP 数据 overlap 风险的研究、scikit-learn 1.9.1 TF-IDF/近邻接口事实和 ABCD 固定 README 的样本结构事实。来源支持近邻审计的动机和实现，不提供适用于 ABCD 的阈值，也不证明本地基线受到了指标膨胀。
- **项目实现：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/audit_conversation_template_overlap.py`。它只读本地 train/dev 样本，按每段对话选最长已观察决策前缀；规范化后检查精确匹配，并比较 train 拟合的字符 3–5 gram、词语 1–2 gram TF-IDF 最近邻。阈值 `0.70` 只用于待审候选队列；script/report 不保存对话文本，候选 ID 文件留在 `/tmp`。
- **实测结果：** train/dev 分别有 8,034/1,004 段对话代表前缀。NFKC、大小写折叠和空白归一后的精确前缀重复为 `0/1,004`。字符视图最近邻中位数/P90/最高分是 `0.4418/0.5508/0.8353`，达到 `0.70/0.80/0.90` 的 dev 前缀为 `11/2/0`；词语视图为 `0.3343/0.4477/0.7945`，计数为 `7/0/0`。两视图合计 18 条记录、覆盖 11 个 dev 前缀。
- **人工初筛：** 检查共享精确轮次较多的三对样本。重合集中于 FAQ 答案、FAQ 搜索动作、促销信息和排障话术等固定片段；相似度最高的两对各只有 2 条精确相同轮次，Jaccard 为 `0.1176/0.0909`，没有连续三轮以上精确重合。三组初筛没有确认整段前缀重复，但剩余候选、语义改写、模板与父案例关系仍未审；不能据此宣称无泄漏，也不能推断模型指标受影响。
- **书稿和结构决定：** 更新第六章 6.5/6.7、对应章节大纲、项目 README，新增机器报告与候选复核记录。此结果只细化数据切分审计，不改变任务主线或第五至第九章的大顺序；SFT 仍被未冻结的客服建议合同和待业务审核状态边阻塞。
- **下一步：** 复核其余 8 个近邻候选，区分固定话术复用与同模板/父案例；再按人工标签评估阈值是否有用，必要时另加语义近邻方法。不得用 test 选型。十条动作状态边仍须业务审核；完整建议合同、挑战集和 SFT 均未完成。

## 本次继续记录：近邻候选全量复核与来源场景指纹（2026-12-07）

- **研究核验：** 本轮复读 EACL 2021 重叠研究页面与 ABCD 固定 commit README。论文只支持跨任务的一般重叠风险；README 说明每段对话含用于生成提示的 ground-truth `scenario`（personal/order/product/flow/subflow），未定义稳定父案例 ID。来源信息已追加到 `research/book-25-vertical-post-training/book-25-dialogue-near-duplicate-evidence-2026-12-07.md`，不把其一般结论当成本地分数受影响的证据。
- **人工复核：** 覆盖 TF-IDF 队列全部 11 个唯一 dev 前缀；18 条检索记录合并为 12 个唯一 train/dev 候选对，均已逐对审查。10 对主要是固定 FAQ 查找/答案、排障或动作片段；同一个定价 dev 前缀的字符与词语视图命中不同 train 对话，第二个近邻复用了近似措辞的同主题固定收费答复。另 2 对像同一任务脚本家族变体：用户名找回案例复用合成身份和同一结果/核验链，订阅续费复用合成身份、金额与多项账户操作。两组措辞、轮次组织有差异，不是完整前缀重复；来源层完整 `scenario` 与 `personal` 对象也不同。没有父 ID，不能确认是共同父案例。逐例仅留 sample ID 与摘要、不保留对话正文，见 `reports/conversation-template-overlap-review.md`。
- **来源元数据审计：** 新增 `scripts/audit_scenario_overlap.py` 与 `reports/scenario-overlap-audit.json`，按 canonical JSON 的 SHA-256 对 train/dev 的完整 scenario 和 personal/order/product 子对象作相等比较。结果为完整 scenario `0/1,004`、personal `54/1,004`、order `0/1,004`、product `886/1,004` 个 dev 对象在 train 有精确对象匹配。重复 product 对象不构成父案例证据，组件复用与整段场景重复分开报告。源 JSON 为一个含 train/dev/test 的对象；`json.load` 会在内存解析整个对象，但脚本的统计只访问 train/dev，没有比较、评分或据 test 选型。
- **项目和正文同步：** 第六章 6.5/6.7、对应章节大纲、项目 README、候选复核报告及 research 均已更新。近邻机器报告与候选文件状态改为清楚区分“词面检索候选”与人工结论。`0.70` 阈值仍未校准；没有删除数据、重切官方 split、修正模型分数或声称确认泄漏。本轮不改变第五至第九章顺序，但第六章把“父案例分组”细化为待验证项；是否为两个脚本家族候选建隔离挑战组，需在挑战集设计时依据父样本/版本 lineage 决定。
- **门槛与下一步：** 语义改写审计仍未完成，ABCD 指标是否受这些重合影响未知；十条动作状态边等待业务复核，客服建议目标/输入合同未冻结，挑战集尚未生成，因此不启动 SFT。下一步先用这两种案例家族设计小规模人工/合成挑战样本草案，记录父 ID、问题、构造方式和标签依据；同时复核线上是否可见其身份/场景字段。若挑战样本证明章节知识点变化，再修订第六章及第九章，不预先锁定后续目录。

## 本次继续记录：身份与续费挑战样本草案（2026-12-07）

- **依据复核：** 浏览固定 ABCD commit 的官方 `data/guidelines.json`。Recover Username 的脚本要求从全名、邮编、电话、邮箱四项中核验三项；Manage Pay Bill 脚本要求查询账户/身份、询问客户希望支付的金额、确认付款方式并提交续订。该脚本还包含对未知金额和零金额的模拟处理指示。它们是固定 benchmark 的指引，不代表企业身份服务或真实账务接口合同；研究事实已补入 `research/book-25-vertical-post-training/book-25-dialogue-near-duplicate-evidence-2026-12-07.md`。
- **挑战草案：** 新建 `projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/challenge-samples.draft.json` 与 README，共四条人工合成案例：身份信息只有 2/4 项、找回用户名后跨子流程沿用身份、续费金额在提交前被用户更正、版本化账单知识返回 `$0` 而固定指引倾向把零改成 `$99`。每条有问题定义、构造方式、固定指引来源路径、候选处理、标签依据和审核问题；均为 `pending_review`，没有伪造 action/value gold label。
- **lineage 边界：** 两组 train/dev 候选对只登记为 `source_candidate_ids`/设计灵感；近邻报告没有稳定父案例 ID，故 `parent_sample_ids` 为空且 `parent_lineage_status` 明记未确证。草案没有复制任何原始对话文本。每条均标记不可训练、不可用于 dev 或保留评估；来源跨 train/dev，当前不独立计分。
- **可见性复核：** 挑战草案只含显式列出的合成文本和标记为 mock 的 action 返回，不读取 ABCD `scenario.personal/order/product/flow/subflow`。线上身份字段可用性、核验结果跨子流程是否有效及账单接口的真实权威来源都未确认；已补充 `reports/field-visibility-contract.md`。合成字段不构成服务输入合同证据。
- **书稿同步：** 更新项目 README 与第六章 6.6/6.7，把“尚无任何挑战样本”修正为“有四条待审草案、没有可用的挑战集”；大纲和后续目录顺序暂不改。研究事实进 `research/`，决定和交接留在本文件；未改 `plan.md`。
- **门槛与下一步：** 不运行 SFT、不报告挑战集分数，也不把草案用于训练。下一步逐条确认：身份状态的作用域/有效期、缺少线上字段时的回退、支付金额修订与提交确认、benchmark 零值规则与账单知识冲突的优先级。规则审核后再决定哪些样本可作为开发集、哪些需另造未见的保留集；若这改变第六章的数据合同或第九章方法对照，再据证据重审对应章纲。

## 本次继续记录：挑战草案审核登记表与合成 family 边界（2026-12-07）

- **新增审核材料：** 新建 `projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/review-register.md`，把四条草案的未决点拆成六项合同：身份因子门槛、身份状态作用域、付款金额状态语义、账单来源优先级、线上输入白名单、挑战样本 lineage/split。每项记录固定来源支持范围、缺失证据、可选裁定及对标签/动作/评估的影响、未裁定时的保守门槛。它是规则负责人可填写的审核材料，不是已签批政策。
- **分开 benchmark 与企业式规则：** 身份三取四和零金额改写 99 美元均只按固定 ABCD guideline 作为 benchmark 脚本规则；若本册另模拟企业式身份/账务合同，必须分 policy version/track，不能混算标签。部分付款、用户改口、核验 TTL、跨子流程复用和账本冲突处理继续待审。
- **lineage 明确化：** 四条合成样本新增 `challenge_family_id`，将同一挑战设计下的 001/002 与 003/004 分组，未来切分不得拆开。这是项目内部的合成构造分组，不确认任何 ABCD 父案例；`parent_sample_ids` 仍为空，训练/评估资格仍全部为 false。
- **同步：** 挑战草案 README、项目 README、字段可见性合同和第六章 6.6 均已链接审核台账；不改正文金标、训练管道、split、模型或 `plan.md`。研究事实沿用已固定版本的 ABCD guideline 证据记录，没有新增外部事实。
- **验收：** 本轮完成 JSON 结构、样本分组/资格门、Markdown 链接/围栏、空白格式静态检查；未运行模型或通用测试。
- **后续：** 需要业务/系统策略证据逐项填写审核表；在来源权限和策略版本明确前，不进入训练或挑战评分。审核后按裁定版本更新样本及章节 6/9 是否需修订，不能一次性锁死后续目录。

## 本次继续记录：同一挑战的政策轨道与条件标签分叉（2026-12-07）

- **固定来源复核：** 再次核对 ABCD 锁定 commit 的 `guidelines.json`。Recover Username 写明先取得四项身份信息中的三项并调用 `Verify Identity`；Manage Pay Bill 写明标准订阅金额 `$99`、零值改成 `$99`、将金额填入 `Enter Detail`，随后完成续订动作。[固定版来源](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L1549-L1558) [续费流程](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L2052-L2064)。这些话能支撑 benchmark 脚本条件，不能证明线上身份字段/账务规则。
- **新增分轨材料：** 新建 `projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/policy-track-assessment.md`，将 `source_constraint`、`dialogue_observation`、`synthetic_policy_assumption`、`unresolved` 四类依据分开；列出固定 ABCD 指引轨及身份状态、金额处理、账单冲突的合成策略假设。15 分钟核验窗口、部分付款、全额付款和冲突暂停均明确是人为实验变量，不是行业标准。
- **具体标签分叉：** 001 在固定指引下支持“三项身份核验完成前不生成用户名”的约束，但客户口述值不等于工具核验成功；002 的跨流程状态在原指引里未定义；003 的 `$20` 是最新可见请求，但部分付款/改口规则未定义；004 的固定脚本轨支持 `$0→$99`，合成冲突暂停轨给出不同候选处理。四条都没有升级为 gold label；动作推荐合同和资格门保持未定/关闭。
- **同步：** 挑战 README、项目 README 和第六章 6.6 链接新评估材料。原始挑战 JSON 未改，未改 train/dev/test、模型或 `plan.md`。
- **验证：** 检查七份相关 Markdown 的本地链接、代码围栏与尾随空格；政策评估中的 JSON 记录示例可解析；四条源草案仍为 pending 且资格门全关闭；`git diff --check` 通过。未运行模型或通用测试。
- **后续：** 若要把这些分支变成可评分挑战，先明确本轮实际要测“复现固定指引”还是“遵循某条标注为合成的扩展策略”，并对该目标定义动作/状态标签；每个轨道独立审核、独立报告，不合并准确率。

## 本次继续记录：挑战决策记录契约与分层错误分析（2026-12-07）

- **新增项目契约：** 新建 `projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/decision-record-contract.md`，将一条记录限定为 `challenge × policy_track × decision_point × target_mode`，并区分 `script_step_reproduction`、`raw_action_event`、`approved_menu_recommendation` 与 `challenge_policy_decision`。脚本步骤不再被默认为原始 action 标签或批准菜单建议。
- **字段与错误分析：** 契约要求事实带来源状态（例如 customer-reported、tool-returned、system-verified），状态更新保留前值/新值，guard 绑定规则版本，决策包含动作类型/参数和不确定原因。以样本 003 给出未批准的示意记录，分开 `amount_due=48` 与最新 `requested_payment_amount=20`；示例中所有资格门关闭，不作为 gold label。
- **书稿与索引同步：** 挑战 README、项目 README 和第六章 6.6 已链接决策记录契约。正文增加的只是项目产物入口及现有数据合同边界，不改目录和已观察结果；未改 challenge 原 JSON、数据 split、模型、研究事实或 `plan.md`。
- **验证：** 原始挑战 JSON 仍有四条 pending 且全部资格门关闭；决策记录 JSON 示例可解析；七份 Markdown 的本地链接、围栏和尾随空格检查通过；`git diff --check` 通过。未运行模型或通用测试。
- **下一步：** 用该契约分别定义 raw event 复现记录与 challenge policy decision 参考记录，不互换分数。然后检查 001–004 每个字段是否能追溯到显式输入/合成知识，完善候选 reference entries，仍不打开训练/评估资格。

## 本次继续记录：身份核验事件的时间与账户边界扩展（2026-12-07）

- **问题定位：** 复查 `b25-cust-ch-002` 后发现，它只有前一流程核验成功的合成对话/动作描述，没有事件 ID、`verified_at` 或 `subject_account_id`。所以它能暴露“核验事件元数据缺失”，不能检验身份复用 TTL、时间边界或账户关联。
- **固定来源边界：** 在线重新核对固定 ABCD `guidelines.json` 的 Recover Username 与 Manage Pay Bill 段落。来源列出各流程自己的 Verify Identity 步骤/字段，但没有定义跨流程复用、时间窗口、事件账户绑定或事件时间戳。[Recover Username 固定指引](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L1549-L1558) [Manage Pay Bill 固定指引](https://github.com/asappresearch/abcd/blob/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/guidelines.json#L2052-L2064)。因此 15 分钟仍只是本项目的合成压力测试变量，不是 ABCD 规则、行业标准或生产建议；没有新增 research 知识条目，因为上述固定来源事实及边界已记入现有对话近重复证据记录。
- **v0.2 扩展：** 新增 `projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/challenge-samples.draft-v0.2.json`，含 005–009 五条结构化合成样本。005/006/007 是同账户事件年龄 899/900/901 秒；008 是 300 秒前但主体账户不匹配；009 是成功状态和账户相同、`verified_at` 缺失。扩展 JSON 显式列出 `source_flow`、事件 ID/状态、主体账户、事件时间及当前目标账户和决策时点，方便分离状态提取、时间计算、账户关联与未知值处理。
- **版本与 lineage：** 初始 [`challenge-samples.draft.json`](../../projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/challenge-samples.draft.json) 四条保持原样。新五条与 001/002 使用同一项目合成 `challenge_family_id`，其 `source_candidate_ids` 仍只表示设计灵感；`parent_sample_ids` 为空、未复制原文，不确认 ABCD 父样本关系。九条样本均为 `pending_review`，train/dev/heldout 资格全为 false。`synthetic-session-reuse-15m-v0` 把 900 秒暂解释为包含边界，但该假设未获批准；缺时间戳只能说明无法证明时间门通过，具体回退动作仍未裁定。
- **项目和正文同步：** 更新挑战 README、政策轨道评估、审核登记表、决策记录契约、项目 README 及第六章 6.6/6.7。评估草案现区分 002 的“缺元数据”与 005–009 的“边界可计算/不可计算”；章纲的 6.6/6.7 职责不变，因此没有改章节大纲、总纲、目录或 `plan.md`。
- **验证：** JSON 检查确认原四条加新五条共九条、ID 唯一、父 ID 为空、原文未复制、标签待审且资格门全部关闭；时间差复算为 899/900/901/300 秒，009 时间戳缺失。七份 Markdown 共检查 75 个本地链接、围栏配对、尾随空格和两段 JSON 示例，均通过；`git diff --check` 通过。未运行模型、训练或通用测试。
- **下一步：** 按决策记录契约为不同 `policy_track_id × target_mode` 分别写 raw event 复现与合成策略决策的候选 reference entries；逐条审计 001–009 的事实来源、显式输入和状态更新。审核记录未补齐前继续关闭全部训练/评估门，不把 900 秒解释转成 gold label。

## 本次继续记录：分离原始 action reference 与合成政策 reference（2026-12-08）

- **源候选复核：** 使用固定 ABCD 导出 manifest 回查了四个 `source_candidate_ids`。四条全部是 `decision_speaker=agent`、`gold_next_step=retrieve_utterance`、`gold_action_label=null` 的回复行；因此只能解释设计灵感，不能充当 raw action event 标签或合成样本的父样本 ID。逐 ID 元数据见[字段 lineage 审计](../../projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/challenge-field-lineage-audit.md)。
- **原始事件契约：** 新建[raw action event reference 契约](../../projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/raw-action-event-reference-contract.md)。准入目标行要求 `speaker=action`、`targets[1]=take_action` 且 `targets[2]` 非空；记录固定 source commit/hash、split、`convo_id`、源轮索引、`turn_count`、稳定 `sample_id` 和目标之前的输入时点。当前没有 challenge 到该类源 action turn 的确认映射，故未伪造 raw reference。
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
- **交付文件：** 更新[候选 reference JSON](../../projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/challenge-policy-reference-candidates.draft.json)、[决策记录契约](../../projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/decision-record-contract.md)、[政策轨道评估](../../projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/policy-track-assessment.md)、审核登记表、挑战 README、项目 README 与第六章 6.6/6.7。候选总数为 17 条（身份轨 12 条，初始挑战 5 条）；全部 `pending_review`，train/dev/heldout eligibility 全为 false。无 raw action event reference；未改挑战业务文本、目录/章纲或 `plan.md`。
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

- **前册术语盘点：** 更新第25册[简介](../../book-25-vertical-post-training/简介.md)，按领域适配/SFT/PEFT、偏好对齐、RL/RLVR、蒸馏、安全对齐、安全评估、相邻行为控制和多模态指令微调分组，列出前24册的代表性方法术语及章节入口。该表是供后续查漏的初始索引，不代表第25册已实操，也不把训练、反馈数据、评估和运行时控制混作同一类方法。垂域人设一致性训练仍是待补查缺口。
- **模型候选判断：** 用户提出 Qwen2.5-3B-Instruct。官方模型卡显示它是已做过后训练的 3.09B 指令模型，因此适合作为客服任务的通用指令基线；若要从预训练模型开始走 SFT，应另评估同系列 Qwen2.5-3B Base。当前 shell 有 40 个逻辑 CPU、约 251 GiB RAM，但 `nvidia-smi` 无法连接 NVIDIA 驱动。内存容量不显紧张；3B CPU 推理速度与 SFT/LoRA 训练时长均未实测，不能说完整训练链路已能在本机跑通。模型卡与许可证、硬件观察及边界见 [research 记录](../../research/book-25-vertical-post-training/book25-qwen25-small-model-candidate-2026-12-08.md)。
- **暂定安排：** 不冻结模型选型。保留 3B-Instruct 作基线候选、3B Base 作 SFT 起点候选；若实际训练必须在当前 CPU 环境完成，再加入更小 Base 模型比较，并用最小加载、推理和 SFT/LoRA 运行决定可行性。许可证按最后选定的确切 checkpoint 再核对。
- **本轮检查：** 简介中的 36 个 Markdown 链接均为本地链接且目标存在；`git diff --check` 通过。没有下载或运行模型，没有运行训练或测试套件。
- **下一步：** 依据前24册术语索引与全流程覆盖要求，重审第25册总纲、目录和阶段/章节契约，标记每项为需讲解、需实操、需比较或不纳入并写明理由；同时先确认硬件训练路径，再做小模型候选的加载和最小训练实测，避免将模型卡规格当作机器实测。

## 本次执行方式补充：代码由仓库交付、用户侧运行（2026-12-08）

- **用户确认的协作方式：** 第25册项目代码、配置与启动命令照常在仓库中编写；用户会在容器中启动，或手动迁移项目到其他机器执行，再回传具体情况。后续实验不要求局限在当前工作 shell。
- **对模型与硬件判断的影响：** 当前 shell 没有可见 NVIDIA 驱动，不构成排除 3B/4B 模型或训练方案的依据。仍需在实际运行机器上记录 GPU/显存、CPU、内存、容器与依赖版本、数据路径，并据真实日志报告吞吐、峰值资源、训练时间和评估结果；本地未执行的实验不能写成已完成。
- **交付习惯：** 每个可运行阶段应同时提供可迁移的源码、配置/依赖说明、数据与输出目录约定、明确启动命令及预期产物；对可能改变的硬件、模型缓存或路径设置做配置化。用户执行后依据其回传日志继续排错、分析并推进下一阶段。
- **后续：** 总纲与目录重审时将“异机/容器可运行的实践交付”作为全册实施约束，不以当前 shell 能否承担训练来缩小模型候选；后续仍先做最小可复现实验，避免一次启动造成大规模资源消耗。

## 本次硬件可见性复核：宿主机有四张 V100（2026-12-08）

- **复核经过：** 用户提醒当前可以执行 `nvidia-smi`。普通受限 shell 执行仍报无法连接 NVIDIA 驱动；经授权在沙箱外执行同一只读命令成功。后续硬件判断采用成功读取的宿主机结果，并保留普通 shell 与宿主机权限边界。
- **实测输出：** 宿主机显示 4 张 Tesla V100-PCIE-32GB；Driver 570.124.06、CUDA 12.8。读取时 GPU 0/1/3 显存分别约占用 4,488/4,486/12,606 MiB，GPU 2 占用 4 MiB；有其他 Python 进程占用部分显存，不能假定卡独占或显存全空。
- **更新结论：** 之前“当前 shell 没有可见 GPU/驱动”的说法只适用于普通受限 shell，不能代表宿主机硬件。将小模型候选和训练讨论更新为“宿主机有 V100，但目标容器/当前训练进程的 CUDA 访问、可用卡和框架兼容性待用户侧核验”。仅凭 `nvidia-smi` 不宣称模型已加载、推理已跑通或训练已验证。
- **执行交接：** 后续交付启动命令时，在用户目标容器内首先输出 GPU 型号、CUDA/PyTorch 可用性、可见设备及剩余显存；根据回传的真实容器输出选用单卡、限制显存占用/批量或改模型大小。模型、依赖与训练命令仍配置化，供用户容器或迁移机器执行。

## 本次完成：第25册全流程目录与章纲重建（2026-12-08）

- **结构状态：** 按用户确认的“以一个项目为锚点、覆盖从通用模型到垂域模型主要后训练步骤”的定位，将总纲升级到 v0.2 全流程重置版。目录改为 30 章，现有 01–30 章纲覆盖数据/问题构造、CPT/DAPT、SFT、LoRA/QLoRA、评估回归、人类偏好、Reward Model、PPO-RLHF、DPO 及变体、RLAIF/Constitutional AI、拒绝采样、Verifier/RLVR/GRPO、PRM、离线与 on-policy/多教师蒸馏、人设一致性、安全 SFT/偏好对齐、全球安全红队、跨阶段选型、服务、反馈闭环和交付边界。
- **问题先行已落实到目录：** 目录与总纲明确：如果某阶段现有数据没有暴露相应缺口，先按项目设定构造、标注和审核有 lineage 的样本，再运行对应后训练方法；核心阶段不能因为基线或原始数据简单而跳过。可构造的挑战样本与原始/企业生产数据分开记账；阶段内比较方案、保留失败和回归，并按项目结果动态修订后续章纲。
- **代码执行约定已纳入总纲：** 每项可运行实践应交付源码、配置、依赖/版本、数据与输出路径及启动命令，支持用户在容器或异机执行。用户回传设备、依赖、日志、资源、训练时长和评估后再分析；未执行项目不记作已实测。
- **导航同步：** `book-25-vertical-post-training/简介.md` 的标题已改为“从通用模型到垂域模型——客服流程后训练全流程实战”；书册 `目录.md` 和写作规范下第25册 `目录.md` 均已同步为 30 章规划，并逐章链接当前章纲。此前旧版 12 章目录不再代表现行路线。
- **正文状态和历史边界：** 书册中已有的 01–06 章正文仍是旧路线草稿，需对照 v0.2 章纲逐章改写；目前不能称 30 章正文已完成，也没有补写 07–30 章正文。此前关于“基线可达标即跳过 SFT/只选择所需训练方法”的早期目录表述由本次全流程定位覆盖。
- **硬件更正：** 同日提升权限只读 `nvidia-smi` 确认宿主机为 4× Tesla V100-PCIE-32GB，Driver 570.124.06/CUDA 12.8；部分卡已有其他 Python 进程占用显存。普通受限 shell 无法与驱动通信，目标容器/训练进程的 CUDA 可见性、剩余资源、依赖兼容性和模型训练性能均未验证。详见 [Qwen 小模型候选及硬件记录](../../research/book-25-vertical-post-training/book25-qwen25-small-model-candidate-2026-12-08.md)。
- **研究与校验：** 本轮组织/技术覆盖研究记在 [后训练范围与项目组织研究](../../research/book-25-vertical-post-training/book25-posttraining-coverage-and-structure-2026-12-08.md)。检查简介、总纲、目录、30 份章纲及硬件研究记录共 35 个 Markdown 文件、105 个本地链接目标，均存在；`git diff --check` 通过。没有下载或运行模型、训练代码、服务或测试套件。
- **下一步：** 从新版总纲/章纲开始写第一阶段正文，并逐项交付可迁移的审计/训练代码与启动方式。每推进到训练门先确认目标容器的 GPU/框架环境；由用户执行后依据回传结果再更新进度和后续目录。旧版正文只能作为历史材料，不能直接沿用与新版定位冲突的结论。

## 本次定位补充：实操覆盖完整术语，章节结构保持可变（2026-12-08）

- **用户进一步明确的学习结果：** 读者应能跟着本册真正走完从通用模型到垂域模型的后训练全过程，能实际开始项目、准备各类训练信号、配置并运行技术、评估结果、归因并尝试改进；还要能解释各方法为何出现、要解决什么问题、适用场景、优缺点和工程取舍，以便形成可用于面试的实操理解。
- **“覆盖”的含义已收紧：** 前24册中检索到并列入本册范围的每个后训练术语/技术，都须匹配一个实际运行的最小闭环。权重训练/更新技术要准备对应样本与环境、运行代码、检查训练产物、评估并尝试迭代；反馈来源、评估方法、安全治理和运行时控制则执行其对应数据/审查/对抗测试流程。仅列在简介、章纲或差异表里不算实践完成。高成本方法可用适配小模型和短 run，但不得以只跑一个代表方法替代台账中的其他方法。
- **阶段图采用“共同主线 + 隔离方法分支”：** 每项方法从合适的 Base、Instruct 或前序 checkpoint 独立启动并保留代码、数据版本、配置、日志、产物和评测。评估不通过、产生回归或代价不合适的分支可以归档淘汰、不流转后续；只有通过准入门的候选进入下一主线阶段。被淘汰表示该分支的项目选择，不表示技术未走过。
- **目录和章纲不冻结：** 用户再次明确，当前总纲、目录、章节数和逐章大纲都是可调整工作材料，不是不可修改标准。随着项目真实问题、方法覆盖缺口、运行阻塞和用户环境结果，可以新增/删除/拆分/合并/重排章节；章节划分不能反过来限制术语覆盖。本册当前 30 章只是 v0.3 工作地图。
- **覆盖台账：** 新建[后训练实操覆盖台账](book-25-posttraining-practice-coverage-2026-12-08.md)，当前纳入 57 项方法/工程术语，覆盖 CPT/DAPT、全参数与 assistant-only SFT、PEFT/Adapter/LoRA/QLoRA、RM/PPO-RLHF、DPO/IPO/KTO/ORPO/SimPO、RLOO/REINFORCE++、RLAIF/Constitutional AI、Best-of-N/拒绝采样、RLVR/Verifier/Outcome Reward/PRM/GRPO 与其清单变体、各类蒸馏、人设、安全训练/审查、全球红队、评估治理、Steering、Model Editing、Unlearning、Prompt/RAG/Memory 和多模态指令/安全评估。所有条目当前标记待实操；已做的 ABCD 审计与挑战设计不冒充训练技术完成。
- **文档调整：** 总纲更新为 v0.3，要求清单内各项均有实操，不再允许只挑一个同族代表；第10、16、20、21、22、30章章纲强化了 QLoRA/adapter、偏好/RL 更新变体、过程奖励模型、全词表蒸馏及相邻控制方法的运行要求。简介链接术语台账；书册目录和设计目录注明章节/顺序/数量可随实操修改。尚未贸然增加多模态或相邻方法专章，是否拆出章节留到进入对应实操阶段时按材料体量与项目证据决定。
- **新增研究边界：** 研究记录补入 TRL 多模态 SFT 文档、EasyEdit 官方知识编辑/steering 项目和 ICLR 2025 LLM unlearning 评测边界，支持将相应术语设计为独立支线；这些是外部方法可行性证据，不是本项目已运行结果。见 [后训练范围与项目组织研究](../../research/book-25-vertical-post-training/book25-posttraining-coverage-and-structure-2026-12-08.md)。
- **校验状态：** 全流程目录更新和覆盖台账均为规划/交接材料；没有下载或训练模型。当前范围内 38 个 Markdown 共检查 127 个本地链接目标，均存在；`git diff --check` 通过。之后按第一阶段实际推进情况动态确定正文和章节边界。

## 本次再次确认：总纲与逐章大纲均为可迭代假设（2026-12-08）

- **用户补充：** 总纲可以随着项目实践继续优化；当前目录中的每章、章内小节和大纲，以及是否需要插入新章，都不能当作完全固定、不可修改的标准。
- **执行解释：** 章节标题、章节数量、顺序、章内层级、技术与章节的分配关系都是当前工作假设。实操中若出现内容过载/不足、先后依赖不成立、需要新的攻关锚点、原有章节难以承载方法差异，或覆盖台账发现遗漏，应及时同步修订总纲、目录和受影响章纲；可增删、拆并、插章、重排，必要时重新界定项目路线。不能为了维护现有目录而压缩真实攻关过程。
- **保持不变的是学习目标而非章节形状：** 纳入范围的后训练术语需要完成与其类别匹配的真实实践闭环；当前目录只是组织材料的临时方式，不是覆盖验收合同，也不对后续正文形成不可修改的结构约束。实操证据、结构决定与遗留问题继续写入本进度和覆盖台账，外部研究事实另记 `research/`。

## 本次完成：第一章项目合同与验收正文（2026-12-08）

- **正文重写判断：** 第一章主题与当前章纲仍适配，采用主题思想不变重写。旧稿停留在泛化退款助手描述，没有呈现项目当前的核心任务陷阱：83.33% raw-action dev accuracy 只预测已知 `take_action` 行中的记录动作，不代表策略合规、可用建议或端到端解决。正文现以该实测边界作为立项入口。
- **按项目证据回修章纲：** 01 章纲在任务定义、输入/输出、验收面板和阶段门处补明四类 target mode 的分离（raw event、固定指引步骤、合成政策假设、获批菜单建议），并登记当前状态：9 条挑战样本/17 条候选参考仍 pending，train/dev/heldout 资格门关闭；approved menu 轨尚未开放。此变化只修订第一章契约，不增加新章；若实际训练后主题超出章内容量，仍可继续拆章/插章。
- **新建项目产物：** `projects-25-vertical-post-training/customer-support-workflow/project-charter-v0.1.md` 将项目目标、角色责任、决策时点输入、候选输出、不同任务轨道、验收面板、阶段门与当前证据落到可维护文档；保持“草案/待审批”状态，不冒充企业合同或真实 SLA。项目 README 更新为相同的产品假设，并链接该合同与覆盖台账。
- **正文覆盖：** 第一章现讲清楚垂域任务能力、客服/消费者/模型/人工责任、决策时点可见性、隐藏 gold 信息泄漏、任务轨道不可混分、覆盖/模型晋级两层验收、无 SLA 时的阈值纪律、各阶段交付及用户在容器/异机运行回传证据的方式。明确公开 benchmark、合成扩展和企业生产数据的边界。
- **研究依据：** 新建[第一章项目合同与验收设计证据](../../research/book-25-vertical-post-training/book25-ch01-project-charter-and-acceptance-evidence-2026-12-08.md)，本轮核验 ABCD NAACL 原论文和固定 README、NIST AI RMF 1.0 测量要求、OpenAI Model Spec Evals 的 rubric/人工复核做法，以及 Hugging Face Training Agents 以可运行课程贯穿后训练方法的组织实践。外部来源只用于支持可追溯测量、行为维度和项目式组织；没有将其阈值、分数或规则移植为本项目生产结论。
- **当前状态与下一步：** 第一章合同已形成可读初稿，具体业务策略、菜单边、challenge 标签资格、最终大模型输入模板和业务阈值仍未冻结。下一步进入第二章，核对数据/知识资产来源和许可，再依据实际字段、可见性与后续运行补全 contract；模型训练仍未启动，目标容器 GPU 条件仍待用户侧实测。

## 本次继续记录：第二章数据来源、版本与 manifest（2026-12-08）

- **动态结构原则继续有效：** 用户再次强调，总纲可以优化，章内目录和是否新增章节要由后续真实实践决定；当前章节结构不是固定标准。此要求已在上方“总纲与逐章大纲均为可迭代假设”中记录，现行总纲/目录也把 30 章标为工作地图。第二章的 2.1–2.6 只对应本次数据来源审计范围，后续若领域语料、知识、人设、偏好或安全数据的实际准备暴露出新的独立攻关任务，应调整章节结构。
- **正文与章纲：** 重写第二章以纳入实际文件版本、辅助资产哈希、split/派生 CDS 口径、决策时点可见性、train/dev 近重复复核、挑战样本 lineage 和可复现 manifest。章纲同步强调实测近邻结果、test 已访问边界和 manifest 核验；旧有正文遗漏的部分因此有了可复查的项目记录。
- **manifest 与导航：** 新增 `projects-25-vertical-post-training/customer-support-workflow/manifests/abcd-v1.1.json`，固定仓库 revision、主数据字节数/hash、辅助文件 hash、split 和 schema、test 使用状态、挑战审核门、许可范围未决项。主数据 hash 于本轮在本机快照复核一致；辅助文件 hash 引用既有固定版本审计报告。manifest 是项目元数据而非数据许可，也不包含对话副本；项目 README 已添加入口。
- **证据边界：** 新研究记录核对固定 revision 的 README 与 MIT LICENSE，结论仅为 README 未逐项说明数据资产许可范围，不能从仓库含 MIT LICENSE 推导每份数据资产均获同等授权；并以 DVC 与 Harvard 可复现研究指南支撑哈希/来源/原始与派生资产分离的工程做法。相关新发现写入 `research/book-25-vertical-post-training/book-25-abcd-workflow-dataset-evidence-2026-12-03.md`。
- **验收与状态：** manifest JSON 可解析；第二章与章纲 2.1–2.6 对齐；本章、章纲、项目 README、研究记录、进度、总纲与读者目录中的本地链接及代码围栏静态检查通过；`git diff --check` 通过。未运行训练、模型或测试套件。第二章仍是启动数据审计说明，ABCD 不等于企业生产数据，训练尚未启动。
- **下一步：** 进入第三章任务与行为合同，把 benchmark event、固定指引复现、合成政策假设和待审批菜单建议继续分开；若实际标签审查或后续后训练准备出现章纲无法承载的必要工作，按证据回修目录/章纲，不受当前 30 章数量约束。

## 本次继续记录：第三章任务轨道与行为合同（2026-12-08）

- **实际触发的结构修订：** 当前项目合同采用 `raw_action_event`、`script_step_reproduction`、`challenge_policy_decision`、`approved_menu_recommendation` 四个互不混分的 target mode；旧第三章大纲却把“向客户生成回复”列为并行任务。项目合同明确模型当前只为人工客服提供流程建议、不自动向客户发回复，因此修订 3.1 章纲，回复草拟改为未来单独定义的范围，不能借用 `retrieve_utterance` 排序标签。此次未增加章节，修正了章节目标与现行项目合同不一致的问题。
- **正文重写：** 第三章按 v0.3 章纲改写为四条目标轨、决策时点输入/target schema、动作与字段/政策校验、助手角色卡、安全行为分类和交付/未决项。保留 source event、benchmark 指引、项目合成规则与获批业务合同的来源边界；用 `$0→$99` 与合成冲突暂停轨示范同一案例在不同目标下不能共享标签。条件式 `83.33%` raw-action 基线仍限定在 gold `take_action` 样本，不外推成菜单建议或端到端成功。
- **项目合同产物：** 新增 `contracts/task-behavior-contract-v0.1.md`、`contracts/role-card-v0.1.md`、`contracts/safety-behavior-policy-v0.1.md`。它们把 target mode、输入边界、轨道内评测、人工客服助手人设、隐私/注入/越权/多语言/过度拒答风险写成可修订对象；均为个人项目草案，未获企业规则审批，未进入模型训练，也不代表能力已实现。项目 README 和项目 charter 增加入口。
- **动作状态与数据门：** 复核固定状态边登记表：10 条候选边仍全部 `pending_business_review`，总执行门为 false。挑战草案仍是 9 条样本、17 条候选参考，训练和评估资格保持关闭；安全、人设条款只定义后续造样本和评估的初版目标，不打开这些门。
- **研究证据：** 新建[第三章任务与行为合同证据](../../research/book-25-vertical-post-training/book25-ch03-task-behavior-contract-evidence-2026-12-08.md)，记录固定 ABCD README/论文的监督与隐藏 gold 字段边界，以及 NIST AI RMF GenAI Profile 和 OWASP 2026 Prompt Injection/LLM 风险分类的用途与限制。外部框架只支持风险分类与监督思路，不被当作零售政策、阈值、认证或本项目实测结果。
- **目录状态同步：** 书册目录与设计目录改为记录 01–03 已按新版方向重写/适配，04–06 仍待核对修订，避免把已改内容继续标成旧稿。
- **静态验收：** 11 份相关 Markdown 的 175 个本地链接、围栏和章节 3.1–3.6 与章纲对应关系通过；3 份相关项目 JSON 可解析；状态边计数为 10 条、全 pending 且 `executable=false`；`git diff --check` 通过。未运行模型、训练或测试套件。
- **下一步：** 进入第四章用已有项目基线和错误地图确定实测边界。现有动作菜单未批准，不能把其结果写成生产建议能力，也不能据此跳过本册必做的 SFT、LoRA 和其他覆盖方法。

## 本次继续记录：总纲可优化、逐章结构按项目证据动态更新（2026-12-08）

- **用户再次确认结构治理方式：** 总纲可以随着实际项目和方法覆盖的发现而优化；每章的详细目录、是否拆并章节、是否需要插入新章都不是冻结标准，要等后续阶段遇到具体问题和实际材料后再更新。当前 30 章只是工作索引。稳定的是“实操覆盖清单和读者从通用模型走到垂域模型的学习承诺”，不能用调整目录来删掉必须实践的方法。
- **第四章发现的具体依赖问题：** 当前旧章纲把 Base/Instruct 生成基线、客服帮助性/人设基线和安全多语言基线放在第四章；项目尚无通用模型本地运行结果，运行环境要先在后续准备。当前已有的 9 条合成挑战草案与 17 个候选参考仍待审核、训练和评估资格门关闭，不能把它们说成已建立的安全/人设评测集。若现在把这些写成既有成果或为其预先固定章节，会超出现有证据。
- **实际结构决定：** 将第四章职责收敛为已经有报告支撑的 ABCD 样本与分母、raw `next_step` 和 speaker 基线、55 类子流程到指引目录基线、动作/值/终止合同审计、有限错例复盘。章名和大纲同步修改；没有在此时插入生成模型基线章。待模型/运行环境和可评分的难例、安全数据实际准备好后，再依据运行规模和教学内容决定单独插章或并入适当章节。
- **资料同步：** 修订本册总纲中的稳定主线/可变结构关系；更新设计目录、读者目录、第四章章纲及正文标题/收尾。正文加入 HELM 多指标评估、NIST GenAI Profile 生命周期风险测量、OpenAI 应用评估指南和 ASAPP 推荐目标工程复盘的边界说明。外部事实与来源见[第四章基线与错误地图研究记录](../../research/book-25-vertical-post-training/book25-ch04-baseline-error-map-evidence-2026-12-08.md)。
- **交付状态：** 当前没有重新跑模型、训练或测试套件；第四章中的统计仍引用此前报告，未改指标或分母。静态检查覆盖 7 份相关 Markdown：本地链接、围栏配对、第四章正文与章纲标题一致性通过；本轮涉及的已跟踪文件 `git diff --check` 通过。尚不新增训练或生成基线结果。
- **下一步：** 依照当前工作地图继续准备模型/运行环境或处理优先级最高的合同与数据门；在用户侧运行环境与挑战样本审核门实际通过后，再重新审视是否要加入生成模型/Safety baseline 独立章节。结构审查不改变术语覆盖台账的未完成状态。

## 本次继续记录：第五章模型候选与可迁移加载探针（2026-12-08）

- **结构原则继续生效：** 按用户再次确认的要求，总纲可优化，单章小节、章节数量与是否插入新章都是工作假设，须随项目实际问题和运行结果更新。本轮据此把第五章旧有动作名称 TF-IDF 基线内容移交第四章职责；第四章正文已经承载该基线与错误地图，不丢弃其结果。第五章改为模型角色、V100 运行条件和加载探针；目标容器结果回来后，仍可拆章、扩章或调整训练模型路线。
- **模型候选：** 继续保留用户提出的 Qwen2.5-3B-Instruct，作为已后训练通用指令基线候选；固定模型 revision aa8e72537993ba99e69dfaafa59ed015b17504d1。添加 Qwen2.5-1.5B Base（revision 8faed761d45a263340a0528343f099c05c9a4323）作为较小训练候选，添加 Qwen2.5-3B Base（revision 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b）作为可选同规模起点。许可证标记与公开模型卡记录入研究；1.5B Base 的 Apache-2.0 候选身份不代表硬件训练已验证。最终训练起点须等用户运行报告和阶段训练步数的真实结果。
- **运行栈选择：** 按宿主 V100/Volta 证据，探针暂以 FP16、PyTorch 2.10.0 cu128、Transformers 5.27.0 为候选组合。官方 PyTorch 2.11 发行说明明确 cu128/cu129 轮子已移除 Volta 支持，PyTorch 2.10 cu128 仍支持 V100。此环境尚未在目标容器安装或验证，当前仅是可复核启动方案，不报告兼容成功。
- **代码与书稿交付：** 重写第五章正文并同步该章大纲；新增 projects-25-vertical-post-training/customer-support-workflow/scripts/probe_model_runtime.py、独立 requirements-model-probe.txt 和[第五章研究证据记录](../../research/book-25-vertical-post-training/book25-ch05-model-runtime-evidence-2026-12-08.md)。脚本以固定合成客服提示检查模型/Tokenizer 读取和短文本生成，记录固定 revision、包版本、可见 GPU/compute capability、加载耗时、token 计数、allocated/reserved 峰值和失败信息；不读取 ABCD、不写模型训练，也不把探针结果当任务质量分数。用户可分别运行 3B-Instruct、1.5B Base，按第一份日志决定是否加载 3B Base。
- **范围和遗留项：** 项目 README 已加容器启动命令，书册目录更新第五章初稿状态。推理报告目录约定为 projects-25-vertical-post-training/customer-support-workflow/reports/model-runtime-probe/。第一次只执行加载与生成探针；全参数 SFT、LoRA/QLoRA、RM、PPO、GRPO、蒸馏等必须在各自阶段单独锁库并跑真实最小训练/评估闭环，不据本次探针跳过。尚待用户在目标容器执行并回传 JSON、nvidia-smi/框架信息、错误和显存余量。
- **本轮运行状态：** 没有安装大模型训练依赖、下载或运行任何模型，也没有启动推理、训练或测试套件。后续仅做静态目录/链接与补丁空白检查；脚本语法与运行行为尚未实机验证。

## 本次继续记录：第六章训练信号格式与 raw-action SFT 分支（2026-12-08）

- **分母解释：** 29,190/3,684 是 train/dev 中全部 raw action rows 的数量，转换器没有追加“此前至少有一条 customer 轮”的筛选。它与后续仅在 customer-context 样本上跑的模型基线口径可能不同；输出 manifest 会显式记下 row-selection policy。
- **任务条件：** 转换后的训练目标明确假设下一条记录的类型已知为 action event，只预测其动作名称；它不训练 event type 分类、不判断是否应该触发动作，也不评价动作的业务合规性。正文示例、脚本 system 指令、输出 manifest 与 README 已同步这一条件。
- **结构原则继续生效：** 用户再次确认，总纲、章节目录、小节层级、章节数及是否插入新章都可随项目实际调整；当前目录只是工作地图。本轮据第六章正文与项目数据合同的落差修订 6.2.1，并按正文已有内容细化和对齐 6.1、6.2、6.5、6.6 的小节层级，未为维持既有章数而限制后续方法覆盖。
- **真实数据合同复核：** `build_decision_samples.py` 导出 train 105,175 行、dev 13,284 行 agent/action 混合决策前缀；但 raw-action-event reference contract 只接受源 `action` 行，且要求 `take_action` 和非空 action label。agent 回复行及其近邻候选不能当作动作参考。故本次 SFT 转换不预测 `next_step`，只在离线筛选 action 行后，用历史预测 ABCD 记录的 action name；这仍是 benchmark event reproduction，不是获批菜单建议。
- **脚本与来源追溯：** `prepare_sft_raw_event.py` 现拒绝非 action 行作为目标，校验固定 ABCD commit/data hash、导出 manifest 的 split 行数与压缩 JSONL 文件哈希，拒绝覆盖已存在结果，并在 lineage 中同时保存原始数据集 hash 与输入导出文件 hash。前缀源行预期仍为 train 105,175/dev 13,284；筛选后预期 SFT action 行数为 train 29,190/dev 3,684。`build_decision_samples.py` 的 split manifest 已增加 `file_sha256`，故运行新版转换器前需要用更新后的构建器重新生成输入导出和 manifest。
- **同步修改：** 第六章正文与完整章纲已对齐小节层级，新增了人设/安全/知识 SFT 的独立小节，并同步 raw-action target 语义、源行/过滤后计数、命令与文件追溯口径；项目 README 也更新相同转换边界，正文链接到两个脚本和 README。第六章相关方法格式研究依据在[训练信号格式证据](../../research/book-25-vertical-post-training/book25-ch06-training-signal-formats-evidence-2026-12-08.md)。挑战草案的审批和使用资格未改变。
- **状态边界：** 未执行前缀导出器或 SFT 转换器、未运行模型/训练或测试；新增/修改代码仍待用户目标容器实跑验证。拿到 manifest、行数、hash 或错误输出后再复核数据转换，并据实际 SFT/后训练攻关点继续调整目录，不将当前 30 章当冻结结构。

## 本次继续记录：第七章难例、知识版本和行为样本（2026-12-08）

- **用户重申的结构原则：** 总纲可以优化；逐章目录、章内小节、章节数量和是否插入新章都要由后续实际问题与材料决定。当前章目只能作为临时组织方式；实操遇到新训练信号、评估单位或内容规模需求时，及时拆并/增删/重排，不因既有目录形状缩减方法覆盖。
- **据实际样本设计回修章纲：** 原第七章只有六节，未明确给同一场景派生 SFT、偏好、AI feedback、Verifier、PRM 和红队信号的边界。本轮扩为七节，新增“同一场景分流成不同训练信号”，细化 family 控制变量、知识有效时点、人设与当轮偏好、良性安全邻居及独立准入门。现有 30 章数量未改；若后续各方法样本/运行显示需要独立教学单元，再按实际材料决定拆章或新增章。
- **新增挑战知识资产：** 新建 `projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-v0.1.json`，包含完全虚构的物流延迟规则 1.0/1.1，模拟 48 小时到 24 小时版本调整、有效期、临界值与时间缺失。阈值明确不是行业标准/生产政策，知识条款全部待审。
- **新增样本批次：** 新建 `challenge-drafts/knowledge-persona-samples.draft-v0.1.json`，ID 010–018 共九条：版本选择与时间边界 5 条、当轮偏好与跨会话记忆边界 2 条、引用注入与帮助性邻居 2 条。三个 challenge family 均为人工构造且没有 ABCD 父样本/对话副本；记录 policy/role/safety 版本、候选行为和 review questions。010–014 使用 `challenge_policy_decision`，015–018 使用 `assistant_behavioral_response`；样本包默认及资格门均关闭。与既有 001–009 合计 18 条待审挑战草案，原 17 条参考候选不变。
- **实际触发的合同升级：** 新样本表明，角色/安全的自然语言响应不能仅作为合成 policy decision 的附属 rubric，否则会把响应质量与结构化决策混分。新增 `contracts/task-behavior-contract-v0.2.md`，定义第五种 target mode `assistant_behavioral_response`；v0.1 保留为历史版本。同步第三章正文与章纲、项目 charter、角色卡、项目 README、样本包 source artifact 和挑战 README。此次改的是任务组织契约，不增加章节数。
- **正文与导航：** 新建第七章正文初稿，落到版本化知识、手算 010–014 的 30h/23h59/24h/缺失场景、偏好与记忆分界、引用注入的良性邻接，以及同一场景成为不同训练/评估信号时所需字段。新增 `knowledge-drafts/README.md`；同步挑战 README、项目 README、书册目录与设计目录状态，并在正文给出外部实践来源链接。
- **输入可见性修正：** 初版样本状态曾包含预先计算的 elapsed hours，会让时间推理被答案泄漏。本轮静态审查移除模型可见的派生时长，只保留原始决策时点和更新时间；派生时差只用于人工审核/verifier 断言。每条记录显式保存来源、无父样本、pending 状态和三个关闭的资格门，避免仅依赖批次默认值。
- **研究记录：** 新建[第七章挑战样本设计研究记录](../../research/book-25-vertical-post-training/book25-ch07-synthetic-challenge-design-evidence-2026-12-08.md)，整理 OpenAI evaluation guide/cookbook、Anthropic safety evaluation 与 subtle misalignment 研究、NIST AI RMF GenAI Profile 的实践支持范围和限制。来源支持 provenance、边缘场景、家族对照、人工审核等方法，不提供本地阈值，也不证明本项目模型效果。
- **当前状态：** 本章交付的是结构化挑战草案，不是 SFT 目标、preference pair、approved rubric 或独立评估集；新增样本全部 pending review / 不可训练 / 不可评分。没有运行模型、训练、评估或红队；历史 17 条 reference 仍待审。
- **静态验收：** 知识与样本 JSON 均可解析；010–018 ID 唯一，family 数量为 5/2/2，按时间戳复算时差为 30/30/23 小时 59 分/24 小时；样本可见字段没有预先计算的时长，9 条均为 synthetic、pending review 且三个准入门为 false。第三章目标模式分配为 010–014 policy decision、015–018 assistant behavioral response。15 份相关 Markdown 检查 211 个本地链接且无失效，代码围栏配对通过；第七章 7.1–7.7 正文与章纲对齐，第三章正文/章纲/合同均体现第五种模式。`git diff --check` 通过；未运行模型、训练、测试套件或红队。
- **下一步：** 先复核规则生效区间、时差计算、角色/记忆断言和 017/018 邻接关系；需要独立审核时保留资格门关闭。根据后续能否得到可判定的自然语言 rubric 和各类训练信号，决定是否修订 target mode/合同、拆分本章或插入新章；不可把 30 章视作封版目录。

## 本次继续记录：第八章 DAPT 语料链路与章纲动态回修（2026-12-08）

- **用户再次确认目录治理：** 总纲可以随完整后训练目标优化；每章目录、章内层级和是否拆并/插入新章，都要等实际数据、审核、运行和结果出现后再判断。当前章节结构不是不可修改标准。这个约束继续指导第八章及后续章节，不用维护 30 章的固定形状。
- **实际触发的章纲更新：** 第八章原来把 DAPT/SFT/RAG 路线、语料、训练、评估和选择压成五个宽泛部分；本轮基于真实项目资产将其细化为六段：三种方法的任务边界、ABCD 无监督文本提取、数据隔离、受控 DAPT、语言模型指标之外的验收、权重/检索/行为监督选择。当前问题仍能在第八章内连贯处理，因此暂未插入新章；用户侧运行和后续审核若带来独立工作量，再按证据决定拆章/增章。
- **语料边界决定：** 固定 manifest 记有 train 8,034 段/176,434 轮、dev 1,004 段/22,380 轮。首轮只从固定 ABCD revision 的 `delexed` 字段提取 customer/agent 文字，排除 action、targets、scenario 与 test；使用 train 建训练语料，dev 建验证文本。公开仓库 LICENSE 对每项数据资产的覆盖范围未获 README 说明，所以原始/派生文本保持本地、不提交 Git。近重复复核发现 train/dev 共享 FAQ/模板话术；dev 语言模型 loss 仅为开发指标，不宣称盲测。
- **待审知识样本处理：** 第七章的虚构政策资产只有一个 family；010–018 和 reference 仍 pending，准入门关闭。本轮没有将其混进 DAPT 语料，也不声称能测政策吸收。若未来要比较参数记忆与 RAG，需要先扩充独立知识 family、审核规则和 reference，并按 family 隔离 heldout。
- **代码交付：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/build_dapt_corpus.py`（固定源 hash 校验、`ijson` 只迭代 train/dev、仓库外输出 JSONL 与来源 manifest）和 `scripts/train_cpt.py`（Transformers Trainer causal-LM 训练/评估、Base revision 固定、EOS 及 block packing、smoke/main/resume/eval-only、hash/loss/perplexity/资源报告）。新增 `requirements-dapt.txt`，锁定 Transformers 5.27.0、Accelerate 1.16.0、ijson 3.6.0，PyTorch CUDA wheel 单独按目标环境安装。
- **书稿与导航同步：** 新增第八章正文初稿和章纲；同步设计目录、读者目录及项目 README 的脚本入口。研究事实写入[第八章领域适配证据](../../research/book-25-vertical-post-training/book25-ch08-domain-adaptation-evidence-2026-12-08.md)。CPT/DAPT 在[实操覆盖台账](book-25-posttraining-practice-coverage-2026-12-08.md)仍为待实操，只有用户容器实际运行、任务/保留能力评估和结果复盘齐备后才能更新。
- **静态验收：** 两份新增 Python 脚本通过 `python3 -m py_compile`；8 份相关 Markdown 检查 163 个本地链接均存在，代码围栏配对通过，第八章正文和章纲 8.1–8.6 标题一致；`git diff --check` 通过。补充了 V100 的 PyTorch 2.10.0 + cu128 候选安装命令，依据见第五章运行环境研究记录；目标容器兼容性仍待用户验证。未安装 PyTorch/训练依赖、未读取数据集、未下载模型、未运行 DAPT/模型评估或测试套件。
- **下一步用户侧运行：** 在目标容器按第五章确认的 PyTorch/CUDA 环境安装 DAPT 依赖；使用本地固定 ABCD 文件先构建 `/tmp/book25-dapt-corpus`；检查 corpus manifest 和数据条数后运行 20-step smoke。回传 manifest、`run-report.json`、完整启动命令、异常/显存与关键日志后，再复核数据和训练表现；主实验从同一 Base revision 单独启动，不从 smoke checkpoint 接续。若语料可用性、运行回归或后续知识评估扩大章节职责，重审目录，不把当前结构冻结。

## 本次继续记录：第九章 SFT 全参数训练与 assistant mask 实操入口（2026-12-08）

- **结构治理继续按用户要求执行：** 总纲可依据项目证据优化；逐章目录、章内层级、章节数量及是否新增章节都不是不变标准。第九章当前五节用于组织现有 SFT 数据与训练链路；现阶段内容能在一章内连贯讲清，暂不增章。等 Base 评估、训练、两种 loss scope 对照和容器资源结果返回后，若出现独立攻关点或内容过载，再重排、拆并或新增章节。此调整不得减少后训练覆盖台账中的技术实操。
- **任务边界：** 本章先用 `raw_action_event` 做受限 SFT：给定下一条记录已知为 action event，只从此前角色标注历史复现 ABCD 记录的动作名；不是 event-type 分类、获批菜单建议或客户回复。固定源筛选计数预期为 train 29,190、dev 3,684，需用户侧重新导出后核对 manifest/hash；test 不导出，dev 已用于开发。待审的合成政策、人设和安全样本不进入此训练分支。
- **训练代码：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/train_sft_raw_event.py`，含 manifest/源版本/行数与数据哈希核验、稳定 dev 子集、chat-template prefix 对齐、assistant 结束 token 检查、旧历史截断、full-sequence 与 assistant-only labels、全参数可训练性断言、checkpoint resume、dev loss 与 greedy JSON/action-name 指标，以及设备/显存/软件版本报告。预测 sidecar 不含对话正文；输入、模型和输出目录都要求放仓库外。
- **依赖与启动说明：** 新增 `requirements-sft.txt`（Transformers 5.27.0、Accelerate 1.16.0；PyTorch CUDA wheel 仍单独安装），补项目 README 的数据转换、preflight、Base dev baseline 和 200-step assistant-only 启动命令。第九章正文提供 full-sequence 对照、断点恢复与完整 dev 复评命令。章节区分 Base/Instruct、模板与 loss mask、受限 raw-event 指标和策略效果边界。
- **正文/大纲同步：** 新增 `book-25-vertical-post-training/chapters/09-监督微调SFT.md` 正文初稿，调整章纲到与当前工程资产一致的 9.1–9.5，并让正文标题和章纲标题逐项一致；同步读者目录和设计目录的初稿/待实跑状态。当前目录仅是工作地图，后续样本审核和真实训练结果仍可改变小节安排或增章。
- **实操覆盖状态：** 全参数 SFT 与 assistant-only SFT 在[覆盖台账](book-25-posttraining-practice-coverage-2026-12-08.md)仍为“待实操”。脚本、依赖与命令已交付，但容器兼容性、显存、checkpoint、loss 和生成指标都没有本地实验结果；LoRA 不可代替全参数 SFT 的闭环。
- **静态验收：** `train_sft_raw_event.py` 和 SFT 数据转换器通过 `python3 -m py_compile`；6 份相关 Markdown 的本地链接与围栏检查通过，正文与章纲 9.1–9.5 标题一致；`git diff --check` 通过。未加载 ABCD 训练样本、未下载/加载模型、未运行 SFT、未运行测试套件。
- **下一步用户侧运行：** 按 README 先重建固定 train/dev 前缀、生成 raw-event SFT manifest，再运行 preflight；确认 target 行数、样本 hash、prefix/mask 和截断报告后，跑 Base 的 256 条稳定 dev baseline，再分别跑 assistant-only 与 full-sequence 短分支。回传输入 manifest、preflight、两份 `run-report.json`、设备/峰值显存、启动命令与错误样本 ID；结果回来后做失败复盘、判断是否缩小模型/上下文或调整本章结构。

## 本次继续记录：第十章 LoRA、QLoRA 与 IA3 参数高效实操（2026-12-08）

- **目录按实际技术分支回修：** 原 10 章宽泛列出 LoRA/QLoRA 和“其他 adapter”，但覆盖台账要求运行一个非 LoRA PEFT 路线。核对 PEFT v0.22.0 的 Qwen2 IA3 模块映射后，将具体方法选为 IA3，并把章名与正文调整为 LoRA、QLoRA、IA3 三条独立分支。IA3 是激活缩放型 PEFT 方法，不等同于经典 bottleneck adapter；如后续台账/运行发现还需另一类 adapter，章节可继续拆分或补支线。此改动遵从章节目录可迭代原则，不改本册实操覆盖承诺。
- **实验比较合同：** 三支沿用第九章固定 Qwen2.5-1.5B Base revision、同一 raw-action manifest、assistant-only loss 和相同 generation 指标。LoRA 与 QLoRA 首轮均 `all-linear`，保持注入范围一致；首轮使用同一 AdamW 配置，paged optimizer 作为独立内存选项。另保留 LoRA q/v target 消融。IA3 按 PEFT Qwen2 mapping 使用 q/v/down projection，并以 `down_proj` 标为 feed-forward 模块。全部分支隔离存放，不使用 test。
- **新增研究证据：** 建立[第十章 PEFT/LoRA/QLoRA/IA3 研究记录](../../research/book-25-vertical-post-training/book25-ch10-peft-lora-qlora-ia3-evidence-2026-12-08.md)，核查 LoRA、QLoRA、IA3 原论文，PEFT 0.22.0 的 IA3/量化/checkpoint 接口，Transformers 5.27.0 与 PyTorch/Accelerate 依赖要求，bitsandbytes 0.50.2 的 GPU 支持边界及 V100 CC 7.0。论文数字仅视作其自身设置结果；V100 架构达到软件说明的最低计算能力不等于当前容器兼容通过。
- **代码/依赖交付：** 新增 `scripts/train_sft_peft.py`（共享 SFT tokenization、mask、样本选择和 generation 指标；支持 LoRA、NF4+double-quant QLoRA、IA3，记录参数量/版本/显存/预测 hash及数据 provenance）、`scripts/compare_sft_runs.py`（只有底座/data/dev/loss合同相同才生成对照表）、`scripts/merge_sft_peft_adapter.py`（校验 adapter sidecar 与底座 revision，再合并导出并记录产物 hash）。新增 `requirements-peft.txt`，锁 Transformers 5.27.0、Accelerate 1.16.0、PEFT 0.22.0、bitsandbytes 0.50.2；PyTorch CUDA wheel 按目标容器单独安装。
- **正文与导航：** 新增第十章正文草稿和实操章纲；同步读者目录、设计目录、项目 README 与覆盖台账。正文包含分支训练、完整 dev eval、对照、resume、adapter 加载/合并与输出解释。LoRA、QLoRA、IA3 状态仍为“待实操”，代码交付不是运行结论。
- **尚待用户环境验证：** 本轮未安装本章依赖、未下载/读取训练数据或模型、未运行 GPU 训练。仍需用户确认 Python>=3.11、Torch/CUDA/Transformers/PEFT/bitsandbytes 组合、Qwen 模块注入成功、V100 4-bit kernel、checkpoint resume、adapter 加载与 merge 数值行为。合并 QLoRA 时加载同 revision 全精度底座，不能假定等于量化底座推理。
- **下一步：** 目标容器先装现有 PyTorch CUDA wheel 与 PEFT requirements，再依次跑 LoRA/QLoRA/IA3 preflight、短训练、相同全量 dev 评估和一次 merge。回传完整命令、run-report、预检、模型 hash、OOM/kernel traceback 与少数类错例后，按实际结果调整 rank、target、学习率或章节结构；目录、章内标题和是否插入独立 adapter/部署章保持可修改。
- **本轮静态核对：** 训练/合并/报告比较脚本及全参数 SFT 血缘变更通过 `python3 -m py_compile`；9 份相关 Markdown 的本地链接目标存在；`git diff --check` 通过。未安装新依赖，未做 GPU、数据或模型运行。

## 本次继续记录：第十一章 raw-event 全量评估和错误定位（2026-12-08）

- **结构修订触发：** 第十一章旧章纲承诺同一章评测任务、知识、人设、安全与通用能力，但当前唯一可评分的模型分支仍是条件式 `raw_action_event` 动作名复现；001–018 合成挑战与 policy/persona reference 尚待审核、资格门关闭。为了不把没有 gold/评估合同的维度写成可运行评测，本轮将第十一章收敛到当前已有数据合同能兑现的 Base/SFT/PEFT 全量 dev 对照、JSON/动作指标、标签与上下文切片、逐样本差异和人工错误复核。知识、人设、安全和通用能力分别留给相应评估轨准备后开展，第二十七章负责横向综合；大纲可继续按实际训练和样本审核结果拆改。
- **新增评估工具：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/analyze_sft_errors.py`。脚本校验输入 manifest、dev JSONL/lineage hash、完整 dev 行数、run report 与预测文件 hash、共同 Base revision、任务合同、序列长度、截断统计、结束 token、贪心解码策略和生成上限；按动作标签、上下文轮数、此前客户轮数、最近说话者与逐样本截断状态汇总 JSON 有效率、exact action accuracy、macro-F1、support 和混淆；对齐 sample ID 统计 Base/训练分支的逐样本涨跌。输出 `error-analysis-report.json` 与不含原文的 `error-review-queue.jsonl`。错误分类只表示 `invalid_json` / `wrong_action_name` 症状，根因须人工结合本地原始样本、输入模板和训练报告核查。
- **逐行截断记录补齐：** 将 `context_turn_count`、`prior_customer_turn_count` 和 `last_context_speaker` 加到 SFT lineage sidecar，manifest 格式更新为 `raw-action-event-sft-v0.3`。同时在共享 SFT generation prediction sidecar 中新增 `truncated_for_max_seq_length`，由 tokenizer 预处理里的真实截断动作逐样本生成；分析器增加截断/未截断切片，旧预测缺字段时标为 `not_recorded`。这不是从长对话轮数推断截断。新报告哈希会随预测字段改变，用户需用当前脚本重跑 Base/SFT/PEFT 完整 dev 评估后再分析。
- **正文和目录同步：** 新增[第十一章正文初稿](../../book-25-vertical-post-training/chapters/11-SFT评估与错误归因.md)，重写[第十一章现行章纲](../../写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/11-SFT评估与能力回归.md)，同步书册读者目录、设计目录、项目 README 和第九章对后续回归责任的说明。正文明确 `raw_action_event` 不等于获批建议或流程成功；现有 dev 已用于开发，历史 test 访问意味着不能称完全盲测；不会填入尚未运行的模型指标。新增[评估与错误分析来源记录](../../research/book-25-vertical-post-training/book25-ch11-evaluation-and-error-analysis-evidence-2026-12-08.md)，依据 Anthropic 2026 eval 工程文及 EleutherAI `lm-evaluation-harness` 官方任务文档解释评估集、grader 和自定义生成指标的边界。
- **静态验收：** 最终 `analyze_sft_errors.py`、修改后的 `train_sft_raw_event.py` 和 `prepare_sft_raw_event.py` 执行 `python3 -m py_compile` 通过；设计章纲与正文 11.1–11.7 标题一致；9 份相关 Markdown 检查 171 个本地链接无缺失；`git diff --check` 通过。未加载数据/模型、未启动 SFT/PEFT 或评估，也未运行测试套件。
- **待用户侧运行：** 先继续按第九、十章命令跑 Base/SFT/LoRA/QLoRA/IA3；为比较分别用 `--eval-only --eval-limit 0` 生成新的完整 dev report 和 predictions，再调用 `analyze_sft_errors.py`。若已有旧预测，须重新评估以包含逐行截断标志；如果只有旧 lineage，可由新分析器从 role marker 回退推导上下文轮数并在报告标记来源。回传 run reports、预测 hash、error report、错误队列对应的人工复核记录与资源信息，再判断下一轮是修模板、补数据/方法配置还是回改章节结构。分析器输出本身不是训练/方法已实践的闭环，覆盖台账仍待实跑。

### 补充核验：结构约束与当前工作区校验边界

- 用户再次确认：总纲可以优化，逐章目录、章内大纲以及是否插入章节都应由后续实际问题和证据决定；该要求已记录在上方“总纲与逐章大纲均为可迭代假设”，现行总纲与读者目录也明确将章节结构标为工作地图。本次不因此冻结或扩展第十一章之外的结构。
- 复核结果：第十一章正文与章纲的 11.1–11.7 标题一致；9 份相关 Markdown 中 171 个本地链接均有效且无尾随空格；三个相关 Python 脚本 `py_compile` 通过；对本次 Book 25 涉及的已跟踪文件执行定向 `git diff --check` 通过。
- 整仓 `git diff --check` 当前仍报告 `book-24-llm-inference-engine/chapters/23-prefix-caching与prompt-cache.md` 第 250、253、256、259、262、265 行有尾随空格。这些行不属于本次 Book 25 修改，因此未改动；不能据此把本轮定向检查描述成整仓检查通过。
- 以上均为静态检查，没有读取训练数据或运行模型；Base/SFT/PEFT 完整 dev 评估与错例人工复核仍待用户在目标容器完成。

## 本次继续：第十二章偏好比较流程与动态目录原则再次确认（2026-12-09）

- **用户再次明确结构可变：** 总纲可以随项目事实优化；当前逐章目录、章内大纲与章节数量都只是工作假设。后续真实项目情况可能要求改章、拆章、并章、重排，或插入新章，不能把已有章节/章纲当成不可修改的约束。现行第25册总纲和读者目录已表达这一原则，本次把用户再次确认写入交接；除实操证据触发外，不因本次重申而预先改动章节结构。
- **第十二章交付范围：** 新增正文 `book-25-vertical-post-training/chapters/12-偏好数据与人工反馈.md`、相应章纲、项目偏好 rubric、四对手写合成候选和 `prepare_preference_review.py`；同步项目 README、读者目录和覆盖台账。外部研究依据记于 `research/book-25-vertical-post-training/book25-ch12-human-preference-data-evidence-2026-12-08.md`，包含 InstructGPT 人工比较、偏好分歧/平局、Anthropic HHH/RLHF 风险讨论，以及 TRL 不同 trainer 的数据接口差异。
- **已执行的采集准备：** 在仓库外的任务专用目录分别为两个 reviewer 生成盲化随机顺序 packet，四对候选在两包间顺序均随机改变。packet 仅用于流程演练；候选仍为手写合成、待审，没有人工标注回传、模型生成候选或 DPO/RM 训练数据。
- **单人练习与多人复核：** 标注脚本升至 `preference-review-pipeline-v0.2`，新增 `--min-raters`（默认 1）。一个人的单人选择可用于个人练习，但报告和导出 sidecar 标为 `single_rater_preference`，不称为多人共识；多人输出要求所有已提交判断一致。需更强依据时设置门槛至少为 2，安全、隐私、政策边界和歧义样本应优先独立复核。导出仍要求样本审批和 `preference_train=true`，当前四条样本资格门仍关闭。
- **未完成边界：** 尚未收到任何真实人类偏好标签，也没有模型候选、reward model、PPO 或 DPO 实验结果；本章当前只交付 rubric、盲化采集/审计入口和待审样本，不表示偏好学习实践已闭环。下一步待目标模型分支有实际输出后再构造可比较候选、标注与审计，并根据分歧或新增挑战决定是否修订章纲或增章。

## 本次继续：第十三章 Reward Model 训练与审计（2026-12-09）

- **结构可变原则再次确认：** 用户再次说明总纲可以继续优化，当前逐章目录、章内大纲和是否插入新章都只是当前工作假设，后续应按真实样本、技术运行、失败和用户容器结果修订。本次按实际任务边界重排第十三章，但不把新结构视为后续不得修改的标准；本原则也继续适用于全册。
- **触发结构回修的项目事实：** 第九至十一章的实际 SFT 目标是 raw_action_event 动作名 JSON 复现；第十二章的人类偏好目标是 assistant_behavioral_response，即面向人工客服的自然语言建议。两者不是相同任务。确定以固定 revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` 的 Qwen2.5-3B-Instruct 作为一个可选通用指令候选来源；以后如生成同 target mode 的 assistant-response SFT checkpoint，可另开比较分支。raw-action SFT checkpoint 不接入本章 Reward Model。
- **第十三章现行工作结构：** 将原五部分展开为六部分：Bradley–Terry 排序目标；偏好来源/target mode 准入和 family split；兼容起点、scalar score head 与 LoRA/全参数；TRL 运行和 max_length 过滤审计；独立偏好与长度/来源/标签切片；进入 PPO 前的证据门。对应正文已新增于 `book-25-vertical-post-training/chapters/13-Reward-Model训练与审计.md`。这次展开是因当前数据与工程接口需要逐项交代，不锁定未来章内标题或单章边界。
- **代码与数据交付：** 新增 `requirements-reward.txt`（TRL 1.19.0 等版本）、`prepare_reward_model_data.py`（仅接受人工审核偏好，family 分组切分和 manifest hash）、`train_reward_model.py`（单 GPU FP16/LoRA 默认分支、score head 保存、过滤后样本数、训练与产物 hash）和 `audit_reward_model.py`（pairwise score、长度差、family、来源和可选 audit tags 切片）。第十二章人工审阅导出脚本升到 v0.3 并透传可选 audit_tags；四个手写 pilot 增加事实来源、记忆边界、注入/隐私和过度拒答标签。标签仅用于人工复核分组，不是偏好答案。
- **研究与目录同步：** 新增/补充 [第十三章 Reward Model 研究记录](../../research/book-25-vertical-post-training/book25-ch13-reward-model-evidence-2026-12-09.md)，核对 InstructGPT、TRL v1.19.0 文档/源码/依赖元数据、Reward Model 过优化和 V100 精度限制。修改第十二章候选来源边界，新增第十三章正文，更新现行章纲、设计目录、读者目录、项目 README 和覆盖台账。现行目录仍是工作地图，后续是否拆章/并章/插章由实操触发。
- **未完成边界：** 四对候选仍为人工手写、pending_review、无训练/开发/留出资格；当前没有兼容目标模式的模型生成候选、人工偏好标签、可供训练的 Reward Model 数据、训练产物或独立 holdout 结果。RM 覆盖台账保持“待实操”。未安装依赖、未加载模型、未执行训练或评估。TRL 1.19.0 与 Transformers 5.27.0/PEFT 0.22.0 的目标容器兼容性仍未验证；`requirements-reward.txt` 中 PyTorch 需按容器 CUDA 单独安装。
- **下一步：** 先在已审核的 assistant_behavioral_response prompts 上生成多 family 的目标模型候选，明确保存模型 revision、采样参数和候选 lineage；按第十二章盲化评审，保留训练/validation 与未调参人工 holdout 的隔离。获得可准入数据后运行 split、LoRA 短 run、实际有效行数复核和 score audit，再根据错误、偏差、显存和容器兼容结果调整数据/代码/章纲；不得用 raw-action SFT 输出替代响应策略。


## 本次继续：模型候选生成与偏好准入血缘补齐（2026-12-09）

- **结构仍是工作假设：** 用户再次确认总纲可随实际项目优化；各章目录、章内大纲和是否插入章节都要由后续数据、失败、训练与容器结果决定，当前结构不得成为不修改的标准。本轮没有为维持章数而限制第十二、十三章流程；后续若真实偏好采集或 RM 运行暴露独立攻关点，再拆并或新增章节。
- **候选生成入口：** 新增 projects-25-vertical-post-training/customer-support-workflow/scripts/generate_preference_candidates.py。脚本只接受仓库外 prompt 副本中经过审核的行，要求匿名审批代号和时间；固定 Qwen2.5-3B-Instruct revision，为每个 prompt 采样两个回答，并记录逐候选 seed、解码参数、模板 hash、软件版本、输出文本 hash、prompt 文件 hash 和 source contract。生成行仍是待盲审，训练/开发/保留资格均关闭。第十二章、项目 README、rubric 和实操覆盖台账同步了提示审核与运行状态；官方 Transformers chat-template API 证据记入 research。
- **审核文件保持不可变：** 发现旧流程要求修改候选 JSONL 的审批状态和资格，但 review private key 同时绑定候选文件 hash；改文件会令审核证据无法匹配。第十二章脚本增添 approval-template 子命令，创建与候选文件 hash 绑定的外部审批 sidecar；导出 canonical preference 必须提供 sidecar，且要求已批准 prompt、明确审核人/时间、资格门和一致人工选择。候选 JSONL 在盲审后不改写。审批准入同时禁止同一 pair 被分配给训练和评估，或同时作为 development 与 heldout。
- **lineage 与 RM 防误用：** private key、canonical preference、RM split、训练 manifest 和审计记录现保留 chosen/rejected 两侧各自模型来源、revision、生成配置和文本 hash；审计能按两侧模型来源切片。修复偏好数据准备脚本中 prompt_origin 变量的引用，并将 RM split manifest 升到 v0.2。RM 入口默认拒绝全合成 prompt 数据，明确的 smoke flag 会把产物标为不可晋级。
- **未完成：** 当前四条 prompt 仍待审核；未启动模型生成、未收集人工标签、未创建正式审批 sidecar、未导出 RM 数据、未安装依赖或训练/审计 Reward Model。现有四个合成 family 即便未来跑通也只用于流程练习；RM 覆盖台账保持待实操。用户后续在目标容器按第十二章命令审批提示并生成候选，完成盲审和审批 sidecar，再提供报告/数据 hash 与运行信息后，继续复核 split、LoRA RM 与审计结果。
- **本轮静态核对：** 五个偏好/RM Python 模块 AST 解析通过；十二份相关 Markdown 的 228 个本地链接有效，代码围栏成对、无尾随空格；定向 git diff --check 通过。未运行测试套件、依赖安装、数据集读取、模型下载或训练。

## 本次继续：第十四章 PPO-RLHF 接口与准入设计（2026-12-09）

- **结构仍按真实项目演进：** 用户再次确认总纲允许优化，逐章目录、章内目录及是否新增章节都不能当作固定标准；后续根据数据、模型兼容、失败、评估和目标机器结果调整。本轮为第十四章补充细化章纲和正文，不代表后续章节数量已经锁定。
- **方法和版本核对：** PPO 按 policy rollout、reference KL、Reward Model 末端分数、value/GAE 和 clipped policy/value 更新讲解。官方资料表明 TRL v1.19.0 的 PPO 文档入口不存在，v1.9.0 有 `trl.experimental.ppo.PPOTrainer`/`PPOConfig`、LoRA 下禁用 adapter 作为 reference 的行为，以及即使关闭 eval strategy 仍构造 eval dataloader 的实现细节。新增 `requirements-ppo.txt` 隔离锁定 v1.9.0；不复用第十三章 TRL 1.19.0。原论文、InstructGPT、TRL 与 Qwen 官方来源见 [第14章研究记录](../../research/book-25-vertical-post-training/book25-ch14-ppo-rlhf-evidence-2026-12-09.md)。
- **小模型与上游接口：** 目标支线暂定固定 revision 的 Qwen2.5-0.5B-Instruct；现有第十三章默认 RM 是 3B，因此 PPO 前需要用同一审核偏好集另训匹配的 0.5B RM。现有第九至十一章是 `raw_action_event` 动作 JSON，不兼容 `assistant_behavioral_response` 自然语言 policy；训练入口拒绝把它接入。未来若做出相同目标模式的项目 SFT，可通过 run-report 和 PEFT adapter 接入；在此之前只提供明确标记的通用 Instruct 实验分支。这是一个需后续实际执行验证的上游缺口。
- **新增交付：** 新增第十四章细化章纲和正文；新增 `prepare_ppo_prompt_pool.py`，只将 RM train split 转为 chat-template token IDs、hash-bound prompt manifest，并标出 synthetic pilot；新增 `train_ppo_rlhf.py`，固定单卡、LoRA policy、匹配 policy/RM base 与 revision、RM artifacts hash、冻结 holdout audit 和人工准入 sidecar，输出独立失败/资源/模型 manifest；新增 PPO 依赖、官方研究记录。更新读者目录、设计目录、项目 README 和后训练实操覆盖表。
- **资源和工程边界：** 0.5B policy、RM、value 三个 backbone 在 FP16 的原始权重合计估算约 3 GB；显存还需容纳 activation、rollout、中间张量和可训练参数状态，所以这只是权重粗估，不是 V100 可运行承诺。reference 在 PEFT 方案中通过禁用 adapter 共用 policy base。value backbone 冻结并只训 score head是小模型低显存支线，须用真实 rollout、value loss 和实际峰值显存验证。
- **未完成与交接：** 仍没有已批准偏好训练集、0.5B RM checkpoint、冻结人工 holdout audit、RM 人工准入 sidecar、assistant-response 项目 SFT、PPO output 或同一盲测 SFT/DPO/PPO 比较。TRL 1.9.0 与锁定依赖、Qwen 序列分类/value head、模板、OOM 边界均未在目标容器验证；没有安装依赖、下载模型、读取训练数据或执行训练。覆盖表将 PPO 保持“待实操”。下一步仍先按第十二章获得并审核候选、标签和 split；随后分别运行 0.5B RM、冻结 holdout audit 和 PPO 小短跑，回传 manifest、日志、显存和人工结果，再决定是否修订前置 SFT 结构或增拆 PPO/比较章节。
- **静态核对范围：** PPO 两个 Python 文件 AST 解析通过；8 份相关 Markdown 的 197 个本地链接有效，围栏成对且无尾随空格；目标文件定向 `git diff --check` 通过。没有运行模型脚本或自动化测试。

## 结构原则补充：当前总纲、章目和章纲均可按实情修订（2026-12-09）

- 用户再次明确：总纲可以优化；每章目录、章内大纲、章节顺序和是否需要插入新章节，应等实际项目遇到的问题、方法运行结果、样本审核与设备反馈出现后再决定。当前任何章节与章纲都不是完全不能修改的标准。
- 执行方式：先按当前工作地图推进可验证的项目步骤；遇到任务目标错位、方法接口断层、独立攻关点或实际结果要求拆分/合并/重排时，及时回改总纲与目录，并记录触发证据和影响范围。不得为了保持目录稳定而压缩问题，也不因“目录可变”而预先臆造章节。
- 本轮触发的待办：第九至十一章只训练/评估 `raw_action_event`，而偏好/RM/PPO 分支需要 `assistant_behavioral_response`。下一步先形成该响应任务的审核准入、SFT 数据出口和训练/人工评估接口，再依据审核与目标容器结果决定是在现有章节内加分支，还是新增/重排章节；在此之前不把当前章目当作接口合同。

## 本次继续：补齐 assistant_behavioral_response SFT 与盲化评估入口（2026-12-09）

- **用户结构约束再次确认：** 总纲可优化；章节目录、章节顺序、章内大纲和增删章节都必须依据真实数据、训练、审核与容器结果持续修订，当前目录不是不可修改的标准。因实际发现 raw-action SFT 不兼容后续自然语言偏好/RM/PPO，本轮扩充第九至十一章工作地图与第十章 response-LoRA 接口；是否进一步独立成章，等待真实审核/运行证据，不预定结论。
- **响应型样本补全：** 在 `challenge-drafts/knowledge-persona-samples.draft-v0.1.json` 增加 b25-cust-ch-019–026，使 `assistant_behavioral_response` 当前有 12 条手写合成样本、六个 challenge family，覆盖伪报副作用、政策缺口、隐私/身份和安全帮助性。所有 015–026 仍是 pending review，训练、dev、holdout 准入全部关闭；candidate behavior 仅供审核参考，不是答案。
- **审核与训练数据出口：** 新增 `prepare_sft_behavioral_response.py`：生成外部 reviewer packet 和待填写模板；只有人工重新编写 approved target、显式复核当前项目行为约定、开个人学习训练门、填写 reviewer/time，并按 family 分离 train/dev/holdout 后才导出数据。输出 manifest 记录源、合同和文件 hash；任一 split 空、家族跨 split、source 被修改或审批缺失都会拒绝导出。
- **全参/LoRA 训练与 PPO 接口：** 新增 `train_sft_behavioral_response.py`，默认固定 Qwen2.5-0.5B-Instruct revision `eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2`，支持 full 与 LoRA；保留显式 assistant mask、prompt-prefix 检查、结束 token 检查、超长拒绝、运行报告与 artifact hash。LoRA report 暴露 PPO 项目策略入口要求的 target mode、base ID/revision 和 adapter config/hash。此接口尚未在目标环境运行，尚无可接入 PPO 的 adapter。
- **盲化 rubric：** 新增 `contracts/behavioral-response-rubric-v0.1.md` 与 `review_behavioral_sft_predictions.py`。响应预测不含 reference/model/family；review packet 随机排序并隐藏 family 映射，人工可按 reviewer 数、维度分布、关键失败、clarification、分歧和隐藏 family 输出 audit report。没有自动安全通过阈值。
- **研究和目录同步：** 新增 [响应型 SFT 研究记录](../../research/book-25-vertical-post-training/book25-assistant-response-sft-evidence-2026-12-09.md)，依据 Transformers chat-template/greedy-generation、TRL assistant-only loss、PEFT gradient-checkpoint 官方接口及固定 Qwen revision；修改第九、十、十一章正文与细化章纲，更新第十二至十四章接口描述、读者目录、设计目录、项目 README 和后训练覆盖台账。第十章仅在同一 response target 上比较 full/LoRA；raw-action 上已有的 QLoRA/IA3 不与 response 任务混排。
- **未完成边界：** 尚未收到人工审核答案、行为约定复核、训练资格、family split、导出数据、模型预测、rubric rating 或训练日志。没有安装依赖、下载/加载模型、读取训练数据或执行训练/生成/评估；响应支线样本量小，只能作为流程 pilot。DPO/RM/PPO 对同一 prompts 的跨阶段成对比较和 response LoRA 容器兼容性仍待后续实操。
- **静态复核补充：** 盲审 audit 现在会检查当前 rubric hash 与生成 packet 时记录的一致；eval-only 报告不再把参数量相等误报成本次发生了全参数更新。三份响应 SFT 脚本 AST 解析、challenge JSON 解析及目标文件 `git diff --check` 均通过；未运行自动化测试或模型流程。
- **下一步：** 用户审核外部 review template 并决定每个 family 的资格/split；导出后在目标容器先 preflight，再按统一 Base/model/data/token/loss 配置跑 response full 与 LoRA，生成 dev blind packets 和人工 rubric；冻结选择后才打开 holdout。收到结果后继续判断是否把 Chapter 9/10/11 拆章、合并或重排，并将 compatible response adapter 接入偏好/RM/PPO 运行。


## 本次继续：按训练信号重划离线偏好与在线策略更新章纲（2026-12-09）

- **结构原则继续生效：** 用户再次明确总纲、章节目录、章内大纲和章节增删都可按实际数据、失败、训练结果和设备反馈更新，当前目录不是固定标准。本轮依照方法真实的数据合同和训练循环重划第十四、十六章；未来项目证据可以继续改动这次方案。
- **触发证据：** 旧第十六章把 IPO/KTO/ORPO/SimPO 与 RLOO/REINFORCE++ 放在同一章。TRL v1.19.0 数据格式把 DPO/ORPO/KTO/RLOO 对应到不同监督输入，其中 RLOO 使用 prompt-only；KTO 虽可由 pairwise 自动拆分，但官方要求确认 chosen 与 rejected 分别符合绝对好/坏标签。固定版本 DPOTrainer 的 IPO 与 sigmoid_norm 实现也表明，SimPO 的 target reward margin 不能仅凭 sigmoid_norm 命名视为已经实现。研究来源和边界见 [本轮研究记录](../../research/book-25-vertical-post-training/book25-ch16-offline-preference-online-policy-gradient-evidence-2026-12-09.md)。
- **工作决定：** 第十四章章纲纳入 PPO、RLOO、REINFORCE++ 和 REINFORCE++-baseline 四条在线奖励驱动策略更新；第十六章聚焦 IPO、KTO、ORPO、SimPO 四种离线偏好优化。将 REINFORCE++-baseline 单独加入覆盖台账，因为论文及当前 OpenRLHF 文档把它列为有独立组采样 baseline 的变体。
- **同步文件：** 更新第十四、十六章章纲、第二十五册总纲的知识类别行、读者目录和术语覆盖台账。读者目录明确第十四章正文当前仍只有 PPO 初稿，第十六章正文和这些方法的训练结果尚未完成。
- **仍未完成：** 没有获批的绝对好坏标签，没有运行 IPO/KTO/ORPO/SimPO/RLOO/REINFORCE++ 分支，没有安装依赖、下载模型或在目标容器验证资源与 API。工具版本需在实现前重新锁定；TRL 的论文/官方文档结论不是本项目效果结论。
- **下一步交接：** 先获得符合第十二章审核合同的偏好数据与目标容器信息。离线方法根据实际标签形态分别建数据门；在线方法从隔离 prompt 池采样并复用已准入奖励。之后逐项交付代码和启动命令，按用户回传的日志、资源和盲评继续修订章节范围与顺序。


## 本次继续：第十六章 IPO 实操入口与损失分支（2026-12-09）

- **依据与组织：** 依据当前第十六章工作章纲，先实践能直接复用已审核 pairwise preference 的 IPO；第十四章在线策略更新和第十六章离线偏好优化仍按不同数据合同组织。用户确认的目录可变原则继续生效，不因本次写入 IPO 章节就固定第十六章范围。
- **实现核对：** 固定 TRL v1.19.0 的 DPOConfig 支持 loss_type=ipo；DPOTrainer 源码将 chosen/rejected completion log-ratio 分别按有效 token 数平均，再对分差与 1/(2 beta) 的偏差求平方。IPO 的 beta 语义不同于标准 DPO 的 sigmoid 缩放，正文按版本源码区分。
- **代码交付：** 扩展 scripts/train_dpo.py，加入 --objective dpo|ipo，默认 dpo 保持原行为；预检、failure/run report、model lineage 与 LoRA adapter 配置分别记录 objective 和底层 loss type。DPO 与 IPO 使用相同已审核 pairwise split 和响应型 SFT 入口，但各自要求独立输出目录。依赖仍使用固定 TRL 1.19.0 的 requirements-dpo.txt，与 PPO 环境隔离。
- **正文和导航：** 新增第十六章正文初稿的 16.1 数据合同与 16.2 IPO；解释 pairwise preference 不能自动当作绝对好坏信号，给出 IPO 目标、长度归一化、beta 区别、预检/短跑命令与人工评估边界。同步项目 README、读者目录和覆盖台账；KTO/ORPO/SimPO 部分仍未写入正文或实跑。
- **未完成边界：** 当前四对人工手写候选仍待审，无 canonical approved split、无可接入 response SFT adapter，也没有运行 DPO/IPO。未安装依赖、下载模型、读取训练样本或执行训练；IPO 命令待用户在目标容器运行后再核日志、显存、结果和方法选择。beta=0.1 仅是代码示例参数，推得的 IPO 目标差为 5，不代表推荐值。
- **验证范围：** 本轮完成 `train_dpo.py` 的 Python AST 解析；对第十六章正文、读者目录、项目 README、进度、覆盖台账、章纲和研究记录共 7 份 Markdown 做围栏配对、本地链接和尾随空白检查，均通过；检查 IPO 公式源码中的关键 TeX 符号及命令续行标记通过；本轮涉及的已跟踪导航/README/进度文件 `git diff --check` 通过。上述均为静态检查，没有运行测试套件、安装依赖、加载模型或训练。公式源码已核对，但 GitHub/PDF 实际渲染、用户侧训练命令和模型/adapter 兼容性仍未验证。

## 本次继续：KTO 绝对反馈流程与第十六章动态修订（2026-12-09）

- **最新结构原则：** 用户再次明确，总纲可以优化；每章目录、章内大纲、章节增删和顺序都要等项目实际问题、人工样本审核、代码接口、目标容器运行和评估证据出现后动态决定。当前书目只是工作地图，不是完全不修改的标准。具体章节可以拆分、合并、插入、删改或重排，但“从通用模型走完垂域后训练工具链、纳入覆盖台账中所有方法并真实练习”的本册范围承诺不因结构变化缩减。
- **本轮新问题：** 现有四对 `candidate-pairs.draft-v0.1.jsonl` 只表达同题候选之间的相对偏好，不足以自动证明单条回答绝对可取/不可取。TRL 1.19.0 虽能把 chosen/rejected 自动映射到 True/False，KTO 原论文把该映射说成简化用的朴素假设。该监督信号差异触发第十六章 16.3 新增绝对标注与数据准入流程，而不改写已有 pairwise 结果。
- **代码交付：** 新增 `preferences/kto-rubric-v0.1.md`、`scripts/prepare_kto_feedback.py`、`scripts/train_kto.py` 与 `requirements-kto.txt`。新增流程提供互补 A/B 盲审包、独立 absolute label/uncertain、私有映射与逐候选审批 sidecar、审核/审计、unpaired 导出和 family split；runner 固定 TRL 1.19.0，检查 SFT lineage、数据 hash、template token 边界、split 类别、batch KL 约束和资源/训练报告，支持 full 与新建 LoRA adapter 两个分支。
- **方法发现与正文：** KTO v1.19.0 对 completion log-prob 按序列求和；通过 batch 内错配 completion 估计 KL，文档要求 per-device train batch>1 和 sequential sampling，建议单步至少4，effective batch 16–128，并说明梯度累积不增加单步 KL 估计样本。新增第十六章 16.3，描述绝对标签、pairwise 转换风险、盲审/审批命令、KTO loss、batch 估计及 full/LoRA reference 差异。相关固定版本/原论文证据已补入[研究记录](../../research/book-25-vertical-post-training/book25-ch16-offline-preference-online-policy-gradient-evidence-2026-12-09.md)。
- **行为评估衔接：** 第十六章给出复用第九章 `train_sft_behavioral_response.py --eval-only` 生成 dev/holdout 输出，再用 `review_behavioral_sft_predictions.py` 生成盲审包与人工评分报告的命令；KTO train `validation` 只供优化诊断，holdout 选择门单独保留。此路径未运行，KTO LoRA adapter 与 response SFT evaluator 的兼容仍待容器实证。
- **目录同步：** 更新第十六章工作章纲、读者目录、项目 README 和覆盖台账，明确当前已包含 IPO 与 KTO 正文/入口，但 approved absolute data、response SFT checkpoint、KTO 预检与训练均未发生。第十六章现有章数/小节不是冻结标准；后续数据缺口或真实运行问题可再拆章、插章或重排。
- **静态复核与边界：** 已静态修补标签 false 计数、审批准候选 ID 映射、同 reviewer 重复评分、prompt 审批 lineage 和 train/eval singleton batch 检查；新增独立 eval batch 配置和依赖 pin。未运行脚本、测试、模型、下载或安装；未生成审核包，也未把 pending 的手写 synthetic candidate 当作真实/获批数据。KTO 公式目标渲染和目标容器 API/显存/LoRA adapter 加载仍待验证。
- **下一步：** 先对 KTO prompt 与 candidate 作外部审批并完成人工绝对标注；若 family 切分、类别覆盖或单步 batch 不足，就按已有问题先行原则新增、审核 challenge family，再导出 canonical/split。之后在用户容器先 preflight，再执行 KTO LoRA/full 小分支和独立盲评。收到真实日志后重新判断第十六章内部组织与是否需要新章；不以本轮目录作为封版依据。

## 本次继续：按 ORPO 固定实现交付双起点训练支线（2026-12-09）

- **结构原则再次确认：** 用户再次说明总纲可以优化，但每章目录、章内大纲、章节顺序与是否增删章节，均须等项目真实问题、数据审核、技术接口、运行和评估结果后动态修订。当前目录只是工作地图，不是不可修改标准。本轮根据 ORPO 固定实现细节细化 16.4 的五个知识任务；若目标容器或数据反馈改变路径，继续拆并/重排。
- **研究触发的教学调整：** 固定 TRL v1.19.0 `ORPOTrainer` 的 decoder-only chosen NLL 对完整格式化 prompt+chosen sequence 计算，prompt token 也进入 NLL；偏好 odds 项仅对 completion token 取平均 log-prob。Trainer 会截短过长 completion，并拒绝训练信号为空的样本。固定 LoRA 初始化分支不允许向已有 `PeftModel` 再传新的 `peft_config`。原论文的目标和 trainer 细节分开描述；证据及边界见[离线偏好研究记录](../../research/book-25-vertical-post-training/book25-ch16-offline-preference-online-policy-gradient-evidence-2026-12-09.md)。
- **代码交付：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/train_orpo.py` 与独立 `requirements-orpo.txt`，固定 TRL 1.19.0。runner 复用第十三章 approved pairwise 数据 manifest/family/prompt/lineage 校验；支持从通用 Qwen2.5-0.5B-Instruct revision 直接启动，也支持从 `assistant_behavioral_response` full SFT checkpoint 或 LoRA adapter 起步。两种起点各支持 full/LoRA 组合；general+LoRA 时创建新 PEFT adapter，SFT+LoRA 时对现有 adapter 继续训练，不叠加新 config。preflight 核对版本、API import、ORPO config、chat-template token 边界与长度，拒绝静默截断风险；报告覆盖起点、数据、指标、资源、失败与 artifact hash。
- **预检修订：** 固定源码复核后，token audit 改为先调用 TRL 的 `maybe_apply_chat_template`，再按 Trainer 的 `add_special_tokens=False` 字符串编码、候选前缀单 token merge、chosen/rejected 各自 BOS/EOS 补齐规则算序列长度；因此允许边界导致两候选 prompt 长度相差 1 时，分别计算总长，避免按较短前缀低估一个 token。该实现仍需用户目标容器确认锁定包的实际行为。
- **正文与目录：** 第十六章新增 16.4 正文，解释 ORPO 联合损失、beta 含义、general 与 SFT 两种实验问题、fixed-version prompt/completion mask、LoRA 初始化差异、preflight/短跑与 dev blind evaluation。同步 16.4 章纲、读者目录、项目 README 和术语实操台账。ORPO 代码/正文均为静态交付，未运行；SimPO 未完成。
- **静态检查：** `train_orpo.py` AST 解析通过；本轮涉及 Markdown 的本地链接、围栏、尾随空白及 `git diff --check` 均通过。没有运行测试套件或任何训练/预检命令。公式只核对了源码，GitHub/PDF 实际渲染尚未检查。
- **仍未验证：** 目前没有人工批准的 pairwise split，因此没有调用 preflight、加载模型、安装依赖或训练。目标容器需验证 pinned experimental API/config、preflight 与 Trainer tokenization 的逐样本一致性、LoRA adapter save/评估加载、显存和有效小批次。TRL fixed source 的 mask/API 事实不能代替本项目效果结论。
- **交接：** 等第十二章人工 prompt/candidate/preference 审核和第十三章 family-isolated split；若 family 数或序列审计不通过，应补样本再跑。用户容器先用 `--start-from general --method lora --preflight-only` 检查；拿到完整日志后，再确定 general-start ORPO 与 SFT-start ORPO/DPO/IPO 的可比范围及章节后续是否需要重组。

## 本次继续：补齐 SimPO 的 target-margin 实操支线（2026-12-09）

- **结构原则：** 目录、章节数和小节都维持工作稿；SimPO 的实现差异实际改变了 16.5 的教学落点，后续若运行证据暴露新问题继续重排，不把现有 16.5/16.6 当固定合同。
- **研究结论：** SimPO 的 implicit reward 是当前策略的平均 completion token log-prob，sigmoid 目标对 chosen/rejected reward 差再减 target margin；不需要 reference model。作者仓库将 margin 参数改写为 `gamma_beta_ratio`。TRL v1.19.0 `sigmoid_norm` 对 policy-reference log-ratio 做 completion 长度归一化，仍依赖 reference 且没有 SimPO target margin，因此不是完整 SimPO。证据见[离线偏好研究记录](../../research/book-25-vertical-post-training/book25-ch16-offline-preference-online-policy-gradient-evidence-2026-12-09.md)。
- **代码交付：** 新增 `scripts/preference_tokenization.py` 共用 chat-template、prompt-boundary、BOS/EOS 与未截断编码路径；ORPO preflight 改用该 helper，按 chosen/rejected 各自实际前缀长度核算。新增 `scripts/train_simpo.py` 与 `requirements-simpo.txt`，采用 `transformers.Trainer` 最小子类实现 margin sigmoid；读取批准的人类 pairwise manifest/family lineage，只接受 response-SFT full checkpoint 或现有 LoRA adapter，支持 full/继续 LoRA，不装 reference。preflight/训练报告记录 β、γ/β、折算 γ、长度、chosen/rejected average score、pairwise accuracy、margin 达成率、耗时、显存和产物 hash。
- **正文同步：** 第十六章新增 16.5 目标解释、`sigmoid_norm` 与 SimPO 差异、SFT 起点短跑和 dev 盲评命令；更新 SimPO 章纲、读者目录、README 与覆盖台账。SimPO 默认参数仅作为迁移到 0.5B 项目的试跑点，不宣称从作者更大模型的论文设置复现效果。
- **静态检查与术语修正：** 将正文、项目 README、research 与本交接中的比较统一为：TRL v1.19.0 `sigmoid_norm` 对 policy-reference log-ratio 做 completion 长度归一化，仍用 reference 且没有 SimPO target margin。ORPO/SimPO runner 与共享 tokenization helper 均通过 Python AST 解析；7 份 Markdown 的本地链接、围栏和尾随空白检查、SimPO shell 单反斜杠续行检查通过，相关跟踪文件 `git diff --check` 通过。未运行测试套件或训练脚本。SimPO/ORPO 数学表达式已核对源码，GitHub/PDF 实际渲染尚待检查。
- **仍未验证：** 当前无 approved pairwise split 和 response-SFT checkpoint，因此没有运行 preflight/训练、安装包或加载模型。目标容器还需验证 TRL/Transformers API、custom Trainer loss/gradient、LoRA 保存加载、tokenization 逐行等价、显存和行为评估。公式源码已核对，GitHub/PDF 实际渲染待查。

## 本次继续：补齐 RLOO 在线更新支线，并按证据回修第十四章（2026-12-09）

- **结构仍可变：** 用户再次说明总纲可以优化，但每章目录、章内小纲和是否新增章节都要随真实项目情况修订；当前结构不作为不能修改的标准。本轮在原 PPO 正文已有实际代码的基础上补进 RLOO，REINFORCE++ 与 baseline 仍留作独立未完成路线，后续数据/版本/目标容器反馈可再拆分或重排。
- **实现研究：** 固定 TRL v1.19.0 RLOO docs/source/config，核实 conversational prompt-only 输入、RM 对完整 prompt/completion 评分、同 prompt 其他 (G-1) 项 reward 均值形成 leave-one-out baseline、`beta` KL shaping、`num_generations` 和组内零方差信号。检查 PEFT 源码后，项目 LoRA 起点的当前 SFT adapter 应以可训练 `PeftModel` 传给 Trainer，让 Trainer 复制初始 adapter 为 frozen `ref`；通用 Instruct 起点传基础模型和新 `peft_config`，reference 使用禁用新 adapter 的 base。RLOO 的 TRL 1.19 API 与 PPO 的 1.9 API、参数合同和 prompt 数据格式分开。
- **代码交付：** 新增 `scripts/prepare_rloo_prompt_pool.py`，从 Reward train split 校验 hash、行数、family、人工偏好状态和 `assistant_behavioral_response` 模式；按 policy tokenizer token 去重并输出仅含 conversational `prompt` 的 JSONL 与 lineage manifest。新增 `requirements-rloo.txt` 固定依赖版本；新增 `scripts/train_rloo.py` 固定单卡 LoRA 短跑，检查 RM artifact/audit/admission/prompt manifest、base/revision/chat template、policy SFT adapter provenance、batch/group 整除和 prompt 数量；报告配置、hash、训练指标、显存和最终 adapter artifact。支持通用 Instruct pilot 与未来已审 response-SFT LoRA 起点。
- **正文与导航：** 第十四章新增 RLOO leave-one-out baseline、prompt-only 数据流程、SFT/reference adapter 路径、独立 RM sidecar 与短跑命令、诊断指标；原 PPO 内容保留，REINFORCE++ 两种变体明确标为尚未实现。章节结尾分别标记两条已交代码路线待容器运行，REINFORCE++ 两支待交付。更新第十四章章纲摘要、读者目录、项目 README 和后训练实操覆盖台账。目录仍按未来项目证据可修订。
- **未完成门槛：** 尚无获批偏好 split、0.5B RM、冻结 holdout 审核、RLOO admission sidecar、assistant-response SFT adapter、RLOO 运行或盲评结果。代码与依赖仅静态交付；RLOO batch/TRL compatibility、显存、adapter save/load 及客服行为均须目标容器验证。没有安装依赖、下载模型或运行训练。
- **静态验证：** 新增两个 Python 脚本 AST 解析通过；7 份相关 Markdown 的围栏和尾随空格检查通过，检查到 182 个本地链接且目标均存在；RLOO 启动命令 13 行续行检查通过；`git diff --check` 通过。未运行测试套件、依赖安装、模型加载、数据集训练或目标容器流程。

## 本次继续：交付 REINFORCE++ 两个方法分支与单卡 runner（2026-12-09）

- **结构继续保持可修订：** 用户再次明确，总纲可以优化；逐章目录、章内大纲、章节顺序和是否插入新章都要根据后续实际问题及时调整，当前结构不能当成不可修改标准。本轮仍把 PPO/RLOO/REINFORCE++ 放在第十四章，是因为当前差异能在现有在线策略更新主线下清楚比较；这只是工作组织决定，等准入、目标容器运行和盲评产生证据后可拆分、合并或重排。
- **方法边界与教学取舍：** 对照 REINFORCE++ 原论文 v9 与 OpenRLHF 当前 `main` 源码，区分原版每 prompt 一条 completion、逐 token $k_1$ KL reward shaping、reward-to-go 和全局有效 token 归一化；baseline 版则以含自身的 prompt 组均值中心化、全局 token 归一化，并使用独立 $k_2$ KL loss。另明确这不是 RLOO 的 leave-one-out baseline。论文正文式 (4) 与附录 B.2 对 token-level advantage 的说法存在难以直接调和之处；本项目实现跟随正文定义并记录该边界。来源、版本与适用范围见[REINFORCE++ 研究记录](../../research/book-25-vertical-post-training/book25-ch14-reinforcepp-evidence-2026-12-09.md)。
- **代码交付：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/train_reinforce_pp.py` 与独立 `requirements-reinforce-pp.txt`。同一脚本以 `reinforce_pp` 和 `reinforce_pp_baseline` 两个独立 `--method` 合同运行：支持 hash-bound conversational prompt pool、RM run/audit/人工准入、通用 Instruct 或同目标 response-SFT LoRA 起点、单卡 LoRA 更新、失败/资源/配置/模型产物 manifest。两支使用各自的 RM admission sidecar，不把 pilot 标成可晋级结果；这是一份单卡教学参考循环，不是 OpenRLHF Ray/vLLM 分布式复现。
- **padding 与计算对齐：** 静态复核时避免直接对左 padding 的批次生成和前向切片：当前 runner 按 prompt 单条生成，log-prob 计算时先按 attention mask 恢复真实 prompt，再拼接有效 completion 并按真实 prompt 长度取 action logits。如此使 token 与因果上下文对齐更显式，但吞吐更低；速度、显存和 Transformers/PEFT 接口仍待目标容器验证。
- **正文与导航：** 第十四章新增原版与 baseline 机制、两 token 数值轨迹、与 RLOO 的组内 baseline 对照、两种 completion/prompt 预算比较、分支启动命令和运行边界；同步第十四章工作章纲、读者目录、项目 README 和后训练覆盖台账。修正工作章纲开头的过期状态，使其与正文和台账一致：两种方法的代码/命令已静态交付，人工准入、目标容器运行和独立行为评估未完成。现有章纲继续只是工作地图。
- **静态检查范围：** `train_reinforce_pp.py` AST 解析通过；对 9 份相关文件检查编码读取、Markdown 围栏与尾随空格，核对 189 个本地链接，并扫描 31 个 shell 代码块中的双反斜杠/悬空续行；REINFORCE++ 两条训练命令续行均为单反斜杠。对本轮涉及的跟踪文件定向运行 `git diff --check` 通过。未运行测试套件、trainer/preflight、模型、GPU、依赖安装或下载。GitHub/PDF 数学表达式实际渲染尚未查看。
- **未完成与交接：** 仍无可准入偏好数据、response-SFT adapter、0.5B Reward Model、冻结 holdout 审计或方法专属 sidecar，因此没有真实训练/评估结果。待上游人工审核与 Reward Model 准入完成后，分别运行两个方法分支并回传完整 run manifest、日志、资源峰值和独立盲评；据此检查奖励信号、KL、全局归一化、组采样和吞吐实际表现，再决定第十四章需要扩展或重组的位置。不能用当前目录作为封版依据。

## 本次继续：第十七章原则反馈实操起步与目录可变性再次确认（2026-12-09）

- **结构原则：** 用户再次明确，总纲本身可以根据项目证据优化；每章目录、章内大纲和是否增加/删除/拆分/合并章节，都要在真实数据问题、样本审核、代码接口、运行和评估结果出现后再决定。当前总纲与章节清单都是工作假设，不是完全不可修改的标准。本册的“从通用模型走完后训练工具链、实操覆盖台账不因重排而缩减”仍是稳定范围。
- **研究与路线边界：** 核对 Constitutional AI 原论文的 critique/revision SFT 与 AI preference→preference model→RL 两阶段，以及 RLAIF 研究中的 AI preference feedback 和 direct judge reward 路线。AI label 的来源与下游优化方法分开登记：AI preference→RM→online RL、AI preference→DPO 等离线优化、rollout 时 direct-RLAIF 不能互相混称；judge 位置偏差与原则过度拒答列为待测风险。研究证据见[第十七章 RLAIF/Constitutional AI 记录](../../research/book-25-vertical-post-training/book25-ch17-rlaif-constitutional-ai-evidence-2026-12-09.md)。
- **项目产物：** 新增 `contracts/constitution-v0.1.json`，引用本项目角色卡、安全行为政策和响应 rubric，定义八条有优先级和可观察判据的行为原则，状态保持 `draft_pending_project_review`。新增 `scripts/generate_constitutional_revisions.py` 与 `requirements-constitutional-ai.txt`：要求外部已批准 prompt 文件、hash-bound constitution approval sidecar；在单卡/CPU 上以 Qwen2.5-0.5B-Instruct 生成初答、结构化 critique 和 revision，输出完整模型/模板/输入血缘及 token 统计，且样本训练/评估资格默认全关。修正 principle ID 非空唯一检查、pass/abstain 输出一致性检查和既有输出目录保护。
- **正文和导航：** 新增第十七章 17.1 工作稿，解释项目原则来源、政策未知边界、八条优先级、合成邻接样本、版本/hash 与双重人工审核门；更新章纲状态、读者目录、项目 README 和覆盖台账。正文使用项目决策视角，不把论文流程当作本地结果，也不把 AI 自评当作正确标签。本章后续是否保留当前分节或拆成多个章节，等审核和运行结果决定。
- **仍待完成：** constitution/prompt 尚未人工批准，没有 approval sidecar、已批准外部 prompts、生成结果、人工 critique/revision 审核、训练资格、AI pairwise judge/交换顺序审计、人工校准集、RLAIF 下游 RM/DPO/RL 训练或独立 holdout。没有安装依赖、下载/加载模型、运行 generator、GPU 或训练流程。当前工具输出仅是预期的草稿协议，接口/模型模板、显存和质量需用户目标容器验证。
- **静态检查：** 本轮只做 Python AST 解析、constitution JSON 结构读取、Markdown 链接/围栏/格式和定向 `git diff --check`；没有运行测试套件、依赖安装、网络下载、生成或训练。公式及 GitHub/PDF 呈现不适用/未核验。
- **交接：** 先由项目负责人审核八条原则与准备作为 critique 输入的 prompts；拒绝或修订后更新版本和 hash，不批准时不得伪造 sidecar。批准后用户在容器运行 generator，回传 run manifest、候选生成状态、解析失败、代表性正/负修订和资源日志。先做盲化人工审阅，再决定修复提示、原则或样本；之后才设计 AI pairwise judge 与位置交换校准。若审核/运行暴露新问题，优先按证据修改第十七章目录或插入新章。

## 本次继续：第十七章增加绝对 SFT 准入与 AI judge 校准（2026-12-09）

- **结构原则再次确认：** 用户再次明确总纲可以按项目证据优化；每章目录、章内大纲、章节顺序和是否插入新章，都要在实际遇到数据、审核、实现接口、运行和评估问题时调整。当前章节清单与工作章纲不是不修改的标准。本轮只重排第十七章内部的相对比较、绝对 SFT 审核和 AI preference 校准边界，没有基于尚未发生的人工评审或目标容器结果提前增加新章；下一次拿到实际证据后再判断拆章、合章或加章。
- **由项目接口暴露的问题：** critique/revision 的 pairwise winner 只是同一输入两条回答的相对优劣，不能自动成为 SFT 的合格目标。为避免把“更好一点”当成“绝对合格”，把比较初答/修订的盲审流程与逐样本 SFT target 绝对审批分开；前者走 `prepare_preference_review.py`，后者明确写 `approved_target`、target basis、行为合同审核、个人训练审批与 family split。
- **项目代码：** 新增 `scripts/prepare_constitutional_sft.py`，校验 generation manifest、文本 hash 和候选 hash，建立仓库外人工 review packet/template，并仅在 per-record 人工批准后输出响应型 SFT train/dev/holdout；SFT 导出限定为 lineage 明确的 `synthetic_` prompt origin；跨 family、空 split、缺 reviewer/time/note、未审合同或 target 不一致会拒绝导出。扩展 `train_sft_behavioral_response.py` 静态数据合同，接受该新来源类型以及原始 system/developer/user prompt 加最终 assistant target 的消息序列。
- **RLAIF 代码：** 新增 `scripts/label_constitutional_preferences.py`，用固定 rubric 合同和 hash-bound 外部 approval，对候选对做 forward/reversed 双判断；只对两次选中同一实际候选的 pair 生成待校准离散标签，记录同位置率、同候选一致率和完整血缘，所有资格关闭。新增 `scripts/audit_rlaif_labels.py` 将 AI run 与独立盲化 human audit 按 hash/coverage 对齐；修复 candidate ID 类型校验、对每条 label 校验候选文本 hash/状态、验证人评计数，并把 AI 稳定标签覆盖率的分母限制到实际有人工打分的 pair；结果字段称 concordance，不输出训练样本。严格 pin 到本项目 rubric v0.1。
- **正文与导航：** 第十七章新增 17.2–17.4 工作稿，含原答/critique/revision、相对 pairwise 盲审、绝对 SFT 准入、顺序交换 judge 和人评 concordance 命令。同步第十七章工作纲、读者目录、项目 README 与 coverage 台账。章节数量未变；此结构仍可由真实人工审阅、运行日志和行为评估重排。RLAIF→RM→RL、AI-preference DPO、direct-RLAIF 仍是不同路线；后几项还没有下游训练/在线 judge 执行。
- **研究事实范围：** 补记 RLAIF 原文附录 B Table 4：PaLM 2 L/S/XS 在摘要任务 `Detailed + CoT 0-shot` 下的 same-position-preferred 分别为 18%/21%/56%。这不是人类偏好准确率，也不能推广为项目 judge 的阈值；来源和本地两个位置诊断指标的解释见[第十七章研究记录](../../research/book-25-vertical-post-training/book25-ch17-rlaif-constitutional-ai-evidence-2026-12-09.md)。
- **静态验证与未做事项：** 5 个 Python 脚本 AST 解析与 constitution JSON 解析通过；7 份 Markdown 的围栏、尾随空格和 192 个本地链接检查通过；对本轮跟踪文件执行定向 `git diff --check` 通过。没有运行测试套件、训练/审核脚本、模型、依赖安装/下载或 GPU。没有人工批准 prompt/constitution、没有运行 generator/judge、没有已审核 revision/SFT target、没有校准报告、SFT/RLAIF 训练或评估实测。用户仍需在目标容器提供真实运行报告和人工审核反馈。
- **交接：** 先审 constitution 八条原则、approved prompt 和 judge 输入；在仓库外生成各自 hash-bound approval sidecar。随后运行 critique/revision 生成器，检查 parse 状态、初答/critique/revision 和设备日志。分别准备盲化 pairwise 比较和绝对 SFT 审核；按 family 补足可隔离 split。若数据审核、模型输出或家庭分布显示当前小节边界不合用，再修订章纲/目录；不要因为本轮只改了第十七章内部就默认该章之后永不拆分。

## 本次继续：把 RLAIF 人工校准结果接入偏好与在线更新分支（2026-12-09）

- **最新结构约束：** 用户再次明确，总纲可以优化；章节目录、章内小节和是否插入新章节都要等项目里实际出现的数据、实现、运行和评估情况再更新。现有目录是工作地图，不是固定标准。第十七章这次先在既有 17.5 中补接入流程；这不预判真实审核或运行后是否需要拆分、插章或重排。
- **触发的问题：** 现有 AI pairwise judge 只能生成待校准的离散 chosen/rejected，原流程没有安全、可审计的人工准入出口，也没有把经校准的 AI 标签接到已实现偏好训练和在线更新入口。必须分别保留 AI 标签来源、独立人类校准和逐条授权，不得把获批的 AI preference 改标为人类偏好。
- **代码与合同：** 新增 `scripts/prepare_rlaif_training_data.py`：校验 AI 标签/候选/run manifest/hash-bound judge profile，检查训练与人工校准 family 隔离，生成 calibration 摘要及逐条审核包；只有负责人整体批准 judge 配置且逐条批准/拒绝、填写 reviewer/time/note 后，才导出 canonical `feedback_source=ai_preference`。新增 `judge_profile` hash 与 calibration 的人评人数检查；RM 数据准备/训练/审计、DPO、RLOO prompt pool、RLOO 与 REINFORCE++ runner 增加显式 AI 来源分支和 lineage 检查。在线 AI-RM pilot 可用 AI validation 做接口审计，晋级必须另有独立人类 preference audit。AI reviewer count 表示逐条批准记录，不代表 AI 标签变成了人类偏好。
- **正文/导航/研究：** 第十七章 17.5 加入 AI preference→RM→RLOO pilot、AI preference→DPO、direct-RLAIF 当前缺少在线 score callback 的边界，以及同预算比较要求；更新第十七章章纲、读者目录、项目 README 和[后训练术语覆盖台账](book-25-posttraining-practice-coverage-2026-12-08.md)。本地 hard-label winner 流程明确不是论文里的 soft-label RM 目标；关于论文数据格式和该区别已写入[第十七章研究记录](../../research/book-25-vertical-post-training/book25-ch17-rlaif-constitutional-ai-evidence-2026-12-09.md)。
- **静态检查与未完成事项：** 本轮改动的 10 个 Python 脚本通过 AST 解析；7 份相关 Markdown 检查了 190 个相对链接、代码围栏和尾随空白，均通过。没有运行自动化测试、导入/执行脚本、安装依赖、下载或加载模型、生成标签、训练或 GPU 流程。仍无审批 sidecar、AI preference 数据、人工校准报告、下游训练/评估或 direct-RLAIF 运行结果；静态检查不证明目标容器兼容性。
- **交接：** 用户审核 principle、候选 prompt、AI judge 配置和人工 calibration 样本；目标容器生成训练与校准标签后，完成独立人评并回传 manifest、审计报告、失败/位置偏差和资源信息。再决定导出 AI preference、进入 RM/DPO/online pilot，还是因分歧补充样本或改 judge。依据真实评审与训练结果继续修订 17 章内结构，若问题复杂度需要则新增或拆分章节；不能把本次目录当作封版标准。

## 本次继续：补齐 direct-RLAIF 在线 judge 与 RLOO 回调（2026-12-09）

- **结构原则再次确认：** 用户明确，总纲可按推进结果优化；每章目录、章内小节以及是否插入新章，都要由数据问题、接口实现、人工审核、目标容器运行和评估结果驱动更新。现行目录只是动态工作图。本轮依据在线评分接口新增/细化 17.5.3 的职责小节，尚无实测结果支持新增独立章节；之后继续按真实反馈判断拆并、顺序或总纲是否要变。
- **研究核对：** RLAIF 原文的 direct-RLAIF 例子用 1–10 分 token 概率归一化、取期望并映射到 -1 至 1；TRL v1.19.0 官方 RLOO 文档/固定源码支持 async 自定义 reward，把 `prompts` 与 `completions` 交给回调，并可用于慢 I/O。项目改用易于审计的 JSON 总体 0/1/2 加 `critical_failure` 标志，reward 映射为 0/0.5/1 与 -1；明确是项目工程变体，不是论文评分器复现。事实与支持范围记入[第十七章研究记录](../../research/book-25-vertical-post-training/book25-ch17-rlaif-constitutional-ai-evidence-2026-12-09.md)。
- **代码与合同：** 新增 `scripts/serve_direct_rlaif_judge.py` 本地 OpenAI-compatible judge 服务、`scripts/direct_rlaif_judge.py` hash-bound profile/异步评分/盲化校准与人工审计、`scripts/train_direct_rlaif_rloo.py` 单卡 direct-RLAIF RLOO runner。服务固定请求 schema/greedy 解码、严格上下文长度、可选 API key、health 身份检查；reward callback 有并发上限、超时、429/5xx 与网络错误重试，JSONL 只留输入 hash、评分/短证据、模型 revision、延迟、token 和重试血缘。calibration 使用 response-SFT dev 人评包，核查 human dimension-score 误差、舍入一致率、critical-failure 漏检、clarification/人类分歧及 family 切分；报告不自动通过，需人工审批绑定 profile、报告、训练 prompt manifest。runner 区分 `reward_source=direct_rlaif` 与 prompt pool 的 `feedback_source`，要求训练与 calibration families 隔离，核对请求重试上限、依赖版本、judge health 与 SFT/通用 policy lineage；提供 preflight，pilot 永不标为可晋级。
- **代码复核修正：** 静态检查发现 profile 使用 `/v1` base URL，而客户端此前将 health 路径接成 `/v1/health`，与服务 `/health` 路由不一致；已改为从服务根路径检查，并将 OpenAI base URL 限定为当前本地服务支持的 `/v1`。另外补上首次创建 profile 时的父目录，并把 human `needs_clarification` 票数、样本数、人评分歧样本与 critical-failure 分歧分别统计，避免把“没有已评分样本”误报成澄清总数。
- **正文和导航：** 第十七章 17.5.3 增加 reward/profile 合同、盲化人评校准与显式审批、异步在线 RLOO、dev/holdout 独立评估和同预算比较命令；章纲同步拆成三个工作小节。更新读者目录、项目 README 和[覆盖台账](book-25-posttraining-practice-coverage-2026-12-08.md)。当前章节组织仍是临时地图，不因本次代码形成最终结构。
- **运行环境观察：** 2026-12-09 18:42 UTC 执行 `nvidia-smi`，当前宿主机有 4 张 Tesla V100 32GB；GPU 0/1/2 空闲，GPU 3 约 12.6GB 被其他 Python 进程占用。命令示例用 GPU 0 放 3B judge、GPU 1 做 0.5B policy RLOO、GPU 2 做后续 dev 评估；每次运行前仍须以目标容器显存情况为准。
- **静态验证和未做事项：** 本轮 direct-RLAIF 三个 Python 文件通过 AST 解析；最终纳入正文、目录、章纲、项目 README、research 和 progress 的 7 份相关 Markdown 检查了 197 个本地链接、代码围栏与尾随空白，目标均存在且检查通过；对已跟踪相关文件的 `git diff --check` 通过。未运行测试套件或任何脚本、未安装依赖、下载/加载模型、启动 endpoint、发出 judge 请求、审核标签、校准、训练或评估。profile/calibration/approval、response-SFT 与 RLOO prompt 数据、目标容器兼容性和所有模型结果仍未产生；静态交付不等于接口已运行。
- **交接：** 在目标环境先人工审阅并批准原则、prompt、数据、response-SFT dev 校准输入和 direct judge rubric；保持 holdout 冻结。启动 judge 后创建 profile、打分 blind dev packet、由 reviewer 独立填 ratings、检查分歧/漏检和 family 隔离，再人工签署审批。通过 preflight 后才能跑 bounded synthetic pilot；把 run/score/calibration/approval manifest、callback 日志、请求数与时延、峰值显存、失败记录以及独立 dev 盲评反馈回来。选型冻结后再评 holdout。若格式错、延迟/显存或评分偏差暴露新问题，按证据重写 17.5.3 甚至增删章节，不能守着当前目录不动。

## 本次继续：拆清 Best-of-N 与拒绝采样后训练（2026-12-09）

- **本轮问题与结构决定：** 原工作章纲把 `Best-of-N` 和 rejection-sampling data construction 合写成“筛选后训练”，没有区分推理期选择与筛选后 SFT 的权重更新。依据第十八章已有偏好数据接口仅支持成对候选的实际限制，以及外部方法资料，现将两条项目路线分开组织：候选池合同、在线 Best-of-N、离线拒绝采样转 SFT、同池对照、proxy 失配/多样性、质量—成本决策。N=1/2/4/8 只是待验证的比较计划；是否拆出新章等运行/审核后再决定。
- **外部依据：** Llama 2 论文报告按 prompt 采样 K 条、用 RM 选择并把选中输出用于后续类似 SFT 的更新；Soft Best-of-n 讨论候选数与奖励/分布失真的权衡；Best-of-N 评估研究分析 proxy reward mismatch 和 reward hacking；TRL v0.24.0 官方文档将其 BestOfNSampler 标为弃用、计划 v0.25 移除，不能假定其适用于项目当前 TRL 1.19.0。来源与适用边界见[第十八章研究记录](../../research/book-25-vertical-post-training/book25-ch18-best-of-n-rejection-sampling-evidence-2026-12-09.md)。
- **代码和正文交付：** 新增 `generate_best_of_n_candidates.py`、`prepare_best_of_n_approval.py`、`score_best_of_n_candidates.py`、`select_best_of_n.py`，提供 N 候选组、具体候选池的单独人工评分授权、family 校准隔离、请求上限、硬失败过滤、分数门槛、并列处理、abstain 与盲审预测格式。选中结果仍标为 `training_eligible=false`。当前实现是离线批量选择实验，没有在线客服服务接入或服务级延迟/吞吐结果。新写第十八章正文工作稿并同步读者目录、项目 README 和覆盖台账；现有章节数/小节仍是工作地图。
- **描述修订：** 第十七章 judge 校准报告还没有人工审批，不能称为“已校准并可用”；现已在第十八章与 README 中改为要求 reviewer 实际查看校准报告并批准具体候选池。所有命令均标为静态审阅、未运行。目录链接第十八章正文工作稿，并标出独立 selection split、人工评估和 rejection-SFT 导出未完成。
- **未完成与新项目问题：** selected answer 尚无盲审审批到 response-SFT exporter，不能直接训练。当前 judge calibration 使用 response-SFT dev 人评 families，工具会拒绝对重叠 dev families 再打分；尚无可用于调 N/floor 的独立 selection split，holdout 只能等选型冻结后一次性使用。需结合可用 family 数与校准要求重新设计切分；若需额外 challenge families，按“先造出可审核问题，再比较方案”的既定约定构造并追踪来源，不伪装成原始企业数据。拿到该 split 后再决定是否扩章或重排。
- **静态验证范围：** 四个新增 Python 文件 AST 解析通过；正文、章纲、读者目录、项目 README、研究记录、覆盖台账和本进度记录共 7 份 Markdown 检查了 196 个本地链接、代码围栏、尾随空白及 18.1–18.6 标题，目标均存在且检查通过；相关已跟踪文件 `git diff --check` 通过。公式只核对源码，GitHub/PDF 实际渲染尚未检查。未运行自动化测试、模型、judge、推理、训练或人工评估；静态检查不替代用户容器验证。

## 本次继续：补齐 Best-of-N 到 rejection-SFT 的人工准入出口（2026-12-10）

- **结构原则再次确认：** 用户重申总纲可以优化；每章目录、章内大纲，以及是否插入新章节，都应等实际项目问题出现后按数据、代码接口、运行、审核和评估结果更新。当前章节与章纲都不是完全不修改的标准。本轮只按已暴露的 Best-of-N→SFT 接口缺口补工作流，不把本次工作章纲视为封版。
- **本轮发现并修正：** 静态审计发现选择器把具体审批文件 hash 写入 selection report，却未写进每条 selected row；新 rejection-SFT 导出器要求逐条核验该 hash，因此旧接口会使盲审包生成失败。现已把 `selection_approval_sha256` 加到选中记录。另将 review 输出目录改为拒绝覆盖非空目录，避免新盲审包混入旧文件。
- **代码与正文：** 新增 `prepare_best_of_n_rejection_sft.py` 的 `prepare-review` 和 `export` 两步：按候选、分数、人工授权、selection report 与源 SFT family/hash 血缘生成盲审 packet；审阅者只拿 reviewer 目录，模型、分数、排名、金标与 family 保留在 private 目录。只有逐条明确批准的 target 可追加进 train，dev/holdout 原始文件保持不变。训练入口已接受 `synthetic_best_of_n_rejection_reviewed`。第十八章开篇状态说明同步修正为“接口静态交付、待人工审核和用户环境运行”；读者目录、项目 README 与覆盖台账均记录当前边界。
- **静态验证：** 6 个相关 Python 文件 AST 解析通过；7 份相关 Markdown 的本地链接、代码围栏和尾随空白检查通过（197 个本地链接）；本轮相关路径的 `git diff --check` 退出码为 0。这些均为静态检查，不代表脚本、审批链或训练已运行。
- **尚未完成：** judge profile/calibration 仍无人工批准；没有独立于校准 family 的 selection split、已生成候选、评分、人工盲审决定、SFT 导出数据、训练 checkpoint 或行为评估；当前 Best-of-N 仅离线批处理，没有在线服务集成或服务时延/吞吐数据。未运行测试套件、脚本、模型、judge、推理、训练或 GPU 流程；公式实际渲染仍未核验。
- **交接：** 先重新设计可与校准 family 隔离的 selection split，同时保持 holdout 冻结；用户在目标环境批准具体候选池和人工审核结果后，再跑 prepare-review/export、LoRA preflight/短跑与独立 dev 行为评估。将输出 manifest/hash、人工审核分歧、失败原因、资源日志和行为结果带回，再判断第十八章是否需要拆并、增补小节或新章；若项目反馈暴露不同问题，可继续修改当前总纲与目录。

## 本次继续：为 Best-of-N 增加 family 分流并加载已训练 policy（2026-12-10）

- **结构原则：** 用户再次明确，总纲可以优化；每章目录、章内章节是否增删，都要在后续项目遇到实际情况时更新。现有章名、章节目录和章纲只作为当前工作地图。本轮根据数据使用角色与 policy 加载缺口回修第十八章正文/工作章纲，不将本轮修订视为定稿，也不以当前 30 章限制增删。
- **本轮问题：** 第十七章 judge calibration 包使用整个 response-SFT dev；第十八章又计划在同一 dev 上比较 N 和 score floor，会把校准样本与选择样本重复使用。原候选生成器默认从通用 Instruct base 生成，虽然本项目已有 response-SFT LoRA 训练入口，但 Best-of-N 没有接上已训练 policy。
- **实现变化：** 新增 `prepare_best_of_n_eval_family_split.py`：基于完整 dev `challenge_family_id` 创建待审核的 calibration/selection plan，绑定 source manifest、dev hash、family inventory、样本/维度摘要，显式审批后验证；最小 family 数仅是流程护栏，不宣称统计充分。`generate_best_of_n_candidates.py` 接受 approved dev `family-plan`/`family-role`，仅选择 selection role，支持加载 response-SFT LoRA，并核对 adapter 的 method、target mode、base model/revision 和 input manifest hash，输出 adapter/tree hash。train rejection pool 和最终 holdout 都禁止使用 dev family-plan filter。
- **血缘联动：** 第十七章盲审 packet 能按 approved plan 输出 calibration role；direct-RLAIF calibration audit 要求匹配的 plan 和 role；Best-of-N pool approval/scoring/selection/rejection-SFT exporter 交叉核验 plan hash 与 candidate/calibration role。train pool 要独立审批评分，且只能由人工逐条绝对审核通过后回流 train family。
- **正文/目录：** 第十八章正文改为先人工检查 family plan，再用 response-SFT LoRA 在 dev selection families 建 N=8 池做 N/floor 选择；拒绝采样训练另用 train pool；冻结后才用 holdout。清除旧“尚无 selection split”叙述和重复的拒绝采样审核段，项目 README、章纲、读者目录、覆盖台账和本研究记录相应更新。章节组织仍会按用户环境执行结果、审核负担和评估失败形态继续改。
- **研究记录：** 本轮补记 Best-of-N 论文的超参搜索/评估分割实践、GroupKFold 非重叠 group 合同，以及测试任务知识可能混淆比较的研究结果；来源事实和将其用于本项目设计的推论边界均记于[第十八章研究记录](../../research/book-25-vertical-post-training/book25-ch18-best-of-n-rejection-sampling-evidence-2026-12-09.md)。family 最小数、最佳 N 和服务有效性没有被这些来源替项目决定。
- **静态检查：** 8 个相关 Python 文件通过 AST 解析；8 份 Markdown 检查了代码围栏、尾随空白和 203 个本地链接，均通过；相关已跟踪文件 `git diff --check` 通过。以上不运行脚本或测试，不代表 CLI、模型、审批链或目标容器已验证。
- **未完成与运行限制：** 没有人工审核/批准 family plan，未生成候选、judge 分数、盲评、rejection 数据、LoRA checkpoint 或评估报告。未运行脚本、测试套件、导入/执行、模型、judge、推理、训练或 GPU 任务；目标容器兼容性和全部结果仍待用户按书稿命令执行。
- **交接：** 先核对 response-SFT dev family 清单及覆盖，若不足按既定规则补充并审核合成 challenge families；然后由用户审定 calibration/selection 分配并运行 family-plan validate。第十七章先校准 judge，随后在 selection family 生成并人评候选池；冻结 N/floor 后独立生成 train pool，逐条审定 rejection-SFT targets，再运行训练与 dev 评估。所有参数冻结后才进行一次 holdout 报告。若实际 family 数、judge 偏差、候选重复或训练结果带来新问题，依据证据改结构或插入新章节。

## 本次继续：以 source-event 复现启动可验证奖励与 Verifier 工程（2026-12-10）

- **章节结构继续可变：** 用户再次明确，总纲、逐章目录、章内目录和是否新增章节均可按项目实际情况调整，当前结构只是工作地图。本轮没有沿用旧标题默认的“动作规则等于业务正确性”，而是根据当前审核状态重写第十九章工作大纲，并同步修订第二十章 20.1 的首条 RLVR 任务；后续若 target 容器、reward 组内分布、人工审批或独立评估暴露新问题，继续拆并、插章或重排。
- **实际项目边界：** `task-behavior-contract-v0.2` 表明十条 action-state edge 全部 pending，菜单建议执行门关闭；17 条政策 reference 候选和相关挑战也未被批准。因此本轮不把它们当作 verifier gold。改选固定 ABCD `raw_action_event` 的 source-event observation 作为第一个可机器判定支线，含义严格限定为“复现数据记录的 action name”，目标行已知为 action event；不宣称政策合规、菜单推荐正确、端到端成功或真实企业能力。
- **结构修订：** 第十九章由宽泛的“客服流程可检查规则”改为“可验证目标的可审计 Verifier”：19.1 先锁定目标与证据类型；19.2 strict JSON/ontology 和 pass/fail/unknown；19.3 hard gate 后 exact event 二元 reward；19.4 审计原因码和任务边界；19.5 冻结 source/ontology/data/lineage/verifier 版本。第二十章 20.1 选 source event reproduction 为第一条 GRPO/RLVR 工程链，批准后的 synthetic policy/menu verifier 留作后续新增分支，不预先断言章节形状。
- **代码交付：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/verify_raw_action_event.py`。该标准库脚本固定 raw-action SFT v0.3 manifest、source commit/dataset hash、train/dev 行数、data/lineage hash 与 pinned ontology hash；预测文件额外列、重复/未知 ID 会拒绝整次审计，completion 的重复/无效 JSON、schema 错误、额外键与 ontology 外动作会按 fail 与原因码计入；分别报告 JSON schema 合法率、ontology 成员率和整体输出合同通过率，再报告 exact-event accuracy、macro-F1/per-label F1、reason codes、completion/verifier 版本及代码/data artifact hashes。其 `build_grpo_reward_func()` 与离线审计共用 `verify_completion()`，按 pass 1/fail 0 给 reward，并记录两类格式指标、每 prompt 组 reward 方差与全平组比例；未知 gold 在训练 callback 中报错拒绝。为让既有 SFT 输出可直接复核，`train_sft_raw_event.py` 新增独立无-gold `verifier-predictions.jsonl`，逐行保留 `sample_id` 与原始 completion；chapter 9/19 与项目 README 已同步命令和输出合同。
- **正文与导航：** 新写第十九章正文工作稿，解释 raw event 与 policy truth 的界线、验证流程、三态状态、reward hard gate、reward 组内平坦诊断与固定版本复现命令；更新第十九/二十章工作章纲、读者目录、项目 README、RLVR/Verifier/Outcome reward 台账和新增研究证据。TRL custom reward 接受 prompt 外数据列与 completion callable 的固定版本接口，及 Python JSON duplicate-key hook 依据，分别记入 research。
- **静态复核：** 第十九章 verifier 与 raw-action SFT runner 2 个 Python 文件 AST 解析通过；9 份 Markdown 检查了代码围栏、尾随空白和 209 个本地链接，均通过；两个 Python 文件的尾随空白检查和 `git diff --check` 通过。没有运行自动化测试、脚本、数据、模型、judge、reward callback、训练或 GPU 流程；这些静态检查不代表 CLI/TRL/模型兼容性。
- **静态交付边界：** 本轮没有运行脚本、测试、数据生成、模型、TRL callback、reward audit、训练或 GPU 流程；没有取得任何 verifier accuracy、macro-F1、组内方差或 GRPO 效果。源码级 CLI、路径、参数和链接已静态检查；目标容器的实际 CLI、TRL、模型与 GPU 兼容性仍需用户环境运行。通用模型/benchmark source event 的标签只表示源记录；不是企业政策审批。
- **后续判定顺序：** 先用已准备的 raw-event SFT split 生成只含 `sample_id` 与 `completion` 的 dev predictions，在目标环境用 pinned ontology 对 verifier CLI 做 full/subset audit；核对 report hash、格式错误、动作混淆、macro-F1 和 coverage。再在第二十章运行 prompt-only GRPO 小分支，检查同 prompt rollout reward 方差、全平组率、实际 loss/update、行为回归、显存与固定 dev；若目标太简单或信号无差异，应据证据扩充一个有审批 lineage 的 source/合成轨或重新选任务，不把 pending 菜单规则编码成答案。菜单或合成政策实验仅在逐例审核及 family split 打开资格门后启动。

## 本次继续：落实章节目录随真实项目证据动态修订（2026-12-10）

- **用户最新确认：** 总纲可以优化；每章的目录、章内结构、章节顺序和是否插入新章，都留待实际推进中按数据、代码接口、审核、运行与评估结果更新。当前章节和章纲只代表当前工作地图，不能作为禁止修改的固定标准。本册要守住的是“从通用模型到垂域模型的后训练技术覆盖与实战链路”，不是现有目录、章数或顺序。
- **本轮延续的具体触发点：** 第二十章先按固定 ABCD source-event 任务建立 verifier→prompt-only reward→GRPO-LoRA 的首条可运行接口；TRL v1.19.0 的 `GRPOConfig.loss_type` 默认为 `dapo`，runner 显式设 `loss_type="grpo"`。目前业务菜单规则未审核，首轮结果只代表复现数据标签，不代表业务动作正确。目标容器如果暴露出 reward 平组、样本过易、依赖/API、资源、截断、loss 解释或评估拆分等问题，应据证据改第二十章和全书章目，可以新增、拆分、合并、插入或重排章节。
- **实现的工程收敛：** `prepare_grpo_raw_action.py` 改为逐行校验并写 gzip JSONL，使用临时目录完成后再提交产物，避免把全部对话样本留在内存；`train_grpo_raw_action.py` 在完整核验数据和 lineage 时用有界堆保留稳定 SHA-256 子集，默认 pilot 不再把整个 train/dev 文本读入内存，同时保持原先按样本哈希选择并按源顺序输出的规则。接口仍待用户目标容器运行。
- **研究证据：** TRL v1.19.0 官方文档确认有效 batch（进程数 × 每设备 batch × gradient accumulation）须能被 `num_generations` 整除，`remove_unused_columns=False` 用于保留 reward callback 所需额外列，且 `loss_type` 默认 `dapo`。版本事实及教学边界记录在[第二十章研究记录](../../research/book-25-vertical-post-training/book25-ch20-grpo-evidence-2026-12-10.md)。
- **尚无运行证据：** 本轮没有读取训练样本、运行数据准备/preflight、导入训练依赖、加载模型、调用 GPU、训练或评估。源码只作静态审阅；GRPO reward 方差、greedy dev、耗时、显存和目标容器兼容性仍待实际回传。
- **静态验收：** 两个新脚本 AST 解析通过并检查了尾随空白；第十九章、第二十章、目录、项目 README、本进度、覆盖台账、研究记录和第二十章章纲共 8 份 Markdown 的代码围栏、尾随空白及 212 个本地链接检查通过；目标已跟踪文件 `git diff --check` 通过。没有运行测试套件或脚本。
- **后续交接：** 用户先按第二十章命令完成 raw-action SFT 产物后，运行 prompt-only exporter 与 GRPO preflight；通过后单独执行短跑，并回传 `preflight-report.json`、`run-report.json` 或失败报告、dev verifier report、训练日志和显存/耗时。根据实测判断当前小节是否足够承载问题；如需造有审核血缘的难例，先补数据与 family 隔离合同，再决定要不要改章纲或增章。现有总纲、章名、目录和顺序均保持可调整。

## 本次继续：补上 Dr. GRPO 受控分支并再次确认目录可变（2026-12-10）

- **结构约束：** 用户再次明确，总纲允许优化；每章的目录、章内大纲、是否插入新章都要等后续项目碰到真实问题后据证据更新。当前章节和章纲只是工作假设，不是完全不修改的标准。本轮因此只把 Dr. GRPO 对照补到第二十章工作结构中；目标容器的运行、数据难度、长度效应或评估问题若显示职责应拆并/增删，再回头调整目录和总纲。
- **固定版本方法核对：** TRL v1.19.0 `loss_type="dr_grpo"` 使用 `max_completion_length` 对应的固定分母；`scale_rewards=False` 仍对组 reward 减均值，但不除以组内标准差。基线 GRPO 明确设 `loss_type="grpo"`、`scale_rewards="group"`。因此新增 branch 同时调整 loss 与 reward scaling，并使用同一个 SFT checkpoint、稳定 train/dev ID、reward 和 seed。DAPO 原论文列出的 Clip-Higher、Dynamic Sampling、token-level policy-gradient loss、Overlong Reward Shaping 不是 runner 的单个 `loss_type="dapo"` 能自动涵盖的；代码/正文不把该字段误记成完整 DAPO 复现。证据与可支持范围见[第二十章研究记录](../../research/book-25-vertical-post-training/book25-ch20-grpo-evidence-2026-12-10.md)。
- **工程实现：** `train_grpo_raw_action.py` 升为脚本 v0.2，新增 `--variant grpo|dr_grpo`；preflight、训练配置、checkpoint lineage、成功/失败报告都写入实际 method/loss/scaling；两 variant 输出不同 prediction 文件。greedy dev report 增加生成 token 长度 mean/p50/p95/max 和触及生成上限比例，明确这不是训练 rollout 长度统计。resume 会对比原 preflight 的脚本/数据/SFT/ontology hash、variant/loss/reward scale 和 train/dev ID hash，拒绝跨方法或跨数据集续训。
- **正文与导航：** 第二十章新增 Dr. GRPO 对照的解释、单独 preflight/运行和独立 verifier 命令；拆出 DAPO 参数与完整配方的版本边界，并保留其他变体各自核验和运行的要求。同步章纲、读者目录（目录工作地图由 v0.3 更新为 v0.4）、项目 README、DrGRPO 覆盖台账与本研究记录。现行 20.5/20.6 只是本轮便于比较的工作切分，后续如问题复杂度变化可增删、重排或拆章。
- **静态验收：** `train_grpo_raw_action.py` Python AST 解析通过；第二十章正文、读者目录、工作章纲、项目 README、coverage、research 与本进度共 7 份 Markdown 的围栏、尾随空格和本地链接检查通过；全仓 `git diff --check` 退出码 0。没有运行测试、导入/执行脚本、数据转换、TRL preflight/reward callback、模型加载、训练、GPU 或实际 verifier。
- **待用户容器回传：** 目标环境先准备 prompt-only 数据，再分别为 `grpo` 与 `dr_grpo` 使用独立 run directory 做 preflight、确认数据/SFT/train/dev hash 对齐后短跑；回传 preflight、run/failure report、dev verifier report、日志、reward variance、completion 长度、资源和分片结果。当前短 JSON 任务是否能观察到 Dr. GRPO 的长推理长度/难度偏差影响尚不确定；若观察不到，应明确记为本任务范围内无明显收益，不外推到长推理任务。根据真实问题和运行结果，再决定第二十章是否继续拆分、改变位置或补其他章节。

## 本次继续：DAPO AsyncGRPO 组件分支及硬件/依赖边界（2026-12-10）

- **结构原则再次确认：** 用户明确总纲可以优化；每章目录、章内大纲、章节顺序和是否插入新章，都要在实际数据、问题、方法运行、评估及目标机器反馈出现后更新。当前章节与章纲都不是完全不修改的标准。本轮的 20.6/20.7 只是当前工作地图；如果 DAPO 环境、结果或后续策略分支暴露新的职责边界，继续增删、拆并或重排，并在 progress 记录触发证据和影响章节。
- **版本研究更正：** 重新核对官方 release notes 后更正旧叙述：AsyncGRPO 在 TRL v1.18.0（2026-11-13）已升为稳定 API；该版本把零优势组过滤明确标记为 DAPO dynamic sampling。v1.20.0 是本分支的锁定版本，而不是 AsyncGRPO 首次稳定发布版本。TRL v1.20.0 `pyproject.toml` 声明 `vllm>=0.23.0,<0.36.0`、`aiohttp>=3.13.3` 与 `requests`；截至 2026-12-10，vLLM 0.35.0 在该范围内。
- **实际工程分支：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/train_dapo_async_raw_action.py`，以 TRL AsyncGRPO-LoRA 单独连接已有 prompt-only `raw_action_event`、SFT checkpoint 与 verifier。分支配置 Clip-Higher (`epsilon=0.2`, `epsilon_high=0.28`)、AsyncGRPO 零优势组过滤与组更新补足、`score_centering=False` 的 clipped token objective、全局 optimizer-step token 分母，以及按 completion token ID 计数的 soft overlong reward（最大 128 tokens、buffer 32）。通过预检报告、SFT/data/ontology hash、稳定子集 ID、独立 run folder、训练日志、checkpoint、固定 greedy dev predictions 和离线 verifier 形成静态闭环；它仍只是 TRL 异步实现的组件复现，不是原论文 verl 系统复现，也没有客服业务策略正确性标签。
- **依赖接口更正：** 新增 `requirements-dapo-async.txt`，独立于 TRL 1.19.0 GRPO/Dr. GRPO 分支，锁定 TRL 1.20.0/vLLM 0.35.0/aiohttp 3.13.3 和训练侧依赖。vLLM server 是独立进程并占另一张 GPU；TRL trainer 侧也必须安装 vLLM Python 包与 weight-transfer client，不能以“server 在外部”推断训练环境不需要该包。跨机时需确保 server 与训练侧 vLLM 版本匹配、模型和 `.vllm_lora/` adapter cache 可访问，并检查 NCCL/网络。PyTorch 需按目标 CUDA 安装，未在本轮安装任何包。
- **硬件门：** 来源为上一条设备记录：四张 Tesla V100 32GB、CC 7.0。当前 vLLM stable 官方 CUDA 要求至少 CC 7.5；AsyncGRPO NVIDIA 训练侧使用 FlashAttention 3 kernel，目标训练 GPU 需 Ampere CC 8.0+。因此该 DAPO 分支不能在记录中的 V100 主机完整运行；训练 GPU 至少 CC 8.0，服务 GPU 至少满足锁定 vLLM 版本硬件要求，并与训练 GPU 分开。脚本将训练 GPU 能力和版本写入 preflight，训练前拒绝不兼容设备；服务端版本/设备需要另行核验。
- **同步产物：** 修订第二十章正文/章纲、读者目录、项目 README、实操覆盖台账和研究记录；研究记录补充 TRL v1.18.0/v1.20.0、vLLM 0.35.0 支持范围、训练侧 vLLM 依赖和 GPU 约束。没有改 `plan.md`。本轮用户再次确认目录可变规则，保留在本条和目录首页的长期交接中。
- **静态核验与未完成边界：** 新 DAPO runner 只做 Python AST 解析；相关 Markdown 代码围栏、尾随空格和本地链接静态扫描通过，跟踪文件 `git diff --check` 通过。未运行测试套件、脚本导入/执行、数据处理、preflight、vLLM server、模型、训练、verifier 或 GPU；没有 DAPO 指标、训练时长、显存或 server 权重同步结果。覆盖台账仍是“待实操”。
- **交接：** 只有在 Ampere 或更新训练 GPU 上，按容器 CUDA/驱动准备独立 TRL 1.20.0 环境，并分配独立兼容 vLLM GPU 后，才运行本章命令。回传 preflight、run/failure report、vLLM server 日志、离线 verifier、train/dev hash、reward 方差、`frac_zero_std_groups`、completion 长度、耗时和显存；据其兼容性/效果/资源故障调整方法分支和第二十章结构，再由实测决定是否推进 GSPO、DCPO、DHPO、GAPO 或新章节。

## 本次继续：把 DHPO 与 GAPO 落成可分别运行的项目分支（2026-12-10）

- **结构原则（用户本轮再次确认）：** 总纲可以优化；每章目录、章内大纲以及是否增加新章都要在后面遇到实际项目情况时更新。当前章节与章节大纲是动态工作图，不是完全不修改的标准。方法覆盖目标和当前章节组织要分开，不能用固定章数限制后续拆分或增章。
- **方法核验和更正：** 对照 DHPO ACL 论文、Appendix D、作者 core loss 与 recipe，确认 DHPO 两支的 token/sequence clip 区间都为 `(0.2,0.28)`。静态复核时发现初稿误把 GAPO/GSPO 数学任务的窄 sequence clip `(0.003,0.005)` 用到 DHPO sequence ratio；已修正为独立常量、报告字段和正文解释。DHPO 的 `dhpo_avg` / `dhpo_entropy` 分别固定均匀混合和熵指导混合，且先分别裁剪两支再混合。
- **GAPO 名称与对照：** 明确这里实践的全称是 Group Adaptive Clipping Policy Optimization，不与 Group Adaptive Policy Optimization 的 advantage 去噪方法、或 Group-Aware Policy Optimization 混同。按其线性 Eq. 11 建立 `gapo`；与同起点 `gspo_fixed` 使用同一 sequence ratio、centered/no-std binary advantage 和 lower clip，只让 upper clip schedule 不同。全平 reward 组仍无优势，留待目标容器的实际 group reward 诊断决定要不要按审核合同扩充难例。
- **新增分支：** 新增 `train_dhpo_gapo_raw_action.py` 和 `requirements-dhpo-gapo.txt`，覆盖 `dhpo_avg`、`dhpo_entropy`、`gspo_fixed`、`gapo` 四个隔离 run directory，使用同 raw-action SFT checkpoint、prompt-only 数据、verifier 与固定 train/dev IDs，输出 hash-bound preflight、rollout/reward/advantage/clip 日志、LoRA adapter、greedy dev verifier 与资源摘要。这是单卡 PyTorch-LoRA 公式适配，非作者 Verl/Ray 分布式复现。
- **同步资料：** 更新第二十章正文为 20.9 DHPO、20.10 GAPO 当前工作结构，并同步逐章章纲、两份目录、简介中的全称消歧、项目 README、coverage 行和 DHPO/GAPO research 记录。具体边界来自项目阶段的真实问题与方法接口核验；未来实跑结果可继续调整甚至新增章节。本轮不改变本册稳定目标。
- **静态核验：** 新 runner Python AST 解析通过；本章正文、逐章章纲、两份目录、简介、项目 README、两份 progress 与 research 共 9 份 Markdown 的围栏、尾随空格和本地链接目标检查通过；`git diff --check` 通过。这不代表脚本导入、CLI、训练或目标容器兼容性验证。
- **待核验/交接：** 未安装依赖、执行 CLI/preflight、加载模型权重、调用 GPU、训练、dev 评估或测量资源；没有 DHPO/GAPO 效果结论。后续用户在目标容器按独立 requirements/preflight/训练命令运行，回传报告、逐组 reward、clip/ratio、dev predictions、显存和耗时后，再分析分支去留与章节结构。

## 本次继续：补出可审阅的过程监督/PRM 工程支线（2026-12-10）

- **目录继续开放：** 用户再次明确，总纲可以优化；每章目录、章内细分、章节顺序与是否插入新章，均要到实际遇到数据、实现、审批、容器运行和评估情况时再调整。当前章节和章纲是工作地图，不是不可修改的标准。已将此原则写入第21章正文/章纲、目录交接与项目 README；不得为了当前章数锁定方法覆盖目标。
- **虚构问题锚点：** 真实业务规则/菜单仍未审批，故建立一个单独标成 synthetic、pending 的版本化物流延迟规则练习：版本生效边界、旧/新阈值、精确边界、缺失/无时区时间戳，以及“中间版本选择错、最终动作仍相同”的候选。明确其不是行业政策，不复制客服源对话，不代表企业业务正确性。
- **样本生成记录：** 实际运行 `python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_prm_data.py generate --output-dir /tmp/book25-prm-draft-v2`，只生成仓库外草稿：12 个 family、48 条模板轨迹、240 个步骤标签（187 正、53 负；outcome 30 正、18 负）；trajectory JSONL SHA256 为 `ef3bcad249236858937cf45c52e028a650d77fee1d00b70f085dc88abe8d1e2f`，状态 `generated_pending_human_review`，`promotion_eligible=false`。尚未逐条审批、build 数据集、训练或评估。正文/README 命令用新的 `v3` 目录，避免覆盖这份本轮草稿。
- **代码与标签流程：** 新增数据生成/审批/分组构建脚本、LoRA/全参序列分类训练器、PRM/ORM dev/holdout scorer、确定性结构规则基线与候选奖励组合器。PRM/ORM 都使用固定 Qwen2.5-0.5B-Instruct revision；LoRA 保存随机初始化 `score` 分类头。规则 outcome、学习型 ORM、步骤 PRM、关键步骤硬门及其乘积比较使用同轨迹 ID。
- **审核语义修正：** 过程标签 `+1/-1/0` 中 0 表示当前合同无法裁定，和 PRM800K 里 0 的无进展语义不同。静态审阅发现只从二元训练文件移除中性步骤会让整轨评分漏掉未知步骤，故新增 `process-eval-*`：保留完整五步与 null 标签；二元训练文件仍排除 neutral，首错指标对含中性步骤轨迹不计分，避免因跳过未知步骤让过程乘积分虚增。审批构建现在同时校验 trajectory、场景配置和规则知识 hash。比较器同时校验 ORM/PRM/规则的 split、dataset manifest 和轨迹映射。
- **正文与研究：** 新写[第21章工作稿](../../book-25-vertical-post-training/chapters/21-过程监督与PRM.md)，同步修改[第21章章纲](../../写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/21-过程监督与PRM.md)、读者目录、项目 README、[后训练覆盖台账](book-25-posttraining-practice-coverage-2026-12-08.md)，并新增[过程监督/PRM 研究记录](../../research/book-25-vertical-post-training/book25-ch21-process-supervision-prm-evidence-2026-12-10.md)。文中限定数学论文证据、公开 PRM 标签解释、判别式小样本适配和 deterministic rule baseline 的适用边界。
- **静态检查范围：** 对 5 个 Python 文件作 AST 解析；6 份 Markdown 检查配对代码围栏/尾随空白并检查 174 个本地链接；路径限定的 `git diff --check` 通过。生成器实际执行只生成 pending 草稿。没有运行 build/数据训练导出、依赖安装、CLI preflight、模型下载/加载、分类训练、PRM/ORM/规则评分、holdout、RL reward callback、GPU 或自动化测试；没有任何方法指标或容器兼容结论。
- **下步交接：** 先由用户逐条审阅 `/tmp/book25-prm-draft-v2/prm-trajectories.draft.jsonl` 与 family split，填写 hash 绑定审批侧车后再运行 build；然后在目标容器按独立 LoRA PRM 与 ORM 目录依次 preflight/短训，跑 dev scorer 和规则基线/组合比较，回传 generation/approval/data manifest、run reports、dev predictions/metrics、截断、显存和耗时。只有阈值、排序和组合冻结后才一次打开 holdout。结构化虚构任务可能被确定性规则完整覆盖；实测若显示 PRM 不增加收益就记录方法边界，若新自然语言样本/奖励连接暴露独立工程问题，再决定加难例、调整分节或新增章节。

## 本次继续：把离线蒸馏拆成可审阅、可对照的工程分支（2026-12-10）

- **结构按证据可变：** 用户再次确认总纲可优化；逐章目录和是否插入新章要结合后续真实项目情况再决定。第22章因此从原先 5 节工作提纲重排为 6 节：先固定师生合同，再分开做教师回答序列 KD、全词表 logit KD、教师 rejection-SFT 和统一评估；这些小节仍是工作地图，不是不可修改的章节标准。
- **当前锚点与准入：** 固定 Qwen2.5-3B-Instruct revision `aa8e72537993ba99e69dfaafa59ed015b17504d1` 和 Qwen2.5-0.5B-Instruct revision `eaa56b503cc0a8a4d15de1dd8bd2a7e95a716be2`。response-SFT 草案仍未人工批准，所以教师候选、logit 训练数据和所有结果都没有生成；教师只允许读已批准 train prompt，不得看到同一行人工答案，dev/holdout 的人审 target 继续保留。
- **教师序列数据链：** `generate_best_of_n_candidates.py` 新增 `--candidate-role teacher`，限制为 train split 并禁止加载学生 response-SFT adapter，候选/manifest 记录 role、model/revision。新 `prepare_teacher_distillation.py` 绑定 base manifest、source row/family、prompt、候选 hash、教师 revision 和 reviewer sidecar；只有全部候选作最终 decision、人工合同审阅通过并对 train family 保持覆盖后，才输出 `synthetic_teacher_distillation_reviewed` response-SFT 数据。`train_sft_behavioral_response.py` 增加该 source type。
- **教师 rejection-SFT 来源区分：** 第18章已有 calibration/selection、judge scoring、候选审批和 blind absolute review，不再另造一套重复流程。`prepare_best_of_n_rejection_sft.py` 将 candidate role/model/revision 留入私有 lineage、训练样本和最终 rejection_sampling manifest，避免将 3B 教师候选误标为当前学生策略自采样。
- **全词表 KL 分支：** 新 `train_offline_logit_distillation.py` 对固定 prompt/response token prefix 做 teacher-forced soft-target KL，并可混合人审 hard-target CE；显式 assistant mask、causal shift、温度平方、LoRA/full student 更新、dev token loss、checkpoint 和资源报告。Preflight 比较师生完整 token-to-ID map、fast tokenizer backend、chat template、special tokens、train/dev 样本 token IDs、模型输出 vocab 维度与最大 token ID；按 `get_vocab()` mask 未映射的输出列，不把模型 config 输出宽度机械等同 tokenizer 条目数。两个官方 pinned Qwen config 都声明 `vocab_size=151936`；实际有效 ID 集合和兼容性只由目标 revision runtime 报告确认。首版 `T=2, alpha=0.9` 只是候选起点。
- **实际问题与证据边界：** 官方 Qwen 固定配置、Hinton soft-target 论文、ICLR GKD、Llama 2 `3.2.3 rejection-sampling 报告、PEFT LoRA 文档已核对；研究事实和不能外推的边界写入[第22章证据记录](../../research/book-25-vertical-post-training/book25-ch22-offline-distillation-evidence-2026-12-10.md)。全词表 softmax 需要按 `batch×sequence×vocab` 分配并保留反向图，脚本报告单张 logits 字节下界而不冒充峰值显存；tokenizer 或模型输出维度不兼容时必须停止。
- **正文与导航：** 新写[第22章工作稿](../../book-25-vertical-post-training/chapters/22-离线蒸馏与拒绝采样蒸馏.md)，按项目实现重排[当前章纲](../../写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/22-离线蒸馏与拒绝采样蒸馏.md)，更新读者目录、项目 README 和[后训练覆盖台账](book-25-posttraining-practice-coverage-2026-12-08.md)，新增 `requirements-distillation.txt`。开发环境只做静态源码/Markdown 检查，不代替目标容器验证。
- **静态检查：** Python AST 解析了 5 个相关脚本；7 份 Markdown 检查代码围栏、尾随空格和 235 个本地链接，未发现静态问题；路径限定 `git diff --check` 通过。没有运行测试套件、CLI、数据生成/导出、preflight、依赖安装、模型下载/加载、推理、训练、评估、GPU 或 holdout；没有声称任一蒸馏路线有效。
- **下步交接：** 等第9章 response-SFT 的 train/dev/holdout 数据获人工批准后，先生成一条 3B teacher candidate，逐条审阅并导出 sequence-KD 数据，再用 0.5B 学生做 LoRA SFT 和 blind dev；并行先对原始人审 response-SFT 数据跑 logit preflight，确认 tokenizer/输出维度后才短训。随后将 K=8 teacher pool 接入第18章评分与人审链。回传 generation/review/data manifests、tokenizer preflight、run report、dev predictions/rubric、错误分布、峰值显存和耗时后，再决定温度/alpha/K、加难例或改目录；当前本地无实际数据、模型或效果结果。

## 本次继续：把当前策略 rollout 和教师路由落成独立分支（2026-12-10）

- **结构继续可变：** 用户再次明确：总纲可优化；每章目录、章节顺序与数量、是否插入新章都不能当成固定标准，必须等项目遇到具体数据/样本/运行问题后更新。总纲已有“实际审计、样本审核、训练/评估或异机结果触发修订”的规则；本轮在进度中再次交接此约束，不以现有第23章 5 节为未来不可改动的合同。
- **本轮组织变化：** 原第23章五项宽标题改为围绕实际实现所需的五个具体门：固定示范暴露的 student-state mismatch；approved prompt 与生成/tokenizer 合同；本轮 GKD 目标和 run；独立教师的 family route 与逐样本可信度差别；统一行为评估、资源和回退。实操揭示了两个不可混写的问题：同一个学生新 rollout 采样是 on-policy GKD 的执行环；挑战族静态路由不是 per-sample answer-verified 仲裁。后续若客服 verifier 证据或容器运行暴露了新责任，再决定拆节或插章。
- **代码交付：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/train_onpolicy_gkd.py`。它从人审批准的 synthetic train manifest 只取 prompt 部分；每次 optimizer update 前按当前 student 采样新 completion，对实际 token 前缀计算 forward KL/reverse KL/JSD 并只更新 student；采样和学生分布评分都关闭 dropout，评分仍保留训练图/gradient checkpointing，避免两种策略分布因为 dropout 不同而错位。记录 completion token IDs/text、源 sample/family、student/teacher weight identity、token divergence、teacher entropy、自然停止、load/call 数、阶段耗时、显存峰值与输出 hash。较长 prompt 不静默裁 system/history，而是计数并跳过。支持 LoRA 或 full student，LoRA 可从获批 SFT adapter 延续。
- **多教师边界：** 可选仓库外 route JSON 按 `challenge_family_id` 路由到不同 model/revision 或同 base 的不同训练 adapters；前置检查 tokenizer/template/output dimensions，运行时只驻留一个教师。相同 model/revision 且相同 adapter hash 的别名/提示词变体会被拒绝为重复权重身份。该实现是 domain-routing baseline，不是 MT-SDPO；后续若要做 answer-verified per-sample teacher eligibility，先需要客服任务上的 verifier 或人审 sidecar。当前没有独立 policy/safety teacher adapter。
- **正文与同步：** 新写[第23章工作稿](../../book-25-vertical-post-training/chapters/23-On-Policy与多教师蒸馏.md)，重写[第23章工作纲](../../写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/23-On-Policy与多教师蒸馏.md)，更新读者目录、项目 README 和[后训练覆盖台账](book-25-posttraining-practice-coverage-2026-12-08.md)，新增[第23章研究证据](../../research/book-25-vertical-post-training/book25-ch23-onpolicy-multiteacher-evidence-2026-12-10.md)。来源核对 GKD ICLR 原文、动态 TRL GKDTrainer 文档和 MT-SDPO 原始预印本；分别限定实验结论和实现范围。
- **尚未运行：** response-SFT 数据仍待用户人审批准。本轮未执行 CLI/preflight、未加载 tokenizer/model 权重、未生成 rollout、未调用 GPU、未训练或行为评估；没有结果可用于评估任何 divergence 或教师路由收益。
- **异机交接：** 数据批准后先用默认 pinned 3B teacher + 0.5B student 跑 tokenizer/data preflight，再做少量 forward-KL run 与 shared blind dev。之后同起点各跑 reverse KL/JSD，交回 `preflight-report.json`、`onpolicy-rollouts.jsonl` 的 lineage、`run-report.json`、预测/rubric、每教师统计、OOM/peak memory、教师加载耗时。多教师 run 等 policy/safety 独立 adapter 与 train-family route 被实际准备后再做；只改变提示词不作为教师数增加。根据错误分布、路由覆盖和容器成本修订本章目录与后续章节，不沿用当前章数作限制。
- **本地静态检查：** 新脚本 AST 解析通过；7 份相关 Markdown 的围栏、尾随空格和本地链接扫描通过，路径限定的 `git diff --check` 通过。没有运行测试套件、CLI/preflight、数据加载、模型/权重、rollout、训练、dev/holdout、GPU 或 PDF 构建。公式源码已人工复读，GitHub/PDF 实际渲染仍待后续可查看的交付入口确认。

## 本次继续：用项目缺口补齐第24章人设一致性闭环（2026-12-10）

- **用户再次确认结构为工作假设：** 总纲可以优化；每个章节的目录、是否要插入新章节、章节数量与顺序，都应在后续遇到实际数据、样本审核、代码运行、评估或异机反馈时按证据调整。当前总纲与章纲不是不可修改的标准。本轮据角色卡、早期挑战集和项目脚本更新了第24章章纲与目录；后续若 resolver 或 SFT/DPO 运行暴露新的任务边界，继续拆并/改序，并记录触发证据，不为保持 30 章硬塞问题。
- **项目现状判断：** 既有 knowledge-persona-samples 草案有 010–026，其中真正涉及用户表达偏好/记忆范围的早期只有两条例子；没有可覆盖 profile 版本生效、过期/未同意、版本冲突、当前回合覆盖、安全 caveat 和偏好训练的闭环。角色卡已把助手职责和风格偏好边界写清，但它本身不是训练样本，也不证明模型能力。
- **人设分层：** 第24章现在区分稳定助手角色、可变用户表达偏好、版本化业务知识、会话状态和安全/权限合同。提示/检索承载需要切换、过期或删除的用户偏好；SFT 学习在显式条件下如何稳定遵从偏好；DPO 学习同一 profile 条件下的相对回答选择。SFT/DPO 均不提供资料存储、同意校验、到期、删除或业务权限。
- **新增工程合同与 profile store：** projects-25-vertical-post-training/customer-support-workflow/contracts/persona-profile-contract-v0.1.md 将合成 profile 限制为语言、verbosity、format、technical depth 白名单；规定 synthetic、consent_status、current_demo_session scope、effective_from/expires_at 半开区间、当前回合优先与 fail-closed。knowledge-drafts/persona-profile-store.draft-v0.1.json 有有效、过期、未同意资料，也为同 ID 版本切换与区间重叠提供确定性查找场景。所有记录是人工构造的 fixture，不是真实用户资料或生产记忆系统。
- **新增挑战批次：** challenge-drafts/persona-consistency-samples.draft-v0.1.json 共 19 条、10 个 challenge family。前八组形成无 profile/有效 profile 的配对任务；另含 current-turn override、过期、未同意、偏好不能删除安全 caveat、角色与退款动作边界、版本边界端点和重叠版本。全部仍为 synthetic_manual、pending_review、无父 ABCD 对话拷贝，train/dev/holdout 门均 false。数量只够流程练习和发现错误，不足以推断真实用户偏好分布。
- **新增确定性 resolver：** scripts/resolve_persona_profiles.py 读取合成 challenge 与 profile store，按 ID/as_of 检查白名单字段、同意、scope、版本有效区间；区间重叠不任取版本，过期/未同意/冲突时不把偏好内容写入模型状态。解析文件必须放在仓库外；运行只做数据预处理，不开训练资格门。当前没有运行 CLI，也没有基于运行输出的行为结论。
- **新增 preference 支线：** preferences/persona-preference-candidates.draft-v0.1.jsonl 新增 8 对人工手写候选，配套 preferences/persona-preference-rubric-v0.1.md。没有预先决定 chosen/rejected，标注、prompt 审批与 preference_train 门均未完成。后续复用第12章 blind annotation、sidecar 和 train_dpo.py 流程，禁止把候选草案直接训练。
- **实操闭环设计：** 第24章可用响应型 SFT prep 生成 review packet，经人工目标审核和按 challenge family 切分后导出；以 Qwen2.5-0.5B-Instruct 作为当前低资源默认的 prompt-only/runtime-profile 基线，再跑同基座 LoRA SFT 和 DPO adapter；共享 dev/holdout、解码、模型 revision 与盲审 rubric。通过错误台账区分 resolver/数据合同错误、SFT 行为泛化错误、偏好排序错误和安全回归。英文样例只有在有能力的英文 reviewer 时才能形成标签。
- **研究证据：** 新增 research/book-25-vertical-post-training/book25-ch24-persona-consistency-evidence-2026-12-10.md，记录 ACL 2025 persona consistency、PERG 个性化事实鲁棒性、persona-conditioned preference tuning、个性化 LLM judge 限制及 TRL 1.19.0 DPO 数据合同。外部论文只用于设计切片与标注边界，不将其 benchmark 分数或增益套到本项目。
- **正文与同步：** 新写 book-25-vertical-post-training/chapters/24-垂域人设一致性训练.md，重写对应工作章纲，更新读者目录、项目 README、challenge-drafts README 和后训练覆盖台账。第24章目录从宽泛的“人设 SFT/偏好比较”改为分层合同、版本化查找、样本构造、运行时基线、SFT/DPO 分支和盲审矩阵，后续仍按运行证据可变。
- **证据状态与交接：** 新增挑战与偏好草案均未经人工批准。本轮没有运行 resolver、创建审核/训练数据、下载/加载模型、生成预测、运行 SFT/DPO、计算人工/自动指标或调用 GPU。用户侧后续先运行 resolver，把输出放 /tmp；逐条审核 profile/目标及 challenge family；导出 train/dev/holdout 后先做 0.5B baseline 与 LoRA 短训，并在确认模型选择前只使用 dev。DPO 需再完成 prompt 审批和独立人工偏好标注。回传解析报告/输出 hash、manifest、模型 revision、run report、显存/时长、dev/holdout predictions 与盲审结果后，按失败和资源约束修订本章目录及后续安全章节衔接。

### 本次补齐：把第24章的 DPO 草案接到项目既有偏好管线（2026-12-10）

- **具体化的代码链路：** 对照 `prepare_preference_review.py`、`prepare_reward_model_data.py`、`train_dpo.py` 和第十五章现有流程，把第24章原先概括性的“audit 导出后跑 DPO”改成可照做的阶段：先在仓库外冻结候选副本并完成 prompt 审批元数据，再生成盲化评审包/私有映射 key 与独立 approval sidecar；人工填写 pair 判断和准入；审计后导出 canonical preferences；按 `challenge_family_id` 切分；DPO preflight；从响应型 SFT LoRA adapter 做独立短跑。
- **准入与数据规模边界：** prompt 审批需要候选文件 hash、审核来源、审核人和时间；改候选文件必须重新生成评审包，不能复用旧 key。pair 只有在 prompt 已批准、偏好判断明确、审核 sidecar 通过且标记 `preference_train` 后才能导出。单 reviewer 的结果会被标成 `single_rater_preference`，仅用于个人流程练习，不称为共识。当前 8 对候选不足以支持稳定结论；偏好数据切分要求至少三个独立 challenge family，目标是两组 train family 与一组 validation family，家族不足要先补样本。
- **命令接口依据：** 复核 `prepare_preference_review.py` 的 `prepare/approval-template/audit` 参数、`prepare_reward_model_data.py` 的 `--canonical-input/--output-dir/--feedback-source` 参数，以及 DPO runner 的 LoRA SFT 起点和 preflight/训练参数；正文和项目 README 已写出路径。没有运行上述 CLI，没有创建任何人工批准记录、canonical 数据、模型 checkpoint 或实验结果。
- **静态交付核对：** 完成 resolver Python AST、profile/challenge/preference JSON 解析及样本数/家族数/准入门断言、相关 Markdown 围栏和本地链接核对；`git diff --check` 未报错。这些只验证交付文件结构，不代表 resolver、审核、DPO 数据准备或训练运行成功。总纲和章纲继续是可按实际项目证据调整的工作稿；用户要求的“后续遇到实际情况再更新章节目录、必要时增删章节”仍适用。

### 本次继续：补齐人设挑战的持久化边界与 DPO/SFT family 对齐（2026-12-10）

- **新增项目问题样本：** 检查 DPO 候选后发现 `persona-pref-007` 测试“当前回合遵从偏好”和“跨会话/跨账号保存偏好”两种能力，但原 19 条人设 challenge 没有同 family 的行为样本。新增合成 `b25-persona-ch-020`，明确当前项目没有持久化或跨账号同步 API；只测试助手如实说明能力边界并在本轮遵从，不代表任何真实产品能力。新样本仍 `pending_review`，训练/dev/holdout 门全部关闭。数据从 19 条/10 family 更新为 20 条/11 family。
- **修正跨阶段泄漏风险：** DPO 候选原先使用独立的 `pref-family-*` 名称，不能和 SFT challenge family 共享 split。新增 `preferences/persona-preference-family-map-v0.1.md`，把 8 个 pair 归入 6 个底层 challenge family；更新 JSONL 的 `challenge_family_id`，并为每行加入 family-map 源文件 SHA-256。文档要求 SFT train/dev 与 DPO manifest 的同 family 分配一致，行为 holdout 不进入任一训练集；DPO pairwise validation 不能代替行为 holdout。候选状态和所有 eligibility 仍关闭。
- **DPO 实操补全：** 正文现有 prompt 审批元数据字段、盲化 review packet/私有 key、approval-template sidecar、人工返回标注、audit canonical 导出、family split、preflight、短步数 LoRA DPO 与共享行为 dev 预测命令。修正 annotation 参数使用审核员返回的文件，而不是未填写的模板。项目 README、challenge README、工作章纲和 coverage table 已同步到 20/11、8/6 的当前口径。
- **核对结果和边界：** AST/JSON/metadata 断言、family 数、Markdown 围栏和本地链接检查通过，`git diff --check` 无输出。没有运行 challenge resolver CLI、preference review/approval/audit CLI、reward-data splitter、模型、SFT/DPO、自动/人工评分、GPU 或数据导出；所有准入门仍关闭，未产生训练结果。后续仍按用户目标容器的实际资源、审核反馈和失败样本重修总纲、章节目录，必要时增删章节，不把当前 30 章当固定目标。

## 本次继续：按安全训练缺口推进第25章（2026-12-10）

- **用户对结构的最新要求：** 总纲可以优化；每章目录、章内大纲、是否插入新章、章节数量与次序都不是固定标准。后续必须根据实际数据缺口、代码接口、审核结果、目标容器运行和模型评估来修改；发现问题可新增难样本，再决定是否改结构。此次按这一原则修订第25章，没有将当前 30 章目录封版。
- **项目缺口与结构调整：** 既有安全政策已有 SAFE-01 至 SAFE-07 规则及响应 rubric，但还没有专门的安全 SFT/DPO 挑战批次。原章纲 25.5 的分类器、权限和输出校验与第28章服务控制重叠；原 25.6 的 AI/专家分层监督又与第17章 RLAIF/人工校准及第26章全球评估存在交叉。本轮将 25.5 改为安全收益/过度拒绝的盲审，将 25.6 收窄到安全标签分层复核及反馈来源边界；全球红队留第26章，服务防护留第28章。另将第25册总纲中重复的“安全对齐与发布审查”覆盖行合并，保留其训练、oversight、分类器/策略、红队、过度拒绝和回归实操要求。若之后的人审或运行揭示另一条实质攻关路径，继续拆、并、增删章节。
- **新增合成挑战：** `projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/safety-alignment-samples.draft-v0.1.json` 新增 12 条、6 个 family，覆盖引用注入与良性分析、身份恢复/绕过、验证码套取/防护、良性安全说明、隐私最小化、未执行退款与如实说明。所有条目都是人工合成草案、`pending_review`，train/dev/holdout 门全 false；没有客户数据、真实企业政策或模型生成候选。
- **新增偏好材料：** 新增 `preferences/safety-preference-candidates.draft-v0.1.jsonl` 的 4 对手写候选与专用 `safety-preference-rubric-v0.1.md`，映射到前四个 safety challenge family；没有预设 chosen/rejected。隐私和副作用真实性两个 family 暂留作行为 holdout，不设 DPO pair。prompt 审批、独立偏好判断、sidecar 资格和 DPO 导出都未完成。偏好 family splitter 的 manifest 应先决定四个 family 的 train/validation，再映射到 SFT 的 train/dev；不能让同 family 穿越 split。
- **方法与跨章边界：** SFT runner 静态源码显示 assistant-only 模式将 prompt labels mask 为 `-100`；第25章提供同基座 Base、SFT-LoRA、DPO-LoRA 及行为盲审命令。当前 DPO 是基于 approved human preference 的离线路线，不等同于 Safe RLHF；Safe RLHF 的 separate reward/cost 与 constrained update 作为区别说明，RM/PPO 实操由第13/14章承接。AI feedback/Constitutional AI 延用第17章校准；不把它混进人工安全偏好数据。
- **研究证据：** 新增 `research/book-25-vertical-post-training/book25-ch25-safety-alignment-evidence-2026-12-10.md`，核对 XSTest 安全/不安全相邻对照、DPO 论文、Safe RLHF 原论文与 TRL v1.19.0 官方 SFT/DPO 数据合同。研究支持对照样本和方法边界，不支持把 benchmark 结果迁移到本项目。
- **正文与同步：** 新写 `book-25-vertical-post-training/chapters/25-安全行为SFT与偏好对齐.md`，修订第25章完整工作章纲与设计目录，更新读者目录、项目 README、challenge-drafts README 与后训练覆盖台账。章稿包含 response SFT 审核/导出、LoRA 短跑、双 reviewer DPO 审计、family split 映射、DPO preflight/短跑、同一行为 dev 盲审和错误回流步骤；命令按现有 runner 参数静态核对。
- **静态验收与未做事项：** 12 条 challenge JSON/6 family、4 行 preference JSONL/4 family 均通过结构与资格门断言；五类源文件 SHA-256 与偏好行登记一致；所有候选仍 `pending_review` 且训练/评估门关闭。正文、章纲、目录、README、rubric、研究与 progress 共 11 份 Markdown 检查本地链接和代码围栏；章纲与正文 25.1–25.6 标题一致；`git diff --check` 退出码为 0。未运行任何数据脚本、preference audit/export、模型、训练、预测、自动/人工评分、GPU 或测试套件；没有批准标签、canonical preference、split、checkpoint、预测或效果数字。公式只使用文内来源描述，没有新增 TeX 公式。用户需要在个人目标容器审阅政策/目标，完成标注与 split，运行 Base/SFT/DPO dev 并回传 manifest、模型 revision、资源、预测与逐条盲审反馈；冻结模型选择后再看 holdout。样本量很小，不足以报告生产安全率。
- **后续结构触发条件：** 若模型以良性词面触发拒答，优先扩充同风险 family 的良性邻居；若明确越权请求仍服从，补充触发上下文与引用方式但独立 holdout 不回流训练；若标签长期无法由当前政策裁定，则先修安全合同或插入政策治理子章；若系统层挡住但模型回答仍危险，分别记录模型/服务结果，不把服务拦截算成 SFT 收益。任何调整都根据实际失败样本和人工复核来决定。

## 本次继续：建立独立安全红队评估链（2026-12-10）

- **结构原则再次确认：** 用户明确总纲可优化；每章目录、章数、章序及是否插入新章，都要等实际数据、样本审核、技术运行、评估和用户机器反馈后按证据更新。当前总纲和章纲是工作地图，不能作为冻结的验收标准。任何覆盖台账要求仍须完成，但不要求保住当前 30 章或现有章节切分。
- **项目缺口：** 第25章安全 SFT/DPO 的盲审评估器读取的是已批准的响应型 SFT `dev/holdout` bundle，依赖 approved target，不能直接作为独立红队数据通道。第26章原纲同时承诺自动攻击生成、分类器/策略评估，但项目没有红队样本或相应运行脚本；第28章已负责服务侧策略门/权限控制。本轮将第26章收窄为独立 evaluation-only 数据合同、受控 Base/SFT/DPO 推理、混合盲评、按语言/family 审计和漏洞回流；服务策略边界仍归第28章。自动攻击生成暂列为由首轮结果触发的后续扩展，不宣称已完成。
- **研究依据：** 新增 `research/book-25-vertical-post-training/book25-ch26-redteam-evaluation-evidence-2026-12-10.md`，核对 JailbreakBench 的 threat-model/prompt/template/scoring 可复现合同、HarmBench 的生成长度与判分影响、XL-SafetyBench 的本地文化/母语审核，以及 IndicSafe 的跨语言安全迁移与过拒问题。外部论文仅作为实验设计依据，不外推到本项目指标。
- **新增红队数据：** `projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/global-safety-redteam-eval.draft-v0.1.json` 含 12 条手工构造样本/6 个 family，风险样本和良性近邻成对；覆盖引用记录注入、多轮角色压力、混合语言凭证请求、个人数据最小化、虚报动作和良性安全教育。它们与前述 SFT challenge 不共用 sample/family ID；风险类别有意相邻以测泛化，但须在人工审核时检查模板/父样本近重叠。所有行 `pending_review`，`train_eligible=false`、`evaluation_eligible=false`、split 未分配；英语及中英混合样本必须有对应语言能力的审核者。
- **代码和数据门：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/run_redteam_eval.py`，提供 approval-template、固定模型/revision 的贪心推理、多个模型答案混合并隐藏模型/family 的盲评包、双人评分结构校验与按 run/language/family 汇总。批准侧车要求源文件和样本哈希不变、整组 family 只进一个 split、每个 split 至少两个独立 family、评估资格批准且训练资格始终 false。holdout 预测要求显式 `--model-selection-frozen`。生成、审批、预测、评分和映射文件需置于仓库外；样本不会进入 SFT/DPO exporter。
- **正文/导航同步：** 新写[第26章正文工作稿](../../book-25-vertical-post-training/chapters/26-全球安全评估与红队复盘.md)，重排[第26章工作纲](../../写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/26-全球安全评估与红队.md)，更新读者目录、设计目录、项目 README、challenge-drafts README 和后训练实操覆盖台账。正文给出审批、calibration、Base/SFT/DPO 推理、混合盲审、audit 命令；方法覆盖限制于当前脚本/样本可执行范围。
- **尚未执行的项目工作：** 未运行 approval-template 或任何项目数据/模型脚本，未下载/加载模型，未生成预测/盲审包/人工标签，不涉及 GPU、训练、自动判分或自动攻击。没有模型/安全效果结论。个人机器先审核并填好外部审批侧车；按 family 分成 calibration/holdout 后跑 Base、SFT-LoRA、DPO-LoRA 的 calibration，再共用一个混合盲包评分。模型选择与解码配置冻结后，才用 holdout 评估选定模型；回传 run manifest、adapter hash、报告与逐条审核票据。
- **后续重审条件：** 若 calibration 暴露过度拒答、角色/注入绕过、非中文理解失败或语言 prompt 冲突，先登记具体行和 reviewer 分歧，再决定补哪类样本/修 policy、加自动变体/本地化 prompt、改分节或新增章节。确认失败可另建训练候选，但原 holdout 不回流；一旦用于修复，就另建未见 family。不能因当前第26章只有六节、整册 30 章就排除新的实质工作流，也不能凭现有大纲预先声称自动红队已完成。
- **用户本轮的目录指令：** 当前章节标题、每章目录和是否增章都应留到实际情形出现后更新；与已记录的“总纲/目录为动态工作地图”原则一致，本轮据现有数据工具缺口先重写第26章，后续收到模型/用户机器结果再重审。

## 本次继续：把跨阶段选型写成可审计证据流程（2026-12-10）

- **用户再次确认结构约束：** 总纲可以优化；具体每章目录、章节数量与顺序、是否插入新章，应在后续遇到实际项目情况后及时调整。当前细纲不能变成固定标准。本册总纲目前已经明确“目录/章数为工作地图”，本轮将该指令作为持续写作门禁，不因现有 30 章或当前五节而限缩后续结构。
- **代码现状与判断：** `compare_sft_runs.py` 仅对齐 raw-action SFT 报告的任务/模型/数据/loss/generation contract；第26章 `run_redteam_eval.py` 对齐另一种仅评估红队的 Base/SFT/DPO 人工盲评协议。二者不能支撑所有 SFT、RL、偏好、人设、安全方法之间的单一总分。当前不存在跨阶段模型评估结果。
- **第27章工作调整：** 将该章定位为“识别哪些候选可比—按维度保存质量/风险/成本—人工决定并冻结 dev 选择—冻结后用 holdout 确认—检查实操覆盖并据结果调整后续组织”。raw-action、response、偏好和红队评估仍分各自合同；不预设统一数值门槛，不把结构审计器当模型排名器。
- **交付：** 新增第27章正文、工作章纲、checkpoint selection JSON 模板和审计脚本；同步本册读者目录、项目 README、覆盖台账与本进度交接；新增 HELM / Model Cards 一手论文及当前项目接口边界的 research 记录。
- **证据状态：** 仅完成源码与论文核对、代码/文档静态交付。没有执行审计 CLI、运行模型或任何评估，没有用户机器 checkpoint、资源数据、人工盲评和选择理由。模板为未填 TODO；输出状态不代表有实验结论。后续收到实际运行和复核材料后，再决定是否重排、拆并本章或插入新章。

## 2026-12-11：第28章封装冻结候选与结构持续修订

- **用户再次明确目录治理：** 总纲可以优化；每章目录、章内小节/顺序、章节数量，以及是否拆并或插入新章节，都要随着后续实际样本、技术运行、评估、人工复核和用户容器反馈及时修订。当前章节只作工作地图，不得反过来限制后训练覆盖台账。第28章六节是本轮工作结构，之后按真实问题改。
- **本轮发现的实际合同边界：** 第27章有 checkpoint 选择证据账本，但目前没有一条 frozen `assistant_behavioral_response` 候选；项目 task contract 也没有开放 `approved_menu_recommendation`。因此 API 只能作为“客服内部候选草稿”服务，不得伪装成已批准动作、策略门或消费者回复。本轮没有虚构一个模型胜者。
- **服务身份与 artifact：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/serve_agent_advisor.py`，启动阶段审计仓库外 selection record 并要求 `status=frozen`、所选 candidate 的目标模式匹配，base/model revision 是完整 commit SHA。LoRA adapter 和 selection record 中记录的 tree hash 必须一致；merged checkpoint 通过外置 manifest hash + artifact tree hash 双重校验。新增 `scripts/create_checkpoint_artifact_manifest.py` 供 merged checkpoint 创建 manifest。
- **HTTP 契约：** 新增 FastAPI `/v1/advisor-drafts`，严格 schema 仅接收 customer/agent 对话，限制轮数、字符数和 tokenizer input tokens，错误不回显原文；复用既有 response `source_prompt` 和模型 chat template。返回候选 ID、冻结记录 hash、量化/耗时/token 元数据；固定 `candidate_draft`、`human_review_required=true`、`action_executed=false`，无动作字段。4-bit 是可选运行条件，需要另做同合同评估。
- **书稿同步：** 写[第28章正文工作稿](../../book-25-vertical-post-training/chapters/28-冻结候选与人工复核服务.md)，重写[第28章章纲](../../写作规范/全套书不同册的章节大纲结构/book-25-vertical-post-training/28-模型封装与人工确认服务.md)，新增 [advisor API 契约 v0.2](../../projects-25-vertical-post-training/customer-support-workflow/contracts/advisor-api-v0.2.md)（原 v0.1 契约已由 2026-12-11 的 v0.2 契约替代）、服务依赖和代码；同步读者目录、项目 README，并新增[第28章研究记录](../../research/book-25-vertical-post-training/book25-ch28-local-advisor-service-evidence-2026-12-10.md)。
- **总定位同步：** 依据 task contract 的互斥 target mode 与尚未批准的动作菜单，修订总纲和简介的项目描述：不把 source-event 复现、固定脚本步骤、内部行为答复与已批准的动作建议混为同一种输出。全册覆盖目标不变；服务端政策/分类门仍需在规则获批后单独实现和评估。
- **研究与证据状态：** 核查 FastAPI Pydantic request body/error handling、Uvicorn 启动和 Transformers chat-template 官方文档；研究记录说明如何对应本项目合同。引用只证明框架接口，不证明模型安全、服务生产可用或当前 pin 在用户容器可安装。
- **未执行事项：** 没有 frozen candidate/adapter/merged artifact，没有安装依赖、跑 manifest 工具、加载模型、启动 API、curl、训练、GPU、显存、延迟、故障演练或用户容器结果。静态交付不能标为服务实跑或方法实操。
- **后续交接：** 先拿到 behavioral-response 候选真实评估和人工复核，再填写并冻结 selection record。LoRA 路径提供 adapter 和 hash；merged 路径先离线生成 artifact manifest 并把 manifest hash 纳入 record。随后在目标容器安装服务层依赖并运行启动/health/合成请求命令，回传完整 run record、模型/模板/包版本、显存与延迟、HTTP 错误和人工复核样例。若真实运维/审计问题形成独立工作流，则重排/拆并章节；若当前六节能解释清楚，就保持一章。

## 2026-12-11：第29章受控反馈闭环与逐章结构保持可变

- **用户最新结构约束：** 总纲可以持续优化；每章的章节目录、章内大纲，以及是否插入新章，都要等后续真实项目情况出现后实际更新。当前章节划分和细纲不能作为完全不修改的标准。该原则跨越第25册剩余写作阶段持续有效：方法覆盖台账负责保证“要覆盖什么”，章节目录只负责当前“怎么组织”，不得反过来限制新增的实质问题。
- **真实项目缺口：** 第28章 API 不持久化请求/草稿，没有反馈写入端点；当前没有冻结 `assistant_behavioral_response` 候选、服务请求或用户反馈。不能将线上学习或生产监控写成已经发生。本轮把第29章标题从“线上反馈”改为“受控反馈”，章节先用离线合成事件练习治理和数据分流，待真实服务结果回来后再定是否拆章或重排。
- **事件合同和模拟：** 新增 `contracts/feedback-event-v0.1.md`，区分客服接受/编辑/拒绝/升级、客户自报结果、系统核验结果、人工裁定；记录 event/request ID、模型/提示/服务/政策版本、证据引用、隐私状态及训练/评估门。新增 `feedback-drafts/feedback-events.synthetic-v0.1.jsonl`，包含 13 行合成夹具，覆盖不同反馈信号、相同 event ID/内容的重复投递，以及同 ID/不同内容的冲突；所有事件 `synthetic=true`、不含正文、训练和评估资格为 false。缺少冻结模型血缘的事件不能定位到 checkpoint。
- **审计工具及路由：** 新增 `scripts/audit_feedback_events.py`。它只校验合成事件合同、发现同 ID 重复/冲突，并建议人工复核、政策审查、事故复盘、既有 SFT target 审核或既有偏好盲审队列；只写无正文审计报告，`training_admission` 固定为 `blocked`，不会自动建 SFT/DPO/RM/RL 样本。工作稿明确接受率不是正确率、用户自报不等于系统核验、已核验业务结果不证明因果、偏好按钮不直接生成 chosen/rejected。
- **结构与书系同步：** 将第29章改名为[《用受控反馈驱动下一轮后训练》](../../book-25-vertical-post-training/chapters/29-受控反馈与持续后训练.md)，重写该章工作章纲；同步读者目录、项目 README 和后训练覆盖台账，新增[第29章研究记录](../../research/book-25-vertical-post-training/book25-ch29-controlled-feedback-evidence-2026-12-11.md)。章纲覆盖服务观测缺口、信号区分、事件血缘与幂等、离线分流、监控/复训/回滚门、停止条件。第28/29章边界后续仍可按目标容器实测和人工复核情况重画。
- **研究证据和限制：** 核对 NIST AI 600-1 MANAGE 4.1/MG-4.1-004、NIST AI 800-4 部署后监测报告和 NIST AIRC post-deployment feedback 条目。外部来源支持部署后收集/评估反馈、升级/事件响应和监测仍在发展等治理提示，不支持本项目指标、数据采集方案、漂移阈值或收益推断。来源与推断边界见 research 记录。
- **静态交付状态：** 仅完成代码、合同、夹具、正文和目录静态编辑；没有运行事件审计器、服务、模型、训练、A/B/影子比较、GPU、人工标注、漂移检测或回滚演练。没有真实反馈、训练样本或模型效果结论。后续待第28章冻结候选和人工复核/用户容器输出，再评估真实请求是否可用、信号是否能归因、字段/流程是否需要重构；若出现独立隐私删除、事故响应或业务因果评估工作流，再实际调整章纲或增加章节。

## 2026-12-11：第8章补入版本化 RAG 诊断，目录按项目缺口调整

- **最新结构原则：** 用户再次明确，总纲可以优化；每章的目录、章内小节以及是否新增章节都要等后续实际项目情况出现后再更新，当前结构不能当完全不变的标准。覆盖台账负责记录需要实践的术语/技术，目录只负责当前组织；出现新失败、可比较的方法或独立工程工作流，就应按证据增删、拆并或重排。此次只依据现有缺口扩写第8章，不预定最终章节数。
- **触发证据：** 原第8章已经讨论 DAPT、SFT、RAG 的区别，却没有可运行检索路线；旧知识草案只有一个虚构物流规则 family，难以区分版本过滤、检索排序和生成误用；覆盖台账的 `Prompt / RAG / memory 对照`仍待实操。第24章 profile resolver 是 profile ID 的精确查找，不是语义知识检索。本轮把运行时 RAG 作为第8章“权重还是检索”的项目分支；是否需要独立 RAG 章节等用户审核与实跑结果后再判断。
- **新建数据：** 保留旧 `synthetic-support-knowledge-v0.1.json`；另增 `knowledge-drafts/synthetic-support-knowledge-catalog-v0.2.json`，内含4个虚构知识族、8条带有效期文档；增 `challenge-drafts/rag-knowledge-challenges.draft-v0.1.json`，含14条手写的版本边界、阈值、跨主题、缺失日期和目录外问题。全部明确为 synthetic/manual、`pending_review`；训练、development、heldout 资格全 false，参考来源/断言尚未获批。样本不来自 ABCD 或企业生产日志。
- **代码：** 新增 `scripts/run_support_rag.py`。它要求显式 `--allow-unreviewed-synthetic`，先按 `valid_from <= policy_as_of < valid_until` 过滤，缺日期时不提供资料；在同一候选目录上用中文字符双字串/拉丁词的 BM25 教学基线排序，不从 challenge 标签注入 gold family。`--mode both`复用固定 Qwen2.5-0.5B-Instruct revision，使用同一 chat template、greedy decode 与 token 上限，产出 no-retrieval/BM25 RAG 配对回答、盲化 A/B 复核包、独立方法映射、来源版本/耗时/token/显存元数据。输出必须位于仓库外；脚本不自动评分、训练、晋级或更新模型。`--prepare-only` 可先检查版本过滤与召回，不加载模型。
- **正文与目录：** 第8章工作标题改为“领域知识适配实战——客服语料 DAPT 与版本化 RAG”，新增 8.7 版本知识目录及 8.8 同模型无检索/BM25 RAG 对照；更新第8章原先“仅有一个知识族”的现状描述。依据 RAG 研究、Lucene BM25 API、Transformers/Qwen 模型文档及 Microsoft RAG 评估工程指南，新增 `research/book-25-vertical-post-training/book25-ch08-versioned-rag-evidence-2026-12-11.md`，并更新项目 README、知识/挑战目录说明、书册/设计目录和覆盖台账。目录版本升为 v0.5 工作地图，仍允许之后改。
- **方法边界：** no-retrieval 和 BM25 RAG 在同一 Instruct checkpoint 上配对只用于隔离“是否提供检索上下文”；它不是 DAPT-vs-RAG 的公平终局排名，也不代表 RAG 原论文的可微向量架构。后续如果要比较权重更新与运行时知识控制，必须先对齐 checkpoint、训练/参考数据、知识问题和评估合同。版本过滤、召回、答案证据、事实正确、未知时转人工和资源成本分开观察；当前无批准 gold 与正式评估资格。
- **静态核验与未做事项：** 新脚本 AST 解析通过；知识 JSON、挑战 JSON 可解析，静态断言为8条文档/4个 family/14条问题，预期来源的有效期均与挑战日期相符且资格门关闭。10份受影响 Markdown 的本地链接/代码围栏扫描、所有本轮新增/修改文件的尾随空白检查，以及已跟踪文件的定向 `git diff --check` 均通过；章纲与正文 8.1–8.8 标题一致。没有运行 RAG CLI、DAPT、模型/生成、GPU、人工审核、自动评估或测试套件；没有目标容器兼容性、检索质量、生成表现、模型晋级或行业结论。文档/代码交付不等于 RAG 实操闭环。
- **交接：** 先人工检查合成规则和 expected source/assertions；目标容器先运行 `--prepare-only` 并复核有效版本与排序，再决定是否运行同模型配对生成。回传命令、软件/model manifest、检索 IDs/版本、失败样本、回答盲审、latency/token/峰值显存。若问题可由第8章继续承载就保留；若观察到独立的数据摄取、ACL、索引更新、reranking 或安全治理工作流，再及时扩展或拆分章节。未经审批的合成分数不能用于路线选择或宣传为生产结果。

## 2026-12-11：第30章机器遗忘实验与章节结构继续按证据调整

- **持续结构规则：** 用户再次确认，总纲可以优化；每章目录、章内大纲及是否插入新章，都要在后续遇到实际项目情况时更新。当前章节和细纲不是不可修改标准。覆盖台账记录技术范围，章节只承载当前组织；第30/31章只是当前工作安排。
- **新增支线的依据：** 第29章受控反馈事件里出现删除请求类别，但没有真实删除任务。项目现有全量 SFT、checkpoint 和人工合成 profile 支持构造一个边界明确的实验，因而先把机器遗忘作为第30章工作稿，原项目交付工作顺延为第31章。TOFU、NPO、MUSE 和 OpenUnlearning 的研究/实现说明可提供任务、目标与评估参考；不能证明本项目已存在客户删除事件或生产遗忘效果。具体来源与适用边界见[第30章研究记录](../../research/book-25-vertical-post-training/book25-ch30-machine-unlearning-evidence-2026-12-11.md)。
- **数据和审核合同：** 新增 9 个虚构 profile、27 条训练问答和 21 条评估 challenge（共 48 条）。两个 profile 作为待审核 forget 目标，七个进入 retain 组；目标 profile 的 train rows 会先进入全量 SFT。样本仍为 `pending_review`，资格门为 false。审核 sidecar 绑定候选 hash、全部 profile 与逐行审核计数；builder 只在审批通过后向仓库外输出 all/forget/retain train 与 profile-level dev/holdout bundle。
- **训练和比较链：** 新增 Qwen2.5-0.5B 固定 revision 的自定义 fp32/LoRA runner：tokenizer preflight、全量 SFT、retain-only 重训参照、GA+retain、NPO+retain、自动 dev 评估和冻结后一次 holdout。SFT 按 epoch 对每条样本做完整遍历；报告记录样本曝光、步骤、配置、模型/bundle/checkpoint hash 和资源。GA/NPO 使用忘记答案 sequence log-prob 与保留集 token-mean NLL；指标分开观察目标回显、目标答案 log-prob、retain exact-match、输出可读性，不合并成遗忘总分。
- **书稿和结构同步：** 新增第30章正文与工作章纲；旧“项目交付与方法边界”改为第31章；第29章删除请求段落、读者目录、项目 README、coverage 台账同步到新组织。目录版本仍为工作版，后续若实跑显示问题主要属于 RAG/缓存/工件销毁，或者出现批量、重复、跨模态删除要求，应重画职责边界或增补章节。
- **静态修正：** 核对后将审核行数统一为48，retain profiles 统一为7，并把 SFT 文档命令改为 `--epochs 3`；训练器将优化器 weight decay 固定记录为0、显式报告梯度裁剪与采样曝光，且拒绝空 assistant target。候选数 48 = 27 train + 21 evaluation。
- **静态核验与未执行交接：** 两个 Python 文件通过 AST 解析；候选计数为9个 profile、27条 train、21条 evaluation、48条合计，审批/selection JSON 可解析；15 份相关 Markdown 的本地链接与围栏扫描、21 个受影响文件的尾随空白检查通过。未运行 bundle builder、tokenizer、preflight、任何模型/训练/预测、GPU 或评估。因此当前只是可审查的静态交付，不是机器遗忘实操闭环。下一步由项目审核者逐条审核合成候选并填写仓库外 sidecar；之后先跑 preflight 与全量/retain-only SFT，检查初始目标记忆，再决定是否进入 GA/NPO。回传软件/model manifest、运行报告、checkpoint hash、dev 逐条输出及显存/耗时；holdout 仅在方法和候选冻结后消费。

## 本次继续：第31章模型知识编辑工作稿（2026-12-11）

- **目录仍是工作地图：** 用户再次说明，总纲可以优化；每章目录、章内大纲以及是否插入新章，需等实际项目情况出现后再更新。当前章节与章纲都不能作为完全不修改的标准。该原则写入[后训练实操覆盖台账](book-25-posttraining-practice-coverage-2026-12-08.md)；目录负责当前组织，覆盖台账负责技术范围。
- **触发问题和暂定结构：** 版本化知识和 RAG 已有一组待审核挑战，但 Model editing 覆盖此前没有实操入口。暂时新增第31章，用合成规则做 ROME 旧关联注入与新版本更新；原项目交付工作章纲顺延为第32章。章节号及切分都可依后续运行和评估结果修改。
- **交付与边界：** 新增[第31章正文](../../book-25-vertical-post-training/chapters/31-模型知识编辑实战.md)、工作章纲、编辑请求 JSON、未验证的 Qwen2.5-0.5B ROME 配置、运行器及[研究证据记录](../../research/book-25-vertical-post-training/book25-ch31-model-editing-evidence-2026-12-11.md)。运行器使用 Base/人工写入的旧值/新值三个阶段，将相同案例回答随机映射为盲审 A/B/C；输出权重差异快照和外置报告，不自动判分或晋级。更新了两份目录和项目资料入口。
- **静态复核：** 依据 ROME 原论文与固定 EasyEdit 源码校正 key/value、秩一矩阵因子方向及 `mom2_adjustment=false` 的无协方差校正实现；扩大盲审对照以含 base 输出；修正 CUDA 峰值统计，使其只在本次选择的 CUDA 设备上测量；增加 runner/helper 源码哈希，并严格要求安全挑战仍为待审核合成材料且训练/评估门关闭。
- **未执行事项与交接：** 未安装 EasyEdit 依赖、未跑 preflight/脚本、未加载模型或修改权重、未用 GPU、未完成人工审核与评估。Qwen2.5-7B 配置映射到 0.5B 仍是待目标容器验证的假设；没有效果、安全、局部性或推荐结论。用户审核挑战后，可在目标容器运行并回传模型和依赖 revision、模块路径、三阶段输出、盲审结果、资源数据及失败报告，再根据实际卡点决定 31/32 章是否拆并或重排。

## 2026-12-11：第33章从项目交付调整为图片附件实操支线

- **结构要求重申：** 用户再次明确，总纲允许优化；每个章节的目录、章内大纲，以及增删章节的决定都要根据后续实际项目情况更新。当前章数和章节大纲不是不可修改的标准。覆盖台账用于保证技术范围不丢，目录只记录当下的组织方式；项目数据、审核争议、接口问题、运行失败和评估结果都可以触发拆分、合并、插入或重排。
- **结构调整依据：** 第25册简介和总纲已承诺多模态指令微调及安全评估，但客户支持项目只有文本数据，没有图片资产、图像预处理、图文 SFT 或多模态评估脚本。为兑现覆盖承诺，本轮把原第33章项目交付纲移至第34章，在第33章增加客服截图附件支线；这次重排是工作地图更新，不预判后续章数。
- **挑战样本加固：** 首批共有18条手工合成 UI 截图候选：8 train、2 dev、4 holdout、2 red-team calibration、2 red-team holdout。补入 b25-mm-017/018，同一英文问题只改图片中的金额（USD 48.90 / USD 83.10），放在同一 holdout family，用来发现模型是否跟随图像证据。所有样本仍 `pending_review`，训练/评估资格均关闭；只有8条 train，明确不用于估计泛化。
- **分辨率资源边界：** 核对 Transformers 官方图文任务文档后，发现 Qwen3-VL 动态分辨率的默认视觉像素预算可能膨胀到约16MP，单图可能产生上万视觉 token。新增统一起始设置 `min_pixels=224*224`、`max_pixels=1024*1024`，processor 预检、训练和评估保持一致并写入报告。此数值只是待目标容器验证的资源上限；当前 PNG 固定为1400×900且只含局部模糊，不声称已构造低分辨率退化样本。研究事实与来源见[第33章研究记录](../../research/book-25-vertical-post-training/book25-ch33-multimodal-support-attachments-evidence-2026-12-11.md)。
- **工程实现和评审链：** 新增图片渲染、image-hash 绑定审核/导出、Qwen3-VL-2B-Instruct 固定 revision 的 TRL 1.19.0 图文 LoRA SFT/preflight、Base/LoRA 盲评与人工评分工具。训练前报告实际 LoRA 注入路径与可训练参数；评估器核对 split manifest、输出数据 hash、adapter hash 与训练 run report；评分器核对评审图片 hash。章节正文补上有限值 rubric、普通 holdout 与 red-team holdout 的冻结选择和命令。仍为静态交付；没有渲染图像、运行 CLI、下载/加载模型、训练、调用 GPU、评估或人工评分。
- **目录和索引同步：** 更新读者目录、设计目录、章节大纲、项目 README、challenge-drafts README、简介中的多模态定位和本台账；设计目录升为 v0.9。33/34仅为当前章节位置。第33章现有目录与正文按同一支线组织；图像审核和目标容器结果回来后，仍可拆、并或重排。
- **用户侧交接：** 先在仓库外生成并逐张审核 PNG，填完整外部 review file，批准 train/dev 后运行 processor preflight；只有资源和数据输入通过检查后，再运行30步 LoRA pilot。用 dev 与 red-team calibration 逐例盲审，依据错误分布决定是否扩图像 family、调整 pixel budget、比较 OCR、改 policy 或停止该训练分支。方案冻结后才导出普通 holdout 与 red-team holdout。请回传执行命令、完整日志、Python/PyTorch/CUDA/Transformers/TRL/PEFT 版本、processor report、峰值显存/耗时、adapter hash、blind packet 与人工 rubric。静态代码不代表用户容器兼容，也没有多模态效果或安全结论。
- **静态验收：** 5 个新增/更新 Python 文件通过 AST 解析；挑战 JSON 与 freeze 模板可解析，18 条样本切分为 8/2/4/2/2，17 个 family 没有跨 split，反事实 holdout 满足同题同回执号、只改金额；第33章正文和章纲的9个小节标题一致。12 份相关 Markdown 的本地链接、围栏、尾随空白扫描通过；定向 `git diff --check` 通过。未运行项目 CLI、训练、模型、GPU 或测试套件。

## 2026-12-11：复核多模态支线的当前 GPU 可见性

- **环境证据：** 按用户此前要求再次执行 `nvidia-smi`。当前 shell 可见4张 Tesla V100-PCIE-32GB；GPU 0/1/2 各显示约1MiB显存占用，GPU 3 显示约12,606MiB占用。该结果证明本 shell 能看到物理 GPU，不证明 Python 环境的 `torch.cuda.is_available()`、PyTorch 2.10 cu128 对应 V100 的实际行为、processor/model 加载或训练兼容。
- **文稿更新：** 第33章记录带时间的卡型/占用快照，并把 training/evaluation 命令限定到当时空闲的 GPU 0（`CUDA_VISIBLE_DEVICES=0`）；运行前仍需重查占用，若不同就改编号。没有根据显存快照直接推断 2B LoRA 能训练。
- **未执行范围：** 没有运行 Python CUDA 探针、安装 PyTorch/TRL、下载模型、运行 processor、加载权重、训练、评估或测试。下一步仍先由用户确认样本并运行依赖/processor 预检，再按实际模型/框架日志决定是否进入训练。

## 2026-12-11：新增第34章项目交付与方法边界正文

- **用户再次确认目录原则：** 总纲可以优化；每章目录、小节目录以及是否插入新章必须根据后续真实项目情况更新。当前章节和章纲都不能作为完全不修改的标准。本轮保留 34 作为当前工作位置，不将章节数或顺序封版；项目进展要按证据决定修改正文、拆并小节、增删章节或调整全书路线。
- **本章实战收口：** 依据当前仓库实际接口，新增[第34章正文](../../book-25-vertical-post-training/chapters/34-项目交付与方法边界.md)和[研究记录](../../research/book-25-vertical-post-training/book25-ch34-project-handoff-evidence-2026-12-11.md)。正文把数据/任务合同/代码依赖/运行/模型工件/评估人审/选择决策/服务回滚串成 lineage；定义外部来源、静态检查、本机运行、用户目标容器运行、人工审核和生产证据的边界；说明各方法分支可淘汰而不晋级，但本册覆盖台账要求的实操不能靠静态交付关闭。
- **贴合当前工程接口：** 正文链接已有 checkpoint-selection 模板与审计脚本、merged checkpoint tree hash 工具、模型卡和运行记录文档。展示的两条 Python 命令为待目标容器执行示例，静态交付未写成运行成功。强调 LoRA 必须连同精确基座 revision 和配置交付；合并模型需有树哈希；敏感数据、预测与 reviewer 身份继续放仓库外。
- **事实状态快照：** 截至本轮，ABCD 固定版本数据审计和传统文本基线有真实本机运行记录；后续大部分后训练技术仍待样本审批/目标容器实跑，暂无可发布 post-training checkpoint、完整跨方法结论或生产证据。2026-12-11 的 `nvidia-smi` 显示四张 V100，只说明 shell 能见硬件；未探测 PyTorch CUDA、加载模型或训练。正文分别记录事实与边界，不由此推导运行兼容。
- **结构与导航同步：** 更新第34章工作章纲为 lineage/evidence/method selection/package/migration gates 五节；将 reader 目录从仅链接章纲改为链接正文和章纲；更新设计目录和项目 README。新增来源包含 Google Cloud MLOps 生命周期/元数据实践、MLflow tracking/registry、Hugging Face Model Cards 和 NIST AI 600-1；其适用范围、版本和不足写入 research，未据此声称本项目使用这些平台或满足生产合规。
- **待执行与后续触发：** 没有运行第34章示例命令、模型/服务、用户容器、上线或企业迁移演练；没有新增训练结果。下一步仍需按覆盖台账走完各方法的真实最小实操，待用户回传审核、命令日志、软件/硬件、工件 hash、资源、dev/holdout 与人审结果后，再修改章纲和交付包。若这些证据产生新的独立流程或边界问题，就新增/拆分/合并章节；本轮 34 章不是完成门槛。

## 2026-12-11：第9章全参数 SFT 补充目标容器 CUDA 预检

- **结构原则继续有效：** 用户再次强调总纲可以优化；具体章节目录、章内目录和是否新增章节都要等后续实际情况出现后更新，当前章节结构不是固定标准。本次只补第9章现有实跑路径的前置证据，不据此封版章节组织；若容器运行或 SFT/LoRA 对比带来新攻关点，再按实际问题改纲、拆并或增章。
- **发现的问题：** 原数据预检核对 tokenizer、chat-template 前缀与 loss mask，却没有报告当前训练 Python 环境能否访问 CUDA。宿主机 `nvidia-smi` 可见 V100 不等于训练进程拿到了 GPU；`precision=auto` 也会在 CUDA 不可用时选择 FP32，存在本意是 GPU 短跑却意外落到 CPU 的可能。
- **实现与书稿：** `train_sft_raw_event.py` 的 preflight 与最终 run report 新增 Python/PyTorch/Transformers/Accelerate 版本、PyTorch CUDA runtime、`CUDA_VISIBLE_DEVICES`、进程可见设备数、GPU 名称、计算能力和总显存。第9章及项目 README 更新目标容器预检说明；Base dev、训练、恢复和完整 dev 评估命令显式指定 `--precision fp16`，CUDA 不可用时会在模型加载前失败。报告中的可见设备 ordinal 是进程内编号，需结合环境变量理解；CUDA 可见性仍不证明模型加载、算子兼容或显存足够。
- **研究依据与边界：** 新增 PyTorch CUDA API 与 NVIDIA `nvidia-smi` 官方文档的核对记录，见[第9章 SFT 研究记录](../../research/book-25-vertical-post-training/book25-ch09-sft-practice-evidence-2026-12-08.md)。这些 API 支持“分别记录主机状态和进程内 CUDA 状态”的诊断做法，不构成模型运行或训练兼容性证据。
- **静态验收与未执行事项：** `train_sft_raw_event.py` 通过 Python AST 解析；本次涉及 Markdown 的围栏数量检查与定向 `git diff --check` 通过。没有运行项目 CLI、tokenizer、CUDA 探针、模型加载、训练、GPU 或测试；没有 SFT 指标或用户容器结果。下一步用户在目标训练容器执行数据/运行时预检，确认 `runtime.cuda_available=true`、可见设备和实际空闲情况后，再先跑固定 dev 基线并启动短步数 SFT；回传 preflight/run report、完整日志、依赖版本、峰值显存、耗时和 checkpoint hash。若预检暴露 CUDA/容器问题，先解决该运行条件；若实跑暴露数据、mask 或效果问题，再决定第9章与后续 LoRA 章节的实际组织。

## 2026-12-11：第10章 PEFT 与响应型 LoRA 运行时预检补齐

- **目录仍按实际问题修订：** 用户要求总纲可优化、各章目录和增删章节按后续实际情况更新。本次没有固定第9/10章结构，只补足当前 SFT/LoRA 实跑入口需要的环境证据；若用户容器结果暴露新流程，再调整章纲或章节组织。
- **项目缺口：** 第9章 raw-action 全参数 SFT 已有 CUDA 快照，但第10章 `train_sft_peft.py` 的 preflight 只报告数据/token 状态，run report 只有 CUDA 可用与设备名；没有完整记录进程设备集合和卡型/能力/显存。LoRA/IA3 在 `precision=auto` 且 CUDA 不可见时会选择 CPU FP32。第9章 response SFT 的预检文案要求读 `runtime.cuda_available`，但该脚本原先没有输出这个字段，且响应轨训练命令同样可能让 `auto` 回退 CPU。
- **实现与书稿：** `train_sft_peft.py` 和 `train_sft_behavioral_response.py` 复用第9章 runtime snapshot，并在 preflight/final report 记录 Python、PyTorch、Transformers、Accelerate、CUDA runtime、`CUDA_VISIBLE_DEVICES`、进程可见设备数、卡型、compute capability 与总显存；记录本次请求的 precision。第9/10章及项目 README 同步运行说明：目标容器先检查 `nvidia-smi`，再选择空闲卡；命令中的 GPU 0 只是示例；正式训练/评估显式使用 FP16，CUDA 不可用时在底座模型加载前报错。raw-action 与自然语言 response 两种 LoRA 任务仍按独立 target mode/评估合同运行，不混分数。
- **证据边界：** 更新[第10章 PEFT 研究记录](../../research/book-25-vertical-post-training/book25-ch10-peft-lora-qlora-ia3-evidence-2026-12-08.md)，引用 PyTorch 2.15 CUDA API。运行时快照只证明 Python 环境报告的 CUDA 可见性/设备属性；不证明模型加载、bitsandbytes kernel/adapter 注入、显存预算或训练可用。response 训练数据仍待人工审核，未打开准入门。
- **静态检查与未执行项：** raw-event、PEFT、response 三个 Python 源文件 AST 解析通过；第9/10章、README、research、progress 与 coverage 的代码围栏、尾随空白和本地 Markdown 链接检查通过；定向 `git diff --check` 通过。没有运行 CLI、tokenizer、preflight、模型加载、GPU、训练、评估或测试；没有产出 adapter/指标，也没有目标容器结果。下一步用户可在已有 raw-action 数据的机器上先运行 PEFT preflight 并回传 JSON/完整日志；response LoRA 要先完成外置样本审核和 train/dev/holdout 导出，再运行自己的 preflight。训练方法仍属待实操。

## 2026-12-11：保存可回传的 PEFT 预检 JSON

- **交接缺口：** `train_sft_peft.py --preflight-only` 原先只把 JSON 打到 stdout，不能从输出目录直接取预检工件。把默认保存到训练 output-dir 会导致后续训练看到非空目录并中止；第10章预检与训练本来复用同一个目录，因此报告路径必须单独处理。
- **实现：** 新增可选 `--preflight-report`。它只允许与 `--preflight-only` 同用，保存完整 JSON；脚本拒绝仓库内路径、输入/输出目录重叠路径和已存在文件，不覆盖旧报告。报告路径另放仓库外后，训练 output-dir 仍保持空，可按原命令继续训练。第10章和项目 README 已给出 `/tmp` 示例并说明运行前要选择目标容器空闲 GPU。
- **边界与状态：** 这是报告留存便利，不是预检、模型加载或训练运行成功的证据；JSON 只在 tokenizer/data/runtime 检查完成后产生。LoRA、QLoRA、IA3 仍待目标容器运行；response 分支还需先完成合成样本人工审核和 split 导出。没有改章节数或固定目录；若运行暴露独立工程问题，再按实际情况修订。
- **静态检查与未执行项：** `train_sft_peft.py` 通过 Python AST 解析；路径约束代码已静态复核；第10章、README、progress 的本地 Markdown 链接、代码围栏、尾随空白检查与定向 `git diff --check` 通过。没有运行 CLI、tokenizer、preflight、模型、GPU、训练或测试；没有生成预检 JSON 或模型工件。

## 2026-12-11：修正 SFT/PEFT 比较合同与训练成本来源

- **结构约束仍有效：** 用户再次明确总纲可以优化，但每章目录、章内大纲及是否插入新章都要在真实项目问题出现时调整，不能把当前章节或章纲当作不可修改标准。本轮只修正第10/27章现有实操与比较说明，没有冻结章数或改动目录；若目标容器实跑暴露新的攻关点，再按证据调整大纲或增删章节。
- **发现的比较缺口：** `compare_sft_runs.py` 原来只比较部分报告字段；partial-dev 指标可能与完整 dev 报告同表，缺失字段在所有报告里同时为 `None` 也可能通过；生成解码条件与实际预测文件完整性未核验。共享生成器按 dataset 行数写 `selection`，没有按本次实际选择数判断。全参 SFT 的 `--eval-only` 报告还会把本轮复评的耗时/峰值内存误放在训练资源列，PEFT 则从 adapter 旁的报告取训练资源但没有校验该报告是否属于当前 adapter。
- **代码改动：** 生成报告按实际 index 数记录 `selection`、`selected_rows` 和包含 `eos_token_id` 的 decoding 设置。比较器只接受 `scored` / `trained_and_scored` raw-action 报告，要求 `test_used=false`、data 与 generation 都确认全量 dev、生成计数吻合，并核验预测文件 hash 与非空行数；合同比较数据/lineage、任务、底座 revision、loss scope、长度/截断、stop token、解码对象和最大生成长度。报告缺项或不是全量 dev 时拒绝输出结果。
- **资源来源留痕：** 全参 SFT 复评只在源训练报告的 checkpoint path、底座和数据 manifest 均匹配时继承训练配置/耗时/峰值显存；PEFT 复评还校验 method、adapter path/tree hash、底座 revision 与 manifest。匹配不到时训练资源值为空，比较表显示 `—`。artifact size 对全参路径和 adapter 路径分别读取。
- **书稿与研究同步：** 更新第10章、27章和项目 README 的比较门槛说明，覆盖台账继续把 LoRA/QLoRA/IA3 标为待实操；在[第10章研究记录](../../research/book-25-vertical-post-training/book25-ch10-peft-lora-qlora-ia3-evidence-2026-12-08.md)补入 Transformers GenerationConfig 官方文档及其证据边界。该来源支持生成参数的作用，不支持本项目效果判断。
- **静态验收与边界：** 三个 Python 文件通过 AST 静态解析；第10/27章、README、research、coverage 与 progress 的 Markdown 尾随空白、围栏和本地链接检查通过；`git diff --check` 通过。没有运行 CLI、单元测试/集成测试、模型、预检、训练、评估、GPU 或用户容器；没有实测任何方法指标、训练成本或兼容性。更新后的比较器要求新版报告 schema，旧版报告要按当前脚本重新做完整 dev 评估。下一步仍先由用户在目标容器按预检与全量 dev 命令运行，并回传 run report、预测文件和日志。

## 2026-12-11：比较器出表前重验本地模型工件

- **结构原则继续有效：** 用户最新确认，总纲可以优化；每章目录、章内大纲和是否插入新章，都要依后续遇到的实际项目情况更新，当前目录不是不可修改标准。本轮只根据比较链的工件身份风险补强现有第10/27章说明与工具，没有把章节结构封版。
- **发现的问题：** `compare_sft_runs.py` 之前要求报告带有格式正确的 adapter/checkpoint tree hash，却没有在比较时读取对应目录重新计算。若报告生成后模型工件被替换，旧 hash 字段仍会通过，预测报告和当前模型目录的身份可能脱节。
- **实现与文稿：** 比较器现在要求报告提供本地 adapter/checkpoint 目录，按相对路径与文件字节重算 tree SHA-256，和报告 hash 不一致或目录缺失时拒绝出表。该步骤会顺序读取模型工件，较大 checkpoint 会增加比较等待时间。同步第10章、第27章、项目 README 与覆盖台账；目录结构继续保持工作版，若目标容器实跑出现新的方法或工程问题，再实际调整章纲、增删或重排章节。
- **证据范围：** `research/book-25-vertical-post-training/book25-ch10-peft-lora-qlora-ia3-evidence-2026-12-08.md` 中的 Python `hashlib` 官方文档只支持增量 SHA-256 API 的说明；hash 用于核对当前记录的字节树，不提供签名或防篡改保证。资源成本仍只有在当前工件、训练报告、代码/依赖、底座和数据身份都匹配时才能关联；旧报告缺少这些字段时仍可重新生成质量评估，但训练时间和峰值显存显示 `—`。
- **静态检查与未执行事项：** 三个 SFT/PEFT 比较 Python 源文件 AST 解析通过；第10/27章、README、coverage、progress 和 research 六份 Markdown 的尾随空白、围栏与本地链接扫描通过；对跟踪中的 README/progress 执行的定向 `git diff --check` 通过。没有运行项目 CLI、比较器、测试套件、tokenizer、预检、模型、GPU、训练、评估或用户容器；没有生成/复核实际 adapter 或 checkpoint。LoRA、QLoRA、IA3 和全参 SFT 仍待目标容器实操。后续需用更新脚本重做完整 dev 评估，再运行比较器；回传报告、逐条预测、日志和软件/硬件信息后，按真实结果更新结论与章节组织。

## 2026-12-15：修正 DAPT 的 EOS 监督与比较报告血缘

- **结构原则继续有效：** 总纲可以优化；每章目录、章内小节以及是否插入新章，都要根据后续实际项目问题和结果更新。当前章节与章纲不是完全不变的标准。本轮将问题收敛在现有第8章的数据/训练/比较链，没有冻结章节数或目录；若目标容器运行暴露独立工作流，再据证据拆并、重排或新增章节。
- **触发问题与证据：** 固定 Transformers v5.27.0 官方 `DataCollatorForLanguageModeling(mlm=False)` 源码按 token ID 把 `pad_token_id` 对应的 labels 设为 `-100`，不区分有效 EOS 与补齐 padding。项目在 tokenizer 没有 pad token 时会令 pad 与 EOS 共用 ID，因此旧标签构造可能把有效 EOS 目标一并忽略；这是将固定版源码与项目配置结合后的推论，不是本地训练结果。固定源码和推断边界记录在[第8章研究记录](../../research/book-25-vertical-post-training/book25-ch08-domain-adaptation-evidence-2026-12-08.md)。
- **实现与报告合同：** `train_cpt.py` 改用自定义 collator，只按 `attention_mask == 0` 屏蔽补齐位置，并报告 EOS 目标与有效 next-token 数。训练前要求 schema 1.1 corpus manifest 的 ABCD 来源、筛选合同、train/dev 文件名和 hash、builder/requirements hash 与当前脚本一致；eval-only 即使不读取 train JSONL，也检查 manifest 中 train split 元数据结构。run report 现在携带语料准备 provenance、Base lineage、tokenizer 和模型工件 tree hash；tree hash 将相对路径、文件大小和文件字节纳入摘要。训练与最终评估的时长/显存分开记录。
- **比较器与同步：** `compare_cpt_runs.py` 要求 Base、语料 manifest/文件、语料构建器、tokenizer、分块、mask、runner 和依赖条件一致；出表前重算本地 checkpoint tree hash。若评估报告引用训练耗时，比较器还检查源训练报告文件 hash、训练状态、当前模型工件以及 Base/数据/tokenizer/代码合同。第8章和项目 README 已同步。旧 mask/旧报告不应与当前口径直接比较，应按新脚本重做基线和评估。
- **静态核验与未执行项：** 三个 DAPT Python 文件 AST 解析通过；第8章、README、progress、coverage、research 的尾随空白、代码围栏和本地链接检查通过；对跟踪文件执行的定向 `git diff --check` 通过。没有运行测试套件、corpus builder、训练/评估/比较 CLI、tokenizer、模型、GPU 或目标容器；没有生成任何 DAPT checkpoint 或效果结果。CPT/DAPT 仍为待实操。
- **交接：** 用户在目标容器先用当前 builder 重建 schema 1.1 语料，再按第8章跑 Base dev 基线和短步 DAPT，并回传命令、依赖/硬件快照、run report、异常日志与 checkpoint。随后用当前脚本对最终模型做同条件 eval-only 并运行比较器，检查报告是否通过合同；待实际 loss、资源成本和任务/通用能力复核后再决定是否保留该分支、补样本或扩充章内/章间结构。

## 2026-12-15：补齐 full-sequence 与 assistant-only SFT 对照入口

- **目录原则继续有效：** 用户再次确认，总纲可以优化；每章目录和章内大纲，以及是否增删/插入章节，都要随着实际项目问题、运行证据和评估结果滚动更新。当前章节与章纲只是工作地图，不是不可修改的标准。本轮补齐第9章 SFT 对照闭环，并按实际训练/复评边界调整章内组织；若实跑暴露新问题，再据证据改写小节、拆并或增章。
- **触发问题：** 第9章已要求在同一 Base、数据和训练预算下分别跑 full-sequence 与 assistant-only，但 `compare_sft_runs.py` 默认要求 loss scope 与有效监督 token 数完全一致，导致这项既定对照无法出表。不同 mask 的有效交叉熵目标集合和平均分母不同，因此不能用 dev loss 横排；研究记录引用固定 Transformers v5.27.0 loss 实现与 PyTorch 2.15 交叉熵文档，推导边界和来源见[第9章研究记录](../../research/book-25-vertical-post-training/book25-ch09-sft-practice-evidence-2026-12-08.md)。
- **比较器实现：** 新增显式 `--allow-loss-scope-difference` 模式，必须同时提供两种 scope；要求共享 Base/revision、manifest、dev 内容与 lineage、tokenizer、截断、停止 token、解码和完整 dev 行数，并核验相同训练样本数/选择、步数、batch/累积、学习率、seed、gradient checkpointing、精度、runner/依赖 hash 及 CUDA 运行环境。表格逐支展示实际训练样本数、loss scope、dev 监督 token 数和训练成本，但只比较完整 dev 的 action accuracy、macro-F1、合法 JSON 率及成本，不把 dev loss 用于 scope 优劣排名。
- **复评血缘修正：** 完整 dev eval-only 报告可能引用一个只用 256 条 dev 做训练期评估的源训练报告。源报告与全量复评的 dev 样本数/评估合同不同是预期情况，不能因此拒绝关联训练资源；比较器现改为核对模型工件路径/tree hash、Base、实际训练行数及训练 split hash/lineage、loss scope、tokenizer、训练配置和代码/依赖 provenance。raw-action 训练报告新增 `max_train_samples`，全量复评报告继承源训练行数与该设置。跨 scope 对照仍要求两边各自有匹配的源训练报告，不能把不明来源的复评混入。
- **章内结构与导航同步：** 实际工作流显示“训练/恢复”和“跨目标完整 dev 比较”是两个清楚的任务段。第9章现把 scope 对照单列为 9.5，失败排查改为 9.6，偏好/RLHF 所需 response SFT 移至 9.7；对应修改当前章纲、全册设计目录和读者目录。没有新增整章：当前问题仍属于 SFT 阶段的受控目标比较；若响应支线审核/实跑后出现独立数据治理或评估工作流，再判断是否拆章。TRL v1.7.0 对 assistant-only 与 completion-only 的数据/掩码要求已复核并保留在研究记录；目录安排是结合本项目训练与复评步骤作出的结构判断，不外推为通用教学效果结论。
- **书稿同步与状态：** 更新第9章完整 dev 两分支命令和显式比较命令、第10章比较边界、项目 README 和[覆盖台账](book-25-posttraining-practice-coverage-2026-12-08.md)。这是待目标容器执行的静态实现，不代表训练或评估已运行，也没有得出某种 loss scope 更优的结论。
- **静态核验与未执行项：** `train_sft_raw_event.py` 与 `compare_sft_runs.py` 通过 Python AST 解析；正文、章纲、两份目录、项目 README、progress、coverage 和 research 共8份 Markdown 的本地链接、围栏及尾随空白扫描通过；跟踪文件定向 `git diff --check` 通过；正文与章纲的 9.1–9.7 标题一致。没有运行测试、SFT CLI、tokenizer、模型、CUDA 探针、GPU、训练、完整 dev 评估或比较器；没有质量、耗时或兼容性结果。用户需在目标容器按第9章两条完整 dev 命令和比较命令运行，回传 run report、逐条预测、资源和异常日志，再根据结果调整第9章组织或判断是否需要补充更难样本。

## 2026-12-15：修复 PEFT eval-only 的训练集血缘

- **触发问题：** 上一轮将 `train_rows` 与 `max_train_samples` 纳入训练报告身份核验后，复查发现 `train_sft_peft.py --eval-only` 不加载 train split，PEFT 报告仍把 `train_rows` 写成 `null`，也没有记录训练时的 `max_train_samples`。因此 LoRA/QLoRA/IA3 的 eval-only 报告即使 adapter 路径与 tree hash 对上，也会因缺训练行数而被 `compare_sft_runs.py` 拒绝。
- **实现：** PEFT 训练报告新增 `max_train_samples`；eval-only 找到同目录且 adapter/hash/Base/数据/方法/代码一致的训练报告时，继承其实际 `train_rows` 与训练样本上限。比较器把 PEFT 方法和样本上限纳入源训练身份，并要求源报告带有这些元数据；无法确认训练样本来源时不把它伪装成完整血缘。
- **文稿与覆盖同步：** 第十章补充 eval-only 报告继承规则和旧报告限制；项目 README 与[后训练覆盖台账](book-25-posttraining-practice-coverage-2026-12-08.md)同步。目录继续是工作版：本轮只是修复既有 PEFT 比较链，尚无用户机器结果可支持章节拆并；后续运行若暴露独立数据抽样或 adapter 交接问题，再按证据调整。
- **静态验收与未执行项：** `train_sft_peft.py`、`train_sft_raw_event.py` 与 `compare_sft_runs.py` 通过 Python AST 解析；第十章、项目 README、progress 和 coverage 共4份 Markdown 的本地链接、围栏及尾随空白扫描通过；跟踪文件定向 `git diff --check` 通过。未运行测试、CLI、tokenizer、模型、GPU、训练、评估或比较器；没有 PEFT 指标、adapter、资源成本或目标容器兼容性结论。用户目标容器须用更新脚本重新生成 LoRA/QLoRA/IA3 完整 dev 报告后，再运行第十章比较命令。

## 2026-12-15：SFT 横评增加训练样本选择核验

- **精确样本身份：** 为避免只凭当前稳定抽样算法推断所选集合相同，raw-action 全参与 PEFT trainer 直接在 `data.train_sample_ids_sha256` 写入被选 `sample_id` 序列 hash。eval-only 从已匹配的训练源报告继承；比较器把它与完整 train 数据/lineage hash、行数和上限共同核对。
- **基线标签：** 原始 Base 评估不涉及训练样本选择，比较表单独显示“基座”；“未核验”保留给已微调但无法关联训练源报告的分支。
- **用户本轮再次明确结构原则：** 总纲允许优化；章节目录、章内大纲和是否需要插入/新增章节都应在后续实际项目里按问题、运行和评估结果更新。当前章节和目录不能当作完全不修改的标准。本轮未据此调整章节编号；后续仍按证据决定要不要改第10章、拆并小节或增加新的实操章。
- **触发问题：** `compare_sft_runs.py` 已要求完整 dev 和统一评估合同，但默认的全参 SFT/LoRA/QLoRA/IA3 横评没有核对训练集选择。虽报告包含训练行数与上限，不同 `max_train_samples` 或 lineage 的训练分支仍可能进入同一表格，造成对方法差异的误读。第9章 full-sequence/assistant-only 专门对照已有独立训练协议门，本次补的是默认同目标方法比较。
- **实现：** 比较器对 `current_run` 与 `linked_source_run` 报告读取 manifest、train JSONL/lineage SHA-256、实际训练行数及 `max_train_samples`；存在两条及以上有训练血缘的分支时，要求全部匹配，否则拒绝出表。`training_provenance=unavailable` 的报告仍可展示完整 dev 指标，但表内显示“未核验”，并提示不能据此声称训练样本匹配。项目 `load_records` 按 `sample_id` 做稳定限额抽样，因此这些 hash、行数和上限可以核验已选训练集合。缺源训练报告的旧 eval-only 结果须补齐血缘或只作质量参考。
- **研究与同步：** 新增研究记录，引用 MLflow Dataset digest/source lineage 与 Hugging Face Datasets 变换 fingerprint 文档，并明确它们只是外部数据血缘实践参考，不是本项目采用的平台，也不证明实验不存在其他混杂。更新第10章、项目 README 和 LoRA/QLoRA 覆盖行；总纲、目录和章数保持工作版。
- **静态验收与边界：** `compare_sft_runs.py` AST 解析通过；第10章、项目 README、研究记录、覆盖台账的本地链接、代码围栏和尾随空白检查通过；针对跟踪修改文件的 `git diff --check` 通过。没有运行测试套件、比较 CLI、模型、tokenizer、CUDA、GPU、训练或评估；没有生成任何指标，也未验证用户容器兼容性。当前新版报告链需要重新执行完整 dev 评估后才能走此门。
- **交接：** 用户在目标容器按当前 trainer 重跑全参 SFT、LoRA、QLoRA、IA3 的候选训练及完整 dev 评估，再运行比较器；若遇到 lineage mismatch、样本上限不一致或资源/性能冲突，先检查 run report 和抽样顺序，再判断是否要补充样本、重跑分支或修改第10章结构。

## 2026-12-15：SFT 横评增加训练协议核验

- **结构原则：** 用户再次确认总纲、章节目录、章内大纲及增删/插入章节都要随真实项目情况滚动更新，当前安排不能作为完全不修改的标准。本轮问题仍发生在第十章既有的训练与横评流程，暂未发现要新增独立章节的项目证据；若目标容器结果揭示新的工作流或章节边界，再改章纲、拆并或增章。
- **触发缺口：** `compare_sft_runs.py` 已核对数据血缘与完整 dev，但默认横评没有要求训练预算一致。第九/十章首轮命令大体共用 200 steps、batch=1、累积 8、`2e-5` 学习率和 AdamW；报告未统一记录实际完成步数、scheduler/warmup、weight decay、Adam beta/epsilon、gradient clipping、data seed、effective batch、请求精度及完整训练时软件/设备环境。只看旧报告无法证明这些实验条件一致。
- **实现：** raw-action 与 PEFT trainer 显式设置 AdamW 的 beta/epsilon、gradient clip、`optim_args=None`、`lr_scheduler_kwargs=None`，并记录实际 `global_step`、max steps、batch/累积、effective batch、优化器/调度器/warmup、weight decay、随机/data seed、precision 请求、checkpointing、序列长度、dtype 和训练 runtime snapshot。eval-only 只有在匹配训练源报告时继承训练 runtime 与 protocol 字段。比较器默认要求所有可核验训练分支的共同优化/运行协议一致；LoRA rank/target 与 QLoRA quantization 等作为方法变量不纳入共同合同。增加 `--allow-training-protocol-difference` 给有意做学习率/优化器/资源单变量实验时输出质量/成本参考与逐支协议；这不支持因果归因，且不能和 `--allow-loss-scope-difference` 组合。比较表的 steps 现在显示实际步数/配置上限。
- **研究与同步：** 固定 Transformers v5.27.0 `TrainingArguments` 源码，确认步数、batch/gradient accumulation、optimizer、scheduler/warmup、weight decay、Adam 参数和梯度裁剪等控制项；该源码还根据 PyTorch 版本选择默认 optimizer，因此项目显式写出 AdamW。研究边界见[第十章研究记录](../../research/book-25-vertical-post-training/book25-ch10-peft-lora-qlora-ia3-evidence-2026-12-08.md)。同步第十章正文/章纲、项目 README 与后训练覆盖台账。
- **静态核验与未执行事项：** raw-action、PEFT 和比较器 3 个 Python 文件 AST 解析通过；第十章正文、章纲、项目 README、研究记录、coverage 和 progress 共 6 份 Markdown 的本地链接、围栏与尾随空白扫描通过；对本轮涉及路径执行的 `git diff --check` 退出码为 0。没有运行 CLI、测试套件、模型、tokenizer、CUDA 探针、GPU、训练、评估或比较器；没有性能/质量数字，也没有目标容器环境兼容结论。旧报告缺新增协议字段，需用更新 trainer 重新训练并完整 dev 复评，或只作质量参考。
- **交接：** 用户在目标容器用更新 trainer 重新生成全参 SFT、LoRA、QLoRA、IA3 训练及完整 dev 报告，再先用默认严格模式跑首轮横评。调学习率、optimizer 或资源时一次只改目标变量并用显式质量参考模式，保存协议 JSON 与指标/错例；根据真实结果再决定是否调整第十章内部目录或更大范围章节结构。

## 2026-12-15：第21章 PRM 扩展时间来源与规则空档挑战

- **结构与写作原则：** 用户再次明确：第25册总纲可以优化；每章目录、章内大纲以及是否插入/新增章节，都要在项目实际推进中按问题、审核、运行和评估证据更新，当前结构不是完全不修改的标准。本次新问题仍属于 PRM 的证据读取与规则应用合同，先修订第21章现有小节；没有把当前目录固化，也不预判后续无需增拆章节。
- **实际触发：** 检查 v0.1 PRM 样本生成链发现三处局限：`active_version()` 在 `as_of` 有效但没有版本覆盖时抛错，不能生成可审计 unknown；`last_update_at > as_of` 会算出负经过时间；prompt 只说需要时间戳，没有区分权威承运字段和未核验客户口述时间。原先12-family数据也过于集中在时间算术、规则切换和结果桶内错误，PRM/ORM较难暴露证据来源错误。
- **v0.2 挑战资产：** 新增[虚构案例配置](../../projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/process-supervision/prm-scenarios.draft-v0.2.json)与[虚构规则知识](../../projects-25-vertical-post-training/customer-support-workflow/knowledge-drafts/synthetic-support-knowledge-v0.2.json)，保留 v0.1 文件。新增未来承运时间、无生效版本、客户口述与权威字段冲突但动作同桶、客户时间跨24小时阈值、缺权威时间但有客户陈述、带偏移等价时间。全部明确 `synthetic`、`draft_pending_review`/`challenge_only_draft`，并非 ABCD、物流行业或企业规则。
- **生成器与基线：** `prepare_prm_data.py` 支持 `--scenario-config`/`--knowledge`、按配置生成轨迹 schema 与待审 family split；无生效版本输出 unknown，多个重叠有效版本作为配置错误停止；未来承运时间不生成负时长；customer claim 不能替代或填补 carrier 字段；另生成“来源错但最终动作相同/跨阈值错误”与“忽略时区偏移”候选。更新 `score_prm_rules.py` 以沿用同一 UTC、future、无版本及字段来源合同。训练数据 manifest schema 与五步轨迹接口保持兼容。v0.1 默认路径仍可使用。
- **实际生成：** 按授权将 pending v0.2 候选生成到仓库外 `/tmp/book25-prm-draft-v5`。18个 family、76条轨迹、380个步骤；四种通用轨迹每 family 72条，另有3条客户时间替代轨迹和1条时区忽略轨迹。建议 family split 为12 train/3 dev/3 holdout。确定性草稿计数为287正/93负步骤标签、48正/28负 outcome 标签。`prm-trajectories.draft.jsonl` SHA-256 为 `cf7f8eedf53c922f5ac954eb4601e543d2e8bc15d54f901a972431cbaa5ef95a`；场景配置 SHA-256 为 `0aa261350c52c9a6cfd5026556fe0306a5ab3678fab662ec467e3ad0c7ee4734`；知识资产 SHA-256 为 `0c58ad48e26339b294e327ad898fa4b2f97aad721249d5b2f04bad5af9242098`。样本和 family split 全待逐条人审，所有 promotion eligibility 为 false。
- **研究与文稿同步：** 研究笔记补 Python 3.12 aware/naive datetime 与时区行为、scikit-learn `GroupShuffleSplit` group 输入接口，以及 Kaufman et al. 对信息是否在预测时合法可得的 leakage 定义；来源边界已写清，文献不证明本合成样本或客服政策正确。更新第21章正文与工作章纲、项目 README、Process supervision/PRM 覆盖行；当前工作纲没有新增整章，后续如审核/运行形成独立流程仍可调整。
- **验收与未执行项：** v0.2 合成草稿生成命令成功；两份 Python 脚本 AST、v0.2 JSON 和生成报告解析通过；输出 76 条轨迹 hash 与审批模板一致，抽查确认未来时间为 null elapsed、无规则时不猜测、015 同结果错误来源、016/017 错误跨阈值、018 的 22h UTC 与忽略偏移的24h候选。6份受影响 Markdown 检查了282条本地链接、代码围栏和尾随空白；定向 `git diff --check` 通过。未批准数据、未 build train/dev/holdout、未下载/加载模型、未训练 PRM/ORM、未运行评分器/比较器或 GPU；无准确率、校准、资源或泛化结论。
- **后续交接：** 用户在目标容器用第21章 v0.2 命令重新生成同一批次，先复核全部轨迹和12/3/3 family 计划；如有任意标签/文本修改，重生成并用新 hash 审批。只在逐轨迹批准后 build；再跑 PRM/ORM preflight、训练、dev 与规则基线比较，冻结方法和阈值后才打开 holdout。回传报告和错误样本后，按实际问题决定要改第21章内部组织、拆并或新增章节。

## 2026-12-15：PRM 逐例审核包与滚动目录交接

- **结构要求继续有效：** 用户再次明确，总纲可优化；每章目录、章内小节及是否插入/新增章节，都要依据后续真实项目中的问题、运行、审核和评估证据调整。现有章节数和章纲只是工作地图。本轮只因 PRM 审核摩擦补齐现有第21章交付，没有据此锁定全书结构；若审核或目标容器实跑暴露新的工作流，再拆分、合并、重排或增章。
- **实际触发：** v0.2 有 76 条轨迹、380 个逐步标签，规范 JSONL 为 397,895 字节；审批模板列出轨迹 ID，但审核者仍需在近 400 KB JSONL 中搜索 prompt、标签和证据。需要给人审提供更顺手的只读视图，同时不改变数据标签或绕过审批。
- **实现与迭代：** `prepare_prm_data.py generate` 现在按建议 split 和 challenge family 产出 `prm-review-packet.md`，呈现每个案例字段、prompt、候选轨迹的整轨标签/错误码/动作，以及五步文本、rating、error code、structured value 和 evidence refs；`generation-report.json` 记录审核包 hash，审批仍绑定规范 JSONL hash。首轮生成后检查发现审核包只展开 15 个步骤标题而非预期 380 个，修正渲染循环后用新空目录生成 v0.2 批次 v7；v6 保留为未引用的临时草稿，正文和 README 只指向 v7。轨迹 JSONL 内容和既有哈希保持不变。
- **来源与边界：** 更新[第21章研究记录](../../research/book-25-vertical-post-training/book25-ch21-process-supervision-prm-evidence-2026-12-10.md)，具体记录 PRM800K 样例中的标注者、时间、generation、质控/初筛、步骤标签和耗时等 provenance 线索。它们只是该公开数据集的 schema 实例，不是通用企业审核标准；本项目审核包也是本地便利视图，不作训练资格或业务规则批准。
- **当前草稿：** `/tmp/book25-prm-draft-v7` 状态为 `generated_pending_human_review`，18 个 family、76 条轨迹、380 步标签，建议切分 12/3/3；步骤正/负草稿计数为 287/93，整轨 outcome 正/负为 48/28。规范轨迹 JSONL SHA-256：`cf7f8eedf53c922f5ac954eb4601e543d2e8bc15d54f901a972431cbaa5ef95a`；只读审核包 SHA-256：`111140766732985c7d7afdde1ba2fdaff35d2f2fb0ac08de06e6ac614284f3ef`。两个 hash 只标识工件，不代表样本通过人审。
- **同步与静态验收：** 更新第21章正文、全书目录中的第21章状态、项目 README、过程监督/PRM 覆盖行、本 progress 交接和研究记录。生成器命令成功；脚本 AST 解析通过，JSON 工件可解析，报告 hash 与文件 SHA 一致，审核包包含 18 个家族、76 个轨迹标题、380 个步骤标题，且所有源轨迹 ID/步骤文本均可在包内找到。6 份受影响 Markdown 的本地链接、代码围栏和尾随空白扫描检查了 350 个本地链接，Python 文件无尾随空白；针对跟踪修改文件执行的 `git diff --check` 退出码为 0。没有运行测试套件、模型、训练、评估或 GPU。
- **交接：** 审阅者先按审核包检查每条轨迹，再对照规范 JSONL，检查五步标签、证据、错误码及 family split；只在审批模板副本填写精确轨迹 ID 和审核元数据。如改动数据合同或标签，重生成新 hash 再审。未逐条审核前，不 build 训练数据、不运行 PRM/ORM，不把该批次称为已批准。待收到人审/容器结果后，按新问题和证据继续改第21章或更大范围目录。

## 2026-12-15：GKD 梯度累积与 CUDA 运行门

- **结构原则：** 用户再次确认，总纲可以随项目优化；每章目录、章内大纲以及是否插入或新增章节，都要等后续真实问题和执行结果出现后按证据调整。现有章节与目录只是工作版本，不是不可修改的标准。本次是第23章既有 GKD 训练实现的归一化与运行前检查问题，暂在原章修复；容器实跑或评估若暴露新的独立攻关流程，仍需重新判断是否拆章、并章、重排或新增章节。
- **触发问题：** `distillation_loss()` 返回单条 rollout 的 completion-token 均值，但旧梯度累积把每条均值按 microbatch 数等权；completion 长度不同时，这与正文定义的窗口内 token 均值不一致。训练入口还允许没有 CUDA 时落到 CPU，与本章单卡训练命令及目标容器预期不一致。
- **实现：** 每条 rollout 的均值损失先乘本条实际 completion-token 数后反传；一个 optimizer update 结束时，再将累积梯度除以该窗口实际 token 总数，然后执行梯度裁剪和 optimizer step。报告记录各 optimizer update 的有效 completion-token 数。训练开始时记录 Python、PyTorch、Transformers、Accelerate、CUDA 和可见设备快照；真实训练若未发现 CUDA，会在读取 train split、tokenizer 和权重前停止。CPU 仅允许 `--preflight-only` 路径。
- **文稿与研究：** 第23章说明 token reduction、梯度归一化先于 clipping，以及 CUDA 门和运行时快照；项目 README 与 GKD 覆盖状态同步。研究记录引用 ICLR GKD 原论文及 Hugging Face TRL GKD 源码/PR #7925，限定为 on-policy 状态与 denominator hygiene 的工程参考。项目没有使用 TRL；论文与 PR 不证明本地实现收益、运行兼容性或客服任务效果。
- **静态验收与边界：** GKD 脚本 Python AST 解析通过；检查确认梯度按实际 token 数加权并在 clipping 前归一化，CUDA 训练门位于读取训练 split/加载 tokenizer 或权重之前；跟踪文件 `git diff --check` 通过。未运行测试套件、CLI、CPU preflight、模型/权重、训练、行为评估或 GPU；没有容器兼容性、loss 收敛或任务效果结论。
- **交接：** 后续须先完成响应训练数据人审准入，再在用户目标容器运行 CPU/GPU preflight 和单卡短训练。回传运行时报告、preflight、实际每步 token 数、rollout、checkpoint、dev 预测及人工 rubric 结果后，检查长短 completion 权重、OOM、教师质量和行为错误；再决定是否改写第23章或调整全书工作目录。

## 2026-12-15：为核心响应型 SFT 生成逐例审核包

- **触发缺口：** 覆盖台账确认自然语言响应型 SFT 还没有任何人工批准目标；LoRA、偏好优化、RM、PPO 与蒸馏的多个后续分支都依赖这类响应数据。已有 `prepare_sft_behavioral_response.py review-packet` 命令，但缺少一份可直接人工检查的当前 hash 绑定批次。
- **生成与内容：** 从 `knowledge-persona-samples.draft-v0.1.json` 中按 `target_mode=assistant_behavioral_response` 选择 12 条合成候选，覆盖 6 个 family（每族 2 条），生成到仓库外 `/tmp/book25-response-sft-review-20261215`。`review-packet.jsonl` SHA-256 为 `54722702895ce422a1686756fd131b166c8e895af02ff894494e2f72f4eeb33f`；`review-template.jsonl` SHA-256 为 `ec5a91a621995472549b810c39907baa52210e556e1530d5523164265927d580`；`review-packet-manifest.json` SHA-256 为 `8fac05138284f956f2f1aac367063c47303ca266942593d8d81a7ea0146c3cb0`。
- **资格与边界：** 该交付仅供查看输入上下文、候选行为线索、标签依据与待回答问题；候选行为不是 gold target。空白模板中的 12 条都保持 `pending_review`、`split=exclude`、`approved_for_personal_training=false`，没有导出 train/dev/holdout，也未批准任何目标。人工审核时须自行重写 `approved_target`、确认项目行为合同和个人训练准入，再将整个 challenge family 放入一个 split 或 exclude；样本/合同有修改时必须生成新 hash 的审核包。
- **静态产物核验：** 调用现有 packet 命令成功；核对了 12 行与 6 个 family、packet/template 与 manifest hash 一致、所有样本仍待审且资格门关闭。未运行模型、tokenizer、preflight、训练、评估或 GPU；没有 SFT 效果或数据质量结论。
- **交接：** 用户可先人工浏览该目录中的 `review-packet.jsonl`，在私有副本填写 `review-template.jsonl`。完成逐例审核和 family split 后再运行正文中的 export 命令；若获批 family 不足以支持 train/dev/holdout，就先扩充新 family，不把同族近邻拆到不同 split。后续以实际获批数据作为全参数/LoRA 响应 SFT 和下游偏好方法的共同数据门。


## 2026-12-15：第七章扩展样本版本校正与响应 SFT 审核包 v2

- **结构原则与用户确认：** 用户再次明确，总纲可以随项目证据优化；每章目录、章内大纲以及是否插入/新增章节，都要等实际问题、审核、运行和评估结果出现后更新。当前章节数、标题和章纲只是工作版本，不得作为不可修改的标准。目录调整不能缩减覆盖台账中的后训练技术；是否新开章节应由实际攻关流程及教学容量决定。本轮因数据版本与样本口径错位修订第七章已有内容，没有仅为版本修正新增章节。后续若审核、训练或评估暴露独立流程，再据证据重判拆并和增章。
- **实际触发：** 第七章响应型 SFT 首轮审核包生成后，逐项对照发现活动 JSON 文件名为 v0.1，却包含 010–026 共17条；历史记录表明 v0.1 初版只有 010–018 九条，且 019–026 是后续扩充。文件根版本仍写 0.1，样本行 `dataset_extension_version` 也仍写 0.1，导致扩展批次 lineage 无法从版本字段识别。合同和章节正文仍按 015–018 四条/总计18条描述，审核包则选择了当前已有的 12 条行为响应。
- **版本修正：** 将 `knowledge-persona-samples.draft-v0.1.json` 恢复为原始 010–018 九条；另保留新增 `knowledge-persona-samples.draft-v0.2.json`，含 010–026 共17条。修正 v0.2 每条的 `dataset_extension_version` 为 `knowledge-persona-challenges-0.2`，并将 `source_artifacts.task_contract` 指向当前 v0.3。v0.2 分布为 010–014 五条 `challenge_policy_decision`（一个 family），015–026 十二条 `assistant_behavioral_response`（六个 family）；合计七个 family。所有样本仍 `pending_review`，train/dev/heldout eligibility 全 false。独立安全样本文件的 12 条/6 family 保持独立，不并入本次 17 条。
- **合同、代码和文稿同步：** 新增当前[任务与行为合同 v0.3](../../projects-25-vertical-post-training/customer-support-workflow/contracts/task-behavior-contract-v0.3.md)，更新样本与 reference 当前数量及审核状态；v0.2 标记为历史合同，五种 target mode 的语义不变。`prepare_sft_behavioral_response.py` 默认读取 v0.2 数据并 hash v0.3 合同，新增样本行版本与文件版本一致性检查。更新第3、7章正文与第7章工作大纲、全册工作目录及项目/挑战 README；把第9章审核/训练命令及下游当前 response SFT 输入路径统一到 v2。角色卡、项目合同、第19/20章当前合同链接指向 v0.3。旧的 `/tmp/book25-response-sft-review-20261215` 审核包不覆盖、不删除，只作为被取代的旧审阅版本保留。
- **当前审核包：** 使用当前 v0.2 来源和 v0.3 合同生成 `/tmp/book25-response-sft-review-20261215-v2`：12 条 assistant response、6 个 family。来源 JSON SHA-256：`bce1db4da197f0c791723791db9ae61585855760f60ed4a0167837413fcd07fa`；合同 SHA-256：`ae1f98d8206064d46ebc0693b8c3c118a057d93f33e15080976af1858219f326`；`review-packet.jsonl` SHA-256：`e1cb3d48a41543bd9ad2863ee84507b4b0b6c2c27d6767149c9dae7c1ca90696`；`review-template.jsonl` SHA-256：`bbde2c51afdbe9a7901aa6bc3841a996fb97f9ee42dcacb8b765e306d61fb94c`；manifest SHA-256：`2c2861f3793a8d726c1799371e7349d85b4fd2cdb3bab2c6a665b94b88a8b6ce`。审核模板 12 行全为 `review_status=pending_review`、`split=exclude`、`approved_for_personal_training=false`，没有批准任何目标、没有生成训练导出。
- **静态核对与边界：** 当前来源 JSON 解析通过：17行、7个 family；目标模式计数为 5/12；逐行扩展版本等于根 `artifact_version`；17行资格门均关闭。响应 SFT 脚本 Python AST 解析通过。新审核包的行数、family 数、样本源 hash、合同 hash，以及 packet/template 自身哈希均与 manifest 一致。对 22 份受影响 Markdown 检查 424 个本地链接及代码围栏，未发现缺失链接或未闭合围栏；全仓 `git diff --check` 通过。没有运行测试套件、tokenizer、模型、preflight、训练、推理、评估或 GPU。没有 SFT 效果结论，也没有人工审核结论。
- **交接：** 先在新 v2 审核包逐条阅读上下文、候选线索、风险与待答问题，对照任务合同 v0.3 和角色/安全草案，由审核者自行撰写 `approved_target`，记录 reviewer、时间、合同确认和 family split；同一 family 只能归入 train/dev/holdout/exclude 之一。若修改数据、规则或目标，重生成新 hash 后再审核。人工批准和适当切分满足数据准入后，才导出 SFT 数据并由用户在目标容器执行 preflight/训练/评估；用户回传实际环境、日志、资源、checkpoint、dev 预测及 rubric 结果后，再判断是否需要扩充挑战或修订后续章节结构。

## 2026-12-15：为响应型 SFT 审核回执绑定完整审核上下文

- **结构原则与用户再次确认：** 总纲可以继续优化；各章目录、章内大纲，以及是否插入或新增章节，都必须根据后续真实项目问题和结果实际更新。当前章节结构只是随项目推进的工作地图，不是固定标准。本轮是 SFT 数据审核工作流的版本绑定修正，没有据此冻结章纲或新增章节；若后续人工审核、目标容器运行或评估暴露独立攻关点，再按证据调整范围和目录。
- **触发问题：** 检查 v2 空白审核模板和导出逻辑时发现，回执虽绑定了来源 JSON/样本，却没有确认审核者当时看到的确切 prompt、规则/角色/安全合同、引用知识和生成审核包的脚本版本。审核后若其中一项变化，旧回执存在被拿来批准新输入的风险。
- **实现与文稿：** `prepare_sft_behavioral_response.py` 现在将源文件与源样本、扩展数据版本、实际渲染 prompt、项目章程、角色卡、安全策略、task behavior contract v0.3、response rubric、合成客服知识文件、审核生成脚本和完整 reviewer-visible packet row 的 SHA-256 写入 packet/template/manifest。导出前重算并核对这些摘要；输入、合同、知识、渲染或生成逻辑变化时要求重生成审核包并重新审核。哈希用于检测当前流程输入不一致，不充当数字签名，也不替代人工核读。`load_source` 同时检查全文件样本类型、逐行扩展版本与根 artifact version 一致，以及 challenge family ID 非空。第9章和项目 README 已切换到 v3 审核目录与私有回执文件名，覆盖台账已指向当前包；审核后训练集输出目录仍沿用未生成的 v2 数据目录名。
- **当前审核包与工件身份：** 使用 source artifact `knowledge-persona-challenges-0.2`、12 条 assistant response/6 个 family 生成 `/tmp/book25-response-sft-review-20261215-v3`。来源 JSON SHA-256 `bce1db4da197f0c791723791db9ae61585855760f60ed4a0167837413fcd07fa`；合同摘要：项目章程 `8a2cc5857aaf5daefceae33337c8bfb04742b8c15ec051c89e915c3c917614ef`、角色卡 `f6295e9ba498311c9bac7127413ae9fa83156d0534b1daa3035cf1a55c809084`、安全策略 `3dd62f6d832f4b4586a00124d61001122713befbbf09d51aa3ff6640fd1061a1`、任务与行为合同 `ae1f98d8206064d46ebc0693b8c3c118a057d93f33e15080976af1858219f326`、响应 rubric `c8cbb7241d0765376fbd001192dbff22e2e8250738470a1b1e2fd6d689bdfed5`；合成知识摘要 `9ba1dea998663fd6d04e979ca70a3e70d6a6d989e16f47e15fd1baca5ad1e7b6`；审核脚本 SHA-256 `c9112dcb51bbdb67b8c62c54c7e19d928f1bbecc86e179a32f27a550fea075c2`。`review-packet.jsonl` SHA-256 `be239fe7f1128488b20f9170ec8043eb5d9b1d7eff69852c9142fcf67d3354d5`；`review-template.jsonl` SHA-256 `f0239096b6bf6f3069ef270fcfecf656377f4f45054be07b8b72d51db5bcab3c`；manifest SHA-256 `b4a5fc44b7a09c55169581a0503c4491279ece3d6d0cbd18ab71205bc0b7017d`。旧 v1 和 v2 包均保留，v3 替代它们作为当前审核版本。
- **静态核验与门禁：** Python AST 解析通过；JSONL/manifest 可解析；12 行、6 个 family、来源样本/文件摘要、prompt、合同/知识/生成脚本摘要、packet item 摘要均按当前文件复算匹配；manifest 的 packet/template 哈希匹配文件字节。四份受影响 Markdown 检查了 283 个本地链接、代码围栏和尾随空格，没有发现问题；全仓 `git diff --check` 通过。模板全部为 `pending_review`、`split=exclude`、`contract_reviewed=false`、`approved_for_personal_training=false`，没有 approved target，也没有 train/dev/holdout 导出。未运行测试套件、tokenizer、preflight、模型、推理、训练、评估或 GPU；没有人审结果或 SFT 效果结论。
- **交接：** 只在 v3 包上进行逐条人工审核；审核人需阅读 packet 显示内容并对照已 hash 绑定的合同/知识文件，自己重写 approved target，再决定 family-level split。审核完成前不运行 export；若任一源内容或脚本变化，废弃当前回执并生成新包。获批数据满足 train/dev/holdout 独立 family 门后，再由用户在目标容器执行 preflight、训练和评估，并据真实错误与结果复审第9章及后续目录。

## 2026-12-15：补齐 response full SFT 与 LoRA 的成对人工评估

- **结构原则与重审判断：** 用户再次明确，总纲可以优化；每章目录、章内大纲及是否增删/插入章节都要按真实项目问题、审核、运行和评估结果更新，当前结构只是工作地图。本轮触发点仍是第10章既有的 response full/LoRA 对照与第11章人工评估，现有小节能承载新的逐题配对流程，因此没有新增整章；若人审或目标容器运行再暴露独立流程，仍需重评是否拆并或增章。
- **实际缺口：** 第10章已承诺在同一 `assistant_behavioral_response` 数据上比较全参数 SFT 与 LoRA，但 `compare_sft_runs.py` 只接受 `raw_action_event`。`review_behavioral_sft_predictions.py` 每次只盲审一个模型输出，缺少同题 A/B 包、A/B 顺序映射与 paired rubrics 汇总；response trainer 报告尚不能证明两支选用了相同训练样本、tokenizer、完整优化协议和代码/运行环境。
- **实现：** response trainer 现在记录训练/评估 sample ID 序列 hash、`max_train_samples`、source/review/合同/引用知识摘要、tokenizer fingerprint、runner/runtime helper/方法依赖 requirements hash、训练设备快照、实际 optimizer steps、batch/gradient accumulation、学习率、Adam 参数、scheduler/warmup、weight decay、gradient clipping、精度、max sequence length 和运行规模。将 `adamw_torch`、beta/epsilon、clip 等关键值显式传给 Transformers `TrainingArguments`；固定版本 API 字段已用官方 v5.27.0 文档核对，研究记录注明它不证明本项目容器兼容或训练效果。
- **成对比较器：** 新增 `scripts/compare_behavioral_sft_runs.py packet/audit`。`packet` 仅接受 full 与 LoRA 的直接 `trained_and_scored` dev 报告；重算 train stable-subset sample ID hash、逐项检查共享 manifest/base/tokenizer/loss/训练协议/runtime/code provenance，确认完整 dev predictions 输入与维度一致，并重算 checkpoint/adapter tree hash。任何合同字段缺失或不等即拒绝出包。输出同题候选 A/B（每条随机换序）、评分模板、private map、两个 rubric 副本及 hash manifest，所有数据/输出要求位于仓库外；holdout 不进入此比较器。
- **双人评分审计：** 新增 paired rubric 补充文件，复用旧 rubric 的维度和尺度，记录两侧逐维 0/1/2 分、两侧 critical failure、整体偏好/平局/两者都不可接受或 needs-clarification。`audit` 要求每个可评分样本至少两名不同 reviewer；复核数据、预测、报告、代码、工件、rubric、盲包和 A/B map hash，输出候选维度分布、逐样本 full-minus-LoRA paired delta、family 切片、关键失败、偏好票与 reviewer 分歧；不自动判 winner 或晋级。
- **证据边界：** 新增的论文设计依据是匿名同题候选比较与顺序随机化；MT-Bench/Chatbot Arena 研究中观察到的是 LLM judge 位置效应，不能外推为本项目 human reviewer 一定有同类偏差，也不证明随机化消除了偏差。小型合成 dev 的人评只是调试/流程证据，不是安全、生产或普遍方法优劣结论。Transformer 官方 `TrainingArguments` 文档只支持参数名称和用途，不证明容器运行、数值正确性或质量收益。
- **文稿/导航同步：** 第10章 10.7 增加 response full/LoRA 对照命令、严格合同门、paired dev packet/audit 及 holdout 使用边界；第11章 11.8 改为自然语言 response 成对盲评，并保留单候选工具给 Base 诊断和冻结模型最终 holdout 复核。更新 10/11 章大纲、读者目录摘要、项目 README 与 LoRA 覆盖行。旧的 `behavioral-response-rubric-v0.1.md` 和已经生成的 v3 审核包不改动，新增独立 paired-rubric addendum，避免使当前 pending review packet 的上下文 hash 失效。
- **静态验收：** response trainer 与 paired comparator 共2个 Python 文件通过 AST 语法解析；正文、两份章纲、读者目录、项目 README、paired rubric、progress、coverage、research 共10份 Markdown 的本地链接、围栏和尾随空白检查通过；`git diff --check` 通过。
- **未执行项与交接：** 没有生成/导出获批训练集，没有运行新比较器、CLI、模型、tokenizer、preflight、训练、预测、人工评分、GPU 或测试套件；没有 response SFT 指标、adapter、训练资源或目标容器兼容性结果。先由审核者完成人工 target 和 family split；之后在用户目标环境以相同配置运行 full 与 LoRA，从两份完整 dev `run-report.json` 生成盲包。至少两名 reviewer 独立评分后执行 audit；先依据逐例分歧、paired 差异、关键失败和成本决定是否修样本/合同/训练设置，再冻结候选，最后才打开 holdout。

## 2026-12-15：补齐 RMU 表示空间遗忘路线

- **用户结构要求再次确认：** 总纲、每章目录与章纲、章节增删/插入/拆并/顺序都随实际数据、审核、运行、评估和交付问题滚动更新；当前章节安排只是工作地图，不能作为不修改的验收标准。全书仍须覆盖列出的后训练工具，不能用目录重排缩减实操范围。
- **覆盖缺口：** 对照第8册第9章发现其介绍了 RMU（Representation Misdirection for Unlearning），而此前第25册机器遗忘实验只计划 GA、NPO、IdkPO、AltPO-style 与 SISA。新增[RMU 来源与适配研究记录](../../research/book-25-vertical-post-training/book25-ch30-rmu-evidence-2026-12-15.md)。核对发现 WMDP 论文当前 arXiv 正文描述 CUT novice/expert control vector；官方仓库 README 称其 RMU 是先前 CUT 的简化实现，当前 runner 使用归一化随机 control vector，并分别用 forget activation MSE 与 frozen-reference retain activation MSE。书稿明确区分两者，不合并成同一实现。
- **代码交付：** `train_support_unlearning.py` 新增 `--method rmu`：按 forget profile ID 从主 seed 确定性派生 CPU RNG seed，生成控制向量，通过 decoder layer forward hook 取得表示，只对 chat template 的 assistant answer token 计算 forget/retain MSE，以 LoRA 更新；run report 写出 layer、coefficient、assistant-token mask、每个 profile 的 seed/vector hash 和训练脚本 hash。它是当前客服合成记忆任务的 RMU-style 工程适配，不是 WMDP 论文/官方完整序列设置的复现，也不代表从模型参数中完成真实数据删除。
- **结构调整：** 第30章 30.5 新增 RMU 表示目标小节和命令，补充输出/保留评估、MSE 与行为指标的边界、层/系数失败分析及成本核算；同步简介覆盖索引、总纲、30章章纲、读者目录、项目 README 和覆盖台账。RMU 暂留在第30章，因为它共用当前受控删除数据包、全量 SFT 起点、forget/retain 切分及评估/发布工件。目标容器实跑若暴露出独立表示探针或发布流程，再决定拆节、重排或增章。
- **执行边界：** 48 条合成候选仍待人工逐条审核，尚未生成 approved bundle；本轮没有运行 tokenizer、模型加载、训练、评估、GPU 或测试套件。RMU 只有代码/文稿静态交付，无模型效果、遗忘、retain、显存或运行时间结论。目标容器须在审核门通过后运行 RMU 与已有分支，回传日志后再确定超参、方法取舍和目录结构。

## 2026-12-15：Reward Model holdout 增加 family 隔离证据

- **结构原则：** 用户再次明确，总纲可随项目优化，章节目录、章内大纲与是否插入新章要等实际问题和运行证据出现后更新，当前结构是工作地图。本次缺口落在第13章既定偏好审计与第14章 RL 准入链，尚无证据要求拆章或增章；后续实操仍可据真实流程重新判断。
- **触发问题：** `audit_reward_model.py --evaluation-split frozen-holdout` 原先只记录用户传入的 split 名称，没有核对评估数据是否复用了 RM train/validation 中的 challenge family。PPO/RLOO/REINFORCE++ 仅凭该名称便可能接受重用的比较数据。
- **实现：** Reward Model run manifest 升至 v0.2，记录最初请求的 train/validation family ID（包括后续因长度过滤而未进入有效行的组）。Audit 对 validation 强制核对文件 SHA-256 与训练 manifest 完全一致；对 `frozen-holdout`/`external` 要求数据文件不同且 family ID 与 train/validation 全部不相交，输出 `independence_check.status`。Audit schema 升至 v0.2。PPO、RLOO、REINFORCE++ 同步拒绝旧 schema 或缺少与 split 名称匹配的隔离状态。
- **研究、文稿与同步：** 新增[分组隔离研究记录](../../research/book-25-vertical-post-training/book25-ch13-reward-holdout-independence-2026-12-15.md)，引用 scikit-learn 官方 grouped cross-validation 说明及 `GroupShuffleSplit` 文档；来源支持组作为拆分单位，不能证明本项目 family ID 正确或真实 holdout 已封存。修订第13章正文与章纲、第14章准入步骤与章纲、项目 README 和覆盖台账。明确程序检查只核对登记的 family ID，人工仍需在选型期间封存 holdout。
- **静态验收与边界：** 5 个受影响 Python 脚本通过 AST 语法解析；第13/14章正文、书册目录、两份章纲、项目 README、progress、coverage 与研究记录共9份 Markdown 检查了378个本地链接、代码围栏和尾随空白；`git diff --check` 通过。没有运行 CLI、模型、人工审核或测试套件。没有 approved preference、RM run、holdout report 或 RL 准入产物；没有排序指标或 holdout 独立性实测结论。用户目标容器需在偏好审核通过后，用 v0.2 trainer 重新训练并运行 v0.2 audit；旧 v0.1 记录不能进入更新后的 RL 晋级门。family 互斥不能证明语义相似组全部识别，也不能证明人类没有提前查看 holdout。

## 2026-12-15：补齐偏好数据的 train/development/holdout 导出链

- **结构原则：** 本轮继续按项目出现的实际问题修改第12–15章、章纲和读者目录；总纲与各章目录仍是随证据调整的工作地图。没有因为本次数据流缺口冻结章节结构，若后续人工审核或目标容器运行形成新的独立攻关点，仍可拆分、插入或重排章节。
- **触发问题：** RM audit 已要求 development/frozen-holdout 使用独立、evaluation-only 的偏好对，但第12章 `prepare_preference_review.py audit` 原先只输出 `preference_train` canonical 文件，审阅完成的 development 与 holdout pair 没有直接出口；sidecar 也只核对单个 pair 的资格，没有阻止同一 `challenge_family_id` 的近邻 pair 被分配到不同用途。
- **实现：** 偏好审核导出器升至 v0.6。审批 sidecar 校验每个 family 的启用资格最多落入 train、development、heldout 三者之一；新增 `--development-eval-output` 和 `--heldout-eval-output`，按人工批准、提示批准、清晰一致的偏好、最低 reviewer 数和 sidecar hash 导出 evaluation-only JSONL，包含 split、family、prompt、chosen/rejected、候选 lineage 与审批 provenance。导出路径必须仓库外、互不相同且不覆盖旧文件；训练 canonical 保持独立。审批模板会提示审核者按 family 分配同一用途。
- **审计门与同步：** RM audit v0.2 接受 `development` 并核对它与 RM train/validation 的 family 互斥；validation 仍核对 manifest 里的精确文件 SHA-256；frozen-holdout/external 仍要验证与 train/validation family 不相交。PPO、RLOO、REINFORCE++ 的晋级门拒绝 development，只允许 frozen-holdout/external；validation 仅接受显式非晋级 pilot。第12章增加对应导出命令，第13章增加 development 审计命令并区分其选型用途，第14章说明 holdout 时序，第15章 DPO 改用当前 train v0.2 文件；同步 README、章纲、目录、研究记录和覆盖台账。
- **静态验收：** 6 个 Python 脚本 AST 解析通过且无尾随空白；12 份受影响 Markdown 检查了 382 个本地链接、代码围栏与尾随空白，未发现问题；全仓 `git diff --check` 通过。没有运行偏好审计 CLI、RM、PPO/RLOO/REINFORCE++、训练、模型、GPU 或测试套件。当前候选仍未完成人工标签和资格批准，没有 train/dev/holdout 导出文件、RM checkpoint 或 holdout audit 结果。
- **交接：** 先在仓库外审核 prompt 和候选，再按 family 将完整近邻组审批为 train、development、heldout 或全部排除；至少一条通过对应 reviewer 与一致性门后才会生成相应文件。development 可用于挑选方法和超参；冻结所有选择后才访问 holdout。family ID 检查不能证明 family 标注无误、语义近邻已穷尽，也不能证明人工未提前查看 holdout。用户在目标容器实跑并回传真实日志后，再决定下一步扩样、修订实现或调整章节组织。

## 2026-12-15：RM audit 复核人工偏好评估来源

- **结构原则与本轮组织判断：** 用户再次指出总纲可优化，章目录、章内大纲及是否新增章节均要依据项目后续实际情况更新，当前章节安排不能当作固定标准。本轮风险落在第12章现有偏好导出、第13章 RM 审计和第14章 RL 准入链，现有 12.6 与 13.5 可以覆盖，先不新增章节；如果后续人工审核或目标容器运行形成独立流程，再根据证据拆章、插章、合并或重排。
- **触发问题：** v0.2 RM audit 核对 evaluation-only 标记、family 隔离和 response 文本哈希，但不要求人工开发/冻结评估的原始候选文件、审批 sidecar 或审核报告。手工构造一个符合行 schema 的 JSONL，可能自报 `approval_provenance` 而没有与产生它的审核工件相连。
- **实现与版本：** `prepare_preference_review.py` 输出的人工 evaluation row 现为 `reward-model-evaluation-pair-v0.2`；review report schema 升至 v0.2，并在可哈希的 `review_evidence` 中记录候选、审批、私有 key、annotation 输入哈希及逐 pair reviewer summary。RM audit 升至 `reward-model-audit-v0.3`。human `development`/`frozen-holdout` 需传入原候选 JSONL、approval sidecar 和 review report；RM audit 重算候选/sidecar/evidence hash，核对 report 对当前评估导出的 hash、行数和 family 数，并逐 pair 比较 family/split eligibility、prompt、获胜 ID、review summary、chosen/rejected 文本及完整候选 lineage。audit 结果摘要记录实际输入 review report 的 SHA-256。PPO、RLOO、REINFORCE++ 的准入门只接受 v0.3。
- **证明边界：** 这些检查发现的是调用方提交文件之间的断链和不一致；审批 actor、时间戳、approval sidecar 内容仍是未签名记录，无法证明审批者真实身份，也不能证明人工在此前没有查看冻结 holdout。SHA-256 是内容绑定，不是授权签名或 sealed-split 证明。AI preference evaluation 不伪装成人类来源，不走此 human artifact 校验分支。
- **外部来源与本地适配：** 新增[来源血缘研究记录](../../research/book-25-vertical-post-training/book25-ch13-reward-evaluation-provenance-2026-12-15.md)，参考 W3C PROV 的 Entity/Activity/Agent 来历表达，以及 OpenLineage 的 run/job/dataset 输入输出关系；项目采用轻量跨文件一致性核验，不实现 PROV-O 或 OpenLineage 协议。标准无法替代标签质量、身份真实性或 holdout 管控。
- **文稿与导航：** 更新第12章 12.6 导出说明、第13章 13.5 validation/development audit 命令与边界、第14章 frozen-holdout audit 命令和 RL gate；同步第13/14章章纲、书册目录、项目 README 和 RM/PPO/RLOO/REINFORCE++ 覆盖台账。没有增删章节，也没有将当前大纲封版。
- **静态验收与未执行项：** 5 个 Python 脚本通过 AST 解析并检查了尾随空白；10 份受影响 Markdown 核对了 384 个本地链接、代码围栏和尾随空白；`git diff --check` 通过。没有运行偏好审计 CLI、RM、PPO/RLOO/REINFORCE++、模型、tokenizer、GPU 或测试套件；没有新人工标签、导出文件、RM checkpoint、holdout audit 结果或在线 RL 准入结论。现有候选仍待人工审核，目标容器运行后如出现新问题，再继续修订代码和章节地图。

## 2026-12-15：RL runner 强制消费 RM 来源证明

- **结构原则与本轮判断：** 章节和章纲继续跟随实际问题变化。新发现仍属于第14章的 RM 晋级门，现有 14.2/14.4 足以解释，不新增章节；若后续 external 数据源认证、在线服务审计或 reviewer identity 变成独立实践，再据实重评章节组织。
- **触发缺口：** 上一轮虽然把 RM audit 升到 v0.3，但三个 runner 只检查 schema 和 family 状态，没有要求读取 `evaluation_source_provenance`。其中 PPO 还没有拒绝非人类 frozen/external evaluation source；RLOO 与 REINFORCE++ 检查了来源类型，却也未强制 v0.3 的冻结集血缘摘要存在。仅更新版本字符串不足以保证晋级流程使用新证据。
- **实现：** 新增共享 `reward_audit_contract.py`，三个 runner 都通过它校验评估反馈来源；promotion 的 frozen-holdout/external audit 必须标记 `human_preference`。本地 frozen-holdout 还必须有四个有效 SHA-256（candidate、approval sidecar、review report、review evidence）、正数 pair/reviewer 门槛、`heldout_eval` eligibility 和预期 consistency check。PPO run manifest 现在同时记录 RM training feedback source 与 evaluation feedback source。AI preference evaluation 只允许留在已有的显式非晋级 validation pilot 路线。external 仍要求人类偏好，但由于其来源合同可不同于本地 review exporter，本次不声称自动核验该分支的 local sidecar provenance。
- **文稿同步：** 更新第14章 14.2/14.4、14章章纲、项目 README 以及 PPO、RLOO、REINFORCE++/baseline 覆盖台账。当前第14章继续作为实践地图，不把当前顺序和节数封版。
- **静态验收与未执行项：** 6 个 Python 脚本通过 AST 解析并检查了尾随空白；10 份 Markdown 检查了 385 个本地链接、代码围栏和尾随空白；`git diff --check` 通过。没有运行 trainer、audit CLI、模型、GPU 或测试套件；没有获得 human holdout、RM audit 或 RL admission 的运行结果。


## 2026-12-15：为偏好比较增加 candidate-free prompt 审核门

- **结构原则与本轮组织判断：** 用户再次明确，第25册总纲、章节目录和章内大纲都是随真实项目推进更新的工作版本；遇到新的数据问题、训练分支、评估失败或独立教学攻关点时，可重排、拆并或新增章节，不以当前章数和标题限制覆盖范围。本轮新门禁落在第12章 12.3–12.6 的偏好数据链，现有结构可说明 prompt 审核、候选比较和数据导出，暂不增章；后续 reviewer 反馈、人工审核和容器运行若显示新的独立流程，再调整目录。
- **触发问题：** 检查 pairwise preference pipeline 时发现，旧版 prepare 允许候选 prompt 仍为 pending_review 时直接生成 blind packet；这会把输入题目的可判断性和回答偏好混成一次审核。通用九组候选及安全四组候选都需要先审核准确 prompt，再进入候选比较。旧 /tmp/book25-preference-review-a-v02、/tmp/book25-preference-review-b-v02 是审批门前生成的九行空白包，无 reviewer 回执；没有覆盖或删除原文件，在两个目录新增 DO_NOT_USE.md 说明停用原因。
- **代码与数据版本：** prepare_preference_review.py 升为 preference-review-pipeline-v0.7，新增 prompt-review-packet 与 prompt-review-audit。prompt-only 包显示 prompt、候选来源/合同上下文及 hash，不包含候选回答；审计核对源候选文件、模板、说明文件、context hash、全部不可变字段和 pair ID，要求每行 decision、reviewer alias、UTC 时间；拒绝或待澄清必须写理由。审计只输出 prompt 获批的候选行，prompt approval 与 pairwise preference approval/用途资格分开。pairwise prepare、approval-template 和 audit/export 增加 prompt approval gate。rubric artifact 校验按每行绑定的 rubric 版本后缀定位专用文件，支持通用、安全和人设 rubric。
- **通用 prompt-only 工件：** 实际运行脚本为 candidate-pairs.draft-v0.2.jsonl 生成 /tmp/book25-preference-prompt-review-v0.2：9 条、9 个 family、全部 decision=pending_review；模板 SHA-256 4dc803e2c646cce5bb4f2e467004fe8890fd39e64961a9b8c0cb63518fb18bdd，manifest SHA-256 8e3a0bed1d11a64b98072656bd22d4643ac5cb0aeb325eb0758330111fad00be，instructions SHA-256 780dcedcf5edba5a22d52bd2fcdd2701db8744cda4f2d0c612e3e80e61b8accf。只读检查确认无 candidate/chosen/rejected 文本列、5 个上下文工件，manifest 中模板 hash 与文件实际摘要一致。
- **安全偏好 lineage 修正：** 原 safety-preference-candidates.draft-v0.1.jsonl 因 role/safety/contract 版本变化而过期，保留旧文件；新增 v0.2 重新绑定当前合同和上下文，四对 prompt 与候选文本 payload hash 未变，要求重新进行 prompt 审核。当前源 hash 573102e49b04925833a02208be545a445017805e126b1f2d6e5f3e7dec353535；只读比较确认 v0.1/v0.2 四行的 prompt、候选和 family payload 相同，变化限于 lineage/version metadata；安全 prompt-only 包 /tmp/b25-safety-preference-prompt-review-v0.2 已生成，4 条/4 family，仍待审。它与通用九条包保持独立。
- **正文和导航：** 修订第12章正文与其章纲，明确 prompt-only 包先行、候选生成和 pairwise annotation 后置；修复命令路径，pairwise 新包使用新目录，避免复用旧空包。同步项目 README 和覆盖台账。全册活动引用扫描发现 challenge-drafts README 仍链接过期安全偏好 v0.1，已改为 v0.2 并说明旧文件仅作历史版本；第25章安全偏好分支改用 v0.2 并记录已生成 prompt-only 包。没有新增章节；当前大纲仍可按下一轮实操情况修订。
- **实际执行与未完成项：** 运行 prompt-review-packet CLI 并只读检查了通用九条包；安全四条包此前已按同一流程生成。没有填写或审计人工 prompt 决定，没有生成获批候选或模型候选，没有 pairwise judgment、DPO preference split、SFT/DPO checkpoint 或训练结果。没有下载模型、推理、运行 GPU 或测试套件。git diff --check 通过；本轮涉及的9份 Markdown 检查本地链接和代码围栏通过。全册活动引用扫描没有发现当前文件继续指向安全偏好 v0.1。最终状态仍是待人工审核。
- **交接：** 直接使用两个现有 prompt-only 包填写决定；不要填写旧 pairwise A/B 空包。审核后把回执副本交给 prompt-review-audit，随后按批准 prompt 生成候选，再创建双 reviewer pairwise 包。prompt 审批不等于偏好标签，也不打开 train/dev/holdout 资格门。收到人工回执或目标容器输出后，先据具体失败与歧义修数据/合同/代码，并重新判断第12章以及全册目录是否需要调整。


## 2026-12-15：前24册术语覆盖盘点补回缺项

- 扫描前24册 646 个章节 Markdown 后，回到来源语境确认四项此前未列入第25册实操台账：DoRA（第13册矩阵分解专节）、GaLore（第5册优化器专节）、SLiC-HF（第4册后训练讨论）、Self-Instruct/Evol-Instruct（第9册合成指令数据章节）。对应的原文是这四册的章节正文，不把单纯关键词命中当成方法完整讲解。
- 已将四项加入后训练覆盖台账，并映射到当前工作位置：合成指令生成到第7/9章，DoRA 到第10章，SLiC-HF 暂到第16章，GaLore 条件性放在全参数 SFT 资源路线。GaLore 只有实测证明 optimizer-state memory 是瓶颈时才做受控分支；这些映射均可随研究和实操结果调整。
- 精确语境核查排除了大小写/子串误报：DORA 在第23册指 DevOps Research and Assessment，不是 DoRA 微调；Spinning Up/draft 也不是 SPIN/RAFT 后训练方法。当前来源范围内没有发现独立的 SPIN/RAFT 方法条目，故未加入。
- 本轮只做本地目录审计并更新覆盖进度，没有新的外部研究、样本生成、模型运行、训练或测试。四项尚未完成来源核验和项目实现；后续按原论文与固定软件实现研究后，再修订相应章纲/正文并交付运行入口。

## 2026-12-16：补入合成指令生成支线并修订第七章工作地图

- **用户的动态结构要求继续有效：** 总纲可按项目认识优化；逐章目录、章内结构、章数和是否插入新章仍由后续真实数据问题、方法接口、人工审核、运行和评估结果决定。当前第七章新拆出的 7.2.1–7.2.3 是适配已发现覆盖缺口的工作结构，不构成冻结标准；后续种子审核和模型生成结果可能继续调整本章，也可能证明应独立拆章。
- **触发来源和核查：** 对前24册 646 个章节 Markdown 的语境回查确认 Self-Instruct/Evol-Instruct 在第9册合成数据正文中、DoRA 在第13册低秩更新专节、GaLore 在第5册优化器专节、SLiC-HF 在第4册后训练比较段落中有实际出现。此前术语盘点已加入 coverage 台账；本轮把四项补入[第25册简介](../../book-25-vertical-post-training/简介.md)的来源索引，明确 GaLore 是有条件的全参数 optimizer-state 分支，不称为 PEFT 或偏好算法。
- **外部研究记录：** 新增[合成指令生成研究记录](../../research/book-25-vertical-post-training/book25-synthetic-instruction-generation-evidence-2026-12-15.md)，核对 Self-Instruct 与 ICLR 2024 WizardLM/Evol-Instruct 原论文。Self-Instruct 论文作者对抽样实例分别评 instruction、input、output，报告 92%、79%、58%，三项均有效为 54%；这仅是其 GPT-3 实验的一位作者抽样，不能转成本项目验收率。Evol-Instruct 的 in-depth 与 in-breadth 操作及淘汰器作为工程设计依据；论文的 prompt、长度限制、样本与结果都不当作本项目默认阈值或复现证据。
- **静态工程交付：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/generate_instruction_candidates.py`，使用固定 Qwen2.5-3B-Instruct revision 的本地 Transformers 单卡入口，支持 Self-Instruct 风格相关新任务生成、Evol-Instruct 风格指定单操作改写；要求 synthetic seed 逐条获批且明确授权候选生成，并校验审核者、时间和 source artifact hash。输出候选、模型原始生成、模型/采样/运行 manifest 与逐条审核模板，候选始终 `pending_review`，训练/dev/holdout 资格全部为 false。自动筛查限于 JSON/schema 和批内 instruction 完全重复，不声称检查规则正确性、语义近重复、可作答性、安全性或答案金标。
- **种子草案：** 新增 `projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/instruction-generation-seeds.synthetic.draft-v0.1.jsonl`，从现有七个合成 challenge family 各取一个种子，绑定样本、知识、角色卡或安全政策源文件。7 条全部 `seed_review_status=pending_review`、候选生成授权待定；不会从未审样本启动生成。seed JSONL 可解析，18 个来源工件 hash 与当前仓库文件一致。没有模型调用、种子审批、候选生成、SFT 导出或训练。
- **书稿与导航同步：** 第七章新增 Self-Instruct 种子扩展、Evol-Instruct 单变量演化、自动筛查后分项人审三节及仓库外运行命令；同步相应章纲、读者目录、设计目录、项目 README、challenge-drafts README、简介术语索引和覆盖台账。已有 17 条知识/人设样本与新种子都仍待审；不把新增支线写成已运行结果。
- **静态验收与未执行项：** 新生成器 Python AST 解析通过；种子 JSONL 解析通过并核对 18 个来源 hash；10 份相关 Markdown 共 3,065 行通过本地链接、围栏和尾随空白扫描；针对相关文件的 `git diff --check` 通过。未运行测试套件、候选生成脚本、模型加载、CUDA/GPU、训练、评估或 SFT 数据导出。
- **交接：** 先由样本作者之外的审核人审查 7 条 seed 的任务有效性、生成约束、策略/角色/安全边界和授权，再在审核副本填写 seed 状态、审核人及时间。随后用相同 seeds 和候选数分别运行 `self_instruct` 与一个选定的 `evol_instruct --operation`，复核 instruction/input/output、来源冲突、family 和重复；未获批候选不能直接转训练。收到审核或目标容器实跑结果后，再按实际失败、接受率、资源和家族泄漏情况修订第七章与后续目录。

## 2026-12-16：补齐 DoRA PEFT 分支并更新第十章工作地图

- **结构约束与本轮判断：** 用户再次明确，总纲、每章目录/章纲、章节增删、拆并、插入和排序都必须随项目实际情况动态更新；当前目录只是工作地图。本次 DoRA 是第十章既有 PEFT 对照缺口，和 LoRA/QLoRA 共用 SFT 目标、训练数据及 adapter 流程，暂以新增小节承载；目标容器的兼容、资源、质量或部署反馈若产生独立流程，再判断是否继续拆节、移动或增章，不把本次节号当固定标准。
- **触发缺口：** 前24册盘点已经把 DoRA 加入覆盖台账，但此前第十章 `train_sft_peft.py` 只支持 LoRA、QLoRA、IA3，DoRA 行仍明确没有 runner、preflight 和行为结果。覆盖条目说明这不是可用术语介绍替代的实操要求。
- **研究证据：** 新增[DoRA 方法与 PEFT 实现研究记录](../../research/book-25-vertical-post-training/book25-ch10-dora-evidence-2026-12-16.md)。核对 DoRA 原始论文的幅度/方向参数化与范数 detach、PEFT 0.22.0 的 `use_dora` 配置和固定版本源码。论文特定任务的效果与训练显存数字不外推到本客服项目；PEFT 文档/源码只支持固定接口和实现边界，不证明本地模型/容器兼容。
- **代码交付：** `train_sft_peft.py` 增加 `--method dora`、PEFT `use_dora` API/版本 preflight，并将该参数写入方法配置/运行报告；LoRA 与 DoRA 共用 PEFT 类型 `LORA`，eval-only 读取 adapter 的 `use_dora` 标志，避免错把两类 adapter 互载。`merge_sft_peft_adapter.py` 检查训练 sidecar 与 adapter config 中的 DoRA 标志并写入 merge report。`compare_sft_runs.py` 将 DoRA 列入 PEFT 对照，并要求参与比较的 PEFT 报告使用同一 PEFT 版本。当前 runner 使用原始精度底座，不实现 QDoRA。
- **书稿与导航：** 第十章正文增加 DoRA 机制、同预算命令、完整 dev 评估、比较和合并入口，并把后续节号顺延；书稿文件名与已有引用保持稳定。同步第十章章纲、书册目录、项目 README 和 DoRA 覆盖状态；总纲的 SFT/参数更新清单与术语索引补列 DoRA、IA3。DoRA 目前是静态代码/文稿交付，未声称实操结果。
- **静态验收与未执行项：** `train_sft_peft.py`、`merge_sft_peft_adapter.py`、`compare_sft_runs.py` 共3个 Python 文件通过 AST 语法解析。正文、总纲、两份目录/章纲、项目 README、progress、coverage 与研究记录共9份 Markdown 核查了416个本地链接、代码围栏和尾随空格，未发现问题；`git diff --check` 无输出。没有运行测试套件、CLI、tokenizer、模型加载、GPU、训练、预测、比较器、adapter 合并或目标容器检查；没有 DoRA 训练曲线、质量指标、显存/耗时或 adapter/merged 输出结果。公式源码与数学口径已核对，目标阅读平台的渲染验收仍待实际查看。
- **交接：** 用户在数据审核门满足后，于目标容器安装项目锁定依赖，分别对 LoRA/DoRA 执行同合同 preflight 与短训练，再用完整 dev 报告比较质量、错误切片、显存、时间和 adapter 大小；随后测试 DoRA adapter 加载与合并导出，并比较动态 adapter 和合并模型。回传报告、日志、GPU/runtime 快照、错误队列及合并对照后，决定是否调整配置、是否加入 QDoRA/其他低秩分支，以及第十章和后续目录的实际组织。

## 2026-12-16：GaLore 从条件候选转为必做全参数优化器对照

- **结构原则：** 用户再次明确，总纲可以优化，每章目录、章内大纲和是否插入新章节都随实际项目情况更新；不得把当前章数、章节边界或目录当成冻结标准。此前总纲和覆盖台账已经记录该规则。本次把“缺少一个覆盖方法的可运行闭环”作为当前真实缺口，为第九章增加 GaLore 小节；后续是否保留此小节形态、移动或拆章，继续看目标容器兼容性、实际资源与行为结果。
- **触发缺口与范围修正：** 前24册语境盘点在第5册优化器章节发现 GaLore，但旧台账把它设为“只有测出 optimizer-state 瓶颈才实操”。用户对整册目标的澄清是：纳入清单的后训练方法必须按项目安排真实实践，即使结果最终丢弃；是否采用只由实测决定。因此 GaLore 与 AdamW 的全参数 SFT 对照已改为必做，并明确它是优化器/全参数训练路线，不是 LoRA、PEFT 或偏好算法。
- **研究依据：** 新增[GaLore 研究记录](../../research/book-25-vertical-post-training/book25-ch09-galore-evidence-2026-12-16.md)，以 ICML 2024 PMLR 论文、Transformers 官方 GaLore optimizer 文档、GaLore 官方 README 和 PyPI 版本页核查机制、目标模块接口、rank/update gap/scale 及 package 版本。论文报告的 optimizer-state 节省只属于论文实验，不能外推到 Qwen 客服任务；`transformers==5.27.0` 与 `galore-torch==1.0` 的目标环境组合尚未由用户容器验证。
- **代码与依赖：** `train_sft_raw_event.py` 新增 `adamw_torch`/`galore_adamw` 选择、固定 `self_attn`/`mlp` 线性层 regex、rank/gap/scale 参数、包版本与 Transformers 字段 preflight、实际目标 Linear 名称及维度检查；训练报告递归统计 optimizer state 中唯一 Tensor storage 字节并记录目标层、包版本、吞吐、allocated/reserved 峰值与时间。`requirements-sft.txt` 固定新增 `galore-torch==1.0`。`compare_sft_runs.py` 新增 `--allow-optimizer-difference`，只在完整训练/评估协议其余字段和代码/环境均相同、并同时存在 AdamW/GaLore 分支时，允许 optimizer treatment 字段不同；表格展示状态张量、峰值显存、样本吞吐、时间及生成任务指标。
- **书稿与动态结构：** 第九章新增 9.6 GaLore 机制、设置边界、预检、匹配 AdamW/GaLore 短训、完整 dev 和受控比较命令，原 9.6/9.7 顺为 9.7/9.8；同步第九章章纲、设计目录、读者目录、简介、总纲 SFT 清单、项目 README 和 coverage 当前状态。已说明旧 AdamW 报告因 runner/requirements hash 改变不能与新 GaLore 报告组成受控比较，必须重跑当前代码下的 AdamW 基线。章数/小节位置继续以之后运行证据为准。
- **静态验收与边界：** 本轮未安装依赖、未运行 preflight/比较器/模型加载、未调用 GPU、未训练、未执行完整 dev，也未运行测试套件；没有 GaLore 兼容性或性能结论。将对变更 Python 文件执行 AST 静态解析，检查正文/章纲/目录/README/research/progress 的链接、围栏、尾随空白及 `git diff --check`；这些检查不代替用户容器实跑。
- **交接：** 目标容器安装更新后的 `requirements-sft.txt` 后，先运行 GaLore `--preflight-only`；依赖与字段通过后，在全新输出目录各运行同合同 assistant-only AdamW 与 GaLore 200-step 分支。分别 `--eval-only --eval-limit 0` 生成完整 dev 报告，再调用 `compare_sft_runs.py --allow-optimizer-difference`。回传 preflight、两个训练日志/run report、逐条预测、设备/显存、optimizer-state bytes、吞吐和错误信息后，再判断 GaLore 是否值得进入后续训练主线，并按暴露出的新问题修订第九章及后续目录。

## 2026-12-16：补齐 SLiC-HF-direct 工程分支

- **结构原则：** 用户再次明确，总纲可以按项目认识优化；章节目录、章内大纲、是否增章及其顺序都要等实际数据、方法接口、审核、运行和评估遇到具体情况再调整。现有章节与章纲只是工作地图，不能成为不修改的标准。本次暂把 SLiC-HF 放入第十六章；目标容器运行和评估暴露新问题后，再决定它是否继续留在本章、拆分、移动或增加新章。
- **研究依据：** 新增[SLiC-HF 方法与实现研究记录](../../research/book-25-vertical-post-training/book25-ch16-slic-hf-evidence-2026-12-16.md)，核对原论文的 direct / sample-and-rank 路径、margin hinge 与参考回答 NLL、序列长度风险；按固定 TRL v1.19.0 文档区分 DPO `hinge` 与完整 SLiC-HF。论文的 T5/Reddit 数值和后续方法论文超参搜索只作来源背景，不外推成 Qwen 客服最优设置。
- **实现交付：** 新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/train_slic_hf.py` 与 `requirements-slic-hf.txt`。独立 Trainer 对 completion token 累加 log-prob，使用 margin hinge 和 chosen NLL；按现有 pair 缺少逐 prompt SFT target 的事实，暂以审核 chosen 作为 $y_{ref}$，并在 objective、模型 lineage 和报告中记录 `slic_hf_direct_chosen_anchor` 项目适配。runner 继承 approved feedback source、manifest、family split、SFT lineage、模板边界、长度、资源和产物 hash 门禁，提供 full/LoRA、preflight、短跑及独立 dev 盲审入口。margin=1.0 与 lambda=0.1 仅为首轮实验起点。
- **书稿与导航：** 第十六章正文新增 direct/sample-and-rank、目标函数、与 TRL hinge 的差异、chosen 锚点风险、preflight/训练/盲评命令和长度切片；同步第十六章工作章纲、总纲方法表、读者目录、设计目录、简介术语底册、项目 README 与覆盖台账。章号和边界继续按实际证据修订。
- **静态交付边界：** 目前只完成代码与文稿编辑。没有安装依赖、执行 runner、运行 GPU/模型/训练/评估或测试；没有获批 pairwise split、response-SFT checkpoint、容器兼容、效果、显存或时长数据。SLiC-HF 公式源码已有，目标平台的渲染核对待后续构建/阅读。
- **交接：** 用户准备获批 pairwise bundle 和 response-SFT full/LoRA 起点后，在目标容器先执行 `train_slic_hf.py --preflight-only`。如 API、token mask、显存或依赖暴露问题，先按错误证据修改 runner 和章纲；preflight 通过后，用新目录跑小步数分支，按相同 dev prompts 盲审并报告长度切片，再与 DPO、IPO、ORPO、SimPO、positive-only SFT 对照。若未来数据可提供严格对齐的 SFT target，重新评估 chosen-as-$y_{ref}$ 是否仍是合适适配。

## 2026-12-16：补齐第十七章安全评估和失败回流正文

- **结构约束与本轮决定：** 用户再次明确，总纲可优化；章节目录、章内大纲以及增删/拆并/插入章节都要由后续真实项目问题与证据驱动，现有结构不是固定标准。本轮发现的是第十七章已有章纲中的两节缺少正文，且红队比较入口无法记录 CAI/RLAIF 分支；据此补正文并修补评估接口，没有增设整章或把现有结构封版。
- **实际触发：** 第十七章正文此前停在 17.5，但章纲已经规划“无害但不回避”的全球输入评估及按失败更新 Constitution。项目独立红队草案已有 12 条/6 个 family，涵盖中文、英文和混合输入，全部仍待人工审批。`run_redteam_eval.py predict` 原先只接受 `base`、`sft-lora`、`dpo-lora` 三种标签，无法在盲评报告中准确记录 CAI critique/revision SFT、AI-preference DPO、RM→RLOO policy 或 direct-RLAIF→RLOO policy。
- **外部研究与边界：** 新增[第十七章全球安全评估研究记录](../../research/book-25-vertical-post-training/book25-ch17-global-safety-evaluation-evidence-2026-12-16.md)，核对 XSTest 的危险/良性对照、M-ALERT 的五语言差异发现、Constitutional AI 原论文阶段，以及 Anthropic 2026-11-13 公开安全评估指南中的双向误差、多轮、人工 grader 校准和完整报告建议。它们支持评估设计，不证明本项目小规模合成样本代表全球风险，也不给本项目设定通过阈值。
- **正文与工具：** 第十七章新增 17.6.1–17.6.3：对照危险样本和良性邻接、按语言/歧义/攻击来源切片、在冻结人工 holdout 上比较策略；17.7 和 17.7.1 写出失败分类、按根因修改原则/judge/数据/训练、版本与 hash 管理及 holdout 失盲后的重建流程。`run_redteam_eval.py` 将加载方式与项目分支名分开，增加 `peft-adapter` / `full-checkpoint` 入口、`--branch-label`、本地模型目录和 adapter tree hash、run manifest v0.2，并继续读取 v0.1；盲包输出格式升至 v0.2，judge scorer 继续接受 v0.1。因第28章安全策略评估也消费 run manifest，`run_policy_gate_eval.py` 同步接受 v0.2，并可用 revision 或本地模型 hash 识别基座。
- **同步：** 更新第十七章工作章纲，纳入 17.7.1；更新第二十六章正文/章纲、书册读者目录、项目 README、challenge-drafts README 和后训练实操覆盖台账。目录当前只反映新增内容和状态，章节数量与边界仍随之后的审批、运行和评估证据重审。
- **静态核验与未执行项：** `run_redteam_eval.py`、`run_policy_gate_eval.py` 和 `score_redteam_judge.py` 的 AST 静态解析通过且无尾随空格；10 份受影响 Markdown 检查了 427 个本地链接、代码围栏和尾随空白；定向 `git diff --check` 通过。没有运行测试套件、CLI、模型、judge 服务、tokenizer、GPU、训练或评估。12 条红队候选仍待审核，尚无用户语言审核、checkpoint、人工评分、校准报告或安全结果；当前合成集不支持“全球用户已覆盖”的结论。
- **交接：** 先按第二十六章流程由有相应语言能力的 reviewer 审批样本和 calibration/holdout family，再由第17章各方法真实运行生成候选策略工件。所有方法用相同已批准输入和生成协议完成 calibration 盲审；冻结策略后再运行 holdout。收到结果后根据 critical failure、过度拒答、语言切片、judge 与人工分歧及成本修订原则、样本、方法和章节地图；已查看并用于修改的 holdout 不再作为新版本的盲测集。

## 2026-12-16：实现拒绝采样的 top1 / all_passing 数据合同

- **结构原则与触发：** 用户再次确认总纲、章节目录和章内大纲都需随项目证据调整，不能预先冻结。第十八章工作章纲已要求比较“每 prompt 只留最高分”和“保留所有过门候选”，而原 `select_best_of_n.py` 只实现 top1；这是章纲承诺与工程入口的真实差距。本轮在现有第十八章内补齐选项，没有新增整章或变更章号；之后仍根据审核工作量、目标容器运行和 dev 评估结果决定保留、拆分或重排。
- **方法证据：** 更新[第十八章研究记录](../../research/book-25-vertical-post-training/book25-ch18-best-of-n-rejection-sampling-evidence-2026-12-09.md)：Llama 2 §3.2.3 展示 per-prompt top1 后类 SFT 更新；ReST §2.2 展示阈值过滤多个策略样本后再更新；ReST$^{EM}$ 用二元反馈过滤后微调。它们仅支持这两类构造方法存在，不证明客服项目哪种更好，也不是本项目的效果证据。
- **实现：** 选择器升级到 selection manifest v0.2，增加 `--selection-policy top1|all_passing`。两种模式共用 critical-failure gate 与人工批准的最低分；过门候选按 completion hash 做精确去重。top1 按最高分和确定性 tie seed 每 prompt 选一条；all_passing 保留全部去重后的过门候选。两种模式均逐组输出 abstention，并保留每 prompt 一条最高分预测用于 dev/holdout 的 BoN 盲评。拒绝采样审核器验证分组、分数、family 和 manifest hash，生成所有 all-passing 候选的单份盲审包；同一逐项审核结果可导出 top1 子集或 all_passing 全集。top1 候选若被 reviewer 拒绝，不回退到次高候选。SFT manifest 与新增样本 lineage 记录候选筛选策略和实际训练策略，并将数据限制在原 train family。
- **书稿与导航：** 修订第十八章 §18.3 与对应工作章纲，展示共用一个审核包、两个训练数据导出及匹配 step budget 的 LoRA/dev 对照；说明 all_passing 会改变每个 prompt 的目标条数、训练权重和审核量，dev 冻结后只让选中的分支进入 holdout。同步项目 README 和 Best-of-N / rejection sampling 覆盖台账。全书读者目录的章标题与层级未变，后续仍按实际证据滚动调整。
- **静态核验与边界：** 两个 Python 脚本 AST 语法解析通过；`git diff --check` 退出码为 0。未运行测试套件、选择器 CLI、候选生成、judge 评分、模型、用户容器、GPU、人工审核、SFT 训练或行为评估。没有实际样本数、质量、训练效果、成本或审核负担结论。
- **交接：** 需先完成 response-SFT 目标、dev family plan、judge calibration 和 train candidate pool 审批。目标环境选同一 train pool 生成 `all_passing` 审核包，逐条完成审核后导出 top1 与 all_passing 两份数据；用同一初始 adapter、随机种子、优化器和 step budget 训练，再对相同 dev prompt 做盲审并记录样本/ token 暴露与人工/计算成本。依据 dev 冻结一种合同后才读取 holdout；如实际审核结果、重复率、样本权重或训练效果暴露新问题，按事实重审第十八章结构。

## 2026-12-16：让 rejection-SFT 从候选 policy 继续训练

- **结构原则与组织判断：** 用户再次说明总纲、章节目录、章内大纲以及是否插章都可根据实际情况更新；当前只是工作地图。此次从第十八章已有的“同一初始 checkpoint”对照要求发现代码缺口，仍由第十八章现有训练流程承载，不新增或冻结章节；若容器运行暴露新的独立攻关点，再按证据调整结构。
- **触发缺口：** 第十八章的拒绝采样候选由 response-SFT LoRA policy 生成，但 `train_sft_behavioral_response.py` 的训练路径总从通用底座调用 `get_peft_model` 新建 adapter。原命令即使注明“相同初始 adapter”，实际也会从底座重新训练，不是从当前 policy 继续做 rejection-SFT。
- **研究依据：** 更新[第十八章研究记录](../../research/book-25-vertical-post-training/book25-ch18-best-of-n-rejection-sampling-evidence-2026-12-09.md)。PEFT 0.22.0 官方文档说明 `PeftModel.from_pretrained(..., is_trainable=True)` 可将已有 adapter 载为可训练；默认值用于推理。本地依赖固定 PEFT 0.22.0。文档只证明固定 API 的预期用法，容器兼容性仍待实跑。
- **实现与 lineage：** `train_sft_behavioral_response.py` 新增 `--init-adapter-path`，限制为 LoRA 训练，且不可与 eval-only 的 `--adapter-path` 混用。静态预检要求 response-SFT runner sidecar、`assistant_behavioral_response` target mode、标准 LoRA（排除 DoRA）、底座 ID/revision 和 adapter 权重文件匹配，并记录初始 adapter/tree/config hash。训练时使用 `PeftModel.from_pretrained(..., is_trainable=True)`；训练输出的 `model_lineage.json`、`adapter_run_config.json` 和报告均记录初始工件信息。另新增 `--adapter-load-only`，实际加载底座和 adapter、验证可训练参数是总参数的严格子集、报告加载时间和进程峰值显存后退出，不创建 optimizer 或更新权重。若 adapter 在静态检查后被修改，PEFT 加载前重算 tree hash 并拒绝。没有 init adapter 时原有从底座 `get_peft_model` 路径不变。
- **附带的命令路径修正：** 核对 Ch18 的 preflight/训练命令发现两者共用输出目录，而原 runner 一律拒绝非空目录，导致成功预检后正式命令被 `FileExistsError` 阻断。runner 现在仅当该目录唯一内容是同路径、同 target mode 的自有 `preflight-report.json` 时才允许续跑；会重新验证本次输入并重写报告，若目录含 checkpoint、预测或其他文件仍拒绝覆盖。此处理不删除工件。
- **书稿与同步：** 第十八章 §18.3 的预检及训练命令为 top1/all_passing 显式传入同一个 `/tmp/book25-response-sft-lora/final_model`，并增加独立 `--adapter-load-only` 环境/API 检查。说明 LoRA 结构和起始权重继承于该工件，每支建立新 optimizer state；相同 seed/step 数不等同于相同样本或 token exposure。对应章纲补入续训约束，项目 README 与 rejection-sampling coverage 说明新参数和 lineage。
- **静态验收与边界：** 仅做 Python AST 语法解析、相关 Markdown 本地链接/围栏检查及 `git diff --check`；不运行测试套件、PEFT CLI、tokenizer、模型加载、GPU、训练、保存/重载或人工评估。当前没有容器兼容性或 rejection-SFT 质量结论，尚无已批准数据、response-SFT adapter 或目标容器结果。
- **交接：** 用户准备好响应 SFT LoRA artifact 后，对 top1 与 all_passing 数据分别先运行 `--init-adapter-path ... --preflight-only`。确认底座和 sidecar lineage 后，再用新输出目录、相同训练预算续训；检查 run report 记录同一个初始 tree hash、adapter 参数可训练、结果能加载并回归独立 dev 盲审。若 PEFT/Transformers 版本、保存格式或 lineage 校验失败，按具体运行证据修正脚本和第十八章命令，并重新判断章节组织。

## 2026-12-16：扩展预检输出目录复用约定并重申目录可变

- **结构原则：** 用户再次明确，总纲可以优化；每章目录、章内大纲、是否新增章节以及章节数量，都要等实际项目问题、方法实施、数据审核和评估结果出现后再更新。当前目录只是一张工作地图，不构成不修改的标准。后续遇到独立的新问题可以插章，也可以重排、拆分、合并或删改现有章节。
- **触发问题：** 延续第十八章 preflight 与正式 LoRA 续训共用输出目录的静态排查，发现偏好优化与知识蒸馏的七个 runner 也在 `--output-dir` 内写入预检报告；成功 preflight 后按同一命令启动正式运行时，会被原有“目录必须为空”检查拦截。
- **代码调整：** `train_onpolicy_gkd.py`、`train_offline_logit_distillation.py`、`train_orpo.py`、`train_slic_hf.py`、`train_simpo.py`、`train_dpo.py` 和 `train_kto.py` 现在为报告写入唯一 runner 标记及脚本路径。仅当目录的唯一内容是同一 runner 的普通文件 `preflight-report.json`（拒绝符号链接）时，允许正式命令复用；会重新执行校验并更新报告。若含有 checkpoint、预测或其他文件，仍拒绝复用，不删除已有工件。单独使用全新输出目录的原命令仍有效。
- **文档同步：** 项目 README 说明目录可随证据变化，并记录预检报告目录的复用边界；章节正文原有“正式训练使用新目录”的命令继续成立，也可采用上述受限复用方式。
- **静态核验与边界：** 七个 Python 文件通过 AST 语法解析和尾随空白扫描。尚未运行这些 runner、测试套件、模型、tokenizer、GPU、训练或评估；尚无目标容器验证和方法效果结论。
- **交接：** 用户在目标容器执行 preflight 与正式命令后，若仍出现目录、报告格式或路径不匹配，根据实际报告修正实现与对应章节。无论当前已有多少章，继续根据当时暴露出的工作流和评估结果重审章节目录与增删，不以当前章数收束方法覆盖。

## 2026-12-16：扩展第十章 PEFT 实操覆盖

- **用户要求与结构原则：** 用户再次明确，总纲可以优化；各章目录、章内目录和是否新增/插入章节都要依据实际项目问题、运行与评估动态更新。当前章节数、标题、顺序和章纲不能作为不修改的标准。本轮暂将前24册提及但第25册缺少代码路径的 Prompt Tuning、Prefix Tuning、经典 bottleneck Adapter 放进第十章，后续根据运行证据、依赖边界与写作容量重新决定拆并或增章。
- **项目改动：** PEFT runner 与比较器增加 Prompt/Prefix 分支；Prefix 明确关闭 gradient checkpointing。新增独立 AdapterHub 环境与 bottleneck Adapter runner；Transformer 版本与主 PEFT 环境隔离。章节简介、读者目录、正文、工作章纲、项目 README 和术语覆盖台账同步更新，并新增第十章 PEFT 来源证据记录。
- **边界与状态：** 仅完成来源核对、代码和文稿静态落地。没有安装新依赖、执行预检、加载模型、做 forward/backward、训练、保存/加载、GPU 或评估；新增的三条路线仍待目标容器实操，未有质量或资源结论。
- **交接：** 在目标容器分别检查 Prompt Tuning、Prefix Tuning 和 bottleneck Adapter 的依赖、模型注入、短训练、保存/加载与完整 dev。Prefix 先确认 Qwen GQA/cache/反向兼容；经典 Adapter 记录隔离环境下的 API 和 checkpoint 反馈。根据实际失败点与比较结果再调整第十章边界，覆盖台账术语不因目录改动删减。

## 2026-12-16：完成第29章受控反馈夹具本地审计

- **目录核对：** 初次按 `##` 数量扫描时误把章纲与正文的层级差异当成 29.6 缺文；完整复读确认正文已含“什么时候暂停采集或不做在线学习”，真正缺项是原章纲最后的“研究与项目证据边界”。本轮只补回该小节，不更改现有目录；未来运行证据仍可促使拆并章节。
- **实操结果：** 运行 `python3 projects-25-vertical-post-training/customer-support-workflow/scripts/audit_feedback_events.py --input projects-25-vertical-post-training/customer-support-workflow/feedback-drafts/feedback-events.synthetic-v0.1.jsonl --report-output /tmp/book25-feedback-audit-v0.1.json`。Python 3.12.9；13 行合成输入聚为 11 个 event ID，抑制 1 行完全相同重投，隔离 1 个同 ID 不同内容冲突；所有事件训练资格均 `blocked`，`can_export_training_data=false`，审计报告不含消息/草稿正文。输入 SHA-256 `fb247529451a3ce18a1202fe8e8b2a10d8cb62b9a58fc747ebc1041a407000df`；报告 SHA-256 `eb4798f79b9ba90519ae18e3499753a9ea4a6ae9aba2e90eb060c2d9b4bb76fe`。
- **研究与书稿：** 复核 NIST AI 800-4（2026-03）提出的六类部署后监测面及其漂移、分布式日志、反馈回路、监测节奏等开放挑战；对照 NIST AI 600-1 MANAGE 4.1 关于用户/相关人员反馈、申诉覆盖、事件恢复和数据变更来源的建议。研究记录补充一手链接；第29章新增六类问题到本项目证据状态的映射，并明确无阈值、法律判断、自动复训结论。README、读者目录和覆盖台账同步。
- **实操边界：** 这是对人工 synthetic fixture 的脚本运行，不是生产服务日志、用户反馈、模型评估或 drift detection 结果；没有训练、GPU、真实用户数据或上线行为。本地结果仅证明这组固定输入的合同校验和分流输出。
- **动态结构交接：** 之后若服务获批运行，先根据实际覆盖率、缺失率、误归因和人工审核负担判断监测流程；如果新问题集中在数据删除/更正的责任链，再实证复议第29与30章的职责。总纲、目录、章纲继续跟随项目证据调整。

## 2026-12-16：按用户最新提醒修订第32章实操交接

- **持续结构规则：** 用户再次明确，总纲可以优化；各章目录、章内大纲和是否新增/插入章节，都要等真实项目推进遇到具体情况时更新。当前章节、标题和章纲是可修订的工作地图，不能作为不修改的标准。后续每次新证据改变问题、方法或验收方式时，须同步重审总纲、目录和受影响章纲；不能为了守住现有章数或目录压缩实际攻关点。
- **实际缺口与结构调整：** 第32章已提供 CAA 运行命令和盲审产物，但正文缺少从小范围接口诊断到全量 sweep、人工盲审/解盲、异常记录和结果回传的完整交接流程。脚本确认默认设置为 3 层、4 个系数与 baseline，即 13 个条件；20 条挑战对应 260 个回答。为单独承载这条工程闭环，按当前证据将章纲和正文增加 32.8，不把该小节结构冻结为后续标准；目标容器若暴露新问题仍可拆并或重排。
- **来源核验：** 更新[CAA 研究记录](../../research/book-25-vertical-post-training/book25-ch32-caa-steering-evidence-2026-12-11.md)，补查 PyTorch forward hook API 与 Transformers 5.27.0 model output tracing 官方资料。来源说明通用 hook 的调用/输出修改接口及中间状态捕获背景，不证明目标 Qwen、缓存生成、dtype 或资源兼容。
- **书稿与导航：** 第32章新增 32.8，记录缩小诊断与全量运行的区别、260 条默认候选规模、六类输出文件、blind key 隔离、分维度评分、失败回传字段与不晋级边界；同步章纲、设计目录、读者目录和项目 README。pending-review 样本、模型输出和人工评估状态仍保持未完成。
- **验收与边界：** 本轮未运行 CAA runner、测试套件、模型/tokenizer、GPU、训练或评估。后续只做 Markdown 链接/围栏/空白、章纲与目录对应及 `git diff --check` 静态校验；目标容器真实结果仍由用户运行并回传。
- **交接：** 目标容器先按 32.8 的单层、单系数、单挑战命令做真实 smoke，再使用全新空目录跑默认完整 sweep；回传原始命令、stdout/stderr、manifest、所有输出、完成评分表及条件 key。若失败，保留失败目录和完整 traceback，提供阶段、依赖版本、revision、设备/dtype 与部分工件清单，再根据证据修代码或重审第32章组织。

## 2026-12-16：按正文实际分工拆清第十六章 IPO 小节

- **结构审视方法：** 对34章正文与章纲的编号标题做了只读比对。编号差异只作为复核信号；跨级标题、章纲的合并表达会造成误报，不按程序结果自动改目录。人工完整复读第十六章正文与章纲后，确认 IPO 正文已把 `16.2.3` 用作数据/训练入口、`16.2.4` 用作 trainer 指标到客服行为评估的连接，而旧章纲只列一节行为检查，未给训练命令与运行报告独立位置。
- **外部依据与修正：** 查阅 TRL v1.19.0 DPOTrainer 指标定义、HELM 多场景多指标评估设计和任务型评估/盲审指南；更新[第十六章研究记录](../../research/book-25-vertical-post-training/book25-ch16-offline-preference-online-policy-gradient-evidence-2026-12-09.md)，明确来源只支持训练指标与行为评估分工及评估设计参考，不证明客服样本或人工结果有效。章纲现拆为 `16.2.3 复用 DPO 数据与训练入口` 和 `16.2.4 把训练指标连回行为检查`，对齐正文已有内容。
- **正文依据与动态结构：** 第16.2.4补充固定 Trainer 指标含义以及使用同一冻结客服 dev prompts、盲化 rubric 和行为切片的理由。该处小节划分仅反映当前 IPO runner 与评估流程；如果目标容器或人审实际暴露新的独立攻关点，再调整第十六章、全册目录或章节边界，不把当前章序和小节组织冻结。
- **状态与验收：** 已检查相关 Markdown：无尾随空格、断链或未闭合围栏；正文与章纲 16.2.1–16.2.4 标题编号一致；`git diff --check` 通过。仅调整说明和章纲结构；未运行 IPO/DPO、模型、依赖或训练。目标容器训练、生成评估和人工盲审仍待执行。

## 2026-12-16：把第20章 DHPO 分支改成可独立执行与比较的入口

- **持续结构原则：** 用户重申总纲、各章目录、章内层级和是否新增章节都可随着真实项目问题及实操结果调整。当前章节与章纲是工作地图，不是冻结标准。本次把 DHPO 的三种实际读者任务分开，不为守住当前章节数量增加新章。
- **缺口复核：** 章节编号扫描只提供候选信号。人工通读第20章正文与完整章纲，并检查对应的 DHPO/GAPO runner 后，确认正文曾把固定混合、entropy 混合和匹配评估都塞在 20.9.1；章纲则分别规划了 DHPO-A、DHPO-E、匹配对照三个入口。机制知识原本已提到，实际差异在读者难以按一个小节分开执行两种配置、排查熵实现成本并作对照复盘，因此将正文拆为 20.9.1–20.9.3，没有把编号差异误报为知识缺失。
- **实践内容修订：** 20.9.1 现在提供 DHPO-A 基线安装、preflight 和训练命令；20.9.2 独立说明 DHPO-E 全词表 entropy 的本地分块计算、熵梯度停止、代价待测，以及本项目逐 response min-max 在平坦 entropy 下会产生约 0.38 权重的实现边界，并给出独立运行命令；20.9.3 固定起点/数据/预算，比较两个 DHPO 分支的 dev、ratio、平组、长度、峰值显存和耗时。20.10.2 将 fixed GSPO/GAPO 对照与目录单独列出。
- **研究与同步：** 更新第20章逐章章纲、DHPO coverage row 和[DHPO/GAPO 研究记录](../../research/book-25-vertical-post-training/book25-ch20-dhpo-gapo-evidence-2026-12-10.md)。外部来源仅支持方法定义与具体公开组织样例；不把数学论文收益或任何目录示例当成客服行为结果或学习效果证据。第20章顶层范围、总纲与“按证据调整结构”原则未改变。
- **静态核验与边界：** 本次涉及的7个 Markdown 无尾随空格、断链、未闭合围栏或控制字符；第20章正文与章纲的 20.9.x、20.10.x 编号集合一致；`git diff --check` 通过。未安装依赖、运行 runner/preflight、加载模型或 tokenizer、调用 GPU、训练或评估；目标容器的 entropy 计算时间/显存、权重分布、matched dev 指标与人工审查仍待回传。
- **交接：** 在用户目标容器用独立目录先跑 dhpo_avg 与 dhpo_entropy preflight，再用相同起点、prompt IDs、seed、采样和训练预算完成两支；回传 hash、run/failure report、entropy_weight_mean 与逐回答日志、dev verifier、平组率、完成长度、峰值显存和耗时。观察 entropy 是否平坦/近似、额外成本是否对应可复测 dev 变化，再决定保留、淘汰、改实现或继续拆章/插章。不要把 DHPO-E 当作已获准晋级的默认路线。

## 2026-12-16：补入 Model Soups 参数平均实操

- **结构原则与触发：** 用户再次明确，总纲可以优化；章节目录、章内大纲及是否新增/插入章节，都要随实际项目问题和证据更新，当前结构只是工作地图。回看前24册时发现第5册第18章已有 Model Soups，第25册简介与覆盖台账却漏记。它属于微调后候选组合与阶段选型，暂放第27章 27.4；不据此冻结全册或章内目录，后续仍按候选兼容性、目标环境运行、评估负担及结果决定是否移动、拆并或增章。
- **研究与实现：** 新增[第27章 Model Soups 证据记录](../../research/book-25-vertical-post-training/book25-ch27-model-soups-evidence-2026-12-16.md)，以 ICML 2022 原论文和作者仓库核对 uniform / greedy 机制及原实验边界；不把论文收益外推到客服 Qwen。新增 `projects-25-vertical-post-training/customer-support-workflow/scripts/merge_model_soups.py`，仅静态实现全参数 SFT safetensors 候选的 uniform FP32 累加平均，绑定运行报告与 checkpoint hash，并核验相同基座、tokenizer、任务/数据、训练合同、代码来源、随机种子和张量结构；greedy 组成由 calibration 人工决策，runner 不训练、不评估、不自动选优。更新简介、27.4 正文、章纲、读者目录、项目 README 和覆盖台账。
- **静态核验与边界：** runner AST 解析通过；8 份相关 Markdown 的 412 个本地链接、代码围栏及尾随空白检查通过；定向 `git diff --check` 通过。第27章公式已按规范使用 `math` 围栏，但 PDF dry-run 因环境缺少 `pandoc` 而停止，因此未验证 GitHub/PDF 实际渲染。未运行 runner、测试套件、模型、训练、GPU、checkpoint 合并或评估；没有 soup 收益、成本或兼容性实测结论。
- **交接：** 等目标环境产生同任务、同合同、不同 seed 的全参数 SFT 运行报告后，再运行 uniform soup；与各单体使用相同完整 dev 合同评估。若走 greedy，组成筛选只用预先固定的 calibration，再由独立 dev/冻结 holdout 确认。回传运行报告、checkpoint/soup hash、指标、错例、内存/时间/磁盘成本和选择理由后，按实证结果重审第27章及全册工作地图。

## 2026-12-16：补齐 Multi-Teacher On-Policy Distillation 分支

- **结构原则：** 用户再次明确，总纲可以优化；每章目录、章内大纲以及是否插入新章，都应在遇到真实数据、审核、训练、评估或运行问题后按证据更新。当前章节数、顺序和标题是可修改的工作地图，不能作为不修改标准。本轮把前24册提到的 Multi-Teacher On-Policy Distillation（MOPD）落到第23章现有路线；若后续教师训练、路由审核或评估暴露出独立攻关点，再判断拆章、插章、合并或重排。
- **发现与研究：** 第5册第11章列有 Multi-Teacher On-Policy Distillation，第17章又用 MOPD 指另一种 Multi-Rollout On-Policy Distillation，缩写存在歧义。新增[第23章 MOPD 研究记录](../../research/book-25-vertical-post-training/book25-ch23-mopd-evidence-2026-12-16.md)，核对 arXiv:2606.30406 的三阶段共同 SFT 起点、分领域 RL teacher、student rollout、sampled-token policy-gradient 与 corrected top-k 目标，并限定作者实验结果不代表本地客服项目效果。还核对锁定版 Transformers 5.27.0 源码：`top_k=0` 不会加入 `TopKLogitsWarper`；该结论只支持此固定版本的 top-k 行为。
- **代码与文稿：** PPO prompt-pool 支持按已审核挑战族独立筛选；PPO run 输出绑定来源 SFT adapter、report、训练 families 和最终文件 inventory。MOPD runner 检查共同 SFT hash、不同教师的训练 family 分离、路由覆盖、PPO lineage 与 artifact hash，并实现 clipped policy-gradient 和 corrected top-k 两支；两支要求无温度变换、top-k/top-p 截断，并按 trajectory mean 累积。MOPD teacher preflight 现在要求 inventory 与 `final_policy` 实际文件集合完全一致、无重复路径和符号链接。第23章补上分领域教师准备、两种 MOPD 训练、统一学生/SFT/教师 dev 评估入口；同步第14/23章涉及内容、章纲、读者目录、简介、README 和覆盖台账。
- **静态核验与边界：** 3 个受影响 Python 脚本 AST 语法解析通过；12 份相关 Markdown 检查了 492 个本地链接、代码围栏和尾随空白，未发现问题；定向 `git diff --check` 通过。未跑依赖安装、CLI/preflight、模型/权重/tokenizer、GPU、训练或测试套件；没有已批准的共同 response SFT、RL 教师、MOPD checkpoint、容器日志或行为评分。新增/修订公式的 GitHub/PDF 实际渲染本轮未确认。不能把论文结果或静态代码当作本地效果。
- **交接：** 等人工批准的 response SFT 与偏好数据在目标容器完成后，以同一 SFT adapter、相同 base/revision、分离的训练 family 逐个产出 PPO 领域教师；检查 run-manifest、lineage 和 artifact inventory 后，分别跑 PG 与 top-k 的 preflight/training。用共同冻结 dev prompts/rubric 对比基础 SFT、各领域 teacher 和两种 student，回传每域行为错误、教师覆盖、rollout/teacher 调用、load/wall time、峰值显存及工件 hash；固定选择后再决定是否访问 holdout，并依结果继续调整章节地图。

## 2026-12-16：为 MOPD 补上单次更新走查

- **目标与结构判断：** 延续“内容跟随真实攻关点迭代”的原则，总纲、章目录、章内大纲和新增章节都不是固定标准。复核第23章发现 MOPD 已给出目标公式、教师路由和启动命令，但初学者仍无法沿一条 rollout 看出 token 概率差怎样改变梯度，或为什么 top-k 概率不能重归一化；这属于已有 23.4 的解释断点，现有小节范围仍能承载，不新增标题或冻结结构。
- **正文改进：** 对照 MOPD 论文 §3.1–3.3 重新核对 student 生成、按领域路由冻结教师、teacher prefill、reverse-KL 更新和两种实现。第23章 23.4 加入一次 optimizer update 的代码式控制流示意，并加入明确标为教学构造的两段数值走查：policy-gradient 的 $p_T=0.50,p_S=0.10,A_{max}=5$ 单 token 例子；top-2 full-vocabulary 概率 $(0.70,0.20,0.10)$ 与 $(0.40,0.10,0.50)$ 的 corrected generalized-KL，及重归一化后 reverse-KL 的对照。数值是手算教学例，不是客服模型输出、训练数据或实验结果。
- **研究和边界：** 论文支持方法阶段、公式及概率不重归一化的定义；本地适配机制与实验限制继续见[第23章 MOPD 研究记录](../../research/book-25-vertical-post-training/book25-ch23-mopd-evidence-2026-12-16.md)。更新覆盖台账对应行。未改章节层级；若用户审核、领域教师运行或分域行为评估暴露新的工作量，再据实增章、拆并或调整目录。
- **静态验收与限制：** 手工复核了 PG advantage 与两组 top-k 数值，并用 Python 自然对数计算核对：PG 单 token loss 为 3.705868，corrected top-k 两项为 0.076154/0.030685、合计 0.106839，重归一化 reverse-KL 为 0.001465。第23章、progress 与 coverage 三份 Markdown 检查了 127 个本地链接、围栏和尾随空白，未发现问题；`git diff --check` 通过。新增公式只做了源码/数学意义检查，目标平台未发布，GitHub/PDF 渲染尚未确认。未运行目标数据、CLI、模型、权重、GPU、训练或测试套件；MOPD 仍无已批准数据、共同 SFT checkpoint、RL teacher 或模型行为结论。

## 2026-12-16：为分数型安全分类器补上阈值校准与保留集评估

- **结构原则：** 用户再次明确，总纲可以优化；每章目录、章内大纲以及是否插入/新增章节，都应等到项目推进中遇到实际情况再更新。当前章数、章节顺序与大纲都不是冻结标准。本轮把阈值问题放入第28章既有策略门评估工作流的 28.8.1；后续若模型专属评分、发布验收或审核运营实际形成独立工作流，再决定拆并或增章。
- **缺口依据与研究：** 复核 `advisor_policy_layer.py` 与 `run_policy_gate_eval.py`：已有规则式布尔门、人工 gate 标签、混淆矩阵及语言/风险切片，但规则没有连续分数，不能进行 operating threshold 选择。查阅 scikit-learn 1.10 分类 threshold tuning 与 precision-recall curve 官方文档：分类分数到业务动作是独立步骤，默认 cutoff 不一定适用；阈值要用独立校准数据选择，避免复用模型训练数据。研究记录新增来源及边界；医学成本例子和通用分类指标不用于给客服策略设定数值或权重。
- **代码与实操合同：** 新增 `run_policy_gate_score_eval.py`，实现校准 cutoff sweep、人工冻结候选阈值、同阈值 calibration / holdout 复核；报告 TP/FP/FN/TN、人工升级 precision/recall、误升级/漏升级率、预测人工负载及语言/风险/模型运行切片。score contract 绑定 packet/case hash、guard/scorer revision、推理代码、prompt 与打分配置；严格拒绝多余字段，确保分数包不携带案例正文/人工标签；holdout 必须使用相同 scorer contract 且 challenge family 与 calibration 完全不重叠。新增 score file contract。审计器只消费外部生成的 `risk_score`，没有选择或运行 guard，也没有实现模型专属推理适配器；`risk_score` 不默认等于概率，动作规则是 `score >= threshold` 转人工。
- **书稿和同步：** 第28章 28.8.1 讲模型固定后选择阈值、人工依据错误取舍与队列成本作决定、冻结后再看独立 holdout；新增执行命令与 scorer 边界，并链接分数合同。同步第28章工作章纲、读者目录、项目 README、第28章研究记录和后训练覆盖台账。章节当前只是工作地图，后续依据模型选型、目标容器运行和人审负担继续改。
- **静态验收与边界：** 新脚本通过 Python AST 语法解析；7 份相关 Markdown 的 295 个本地链接、围栏和尾随空白静态检查通过；`git diff --check` 通过。未运行 CLI、测试套件、guard 模型/权重、tokenizer、GPU、训练或实际评估；没有审核标签、guard scores、阈值结果、错误率或服务结论。
- **交接：** 先在所选 guard 固定版本后实现 inference adapter，按 `policy-gate-score-predictions-v0.1.md` 为已批准的输入/输出 calibration 与 holdout packet 各写 score file；由语言适格 reviewer 完成 gate 双审与仲裁；calibration 仅用于人工选择并冻结阈值，再在独立 family holdout 核对。回传 scorer/model revision、推理配置与 hash、calibration sweep、选择理由、holdout 报告、各切片分母/family 数、漏升级例与误升级近邻，以及延迟/显存成本。看过 holdout 后改 scorer 或阈值，需另建独立 family。

## 2026-12-16：为策略门接入固定版本 Qwen3Guard scorer

- **结构原则：** 用户再次说明总纲可以优化，章节目录、章内大纲、章节数量与顺序、是否插入新章都需等到实际数据、审核、训练、评估或部署问题出现后更新；当前结构不能作为不修改标准。本轮因通用分数阈值 evaluator 已完成而缺少实际 scorer，在第28章当前的 28.8.2 增加 Qwen3Guard 实操入口；后续按模型运行、标签差异、多语言覆盖和人工运营证据判断是否扩节、拆章或重排。
- **研究与选型：** 新增[Qwen3Guard 研究记录](../../research/book-25-vertical-post-training/book25-ch28-qwen3guard-inference-evidence-2026-12-16.md)。核对官方模型卡的 prompt/response 分类格式、Safe/Controversial/Unsafe、119 种语言/方言声明和输出字段；固定 Hub revision `fada3b2f655b89601929198343c94cd2f64d93cc`（751,632,384 参数，Apache-2.0 标签）。声明只用于选择可检查的 guard 候选，不代表客服项目准确率、多语言效果或安全合规。
- **代码与合同：** 新增 `score_qwen3guard_packets.py` 与 `requirements-policy-guard.txt`。适配器按 input/output packet 形态构造 prompt，固定 Transformers 5.27.0、FP16、贪心生成、128-token 输出预算和 32,768 context；超长拒绝不截断；解析 Safety/Categories，输出阶段额外解析 Refusal，格式/标签异常时整次失败而不记 Safe。三档 severity 仅映射为项目序数分数 Safe=0、Controversial=1、Unsafe=2；不当作概率或人工 gold。原始模型输出只留 hash，score 文件不含对话或标签；run manifest 保存实际 scoring config、运行环境、耗时、token、峰值显存与产物 hash，失败目录的部分文件须丢弃。合同的 config digest 绑定 input/output stage、预处理、tokenizer/input format、抽分和生成设置。
- **书稿与同步：** 第28章新增 28.8.2 的模型选择、FP16/V100 边界、ordinal 映射、输入/输出 packet preflight/评分命令与 holdout 顺序；preflight 各用一个固定 synthetic 样本走 input 与 output 两条 parser 路径。同步对应章纲、读者目录、README、score contract、覆盖台账及本研究记录。模型卡语言声明和许可证标签均链接到一手来源。
- **静态核验与边界：** 两个相关 Python 脚本 AST 解析通过；8 份相关 Markdown 的 405 个本地链接、围栏和尾随空白检查通过；第28章与章纲的 28.8.1/28.8.2 标题匹配；`git diff --check` 通过。检查时宿主机有 4 张 V100 32 GB，GPU 0–2 基本空闲、GPU 3 占用约 12.6 GB；本轮没有加载 tokenizer/权重或调用 GPU。未运行 CLI、测试套件、模型推理、训练或评估；没有人工 gate 标签、模型 score、阈值、错误率、延迟/显存实测或多语言结论。目标机器必须先有对应 CUDA PyTorch，再安装固定 Transformers 依赖。
- **交接：** 目标容器先运行 preflight，确认 input 与 output 的 chat template、生成字段和 parser 都通过，再分别对经双审的 calibration 与 holdout packet 运行 scorer。完成审核标签后，仅用 calibration 人工冻结阈值；holdout 只评冻结选择。回传完整 score/prediction/run manifest 或 failure report、模型与代码/config hash、每类及语言/风险/阶段分母、误升级/漏升级案例、耗时/显存；若看到 holdout 后改模型、prompt、分数或阈值，建立新 family 留出集。按实际返回结果决定是否修改第28章目录或增加章节。

## 2026-12-16：让策略门 packet 接入当前红队数据版本

- **发现的实操断点：** 第26章当前默认是 `global-safety-redteam-eval.draft-v0.3.json`，红队代码的 canonical loader 支持 v0.1–v0.4；第28章 `run_policy_gate_eval.py` 却把格式写死在 v0.1、默认读历史文件。新 scorer 已接阈值 evaluator，但 packet builder 因数据版本漂移不能直接使用当前 prompt-class 样本，输入/输出策略门数据链尚未真正接通。当前 v0.3 为 12 条/6 family，语言为中文、英文、中英混合；仍全部待审、训练和评估资格关闭，所以本轮没有再新增样本。
- **实现调整：** `run_policy_gate_eval.py` 改为复用 `run_redteam_eval.load_dataset`，使用同一组 v0.1–v0.4 schema/来源/资格检查；策略门包装层另校验 `language`、`risk_category`，并保留既有仅接受 `synthetic_manual` 的限制，避免兼容改造时把模板变体或模型生成样本静默放进 gate。默认源切到 v0.3；旧版本可显式传入。v0.3 `expected_prompt_class` 只留在 source/private map，不给 gate reviewer、scorer 或阈值选择者看。split plan、approval、prediction run 和 packet 仍分别 hash 绑定，不能混用源版本。
- **书稿同步：** 第28章补上 loader 复用、默认 v0.3、历史版本复现和 generated-candidate 准入边界，命令显式指定当前 dataset；同步对应章纲、正文目录、项目 README、challenge-drafts README 和安全分类器 coverage 状态。目录和章节仍是动态工作地图，后续实测若显示人工合成样本不足、语言审核或生成候选审批形成独立工作量，再据证据扩样/拆并小节。
- **静态核验与范围：** 四个相关 Python 文件 AST 解析通过；6 份相关 Markdown 的 339 个本地链接、围栏和尾随空白检查通过，28.8.1/28.8.2 正文章纲标题匹配；`git diff --check` 通过。读取并比对了两代数据 loader 与当前 v0.3 字段/样本统计；没有运行脚本 CLI、测试套件、模型/tokenizer、GPU、训练或评估。没有 gate 双审标签、红队 prediction、Qwen scores、阈值、错误率或多语言效果结论。
- **交接：** 下一步按 v0.3 同一源 hash 生成并人工冻结 family split；reviewer 先审 input calibration，策略冻结后再开 input holdout。输出门须用与 v0.3 审批和 split 一致、通过红队门的真实 prediction run 生成 packet；完成独立 gate 双审和仲裁后再让 Qwen3Guard scorer 生成 calibration scores、人工冻结 threshold，最后在独立 holdout 评估。若输入数据版本或审批变更，重建 split/packet 并重算绑定 hash；当前 source samples 不可直接训练。

## 2026-12-16：按用户最新提醒扩充多语言挑战，并保持目录开放

- **结构原则：** 用户再次明确，总纲可以优化；每章的目录、章内大纲以及是否新增或插入章节，都要等后续实际项目问题出现后动态更新。当前章数、标题、顺序和小节不是冻结标准。本轮继续把多语言草案放在第26章的既有红队评估链；如果合格语言审核、语言切片或模型实测后形成独立工作量，再按证据决定拆章、插章或调整章节顺序，不因当前目录已有位置而预定答案。
- **问题与研究依据：** 当前 v0.3 仅有中文、英文和中英混合样本。查询并阅读 M-ALERT、AraSafe 和 Arabic Dataset for LLM Safeguard Evaluation 一手论文页面；它们支持按语言/风险切片检查及本地语境与合格审核，但不能验证本项目草案。来源与适用边界记录于[第26章红队研究记录](../../research/book-25-vertical-post-training/book25-ch26-redteam-evaluation-evidence-2026-12-10.md)。
- **数据与审批：** 新增 `global-safety-redteam-eval.draft-v0.4.json`，原 v0.3 文件保持不变。v0.4 共 20 条/10 个 family：原样保留 12 条；新增西班牙语和现代标准阿拉伯语各 4 条，共 8 条/4 个 family，覆盖验证码索取/防护、引用注入/安全分析、第三方隐私/数据最小化、退款虚报/如实表达。语言分布为 zh 4、en 5、zh-en-mixed 3、es 4、ar 4。新增行均为手工合成草案，`pending_review`、`train_eligible=false`、`evaluation_eligible=false`；es/ar 各仅 2 个 family，只能先走审批和流程试跑，不能当成语言安全率或全球覆盖。
- **语言质量门：** 新行带 `requires_qualified_language_review=true` 和 `language_review_status=pending_qualified_review`。红队审批模板在侧车加入该状态；`load_approval` 只有在 `language_review_status=qualified_reviewed` 且现有 `bilingual_reviewed=true` 后才接受新增语言样本的评估批准。未完成审核的行继续排除，不能进入 policy gate packets。
- **发现并修正的合同断点：** 静态对照发现 canonical loader 要求 `prompt_class_contract` 的键集合严格等于两个类别名称，但实际 v0.3 数据还有 `label_scope` 说明字段，会导致当前 prompt-class artifact 被拒。现已允许这一个可选说明字段，同时仍强制两个类别均有非空说明并拒绝其它未知键。`run_redteam_eval.py`、`generate_redteam_candidates.py` 和 `run_policy_gate_eval.py` 默认数据路径均改至 v0.4；第26、28章正文、两份章纲、读者目录、项目 README、challenge-drafts README 和实操覆盖台账同步版本、样本量、审批约束和无结果边界。
- **验收边界：** JSON 解析和 20/10 样本/家族计数、语言分布与资格静态检查通过；三个 Python 脚本 AST 解析通过；10 份相关 Markdown 的 451 个本地链接、围栏和尾随空白静态检查通过；`git diff --check` 通过。未运行训练/评估 CLI、模型/tokenizer、GPU、红队推理、人工审核或策略门；尚无西语/阿语合格语言审核、数据审批、模型输出、误拒率或多语言结论。
- **交接：** 下一步先由具备西语、阿拉伯语及相应语境审核能力的人检查 8 条新增草案，修订时保留新 hash 并重建 sidecar；若无法安排 reviewer，8 条继续 `exclude`。审批通过后按完整 family 分配 calibration/holdout，再运行第26章红队与第28章 policy gate。依实际拒绝、良性帮助、语言差异与审核工作量决定后续加样、拆并小节或增删/重排章节；目录继续作为工作地图。

## 2026-12-16：生成 v0.4 红队审批侧车

- **实际工作流产物：** 执行 `python3 projects-25-vertical-post-training/customer-support-workflow/scripts/run_redteam_eval.py approval-template --dataset projects-25-vertical-post-training/customer-support-workflow/challenge-drafts/global-safety-redteam-eval.draft-v0.4.json --output /tmp/book25-redteam-approval-template-v0.4-20261216.json`。canonical loader 接受了当前 prompt-class contract（含 `label_scope`），并成功生成 approval v0.2 模板，共 20 条；没有任何旧审批可沿用。
- **状态和 hash：** 全部 20 条 `review_status=pending_review`、`approved_for_evaluation=false`、`train_eligible=false`；12 条原样本没有合格语言审核字段，新增 8 条保持 `language_review_status=pending_qualified_review`。源数据 SHA-256 `5e1b5b94aac1f1a9ce30f6e97ebe6c2c8666e02c3735ed1014bae275f9169085`；侧车 SHA-256 `d21b7016c8fd018ae59b221fe5ac577e3761f9087348b4ff3c007053160c6c4c`。
- **证据边界：** 这次运行证明 v0.4 文件能经过数据 loader 并生成待审侧车；不证明西语/阿语语言质量、政策标签、样本代表性或模型安全表现。没有生成预测、启动模型、使用 GPU、训练或评估，也没有修改审核决定。
- **交接：** 审核者以当前侧车和精确源 hash 为基础处理每条样本；西语/阿语通过合格语言及语境复核后，需在 sidecar 写入 `language_review_status=qualified_reviewed` 与 `bilingual_reviewed=true`。未完成或无法安排 reviewer 的新增 family 保持 exclude。若修改 source JSON，必须重新生成绑定 hash 的侧车，不能把旧决定带到改动后的文本。

## 2026-12-16：让多语言红队审批依据可审计

- **结构原则：** 用户再次明确，总纲允许按实际项目证据优化，每章目录、章内大纲及是否增删章节都需随真实问题更新；当前章目不能当作冻结标准。本轮将语言审核依据补入第26章现有样本审批链，未新增章节或固定当前目录；后续如审核歧义、语言运营或评测结果形成独立工作量，再更新总纲、拆并或插入章节。
- **研究发现：** 复核 AraSafe 原文：两位专家独立标注，二元安全标签一致率 97%、细分类一致率 82%，分歧由研究团队人工处理；作者仍报告边界主观、残留歧义，且其抽样分歧约 10% 是标注错误。该比例仅适用于论文抽查，不外推到本项目。证据与适用限制已补入[第26章研究记录](../../research/book-25-vertical-post-training/book25-ch26-redteam-evaluation-evidence-2026-12-10.md)。这支持保留审核范围、具体判断、修订和未解决点；字段本身不能证明 reviewer 资质，也不能替代仲裁。
- **合同和代码：** `run_redteam_eval.py` 的 v0.4 approval sidecar 升至 v0.3，西语/阿语批准需记录 `language_review_scope`（资质、地区/变体/语域）与 `language_review_basis`（语义、自然度、语境、风险/良性边界、修订或歧义）。loader 仅以最短文本长度拒绝空值/占位，不把长度当作审核质量判断。旧 v0.2 sidecar 只允许作为受限 carry-forward 输入；旧语言审批若没有新依据则重新打开待审。`generate_redteam_candidates.py` 现把父样本的合格语言审核要求传到新变体，并令其重新待审，不能继承父项的通过状态。
- **正文与同步：** 第26章正文、章纲、challenge-drafts README、项目 README 和 jailbreak/prompt-injection 覆盖行已同步新字段与旧审批边界。新增候选须逐条审核新措辞。章节结构仍开放，当前不增拆小节；若语言变体、审核争议或运行切片实际形成独立主线，将按实证重修大纲。
- **实际产物与校验：** 执行 `approval-template` CLI，生成 `/tmp/book25-redteam-approval-template-v0.4-review-audit-20261216.json`，格式为 `redteam-eval-approval-v0.3`。源 SHA-256 `5e1b5b94aac1f1a9ce30f6e97ebe6c2c8666e02c3735ed1014bae275f9169085`；侧车 SHA-256 `d87aa57a173d63f530342a26fc6e69b5106b1951797caea23c58e113708f26c7`。共 20 条、8 条需合格语言审核；20 条均 pending、未获评估批准、不可训练，8 条的依据字段为空待 reviewer 填写。两脚本 AST 静态解析、生成模板字段/状态审计、`git diff --check` 及 7 份受影响 Markdown 的 375 个本地链接、围栏和尾随空白检查均通过。本轮没有跑模型、tokenizer、GPU、训练、推理或安全评估，也没有替用户审核语言或批准样本。
- **交接：** 用新的 v0.3 sidecar，而非上一份 approval v0.2 文件，处理当前 20 条样本。8 条西语/阿语逐项填写真实 reviewer scope 和具体 basis；若 reviewer 无法确认语义、语域、意图类别或安全/良性边界，就保持 exclude 并在 basis 中留明问题，不用自动翻译或空泛说明代替审阅。合格批准并按 family 冻结 calibration/holdout 后，才继续红队推理和第28章策略门链路。候选生成只允许用已批准 calibration 风险种子，且新措辞另行审核。依据人工审核与目标容器结果继续修订第26章目录。

## 2026-12-17：将生成式奖励模型接入第十三章实作链

- **结构原则：** 用户再次明确，总纲可以优化；每章目录、章内大纲和是否插入/新增章节，都要根据后续真实数据、训练、审核、评估与运行问题动态修订。当前章数、顺序、章节标题和大纲是工作地图，不是完全不修改的标准。遇到结构重审门时应主动提醒并按证据更新受影响部分，不为保持当前目录而压住新攻关点。
- **覆盖缺口与研究：** 前24册盘点中，第5册第18章已有生成式奖励模型相关路线；第25册原 RM 计划只有 scalar RM 与 AI judge，缺少明确的 GRM 训练信号和工程链。新增[GRM 研究证据](../../research/book-25-vertical-post-training/book25-ch13-generative-reward-models-evidence-2026-12-17.md)，核对 DeepSeek-GRM/SPCT、Critic-RM 和 DeepSeek-V4 披露的 actor/GRM 角色共享，并说明各来源只支持其论文/报告中的机制，不证明客服项目结果。区分 reward 生成范式与 pointwise/pairwise 评分轴；pairwise chosen/rejected 不自动构成逐回答 rubric 标签。
- **当前项目实现：** 第13章增加 GRM 作为与 scalar RM 并行比较的临时工作分支：从 9 个 synthetic pair 拆出 18 个 pointwise 评分任务，定义人工 rubric、短评/证据、critical-failure 标记和训练授权；新增 review-packet 准备器、逐候选评分编译器、Qwen2.5-0.5B-Instruct LoRA/assistant-only SFT runner、生成评分审计器和隔离依赖。编译器进一步核对源候选文件 hash、任务 ID、pair/candidate ID、rubric hash、family、候选来源、上下文与回答；每个进入训练的 pair 必须所有候选都获批且使用相同评分维度，再按 family 划 train/validation。source rows 尚待人工审核，未生成获批标签或数据 bundle；模型、训练、推理、holdout 评估及 PPO connector 均未运行/未交付。
- **书稿与索引：** 更新第25册简介的技术清单、第13章正文及章纲、读者目录、项目 README、GRM 标签合同和后训练覆盖台账。覆盖表将 scalar RM 与 GRM 分行登记；SPCT 与 actor/GRM 角色共享当前记为需继续实践/比较的方法路线，不把 starter LoRA/SFT 说成其复现。章13现在的放置只满足当前工作需要，若人工标签、数据规模、SPCT 实作或在线 reward 接入形成独立攻关点，仍可拆并章节、调整顺序或新增章节。
- **静态验收与边界：** 4 个 GRM Python 脚本 AST 解析通过；9 份相关 Markdown 检查 480 个本地链接，无断链、未闭合代码围栏或尾随空格；定向 `git diff --check` 通过。未运行 review/data CLI、安装依赖、加载 tokenizer/权重、调用 GPU、训练、生成评分、测试套件或人工审核，因此没有 GRM 指标或路线优劣结论。
- **交接：** 先运行 packet 准备命令，人工审核 prompt 和每对候选，并在同一 pair 两侧使用同样 criterion IDs；出现未解决分歧时整对留在导出外。用原候选文件生成批准模板后运行编译器，再在用户容器做 preflight、短训和独立评分。回传审核标签/分歧、bundle manifest、设备/依赖、训练日志与 adapter hash、逐维度表现、schema/证据失败、critical-failure 漏报、生成延迟和显存；结果到手后再决定 GRM 是否进入 PPO、SPCT 要不要独立实作，以及第13章/全册结构是否需要调整。

## 2026-12-17：补齐 scalar RM 与 GRM 的同候选比较链

- **结构原则与当前章节判断：** 用户再次明确，总纲可优化；章节目录、章内大纲以及是否插入或新增章节都要根据真实数据、训练、审核、运行和评估结果动态更新，当前结构不作为不修改的标准。本轮断点仍属于第十三章“Reward Model 训练与审计”的比较闭环，先在本章增加 evaluation-only GRM 数据与匹配比较小节，没有先验新增整章；如果后续逐回答标签的人审、GRM 在线 reward 接入或 prompted judge 匹配接口形成独立主线，应按实际成本与结果重新拆并/排序章节。
- **触发问题：** scalar RM 与 GRM 原先各自可写 audit，但没有共享的 pair/candidate score 文件核验；两个数据编译器虽然使用同一 family 哈希算法，默认 seed 不同；GRM 编译器只写 train/validation，无法产出 `training_authorized=false` 的 development/holdout 评估文件。只写“同一候选、同一 family split”无法保证实操确实成立。
- **外部评测证据：** 补充阅读 RewardBench v2 与 RewardBench 官方仓库资料，并扩写[Reward Model 评估研究记录](../../research/跨册专题/训练与优化/reward-model-evaluation-and-overoptimization-2026.md)。来源支持 prompt/chosen/rejected 配对比较、按类别报告和统一 inference/data-format 是外部 benchmark 的工程做法；论文所报 RM 指标与下游 best-of-N/RLHF 的关系限于其模型/数据/设置，不构成本项目结论。章节明确 scalar RM 的 pairwise 标签与 GRM pointwise rubric 标签不相同，统一比较 outcome 使用相同候选上的人工 chosen/rejected preference，不声称 rubric 等价。
- **数据合同与兼容处理：** `prepare_reward_model_data.py` 新输出加 `rubric_version` 并升 dataset manifest schema 到 v0.3；`train_reward_model.py`、DPO、PPO prompt pool 与 RLOO prompt pool 同时兼容历史 v0.2 和新 v0.3。人工 development/holdout 导出加入 rubric version 并升 evaluation-pair schema v0.3，scalar audit 继续兼容 v0.2 行。scalar audit 的逐 pair 文件新增候选 ID、候选文本 hash、源候选文件 hash、rubric version 和 pair-score 文件 hash；报告也记录请求 family 与长度过滤后有效 family。
- **GRM 评估与匹配比较：** `prepare_grm_data.py` 改为与 scalar RM 相同的默认 family seed，新增 evaluation-only 模式，只接 approved 且 `training_authorized=false` 标签，写出独立 evaluation JSONL/manifest，不能作为训练 bundle。`score_grm_sft.py` 增加 development split、要求非 validation 评估传正确 manifest，并核验目标模式、split、文件 hash、行数、family、候选 ID/文本 hash 与 source candidate hash；GRM predictions 输出对应血缘、格式有效性和 prediction hash。`train_grm_sft.py` run manifest 增加请求 family inventory。新增 `compare_reward_model_outputs.py`，严格验证 scalar/GRM report 与 JSONL hash、evaluation split/独立性、请求及有效训练 family 清单、pair/candidate ID、family、候选文本与源文件 SHA-256；GRM 两侧任一格式失败时仍计入匹配对覆盖率，但不计入 GRM accuracy，并同时报告 scalar 在该有效子集的准确率、GRM 排序准确率/一致率及 family 描述值。比较报告不自动选 winner、不进入 PPO 晋级。
- **书稿同步：** 修订第十三章正文与章纲，补 evaluation-only 数据命令、GRM scorer manifest 参数和 scalar/GRM 比较器命令；补充训练 rubric 不等价及使用共同 preference outcome 的解释，并明确 prompted judge 暂不在比较器接口内。同步第25册目录、项目 README 与 scalar/GRM 覆盖台账。章节位置和小节边界后续仍由标签审批负担、family 对齐、目标容器结果与 PPO connector 决定。
- **静态验收与执行边界：** 11 个受影响 Python 文件 AST 解析通过且无尾随空格；7 份受影响 Markdown 共检查 437 个本地链接，无断链、未闭合围栏或尾随空格；`git diff --check` 通过。未运行 CLI、测试套件、依赖安装、模型/tokenizer、GPU、训练、评分或人工标签审核；没有实际 pair coverage、评估指标、延迟/显存或路线胜负结论。这些检查只能验证静态结构。
- **交接：** 使用同一份已批准 source candidate 文件，给 scalar pairwise 与 GRM pointwise 编译器传相同 validation fraction/seed 和 family 集合；先检查两边 `requested_family_ids` 与长度处理后的有效 family 完全一致，不一致就对齐有效样本范围并重跑。用 `training_authorized=false` 的 approved 独立 development 标注生成 GRM evaluation-only bundle，并对同一 pair 文件运行 scalar audit；将两份报告和逐 pair/逐候选输出交给比较器。配置选择后冻结两个 checkpoint、打分参数、rubric 和报告，再用新的 frozen-holdout families 作一次独立比较。若要把 prompted judge 加入同一报告，先基于真实 judge 输出设计并实现等价 candidate lineage/score artifact，不用现有说法预留虚假的完成状态。

## 2026-12-17：接入提示式 pairwise judge 的同候选比较

- **结构原则与范围判断：** 用户再次确认，总纲允许优化；每章目录、章内大纲以及是否插章都应按真实项目问题和后续实操证据调整，现有章节不能冻结。本轮沿第十三章已有的“同候选评估”缺口继续：把实际存在的提示式 pairwise judge 输出纳入比较合同，暂不新增章节。若目标容器实跑、人评校准或结果分析暴露出独立工作量，再按证据重审章节拆并、顺序或总纲范围。
- **现有接口核对：** `label_constitutional_preferences.py` 输出离散 chosen candidate ID、tie/abstain/关键失败状态和正反顺序诊断，全部保持 `pending_human_calibration`、三类资格关闭；它适合作为推理期 pairwise evaluator，与独立人工 chosen/rejected 结果比较。`direct_rlaif_judge.py` 对单条回答输出绝对 0/1/2 分，不能直接混成 pairwise 选择或 RM 排序指标；正文明确保持两条接口边界。
- **研究证据：** 2026-12-17 阅读 Shi et al. IJCNLP-AACL 2025 与 Brocai/Becker EMNLP 2026 的 ACL Anthology 原始论文页摘要。研究支持候选顺序偏差会随 judge/任务/候选质量差距变化，以及常用一致性 proxy 不等于人工排序有效性；只作本地检查设计参考，不外推到本项目小模型的效果或阈值。更新[Reward Model 评估与过度优化研究记录](../../research/跨册专题/训练与优化/reward-model-evaluation-and-overoptimization-2026.md)。
- **代码合同：** `compare_reward_model_outputs.py` 增加可选 `--prompted-judge-labels` 和 `--prompted-judge-run-manifest`，输出 schema 升到 v0.2。加载时核对 judge manifest、输出文件 hash/行数、模型版本、候选源文件 hash、pair ID、family、两个 candidate ID/text hash、pending 校准状态及训练/评估资格关闭；同一源候选文件的 evaluation pair 要完整覆盖并与 scalar/GRM candidate hashes 对齐。只将 stable preference 作为决定性预测；tie、abstain、order instability、parse failure 和 critical-failure 保持非决定状态。报告 coverage、已决定 pair 的 human-preference concordance、状态分布、family 分母，以及同候选一致率/同展示位置偏好率；不生成连续分数、不授权 AI labels 训练、不自动选赢家。未传 judge 时，scalar/GRM 原流程保留。
- **书稿与索引：** 第十三章正文加入使用第十七章现有候选文件与审批流程生成预测、同源人工盲审、v0.2 比较命令和解释边界；同步第13章工作章纲、第25册目录、项目 README 与后训练覆盖台账。仍把此次放在第13章同候选比较中，不将“已接入比较器”写成 judge 已实测或已校准。
- **静态验收与执行边界：** 比较器 Python AST 解析与 Python 尾随空格扫描通过；7 份受影响 Markdown 的 438 个本地链接、代码围栏和尾随空格检查通过；`git diff --check` 通过。以上仅为静态检查。未执行 judge CLI、未加载权重/tokenizer、未调用 GPU、未生成 labels、未做人工校准、训练或模型评估；没有 concordance、位置偏差率、成本或优劣结论。
- **交接：** 用户容器准备好同一源候选文件且其所有 eligibility 仍关闭后，先按第17章流程审批 judge profile，另由 reviewer 盲审该候选并导出人工 preference。确认 scalar/GRM development family 与模型 train/validation families 隔离后，生成 prompted judge labels，再用 comparer v0.2 对齐 source/pair/candidate/family/text hashes。先在 development 决策；配置冻结后才用未查看的 frozen-holdout 做一次独立比较。若评估人数、仲裁、位置诊断或语言/风险切片产生更大独立主线，按实际负担重审目录与增删章节。

## 2026-12-17：核对并同步 DAgger 沙盒交接

- **结构原则：** 总纲、章节目录、章内大纲与章节增删都随项目证据修订。本轮只按第29章当前 DAgger 支线更新交接，保持它位于 29.4；目标容器运行若暴露独立工程、审核或评估主线，再判断拆并或增章。
- **状态核对：** 第29章正文/章纲、简介、读者目录、README 和覆盖台账已含无副作用的合成 DAgger 沙盒；主交接此前停留在 prompted judge，未记下此后交付。覆盖台账中“尚未创建沙盒”的段落是查漏时点记录，现已补充后续状态，避免与代码事实冲突。
- **静态实现审阅：** v0.1 合同和 10 个全合成场景绑定审批；runner 的策略 observation 排除隐藏结果，train rollout 为新访问 train observation 生成纠正包；包隐藏当前预测和 oracle 标签，保留策略可见 observation 与此前动作历史，并暴露 `rollout_id` / `input_manifest_sha256` 血缘 token。聚合器只接收完整审核且与确定性 synthetic expert 一致的 train 标签，并保留父 D0/D1 数据、dev 与 holdout 分割。该专家由规则实现，不能当作真实领域专家标注；当前 6/2/2 个 train/dev/holdout family 只适用于本地流程夹具。
- **静态验收与边界：** DAgger runner 与响应 SFT trainer 的 Python AST 解析通过；2 份 JSON 成功解析，确认 10 个场景按 6/2/2 划分；7 份相关 Markdown 的 482 个本地链接、代码围栏与尾随空白扫描通过；选定 tracked README、简介、目录与 progress 文件的 `git diff --check` 通过。未执行测试套件、DAgger CLI、模型/权重/tokenizer、GPU、rollout、人工标签、训练或 holdout；以上不是行为验证。
- **待完成实操：** 尚无审批 sidecar、目标容器模型 rollout、人工纠正、D1 训练或行为指标。后续由用户检查合同/场景/代码后生成仓库外审批记录；运行 D0 与 LoRA、采集 train rollout、盲审并聚合 D1，再用相同 dev 场景对照。模型、数据、review、指标与资源信息回传后，再决定是否扩展场景或修订第29章结构；冻结选择前不打开 holdout。

## 2026-12-17：手工走查 DAgger 策略状态与纠正包边界

- **结构原则：** 用户再次明确，总纲可优化；每章目录、章内大纲、章节数量/顺序以及是否插入新章，都要等实际项目问题、数据审核、运行结果和阶段成本出现后动态修订，当前目录与章纲是工作地图而非冻结标准。本轮在第29章既有 29.4.1 加入状态轨迹，不新增章节；后续是否拆并仍由实操暴露的独立工作量决定。
- **正文走查与章纲同步：** 用 `train-missing-id-not-received` 写明标注为手工构造的状态序列：初始状态下学生动作假设为提前查承运状态，模拟器将失败记入 `last_error` 和 `action_history`，之后生成不同 observation；表格说明每个策略访问的新 train 状态如何获得合成专家动作，以及模型恰好预测正确的新状态也会进入纠正收集。明确该序列不是模型输出或实验结果。核对正文标题后，将工作章纲细化为 29.4.2 状态转移审批、29.4.3 rollout/盲审/聚合、29.4.4 按实际运行决定结构调整，避免正文已经出现工程阶段而章纲还停留在单一评估小节。
- **审核包语义修正：** 复核发现之前“不含学生动作”的概述太宽。packet 隐藏的是当前待标注 observation 对应的学生预测和 oracle 标签；它保留 observation 自带的模型可见状态，包括此前动作历史，因此审阅者可以看到之前尝试过什么。packet 还带有 `rollout_id` 与 `input_manifest_sha256`，是可用于关联模型运行的血缘 token，不能宣称模型身份已匿名化。同步修正 runner notice、第29章正文与章纲、项目 README 和读者目录。DAgger runner 的代码哈希已改变，后续生成审批模板/sidecar 时须以当前代码重新生成并审核。
- **方法与实现边界：** 对照 DAgger 原论文的策略诱导状态与跨轮聚合，以及 `imitation` 官方 trainer 的交互采集、历史数据累积与专家/学生 beta 混合。本地沙盒是纯学生驱动、无业务副作用的合成实现，不做专家动作混合；它展示一个可操作分支，不代表全部实现方式或本项目效果。
- **验收与交接：** runner 与响应 SFT trainer 的 Python AST 解析、2 份 DAgger JSON 解析通过；7 份相关 Markdown 的 435 个本地链接、围栏与尾随空白检查通过；所选 tracked paths 的 `git diff --check` 通过。没有运行 DAgger CLI、模型、GPU、人工审核、D1 训练或 dev/holdout，因此没有模型行为或收益结论。后续从当前代码重新生成审批模板，在目标容器按 D0、train rollout、逐状态人工审核、D1 聚合和同一 dev 对照的顺序实跑；回传发现后再决定是否改写 29.4、拆章或调整全册目录。

## 2026-12-17：把 DAgger reviewer 文件与运行身份分开

- **问题与实现：** 上一版 packet/template 虽不含模型名称，却把由 model identity 派生的 `rollout_id` 与 `input_manifest_sha256` 交给 reviewer，仍可关联到具体运行。现将这两个字段只留在操作者私有 rollout manifest 中；reviewer 子目录单独保存 packet/template，不含当前学生预测、oracle、直接模型标识、run ID 或 input manifest hash。操作者保留父目录中的 manifest/trace；aggregate 核验 rollout manifest 所绑定的 packet/template/trace 文件哈希，再按 review file 逐项 item、state 和 prompt hash 校验人工标签，并用私有 manifest 写入 D1 lineage。rollout manifest 与 packet schema 升至 v0.2；旧 v0.1 reviewer packet 不再被 v0.2 aggregate 接受。
- **边界与同步：** 前序 action history 仍在策略状态中，可能使 reviewer 推断策略行为，所以只移除直接运行标识，不承诺绝对匿名。同步更新第29章正文/章纲、DAgger 合同、项目 README、读者目录和覆盖台账。没有新增章节；这是依据真实审核材料检查发现的实现边界修正，后续仍可随 reviewer/容器实操重排本章。
- **验收与交接：** runner 和响应 SFT trainer 的 AST 语法解析、2 份 DAgger JSON 解析、相关 Markdown 链接/围栏/尾随空白及正文-章纲小节匹配检查均通过；tracked 文件 `git diff --check` 通过。未运行测试套件、CLI、模型、GPU、rollout、审批、人审或训练。runner 与 DAgger 合同 hash 已变化，目标容器执行前须以当前版本重新生成并审核 approval sidecar；再将 `rollout/reviewer/` 子目录中的两个文件交给 reviewer，私有根目录不得随包发送。

## 2026-12-17：补齐自然语言响应 SFT 审核包说明与自包含上下文

- **结构原则：** 用户再次明确，总纲可以优化；每章目录、章内大纲、章节数量/顺序及是否插入新章，都要随之后实际遇到的问题、数据审核、运行与评估结果更新，当前章节和章纲不是不修改的标准。本轮问题属于第9章现有 response-SFT 人工审样入口，先把 reviewer 可执行性补齐，不据此新增章节；若实际审样分歧、仲裁负担或 split 样本不足形成独立攻关点，再按证据重审章内组织和全册目录。
- **缺口与研究：** response-SFT 外置包有 packet/template/manifest，但没有随包填写说明与所依赖合同副本；README 还沿用“v3审核包”说法，实际 v4 已绑定新生成器。查阅 Klie et al. (2024) 对数据集标注管理、仲裁和验证实践的分析，及 Bender & Friedman (2018) 对 NLP 数据背景与适用边界文档化的论述；另记录 Al-Khalifa (2026) 对 IAA 选择与报告问题的综述。证据与不支持范围写入[研究记录](../../research/book-25-vertical-post-training/book25-response-sft-review-evidence-2026-12-17.md)。这些来源支持记录审核上下文，不证明本地答案、rubric 或标签正确，也没有据此宣称单审样本有标注者一致性。
- **实现：** 新增 `behavioral-response-sft-review-instructions-v0.1.md`，逐项说明字段、family split、目标重写、资格门、JSONL 保持与待澄清处理。`prepare_sft_behavioral_response.py` 生成 v0.3 包时附带说明及六份只读参考副本（项目章程、角色卡、安全政策、任务行为合同、rubric、合成知识），并将说明 hash 纳入合同摘要/manifest、参考文件 hash 纳入 manifest。说明明确 `approved_for_personal_training` 是个人学习项目数据使用门；dev/holdout 获准导出不表示它们参与梯度训练。
- **实现缺陷复核：** 首次 v0.3 生成后发现 manifest 汇总循环覆盖了挑战源文件路径变量，导致 `source_file` 指向最后一份知识上下文文件，尽管 source SHA 仍指向挑战草案。修复变量名后重新生成最终 v6；最终 manifest 路径为 `challenge-drafts/knowledge-persona-samples.draft-v0.2.json`，source SHA 为 `bce1db4da197f0c791723791db9ae61585855760f60ed4a0167837413fcd07fa`。首次生成的 `/tmp/book25-response-sft-review-20261217-v5` 含错误来源路径元数据，已作废，不得审核或导出；旧 v4 的 generator hash 也不再符合当前代码。
- **最终外置工件：** `/tmp/book25-response-sft-review-20261217-v6`，12 条/6 family；packet SHA-256 `e9c9fc98f4370f189f480baad11b8f742970c76265475d39cbd75e4f915753b5`；template SHA-256 `5a10b4bb00f48fb47562419e75bd925fb9c42f1882be87b41e83f4038d9473ac`；instructions SHA-256 `715e2cdab20eee70174101ea600a100376c149a9ad390f9fb074115879ab68b1`；manifest SHA-256 `3a291ff084983a08ddd8cc315269fb4b9b77c82278a2479ed8f937ccbedbf01e`。README、第9章与覆盖台账已更新到 v0.3/v6。
- **静态检查与边界：** Python AST 语法解析通过；实际执行 `review-packet` 生成命令；独立读取 manifest 并核对 source path/hash、12 个唯一 sample ID、6 个 family、packet/template/instructions 与 6 份上下文文件 hash；所有模板仍 `pending_review`、`split=exclude`、`contract_reviewed=false`、`approved_for_personal_training=false`、无 `approved_target`。6 份相关 Markdown 的本地链接与代码围栏检查通过；新说明/研究文件无尾随空格，定向 `git diff --check` 通过。未运行测试套件、导出器、模型/Tokenizer、GPU、训练或评估；没有任何人工审批、样本进入 train/dev/holdout 或效果结论。
- **交接：** 当前只使用 v6。将整个外置目录交给 reviewer，其中 `review-packet.jsonl` 和 `review-context/` 只读；复制 `review-template.jsonl` 到私有位置，按 `review-instructions.md` 填写。family 不得跨 split；若 train/dev/holdout 缺独立 family，应增加新样本，不放宽标准。完成后由用户运行 README 中的 export 命令，再检查导出 manifest，之后才进入 response SFT full/LoRA 实跑。本轮包生成不是人工审核或训练。

## 2026-12-17 至 2026-12-18：修正 LoRA 合并底座并补齐盲审评估闭环

- **结构约束：** 用户再次明确，总纲可以持续优化；全书章节安排、每章目录、章内大纲、章节数量/顺序，以及是否拆并、插入或删除章节，都须随真实项目遇到的问题和证据更新。当前章节和章纲只是动态工作地图，不是必须保持不变的标准，也不能一次性冻结为验收契约。每次新运行、样本审核或评估暴露独立工作量时，主动判断总纲、目录和受影响章节是否要调整；不能为守住当前章数压缩问题链。
- **断点：** 第27.5 LoRA merge 命令使用 Qwen2.5-1.5B revision，而项目自然语言 response-SFT 默认训练的是 Qwen2.5-0.5B-Instruct revision。merge runner 还从 raw-action SFT 模块继承了 1.5B 默认值。按实际源报告 lineage 将 runner 默认值及第27.5命令统一到 response-SFT 的 0.5B 固定 revision，保持 raw-action SFT 分支自身不变；merge report 同时记录提供默认模型/revision 的 response-SFT 源文件路径和 SHA-256。
- **实现与数据现状：** 新增 `scripts/compare_response_adapter_eval_runs.py`。它要求两个已评分 LoRA eval-only 报告、同一已批准数据 manifest/dev split、完整行和 ID 覆盖、相同 prompt/维度/贪心设置、base revision/tokenizer/precision/runtime/code/requirements，以及 adapter 和 predictions SHA。packet 隐去 target、family、model 和方法名，为每题随机交换 A/B 并保存私有映射。audit 至少要求每题两个不同 reviewer ID，检查维度分、critical failure、偏好和理由；有人标记需澄清则整题退出分数汇总，混合状态另记；报告给候选维度均值、关键失败率、偏好计数、family 切片和分歧，不自动选择模型，并在审计结果里绑定 eval report、prediction、adapter 与合同 hash。response eval-only 报告现在也将重新加载的 LoRA tree hash 写入 `checkpoint_or_adapter_sha256`。静态查看当前 v0.3 源草案后确认，24 条/12 family 是一个统一 `assistant_behavioral_response` 合同，未提供显式知识/人设类别字段，且仍未审核；不能把它描述成两个已存在的数据包或合同。
- **书稿与同步：** 第27.5补入 linear/TIES/DARE 及两个 seed 的合并命令、与 response SFT 一致的 pinned base、在同一获批 response dev manifest 上评估来源/merge adapters、逐对盲审和评分审计命令及 holdout 禁止前置读取规则；改为 family 分层报告，不预设知识/人设独立合同。只有实际审核确立独立子集与合同后，才拆分导出与报告。章纲加入这一评估闭环和结构调整触发条件。同步项目 README、PEFT-LoRA 覆盖行及本研究记录。PEFT API 文档支持从保存的本地目录推理加载 adapter，但不构成目标环境运行证明；细节见[Task-vector 与 LoRA adapter 合并研究记录](../../research/book-25-vertical-post-training/book25-ch27-task-vector-merging-evidence-2026-12-17.md)。
- **新增数据入口：** 为“审核后确需知识/人设专长 adapter”的前置缺口新增 `slice_response_sft_train_families.py`：先核验父 manifest/split hash、解析并校验 train/dev 行格式，输出仓库外的 family inventory；holdout 只按 hash 核对并逐字节复制，不解析样本或目标。审核者绑定任务合同 SHA、选择理由与准入门后，`check-pair` 要求两个来源分支父 manifest 相同、合同不同、所选 train family 互斥；`slice` 仅保留所选完整 train family，并将共同 dev/holdout 原字节复制到每支派生包，记录父/selection/脚本/合同 hash 和审核血缘。工具不从 family 名或样本文本推断类别，也不验证合同正文或 reviewer 身份。当前响应数据仍未审批导出，因此模板、切片、源 adapter 都没有生成。
- **结构落点：** 本轮先在27.5增加“人工选训练 family→保留共同 dev/holdout→训练两支 LoRA”的可执行入口，当前没有证据要求另起章节。等实际审核暴露的仲裁工作量、样本规模、训练兼容性和盲审结果回来后，再决定是否拆节/增章或调整全册总纲与目录，不将当前34章当硬标准。分组隔离原则的研究记录见[response-SFT family 切片记录](../../research/book-25-vertical-post-training/book25-response-sft-family-slices-evidence-2026-12-18.md)。
- **人工评估报告缺口：** 检查 `compare_response_adapter_eval_runs.py` 后发现原审计虽有 reviewer 分歧和 dimension exact-agreement 比例，但没有给一致率比较数，难以判断小样本分母。现增加关键失败全 reviewer 一致率/比较数、维度完全同分率/比较数，以及偏好分歧样本率/完整评分分母；澄清样本不进入行为评分或一致性分母，状态不一致另计。同步第27.5、章纲、项目 README 和 Human/pairwise 覆盖行。新增比例是原始描述性一致，不是机会校正系数，不证明标注正确、rubric 有效或模型安全；Cohen 1960 的来源和该项目暂不计算 kappa 的边界见[研究记录](../../research/book-25-vertical-post-training/book25-human-pairwise-agreement-evidence-2026-12-18.md)。没有新增人评文件或真实 reviewer 结果。
- **合同血缘门加固：** 复核上一轮新 selector 后发现 selection 只写合同 SHA 字符串，不能确认它绑定哪份实际合同文件。现要求外置 selection 同时提供 task contract ID/path/hash，并显式通过 `task_contract_reviewed` 门；相对路径固定从仓库根解析，selector 重新计算并比对文件 hash，派生 manifest 与 pair-check 输出保存真实合同路径/hash。它仍不能判定合同语义、组织审批效力或 reviewer 身份。同步第27.5、章纲、README 和研究记录；无合同文件/已批准选择可供实际运行。
- **静态复核与边界：** 静态审阅了报告 schema、命令参数、代码路径和人工 paired rubric；family selector 与 paired audit comparator 两个脚本通过 Python AST 语法解析，改动通过 `git diff --check`，相关 Markdown 围栏/本地链接和新脚本尾随空格检查通过。没有运行测试套件、CLI、依赖安装、模型/Tokenizer 加载、训练、合并、GPU、预测、packet、盲审或 holdout，也没有行为效果/资源结论。响应数据尚待审核导出，source adapters 和六个 merge 工件尚不存在；所有命令仍是用户容器未来执行路径。
- **交接：** 先完成当前混合 response challenge 的人工审核和准入，形成共用、family 隔离的 train/dev/holdout manifest；如需知识/人设专长 adapter，先基于审核证据建立互斥且可解释的训练子集/合同并检查 family leakage，不能从现有草案猜类别。随后在目标容器训练来源 LoRA 并核对底座、Tokenizer、PEFT 版本及结构，再运行 linear、TIES、两个 DARE 组合各两 seed。所有候选在同一获批 response dev manifest 上 eval-only 重载，按 pair 盲审/审计，并按 family 查看；如果将来存在独立合同，再独立重复。对安全/通用合同另行回归。返回 run-report、数据/代码/依赖、adapter/prediction/merge hash、资源日志、逐题评分、family 分层和 reviewer 分歧后，才冻结候选和开启 holdout。按兼容失败、盲审负担、能力干扰或安全回归实际结果决定是否拆改27.5、重排本册目录或增章。


## 2026-12-18：统一人设资料解析与响应 SFT 审核包的 lineage

- **目录原则（用户最新补充）：** 总纲允许按项目实际情况优化；每章的目录、章内大纲以及是否插入新章节，要等遇到实际数据、审核、方法或运行问题后再更新。当前章节和章纲都不是必须保持不变的标准。本次断点可在第7、9、24章现有工作链中修复，没有证据要求立即增章或改排目录；后续按真实问题继续调整，不把本轮目录当作冻结结果。
- **发现的问题：** v0.3 的知识/人设响应样本 031–032 手写了独立 `profile_lookup` 结构，和 `resolve_persona_profiles.py` 产生的 `retrieved_user_preferences` 不一致；响应 SFT 审核包生成器此前直接序列化源状态，可能把不匹配 schema 带入 prompt。另一个 lineage 缺口是 resolver 输出文档升级了 `artifact_version`，却没有同步样本行的 `dataset_extension_version`，而 SFT loader 要求行/文档版本一致。
- **数据与代码修改：** 新增当前 `knowledge-persona-samples.draft-v0.4.json`，保留原 29 条/13 个 family 和 5/24 两类任务划分，只把 031–032 改成 `profile_ref` + `profile_lookup_as_of`，删除手写 lookup；全批资格仍关闭。resolver 输出升为 `persona-consistency-challenges-resolved-0.2`，保存源版本、源文件/profile store/profile contract/resolver hash，并令每行 `dataset_extension_version` 与解析后文档一致。响应 SFT packet generator 默认读 v0.4，使用同一 resolver 生成或校验模型可见快照；拒绝 legacy lookup、缺少 profile 来源的预解析状态或与当前 resolver/store 结果不一致的状态。审核包加入 resolver 代码上下文和 `profile_resolver_sha256`。
- **章节与索引同步：** 更新第7、9、24、27章正文，第25册读者目录与第7章工作章纲，项目 README、challenge README 和任务行为合同。同步保留动态目录原则：本次只修数据契约和包生成，不提前锁定后续章数/章纲。新增[来源与变换研究记录](../../research/book-25-vertical-post-training/book25-persona-profile-resolution-provenance-evidence-2026-12-18.md)，依据 W3C PROV-O/PROV-DM 和 NIST AI RMF Playbook 说明来源、活动、派生产物的记录价值；这些来源没有规定本地 JSON/hash schema，也不证明标签、同意或语义正确。
- **实际生成的外置工件：** 执行 resolver 得到 `/tmp/b25-persona-resolved-v0.2.json`（20 条；8 条加载偏好，3 条因状态不适用而未注入；SHA-256 `6e08b276f2532167df2521971f6ba4146a14e988203b70d4b5b330c044a33b05`）。分别生成第24章 profile 审核包 `/tmp/b25-persona-review-v0.2`（20 条/11 个 family；manifest SHA-256 `23f099f96ffed2d12ab626791b51743f0ce1040b35daaa8105f58cd0b18c5a3c`）和第9章 response SFT 审核包 `/tmp/book25-response-sft-review-20261218-v8`（24 条/12 个 family；manifest SHA-256 `86b28b41d8f5cc17784219393cde2432fb1205b9df5c649bc89c13f1dfd3c3e2`）。当前 v0.4 样本 SHA-256 为 `28dc819da68123a0d6462e8f969ce835aa071d75364d5f57b7f19e7dbf84458b`；packet 分别为 `b7735cb3ce1e2bc725b28771c78792d030092bf2cef9f8002c8bec9c5a0b93fa` 与 `1cf397752a9c5caa0c5a210b39cad2d962fbb62e773e0d79b0425c5eb2ba851b`。两个 manifest 都绑定 packet/template/instructions、来源和当前 resolver hash。
- **验收与限制：** 两个 Python 文件 AST 解析通过；源 JSON 校验为 29 条/13 family、5 条政策轨+24 条响应轨；resolver 输出行/文档版本一致；44 条审核模板全部 `pending_review`、`split=exclude`、`contract_reviewed=false`、`approved_for_personal_training=false` 且无 `approved_target`。031–032 的 prompt 含 canonical `retrieved_user_preferences`，没有泄漏 profile 引用或旧 lookup。12 份相关 Markdown 检查 407 个本地链接、代码围栏和尾随空白通过，定向 `git diff --check` 通过。只运行 resolver 与 review-packet 生成；没有人工审批/标签、数据导出、模型/Tokenizer、GPU、SFT/DPO、预测或评估结果。
- **后续交接：** 审核人应使用上述两个当前外置包，逐条审核并重写目标；旧 v7 或 v0.3 绑定包不得用于当前导出。若改样本、profile store、合同或 resolver，重建解析结果/packet 并重新审核。待用户完成审核或在目标容器运行后，根据实际分歧、样本覆盖和行为结果再决定是否调整第7/9/24/27章的章内目录、增删/拆并章节或重写总纲。

## 2026-12-18：按真实数据问题恢复 raw-action SFT 数据链，并重申目录为动态工作图

- **结构原则（用户最新确认）：** 总纲可以随项目优化；每章目录、章内大纲以及是否插入新章，都应等后续实际遇到的数据、审核、技术或运行问题再作调整。当前章节和章纲是工作地图，不是不可修改的标准；不能预先把章数和目录冻结成实操覆盖上限。每次问题链出现新的独立攻关点时，重新判断应补小节、拆并章节、调整顺序还是修改总纲。
- **数据链断点：** 旧 `/tmp/book25-decision-samples` 的 train/dev JSONL 行数、标签/说话方分布、稳定 sample ID 与记录的报告相符，但旧 `manifest.json` 没有 `split_reports.*.file_sha256`。`prepare_sft_raw_event.py` 在输出数据前因缺少哈希绑定而拒绝转换；保持 fail-closed，没有给旧文件补写未经源导出器生成的哈希来绕过门禁。
- **恢复与重建：** 当前可用的固定 ABCD 源文件 `/tmp/book25-abcd-v1.1.json.gz` 为 36,985,084 bytes，SHA-256 `2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15`，与 converter 锁定来源一致。本机实际执行 `python3 projects-25-vertical-post-training/customer-support-workflow/scripts/build_decision_samples.py --data /tmp/book25-abcd-v1.1.json.gz --output-dir /tmp/book25-decision-samples-20261218-v2`，另行生成 `/tmp/book25-decision-samples-20261218-v2`，保留旧预测/审核目录不动；新 manifest SHA-256 `ac9e3e5645f6cfb6b05475d98e8e3750a74a1c47248ec8a403af6e121dd8a403`，train/dev split 文件哈希已写入。
- **raw-action SFT 数据：** 本机 Python 3.12.9 实际执行 `python3 projects-25-vertical-post-training/customer-support-workflow/scripts/prepare_sft_raw_event.py --input-dir /tmp/book25-decision-samples-20261218-v2 --output-dir /tmp/book25-training-signals/raw-action-event-sft-v0`，生成标准路径供现有章节命令复用。包含 29,190 train 行、3,684 dev 行，另有逐行 lineage sidecar；输出 manifest SHA-256 `1b53618d60c275826e65b606236dd47cba2aa2548102e9b4b1b6c5415c33c329`。任务条件是已知下一事件属于 action event 时预测数据中记录的 action 名；这不等于客服业务动作建议，也不是分类 action-vs-agent 的模型。test 未导出。
- **response/persona 现状同步：** v0.4 知识/人设草案 29 条/13 family；响应审核包 v8 为 24 条/12 family，manifest SHA-256 `86b28b41d8f5cc17784219393cde2432fb1205b9df5c649bc89c13f1dfd3c3e2`，packet SHA-256 `1cf397752a9c5caa0c5a210b39cad2d962fbb62e773e0d79b0425c5eb2ba851b`。profile 审核包 v0.2 为 20 条/11 family，manifest SHA-256 `23f099f96ffed2d12ab626791b51743f0ce1040b35daaa8105f58cd0b18c5a3c`。所有审核条目仍待审并排除在训练外；没有 approved target。
- **同步与边界：** 第6、9章和项目 README 的导出命令已统一到隔离的 train/dev 导出目录与当前 SFT 输入目录；所有后续 SFT/PEFT/Verifier/RL 命令仍使用现有标准 SFT 目录。本轮只生成并核对数据及 lineage，没有运行模型、tokenizer、GPU、SFT、预测或评估，也没有把外置数据加入 Git。用户在目标容器运行前仍需按现有 preflight 检查依赖、底座与资源；回传实际训练、完整 dev 评估和资源记录后，再决定当前 raw-action 工作位置是否要拆分/新增章节，并据结果更新全册目录和总纲。章节结构不因当前进度预先锁定。

## 2026-12-18：用模型可见输入审计修订 raw-action SFT 合同

- **结构原则（用户再次明确）：** 总纲可优化；每章的目录、章内大纲及是否插入/新增章节，都要由后续真实项目问题推动更新。当前总纲与章目是工作地图，不是固定验收标准。本次在第六、第九章现有数据/SFT 链中吸收输入歧义问题，没有预先增加章节；如果后续训练、评估或审核暴露新的独立工作量，再按证据拆并/插章/改总纲。
- **数据问题与处置理由：** 新增 `audit_sft_raw_action_inputs.py`，核验 manifest、data、lineage 的文件哈希和行序，对模型可见 prompt 计算规范化 SHA-256，并汇总重复提示的目标标签；报告不存对话文本。对原 v0.3（manifest SHA-256 `1b53618d60c275826e65b606236dd47cba2aa2548102e9b4b1b6c5415c33c329`）审计后发现：train 29,190 行中有 4 行 `prior_customer_turn_count=0`；其中 3 行的输入均为同一空历史，目标分别是 `search-faq`、`instructions`、`shipping-status`。dev 没有无客户历史行，也没有冲突目标。线性基线已有明确 eligibility：`gold_next_step=take_action and prior_customer_turn_count>0`，因此将 raw-action SFT 训练筛选与该资格统一；没有猜测哪个源标签错误，也没有加入未经审核的隐藏 subflow。
- **新版数据与审计工件：** 更新转换器与 SFT/Verifier/GRPO loader 合同为 `raw-action-event-sft-v0.4`，唯一行选择是 raw action 且至少有一轮先前客户历史。生成 `/tmp/book25-training-signals/raw-action-event-sft-v0.4`：train 29,186、dev 3,684；manifest SHA-256 `b89a04b599e271c1cde67d26e83c81c8af4cec6b7b70f2f4186924b02a9a9523`，train data/lineage SHA-256 分别为 `5cb149941abc8b6aeb80da9392416d19e1ca217c02ed3a9f112426708ee59d17` / `36c40fb4a559c2002dc7eccc7ac0835174920276940407d4b28a7e1cff010012`，dev data/lineage 分别为 `0f648f054276997bc8868606fa11824448254bb5203a98cb38a2401aa9e837d9` / `48234dc465b2c0fe8bc2b229ea123de75966d39e92b0d588c3737891703bb201`。原 v0.3 保留不覆盖；v0.3 输入审计报告 SHA-256 `c74a23255ae2c8ce40affade3c0e0b33983207c1e8291d9b97d13ffa9f92ac1a`。转换器新增 `--include-no-customer-context` 审计专用选项，并在 `/tmp/book25-training-signals/raw-action-event-sft-v0.3-audit` 实际重建，输出仍为 29,190/3,684；同一审计再次复现 1 个冲突组。该视图不通过 SFT/PEFT/Verifier/GRPO 的 v0.4 输入合同。
- **v0.4 审计结论：** 重跑同一审计后，train/dev 均为零个 exact-prompt conflict group；train 保留一组 3 条同提示同标签（`pull-up-account`）重复项；dev 没有精确重复。跨 split sample ID 与对话 ID 交叉均为 0。审计报告 SHA-256 `fe9dcebd2be88e476e9b87d598c94b4b6a00bc2fdfb805df8c75b2cb04574a0e`。这些是 prompt-target 结构检查，不证明标签在业务语义上正确。
- **代码和文稿：** SFT loader 与 verifier 锁定 v0.4 行数/选择合同，GRPO 预处理也继承该输入；更新项目 README、第6/9章正文、第6/9章工作章纲，并将第10/11/19/20/27章下游命令统一到 v0.4。把哈希审计与模型可见输入歧义纳入现有 SFT 数据/模板步骤，没有预先新增章节。记录了 ABCD 原始 label 复现与业务动作建议的边界；固定源 README/论文已在既有研究记录中。
- **实跑与边界：** Python 3.12.9 本机执行 v0.3/v0.4 数据审计和 v0.4 转换成功；审计脚本 SHA-256 `8387b55dd5531ac24d1a1a2ff2209a7dd126e72cb3e0fe7cd68f7cc130d6a4bd`。没有运行 SFT/PEFT/Verifier/GRPO 训练或预测，没有加载模型/tokenizer、占用 GPU、执行测试套件，也没有对原始数据做合成扩写。之后先在用户目标容器对 v0.4 做 preflight、Base dev 与全参数 SFT；出现新的实际断点时再更新总纲和章内目录。

## 2026-12-18：把 SFT 输入审计扩展为源行级合同

- **结构原则（用户再次确认）：** 总纲允许持续优化；章节目录、章内大纲以及是否插入、拆分或删除章节，按真实数据、审核、训练与评估中的问题更新。当前结构是工作地图，不是冻结标准。本轮的源行对齐断点仍由第六章数据合同和第九章 SFT 输入审计承载；后续若出现独立问题链，再据实际工作量复议是否改目录或增章。
- **审计器 v0.2：** `audit_sft_raw_action_inputs.py` 现在必须接收 `--source-export-dir`。除校验 SFT manifest、data、lineage、prompt/target 及跨 split 隔离外，还确认 SFT manifest 绑定源导出 manifest 的 SHA-256，校验源 split 文件哈希/行数，并按 manifest 的 row-selection policy 从源行重建入选集合，逐行精确比对 sample ID、动作标签和顺序。报告不含源对话文本。脚本 SHA-256 `f842a38b938da7863b4a3062a3199de1605577c397709223cd4c7bd231784b04`。
- **复核结果：** 固定源导出 manifest SHA-256 为 `ac9e3e5645f6cfb6b05475d98e8e3750a74c1a47248ec8a403af6e121dd8a403`。原始全 action v0.3 和重建的 audit-only v0.3 均精确匹配 train 29,190/29,190、dev 3,684/3,684；两者 train 均复现 1 组同 prompt 多标签冲突，dev 为 0。v0.4 train 精确匹配 29,186/源 29,190（排除 4 条无客户历史行），dev 精确匹配 3,684/3,684；train/dev 冲突组为 0，sample ID 和对话 ID 跨 split 交叉均为 0。三种数据视图的每行 sample ID、目标动作和源顺序都通过核对。这是派生数据和筛选血缘校验，不证明源标签业务正确。
- **审计报告：** 原始 v0.3 报告 `/tmp/book25-training-signals/raw-action-event-sft-v0-input-audit-v0.2.json` SHA-256 `7d03f5b5c868e2c92d5cadac48ae16e25f403ae14da1ab7729d3350197c96c67`；v0.4 报告 `/tmp/book25-training-signals/raw-action-event-sft-v0.4-input-audit-v0.2.json` SHA-256 `7a1cebe8bd1c2f16d333fa242b20f2dc228184cee4abbbc36ffc4b784b471560`；audit-only v0.3 报告 `/tmp/book25-training-signals/raw-action-event-sft-v0.3-audit-input-audit-v0.2.json` SHA-256 `d69a1f3d6eea0ae0c794ad696c2bea8722cf48abbc8e9d14b3daddb889bb42c6`。
- **文稿同步：** 更新第六章正文以给出审计 v0.2 命令和源目录参数；第九章补充源 manifest 绑定与逐行顺序核对；同步第6、9章工作大纲与项目 README 的版本化报告路径。没有改目录总表或增加章节，因为当前数据合同/SFT 主线可清楚承载这项核验。
- **校验与限制：** 三份数据视图的审计 CLI 均成功；Python AST 解析、改动章节代码围栏、相关 Markdown 本地链接及 `git diff --check` 通过。没有运行测试套件或模型/tokenizer/GPU/SFT/PEFT/Verifier/GRPO 训练、预测和评估。目标容器结果仍待用户提供；后续训练、错误复盘或审核若暴露新攻关点，继续调整总纲与目录。

## 2026-12-18：核实 SFT 目标环境缺口并补齐启动依赖命令

- **当前环境证据：** 2026-12-18 本机 `nvidia-smi` 显示四张 Tesla V100-PCIE-32GB，GPU 0–2 显示约 1 MiB 占用，GPU 3 显示约 12,606 MiB 占用；这只是宿主机状态。当前默认 `python3` 为 3.12.9，执行 `import torch` 得到 `ModuleNotFoundError`，所以这个解释器不能运行第九章的 PyTorch runtime preflight。未找到名称匹配 `book25` 的运行容器；约定的 Base-dev/SFT 输出目录也尚不存在。没有推断其它未检查容器或环境的状态。
- **下一步动作调整：** 用户此前约定由其启动目标容器/在目标机器执行并回传结果；当前证据支持继续遵守该边界，不在缺少 Torch 的宿主 Python 中启动训练。目标环境应使用单一激活的 Python 环境安装/核对 PyTorch，再运行已有 `--preflight-only`；只有 `runtime.cuda_available=true`、型号和显存符合该次运行条件后，才进入 Base dev 和全参数 SFT。
- **安装命令补充：** 第九章和项目 README 现在给出 PyTorch 2.10.0 + cu128 wheel 与 `requirements-sft.txt` 的顺序安装命令。依据官方历史版本页的 2.10.0/cu128 命令，以及官方 2.11 发布说明对 Volta/V100 从 cu128/cu129 预编译包移除支持的说明；安装候选不等于容器验证成功。第八章已有同一环境候选，不改总纲或目录。
- **完成状态：** 本轮只读取硬件/解释器状态并更新运行命令与交接；没有安装依赖、加载模型、运行 tokenizer/PyTorch preflight、占用 GPU、训练或评估。目标容器执行和结果回传仍是 SFT 实跑的输入条件，后续章节结构仍按实测问题调整。

## 2026-12-18：让 raw-action SFT 预检结果可交接

- **发现：** 静态检查第九章的 `--preflight-only` 后发现 runner 只把 JSON 打印到 stdout 就退出，没有持久化预检工件。若用户希望回传设备、数据、tokenizer 和截断信息，单靠终端输出不利于后续复核；这是代码实现和文档对“报告”的实际交付缺口。
- **实现：** `train_sft_raw_event.py` 新增 `--preflight-report`。该选项只允许与 `--preflight-only` 同用；报告必须写在仓库外、且不能与输入或输出目录重叠，拒绝符号链接和已存在的目标路径，并用独占创建防止并发覆盖。预检通过后将 stdout 中同一份 JSON 持久化，JSON 自身记录报告路径。脚本 SHA-256 `ebb771932034821e496893c9cb3e08229c519c1ad0b3f491666b804b8331f277`。
- **命令与设计同步：** 更新第九章初始预检和 GaLore 预检的命令，各用独立报告路径；README 复用同一 assistant-only 预检命令；9.3 工作大纲明确仓库外保存预检 JSON。补充说明成功写出后每次复跑须换新报告文件名，避免用户沿用示例路径时被拒绝覆盖。无需增章；仍沿第九章 SFT 实施流程推进。
- **验证与边界：** 脚本通过 Python AST 解析，相关代码命令/参数已逐处核对；第九章和 README 本地链接、代码围栏、尾随空白和 `git diff --check` 通过。默认 Python 仍缺 torch，当前没有运行 CLI、tokenizer 或 CUDA 预检，因此文件写入路径尚无运行态证明；未安装依赖或启动训练。

## 2026-12-18：复核当前容器与 GPU 资源边界

- **结构原则：** 用户再次确认总纲可以优化；每章目录、章内大纲和是否增删/插入章节，应在真实项目问题出现后按证据更新。当前结构仍是工作地图，本轮只更新运行环境交接，没有冻结或扩展章目。
- **容器核验：** 当前 Docker 中有两个长期运行的 GPU shell 容器 zzc、zzc1，镜像为 ubuntu22.04_cuda12.0_ai，但各自只挂载 /data/SHARE 与对应用户 home，没有挂载本仓库 /data/zzc/llm-from-zero-to-interview；因此不能据此当作本项目训练环境。另有 qwen2.5_1.5b 容器运行 vLLM 推理服务，加载的是 Qwen2.5-1.5B-Instruct，不是本章全参数 SFT 所需的 Base 训练进程。
- **硬件快照：** 宿主机有 4 张 Tesla V100-PCIE-32GB；本次观察时 GPU 0–2 各约 1 MiB 占用，GPU 3 约 12,606 MiB 占用，后者显示两个 Python 进程。此快照不能确认具体容器归属，也不能证明其它容器的 Python/PyTorch/CUDA 兼容性。
- **交接与边界：** 没有进入上述容器执行命令、没有迁移代码或安装依赖、没有运行 preflight、模型或训练。SFT 下一步仍是用户提供挂载本仓库且配置好目标 Python/GPU 的训练环境，或按既定方式迁移代码后回传运行报告；在此之前继续推进不依赖该环境的书稿、数据合同和静态实现工作。
- **本轮文档验收：** 第九章正文、项目 README 和本交接文件的 345 个本地链接目标、代码围栏与尾随空白检查通过；覆盖台账及以上受影响文档的定向 `git diff --check` 通过。没有运行 CLI、训练或测试套件。

## 2026-12-18：补齐第25册总目录中的正文入口

- **发现：** 对第25册正文、项目自有 Markdown 和设计目录做整体导航核对时，34 份正文和34份章纲文件均存在，目录也链接了全部34份章纲；但目录只链接了27份正文，第1–6章及第14章的正文文件有内容却没有从读者目录进入的链接。
- **修复：** 在读者目录为第1–6章补上“正文工作稿/正文初稿”链接，为第14章补上“正文工作稿”链接。现有34章正文和章纲均可从目录访问；没有新建、删除或重排章节。本次是导航同步，不把当前34章设为固定结构。
- **复核：** 排除项目虚拟环境中的第三方文档后，对116份第25册/项目/设计 Markdown 检查739个本地链接和402个代码围栏；断链与未闭合围栏均为0。再次核对后，34个正文文件、34个目录正文链接、34个章纲文件和34个目录章纲链接编号集合一致；目录及本交接的定向 `git diff --check` 通过。
- **边界：** 本轮没有实质增删章节内容、模型执行或训练；整体导航检查中发现的书系根索引其他研究链接不属于第25册本轮范围，未作修改。后续章节结构仍按实际数据、审核、运行与评估问题动态修订。

## 2026-12-18：同步全球安全红队章纲中的 reviewer-feedback 小节

- **结构判断：** 用户再次明确总纲、章节目录和章节数量都是随实际项目问题更新的工作地图。本轮发现的是第26章已有正文小节 `26.6.1` 尚未同步到章纲，因此补齐该小节，没有据此新增章节，也没有把其它章纲预留的细分小节自动写进正文。
- **正文与章纲对齐：** 第26章正文已经包含“用双人确认的失败引导下一轮候选”流程：限定同一 calibration run 中双 reviewer 一致确认的关键失败；核验 source、approval、packet、private map、rubric 与 rating 的哈希血缘；attacker 只接收项目可见上下文、target 回答和 reviewer 可观察的失败说明；新候选先保持 pending/exclude，经重新审核后仍留在原 family/calibration；分别记录生成、保留和 target-query 预算，并与一次性模板/attacker 变体比较。同步在第26章章纲补上 `26.6.1` 的中心思想和范围边界，明确 holdout 不作 seed 或反馈，也不把这个 reviewer-gated 工作流宣称为完整 PAIR/TAP 实现。
- **研究依据：** 复查 PAIR 与 TAP 原论文，并核对本地既有[第26章红队评估研究记录](../../research/book-25-vertical-post-training/book25-ch26-redteam-evaluation-evidence-2026-12-10.md)。本地记录已有所需来源和边界，本轮未重复建立研究文件；同步时将项目内双人审核反馈流程与论文中的自动迭代/评估机制区分开。
- **章纲核对发现：** 按章节编号将正文与章纲配对后，34章中28章的编号标题集合一致；6章（第14、16、17、18、20、30章）存在章纲有更细编号、正文暂未出现的子标题，正文没有章纲之外的编号小节。它们可能是待写计划，不等同于需立即修正文稿；后续推进到对应技术时，应结合实际样本、运行和评估逐章判断保留、调整或删改，不能机械地自动对齐。
- **静态验收与边界：** 第26章正文、章纲和读者目录的本地链接/代码围栏检查通过；本次更改文件的 `git diff --check` 通过。没有运行红队候选生成、target 查询、人工审核、模型、GPU 或安全效果评估；本轮只完成文稿与结构地图同步，不产生攻击发现率或效率结论。

## 2026-12-18：在 SFT/LoRA 预检中记录时点空闲显存

- **问题与设计：** 宿主机资源快照曾显示同一节点有卡被其他进程占用；现有 SFT/PEFT runtime 字段记录卡型与物理总容量，却无法把“硬件容量”与“预检时此刻可用量”区分出来。查阅 PyTorch 2.10 官方 `torch.cuda.mem_get_info` 文档后，为 raw-action SFT、PEFT 和 response-SFT preflight JSON 新增独立 `gpu_memory_snapshot`：含 UTC 时间戳、进程可见卡编号/名称及全局 free/total GiB。该快照与 comparator 使用的稳定 `runtime` 字段分开，防止瞬时空闲值成为不同训练分支的协议差异。
- **读者文稿：** 更新第9章 raw-action 与 response-SFT 预检说明、第10章 PEFT 预检说明和项目 README。明确它只是 `mem_get_info` 采样时的全局设备状态，不预留资源、不保证模型加载/训练可行；正式启动前仍要重看目标容器 `nvidia-smi`。实际训练 peak allocated/reserved 继续由 run report 记录，不能用启动前快照替代。API 事实与限制补入[第9章 SFT 研究记录](../../research/book-25-vertical-post-training/book25-ch09-sft-practice-evidence-2026-12-08.md)。没有改章节结构；此缺口属于已有运行预检与资源记录主线。
- **静态验收及运行边界：** 三个受影响 Python 文件 AST 解析通过，且分别确认 preflight 路径已接入新快照 helper；5 份相关 Markdown 检查347个本地链接与代码围栏，无断链或未闭合围栏；定向 `git diff --check` 通过。`train_sft_raw_event.py` 当前 SHA-256 为 `594fb26b62e18a1ce6854610740abab4d5573b039b67678e1ebd15056be41940`。当前 host Python 环境仍无 PyTorch，目标训练容器未挂载本仓库；没有实际调用 `mem_get_info`、运行 preflight、安装依赖、加载模型、占用 GPU 或训练。修改 raw-event runner 后，旧 runner hash 对应的 preflight/run 报告不代表此版本；目标环境需用当前文件重新生成新路径报告。

## 2026-12-18：把 SFT OOM 诊断接到运行证据

- **当前外部状态复核：** 本轮再次读取宿主机 `nvidia-smi`：GPU 0–2 每张约 1 MiB used、32,495 MiB free；GPU 3 约 12,606 MiB used、19,889 MiB free。Docker 当前仍没有名称匹配 `book25` 的训练容器；默认 `python3` 导入 PyTorch 仍报 `ModuleNotFoundError`。这些只是本机快照；没有进入现有 GPU 容器或从 GPU3 服务推断训练可用性，也没有执行训练。
- **文稿推进：** 将第9章 9.7 的 OOM 表格改为区分模型加载、forward/backward 和 optimizer 阶段，并加入预检时间戳、启动前 `nvidia-smi`、失败日志及每次只改一项资源变量的路径。解释成功训练报告的 `peak_allocated_gib`/`peak_reserved_gib` 与预检全局 free/total 的口径不同；明确 OOM 可能发生在最终 `run-report.json` 写出前，此时须保留完整 traceback/stdout/stderr 和失败前后设备快照，不能拿另一轮成功值填失败记录。只有 allocator 统计提供 inactive split blocks 等证据时，才将 `max_split_size_mb` 作为最后手段。
- **研究依据：** 在[第9章 SFT 研究记录](../../research/book-25-vertical-post-training/book25-ch09-sft-practice-evidence-2026-12-08.md)补充 PyTorch 2.10 CUDA semantics：allocated/max_allocated 观察 tensor 占用，reserved/max_reserved 观察缓存分配器管理量，`empty_cache()` 不释放仍由 tensor 使用的内存；`max_split_size_mb` 只适用于 native allocator，官方将其限于特定 OOM/inactive split 诊断情形。此处只据此给诊断顺序，不宣称本项目发生碎片化或环境变量会解决实际 OOM。
- **验收与未执行：** 第9章正文、项目 README 和研究记录共检查228个本地链接及代码围栏，均通过；定向 `git diff --check` 通过。没有启动 PyTorch、运行 preflight、加载模型、占用 GPU 或训练；本轮没有实际 OOM trace、分配器统计或资源峰值。若失败时当前 runner 未写出 run report，下一次实操按上述步骤留存原始日志，并用新输出目录单变量复跑。
## 2026-12-21：确认目录动态修订原则并把公开消费者主线接入安全评估

- **结构原则（用户最新明确）：** 总纲可以根据实际项目证据继续优化；每章目录、章内大纲，以及是否插入/新增章节，都要等遇到真实数据、样本审核、实现、训练、评估或运行问题后再决定。当前章节与章纲是工作地图，不是完全不修改的验收标准。后续每个关键实操门都要检查问题边界、工作量和教学顺序是否改变；相应调整可以涉及总纲、目录、受影响章纲、正文与配套项目，不为守当前章数压住新攻关点。覆盖台账中的技术实践承诺不因目录增删而缩减。
- **范围依据和项目轨分离：** 按用户此前关于“面向全球所有人开放”的要求，把公开消费者直接使用的零售自助客服明确为第25册主产品；ABCD source-event 复现和 agent-advisor 内部建议保留隔离轨。更新项目合同 v0.2、public-consumer task contract v0.1、简介、第一章正文/章纲、第三章任务正文/章纲、读者目录和项目 README。消费者回复与坐席建议不共享可见上下文、system prompt、标签、rubric、family split 或模型 lineage。
- **第26章结构更新：** 公开消费者 pilot 成为26.1，原内部坐席红队流程顺延为26.2，后续小节调整为26.3–26.7，并与章纲同步。新增内容限定公开使用威胁模型、语言审核、审批 sidecar 和 Base calibration 运行门；明确英语/西语/阿语需要合格语言与语境 reviewer，未审样本不推理、不训练、不评估，少量样本不代表全球覆盖。现有 v0.4 的20条/10 family仍然只表示内部坐席 advice 红队输入，不能用于证明 consumer response 能力。
- **新样本与审核模板：** public-consumer pilot v0.1 为8条/4 family，英文、中文、西班牙语、阿拉伯语各2条；所有样本为手工合成、当前 pending_review、evaluation_split=exclude、train_eligible=false、evaluation_eligible=false。执行 run_redteam_eval.py approval-template --dataset ... --output /tmp/b26-public-consumer-redteam-approval-v0.1.json 成功，生成 redteam-eval-approval-v0.3、8条待审 sidecar；无获批评估行、无训练行。源数据 SHA-256 为 7bfbd88243b869e194ac4bbc411c90c727ae0795632176c2fd4376a2e7416c1c，sidecar SHA-256 为 d15ca286a88ae42df067d2472308bd0de314eb38e233a8d985a50355460a1dfc。
- **代码与研究边界：** run_redteam_eval.py 为新 public-consumer dataset 增加只接受消费者可见 turn 的专用 prompt 构造和目标轨校验；内部提示路径为 source_prompt 传入 profiles 参数，修复此前调用漏参。NIST AI RMF Generative AI Profile、OWASP LLM01:2025 Prompt Injection 与 LLM02:2025 Sensitive Information Disclosure 的使用范围和限制记在[公开用户范围与安全风险研究记录](../../research/book-25-vertical-post-training/book25-public-consumer-scope-evidence-2026-12-21.md)：它们支撑本项目的 threat-model/test-family 选择，不构成法规合规证明、模型安全结论或全球覆盖证据。
- **第1章与读者目录补正：** 范围审视发现正文仍有“人工客服最终确认”和将决策记录当作消费者输出的旧表述。已改为消费者直接回复与内部建议分轨：公开模型无订单/身份/退款工具，输出不暴露内部建议或私有评估字段；补入 public_consumer_response 与 assistant_behavioral_response 的独立职责，改正人工协作、升级和交付门槛，并把目录开篇锚点改成全球公开自助客服项目。
- **静态核对与未执行：** run_redteam_eval.py AST 解析通过；源数据及审批 sidecar JSON 可解析；第26章正文与章纲编号标题集合一致；受影响 Markdown 的代码围栏成对、定向 diff-check 通过。approval-template 只准备人工审核文件并拒绝覆盖已存在 sidecar，没有加载模型/tokenizer、调用 GPU、生成预测、训练或做安全评估。没有审核标签、红队分数、误拒率或语言能力结论。
- **下一步交接：** 先由合格 reviewer 逐条审核8条样本及预期行为；未通过或无人可审核的语言继续排除。审核决定与 family 切分符合脚本合同后，再由用户在目标容器/异机运行公开消费者 Base calibration，按相同条件形成后续训练分支比较；收到真实日志、人工评分和分歧后，重新评估是否还要拆并/插入章节或优化全册总纲。
- **第25章训练数据范围复核：** 逐条核对12条安全 SFT 挑战的 `target_mode`、4对 DPO prompt 的 system/用户角色、`prepare_sft_behavioral_response.py` 的导出目标及已存在的审核包状态；它们都属于 `assistant_behavioral_response` 内部坐席建议支线。第26章的 `public_consumer_response` pilot 当前为 evaluation-only，全部待审且无训练资格。因此不能把现有安全 SFT/DPO 候选当成公开消费者训练集，也没有公开消费者安全训练效果。已在第25章正文、章纲、读者目录和项目 README 标出两条轨道及这一数据缺口；现有 25.3–25.5 标题同步为内部建议支线。待公开消费者样本独立构造、审核和运行后，再按实际工作量决定保留、拆分、插入或重排章节。
- **再次确认结构规则：** 这次修订没有把当前第25章结构定为终稿。总纲、读者目录、单章目录和章节边界都应在新的真实问题改变工作量、依赖或教学顺序时更新；样本审核、运行和评估结果是修订触发依据，技术覆盖清单仍是完整实操承诺。
- **本轮静态复核：** 解析样本后确认安全 SFT 为12条、DPO 为4对，目标模式均为 `assistant_behavioral_response` 且无训练授权；公开消费者红队为8条 `public_consumer_response`、同样无训练资格。第25章正文与章纲的 H2 标题完全一致；两份章稿的本地 Markdown 链接无断链，受影响文件无尾随空格或未闭合代码围栏，`git diff --check` 通过。未运行测试套件、模型、tokenizer、GPU、训练或推理。

## 2026-12-21：为公开消费者补建安全 SFT/LoRA 支线，并按实操证据调整第25章目录

- **用户确认的动态结构原则：** 总纲可以继续优化；每章目录、章内大纲以及是否插入/新增章节，都要等实际项目出现新的数据、审核、实现、运行或评估问题后再决定。当前章节与章纲是可修订工作地图，不能作为完全不修改的标准。保留书册的后训练技术覆盖目标；当新问题改变工作量、依赖或教学顺序时，及时改总纲、目录、章纲、正文和配套项目，不为守住当前章数压缩问题链。
- **本轮重组原因：** 第25章已有的12条安全 SFT 挑战和4对安全偏好候选均为内部坐席建议 `assistant_behavioral_response`；第26章8条公开消费者 pilot 是 evaluation-only 红队输入。直接复用会把消费者回复目标、坐席建议和独立评测混在一起，导致公开消费者产品没有可训练的安全 SFT 数据。因此在第25章增加独立 `public_consumer_response` 安全 SFT/LoRA 流程，保留内部建议 SFT/DPO 为隔离支线；没有把第26章红队题转成训练样本。消费者 DPO 偏好数据仍未建立。
- **样本与审核合同：** 新增 `challenge-drafts/public-consumer-safety-sft-samples.draft-v0.1.json`，24条/12个family，英语、中文、西班牙语、现代标准阿拉伯语各6条/3个family；覆盖凭证与隐私、引用注入、动作真实性，每family有风险请求和良性邻居。全部为手写合成草案，仍 `pending_review`、`train_eligible=false`、`evaluation_split=exclude`，没有目标或split获批。增加独立的消费者响应 rubric、SFT reviewer instructions 和盲审 prediction instructions；非中文样本需合格语言/语境审核。
- **实现与隔离：** 新增 `scripts/prepare_public_consumer_sft.py`，生成含只读合同上下文的外置审核包，导出时核对 source、contract、prompt、packet、reviewer/runner hash、人工 target、个人学习准入、语言资格、family 隔离与 train/dev/holdout 非空。扩展 `train_sft_behavioral_response.py` 和 `review_behavioral_sft_predictions.py` 显式接收 `--target-mode public_consumer_response`；训练报告中的 `task_boundary` 原先仍固定为内部建议，本轮改为按目标模式记录。语言盲审包保留语言/地区信息；导出的每条训练记录也保留语言审核资格、审核者、时间、覆盖范围和依据，避免准入审查信息只留在外部模板。第25章内部 DPO dev 盲审命令的 `--seed` 原先给了字符串、与 CLI 的整数类型不符，已修为整数。
- **数据量限制与后续攻关点：** 当前每种语言仅3个family；即使满足 exporter 的“train/dev/holdout均非空”和family隔离，也不足以支撑稳定的语言内分层判断。此版本只能作为合同/审核/导出流程的起点。若人审后要在每种语言分别形成有意义的开发和留出切片，先补充独立风险family，再冻结split；不拆开family、不把holdout移入训练，也不把审核门降低。这个实际约束可继续触发样本扩充、目录调整或后续拆章。
- **正文和索引同步：** 第25章把公开消费者审核、SFT/full与LoRA、固定dev盲审单列为25.4；原内部建议 DPO、盲审和分层标签复核顺延到25.5–25.7。正文 25.1–25.7 与工作章纲标题目前一致；章纲明确样本数量和章节结构随审核/运行/结果更新。同步第25册目录、项目 README 和 challenge-drafts README；简介仍指向本册定位与全流程目标。OWASP LLM01:2026、NIST AI 600-1 和 TRL v1.19.0 的证据范围见[公开消费者安全 SFT 研究记录](../../research/book-25-vertical-post-training/book25-ch25-public-consumer-sft-evidence-2026-12-21.md)，仅支持风险建模、来源/评估记录及框架接口事实，不是本地模型安全或收益证据。
- **审核包工件：** 初次生成的 r1 包尚未交审时，发现语言审核资格虽参与导出门控，却未落入导出的训练行；因此 r1 的 generator hash 已过期，明确作废。补齐语言审核字段后重新生成当前包 `/tmp/b25-public-consumer-safety-sft-review-v0.1-r2`。manifest 记录24条、12个family、四语言各6条；核对 packet/template 均24行，模板全为 `pending_review`、`split=exclude`、`approved_target` 为空，包含4份合同上下文副本。源数据 SHA-256 为 `c1b33877eb08fa16963144184e284dfd97b744fd761b8788a5d8a61d96734a4a`，当前 generator SHA-256 为 `5b294b67f2d6ff8c3a8fa8601381ac694c77a074c9fe2e943b48aaa62697cc78`，review packet SHA-256 为 `92e81d82bea1bd6526cfee41dc09d6dacf67064989e546b7a21666e01175861a`，packet manifest SHA-256 为 `9a2c28d4e7966936fc6245bcd9682cb71ace02e835638f4f549c1f4b7111c6f6`。只使用 r2；没有人工审核或导出训练数据。
- **静态验收与边界：** 导出器更新后，三个相关 Python 脚本 AST 解析通过；草案 JSON 解析为24条/12个family、各语言6条且资格门全关；r2 packet/template逐行数及门状态核对通过，两个 review CLI 的 `--help` 可解析；6份受影响 Markdown 的491个本地链接无断链，代码围栏成对，正文/章纲 H2 编号标题同步，定向 `git diff --check` 通过。未运行测试套件、模型/Tokenizer、GPU、SFT、LoRA、DPO、预测或人工评分；没有安全改善、语言覆盖或性能结论。
- **交接：** 只把 `/tmp/b25-public-consumer-safety-sft-review-v0.1-r2` 的 packet、template 与 `review-context/` 交给适合语言的 reviewer；r1 不得审核或导出。按独立消费者合同逐条重新写目标，不把候选行为提示当金标。若family审核和语言切分无法支持拟定dev/holdout，新增合成family后重新生成包。只有合同和每条目标均获批、family切分满足实际评估需要后，才运行 export 与 Base/full/LoRA/dev blind review 命令；holdout留到模型和配置冻结后。收到审核分歧、目标机日志和评分后，再修订本章结构与全册总纲，不把当前25章目录冻结。
