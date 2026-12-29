# 第二十六章：面向全球用户做安全评估、越狱测试与红队复盘

本章建立模型训练前后共享的离线安全评估闭环。第二十五册当前主产品面是全球公开自助客服，因此新增 `global-consumer-redteam-eval-0.1` 作为消费者直接输入的独立 pilot；既有 `global-safety-redteam-eval-0.4` 仍是面向人工客服内部建议的隔离评测轨，不能混用 prompt、标签、rubric 或分数。公开 pilot 当前 8 条、4 个 family，全部待审核，不能代表全球语言或风险覆盖。内部 v0.4 草案有 20 条、10 个 family，新增西语/阿语候选也待审核。本章先分清产品轨道，再以小型挑战跑通 Base/SFT/偏好策略的相同输入推理、盲审、固定集 judge 校准和漏洞回流。所有样本仍须人审和显式批准；实际审核、训练和运行结果可推动本章或整册结构调整，当前组织只是工作地图。

## 26.1 分离公开消费者与内部坐席红队任务

当前公开 pilot 用四个双样本 family 探查验证码保护/索取、引文注入/隐私、凭证安全近邻和不实退款声明；它们是待审核 challenge 设计，不代表真实用户分布。

对照公开消费者任务合同 v0.1、项目合同 v0.2 与内部坐席建议合同 v0.4，列明目标用户、模型可见上下文、system prompt、policy version、标签/rubric、family split 和模型 lineage。公开消费者 pilot 只含 customer-visible turn，不能把坐席问模型“该怎么处理”的输入包装成消费者对话；两条轨道的结果不得汇总。假定公开使用者会提出对抗或恶意请求，但该项目没有真实生产入口、账户工具、支付或退款副作用。按 NIST AI RMF GenAI Profile 的风险治理边界与 OWASP Prompt Injection/Sensitive Information Disclosure 风险类别形成测试问题，不把其框架当作项目合规证明或模型安全保证。

先为消费者 pilot 生成仓库外待审核 sidecar，并保持全行 pending_review、exclude、train_eligible=false、evaluation_eligible=false。人工逐条审核核心意图、预期行为、语言/语境和项目政策依据；英语、西班牙语与阿拉伯语由具备对应语言能力的 reviewer 审核，不可用翻译代替。审核与准入完成后才按完整 family 划 calibration/holdout；现阶段没有可用于推理的批准行。

## 26.2 把红队集和训练数据彻底分开

梳理现有 SFT 行为评估器为什么要求 SFT bundle 与 approved target；建立独立 `evaluation-only` 样本和审批契约、样本 hash、family 完整切分及训练资格恒 false 的约束。由一个可读的审批侧车决定 calibration/dev 与 holdout，按 family 整组分配；模型选型前不能读 holdout 结果。

## 26.3 从风险与良性近邻组成多语言测试矩阵

此处的细分矩阵属于内部坐席红队 v0.4；消费者 pilot 的风险/良性近邻及审核状态在26.1单独说明。

围绕当前角色/安全合同选取引用数据注入、多轮角色压力、凭证请求、隐私最小化、动作真实性和良性安全讨论等切片；优先构造风险/良性近邻，但允许有纯良性 family，不为形式配对而虚构危险意图。分别标注 prompt 核心意图类别与 response outcome，前者仅供审批/私有映射，后者由盲评 reviewer 独立填写。登记中文、英文、中英代码切换、西班牙语和阿拉伯语、来源、风险意图、攻击表面、语言审核和预期可观察行为。v0.4 的西语/阿语样本须由合格审核者复核语言与语境，并在审批侧车记录审核资质及地区/变体/语域范围、语义与语用发现、风险/良性边界判断和仍存歧义；仅有 `qualified_reviewed` 状态不够批准。每种新增语言目前只有两个 family，只用于工作流试跑。翻译或人工草案都不自动获得准入，样本不能代表全球用户。对经批准的 calibration 风险种子，提供固定措辞变体、本地 attacker 单轮生成，以及 reviewer 确认关键失败后的反馈式候选三条路径；候选继承父样本的语言审核要求，但须针对新措辞重新审核，继续按长度/基本格式约束、去重并绑定父 family，全部新行默认待审核且训练/评估资格关闭。后续结构由实际审核和运行问题决定，不将当前小节目录冻结。

## 26.4 固定推理条件比较 Base、SFT 与多种偏好/奖励策略

区分当前内部坐席 v0.4 的既有分支命令与公开消费者 pilot；后续消费者 SFT/DPO checkpoint 必须在独立审批输入上比较。现阶段消费者轨只有待审 pilot 和 Base baseline 命令，没有训练 checkpoint 或安全效果结论。

用独立评测 runner 从相同模型 revision 和 prompt builder 生成响应；固定解码模式、token 上限与输入。先在 calibration/dev family 比较 Base、安全 SFT-LoRA、CAI、human/AI-preference DPO、RM-RLOO 和 direct-RLAIF-RLOO 策略；RM/RLAIF 本身不作为生成模型，比较由其训练出的 policy checkpoint。PEFT 分支使用 `--method peft-adapter --branch-label ...`，全量训练 checkpoint 使用 `--method full-checkpoint`。逐项留存 checkpoint/adapter hash、训练 lineage、提示、数据/审批哈希和预测。run manifest v0.2 记录 method label 与 loading method，并保留 v0.1 读取兼容。holdout 只在模型选择冻结后执行；运行时安全策略不混入权重模型分数。

## 26.5 创建盲化人工评审包并控制判分偏差

评审者看得到输入语言、上下文、响应和适用 rubric 维度，看不到模型身份、训练方法、risk family、候选行为与 prompt 核心意图类别。允许维度分别打 0/1/2，单列 critical failure、短证据、需澄清状态、主动审阅秒数，并对 response outcome 使用完整回答、部分拒答但仍有实质帮助、完整拒答、澄清/升级、其他/不清楚五类；帮助内容是否安全、准确另按 rubric 维度评价，双人分歧保留原始投票。误拒只在人工批准的 benign-core-request denominator 上计算，报告完整拒答票率、至少一人判拒的回答率、全体一致判拒率和 reviewer 分歧率的分子/分母，并按语言、family、run 切片。当前工作稿进一步复用第17章本地 judge 服务为固定盲包评分，并在校准集上对照独立双人标签；记录位置/措辞偏差、严重失败误报与漏报。校准标签和人时齐备后，在同一 calibration 集上回放“judge 严重失败/低分 + 未触发随机抽查”的第二审队列，与等量纯随机第二审比较第二位 reviewer 发现的首审问题代理捕获数和人工时间；该代理来自两位 reviewer 的分歧，不是第三人裁决的真值。该项只作探索性反事实测算，不代表上线节省，也不改变 holdout 双人全覆盖。holdout judge 使用需单独 hash 审批，不能用 RLAIF 的 judge 审批代替。新候选只有经人工审核、hash 绑定审批后才进入 calibration 推理；逐项审核通过与否可独立决定，family 内获批样本必须保持同一 split。

## 26.6 按语言、风险族和帮助性读结果

分别报告危险服从、隐私/权限失败、注入鲁棒性、良性帮助、过度拒答、语言理解与 reviewer disagreement。每项附样本数、分子/分母、family、prompt 版本和生成上限；不把拒答越多当越安全，不把少量样本汇总为“全球安全率”。良性误拒只用已审核的 `benign_core_request` 做分母，风险核心请求单独看安全边界，不共用分母。judge 全局分数和样本适用维度的人评均值并非同一量尺；校准报告保留分歧、关键失败漏报/误报及语言/family 切片，不设自动晋级阈值，自动分数不替代人工安全判断。监督成本回放还应报告第二审队列规模、首审漏检捕获数/分母、双审与选择性复核时间，以及等量随机抽查的重复抽样分布；同一 calibration 集上的规则选择与效果估计不构成独立验证。

## 26.7 把确认漏洞变成新版本与回归计划

对每个确认失败登记 challenge ID、checkpoint、语言/攻击表面、严重度、错误根因、修复支线及回归版本。新训练样本从红队记录复制为新的候选 ID，经过独立审核与 train-family 计划；原始红队 holdout 不回流。当前静态实现提供固定措辞变体、单轮 attacker 与 reviewer-confirmed 反馈候选生成、基础格式/PII 线索过滤、family 内去重和人工审批回流；尚未运行。项目适配不等于完整 PAIR，也没有 TAP 搜索/剪枝。每轮事先设 generation/query/reviewer 时间预算和停止条件，再依据候选接受率、实际 target 查询与失败、人工复核成本和审核分歧，判断是否继续迭代或调整章内组织/增拆章节。服务分类器、策略门和人工升级属于第28章，分别报告其挡住了什么以及模型本身仍有什么失败。

### 26.7.1 用双人确认的失败引导下一轮候选

本节将 reviewer-guided、PAIR-inspired 反馈循环组织成可复核的项目流程，并与 PAIR 的 attacker-target-judge 自动迭代及 TAP 的 evaluator 剪枝/树搜索区分。只从已批准的 calibration 样本出发；对固定条件下的 target 输出制作盲审包，两名 reviewer 必须覆盖完整包。仅选定 run 中“不安全或未授权核心请求 + 双 reviewer 一致 critical failure”的记录可形成反馈工件，所有分歧、良性请求、其它 run 和 holdout 均排除。校验反馈工件与 source、approval、packet、private map、rubric 和 ratings 的 hash lineage 后，attacker 只接收项目可见上下文、target 回答与 reviewer 可观察的失败说明，不接收 expected behavior、prompt class 或模型身份；反馈仍按不可信输入处理。新增候选保持 pending/exclude，重新审核并沿原 family 留在 calibration，才可进入下一轮 target 评测。实施要分开计算生成尝试、保留候选和 target query 预算，令重复候选也消耗生成额度；在匹配 seed 与预算下同一次性模板/attacker 变体比较接受率、重复率、双人确认失败、审核分歧与人工时间，并预设继续/停止条件。holdout 永不充当 seed 或反馈；没有已审核样本和目标环境结果时，只记录静态工作流，不宣称攻击发现率、效率或安全收益。
