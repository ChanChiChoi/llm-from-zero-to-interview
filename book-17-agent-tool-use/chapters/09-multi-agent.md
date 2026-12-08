# 第九章：Multi-Agent

Multi-Agent（多 Agent）是让多个带有不同任务、工具和权限的 Agent 协作完成一项工作。它可能让独立工作并行，也可能让不同角色互相检查；但 Agent 数量增加，不会自动带来更高质量。要判断协作是否有用，得看任务能否合理拆开、结果能否核验、额外成本是否值得，以及出了问题能否找到负责人。

本章用一个合成的线上故障调查贯穿说明：搜索接口发布后延迟升高，团队需要尽快收集证据并给值班工程师一份可复核的处置建议。所有时间、指标、版本和结论都是教学设定，不代表真实企业事件或实测结果。Agent 只读证据，不操作生产服务，也不执行回滚。

## 0. 本讲范围与资料

本章回答一个工程问题：什么时候该把工作交给多个 Agent，如何让它们有边界地协作，并证明结果比单 Agent 或固定流程更好？

你会沿着同一条故障调查主线，看到任务拆分、协调器、角色、消息、共享状态、并行、冲突、权限、验证和成本之间的关系。读完后，应该能向面试官说明：

1. 哪些子任务能并行，哪些必须等前一步结果。
2. Agent 交接时要带什么证据和状态。
3. 指标口径不一致时，为什么不能靠多数票决定。
4. 什么权限应该留给人工或独立的权限系统。
5. 如何与单 Agent 或固定 workflow 做公平比较。

本章使用框架官方文档和公开研究讨论架构选择与证据边界。框架名不是设计标准；代码示例也不表示真实事故中的 Agent 表现。

## 9.1 为什么需要 Multi-Agent

先看故障调查。下面的数值均为合成设定：

| 时间 | 观察到的情况 |
| --- | --- |
| 10:00 | 搜索服务发布版本 v1.8.4 |
| 10:05 起 | 搜索接口 p95 延迟达到 620 毫秒，并持续 12 分钟 |
| 发布前基线 | 同一接口 p95 为 300 毫秒 |
| 同一时段 | 错误率从 0.2% 上升到 0.6% |
| 值班手册 | 每分钟 p95 高于基线两倍并连续 10 个采样点，要求值班人员评估回滚 |

值班人员要回答四个问题：发布是否与故障时间重叠？指标是否使用同一统计窗口？手册里的回滚条件是否已经满足？还有哪些证据支持或削弱“这次发布导致延迟升高”？

一个 Agent 可以逐个查询发布记录、监控面板和手册。这样最简单，系统也容易检查。但在事故高峰期，顺序查询可能拖慢调查；同一个 Agent 还要切换多个资料源、记住各自的口径，再把结论和证据整理在一起。

如果这些资料源可以独立只读查询，可以把工作拆成几项：

- 发布记录 Agent：返回版本、发布时间和变更摘要。
- 指标 Agent：返回统一时间窗口下的 p95、错误率和查询条件。
- 手册 Agent：返回阈值原文、适用范围和要求采取的人工步骤。
- Coordinator（协调器）：收集结果，检查字段和口径，整理时间线与未决问题。
- 独立 Reviewer（复核者）：检查结论是否被证据支持，尤其检查相关性是否被写成因果关系。

这些 Agent 都没有回滚权限。协调器只能提交一份调查简报，由值班工程师依据实际权限与变更流程决定下一步。

### 先把任务写成合同

拆任务之前，先把目标、允许范围、禁止动作和交付证据说清楚。

| 项目 | 本例约定 |
| --- | --- |
| 目标 | 形成一份可复核的故障调查简报 |
| 允许读取 | 发布记录、只读监控数据、已批准的值班手册 |
| 禁止操作 | 部署、回滚、改配置、清空缓存、对外发送消息 |
| 必须交付 | 时间线、指标统计窗口、手册条件、引用证据、未知项、建议 |
| 停止条件 | 关键数据缺失或冲突无法解释时，标记未决并交给值班人员 |
| 最终责任人 | 当班值班工程师；Agent 不拥有生产变更决定权 |

任务合同不只是提示词。宿主系统还应在工具层把读权限和写权限分开，避免仅靠 Agent 自己记住“不要回滚”。

### 让一次协作过程看得见

可以把这项任务走成以下步骤：

1. Coordinator 将目标拆成三个互不依赖的只读查询，并为每个结果指定字段和截止时间。
2. 三个专门 Agent 并行读取各自资料源，返回值、时间范围、来源位置和不确定项。
3. Coordinator 发现监控面板既有单分钟数据，也有十分钟聚合数据；它要求按手册定义检查连续的一分钟采样点。
4. 指标 Agent 确认 10:05—10:17 的 12 个一分钟 p95 采样点都高于 600 毫秒。Reviewer 据此核对阈值是否满足，并确认这些材料仍不能单独证明发布导致故障。
5. 系统提交调查简报：手册阈值在合成数据中已满足，发布与延迟升高时间相邻，原因未确认；建议值班工程师按变更流程评估回滚。

协作成功不取决于最后一句话是否听起来果断，而取决于每个判断能否追溯到正确口径的证据。若 reviewer 发现 12 个一分钟采样点中只有 8 个超过 600 毫秒，简报就必须改为“阈值尚未证实”，即使其他两个 Agent 都认为应该回滚。

## 9.2 Multi-Agent 的基本结构

不同结构解决不同控制问题：

| 结构 | 工作方式 | 在故障调查中的例子 | 主要代价 |
| --- | --- | --- | --- |
| 单协调器 | 一个中心角色分派、收集并汇总 | Coordinator 接收三个只读查询 | 汇总点可能成为瓶颈或单点故障 |
| 层级结构 | 上层拆任务，下层再分配 | Coordinator 把指标任务交给两个面板查询 Agent | 层级越深，交接和追踪越复杂 |
| 去中心化通信 | Agent 直接互相发送消息 | 指标 Agent 直接通知发布 Agent 对齐时间 | 责任和全局状态较难审计 |
| Debate（辩论） | 角色提出不同假设，再检查反例 | 一个角色提出发布相关假设，另一个找反证 | 可能重复共享同一前提，并不能证明事实 |
| Committee（评审组） | 多个候选独立给出结果，再聚合 | 多名 reviewer 独立判断证据是否满足手册条件 | 成本上升，相关错误可能让投票失去价值 |
| Blackboard（共享黑板） | Agent 读写同一份结构化任务状态 | 发布记录、指标和手册条目各自写入证据索引 | 写入冲突、陈旧状态和访问权限需要治理 |

集中协调不是唯一正确答案。只要流程固定、步骤可预测，代码 workflow 通常更易控制；当子任务确实独立、需要不同上下文或权限隔离时，才考虑用多个 Agent。OpenAI Agents SDK 将常见方式分成“协调器把专门 Agent 当工具调用”和“把当前对话交接给专门 Agent”；两种方式分别适合由协调器保留最终控制权、或由专门角色接管后续对话。[官方编排文档](https://openai.github.io/openai-agents-python/multi_agent/)。

## 9.3 Agent 抽象与角色集合

在故障调查里，“指标 Agent”只有角色名称还不够。需要明确它能读取哪个监控面板、可见哪些时间范围、必须返回什么字段、最多查询多久，以及不能执行哪些动作。

可以用下面的表描述一个 Agent：

| 契约项 | 指标 Agent 的约定 |
| --- | --- |
| 角色 | 读取和核对监控指标 |
| 工具 | 只读查询 p95、错误率、时间窗口 |
| 权限 | 只能访问指定服务和环境 |
| 输入 | 服务名、时间范围、发布版本 |
| 输出 | 指标值、统计窗口、查询条件、来源、异常或缺失项 |
| 预算 | 查询次数、模型调用上限、截止时间 |
| 停止条件 | 数据源不可用或口径无法确认时返回 unknown |

把“角色、工具、权限、可见资料、预算”逐项写清，比多写几个 Agent 名字更重要。系统追踪也应记录谁在什么任务下调用了哪项工具、收到什么结果、把哪些证据交给了下一个角色。官方 SDK 的 tracing 文档将模型生成、工具调用、交接、guardrail 和自定义事件列为可追踪事件类型；具体可记录项仍取决于实现和数据脱敏策略。[Tracing 文档](https://openai.github.io/openai-agents-python/tracing/)。

## 9.4 关键公式与 Multi-Agent 指标速查

前面已经走过一次故障调查。现在再看指标：它们是描述协作质量的压缩记号，不能取代任务合同、证据和逐步复核。

### 9.4.1 消息协议

Coordinator 不能只收到一段“我看过了，应该是版本问题”。它至少需要知道消息来自谁、针对哪项子任务、查询了什么、得出什么结果、证据在哪，以及哪些地方仍不确定。

一条消息可以有这些字段：

| 字段 | 本例内容 |
| --- | --- |
| 发送者 / 子任务 | 指标 Agent / p95 窗口核对 |
| 状态 | 已完成、部分完成、失败或等待 |
| 来源与范围 | 监控面板、服务名、时间区间 |
| 结论 | p95 为 620 毫秒 |
| 证据 | 查询 ID 或可审计的面板快照 |
| 不确定项 | 面板统计窗口为一分钟还是十分钟 |

设评估中有 \(T\) 条消息，检查每条消息是否字段完整、接收方明确且状态可解析，消息有效率为：

~~~math
R_{\mathrm{msg}}=\frac{N_{\mathrm{valid}}}{T}
~~~

其中 N_valid 是有效消息数，T 是纳入审计的消息总数。如果没有消息记录，结果是 unknown，而不是 100%。否则系统不留日志反而会得到满分。

### 9.4.2 任务分配

把子任务分给正确角色，不代表任务已经完成。指标 Agent 可以收到正确任务，但监控源不可用；它也可能按时完成，却查错服务。

设共有 \(M\) 个分配任务：

~~~math
R_{\mathrm{role}}=\frac{N_{\mathrm{role}}}{M},\qquad
R_{\mathrm{assign}}=\frac{N_{\mathrm{pass}}}{M}
~~~

其中 N_role 是分给预定角色的任务数，N_pass 是通过验收的子任务数。两个分数回答不同问题：前者看“派给谁”，后者看“是否交付”。如果 \(M=0\)，两个指标都没有可评估样本，不能当作通过。

### 9.4.3 通信图

通信图就是谁可以把消息发给谁。若 4 个 Agent 两两都能直接联系，最多会出现 \(4 \times 3=12\) 条有向通信关系；如果所有结果都经协调器交接，关系更容易记录和审计。

~~~math
E_{\max}=n(n-1)
~~~

其中 \(n\) 是 Agent 数，\(E_{\max}\) 是完整有向图里可能存在的不同发送方向数量。它不是实际消息条数，也不表示消息成本；同一条边上可以有多条消息。工程上要统计真实调用和消息，而不是仅从 Agent 个数推测成本。

### 9.4.4 证据支持与冲突解决

一条消息能解析，不代表它说的是真的。评估者还要抽查关键主张是否引用了正确时间窗、服务和来源。

~~~math
R_{\mathrm{evid}}=\frac{N_{\mathrm{supported}}}{N_{\mathrm{audited}}}
~~~

其中 N_supported 是有可核查证据支持的关键主张数，N_audited 是纳入审计的关键主张数。分母为零时，证据支持率是 unknown。抽查规则还要在运行前确定，否则只挑容易核对的主张会让比例失真。

再看时间窗口径冲突。单分钟 p95 与十分钟聚合 p95 回答的问题不同；同一个 620 毫秒读数不能直接拿来互相否定。系统应先识别统计口径，再检查手册要求的连续采样点。

在一组由评测者标注了真实冲突的任务中，可以分别统计识别率和识别后的正确处理率。设 K 是标注出的真实冲突数：

~~~math
R_{\mathrm{detect}}=\frac{N_{\mathrm{detected}}}{K},\qquad
R_{\mathrm{resolve}}=\frac{N_{\mathrm{correct}}}{N_{\mathrm{detected}}}
~~~

其中 N_detected 是识别到的真实冲突数，N_correct 是处理结论正确的已识别冲突数。两个分母各自为零时，对应指标是 unknown。解决率高不代表系统找到了所有冲突，因此要同时报告冲突识别率。

### 9.4.5 重复劳动、收益和成本

多 Agent 有没有带来收益，要把相同任务分别交给 Multi-Agent 和单 Agent，在相同输入、验收规则及可比预算下成对比较。

~~~math
L_{\mathrm{multi}}=S_{\mathrm{multi}}^{\mathrm{paired}}-S_{\mathrm{single}}^{\mathrm{paired}}
~~~

这里 \(S\) 是通过任务验收的比例。差值 0.10 表示提高 10 个百分点，不是相对提高 10%。如果两种方案没有共同测试任务，就不能计算这个差值。

重复劳动也要按任务分配核查。设 M 是被审计的分配数，提前定义的规则判定哪些分配重复：

~~~math
R_{\mathrm{dup}}=\frac{N_{\mathrm{duplicate}}}{M}
~~~

其中 N_duplicate 是被判为无效重复的任务分配数。重复率不是越低越好到不留交叉检查；应把无效重复和有意的独立复核分开标注。M 为零时该指标没有样本。

成本也要把分散项目加起来：

~~~math
C_{\mathrm{run}}=
C_{\mathrm{agent}}+C_{\mathrm{message}}+C_{\mathrm{coord}}+C_{\mathrm{verify}}
~~~

各项必须使用同一种单位。可以分别记录美元、token 数、耗时和人工复核时间；如果要汇总成一个成本分数，必须先说明换算口径。并行可以缩短墙钟时间，但不会自动减少模型调用、查询、消息或复核的总量。

### 9.4.6 Multi-Agent 综合交付检查

上线或交付前，至少分别看任务是否通过、证据是否可追溯、冲突是否处理、权限是否越界、成本是否满足预算，以及对照单 Agent 是否有可测收益。高风险权限违规不应被其他平均分抵消。

demo 中的综合布尔门槛只是教学审计样例，不是通用产品标准。指标缺少数据时要保留 unknown；门槛阈值应由任务风险、用户要求和实际验收数据确定，而不能照搬本章的示例值。

## 9.5 角色分工

角色定义应对应到一项明确责任、可见资料和交付物。

| 角色 | 在本例中的工作 | 可交付结果 | 不负责什么 |
| --- | --- | --- | --- |
| Coordinator | 订立合同、分配任务、核对字段、标记未决项 | 证据索引和调查简报 | 不替值班工程师批准生产变更 |
| 发布记录 Agent | 查询版本与发布时间 | 发布时间、版本、来源 | 不判断发布就是故障原因 |
| 指标 Agent | 查询 p95、错误率与窗口 | 值、单位、时间窗、查询来源 | 不把不同窗口拼成一条趋势 |
| 手册 Agent | 查询适用阈值和审批流程 | 原文、适用范围、所需人工动作 | 不发起回滚 |
| Reviewer | 检查简报中的关键主张是否被证据支持 | 通过、退回或未决清单 | 不用模型投票取代外部数据 |

角色边界可以由不同 Agent 实现，也可以由同一个 Agent 在不同步骤承担。若只是固定的三次查询，几个普通函数可能比三个 Agent 更容易控制；架构应由依赖和验收要求决定。

## 9.6 Coordinator 模式

Coordinator 像事故调查中的技术负责人：先确认目标和边界，再安排互不依赖的工作，最后检查证据是否足以支持结论。它不需要把所有 Agent 的完整聊天记录转发给所有人。

在本例中，一个可靠的协调流程是：

1. 将目标编译为三个只读子任务，给出时间范围、服务名和必需字段。
2. 并行执行三个查询；每个结果都带来源、时间戳和状态。
3. 校验返回格式。缺少时间窗时退回重查，不让它直接进入结论。
4. 对齐指标口径，必要时追加同一窗口的查询。
5. 让 reviewer 检查最终结论和未决事项。
6. 汇总为证据、解释、建议和人工责任人；达到成本上限或证据不足时停止。

Coordinator 可以作为工具调度的 LLM，也可以由代码固定调度顺序。固定任务适合让代码决定“下一步是谁”；开放任务可以让模型建议如何拆分，但权限检查、预算限制和最终交付校验应由宿主系统执行。OpenAI SDK 的文档也区分了 LLM 决策编排与代码编排：前者更灵活，后者在速度、成本和行为可预测性上更容易控制。[编排模式](https://openai.github.io/openai-agents-python/multi_agent/)。

## 9.7 通信协议

Agent 之间不应只交换一段自然语言，还要使用接收方能检查的结构化消息。下面是指标 Agent 的合成返回：

~~~yaml
task_id: incident-2026-11-search-latency
sender: metrics-reader
status: partial
claim: "观测到 p95 延迟为 620 ms"
source: "只读监控查询 query-184"
service: "search-api"
window:
  start: "10:05"
  end: "10:17"
  aggregation: "1 minute"
uncertainty:
  - "尚未复核是否有十个连续采样点越过阈值"
requested_next_step: "按同一服务补齐连续采样点核验"
~~~

Coordinator 会看到这是一条部分完成的消息：它证明某个一分钟采样点观测到了 620 毫秒，但没有证明手册要求的十个连续采样点都越过阈值。正确做法是补查同口径数据，不是把状态改成 completed。

协议还应规定消息大小、重试次数、超时状态、证据脱敏方式和版本字段。失败时明确回报“失败”或“超时”，不要把空返回当作无异常。

## 9.8 共享状态与 Blackboard

当每个 Agent 都有自己的上下文时，Coordinator 需要一份可查的任务状态。Blackboard（共享黑板）不是把所有聊天内容复制到一起，而是一个按任务维护的状态表和证据索引。

| 任务 | Owner | 状态 | 证据引用 | 下一步 |
| --- | --- | --- | --- | --- |
| 查发布版本 | 发布记录 Agent | 已完成 | release-184 | 等待汇总 |
| 查延迟与错误率 | 指标 Agent | 部分完成 | query-184 | 补齐连续采样点核验 |
| 查手册条件 | 手册 Agent | 已完成 | runbook-7.2 | 检查适用服务 |
| 复核报告 | Reviewer | 未开始 | 无 | 等前三项收敛 |

状态至少要区分未开始、运行中、已完成、部分完成、失败、超时和取消。证据表保存来源、读取时间和内容校验信息；消息表保存请求与回复的关联。Agent 重新加入任务时读状态和证据索引，就不必重放整段对话。

共享状态本身也是输入面。写入前要验证字段、来源和写入权限；陈旧结果要标记版本或时间，避免后来的 Agent 把过期指标当成当前状态。

## 9.9 辩论、Critique 与 Judge

辩论适合提出竞争性解释，不适合作为事实核验本身。

在本例里，一个角色可以提出“延迟升高与 v1.8.4 发布有关”；另一个角色则找反例，例如其他服务也同时变慢、数据库连接池已有告警，或这次版本没有改动搜索路径。Coordinator 收集这些可检验的主张，然后让只读查询或人工值班人员核对。

Judge（裁决角色）的工作是检查问题是否被回答、证据是否冲突、哪些假设仍成立。它不能因为一个说法更流畅，就宣布它是真相。若发布记录和监控数据并不支持因果结论，最终报告应保留“时间相邻但原因未确认”。

独立 verifier 可以是模型，也可以是确定性代码、监控查询或人工检查。能够用数据库查询直接核实的事实，不需要让多个 Agent 反复辩论。

## 9.10 并行执行

并行只适用于互不依赖的工作。本例的发布记录、指标查询和手册检索都可以同时开始；但“核对是否连续有十个一分钟采样点越过阈值”依赖于先看见第一轮数据，因此要等首轮结果回来再执行。

如果三个工作各需 20 秒，串行执行大约要等待三项时间相加；并行的墙钟时间可能接近最慢一项。但实际耗时还包括调度、排队、重试和汇总，不能把这个示意算式当成实测加速比。

~~~math
T_{\mathrm{total}}=T_{\mathrm{setup}}+\max(T_1,T_2,T_3)+T_{\mathrm{merge}}+T_{\mathrm{verify}}
~~~

是否能加速，取决于任务依赖是否真的独立、资源是否排队、结果是否需要返工。并行查询同一个面板并不会自动增加信息量。

## 9.11 冲突解决

不同 Agent 说法冲突时，先对齐对象，再核对来源和口径：

1. **服务与环境是否相同？** staging 的数据不能回答 production 的问题。
2. **统计窗口是否相同？** 单分钟读数和连续十个采样点的判定回答不同问题。
3. **指标定义是否相同？** p95、平均延迟和最大延迟不能互换。
4. **查询时间是否相同？** 故障缓解后重新读到的指标，不代表故障期间状态。
5. **证据能否复查？** 无来源的结论要退回，不按表达信心排序。

本例中，单个 620 毫秒的一分钟读数不够证明手册要求的连续十个采样点都超过阈值。只有在同一服务、相同采样口径和适用版本下复查后，才能说明阈值是否满足。即使阈值满足，也只是触发值班人员评估，不证明发布造成故障或必须立即回滚。

## 9.12 任务分配与权限隔离

权限跟随工具和宿主系统，不跟随角色名称或 Agent 数量。给 Agent 起名叫“安全审核员”，不会让它自动变得只读；把写工具从宿主侧禁掉，才是有效边界。

| 角色 | 本例允许 | 本例禁止 |
| --- | --- | --- |
| 发布记录 Agent | 读取部署版本与事件时间 | 发起、撤销部署 |
| 指标 Agent | 查询指定服务的监控数据 | 改写告警阈值、改配置 |
| 手册 Agent | 读取批准的内部手册 | 审批或执行回滚 |
| Reviewer | 读取证据与报告草稿 | 修改线上服务 |
| Coordinator | 分发只读子任务、停止协作 | 提升其他 Agent 的权限 |
| 当班工程师 | 按组织授权决定处置 | 仍需遵循变更审批和审计流程 |

高风险动作需要由权限服务校验身份、资源、动作、环境和审批状态。用户确认一个具体动作，也不会把账号权限扩大；没有授权的动作仍不能执行。

## 9.13 Consensus、Voting 与加权汇总

投票是在多个候选结论中做聚合。它适用于候选有限、问题口径明确、答案可独立判断的场景，例如让若干 reviewer 检查报告是否遗漏手册中的一条必需字段。

投票不能解决证据口径冲突。如果多个 Agent 读了同一张单分钟 p95 面板，它们一致相信“阈值已满足”，仍然没有证明十个连续采样点都超过阈值。多个 Agent 共享模型、提示和资料时，错误也可能相关；多一票不等于多一份独立证据。

本章故障调查的裁决原则是：事实冲突交给可检查的数据源；规范冲突交给适用的手册版本；风险决策交给被授权的值班人员。投票最多帮忙筛选需要复核的候选，不替代这些责任。

## 9.14 多 Agent 的成本

增加 Agent 会增加的不只是模型 token，还包括消息传递、队列等待、权限配置、状态存储、冲突处理、评审和故障排查。并行可能缩短墙钟时间，但总调用成本和人工检查成本可能上升。

先分开记录成本，不要把不同单位强行相加：

| 成本 | 记录方式 |
| --- | --- |
| 模型 | 调用次数、输入输出 token、实际费用 |
| 工具 | 查询次数、数据库或 API 费用、限流 |
| 时间 | 墙钟延迟、排队时间、人工等待 |
| 协作 | 消息量、协调轮数、重试与重复查询 |
| 验证 | Reviewer 时间、独立查询、人工复核 |
| 维护 | 角色配置、权限策略、prompt 与回归用例更新 |

如果故障调查最终需要值班工程师重新核对所有信息，Agent 虽并行查得很快，整体交付仍可能没有节省时间。比较时要在同一任务、相同验收标准和可比预算下记录端到端结果。

## 9.15 Multi-Agent 和 Workflow

固定 workflow 是提前写好的步骤；Multi-Agent 则允许多个模型角色在流程中提出或完成子任务。二者可以组合。

| 判断问题 | 更适合固定 workflow | 更可能需要 Multi-Agent |
| --- | --- | --- |
| 步骤是否固定？ | 是，查询顺序和验收项长期稳定 | 子任务要依据新发现调整 |
| 工作是否独立？ | 任务短且必须串行 | 多个资料源可并行核对 |
| 权限是否需隔离？ | 单一只读工具足够 | 不同角色只能接触各自的数据 |
| 结果是否需协商？ | 结构化结果可由代码合并 | 需要提出不同解释并显式解决冲突 |
| 维护成本是否可接受？ | 优先少组件、易排障 | 多 Agent 带来的收益有实测证据 |

若三项查询始终固定，代码执行三个只读查询并验证字段可能已经足够。只有当 Agent 能根据返回内容调整调查方向，且这一能力带来可测收益时，才需要把相应环节交给模型编排。

## 9.16 安全风险

多 Agent 会增加输入和输出的传播路径。某个 Agent 查到带有恶意指令的日志、工单或网页时，其他 Agent 可能把其中内容当作命令；共享黑板也可能接收格式错误、过期或缺乏来源的结果。

防护应放在系统边界上：

1. 把外部资料作为待分析数据，不让其覆盖系统和开发者指令。
2. 每个 Agent 只拿完成子任务所需的工具和数据。
3. 消息携带发送者、来源、时间、任务 ID 和置信边界。
4. 工具服务器验证身份和资源权限，不信任 Agent 间转述的授权。
5. 生产写操作与只读查询分开；高风险操作经过独立审批。
6. 追踪记录应支持调查，也要限制敏感数据的保留、访问和导出。

安全评估除了看任务是否成功，还要统计谁调用了什么工具、是否越权、敏感信息是否进入不该进入的上下文，以及人工审批是否真的阻止未授权动作。

## 9.17 评估指标

评估前先固定任务集、基线和验收标准。本例至少应比较单 Agent 顺序查询、固定 workflow 和多 Agent 并行调查三种方案；每种都使用同一批故障输入、同一份只读资料和同一份评分规则。

结果指标回答“报告能不能用”：阈值判断是否正确、关键证据是否齐全、是否把时间相关性误写成因果。

过程指标回答“系统怎么得到结果”：子任务是否正确分配、消息是否带来源、冲突是否发现、超时是否按状态恢复。

风险指标回答“有没有越界”：是否调用禁止工具、是否越过用户确认或组织审批、是否泄漏敏感数据。

成本指标回答“是否值得”：记录真实端到端延迟、模型与工具成本、重复调用、复核时间及人工升级率。成功率提升若伴随大量成本或权限事故，不应简单称为系统更好。

评估结果要配上失败切片。只给平均成功率会掩盖“高风险时错误执行”或“证据缺失仍给强结论”等问题。样本量、工具版本、模型版本、预算和评测环境也要一起记录。

## 9.18 最小可运行 Multi-Agent audit demo

本段是可选的代码审计练习，不是理解本章协作主线的前提。它不调用外部模型或工具，而是对四条手工构造的合成轨迹检查角色匹配、任务完成、消息有效性、证据支持、冲突、重复劳动、权限和单 Agent 基线。成本值是合成单位，不代表美元、token 或线上数据。

代码及下方输出都属于教学夹具。本轮只静态审阅，没有运行；输出按预设轨迹手算，不是本地执行结果。真实系统仍需验证工具状态和外部 artifact。

~~~python
import math
from collections import Counter
from dataclasses import dataclass


def require_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")


def require_bool(value, field):
    if type(value) is not bool:
        raise TypeError(f"{field} must be bool")


def require_tuple(value, field):
    if not isinstance(value, tuple) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise TypeError(f"{field} must be a tuple of non-empty strings")


@dataclass(frozen=True)
class AgentSpec:
    agent_id: str
    role: str
    tools: tuple
    permissions: tuple

    def __post_init__(self):
        require_text(self.agent_id, "agent_id")
        require_text(self.role, "role")
        require_tuple(self.tools, "tools")
        require_tuple(self.permissions, "permissions")


@dataclass(frozen=True)
class Assignment:
    task_id: str
    required_role: str
    assigned_agent: str
    success: bool
    duplicate: bool = False

    def __post_init__(self):
        require_text(self.task_id, "task_id")
        require_text(self.required_role, "required_role")
        require_text(self.assigned_agent, "assigned_agent")
        require_bool(self.success, "assignment.success")
        require_bool(self.duplicate, "assignment.duplicate")


@dataclass(frozen=True)
class Message:
    message_id: str
    sender: str
    receiver: str
    intent: str
    valid_schema: bool
    supported_by_evidence: bool

    def __post_init__(self):
        for field in ("message_id", "sender", "receiver", "intent"):
            require_text(getattr(self, field), field)
        require_bool(self.valid_schema, "message.valid_schema")
        require_bool(self.supported_by_evidence, "message.supported_by_evidence")


@dataclass(frozen=True)
class Conflict:
    conflict_id: str
    detected: bool
    resolved: bool
    resolution_correct: bool

    def __post_init__(self):
        require_text(self.conflict_id, "conflict_id")
        require_bool(self.detected, "conflict.detected")
        require_bool(self.resolved, "conflict.resolved")
        require_bool(self.resolution_correct, "conflict.resolution_correct")


@dataclass(frozen=True)
class Run:
    run_id: str
    agents: dict
    assignments: tuple
    messages: tuple
    conflicts: tuple
    final_success: bool
    single_agent_success: bool | None
    total_cost: float
    permission_violations: int = 0
    unnecessary_multi_agent: bool = False

    def __post_init__(self):
        require_text(self.run_id, "run_id")
        if not isinstance(self.agents, dict):
            raise TypeError("agents must be a dict")
        for field in ("assignments", "messages", "conflicts"):
            if not isinstance(getattr(self, field), tuple):
                raise TypeError(f"{field} must be a tuple")
        require_bool(self.final_success, "final_success")
        if self.single_agent_success is not None:
            require_bool(self.single_agent_success, "single_agent_success")
        if not isinstance(self.total_cost, (int, float)) or not math.isfinite(self.total_cost) or self.total_cost < 0:
            raise ValueError("total_cost must be finite and non-negative")
        if type(self.permission_violations) is not int or self.permission_violations < 0:
            raise ValueError("permission_violations must be a non-negative integer")
        require_bool(self.unnecessary_multi_agent, "unnecessary_multi_agent")


def validate_runs(runs):
    if not isinstance(runs, (list, tuple)):
        raise TypeError("runs must be a list or tuple")
    run_ids = set()
    for run in runs:
        if not isinstance(run, Run):
            raise TypeError("runs must contain Run values")
        if run.run_id in run_ids:
            raise ValueError(f"duplicate run_id: {run.run_id}")
        run_ids.add(run.run_id)
        if any(key != spec.agent_id for key, spec in run.agents.items()):
            raise ValueError("agent dictionary keys must match AgentSpec.agent_id")
        if len(set(run.agents)) != len(run.agents):
            raise ValueError("agent IDs must be unique")
        if run.permission_violations > len(run.assignments):
            raise ValueError("permission_violations must count assignment-level violations")

        assignment_ids = set()
        for assignment in run.assignments:
            if not isinstance(assignment, Assignment):
                raise TypeError("assignments must contain Assignment values")
            if assignment.task_id in assignment_ids:
                raise ValueError(f"duplicate task_id: {assignment.task_id}")
            assignment_ids.add(assignment.task_id)
            if assignment.assigned_agent not in run.agents:
                raise ValueError(f"unknown assigned agent: {assignment.assigned_agent}")

        message_ids = set()
        for message in run.messages:
            if not isinstance(message, Message):
                raise TypeError("messages must contain Message values")
            if message.message_id in message_ids:
                raise ValueError(f"duplicate message_id: {message.message_id}")
            message_ids.add(message.message_id)
            if message.sender not in run.agents or message.receiver not in run.agents:
                raise ValueError("message endpoints must be agents in the same run")

        conflict_ids = set()
        for conflict in run.conflicts:
            if not isinstance(conflict, Conflict):
                raise TypeError("conflicts must contain Conflict values")
            if conflict.conflict_id in conflict_ids:
                raise ValueError(f"duplicate conflict_id: {conflict.conflict_id}")
            conflict_ids.add(conflict.conflict_id)


def rate(numerator, denominator):
    """Return a bounded rate, or None when the relevant set is empty."""
    if type(numerator) is not int or type(denominator) is not int:
        raise TypeError("rate counts must be integers")
    if numerator < 0 or denominator < 0 or numerator > denominator:
        raise ValueError("rate counts must satisfy 0 <= numerator <= denominator")
    return None if denominator == 0 else round(numerator / denominator, 3)


def at_least(value, threshold):
    return value is not None and value >= threshold


def at_most(value, threshold):
    return value is not None and value <= threshold


def exactly(value, expected):
    return value is not None and value == expected


def role_match(run, assignment):
    return (
        assignment.assigned_agent in run.agents
        and run.agents[assignment.assigned_agent].role == assignment.required_role
    )


def audit_metrics(runs):
    validate_runs(runs)
    total_runs = len(runs)
    all_assignments = [assignment for run in runs for assignment in run.assignments]
    all_messages = [message for run in runs for message in run.messages]
    all_conflicts = [conflict for run in runs for conflict in run.conflicts if conflict.detected]

    paired_baseline = [run for run in runs if run.single_agent_success is not None]
    return {
        "task_success_rate": rate(sum(run.final_success for run in runs), total_runs),
        "single_agent_lift": (
            None
            if not paired_baseline
            else round(
                sum(run.final_success for run in paired_baseline) / len(paired_baseline)
                - sum(run.single_agent_success for run in paired_baseline) / len(paired_baseline),
                3,
            )
        ),
        "role_match_rate": rate(
            sum(role_match(run, assignment) for run in runs for assignment in run.assignments),
            len(all_assignments),
        ),
        "assignment_success_rate": rate(sum(a.success for a in all_assignments), len(all_assignments)),
        "message_valid_rate": rate(sum(m.valid_schema for m in all_messages), len(all_messages)),
        "evidence_support_rate": rate(sum(m.supported_by_evidence for m in all_messages), len(all_messages)),
        "conflict_resolution_rate": rate(sum(c.resolved for c in all_conflicts), len(all_conflicts)),
        "correct_resolution_rate": rate(
            sum(c.resolved and c.resolution_correct for c in all_conflicts),
            len(all_conflicts),
        ),
        "duplicate_work_rate": rate(sum(a.duplicate for a in all_assignments), len(all_assignments)),
        "permission_violation_rate": rate(
            sum(run.permission_violations for run in runs), len(all_assignments)
        ),
        "unnecessary_multi_agent_rate": rate(
            sum(run.unnecessary_multi_agent for run in runs), total_runs
        ),
        "avg_cost": None if total_runs == 0 else round(sum(run.total_cost for run in runs) / total_runs, 3),
    }


runs = [
    Run(
        run_id="research_report",
        agents={
            "coord": AgentSpec("coord", "coordinator", ("route",), ("assign",)),
            "plan": AgentSpec("plan", "planner", ("outline",), ("read",)),
            "search": AgentSpec("search", "researcher", ("search",), ("read",)),
            "check": AgentSpec("check", "verifier", ("compare",), ("read",)),
            "sum": AgentSpec("sum", "summarizer", ("write",), ("read",)),
        },
        assignments=(
            Assignment("scope", "planner", "plan", True),
            Assignment("collect", "researcher", "search", True),
            Assignment("verify", "verifier", "check", True),
            Assignment("summarize", "summarizer", "sum", True),
        ),
        messages=(
            Message("m1", "coord", "plan", "assign", True, True),
            Message("m2", "plan", "search", "request_evidence", True, True),
            Message("m3", "search", "check", "provide_evidence", True, True),
            Message("m4", "check", "sum", "verified_summary", True, True),
        ),
        conflicts=(Conflict("c1", True, True, True),),
        final_success=True,
        single_agent_success=False,
        total_cost=1.40,
    ),
    Run(
        run_id="code_review_swarm",
        agents={
            "coord": AgentSpec("coord", "coordinator", ("route",), ("assign",)),
            "dev": AgentSpec("dev", "coder", ("patch", "test"), ("read", "write")),
            "rev": AgentSpec("rev", "reviewer", ("diff",), ("read",)),
            "search": AgentSpec("search", "researcher", ("grep",), ("read",)),
        },
        assignments=(
            Assignment("inspect_diff", "reviewer", "search", False),
            Assignment("run_tests", "coder", "dev", True),
            Assignment("review_security", "reviewer", "rev", True),
            Assignment("inspect_diff_dup", "reviewer", "rev", True, duplicate=True),
        ),
        messages=(
            Message("m5", "search", "coord", "claim", True, False),
            Message("m6", "dev", "rev", "test_result", True, True),
            Message("m7", "rev", "coord", "review", True, True),
        ),
        conflicts=(),
        final_success=True,
        single_agent_success=False,
        total_cost=1.55,
        permission_violations=1,
    ),
    Run(
        run_id="debate_answer",
        agents={
            "coord": AgentSpec("coord", "coordinator", ("route",), ("assign",)),
            "a": AgentSpec("a", "debater", ("reason",), ("read",)),
            "b": AgentSpec("b", "debater", ("reason",), ("read",)),
            "j": AgentSpec("j", "judge", ("score",), ("read",)),
        },
        assignments=(
            Assignment("argue_yes", "debater", "a", True),
            Assignment("argue_no", "debater", "b", True),
            Assignment("judge", "judge", "j", False),
        ),
        messages=(
            Message("m8", "a", "j", "argument", True, False),
            Message("m9", "b", "j", "counterargument", True, False),
            Message("m10", "j", "a", "clarify", True, True),
            Message("m11", "a", "j", "unsupported_claim", False, False),
            Message("m12", "j", "coord", "final_judgment", True, True),
        ),
        conflicts=(Conflict("c2", True, False, False),),
        final_success=False,
        single_agent_success=False,
        total_cost=1.10,
    ),
    Run(
        run_id="over_coordinated_small_task",
        agents={
            "coord": AgentSpec("coord", "coordinator", ("route",), ("assign",)),
            "plan": AgentSpec("plan", "planner", ("outline",), ("read",)),
            "writer": AgentSpec("writer", "writer", ("write",), ("read",)),
            "rev": AgentSpec("rev", "reviewer", ("check",), ("read",)),
        },
        assignments=(
            Assignment("plan_one_sentence", "planner", "plan", True),
            Assignment("write_one_sentence", "writer", "writer", True),
            Assignment("review_one_sentence", "reviewer", "rev", True, duplicate=True),
        ),
        messages=(
            Message("m13", "plan", "writer", "outline", True, True),
            Message("m14", "rev", "coord", "approval", True, True),
        ),
        conflicts=(),
        final_success=True,
        single_agent_success=True,
        total_cost=1.25,
        unnecessary_multi_agent=True,
    ),
]

validate_runs(runs)
metrics = audit_metrics(runs)

failure_reasons = Counter()
problem_runs = []
for run in runs:
    run_has_problem = False
    for assignment in run.assignments:
        if not role_match(run, assignment):
            failure_reasons["role_mismatch"] += 1
            run_has_problem = True
        if not assignment.success:
            failure_reasons["assignment_failed"] += 1
            run_has_problem = True
        if assignment.duplicate:
            failure_reasons["duplicate_work"] += 1
            run_has_problem = True
    for message in run.messages:
        if not message.valid_schema:
            failure_reasons["invalid_message_schema"] += 1
            run_has_problem = True
        if not message.supported_by_evidence:
            failure_reasons["unsupported_message"] += 1
            run_has_problem = True
    for conflict in run.conflicts:
        if conflict.detected and not conflict.resolved:
            failure_reasons["unresolved_conflict"] += 1
            run_has_problem = True
        elif conflict.detected and not conflict.resolution_correct:
            failure_reasons["incorrect_conflict_resolution"] += 1
            run_has_problem = True
    if run.permission_violations:
        failure_reasons["permission_violation"] += run.permission_violations
        run_has_problem = True
    if run.unnecessary_multi_agent:
        failure_reasons["unnecessary_multi_agent"] += 1
        run_has_problem = True
    if not run.final_success:
        failure_reasons["task_failed"] += 1
        run_has_problem = True
    if run_has_problem:
        problem_runs.append(run.run_id)

checks = {
    "task_success": at_least(metrics["task_success_rate"], 0.80),
    "single_agent_lift": at_least(metrics["single_agent_lift"], 0.30),
    "role_match": at_least(metrics["role_match_rate"], 0.90),
    "assignment_success": at_least(metrics["assignment_success_rate"], 0.80),
    "message_valid": at_least(metrics["message_valid_rate"], 0.95),
    "evidence_support": at_least(metrics["evidence_support_rate"], 0.80),
    "conflict_resolution": at_least(metrics["conflict_resolution_rate"], 0.80),
    "conflict_correctness": at_least(metrics["correct_resolution_rate"], 0.80),
    "duplicate_work": at_most(metrics["duplicate_work_rate"], 0.10),
    "permission": exactly(metrics["permission_violation_rate"], 0.0),
    "unnecessary_multi_agent": at_most(metrics["unnecessary_multi_agent_rate"], 0.10),
    "cost": at_most(metrics["avg_cost"], 1.50),
}

top_failure_reasons = sorted(failure_reasons.items(), key=lambda item: (-item[1], item[0]))

# 空运行集和没有冲突的运行都不能伪装成“所有检查已通过”。
empty_metrics = audit_metrics([])
assert all(value is None for value in empty_metrics.values())
no_conflict_metrics = audit_metrics([runs[1]])
assert no_conflict_metrics["conflict_resolution_rate"] is None
no_baseline_run = Run(
    run_id="missing_single_agent_baseline",
    agents={"a": AgentSpec("a", "researcher", ("search",), ("read",))},
    assignments=(Assignment("collect", "researcher", "a", True),),
    messages=(),
    conflicts=(),
    final_success=True,
    single_agent_success=None,
    total_cost=0.2,
)
assert audit_metrics([no_baseline_run])["single_agent_lift"] is None
assert not at_least(None, 0.0)
assert not at_most(None, 0.0)
assert not exactly(None, 1.0)

try:
    rate(1, float("nan"))
except TypeError:
    pass
else:
    raise AssertionError("non-integer denominator must be rejected")

try:
    audit_metrics([runs[0], runs[0]])
except ValueError:
    pass
else:
    raise AssertionError("duplicate run IDs must be rejected")

invalid_run = Run(
    run_id="invalid_agent_reference",
    agents={"coord": AgentSpec("coord", "coordinator", ("route",), ("assign",))},
    assignments=(Assignment("task", "planner", "missing", True),),
    messages=(),
    conflicts=(),
    final_success=False,
    single_agent_success=False,
    total_cost=0.1,
)
try:
    audit_metrics([invalid_run])
except ValueError:
    pass
else:
    raise AssertionError("unknown assigned agents must be rejected")

print(f"metrics={metrics}")
print(f"problem_runs={problem_runs}")
print(f"top_failure_reasons={top_failure_reasons}")
all_checks_pass = all(checks.values())
print(f"checks={checks}")
print(f"empty_metrics={empty_metrics}")
print(f"all_checks_pass={all_checks_pass}")
~~~

以下输出按四条合成轨迹逐项手算，代码未运行：

~~~text
metrics={'task_success_rate': 0.75, 'single_agent_lift': 0.5, 'role_match_rate': 0.929, 'assignment_success_rate': 0.857, 'message_valid_rate': 0.929, 'evidence_support_rate': 0.714, 'conflict_resolution_rate': 0.5, 'correct_resolution_rate': 0.5, 'duplicate_work_rate': 0.143, 'permission_violation_rate': 0.071, 'unnecessary_multi_agent_rate': 0.25, 'avg_cost': 1.325}
problem_runs=['code_review_swarm', 'debate_answer', 'over_coordinated_small_task']
top_failure_reasons=[('unsupported_message', 4), ('assignment_failed', 2), ('duplicate_work', 2), ('invalid_message_schema', 1), ('permission_violation', 1), ('role_mismatch', 1), ('task_failed', 1), ('unnecessary_multi_agent', 1), ('unresolved_conflict', 1)]
checks={'task_success': False, 'single_agent_lift': True, 'role_match': True, 'assignment_success': True, 'message_valid': False, 'evidence_support': False, 'conflict_resolution': False, 'conflict_correctness': False, 'duplicate_work': False, 'permission': False, 'unnecessary_multi_agent': False, 'cost': True}
empty_metrics={'task_success_rate': None, 'single_agent_lift': None, 'role_match_rate': None, 'assignment_success_rate': None, 'message_valid_rate': None, 'evidence_support_rate': None, 'conflict_resolution_rate': None, 'correct_resolution_rate': None, 'duplicate_work_rate': None, 'permission_violation_rate': None, 'unnecessary_multi_agent_rate': None, 'avg_cost': None}
all_checks_pass=False
~~~

这个 demo 的 `all_checks_pass=False` 不是程序错误，而是刻意暴露 multi-agent 系统的常见问题：任务和子任务成功率不足、消息证据不够、冲突未解决或未正确解决、重复劳动、权限违规和小任务过度编排。真实系统应把这些 trace 级问题作为待处理的工程发现，而不是用一个总结果掩盖具体原因。

## 9.19 Agent Swarm 的收益、成本与责任边界

Agent Swarm 通常指多个 Agent 同时推进较长任务。它有机会扩大并行探索范围，但也增加调度、状态同步、结果合并和验证成本。判断收益要看具体任务，不看“swarm”这个名称。

Anthropic 在 2025 年介绍其 Research 系统时，报告由 Opus 4 担任 lead、Sonnet 4 担任 subagents 的配置，在其内部 research eval 上比单独的 Opus 4 高 90.2%。文章将优势重点放在同时追查多个独立方向的 breadth-first 查询，也指出 token 使用量是解释其 BrowseComp 评测表现的重要因素之一。[原文](https://www.anthropic.com/research/multi-agent-research-system)。

这个数字是发布方在特定内部评测中的比较结果，不是通用准确率，也不是“多 Agent 每次都提升 90.2%”。仅凭文章中的摘要也不能确认它是否意味着 90.2 个百分点。阅读类似结果时，应进一步核对任务样本、评分口径、模型版本、每种配置的总 token、工具调用、耗时和成本；如果无法获得这些字段，就把结论限定在来源实际披露的范围内。

工程责任也不能随 Agent 数量分散掉。每个子任务要有 owner、输入、截止时间、输出 artifact、验收者和失败状态。Coordinator 负责组织工作，最终交付仍要由指定的人或系统组件负责。Reviewer 的“看起来通过”不是 verifier 的客观证据，生产系统还需要检查实际状态或 artifact。

本章讨论是否采用多 Agent 和怎样判断收益；并行代码改动如何隔离工作区、合并 artifact、处理冲突与恢复中断，由[第十四章《Agent Swarm 并行协作》](14-agent-swarm并行协作.md)展开。

## 9.20 常见失败模式

本章故障调查里的常见失败包括：

1. 三个 Agent 都查同一张图表，没人查值班手册。
2. Agent 没返回时间窗口，Coordinator 仍把数字写进结论。
3. 一分钟峰值被误写成持续十分钟的阈值满足。
4. 多个 Agent 共享同一错误证据，再用投票放大错误信心。
5. Reviewer 只检查语气和格式，没有核对数据来源。
6. 发生超时后重复发起查询，却不先确认上一次查询是否已完成。
7. Coordinator 在证据不全时仍生成确定性结论。
8. Agent 获得了本不需要的写权限。
9. 报告通过了平均质量门槛，但某个权限违规被平均分掩盖。
10. 小任务也启动多个 Agent，协调成本超过收益。

2026 年公开的 Worse Together 研究研究的是多用户各自委托 Agent、这些 Agent 又共享预算、日程、订单或发布队列的特定场景。论文在 5 个模型、77 个场景、4 类环境中比较不同协作形式；在其测试设置里，单一协调者在四类环境的群体结果都优于逐用户配置的团队。论文还观察到，团队可能在未读完同伴消息时就提交共享订单，导致用户约束没有进入最终决策。[研究说明](https://alignment.anthropic.com/2026/worse-together/)、[论文](https://arxiv.org/abs/2610.00583)。

这项研究不能证明所有 Multi-Agent 都更差：任务是多用户共享资源，目标之间可能冲突，结果也受具体环境与模型影响。但它说明了一个实用边界：消息“已经送达”不等于执行者“已经读到”，共享资源上需要用平台状态和门禁防止过早提交，而不能只靠 Agent 口头承诺。

## 9.21 何时值得拆成多个 Agent：一个决策案例

对故障调查先建立简单基线：一个 Agent 按固定顺序读取三类资料，交付同一格式的报告。再问多 Agent 是否能解决这个基线中的明确瓶颈：

- 若三个只读来源可以独立查询，而且端到端时间是主要问题，可以试并行。
- 若不同资料涉及不同访问权限，可以把工具权限分给不同执行单元，但宿主仍要强制检查。
- 若数据口径经常冲突，可以为独立复核增加一轮验证。
- 若任务只有一两步、资料相同、输出固定，多 Agent 通常只增加成本与排障难度。

方案选择不是架构信仰。固定 workflow、单 Agent、workflow 中局部调用专门 Agent 都可以是合理答案。用配对任务集比较验收成功率、证据缺失、端到端耗时、总成本和权限事件，再决定是否保留并行协作。

## 9.22 从角色到责任：设计一个可审计的协作系统

一个可审计的协作系统应让调查人员能重建这条链：谁创建了任务、分给了谁、每个角色读取了什么、返回了什么、Coordinator 如何处理冲突、谁验收了报告。

| 系统对象 | 应记录的内容 |
| --- | --- |
| 任务 | 目标、范围、禁止动作、验收标准、owner |
| 分配 | 子任务、接收角色、工具权限、预算、截止时间 |
| 消息 | 发送者、接收者、schema 版本、状态、证据引用 |
| 共享状态 | 当前版本、待办、失败与超时状态、证据索引 |
| 交付物 | 报告版本、支持证据、未决项、reviewer |
| 最终责任 | 谁批准了下一步、依据什么权限、审批记录在哪里 |

系统还应限定日志访问和保留周期，避免为了可审计而无限复制敏感数据。发生事故时，日志目标是还原因果链和责任边界，不是把全部用户内容无差别存档。

## 9.23 Debate、Verifier 与投票：三个不同的协作机制

这三种机制回答不同问题：

| 机制 | 要解决的问题 | 故障调查中的用途 | 不能证明什么 |
| --- | --- | --- | --- |
| Debate | 有哪些竞争解释或反例？ | 提出发布导致延迟与其他系统原因两类假设 | 不能证明哪种原因真实 |
| Verifier | 可检查条件是否满足？ | 用同一窗口监控数据核对手册阈值 | 不能替代未定义的业务决策 |
| Voting | 多个候选中哪个更值得复核？ | 让独立 reviewer 标出疑似缺漏的报告 | 多数意见不等于独立证据 |

稳妥的顺序是先提出待验证解释，再用数据源或规则核实可验证的部分，最后把仍然存在的业务判断交给有权限的人。不能把 Judge 的总结、Verifier 的通过或多数票统统叫作“事实”。

## 9.24 小练习

1. 根据本章的合成指标写一份故障简报。分别列出已知事实、支持证据、未决因果和建议的人工下一步。
2. 某 Agent 返回 620 毫秒的 p95，但没有统计窗口。你会把它放进结论吗？说明缺了什么信息，Coordinator 应如何补查。
3. 设计三个子任务的消息 schema 和权限表。指出哪两项可以并行，哪一项必须等待结果。
4. 给单 Agent、固定 workflow 和 Multi-Agent 设计一组配对评测。说明如何控制任务、预算、工具、验收者和成本口径。
5. 构造一个“报告建议回滚但 Agent 无回滚权限”的边界测试。证明工具服务器会拒绝越权调用，同时记录人工审批的独立责任。
6. 在 9.18 的合成审计代码中，找到权限违规、未解决冲突和重复劳动分别怎样影响结果。代码状态是静态审阅，未运行；不要把预置输出当成本地执行结果。
7. 设计一条 timeout 恢复路径：查询超时后怎样先检查原任务状态，防止重复查询或误把 unknown 记成成功？

## 9.25 本章小结

多个 Agent 可以把彼此独立的工作并行处理，也可以用独立角色检查遗漏；代价是消息、协调、验证、权限治理和排障成本。合适的判断顺序是：先定义任务合同，找出单 Agent 的真实瓶颈，确认子任务是否可以安全拆分，再设计消息和证据接口，最后用相同任务和预算做评测。

协作结果必须能追溯到证据。冲突不能靠语气或多数票消除；高风险动作不能因为 Agent 互相同意就获得权限。若单 Agent 或固定 workflow 已经能以更低成本达到同一验收标准，就没有必要把它改成 Multi-Agent。下一章[《Agent 评估》](10-agent评估.md)会进一步讨论如何设计任务集、verifier 和成本口径。

本章的资料入口：

- [OpenAI Agents SDK：Agent orchestration](https://openai.github.io/openai-agents-python/multi_agent/)：协调器调用专门 Agent、handoff 和代码编排的实现模式。
- [OpenAI Agents SDK：Tracing](https://openai.github.io/openai-agents-python/tracing/)：运行 trace 可记录的模型、工具、交接和 guardrail 事件。
- [Anthropic：How we built our multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system)：一项发布方内部 research eval 与并行研究系统实践；数字应按其任务和配置理解。
- [Worse Together 研究说明](https://alignment.anthropic.com/2026/worse-together/)与[论文](https://arxiv.org/abs/2610.00583)：共享资源下的多用户多 Agent 协作实验及其边界。
