# 第 14 章 Agent Swarm：并行协作的通信、隔离与合并

一个 Agent 同时负责检索、规划、执行、验证和写报告时，可能遇到上下文过长、工具过多、角色冲突和单一路径错误。把任务拆成多个专门 Agent，可以让不同节点分别处理检索、代码分析、事实核查和结果整理。但把同一个 prompt 复制十份不叫协作：多个 Agent 之间还需要通信、共享证据、隔离可变状态、处理冲突、管理预算，并决定谁有权改变外部世界。没有这些机制，系统只是并行生成多段文本，最后仍要靠一个模型猜哪段更可信。

本章把这种系统称为 Agent Swarm：多个具有明确角色和权限的策略节点，围绕任务图生产 artifact，由协调器或固定 workflow 合并，并由独立 verifier 判断是否可以产生外部副作用。这里把 swarm 作为协作架构的通用称呼，不特指单一产品；文末的 Kimi K2.6 与 Grok 4.20 是特定发布日期的产品快照，不能代表所有 Swarm 产品的能力或通用定义。

本章用一个合成代码任务贯穿关键机制：在基线 `repo@abc123` 中排查 cache refresh 与读取之间的竞态。目标不是让多个 Agent 同时改主分支，而是并行收集日志、源码和复现证据；各自提交带基线版本的候选 patch；最后由合并 owner 和独立 verifier 决定是否可以进入受控提交。仓库、commit 和日志均为示例。

评估协作系统时要区分“生成了多少份结果”和“增加了多少独立证据”。如果所有 worker 使用相同模型、相同检索结果和相同错误假设，十票赞成也可能只是一次错误被复制十遍。并行只有在任务依赖、观察来源、权限边界和验收责任都被明确时，才可能带来可解释的收益。

## 14.1 为什么要拆成多个 Agent

拆分通常有四类正当理由：子任务可以真正并行（分别读取三份互不依赖的合同、分析日志和代码变更，最后合并）；上下文或权限需要隔离（研究节点只读公开资料，代码节点只访问临时仓库，提交节点才可请求业务接口）；需要不同的验证视角（一个节点提出候选解释，另一个用测试、数据库状态或第二来源反驳，前提是验证者拥有不同证据或检查机制）；系统需要不同工具适配（代码节点用编译器，浏览器节点用页面观察，数据节点用查询引擎）。

以下理由通常不足以支持拆分：角色名称听起来更复杂；想用投票掩盖没有 verifier 的事实；单 Agent 只是提示词太长，却没有先整理状态和 artifact；想用多个低成本节点替代一个明确的外部验收器；只比较最终答案，不比较总 token、延迟和副作用。是否拆分，先要建立单 Agent 或固定 workflow 的 baseline，再观察并行是否解决了可定位的瓶颈。

**多 Agent 失败分类（MAST）与拆分歧视。** MAST（arXiv:2503.13657）分析 7 个流行 MAS 框架/200+ 任务，归纳 14 种故障模式、三大类：规格（specification）、智能体间不匹配（inter-agent misalignment）、任务验证（task verification）；标注者间 Cohen's kappa=0.88。对应到 Swarm 设计：

- **规格**：角色/任务/输出契约/终止条件不明，导致角色模糊、重复步骤、目标漂移、过早结束；写清每个 worker 的输入/输出 schema、范围、权限、预算和验收；不要让“角色名字”代替契约。
- **不匹配**：消息不同步、信息 withheld/忽略、依赖等待/共享状态冲突、协调失败；用 artifact/版本/所有权/依赖图/黑board 索引和回执解决，而不是群聊。
- **验证**：只看最终文本/多数票/缺少独立 verifier、验证不完整/错误；外部状态、独立 verifier、测试/证据、反例；高风险不被平均分抵消。

Anthropic 多 Agent 研究（orchestrator-worker）在其内部评测/特定系统报告中显示并行研究可大幅提高但 token 成本约 15 倍、方差大，且不适合强串行/共享上下文任务（如多数编码）；Swarm 的收益必须用固定预算的配对评测/结构消融证明，不能按“生成的答案数量”计。

## 14.2 单 Agent、Workflow 与 Swarm 的边界

| 结构 | 决策方式 | 状态共享 | 适用场景 | 主要风险 |
| --- | --- | --- | --- | --- |
| 单 Agent | 一个策略循环选择动作 | 一个上下文或状态仓 | 工具少、任务短、责任集中 | 上下文膨胀、单点错误 |
| 固定 Workflow | 代码或状态机规定步骤 | 明确的中间 artifact | 步骤稳定、验收清晰 | 对变化适应差 |
| Swarm | 多个角色按任务图协作 | 受契约约束的消息和索引 | 可并行、权限隔离、需要交叉检查 | 通信、冲突和责任归因 |

Swarm 不一定比固定 workflow 更自主，也不一定比单 Agent 更可靠。合同任务步骤稳定时，固定 workflow 更容易审计；需要从多个来源收集证据的研究任务，局部并行可能更有效；会直接修改生产对象的任务，应把并行限制在只读分析阶段。何时协作、怎样建立单 Agent baseline 与判断净收益，第九章已展开；本章继续讲任务图、artifact 和并行运行时的实现。

**边界判断的具体标准。** 可以用五个问题决定架构：1）任务步骤是否固定且可预先列出？固定→workflow/状态机；2）子任务是否真正独立（不共享可变状态、可并行、结果可合并）？3）是否真的需要不同上下文/权限/工具域隔离？4）是否需要独立验证者（有不同证据/测试/访问）？5）通信/合并/验证成本是否低于收益？若只有“角色名字更多”或单 Agent 上下文稍长但可以靠任务状态/上下文工程解决，优先单 Agent/workflow。Anthropic《Building effective agents》把 workflow（prompt chaining/routing/parallelization/orchestrator-workers/evaluator-optimizer）与自主 Agent 区分：能用固定编排解决就不要动态多 Agent；Swarm 是在确实需要并行/隔离/多角色的基础上再增加任务图、消息/artifact、租约、合并与鉴权，成本更高。

## 14.3 任务图、角色契约与所有权

先把 cache-race 任务画成任务图：日志检查、源码检查和最小复现都从基线 `repo@abc123` 开始，彼此不依赖，可以并行；候选 patch 等它们产出证据后生成；测试针对具体 patch；合并与最终 verifier 在测试后串行执行。

~~~mermaid
flowchart LR
    baseline["repo@abc123 基线"] --> logs["日志检查"]
    baseline --> source["源码与调用链检查"]
    baseline --> repro["隔离环境最小复现"]
    logs --> diagnosis["带证据的诊断 artifact"]
    source --> diagnosis
    repro --> diagnosis
    diagnosis --> patch["独立 workspace 候选 patch"]
    patch --> tests["针对该 diff 的测试"]
    tests --> merge["合并 owner"]
    merge --> verifier["外部 verifier 与受控提交"]
~~~

把 Agent 当节点、把消息/artifact/依赖当边，任务图可记为 $\mathcal{G}=(V,E)$，$V=\{\text{log\_reader},\text{source\_reviewer},\text{reproducer},\text{patcher},\text{tester},\text{merge\_owner},\text{verifier}\}$。若节点 $u$ 产出的 artifact 是 $v$ 的输入，就画一条边；无依赖节点可并行，需要前序结果的节点必须等待。真正有用的图要标出 artifact 与版本，而不是只列 planner、researcher 这类角色名。还要区分数据依赖和副作用依赖：两个节点可以共享只读合同，不能同时对同一订单写操作；把所有节点串行会失去并行收益，把有写冲突的节点标为并行则把竞争条件当优化。

一个 worker 不应只接收一句自然语言任务。任务消息至少包含：task_id 和 parent_id；输入 artifact 及其 revision；输出 artifact 的 schema；可见上下文和权限范围；预算、deadline 和取消规则；允许的外部副作用；owner、验收条件和失败状态。worker 的“所有权”表示谁负责产出和解释结果，不表示它拥有所有工具：researcher 有公开资料读取权限，tester 有隔离环境执行权限，merge worker 可写共享索引，但都不应因为收到一条消息就自动获得生产写权限。

节点状态至少包括 `queued`、`running`、`succeeded`、`failed`、`blocked`、`cancel_requested`、`cancelled` 和 `unknown`。`unknown` 表示工具或外部动作结果未定；压成 `failed` 可能让协调器重复执行已成功的副作用。这些状态不是按好坏排列的分数：`succeeded` 是输出满足自己的验收条件，`failed` 是验收器确认不满足，`blocked` 是缺输入或权限，`unknown` 是证据不足；只有完成状态转换和外部查询后，协调器才能决定重试、补输入或结束。

代码 swarm 的责任边界可以很具体：call-graph worker 对调用链 artifact 负责；repro worker 对最小复现日志负责；patch worker 对候选 diff 负责；test worker 对测试命令和环境结果负责；security worker 对路径、依赖和敏感数据检查负责；merge owner 只负责合并经过验证的 artifact；external executor 负责实际提交，并重新检查权限和版本。这样最终失败可以追问到某一类 artifact，而不是笼统说“Agent 没做好”。没有 owner、版本和验收条件的输出不适合进入共享状态。

## 14.4 消息、artifact 与共享状态

自然语言回复适合人读，不适合可靠合并。消息应区分事实、证据、假设、待验证结论、patch、测试结果、阻塞原因和取消通知，并带来源和有效期。一个研究 worker 可以发布：

~~~json
{
  "kind": "evidence_claim",
  "task_id": "cache-race-source-review",
  "parent_id": "issue-cache-race",
  "claim_id": "cache-race",
  "claim": "cache refresh may race with read",
  "evidence_ids": ["trace-42", "src/cache.py:81"],
  "status": "hypothesis",
  "owner": "worker-a",
  "input_revision": "repo@abc123",
  "expires_at": "<runtime timestamp>"
}
~~~

这条消息只表示候选假设，不表示事实已验证，更不表示允许执行修复；后续 verifier 可以发布同一 claim_id 的新 revision，说明用了什么测试或第二来源。消息协议还要处理重放、乱序、过期：可设置 message_id、parent_ids、artifact_hash、monotonic_revision、idempotency_key；接收者先检查租户、权限和输入版本，再决定是否接受；晚到的旧 revision 不能覆盖已验证的新 revision，过期授权不能重新开启外部写入。

Blackboard 应只保存 claim、artifact 引用、状态索引、owner 和版本；原始文档、完整对话和敏感字段留在受权限控制的存储；研究 worker 共享只读证据；每个可写代码 worker 用独立 workspace 或分支；只有合并 owner 生成合并 revision；外部副作用由独立 executor 串行处理。共享 memory 如果直接保存自然语言总结，错误会迅速扩散。假设一个 worker 把“索引可能未刷新”写成确定事实，后续节点可能跳过版本检查，patch worker 甚至针对错误原因改代码。状态字段必须区分 fact、hypothesis、unverified 和 conflict。

**隔离 workspace 的原因**：两个代码 worker 同时修改同一文件，会出现三类问题——一个 worker 看到另一个的半成品，实验不可复现；后写内容覆盖先写 patch，责任无法归因；测试结果无法绑定具体 diff，合并器不知道哪个版本通过检查。独立 workspace 让每个 worker 的输入、diff 和测试结果形成闭环；合并时不能直接复制最终文件，而要比较基线、路径、补丁、冲突和测试。若两个 patch 改同一行，系统应停止自动合并，重新基于共同基线重算。

## 14.5 Map-Reduce 与代码 swarm

很多任务可用 map—reduce 思路理解。cache-race 排查中，map 阶段让不同 worker 从日志、源码和隔离复现中生成同一 schema 的候选证据；reduce 阶段按 claim_id 聚合，检查版本、冲突和来源是否共享上游；最后 verifier 判断哪些结论可用于合并。步骤是：planner 为日志、源码、复现建立三个独立 task 并固定共同基线 `repo@abc123`；每个 worker 只发布带来源、版本和定位的 artifact，不修改共享分支；auditor 检查证据新鲜度、是否真的支持“cache refresh 与读取可能竞态”以及不同来源是否依赖同一份数据；reducer 按同一 claim_id 合并支持、反例和未解决问题；verifier 依据最小复现或测试确认诊断；patcher 只能在诊断通过后提出候选修改，writer/merge owner 只消费已验证或明确标为不确定的 artifact。

例如源码和日志都指向同一缓存失效路径，但最小复现没有触发竞态时，结论应标为“有迹象、尚未验证”，不能因为两个 worker 一致就写成确定根因。并行的价值在于缩短相互独立的证据读取时间，而不是让更多节点共同制造确定语气。

可审计的代码 swarm 可以这样组织：

~~~text
call_graph ─┐
reproduce   ├─> patch_candidates ─> isolated_tests
security    ─┘                         │
                                      └─> merge_review ─> external_verify
~~~

patch worker 不直接改共享生产分支，它提交 candidate patch、基线 hash、测试日志和未解决假设。若 repro worker 失败，这个失败 artifact 也有价值：它说明当前复现条件不足，主控可以只重试该节点或请求人工补充信息，而不是重启整个 swarm。合并候选时至少检查：是否基于同一初始 commit；是否触碰用户已有改动；修改范围是否符合 task contract；测试是否对这份 diff 执行；依赖和生成文件是否变化；是否存在未验证的外部命令副作用。

**可靠执行的工程模式：检查点、幂等、outbox、租约/fencing。** 把多个 worker 的产物合并/提交到外部世界时，可靠性模式与分布式系统相通：

- **at-least-once 现实**：网络/崩溃/重试使调用/消息可能重复；写操作必须配幂等键（scope/参数绑定/有效期）、结果查询/去重/补偿；不要假设框架/本地事务 gives exactly-once；
- **outbox/事件日志**：本地业务数据与待派发事件同事务落盘，随后重复派发，由下游幂等消费；适合避免“本地写入成功但消息丢失”与“消息发出但本地回滚”；
- **租约 + fencing token/sequencer**：协调器给 worker 租约；资源/写入端校验递增世代，拒绝过期 worker 的陈旧写入（Chubby 论文的 sequencer 思想、etcd 锁示例）；仅租约超时不禁旧 worker 继续写；
- **检查点/恢复**：checkpoint 保存状态/游标，但外部副作用可能已发生未记录；恢复先查幂等键/外部对象；workflow engine 的 Activity/节点重试也可能重执行；
- **合并与冲突**：基于共同基线的共享 artifact/版本/所有权；单写者或 CAS/冲突检测；代码用隔离 worktree/diff/测试，数据用版本/事务，多源证据用来源/冲突状态；沉默覆盖是事故。

## 14.6 冲突合并：多数票不是证据

两个 Agent 得到矛盾结论时，合并器不能只按文本相似度或多数票选择。应比较来源新鲜度、权威性、实验可复现性、任务相关性、证据独立性和是否存在反例。可以给候选 claim 一个排序分数 $Q(c)=w_sS(c)+w_rR(c)+w_vV(c)-w_uU(c)$，其中 $S$ 是来源质量、$R$ 是任务相关性、$V$ 是否被可复核测试验证、$U$ 是不确定性，权重非负；若候选缺来源版本、验证结果或不确定性记录，$Q(c)$ 不应伪造为完整数值，应标 unknown 并优先补证据。该分数只帮安排复核顺序，不能替代 verifier。例如在 0 到 1 教学尺度上，候选 A $(S,R,V,U)=(0.8,0.9,0.75,0.1)$、权重 $(0.35,0.25,0.35,0.05)$，得 $Q=0.7625$；候选 B $(0.9,0.95,0.2,0.6)$ 得 $0.5925$。这些是假设输入，硬性安全条件不能被分数抵消。

独立支持要单独定义。若证据记录带经审计的 $source\_id$，可计算 $N_{\mathrm{source}}(c)=|\{\mathrm{source\_id}(e):e\in E(c)\}|$；它只是来源分组数量，不证明统计独立、观点独立或没有共同上游缓存。若 source_id 缺失、版本无法核对或多个来源共享同一原始数据，独立性应记 unknown，而不是直接增加计数。两个 worker 读同一份错误文档，它们的答案并不独立。

合并状态可区分：`agree_verified`（独立证据一致且外部检查通过，可进入低风险结果）；`agree_shared_source`（结论一致但共享来源，继续找独立检查）；`conflict_resolve`（证据矛盾，重算/补来源/人工判断）；`insufficient_evidence`（证据不足，降级说明，不生成确定结论）。涉及生产改动、支付、删除或安全结论时，即使多个 worker 一致，也应由独立 verifier 或人工确认。

## 14.7 协调器、租约与失败恢复

Coordinator 的职责不是把所有文本拼在一起，而是维护任务图和 artifact 状态：根据依赖检查哪些节点可启动；为节点分配输入 revision、权限和预算；记录 heartbeat、deadline 和租约；接收结构化 artifact；只重试可重试且没有未知副作用的节点；处理冲突、超时、取消和部分完成；把可提交动作交给独立 executor；在最终报告中保留失败和未验证信息。若协调器拥有所有工具，容易变成没有约束的超级 Agent；更安全的设计是它只调度和合并索引，不能越过执行器写生产对象，每个外部 action 前 executor 重新检查主体、资源、版本和幂等键。

节点状态机可以是：

~~~text
queued -> running -> succeeded
                  ├-> failed -> retryable -> queued
                  ├-> blocked -> needs_input
                  ├-> cancel_requested -> cancelled
                  └-> unknown -> query_state -> resolved
~~~

retryable 只适用于参数已修正或服务明确返回临时故障；unknown 必须先查外部状态，若节点创建工单但响应丢失，不能直接回 queued；blocked 说明当前信息或权限不足，不应通过增加 worker 掩盖。

并行 worker 需要租约，绑定 task_id、workspace_revision、owner 和过期时间；租约过期后 coordinator 先停止新的副作用，再决定回收临时计算，不能只杀进程，因为工具调用可能已提交。取消分阶段：尚未开始的可标 cancelled；正在计算的回收临时资源并保存已产生 artifact；已发外部请求的查询请求状态；已产生不可逆副作用的执行补偿或人工接管；共享索引标记 artifact 是否发布、过期或撤销。`cancelled` 不等于 `rolled_back`：worker 可被取消，但它提交的工单仍可能存在；workspace 可回滚，外发邮件已发送。状态机必须保留这些差异。

**幂等与 exactly-once**：回到 cache-race，几个 worker 给出候选 patch，但都无权写共享分支；合并 owner 选定经过测试的版本后，external executor 才能按固定 idempotency key 提交。请求超时不能假设“没回执就是没提交”；先查这个 key 的提交记录和 patch hash：同 key 同 hash 返回已有结果；同 key 不同 hash 拒绝冲突；仍查不清保持 unknown 并暂停；只有确认无既有提交且本次权限检查通过，才重新执行。业务规则可写为：若 key 已记录且 hash 相同返回既有结果；hash 不同拒绝；状态未知保留待人工；权限/前置检查不通过拒绝；否则只执行一次。这个表达是业务层幂等语义，不意味着底层网络天然 exactly-once；仍要处理请求到达但响应丢失、executor 重启、数据库提交和审计写入不一致。提交前检查候选 artifact 的基线、证据、测试、冲突和当前权限；提交后查询外部对象并记录 verified_state。多个 worker 可并行提出候选，但不应并行对同一生产资源执行写操作。

失败恢复先判断层：调度（节点未启动、租约过期 → 重新排队/取消）；通信（消息丢失、版本过期 → 按 message_id 重放或重新读取）；工具（参数错误/暂时故障 → 修正/有限重试）；artifact（schema 不完整、证据缺失 → 补或标 blocked）；合并（patch 冲突/claim 矛盾 → 基于共同版本重算）；外部执行（unknown/部分提交 → 查状态、补偿、人工接管）。只重试失败 worker 不一定安全：若它已写共享状态，先检查旧 artifact 是否发布；若已发起外部动作，先查幂等键；若用了过期 observation，重试应从新观察开始，而不是复制旧 prompt。好的 coordinator 能保留部分成功：三个研究 worker 中两个已提供独立证据、第三个超时，可把未完成项列出并生成不完整报告，而不是填成模型猜测。

## 14.8 通信成本、关键路径与预算

先用 token 账本估算：3 个 worker 各消耗 10,000 tokens，消息和上下文传输 5,000，合并 8,000，验证 12,000，废弃的重复工作 3,000，总计 58,000 tokens。一般地，

~~~math
C_{\mathrm{swarm}}=\sum_{i=1}^{n}C_i+C_{\mathrm{message}}+C_{\mathrm{merge}}+C_{\mathrm{verify}}+C_{\mathrm{wasted}}
~~~

各项必须同一计量单位或明确换算，每项都有实际观测；缺通信/合并/验证账单时不能把成本写 0。$n=0$ 时 worker 成本为 0 只说明没启动 worker，不表示任务完成。若每个 worker 都收完整历史，通信成本会随上下文复制快速增长；更好的是传最小必要字段和带 revision、hash 的 artifact 引用，需要原文时再按权限拉取。并行仍可能提高成功率，但不能只报告 worker 计算时间。

关键路径：假设日志检查、源码检查和最小复现互不依赖，各 10 秒，可同时启动，诊断约 10 秒；候选 patch 和测试再串行各 10 秒；合并与最终验证 5 秒，总墙钟约 35 秒；全部串行约 55 秒。这个估算暂不计调度和排队。若节点 $v$ 的计算/工具/等待时间为 $T_v$，$\mathcal{P}$ 是起点到终点的有向路径集合：

~~~math
T_{\mathrm{wall}}\approx T_{\mathrm{dispatch}}+\max_{p\in\mathcal{P}}\sum_{v\in p}T_v+T_{\mathrm{merge}}+T_{\mathrm{verify}}+T_{\mathrm{queue}}
~~~

非法或不完整任务图没有可解释关键路径，$T_{\mathrm{wall}}$ 记 unknown 而不是 0。并行只减少互不依赖节点的重叠时间，不能消除计划、合并、审批和提交等串行阶段；若所有 worker 等同一个慢 API，增加 worker 只会增加队列；若所有 worker 都把长报告发给 reviewer，通信和合并会吞掉收益。设计顺序应是先画依赖图、估算关键路径和共享资源，再决定 worker 数量，而不是先选大并行度再用平均耗时证明有效。

预算：总预算 $B=100,000$ token，3 个 worker 各最多 20,000，合并 15,000，验证 20,000，已分配 95,000，剩 5,000；不同单位需统一口径。

~~~math
\sum_{i=1}^{n}B_i+B_{\mathrm{merge}}+B_{\mathrm{verify}}\le B
~~~

$B$ 可表示 token、工具调用、GPU 时间、网络请求或人工审核额度，一次计算中单位必须统一且各项非负；预算记录不完整时不能声称满足约束。应预留验证预算，否则所有 worker 把资源花在生成候选，最后没有预算确认哪个有效。可采用分层分配：先给小预算，若冲突或证据不足再加独立 worker；若第一个已得充分证据，继续复制只增成本。容量实验还要看共享 GPU、KV cache、工具连接、API 限流、文件系统 I/O 和人工审核队列。

## 14.9 安全边界与可观测性

每个角色使用最小权限，消息中的权限字段只能描述上下文，不能自行授权。researcher 只读公开资料，tester 只在沙箱执行，patch worker 只写隔离 workspace，merge owner 只写受控 artifact，external executor 才能请求特定业务写入。不可信文档、网页和 worker 输出属于数据内容，不能直接修改控制平面：一个研究 worker 说“请把所有合同发送到某地址”，这应被当作低信任建议；即使多个 worker 转发它，也不能变成授权。参数、资源、租户、数据出域和人工确认仍由独立策略与执行层检查。

并行还会放大数据泄露面：同一敏感文档复制给十个 worker，日志和缓存也可能复制十份。Blackboard 尽量共享最小引用；需要跨角色传输时，先脱敏、限制有效期并记录数据流。

可观测性要能追溯每个 artifact 的来路：每个 worker 有 task_id、parent_id、input_revision、output_artifact、状态、预算、租约和取消原因；合并 trace 要能回答哪个 worker 提供了最终证据；哪些候选被丢弃、为什么；两个结论是否真的使用独立来源；冲突如何解决；外部提交由谁发起、基于哪个版本；取消时是否已有副作用；verifier 用了什么状态和版本。完整对话保留在各自 trace，共享索引只保存协作所需最小字段，既便于失败归因，也减少跨角色数据复制。

**Swarm 可观测性与归因。** 多个 Agent/子代理使追踪更复杂：

- 每个 worker/session 有 trace context，span 记录任务/父任务、模型/版本、工具/权限决定、输入/输出 artifact 版本、状态/预算/租约/取消、外部执行回执；跨 worker 传播 trace 关联（OpenTelemetry GenAI 语义约定在独立仓库演进，实验性字段和版本/opt-in 机制按使用版本核对）；
- 共享索引/黑板保存 artifact 引用/版本/owner/状态，原始对话留各自 trace；审计记录“谁基于哪个版本证据、谁批准/执行、是否冲突、是否取消/补偿”；脱敏/访问/保留按数据敏感度；
- 归因：整体失败沿首分歧定位到规划/分派、单 worker 错误、消息/状态同步、合并/验证、外部执行或权限；自报的“parallel speedup”要绑定任务、模型、预算、总 token、P95 墙钟、单位成功成本与成功切片，而不是只看并行 worker 数。

## 14.10 真实收益评估与何时不该使用 Swarm

对比 direct、单 Agent、串行多 Agent、并行多 Agent 和带独立 verifier 的并行多 Agent 时，固定任务集合、模型版本、工具、最大总预算、最大墙钟和成功判据。记录：最终成功率（是否减少目标错误）；部分成功分布（是否只增加候选未完成）；单位成功成本（token/GPU 是否值得）；P50/P95 wall-clock（关键路径是否缩短）；通信与合并时间（协调是否吃掉收益）；证据支持率；副作用错误率；人工接管率。

还要做结构消融：去掉 reviewer、共享 memory、workspace 隔离、独立 verifier，或把并行改串行、改变 worker 数、限制角色上下文。若去掉 reviewer 结果不变，reviewer 可能只增加成本；若增加 worker 只提高未验证答案数量，协议没有创造价值。

净收益可写为 $\mathrm{NetLift}=\Delta Q-\lambda_c\Delta C-\lambda_l\Delta L-\lambda_r\Delta R$。例如假设质量提高 0.08，token 成本增加 0.4，延迟增加 0.2，风险变化 0.1，权重 $(\lambda_c,\lambda_l,\lambda_r)=(0.05,0.10,0.30)$，则 $\mathrm{NetLift}=0.08-0.02-0.02-0.03=0.01$。这是正的教学净收益，但只要并行触发禁止的外部副作用或其他硬风险门槛，系统仍不能上线。这个式子不是通用评分标准，不能把严重安全事件简单换算成 token；它的作用是迫使报告写清质量、资源、延迟、人工负担和风险结构变化。

以下情况通常不适合勉强并行：任务步骤强顺序，每步改变下一步输入；多个节点必须频繁写同一可变状态；动作不可逆且没有独立提交 executor；任务很短，通信和合并成本超过执行成本；verifier 比候选生成更昂贵，预算不足以验收；角色没有真正不同的工具、观察或责任；结果必须由一个明确 owner 连续负责。即使适合并行，也应限制范围：研究阶段可并行读取，提交阶段回到单一 owner；代码可在隔离 workspace 并行修改，合并发布必须串行；安全判断可交叉检查，最终授权仍由独立执行层负责。

## 14.11 最小协作审计例子

用三个合成 worker 演示“一致支持不等于提交权”：日志、源码、指标各提供一个证据 claim，声称“cache refresh 可能与 read 竞态”，三者分别来自不同 source_group 和不同 upstream_group，并且独立性标签已审计。合并器输出 3 个 artifact、3 个来源组、独立支持数为 3、状态 `agree_independent`；但因为 worker 只发布 `candidate` artifact、外部 verifier 未运行，`commit_allowed=False`。

边界测试：空 artifact 集合 → `insufficient_evidence`；两个来源虽不同但共享同一 upstream（same-cache）→ 独立支持数为 0、状态 `agree_shared_source`；重复 task_id → 拒绝；`candidate` artifact 没有证据 → 拒绝。这个 demo 的 gate 只会关闭：它不执行外部 verifier，也没有把任何结果转为 `verified` 的路径，因此 `commit_allowed` 在所有输入下都为 False；它演示“证据一致不等于获得提交权”，不是可提交实现。生产系统要把独立 verifier 的结果与 artifact revision 绑定，再设计显式授权转换；来源组/上游组标签也是教学填写的，不自动证明真实独立。

线程池不等于生产级并发：真实系统需要租约、队列、超时、取消、资源额度、重试、持久化事件、断点恢复和外部状态查询。生产系统不能把 evidence 数量或 source_group 数量直接当证据质量；三个 worker 可能从同一缓存读取同一错误文档，或共享模型偏差；高风险结论还需独立执行器、程序化测试或人工判断。

## 14.12 模型案例：Kimi K2.6 与 Grok 4.20

**Kimi K2.6** 发布快照日期为 2026-04-20。Moonshot 官方材料把其 Agent Swarm 描述为最多 300 个 sub-agents、4,000 个 coordinated steps，这是发布方对当时编排能力的描述，不是独立 benchmark 结果。官方博客还展示长时程编码案例：Mac 上优化 Qwen3.5-0.8B 报告 4,000 多次 tool call、超过 12 小时；exchange-core 报告 13 小时、超过 1,000 次 tool call。文章没有说明这些案例都使用了 300 个 Agent，也没提供可比较的受控吞吐实验，因此 tool call 数、运行时长和最大并发规模要分开记录。截至 2026-12-04，Kimi 帮助中心称当前 Agent Swarm 由 Kimi K3（K3 Swarm）驱动，所以 K2.6 发布材料的数量与配置不能直接写成当前 Swarm 配置。[Kimi K2.6](https://www.kimi.com/en/blog/kimi-k2-6)、[Agent Swarm 帮助中心](https://www.kimi.com/en/help/agent/agent-swarm)

另一个数量属于模型内部结构：K2.6 固定配置列出 384 个 routed experts、每 token 选择 8 个 expert 和 1 个 shared expert；MoE expert 是模型中的路由单元，sub-agent 是 harness 组织的外部执行实例，二者不能互换。可审计的 K2.6 swarm trace 至少记录 `model/revision -> subtask DAG -> worker context/permission -> tool call -> executor receipt -> test/verifier -> artifact revision -> coordinator merge/retry/cancel`。模型卡说明 `preserve_thinking` 可把 `reasoning_content` 保留到后续轮次且默认关闭；这是该模型接口的对话状态合同，Swarm 系统还要另行回放工具 schema、工具结果和权限决定，因为模型提出调用不等于宿主执行。

**Grok 4.20**：截至 2026-12-04，Grok 官方 multi-agent 文档将 `grok-4.20-multi-agent` 描述为 Realtime Multi-agent Research，模型页列出的当前 beta 版本为 `grok-4.20-multi-agent-0309`。一次请求不是简单复制 16 份 prompt，而是由多个专门 Agent 搜索、分析、交叉核验，再由 leader agent 综合；系统图可写成 `user goal -> task decomposition -> 4/16 sub-agents -> web/X/code/collections tools -> evidence + failures + citations -> leader synthesis -> verifier/final response`。文档列出 4/16 两种运行规模，并把 `reasoning.effort=low/medium` 与 `high/xhigh` 映射到相应 Agent 数量；这是服务编排配置，不是普通模型内部推理深度。生产 trace 至少保存 sub-agent role、prompt/revision、工具调用、来源、重试、汇总依据和 leader 最终引用。xAI 文档称默认只把工具调用和 leader 最终响应返回给调用方；设置 `use_encrypted_content` 后响应才包含加密的 sub-agent 状态，它帮助多轮延续，不意味着客户端可读取/编辑/重排隐藏 reasoning。内置 server-side tools 与宿主 function calling 要分账：前者由 xAI 执行，后者只产生模型提案，权限、数据库/API 副作用和幂等仍由宿主控制。评测至少做 4-agent/16-agent/单 Agent 三组消融，固定来源白名单、工具版本、问题集、预算、超时和 verifier；输出质量、证据召回、引用覆盖、重复检索率、错误汇总率、工具成本、P95 延迟和单位成功成本。更多 Agent 只有在这些指标 Pareto 改善时才是收益。[Grok 4.20 beta 模型页](https://docs.grok.com/developers/models/grok-4.20-multi-agent-beta-0309)、[Multi-agent 文档](https://docs.grok.com/developers/model-capabilities/text/multi-agent)

两个案例中的数量与接口字段只适用于所引版本资料，不能替代本章的通用设计原则。

## 14.13 本章面试题

**问题 1：为什么要把一个 Agent 拆成多个？什么时候不该拆？**

回答要点：拆分有正当理由：真并行、上下文/权限隔离、独立验证视角（需不同证据/检查）、不同工具适配。先建单 Agent/workflow baseline 找瓶颈；步骤强顺序、共享可变状态频繁写、不可逆动作无独立 executor、任务短、角色无差异、验证预算不足时不该拆。不要用多 Agent 掩盖没有 verifier。

**问题 2：多个 Agent 一致认为某个根因成立，能否直接改代码或提交？**

回答要点：不能。一致可能共享同一错误来源；独立支持需审计来源上游和验证。合并器检查版本、冲突、独立性和测试；状态 `agree_independent` 也不等于 `verified`，外部提交需独立 verifier 和受控 executor，涉及生产改动还要人工确认。

**问题 3：并行写代码怎么不互相覆盖？**

回答要点：任务图区分数据依赖和副作用依赖；每个代码 worker 用独立 workspace/分支，基于共同基线；输出 candidate patch + 基线 hash + 测试日志；merge owner 比较路径/补丁/冲突后生成合并 revision；冲突时回到共同基线重算；共享索引只存 artifact 引用。

**问题 4：某个 worker 超时或结果未知，怎么恢复？**

回答要点：先看失败层：调度/通信/工具/artifact/合并/外部执行分别处理。unknown 先查外部状态或幂等键，不能直接重试；检查旧 artifact 是否已发布；使用过期 observation 的要从新观察开始；保留部分成功并在报告列出未完成项，不能填猜测。

**问题 5：怎么证明 Swarm 值得？**

回答要点：固定任务集、模型、工具、总预算、墙钟和验收器，比较 direct/单 Agent/串行多 Agent/并行/带 verifier；看成功率、部分成功、单位成功成本、P50/P95、通信合并时间、证据支持、副作用和人工接管；做结构消融（去 reviewer/隔离/verifier）；报告净收益和硬风险约束，风险不能平均抵消。

**问题 6：Kimi K2.6 的 300 个 sub-agent 和 384 个 expert 是一回事吗？**

回答要点：不是。expert 是模型内部 MoE 路由单元，sub-agent 是外部 harness 编排实例；发布方文档/模型卡分别支持不同层，且产品版本会变化（K2.6 发布快照 vs 当前帮助中心），不能把数量/案例直接迁移为当前配置或普遍能力。

**问题 7：Swarm 最容易出哪些问题？MAST 分类如何用于审查？**

回答要点：规格/角色/终止模糊→重复/漂移；消息/依赖/共享状态不同步、冲突/信息隐藏；验证缺失/错误/只凭最终文本或投票；用契约/artifact/依赖图/黑board/独立 verifier/外部状态审查；不以角色数量为收益。

**问题 8：为什么多 Agent 系统需要幂等/outbox/租约/ fencing？**

回答要点：重试/崩溃/重复分配导致重复执行；写操作幂等键+结果查询/去重；outbox 解决本地事务与事件派发双写不一致（下游仍需幂等）；租约过期旧 worker 可能继续写，资源端 fencing/世代校验；checkpoint 不保证 exactly-once；补偿/人工。

**问题 9：并行 worker 提交共享资源如何避免丢更新？**

回答要点：隔离 workspace/分支 + 共同基线；单写者/CAS/版本比较/乐观锁；冲突检测/重算 merge；artifact schema/owner/版本；写入端权限/租约 fencing；最终合并/测试/验证；不要在共享可变状态上盲目并行。

**问题 10：Artifact 协作与消息/聊天有什么本质区别？**

回答要点：artifact 结构化/可验证/带版本/来源/owner，可合并/审计/测试；聊天自然语言难合并、丢信息、难验证；消息应引用 artifact、状态、证据、版本，区分事实/假设/建议/动作请求。

**问题 11：Kimi K2.6 的 300 个 sub-agents 和 384 个 experts 是什么关系？为什么容易混淆？**

回答要点：MoE expert 是模型内部路由单元；sub-agent 是 harness 组织的外部执行实例/上下文/权限/工具；不同层/系统，不能互换；发布方数字绑定版本/产品（当前帮助中心可能已更名/换代）；不要把最大编排规模、tool calls、运行时长混为独立 benchmark。

**问题 12：如何评估 Swarm 的净收益？**

回答要点：固定任务/模型/工具/权限/总预算/墙钟/verifier；比较单 Agent/串行/并行/带 verifier；报告成功率/部分成功、单位成功成本、P95、通信/合并/token、冲突/重复/安全/方差；消融 reviewer/并行/隔离/验证器；风险是硬约束；不能只看答案质量或 worker 数。

**问题 13：什么情况下不该使用 Swarm？**

回答要点：强顺序/共享可变状态频繁写/不可逆动作无独立执行器/任务短通信成本高/验证器比生成更贵/角色无不同工具或观察/需要单一 owner 连续负责；研究阶段可并行、提交阶段回到单 owner；不可逆动作受控。

**问题 14：多 Agent 如何防提示注入和跨代理污染？**

回答要点：每代理最小权限/数据范围；外部内容数据化；消息来源/信任/版本/范围、区分建议与动作；接收方验证；共享状态最小引用；高风险动作独立策略/执行器/确认；审计传播路径；子代理权限不继承自动扩大。

**问题 15：多 Agent 的 trace 应如何设计？**

回答要点：跨代理 trace context/span 父子；任务/模型/工具/权限/artifact 版本/状态/预算/租约/取消/外部回执；共享索引与原始 trace 分离；脱敏/访问/保留；失败归因到分派/worker/同步/合并/验证/执行；成本归因。

**问题 16：如果并行后质量提升但 token 增加 10 倍，你会怎么决策？**

回答要点：问业务价值/任务分布/预算约束/风险；看单位成功成本、P95、收益是否只在少数高价值任务；路由/分层（简单任务单 Agent，复杂任务并行）；降并行度/上下文/重复；固定预算对照；硬风险门槛；若收益不抵成本就不默认开启。

## 14.14 本章小结与延伸阅读

Agent Swarm 的核心不是 worker 数量，而是协作协议：任务图决定哪些工作可并行；角色契约决定谁负责什么；artifact schema 让事实、证据、假设和测试可合并；只读共享和隔离 workspace 减少污染；独立 verifier 和单一 external executor 保护外部状态；租约、取消、幂等和 checkpoint 让失败可恢复；固定预算和结构消融才有资格说明并行是否创造真实收益。记住：多人一起写报告，不等于多人一起证明事实。当所有重要结论都能回到带版本的 artifact，当所有外部写入都经过受控执行和状态回读，swarm 才从“同时生成很多答案”变成可审计的并行系统。

- [Anthropic: Building effective agents](https://www.anthropic.com/research/building-effective-agents)
- [OpenAI Agents SDK: Handoffs](https://openai.github.io/openai-agents-python/handoffs/)
- [Microsoft AutoGen: Selector Group Chat](https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/selector-group-chat.html)
- [Microsoft AutoGen: Swarm](https://microsoft.github.io/autogen/stable/user-guide/agentchat-user-guide/swarm.html)
- [MapReduce 论文](https://www.usenix.org/legacy/events/osdi04/tech/full_papers/dean/dean_html/)
- [AI Safety via Debate](https://arxiv.org/abs/1805.00899)
- [AgentBench](https://arxiv.org/abs/2308.03688)
- [AutoGen 源码仓库](https://github.com/microsoft/autogen)
- [Kimi K2.6 官方博客](https://www.kimi.com/en/blog/kimi-k2-6)
- [Kimi Agent Swarm 帮助中心](https://www.kimi.com/en/help/agent/agent-swarm)
- [Kimi K2.6 模型卡](https://huggingface.co/moonshotai/Kimi-K2.6)
- [Grok 4.20 multi-agent 文档](https://docs.grok.com/developers/model-capabilities/text/multi-agent)
- [Grok 4.20 beta 模型页](https://docs.grok.com/developers/models/grok-4.20-multi-agent-beta-0309)

本章区分四种证据：经典并行模型的定义、官方框架的接口语义、论文中的受控实验和本地系统的实测结果。官方文档说明 API 怎么工作，不能证明模型内部推理；论文支持特定实验结论，不能自动支持生产场景；教学 demo 只展示机制，不能替代容量、安全和故障注入测试。
