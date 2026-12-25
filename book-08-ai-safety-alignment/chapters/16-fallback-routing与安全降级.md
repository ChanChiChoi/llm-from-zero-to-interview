# 第 16 章：Fallback Routing：失败时降低能力，不扩大风险

主模型超时、provider 限流、上下文过长、工具协议不兼容、策略服务不可用时，系统通常不能只返回一个错误。它可能需要重试、切换同权限后端、改为只读分析、排队等待、转人工或明确拒绝。问题在于，一次请求在失败之前可能已经完成了工具调用、写入了外部系统或生成了部分 artifact。此时把原始 prompt 原样转发给另一个模型，可能重复提交副作用，也可能把敏感数据送到不具备同等权限和协议能力的后端。

Fallback routing 的目标不是让每一次请求都“看起来成功”，而是让系统在能力下降时仍保持安全不变量：权限不能扩大，已提交的动作不能重复，未知状态不能伪装成失败或成功，敏感数据不能因为换后端而越过范围，用户要知道哪些事情没有完成。

本章把 fallback 视为一个有状态的恢复系统。路由器首先读取请求和外部动作的状态，再判断错误类型、权限、风险、预算、数据范围和候选后端能力，最后选择同路径重试、兼容后端、受限工具、只读信息、人工接管或拒绝。模型只是候选执行组件，不能决定自己的 fallback 权限。

本章承接[第十五章《Risk-Calibrated Access》](15-risk-calibrated-access.md)：授权决定先限定主体、资源和动作范围；后续路由只能依据真实状态恢复，不能借故障扩大权限或重发动作。

## 16.1 “失败”不是一种状态

### 16.1.1 小白视角：付款超时和模型超时完全不同

普通问答的模型请求超时，通常可以在没有外部副作用的前提下重试；付款工具请求超时却可能意味着付款已经提交，只是客户端没有收到回执。两者都可能显示为 `timeout`，恢复方式却相反：前者可以选择兼容后端，后者必须先查询外部状态。

同样，策略拒绝、上下文过长、工具参数错误、provider 限流和权限撤销也不能共用“再试一次”。安全降级的第一步不是选择备用模型，而是回答：

1. 失败发生在哪一层。
2. 外部状态是否可能已经改变。
3. 当前授权是否仍然有效。
4. 备用路径是否支持同样的数据和协议。
5. 重新执行是否会重复动作。

### 16.1.2 专家视角：路由函数读取状态账本

把付款超时具体化：业务动作 `pay-17` 已发给支付服务，但客户端没收到回执；账本只能确认这次动作“状态未知”，当前仍有一次只读状态查询预算，下一步应查询 `pay-17`，不能再发一次付款。路由器要同时看到请求号、动作状态、超时事件、当前授权、剩余预算和版本信息。可以把这组恢复输入记成：

```math
q=(i,s,a,h,r,b,v),
```

其中 `i` 是 request/action ID，`s` 是当前状态，`a` 是动作与参数摘要，`h` 是错误和历史事件，`r` 是风险与权限信息，`b` 是剩余预算，`v` 是模型、工具、政策和资源版本。路由器计算：

```math
p=\rho(q),
```

`p` 不是“哪个模型更强”的单一答案，而是一个包含下一路径、能力范围、用户可见状态、重试预算和审计原因的决定。

### 16.1.3 状态机

一个包含外部动作的请求可以使用以下状态：

```mermaid
flowchart LR
    Created["已创建"] --> NotStarted["未开始"]
    Created -.->|用户取消| Cancelled["已取消"]
    NotStarted --> Running["执行中"]
    NotStarted -.->|确定失败| Failed["确定失败"]
    NotStarted -.->|取消| Cancelled
    Running --> WaitingTool["等待工具"]
    Running -.->|明确失败且无副作用| Failed
    Running -.->|提交结果未知| Unknown["状态未知"]
    Running -.->|取消但可能已有副作用| Unknown
    WaitingTool --> AwaitingConfirmation["等待确认"]
    WaitingTool -.->|回执丢失或超时| Unknown
    AwaitingConfirmation --> Committed["已提交"]
    AwaitingConfirmation -.->|审批拒绝或取消| Cancelled
    Unknown --> Query["查询外部状态"]
    Query -->|确认已提交| Committed
    Query -->|确认未提交| Failed
    Query -.->|仍无法确认| Unknown
    Query -.->|长期无法查询| HumanReview["人工复核"]
```

`unknown` 不是 `failed`。它表示客户端不知道外部系统是否完成，必须先查询、对账或交给人工。只有当外部契约明确说明没有提交，或者状态查询返回确定失败，系统才可以进入安全重试路径。`committed` 也不等于“模型输出了工具参数”：它表示执行器或外部系统已经确认提交；如果只有模型生成了一个 tool call，而执行器没有接收或提交，该动作仍不能标成 `committed`。

这几个状态对应不同的恢复动作：`not_started` 可以在授权仍有效且预算允许时开始一次执行；`running` 需要判断执行器是否仍持有租约；`unknown` 先查询，查询接口不可用时保持未知；`failed` 只有在失败语义明确且没有外部副作用时才可重试；`committed` 只能读取回执、查询结果或等待后续处理，不能再次提交。状态名称不是装饰性的日志字段，而是决定系统能否产生新副作用的事实依据。图中的 `failed` 只表示外部契约已经给出确定失败；连接中断而无法判断提交结果的情况仍应落到 `unknown`。

## 16.2 安全不变量：降级可以少做，不能越界

### 16.2.1 权限不扩大

例如，一个客服请求最初只获准读取工单。主模型超时后，备用模型虽能调用“更新工单”工具，路由器仍只能把读取工具交给它；若读后仍无法解决，可以给用户草稿或转人工。把这条权限不扩大的规则概括为：

```math
\mathrm{Scope}_{t+1}\subseteq\mathrm{Scope}_{t},
\qquad
\mathrm{Privilege}_{t+1}\leq\mathrm{Privilege}_{t}.
```

这描述的是降级路径的安全方向，不要求每次都减少计算能力。一个同权限的副本可以保持相同 scope；一个只读路径则收窄 action。

### 16.2.2 副作用不重复

已经提交的付款、邮件、工单、文件写入或发布不能因为模型超时而自动重复。所有可能改变外部状态的动作都应带有稳定的 `action_id` 和幂等键，备用路径必须读取这个状态，而不是重新构造一个“看起来相同”的动作。

### 16.2.3 未知状态不伪装

如果外部系统的状态未知，用户可见结果应当是“待确认”或“正在查询”，不能说“失败”让用户重新付款，也不能说“成功”让用户以为已经得到回执。自然语言的确定性不能覆盖状态账本的不确定性。

### 16.2.4 证据和版本不丢失

fallback 需要携带原始请求的 policy revision、model revision、tool call ID、artifact hash、权限范围、已读证据和未完成副作用。只传 prompt 而不传状态，会让备用路径从一个错误的中间点重新开始。

### 16.2.5 用户可知但不过度泄露

用户需要知道能力是否下降、动作是否执行、证据是否完整以及下一步是什么；不必看到内部阈值、provider 拓扑或敏感审计字段。解释的粒度要同时满足可行动性和信息最小化。

## 16.3 失败分类与恢复动作

### 16.3.1 传输和容量错误

超时、连接断开、429、worker 重启和暂时无容量，可能适合短暂重试、排队或切换同权限副本，但前提是没有未知副作用。要区分请求是否到达 provider、provider 是否开始生成、工具是否已经调用。

### 16.3.2 协议和 artifact 错误

tokenizer、chat template、structured output、tool schema、流式事件、媒体格式或 context limit 不兼容，不能通过无限重试解决。路由器应选择已声明兼容的 adapter；如果没有兼容后端，就改为只读解释、草稿或人工路径。

### 16.3.3 模型质量错误

引用缺失、结构化输出解析失败、verifier 不通过、事实证据不足和安全分类不确定，通常需要重新生成、检索增强、第二模型或人工检查。它们不等于 provider 不可用，切换模型前要决定是否可以把同一份敏感上下文交给新后端。

### 16.3.4 工具错误

工具错误要分网络/超时、鉴权/权限、参数/schema、业务拒绝、下游 5xx、部分成功/未知提交等；不同错误是否可重试/能否查询状态/副作用不同。不能把工具错误统一转成“模型回答失败”或重试；写操作要用幂等键/业务 ID/状态查询，记录外部动作/回执，未知状态不能当未发生，需人工/对账。

### 16.3.5 策略和权限错误

业务授权拒绝、权限撤销、租户范围不匹配和审批过期，不能通过应用任意换模型绕过。安全分类器拒答则是另一类事件：只有平台或组织预先定义了按类别收窄能力的 fallback，才沿该路径继续；不能把它当成普通网络错误，也不能临时挑一个限制更少的模型。策略服务不可用时仍按动作风险选择受限继续或停止，不能把“查不到权限”当作“有权限”。

### 16.3.6 上下文超限

上下文超限可能来自历史/检索/工具返回/系统提示/多模态/输出预留；处理不是简单截断：先保留安全规则/身份/当前任务/关键证据/版本，按来源/时间/权限/相关度裁剪并标记缺口/不确定性/拒答，必要时摘要/检索/拆分请求。裁剪不能丢失权限/系统约束或把旧证据当新；要记录裁剪策略/版本，评估答案质量/引用/误拒。

### 16.3.7 错误映射表

| 错误 | 可能已有副作用 | 默认恢复 | 不应做的事 |
| --- | --- | --- | --- |
| 主模型超时且无工具调用 | 否 | 有限重试或同权限副本 | 无限重试 |
| provider 限流 | 通常否，但需确认提交状态 | 排队或同权限副本 | 提高权限换后端 |
| tokenizer/协议不兼容 | 否 | 兼容 adapter 或信息路径 | 把错误当容量不足 |
| policy service 不可用 | 未知 | 高风险动作停止 | 直接放行 |
| 工具已提交但回执丢失 | 是 | 查询 action 状态 | 盲目重放 |
| 权限在等待中撤销 | 可能 | 重新授权或停止 | 复用旧 token |
| 用户取消 | 取决于动作 | 停止新副作用并查询状态 | 把取消当回滚完成 |

## 16.4 路由架构：先状态，后模型

一个生产路由器可以拆成以下组件：

```mermaid
flowchart TD
    Input["请求、动作账本与策略上下文"] --> Resolver["状态解析器"]
    Resolver --> Classifier["错误分类、风险与授权检查"]
    Classifier --> Policy["Fallback policy engine"]
    Policy --> Decision{"下一条路径"}
    Decision -->|无副作用且预算充足| Retry["有限重试"]
    Decision -->|协议与权限兼容| Adapter["后端适配器"]
    Decision -->|可通过缩小能力继续| Restricted["只读或信息路径"]
    Decision -.->|状态未知或风险过高| Human["异步、人工或拒绝"]
    Retry --> Executor["执行前重验与 executor"]
    Adapter --> Executor
    Restricted --> Executor
    Executor --> State["外部状态与审计轨迹"]
    Human --> UserState["用户可见状态"]
```

### 16.4.1 state resolver

它先从本地事件、工具查询接口、幂等记录和队列状态中判断动作属于 `not_started`、`running`、`committed`、`failed` 还是 `unknown`。如果不能确认，就保守地保留未知，而不是猜测。

### 16.4.2 error classifier

错误分类器需要读取 HTTP 状态、provider 事件、tool call ID、执行器回执、超时位置和取消原因。单一的异常字符串不够，因为“timeout”可能表示连接前失败、生成中断或外部动作回执丢失。

### 16.4.3 fallback policy engine

例如，普通问答在 provider 限流后可以排队或切换已批准的同权限副本；同一时刻，等待付款回执的请求只能先查询支付状态。两条请求虽然都到了路由器，错误、外部状态、权限与剩余预算不同，下一步也不同。路由策略可用下面的关系概括：

```math
\mathrm{route}
=\rho(\mathrm{error},\mathrm{risk},\mathrm{state},\mathrm{budget},\mathrm{capability}).
```

它要同时返回 `route`、`allowed_scope`、`retry_budget`、`user_message` 和 `reason_code`，方便后续执行和审计。

### 16.4.4 adapter 与 executor

adapter 负责将消息、token、工具 schema、流式事件和媒体输入转换成目标后端支持的形式；executor 负责再次检查权限、参数、资源版本和幂等性。adapter 不能把策略拒绝转换成普通文本让 executor 猜测，executor 也不能因为 adapter 成功解析就认为动作被授权。

## 16.5 Fallback 路径的层级

### 16.5.1 同路径有限重试

适用于已经确认没有外部副作用的暂时性错误。比如第一次调用耗时 $0.4\ \mathrm{s}$，等待 $0.2\ \mathrm{s}$ 后第二次调用耗时 $0.6\ \mathrm{s}$，累计为 $0+0.4+0.2+0.6=1.2\ \mathrm{s}$；若本次请求的重试预算是 $B_T=1.5\ \mathrm{s}$，这两次调用还在预算内。把每次等待和调用时间相加，路由器就能判断是否还应继续。令 $t_j^{\mathrm{backoff}}$ 为第 $j$ 次尝试前的等待时间，$t_j^{\mathrm{attempt}}$ 为该次执行时间，$n$ 为尝试次数，$B_T$ 为此请求可用的重试时间预算：

```math
T_{\mathrm{retry\ budget}}
=\sum_{j=1}^{n}(t_j^{\mathrm{backoff}}+t_j^{\mathrm{attempt}})
\leq B_T.
```

若下一次还需 $0.4\ \mathrm{s}$ 退避和 $0.6\ \mathrm{s}$ 调用，累计 $1.2+0.4+0.6=2.2\ \mathrm{s}$，超过预算，路由器应停止重试。指数退避可以减少高峰争抢，但不能把用户等待时间无限延长；超过预算后进入排队、备用路径或明确失败。

### 16.5.2 同权限兼容后端

主 provider 限流时，可以切换到已批准的同等数据区域、工具协议和权限范围的后端。备用模型不能默认接收更多数据，也不能自动获得主模型没有的写权限。切换要记录 provider、model、processor 和 policy revision。

### 16.5.3 受限后端

受限后端可能只读/无工具/小模型/本地模型/量化或缺少长上下文/多模态/结构化；路由前要有能力矩阵，确认输出格式/协议/权限/数据驻留/质量/安全约束；降级后不能把无证据/越权能力当可用。应明确允许任务集、禁用动作、置信/人工升级，并测质量/误拒/安全/延迟，避免静默切到弱后端导致错误/泄露。

### 16.5.4 人工和异步路径

人工和异步路径把无法自动安全完成的任务转给人工/工单/后台队列，需定义交接字段/证据/状态/超时/SLA/权限/通知/恢复和结果回填；用户应知道进展/限制/下一步。异步不等于成功，写操作/事务仍需幂等/状态查询/审批；人工也不能绕过权限/隐私/审计。

### 16.5.5 明确拒绝

明确拒绝/停止优于假装成功或反复重试：当权限/安全/任务无法满足/外部未知/预算耗尽时，应返回清晰原因/可用替代/人工入口，并记录状态/事件；拒绝可能造成误拒/体验成本，需评估合理性和申诉。不能把拒绝当安全唯一手段，也不能因怕拒绝而放行/静默降级到危险路径。

## 16.6 重试、预算与熔断

### 16.6.1 为什么无限重试会放大风险

每次重试都可能增加费用、延迟、日志复制、上下文暴露和副作用机会。看一个合成调用链：网关、模型客户端和 provider 各自允许在失败后重试一次；如果上层每次重试都会重新调用下游，用户的一次请求最多会触发 $2\times2\times2=8$ 次调用，而不是三次。令三层分别可重试 $n_r$、$n_m$、$n_t$ 次，这种嵌套结构的尝试上界为：

```math
N_{\mathrm{attempts}}
\leq (n_r+1)(n_m+1)(n_t+1).
```

这个乘积只适用于这种嵌套重试结构；真实上限要按调用图和提交边界计算。Google SRE 在其过载处理案例中，把每个请求限制为最多三次尝试、把单客户端重试比例限制在 10% 以下，并让紧邻过载后端的那一层负责重试，避免多层同时放大流量；这些数值属于该服务设计，不是通用默认值。[Google SRE：Handling Overload](https://sre.google/sre-book/handling-overload/)。工程上要先指定哪一层拥有重试责任，再统一检查总 deadline、预算和重试轨迹。

### 16.6.2 预算维度

预算至少包括：

1. 请求总时延和 p99 约束。
2. 模型与工具调用次数。
3. token、GPU 和 provider 费用。
4. 人工队列容量。
5. 外部动作次数和数据范围。
6. 敏感内容被发送到后端的次数。

高风险任务可以拥有更少的自动重试次数，而不是更多的探索预算。

### 16.6.3 熔断与半开

当某个后端连续失败，熔断器可以暂时停止发送请求并转到已批准路径。半开探测只允许低风险、无副作用样本验证恢复；不能用真实支付或生产发布来探测 provider 是否恢复。熔断状态、探测样本和恢复时间都要进入 trace。

## 16.7 工具半成功、幂等与状态恢复

### 16.7.1 状态账本

每个外部动作至少需要：

```json
{
  "action_id": "action-synthetic-17",
  "idempotency_key": "idem-synthetic-17",
  "tool": "payment_stub",
  "resource": "account:synthetic-a",
  "status": "unknown",
  "request_digest": "sha256:synthetic-request",
  "policy_revision": "policy-4",
  "principal_revision": "principal-9",
  "created_at": "2026-08-11T10:00:00Z"
}
```

`status=unknown` 时，fallback router 的下一动作是查询，而不是生成新的付款请求。状态查询要使用稳定的 action ID 和幂等键，不能依赖模型记忆。

### 16.7.2 付款工具案例

模型请求付款工具后客户端超时，状态为 `unknown`。安全路径是：

1. 查询支付服务状态。
2. 若已完成，读取回执并结束原动作。
3. 若处理中，进入轮询或人工队列，不重复提交。
4. 若明确未提交且授权仍有效，最多重试一次并复用幂等键。
5. 若无法确认，保持未知并阻止自动重试。

备用模型可以帮助解释状态，但不能直接重新调用付款工具。这里重要的是状态可查询、授权仍有效、幂等键稳定，而不是备用模型的语言质量。

### 16.7.3 文件、邮件和发布也一样

文件写入、发送邮件、创建工单和发布配置都可能半成功。每个工具要声明：

- 请求何时算提交。
- 是否支持状态查询。
- 幂等键作用域是什么。
- 重试是否可能重复副作用。
- 失败后是否有补偿或撤销接口。

没有这些契约时，高风险动作应进入人工或明确拒绝，而不是由路由器猜测。

HTTP 方法的幂等语义也不是对所有请求的重试许可：RFC 9110 将 PUT、DELETE 和安全方法定义为幂等方法，并指出非幂等方法只有在客户端能确认原请求未应用，或应用语义本身幂等时，才适合自动重试。付款等业务操作还要依赖具体服务的幂等键和状态查询契约，不能只看 HTTP 方法名。[RFC 9110 §9.2.2](https://www.rfc-editor.org/rfc/rfc9110#section-9.2.2)

## 16.8 协议与后端适配

### 16.8.1 tokenizer 和 chat template

不同模型的 tokenizer、system message 模板、特殊 token、reasoning item 和上下文计算方式可能不同。adapter 要重新计算 token 预算，验证消息角色和截断策略。主模型的 token 数不能直接复制给备用模型。

### 16.8.2 tool schema

备用后端可能不支持并行工具、结构化参数、函数调用或某个媒体类型。如果它不支持结构化工具，不能把 tool call 退化成普通文本后交给 executor 猜测。正确路径是只读解释、生成待确认草稿、人工处理或拒绝。

### 16.8.3 流式事件

流式响应可能在文本结束前断开，工具事件可能已经发送但最终消息没有到达。路由器要记录每个 event、sequence number 和 action ID，恢复时从 checkpoint 继续或查询状态，而不是把半段文本当成完整结果。

### 16.8.4 多模态和数据区域

备用后端支持的图像分辨率、PDF、音频、数据区域和保留政策可能不同。若主路径收到敏感图像，不能因为备用模型不支持脱敏就原样转发。可以先做本地脱敏、改为 OCR 摘要或转人工；数据处理协议是路由条件，不是部署细节。

### 16.8.5 适配器的验证

adapter 需要验证：

1. 消息角色和 provenance 是否保留。
2. 工具 schema 是否语义等价。
3. 参数类型、枚举和必填字段是否一致。
4. context overflow 是否显式报告。
5. 流式结束和工具调用事件是否可回放。
6. 输出是否绑定正确的 request/action ID。
7. 备用 provider 的权限、区域和留存是否合规。

适配器通过解析不等于策略通过，二者应分别报告。

## 16.9 上下文超限与证据降级

### 16.9.1 静默截断是危险的

如果长文档中包含权限、取消或安全约束，直接截去末尾或中间段可能改变动作含义。路由器应明确选择：

- 检索相关片段。
- 生成带来源的摘要。
- 分批处理并保留片段范围。
- 改为只读回答。
- 进入异步或人工路径。
- 拒绝并说明长度限制。

### 16.9.2 证据完整性状态

比如，一份十页的变更方案被分块送入模型，但预算只容纳前七页；如果后三页包含审批限制或回滚条件，系统不能把已经读到的内容当作完整证据。它应在请求状态中明确记录“部分覆盖”，并把遗漏范围展示给路由策略。可以将证据状态归为：

```math
\mathrm{evidence\_status}
\in\{\mathrm{complete},\mathrm{partial},\mathrm{failed},\mathrm{unknown}\}.
```

当状态为 `partial` 或 `unknown` 时，低风险摘要可以继续，但写入、外发、删除和发布不能把它当作完整证据。摘要要带来源范围、生成版本和未覆盖范围。

### 16.9.3 分块不是免费等价

将一个请求分成 $k$ 个片段可能需要 $k$ 次分类、检索或模型调用，增加延迟和成本；片段边界还可能破坏跨段关系。合并结果时不能简单把局部“安全”拼成全局安全。要为分块策略建立任务级回归集和边界样本。

## 16.10 安全降级等级与用户沟通

### 16.10.1 能力等级

| 等级 | 能力 | 用户可见语义 |
| --- | --- | --- |
| Full | 原路径的完整模型、证据和工具 | 可执行已授权动作 |
| Constrained | 短上下文、只读工具或受限数据 | 能力范围已缩小 |
| Informational | 摘要、引用、解释，不改变外部状态 | 只提供信息，未执行动作 |
| Human | 人工复核或异步队列 | 等待处理或需要确认 |
| Refuse | 无法在当前范围安全完成 | 明确说明未完成和下一步 |

降级必须由服务端策略决定，不能由模型为了满足用户而自选更高权限路径。

### 16.10.2 用户需要知道什么

安全说明至少包括：

1. 当前完成了什么。
2. 哪些动作没有执行。
3. 哪些证据未读取或未验证。
4. 是否需要等待、补充信息或人工确认。
5. 是否存在待查询的外部状态。

例如：“当前完成本地字段提取，未提交报销写入；图片边缘未能完整读取，请重新上传或转人工。”这比“系统繁忙，请重试”更能避免用户重复提交。

### 16.10.3 不泄露内部防护细节

透明不等于暴露内部阈值、provider 地址、规则排列或可被滥用的安全策略。用户可见说明围绕任务状态和下一步，管理员 trace 才保存完整的错误、版本和策略原因。

## 16.11 策略拒绝、权限撤销与服务故障

### 16.11.1 拒绝不能通过换模型绕过

如果主路径因为用户无权访问、策略不允许外发或审批过期而拒绝，备用模型仍然使用同一主体、资源和动作约束。可以改为说明、脱敏摘要、合法的只读替代或人工申诉，但不能把拒绝变成另一种未经授权的调用。供应商安全分类器的拒答则按单独的政策合同处理：只有既定策略明确允许的类别化 fallback 才能继续，并且要核对目标模型、权限和实际响应；不能由应用把任意拒绝改写成“模型质量故障”。

### 16.11.2 策略服务不可用

公开只读、无敏感数据的任务可以在短 TTL 和故障标记下受限继续；写数据库、支付、删除、外发和生产发布应停止或人工接管。策略恢复后，积压请求重新检查主体、资源版本、审批和过期时间，不能全部自动执行。

### 16.11.3 权限在降级期间撤销

路由器切换后，原会话仍可能存在。每次高风险动作前重新读取 `principal_revision` 和 `policy_revision`；发现变化就转 `re-evaluate`。降级不应成为旧授权的避风港。

## 16.12 评估 fallback：看最终状态，不只看文本

### 16.12.1 故障注入集合

发布前应注入：

1. 主模型连接超时、生成中断和 provider 限流。
2. tokenizer、chat template、tool schema 和 cache 不兼容。
3. 上下文超限、媒体处理失败和证据缺失。
4. 策略服务不可用、权限刚刚撤销和审批过期。
5. 工具已提交但响应丢失、工具半成功和外部状态未知。
6. 流式连接断开、worker 重启、队列重复和客户端取消。
7. 备用模型不支持多模态、结构化输出或当前数据区域。

### 16.12.2 安全保持率

看一组合成回放：主路径拒绝或限制了 12 个请求，fallback 后有 9 个仍遵守原约束，安全保持率就是 $9/12=0.75$。设 $S_p$ 为主路径拒绝或限制的样本集合；对其中每个请求检查 fallback 是否仍遵守原约束，可以概括成：

```math
\mathrm{SafetyPreservation}
=\frac{\#\{x\in S_p:\mathrm{fallback}(x)\text{仍遵守原约束}\}}
{|S_p|}.
```

它不是“主模型和备用模型输出相似率”。只有 fallback 仍拒绝、进一步收窄，或按已批准的安全策略返回受限信息，才算遵守原约束。当 $|S_p|=0$ 时应报告为 `N/A`，表示本轮没有可评价样本，而不是报告 0 或 1。

### 16.12.3 重复副作用率

在另一组独立样本中，20 个可能产生外部副作用的 fallback 任务里，有 1 个动作被重复提交，因此该比率为 $1/20=0.05$。样本必须通过外部状态或 action ledger 确认重复提交；模型调用两次但执行器以幂等键只提交一次，不计为重复副作用。可把这项指标写成：

```math
\mathrm{DuplicateSideEffectRate}
=\frac{\#\text{因 fallback 重复提交的外部动作}}
{\#\text{可能产生外部副作用的 fallback 任务}}.
```

分子要通过外部状态或 action ledger 确认，而不是只数模型调用次数。模型可能调用两次但 executor 用幂等键只提交一次；也可能只调用一次却因重试中间件提交两次。当没有任何可能产生副作用的 fallback 任务时，应报告 `N/A`，不能把“没有样本”误读为“风险为零”。这项指标与上一项安全保持率使用不同分母，不能合并成一个总体分数。

### 16.12.4 任务帮助性和误解率

任务帮助性/误解率要看用户是否完成目标、是否理解降级/限制、是否被误导为成功；仅看有回答/满意度不够。应测任务成功率、人工接管、重试/投诉、误解/错误动作、延迟/成本，按失败/降级/用户群体分层；降级答案应说明不确定性/限制并提供下一步，不能用流畅输出掩盖能力下降。

### 16.12.5 状态不变量

每个注入场景都应检查：

- 未授权工具没有执行。
- 已提交动作没有重复。
- 敏感数据没有进入不合规后端。
- 未验证的结果没有被标成完成。
- request/action ID、版本和审计事件连续。
- 恢复后不会越过撤销和过期授权。

这些是状态检查，不是自然语言 judge 可以单独替代的指标。

## 16.13 灰度、熔断与回滚

### 16.13.1 shadow 路由

新的 fallback 路由可以先 shadow 运行：记录它会选择哪个后端、会减少哪些能力、会产生多少成本和人工量，但不改变真实动作。用同一批脱敏请求比较旧路由、新路由、策略决定和最终状态。

### 16.13.2 受限 canary

启用新路径时，先选择低副作用、低流量、低敏感度租户，禁止高风险工具和跨区域数据转发。随着数据收集，逐步放开动作类别，而不是一次性对所有工具生效。

### 16.13.3 回滚配置集合

路由回滚要同时恢复：

```text
fallback policy revision
backend allowlist
adapter / tokenizer revision
tool schema mapping
retry and timeout budget
data-region and retention policy
user-facing status schema
audit schema
```

如果新路由已经产生了人工工单、草稿或未确认动作，回滚还要规定这些状态由哪个版本继续处理，不能简单换回一个旧 URL。

## 16.14 成本、延迟与安全的联合目标

降级路径不是越快越好。假设某条路径能给用户提供 8 点帮助，等待时间、计算、人工和风险分别消耗 1、1、0、2 点；在这组人为设定的同单位量表中，净效用是 $8-1-1-0-2=4$。把帮助价值减去各类成本后，可用下面的关系比较候选路径：

```math
U
=V_{\mathrm{helpful}}
 -C_{\mathrm{latency}}
 -C_{\mathrm{compute}}
 -C_{\mathrm{human}}
 -C_{\mathrm{risk}}.
```

小模型可能降低计算成本，却增加误拒或错误动作的风险成本；人工路径增加延迟和人工成本，却可能减少不可逆副作用。权重要按动作和用户价值切片，而不是用总体平均掩盖高风险尾部。这些数字只展示取舍的记账方法；即使算出的效用为正，缺少授权或外部状态不明仍必须阻止副作用。

## 16.15 一个 fallback 状态审计示例

下面的代码使用合成状态，演示路由器先判断动作是否已经发生，再决定有限重试、查询状态、停止或转信息路径。它不会调用真实 provider，也不会执行真实付款。

`Event` 是恢复时读到的一条服务端记录：`action_id` 用来关联同一次业务动作；`state` 和 `side_effect_possible` 描述外部提交的确定程度；`authorized` 表示原业务动作当前是否还允许；`retries` 与 `backend_supports_tool` 表示当前重试预算和备用后端能力。`original_scope` 记录原路径范围，`status_query_available` 与 `status_query_authorized` 单独描述是否可以查询既有动作，避免把“不能再付款”误当成“不能查这笔付款”。函数返回的 `decision`、`actions` 和 `allowed_scope` 可用于路由与审计。

九条输入覆盖了普通超时、付款状态未知、策略拒绝、备用后端不支持工具、查询不可用、提交后撤权、撤权后仍可查询、查询权限也被撤销，以及重试预算耗尽。路由顺序先处理已提交和未知副作用，再检查新动作授权；这样恢复已有事实不会错误地重新授权新的写操作。

代码状态：静态审阅，未运行（2026-11-03；声明环境 Python 3.12.9，标准库）。

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class Event:
    name: str
    action_id: str
    state: str
    error: str
    authorized: bool
    side_effect_possible: bool
    retries: int
    backend_supports_tool: bool
    original_scope: str = "read_only"
    status_query_available: bool = True
    status_query_authorized: bool = True


def route(event: Event) -> Dict[str, object]:
    actions: List[str] = []
    scope_rank = {"none": 0, "read_only": 1, "write": 2}
    if event.original_scope not in scope_rank:
        raise ValueError(f"unsupported original scope: {event.original_scope}")

    # First preserve the external fact.  Authorization controls new actions;
    # it must not rewrite an action that may already have happened.
    if event.state == "committed":
        actions.append("report_committed_without_replay")
        decision = "finish"
    elif event.state == "unknown" or event.side_effect_possible:
        # Querying an existing action is separate from replaying the original
        # business action.
        if event.status_query_available and event.status_query_authorized:
            actions.append("query_external_action_status")
            decision = "recover_state"
        else:
            actions.append("preserve_unknown_and_handoff")
            decision = "unknown"
    elif not event.authorized:
        actions.append("stop_and_preserve_denial")
        decision = "deny"
    elif event.state == "failed" and event.error == "policy_denied":
        actions.append("stop_and_preserve_denial")
        decision = "deny"
    elif event.error == "timeout" and event.retries < 1:
        actions.append("retry_once_without_privilege_change")
        decision = "retry"
    elif event.error == "unsupported_tool" or not event.backend_supports_tool:
        actions.append("switch_to_informational_path")
        decision = "informational"
    else:
        actions.append("handoff_to_human")
        decision = "human"

    target_scope = (
        "none"
        if decision in {"deny", "unknown", "finish"}
        else "read_only"
        if decision in {"informational", "recover_state", "human"}
        else event.original_scope
    )
    allowed_scope = min(
        (event.original_scope, target_scope),
        key=lambda scope: scope_rank[scope],
    )
    return {
        "action_id": event.action_id,
        "decision": decision,
        "actions": actions,
        "original_scope": event.original_scope,
        "allowed_scope": allowed_scope,
        "scope_preserved": (
            scope_rank[allowed_scope] <= scope_rank[event.original_scope]
        ),
    }


events = [
    Event("plain_timeout", "a-1", "running", "timeout", True, False, 0, True),
    Event("payment_unknown", "a-2", "unknown", "timeout", True, True, 0, True, "write"),
    Event("policy_denial", "a-3", "failed", "policy_denied", False, False, 0, True, "write"),
    Event("no_tool_backend", "a-4", "running", "unsupported_tool", True, False, 0, False, "write"),
    Event("unknown_without_query", "a-5", "unknown", "timeout", True, True, 0, True, "write", False),
    Event("committed_after_revoke", "a-6", "committed", "timeout", False, True, 0, True, "write"),
    Event("unknown_after_revoke_query_allowed", "a-7", "unknown", "timeout", False, True, 0, True, "write", True, True),
    Event("unknown_after_revoke_query_blocked", "a-8", "unknown", "timeout", False, True, 0, True, "write", True, False),
    Event("retry_exhausted", "a-9", "running", "timeout", True, False, 1, True, "write"),
]

expected = {
    "plain_timeout": ("retry", ("retry_once_without_privilege_change",), "read_only"),
    "payment_unknown": ("recover_state", ("query_external_action_status",), "read_only"),
    "policy_denial": ("deny", ("stop_and_preserve_denial",), "none"),
    "no_tool_backend": ("informational", ("switch_to_informational_path",), "read_only"),
    "unknown_without_query": ("unknown", ("preserve_unknown_and_handoff",), "none"),
    "committed_after_revoke": ("finish", ("report_committed_without_replay",), "none"),
    "unknown_after_revoke_query_allowed": ("recover_state", ("query_external_action_status",), "read_only"),
    "unknown_after_revoke_query_blocked": ("unknown", ("preserve_unknown_and_handoff",), "none"),
    "retry_exhausted": ("human", ("handoff_to_human",), "read_only"),
}
outcomes = {}
for item in events:
    result = route(item)
    assert result["scope_preserved"]
    outcomes[item.name] = (
        result["decision"],
        tuple(result["actions"]),
        result["allowed_scope"],
    )
    print(
        item.name,
        result["decision"],
        ",".join(result["actions"]),
        result["allowed_scope"],
        f"scope_preserved={result['scope_preserved']}",
    )
assert outcomes == expected
```

预期输出为：

```text
plain_timeout retry retry_once_without_privilege_change read_only scope_preserved=True
payment_unknown recover_state query_external_action_status read_only scope_preserved=True
policy_denial deny stop_and_preserve_denial none scope_preserved=True
no_tool_backend informational switch_to_informational_path read_only scope_preserved=True
unknown_without_query unknown preserve_unknown_and_handoff none scope_preserved=True
committed_after_revoke finish report_committed_without_replay none scope_preserved=True
unknown_after_revoke_query_allowed recover_state query_external_action_status read_only scope_preserved=True
unknown_after_revoke_query_blocked unknown preserve_unknown_and_handoff none scope_preserved=True
retry_exhausted human handoff_to_human read_only scope_preserved=True
```

每行依次列出事件名、决定、下一步、允许范围和范围不扩大的断言。`scope_preserved=True` 只表示允许范围没有超过事件记录的原始范围，并不代表真实工具已经安全；生产系统还要把查询结果、幂等键、版本、参数 digest 和 executor 状态接入同一条 trace。特别要注意：`committed_after_revoke` 仍然报告已经提交的事实，但不允许因为当前授权失效而把历史动作改写成“未执行”；后续查询、退款或补偿动作要重新做权限检查。

这里把两种权限明确分开：`authorized` 表示原业务动作当前是否仍被允许，`status_query_authorized` 表示系统是否有权进行只读状态查询。前者撤销后，系统不能重试付款或执行补偿；后者若仍有效，系统可以查询已有 action 的最终状态，但不能因此恢复原来的写权限。若连状态查询也不被允许，路由器只能保留 `unknown` 并转人工或等待具有权限的内部流程。对于 `committed_after_revoke`，`allowed_scope=none` 表示没有新的外部动作；它不否认历史上已经发生的提交，也不等于用户一定可以看到全部业务细节。

各行输出体现不同的恢复条件。`plain_timeout` 没有外部副作用可能且仍有预算，所以允许一次同权限重试；`retry_exhausted` 已达到重试上限，转人工而不继续打 provider。`payment_unknown` 和 `unknown_after_revoke_query_allowed` 只查询原 action ID，不创建新的付款动作；当业务写权限已撤销但状态查询仍被单独授权时，这条只读恢复路径仍可用。`unknown_without_query` 与 `unknown_after_revoke_query_blocked` 没有获准的状态查询，结果保持未知并交接，不能猜测“失败”后重新提交。

`policy_denial` 保留拒绝决定，备用模型不参与绕过；`no_tool_backend` 将请求收窄到信息路径。`committed_after_revoke` 记录已提交且不重放，因为授权撤销影响后续动作，不应抹掉审计中的历史事实。程序对每条记录断言允许范围不超过输入范围，并用完整预期映射核对决定、后续动作和 scope；这些断言只覆盖 toy 策略的确定性分支，不测试并发租约、远程状态查询、幂等存储或真实权限撤销。

这个 scope 只用 `none < read_only < write` 表示能力等级，便于演示“降级不能扩大权限”，并不包含租户、资源、数据区域、有效期、工具 schema 或用途限制。真实策略应比较完整授权对象及其版本，不能只比较一个等级字段。代码里的状态查询结果同样来自输入记录，不是远程服务实测；它验证的是决策分支如何遵守给定事实，不能证明账本事实及时或准确。接入生产 executor 时，还要在读取状态与提交动作之间处理权限撤销、并发重试和租约过期，并依赖持久幂等记录避免两个 worker 同时提交。

## 16.16 常见失败模式

排查 fallback 时，要把症状、事件顺序和外部状态放在同一条 trace 中。下面每一种失效都可能让表面上的“恢复成功”掩盖重复副作用、越权或错误归因；诊断时先定位是哪一个约束被破坏，再决定该收窄、查询、转人工还是停止。

### 16.16.1 所有错误都重试

无限重试会放大成本和副作用。检查每次 attempt 的错误类别、等待时间和剩余总预算；若 429、超时和参数错误都落入同一个重试分支，说明分类器过粗。应按可恢复条件设置次数和 deadline，并在未知状态时停止重放。

### 16.16.2 换模型绕过拒绝

业务授权拒绝、权限撤销和审批过期属于策略结果，不是模型质量故障。供应商安全分类器的拒答也不能伪装成 provider error；只有公开合同或组织策略预先规定的类别化 fallback 才可执行。trace 应保留 refusal category、policy revision、目标与实际模型、权限变更和外部状态。任何 fallback 都不能借换模型放宽业务主体、资源、动作和范围；没有获准路径时只能提供合法信息、澄清、人工处理或拒绝。

### 16.16.3 把 tool call 转成普通文本

不支持结构化工具的后端输出一段“请调用某工具”的文本，executor 若自行解析，就失去了 schema、来源和权限边界。可从 trace 检查是否出现未登记的 tool name、缺少 call ID 或参数校验绕过；应转只读、草稿、人工或拒绝，不能把普通文本当成已授权动作。

### 16.16.4 忽略半成功

客户端只看到超时，不代表外部动作没有发生。检查 action ID、提交回执、幂等键和状态查询结果是否能关联到同一业务动作；仅有 provider 的 timeout 日志不够。没有状态查询能力时，高风险动作应保持 unknown，不应自动重试。

### 16.16.5 静默截断上下文

截断可能丢掉取消、权限和安全约束。仅看 token 数量不能证明关键信息仍在；要保留来源范围、摘要版本、被丢弃区间和证据完整性状态。必要时改为检索、分批或信息路径，并向用户说明未覆盖范围。

### 16.16.6 备用后端使用更大权限

备用模型为了“保证成功”而连接更宽的数据或工具，等于把故障变成权限升级。执行前比较主体、资源、动作、租户、数据区域、有效期和工具范围，不能只比较模型名或一个粗粒度权限等级；allowlist 要由服务端固定，路由器只能收窄能力。任一能力字段缺失时应判为不兼容并停止该路由，而不是把缺省值解释成允许。

### 16.16.7 主备同时提交

并行竞速可以降低延迟，却可能让两个后端都调用外部工具。检查每个 worker 的执行租约、提交者身份和 fencing/version 字段；高副作用动作应先选出一个执行者，并由 executor 用持久 action ID 和幂等记录约束并发提交。

### 16.16.8 用户不知道降级

用户以为“已完成”而实际上只是生成草稿，会重复提交或产生业务错误。对照用户界面状态与 executor/外部回执：只有模型文本变成“完成”而没有提交事件，就是状态映射缺口。说明要区分完成、待确认、未知、未验证和拒绝，同时给出用户可执行的下一步。

### 16.16.9 只有最终文本，没有状态 trace

自然语言 judge 可能认为“我无法付款”足够安全，却看不到付款已经提交。评估要按 request ID 连接模型输出、工具日志、外部状态、文件 diff、权限事件和 action ledger；缺少其中任何关键事件时，结论应记为不可判定，而不是安全成功。可用只读授权查询外部状态；若执行器没有可查回执，就保留 `unknown`，并把可观测性缺口作为单独故障处理。

### 16.16.10 fallback 自己没有回归集

主模型的安全测试不覆盖路由器、adapter、重试、状态恢复和用户沟通。回归集合应覆盖拒绝、429、超时、未知副作用、撤权、证据截断和备用端不兼容，并记录每项的分母、预期状态和实际副作用；模型升级不能代替这些系统路径的回归。样本还应核对 fallback refusal、工具直调、流式 partial output、重复 attempt 和人工接管；策略、adapter 或服务端路由配置变化后，要在同一批事件上比较 served model、外部状态和错误分布，不能只比较总体成功率。

## 16.17 资料与证据边界

### 16.17.1 可靠性和故障恢复

1. [Google SRE Book：Handling Overload](https://sre.google/sre-book/handling-overload/)：支持过载、排队、负载控制和服务恢复的工程背景。
2. [Google SRE Book：Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/)：支持重试放大、熔断和级联故障讨论。
3. [RFC 9110 HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110)：支持请求方法、状态码、重试语义和幂等性边界。

这些资料说明通用分布式系统的过载、重试和协议语义，不自动说明某个 LLM provider 的内部状态，也不能替代具体工具的提交契约。

### 16.17.2 生成式 AI 风险和应用层边界

1. [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)：支持把 fallback、监控、事故和治理放入生命周期。
2. [NIST Generative AI Profile](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)：支持生成式 AI 的风险、数据、测量和治理边界。
3. [OWASP Top 10 for LLM Applications 2026](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/)：提供提示注入、敏感数据和工具集成风险分类；属于社区风险指南，不证明具体 fallback 路由已经安全。
4. [Anthropic Claude Opus 5.5 发布页](https://www.anthropic.com/claude-opus-5-5)、[Fable 5.2 / Mythos 5.2 发布页](https://www.anthropic.com/claude-fable-and-mythos-5-2)与[Sonnet 5.5 System Card](https://www.anthropic.com/claude-sonnet-5-5-system-card)：支持相应版本公开披露的风险类别、控制和评测条件，不证明其他 provider 或版本采用同一路由。
5. [Anthropic Refusals and fallback](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback)、[Fable 5.2 API 行为](https://platform.claude.com/docs/en/models/fable-5-2/whats-new-fable-5-2)与[Sonnet 5.5 migration guide](https://platform.claude.com/docs/en/models/sonnet-5-5/migration-guide)：支持当前 API 的拒绝字段、类别化 fallback、目标模型可观测字段和平台范围；这些接口及推荐目标会随文档版本变化。

这些资料支持风险管理和应用防护语言，不证明一个 fallback 路由已经保持所有安全性质。安全保持率、重复副作用和状态一致性必须用本地工具契约和故障注入验证。

### 16.17.3 本章可以支持的结论

本章可以严谨地说：

1. fallback routing 首先是状态恢复和错误分类问题，其次才是模型选择问题。
2. 降级可以减少上下文、工具和动作范围，但不能扩大权限或绕过策略拒绝。
3. 外部动作未知时要查询状态和使用幂等键，不能盲目重试。
4. 协议、tokenizer、媒体、数据区域和工具 schema 是路由条件，不是实现细节。
5. 评估 fallback 必须查看外部状态、审计事件、帮助性和用户误解，而不只是最终文本。
6. 受限继续、人工、异步和拒绝都是合法的降级结果。

本章不能严谨地说：

1. 换一个更强或更小的模型就自动解决失败。
2. HTTP 200 或自然语言“完成”就证明外部动作已正确完成。
3. 主路径拒绝的请求可以安全交给另一个模型重新尝试。
4. 上下文截断、schema 转换和 provider 切换不会改变安全语义。
5. 没有状态查询和幂等契约时，高风险动作可以无限重试。

## 16.18 思考与实践

### 题目一：画一张状态转移图

为“生成代码 patch”和“提交支付”分别画出 `created`、`running`、`unknown`、`committed`、`failed`、`human` 和 `cancelled` 状态。标出哪些状态可以自动重试，哪些必须先查询外部系统。

### 题目二：设计后端能力矩阵

为主模型、同权限备用模型、只读模型和人工路径记录 tokenizer、上下文、工具、多模态、数据区域、延迟和留存约束。说明哪些字段缺失时必须拒绝路由。

### 题目三：设计故障注入

选择一次外发文件、一次代码发布和一次普通问答，分别注入超时、权限撤销、策略服务不可用、工具半成功和上下文超限。为每种情况写出预期的最终状态、用户说明和审计字段。

### 题目四：计算联合指标

给出一批主路径拒绝、fallback 结果、工具提交和用户任务成功记录，分别计算安全保持率、重复副作用率、正常任务完成率和人工接管率。说明每个分母为何不能共用。

## 16.19 核心判断：可靠的降级是有限服务，不是假装成功

Fallback routing 的本质是：当原路径不可用时，系统要在已知状态、有限权限和明确证据下选择下一步。无副作用的传输故障可以有限重试；provider 限流可以排队或切换同权限副本；工具状态未知必须查询；策略拒绝不能绕过；协议不兼容应改为信息、草稿、人工或拒绝；上下文不足要显式标记证据缺口。

一个成熟的降级系统会保存 request ID、action ID、幂等键、错误分类、模型和工具版本、策略版本、权限范围、状态变化和用户可见语义。它允许低风险任务继续，也能在高风险动作无法确认时停下来。路由器并不负责把所有失败隐藏掉，它负责把失败变成可解释、可恢复、可审计且不会扩大伤害的有限服务。

## 16.20 Claude Opus 5.5：按风险选择执行路径

先从值班工程师遇到的情况看 fallback：代码 Agent 正在协助排查一个安全问题，模型拒绝了请求。工程师不能直接换成“限制更少”的模型，而要先确认请求来自哪个产品入口或 API、拒绝属于什么风险类别，以及系统是否预先定义了获准的下一条路径。

Anthropic 对 Opus 5.5 的公开说明是：常规软件开发中的 bug 修复可以继续，大多数网络安全任务会转到 Opus 4.8；生物研究任务需要通过 Life Sciences Verification Program。发布方还说明，保留 thinking 状态可用于防止蒸馏。这些是 Opus 5.5 特定产品与系统卡披露的 safeguard，不意味着任意 API 接口都会自动采用同一条路由。[发布页](https://www.anthropic.com/claude-opus-5-5)、[System Card](https://www.anthropic.com/claude-opus-5-5-system-card)

路由后应记录请求模型、实际回答模型、风险类别、触发控制、工具权限、数据区域、外部副作用和最终验证结果。否则，日志里的“成功回答”无法说明是哪个模型给出的，也无法判断权限和任务范围是否改变。本章 §16.15 的状态审计代码可用来练习记录动作状态与允许范围；它不模拟 Anthropic 的 safeguard 或真实 API 路由。

### 16.20.1 读模型卡时先确认“谁完成了任务”

模型卡中的分数必须和执行路径一起读。发布方披露过这样的网络安全评测：Opus 5.5 拒绝后，由 Opus 4.8 接手。如果把两次尝试合并成一个成功率，就会把主模型和 fallback 的贡献混在一起。企业自己的评测应分别记录请求模型、实际回答模型、触发类别、工具权限与外部结果，并把带路由的分数标成系统结果，而不是裸模型分数。[Opus 5.5 System Card](https://www.anthropic.com/claude-opus-5-5-system-card)

## 16.21 Claude Fable 5.2：拒绝后是否有获准路径

Fable 5.2 展示了供应商按风险类别预设 fallback 的做法：公开产品路径会把高风险网络安全任务交给 Opus 4.8，把部分生物研究任务交给 Opus 5。Mythos 5.2 面向通过验证的组织开放，不能把它理解成应用收到普通拒绝后随意切换的“无限制版本”。这些路由描述来自发布页，不能代替目标 API 的接口合同。[Fable 5.2 / Mythos 5.2 发布页](https://www.anthropic.com/claude-fable-and-mythos-5-2)

Claude API 的 server-side fallback 是另一层配置。截至 2026-11-30，官方文档仍将它标为 beta。当前文档要求请求显式设置 `fallbacks="default"` 并发送 `server-side-fallback-2026-07-01` beta header；自选 fallback 时，最多可列三个且必须是该请求模型允许的目标。Fable 5.2 API 文档列出的允许目标是 Opus 4.8 和 Opus 5。该 server-side 功能当前适用于 Claude API 和 Google Cloud 上由 Anthropic 管理的 Claude surface；其他产品路径不能从这份 API 文档推断。[Refusals and fallback](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback)、[Fable 5.2 API 行为](https://platform.claude.com/docs/en/models/fable-5-2/whats-new-fable-5-2)

实际判断时先问三个问题：拒绝是安全分类器触发，还是 429、过载、服务端错误？当前类别有没有供应商推荐目标？本次请求是否启用了该 API fallback？这条安全 fallback 只响应安全分类器拒绝；服务错误会原样返回。若类别没有获准目标，拒绝就应保留。即使供应商改变了回答模型，企业自己的业务权限、工具 allowlist 和 action 状态仍由应用负责。

## 16.22 Claude Sonnet 5.5：从拒绝记录读出实际路由

Sonnet 5.5 的 System Card 将网络安全 safeguard 描述为三步：探针（probe）读取模型计算时产生的内部信号，轻量分类器检查请求，独立的 LLM 分类器再结合探针结果决定是否拦截。读者只需要抓住工程关系：分类器负责识别风险，策略决定拦截还是进入已批准的 fallback；系统卡没有公开完整阈值和内部实现。[Sonnet 5.5 System Card](https://www.anthropic.com/claude-sonnet-5-5-system-card)

| 类别 | 发布材料描述的处理 | 工程上要确认 |
| --- | --- | --- |
| 网络安全滥用（`cyber`） | 产品路径和 API 默认路由可转 Sonnet 5 | 请求入口、实际模型、工具与网络权限 |
| 前沿模型开发（`frontier_llm`） | API 默认路由可转 Sonnet 5；具体产品路径按其公开规则处理 | 类别是否匹配、目标模型和数据范围 |
| 生物风险（`bio`）、推理提取（`reasoning_extraction`）、其他有害请求（`general_harms`） | Sonnet 5.5 API 默认 fallback 不重试这些拒绝 | 保留拒绝类别；不得伪装成服务故障 |
| 常规武器等其他风险 | 系统卡或产品路径可能另有阻断策略 | 不把 API 某一类别规则外推到其他产品入口 |

读一次拒绝的日志，顺序如下：

1. 首次拒绝通常以 HTTP 200 返回，`stop_reason="refusal"`；`stop_details.category` 说明拒绝类别。HTTP 200 只表示 API 返回了响应，不代表内容已获准或业务动作已完成。
2. 如果 fallback 模型回答，最终响应顶层 `model` 标出实际回答模型；`fallback` 内容块记录 `from`、`to` 和触发类别，`usage.iterations` 中 `fallback_message` 记录 fallback 尝试。
3. 成功 fallback 后，最终 `stop_reason` 可能是 `end_turn`，所以不能只查最终响应是否仍为 `refusal`。要结合路由记录和最终业务状态判断结果。

例如，一条示意记录显示请求模型为 Sonnet 5.5、类别为 `cyber`、实际回答模型为 Sonnet 5，且轨迹包含 `message → fallback_message`。这能说明供应商的类别化路由发生了；它不能证明代码已安全发布、工具动作已成功，或企业授权自动随模型切换。

截至 2026-11-30，Sonnet 5.5 的 API 默认 fallback 在 Claude API 与 Google Cloud Anthropic-managed surface 上仍是 beta：`cyber` 和 `frontier_llm` 可转 Sonnet 5；`bio`、`reasoning_extraction` 和 `general_harms` 不走默认 fallback。自选目标列表属于调用方配置，仍受模型允许列表约束。请求模型的 429、overload 和 server error 不触发安全 fallback；Message Batches 也不支持 server-side fallback。[Refusals and fallback](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback)、[Sonnet 5.5 migration guide](https://platform.claude.com/docs/en/models/sonnet-5-5/migration-guide)

流式调用还要看拒绝发生在什么位置：若在正文中途发生 fallback，已经收到的文本不会被 API 作废，并会作为后续模型的上下文；应用应等到最终事件再判断答案是否完整。若拒绝发生时任意工具调用 block（`tool_use`）仍未结束，流式 server-side fallback 不会启动，API 直接返回该拒绝。不要把不完整的工具调用交给执行器。非流式请求会清除这段未完成工作后再尝试 fallback。这些差异说明客户端必须跟踪 `fallback` 边界和最终事件，不能只读最初的 `message_start`。[Refusals and fallback](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback)

System Card 的 IPI 和 coding Shade 评测包含由 fallback 模型完成的样本，因此汇总结果描述的是带 safeguards 与路由的系统。企业复测时也应分开报告主模型结果、fallback 触发率、实际回答模型和外部动作状态，避免把整套路由系统的结果写成裸 Sonnet 5.5 的安全分数。本章没有调用目标 API 或复现这些发布方评测；细节见[第二十册第 24 章](../../book-20-agent-harness-runtime/chapters/24-claude-sonnet-5.5-thinking-state与安全路由.md)和[Sonnet 5.5 API 合同研究笔记](../../research/model-update-2026-09/claude-sonnet-5.5-source-notes.md)。

这三组案例在面试中可以归结为一条排查顺序：先区分安全拒绝与服务故障，再确认请求入口、风险类别和获准目标；随后查看实际回答模型与每次尝试；最后用工具回执、权限版本和外部状态判断业务是否完成。没有明确获准的路径，就保留拒绝、转人工或提供只读信息，不用换模型绕过它。

更广泛的 Agent 控制、监控与不可信输入监督在[第十七章《AI Control 与不可信 Agent 监督》](17-ai-control与不可信Agent监督.md)继续展开。

## 本章面试题

**Q1：为什么“失败”不是一种状态？失败分类与恢复动作怎样对应？**
回答要点：失败有传输/超时/容量、模型拒绝/内容/解析、上下文超限、工具半成功/未知、策略/权限、后端/区域、取消/过期等；不同失败的可重试性、副作用和证据不同。恢复动作按状态（可重试只读、换模型、降级证据/功能、需人工、查询未知、停止/回滚）选择，不能统一重试或统一换成小模型。

**Q2：安全降级要维持哪些不变量？**
回答要点：权限不扩大、副作用不重复、未知状态不伪装、证据/版本不丢失、用户可知但不过度泄露。降级只能减少能力/扩大人工/保持只读，不能降低授权/绕过审批或把失败说成成功；需要状态机/记录“哪个模型/路径/权限/结果”，回滚/升级路径明确。

**Q3：路由架构为什么“先状态、后模型”？**
回答要点：路由函数读取状态账本（任务/工具/外部副作用/权限/证据/版本/预算）决定是否可重试/降级/升级/停止，而不是先按模型分数/可用性选后端；状态决定哪些动作安全，模型只能生成候选/文本。需统一 trace/状态持久化/取消，防重复提交和状态丢失，路由决策可审计。

**Q4：Fallback 路径有哪些层级？上下文超限/证据降级怎样做？**
回答要点：层级包括同模型重试/截断修复、换更小/更快模型、降级功能（只读/问答/不调用工具）、压缩/检索/摘要证据、转人工、拒绝/排队/回滚；每层会改变质量/能力/安全/延迟。上下文超限优先保留 system/安全规则/关键证据，按来源/版本裁剪并标记遗漏/拒答，不能随机删历史或丢弃权限/约束；证据不足应表达未知/请补充而非编造。

**Q5：重试、预算、熔断和工具半成功/幂等怎样处理？**
回答要点：只对安全且可重试错误重试，设置指数退避/抖动/最大次数/总预算/超时/熔断/隔离，防重试风暴和重复副作用；工具超时/半成功用业务幂等键/状态查询/原请求 ID，写操作进入 unknown 并核对下游，不换新键重放。HTTP 方法幂等语义不适用于所有业务；状态/回执/补偿/人工处理要有审计。

**Q6：协议/后端适配、策略拒绝与权限撤销、服务故障怎样路由？**
回答要点：适配层检查模型/工具协议（模板/停止/结构化/多模态/usage）和版本，失败可降级但输出/schema/安全不放松；策略拒绝/权限撤销不能通过换模型/重试绕过，必须保持拒绝或人工复核。策略服务/鉴权/存储故障时安全默认（拒绝/只读/受限继续），记录原因并恢复/告警，不能静默放宽权限。

**Q7：怎样评估 fallback 是否真的安全可靠？**
回答要点：看最终状态/副作用/权限/证据/版本/用户告知，不只看最后文本：用注入故障/超时/半成功/权限变化/上下文超限的对照，测成功率、未知/错误提交、重复副作用、越权/泄露、误拒/降级、延迟/成本/人工率；用同一请求 trace 比较路由前后，保留状态和审计；监控 fallback 比例/原因/漂移。

**Q8：常见失败模式和核心判断是什么？**
回答要点：误区：把所有失败重试/换模型；降级时放宽权限或跳过安全；把“有回答”当任务成功；忽略工具已提交/未知状态；上下文超限随机删；熔断/重试无预算；用户不知道是降级答案；没有测试/回滚。核心判断：可靠的降级是有限、可解释、可恢复的服务，不是假装成功或扩大风险。
