# 第 50 章 跨 Agent 协作平台系统设计

一家支付公司的运维人员发现某地区支付失败率上升，希望找出原因并提出恢复方案，但暂不直接改生产配置。平台可以并行询问内部指标 Agent、发布记录 Agent 和外部支付服务 Agent，再由协调器核对证据并形成建议。难点在于：哪些工作值得交给另一个 Agent，Agent 身份和权限怎样跨服务传递，远端任务中断后如何续接，以及几份互相矛盾的结果该如何验收。

本章按 A2A `1.0.1` 规范修订版讨论跨服务交接。规范修订号与线上协议版本分开核对：客户端按 AgentInterface 中的 `protocolVersion` 和请求的 `A2A-Version` 头协商兼容版本。A2A 提供 Agent Card、Message、Task、状态和 Artifact 等互操作对象；任务拆分策略、跨 Agent 任务图、身份委派策略和业务结果验收由协作平台及各服务共同定义。[A2A v1.0.1 发布记录](https://github.com/a2aproject/A2A/releases/tag/v1.0.1)、[A2A v1.0.1 规范](https://a2a-protocol.org/v1.0.1/specification/)、[A2A 核心概念](https://a2a-protocol.org/v1.0.1/topics/key-concepts/)

## 50.1 判断是否需要跨 Agent 委派

先评估三类价值：把权限留在数据所有者侧、并行开展互相独立的调查、由专门服务承担清楚界定的子任务。若这些需求都不存在，单个 Agent 调用 MCP 工具或固定工作流通常更容易控制；如果它们确实存在，再估算 A2A 委派带来的收益能否覆盖协调成本。

在支付排障例子中，三个数据所有者可以分别给出指标、变更记录和服务状态，协调器只需把它们统一到同一地区和时间窗。它们相互独立的查询可以并行，之后再由平台检查共同时间轴和因果证据。若只是查询一笔支付状态，用一个受限工具完成即可；若每一步和依赖都已确定，固定工作流也可调用远端 Agent，并保持显式步骤。

跨 Agent 会增加网络往返、凭据交换、结果验证、协调等待和故障处理。Kim 等人在 2026 年发表于 *Nature Machine Intelligence* 的研究，在固定任务提示、工具和计算预算的条件下比较了 260 种系统配置、六个基准、五类架构和三个模型家族；协作收益随单 Agent 基线与任务条件变化，研究没有发现可无条件套用的多 Agent 优势。Anthropic 的工程团队也报告，多 Agent 研究系统适合并行探索多个独立方向，同时带来额外 token 消耗、重复搜索和协调故障。这些结果和经验都应按各自的任务、模型与评测设置理解。[Kim 等：Capable language models can outgrow the benefits of collaboration](https://www.nature.com/articles/s42256-026-01268-y)、[Anthropic：How we built our multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system)

设计时应先列出单 Agent 加工具、固定工作流和跨 Agent 委派三种方案，再对同一任务比较结果质量、成本、关键路径延迟和失败恢复。Stanford CS 224G 的 2026 年编排讲义也把单 Agent、多 Agent、路由、并行和协调器—工作者作为不同设计模式讨论；课程组织可帮助拆解选择问题，实际适用性仍由本系统的测量决定。[Stanford CS 224G Lecture 7：Agent Orchestration & Workflow Design](https://web.stanford.edu/class/cs224g/lectures/CS%20224G%202026%20Lecture%207%20-%20Agent%20Orchestration%20%26%20Workflow%20Design.pdf)

## 50.2 发现 Agent 与能力筛选

A2A Agent Card 是服务对外发布的能力说明，包含身份、服务端点、能力、skills、接口和认证要求等信息。客户端可通过域名下的 well-known URL、组织维护的私有 catalog，或受控的直接配置发现 Agent。A2A 文档说明这些方式随部署环境变化；当前规范没有规定一套通用的私有注册表查询 API。[A2A Agent Discovery](https://a2a-protocol.org/v1.0.1/topics/agent-discovery/)

以支付排障为例，目录可能返回内部指标 Agent、发布记录 Agent 和支付服务方 Agent。协调器按租户和调用者资格先过滤，再检查卡片版本、每个 AgentInterface 的 `protocolVersion`、skills、输入/输出模态、所需认证方案、支持的流式能力和目标端点；发起请求时还要使用匹配的 `A2A-Version`。health 状态、近期任务结果与维护信息可以参与路由，但应来自受控的运行记录或运营状态，不能由未经核验的卡片自评替代。

Agent Card 描述服务声称能做什么，不能单独证明能力质量、当前可用性或本次用户已有授权。私有 catalog 需要记录卡片来源、owner、审核状态、适用租户和版本；公开发现应校验端点域名与 TLS 身份，并限制服务端出站请求的目标范围。含内部端点或敏感技能说明的卡片应按 A2A 安全建议设置访问控制，凭据通过协议外的受控渠道获取，不能把静态密钥写进卡片。[A2A Agent Discovery：Securing Agent Cards](https://a2a-protocol.org/v1.0.1/topics/agent-discovery/)

筛选结果也要允许拒绝委派：没有合适 Agent、卡片版本不兼容、对端身份无法确认或授权范围不清时，平台可以改走已知工具、请求补充授权或把任务交给人工。候选列表只代表可连接的服务，不代表平台已经决定把某项业务责任交出去。

## 50.3 任务规划、交接与 A2A Task 管理

协调器先为用户请求建立内部根任务，再将可独立执行的部分作为子任务交给相应 Agent。这个根任务和依赖图属于平台的工作流状态；每个远端 A2A Task 是某个 Agent 承担的一段工作。平台应保存两者的映射，避免把不同服务各自生成的任务标识混为一个全局编号。

| 工作项 | 交接对象 | 依赖 | 交付内容 |
| --- | --- | --- | --- |
| 统计失败率及受影响区域 | 内部指标 Agent | 无 | 指定时间窗、区域、分母和数据更新时间 |
| 查询发布与配置变化 | 发布记录 Agent | 无 | 变更时间、版本、影响服务和原始记录引用 |
| 查询支付服务状态 | 服务方 Agent | 无 | 状态页来源、事件时间、受影响接口 |
| 归并原因并提出建议 | 协调器或分析 Agent | 前三项完成 | 相互支持或冲突的证据、未知项和建议范围 |

每次交接都应写清任务目标、完成条件、允许使用的数据、输出结构、时间期限和所需授权。只传执行方完成工作所需的上下文与可访问引用；下游 Agent 按自己的访问策略读取引用，避免将整个用户会话广播给所有参与方。

A2A 将一次简短交互表示为 Message，将需要跟踪状态的工作表示为 Task；`taskId` 标识远端任务，`contextId` 把同一 Agent 侧相关交互归组，Artifact 承载可检索的交付物。`contextId` 不应被当作所有 Agent 共享的数据库或协调器根任务号。协调平台保留自己的根任务号，并为每个远端服务记录端点、`taskId`、`contextId`、授权决定和 Artifact 引用。[A2A Life of a Task](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/)、[A2A 核心概念](https://a2a-protocol.org/v1.0.1/topics/key-concepts/)

执行方式取决于任务时长和用户体验：短交互可等待直接响应；需要进度的长任务可使用 SSE 流式状态和 Artifact 更新；断开连接或后台运行可采用 `GetTask` 查询、`SubscribeToTask` 订阅或已配置的 push notification。使用流式或推送前，应按 Agent Card 声明核验 `capabilities.streaming` 与 `capabilities.pushNotifications`。协调器收到更新后，以根任务状态账本合并各子任务状态，再决定等待、请求用户输入、转人工或启动后续依赖任务。[A2A Streaming & Asynchronous Operations](https://a2a-protocol.org/v1.0.1/topics/streaming-and-async/)

## 50.4 委派身份、权限衰减与信任策略

跨组织调用至少涉及四个主体：原始用户、发起任务的协调器、接收 A2A 请求的远端 Agent、以及该 Agent 访问的后端。每一跳都要说明是谁向谁请求什么权限，以及授权结果由哪一方执行。

| 边界 | 身份需要回答的问题 | 授权责任 |
| --- | --- | --- |
| 用户到协调器 | 谁发起任务、属于哪个租户？ | 企业身份系统与入口应用 |
| 协调器到远端 Agent | 调用者服务是谁、对端 endpoint 是否可信？ | A2A Client、目标服务及双方身份系统 |
| 远端 Agent 到业务后端 | 谁在代表谁访问哪项数据或动作？ | 接收 Agent 与后端资源服务 |

Agent Card 的认证字段声明对端接受哪些认证方案；实际凭据通过协议外流程取得，并随 HTTP 请求等传输方式提交。它不会自动把原始用户身份、权限或同意传给远端 Agent。A2A 的企业实现指南也将身份建立放在 HTTP 层，并由接收端按自己的数据和业务策略授权。[A2A Enterprise Features](https://a2a-protocol.org/v1.0.1/topics/enterprise-ready/)

平台应为每种任务选定明确的身份模式。远端 Agent 以自身工作负载身份访问服务时，应让审计同时记录调用 Agent 与原始用户/任务关联，并让业务后端按该服务身份策略授权。需要延续用户委派的场景，可由授权服务器按目标资源和所需 scope 签发受限凭据；OAuth Token Exchange 区分代表用户的 subject 与实际行动的 actor，是否能签发及签发范围由授权服务器策略决定。token exchange 本身不会替应用定义权限继承和撤销传播规则。[RFC 8693：OAuth 2.0 Token Exchange](https://www.rfc-editor.org/rfc/rfc8693.html)

不要把协调器持有的通用凭据原样交给下游，也不要把“Agent Card 声明支持某个 skill”解释成业务许可。接收 Agent 应再次检查当前主体、租户、具体数据和动作；有副作用的操作需把批准绑定到任务、目标对象和参数版本。任务内容或参数改变后，原批准可能不再适用，应重新判断。

## 50.5 异步任务、失败与幂等恢复

A2A Task 状态能表达工作仍在进行、等待用户输入或认证，以及已完成、失败、取消或拒绝等结果。它提供任务交互和状态语义；平台仍需保存自己的依赖图、恢复点和业务副作用记录，远端状态也要按对端服务承诺进行查询与核对。[A2A Life of a Task](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/)

| 故障 | 协调器要确认什么 | 恢复方式 |
| --- | --- | --- |
| 发出请求后连接超时 | 对端是否已创建 Task 或已执行动作？ | 已知 `taskId` 时先查询；没有回执而要重发时，只有在对端明确按 `messageId` 去重的前提下才沿用原 ID；写操作还要用业务级幂等键或状态查询确认，不能因无响应就盲目重发 |
| SSE 断开 | 任务是否仍活动、断线期间是否出现状态或产物变化？ | 重连订阅或调用 `GetTask` 校准当前状态；把通知作为更新线索，完整任务状态由对端查询确认 |
| 进入 `TASK_STATE_INPUT_REQUIRED` 或 `TASK_STATE_AUTH_REQUIRED` | 缺少哪项输入或授权信息、由谁提供？ | 暂停对应子任务；`TASK_STATE_AUTH_REQUIRED` 表示对端把任务内授权请求交由 Client 处理，不表示业务动作已经获批。Client 补充输入/凭据、协商或拒绝请求，并记录授权主体与范围 |
| 子任务失败或只返回部分 Artifact | 哪些已完成工作可保留、哪些依赖受阻？ | 只重试可安全重放的子任务；保留已验收结果，并把后续任务作为新的交接记录 |
| 取消时已有副作用 | 取消是否已被对端接受、业务动作是否已提交？ | 查询真实业务状态；必要时使用业务补偿流程，不能把任务取消当作交易回滚 |

A2A 规定终态 Task 不重启；针对已完成任务的修订应建立同一上下文中的新任务。连接中断不代表远端任务失败，`TASK_STATE_CANCELED` 也只描述任务状态，不能证明外部副作用已经撤销。A2A 的 Send Message 操作可以具有幂等性，Agent 也可以用 `messageId` 识别重复消息，但协议没有承诺每个实现都这样处理。平台应明确重发时是否复用同一 `messageId`，并与具体业务 API 约定副作用幂等键和补偿动作；HTTP 方法的幂等定义也不能替代业务操作的去重合同。[A2A Task immutability](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/)、[A2A 操作幂等性](https://a2a-protocol.org/v1.0.1/specification/)、[RFC 9110 §9.2.2](https://www.rfc-editor.org/rfc/rfc9110#section-9.2.2)

## 50.6 结果验收、证据聚合与冲突处理

协调器收到 Artifact 后，先判断它是否满足子任务的交付合同：结构是否正确，目标区域和时间窗是否一致，数据来源、采集时间和版本是否可追溯，是否回答了要求的问题。Task 进入 `completed` 表示对端任务完成；Artifact 则是交付物。这两种协议对象都不负责证明结论真实，因此业务正确性须独立验收。

对支付故障的分析，三个 Agent 可能分别报告“失败率上升”“配置在同一时段发布”和“服务方状态正常”。协调器应把每项主张连到其原始指标、变更记录或服务状态来源，检查时区、统计口径、覆盖范围和更新时间，再判断这些材料是否支持因果结论。时间重合只能形成候选解释；若指标范围不一致或某来源较旧，应保留冲突并继续查询。

多个 Agent 给出相同答案时，也要检查它们是否使用同一数据或同一上游结论。Anthropic 对受控多 Agent 交互的研究观察到同模型 Agent 可能趋向相似判断，群体一致会继承共同错误；该结果来自其特定实验设置，提示系统应保留来源和独立证据，不能作为所有 Agent 群体的普遍定律。[Anthropic：Patterns and problems in multiagent systems](https://www.anthropic.com/research/multiagent-systems)

可采用一组明确的验收动作：验证 Artifact schema 和引用可访问性；对关键指标回查权威数据源；对冲突来源比较新鲜度与权限范围；缺证时向原 Agent 追问或发起独立查询；仍无法消解的分歧应呈现为未决结论，并说明影响范围。最终建议和实际操作授权分别处理，证据尚不足时可以只给诊断假设，不触发生产变更。

## 50.7 成本、安全与系统评估

评估应比较同一组任务上的单 Agent 加工具、固定工作流和跨 Agent 方案，并尽可能对齐模型、可用数据、工具、输入提示与计算预算。Kim 等人的研究在控制提示、工具和预算后仍发现系统收益随任务、单 Agent 表现和协作结构变化；因此上线决策应读取本系统的任务结果，而不是把论文中的阈值或其他团队的收益数字当作门槛。[Capable language models can outgrow the benefits of collaboration](https://www.nature.com/articles/s42256-026-01268-y)

评估记录可以同时覆盖：任务是否达到业务目标、证据是否充分、错误委派与权限拒绝、重复动作与部分失败、人工接管次数、各阶段等待时间、端到端延迟、模型/API 调用量和每个成功任务的成本。安全切片应包含身份不匹配、越租户请求、卡片端点变更、证据来源相互冲突、超时后重复提交和恶意/错误 Artifact。指标阈值要根据动作风险、业务目标和实际基线设定，避免用一个成功率替代所有安全与质量判断。

研究设计可参考第 46 章的任务集、环境、基线和执行协议；Stanford CS 224G 的编排讲义提供了单 Agent、固定流程、并行和动态委派的教学分类，MultiAgentBench 则是比较协作与竞争场景的研究基准之一。它们分别是课程组织样本和特定论文/环境的基准，不替代企业自己的任务集与生产观测。[工具与 Agent 基准的设计](46-工具与Agent基准的设计.md)、[Stanford CS 224G Lecture 7](https://web.stanford.edu/class/cs224g/lectures/CS%20224G%202026%20Lecture%207%20-%20Agent%20Orchestration%20%26%20Workflow%20Design.pdf)、[MultiAgentBench (ACL 2025)](https://aclanthology.org/2025.acl-long.421/)

交付架构时，最后给出三项可复核说明：每次委派解决了哪项服务或能力边界；身份、任务状态和证据如何关联回原始请求；与简化基线相比，增加的协调成本换来了什么可测收益。若任务可由单 Agent 或固定流程稳定完成，跨 Agent 层就没有已证实的增量价值；若收益依赖更多计算或更宽权限，则应在相同成本和授权约束下重新评估。
